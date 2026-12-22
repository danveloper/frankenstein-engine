import Foundation
import Darwin

final class OpenAIServer: @unchecked Sendable {
    private let port: UInt16
    private let bridge: EngineBridge
    private let apiKey = ProcessInfo.processInfo.environment["FRANKENSTEIN_API_KEY"]
    private var listenFD: Int32 = -1
    private var running = false
    private let acceptQueue = DispatchQueue(label: "frankenstein.http.accept", qos: .userInteractive)
    private let connQueue = DispatchQueue(label: "frankenstein.http.conn", qos: .userInteractive, attributes: .concurrent)

    // Qwen4 control token IDs
    private static let TOK_EOS: UInt32       = 248044
    private static let TOK_IM_END: UInt32    = 248046
    private static let TOK_TOOL_OPEN: UInt32 = 248058
    private static let TOK_TOOL_CLOSE: UInt32 = 248059
    private static let TOK_THINK_OPEN: UInt32 = 248068
    private static let TOK_THINK_CLOSE: UInt32 = 248069

    // Muse Glimmer 1.5 control token IDs
    private static let MUSE_EOS: UInt32      = 200001
    private static let MUSE_EOM: UInt32      = 200007
    private static let MUSE_EOT: UInt32      = 200008
    private static let MUSE_START: UInt32    = 200022
    private static let MUSE_MSG: UInt32      = 200023

    // Nemotron-Labs Cascade-3-30B-A3B control token IDs
    private static let NEM_EOS: UInt32         = 2
    private static let NEM_IM_END: UInt32      = 11
    private static let NEM_THINK_OPEN: UInt32  = 12
    private static let NEM_THINK_CLOSE: UInt32 = 13
    private static let NEM_TOOL_OPEN: UInt32   = 14
    private static let NEM_TOOL_CLOSE: UInt32  = 15

    init(port: UInt16 = 8420, bridge: EngineBridge) {
        self.port = port
        self.bridge = bridge
    }

    func start() {
        signal(SIGPIPE, SIG_IGN)
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else {
            NSLog("FrankensteinHUD: socket() failed")
            return
        }
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &yes, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0, Darwin.listen(fd, 64) == 0 else {
            NSLog("FrankensteinHUD: bind/listen on :%d failed (errno=%d)", Int(port), errno)
            Darwin.close(fd)
            return
        }

        self.listenFD = fd
        self.running = true
        Task { @MainActor in
            self.bridge.state.serverRunning = true
            self.bridge.state.serverPort = Int(self.port)
        }

        acceptQueue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    func stop() {
        running = false
        if listenFD >= 0 {
            Darwin.close(listenFD)
            listenFD = -1
        }
        Task { @MainActor in
            self.bridge.state.serverRunning = false
        }
    }

    private func acceptLoop() {
        while running && listenFD >= 0 {
            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let cfd = withUnsafeMutablePointer(to: &clientAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.accept(listenFD, $0, &clientLen)
                }
            }
            if cfd < 0 {
                if !running { break }
                continue
            }
            var nosig: Int32 = 1
            setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, socklen_t(MemoryLayout<Int32>.size))
            connQueue.async { [weak self] in
                self?.handleClient(cfd)
            }
        }
    }

    // MARK: - HTTP Parsing & Writing
    private struct HTTPReq {
        let method: String
        let path: String
        let headers: [String: String]
        let body: Data
    }

    private func readRequest(_ fd: Int32) -> HTTPReq? {
        var raw = Data()
        var buf = [UInt8](repeating: 0, count: 16384)
        let sep = Data([0x0D, 0x0A, 0x0D, 0x0A])
        var headerEnd: Data.Index?

        while headerEnd == nil {
            let n = Darwin.recv(fd, &buf, buf.count, 0)
            if n <= 0 { return nil }
            raw.append(contentsOf: buf[0..<n])
            if let r = raw.range(of: sep) {
                headerEnd = r.upperBound
            }
            if raw.count > 1024 * 1024 { return nil }
        }
        guard let hEnd = headerEnd else { return nil }
        let headerData = raw.subdata(in: raw.startIndex..<hEnd)
        guard let headerStr = String(data: headerData, encoding: .utf8) else { return nil }
        let lines = headerStr.components(separatedBy: "\r\n")
        guard let reqLine = lines.first else { return nil }
        let parts = reqLine.split(separator: " ")
        guard parts.count >= 2 else { return nil }
        let method = String(parts[0]).uppercased()
        let fullPath = String(parts[1])
        let path = fullPath.split(separator: "?").first.map(String.init) ?? fullPath

        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                if headers[k] != nil && ["host", "authorization", "content-length", "transfer-encoding"].contains(k) {
                    sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": "Duplicate HTTP header."]])
                    return nil
                }
                headers[k] = v
            }
        }

        if let status = LocalHTTPPolicy.rejection(headers: headers, method: method, port: port, apiKey: apiKey) {
            let message = status.hasPrefix("401") ? "A valid API key is required." : "Only native loopback clients are allowed."
            sendJSONObj(fd, status: status, obj: ["error": ["message": message]])
            return nil
        }
        var bodyBuf = raw.subdata(in: hEnd..<raw.endIndex)
        if let te = headers["transfer-encoding"], te.lowercased().contains("chunked") {
            let decoded = readChunkedBody(fd: fd, initial: bodyBuf)
            return HTTPReq(method: method, path: path, headers: headers, body: decoded)
        } else if let clStr = headers["content-length"], let cl = Int(clStr), cl > 0 {
            while bodyBuf.count < cl {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { break }
                bodyBuf.append(contentsOf: buf[0..<n])
            }
            if bodyBuf.count > cl {
                bodyBuf = bodyBuf.subdata(in: 0..<cl)
            }
        }
        return HTTPReq(method: method, path: path, headers: headers, body: bodyBuf)
    }

    private func readChunkedBody(fd: Int32, initial: Data) -> Data {
        var raw = initial
        var out = Data()
        var buf = [UInt8](repeating: 0, count: 16384)
        let crlf = Data([0x0D, 0x0A])

        func ensure(_ need: Int) -> Bool {
            while raw.count < need {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { return false }
                raw.append(contentsOf: buf[0..<n])
            }
            return true
        }

        while true {
            var lineRange = raw.range(of: crlf)
            while lineRange == nil {
                let n = Darwin.recv(fd, &buf, buf.count, 0)
                if n <= 0 { return out }
                raw.append(contentsOf: buf[0..<n])
                lineRange = raw.range(of: crlf)
            }
            guard let lr = lineRange else { break }
            let szLine = String(data: raw.subdata(in: raw.startIndex..<lr.lowerBound), encoding: .utf8) ?? "0"
            let szHex = szLine.split(separator: ";").first?.trimmingCharacters(in: .whitespaces) ?? "0"
            raw.removeSubrange(raw.startIndex..<lr.upperBound)
            guard let chunkSize = Int(szHex, radix: 16) else { break }
            if chunkSize == 0 { break }
            if !ensure(chunkSize + 2) { break }
            out.append(raw.subdata(in: raw.startIndex..<(raw.startIndex + chunkSize)))
            raw.removeSubrange(raw.startIndex..<(raw.startIndex + chunkSize + 2))
        }
        return out
    }

    @discardableResult
    private func sendAll(_ fd: Int32, _ data: Data) -> Bool {
        return data.withUnsafeBytes { ptr -> Bool in
            guard let base = ptr.baseAddress else { return true }
            var sent = 0
            while sent < data.count {
                let n = Darwin.send(fd, base.advanced(by: sent), data.count - sent, 0)
                if n <= 0 { return false }
                sent += n
            }
            return true
        }
    }

    // Thread-safe per-connection socket writer with 3s SSE keepalives + live dead-socket detection during long prefills!
    private final class StreamGuard: @unchecked Sendable {
        private let fd: Int32
        private let isSSE: Bool
        private let lock = NSLock()
        private var closed = false
        private var disconnectNotified = false
        private var lastWrite = Date()
        private var timer: DispatchSourceTimer?
        private var disconnectHandler: (@Sendable () -> Void)?

        init(fd: Int32, isSSE: Bool) {
            self.fd = fd
            self.isSSE = isSSE
        }

        var isClosed: Bool {
            lock.lock()
            defer { lock.unlock() }
            return closed
        }

        @discardableResult
        func write(_ data: Data) -> Bool {
            var notify: (@Sendable () -> Void)? = nil
            lock.lock()
            if closed {
                lock.unlock()
                return false
            }
            let ok = data.withUnsafeBytes { ptr -> Bool in
                guard let base = ptr.baseAddress else { return true }
                var sent = 0
                while sent < data.count {
                    let n = Darwin.send(fd, base.advanced(by: sent), data.count - sent, 0)
                    if n <= 0 { return false }
                    sent += n
                }
                return true
            }
            if ok {
                lastWrite = Date()
            } else {
                closed = true
                if !disconnectNotified {
                    disconnectNotified = true
                    notify = disconnectHandler
                }
            }
            lock.unlock()
            notify?()
            return ok
        }

        func startWatchdog(onDisconnect: @escaping @Sendable () -> Void) {
            let t = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
            // Poll TCP FIN every 250ms so Escape/Ctrl+C cancels in-flight prefill/ViT/decode immediately!
            t.schedule(deadline: .now() + 0.25, repeating: 0.25)
            t.setEventHandler { [weak self] in
                guard let self = self else { return }
                var notify: (@Sendable () -> Void)? = nil
                self.lock.lock()
                if !self.closed {
                    // 1. Non-blocking peek detects graceful TCP FIN (Escape / Ctrl+C / abort) immediately!
                    var peekByte: UInt8 = 0
                    let r = Darwin.recv(self.fd, &peekByte, 1, MSG_PEEK | MSG_DONTWAIT)
                    if r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
                        self.closed = true
                        if !self.disconnectNotified {
                            self.disconnectNotified = true
                            notify = self.disconnectHandler
                        }
                    } else if self.isSSE && Date().timeIntervalSince(self.lastWrite) >= 2.8 {
                        // 2. Valid SSE comment keeps Node/undici/OpenAI SDK streams alive during long cold resumes!
                        let ping = Data(": keepalive\n\n".utf8)
                        let ok = ping.withUnsafeBytes { ptr -> Bool in
                            guard let base = ptr.baseAddress else { return true }
                            var sent = 0
                            while sent < ping.count {
                                let n = Darwin.send(self.fd, base.advanced(by: sent), ping.count - sent, 0)
                                if n <= 0 { return false }
                                sent += n
                            }
                            return true
                        }
                        if ok {
                            self.lastWrite = Date()
                        } else {
                            self.closed = true
                            if !self.disconnectNotified {
                                self.disconnectNotified = true
                                notify = self.disconnectHandler
                            }
                        }
                    }
                }
                self.lock.unlock()
                notify?()
            }
            lock.lock()
            disconnectHandler = onDisconnect
            timer = t
            lock.unlock()
            t.resume()
        }

        func stopWatchdog() {
            lock.lock()
            let t = timer
            timer = nil
            disconnectHandler = nil
            lock.unlock()
            t?.cancel()
        }
    }

    // Lock-free, token-by-token Qwen4 XML -> OpenAI JSON streaming tool-call translator!
    // Streams <function=NAME><parameter=KEY>VALUE</parameter></function> incrementally as OpenAI delta.tool_calls
    // so pi terminals live-render multi-thousand-token write/edit tool calls in real time instead of freezing on Working...
    private struct StreamingQwenToolParser {
        enum State {
            case waitFunc
            case waitParam
            case eatLeadingNL(isString: Bool, schemaType: String?)
            case streamString
            case bufferTyped(schemaType: String?)
            case closed
        }

        private let paramTypes: [String: [String: String]]
        private var state: State = .waitFunc
        private var buf = ""
        private var rawXml = ""
        private var funcName = ""
        private var callId = ""
        private var toolIndex = 0
        private var paramCount = 0
        private var fullArgs = ""
        private(set) var started = false
        private(set) var finished = false

        init(tools: Any?, toolIndex: Int) {
            self.toolIndex = toolIndex
            var map: [String: [String: String]] = [:]
            if let arr = tools as? [[String: Any]] {
                for t in arr {
                    let fn = (t["function"] as? [String: Any]) ?? t
                    if let name = fn["name"] as? String {
                        let params = (fn["parameters"] as? [String: Any]) ?? [:]
                        let props = (params["properties"] as? [String: Any]) ?? [:]
                        var pMap: [String: String] = [:]
                        for (k, v) in props {
                            if let s = v as? [String: Any], let tp = Self.extractSchemaType(s) {
                                pMap[k] = tp
                            }
                        }
                        map[name] = pMap
                    }
                }
            }
            self.paramTypes = map
        }

        private static func extractSchemaType(_ schema: [String: Any]) -> String? {
            if let s = schema["type"] as? String { return s.lowercased() }
            if let arr = schema["type"] as? [String] {
                return arr.first(where: { $0.lowercased() != "null" })?.lowercased()
            }
            for uk in ["anyOf", "oneOf"] {
                if let choices = schema[uk] as? [[String: Any]] {
                    for c in choices {
                        if let t = extractSchemaType(c), t != "null" { return t }
                    }
                }
            }
            if schema["properties"] != nil { return "object" }
            if schema["items"] != nil { return "array" }
            return nil
        }

        static func jsonEscapeContent(_ s: String) -> String {
            var out = ""
            out.reserveCapacity(s.utf8.count + 8)
            for sc in s.unicodeScalars {
                switch sc.value {
                case 0x22: out += "\\\""
                case 0x5C: out += "\\\\"
                case 0x08: out += "\\b"
                case 0x0C: out += "\\f"
                case 0x0A: out += "\\n"
                case 0x0D: out += "\\r"
                case 0x09: out += "\\t"
                case 0x00..<0x20:
                    out += String(format: "\\u%04x", sc.value)
                default:
                    out.unicodeScalars.append(sc)
                }
            }
            return out
        }

        private static func stripOneTrailingNL(_ s: String) -> String {
            var sv = s.unicodeScalars
            if sv.last == "\n" {
                sv.removeLast()
                if sv.last == "\r" { sv.removeLast() }
            }
            return String(sv)
        }

        private static func encodeTypedValue(_ raw: String, schemaType: String?) -> String {
            if schemaType == "string" {
                return "\"\(jsonEscapeContent(raw))\""
            }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = trimmed.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
                let matches: Bool
                switch schemaType {
                case "integer":
                    if let n = obj as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
                        matches = floor(n.doubleValue) == n.doubleValue
                    } else { matches = false }
                case "number":
                    if let n = obj as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
                        matches = true
                    } else { matches = false }
                case "boolean":
                    if let n = obj as? NSNumber { matches = CFGetTypeID(n) == CFBooleanGetTypeID() } else { matches = false }
                case "object": matches = obj is [String: Any]
                case "array":  matches = obj is [Any]
                default:       matches = true
                }
                if matches,
                   let outData = try? JSONSerialization.data(withJSONObject: obj, options: [.fragmentsAllowed]),
                   let outStr = String(data: outData, encoding: .utf8) {
                    return outStr
                }
            }
            return "\"\(jsonEscapeContent(raw))\""
        }

        // Returns array of OpenAI delta.tool_calls items to emit immediately over SSE
        mutating func push(_ chunk: String) -> [[String: Any]] {
            guard !chunk.isEmpty, !finished else { return [] }
            rawXml += chunk
            buf += chunk
            var out: [[String: Any]] = []
            var argAcc = ""

            func flushArgs() {
                if !argAcc.isEmpty {
                    fullArgs += argAcc
                    out.append([
                        "index": toolIndex,
                        "function": ["arguments": argAcc]
                    ])
                    argAcc = ""
                }
            }

            loop: while true {
                switch state {
                case .waitFunc:
                    guard let sRange = buf.range(of: "<function=") else { break loop }
                    let afterEq = sRange.upperBound
                    guard let gtIdx = buf[afterEq...].firstIndex(of: ">") else { break loop }
                    funcName = buf[afterEq..<gtIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                    buf.removeSubrange(buf.startIndex...gtIdx)
                    callId = "call_\(UUID().uuidString.prefix(12).lowercased())"
                    started = true
                    fullArgs = "{"
                    out.append([
                        "index": toolIndex,
                        "id": callId,
                        "type": "function",
                        "function": ["name": funcName, "arguments": "{"]
                    ])
                    state = .waitParam

                case .waitParam:
                    let pRange = buf.range(of: "<parameter=")
                    let endRange = buf.range(of: "</function>")
                    if let er = endRange, (pRange == nil || er.lowerBound < pRange!.lowerBound) {
                        buf.removeSubrange(buf.startIndex..<er.upperBound)
                        argAcc += "}"
                        flushArgs()
                        state = .closed
                        finished = true
                        break loop
                    }
                    guard let pr = pRange else { break loop }
                    let afterEq = pr.upperBound
                    guard let gtIdx = buf[afterEq...].firstIndex(of: ">") else { break loop }
                    let key = buf[afterEq..<gtIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                    buf.removeSubrange(buf.startIndex...gtIdx)
                    let sType = paramTypes[funcName]?[key]
                    let isStr = (sType == "string")
                    let sep = paramCount > 0 ? "," : ""
                    paramCount += 1
                    argAcc += "\(sep)\"\(Self.jsonEscapeContent(key))\":"
                    if isStr { argAcc += "\"" }
                    state = .eatLeadingNL(isString: isStr, schemaType: sType)

                case .eatLeadingNL(let isStr, let sType):
                    if buf.isEmpty { break loop }
                    var sv = buf.unicodeScalars
                    if sv.first == "\r" {
                        if sv.count == 1 { break loop } // wait for potential \n
                        sv.removeFirst()
                        if sv.first == "\n" { sv.removeFirst() }
                        buf = String(sv)
                    } else if sv.first == "\n" {
                        sv.removeFirst()
                        buf = String(sv)
                    }
                    if isStr {
                        state = .streamString
                    } else {
                        state = .bufferTyped(schemaType: sType)
                    }

                case .streamString:
                    if let endP = buf.range(of: "</parameter>") {
                        let val = Self.stripOneTrailingNL(String(buf[..<endP.lowerBound]))
                        argAcc += Self.jsonEscapeContent(val) + "\""
                        buf.removeSubrange(buf.startIndex..<endP.upperBound)
                        state = .waitParam
                    } else {
                        // Keep 16-scalar lookahead so \r\n</parameter> is never split across a token boundary!
                        let sv = buf.unicodeScalars
                        if sv.count > 16 {
                            let cut = sv.index(sv.endIndex, offsetBy: -16)
                            let safeStr = String(sv[..<cut])
                            buf = String(sv[cut...])
                            argAcc += Self.jsonEscapeContent(safeStr)
                        }
                        break loop
                    }

                case .bufferTyped(let schemaType):
                    guard let endP = buf.range(of: "</parameter>") else { break loop }
                    let val = Self.stripOneTrailingNL(String(buf[..<endP.lowerBound]))
                    argAcc += Self.encodeTypedValue(val, schemaType: schemaType)
                    buf.removeSubrange(buf.startIndex..<endP.upperBound)
                    state = .waitParam

                case .closed:
                    break loop
                }
            }
            flushArgs()
            return out
        }

        mutating func finish() -> (deltas: [[String: Any]], call: [String: Any]?, rawXml: String, name: String) {
            var deltas: [[String: Any]] = []
            if started && !finished {
                var tail = ""
                switch state {
                case .streamString:
                    let val = Self.stripOneTrailingNL(buf)
                    tail += Self.jsonEscapeContent(val) + "\"}"
                case .bufferTyped(let st):
                    let val = Self.stripOneTrailingNL(buf)
                    tail += Self.encodeTypedValue(val, schemaType: st) + "}"
                case .eatLeadingNL(let isStr, _):
                    tail += isStr ? "\"}" : "null}"
                default:
                    tail += "}"
                }
                buf = ""
                fullArgs += tail
                finished = true
                state = .closed
                deltas.append(["index": toolIndex, "function": ["arguments": tail]])
            }
            if started {
                let obj: [String: Any] = [
                    "id": callId,
                    "type": "function",
                    "function": [
                        "name": funcName,
                        "arguments": fullArgs
                    ]
                ]
                return (deltas, obj, rawXml, funcName)
            }
            return ([], nil, rawXml, "")
        }
    }

    // Lock-free, token-by-token Muse Glimmer 1.5 <atem:function_calls> -> OpenAI JSON streaming tool-call translator!
    // Supports multiple <atem:invoke> blocks per turn and live-streams large string params without freezing pi!
    private struct StreamingAtemToolParser {
        enum State {
            case waitInvoke
            case waitParam
            case streamString
            case bufferTyped(schemaType: String?)
        }

        private let paramTypes: [String: [String: String]]
        private var state: State = .waitInvoke
        private var buf = ""
        private var rawXml = ""
        private var funcName = ""
        private var callId = ""
        private(set) var nextIndex: Int
        private var paramCount = 0
        private var fullArgs = ""
        private var inInvoke = false
        private(set) var completedCalls: [[String: Any]] = []
        private(set) var completedNames: [String] = []

        init(tools: Any?, startIndex: Int) {
            self.nextIndex = startIndex
            var map: [String: [String: String]] = [:]
            if let arr = tools as? [[String: Any]] {
                for t in arr {
                    let fn = (t["function"] as? [String: Any]) ?? t
                    if let name = fn["name"] as? String {
                        let params = (fn["parameters"] as? [String: Any]) ?? [:]
                        let props = (params["properties"] as? [String: Any]) ?? [:]
                        var pMap: [String: String] = [:]
                        for (k, v) in props {
                            if let s = v as? [String: Any], let tp = Self.extractSchemaType(s) {
                                pMap[k] = tp
                            }
                        }
                        map[name] = pMap
                    }
                }
            }
            self.paramTypes = map
        }

        private static func extractSchemaType(_ schema: [String: Any]) -> String? {
            if let s = schema["type"] as? String { return s.lowercased() }
            if let arr = schema["type"] as? [String] {
                return arr.first(where: { $0.lowercased() != "null" })?.lowercased()
            }
            for uk in ["anyOf", "oneOf"] {
                if let choices = schema[uk] as? [[String: Any]] {
                    for c in choices {
                        if let t = extractSchemaType(c), t != "null" { return t }
                    }
                }
            }
            if schema["properties"] != nil { return "object" }
            if schema["items"] != nil { return "array" }
            return nil
        }

        private static func unescapeAttr(_ s: String) -> String {
            s.replacingOccurrences(of: "&quot;", with: "\"")
             .replacingOccurrences(of: "&#39;", with: "'")
             .replacingOccurrences(of: "&lt;", with: "<")
             .replacingOccurrences(of: "&gt;", with: ">")
             .replacingOccurrences(of: "&amp;", with: "&")
        }

        private static func encodeTypedValue(_ raw: String, schemaType: String?) -> String {
            if schemaType == "string" {
                return "\"\(StreamingQwenToolParser.jsonEscapeContent(raw))\""
            }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if let data = trimmed.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
                let matches: Bool
                switch schemaType {
                case "integer":
                    if let n = obj as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
                        matches = floor(n.doubleValue) == n.doubleValue
                    } else { matches = false }
                case "number":
                    if let n = obj as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
                        matches = true
                    } else { matches = false }
                case "boolean":
                    if let n = obj as? NSNumber { matches = CFGetTypeID(n) == CFBooleanGetTypeID() } else { matches = false }
                case "object": matches = obj is [String: Any]
                case "array":  matches = obj is [Any]
                default:       matches = true
                }
                if matches,
                   let outData = try? JSONSerialization.data(withJSONObject: obj, options: [.fragmentsAllowed]),
                   let outStr = String(data: outData, encoding: .utf8) {
                    return outStr
                }
            }
            return "\"\(StreamingQwenToolParser.jsonEscapeContent(raw))\""
        }

        mutating func push(_ chunk: String) -> [[String: Any]] {
            guard !chunk.isEmpty else { return [] }
            rawXml += chunk
            buf += chunk
            var out: [[String: Any]] = []
            var argAcc = ""

            func flushArgs() {
                if !argAcc.isEmpty {
                    fullArgs += argAcc
                    out.append(["index": nextIndex, "function": ["arguments": argAcc]])
                    argAcc = ""
                }
            }

            loop: while true {
                switch state {
                case .waitInvoke:
                    guard let sRange = buf.range(of: "<atem:invoke ") else { break loop }
                    guard let gtIdx = buf[sRange.upperBound...].firstIndex(of: ">") else { break loop }
                    let tagHead = String(buf[sRange.upperBound..<gtIdx])
                    buf.removeSubrange(buf.startIndex...gtIdx)
                    if let nr = tagHead.range(of: "name=\""),
                       let endQ = tagHead[nr.upperBound...].firstIndex(of: "\"") {
                        funcName = Self.unescapeAttr(String(tagHead[nr.upperBound..<endQ]).trimmingCharacters(in: .whitespaces))
                    } else {
                        funcName = "unknown"
                    }
                    callId = "call_\(UUID().uuidString.prefix(12).lowercased())"
                    inInvoke = true
                    paramCount = 0
                    fullArgs = "{"
                    out.append([
                        "index": nextIndex,
                        "id": callId,
                        "type": "function",
                        "function": ["name": funcName, "arguments": "{"]
                    ])
                    state = .waitParam

                case .waitParam:
                    let pRange = buf.range(of: "<atem:parameter ")
                    let endRange = buf.range(of: "</atem:invoke>")
                    if let er = endRange, (pRange == nil || er.lowerBound < pRange!.lowerBound) {
                        buf.removeSubrange(buf.startIndex..<er.upperBound)
                        argAcc += "}"
                        flushArgs()
                        let callObj: [String: Any] = [
                            "id": callId,
                            "type": "function",
                            "function": ["name": funcName, "arguments": fullArgs]
                        ]
                        completedCalls.append(callObj)
                        completedNames.append(funcName)
                        nextIndex += 1
                        inInvoke = false
                        state = .waitInvoke
                        continue loop
                    }
                    guard let pr = pRange else { break loop }
                    guard let gtIdx = buf[pr.upperBound...].firstIndex(of: ">") else { break loop }
                    let tagHead = String(buf[pr.upperBound..<gtIdx])
                    buf.removeSubrange(buf.startIndex...gtIdx)
                    let key: String
                    if let nr = tagHead.range(of: "name=\""),
                       let endQ = tagHead[nr.upperBound...].firstIndex(of: "\"") {
                        key = Self.unescapeAttr(String(tagHead[nr.upperBound..<endQ]).trimmingCharacters(in: .whitespaces))
                    } else {
                        key = "arg"
                    }
                    let sType = paramTypes[funcName]?[key]
                    let isStr = (sType == "string")
                    let sep = paramCount > 0 ? "," : ""
                    paramCount += 1
                    argAcc += "\(sep)\"\(StreamingQwenToolParser.jsonEscapeContent(key))\":"
                    if isStr {
                        argAcc += "\""
                        state = .streamString
                    } else {
                        state = .bufferTyped(schemaType: sType)
                    }

                case .streamString:
                    if let endP = buf.range(of: "</atem:parameter>") {
                        let val = String(buf[..<endP.lowerBound])
                        argAcc += StreamingQwenToolParser.jsonEscapeContent(val) + "\""
                        buf.removeSubrange(buf.startIndex..<endP.upperBound)
                        state = .waitParam
                    } else {
                        let sv = buf.unicodeScalars
                        if sv.count > 18 {
                            let cut = sv.index(sv.endIndex, offsetBy: -18)
                            let safeStr = String(sv[..<cut])
                            buf = String(sv[cut...])
                            argAcc += StreamingQwenToolParser.jsonEscapeContent(safeStr)
                        }
                        break loop
                    }

                case .bufferTyped(let schemaType):
                    guard let endP = buf.range(of: "</atem:parameter>") else { break loop }
                    let val = String(buf[..<endP.lowerBound])
                    argAcc += Self.encodeTypedValue(val, schemaType: schemaType)
                    buf.removeSubrange(buf.startIndex..<endP.upperBound)
                    state = .waitParam
                }
            }
            flushArgs()
            return out
        }

        mutating func finish() -> (deltas: [[String: Any]], calls: [[String: Any]], names: [String], rawXml: String) {
            var deltas: [[String: Any]] = []
            if inInvoke {
                var tail = ""
                switch state {
                case .streamString:
                    tail += StreamingQwenToolParser.jsonEscapeContent(buf) + "\"}"
                case .bufferTyped(let st):
                    tail += Self.encodeTypedValue(buf, schemaType: st) + "}"
                default:
                    tail += "}"
                }
                buf = ""
                fullArgs += tail
                deltas.append(["index": nextIndex, "function": ["arguments": tail]])
                completedCalls.append([
                    "id": callId,
                    "type": "function",
                    "function": ["name": funcName, "arguments": fullArgs]
                ])
                completedNames.append(funcName)
                nextIndex += 1
                inInvoke = false
                state = .waitInvoke
            }
            return (deltas, completedCalls, completedNames, rawXml)
        }
    }

    private func sendJSON(_ fd: Int32, status: String = "200 OK", json: String) {
        let body = Data(json.utf8)
        let hdr = "HTTP/1.1 \(status)\r\n"
            + "Content-Type: application/json; charset=utf-8\r\n"
            + "Content-Length: \(body.count)\r\n"
            + "Connection: close\r\n\r\n"
        sendAll(fd, Data(hdr.utf8))
        sendAll(fd, body)
    }

    private func sendJSONObj(_ fd: Int32, status: String = "200 OK", obj: Any) {
        if let d = try? JSONSerialization.data(withJSONObject: obj, options: []),
           let s = String(data: d, encoding: .utf8) {
            sendJSON(fd, status: status, json: s)
        } else {
            sendJSON(fd, status: "500 Internal Server Error", json: "{\"error\":{\"message\":\"serialization error\"}}")
        }
    }

    // MARK: - Routing
    private func handleClient(_ fd: Int32) {
        defer { Darwin.close(fd) }
        guard let req = readRequest(fd) else { return }

        switch (req.method, req.path) {
        case ("GET", "/health"), ("GET", "/"):
            let (ready, aneM, activeM, profile, amx, tops) = DispatchQueue.main.sync {
                (self.bridge.state.isReady, self.bridge.state.aneModels, self.bridge.state.activeModel, self.bridge.state.hwProfile,
                 self.bridge.state.engineAmx, self.bridge.state.engineTensorOps)
            }
            sendJSONObj(fd, obj: [
                "status": ready ? "ok" : "booting",
                "ready": ready,
                "model": activeM.rawValue,
                "supported_models": ["qwen4-35b-a3b-frankenstein", "muse-glimmer-1.5-frankenstein", "muse-wonder-1.5-frankenstein", "nemotron-cascade-3-frankenstein"],
                "ane_models": aneM,
                "hw_chip": HardwareInfo.current.chip,
                "hw_profile": profile,
                "fabrics": HardwareInfo.current.fabrics(model: activeM, profile: profile,
                                                        amx: amx,
                                                        tensorOps: activeM == .muse15 ? tops : false)
            ])

        case ("GET", "/telemetry"):
            let js = DispatchQueue.main.sync { self.bridge.state.telemetryJSON() }
            sendJSON(fd, json: js)

        case ("POST", "/reset_stats"):
            DispatchQueue.main.sync { self.bridge.state.resetStats() }
            sendJSONObj(fd, obj: ["status": "ok", "reset": true])

        case ("GET", "/steer"), ("GET", "/v1/steer"):
            let (ready, alpha, seed, model) = DispatchQueue.main.sync {
                (self.bridge.state.steerReady, self.bridge.state.steerAlpha, self.bridge.state.thinkSeedEnabled, self.bridge.state.activeModel.rawValue)
            }
            sendJSONObj(fd, obj: ["steer_ready": ready, "steer_alpha": alpha, "think_seed": seed, "model": model])

        case ("POST", "/steer"), ("POST", "/v1/steer"):
            if let obj = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any],
               (obj["alpha"] != nil || obj["seed"] != nil) {
                if let rawA = obj["alpha"] as? Double {
                    self.bridge.setSteerAlpha(rawA)
                }
                if let rawS = obj["seed"] as? Bool {
                    self.bridge.setThinkSeedEnabled(rawS)
                }
                let (ready, alpha, seed) = DispatchQueue.main.sync {
                    (self.bridge.state.steerReady, self.bridge.state.steerAlpha, self.bridge.state.thinkSeedEnabled)
                }
                sendJSONObj(fd, obj: ["status": "ok", "steer_ready": ready, "steer_alpha": alpha, "think_seed": seed])
            } else {
                sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": "Expected JSON {\"alpha\": number, \"seed\": bool}"]])
            }

        case ("GET", "/v1/models"), ("GET", "/models"):
            let now = Int(Date().timeIntervalSince1970)
            sendJSONObj(fd, obj: [
                "object": "list",
                "data": [
                    ["id": "qwen4-35b-a3b-frankenstein", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "muse-glimmer-1.5-frankenstein", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "muse-wonder-1.5-frankenstein", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "nemotron-cascade-3-frankenstein", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "meta-models/Muse-Glimmer-1.5-30B-INT4", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"],
                    ["id": "RedHatAI/Qwen4-35B-A3B-MXFP4xFP8", "object": "model", "created": now, "owned_by": "frankenstein-m3-max"]
                ]
            ])

        case ("POST", "/v1/chat/completions"), ("POST", "/chat/completions"):
            handleChatCompletions(fd, req: req)

        case ("POST", "/v1/responses"), ("POST", "/responses"):
            handleResponses(fd, req: req)

        case ("POST", "/v1/completions"), ("POST", "/completions"):
            handleLegacyCompletions(fd, req: req)

        default:
            sendJSONObj(fd, status: "404 Not Found", obj: ["error": ["message": "Not found: \(req.path)", "type": "invalid_request_error"]])
        }
    }

    private func detectClient(_ headers: [String: String], bodyObj: [String: Any]? = nil) -> String {
        let sess = headers["session_id"]
            ?? headers["x-session-id"]
            ?? headers["x-session-affinity"]
            ?? headers["x-client-request-id"]
            ?? (bodyObj?["prompt_cache_key"] as? String)
            ?? (bodyObj?["user"] as? String)
        let ua = (headers["user-agent"] ?? "").lowercased()
        let base: String
        if ua.contains("demopulse") { base = "PULSE" }
        else if ua.contains("openai") || ua.contains("node") || ua.contains("undici") || ua.contains("pi") { base = "PI" }
        else if ua.contains("curl") { base = "CURL" }
        else if ua.contains("python") { base = "PY" }
        else { base = ua.isEmpty ? "CLIENT" : String(ua.prefix(8)).uppercased() }

        if let s = sess, !s.isEmpty {
            let clean = s.filter { $0.isLetter || $0.isNumber }
            let suffix = String(clean.suffix(4)).uppercased()
            if !suffix.isEmpty {
                return "\(base)-\(suffix)"
            }
        }
        return base == "PI" ? "PI-AGENT" : base
    }

    private func extractPromptPreview(_ messages: Any) -> String {
        guard let arr = messages as? [[String: Any]] else { return "Chat request..." }
        for m in arr.reversed() {
            let role = (m["role"] as? String) ?? ""
            if role == "user" || role == "tool" {
                if let s = m["content"] as? String, !s.isEmpty {
                    let clean = s.replacingOccurrences(of: "\n", with: " ")
                    return "[\(role.uppercased())] " + String(clean.prefix(120))
                }
                if let parts = m["content"] as? [[String: Any]] {
                    let joined = parts.compactMap { $0["text"] as? String }.joined(separator: " ")
                    if !joined.isEmpty {
                        return "[\(role.uppercased())] " + String(joined.replacingOccurrences(of: "\n", with: " ").prefix(120))
                    }
                }
            }
        }
        return "Multi-turn agent request (\(arr.count) msgs)"
    }

    private func makeSSEChunk(id: String, created: Int, model: String, delta: [String: Any], finishReason: Any = NSNull(), usage: [String: Any]? = nil) -> Data {
        var obj: [String: Any] = [
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model
        ]
        if let u = usage {
            obj["choices"] = []
            obj["usage"] = u
        } else {
            obj["choices"] = [[
                "index": 0,
                "delta": delta,
                "finish_reason": finishReason
            ]]
        }
        guard let d = try? JSONSerialization.data(withJSONObject: obj, options: []),
              let s = String(data: d, encoding: .utf8) else { return Data() }
        return Data("data: \(s)\n\n".utf8)
    }

    private func handleChatCompletions(_ fd: Int32, req: HTTPReq) {
        guard let bodyObj = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] else {
            sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": "Invalid JSON body", "type": "invalid_request_error"]])
            return
        }
        handleChatGeneration(fd, headers: req.headers, bodyObj: bodyObj)
    }

    private func handleResponses(_ fd: Int32, req: HTTPReq) {
        guard let body = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] else {
            sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": "Invalid JSON body", "type": "invalid_request_error"]])
            return
        }
        do {
            let request = try ResponsesRequest(body)
            handleChatGeneration(fd, headers: req.headers, bodyObj: request.generationBody, responses: request)
        } catch {
            let message = (error as? ResponsesRequest.Invalid)?.message ?? "Invalid Responses request"
            sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": message, "type": "invalid_request_error"]])
        }
    }

    private func handleChatGeneration(_ fd: Int32, headers: [String: String], bodyObj: [String: Any],
                                      responses: ResponsesRequest? = nil) {
        let model = (bodyObj["model"] as? String) ?? bridge.activeModel.rawValue
        let resolvedModel = FrankensteinModel.resolve(model)
        guard let messages = LocalHTTPPolicy.inlineImageMessages(bodyObj["messages"] ?? []) else {
            sendJSONObj(fd, status: "400 Bad Request", obj: ["error": [
                "message": "HTTP image inputs require inline base64 image data URLs.",
                "type": "invalid_request_error"
            ]])
            return
        }
        let tools = bodyObj["tools"]
        let stream = responses?.stream ?? (bodyObj["stream"] as? Bool) ?? false
        let emitDeltas = stream || responses != nil
        let requestedMaxTokens = (bodyObj["max_completion_tokens"] as? Int) ?? (bodyObj["max_tokens"] as? Int)
        // Model-specific defaults when client omits sampling params:
        //   - Qwen4-35B-A3B: official generation_config.json is temp 1.0, top_p 0.95, top_k 20
        //   - Nemotron Cascade-3: official eval config is temp 1.0, top_p 0.95, top_k 64
        //   - Muse Glimmer 1.5: 0.8 (keeps coding tool calls sharp without greedy loops)
        let defaultTemp: Double = (resolvedModel == .muse15) ? 0.8 : 1.0
        let temp = (bodyObj["temperature"] as? Double) ?? defaultTemp
        let topP = (bodyObj["top_p"] as? Double) ?? 0.95
        let topK = (bodyObj["top_k"] as? Int) ?? (resolvedModel == .qwen4 ? 20 : 64)
        let chatTemplateKwargs = bodyObj["chat_template_kwargs"] as? [String: Any]
        let reasoningEffort = (bodyObj["reasoning_effort"] as? String)
            ?? ((bodyObj["reasoning"] as? [String: Any])?["effort"] as? String)
            ?? (chatTemplateKwargs?["reasoning_effort"] as? String)
        let enableThinking = (chatTemplateKwargs?["enable_thinking"] as? Bool)
            ?? (bodyObj["enable_thinking"] as? Bool)
        let includeUsage = ((bodyObj["stream_options"] as? [String: Any])?["include_usage"] as? Bool) ?? true

        let prefix = responses == nil ? "chatcmpl-" : "resp_"
        let reqId = prefix + UUID().uuidString.prefix(12).lowercased()
        let created = Int(Date().timeIntervalSince1970)
        let tmpTokFile = NSTemporaryDirectory() + "frankenstein_\(reqId).bin"
        let imgExt = (resolvedModel == .qwen4) ? "q4v" : "musv"
        let tmpImgFile = NSTemporaryDirectory() + "frankenstein_\(reqId).\(imgExt)"
        defer {
            try? FileManager.default.removeItem(atPath: tmpTokFile)
            try? FileManager.default.removeItem(atPath: tmpImgFile)
        }

        guard let encRes = bridge.encodeChat(
            model: resolvedModel,
            messages: messages,
            tools: tools,
            enableThinking: enableThinking,
            reasoningEffort: reasoningEffort,
            outFile: tmpTokFile,
            outImgFile: (resolvedModel == .muse15 || resolvedModel == .qwen4) ? tmpImgFile : nil
        ) else {
            sendJSONObj(fd, status: "500 Internal Server Error", obj: ["error": ["message": "Tokenization failed", "type": "server_error"]])
            return
        }
        let promptTokCount = encRes.nTokens
        // Chat Completions keeps its historical 2048-token default. A Responses request without
        // max_output_tokens may use the rest of the context window, as on OpenAI: reasoning
        // models doing agentic work (e.g. Codex) routinely need more than 2048 tokens.
        let maxTokens = requestedMaxTokens
            ?? (responses != nil ? max(1, bridge.maxContext - promptTokCount) : 2048)

        let writer = StreamGuard(fd: fd, isSSE: stream)
        let responsesOutput = responses.map {
            ResponsesOutput(id: reqId, model: model, created: created, request: $0,
                            send: stream ? writer.write : nil)
        }
        @discardableResult
        func emitDelta(_ delta: [String: Any]) -> Bool {
            if let responsesOutput { return responsesOutput.receive(delta) }
            return writer.write(makeSSEChunk(id: reqId, created: created, model: model, delta: delta))
        }
        if stream {
            let hdr = "HTTP/1.1 200 OK\r\n"
                + "Content-Type: text/event-stream; charset=utf-8\r\n"
                + "Cache-Control: no-cache\r\n"
                + "Connection: close\r\n\r\n"
            guard writer.write(Data(hdr.utf8)) else { return }
            if let responsesOutput {
                responsesOutput.start()
                guard responsesOutput.connected else { return }
            } else {
                guard emitDelta(["role": "assistant", "content": ""]) else { return }
            }
        }
        writer.startWatchdog { [bridge = self.bridge, reqId] in
            bridge.sendCancel(reqId: reqId)
        }
        defer { writer.stopWatchdog() }

        // Qwen4 / Nemotron Cascade-3 XML <think> + <tool_call> state
        // Prefer the tokenizer bridge's authoritative starts_in_think flag so stream routing
        // always matches whether the prompt ended with `<think>` vs `<think></think>`.
        let effLower = reasoningEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let effortIsOff = (effLower == "off" || effLower == "none" || effLower == "disabled" || effLower == "false" || effLower == "0")
        var inThink = encRes.startsInThink ?? (
            (resolvedModel == .nemotron3)
                ? ((enableThinking != false) && !effortIsOff)
                : ((enableThinking == true) || (enableThinking != false && effLower != nil && !effortIsOff))
        )
        var inToolCall = false
        var textDec = StreamingUTF8Decoder()
        var thinkDec = StreamingUTF8Decoder()
        var toolDec = StreamingUTF8Decoder()
        var toolParser: StreamingQwenToolParser? = nil

        // Muse Glimmer 1.5 recipient-routed streaming state
        // Prompt ends with `<|start|>assistant`, so initial stream begins inside recipient header (" to=self<|message|>...")!
        enum MusePhase { case header, thinking, content, toolCall, idle }
        var musePhase: MusePhase = .header
        var museHeaderDec = StreamingUTF8Decoder()
        var museHeaderBuf = ""
        var atemParser: StreamingAtemToolParser? = nil

        var fullContent = ""
        var fullReasoning = ""
        var reasoningTokCount = 0
        var collectedToolCalls: [[String: Any]] = []
        var toolCallIndex = 0

        let clientLabel = detectClient(headers, bodyObj: bodyObj)
        let preview = extractPromptPreview(messages)

        let res = bridge.runGeneration(
            model: resolvedModel,
            reqId: reqId,
            tokFile: tmpTokFile,
            imgFile: encRes.imgFile,
            maxTokens: maxTokens,
            temp: temp,
            topP: topP,
            topK: topK,
            mtpK: resolvedModel == .muse15 ? 15 : 0,  // Qwen4 / Nemotron: 0 = engine default (hardware profile)
            clientLabel: clientLabel,
            promptPreview: preview
        ) { [weak self] tid, src in
            guard let self = self, !writer.isClosed else { return }

            // ==================== MUSE GLIMMER 1.5 STREAMING ROUTER ====================
            if resolvedModel == .muse15 {
                if tid == Self.MUSE_EOS || tid == Self.MUSE_EOT { return }

                if tid == Self.MUSE_START {
                    musePhase = .header
                    museHeaderDec = StreamingUTF8Decoder()
                    museHeaderBuf = ""
                    return
                }
                if tid == Self.MUSE_MSG {
                    museHeaderBuf += museHeaderDec.flush()
                    let trimmed = museHeaderBuf.trimmingCharacters(in: .whitespacesAndNewlines)
                    var recipient = "user"
                    if let r = trimmed.range(of: "to=") {
                        recipient = String(trimmed[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    if recipient == "self" {
                        musePhase = .thinking
                        thinkDec = StreamingUTF8Decoder()
                    } else if recipient == "user" || recipient == "commentary" || recipient.isEmpty {
                        musePhase = .content
                        textDec = StreamingUTF8Decoder()
                    } else {
                        musePhase = .toolCall
                        toolDec = StreamingUTF8Decoder()
                        atemParser = StreamingAtemToolParser(tools: tools, startIndex: toolCallIndex)
                        self.bridge.state.enqueueToken(text: "⚡\(recipient)", source: .toolCall)
                    }
                    return
                }
                if tid == Self.MUSE_EOM {
                    switch musePhase {
                    case .thinking:
                        let d = thinkDec.flush()
                        if !d.isEmpty {
                            fullReasoning += d
                            if emitDeltas { _ = emitDelta(["reasoning_content": d]) }
                        }
                    case .content:
                        let d = textDec.flush()
                        if !d.isEmpty {
                            fullContent += d
                            if emitDeltas { _ = emitDelta(["content": d]) }
                        }
                    case .toolCall:
                        let rem = toolDec.flush()
                        if !rem.isEmpty, var ap = atemParser {
                            let deltas = ap.push(rem)
                            atemParser = ap
                            if emitDeltas && !deltas.isEmpty {
                                _ = emitDelta(["tool_calls": deltas])
                            }
                        }
                        if var ap = atemParser {
                            let fin = ap.finish()
                            atemParser = nil
                            if !fin.calls.isEmpty {
                                toolCallIndex = ap.nextIndex
                                collectedToolCalls.append(contentsOf: fin.calls)
                                for n in fin.names { self.bridge.state.enqueueToken(text: "\(n)()", source: .toolCall) }
                                if emitDeltas && !fin.deltas.isEmpty {
                                    _ = emitDelta(["tool_calls": fin.deltas])
                                }
                            } else if let parsed = self.bridge.parseToolCall(model: .muse15, xml: fin.rawXml, tools: tools) {
                                let cid = "call_\(UUID().uuidString.prefix(12).lowercased())"
                                let idx = toolCallIndex
                                toolCallIndex += 1
                                collectedToolCalls.append(["id": cid, "type": "function", "function": ["name": parsed.name, "arguments": parsed.arguments]])
                                if emitDeltas {
                                    let stc: [String: Any] = ["index": idx, "id": cid, "type": "function", "function": ["name": parsed.name, "arguments": parsed.arguments]]
                                    _ = emitDelta(["tool_calls": [stc]])
                                }
                            }
                        }
                    default: break
                    }
                    musePhase = .idle
                    return
                }

                let tokBytes = self.bridge.tokenBytes(for: tid, model: .muse15)
                switch musePhase {
                case .header:
                    museHeaderBuf += museHeaderDec.push(tokBytes)
                case .thinking:
                    reasoningTokCount += 1
                    let d = thinkDec.push(tokBytes)
                    if !d.isEmpty {
                        fullReasoning += d
                        self.bridge.state.enqueueToken(text: d, source: .thinking)
                        if emitDeltas && !emitDelta(["reasoning_content": d]) {
                            self.bridge.sendCancel(reqId: reqId)
                        }
                    }
                case .toolCall:
                    let piece = toolDec.push(tokBytes)
                    if !piece.isEmpty, var ap = atemParser {
                        let deltas = ap.push(piece)
                        atemParser = ap
                        if !deltas.isEmpty {
                            self.bridge.state.enqueueToken(text: piece, source: .toolCall)
                            if emitDeltas && !emitDelta(["tool_calls": deltas]) {
                                self.bridge.sendCancel(reqId: reqId)
                            }
                        }
                    }
                case .content, .idle:
                    let d = textDec.push(tokBytes)
                    if !d.isEmpty {
                        fullContent += d
                        self.bridge.state.enqueueToken(text: d, source: src)
                        if emitDeltas && !emitDelta(["content": d]) {
                            self.bridge.sendCancel(reqId: reqId)
                        }
                    }
                }
                return
            }

            // ==================== QWEN4 & NEMOTRON CASCADE-3 XML STREAMING ROUTER ====================
            let eosTok       = (resolvedModel == .nemotron3) ? Self.NEM_EOS         : Self.TOK_EOS
            let imEndTok     = (resolvedModel == .nemotron3) ? Self.NEM_IM_END      : Self.TOK_IM_END
            let thinkOpenTok = (resolvedModel == .nemotron3) ? Self.NEM_THINK_OPEN  : Self.TOK_THINK_OPEN
            let thinkCloseTk = (resolvedModel == .nemotron3) ? Self.NEM_THINK_CLOSE : Self.TOK_THINK_CLOSE
            let toolOpenTok  = (resolvedModel == .nemotron3) ? Self.NEM_TOOL_OPEN   : Self.TOK_TOOL_OPEN
            let toolCloseTok = (resolvedModel == .nemotron3) ? Self.NEM_TOOL_CLOSE  : Self.TOK_TOOL_CLOSE

            if tid == eosTok || tid == imEndTok { return }

            if tid == thinkOpenTok {
                inThink = true
                return
            }
            if tid == thinkCloseTk {
                // Flush any remaining think bytes
                let delta = thinkDec.flush()
                if !delta.isEmpty {
                    fullReasoning += delta
                    if emitDeltas {
                        if !emitDelta(["reasoning_content": delta]) {
                            self.bridge.sendCancel(reqId: reqId)
                        }
                    }
                }
                inThink = false
                return
            }
            if tid == toolOpenTok {
                inToolCall = true
                toolDec = StreamingUTF8Decoder()
                toolParser = StreamingQwenToolParser(tools: tools, toolIndex: toolCallIndex)
                self.bridge.state.enqueueToken(text: "⚡TOOL", source: .toolCall)
                return
            }
            if tid == toolCloseTok {
                inToolCall = false
                let remTool = toolDec.flush()
                if !remTool.isEmpty, var tp = toolParser {
                    let deltas = tp.push(remTool)
                    toolParser = tp
                    if emitDeltas && !deltas.isEmpty {
                        if !emitDelta(["tool_calls": deltas]) {
                            self.bridge.sendCancel(reqId: reqId)
                        }
                    }
                }
                if var tp = toolParser {
                    let fin = tp.finish()
                    toolParser = nil
                    if let tcObj = fin.call {
                        toolCallIndex += 1
                        collectedToolCalls.append(tcObj)
                        self.bridge.state.enqueueToken(text: "\(fin.name)()", source: .toolCall)
                        if emitDeltas && !fin.deltas.isEmpty {
                            if !emitDelta(["tool_calls": fin.deltas]) {
                                self.bridge.sendCancel(reqId: reqId)
                            }
                        }
                    } else if let parsed = self.bridge.parseToolCall(model: resolvedModel, xml: fin.rawXml, tools: tools) {
                        // Fallback for non-standard XML tool call
                        let callId = "call_\(UUID().uuidString.prefix(12).lowercased())"
                        let idx = toolCallIndex
                        toolCallIndex += 1
                        let tcObj: [String: Any] = [
                            "id": callId,
                            "type": "function",
                            "function": ["name": parsed.name, "arguments": parsed.arguments]
                        ]
                        collectedToolCalls.append(tcObj)
                        self.bridge.state.enqueueToken(text: "\(parsed.name)()", source: .toolCall)
                        if emitDeltas {
                            let streamTc: [String: Any] = [
                                "index": idx, "id": callId, "type": "function",
                                "function": ["name": parsed.name, "arguments": parsed.arguments]
                            ]
                            if !emitDelta(["tool_calls": [streamTc]]) {
                                self.bridge.sendCancel(reqId: reqId)
                            }
                        }
                    }
                }
                return
            }

            let tokBytes = self.bridge.tokenBytes(for: tid, model: resolvedModel)
            if inToolCall {
                let piece = toolDec.push(tokBytes)
                if !piece.isEmpty, var tp = toolParser {
                    let deltas = tp.push(piece)
                    toolParser = tp
                    if !deltas.isEmpty {
                        self.bridge.state.enqueueToken(text: piece, source: .toolCall)
                        if emitDeltas {
                            if !emitDelta(["tool_calls": deltas]) {
                                self.bridge.sendCancel(reqId: reqId)
                            }
                        }
                    }
                }
                return
            }

            if inThink {
                reasoningTokCount += 1
                let delta = thinkDec.push(tokBytes)
                if !delta.isEmpty {
                    fullReasoning += delta
                    self.bridge.state.enqueueToken(text: delta, source: .thinking)
                    if emitDeltas {
                        if !emitDelta(["reasoning_content": delta]) {
                            self.bridge.sendCancel(reqId: reqId)
                        }
                    }
                }
                return
            }

            // Normal content token (O(1) lock-free Swift UTF-8 decode!)
            let delta = textDec.push(tokBytes)
            if !delta.isEmpty {
                fullContent += delta
                self.bridge.state.enqueueToken(text: delta, source: src)
                if emitDeltas {
                    if !emitDelta(["content": delta]) {
                        self.bridge.sendCancel(reqId: reqId)
                    }
                }
            }
        }

        writer.stopWatchdog()

        // If Muse generation ended with an open <atem:function_calls> block (on <|eot|> or max_tokens), finalize it cleanly!
        if resolvedModel == .muse15, var ap = atemParser {
            let rem = toolDec.flush()
            if !rem.isEmpty {
                let d0 = ap.push(rem)
                if emitDeltas && !writer.isClosed && !d0.isEmpty {
                    _ = emitDelta(["tool_calls": d0])
                }
            }
            let fin = ap.finish()
            atemParser = nil
            if !fin.calls.isEmpty {
                collectedToolCalls.append(contentsOf: fin.calls)
                if emitDeltas && !writer.isClosed && !fin.deltas.isEmpty {
                    _ = emitDelta(["tool_calls": fin.deltas])
                }
            }
        }

        // If generation ended mid-tool-call (e.g. max_tokens), cleanly close the streamed JSON object!
        if inToolCall, var tp = toolParser {
            let remTool = toolDec.flush()
            if !remTool.isEmpty {
                let d0 = tp.push(remTool)
                if emitDeltas && !writer.isClosed && !d0.isEmpty {
                    _ = emitDelta(["tool_calls": d0])
                }
            }
            let fin = tp.finish()
            toolParser = nil
            if let tcObj = fin.call {
                collectedToolCalls.append(tcObj)
                if emitDeltas && !writer.isClosed && !fin.deltas.isEmpty {
                    _ = emitDelta(["tool_calls": fin.deltas])
                }
            }
        }

        // Flush any trailing partial UTF-8 bytes
        let remThink = thinkDec.flush()
        if !remThink.isEmpty {
            fullReasoning += remThink
            if emitDeltas && !writer.isClosed {
                _ = emitDelta(["reasoning_content": remThink])
            }
        }
        let remText = textDec.flush()
        if !remText.isEmpty {
            fullContent += remText
            if emitDeltas && !writer.isClosed {
                _ = emitDelta(["content": remText])
            }
        }

        if let responsesOutput {
            guard !writer.isClosed else { return }
            let result = responsesOutput.finish(reason: res.reason, inputTokens: promptTokCount,
                                                outputTokens: res.completionTokens, cachedTokens: res.cachedTokens,
                                                reasoningTokens: reasoningTokCount,
                                                completedCalls: collectedToolCalls)
            if !stream { sendJSONObj(fd, obj: result) }
            return
        }

        let finishReason = !collectedToolCalls.isEmpty ? "tool_calls" : (res.reason == "length" ? "length" : "stop")
        var usage: [String: Any] = [
            "prompt_tokens": promptTokCount,
            "completion_tokens": res.completionTokens,
            "total_tokens": promptTokCount + res.completionTokens
        ]
        if res.cachedTokens > 0 {
            usage["prompt_tokens_details"] = ["cached_tokens": res.cachedTokens]
        }

        if stream {
            if !writer.isClosed {
                _ = writer.write(makeSSEChunk(id: reqId, created: created, model: model, delta: [:], finishReason: finishReason))
                if includeUsage {
                    _ = writer.write(makeSSEChunk(id: reqId, created: created, model: model, delta: [:], usage: usage))
                }
                _ = writer.write(Data("data: [DONE]\n\n".utf8))
            }
        } else {
            var msg: [String: Any] = [
                "role": "assistant",
                "content": fullContent.isEmpty && !collectedToolCalls.isEmpty ? NSNull() : fullContent
            ]
            if !fullReasoning.isEmpty { msg["reasoning_content"] = fullReasoning }
            if !collectedToolCalls.isEmpty { msg["tool_calls"] = collectedToolCalls }
            sendJSONObj(fd, obj: [
                "id": reqId,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [[
                    "index": 0,
                    "message": msg,
                    "finish_reason": finishReason
                ]],
                "usage": usage
            ])
        }
    }

    private func handleLegacyCompletions(_ fd: Int32, req: HTTPReq) {
        guard let bodyObj = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any] else {
            sendJSONObj(fd, status: "400 Bad Request", obj: ["error": ["message": "Invalid JSON body"]])
            return
        }
        let model = (bodyObj["model"] as? String) ?? bridge.activeModel.rawValue
        let resolvedModel = FrankensteinModel.resolve(model)
        let prompt = (bodyObj["prompt"] as? String) ?? ""
        let stream = (bodyObj["stream"] as? Bool) ?? false
        let maxTokens = (bodyObj["max_tokens"] as? Int) ?? 256
        let defaultTemp: Double = (resolvedModel == .muse15) ? 0.8 : 1.0
        let temp = (bodyObj["temperature"] as? Double) ?? defaultTemp
        let topP = (bodyObj["top_p"] as? Double) ?? 0.95
        let topK = (bodyObj["top_k"] as? Int) ?? (resolvedModel == .qwen4 ? 20 : 64)

        let reqId = "cmpl-\(UUID().uuidString.prefix(12).lowercased())"
        let created = Int(Date().timeIntervalSince1970)
        let tmpTokFile = NSTemporaryDirectory() + "frankenstein_\(reqId).bin"
        defer { try? FileManager.default.removeItem(atPath: tmpTokFile) }

        guard let promptTokCount = bridge.encodeRaw(model: resolvedModel, prompt: prompt, outFile: tmpTokFile) else {
            sendJSONObj(fd, status: "500 Internal Server Error", obj: ["error": ["message": "Tokenization failed"]])
            return
        }

        let writer = StreamGuard(fd: fd, isSSE: stream)
        if stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            guard writer.write(Data(hdr.utf8)) else { return }
        }
        writer.startWatchdog { [bridge = self.bridge, reqId] in
            bridge.sendCancel(reqId: reqId)
        }
        defer { writer.stopWatchdog() }

        var textDec = StreamingUTF8Decoder()
        var fullText = ""

        let res = bridge.runGeneration(
            model: resolvedModel,
            reqId: reqId,
            tokFile: tmpTokFile,
            maxTokens: maxTokens,
            temp: temp,
            topP: topP,
            topK: topK,
            mtpK: resolvedModel == .muse15 ? 15 : 0,  // Qwen4 / Nemotron: 0 = engine default (hardware profile)
            clientLabel: detectClient(req.headers, bodyObj: bodyObj),
            promptPreview: String(prompt.replacingOccurrences(of: "\n", with: " ").prefix(120))
        ) { [weak self] tid, src in
            guard let self = self, !writer.isClosed else { return }
            if resolvedModel == .muse15 {
                if tid == Self.MUSE_EOS || tid == Self.MUSE_EOT { return }
            } else if resolvedModel == .nemotron3 {
                if tid == Self.NEM_EOS || tid == Self.NEM_IM_END { return }
            } else {
                if tid == Self.TOK_EOS || tid == Self.TOK_IM_END { return }
            }
            let delta = textDec.push(self.bridge.tokenBytes(for: tid, model: resolvedModel))
            if !delta.isEmpty {
                fullText += delta
                self.bridge.state.enqueueToken(text: delta, source: src)
                if stream {
                    let chunk: [String: Any] = [
                        "id": reqId, "object": "text_completion", "created": created, "model": model,
                        "choices": [["index": 0, "text": delta, "finish_reason": NSNull()]]
                    ]
                    if let d = try? JSONSerialization.data(withJSONObject: chunk), let s = String(data: d, encoding: .utf8) {
                        if !writer.write(Data("data: \(s)\n\n".utf8)) { self.bridge.sendCancel(reqId: reqId) }
                    }
                }
            }
        }
        writer.stopWatchdog()
        let remLegacy = textDec.flush()
        if !remLegacy.isEmpty {
            fullText += remLegacy
            if stream && !writer.isClosed {
                let chunk: [String: Any] = [
                    "id": reqId, "object": "text_completion", "created": created, "model": model,
                    "choices": [["index": 0, "text": remLegacy, "finish_reason": NSNull()]]
                ]
                if let d = try? JSONSerialization.data(withJSONObject: chunk), let s = String(data: d, encoding: .utf8) {
                    _ = writer.write(Data("data: \(s)\n\n".utf8))
                }
            }
        }

        if stream {
            if !writer.isClosed { _ = writer.write(Data("data: [DONE]\n\n".utf8)) }
        } else {
            var usage: [String: Any] = [
                "prompt_tokens": promptTokCount,
                "completion_tokens": res.completionTokens,
                "total_tokens": promptTokCount + res.completionTokens
            ]
            if res.cachedTokens > 0 {
                usage["prompt_tokens_details"] = ["cached_tokens": res.cachedTokens]
            }
            sendJSONObj(fd, obj: [
                "id": reqId, "object": "text_completion", "created": created, "model": model,
                "choices": [["index": 0, "text": fullText, "finish_reason": res.reason == "length" ? "length" : "stop"]],
                "usage": usage
            ])
        }
    }
}
