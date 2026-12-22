import Foundation

struct GenerationResult: Sendable {
    let reason: String
    let promptTokens: Int
    let cachedTokens: Int
    let completionTokens: Int
    let prefillTps: Double
    let decodeTps: Double
}

struct EncodeChatResult: Sendable {
    let nTokens: Int
    let imgFile: String?
    let nVisTokens: Int
    let startsInThink: Bool?
}

final class EngineBridge: @unchecked Sendable {
    static let repoRoot: String = {
        let env = ProcessInfo.processInfo.environment
        if let r = env["FRANKENSTEIN_ROOT"], !r.isEmpty {
            return URL(fileURLWithPath: r).standardizedFileURL.path
        }
        var url = Bundle.main.bundleURL.standardizedFileURL
        for _ in 0..<6 {
            let probe = url.appendingPathComponent("engines/muse/muse_tok_bridge.py").path
            if FileManager.default.fileExists(atPath: probe) {
                return url.path
            }
            let parent = url.deletingLastPathComponent()
            if parent.path == url.path { break }
            url = parent
        }
        return FileManager.default.currentDirectoryPath
    }()

    static let buildDir: String = {
        if let b = ProcessInfo.processInfo.environment["FRANKENSTEIN_BUILD_DIR"], !b.isEmpty {
            return URL(fileURLWithPath: b).standardizedFileURL.path
        }
        return "\(repoRoot)/build"
    }()

    static let modelsDir: String = {
        if let m = ProcessInfo.processInfo.environment["FRANKENSTEIN_MODELS_DIR"], !m.isEmpty {
            return URL(fileURLWithPath: m).standardizedFileURL.path
        }
        return "\(repoRoot)/models"
    }()

    static let pythonBin: String? = {
        let fm = FileManager.default
        if let py = ProcessInfo.processInfo.environment["FRANKENSTEIN_PYTHON"], !py.isEmpty, fm.isExecutableFile(atPath: py) {
            return py
        }
        let venvPy = "\(repoRoot)/.venv/bin/python3"
        if fm.isExecutableFile(atPath: venvPy) {
            return venvPy
        }
        return nil
    }()

    static let qwenEngineBin  = "\(buildDir)/qwen4_engine"
    static let qwenMetallib   = "\(buildDir)/qwen4_kernels.metallib"
    static let qwenTokScript  = "\(repoRoot)/engines/qwen4/qwen4_tok_bridge.py"
    static let qwenWeightsDir: String = {
        if let w = ProcessInfo.processInfo.environment["QWEN4_WEIGHTS"], !w.isEmpty { return w }
        return "\(modelsDir)/Qwen4-35B-A3B-MXFP4xFP8"
    }()
    static let qwenSteerFile: String = {
        if let s = ProcessInfo.processInfo.environment["FRANKENSTEIN_QWEN4_STEER"], !s.isEmpty { return s }
        return "\(repoRoot)/configs/qwen4_grit.steer"
    }()

    static let museEngineBin  = "\(buildDir)/muse_engine"
    static let museMetallib   = "\(buildDir)/muse_kernels.metallib"
    static let museTokScript  = "\(repoRoot)/engines/muse/muse_tok_bridge.py"
    static let museModelDir: String = {
        if let m = ProcessInfo.processInfo.environment["MUSE_MODEL_DIR"], !m.isEmpty { return m }
        return "\(modelsDir)/Muse-Glimmer-1.5-30B-INT4"
    }()
    static let museDraftDir: String = {
        if let d = ProcessInfo.processInfo.environment["MUSE_DRAFT_DIR"], !d.isEmpty { return d }
        return "\(museModelDir)-assistant"
    }()

    static let nemotronEngineBin = "\(buildDir)/nemotron_engine"
    static let nemotronMetallib  = "\(buildDir)/nemotron_kernels.metallib"
    static let nemotronTokScript = "\(repoRoot)/engines/nemotron/nemotron_tok_bridge.py"
    static let nemotronModelDir: String = {
        if let n = ProcessInfo.processInfo.environment["NEMOTRON_WEIGHTS"], !n.isEmpty { return n }
        return "\(modelsDir)/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e"
    }()

    static func isModelInstalled(_ model: FrankensteinModel) -> Bool {
        let fm = FileManager.default
        switch model {
        case .muse15:    return fm.fileExists(atPath: "\(museModelDir)/config.json")
        case .qwen4:     return fm.fileExists(atPath: "\(qwenWeightsDir)/config.json")
        case .nemotron3: return fm.fileExists(atPath: "\(nemotronModelDir)/config.json")
        }
    }

    static func detectInitialModel() -> FrankensteinModel {
        if let raw = ProcessInfo.processInfo.environment["FRANKENSTEIN_MODEL"]?
            .lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            if raw.contains("nemotron") || raw.contains("cascade") { return .nemotron3 }
            if raw.contains("qwen") { return .qwen4 }
            if raw.contains("muse") { return .muse15 }
        }
        if isModelInstalled(.nemotron3) { return .nemotron3 }
        if isModelInstalled(.muse15)    { return .muse15 }
        if isModelInstalled(.qwen4)     { return .qwen4 }
        return .muse15
    }

    let state: FrankensteinState
    let fastQwenDecoder: FastQwen4Decoder
    let fastMuseDecoder: FastMuseDecoder
    let fastNemotronDecoder: FastMuseDecoder

    // Active model + swap serialization (48 GB RAM rule: strictly 1 resident engine at a time!)
    private let swapLock = NSLock()
    private var currentModel: FrankensteinModel = .qwen4
    private var currentMaxCtx: UInt32 = 262144
    /// Context window the running engine was started with (tokens).
    var maxContext: Int { Int(currentMaxCtx) }
    private var desiredQwenSteerAlpha: Double? = {
        if let raw = ProcessInfo.processInfo.environment["FRANKENSTEIN_GRIT_ALPHA"], let v = Double(raw) {
            return v
        }
        return nil
    }()
    private var qwenThinkSeedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["FRANKENSTEIN_THINK_SEED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !(raw == "0" || raw == "false" || raw == "off" || raw == "none")
    }()

    // Per-model tokenizer subprocesses (tiny ~60 MB Python bridges)
    private final class TokProcess {
        let lock = NSLock()
        let scriptPath: String
        let extraEnv: [String: String]
        var proc: Process?
        var inFH: FileHandle?
        var outFH: FileHandle?
        var outBuf = Data()

        init(scriptPath: String, extraEnv: [String: String] = [:]) {
            self.scriptPath = scriptPath
            self.extraEnv = extraEnv
        }

        func start() {
            lock.lock()
            defer { lock.unlock() }
            if proc?.isRunning == true { return }
            let p = Process()
            if let py = EngineBridge.pythonBin {
                p.executableURL = URL(fileURLWithPath: py)
                p.arguments = ["-u", scriptPath]
            } else {
                p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
                p.arguments = ["python3", "-u", scriptPath]
            }
            p.environment = ProcessInfo.processInfo.environment.merging(extraEnv) { _, new in new }
            let inPipe = Pipe()
            let outPipe = Pipe()
            p.standardInput = inPipe
            p.standardOutput = outPipe
            p.standardError = FileHandle.nullDevice
            do {
                try p.run()
                self.proc = p
                self.inFH = inPipe.fileHandleForWriting
                self.outFH = outPipe.fileHandleForReading
                self.outBuf.removeAll()
                _ = readLineLocked(from: outPipe.fileHandleForReading)
            } catch {
                NSLog("FrankensteinHUD: failed to start tokenizer bridge %@: %@", scriptPath, "\(error)")
            }
        }

        func stop() {
            lock.lock()
            defer { lock.unlock() }
            if let fh = inFH { try? fh.write(contentsOf: Data("{\"op\":\"quit\"}\n".utf8)) }
            proc?.terminate()
            proc = nil
            inFH = nil
            outFH = nil
        }

        private func readLineLocked(from fh: FileHandle) -> String? {
            while true {
                if let nl = outBuf.firstIndex(of: 0x0A) {
                    let lineData = outBuf.subdata(in: outBuf.startIndex..<nl)
                    outBuf.removeSubrange(outBuf.startIndex...nl)
                    return String(data: lineData, encoding: .utf8)
                }
                let chunk = fh.availableData
                if chunk.isEmpty { return nil }
                outBuf.append(chunk)
            }
        }

        func rpc(_ payload: [String: Any]) -> [String: Any]? {
            lock.lock()
            defer { lock.unlock() }
            if proc?.isRunning != true {
                lock.unlock()
                start()
                lock.lock()
            }
            guard let wFH = inFH, let rFH = outFH,
                  let data = try? JSONSerialization.data(withJSONObject: payload, options: []) else {
                return nil
            }
            var line = data
            line.append(0x0A)
            do { try wFH.write(contentsOf: line) } catch { return nil }
            guard let respLine = readLineLocked(from: rFH),
                  let respData = respLine.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: respData) as? [String: Any] else {
                return nil
            }
            return obj
        }
    }

    private let qwenTok: TokProcess
    private let museTok: TokProcess
    private let nemotronTok: TokProcess

    // Engine subprocess (true multi-slot concurrent routing!)
    private let engLock = NSLock()
    private var engProc: Process?
    private var engIn: FileHandle?
    private var engReaderThread: Thread?

    private final class ActiveReq {
        let reqId: String
        let clientLabel: String
        let onToken: (UInt32, TokenSource) -> Void
        let streamQueue: DispatchQueue
        let doneSem = DispatchSemaphore(value: 0)
        var result: GenerationResult?

        init(reqId: String, clientLabel: String, onToken: @escaping (UInt32, TokenSource) -> Void) {
            self.reqId = reqId
            self.clientLabel = clientLabel
            self.onToken = onToken
            self.streamQueue = DispatchQueue(label: "frankenstein.stream.\(reqId)", qos: .userInteractive)
        }
    }

    private let activeLock = NSLock()
    private var activeReqs: [String: ActiveReq] = [:]
    private var readySem = DispatchSemaphore(value: 0)
    private var isEngineReady = false
    private var isStoppingEngine = false
    private var lastEngineStderr = ""

    init(state: FrankensteinState) {
        self.state = state
        self.fastQwenDecoder = FastQwen4Decoder(weightsDir: Self.qwenWeightsDir)
        self.fastMuseDecoder = FastMuseDecoder(modelDir: Self.museModelDir)
        self.fastNemotronDecoder = FastMuseDecoder(modelDir: Self.nemotronModelDir, vocabSize: 131072)
        self.qwenTok = TokProcess(scriptPath: Self.qwenTokScript, extraEnv: [
            "QWEN4_WEIGHTS": Self.qwenWeightsDir,
            "FRANKENSTEIN_MODELS_DIR": Self.modelsDir
        ])
        self.museTok = TokProcess(scriptPath: Self.museTokScript, extraEnv: [
            "MUSE_MODEL_DIR": Self.museModelDir,
            "FRANKENSTEIN_MODELS_DIR": Self.modelsDir
        ])
        self.nemotronTok = TokProcess(scriptPath: Self.nemotronTokScript, extraEnv: [
            "NEMOTRON_WEIGHTS": Self.nemotronModelDir,
            "FRANKENSTEIN_MODELS_DIR": Self.modelsDir
        ])
    }

    var activeModel: FrankensteinModel {
        swapLock.lock()
        defer { swapLock.unlock() }
        return currentModel
    }

    func tokenBytes(for tid: UInt32, model: FrankensteinModel) -> [UInt8] {
        switch model {
        case .qwen4:     return fastQwenDecoder.bytes(for: tid)
        case .muse15:    return fastMuseDecoder.bytes(for: tid)
        case .nemotron3: return fastNemotronDecoder.bytes(for: tid)
        }
    }

    func startAll(maxCtx: UInt32 = 262144, model: FrankensteinModel = .qwen4) {
        swapLock.lock()
        currentModel = model
        currentMaxCtx = maxCtx
        swapLock.unlock()
        Task { @MainActor in
            self.state.activeModel = model
            self.state.contextPreset = maxCtx
        }
        tokProcess(for: model).start()
        startEngine(model: model, maxCtx: maxCtx)
    }

    func restartEngine(maxCtx: UInt32) {
        DispatchQueue.global(qos: .userInitiated).async {
            self.swapLock.lock()
            let m = self.currentModel
            self.currentMaxCtx = maxCtx
            Task { @MainActor in
                self.state.isReady = false
                self.state.phase = "BOOT"
                self.state.bootPct = 5
                self.state.bootStage = "RECONFIGURING \(m.shortName) CONTEXT (\(maxCtx / 1024)K)..."
                self.state.contextPreset = maxCtx
            }
            self.stopEngine()
            self.startEngine(model: m, maxCtx: maxCtx)
            self.swapLock.unlock()
        }
    }

    func switchModel(_ target: FrankensteinModel) {
        DispatchQueue.global(qos: .userInitiated).async {
            self.ensureModelActive(target)
        }
    }

    /// Clean single-model hot-swap: waits for previous engine to exit cleanly before spawning target
    /// so 48 GB unified RAM never holds two 20+ GiB engines simultaneously!
    func ensureModelActive(_ target: FrankensteinModel) {
        swapLock.lock()
        if currentModel == target && engProc?.isRunning == true {
            let ready = isEngineReady
            let rs = readySem
            swapLock.unlock()
            if !ready { _ = rs.wait(timeout: .now() + 90) }
            return
        }

        // Wait briefly for in-flight requests on the old engine to drain (up to 12s), then swap cleanly
        let drainDeadline = Date().addingTimeInterval(12.0)
        while Date() < drainDeadline {
            activeLock.lock()
            let cnt = activeReqs.count
            activeLock.unlock()
            if cnt == 0 { break }
            Thread.sleep(forTimeInterval: 0.1)
        }

        let ctx = currentMaxCtx
        currentModel = target
        Task { @MainActor in
            self.state.activeModel = target
            self.state.isReady = false
            self.state.steerReady = false
            self.state.steerAlpha = 0.0
            self.state.phase = "BOOT"
            self.state.bootPct = 5
            self.state.bootStage = "HOT-SWAPPING SILICON TO \(target.shortName)..."
            self.state.recentTokens.removeAll()
        }

        stopEngine()
        tokProcess(for: target).start()
        startEngine(model: target, maxCtx: ctx)

        engLock.lock()
        let alreadyReady = isEngineReady
        let rs = readySem
        engLock.unlock()
        swapLock.unlock()

        if !alreadyReady {
            _ = rs.wait(timeout: .now() + 120)
        }
    }

    func shutdown() {
        stopEngine()
        qwenTok.stop()
        museTok.stop()
        nemotronTok.stop()
    }

    // MARK: - Tokenizer Bridges
    private func tokProcess(for model: FrankensteinModel) -> TokProcess {
        switch model {
        case .qwen4:     return qwenTok
        case .muse15:    return museTok
        case .nemotron3: return nemotronTok
        }
    }

    func encodeChat(model: FrankensteinModel,
                    messages: Any,
                    tools: Any?,
                    enableThinking: Bool?,
                    reasoningEffort: String?,
                    outFile: String,
                    outImgFile: String? = nil) -> EncodeChatResult? {
        var req: [String: Any] = [
            "op": "encode_chat",
            "messages": messages,
            "out_file": outFile
        ]
        if let oif = outImgFile { req["out_img_file"] = oif }
        if let tools = tools { req["tools"] = tools }
        if let et = enableThinking { req["enable_thinking"] = et }
        if let re = reasoningEffort { req["reasoning_effort"] = re }
        if model == .qwen4 {
            swapLock.lock()
            let seedOn = qwenThinkSeedEnabled
            swapLock.unlock()
            req["think_seed"] = seedOn
        }
        guard let resp = tokProcess(for: model).rpc(req),
              (resp["ok"] as? Bool) == true,
              let nToks = resp["n_tokens"] as? Int else { return nil }
        let imgFile = (resp["img_file"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        let nVis = (resp["n_vis_tokens"] as? Int) ?? 0
        let startsInThink = resp["starts_in_think"] as? Bool
        return EncodeChatResult(nTokens: nToks, imgFile: imgFile, nVisTokens: nVis, startsInThink: startsInThink)
    }

    func encodeRaw(model: FrankensteinModel, prompt: String, outFile: String) -> Int? {
        let req: [String: Any] = ["op": "encode_raw", "prompt": prompt, "out_file": outFile]
        guard let resp = tokProcess(for: model).rpc(req), (resp["ok"] as? Bool) == true else { return nil }
        return resp["n_tokens"] as? Int
    }

    func parseToolCall(model: FrankensteinModel, xml: String, tools: Any?) -> (name: String, arguments: String)? {
        var req: [String: Any] = ["op": "parse_tool_call", "xml": xml]
        if let tools = tools { req["tools"] = tools }
        guard let resp = tokProcess(for: model).rpc(req), (resp["ok"] as? Bool) == true,
              let name = resp["name"] as? String,
              let args = resp["arguments"] as? String else { return nil }
        return (name, args)
    }

    // MARK: - Engine Daemon Process
    private func startEngine(model: FrankensteinModel, maxCtx: UInt32) {
        if !Self.isModelInstalled(model) {
            let expected: String
            switch model {
            case .muse15:    expected = Self.museModelDir
            case .qwen4:     expected = Self.qwenWeightsDir
            case .nemotron3: expected = Self.nemotronModelDir
            }
            NSLog("FrankensteinHUD: %@ weights not found at %@", model.shortName, expected)
            Task { @MainActor in
                self.state.isReady = false
                self.state.phase = "NO WEIGHTS"
                self.state.bootPct = 0
                self.state.bootStage = "\(model.shortName) WEIGHTS MISSING — RUN ./scripts/download_models.sh"
            }
            return
        }
        engLock.lock()
        isEngineReady = false
        isStoppingEngine = false
        lastEngineStderr = ""
        readySem = DispatchSemaphore(value: 0)
        let p = Process()
        switch model {
        case .qwen4:
            p.executableURL = URL(fileURLWithPath: Self.qwenEngineBin)
            var qArgs = [
                "--weights", Self.qwenWeightsDir,
                "--metallib", Self.qwenMetallib,
                "--daemon",
                "--fast-q4",
                "--frankenstein",   // MTP draft depth comes from the hardware profile (qwenMtpK, default 3)
                "--max-ctx", "\(maxCtx)",
                "--kv-quant", "q4",
                "--chunk-size", "1024"
            ]
            if FileManager.default.fileExists(atPath: Self.qwenSteerFile) {
                qArgs.append(contentsOf: ["--steer", Self.qwenSteerFile])
                if let a = desiredQwenSteerAlpha {
                    qArgs.append(contentsOf: ["--steer-alpha", String(format: "%.2f", a)])
                }
            }
            p.arguments = qArgs
        case .muse15:
            p.executableURL = URL(fileURLWithPath: Self.museEngineBin)
            p.arguments = [
                "--model-dir", Self.museModelDir,
                "--draft-dir", Self.museDraftDir,
                "--metallib", Self.museMetallib,
                "--daemon",
                "--frankenstein",
                "--max-ctx", "\(maxCtx)",
                "--chunk-size", "512"
            ]
        case .nemotron3:
            p.executableURL = URL(fileURLWithPath: Self.nemotronEngineBin)
            p.arguments = [
                "--weights", Self.nemotronModelDir,
                "--metallib", Self.nemotronMetallib,
                "--daemon",
                "--frankenstein",
                "--max-ctx", "\(maxCtx)",
                "--chunk-size", "512"
            ]
        }
        let env = ProcessInfo.processInfo.environment
        if env["FRANKENSTEIN_NO_ANE"] == "1" { p.arguments?.append("--no-ane") }
        if env["FRANKENSTEIN_NO_AMX"] == "1" { p.arguments?.append("--no-amx") }
        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe

        do {
            try p.run()
            self.engProc = p
            self.engIn = inPipe.fileHandleForWriting
            let outFH = outPipe.fileHandleForReading
            let errFH = errPipe.fileHandleForReading
            let errDone = DispatchSemaphore(value: 0)
            let errThr = Thread { [weak self] in
                defer { errDone.signal() }
                self?.engineStderrLoop(errFH, proc: p, model: model)
            }
            errThr.name = "FrankensteinEngineStderr-\(model.shortName)"
            errThr.qualityOfService = .utility
            errThr.start()

            let thr = Thread { [weak self] in
                self?.engineReadLoop(outFH, proc: p, model: model, errDone: errDone)
            }
            thr.name = "FrankensteinEngineReader-\(model.shortName)"
            thr.qualityOfService = .userInteractive
            self.engReaderThread = thr
            thr.start()
        } catch {
            NSLog("FrankensteinHUD: failed to launch %@ engine: %@", model.shortName, "\(error)")
            let msg = "LAUNCH FAILED (\(model.shortName)): \(error.localizedDescription)"
            Task { @MainActor in
                self.state.isReady = false
                self.state.phase = "ERROR"
                self.state.bootStage = msg
            }
            self.readySem.signal()
        }
        engLock.unlock()
    }

    private func stopEngine() {
        engLock.lock()
        isStoppingEngine = true
        if let fh = engIn {
            try? fh.write(contentsOf: Data("QUIT\n".utf8))
        }
        let proc = engProc
        engProc = nil
        engIn = nil
        isEngineReady = false
        engLock.unlock()

        if let p = proc, p.isRunning {
            // Give engine brief grace to unmap/cleanup cleanly before SIGTERM
            let deadline = Date().addingTimeInterval(2.5)
            while p.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if p.isRunning { p.terminate() }
            p.waitUntilExit()
        }
    }

    func sendCancel(reqId: String? = nil) {
        engLock.lock()
        defer { engLock.unlock() }
        if let fh = engIn {
            let line = reqId.map { "CANCEL \($0)\n" } ?? "CANCEL *\n"
            try? fh.write(contentsOf: Data(line.utf8))
        }
    }

    func sendPing() {
        engLock.lock()
        defer { engLock.unlock() }
        if let fh = engIn {
            try? fh.write(contentsOf: Data("PING\n".utf8))
        }
    }

    func setSteerAlpha(_ alpha: Double) {
        let clamped = min(5.0, max(-5.0, alpha))
        swapLock.lock()
        desiredQwenSteerAlpha = clamped
        let isQwen = (currentModel == .qwen4)
        swapLock.unlock()
        if isQwen {
            engLock.lock()
            if let fh = engIn {
                let line = String(format: "STEER %.2f\n", clamped)
                try? fh.write(contentsOf: Data(line.utf8))
            }
            engLock.unlock()
            Task { @MainActor in
                self.state.steerAlpha = clamped
            }
        }
    }

    func setThinkSeedEnabled(_ enabled: Bool) {
        swapLock.lock()
        qwenThinkSeedEnabled = enabled
        swapLock.unlock()
        Task { @MainActor in
            self.state.thinkSeedEnabled = enabled
        }
    }

    func setGritMode(seed: Bool, alpha: Double) {
        setThinkSeedEnabled(seed)
        setSteerAlpha(alpha)
    }

    private func engineStderrLoop(_ fh: FileHandle, proc: Process, model: FrankensteinModel) {
        var buf = Data()
        while true {
            let chunk = fh.availableData
            if chunk.isEmpty { break }
            buf.append(chunk)
            while let nl = buf.firstIndex(of: 0x0A) {
                let lineData = buf.subdata(in: buf.startIndex..<nl)
                buf.removeSubrange(buf.startIndex...nl)
                guard let raw = String(data: lineData, encoding: .utf8) else { continue }
                let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if line.isEmpty { continue }
                NSLog("[%@ stderr] %@", model.shortName, line)
                engLock.lock()
                if self.engProc === proc {
                    self.lastEngineStderr = line
                }
                engLock.unlock()
            }
        }
        if !buf.isEmpty, let raw = String(data: buf, encoding: .utf8) {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !line.isEmpty {
                NSLog("[%@ stderr] %@", model.shortName, line)
                engLock.lock()
                if self.engProc === proc {
                    self.lastEngineStderr = line
                }
                engLock.unlock()
            }
        }
    }

    private func engineReadLoop(_ fh: FileHandle, proc: Process, model: FrankensteinModel, errDone: DispatchSemaphore) {
        var buf = Data()
        let decoder = JSONDecoder()
        while true {
            let chunk = fh.availableData
            if chunk.isEmpty { break }
            buf.append(chunk)
            while let nl = buf.firstIndex(of: 0x0A) {
                let lineData = buf.subdata(in: buf.startIndex..<nl)
                buf.removeSubrange(buf.startIndex...nl)
                guard let line = String(data: lineData, encoding: .utf8), !line.isEmpty else { continue }
                handleEngineLine(line, decoder: decoder)
            }
        }
        // If this process exited unexpectedly (not via stopEngine), unblock waiters and surface stderr in the HUD.
        proc.waitUntilExit()
        _ = errDone.wait(timeout: .now() + 0.25)
        engLock.lock()
        let unexpected = (self.engProc === proc && !self.isStoppingEngine)
        let wasReady = self.isEngineReady
        let errSnippet = self.lastEngineStderr
        let rs = self.readySem
        if unexpected {
            self.isEngineReady = false
            self.engProc = nil
            self.engIn = nil
        }
        engLock.unlock()
        if unexpected {
            if !wasReady { rs.signal() }
            let code = proc.terminationStatus
            let detail = errSnippet.isEmpty ? "EXITED WITH STATUS \(code)" : errSnippet
            let phase = wasReady ? "CRASH" : "ERROR"
            let stage = "\(model.shortName) \(wasReady ? "EXITED" : "BOOT FAILED"): \(detail)"
            NSLog("FrankensteinHUD: %@", stage)
            Task { @MainActor in
                self.state.isReady = false
                self.state.phase = phase
                self.state.bootStage = stage
            }
        }
        activeLock.lock()
        let orphans = Array(activeReqs.values)
        activeReqs.removeAll()
        activeLock.unlock()
        for req in orphans {
            req.streamQueue.async {
                req.result = GenerationResult(reason: "error", promptTokens: 0, cachedTokens: 0, completionTokens: 0, prefillTps: 0, decodeTps: 0)
                req.doneSem.signal()
            }
        }
        updateActiveClientBanner()
    }

    private func updateActiveClientBanner() {
        activeLock.lock()
        let clients = activeReqs.values.map { $0.clientLabel }
        activeLock.unlock()
        let summary: String
        if clients.isEmpty {
            summary = "STANDBY"
        } else if clients.count == 1 {
            summary = clients[0]
        } else {
            summary = "\(clients.count) CONCURRENT AGENTS"
        }
        Task { @MainActor in
            self.state.activeClient = summary
        }
    }

    private func handleEngineLine(_ line: String, decoder: JSONDecoder) {
        if line.hasPrefix("TOK ") {
            let parts = line.split(separator: " ")
            if parts.count >= 4, let tid = UInt32(parts[2]) {
                let reqId = String(parts[1])
                let src = TokenSource(rawValue: String(parts[3])) ?? .target
                activeLock.lock()
                let req = activeReqs[reqId]
                activeLock.unlock()
                if let req = req {
                    req.streamQueue.async {
                        req.onToken(tid, src)
                    }
                }
            }
            return
        }
        if line.hasPrefix("TELEM ") {
            let jsonStr = String(line.dropFirst(6))
            if let data = jsonStr.data(using: .utf8),
               let pkt = try? decoder.decode(TelemetryPacket.self, from: data) {
                Task { @MainActor in
                    self.state.applyTelemetry(pkt)
                }
            }
            return
        }
        if line.hasPrefix("DONE ") {
            let parts = line.split(separator: " ")
            let reqId  = parts.count > 1 ? String(parts[1]) : ""
            let reason = parts.count > 2 ? String(parts[2]) : "stop"
            let pToks  = parts.count > 3 ? (Int(parts[3]) ?? 0) : 0
            let cToks  = parts.count > 4 ? (Int(parts[4]) ?? 0) : 0
            let gToks  = parts.count > 5 ? (Int(parts[5]) ?? 0) : 0
            let pfTps  = parts.count > 6 ? (Double(parts[6]) ?? 0) : 0
            let dcTps  = parts.count > 7 ? (Double(parts[7]) ?? 0) : 0
            let res = GenerationResult(reason: reason, promptTokens: pToks, cachedTokens: cToks, completionTokens: gToks, prefillTps: pfTps, decodeTps: dcTps)
            activeLock.lock()
            let req = activeReqs.removeValue(forKey: reqId)
            activeLock.unlock()
            if let req = req {
                req.streamQueue.async {
                    req.result = res
                    req.doneSem.signal()
                }
            }
            updateActiveClientBanner()
            return
        }
        if line.hasPrefix("READY ") {
            let jsonStr = String(line.dropFirst(6))
            if let data = jsonStr.data(using: .utf8),
               let pkt = try? decoder.decode(ReadyPacket.self, from: data) {
                engLock.lock()
                isEngineReady = true
                let rs = readySem
                engLock.unlock()
                rs.signal()
                Task { @MainActor in
                    self.state.applyReady(pkt)
                }
            }
            return
        }
        if line.hasPrefix("BOOT ") {
            let rest = line.dropFirst(5)
            let parts = rest.split(separator: " ", maxSplits: 1)
            let pct = parts.first.flatMap { Double($0) } ?? 10
            let msg = parts.count > 1 ? String(parts[1]).replacingOccurrences(of: "_", with: " ") : "BOOTING..."
            Task { @MainActor in
                self.state.bootPct = pct
                self.state.bootStage = msg
                self.state.phase = "BOOT"
            }
            return
        }
    }

    func runGeneration(model: FrankensteinModel,
                       reqId: String,
                       tokFile: String,
                       imgFile: String? = nil,
                       maxTokens: Int,
                       temp: Double,
                       topP: Double = 0.95,
                       topK: Int,
                       mtpK: Int = 0,  // Qwen4: 0 = engine default (hardware profile qwenMtpK)
                       clientLabel: String,
                       promptPreview: String,
                       onToken: @escaping (UInt32, TokenSource) -> Void) -> GenerationResult {
        // Hot-swap cleanly if caller requested a different model via /model!
        ensureModelActive(model)

        let safeTag = String(
            clientLabel
                .replacingOccurrences(of: " ", with: "-")
                .filter { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }
                .prefix(16)
        )
        let tagToSend = safeTag.isEmpty ? "AGENT" : safeTag

        let active = ActiveReq(reqId: reqId, clientLabel: clientLabel, onToken: onToken)
        activeLock.lock()
        activeReqs[reqId] = active
        let concurrentCount = activeReqs.count
        activeLock.unlock()
        updateActiveClientBanner()

        Task { @MainActor in
            self.state.lastPromptPreview = promptPreview
            if concurrentCount == 1 {
                self.state.recentTokens.removeAll()
            }
        }

        let specK = (model == .muse15) ? 15 : (model == .nemotron3 ? 0 : mtpK)
        let imgArg = ((model == .muse15 || model == .qwen4) && imgFile != nil) ? " \(imgFile!)" : ""
        let topPArg = (model == .qwen4) ? " top_p=\(String(format: "%.3f", topP))" : ""
        let cmd = "REQ \(reqId) \(maxTokens) \(String(format: "%.3f", temp)) \(topK) \(specK) \(tagToSend) \(tokFile)\(imgArg)\(topPArg)\n"
        engLock.lock()
        let writeOK: Bool
        if let writeFH = engIn {
            do {
                try writeFH.write(contentsOf: Data(cmd.utf8))
                writeOK = true
            } catch {
                writeOK = false
            }
        } else {
            writeOK = false
        }
        engLock.unlock()

        guard writeOK else {
            activeLock.lock()
            activeReqs.removeValue(forKey: reqId)
            activeLock.unlock()
            updateActiveClientBanner()
            return GenerationResult(reason: "error", promptTokens: 0, cachedTokens: 0, completionTokens: 0, prefillTps: 0, decodeTps: 0)
        }

        active.doneSem.wait()
        return active.result ?? GenerationResult(reason: "stop", promptTokens: 0, cachedTokens: 0, completionTokens: 0, prefillTps: 0, decodeTps: 0)
    }

    @MainActor
    func fireDemoPulse() {
        let port = state.serverPort
        let modelId = state.activeModel.rawValue
        let activeM = state.activeModel
        DispatchQueue.global(qos: .userInitiated).async {
            guard let url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions") else { return }
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue("FrankensteinHUD/DemoPulse", forHTTPHeaderField: "User-Agent")
            let hw = HardwareInfo.current
            let sysMsg: String
            switch activeM {
            case .muse15:
                sysMsg = "You are Muse Glimmer 1.5 (30B Dense + 50L ViT-G/14 Vision + 5L DFlash-2 16-token parallel speculator) running on a 6-fabric \(hw.chip) Frankenstein engine."
            case .nemotron3:
                sysMsg = "You are Nemotron-Labs Cascade-3-30B-A3B (23 Mamba-2 + 23 MoE + 6 Global NoPE Attention + 46-Model ANE SRAM fleet) running on a 6-fabric \(hw.chip) Frankenstein engine."
            case .qwen4:
                sysMsg = "You are Qwen4 running on a 6-fabric \(hw.chip) Frankenstein engine (\(hw.gpuCores)c Metal GPU, 16c ANE 44-model fleet, HW TMU LUT, \(hw.amxUnits)x AMX, \(hw.hasHardwareRT ? "HW RT-Core" : "software") BVH, Soft-FPGA bitop10, 40.96GB NVMe SSD PLE)."
            }
            let body: [String: Any] = [
                "model": modelId,
                "stream": true,
                "max_tokens": 160,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "messages": [
                    ["role": "system", "content": sysMsg],
                    ["role": "user", "content": "Give a punchy 4-bullet cyberpunk system status report describing how your silicon fabrics collaborate on this \(hw.shortChip) Mac."]
                ]
            ]
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
            let task = URLSession.shared.dataTask(with: req) { _, _, _ in }
            task.resume()
        }
    }
}
