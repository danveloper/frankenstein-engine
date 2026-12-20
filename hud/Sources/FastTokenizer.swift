import Foundation

/// Lock-free, O(1)-per-token native Swift byte decoder for Qwen4's tiktoken vocabulary.
/// Eliminates all Python IPC and tokLock contention during multi-session streaming.
final class FastQwen4Decoder: @unchecked Sendable {
    private let vocab: [[UInt8]]

    init(weightsDir: String) {
        var table = Array<[UInt8]>(repeating: [], count: 248320)
        let modelPath = "\(weightsDir)/tiktoken.model"
        if let raw = try? Data(contentsOf: URL(fileURLWithPath: modelPath)) {
            raw.withUnsafeBytes { buf in
                guard let ptr = buf.bindMemory(to: UInt8.self).baseAddress else { return }
                let len = buf.count
                var i = 0
                while i < len {
                    var lineEnd = i
                    while lineEnd < len && ptr[lineEnd] != 0x0A { lineEnd += 1 }
                    var trimmedEnd = lineEnd
                    if trimmedEnd > i && ptr[trimmedEnd - 1] == 0x0D { trimmedEnd -= 1 }
                    // Find space separating base64 token and integer rank
                    var sp = i
                    while sp < trimmedEnd && ptr[sp] != 0x20 { sp += 1 }
                    if sp > i && sp + 1 < trimmedEnd {
                        // Parse decimal token id directly from ASCII bytes
                        var tid = 0
                        var ok = true
                        var p = sp + 1
                        while p < trimmedEnd {
                            let c = ptr[p]
                            if c >= 0x30 && c <= 0x39 {
                                tid = tid * 10 + Int(c - 0x30)
                            } else {
                                ok = false
                                break
                            }
                            p += 1
                        }
                        if ok && tid >= 0 && tid < table.count {
                            let b64Data = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: ptr + i), count: sp - i, deallocator: .none)
                            if let decoded = Data(base64Encoded: b64Data) {
                                table[tid] = [UInt8](decoded)
                            }
                        }
                    }
                    i = lineEnd + 1
                }
            }
        }

        // Load special / added tokens from tokenizer_config.json (248044..248319)
        let cfgPath = "\(weightsDir)/tokenizer_config.json"
        if let cfgData = try? Data(contentsOf: URL(fileURLWithPath: cfgPath)),
           let obj = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any],
           let added = obj["added_tokens_decoder"] as? [String: [String: Any]] {
            for (k, v) in added {
                if let tid = Int(k), tid >= 0 && tid < table.count, let content = v["content"] as? String {
                    table[tid] = Array(content.utf8)
                }
            }
        }
        self.vocab = table
    }

    @inline(__always)
    func bytes(for tid: UInt32) -> [UInt8] {
        let idx = Int(tid)
        if idx >= 0 && idx < vocab.count {
            return vocab[idx]
        }
        return []
    }

    func decodeAll(_ ids: [UInt32]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for tid in ids {
            bytes.append(contentsOf: self.bytes(for: tid))
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

/// Lock-free, O(1)-per-token native Swift ByteLevel BPE decoder for Muse Glimmer 1.5 & Nemotron Cascade-3 (`tokenizer.json`).
final class FastMuseDecoder: @unchecked Sendable {
    private let vocab: [[UInt8]]

    init(modelDir: String, vocabSize: Int = 202048) {
        var table = Array<[UInt8]>(repeating: [], count: vocabSize)

        // Standard GPT-2 / HF ByteLevel unicode-scalar -> raw byte inverse map
        var charToByte: [UInt32: UInt8] = [:]
        var bs: [UInt8] = []
        for b in UInt8(33)...UInt8(126) { bs.append(b) }
        for b in UInt8(161)...UInt8(172) { bs.append(b) }
        for b in UInt8(174)...UInt8(255) { bs.append(b) }
        var cs: [UInt32] = bs.map { UInt32($0) }
        var n: UInt32 = 0
        for b in 0..<256 {
            let ub = UInt8(b)
            if !bs.contains(ub) {
                bs.append(ub)
                cs.append(256 + n)
                n += 1
            }
        }
        for i in 0..<bs.count {
            charToByte[cs[i]] = bs[i]
        }

        let tokPath = "\(modelDir)/tokenizer.json"
        if let raw = try? Data(contentsOf: URL(fileURLWithPath: tokPath)),
           let root = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any] {
            if let model = root["model"] as? [String: Any],
               let vdict = model["vocab"] as? [String: Int] {
                for (tokStr, tid) in vdict {
                    guard tid >= 0 && tid < table.count else { continue }
                    var outBytes: [UInt8] = []
                    outBytes.reserveCapacity(tokStr.unicodeScalars.count)
                    for sc in tokStr.unicodeScalars {
                        if let b = charToByte[sc.value] {
                            outBytes.append(b)
                        } else {
                            outBytes.append(contentsOf: String(sc).utf8)
                        }
                    }
                    table[tid] = outBytes
                }
            }
            if let added = root["added_tokens"] as? [[String: Any]] {
                for item in added {
                    if let tid = item["id"] as? Int, tid >= 0 && tid < table.count,
                       let content = item["content"] as? String {
                        table[tid] = Array(content.utf8)
                    }
                }
            }
        }
        self.vocab = table
    }

    @inline(__always)
    func bytes(for tid: UInt32) -> [UInt8] {
        let idx = Int(tid)
        if idx >= 0 && idx < vocab.count {
            return vocab[idx]
        }
        return []
    }

    func decodeAll(_ ids: [UInt32]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for tid in ids {
            bytes.append(contentsOf: self.bytes(for: tid))
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

/// Strictly O(1)-per-token incremental UTF-8 stream decoder.
/// Holds at most 0..3 trailing incomplete UTF-8 lead/continuation bytes between tokens.
struct StreamingUTF8Decoder {
    private var buf: [UInt8] = []

    mutating func push(_ bytes: [UInt8]) -> String {
        guard !bytes.isEmpty else { return "" }
        buf.append(contentsOf: bytes)
        let n = buf.count
        var validEnd = n

        // Inspect at most the last 3 bytes to see if buf ends mid-multibyte UTF-8 char
        let maxLookback = min(3, n)
        for k in 1...maxLookback {
            let b = buf[n - k]
            if (b & 0xC0) == 0x80 {
                continue // continuation byte
            }
            if b < 0x80 {
                validEnd = n // complete ASCII
            } else if b >= 0xC2 && b <= 0xDF {
                validEnd = (k < 2) ? (n - k) : n
            } else if b >= 0xE0 && b <= 0xEF {
                validEnd = (k < 3) ? (n - k) : n
            } else if b >= 0xF0 && b <= 0xF4 {
                validEnd = (k < 4) ? (n - k) : n
            } else {
                validEnd = n // invalid UTF-8 byte -> emit immediately with replacement
            }
            break
        }

        guard validEnd > 0 else { return "" }
        let out = String(decoding: buf[0..<validEnd], as: UTF8.self)
        if validEnd == n {
            buf.removeAll(keepingCapacity: true)
        } else {
            buf.removeFirst(validEnd)
        }
        return out
    }

    mutating func flush() -> String {
        guard !buf.isEmpty else { return "" }
        let out = String(decoding: buf, as: UTF8.self)
        buf.removeAll(keepingCapacity: false)
        return out
    }
}
