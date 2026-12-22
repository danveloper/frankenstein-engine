import Foundation
import SwiftUI
import Darwin

enum FrankensteinModel: String, Sendable, CaseIterable {
    case qwen4     = "qwen4-35b-a3b-frankenstein"
    case muse15    = "muse-glimmer-1.5-frankenstein"
    case nemotron3 = "nemotron-cascade-3-frankenstein"

    var shortName: String {
        switch self {
        case .qwen4:     return "QWEN4"
        case .muse15:    return "MUSE 1.5"
        case .nemotron3: return "CASCADE 3"
        }
    }

    var hudBanner: String {
        switch self {
        case .qwen4:     return "QWEN4-35B-A3B • 27L ViT • 44-ANE FLEET"
        case .muse15:    return "MUSE GLIMMER 1.5 • 52L+ViT+DFLASH2"
        case .nemotron3: return "NEMOTRON CASCADE-3 30B-A3B • 23M+23E+6A • 46-ANE"
        }
    }

    static func resolve(_ modelStr: String) -> FrankensteinModel {
        let low = modelStr.lowercased()
        if low.contains("nemotron") || low.contains("cascade") {
            return .nemotron3
        }
        if low.contains("muse") || low.contains("glimmer") || low.contains("wonder") {
            return .muse15
        }
        return .qwen4
    }
}

enum TokenSource: String, Sendable {
    case prefill = "P"
    case mtpAccepted = "M"
    case target = "T"
    case thinking = "K"
    case toolCall = "X"
}

struct TokenPill: Identifiable, Sendable {
    let id: UUID = UUID()
    let text: String
    let source: TokenSource
}

struct SlotStatus: Decodable, Identifiable, Sendable {
    let id: Int
    let state: String
    let client: String
    let pos: UInt32
    let cached: Int
    let prompt: Int
    let gen: Int
    let tps: Double
}

struct TelemetryPacket: Decodable, Sendable {
    let phase: String
    let gpu_util: Double
    let gpu_ms: Double
    let gpu_bw_gbs: Double
    let ane_util: Double
    let ane_models: Int
    let ane_evals: UInt64
    let ane_evals_sec: Double
    let ane_tflops: Double
    let ane_job: String
    let tmu_util: Double
    let tmu_gops: Double
    let amx_util: Double
    let amx_calls: UInt64
    let amx_gflops: Double
    let rt_util: Double?
    let rt_queries: UInt64
    let rt_rays_sec: Double?
    let rt_bvh_mb: Double
    let rt_bvh_blocks: UInt32
    let fpga_util: Double?
    let fpga_tbitops: Double?
    let fpga_gates: UInt64
    let prefill_tps: Double
    let prefill_raw_tps: Double?
    let decode_tps: Double
    let mtp_accept_pct: Double
    let mtp_tok_per_step: Double
    let mtp_k: Int?
    let mtp_accepted: UInt64
    let mtp_drafted: UInt64
    let ctx_pos: UInt32
    let ctx_max: UInt32
    let mem_engine_gb: Double
    let mem_kv_gb: Double
    let ssd_offload_gb: Double
    let ssd_reads: UInt64
    let ssd_reads_sec: Double
    let ssd_mb_read: Double
    let ssd_wait_us: Double
    let req_count: UInt64
    let total_tokens_gen: UInt64
    let active_slots: Int?
    let max_slots: Int?
    let cache_hit_pct: Double?
    let cached_tokens_total: UInt64?
    let steer_ready: Bool?
    let steer_alpha: Double?
    let slots: [SlotStatus]?
}

struct ReadyPacket: Decodable, Sendable {
    let max_ctx: UInt32
    let max_slots: Int?
    let kv_quant: String
    let ane_models: Int
    let mem_engine_gb: Double
    let mem_kv_gb: Double
    let ssd_offload_gb: Double
    let fpga_peak_tbitops: Double
    // Hardware profile chosen by the engine (engines/common/hw_profile.h); absent on older engines.
    let hw_chip: String?
    let hw_profile: String?
    let gpu_cores: Int?
    let tensor_ops: Bool?
    let amx: Bool?
    let steer_ready: Bool?
    let steer_alpha: Double?
}

@MainActor
final class FrankensteinState: ObservableObject {
    // Lifecycle
    @Published var isReady: Bool = false
    @Published var activeModel: FrankensteinModel = .muse15
    let chipName: String = {
        var size: Int = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        if size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0) == 0 {
                let raw = String(cString: buf)
                    .replacingOccurrences(of: "Apple ", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .uppercased()
                if !raw.isEmpty { return raw }
            }
        }
        return "APPLE SILICON"
    }()
    let hw = HardwareInfo.current
    @Published var hwProfile: String = "auto"
    @Published var engineAmx: Bool = true
    @Published var engineTensorOps: Bool = false
    @Published var bootPct: Double = 0
    @Published var bootStage: String = "INITIALIZING SILICON FABRICS..."
    @Published var phase: String = "BOOT"
    @Published var serverPort: Int = 8420
    @Published var serverRunning: Bool = false
    @Published var contextPreset: UInt32 = 262144
    @Published var activeClient: String = "STANDBY"
    @Published var copiedEndpoint: Bool = false
    @Published var statsResetFlash: Bool = false
    @Published var steerReady: Bool = false
    @Published var steerAlpha: Double = 0.0
    @Published var thinkSeedEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["FRANKENSTEIN_THINK_SEED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return !(raw == "0" || raw == "false" || raw == "off" || raw == "none")
    }()

    // Window UX
    @Published var alwaysOnTop: Bool = true
    @Published var miniMode: Bool = false

    // Hero speedometers
    @Published var prefillTps: Double = 0
    @Published var prefillRawTps: Double = 0
    @Published var peakPrefillTps: Double = 0
    @Published var decodeTps: Double = 0
    @Published var peakDecodeTps: Double = 0
    @Published var mtpAcceptPct: Double = 0
    @Published var mtpTokPerStep: Double = 1.0
    @Published var mtpK: Int = 2
    @Published var mtpAccepted: UInt64 = 0
    @Published var mtpDrafted: UInt64 = 0

    // Sparkline histories (60 points)
    @Published var prefillHistory: [Double] = Array(repeating: 0, count: 48)
    @Published var decodeHistory: [Double] = Array(repeating: 0, count: 48)
    @Published var gpuHistory: [Double] = Array(repeating: 0, count: 48)
    @Published var aneHistory: [Double] = Array(repeating: 0, count: 48)

    // 7 Real Silicon Fabrics
    @Published var gpuUtil: Double = 0
    @Published var gpuMs: Double = 0
    @Published var gpuBwGbs: Double = 0

    @Published var aneUtil: Double = 0
    @Published var aneModels: Int = 44
    @Published var aneEvals: UInt64 = 0
    @Published var aneEvalsSec: Double = 0
    @Published var aneTflops: Double = 0
    @Published var aneJob: String = "STANDBY"

    @Published var tmuUtil: Double = 0
    @Published var tmuGops: Double = 0

    @Published var amxUtil: Double = 0
    @Published var amxCalls: UInt64 = 0
    @Published var amxGflops: Double = 0

    @Published var rtUtil: Double?
    @Published var rtQueries: UInt64 = 0
    @Published var rtRaysSec: Double = 0
    @Published var rtBvhMb: Double = 0
    @Published var rtBvhBlocks: UInt32 = 0

    @Published var fpgaUtil: Double?
    @Published var fpgaTBitOps: Double = 0
    @Published var fpgaPeakTBitOps: Double = 0
    @Published var fpgaGates: UInt64 = 0

    @Published var ssdOffloadGb: Double = 40.96
    @Published var ssdReads: UInt64 = 0
    @Published var ssdReadsSec: Double = 0
    @Published var ssdMbRead: Double = 0
    @Published var ssdWaitUs: Double = 0

    // Memory & Context
    @Published var totalRamGb: Double = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
    @Published var sysUsedRamGb: Double = 0
    @Published var memEngineGb: Double = 0
    @Published var memKvGb: Double = 0
    @Published var ctxPos: UInt32 = 0
    @Published var ctxMax: UInt32 = 262144
    @Published var kvQuant: String = "q4_0"

    // Counters, multi-agent slots & live token ribbon
    @Published var reqCount: UInt64 = 0
    @Published var totalTokensGen: UInt64 = 0
    @Published var activeSlots: Int = 0
    @Published var maxSlots: Int = 4
    @Published var cacheHitPct: Double = 0
    @Published var cachedTokensTotal: UInt64 = 0
    @Published var slots: [SlotStatus] = (0..<4).map {
        SlotStatus(id: $0, state: "EMPTY", client: "", pos: 0, cached: 0, prompt: 0, gen: 0, tps: 0)
    }
    @Published var recentTokens: [TokenPill] = []
    @Published var lastPromptPreview: String = "Awaiting OpenAI request from pi-dot-dev or curl..."

    private final class TokenRingBox: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [(String, TokenSource)] = []
        func push(_ text: String, _ source: TokenSource) {
            lock.lock()
            items.append((text, source))
            if items.count > 64 { items.removeFirst(items.count - 64) }
            lock.unlock()
        }
        func drain() -> [(String, TokenSource)] {
            lock.lock()
            let out = items
            items.removeAll(keepingCapacity: true)
            lock.unlock()
            return out
        }
    }

    private var decayTimer: Timer?
    private var lastActiveAt: Date = .distantPast
    private let pendingTokBox = TokenRingBox()

    // Cumulative counter snapshots & reset baselines (works live across both Qwen4 & Muse without engine restart!)
    private var rawAneEvals: UInt64 = 0
    private var rawAmxCalls: UInt64 = 0
    private var rawRtQueries: UInt64 = 0
    private var rawFpgaGates: UInt64 = 0
    private var rawMtpAccepted: UInt64 = 0
    private var rawMtpDrafted: UInt64 = 0
    private var rawSsdReads: UInt64 = 0
    private var rawSsdMbRead: Double = 0
    private var rawReqCount: UInt64 = 0
    private var rawTotalTokensGen: UInt64 = 0
    private var rawCachedTokensTotal: UInt64 = 0

    private var baseAneEvals: UInt64 = 0
    private var baseAmxCalls: UInt64 = 0
    private var baseRtQueries: UInt64 = 0
    private var baseFpgaGates: UInt64 = 0
    private var baseMtpAccepted: UInt64 = 0
    private var baseMtpDrafted: UInt64 = 0
    private var baseSsdReads: UInt64 = 0
    private var baseSsdMbRead: Double = 0
    private var baseReqCount: UInt64 = 0
    private var baseTotalTokensGen: UInt64 = 0
    private var baseCachedTokensTotal: UInt64 = 0
    private var statsWereReset: Bool = false
    private var sawPrefillSinceReset: Bool = true
    private var sawDecodeSinceReset: Bool = true
    private var resetSnapshotPrefillTps: Double = -1
    private var resetSnapshotDecodeTps: Double = -1

    var endpointURL: String { "http://127.0.0.1:\(serverPort)/v1" }

    init() {
        pollSystemMemory()
        decayTimer = Timer.scheduledTimer(withTimeInterval: 0.125, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.tickVisuals()
            }
        }
    }

    func clearResetBaselines() {
        rawAneEvals = 0; rawAmxCalls = 0; rawRtQueries = 0; rawFpgaGates = 0
        rawMtpAccepted = 0; rawMtpDrafted = 0; rawSsdReads = 0; rawSsdMbRead = 0
        rawReqCount = 0; rawTotalTokensGen = 0; rawCachedTokensTotal = 0
        baseAneEvals = 0; baseAmxCalls = 0; baseRtQueries = 0; baseFpgaGates = 0
        baseMtpAccepted = 0; baseMtpDrafted = 0; baseSsdReads = 0; baseSsdMbRead = 0
        baseReqCount = 0; baseTotalTokensGen = 0; baseCachedTokensTotal = 0
        statsWereReset = false
        sawPrefillSinceReset = true
        sawDecodeSinceReset = true
        resetSnapshotPrefillTps = -1
        resetSnapshotDecodeTps = -1
    }

    func resetStats() {
        baseAneEvals = rawAneEvals
        baseAmxCalls = rawAmxCalls
        baseRtQueries = rawRtQueries
        baseFpgaGates = rawFpgaGates
        baseMtpAccepted = rawMtpAccepted
        baseMtpDrafted = rawMtpDrafted
        baseSsdReads = rawSsdReads
        baseSsdMbRead = rawSsdMbRead
        baseReqCount = rawReqCount
        baseTotalTokensGen = rawTotalTokensGen
        baseCachedTokensTotal = rawCachedTokensTotal
        statsWereReset = true
        sawPrefillSinceReset = false
        sawDecodeSinceReset = false
        resetSnapshotPrefillTps = prefillTps
        resetSnapshotDecodeTps = decodeTps

        prefillTps = 0
        prefillRawTps = 0
        peakPrefillTps = 0
        decodeTps = 0
        peakDecodeTps = 0
        mtpAcceptPct = 0
        mtpTokPerStep = 1.0
        mtpAccepted = 0
        mtpDrafted = 0

        prefillHistory = Array(repeating: 0, count: 48)
        decodeHistory = Array(repeating: 0, count: 48)
        gpuHistory = Array(repeating: 0, count: 48)
        aneHistory = Array(repeating: 0, count: 48)

        aneEvals = 0
        amxCalls = 0
        rtQueries = 0
        fpgaGates = 0
        fpgaPeakTBitOps = 0
        ssdReads = 0
        ssdMbRead = 0
        reqCount = 0
        totalTokensGen = 0
        cachedTokensTotal = 0
        cacheHitPct = 0

        if phase == "IDLE" {
            gpuUtil = 0; gpuMs = 0; gpuBwGbs = 0
            aneUtil = 0; aneEvalsSec = 0; aneTflops = 0; aneJob = "STANDBY"
            tmuUtil = 0; tmuGops = 0
            amxUtil = 0; amxGflops = 0
            rtUtil = nil; rtRaysSec = 0
            fpgaUtil = nil; fpgaTBitOps = 0
            ssdReadsSec = 0; ssdWaitUs = 0
            lastPromptPreview = "Stats reset — awaiting OpenAI request from pi-dot-dev or curl..."
        }
        _ = pendingTokBox.drain()
        recentTokens.removeAll(keepingCapacity: true)

        statsResetFlash = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) { [weak self] in
            self?.statsResetFlash = false
        }
    }

    private func deltaU64(_ raw: UInt64, base: inout UInt64) -> UInt64 {
        if raw < base { base = 0 }
        return raw - base
    }

    func applyReady(_ r: ReadyPacket) {
        clearResetBaselines()
        isReady = true
        bootPct = 100
        bootStage = "ONLINE // 6-FABRIC OVERDRIVE"
        phase = "IDLE"
        ctxMax = r.max_ctx
        if let ms = r.max_slots, ms > 0 {
            maxSlots = ms
            slots = (0..<ms).map {
                SlotStatus(id: $0, state: "EMPTY", client: "", pos: 0, cached: 0, prompt: 0, gen: 0, tps: 0)
            }
        }
        kvQuant = r.kv_quant
        aneModels = r.ane_models
        if let p = r.hw_profile, !p.isEmpty { hwProfile = p }
        engineAmx = r.amx ?? true
        engineTensorOps = r.tensor_ops ?? false
        memEngineGb = r.mem_engine_gb
        memKvGb = r.mem_kv_gb
        ssdOffloadGb = r.ssd_offload_gb
        fpgaPeakTBitOps = max(fpgaPeakTBitOps, r.fpga_peak_tbitops)
        steerReady = r.steer_ready ?? false
        steerAlpha = r.steer_alpha ?? 0.0
    }

    func applyTelemetry(_ t: TelemetryPacket) {
        phase = t.phase
        if t.phase != "IDLE" && t.phase != "BOOT" {
            lastActiveAt = Date()
        }
        rawAneEvals = t.ane_evals
        rawAmxCalls = t.amx_calls
        rawRtQueries = t.rt_queries
        rawFpgaGates = t.fpga_gates
        rawMtpAccepted = t.mtp_accepted
        rawMtpDrafted = t.mtp_drafted
        rawSsdReads = t.ssd_reads
        rawSsdMbRead = t.ssd_mb_read
        rawReqCount = t.req_count
        rawTotalTokensGen = t.total_tokens_gen
        if let ct = t.cached_tokens_total { rawCachedTokensTotal = ct }

        gpuUtil = t.gpu_util
        gpuMs = t.gpu_ms
        gpuBwGbs = t.gpu_bw_gbs

        aneUtil = t.ane_util
        aneModels = t.ane_models
        aneEvals = deltaU64(t.ane_evals, base: &baseAneEvals)
        aneEvalsSec = t.ane_evals_sec
        aneTflops = t.ane_tflops
        aneJob = t.ane_job

        tmuUtil = t.tmu_util
        tmuGops = t.tmu_gops

        amxUtil = t.amx_util
        amxCalls = deltaU64(t.amx_calls, base: &baseAmxCalls)
        amxGflops = t.amx_gflops

        rtUtil = t.rt_util
        rtQueries = deltaU64(t.rt_queries, base: &baseRtQueries)
        rtRaysSec = t.rt_rays_sec ?? 0
        rtBvhMb = t.rt_bvh_mb
        rtBvhBlocks = t.rt_bvh_blocks

        fpgaUtil = t.fpga_util
        fpgaTBitOps = t.fpga_tbitops ?? 0
        fpgaPeakTBitOps = max(fpgaPeakTBitOps, fpgaTBitOps)
        fpgaGates = deltaU64(t.fpga_gates, base: &baseFpgaGates)

        if t.phase == "PREFILL" || (t.prefill_tps > 0 && abs(t.prefill_tps - resetSnapshotPrefillTps) > 1e-4) {
            sawPrefillSinceReset = true
        }
        if sawPrefillSinceReset && t.prefill_tps > 0 {
            prefillTps = t.prefill_tps
            peakPrefillTps = max(peakPrefillTps, t.prefill_tps)
        }
        if sawPrefillSinceReset, let rawPf = t.prefill_raw_tps, rawPf > 0 {
            prefillRawTps = rawPf
        }

        if t.phase == "DECODE" || t.phase == "FUSED" || (t.decode_tps > 0 && abs(t.decode_tps - resetSnapshotDecodeTps) > 1e-4) {
            sawDecodeSinceReset = true
        }
        if sawDecodeSinceReset && t.decode_tps > 0 {
            decodeTps = t.decode_tps
            peakDecodeTps = max(peakDecodeTps, t.decode_tps)
        }

        if let mk = t.mtp_k, mk > 0 { mtpK = mk }
        let dAcc = deltaU64(t.mtp_accepted, base: &baseMtpAccepted)
        let dDrf = deltaU64(t.mtp_drafted, base: &baseMtpDrafted)
        mtpAccepted = dAcc
        mtpDrafted = dDrf
        if statsWereReset {
            if dDrf > 0 {
                mtpAcceptPct = 100.0 * Double(dAcc) / Double(dDrf)
                let kSteps = max(1.0, Double(dDrf) / Double(max(1, mtpK)))
                mtpTokPerStep = 1.0 + Double(dAcc) / kSteps
            } else {
                mtpAcceptPct = 0.0
                mtpTokPerStep = 1.0
            }
        } else {
            mtpAcceptPct = t.mtp_accept_pct
            mtpTokPerStep = t.mtp_tok_per_step
        }

        ctxPos = t.ctx_pos
        ctxMax = t.ctx_max
        memEngineGb = t.mem_engine_gb
        memKvGb = t.mem_kv_gb
        ssdOffloadGb = t.ssd_offload_gb
        ssdReads = deltaU64(t.ssd_reads, base: &baseSsdReads)
        ssdReadsSec = t.ssd_reads_sec
        if t.ssd_mb_read < baseSsdMbRead { baseSsdMbRead = 0 }
        ssdMbRead = t.ssd_mb_read - baseSsdMbRead
        ssdWaitUs = t.ssd_wait_us
        reqCount = deltaU64(t.req_count, base: &baseReqCount)
        totalTokensGen = deltaU64(t.total_tokens_gen, base: &baseTotalTokensGen)
        if let a = t.active_slots { activeSlots = a }
        if let m = t.max_slots, m > 0 { maxSlots = m }
        if let ct = t.cached_tokens_total {
            cachedTokensTotal = deltaU64(ct, base: &baseCachedTokensTotal)
        }
        if let ch = t.cache_hit_pct {
            if !statsWereReset || reqCount > 0 {
                cacheHitPct = ch
            }
        }
        if let sl = t.slots, !sl.isEmpty { slots = sl }
        if let sr = t.steer_ready { steerReady = sr }
        if let sa = t.steer_alpha { steerAlpha = sa }

        if t.phase == "PREFILL" {
            push(&prefillHistory, t.prefill_tps)
            push(&gpuHistory, t.gpu_util)
            push(&aneHistory, t.ane_util)
        } else if t.phase == "DECODE" || t.phase == "FUSED" {
            push(&decodeHistory, t.decode_tps)
            push(&gpuHistory, t.gpu_util)
            push(&aneHistory, t.ane_util)
        }
    }

    // Thread-safe, zero-MainActor-hop token enqueue (flushed at 8 Hz in tickVisuals -> drops HUD CPU from 83% to <5%!)
    nonisolated func enqueueToken(text: String, source: TokenSource) {
        let clean = text.replacingOccurrences(of: "\n", with: "↵").replacingOccurrences(of: "\t", with: "⇥")
        guard !clean.isEmpty else { return }
        pendingTokBox.push(clean, source)
    }

    func appendToken(text: String, source: TokenSource) {
        let clean = text.replacingOccurrences(of: "\n", with: "↵").replacingOccurrences(of: "\t", with: "⇥")
        guard !clean.isEmpty else { return }
        recentTokens.append(TokenPill(text: clean, source: source))
        if recentTokens.count > 42 {
            recentTokens.removeFirst(recentTokens.count - 42)
        }
    }

    func telemetryJSON() -> String {
        let dict: [String: Any] = [
            "ready": isReady,
            "phase": phase,
            "model": activeModel.rawValue,
            "gpu_util": gpuUtil,
            "gpu_bw_gbs": gpuBwGbs,
            "ane_util": aneUtil,
            "ane_models": aneModels,
            "ane_evals": aneEvals,
            "ane_tflops": aneTflops,
            "tmu_util": tmuUtil,
            "tmu_gops": tmuGops,
            "amx_util": amxUtil,
            "amx_calls": amxCalls,
            "rt_util": rtUtil as Any? ?? NSNull(),
            "rt_queries": rtQueries,
            "rt_bvh_mb": rtBvhMb,
            "fpga_util": fpgaUtil as Any? ?? NSNull(),
            "fpga_tbitops": fpgaUtil == nil ? NSNull() as Any : fpgaTBitOps,
            "fpga_gates": fpgaGates,
            "prefill_tps": prefillTps,
            "prefill_raw_tps": prefillRawTps,
            "decode_tps": decodeTps,
            "mtp_accept_pct": mtpAcceptPct,
            "mtp_tok_per_step": mtpTokPerStep,
            "mtp_k": mtpK,
            "ctx_pos": ctxPos,
            "ctx_max": ctxMax,
            "mem_engine_gb": memEngineGb,
            "mem_kv_gb": memKvGb,
            "ssd_offload_gb": ssdOffloadGb,
            "ssd_reads": ssdReads,
            "ssd_mb_read": ssdMbRead,
            "ssd_wait_us": ssdWaitUs,
            "req_count": reqCount,
            "total_tokens_gen": totalTokensGen,
            "active_slots": activeSlots,
            "max_slots": maxSlots,
            "cache_hit_pct": cacheHitPct,
            "cached_tokens_total": cachedTokensTotal,
            "steer_ready": steerReady,
            "steer_alpha": steerAlpha,
            "think_seed": thinkSeedEnabled,
            "slots": slots.map { s -> [String: Any] in
                [
                    "id": s.id,
                    "state": s.state,
                    "client": s.client,
                    "pos": s.pos,
                    "cached": s.cached,
                    "prompt": s.prompt,
                    "gen": s.gen,
                    "tps": s.tps
                ]
            }
        ]
        if let data = try? JSONSerialization.data(withJSONObject: dict, options: []),
           let str = String(data: data, encoding: .utf8) {
            return str
        }
        return "{}"
    }

    private func push(_ arr: inout [Double], _ v: Double) {
        arr.append(v)
        if arr.count > 48 { arr.removeFirst(arr.count - 48) }
    }

    private var tickCount = 0
    private func tickVisuals() {
        tickCount += 1
        // Flush batched token ribbon at 8 Hz (smooth visual stream, zero 150 Hz SwiftUI layout thrashing!)
        let batch = pendingTokBox.drain()
        if !batch.isEmpty {
            for (txt, src) in batch {
                recentTokens.append(TokenPill(text: txt, source: src))
            }
            if recentTokens.count > 42 {
                recentTokens.removeFirst(recentTokens.count - 42)
            }
        }
        if tickCount % 8 == 0 {
            pollSystemMemory()
        }
        // Smooth decay of utilization gauges when truly IDLE for >0.6s
        if phase == "IDLE" && Date().timeIntervalSince(lastActiveAt) > 0.6 {
            gpuUtil *= 0.65; if gpuUtil < 0.5 { gpuUtil = 0; gpuBwGbs = 0 }
            aneUtil *= 0.65; if aneUtil < 0.5 { aneUtil = 0; aneEvalsSec = 0; aneTflops = 0; aneJob = "STANDBY" }
            tmuUtil *= 0.65; if tmuUtil < 0.5 { tmuUtil = 0; tmuGops = 0 }
            amxUtil *= 0.65; if amxUtil < 0.5 { amxUtil = 0; amxGflops = 0 }
            if let util = rtUtil {
                rtUtil = util < 0.5 ? 0 : util * 0.65
                if util < 0.5 { rtRaysSec = 0 }
            }
            if let util = fpgaUtil {
                fpgaUtil = util < 0.5 ? 0 : util * 0.65
                if util < 0.5 { fpgaTBitOps = 0 }
            }
            ssdReadsSec *= 0.65; if ssdReadsSec < 1.0 { ssdReadsSec = 0 }
            if tickCount % 4 == 0 {
                push(&gpuHistory, gpuUtil)
                push(&aneHistory, aneUtil)
            }
        }
    }

    private func pollSystemMemory() {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        let res = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        if res == KERN_SUCCESS {
            let page = Double(vm_kernel_page_size)
            let usedPages = Double(stats.active_count) + Double(stats.wire_count) + Double(stats.compressor_page_count)
            sysUsedRamGb = (usedPages * page) / (1024.0 * 1024.0 * 1024.0)
        }
    }
}
