import Foundation
import IOKit
import Metal

/// Detected Apple Silicon facts used for HUD labels and the /health fabric list.
/// The engines do their own detection (engines/common/hw_profile.h) and report the
/// tuning profile they picked in their READY packet.
struct HardwareInfo: Sendable {
    let chip: String          // "Apple M5 Pro"
    let gpuCores: Int         // 20
    let gpuFamily: Int        // 10 = M5 (Metal 4 tensor ops on GPU Neural Accelerators)
    let amxUnits: Int         // one AMX coprocessor per big-core cluster
    let hasHardwareRT: Bool   // hardware ray tracing (Apple9 / M3 and newer)

    var shortChip: String {
        chip.replacingOccurrences(of: "Apple ", with: "").trimmingCharacters(in: .whitespaces)
    }
    var hasTensorOps: Bool { gpuFamily >= 10 }

    static let current: HardwareInfo = detect()

    private static func sysctlString(_ key: String) -> String {
        var size = 0
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, size > 1 else { return "" }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(key, &buf, &size, nil, 0) == 0 else { return "" }
        return String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func sysctlInt(_ key: String) -> Int {
        var v: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(key, &v, &size, nil, 0) == 0 else { return 0 }
        return Int(v)
    }

    private static func gpuCoreCount() -> Int {
        var iter: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &iter) == KERN_SUCCESS else { return 0 }
        defer { IOObjectRelease(iter) }
        var cores = 0
        var svc = IOIteratorNext(iter)
        while svc != 0 {
            if let v = IORegistryEntryCreateCFProperty(svc, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? NSNumber {
                cores = v.intValue
            }
            IOObjectRelease(svc)
            if cores > 0 { break }
            svc = IOIteratorNext(iter)
        }
        return cores
    }

    private static func detect() -> HardwareInfo {
        var chip = sysctlString("machdep.cpu.brand_string")
        if chip.isEmpty { chip = "Apple Silicon" }

        var clusters = 0
        let levels = sysctlInt("hw.nperflevels")
        for i in 0..<max(levels, 0) {
            let name = sysctlString("hw.perflevel\(i).name")
            if name == "Efficiency" { continue }
            let cores = sysctlInt("hw.perflevel\(i).physicalcpu")
            let perL2 = max(sysctlInt("hw.perflevel\(i).cpusperl2"), 1)
            clusters += (cores + perL2 - 1) / perL2
        }

        var family = 0
        if let dev = MTLCreateSystemDefaultDevice() {
            for f in stride(from: 12, through: 1, by: -1) {
                if let fam = MTLGPUFamily(rawValue: MTLGPUFamily.apple1.rawValue + f - 1), dev.supportsFamily(fam) {
                    family = f
                    break
                }
            }
        }

        return HardwareInfo(chip: chip,
                            gpuCores: gpuCoreCount(),
                            gpuFamily: family,
                            amxUnits: max(clusters, 1),
                            hasHardwareRT: family >= 9)
    }

    /// Fabric list for GET /health.
    func fabrics(model: FrankensteinModel, profile: String, ane: Bool, amx: Bool = true, tensorOps: Bool? = nil) -> [String] {
        let gpu = "\(gpuCores)c-Metal-GPU" + ((tensorOps ?? hasTensorOps) ? "+NeuralAccel" : "")
        let rt = hasHardwareRT ? "HW-RT-Core-BVH" : "SW-BVH"
        switch model {
        case .muse15:
            var f = [gpu + "-FQ4"]
            if ane { f.append("16c-ANE-Static-Fleet") }
            if amx { f.append("\(amxUnits)x-AMX-FMA16") }
            f += ["Quest-SoftFPGA-Sparse8K", "Cross-Slot-KV-Blit", "50L-ViT-G14-Vision", "5L-DFlash2-B16", "HW-TMU-LUT", "profile:\(profile)"]
            return f
        case .nemotron3:
            var f = [gpu + "-oQ4e", "23L-Mamba2-SSM", "23L-MoE-128E-Top6", "6L-NoPE-FP16-KV-1M", "HW-TMU-LUT"]
            if ane { f.append("16c-ANE-46-SRAM-Fleet") }
            if amx { f.append("\(amxUnits)x-CPU-AMX") }
            f += ["Soft-FPGA-bitop10", rt, "NVMe-DiskKV", "profile:\(profile)"]
            return f
        case .qwen4:
            var f = [gpu, "27L-ViT-Vision", "HW-TMU-LUT"]
            if ane { f.append("16c-ANE-44-Fleet") }
            if amx { f.append("\(amxUnits)x-CPU-AMX") }
            f += [rt, "Soft-FPGA-bitop10", "NVMe-SSD-40.96GB-PLE", "profile:\(profile)"]
            return f
        }
    }
}
