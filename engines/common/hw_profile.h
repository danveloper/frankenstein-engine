// ============================================================================
// Frankenstein Hardware Profiles
//
// Detects the Apple Silicon SoC the engine is running on and selects a tuning
// profile for it. Every fabric split, thread count and threshold that used to
// be hard-coded for the M3 Max lives here, so each chip can be tuned
// independently.
//
// Selection order:
//   1. FRANKENSTEIN_HW_PROFILE=<name> (or --hw-profile <name>) forces a profile.
//   2. Otherwise the detected chip name + GPU core count is matched against the
//      built-in table below.
//   3. Unknown chips get the closest profile by GPU core count (a "generic"
//      derivative), with the fabric splits scaled to the GPU size.
//
// Any single knob can then be overridden with an environment variable named
// FRANKENSTEIN_<KNOB> (e.g. FRANKENSTEIN_MUSE_AMX_FFN_DIM=3072). This is how
// the profiles in the table were tuned.
// ============================================================================
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace frank {

// ----------------------------------------------------------------------------
// Detected hardware facts (never tuned, only observed)
// ----------------------------------------------------------------------------
struct HwInfo {
    std::string chip;            // "Apple M5 Pro"
    uint32_t gpuCores = 0;       // IOKit AGXAccelerator gpu-core-count
    uint32_t gpuFamily = 0;      // highest MTLGPUFamilyAppleN supported (9 = M3/M4, 10 = M5)
    uint64_t memBytes = 0;
    struct CpuLevel { std::string name; uint32_t cores = 0; uint32_t coresPerL2 = 0; };
    std::vector<CpuLevel> cpuLevels; // perflevel0 = fastest
    bool hasGpuTensorOps = false;    // Metal 4 tensor ops (matmul2d) usable from shaders

    uint32_t memGb() const { return (uint32_t)(memBytes >> 30); }
    // Big cores = every level except the slowest "Efficiency" class.
    uint32_t bigCores() const {
        uint32_t n = 0;
        for (const auto &l : cpuLevels) if (l.name != "Efficiency") n += l.cores;
        return n ? n : (cpuLevels.empty() ? 8u : cpuLevels[0].cores);
    }
    // One AMX coprocessor per big-core cluster (cluster = cores sharing one L2).
    uint32_t bigClusters() const {
        uint32_t n = 0;
        for (const auto &l : cpuLevels)
            if (l.name != "Efficiency" && l.coresPerL2) n += (l.cores + l.coresPerL2 - 1) / l.coresPerL2;
        return n ? n : 1u;
    }
    std::string cpuSummary() const {
        std::string s;
        for (const auto &l : cpuLevels) {
            if (!s.empty()) s += "+";
            s += std::to_string(l.cores) + (l.name.empty() ? std::string("?") : l.name.substr(0, 1));
        }
        return s;
    }
};

// ----------------------------------------------------------------------------
// Tuning knobs. Defaults are the original (stock) M3 Max values.
// ----------------------------------------------------------------------------
struct HwProfile {
    std::string name = "m3-max";
    std::string description = "Apple M3 Max, 40-core GPU (stock upstream tuning)";

    // Reference numbers used for telemetry (utilisation %), not for scheduling.
    double gpuPeakTflops = 14.3;   // FP16 simdgroup_matrix peak
    double memBwGBs      = 380.0;  // sustained unified-memory bandwidth

    // ---- Muse prefill: 3-way FFN split of the 19,968 intermediate channels ----
    //   GPU : [0, I - ane - amx)   AMX : next museAmxFfnDim   ANE : last museAneFfnTiles*1536
    uint32_t museAneFfnTiles  = 4;     // static INT8 ANE tiles of 1536 ch (SRAM-resident)
    uint32_t museAmxFfnDim    = 4608;  // AMX_FMA16 slice, 1-step B=512 prefill (multiple of 64)
    uint32_t museAmxFfnDim2S  = 6144;  // AMX_FMA16 slice, 2-step B=1024 daemon prefill (0 = GPU + ANE only)
    bool     museTwoStep      = true;  // 2-step B=1024 pipelined prefill (daemon mode)
    uint32_t museAmxOprojDim  = 2560;  // AMX share of o_proj rows (multiple of 64)
    uint32_t museFabricMinB   = 320;   // smallest prefill chunk that engages ANE+AMX
    uint32_t amxWorkers       = 12;    // AMX GEMM worker threads
    bool     museTensorOps    = false; // Metal 4 matmul2d GEMMs for prefill + DFlash verify (M5 GPU Neural Accelerators)
    bool     museB16SplitK    = false; // decode-shaped (B<=16) tensor-op GEMMs: split-K + per-shape K-stage (needs tensor ops)
    bool     museB16Coop      = false; // decode-shaped (B<=16) GEMV-style tensor-op GEMMs, no threadgroup staging (needs tensor ops)
    bool     museTensorAttn   = false; // Metal 4 matmul2d FlashAttention for prefill chunks (B >= 128)

    // ---- Qwen4 ----
    uint32_t qwenMtpK         = 3;     // default MTP draft depth (daemon + CLI)
    bool     qwenAne          = true;  // --frankenstein enables the ANE fleet
    bool     qwenAmx          = true;  // --frankenstein enables the AMX PLE offload

    // Human-readable fabric labels for telemetry / HUD.
    std::string gpuLabel() const { return std::to_string(gpuCoresHint) + "c-Metal-GPU"; }
    uint32_t gpuCoresHint = 40;
};

// ----------------------------------------------------------------------------
// Built-in profile table
// ----------------------------------------------------------------------------
inline std::vector<HwProfile> builtinProfiles() {
    std::vector<HwProfile> v;

    // 1. Stock upstream tuning (Apple M3 Max, 40-core GPU, 12P+4E, 2 AMX clusters).
    {
        HwProfile p; // defaults are the M3 Max values
        v.push_back(p);
    }

    // 2. Apple M5 Pro, 20-core GPU, 6 Super + 12 Performance cores (3 big clusters).
    //    Tuned on a 64 GB M5 Pro: see docs/HW_PROFILES.md for the sweeps that produced these.
    //    - Metal 4 tensor-op GEMMs (GPU Neural Accelerators): 22 TFLOP/s vs 7 for simdgroup_matrix,
    //      so the GPU takes back the FFN slice the M3 Max gives to the CPU AMX units: with tensor
    //      ops on, any AMX slice made prefill slower (AMX off 319-342 tok/s vs 240-315 with it).
    //    - ANE: 5 static INT8 tiles (7680 ch) beat 3/4/6 (308/319-342/360 vs 366 tok/s).
    {
        HwProfile p;
        p.name = "m5-pro";
        p.description = "Apple M5 Pro, 20-core GPU, 6S+12P CPU, GPU Neural Accelerators";
        p.gpuPeakTflops   = 22.0;   // measured: FQ4 tensor-op GEMM [512x6656]x[6656x4096]
        p.memBwGBs        = 300.0;
        p.gpuCoresHint    = 20;
        p.museAneFfnTiles = 5;
        p.museAmxFfnDim   = 0;      // 0 = no AMX prefill slices (GPU + ANE only)
        p.museAmxFfnDim2S = 0;
        p.museAmxOprojDim = 0;
        p.museFabricMinB  = 320;
        p.amxWorkers      = 6;      // one per Super core (single L2 cluster); used if AMX is re-enabled
        p.museTensorOps   = true;
        p.museB16SplitK   = true;   // DFlash verify GEMMs 119.6 -> 110.7 ms per step, greedy output unchanged (HW_PROFILES.md)
        p.museB16Coop     = true;   // B=16 GEMMs stream 205-225 GB/s instead of 100-180; verify 110.7 -> 90.1 ms per step (HW_PROFILES.md)
        p.museTensorAttn  = true;   // prefill attention 3-3.5x faster (microbenchmark), see docs
        p.qwenMtpK        = 3;
        v.push_back(p);
    }
    return v;
}

// ----------------------------------------------------------------------------
// Detection
// ----------------------------------------------------------------------------
inline std::string sysctlStr(const char *key) {
    size_t sz = 0;
    if (sysctlbyname(key, nullptr, &sz, nullptr, 0) != 0 || sz == 0) return "";
    std::string s(sz, '\0');
    if (sysctlbyname(key, s.data(), &sz, nullptr, 0) != 0) return "";
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}
inline uint64_t sysctlU64(const char *key) {
    uint64_t v = 0; size_t sz = sizeof(v);
    if (sysctlbyname(key, &v, &sz, nullptr, 0) != 0) {
        uint32_t v32 = 0; sz = sizeof(v32);
        if (sysctlbyname(key, &v32, &sz, nullptr, 0) != 0) return 0;
        return v32;
    }
    return v;
}

inline uint32_t ioregGpuCoreCount() {
    uint32_t cores = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) return 0;
    io_object_t svc;
    while ((svc = IOIteratorNext(it)) != 0) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberSInt32Type, &cores);
            CFRelease(v);
        }
        IOObjectRelease(svc);
        if (cores) break;
    }
    IOObjectRelease(it);
    return cores;
}

inline HwInfo detectHardware(id<MTLDevice> dev = nil) {
    HwInfo h;
    h.chip = sysctlStr("machdep.cpu.brand_string");
    if (h.chip.empty()) h.chip = "Apple Silicon";
    h.memBytes = sysctlU64("hw.memsize");
    uint32_t nLevels = (uint32_t)sysctlU64("hw.nperflevels");
    for (uint32_t i = 0; i < nLevels; ++i) {
        char k[64];
        HwInfo::CpuLevel l;
        snprintf(k, sizeof(k), "hw.perflevel%u.name", i);          l.name = sysctlStr(k);
        snprintf(k, sizeof(k), "hw.perflevel%u.physicalcpu", i);   l.cores = (uint32_t)sysctlU64(k);
        snprintf(k, sizeof(k), "hw.perflevel%u.cpusperl2", i);     l.coresPerL2 = (uint32_t)sysctlU64(k);
        h.cpuLevels.push_back(l);
    }
    h.gpuCores = ioregGpuCoreCount();
    @autoreleasepool {
        id<MTLDevice> d = dev ? dev : MTLCreateSystemDefaultDevice();
        if (d) {
            for (int f = 12; f >= 1; --f) {
                if ([d supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + (f - 1))]) { h.gpuFamily = (uint32_t)f; break; }
            }
        }
    }
    // Metal 4 tensor ops are hardware-accelerated from Apple10 (M5) onward.
    h.hasGpuTensorOps = (h.gpuFamily >= 10);
    return h;
}

// ----------------------------------------------------------------------------
// Profile selection + env overrides
// ----------------------------------------------------------------------------
inline std::string lowerTrim(std::string s) {
    for (auto &c : s) c = (char)tolower((unsigned char)c);
    while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
    return s;
}

// "Apple M5 Pro" -> "m5-pro", "Apple M3 Max" -> "m3-max", "Apple M4" -> "m4"
inline std::string chipSlug(const std::string &chip) {
    std::string s = lowerTrim(chip);
    if (s.rfind("apple ", 0) == 0) s = s.substr(6);
    for (auto &c : s) if (c == ' ') c = '-';
    return s;
}

inline bool envU32(const char *knob, uint32_t &dst) {
    std::string k = std::string("FRANKENSTEIN_") + knob;
    const char *v = getenv(k.c_str());
    if (!v || !*v) return false;
    dst = (uint32_t)strtoul(v, nullptr, 10);
    return true;
}
inline bool envBool(const char *knob, bool &dst) {
    std::string k = std::string("FRANKENSTEIN_") + knob;
    const char *v = getenv(k.c_str());
    if (!v || !*v) return false;
    dst = !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
    return true;
}
inline bool envF64(const char *knob, double &dst) {
    std::string k = std::string("FRANKENSTEIN_") + knob;
    const char *v = getenv(k.c_str());
    if (!v || !*v) return false;
    dst = strtod(v, nullptr);
    return true;
}

// Scale the stock M3 Max splits to an unknown chip by GPU size: a smaller GPU
// hands a larger share of the FFN to AMX (the ANE share is fixed-size tiles).
inline HwProfile derivedProfile(const HwInfo &h, const HwProfile &base) {
    HwProfile p = base;
    p.name = "generic-" + chipSlug(h.chip);
    p.description = h.chip + " (derived from " + base.name + ", untuned)";
    p.gpuCoresHint = h.gpuCores ? h.gpuCores : base.gpuCoresHint;
    double r = (double)p.gpuCoresHint / (double)std::max(1u, base.gpuCoresHint);
    p.gpuPeakTflops = base.gpuPeakTflops * r;
    p.amxWorkers = std::max(4u, h.bigCores());
    p.museTensorOps = h.hasGpuTensorOps && base.museTensorOps;
    p.museB16SplitK = p.museTensorOps && base.museB16SplitK;
    p.museB16Coop   = p.museTensorOps && base.museB16Coop;
    p.museTensorAttn = h.hasGpuTensorOps && base.museTensorAttn;
    return p;
}

struct ProfileChoice {
    HwInfo hw;
    HwProfile profile;
    std::string how;                    // "matched", "forced", "derived"
    std::vector<std::string> overrides; // knobs overridden from env
};

inline ProfileChoice selectProfile(id<MTLDevice> dev = nil, const std::string &forcedName = "") {
    ProfileChoice c;
    c.hw = detectHardware(dev);
    auto table = builtinProfiles();

    std::string want = forcedName;
    if (want.empty()) {
        const char *e = getenv("FRANKENSTEIN_HW_PROFILE");
        if (e && *e) want = e;
    }
    want = lowerTrim(want);

    bool found = false;
    if (!want.empty() && want != "auto") {
        for (const auto &p : table) if (p.name == want) { c.profile = p; c.how = "forced"; found = true; break; }
        if (!found) fprintf(stderr, "[HW] Unknown profile '%s' requested; falling back to auto-detect\n", want.c_str());
    }
    if (!found) {
        std::string slug = chipSlug(c.hw.chip);
        for (const auto &p : table) {
            if (p.name == slug && (c.hw.gpuCores == 0 || c.hw.gpuCores == p.gpuCoresHint)) {
                c.profile = p; c.how = "matched"; found = true; break;
            }
        }
    }
    if (!found) {
        // Closest tuned profile of the same GPU generation (tensor ops or not) by GPU core count,
        // then derive. An unknown M5-family chip starts from m5-pro, older chips from m3-max.
        const HwProfile *best = nullptr;
        uint32_t g = c.hw.gpuCores ? c.hw.gpuCores : 40u;
        for (const auto &p : table) {
            if (p.museTensorOps != c.hw.hasGpuTensorOps) continue;
            if (!best || std::abs((int)p.gpuCoresHint - (int)g) < std::abs((int)best->gpuCoresHint - (int)g)) best = &p;
        }
        if (!best) best = &table[0];
        c.profile = derivedProfile(c.hw, *best);
        c.how = "derived from " + best->name;
    }

    HwProfile &p = c.profile;
    auto note = [&](bool hit, const char *k) { if (hit) c.overrides.push_back(k); };
    note(envU32 ("MUSE_ANE_FFN_TILES", p.museAneFfnTiles), "MUSE_ANE_FFN_TILES");
    note(envU32 ("MUSE_AMX_FFN_DIM",   p.museAmxFfnDim),   "MUSE_AMX_FFN_DIM");
    note(envU32 ("MUSE_AMX_FFN_DIM_2S", p.museAmxFfnDim2S), "MUSE_AMX_FFN_DIM_2S");
    note(envBool("MUSE_TWO_STEP",      p.museTwoStep),     "MUSE_TWO_STEP");
    note(envU32 ("MUSE_AMX_OPROJ_DIM", p.museAmxOprojDim), "MUSE_AMX_OPROJ_DIM");
    note(envU32 ("MUSE_FABRIC_MIN_B",  p.museFabricMinB),  "MUSE_FABRIC_MIN_B");
    note(envU32 ("AMX_WORKERS",        p.amxWorkers),      "AMX_WORKERS");
    note(envBool("MUSE_TENSOR_OPS",    p.museTensorOps),   "MUSE_TENSOR_OPS");
    note(envBool("MUSE_B16_SPLITK",    p.museB16SplitK),   "MUSE_B16_SPLITK");
    note(envBool("MUSE_B16_COOP",      p.museB16Coop),     "MUSE_B16_COOP");
    note(envBool("MUSE_TENSOR_ATTN",   p.museTensorAttn),  "MUSE_TENSOR_ATTN");
    note(envU32 ("QWEN_MTP_K",         p.qwenMtpK),        "QWEN_MTP_K");
    note(envBool("QWEN_ANE",           p.qwenAne),         "QWEN_ANE");
    note(envBool("QWEN_AMX",           p.qwenAmx),         "QWEN_AMX");
    note(envF64 ("GPU_PEAK_TFLOPS",    p.gpuPeakTflops),   "GPU_PEAK_TFLOPS");

    // Tensor ops need hardware support no matter what the profile says.
    if (!c.hw.hasGpuTensorOps) { p.museTensorOps = false; p.museTensorAttn = false; }
    if (!p.museTensorOps) { p.museB16SplitK = false; p.museB16Coop = false; }
    if (c.hw.gpuCores) p.gpuCoresHint = c.hw.gpuCores;
    return c;
}

inline void logProfile(const ProfileChoice &c, const char *tag) {
    const HwInfo &h = c.hw;
    const HwProfile &p = c.profile;
    fprintf(stderr, "[%s HW] %s | %u-core GPU (Apple%u) | CPU %s (%u big clusters) | %u GB -> profile '%s' (%s)\n",
            tag, h.chip.c_str(), h.gpuCores, h.gpuFamily, h.cpuSummary().c_str(), h.bigClusters(), h.memGb(),
            p.name.c_str(), c.how.c_str());
    if (!c.overrides.empty()) {
        std::string s;
        for (const auto &o : c.overrides) s += (s.empty() ? "" : ",") + o;
        fprintf(stderr, "[%s HW] env overrides: %s\n", tag, s.c_str());
    }
}

} // namespace frank
