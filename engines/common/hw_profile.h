// ============================================================================
// Frankenstein Hardware Profiles
//
// Detects the Apple Silicon SoC the engine is running on and selects a tuning
// profile for it. Every fabric split, thread count and threshold that used to
// be hard-coded for the M3 Max lives here, so each chip can be tuned
// independently.
//
// Selection order:
//   1. FRANKENSTEIN_HW_PROFILE=<name> (or --hw-profile <name>) forces a profile:
//      a built-in name; "local" or the calibrated file's own name (use that
//      file even if it was made on another chip); or "builtin" (auto-detect,
//      but ignore the calibrated file).
//   2. Otherwise a local calibrated profile (written by scripts/calibrate.py,
//      default ~/.config/frankenstein-engine/hw_profile.conf, path overridable
//      with FRANKENSTEIN_HW_PROFILE_FILE, "none" disables it) is used when its
//      chip name and GPU core count match this machine. Its knobs are applied
//      on top of the profile that step 3/4 would pick.
//   3. Otherwise the detected chip name + GPU core count is matched against the
//      built-in table below.
//   4. Unknown chips get the closest profile by GPU core count (a "generic"
//      derivative), with the fabric splits scaled to the GPU size.
//
// Any single knob can then be overridden with an environment variable named
// FRANKENSTEIN_<KNOB> (e.g. FRANKENSTEIN_MUSE_AMX_FFN_DIM=3072). This is how
// the profiles in the table were tuned, and how the calibrator sweeps them.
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
#include <fstream>
#include <functional>
#include <string>
#include <utility>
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
    bool     museWideBf16     = false; // line-coalesced B<=16 bf16 GEMM for the DFlash-2 draft projections (bit-identical; startup self-test)
    bool     museFusedSpec    = false; // daemon with 2-4 decoding slots: fused DFlash-2 speculation (all slots' draft blocks
                                       // verified in one B<=16 pass) instead of batched plain decode; HW_PROFILES.md, "Muse concurrency"

    // ---- Nemotron decode / speculative verify (B = 1..8) ----
    bool     nemWideGemv      = false; // line-coalesced 8-bit dense GEMVs (bit-identical to stock; startup self-test)
    bool     nemWideMoe       = false; // line-coalesced 4-bit routed-expert decode + verify kernels (same)
    bool     nemWideLargeB    = false; // also M >= 8192 (in_proj, LM head) at B = 6..8 (needs nemWideGemv). Bit-identical
                                       // with this Metal compiler, else accepted within a tolerance. Opt-in everywhere.

    // ---- Qwen4 ----
    uint32_t qwenMtpK         = 3;     // default MTP draft depth (daemon + CLI)
    bool     qwenAne          = true;  // --frankenstein enables the ANE fleet
    bool     qwenAmx          = true;  // --frankenstein enables the AMX PLE offload
    bool     qwenAluGemv      = false; // B=1..4 MXFP4 dense + Q4 LM head GEMVs: ALU dequant, 4 rows/SIMD group (bit-identical; startup self-test)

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
        p.museWideBf16    = true;   // DFlash-2 draft 14.0 -> 11.4 ms per step, same tokens (HW_PROFILES.md, "Muse decode (B=1)")
        p.museFusedSpec   = true;   // 2-4 concurrent requests 27-53 -> 75-106 tok/s aggregate (HW_PROFILES.md, "Muse concurrency")
        p.nemWideGemv     = true;   // 8-bit dense GEMVs 186-230 -> 245-281 GB/s (HW_PROFILES.md, "Nemotron decode")
        p.nemWideMoe      = true;   // 4-bit routed experts in decode + verify (HW_PROFILES.md, "Nemotron decode")
        p.nemWideLargeB   = true;   // in_proj + LM head at B=6..8, bit-identical; ~1-4 ms per such pass (HW_PROFILES.md, "Nemotron decode")
        p.qwenMtpK        = 3;
        p.qwenAluGemv     = true;   // 4-bit dense GEMVs 125-170 -> 170-295 GB/s in decode / MTP verify (HW_PROFILES.md, "Qwen4 decode")
        v.push_back(p);
    }

    // 3. Apple M4 Pro, 16-core GPU (Apple9), 8P+4E CPU (2 big clusters), 273 GB/s unified memory.
    //    qwenAluGemv=true avoids M4 Pro's 16-TMU saturation on 4-bit dense GEMVs and Q4 LM head.
    //    NOTE: Muse ANE/AMX FFN split values below are un-swept estimates (stock M3 Max defaults).
    {
        HwProfile p;
        p.name = "m4-pro-16";
        p.description = "Apple M4 Pro, 16-core GPU (Apple9), 8P+4E CPU, 273 GB/s";
        p.gpuPeakTflops   = 7.4;
        p.memBwGBs        = 273.0;
        p.gpuCoresHint    = 16;
        p.amxWorkers      = 8;
        p.museTensorOps   = false;
        p.qwenMtpK        = 3;
        p.qwenAluGemv     = true;
        v.push_back(p);
    }

    // 4. Apple M4 Pro, 20-core GPU (Apple9), 10P+4E CPU (2 big clusters), 273 GB/s unified memory.
    //    NOTE: Muse ANE/AMX FFN split values below are un-swept estimates (stock M3 Max defaults).
    {
        HwProfile p;
        p.name = "m4-pro-20";
        p.description = "Apple M4 Pro, 20-core GPU (Apple9), 10P+4E CPU, 273 GB/s";
        p.gpuPeakTflops   = 9.2;
        p.memBwGBs        = 273.0;
        p.gpuCoresHint    = 20;
        p.amxWorkers      = 10;
        p.museTensorOps   = false;
        p.qwenMtpK        = 3;
        p.qwenAluGemv     = true;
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

// ----------------------------------------------------------------------------
// Knob table: one place that maps a knob name to a profile field. Used by the
// FRANKENSTEIN_<KNOB> env overrides, the local calibrated profile file and
// --print-hw-profile, so all three always agree on names and parsing.
// ----------------------------------------------------------------------------
enum class KnobKind { U32, Bool, F64 };
struct KnobDef {
    const char *name;   // env suffix and (lower-cased) file key, e.g. "MUSE_ANE_FFN_TILES"
    KnobKind kind;
    uint32_t HwProfile::*u32 = nullptr;
    bool     HwProfile::*b   = nullptr;
    double   HwProfile::*f64 = nullptr;
};
inline const std::vector<KnobDef> &knobTable() {
    static const std::vector<KnobDef> t = {
        {"MUSE_ANE_FFN_TILES",  KnobKind::U32,  &HwProfile::museAneFfnTiles},
        {"MUSE_AMX_FFN_DIM",    KnobKind::U32,  &HwProfile::museAmxFfnDim},
        {"MUSE_AMX_FFN_DIM_2S", KnobKind::U32,  &HwProfile::museAmxFfnDim2S},
        {"MUSE_TWO_STEP",       KnobKind::Bool, nullptr, &HwProfile::museTwoStep},
        {"MUSE_AMX_OPROJ_DIM",  KnobKind::U32,  &HwProfile::museAmxOprojDim},
        {"MUSE_FABRIC_MIN_B",   KnobKind::U32,  &HwProfile::museFabricMinB},
        {"AMX_WORKERS",         KnobKind::U32,  &HwProfile::amxWorkers},
        {"MUSE_TENSOR_OPS",     KnobKind::Bool, nullptr, &HwProfile::museTensorOps},
        {"MUSE_B16_SPLITK",     KnobKind::Bool, nullptr, &HwProfile::museB16SplitK},
        {"MUSE_B16_COOP",       KnobKind::Bool, nullptr, &HwProfile::museB16Coop},
        {"MUSE_TENSOR_ATTN",    KnobKind::Bool, nullptr, &HwProfile::museTensorAttn},
        {"MUSE_WIDE_BF16",      KnobKind::Bool, nullptr, &HwProfile::museWideBf16},
        {"MUSE_FUSED_SPEC",     KnobKind::Bool, nullptr, &HwProfile::museFusedSpec},
        {"NEM_WIDE_GEMV",       KnobKind::Bool, nullptr, &HwProfile::nemWideGemv},
        {"NEM_WIDE_MOE",        KnobKind::Bool, nullptr, &HwProfile::nemWideMoe},
        {"NEM_WIDE_LARGE_B",    KnobKind::Bool, nullptr, &HwProfile::nemWideLargeB},
        {"QWEN_MTP_K",          KnobKind::U32,  &HwProfile::qwenMtpK},
        {"QWEN_ANE",            KnobKind::Bool, nullptr, &HwProfile::qwenAne},
        {"QWEN_AMX",            KnobKind::Bool, nullptr, &HwProfile::qwenAmx},
        {"QWEN_ALU_GEMV",       KnobKind::Bool, nullptr, &HwProfile::qwenAluGemv},
        {"GPU_PEAK_TFLOPS",     KnobKind::F64,  nullptr, nullptr, &HwProfile::gpuPeakTflops},
        {"MEM_BW_GBS",          KnobKind::F64,  nullptr, nullptr, &HwProfile::memBwGBs},
    };
    return t;
}

inline std::string upperTrim(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) ++a;
    while (b > a && isspace((unsigned char)s[b - 1])) --b;
    s = s.substr(a, b - a);
    for (auto &c : s) c = (char)toupper((unsigned char)c);
    return s;
}

// Value parsers shared by the knob table and the env helpers below. Each returns false (and
// leaves dst alone) on an empty or malformed value.
inline bool parseU32(const char *v, uint32_t &dst) {
    if (!v) return false;
    while (*v && isspace((unsigned char)*v)) ++v;
    if (!*v || *v == '-') return false;
    char *end = nullptr;
    unsigned long x = strtoul(v, &end, 10);
    if (end == v || x > 0xFFFFFFFFul) return false;
    dst = (uint32_t)x;
    return true;
}
inline bool parseBool(const char *v, bool &dst) {
    if (!v) return false;
    std::string s = upperTrim(v);
    if (s == "1" || s == "ON" || s == "TRUE" || s == "YES" || s == "Y") { dst = true; return true; }
    if (s == "0" || s == "OFF" || s == "FALSE" || s == "NO" || s == "N") { dst = false; return true; }
    return false;
}
inline bool parseF64(const char *v, double &dst) {
    if (!v) return false;
    while (*v && isspace((unsigned char)*v)) ++v;
    if (!*v) return false;
    char *end = nullptr;
    double x = strtod(v, &end);
    if (end == v) return false;
    dst = x;
    return true;
}

// Parse one knob value. Returns false (and leaves the profile alone) on a bad value.
inline bool setKnob(HwProfile &p, const KnobDef &k, const char *v) {
    switch (k.kind) {
        case KnobKind::U32:  return parseU32(v, p.*(k.u32));
        case KnobKind::Bool: return parseBool(v, p.*(k.b));
        case KnobKind::F64:  return parseF64(v, p.*(k.f64));
    }
    return false;
}

// Read FRANKENSTEIN_<knob> for engine-local settings that are not hardware-profile knobs.
// True when the variable is set to a valid value (dst updated); false when it is unset or
// invalid (dst unchanged; an invalid value is reported on stderr).
inline bool envValue_(const char *knob, const char *what, const std::function<bool(const char *)> &parse) {
    std::string k = std::string("FRANKENSTEIN_") + knob;
    const char *v = getenv(k.c_str());
    if (!v || !*v) return false;
    if (parse(v)) return true;
    fprintf(stderr, "[HW] %s='%s' is not a valid %s (ignored)\n", k.c_str(), v, what);
    return false;
}
inline bool envU32(const char *knob, uint32_t &dst) {
    return envValue_(knob, "unsigned integer", [&](const char *v) { return parseU32(v, dst); });
}
inline bool envBool(const char *knob, bool &dst) {
    return envValue_(knob, "boolean (1/0, on/off, true/false, yes/no)", [&](const char *v) { return parseBool(v, dst); });
}
inline bool envF64(const char *knob, double &dst) {
    return envValue_(knob, "number", [&](const char *v) { return parseF64(v, dst); });
}

inline std::string knobValue(const HwProfile &p, const KnobDef &k) {
    char buf[64];
    switch (k.kind) {
        case KnobKind::U32:  snprintf(buf, sizeof(buf), "%u", p.*(k.u32)); break;
        case KnobKind::Bool: snprintf(buf, sizeof(buf), "%d", p.*(k.b) ? 1 : 0); break;
        case KnobKind::F64:  snprintf(buf, sizeof(buf), "%g", p.*(k.f64)); break;
    }
    return buf;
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
    // Untuned chips keep the stock Nemotron and Muse draft kernels (the wide ones were only measured on M5 Pro).
    p.museWideBf16 = false;
    p.museFusedSpec = false; // fused multi-slot speculation was only measured on M5 Pro
    p.nemWideGemv = false;
    p.nemWideMoe  = false;
    p.qwenAluGemv = false; // likewise the Qwen4 ALU-dequant decode GEMVs
    p.nemWideLargeB = false;
    return p;
}

// ----------------------------------------------------------------------------
// Local calibrated profile (scripts/calibrate.py)
//
// A flat "key = value" text file, '#' starts a comment. Keys are the knob
// names from knobTable() (any case) plus metadata. Unknown keys and keys that
// start with "measured." are ignored, so the calibrator can store its results
// alongside the knobs. Example:
//
//   format = 1
//   name = calibrated-m5-pro
//   chip = Apple M5 Pro
//   gpu_cores = 20
//   date = 2026-12-20T14:03:11
//   engine_git = cded6b8
//   muse_ane_ffn_tiles = 5
//   muse_two_step = 1
//   measured.muse.best.prefill_long_tps = 352.1
// ----------------------------------------------------------------------------
struct LocalProfile {
    std::string path;
    bool exists = false;
    std::vector<std::pair<std::string, std::string>> kv; // in file order, keys as written
    std::string get(const char *key) const {
        std::string want = upperTrim(key);
        for (const auto &e : kv) if (upperTrim(e.first) == want) return e.second;
        return "";
    }
};

// Default location, overridable with FRANKENSTEIN_HW_PROFILE_FILE ("none"/"off"/"0" disables it).
inline std::string localProfilePath() {
    if (const char *e = getenv("FRANKENSTEIN_HW_PROFILE_FILE")) {
        std::string s = upperTrim(e);
        if (s == "NONE" || s == "OFF" || s == "0" || s == "FALSE") return "";
        if (*e) return e;
    }
    std::string dir;
    if (const char *x = getenv("XDG_CONFIG_HOME"); x && *x) dir = x;
    else if (const char *h = getenv("HOME"); h && *h) dir = std::string(h) + "/.config";
    else return "";
    return dir + "/frankenstein-engine/hw_profile.conf";
}

inline LocalProfile loadLocalProfile(const std::string &path) {
    LocalProfile lp;
    lp.path = path;
    if (path.empty()) return lp;
    std::ifstream f(path);
    if (!f) return lp;
    lp.exists = true;
    std::string line;
    while (std::getline(f, line)) {
        size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            size_t a = 0, b = s.size();
            while (a < b && isspace((unsigned char)s[a])) ++a;
            while (b > a && isspace((unsigned char)s[b - 1])) --b;
            return s.substr(a, b - a);
        };
        std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
        if (!k.empty()) lp.kv.emplace_back(k, v);
    }
    return lp;
}

// Apply the knob keys of a local profile on top of p. Returns the number of knobs set.
inline int applyLocalProfile(HwProfile &p, const LocalProfile &lp, std::vector<std::string> &notes) {
    int n = 0;
    for (const auto &e : lp.kv) {
        // Metadata, measured.* and unknown keys match no knob and are skipped.
        std::string key = upperTrim(e.first);
        for (const auto &k : knobTable()) {
            if (key != k.name) continue;
            if (setKnob(p, k, e.second.c_str())) ++n;
            else notes.push_back("calibrated profile: bad value '" + e.second + "' for " + e.first + " (ignored)");
        }
    }
    return n;
}

struct ProfileChoice {
    HwInfo hw;
    HwProfile profile;
    std::string how;                    // "matched", "forced", "derived from ...", "calibrated ..."
    std::string source;                 // "forced" | "local" | "builtin" | "derived"
    std::string localPath;              // calibrated profile file in use (source == "local")
    std::vector<std::string> overrides; // knobs overridden from env
    std::vector<std::string> notes;     // extra log lines (ignored/mismatched local profile, bad values)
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
    const bool ignoreLocal = (want == "builtin" || want == "built-in" || want == "no-local");
    if (ignoreLocal) want.clear();
    LocalProfile lp = ignoreLocal ? LocalProfile{} : loadLocalProfile(localProfilePath());
    // "local", "calibrated" or the file's own name (e.g. "calibrated-m5-pro") force the local profile.
    const bool forceLocal = (want == "local" || want == "calibrated" ||
                             (lp.exists && !want.empty() && want == lowerTrim(lp.get("name"))));

    bool found = false;
    if (!want.empty() && want != "auto" && !forceLocal) {
        for (const auto &p : table) if (p.name == want) { c.profile = p; c.how = "forced"; c.source = "forced"; found = true; break; }
        // Accept chip-slug aliases like "m4-pro" -> prefer matching detected gpuCores, else first "<want>-*".
        if (!found) {
            std::string prefix = want + "-";
            const HwProfile *fallback = nullptr;
            for (const auto &p : table) {
                if (p.name.rfind(prefix, 0) != 0) continue;
                if (!fallback) fallback = &p;
                if (c.hw.gpuCores && p.gpuCoresHint == c.hw.gpuCores) { fallback = &p; break; }
            }
            if (fallback) { c.profile = *fallback; c.how = "forced"; c.source = "forced"; found = true; }
        }
        if (!found) fprintf(stderr, "[HW] Unknown profile '%s' requested; falling back to auto-detect\n", want.c_str());
    }
    const bool forcedBuiltin = found;
    if (!found) {
        std::string slug = chipSlug(c.hw.chip);
        std::string slugCores = c.hw.gpuCores ? (slug + "-" + std::to_string(c.hw.gpuCores)) : "";
        for (const auto &p : table) {
            if ((p.name == slugCores || p.name == slug) && (c.hw.gpuCores == 0 || c.hw.gpuCores == p.gpuCoresHint)) {
                c.profile = p; c.how = "matched"; c.source = "builtin"; found = true; break;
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
        c.source = "derived";
    }

    // Local calibrated profile: below an explicit built-in profile, above built-in/derived.
    if (!forcedBuiltin && !ignoreLocal) {
        if (forceLocal && !lp.exists) {
            c.notes.push_back("--hw-profile " + want + " requested but no calibrated profile at '" +
                              (lp.path.empty() ? std::string("(disabled)") : lp.path) + "'; using " + c.profile.name);
        }
        if (lp.exists) {
            std::string fChip = lp.get("chip");
            uint32_t fGpu = (uint32_t)strtoul(lp.get("gpu_cores").c_str(), nullptr, 10);
            bool chipOk = lowerTrim(fChip) == lowerTrim(c.hw.chip);
            bool gpuOk  = fGpu == 0 || c.hw.gpuCores == 0 || fGpu == c.hw.gpuCores;
            if ((chipOk && gpuOk) || forceLocal) {
                if (!(chipOk && gpuOk))
                    c.notes.push_back("calibrated profile is for '" + fChip + "' (" + std::to_string(fGpu) +
                                      "-core GPU), forced onto this chip");
                std::string baseName = c.profile.name, baseHow = c.how;
                int n = applyLocalProfile(c.profile, lp, c.notes);
                std::string nm = lp.get("name");
                c.profile.name = nm.empty() ? "calibrated-" + chipSlug(c.hw.chip) : nm;
                c.profile.description = "Local calibration of " + (fChip.empty() ? c.hw.chip : fChip);
                std::string date = lp.get("date");
                c.how = "calibrated " + (date.empty() ? std::string("(undated)") : date.substr(0, 10)) + ", " +
                        std::to_string(n) + " knobs over " + baseName + " [" + baseHow + "], " + lp.path;
                c.source = "local";
                c.localPath = lp.path;
            } else {
                c.notes.push_back("ignoring calibrated profile " + lp.path + ": made on '" + fChip + "' (" +
                                  std::to_string(fGpu) + "-core GPU), this is '" + c.hw.chip + "' (" +
                                  std::to_string(c.hw.gpuCores) + "-core GPU)");
            }
        }
    }

    HwProfile &p = c.profile;
    for (const auto &k : knobTable()) {
        std::string env = std::string("FRANKENSTEIN_") + k.name;
        const char *v = getenv(env.c_str());
        if (!v || !*v) continue;
        if (setKnob(p, k, v)) c.overrides.push_back(k.name);
        else c.notes.push_back(env + "='" + v + "' is not a valid value (ignored)");
    }

    // Tensor ops need hardware support no matter what the profile says.
    if (!c.hw.hasGpuTensorOps) { p.museTensorOps = false; p.museTensorAttn = false; }
    if (!p.museTensorOps) { p.museB16SplitK = false; p.museB16Coop = false; }
    // The large-matrix B = 6..8 kernels are part of the wide GEMV family.
    if (!p.nemWideGemv && p.nemWideLargeB) {
        p.nemWideLargeB = false;
        c.notes.push_back("NEM_WIDE_LARGE_B needs NEM_WIDE_GEMV, which is off in this profile; NEM_WIDE_LARGE_B off");
    }
    if (c.hw.gpuCores) p.gpuCoresHint = c.hw.gpuCores;
    return c;
}

inline void logProfile(const ProfileChoice &c, const char *tag) {
    const HwInfo &h = c.hw;
    const HwProfile &p = c.profile;
    for (const auto &n : c.notes) fprintf(stderr, "[%s HW] %s\n", tag, n.c_str());
    fprintf(stderr, "[%s HW] %s | %u-core GPU (Apple%u) | CPU %s (%u big clusters) | %u GB -> profile '%s' (%s)\n",
            tag, h.chip.c_str(), h.gpuCores, h.gpuFamily, h.cpuSummary().c_str(), h.bigClusters(), h.memGb(),
            p.name.c_str(), c.how.c_str());
    if (!c.overrides.empty()) {
        std::string s;
        for (const auto &o : c.overrides) s += (s.empty() ? "" : ",") + o;
        fprintf(stderr, "[%s HW] env overrides: %s\n", tag, s.c_str());
    }
}

// --print-hw-profile: the resolved profile as "key = value" lines (same keys as the
// calibrated profile file), plus the detected hardware. Used by scripts/calibrate.py.
inline void printProfile(const ProfileChoice &c, FILE *out = stdout) {
    const HwInfo &h = c.hw;
    for (const auto &n : c.notes) fprintf(stderr, "[HW] %s\n", n.c_str());
    fprintf(out, "chip = %s\n", h.chip.c_str());
    fprintf(out, "gpu_cores = %u\n", h.gpuCores);
    fprintf(out, "gpu_family = %u\n", h.gpuFamily);
    fprintf(out, "tensor_ops_supported = %d\n", h.hasGpuTensorOps ? 1 : 0);
    fprintf(out, "cpu = %s\n", h.cpuSummary().c_str());
    fprintf(out, "big_cores = %u\n", h.bigCores());
    fprintf(out, "big_clusters = %u\n", h.bigClusters());
    fprintf(out, "mem_gb = %u\n", h.memGb());
    fprintf(out, "profile = %s\n", c.profile.name.c_str());
    fprintf(out, "source = %s\n", c.source.c_str());
    fprintf(out, "how = %s\n", c.how.c_str());
    fprintf(out, "local_profile_file = %s\n", localProfilePath().c_str());
    for (const auto &k : knobTable()) {
        std::string key = k.name;
        for (auto &ch : key) ch = (char)tolower((unsigned char)ch);
        fprintf(out, "%s = %s\n", key.c_str(), knobValue(c.profile, k).c_str());
    }
}
} // namespace frank
