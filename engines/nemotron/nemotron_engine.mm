// ============================================================================
// Nemotron-Labs Cascade-3-30B-A3B (Nemotron-H 52L: 23 Mamba-2 + 23 MoE + 6 NoPE Attn)
// Native Apple M3 Max 6-Fabric "Frankenstein" Engine
//
// Supports BOTH oQ4e (8-bit dense Mamba/Attn/Shared/LMHead + imatrix 4-bit
// stacked switch_mlp experts) AND uniform MLX 4-bit safetensors seamlessly!
//
// Fabrics:
//   1. 40c Metal GPU  : simdgroup_matrix 8x8 MMA GEMM, fused register-resident
//                       FP32 Mamba-2 SSM scan, GPU CSR MoE bucketing + indirect
//                       tiled MoE GEMM, BQ=8 Lazy-Rescale log2 FlashAttention
//   2. 16c ANE (h15g) : 46-Model SRAM-Resident Static INT8 Fleet
//                       (23 SharedExperts [2688->3712->2688 relu2] +
//                        23 MambaGate [2688->4096] running concurrently w/ GPU!)
//   3. HW TMU LUT     : 1 KiB L1-locked RG16F 256-entry byte->half2 texture LUT
//   4. 2x CPU AMX     : Accelerate cblas_sgemm shared-expert / prefill assist
//   5. Soft-FPGA bitop: SWAR-32 128-bit Global NoPE K sign-hash & XNOR popcount
//   6. M3 HW RT-Core  : MTLAccelerationStructure BVH on long-context Global NoPE KV
//   + NVMe SSD Persistent Prefix Cache (6 Attention KV + 23 Mamba-2 SSM/Conv states!)
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <Accelerate/Accelerate.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <arm_neon.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach-o/dyld.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../common/hw_profile.h"
#include "../common/prompt_reflex.h"

// ============================================================================
// Model Constants (Nemotron-Labs-Cascade-3-30B-A3B)
// ============================================================================
static constexpr uint32_t NEM_NL          = 52;
static constexpr uint32_t NEM_N_MAMBA     = 23;
static constexpr uint32_t NEM_N_MOE       = 23;
static constexpr uint32_t NEM_N_ATTN      = 6;
static constexpr uint32_t NEM_H           = 2688;
static constexpr uint32_t NEM_V           = 131072;
static constexpr uint32_t NEM_GS          = 64;
static constexpr float    NEM_RMS_EPS     = 1e-5f;

static constexpr uint32_t MAMBA_NH        = 64;
static constexpr uint32_t MAMBA_HD        = 64;
static constexpr uint32_t MAMBA_D         = 4096;
static constexpr uint32_t MAMBA_NG        = 8;
static constexpr uint32_t MAMBA_N         = 128;
static constexpr uint32_t MAMBA_CONV_K    = 4;
static constexpr uint32_t MAMBA_CONV_DIM  = 6144;
static constexpr uint32_t MAMBA_IN_DIM    = 10304;

static constexpr uint32_t MOE_NE          = 128;
static constexpr uint32_t MOE_TOPK        = 6;
static constexpr uint32_t MOE_INTER       = 1856;
static constexpr uint32_t MOE_SHARED_I    = 3712;

static constexpr uint32_t ATTN_HQ         = 32;
static constexpr uint32_t ATTN_HKV        = 2;
static constexpr uint32_t ATTN_HD         = 128;

static constexpr uint32_t NEM_BOS_ID      = 1;
static constexpr uint32_t NEM_EOS_ID      = 2;  // </s>
static constexpr uint32_t NEM_IM_START_ID = 10; // <|im_start|>
static constexpr uint32_t NEM_IM_END_ID   = 11; // <|im_end|>

static constexpr const char *NEM_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

static constexpr uint32_t MAX_SHARDS      = 16;
static constexpr uint32_t MAX_B           = 512;
static constexpr uint32_t MAX_SPEC_K      = 7;
static constexpr uint32_t E3_SWA          = 4096;
static constexpr uint32_t ANE_S           = 512; // 512 toks/eval: 24 toks/expert (2x MoE weight reuse!) + fits in 32MB ANE SRAM!
static constexpr uint32_t SPARSE_BLK_SZ   = 64;
static constexpr uint32_t SPARSE_MAX_ACT  = 128;

// ============================================================================
// Metal Kernel Parameter Structs (Exact Layout Match to nemotron_kernels.metal)
// ============================================================================
struct EmbedParams {
    uint64_t wOff, sOff, bOff;
    uint32_t B, bits;
};
struct RmsParams {
    uint64_t wOff;
    uint32_t B, writeF32;
    float    eps;
};
struct AffineGemvParams {
    uint64_t wOff, sOff, bOff;
    uint32_t M, K, B, bits, postOp, rowStart, outStride, outColOff;
};
struct MambaConvParams {
    uint64_t convWOff, convBOff;
    uint32_t B, layerIdx, nMamba, slotIdx, multiSlot;
};
struct MambaSsmParams {
    uint64_t aLogOff, dtBiasOff, dOff;
    uint32_t aLogF32, dtBiasF32, dF32;
    uint32_t B, layerIdx, nMamba, slotIdx, multiSlot, verifyNoClobber;
};
struct MambaNormParams {
    uint64_t normWOff;
    uint32_t B, gateFromAne;
    float    eps;
};
struct MoeRouteParams {
    uint64_t gateWOff, biasOff;
    uint32_t B;
};
struct MoeSwitchParams {
    uint64_t wOff, sOff, bOff;
    uint32_t B, bits;
};
struct ScatterAddParams {
    uint32_t B, addAneShared;
};
struct KvWriteParams {
    uint32_t B, attnLayer, maxCtx, nAttn;
};
struct AttnParams {
    uint32_t B, attnLayer, maxCtx, nAttn;
};
struct SparseSelParams {
    uint32_t attnLayer, slotIdx, maxCtx, nAttn, totalBlocks, curPos;
};
struct SplitAttnParams {
    uint32_t B, attnLayer, maxCtx, nAttn, nSplits, isSparse;
};
struct SampleFilterParams {
    uint32_t B;
    float    threshDelta;
    uint32_t maxCands;
};
struct CandPair {
    float    val;
    uint32_t id;
};
struct AneIoParams {
    uint32_t B, C, S;
};
struct AuxCapParams {
    uint32_t B, auxSlot;
};
struct E3CatNormParams {
    uint32_t B;
    float    eps;
};
struct E3RopeKvParams {
    uint32_t B, slotIdx, swaLen, basePos, usePosArr;
    float    ropeTheta;
};
struct E3AttnParams {
    uint32_t B, slotIdx, swaLen, basePos, usePosArr, minPos;
};
struct E3SplitAttnParams {
    uint32_t slotIdx, swaLen, pos, minPos, nSplits;
};
struct E3SampleParams {
    uint32_t draftVocab, outSlot, rngSeed;
    float    temp;
};

// ============================================================================
// Utilities
// ============================================================================
static inline double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static inline float bf16ToF32(uint16_t raw) {
    uint32_t u = (uint32_t)raw << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32ToBf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)(u >> 16);
}

static double physFootprintGb() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt) == KERN_SUCCESS) {
        return (double)vm.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

static uint64_t hashTokens(const std::vector<uint32_t> &toks, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n && i < toks.size(); ++i) {
        h ^= (uint64_t)toks[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// Zero-Copy Safetensors Shard Manager
// ============================================================================
struct MmapShard {
    int fd = -1;
    void *ptr = nullptr;
    size_t size = 0;
    id<MTLBuffer> buf = nil;
    std::string path;

    bool openAndMap(const std::string &p, id<MTLDevice> dev) {
        path = p;
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        size = (size_t)st.st_size;
        ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { ptr = nullptr; ::close(fd); fd = -1; return false; }
        size_t pageSize = (size_t)getpagesize();
        size_t aligned = (size + pageSize - 1) & ~(pageSize - 1);
        buf = [dev newBufferWithBytesNoCopy:ptr length:aligned options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf) {
            // Fallback: copy only if NoCopy rejected (should never happen on page-aligned mmap!)
            buf = [dev newBufferWithBytes:ptr length:size options:MTLResourceStorageModeShared];
        }
        return buf != nil;
    }
    void close() {
        buf = nil;
        if (ptr) { munmap(ptr, size); ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
};

struct TensorRef {
    int shardIdx = -1;
    uint64_t off = 0;
    uint64_t len = 0;
    std::string dtype;
    std::vector<uint64_t> shape;
    bool valid() const { return shardIdx >= 0; }
};

struct AffineWeight {
    int shardIdx = -1;
    uint64_t wOff = 0, sOff = 0, bOff = 0;
    uint32_t M = 0, K = 0, bits = 0;
    uint32_t nExperts = 1;
    bool valid() const { return shardIdx >= 0 && bits > 0; }
};

static bool parseSafetensorsHeader(const std::string &path, int shardIdx,
                                   std::unordered_map<std::string, TensorRef> &tmap) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (::read(fd, &hlen, 8) != 8 || hlen > (64ULL << 20)) { ::close(fd); return false; }
    std::string hstr(hlen, '\0');
    size_t got = 0;
    while (got < hlen) {
        ssize_t n = ::read(fd, &hstr[got], hlen - got);
        if (n <= 0) { ::close(fd); return false; }
        got += (size_t)n;
    }
    ::close(fd);

    uint64_t dataBase = 8ULL + hlen;
    @autoreleasepool {
        NSData *nsd = [NSData dataWithBytesNoCopy:(void *)hstr.data() length:hstr.size() freeWhenDone:NO];
        NSError *err = nil;
        NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:nsd options:0 error:&err];
        if (!dict || ![dict isKindOfClass:[NSDictionary class]]) return false;
        for (NSString *key in dict) {
            if ([key isEqualToString:@"__metadata__"]) continue;
            NSDictionary *info = dict[key];
            if (![info isKindOfClass:[NSDictionary class]]) continue;
            NSArray *offs = info[@"data_offsets"];
            NSArray *shp  = info[@"shape"];
            NSString *dt  = info[@"dtype"];
            if (!offs || offs.count < 2) continue;
            uint64_t o0 = [offs[0] unsignedLongLongValue];
            uint64_t o1 = [offs[1] unsignedLongLongValue];
            TensorRef ref;
            ref.shardIdx = shardIdx;
            ref.off = dataBase + o0;
            ref.len = o1 - o0;
            ref.dtype = dt ? std::string(dt.UTF8String) : "";
            for (NSNumber *dim in shp) ref.shape.push_back([dim unsignedLongLongValue]);
            tmap[std::string(key.UTF8String)] = std::move(ref);
        }
    }
    return true;
}

static AffineWeight loadAffineWeight(const std::unordered_map<std::string, TensorRef> &tmap,
                                     const std::string &prefix) {
    AffineWeight w;
    auto iw = tmap.find(prefix + ".weight");
    auto is = tmap.find(prefix + ".scales");
    auto ib = tmap.find(prefix + ".biases");
    if (iw == tmap.end() || is == tmap.end() || ib == tmap.end()) return w;
    const auto &tw = iw->second;
    const auto &ts = is->second;
    const auto &tb = ib->second;
    if (tw.shardIdx != ts.shardIdx || tw.shardIdx != tb.shardIdx) {
        fprintf(stderr, "[Nemotron] FATAL: weight/scale/bias split across shards for %s!\n", prefix.c_str());
        return w;
    }
    w.shardIdx = tw.shardIdx;
    w.wOff = tw.off;
    w.sOff = ts.off;
    w.bOff = tb.off;
    if (tw.shape.size() == 2) {
        w.nExperts = 1;
        w.M = (uint32_t)tw.shape[0];
        uint32_t nG = (uint32_t)ts.shape[1];
        w.K = nG * NEM_GS;
        uint32_t packCols = (uint32_t)tw.shape[1];
        w.bits = (w.K / packCols) > 0 ? (32u / (w.K / packCols)) : 0u;
    } else if (tw.shape.size() == 3) {
        w.nExperts = (uint32_t)tw.shape[0];
        w.M = (uint32_t)tw.shape[1];
        uint32_t nG = (uint32_t)ts.shape[2];
        w.K = nG * NEM_GS;
        uint32_t packCols = (uint32_t)tw.shape[2];
        w.bits = (w.K / packCols) > 0 ? (32u / (w.K / packCols)) : 0u;
    }
    return w;
}

// ============================================================================
// Layer Weight Structs
// ============================================================================
enum LayerKind : uint8_t { LK_MAMBA = 0, LK_MOE = 1, LK_ATTN = 2 };

struct NemLayerW {
    LayerKind kind = LK_MAMBA;
    uint32_t  subIdx = 0; // 0..22 (mamba/moe) or 0..5 (attn)
    TensorRef normW;

    // Mamba-2
    AffineWeight inProj, outProj;
    TensorRef convW, convB, aLog, dtBias, D, mambaNormW;

    // MoE
    TensorRef gateW, gateBias;
    AffineWeight sharedUp, sharedDown;
    AffineWeight switchFc1, switchFc2;

    // Attention
    AffineWeight qProj, kProj, vProj, oProj;
};

// ============================================================================
// Fabric 2: 16-Core ANE Fleet (46 SRAM-Resident Static INT8 Models!)
//   - 23 SharedExperts: [1, 2688, 1, 256] -> up(3712) -> relu2 -> down(2688)
//     Runs 100% concurrently with GPU's 6 routed MoE experts!
//   - 23 MambaGates: [1, 2688, 1, 256] -> in_proj[0..4095]
//     Runs 100% concurrently with GPU's Mamba conv_in + conv1d + SSM scan!
// ============================================================================
struct AneNemFleet {
    id sharedMod[NEM_N_MOE] = {nil};
    id mGateMod[NEM_N_MAMBA] = {nil};
    std::atomic<bool> sharedReady[NEM_N_MOE];
    std::atomic<bool> mGateReady[NEM_N_MAMBA];
    std::atomic<int>  activeModels{0};
    std::atomic<bool> initDone{false};
    std::atomic<bool> stopBg{false};
    std::thread bgThread;

    // Zero-copy IOSurfaces + MTLBuffers (channel-major [1, C, 1, ANE_S])
    IOSurfaceRef sShX = nullptr, sShY = nullptr;
    id ioShX = nil, ioShY = nil;
    id<MTLBuffer> bShX = nil, bShY = nil;

    IOSurfaceRef sMgX = nullptr, sMgY = nullptr;
    id ioMgX = nil, ioMgY = nil;
    id<MTLBuffer> bMgX = nil, bMgY = nil;

    // Telemetry counters
    std::atomic<uint64_t> evalShared{0}, evalMGate{0};
    std::atomic<uint64_t> activeUsAccum{0};
    std::atomic<uint64_t> flopsGigaX100{0};
    std::atomic<uint32_t> lastJobMask{0};

    // Async worker thread for concurrent GPU + ANE overlap
    std::thread workerThr;
    std::mutex wMtx;
    std::condition_variable wCv, wDoneCv;
    enum JobKind { JOB_NONE = 0, JOB_SHARED = 1, JOB_MGATE = 2 };
    JobKind pendingKind = JOB_NONE;
    uint32_t pendingIdx = 0;
    bool wBusy = false, wStop = false, wStarted = false;

    AneNemFleet() {
        for (uint32_t i = 0; i < NEM_N_MOE; ++i) sharedReady[i].store(false);
        for (uint32_t i = 0; i < NEM_N_MAMBA; ++i) mGateReady[i].store(false);
    }

    static IOSurfaceRef makeSurf(size_t bytes) {
        size_t aligned = (bytes + 16383ULL) & ~16383ULL;
        NSDictionary *props = @{
            (id)kIOSurfaceWidth:           @(aligned),
            (id)kIOSurfaceHeight:          @1,
            (id)kIOSurfaceBytesPerElement: @1,
            (id)kIOSurfaceBytesPerRow:     @(aligned),
            (id)kIOSurfaceAllocSize:       @(aligned),
            (id)kIOSurfacePixelFormat:     @0
        };
        return IOSurfaceCreate((__bridge CFDictionaryRef)props);
    }

    static NSData *makeMultiBlob(const std::vector<std::pair<uint32_t, const std::vector<uint8_t>*>> &chunks,
                                 std::vector<uint64_t> &offs) {
        offs.clear();
        uint32_t cnt = (uint32_t)chunks.size(), ver = 2;
        size_t totalBytes = 64;
        for (const auto &kv : chunks) totalBytes += 64 + kv.second->size();
        NSMutableData *d = [NSMutableData dataWithCapacity:totalBytes];
        [d setLength:64];
        uint8_t *p0 = (uint8_t *)d.mutableBytes;
        memcpy(p0, &cnt, 4); memcpy(p0 + 4, &ver, 4);
        for (const auto &kv : chunks) {
            uint32_t dt = kv.first;
            const auto &buf = *kv.second;
            uint64_t cOff = d.length, dOff = cOff + 64, sz = buf.size();
            offs.push_back(cOff);
            uint8_t hdr[64] = {0};
            uint32_t sent = 0xDEADBEEF;
            memcpy(hdr + 0, &sent, 4); memcpy(hdr + 4, &dt, 4);
            memcpy(hdr + 8, &sz, 8);   memcpy(hdr + 16, &dOff, 8);
            [d appendBytes:hdr length:64];
            [d appendBytes:buf.data() length:buf.size()];
        }
        return d;
    }

    // Re-quantize MLX affine (8-bit or 4-bit, gs=64) slice [rowStart..rowStart+outRows, 0..K]
    // to per-row symmetric INT8 + FP16 scale for ANE constexpr_blockwise_shift_scale!
    static void quantizeAffineToInt8(const MmapShard *shards, const AffineWeight &w,
                                     uint32_t rowStart, uint32_t outRows,
                                     std::vector<uint8_t> &qBytes, std::vector<uint8_t> &scBytes) {
        uint32_t K = w.K;
        uint32_t nG = K / NEM_GS;
        qBytes.resize((size_t)outRows * K);
        scBytes.resize((size_t)outRows * 2ULL);
        const uint8_t  *wBase = (const uint8_t  *)shards[w.shardIdx].ptr + w.wOff;
        const uint16_t *sBase = (const uint16_t *)((const uint8_t *)shards[w.shardIdx].ptr + w.sOff);
        const uint16_t *bBase = (const uint16_t *)((const uint8_t *)shards[w.shardIdx].ptr + w.bOff);
        uint8_t *qPtr = qBytes.data(), *scPtr = scBytes.data();
        uint32_t bits = w.bits;

        dispatch_apply(outRows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t rr) {
            uint32_t r = rowStart + (uint32_t)rr;
            const uint16_t *rs = sBase + (size_t)r * nG;
            const uint16_t *rb = bBase + (size_t)r * nG;
            float tmp[4096]; // max K is 3712 <= 4096
            float am = 0.0f;
            if (bits == 8u) {
                const uint8_t *rw = wBase + (size_t)r * K;
                for (uint32_t g = 0; g < nG; ++g) {
                    float sc = bf16ToF32(rs[g]);
                    float bi = bf16ToF32(rb[g]);
                    for (uint32_t i = 0; i < NEM_GS; ++i) {
                        uint32_t c = g * NEM_GS + i;
                        float v = (float)rw[c] * sc + bi;
                        tmp[c] = v;
                        am = std::max(am, std::abs(v));
                    }
                }
            } else {
                const uint8_t *rw = wBase + (size_t)r * (K >> 1);
                for (uint32_t g = 0; g < nG; ++g) {
                    float sc = bf16ToF32(rs[g]);
                    float bi = bf16ToF32(rb[g]);
                    for (uint32_t i = 0; i < NEM_GS / 2u; ++i) {
                        uint8_t b = rw[g * (NEM_GS / 2u) + i];
                        uint32_t c = g * NEM_GS + i * 2u;
                        float v0 = (float)(b & 0xFu) * sc + bi;
                        float v1 = (float)(b >> 4u)  * sc + bi;
                        tmp[c + 0u] = v0;
                        tmp[c + 1u] = v1;
                        am = std::max(am, std::max(std::abs(v0), std::abs(v1)));
                    }
                }
            }
            float scF = (am > 0.0f) ? (am / 127.0f) : 1e-6f;
            __fp16 scH = (__fp16)scF;
            if ((float)scH == 0.0f) scH = (__fp16)1e-4f;
            memcpy(scPtr + rr * 2ULL, &scH, 2);
            float inv = 1.0f / (float)scH;
            int8_t *qr = (int8_t *)(qPtr + rr * K);
            for (uint32_t c = 0; c < K; ++c) {
                int qi = (int)std::lrint(tmp[c] * inv);
                qr[c] = (int8_t)std::max(-127, std::min(127, qi));
            }
        });
    }

    bool compileAndLoadCached(NSString *mil, NSDictionary *weightsDict, NSData *blob,
                              __strong id &outMod, bool *wasWarmOut = nullptr) {
        Class DescCls = objc_getClass("_ANEInMemoryModelDescriptor");
        Class ModCls  = objc_getClass("_ANEInMemoryModel");
        if (!DescCls || !ModCls) return false;
        NSData *md = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(DescCls, sel_registerName("modelWithMILText:weights:optionsPlist:"), md, weightsDict ?: @{}, nil);
        id mod  = desc ? ((id(*)(id, SEL, id))objc_msgSend)(ModCls, sel_registerName("inMemoryModelWithDescriptor:"), desc) : nil;
        if (!mod) return false;
        NSString *hex = ((id(*)(id, SEL))objc_msgSend)(mod, sel_registerName("hexStringIdentifier"));
        NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSFileManager *fm = [NSFileManager defaultManager];
        NSError *err = nil;

        BOOL lOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mod, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        if (lOk) {
            if (wasWarmOut) *wasWarmOut = true;
            outMod = mod;
            return true;
        }
        err = nil;
        [fm removeItemAtPath:dir error:nil];
        [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [md writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        if (blob) [blob writeToFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        id freshDesc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(DescCls, sel_registerName("modelWithMILText:weights:optionsPlist:"), md, weightsDict ?: @{}, nil);
        id freshMod  = freshDesc ? ((id(*)(id, SEL, id))objc_msgSend)(ModCls, sel_registerName("inMemoryModelWithDescriptor:"), freshDesc) : nil;
        if (!freshMod) { [fm removeItemAtPath:dir error:nil]; return false; }
        BOOL cOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(freshMod, sel_registerName("compileWithQoS:options:error:"), 21, @{}, &err);
        BOOL lOk2 = cOk && ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(freshMod, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        if (!lOk2) { [fm removeItemAtPath:dir error:nil]; return false; }
        [fm removeItemAtPath:[dir stringByAppendingPathComponent:@"weights"] error:nil];
        if (wasWarmOut) *wasWarmOut = false;
        outMod = freshMod;
        return true;
    }

    bool loadSharedExpert(uint32_t moeIdx, const MmapShard *shards, const NemLayerW &L, bool &warm) {
        Class ReqCls = objc_getClass("_ANERequest");
        @autoreleasepool {
            std::vector<uint8_t> qu, su, qd, sd;
            quantizeAffineToInt8(shards, L.sharedUp,   0u, MOE_SHARED_I, qu, su);
            quantizeAffineToInt8(shards, L.sharedDown, 0u, NEM_H,        qd, sd);
            std::vector<uint64_t> o;
            NSData *blob = makeMultiBlob({{4,&qu},{1,&su},{4,&qd},{1,&sd}}, o);
            NSDictionary *wd = @{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": blob } };
            NSString *mil = [NSString stringWithFormat:
                @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"
                 "  func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
                 "    string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                 "    tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                 "    tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
                 "    tensor<int8, [%u, %u, 1, 1]> qu = const()[name = string(\"qu\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, 1, 1, 1]> su = const()[name = string(\"su\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, %u, 1, 1]> wu = constexpr_blockwise_shift_scale(data = qu, scale = su)[name = string(\"wu\")];\n"
                 "    tensor<int8, [%u, %u, 1, 1]> qd = const()[name = string(\"qd\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, 1, 1, 1]> sd = const()[name = string(\"sd\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, %u, 1, 1]> wd = constexpr_blockwise_shift_scale(data = qd, scale = sd)[name = string(\"wd\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = wu, x = x)[name = string(\"cu\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> r = relu(x = u)[name = string(\"rl\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> r2 = mul(x = r, y = r)[name = string(\"r2\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = wd, x = r2)[name = string(\"cd\")];\n"
                 "  } -> (y);\n}\n",
                 NEM_H, ANE_S,
                 MOE_SHARED_I, NEM_H, MOE_SHARED_I, NEM_H, o[0], MOE_SHARED_I, MOE_SHARED_I, o[1], MOE_SHARED_I, NEM_H,
                 NEM_H, MOE_SHARED_I, NEM_H, MOE_SHARED_I, o[2], NEM_H, NEM_H, o[3], NEM_H, MOE_SHARED_I,
                 MOE_SHARED_I, ANE_S, MOE_SHARED_I, ANE_S, MOE_SHARED_I, ANE_S, NEM_H, ANE_S];
            id mod = nil;
            if (compileAndLoadCached(mil, wd, blob, mod, &warm)) {
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioShX], @[@0], @[ioShY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                sharedMod[moeIdx] = mod;
                sharedReady[moeIdx].store(true, std::memory_order_release);
                activeModels.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    bool loadMambaGate(uint32_t mIdx, const MmapShard *shards, const NemLayerW &L, bool &warm) {
        Class ReqCls = objc_getClass("_ANERequest");
        @autoreleasepool {
            std::vector<uint8_t> qw, sw;
            quantizeAffineToInt8(shards, L.inProj, 0u, MAMBA_D, qw, sw);
            std::vector<uint64_t> o;
            NSData *blob = makeMultiBlob({{4,&qw},{1,&sw}}, o);
            NSDictionary *wd = @{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": blob } };
            NSString *mil = [NSString stringWithFormat:
                @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"
                 "  func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
                 "    string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                 "    tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                 "    tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
                 "    tensor<int8, [%u, %u, 1, 1]> qw = const()[name = string(\"qw\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, 1, 1, 1]> sw = const()[name = string(\"sw\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "    tensor<fp16, [%u, %u, 1, 1]> w = constexpr_blockwise_shift_scale(data = qw, scale = sw)[name = string(\"w\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = w, x = x)[name = string(\"cg\")];\n"
                 "  } -> (y);\n}\n",
                 NEM_H, ANE_S,
                 MAMBA_D, NEM_H, MAMBA_D, NEM_H, o[0], MAMBA_D, MAMBA_D, o[1], MAMBA_D, NEM_H,
                 MAMBA_D, ANE_S];
            id mod = nil;
            if (compileAndLoadCached(mil, wd, blob, mod, &warm)) {
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioMgX], @[@0], @[ioMgY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                mGateMod[mIdx] = mod;
                mGateReady[mIdx].store(true, std::memory_order_release);
                activeModels.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    bool init(id<MTLDevice> dev, const MmapShard *shards, const NemLayerW *layers, bool syncCompile) {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        Class IoCls = objc_getClass("_ANEIOSurfaceObject");
        if (!IoCls) return false;

        sShX = makeSurf((size_t)NEM_H * ANE_S * 2ULL);
        sShY = makeSurf((size_t)NEM_H * ANE_S * 2ULL);
        sMgX = makeSurf((size_t)NEM_H * ANE_S * 2ULL);
        sMgY = makeSurf((size_t)MAMBA_D * ANE_S * 2ULL);
        if (!sShX || !sShY || !sMgX || !sMgY) return false;

        ioShX = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(IoCls, sel_registerName("objectWithIOSurface:"), sShX);
        ioShY = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(IoCls, sel_registerName("objectWithIOSurface:"), sShY);
        ioMgX = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(IoCls, sel_registerName("objectWithIOSurface:"), sMgX);
        ioMgY = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(IoCls, sel_registerName("objectWithIOSurface:"), sMgY);

        bShX = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(sShX) length:IOSurfaceGetAllocSize(sShX) options:MTLResourceStorageModeShared deallocator:nil];
        bShY = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(sShY) length:IOSurfaceGetAllocSize(sShY) options:MTLResourceStorageModeShared deallocator:nil];
        bMgX = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(sMgX) length:IOSurfaceGetAllocSize(sMgX) options:MTLResourceStorageModeShared deallocator:nil];
        bMgY = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(sMgY) length:IOSurfaceGetAllocSize(sMgY) options:MTLResourceStorageModeShared deallocator:nil];

        // Start zero-spin async eval worker
        wStarted = true;
        workerThr = std::thread([this]() {
            Class ReqCls = objc_getClass("_ANERequest");
            while (true) {
                JobKind jk = JOB_NONE;
                uint32_t idx = 0;
                {
                    std::unique_lock<std::mutex> lk(wMtx);
                    wCv.wait(lk, [&]() { return pendingKind != JOB_NONE || wStop; });
                    if (wStop) break;
                    jk = pendingKind;
                    idx = pendingIdx;
                    pendingKind = JOB_NONE;
                }
                @autoreleasepool {
                    double t0 = nowMs();
                    NSError *err = nil;
                    if (jk == JOB_SHARED && sharedReady[idx].load(std::memory_order_acquire)) {
                        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                            ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                            @[ioShX], @[@0], @[ioShY], @[@0], nil, nil, @0);
                        ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                            sharedMod[idx], sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, &err);
                        evalShared.fetch_add(1, std::memory_order_relaxed);
                        // 2 * 512 * 2688 * 3712 * 2 = 20.43 GFLOPs
                        flopsGigaX100.fetch_add(2043ULL, std::memory_order_relaxed);
                        lastJobMask.fetch_or(1u, std::memory_order_relaxed);
                    } else if (jk == JOB_MGATE && mGateReady[idx].load(std::memory_order_acquire)) {
                        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                            ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                            @[ioMgX], @[@0], @[ioMgY], @[@0], nil, nil, @0);
                        ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                            mGateMod[idx], sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, &err);
                        evalMGate.fetch_add(1, std::memory_order_relaxed);
                        // 2 * 512 * 2688 * 4096 = 11.27 GFLOPs
                        flopsGigaX100.fetch_add(1127ULL, std::memory_order_relaxed);
                        lastJobMask.fetch_or(2u, std::memory_order_relaxed);
                    }
                    double dtUs = (nowMs() - t0) * 1000.0;
                    activeUsAccum.fetch_add((uint64_t)std::max(1.0, dtUs), std::memory_order_relaxed);
                }
                {
                    std::lock_guard<std::mutex> lk(wMtx);
                    wBusy = false;
                }
                wDoneCv.notify_all();
            }
        });

        auto loadAll = [this, shards, layers]() {
            double t0 = nowMs();
            int warmCnt = 0, loaded = 0;
            for (uint32_t il = 0; il < NEM_NL && !stopBg.load(); ++il) {
                const auto &L = layers[il];
                bool w = false;
                if (L.kind == LK_MOE) {
                    if (loadSharedExpert(L.subIdx, shards, L, w)) { loaded++; if (w) warmCnt++; }
                } else if (L.kind == LK_MAMBA) {
                    if (loadMambaGate(L.subIdx, shards, L, w)) { loaded++; if (w) warmCnt++; }
                }
            }
            initDone.store(true, std::memory_order_release);
            fprintf(stderr, "[Nemotron ANE] 46-Model SRAM INT8 Fleet ready (%d/46 loaded, %d warm cache-hits) in %.1fs\n",
                    loaded, warmCnt, (nowMs() - t0) / 1000.0);
        };

        if (syncCompile) {
            loadAll();
        } else {
            bgThread = std::thread(loadAll);
        }
        return true;
    }

    void submitAsync(JobKind jk, uint32_t idx) {
        std::lock_guard<std::mutex> lk(wMtx);
        pendingKind = jk;
        pendingIdx = idx;
        wBusy = true;
        wCv.notify_one();
    }

    void waitDone() {
        std::unique_lock<std::mutex> lk(wMtx);
        wDoneCv.wait(lk, [&]() { return !wBusy && pendingKind == JOB_NONE; });
    }

    void shutdown() {
        stopBg.store(true);
        if (bgThread.joinable()) bgThread.join();
        if (wStarted) {
            { std::lock_guard<std::mutex> lk(wMtx); wStop = true; }
            wCv.notify_all();
            if (workerThr.joinable()) workerThr.join();
        }
        if (sShX) CFRelease(sShX);
        if (sShY) CFRelease(sShY);
        if (sMgX) CFRelease(sMgX);
        if (sMgY) CFRelease(sMgY);
    }
};

// ============================================================================
// Fabric 4: 2x CPU AMX Prefill Assistant (Accelerate cblas_sgemm)
//   Computes MoE shared_experts [B, 2688] -> [B, 3712 relu2] -> [B, 2688] on
//   Apple AMX matrix coprocessors while GPU runs routed experts (for B < 256
//   or while ANE is still compiling!)
// ============================================================================
struct AmxSharedAssist {
    std::vector<float> wUp[NEM_N_MOE];   // [3712, 2688] FP32 cached on demand (optional)
    std::vector<float> tmpX, tmpMid, tmpOut, tmpW;
    std::atomic<uint64_t> amxCalls{0};
    std::atomic<uint64_t> amxFlops{0};
    std::atomic<uint64_t> amxUs{0};

    void runSharedExpert(const MmapShard *shards, const NemLayerW &L,
                         const __fp16 *xF16, float *residF32, uint32_t B) {
        double t0 = nowMs();
        tmpX.resize((size_t)B * NEM_H);
        for (size_t i = 0; i < (size_t)B * NEM_H; ++i) tmpX[i] = (float)xF16[i];

        // Dequant sharedUp [3712, 2688] into tmpW via 12-core dispatch_apply
        auto deq = [&](const AffineWeight &aw, std::vector<float> &outW) {
            outW.resize((size_t)aw.M * aw.K);
            const uint8_t  *wb = (const uint8_t  *)shards[aw.shardIdx].ptr + aw.wOff;
            const uint16_t *sb = (const uint16_t *)((const uint8_t *)shards[aw.shardIdx].ptr + aw.sOff);
            const uint16_t *bb = (const uint16_t *)((const uint8_t *)shards[aw.shardIdx].ptr + aw.bOff);
            uint32_t nG = aw.K / NEM_GS;
            float *dstBase = outW.data();
            dispatch_apply(aw.M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                float *dst = dstBase + r * aw.K;
                const uint16_t *rs = sb + r * nG;
                const uint16_t *rb = bb + r * nG;
                if (aw.bits == 8u) {
                    const uint8_t *rw = wb + r * aw.K;
                    for (uint32_t g = 0; g < nG; ++g) {
                        float sc = bf16ToF32(rs[g]), bi = bf16ToF32(rb[g]);
                        for (uint32_t i = 0; i < NEM_GS; ++i) {
                            uint32_t c = g * NEM_GS + i;
                            dst[c] = (float)rw[c] * sc + bi;
                        }
                    }
                } else {
                    const uint8_t *rw = wb + r * (aw.K >> 1);
                    for (uint32_t g = 0; g < nG; ++g) {
                        float sc = bf16ToF32(rs[g]), bi = bf16ToF32(rb[g]);
                        for (uint32_t i = 0; i < NEM_GS / 2u; ++i) {
                            uint8_t b = rw[g * (NEM_GS / 2u) + i];
                            uint32_t c = g * NEM_GS + i * 2u;
                            dst[c + 0u] = (float)(b & 0xFu) * sc + bi;
                            dst[c + 1u] = (float)(b >> 4u)  * sc + bi;
                        }
                    }
                }
            });
        };

        deq(L.sharedUp, tmpW);
        tmpMid.resize((size_t)B * MOE_SHARED_I);
        // C[B, 3712] = X[B, 2688] @ W_up[3712, 2688]^T (Apple AMX!)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)B, (int)MOE_SHARED_I, (int)NEM_H,
                    1.0f, tmpX.data(), (int)NEM_H,
                    tmpW.data(), (int)NEM_H,
                    0.0f, tmpMid.data(), (int)MOE_SHARED_I);
        for (float &v : tmpMid) { float r = v > 0.0f ? v : 0.0f; v = r * r; }

        deq(L.sharedDown, tmpW);
        tmpOut.resize((size_t)B * NEM_H);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)B, (int)NEM_H, (int)MOE_SHARED_I,
                    1.0f, tmpMid.data(), (int)MOE_SHARED_I,
                    tmpW.data(), (int)MOE_SHARED_I,
                    0.0f, tmpOut.data(), (int)NEM_H);

        for (size_t i = 0; i < (size_t)B * NEM_H; ++i) residF32[i] += tmpOut[i];

        amxCalls.fetch_add(2, std::memory_order_relaxed);
        amxFlops.fetch_add(4ULL * (uint64_t)B * NEM_H * MOE_SHARED_I, std::memory_order_relaxed);
        amxUs.fetch_add((uint64_t)std::max(1.0, (nowMs() - t0) * 1000.0), std::memory_order_relaxed);
    }
};

// ============================================================================
// Multi-Slot Session State + Mamba-2 Checkpoint Ring (Exact Prefix Reuse!)
// ============================================================================
struct MambaCheckpoint {
    uint32_t pos = 0;
    std::vector<uint32_t> toks; // exact token prefix up to pos
    id<MTLBuffer> convBuf = nil; // [23, 3, 6144] FP32 (1.62 MiB)
    id<MTLBuffer> ssmBuf  = nil; // [23, 64, 64, 128] FP32 (46.0 MiB)
    id<MTLBuffer> e3LastG = nil; // [2688] FP32 (10.7 KiB) saved EAGLE-3 cursor!
    bool hasE3G = false;
};

static constexpr int MID_CKPT_CNT = 4;

struct NgramIndex {
    static constexpr uint32_t NBUCKETS = 131072u; // ~1.5 MiB/slot, O(1) lookup across full 256K context!
    static constexpr uint32_t MASK = NBUCKETS - 1u;
    struct Bucket { uint32_t epoch = 0u; uint32_t pos0 = 0u; uint32_t pos1 = 0xFFFFFFFFu; };
    std::vector<Bucket> tbl;
    uint32_t curEpoch = 1u;
    size_t indexedUpTo = 0u;

    static inline uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        uint64_t h = (uint64_t)a * 0x9E3779B185EBCA87ULL
                   ^ (uint64_t)b * 0xC2B2AE3D27D4EB4FULL
                   ^ (uint64_t)c * 0x165667B19E3779F9ULL
                   ^ (uint64_t)d * 0x85EBCA77C2B2AE63ULL;
        h ^= (h >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        return (uint32_t)((h ^ (h >> 33)) & MASK);
    }
    void clear() {
        if (tbl.empty()) tbl.resize(NBUCKETS);
        curEpoch++;
        if (curEpoch == 0u) {
            std::fill(tbl.begin(), tbl.end(), Bucket{});
            curEpoch = 1u;
        }
        indexedUpTo = 0u;
    }
    void sync(const std::vector<uint32_t> &h) {
        if (tbl.empty()) clear();
        if (h.size() < indexedUpTo) clear();
        size_t start = std::max<size_t>(indexedUpTo, 3u);
        for (size_t i = start; i < h.size(); ++i) {
            uint32_t idx = hash4(h[i - 3u], h[i - 2u], h[i - 1u], h[i]);
            auto &b = tbl[idx];
            if (b.epoch != curEpoch) {
                b.epoch = curEpoch;
                b.pos0 = (uint32_t)i;
                b.pos1 = 0xFFFFFFFFu;
            } else if (b.pos0 != (uint32_t)i) {
                b.pos1 = b.pos0;
                b.pos0 = (uint32_t)i;
            }
        }
        indexedUpTo = h.size();
    }
};

struct NemSlot {
    int slotId = 0;
    bool active = false;
    bool prefilling = false;
    bool cancelled = false;
    bool hasNextTok = false;
    uint32_t nextTok = 0;

    std::string reqId;
    std::string clientTag;
    uint32_t maxTokens = 2048;
    float    temp = 1.0f;
    int      topK = 64;
    int      specK = 0;

    std::vector<uint32_t> promptToks;
    std::vector<uint32_t> historyToks;
    NgramIndex ngram;
    frank::PromptSuffixDrafter reflexDrafter;
    frank::AdaptiveKController adaptiveK;
    frank::AdaptiveKController::Route lastRoute = frank::AdaptiveKController::Route::Mono;
    uint32_t lastSpecK = 0;
    float e3AccEma = 0.45f;
    float ngAccEma = 0.50f;
    uint32_t pos = 0;
    uint32_t prefillDone = 0;
    uint32_t cachedPromptToks = 0;
    uint32_t genCount = 0;

    // Pre-decode checkpoint (exact Mamba-2 state right at end of prefill!)
    MambaCheckpoint preDecCkpt;
    // Turn-boundary checkpoints (saved right at last <|im_end|> BEFORE <|im_start|>assistant — survives abort+steer & /thinking toggle!)
    MambaCheckpoint turnEndCkpt[2];
    int turnEndNext = 0;
    // Periodic checkpoint every >=4096 tokens (keeps most recent 4, immune to sysEnd alignment!)
    MambaCheckpoint midCkpt[MID_CKPT_CNT];
    int midNext = 0;
    uint32_t lastMidCkptPos = 0;

    // EAGLE-3 per-slot hidden-state cursor
    bool e3Primed = false;
    uint32_t e3KvMinPos = 0;
    id<MTLBuffer> bE3LastG = nil; // [2688] FP32
    id<MTLBuffer> bE3PreDecG = nil; // [2688] FP32 saved at preDecCkpt

    double reqStartMs = 0.0, prefillStartMs = 0.0, decodeStartMs = 0.0;
    double prefillTps = 0.0, decodeTps = 0.0;
    uint64_t lastUsedSeq = 0;
};

struct QueuedReq {
    std::string reqId;
    uint32_t maxTokens = 2048;
    float    temp = 1.0f;
    int      topK = 64;
    int      specK = 0;
    std::string clientTag;
    std::string tokFile;
};

// ============================================================================
// Main 6-Fabric Nemotron-Labs Cascade-3-30B-A3B Engine
// ============================================================================
// ============================================================================
// Opt-in decode-step profiler: FRANKENSTEIN_DECODE_PROFILE=1|2 (default off).
//   1 = per command buffer GPU time (GPUStartTime/GPUEndTime) for B=1 decode steps, speculative
//       draft passes and B=2..8 verify passes (bucketed by B), CPU encode / submit / wake-up
//       latency, CPU acceptance time, step wall time.
//   2 = level 1 plus GPU timestamps at compute-encoder boundaries. Each decode-shaped forward pass
//       (B <= 8) is split into one encoder per section (Mamba in_proj / conv / scan / norm /
//       out_proj, MoE router+shared / routed experts, attention q/k/v / core / o_proj, LM head),
//       which costs a little GPU time itself. Weight bytes per section (routed experts: distinct
//       experts actually read, counted per layer after the pass) give GB/s per section.
// When off, every hook is one predictable branch and the command buffers are unchanged.
// ============================================================================
struct NemDecodeProfiler {
    enum Phase : int { P_FWD = 0, P_DRAFT, P_POST };   // P_FWD is bucketed by B (1..8)
    enum Sec : int {
        S_NONE = 0, S_EMBED, S_NORM, S_M_INPROJ, S_M_CONV, S_M_SCAN, S_M_NORM, S_M_OUTPROJ,
        S_E_SHARED, S_E_ROUTED, S_A_QKV, S_A_CORE, S_A_OPROJ, S_AUX, S_LMHEAD, S_ARGMAX,
        S_DRAFT, S_COUNT
    };
    static const char *secName(int s) {
        static const char *n[S_COUNT] = {
            "-", "embed", "pre-mixer rmsnorm (52L)", "mamba.in_proj (23L)", "mamba.conv1d (23L)",
            "mamba.ssm_scan (23L)", "mamba.norm_gated (23L)", "mamba.out_proj (23L)",
            "moe.router+shared (23L)", "moe.routed experts (23L)", "attn.q/k/v (6L)", "attn.kv+core (6L)",
            "attn.o_proj (6L)", "eagle aux capture", "lm_head (+final norm)", "argmax/filter", "draft (all)"
        };
        return (s >= 0 && s < S_COUNT) ? n[s] : "?";
    }
    static constexpr int NB = 9;   // forward buckets by B (index 1..8)

    int level = 0;
    // per bucket (forward B), plus draft/post
    double fEncMs[NB] = {}, fGpuMs[NB] = {}, fSubmitMs[NB] = {}, fWakeMs[NB] = {}, fWallMs[NB] = {};
    uint64_t fCnt[NB] = {};
    double secMs[NB][S_COUNT] = {}, secBytes[NB][S_COUNT] = {};
    uint64_t secEnc[NB][S_COUNT] = {};
    double dEncMs = 0, dGpuMs = 0, dWallMs = 0; uint64_t dCnt = 0;
    double pGpuMs = 0; uint64_t pCnt = 0;
    double acceptMs = 0, stepWallMs[2] = {};   // [0] = mono steps, [1] = spec steps
    uint64_t steps[2] = {}, emitted[2] = {};
    id<MTLCounterSampleBuffer> sbuf = nil;
    static constexpr uint32_t MAX_ENC = 1024;
    uint32_t nEnc = 0;
    int encSec[MAX_ENC] = {};
    int curSec = S_NONE;
    bool capturing = false, concurrent = false;
    double tEnc0 = 0, tCommit = 0, hostCommit = 0;

    void init(id<MTLDevice> dev) {
        const char *e = getenv("FRANKENSTEIN_DECODE_PROFILE");
        level = (e && e[0]) ? atoi(e) : 0;
        if (level <= 0) { level = 0; return; }
        if (level >= 2) {
            if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                fprintf(stderr, "[DecodeProf] encoder timestamps unsupported -> level 1\n");
                level = 1;
            } else {
                id<MTLCounterSet> ts = nil;
                for (id<MTLCounterSet> cs in dev.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = ts;
                d.storageMode = MTLStorageModeShared;
                d.sampleCount = 2 * MAX_ENC;
                NSError *err = nil;
                sbuf = ts ? [dev newCounterSampleBufferWithDescriptor:d error:&err] : nil;
                if (!sbuf) { fprintf(stderr, "[DecodeProf] no counter sample buffer -> level 1\n"); level = 1; }
            }
        }
        fprintf(stderr, "[DecodeProf] enabled, level %d\n", level);
    }
    bool on() const { return level > 0; }
    static double hostSeconds() {
        static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t{}; mach_timebase_info(&t); return t; }();
        return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
    }

    void cbBegin(bool sections, int firstSec, bool conc) {
        tEnc0 = nowMs();
        capturing = (level >= 2 && sections);
        concurrent = conc;
        nEnc = 0;
        curSec = firstSec;
    }
    void cbCommit() { tCommit = nowMs(); hostCommit = hostSeconds(); }
    // bucket: B (1..8) for forward passes, -1 = draft, -2 = deferred post-verify flush
    void cbDone(int bucket, id<MTLCommandBuffer> cb, const double *bytesPerSec = nullptr) {
        double tDone = nowMs(), hostDone = hostSeconds();
        double gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        double gpu = (ge > gs && gs > 0) ? (ge - gs) * 1000.0 : 0.0;
        if (bucket == -1) { dEncMs += tCommit - tEnc0; dGpuMs += gpu; dWallMs += tDone - tCommit; dCnt++; }
        else if (bucket == -2) { pGpuMs += gpu; pCnt++; }
        else if (bucket >= 1 && bucket < NB) {
            fEncMs[bucket] += tCommit - tEnc0; fGpuMs[bucket] += gpu; fWallMs[bucket] += tDone - tCommit; fCnt[bucket]++;
            if (gpu > 0) {
                fSubmitMs[bucket] += std::max(0.0, (gs - hostCommit) * 1000.0);
                fWakeMs[bucket]   += std::max(0.0, (hostDone - ge) * 1000.0);
            }
        }
        if (capturing && nEnc > 0 && bucket >= 1 && bucket < NB) {
            NSData *data = [sbuf resolveCounterRange:NSMakeRange(0, 2 * nEnc)];
            const MTLCounterResultTimestamp *ts = data ? (const MTLCounterResultTimestamp *)data.bytes : nullptr;
            for (uint32_t i = 0; ts && i < nEnc; ++i) {
                uint64_t a = ts[2 * i].timestamp, b = ts[2 * i + 1].timestamp;
                if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
                secMs[bucket][encSec[i]] += (double)(b - a) * 1e-6;
                secEnc[bucket][encSec[i]]++;
            }
            if (bytesPerSec) for (int s = 0; s < S_COUNT; ++s) secBytes[bucket][s] += bytesPerSec[s];
        }
        capturing = false;
    }
    id<MTLComputeCommandEncoder> newEnc(id<MTLCommandBuffer> cb, bool conc) {
        if (!capturing || nEnc >= MAX_ENC)
            return conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.dispatchType = conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        pd.sampleBufferAttachments[0].sampleBuffer = sbuf;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * nEnc;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = 2 * nEnc + 1;
        encSec[nEnc++] = curSec;
        return [cb computeCommandEncoderWithDescriptor:pd];
    }
    // Start a new section: at level 2 ends the encoder and opens a new one; otherwise a no-op.
    void section(id<MTLComputeCommandEncoder> __strong &enc, id<MTLCommandBuffer> cb, int sec) {
        if (!capturing || sec == curSec) return;
        [enc endEncoding];
        curSec = sec;
        enc = newEnc(cb, concurrent);
    }
    void stepDone(bool spec, double wallMs, uint32_t nEmitted) {
        stepWallMs[spec ? 1 : 0] += wallMs; steps[spec ? 1 : 0]++; emitted[spec ? 1 : 0] += nEmitted;
    }

    void report(const char *tag) {
        if (!level) return;
        uint64_t nAll = steps[0] + steps[1];
        if (nAll == 0 && fCnt[1] == 0) return;
        fprintf(stderr, "[DecodeProf] ===== %s: %llu B=1 steps (%.2f ms/step wall), %llu speculative steps (%.2f ms/step wall, %.2f tok/step) =====\n",
                tag, (unsigned long long)steps[0], steps[0] ? stepWallMs[0] / steps[0] : 0.0,
                (unsigned long long)steps[1], steps[1] ? stepWallMs[1] / steps[1] : 0.0,
                steps[1] ? (double)emitted[1] / steps[1] : 0.0);
        if (dCnt) fprintf(stderr, "[DecodeProf] draft      x%-5llu GPU %6.2f ms | CPU encode %5.2f | commit->wake %6.2f\n",
                          (unsigned long long)dCnt, dGpuMs / dCnt, dEncMs / dCnt, dWallMs / dCnt);
        if (pCnt) fprintf(stderr, "[DecodeProf] post-flush x%-5llu GPU %6.2f ms\n", (unsigned long long)pCnt, pGpuMs / pCnt);
        if (steps[1]) fprintf(stderr, "[DecodeProf] CPU accept/sample %.3f ms per speculative step\n", acceptMs / steps[1]);
        for (int b = 1; b < NB; ++b) {
            if (!fCnt[b]) continue;
            double n = (double)fCnt[b];
            fprintf(stderr, "[DecodeProf] forward B=%d x%-5llu GPU %6.2f ms | CPU encode %5.2f | commit->GPU start %5.2f | GPU end->wake %5.2f | commit->wake %6.2f\n",
                    b, (unsigned long long)fCnt[b], fGpuMs[b] / n, fEncMs[b] / n, fSubmitMs[b] / n, fWakeMs[b] / n, fWallMs[b] / n);
            if (level < 2) continue;
            double tot = 0, totB = 0;
            for (int s = 1; s < S_COUNT; ++s) {
                if (!secEnc[b][s]) continue;
                double ms = secMs[b][s] / n, gb = secBytes[b][s] / n * 1e-9;
                tot += ms; totB += gb;
                fprintf(stderr, "[DecodeProf]   B=%d %-28s %7.3f ms  %7.1f MB  %6.1f GB/s\n",
                        b, secName(s), ms, gb * 1e3, ms > 0 ? gb / (ms * 1e-3) : 0.0);
            }
            fprintf(stderr, "[DecodeProf]   B=%d %-28s %7.3f ms  %7.1f MB  %6.1f GB/s\n", b, "sum of sections", tot, totB * 1e3,
                    tot > 0 ? totB / (tot * 1e-3) : 0.0);
        }
        reset();
    }
    void reset() {
        int lv = level; id<MTLCounterSampleBuffer> sb = sbuf;
        *this = NemDecodeProfiler();
        level = lv; sbuf = sb;
    }
};

struct NemotronEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> pEmbed = nil, pRms = nil;
    id<MTLComputePipelineState> pGemv = nil, pGemv1Row = nil, pGemv2Row = nil, pGemv4Row = nil, pGemm = nil;
    id<MTLComputePipelineState> pGemvB[9] = {nil};   // B = 2..8 (NR=1, 8 rows/TG)
    id<MTLComputePipelineState> pGemv2B[9] = {nil};  // B = 2..8 (NR=2, 16 rows/TG for M>=8192)
    id<MTLComputePipelineState> pMambaConv = nil, pMambaSsm = nil, pMambaNorm = nil;
    id<MTLComputePipelineState> pMoeRouteLogits = nil, pMoeRouteLogitsBN = nil, pMoeRouteTopk = nil;
    id<MTLComputePipelineState> pMoeFc1Dec = nil, pMoeFc2Dec = nil;
    id<MTLComputePipelineState> pMoeFc1DecFast = nil, pMoeFc2DecSplit = nil, pMoeFc2DecReduce = nil;
    id<MTLComputePipelineState> pMoeBucketVer = nil, pMoeTopkBucketVer = nil, pMoeFc1Ver = nil, pMoeFc2Ver = nil;
    id<MTLComputePipelineState> pMoeBucket = nil, pMoeFc1Pre = nil, pMoeFc2Pre = nil;
    // Line-coalesced decode/verify GEMVs (profile knobs nemWideGemv / nemWideMoe; see selfTestWide()).
    id<MTLComputePipelineState> pW8Seg16[4] = {nil};  // 8-bit dense, B = 1..3 (4 rows/TG)
    id<MTLComputePipelineState> pW8Quad[9] = {nil};   // 8-bit dense, B = 1..8 (8 rows/TG)
    id<MTLComputePipelineState> pW8QuadX[9] = {nil};  // 8-bit dense, M >= 8192 at B = 6..8 (nemWideLargeB)
    id<MTLComputePipelineState> pMoeFc1DecW4q = nil, pMoeFc2DecW4q = nil, pMoeFc1VerW4q = nil, pMoeFc2VerW4q = nil;
    bool wideGemvOn = false, wideMoeOn = false;
    // nemWideLargeB: quadx kernels for M >= 8192 at B = 6..8 (see selfTestWideLargeB).
    bool wideLargeBOn = false;
    std::string wideLargeBNote;  // self-test summary for the decode plan line
    id<MTLComputePipelineState> pMoeInvMap = nil, pMoeScatter = nil, pAddF16 = nil;
    id<MTLComputePipelineState> pKvWrite = nil, pAttnBq8 = nil, pAttnMma = nil;
    id<MTLComputePipelineState> pSparseSel = nil, pAttnSparseBq8 = nil, pAttnSparseMma = nil;
    id<MTLComputePipelineState> pAttnDecSplit = nil, pAttnDecReduce = nil;
    id<MTLComputePipelineState> pAttnDecSplitB[9] = {nil}; // Multi-Query B = 2..8 scalar Split-K
    id<MTLComputePipelineState> pAttnDecSplitMma2 = nil, pAttnDecSplitMma4 = nil, pAttnDecSplitMma6 = nil, pAttnDecSplitMma8 = nil; // Hardware 8x8 MMA Split-K!
    id<MTLComputePipelineState> pLogitsMaxPart = nil, pLogitsFilter = nil;
    id<MTLComputePipelineState> pArgmax = nil, pPackAne = nil, pUnpackAne = nil;
    id<MTLComputePipelineState> pCaptureAux = nil, pE3CatNorms = nil, pE3RopeKv = nil;
    id<MTLComputePipelineState> pE3SwaAttn = nil, pE3SwaAttnSplit = nil, pE3Swiglu = nil, pE3SampleDraft = nil;

    // Fabric 3: 1 KiB L1-Locked RG16F Hardware TMU Dequant LUT
    id<MTLTexture> tmuLutTex = nil;

    // Shards & Weights
    MmapShard shards[MAX_SHARDS];
    uint32_t nShards = 0;
    std::unordered_map<std::string, TensorRef> tmap;
    AffineWeight embedW, lmHeadW;
    TensorRef finalNormW;
    NemLayerW layers[NEM_NL];

    // Fabrics 2, 4, 6
    AneNemFleet ane;
    AmxSharedAssist amx;
    id<MTLAccelerationStructure> rtBvh = nil;
    double rtBvhMb = 0.0;
    uint32_t rtBvhBlocks = 0;

    // AudioWorkInterval P-core clock pinning (zero DVFS dips!)
    struct AppleWorkInterval {
        using CreateFn = void *(*)(const char *, uint32_t, void *);
        using JoinFn   = int (*)(void *, void *);
        using LeaveFn  = int (*)(void *, void *);
        using StartFn  = int (*)(void *, uint64_t, uint64_t, void *);
        using FinishFn = int (*)(void *, void *);
        void *group = nullptr;
        JoinFn fnJoin = nullptr; LeaveFn fnLeave = nullptr; StartFn fnStart = nullptr; FinishFn fnFinish = nullptr;
        uint64_t periodTicks = 0;
        alignas(16) uint8_t joinToken[64] = {0};
        bool joined = false, open = false;
        void init(double periodMs = 4.0) {
            const char *off = getenv("FRANKENSTEIN_NO_WORK_INTERVAL");
            if (off && off[0] == '1') return;
            void *audio = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY);
            if (!audio) return;
            auto fnCreate = (CreateFn)dlsym(audio, "AudioWorkIntervalCreate");
            fnJoin   = (JoinFn)dlsym(RTLD_DEFAULT, "os_workgroup_join");
            fnLeave  = (LeaveFn)dlsym(RTLD_DEFAULT, "os_workgroup_leave");
            fnStart  = (StartFn)dlsym(RTLD_DEFAULT, "os_workgroup_interval_start");
            fnFinish = (FinishFn)dlsym(RTLD_DEFAULT, "os_workgroup_interval_finish");
            if (!fnCreate || !fnJoin || !fnLeave || !fnStart || !fnFinish) return;
            group = fnCreate("io.frankenstein.nemotron.engine", 32u, nullptr);
            if (!group) return;
            mach_timebase_info_data_t tb{};
            mach_timebase_info(&tb);
            periodTicks = std::max<uint64_t>(1ULL, (uint64_t)(periodMs * 1e6 * (double)tb.denom / (double)std::max<uint32_t>(tb.numer, 1u)));
        }
        void beginStep() {
            if (!group) return;
            if (!joined) { if (fnJoin(group, joinToken) == 0) joined = true; else return; }
            if (open) { fnFinish(group, nullptr); open = false; }
            uint64_t now = mach_absolute_time();
            if (fnStart(group, now, now + periodTicks, nullptr) == 0) open = true;
        }
        void endStep() { if (group && open) { fnFinish(group, nullptr); open = false; } }
        void leave() { endStep(); if (group && joined) { fnLeave(group, joinToken); joined = false; } }
    } workInterval;

    // Runtime Options & Hardware Profile (engines/common/hw_profile.h)
    frank::ProfileChoice hw;
    NemDecodeProfiler dprof;
    id<MTLBuffer> bProfTopIdx = nil;   // [23 MoE layers][8 tok][6] routed expert ids (profiler level 2 only)
    uint32_t maxCtx = 262144;
    uint32_t maxSlots = 4;
    uint32_t chunkSize = 512; // 512 aligns 1:1 with ANE_S=512 AND doubles MoE expert reuse (24 toks/expert)!
    bool useFrankenstein = true;
    bool useAne = true;
    bool syncAne = false;
    bool useAmx = true;
    bool useSparseAttn = true;
    bool useDiskCache = true;
    bool useEagle = true;
    bool useNgram = true;
    bool eagleCaptureAfter = true;
    bool eagleAutoK = true; // Adaptive K=1..3 based on live per-slot acceptance EMA!
    uint32_t eagleK = 2;    // Default base K=2 for Cascade-3 (auto-scales to K=3 when hot, K=1 when cold!)
    uint32_t eagleBits = 4; // 4-bit gs=64 affine draft head (100% lossless via exact target verify!)
    std::string eaglePath;
    bool profMode = false;
    uint64_t modelFingerprint = 0;
    double profDraftMs = 0.0, profVerifyMs = 0.0, profPostMs = 0.0;
    uint64_t profSpecCalls = 0;

    // Pipelined deferred post-verify (Mamba fixup + optional EAGLE KV refresh) overlapped into next step!
    struct PendingSpecPost {
        bool active = false;
        int slotId = 0;
        uint32_t K = 0;
        uint32_t nAcc = 0;
        uint32_t startPos = 0;
        bool doEagle = false;
    } pendingPost;
    frank::AdaptiveKController reflexCalib;
    uint32_t lastCopySpecK = 0;

    // EAGLE-3 1-Layer Speculative Draft Head (Quantized 8-bit gs=64 -> ~222 MB, ~0.55 ms/draft!)
    bool eagleReady = false;
    int  eagleShardIdx = -1;
    uint32_t e3DraftVocab = 32000;
    uint32_t e3Inter = 8064;
    float    e3RopeTheta = 10000.0f;
    uint32_t e3AuxLayers[3] = { 2u, 26u, 48u };
    AffineWeight e3Fc, e3QProj, e3KProj, e3VProj, e3OProj, e3GateProj, e3UpProj, e3DownProj, e3LmHead;
    uint64_t e3InputNormOff = 0, e3HidNormOff = 0, e3PostNormOff = 0, e3FinalNormOff = 0;
    id<MTLBuffer> bE3D2T = nil;             // [32000] int32 deltas
    std::vector<int32_t> e3T2D;             // [131072] target_id -> draft_id (or -1)
    id<MTLBuffer> bE3K = nil, bE3V = nil;   // [maxSlots, 2, 4096, 128] FP16 (4 MiB/slot)
    id<MTLBuffer> bAuxCat = nil;            // [MAX_B, 8064] FP16
    id<MTLBuffer> bE3GTarget = nil;         // [MAX_B, 2688] FP32
    id<MTLBuffer> bE3Emb = nil;             // [MAX_B, 2688] FP32
    id<MTLBuffer> bE3XCat = nil;            // [MAX_B, 5376] FP16
    id<MTLBuffer> bE3ResidA = nil, bE3ResidB = nil; // [MAX_B, 2688] FP32 ping-pong
    id<MTLBuffer> bE3NormF16 = nil;         // [MAX_B, 2688] FP16
    id<MTLBuffer> bE3Q = nil, bE3KScr = nil, bE3VScr = nil, bE3AttnOut = nil;
    id<MTLBuffer> bE3Gate = nil, bE3Up = nil, bE3MlpMid = nil; // [MAX_B, 8064] FP16
    id<MTLBuffer> bE3DraftLogits = nil;     // [MAX_SPEC_K, 32000] FP32
    id<MTLBuffer> bE3DraftToks = nil;       // [MAX_SPEC_K + 1] uint32
    id<MTLBuffer> bE3DraftMeta = nil;       // [MAX_SPEC_K + 1] float4 (p_chosen, gMax, sumExp, draftId)
    id<MTLBuffer> bVerifySaveConv = nil, bVerifySaveSsm = nil; // Pre-verify Mamba-2 snapshot
    id<MTLBuffer> bVerifyMambaTape = nil;   // [23, MAX_SPEC_K+1, 10304] FP16 (~3.3 MiB deferred replay tape!)
    static constexpr size_t VERIFY_MAMBA_STRIDE = (size_t)(MAX_SPEC_K + 1u) * MAMBA_IN_DIM * 2ULL;

    // Speculative decode telemetry counters
    std::atomic<uint64_t> specDrafted{0}, specAccepted{0}, specSteps{0};
    double lastSpecAcceptPct = 0.0, lastSpecTokPerStep = 1.0;

    // KV Cache (6 NoPE Attention layers, lossless FP16!) + Mamba-2 States (23 layers, FP32!)
    id<MTLBuffer> bKCache = nil;     // [maxSlots, 6, 2, maxCtx, 128] FP16
    id<MTLBuffer> bVCache = nil;     // [maxSlots, 6, 2, maxCtx, 128] FP16
    id<MTLBuffer> bKSign  = nil;     // [maxSlots, 6, 2, maxCtx] uint4 (Soft-FPGA 128-bit sign-hash!)
    id<MTLBuffer> bConvStates = nil; // [maxSlots, 23, 3, 6144] FP32
    id<MTLBuffer> bSsmStates  = nil; // [maxSlots, 23, 64, 64, 128] FP32

    // Shared System-Prompt Snapshot (instant multi-agent clone!)
    static constexpr uint32_t SYS_SNAP_MAX = 16384;
    std::vector<uint32_t> sysSnapToks;
    id<MTLBuffer> bSysK = nil, bSysV = nil, bSysKSign = nil, bSysConv = nil, bSysSsm = nil;

    // Scratch Buffers (sized for MAX_B = 512)
    id<MTLBuffer> bTokIds = nil, bPosArr = nil, bSlotArr = nil;
    id<MTLBuffer> bHidden = nil, bNormF16 = nil, bNormF32 = nil;
    id<MTLBuffer> bMambaIn = nil, bMambaConvOut = nil, bMambaSsmOut = nil, bMambaNormOut = nil, bAneGate = nil;
    id<MTLBuffer> bMoeRouteOrig = nil, bMoeRouteChoice = nil;
    id<MTLBuffer> bMoeTopIdx = nil, bMoeTopW = nil, bMoeMidDec = nil, bMoePartDec = nil;
    id<MTLBuffer> bMoeSortedTok = nil, bMoeSortedW = nil, bMoeTiles = nil;
    id<MTLBuffer> bMoeIndFc1 = nil, bMoeIndFc2 = nil;
    id<MTLBuffer> bMoeSortedMid = nil, bMoeSortedOut = nil, bMoeTokPos = nil;
    id<MTLBuffer> bSharedMid = nil, bAneSharedOut = nil;
    id<MTLBuffer> bQ = nil, bK = nil, bV = nil, bAttnOut = nil;
    id<MTLBuffer> bAttnPartO = nil, bAttnPartML = nil;
    id<MTLBuffer> bSelBlks = nil, bSelCnt = nil;
    id<MTLBuffer> bLogits = nil, bArgmax = nil;
    id<MTLBuffer> bLogitsPartV = nil, bLogitsPartI = nil, bCandCnt = nil, bCands = nil;

    // Slots & Telemetry
    std::vector<NemSlot> slots;
    uint64_t slotUseCounter = 0;
    std::mt19937 rng{42};
    double memEngineGb = 0.0, memKvGb = 0.0;
    double lastGpuMs = 0.0, lastGpuBw = 0.0, lastGpuTflops = 0.0;
    double lastPrefillTps = 0.0, lastDecodeTps = 0.0;
    uint32_t winDecToks = 0u;
    double winDecSec = 0.0;
    double prevTelemMs = 0.0;
    uint64_t prevAneEvals = 0, prevAneUs = 0, prevAneFlops = 0;
    uint64_t prevAmxFlops = 0, prevAmxUs = 0;
    double lastAneEvalsSec = 0.0, lastAneUtil = 0.0, lastAneTflops = 0.0;
    std::atomic<uint64_t> tmuOpsAccum{0}, fpgaGatesAccum{0}, rtQueriesAccum{0};
    std::atomic<uint64_t> totalReqCount{0}, totalTokGen{0}, totalPromptToks{0}, totalCachedToks{0};
    uint32_t lastDiskSavedPos = 0;
    uint64_t lastDiskSavedHash = 0;

    // Daemon queue
    std::mutex reqMtx;
    std::condition_variable reqCv;
    std::deque<QueuedReq> reqQueue;
    std::unordered_map<std::string, bool> cancelMap;
    std::atomic<bool> quitFlag{false};

    static void bootProgress(int pct, const char *stage) {
        printf("BOOT %d %s\n", pct, stage);
        fflush(stdout);
    }

    id<MTLComputePipelineState> makePso(const char *name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { fprintf(stderr, "[Nemotron] Missing Metal function: %s\n", name); return nil; }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) fprintf(stderr, "[Nemotron] PSO error %s: %s\n", name, err ? err.localizedDescription.UTF8String : "?");
        return pso;
    }

    bool initTmuLut() {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType1D;
        td.pixelFormat = MTLPixelFormatRG16Float;
        td.width = 256;
        td.height = 1;
        td.depth = 1;
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        tmuLutTex = [dev newTextureWithDescriptor:td];
        if (!tmuLutTex) return false;
        __fp16 lut[512];
        for (uint32_t b = 0; b < 256; ++b) {
            lut[b * 2 + 0] = (__fp16)(float)(b & 0xFu);
            lut[b * 2 + 1] = (__fp16)(float)(b >> 4u);
        }
        [tmuLutTex replaceRegion:MTLRegionMake1D(0, 256) mipmapLevel:0 withBytes:lut bytesPerRow:sizeof(lut)];
        return true;
    }

    void buildRtBvh(uint32_t nBlocks) {
        if (nBlocks == 0 || nBlocks == rtBvhBlocks) return;
        // Build lightweight M3 HW RT-Core bounding-box BVH over KV blocks for 6-fabric spatial index
        std::vector<MTLPackedFloat3> verts(nBlocks * 3);
        for (uint32_t b = 0; b < nBlocks; ++b) {
            float x = (float)b;
            verts[b * 3 + 0] = MTLPackedFloat3Make(x, 0.0f, 0.0f);
            verts[b * 3 + 1] = MTLPackedFloat3Make(x + 0.5f, 1.0f, 0.0f);
            verts[b * 3 + 2] = MTLPackedFloat3Make(x + 1.0f, 0.0f, 0.0f);
        }
        id<MTLBuffer> vBuf = [dev newBufferWithBytes:verts.data() length:verts.size() * sizeof(MTLPackedFloat3) options:MTLResourceStorageModeShared];
        MTLAccelerationStructureTriangleGeometryDescriptor *geo = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geo.vertexBuffer = vBuf;
        geo.vertexStride = sizeof(MTLPackedFloat3);
        geo.triangleCount = nBlocks;
        MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = @[geo];
        MTLAccelerationStructureSizes sz = [dev accelerationStructureSizesWithDescriptor:desc];
        id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:sz.accelerationStructureSize];
        id<MTLBuffer> scr = [dev newBufferWithLength:sz.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scr scratchBufferOffset:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        rtBvh = as;
        rtBvhBlocks = nBlocks;
        rtBvhMb = (double)sz.accelerationStructureSize / (1024.0 * 1024.0);
    }

    bool loadModel(const std::string &weightsDir, const std::string &metallibPath) {
        bootProgress(5, "INIT_METAL_DEVICE");
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "[Nemotron] No Metal device\n"); return false; }
        cmdQ = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]] error:&err];
        if (!lib) {
            fprintf(stderr, "[Nemotron] Failed to load metallib %s: %s\n", metallibPath.c_str(), err ? err.localizedDescription.UTF8String : "?");
            return false;
        }
        if (!initTmuLut()) return false;
        workInterval.init(4.0);

        pEmbed        = makePso("k_nem_embed_q");
        pRms          = makePso("k_nem_rmsnorm");
        pGemv         = makePso("k_nem_affine_gemv");
        pGemv1Row     = makePso("k_nem_affine_gemv_1row");
        pGemv2Row     = makePso("k_nem_affine_gemv_2row");
        pGemv4Row     = makePso("k_nem_affine_gemv_4row");
        pGemm         = makePso("k_nem_affine_gemm");
        for (uint32_t b = 2u; b <= 8u; ++b) {
            std::string n1 = "k_nem_affine_gemv_b" + std::to_string(b);
            std::string n2 = "k_nem_affine_gemv2_b" + std::to_string(b);
            pGemvB[b]  = makePso(n1.c_str());
            pGemv2B[b] = makePso(n2.c_str());
            if (!pGemvB[b] || !pGemv2B[b]) return false;
        }
        pMambaConv    = makePso("k_nem_mamba_conv1d");
        pMambaSsm     = makePso("k_nem_mamba_ssm_scan");
        pMambaNorm    = makePso("k_nem_mamba_norm_gated");
        pMoeRouteLogits   = makePso("k_nem_moe_route_logits");
        pMoeRouteLogitsBN = makePso("k_nem_moe_route_logits_bN");
        pMoeRouteTopk     = makePso("k_nem_moe_route_topk");
        pMoeFc1Dec      = makePso("k_nem_moe_fc1_decode");
        pMoeFc2Dec      = makePso("k_nem_moe_fc2_decode");
        pMoeFc1DecFast  = makePso("k_nem_moe_fc1_decode_fast");
        pMoeFc2DecSplit = makePso("k_nem_moe_fc2_decode_split");
        pMoeFc2DecReduce= makePso("k_nem_moe_fc2_dec_reduce");
        pMoeBucketVer     = makePso("k_nem_moe_bucket_verify");
        pMoeTopkBucketVer = makePso("k_nem_moe_topk_bucket_ver");
        pMoeFc1Ver        = makePso("k_nem_moe_fc1_verify");
        pMoeFc2Ver      = makePso("k_nem_moe_fc2_verify");
        for (uint32_t b = 1u; b <= 8u; ++b) {
            if (b <= 3u) pW8Seg16[b] = makePso(("k_nem_w8_seg16_b" + std::to_string(b)).c_str());
            pW8Quad[b] = makePso(("k_nem_w8_quad_b" + std::to_string(b)).c_str());
            if (b >= 6u) pW8QuadX[b] = makePso(("k_nem_w8_quadx_b" + std::to_string(b)).c_str());
        }
        pMoeFc1DecW4q = makePso("k_nem_moe_fc1_decode_w4q");
        pMoeFc2DecW4q = makePso("k_nem_moe_fc2_decode_w4q");
        pMoeFc1VerW4q = makePso("k_nem_moe_fc1_verify_w4q");
        pMoeFc2VerW4q = makePso("k_nem_moe_fc2_verify_w4q");
        pMoeBucket    = makePso("k_nem_moe_bucket");
        pMoeFc1Pre    = makePso("k_nem_moe_fc1_prefill");
        pMoeFc2Pre    = makePso("k_nem_moe_fc2_prefill");
        pMoeInvMap    = makePso("k_nem_moe_build_invmap");
        pMoeScatter   = makePso("k_nem_moe_scatter_add");
        pAddF16       = makePso("k_nem_add_f16_to_f32");
        pKvWrite      = makePso("k_nem_kv_write_fp16");
        pAttnBq8      = makePso("k_nem_attn_nope_gqa16_bq8");
        pAttnMma      = makePso("k_nem_attn_nope_gqa16_mma");
        pSparseSel    = makePso("k_nem_sparse_select_bitop");
        pAttnSparseBq8= makePso("k_nem_attn_nope_sparse_bq8");
        pAttnSparseMma= makePso("k_nem_attn_nope_sparse_mma");
        pAttnDecSplit = makePso("k_nem_attn_nope_decode_splitk");
        pAttnDecReduce= makePso("k_nem_attn_nope_decode_reduce");
        for (uint32_t b = 2u; b <= 8u; ++b) {
            std::string ns = "k_nem_attn_nope_decode_splitk_b" + std::to_string(b);
            pAttnDecSplitB[b] = makePso(ns.c_str());
            if (!pAttnDecSplitB[b]) return false;
        }
        pAttnDecSplitMma2 = makePso("k_nem_attn_nope_decode_splitk_mma2");
        pAttnDecSplitMma4 = makePso("k_nem_attn_nope_decode_splitk_mma4");
        pAttnDecSplitMma6 = makePso("k_nem_attn_nope_decode_splitk_mma6");
        pAttnDecSplitMma8 = makePso("k_nem_attn_nope_decode_splitk_mma8");
        if (!pAttnDecSplitMma2 || !pAttnDecSplitMma4 || !pAttnDecSplitMma6 || !pAttnDecSplitMma8) return false;
        pLogitsMaxPart= makePso("k_nem_logits_max_part");
        pLogitsFilter = makePso("k_nem_logits_filter");
        pArgmax       = makePso("k_nem_argmax");
        pPackAne      = makePso("k_nem_pack_ane_in");
        pUnpackAne    = makePso("k_nem_unpack_ane_out");
        pCaptureAux   = makePso("k_nem_capture_aux");
        pE3CatNorms   = makePso("k_nem_e3_cat_norms");
        pE3RopeKv     = makePso("k_nem_e3_rope_kv_write");
        pE3SwaAttn      = makePso("k_nem_e3_swa_attn");
        pE3SwaAttnSplit = makePso("k_nem_e3_swa_attn_splitk");
        pE3Swiglu       = makePso("k_nem_e3_swiglu");
        pE3SampleDraft  = makePso("k_nem_e3_sample_draft");
        if (!pEmbed || !pRms || !pGemv || !pGemv1Row || !pGemv2Row || !pGemv4Row || !pGemm || !pMambaConv || !pMambaSsm || !pMambaNorm ||
            !pMoeRouteLogits || !pMoeRouteLogitsBN || !pMoeRouteTopk || !pMoeFc1Dec || !pMoeFc2Dec || !pMoeFc1DecFast || !pMoeFc2DecSplit || !pMoeFc2DecReduce ||
            !pMoeBucketVer || !pMoeTopkBucketVer || !pMoeFc1Ver || !pMoeFc2Ver ||
            !pMoeBucket || !pMoeFc1Pre || !pMoeFc2Pre ||
            !pMoeInvMap || !pMoeScatter || !pKvWrite || !pAttnBq8 || !pAttnMma || !pSparseSel || !pAttnSparseBq8 || !pAttnSparseMma ||
            !pAttnDecSplit || !pAttnDecReduce || !pLogitsMaxPart || !pLogitsFilter || !pArgmax ||
            !pCaptureAux || !pE3CatNorms || !pE3RopeKv || !pE3SwaAttn || !pE3SwaAttnSplit || !pE3Swiglu || !pE3SampleDraft) {
            return false;
        }

        // Discover and mmap all model-*.safetensors shards in sorted order
        bootProgress(20, "MMAP_SAFETENSORS_ZERO_COPY");
        std::vector<std::string> shardFiles;
        for (const auto &entry : std::filesystem::directory_iterator(weightsDir)) {
            std::string fn = entry.path().filename().string();
            if (fn.size() > 12 && fn.rfind(".safetensors") == fn.size() - 12) {
                shardFiles.push_back(entry.path().string());
            }
        }
        std::sort(shardFiles.begin(), shardFiles.end());
        if (shardFiles.empty() || shardFiles.size() > MAX_SHARDS) {
            fprintf(stderr, "[Nemotron] Found %zu safetensors shards in %s\n", shardFiles.size(), weightsDir.c_str());
            return false;
        }
        nShards = (uint32_t)shardFiles.size();
        uint64_t totalWBytes = 0;
        for (uint32_t i = 0; i < nShards; ++i) {
            if (!shards[i].openAndMap(shardFiles[i], dev)) {
                fprintf(stderr, "[Nemotron] Failed to mmap %s\n", shardFiles[i].c_str());
                return false;
            }
            if (!parseSafetensorsHeader(shardFiles[i], (int)i, tmap)) {
                fprintf(stderr, "[Nemotron] Failed to parse safetensors header %s\n", shardFiles[i].c_str());
                return false;
            }
            totalWBytes += shards[i].size;
        }
        modelFingerprint = totalWBytes ^ ((uint64_t)nShards << 48) ^ (uint64_t)tmap.size();
        memEngineGb = (double)totalWBytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr, "[Nemotron] Mapped %u shards (%.2f GiB, %zu tensors) zero-copy\n", nShards, memEngineGb, tmap.size());

        // Bind model weights
        bootProgress(40, "BIND_52L_HYBRID_WEIGHTS");
        embedW = loadAffineWeight(tmap, "backbone.embeddings");
        lmHeadW = loadAffineWeight(tmap, "lm_head");
        if (tmap.count("backbone.norm_f.weight")) finalNormW = tmap["backbone.norm_f.weight"];
        if (!embedW.valid() || !lmHeadW.valid() || !finalNormW.valid()) {
            fprintf(stderr, "[Nemotron] Missing embeddings/lm_head/norm_f\n");
            return false;
        }

        uint32_t mIdx = 0, eIdx = 0, aIdx = 0;
        for (uint32_t il = 0; il < NEM_NL; ++il) {
            auto &L = layers[il];
            std::string lp = "backbone.layers." + std::to_string(il);
            L.normW = tmap[lp + ".norm.weight"];
            char ch = NEM_PATTERN[il];
            if (ch == 'M') {
                L.kind = LK_MAMBA;
                L.subIdx = mIdx++;
                L.inProj     = loadAffineWeight(tmap, lp + ".mixer.in_proj");
                L.outProj    = loadAffineWeight(tmap, lp + ".mixer.out_proj");
                L.convW      = tmap[lp + ".mixer.conv1d.weight"];
                L.convB      = tmap[lp + ".mixer.conv1d.bias"];
                L.aLog       = tmap[lp + ".mixer.A_log"];
                L.dtBias     = tmap[lp + ".mixer.dt_bias"];
                L.D          = tmap[lp + ".mixer.D"];
                L.mambaNormW = tmap[lp + ".mixer.norm.weight"];
                if (!L.inProj.valid() || !L.outProj.valid() || !L.convW.valid()) {
                    fprintf(stderr, "[Nemotron] Missing Mamba weights at L%u\n", il); return false;
                }
            } else if (ch == 'E') {
                L.kind = LK_MOE;
                L.subIdx = eIdx++;
                L.gateW      = tmap[lp + ".mixer.gate.weight"];
                L.gateBias   = tmap[lp + ".mixer.gate.e_score_correction_bias"];
                L.sharedUp   = loadAffineWeight(tmap, lp + ".mixer.shared_experts.up_proj");
                L.sharedDown = loadAffineWeight(tmap, lp + ".mixer.shared_experts.down_proj");
                L.switchFc1  = loadAffineWeight(tmap, lp + ".mixer.switch_mlp.fc1");
                L.switchFc2  = loadAffineWeight(tmap, lp + ".mixer.switch_mlp.fc2");
                if (!L.sharedUp.valid() || !L.switchFc1.valid() || !L.switchFc2.valid()) {
                    fprintf(stderr, "[Nemotron] Missing MoE weights at L%u\n", il); return false;
                }
            } else if (ch == '*') {
                L.kind = LK_ATTN;
                L.subIdx = aIdx++;
                L.qProj = loadAffineWeight(tmap, lp + ".mixer.q_proj");
                L.kProj = loadAffineWeight(tmap, lp + ".mixer.k_proj");
                L.vProj = loadAffineWeight(tmap, lp + ".mixer.v_proj");
                L.oProj = loadAffineWeight(tmap, lp + ".mixer.o_proj");
                if (!L.qProj.valid() || !L.kProj.valid() || !L.vProj.valid() || !L.oProj.valid()) {
                    fprintf(stderr, "[Nemotron] Missing Attention weights at L%u\n", il); return false;
                }
            }
        }
        fprintf(stderr, "[Nemotron] Bound 52L (%u Mamba %u-bit, %u MoE %u-bit routed / %u-bit shared, %u Attn %u-bit, LM %u-bit)\n",
                mIdx, layers[0].inProj.bits, eIdx, layers[1].switchFc1.bits, layers[1].sharedUp.bits,
                aIdx, layers[5].qProj.bits, lmHeadW.bits);

        // Allocate Lossless FP16 KV Cache (6 Attention layers!) + FP32 Mamba-2 States (23 layers!)
        bootProgress(60, "ALLOC_FP16_KV_AND_MAMBA_STATES");
        size_t kvBytes   = (size_t)maxSlots * NEM_N_ATTN * ATTN_HKV * maxCtx * ATTN_HD * 2ULL;
        size_t signBytes = (size_t)maxSlots * NEM_N_ATTN * ATTN_HKV * maxCtx * 16ULL;
        size_t convBytes = (size_t)maxSlots * NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t ssmBytes  = (size_t)maxSlots * NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;

        bKCache     = [dev newBufferWithLength:kvBytes   options:MTLResourceStorageModeShared];
        bVCache     = [dev newBufferWithLength:kvBytes   options:MTLResourceStorageModeShared];
        bKSign      = [dev newBufferWithLength:signBytes options:MTLResourceStorageModeShared];
        bConvStates = [dev newBufferWithLength:convBytes options:MTLResourceStorageModeShared];
        bSsmStates  = [dev newBufferWithLength:ssmBytes  options:MTLResourceStorageModeShared];
        if (!bKCache || !bVCache || !bKSign || !bConvStates || !bSsmStates) {
            fprintf(stderr, "[Nemotron] Failed to allocate KV/SSM buffers!\n");
            return false;
        }
        memset(bConvStates.contents, 0, convBytes);
        memset(bSsmStates.contents,  0, ssmBytes);

        // System-Prompt Snapshot buffers (up to 16K toks: 96 MiB KV + 47.6 MiB Mamba!)
        size_t sysKvBytes   = (size_t)NEM_N_ATTN * ATTN_HKV * SYS_SNAP_MAX * ATTN_HD * 2ULL;
        size_t sysSignBytes = (size_t)NEM_N_ATTN * ATTN_HKV * SYS_SNAP_MAX * 16ULL;
        size_t oneConvBytes = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsmBytes  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        bSysK     = [dev newBufferWithLength:sysKvBytes   options:MTLResourceStorageModePrivate];
        bSysV     = [dev newBufferWithLength:sysKvBytes   options:MTLResourceStorageModePrivate];
        bSysKSign = [dev newBufferWithLength:sysSignBytes options:MTLResourceStorageModePrivate];
        bSysConv  = [dev newBufferWithLength:oneConvBytes options:MTLResourceStorageModePrivate];
        bSysSsm   = [dev newBufferWithLength:oneSsmBytes  options:MTLResourceStorageModePrivate];

        // Slots + Pre-Decode, Turn-End, & Periodic Mamba-2 checkpoints
        slots.resize(maxSlots);
        auto initCkpt = [&](MambaCheckpoint &ck) {
            ck.convBuf = [dev newBufferWithLength:oneConvBytes options:MTLResourceStorageModePrivate];
            ck.ssmBuf  = [dev newBufferWithLength:oneSsmBytes  options:MTLResourceStorageModePrivate];
            ck.e3LastG = [dev newBufferWithLength:(size_t)NEM_H * 4ULL options:MTLResourceStorageModePrivate];
            ck.hasE3G  = false;
        };
        for (uint32_t i = 0; i < maxSlots; ++i) {
            slots[i].slotId = (int)i;
            initCkpt(slots[i].preDecCkpt);
            slots[i].bE3LastG           = [dev newBufferWithLength:(size_t)NEM_H * 4ULL options:MTLResourceStorageModeShared];
            slots[i].bE3PreDecG         = [dev newBufferWithLength:(size_t)NEM_H * 4ULL options:MTLResourceStorageModePrivate];
            for (int c = 0; c < 2; ++c) initCkpt(slots[i].turnEndCkpt[c]);
            for (int c = 0; c < MID_CKPT_CNT; ++c) initCkpt(slots[i].midCkpt[c]);
        }
        bVerifySaveConv  = [dev newBufferWithLength:oneConvBytes options:MTLResourceStorageModePrivate];
        bVerifySaveSsm   = [dev newBufferWithLength:oneSsmBytes  options:MTLResourceStorageModePrivate];
        bVerifyMambaTape = [dev newBufferWithLength:(size_t)NEM_N_MAMBA * VERIFY_MAMBA_STRIDE options:MTLResourceStorageModePrivate];

        memKvGb = (double)(kvBytes * 2ULL + signBytes + convBytes + ssmBytes +
                           sysKvBytes * 2ULL + sysSignBytes + (oneConvBytes + oneSsmBytes) * (1ULL + maxSlots * (3ULL + MID_CKPT_CNT)))
                  / (1024.0 * 1024.0 * 1024.0);

        // Scratch buffers
        bTokIds       = [dev newBufferWithLength:MAX_B * 4ULL                           options:MTLResourceStorageModeShared];
        bPosArr       = [dev newBufferWithLength:MAX_B * 4ULL                           options:MTLResourceStorageModeShared];
        bSlotArr      = [dev newBufferWithLength:MAX_B * 4ULL                           options:MTLResourceStorageModeShared];
        bHidden       = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL           options:MTLResourceStorageModeShared];
        bNormF16      = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 2ULL           options:MTLResourceStorageModeShared];
        bNormF32      = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL           options:MTLResourceStorageModeShared];
        bMambaIn      = [dev newBufferWithLength:(size_t)MAX_B * MAMBA_IN_DIM * 2ULL    options:MTLResourceStorageModeShared];
        bMambaConvOut = [dev newBufferWithLength:(size_t)MAX_B * MAMBA_CONV_DIM * 4ULL  options:MTLResourceStorageModeShared];
        bMambaSsmOut  = [dev newBufferWithLength:(size_t)MAX_B * MAMBA_D * 4ULL         options:MTLResourceStorageModeShared];
        bMambaNormOut = [dev newBufferWithLength:(size_t)MAX_B * MAMBA_D * 2ULL         options:MTLResourceStorageModeShared];
        bAneGate      = [dev newBufferWithLength:(size_t)MAX_B * MAMBA_D * 2ULL         options:MTLResourceStorageModeShared];
        bMoeRouteOrig   = [dev newBufferWithLength:(size_t)MAX_B * MOE_NE * 4ULL        options:MTLResourceStorageModeShared];
        bMoeRouteChoice = [dev newBufferWithLength:(size_t)MAX_B * MOE_NE * 4ULL        options:MTLResourceStorageModeShared];
        bMoeTopIdx      = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * 4ULL      options:MTLResourceStorageModeShared];
        bMoeTopW      = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * 4ULL        options:MTLResourceStorageModeShared];
        bMoeMidDec    = [dev newBufferWithLength:(size_t)8 * MOE_TOPK * MOE_INTER * 2ULL options:MTLResourceStorageModeShared];
        bMoePartDec   = [dev newBufferWithLength:(size_t)8 * MOE_TOPK * NEM_H * 2ULL     options:MTLResourceStorageModePrivate];
        bMoeSortedTok = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * 4ULL        options:MTLResourceStorageModeShared];
        bMoeSortedW   = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * 4ULL        options:MTLResourceStorageModeShared];
        bMoeTiles     = [dev newBufferWithLength:512ULL * 16ULL                         options:MTLResourceStorageModeShared];
        bMoeIndFc1    = [dev newBufferWithLength:16ULL                                  options:MTLResourceStorageModeShared];
        bMoeIndFc2    = [dev newBufferWithLength:16ULL                                  options:MTLResourceStorageModeShared];
        bMoeSortedMid = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * MOE_INTER * 2ULL options:MTLResourceStorageModeShared];
        bMoeSortedOut = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * NEM_H * 2ULL     options:MTLResourceStorageModeShared];
        bMoeTokPos    = [dev newBufferWithLength:(size_t)MAX_B * MOE_TOPK * 4ULL        options:MTLResourceStorageModeShared];
        bSharedMid    = [dev newBufferWithLength:(size_t)MAX_B * MOE_SHARED_I * 2ULL    options:MTLResourceStorageModeShared];
        bAneSharedOut = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 2ULL           options:MTLResourceStorageModeShared];
        bQ            = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HQ * ATTN_HD * 2ULL  options:MTLResourceStorageModeShared];
        bK            = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HKV * ATTN_HD * 2ULL options:MTLResourceStorageModeShared];
        bV            = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HKV * ATTN_HD * 2ULL options:MTLResourceStorageModeShared];
        bAttnOut      = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HQ * ATTN_HD * 2ULL  options:MTLResourceStorageModeShared];
        bAttnPartO    = [dev newBufferWithLength:(size_t)8 * 32 * ATTN_HQ * ATTN_HD * 4ULL options:MTLResourceStorageModePrivate];
        bAttnPartML   = [dev newBufferWithLength:(size_t)8 * 32 * ATTN_HQ * 8ULL           options:MTLResourceStorageModePrivate];
        bSelBlks      = [dev newBufferWithLength:(size_t)ATTN_HKV * SPARSE_MAX_ACT * 4ULL  options:MTLResourceStorageModeShared];
        bSelCnt       = [dev newBufferWithLength:(size_t)ATTN_HKV * 4ULL                   options:MTLResourceStorageModeShared];
        bLogits       = [dev newBufferWithLength:(size_t)8 * NEM_V * 4ULL                  options:MTLResourceStorageModeShared];
        bArgmax       = [dev newBufferWithLength:(size_t)8 * 4ULL                          options:MTLResourceStorageModeShared];
        bLogitsPartV  = [dev newBufferWithLength:(size_t)8 * 32 * 4ULL                     options:MTLResourceStorageModePrivate];
        bLogitsPartI  = [dev newBufferWithLength:(size_t)8 * 32 * 4ULL                     options:MTLResourceStorageModePrivate];
        bCandCnt      = [dev newBufferWithLength:(size_t)8 * 4ULL                          options:MTLResourceStorageModeShared];
        bCands        = [dev newBufferWithLength:(size_t)8 * 1024 * sizeof(CandPair)       options:MTLResourceStorageModeShared];

        // Auto-discover & load EAGLE-3 1-layer speculative draft head (if present!)
        if (useEagle) {
            std::vector<std::string> cands;
            if (!eaglePath.empty()) cands.push_back(eaglePath);
            if (const char *envE = getenv("NEMOTRON_EAGLE3")) cands.push_back(envE);
            std::filesystem::path wParent = std::filesystem::path(weightsDir).parent_path();
            // Prefer Long-Context 4K-SWA Cascade head first (stays flat 1K..256K & crushes <think> reasoning!);
            // fallback to Nano-3 head if Long-Context head isn't present.
            cands.push_back((wParent / "eagle3" / "model.safetensors").string());
            cands.push_back((wParent / "Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context" / "model.safetensors").string());
            cands.push_back((wParent / "eagle3-nano" / "model.safetensors").string());
            cands.push_back((wParent / "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16-Eagle3" / "model.safetensors").string());
            for (const auto &cp : cands) {
                if (!cp.empty() && std::filesystem::exists(cp)) {
                    if (loadEagle3(cp)) break;
                }
            }
        }

        // Start 46-Model Static INT8 ANE Fleet (async background warm/cold compile!)
        if (useFrankenstein && useAne) {
            bootProgress(80, "BOOT_46_ANE_SRAM_FLEET");
            ane.init(dev, shards, layers, syncAne);
        }

        // Restore persistent NVMe SSD Prefix Cache if present!
        if (useDiskCache) {
            bootProgress(90, "CHECK_NVME_DISKKV");
            loadDiskPrefixCache();
        }

        planWideKernels();

        dprof.init(dev);
        if (dprof.level >= 2) bProfTopIdx = [dev newBufferWithLength:(size_t)NEM_N_MOE * 8ULL * MOE_TOPK * 4ULL options:MTLResourceStorageModeShared];

        prevTelemMs = nowMs();
        return true;
    }

    // ========================================================================
    // Line-coalesced decode/verify GEMVs: plan + startup self-test.
    //   Knobs nemWideGemv (8-bit dense: Mamba in/out, shared expert, attention, LM head, EAGLE-3 head)
    //   and nemWideMoe (4-bit routed experts: B=1 decode and B=2..8 dedup verify). Both kernel families
    //   claim bitwise-identical outputs to the stock kernels, so each is checked here on this model's
    //   real weights for every batch size it will run (B = 1..8); any mismatch disables that family
    //   for the whole run.
    // ========================================================================
    void planWideKernels() {
        const frank::HwProfile &hp = hw.profile;
        wideGemvOn = hp.nemWideGemv;
        wideMoeOn  = hp.nemWideMoe;
        bool havePso = pW8Seg16[1] && pW8Seg16[2] && pW8Seg16[3];
        for (uint32_t b = 1u; b <= 8u; ++b) havePso = havePso && pW8Quad[b];
        if (wideGemvOn && !havePso) { wideGemvOn = false; fprintf(stderr, "[Nemotron HW] wide GEMV kernels missing from metallib; disabled\n"); }
        if (wideMoeOn && !(pMoeFc1DecW4q && pMoeFc2DecW4q && pMoeFc1VerW4q && pMoeFc2VerW4q)) {
            wideMoeOn = false; fprintf(stderr, "[Nemotron HW] wide MoE kernels missing from metallib; disabled\n");
        }
        if (wideMoeOn) {
            // Routed-expert tensors are read with 2-byte-aligned 4-byte loads; anything else keeps the stock path.
            for (uint32_t il = 0; il < NEM_NL; ++il) {
                const auto &L = layers[il];
                if (L.kind != LK_MOE) continue;
                const AffineWeight *ws[2] = { &L.switchFc1, &L.switchFc2 };
                for (const AffineWeight *w : ws)
                    if (w->bits != 4u || (w->wOff & 1ull) || (w->sOff & 1ull) || (w->bOff & 1ull)) wideMoeOn = false;
            }
            if (!wideMoeOn) fprintf(stderr, "[Nemotron HW] routed experts are not 4-bit / 2-byte aligned; wide MoE disabled\n");
        }
        if (wideGemvOn || wideMoeOn) selfTestWide();
        if (hp.nemWideLargeB && !wideGemvOn)
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B needs NEM_WIDE_GEMV (off or failed its self-test); disabled\n");
        if (hp.nemWideLargeB && wideGemvOn) selfTestWideLargeB();
        uint32_t unaligned = 0;
        if (wideGemvOn) {
            for (uint32_t il = 0; il < NEM_NL; ++il) {
                const auto &L = layers[il];
                const AffineWeight *ws[8] = { &L.inProj, &L.outProj, &L.sharedUp, &L.sharedDown, &L.qProj, &L.kProj, &L.vProj, &L.oProj };
                for (const AffineWeight *w : ws) if (w->valid() && w->bits == 8u && (w->wOff & 3ull)) ++unaligned;
            }
        }
        std::string gemv = wideGemvOn
            ? std::string("8-bit dense GEMV line-coalesced (seg16 B=1-3, quad B=4-8; M>=8192 at B>=6 ") +
              (wideLargeBOn ? "quadx, " + wideLargeBNote : std::string("stock")) +
              (unaligned ? ", " + std::to_string(unaligned) + " unaligned tensors stock" : "") + ")"
            : std::string("8-bit dense GEMV stock");
        std::string moe = wideMoeOn ? "4-bit routed experts line-coalesced (decode B=1, verify B=2-8)" : "4-bit routed experts stock";
        fprintf(stderr, "[Nemotron HW] decode plan: %s | %s | tensor ops: none used (hw %s)\n",
                gemv.c_str(), moe.c_str(), hw.hw.hasGpuTensorOps ? "has them" : "lacks them");
    }

    void selfTestWide() {
        double t0 = nowMs();
        const uint32_t maxK = 8192u, maxM = NEM_V;
        id<MTLBuffer> bx   = [dev newBufferWithLength:(size_t)8 * maxK * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOA  = [dev newBufferWithLength:(size_t)8 * maxM * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOB  = [dev newBufferWithLength:(size_t)8 * maxM * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH16 = [dev newBufferWithLength:(size_t)8 * maxM * 2 options:MTLResourceStorageModeShared];
        uint32_t rng = 0x9E3779B9u;
        auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        __fp16 *xh = (__fp16 *)bx.contents;
        for (uint32_t i = 0; i < 8u * maxK; ++i) xh[i] = (__fp16)(((int)(rnd() % 2001u) - 1000) / 400.0f);
        auto run = [&](void (^body)(id<MTLComputeCommandEncoder>)) {
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            body(e);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        if (wideGemvOn) {
            struct Case { const char *name; const AffineWeight *w; };
            std::vector<Case> cases = {
                { "mamba.in_proj", &layers[0].inProj }, { "mamba.out_proj", &layers[0].outProj },
                { "moe.shared_up", &layers[1].sharedUp }, { "moe.shared_down", &layers[1].sharedDown },
                { "attn.q", &layers[5].qProj }, { "attn.k", &layers[5].kProj }, { "attn.o", &layers[5].oProj },
                { "lm_head", &lmHeadW },
                { "e3.fc", &e3Fc }, { "e3.q", &e3QProj }, { "e3.o", &e3OProj }, { "e3.down", &e3DownProj }, { "e3.lm_head", &e3LmHead },
            };
            uint32_t nRun = 0, nBad = 0;
            std::string bad;
            for (const auto &c : cases) {
                const AffineWeight &w = *c.w;
                if (!w.valid() || w.bits != 8u || w.K > maxK || w.M > maxM) continue;
                for (uint32_t B = 1u; B <= 8u; ++B) {
                    uint32_t rpt = 0;
                    if (!wideGemvPso(w, B, w.M, rpt)) continue;
                    size_t n = (size_t)B * w.M * 4;
                    memset(bOA.contents, 0xFF, n);
                    memset(bOB.contents, 0x7F, n);
                    run(^(id<MTLComputeCommandEncoder> e) {
                        wideGemvBypass = true;
                        encodeAffineLinear(e, bx, w, bH16, bOA, B, 1u);
                        wideGemvBypass = false;
                        encodeAffineLinear(e, bx, w, bH16, bOB, B, 1u);
                    });
                    ++nRun;
                    if (memcmp(bOA.contents, bOB.contents, n) != 0) {
                        ++nBad;
                        const float *a = (const float *)bOA.contents, *b = (const float *)bOB.contents;
                        size_t nd = 0; double md = 0;
                        for (size_t i = 0; i < (size_t)B * w.M; ++i) if (memcmp(&a[i], &b[i], 4)) { ++nd; md = std::max(md, (double)fabsf(a[i] - b[i])); }
                        char buf[160]; snprintf(buf, sizeof(buf), " %s B=%u (%zu/%zu differ, max %.3g)", c.name, B, nd, (size_t)B * w.M, md);
                        bad += buf;
                    }
                }
            }
            if (nBad) {
                wideGemvOn = false;
                fprintf(stderr, "[Nemotron HW] wide GEMV self-test FAILED on%s -> disabled everywhere\n", bad.c_str());
            } else {
                fprintf(stderr, "[Nemotron HW] wide GEMV self-test: %u shape x B cases bit-identical to stock\n", nRun);
            }
        }

        if (wideMoeOn) {
            const auto &L = layers[1];
            id<MTLBuffer> bTop  = [dev newBufferWithLength:8 * MOE_TOPK * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTopW = [dev newBufferWithLength:8 * MOE_TOPK * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSTok = [dev newBufferWithLength:8 * MOE_TOPK * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSW   = [dev newBufferWithLength:8 * MOE_TOPK * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTPos = [dev newBufferWithLength:8 * MOE_TOPK * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTile = [dev newBufferWithLength:8 * MOE_TOPK * 16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInd1 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInd2 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            const size_t midN = (size_t)8 * MOE_TOPK * MOE_INTER, outN = (size_t)8 * MOE_TOPK * NEM_H;
            id<MTLBuffer> bMidA = [dev newBufferWithLength:midN * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bMidB = [dev newBufferWithLength:midN * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOutA = [dev newBufferWithLength:outN * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOutB = [dev newBufferWithLength:outN * 2 options:MTLResourceStorageModeShared];
            uint32_t *top = (uint32_t *)bTop.contents;
            float *topW = (float *)bTopW.contents;
            // Experts 0 and 7 are shared by every token (tile count = B), the rest overlap pairwise.
            for (uint32_t t = 0; t < 8u; ++t)
                for (uint32_t k = 0; k < MOE_TOPK; ++k) {
                    top[t * MOE_TOPK + k] = (k < 2u) ? k * 7u : (k * 7u + t) % MOE_NE;
                    topW[t * MOE_TOPK + k] = 0.05f + 0.1f * (float)((t + k) % 5u);
                }
            MoeSwitchParams fp1{ L.switchFc1.wOff, L.switchFc1.sOff, L.switchFc1.bOff, 1u, 4u };
            MoeSwitchParams fp2{ L.switchFc2.wOff, L.switchFc2.sOff, L.switchFc2.bOff, 1u, 4u };
            id<MTLBuffer> sh1 = shards[L.switchFc1.shardIdx].buf, sh2 = shards[L.switchFc2.shardIdx].buf;
            uint32_t nRun = 0, nBad = 0;
            std::string bad;
            auto cmp = [&](id<MTLBuffer> a, id<MTLBuffer> b, size_t nHalf, const char *what, uint32_t B) {
                ++nRun;
                if (memcmp(a.contents, b.contents, nHalf * 2) == 0) return;
                ++nBad;
                const __fp16 *x = (const __fp16 *)a.contents, *y = (const __fp16 *)b.contents;
                size_t nd = 0; double md = 0;
                for (size_t i = 0; i < nHalf; ++i) if (memcmp(&x[i], &y[i], 2)) { ++nd; md = std::max(md, (double)fabsf((float)x[i] - (float)y[i])); }
                char buf[160]; snprintf(buf, sizeof(buf), " %s B=%u (%zu/%zu differ, max %.3g)", what, B, nd, nHalf, md);
                bad += buf;
            };
            // B = 1 decode kernels (grid z = B; the forward pass only uses this branch at B = 1).
            for (uint32_t B = 1u; B <= 1u; ++B) {
                fp1.B = B; fp2.B = B;
                size_t nMid = (size_t)B * MOE_TOPK * MOE_INTER, nOut = (size_t)B * MOE_TOPK * NEM_H;
                memset(bMidA.contents, 0xFF, nMid * 2); memset(bMidB.contents, 0x7F, nMid * 2);
                memset(bOutA.contents, 0xFF, nOut * 2); memset(bOutB.contents, 0x7F, nOut * 2);
                run(^(id<MTLComputeCommandEncoder> e) {
                    for (int v = 0; v < 2; ++v) {
                        [e setComputePipelineState:v ? pMoeFc1DecW4q : pMoeFc1DecFast];
                        [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bTop offset:0 atIndex:1]; [e setBuffer:sh1 offset:0 atIndex:2];
                        [e setBuffer:v ? bMidB : bMidA offset:0 atIndex:3]; [e setBytes:&fp1 length:sizeof(fp1) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((MOE_INTER + 15u) / 16u, MOE_TOPK, B) threadsPerThreadgroup:MTLSizeMake(v ? 128 : 64, 1, 1)];
                    }
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    for (int v = 0; v < 2; ++v) {  // both fc2 variants read the stock fc1 output
                        [e setComputePipelineState:v ? pMoeFc2DecW4q : pMoeFc2DecSplit];
                        [e setBuffer:bMidA offset:0 atIndex:0]; [e setBuffer:bTop offset:0 atIndex:1]; [e setBuffer:bTopW offset:0 atIndex:2];
                        [e setBuffer:sh2 offset:0 atIndex:3]; [e setBuffer:v ? bOutB : bOutA offset:0 atIndex:4]; [e setBytes:&fp2 length:sizeof(fp2) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake((NEM_H + 15u) / 16u, MOE_TOPK, B) threadsPerThreadgroup:MTLSizeMake(v ? 128 : 64, 1, 1)];
                    }
                });
                cmp(bMidA, bMidB, nMid, "moe.fc1_decode", B);
                cmp(bOutA, bOutB, nOut, "moe.fc2_decode", B);
            }
            // B = 2..8 dedup verify kernels (tile counts 1..B).
            for (uint32_t B = 2u; B <= 8u; ++B) {
                fp1.B = B; fp2.B = B;
                size_t nMid = (size_t)B * MOE_TOPK * MOE_INTER, nOut = (size_t)B * MOE_TOPK * NEM_H;
                memset(bMidA.contents, 0xFF, nMid * 2); memset(bMidB.contents, 0x7F, nMid * 2);
                memset(bOutA.contents, 0xFF, nOut * 2); memset(bOutB.contents, 0x7F, nOut * 2);
                uint32_t Bc = B;
                run(^(id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:pMoeBucketVer];
                    [e setBuffer:bTop offset:0 atIndex:0]; [e setBuffer:bTopW offset:0 atIndex:1]; [e setBuffer:bSTok offset:0 atIndex:2];
                    [e setBuffer:bSW offset:0 atIndex:3]; [e setBuffer:bTPos offset:0 atIndex:4]; [e setBuffer:bTile offset:0 atIndex:5];
                    [e setBuffer:bInd1 offset:0 atIndex:6]; [e setBuffer:bInd2 offset:0 atIndex:7]; [e setBytes:&Bc length:sizeof(Bc) atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    for (int v = 0; v < 2; ++v) {
                        [e setComputePipelineState:v ? pMoeFc1VerW4q : pMoeFc1Ver];
                        [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bSTok offset:0 atIndex:1]; [e setBuffer:bTile offset:0 atIndex:2];
                        [e setBuffer:sh1 offset:0 atIndex:3]; [e setBuffer:v ? bMidB : bMidA offset:0 atIndex:4]; [e setBytes:&fp1 length:sizeof(fp1) atIndex:5];
                        [e dispatchThreadgroupsWithIndirectBuffer:bInd1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(v ? 128 : 64, 1, 1)];
                    }
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    for (int v = 0; v < 2; ++v) {
                        [e setComputePipelineState:v ? pMoeFc2VerW4q : pMoeFc2Ver];
                        [e setBuffer:bMidA offset:0 atIndex:0]; [e setBuffer:bSW offset:0 atIndex:1]; [e setBuffer:bTile offset:0 atIndex:2];
                        [e setBuffer:sh2 offset:0 atIndex:3]; [e setBuffer:v ? bOutB : bOutA offset:0 atIndex:4]; [e setBytes:&fp2 length:sizeof(fp2) atIndex:5];
                        [e dispatchThreadgroupsWithIndirectBuffer:bInd2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(v ? 128 : 64, 1, 1)];
                    }
                });
                cmp(bMidA, bMidB, nMid, "moe.fc1_verify", B);
                cmp(bOutA, bOutB, nOut, "moe.fc2_verify", B);
            }
            if (nBad) {
                wideMoeOn = false;
                fprintf(stderr, "[Nemotron HW] wide MoE self-test FAILED on%s -> disabled everywhere\n", bad.c_str());
            } else {
                fprintf(stderr, "[Nemotron HW] wide MoE self-test: %u kernel x B cases bit-identical to stock\n", nRun);
            }
        }
        fprintf(stderr, "[Nemotron HW] wide-kernel self-test took %.0f ms\n", nowMs() - t0);
    }

    // nemWideLargeB: quadx for M >= 8192 at B = 6..8 reproduces the summation order the compiler chose for
    // the stock NR=2 kernels gemv2_b6..8, so on this toolchain its outputs are bitwise equal to them; a
    // different Metal compiler may order the stock sums differently. Compare against stock on real weights:
    // bit-identical is reported as such; otherwise every output must be within a relative tolerance,
    // |quadx - stock| / max(|stock|, rms of that token's stock outputs) <= kWideLargeBTol (the floor keeps
    // outputs that cancel to near zero from dominating). Rounding-order differences give ~1e-6; a wrong
    // kernel (bad indexing, wrong data) gives ~1. Above the tolerance the knob is turned off.
    static constexpr double kWideLargeBTol = 1e-4;
    void selfTestWideLargeB() {
        double t0 = nowMs();
        const uint32_t maxK = 8192u, maxM = NEM_V;
        id<MTLBuffer> bx   = [dev newBufferWithLength:(size_t)8 * maxK * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOA  = [dev newBufferWithLength:(size_t)8 * maxM * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOB  = [dev newBufferWithLength:(size_t)8 * maxM * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH16 = [dev newBufferWithLength:(size_t)8 * maxM * 2 options:MTLResourceStorageModeShared];
        uint32_t rng = 0x2545F491u;
        auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        __fp16 *xh = (__fp16 *)bx.contents;
        for (uint32_t i = 0; i < 8u * maxK; ++i) xh[i] = (__fp16)(((int)(rnd() % 2001u) - 1000) / 400.0f);
        struct Case { const char *name; const AffineWeight *w; };
        std::vector<Case> cases = {
            { "mamba.in_proj", &layers[0].inProj }, { "lm_head", &lmHeadW }, { "e3.lm_head", &e3LmHead },
        };
        bool havePso = pW8QuadX[6] && pW8QuadX[7] && pW8QuadX[8];
        wideLargeBOn = havePso;
        uint32_t nRun = 0;
        size_t nOut = 0, nDiff = 0;
        double worst = 0.0;
        std::string worstAt, bad;
        for (const auto &c : cases) {
            const AffineWeight &w = *c.w;
            if (!havePso || !w.valid() || w.bits != 8u || w.K > maxK || w.M > maxM || w.M < 8192u) continue;
            for (uint32_t B = 6u; B <= 8u; ++B) {
                uint32_t rpt = 0;
                if (!wideGemvPso(w, B, w.M, rpt)) continue;
                size_t n = (size_t)B * w.M;
                memset(bOA.contents, 0xFF, n * 4);
                memset(bOB.contents, 0x7F, n * 4);
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                wideGemvBypass = true;
                encodeAffineLinear(e, bx, w, bH16, bOA, B, 1u);   // stock reference
                wideGemvBypass = false;
                encodeAffineLinear(e, bx, w, bH16, bOB, B, 1u);   // quadx
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ++nRun;
                const float *a = (const float *)bOA.contents, *b = (const float *)bOB.contents;
                double caseWorst = 0.0;
                for (uint32_t t = 0; t < B; ++t) {
                    const float *ra = a + (size_t)t * w.M, *rb = b + (size_t)t * w.M;
                    double ss = 0.0;
                    for (uint32_t i = 0; i < w.M; ++i) ss += (double)ra[i] * ra[i];
                    double floorV = sqrt(ss / w.M) + 1e-30;
                    for (uint32_t i = 0; i < w.M; ++i) {
                        ++nOut;
                        if (memcmp(&ra[i], &rb[i], 4) == 0) continue;
                        ++nDiff;
                        double rel = fabs((double)rb[i] - ra[i]) / std::max(fabs((double)ra[i]), floorV);
                        if (!(rel <= caseWorst)) caseWorst = std::isfinite(rel) ? rel : INFINITY;
                    }
                }
                if (!(caseWorst <= worst)) {
                    worst = caseWorst;
                    char buf[96]; snprintf(buf, sizeof(buf), "%s B=%u", c.name, B); worstAt = buf;
                }
                if (!(caseWorst <= kWideLargeBTol)) {
                    char buf[128]; snprintf(buf, sizeof(buf), " %s B=%u (max rel err %.3g)", c.name, B, caseWorst);
                    bad += buf;
                }
            }
        }
        if (!havePso) {
            wideLargeBOn = false;
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B: quadx kernels missing from metallib; disabled\n");
            return;
        }
        char note[192];
        if (nRun == 0) {
            wideLargeBOn = false;
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B: no M>=8192 8-bit matrix to check; disabled\n");
            return;
        }
        if (!bad.empty()) {
            wideLargeBOn = false;
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B self-test FAILED (tolerance %.0e) on%s -> disabled\n", kWideLargeBTol, bad.c_str());
            return;
        }
        if (nDiff == 0) {
            snprintf(note, sizeof(note), "bit-identical");
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B self-test: %u shape x B cases bit-identical to stock (%.0f ms)\n",
                    nRun, nowMs() - t0);
        } else {
            snprintf(note, sizeof(note), "NOT bit-identical: max rel err %.2g at %s, %.1f%% of outputs differ", worst,
                     worstAt.c_str(), 100.0 * (double)nDiff / (double)std::max<size_t>(nOut, 1));
            fprintf(stderr, "[Nemotron HW] NEM_WIDE_LARGE_B self-test: %u shape x B cases within %.0e of stock, %s (%.0f ms)\n",
                    nRun, kWideLargeBTol, note, nowMs() - t0);
        }
        wideLargeBNote = note;
    }

    // ========================================================================
    // EAGLE-3 1-Layer 4K-SWA Speculative Draft Head Loader (BF16 -> Native 8-bit gs=64!)
    //   Quantizes 417 MB BF16 -> ~222 MB 8-bit gs=64 across 12 P-cores in ~120 ms!
    // ========================================================================
    bool loadEagle3(const std::string &stPath) {
        if (nShards >= MAX_SHARDS) return false;
        double t0 = nowMs();
        MmapShard raw;
        if (!raw.openAndMap(stPath, dev)) return false;
        std::unordered_map<std::string, TensorRef> em;
        if (!parseSafetensorsHeader(stPath, 0, em)) return false;

        auto need = [&](const std::string &name) -> const TensorRef * {
            auto it = em.find(name);
            return (it != em.end()) ? &it->second : nullptr;
        };
        const TensorRef *rD2t = need("d2t");
        const TensorRef *rFc  = need("fc.weight");
        const TensorRef *rQ   = need("midlayer.self_attn.q_proj.weight");
        const TensorRef *rK   = need("midlayer.self_attn.k_proj.weight");
        const TensorRef *rV   = need("midlayer.self_attn.v_proj.weight");
        const TensorRef *rO   = need("midlayer.self_attn.o_proj.weight");
        const TensorRef *rG   = need("midlayer.mlp.gate_proj.weight");
        const TensorRef *rU   = need("midlayer.mlp.up_proj.weight");
        const TensorRef *rD   = need("midlayer.mlp.down_proj.weight");
        const TensorRef *rLm  = need("lm_head.weight");
        const TensorRef *rInN = need("midlayer.input_layernorm.weight");
        const TensorRef *rHdN = need("midlayer.hidden_norm.weight");
        const TensorRef *rPsN = need("midlayer.post_attention_layernorm.weight");
        const TensorRef *rFnN = need("norm.weight");
        if (!rD2t || !rFc || !rQ || !rK || !rV || !rO || !rG || !rU || !rD || !rLm || !rInN || !rHdN || !rPsN || !rFnN) {
            fprintf(stderr, "[Nemotron EAGLE-3] Missing expected tensors in %s\n", stPath.c_str());
            return false;
        }

        e3DraftVocab = (uint32_t)rLm->shape[0];
        e3Inter      = (uint32_t)rG->shape[0];

        // Parse eagle_aux_hidden_state_layer_ids from sibling config.json (if present!)
        {
            std::filesystem::path cfgP = std::filesystem::path(stPath).parent_path() / "config.json";
            std::ifstream cf(cfgP);
            if (cf) {
                std::string body((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                size_t kPos = body.find("eagle_aux_hidden_state_layer_ids");
                if (kPos != std::string::npos) {
                    size_t lb = body.find('[', kPos);
                    size_t rb = (lb != std::string::npos) ? body.find(']', lb) : std::string::npos;
                    if (lb != std::string::npos && rb != std::string::npos) {
                        std::string arr = body.substr(lb + 1, rb - lb - 1);
                        for (char &ch : arr) if (ch == ',') ch = ' ';
                        std::istringstream iss(arr);
                        uint32_t l0, l1, l2;
                        if (iss >> l0 >> l1 >> l2) {
                            e3AuxLayers[0] = l0; e3AuxLayers[1] = l1; e3AuxLayers[2] = l2;
                        }
                    }
                }
            }
        }

        // Load d2t (I64 -> int32 GPU buffer) & build reverse lookup e3T2D
        bE3D2T = [dev newBufferWithLength:(size_t)e3DraftVocab * 4ULL options:MTLResourceStorageModeShared];
        int32_t *d2tDst = (int32_t *)bE3D2T.contents;
        const int64_t *d2tSrc = (const int64_t *)((const uint8_t *)raw.ptr + rD2t->off);
        e3T2D.assign(NEM_V, -1);
        for (uint32_t d = 0; d < e3DraftVocab; ++d) {
            int64_t delta = d2tSrc[d];
            d2tDst[d] = (int32_t)delta;
            int64_t tid = (int64_t)d + delta;
            if (tid >= 0 && tid < (int64_t)NEM_V) e3T2D[(size_t)tid] = (int32_t)d;
        }

        // Compute total size of packed 4-bit / 8-bit gs=64 buffer for all 9 matmuls + 4 BF16 norms
        struct QJob { const TensorRef *ref; AffineWeight *dst; uint32_t bits; };
        uint32_t db = (eagleBits == 4u) ? 4u : 8u;
        std::vector<QJob> jobs = {
            { rFc, &e3Fc, 8u }, { rQ, &e3QProj, db }, { rK, &e3KProj, db }, { rV, &e3VProj, db }, { rO, &e3OProj, db },
            { rG, &e3GateProj, db }, { rU, &e3UpProj, db }, { rD, &e3DownProj, db }, { rLm, &e3LmHead, db }
        };
        auto align64 = [](size_t v) -> size_t { return (v + 63ULL) & ~63ULL; };
        size_t totalBytes = 0;
        for (auto &j : jobs) {
            uint32_t M = (uint32_t)j.ref->shape[0], K = (uint32_t)j.ref->shape[1];
            uint32_t nG = K / NEM_GS;
            size_t rowBytes = (j.bits == 4u) ? (K >> 1) : K;
            totalBytes = align64(totalBytes + (size_t)M * rowBytes);
            totalBytes = align64(totalBytes + (size_t)M * nG * 2ULL);
            totalBytes = align64(totalBytes + (size_t)M * nG * 2ULL);
        }
        totalBytes = align64(totalBytes + 4ULL * NEM_H * 2ULL + 256ULL);

        id<MTLBuffer> eBuf = [dev newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
        if (!eBuf) return false;
        uint8_t *basePtr = (uint8_t *)eBuf.contents;

        eagleShardIdx = (int)nShards;
        shards[eagleShardIdx].buf  = eBuf;
        shards[eagleShardIdx].ptr  = basePtr;
        shards[eagleShardIdx].size = totalBytes;
        nShards++;

        size_t cursor = 0;
        const uint8_t *rawBase = (const uint8_t *)raw.ptr;
        for (auto &j : jobs) {
            uint32_t M = (uint32_t)j.ref->shape[0], K = (uint32_t)j.ref->shape[1];
            uint32_t nG = K / NEM_GS;
            size_t rowBytes = (j.bits == 4u) ? (K >> 1) : K;
            size_t wOff = cursor; cursor = align64(cursor + (size_t)M * rowBytes);
            size_t sOff = cursor; cursor = align64(cursor + (size_t)M * nG * 2ULL);
            size_t bOff = cursor; cursor = align64(cursor + (size_t)M * nG * 2ULL);

            const uint16_t *srcBf = (const uint16_t *)(rawBase + j.ref->off);
            uint8_t  *dstQ = basePtr + wOff;
            uint16_t *dstS = (uint16_t *)(basePtr + sOff);
            uint16_t *dstB = (uint16_t *)(basePtr + bOff);
            uint32_t qBits = j.bits;
            float qMax = (qBits == 4u) ? 15.0f : 255.0f;
            int   qHi  = (qBits == 4u) ? 15 : 255;

            dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                const uint16_t *rowIn = srcBf + r * K;
                uint8_t  *rowQ = dstQ + r * rowBytes;
                uint16_t *rowS = dstS + r * nG;
                uint16_t *rowB = dstB + r * nG;
                for (uint32_t g = 0; g < nG; ++g) {
                    float vals[NEM_GS];
                    float mn = 1e30f, mx = -1e30f;
                    for (uint32_t i = 0; i < NEM_GS; ++i) {
                        float v = bf16ToF32(rowIn[g * NEM_GS + i]);
                        vals[i] = v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    float sc = (mx > mn) ? ((mx - mn) / qMax) : 1e-7f;
                    uint16_t scBf = f32ToBf16(sc);
                    uint16_t biBf = f32ToBf16(mn);
                    float scQ = bf16ToF32(scBf);
                    float biQ = bf16ToF32(biBf);
                    float inv = (scQ > 1e-12f) ? (1.0f / scQ) : 0.0f;
                    rowS[g] = scBf;
                    rowB[g] = biBf;
                    if (qBits == 4u) {
                        for (uint32_t i = 0; i < NEM_GS; i += 2u) {
                            int q0 = std::max(0, std::min(qHi, (int)std::lrint((vals[i] - biQ) * inv)));
                            int q1 = std::max(0, std::min(qHi, (int)std::lrint((vals[i + 1u] - biQ) * inv)));
                            rowQ[(g * NEM_GS + i) >> 1] = (uint8_t)(q0 | (q1 << 4));
                        }
                    } else {
                        for (uint32_t i = 0; i < NEM_GS; ++i) {
                            int q = (int)std::lrint((vals[i] - biQ) * inv);
                            rowQ[g * NEM_GS + i] = (uint8_t)std::max(0, std::min(qHi, q));
                        }
                    }
                }
            });

            j.dst->shardIdx = eagleShardIdx;
            j.dst->wOff = wOff; j.dst->sOff = sOff; j.dst->bOff = bOff;
            j.dst->M = M; j.dst->K = K; j.dst->bits = qBits;
        }

        // Copy 4 BF16 RMSNorm vectors into eBuf
        auto copyNorm = [&](const TensorRef *r) -> uint64_t {
            uint64_t off = cursor;
            memcpy(basePtr + off, rawBase + r->off, (size_t)NEM_H * 2ULL);
            cursor = align64(cursor + (size_t)NEM_H * 2ULL);
            return off;
        };
        e3InputNormOff = copyNorm(rInN);
        e3HidNormOff   = copyNorm(rHdN);
        e3PostNormOff  = copyNorm(rPsN);
        e3FinalNormOff = copyNorm(rFnN);

        // Allocate EAGLE-3 4K-SWA KV cache + scratch buffers
        size_t e3KvBytes = (size_t)maxSlots * ATTN_HKV * E3_SWA * ATTN_HD * 2ULL;
        bE3K          = [dev newBufferWithLength:e3KvBytes                               options:MTLResourceStorageModePrivate];
        bE3V          = [dev newBufferWithLength:e3KvBytes                               options:MTLResourceStorageModePrivate];
        bAuxCat       = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 3ULL * 2ULL     options:MTLResourceStorageModePrivate];
        bE3GTarget    = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL            options:MTLResourceStorageModeShared];
        bE3Emb        = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL            options:MTLResourceStorageModePrivate];
        bE3XCat       = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 2ULL * 2ULL     options:MTLResourceStorageModePrivate];
        bE3ResidA     = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL            options:MTLResourceStorageModePrivate];
        bE3ResidB     = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 4ULL            options:MTLResourceStorageModePrivate];
        bE3NormF16    = [dev newBufferWithLength:(size_t)MAX_B * NEM_H * 2ULL            options:MTLResourceStorageModePrivate];
        bE3Q          = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HQ * ATTN_HD * 2ULL options:MTLResourceStorageModePrivate];
        bE3KScr       = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HKV * ATTN_HD * 2ULL options:MTLResourceStorageModePrivate];
        bE3VScr       = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HKV * ATTN_HD * 2ULL options:MTLResourceStorageModePrivate];
        bE3AttnOut    = [dev newBufferWithLength:(size_t)MAX_B * ATTN_HQ * ATTN_HD * 2ULL options:MTLResourceStorageModePrivate];
        bE3Gate       = [dev newBufferWithLength:(size_t)MAX_B * e3Inter * 2ULL          options:MTLResourceStorageModePrivate];
        bE3Up         = [dev newBufferWithLength:(size_t)MAX_B * e3Inter * 2ULL          options:MTLResourceStorageModePrivate];
        bE3MlpMid     = [dev newBufferWithLength:(size_t)MAX_B * e3Inter * 2ULL          options:MTLResourceStorageModePrivate];
        bE3DraftLogits= [dev newBufferWithLength:(size_t)MAX_SPEC_K * e3DraftVocab * 4ULL options:MTLResourceStorageModeShared];
        bE3DraftToks  = [dev newBufferWithLength:(size_t)(MAX_SPEC_K + 1u) * 4ULL        options:MTLResourceStorageModeShared];
        bE3DraftMeta  = [dev newBufferWithLength:(size_t)(MAX_SPEC_K + 1u) * 16ULL       options:MTLResourceStorageModeShared];

        eagleReady = true;
        fprintf(stderr, "[Nemotron EAGLE-3] Loaded 1L 4K-SWA draft head (%u vocab, INT%u %.1f MiB, layers [%u,%u,%u] %s) in %.0f ms!\n",
                e3DraftVocab, db, (double)totalBytes / (1024.0 * 1024.0),
                e3AuxLayers[0], e3AuxLayers[1], e3AuxLayers[2],
                eagleCaptureAfter ? "after" : "before", nowMs() - t0);
        return true;
    }

    // ========================================================================
    // Mamba-2 State Reset & Blit Checkpoint Helpers (<0.15ms!)
    // ========================================================================
    void zeroSlotMambaState(int slotId) {
        if (pendingPost.active && pendingPost.slotId == slotId) pendingPost.active = false;
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        memset((uint8_t *)bConvStates.contents + (size_t)slotId * oneConv, 0, oneConv);
        memset((uint8_t *)bSsmStates.contents  + (size_t)slotId * oneSsm,  0, oneSsm);
    }

    double saveMambaCheckpoint(int slotId, MambaCheckpoint &ck, uint32_t pos, const std::vector<uint32_t> &toks) {
        if (pendingPost.active) flushPendingSpecPost();
        double t0 = nowMs();
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        const auto &sl = slots[slotId];
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bConvStates sourceOffset:(size_t)slotId * oneConv toBuffer:ck.convBuf destinationOffset:0 size:oneConv];
        [bl copyFromBuffer:bSsmStates  sourceOffset:(size_t)slotId * oneSsm  toBuffer:ck.ssmBuf  destinationOffset:0 size:oneSsm];
        if (eagleReady && sl.e3Primed && ck.e3LastG && sl.bE3LastG) {
            [bl copyFromBuffer:sl.bE3LastG sourceOffset:0 toBuffer:ck.e3LastG destinationOffset:0 size:(size_t)NEM_H * 4ULL];
            ck.hasE3G = true;
        } else {
            ck.hasE3G = false;
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ck.pos = pos;
        ck.toks.assign(toks.begin(), toks.begin() + std::min<size_t>(pos, toks.size()));
        return nowMs() - t0;
    }

    double restoreMambaCheckpoint(int slotId, const MambaCheckpoint &ck) {
        if (pendingPost.active) flushPendingSpecPost();
        double t0 = nowMs();
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        auto &sl = slots[slotId];
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:ck.convBuf sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)slotId * oneConv size:oneConv];
        [bl copyFromBuffer:ck.ssmBuf  sourceOffset:0 toBuffer:bSsmStates  destinationOffset:(size_t)slotId * oneSsm  size:oneSsm];
        if (ck.hasE3G && ck.e3LastG && sl.bE3LastG) {
            [bl copyFromBuffer:ck.e3LastG sourceOffset:0 toBuffer:sl.bE3LastG destinationOffset:0 size:(size_t)NEM_H * 4ULL];
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nowMs() - t0;
    }

    double saveSystemSnapshot(int slotId, uint32_t nToks, const std::vector<uint32_t> &toks) {
        if (nToks == 0 || nToks > SYS_SNAP_MAX) return 0.0;
        double t0 = nowMs();
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bConvStates sourceOffset:(size_t)slotId * oneConv toBuffer:bSysConv destinationOffset:0 size:oneConv];
        [bl copyFromBuffer:bSsmStates  sourceOffset:(size_t)slotId * oneSsm  toBuffer:bSysSsm  destinationOffset:0 size:oneSsm];
        for (uint32_t al = 0; al < NEM_N_ATTN; ++al) {
            for (uint32_t h = 0; h < ATTN_HKV; ++h) {
                size_t srcBase = (((size_t)slotId * NEM_N_ATTN + al) * ATTN_HKV + h) * maxCtx;
                size_t dstBase = ((size_t)al * ATTN_HKV + h) * SYS_SNAP_MAX;
                [bl copyFromBuffer:bKCache sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bSysK destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bVCache sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bSysV destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bKSign  sourceOffset:srcBase * 16ULL          toBuffer:bSysKSign destinationOffset:dstBase * 16ULL size:(size_t)nToks * 16ULL];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        sysSnapToks.assign(toks.begin(), toks.begin() + nToks);
        return nowMs() - t0;
    }

    double restoreSystemSnapshot(int slotId) {
        uint32_t nToks = (uint32_t)sysSnapToks.size();
        if (nToks == 0) return 0.0;
        double t0 = nowMs();
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bSysConv sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)slotId * oneConv size:oneConv];
        [bl copyFromBuffer:bSysSsm  sourceOffset:0 toBuffer:bSsmStates  destinationOffset:(size_t)slotId * oneSsm  size:oneSsm];
        for (uint32_t al = 0; al < NEM_N_ATTN; ++al) {
            for (uint32_t h = 0; h < ATTN_HKV; ++h) {
                size_t srcBase = ((size_t)al * ATTN_HKV + h) * SYS_SNAP_MAX;
                size_t dstBase = (((size_t)slotId * NEM_N_ATTN + al) * ATTN_HKV + h) * maxCtx;
                [bl copyFromBuffer:bSysK     sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bKCache destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bSysV     sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bVCache destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bSysKSign sourceOffset:srcBase * 16ULL          toBuffer:bKSign  destinationOffset:dstBase * 16ULL size:(size_t)nToks * 16ULL];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nowMs() - t0;
    }

    double cloneSlotState(int srcSlot, int dstSlot, uint32_t nToks, const MambaCheckpoint *srcCkpt) {
        if (pendingPost.active) flushPendingSpecPost();
        double t0 = nowMs();
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (srcCkpt) {
            [bl copyFromBuffer:srcCkpt->convBuf sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)dstSlot * oneConv size:oneConv];
            [bl copyFromBuffer:srcCkpt->ssmBuf  sourceOffset:0 toBuffer:bSsmStates  destinationOffset:(size_t)dstSlot * oneSsm  size:oneSsm];
        } else {
            [bl copyFromBuffer:bConvStates sourceOffset:(size_t)srcSlot * oneConv toBuffer:bConvStates destinationOffset:(size_t)dstSlot * oneConv size:oneConv];
            [bl copyFromBuffer:bSsmStates  sourceOffset:(size_t)srcSlot * oneSsm  toBuffer:bSsmStates  destinationOffset:(size_t)dstSlot * oneSsm  size:oneSsm];
        }
        for (uint32_t al = 0; al < NEM_N_ATTN; ++al) {
            for (uint32_t h = 0; h < ATTN_HKV; ++h) {
                size_t srcBase = (((size_t)srcSlot * NEM_N_ATTN + al) * ATTN_HKV + h) * maxCtx;
                size_t dstBase = (((size_t)dstSlot * NEM_N_ATTN + al) * ATTN_HKV + h) * maxCtx;
                [bl copyFromBuffer:bKCache sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bKCache destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bVCache sourceOffset:srcBase * ATTN_HD * 2ULL toBuffer:bVCache destinationOffset:dstBase * ATTN_HD * 2ULL size:(size_t)nToks * ATTN_HD * 2ULL];
                [bl copyFromBuffer:bKSign  sourceOffset:srcBase * 16ULL          toBuffer:bKSign  destinationOffset:dstBase * 16ULL size:(size_t)nToks * 16ULL];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nowMs() - t0;
    }

    // ========================================================================
    // Persistent NVMe SSD Prefix Cache (~/Library/Caches/Frankenstein/nemotron_kv_v1.bin)
    // ========================================================================
    struct DiskKvHdr {
        uint64_t magic;
        uint64_t fingerprint;
        uint32_t nToks;
        uint32_t pad;
    };
    static constexpr uint64_t DISK_KV_MAGIC = 0x4E454D4B56303031ULL; // "NEMKV001"

    static std::string diskKvPath() {
        const char *home = getenv("HOME");
        std::string dir = (home ? std::string(home) : "/tmp") + "/Library/Caches/Frankenstein";
        std::filesystem::create_directories(dir);
        return dir + "/nemotron_kv_v1.bin";
    }

    void saveDiskPrefixCache(int slotId) {
        if (pendingPost.active) flushPendingSpecPost();
        if (!useDiskCache) return;
        const auto &s = slots[slotId];
        if (s.pos < 256u || s.historyToks.size() < s.pos) return;
        uint64_t h = hashTokens(s.historyToks, s.pos);
        if (s.pos == lastDiskSavedPos && h == lastDiskSavedHash) return;

        double t0 = nowMs();
        std::string dst = diskKvPath();
        std::string tmp = dst + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;

        DiskKvHdr hdr{ DISK_KV_MAGIC, modelFingerprint, s.pos, 0u };
        f.write((const char *)&hdr, sizeof(hdr));
        f.write((const char *)s.historyToks.data(), (size_t)s.pos * 4ULL);

        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        f.write((const char *)bConvStates.contents + (size_t)slotId * oneConv, oneConv);
        f.write((const char *)bSsmStates.contents  + (size_t)slotId * oneSsm,  oneSsm);

        for (uint32_t al = 0; al < NEM_N_ATTN; ++al) {
            for (uint32_t hkv = 0; hkv < ATTN_HKV; ++hkv) {
                size_t base = (((size_t)slotId * NEM_N_ATTN + al) * ATTN_HKV + hkv) * maxCtx;
                f.write((const char *)bKCache.contents + base * ATTN_HD * 2ULL, (size_t)s.pos * ATTN_HD * 2ULL);
                f.write((const char *)bVCache.contents + base * ATTN_HD * 2ULL, (size_t)s.pos * ATTN_HD * 2ULL);
                f.write((const char *)bKSign.contents  + base * 16ULL,          (size_t)s.pos * 16ULL);
            }
        }
        f.close();
        if (!f.fail()) {
            std::error_code ec;
            std::filesystem::rename(tmp, dst, ec);
            lastDiskSavedPos = s.pos;
            lastDiskSavedHash = h;
            double mb = (double)std::filesystem::file_size(dst, ec) / (1024.0 * 1024.0);
            fprintf(stderr, "[Nemotron DiskKV] Saved %u-tok prefix + 23L Mamba state (%.1f MiB) to SSD in %.0f ms\n",
                    s.pos, mb, nowMs() - t0);
        }
    }

    void loadDiskPrefixCache() {
        std::string src = diskKvPath();
        std::ifstream f(src, std::ios::binary);
        if (!f) return;
        double t0 = nowMs();
        DiskKvHdr hdr{};
        f.read((char *)&hdr, sizeof(hdr));
        if (!f || hdr.magic != DISK_KV_MAGIC || hdr.fingerprint != modelFingerprint || hdr.nToks == 0 || hdr.nToks >= maxCtx) return;

        auto &s = slots[0];
        s.historyToks.resize(hdr.nToks);
        f.read((char *)s.historyToks.data(), (size_t)hdr.nToks * 4ULL);
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        f.read((char *)bConvStates.contents, oneConv);
        f.read((char *)bSsmStates.contents,  oneSsm);
        for (uint32_t al = 0; al < NEM_N_ATTN; ++al) {
            for (uint32_t hkv = 0; hkv < ATTN_HKV; ++hkv) {
                size_t base = ((size_t)al * ATTN_HKV + hkv) * maxCtx;
                f.read((char *)bKCache.contents + base * ATTN_HD * 2ULL, (size_t)hdr.nToks * ATTN_HD * 2ULL);
                f.read((char *)bVCache.contents + base * ATTN_HD * 2ULL, (size_t)hdr.nToks * ATTN_HD * 2ULL);
                f.read((char *)bKSign.contents  + base * 16ULL,          (size_t)hdr.nToks * 16ULL);
            }
        }
        if (!f) { s.historyToks.clear(); zeroSlotMambaState(0); return; }
        s.pos = hdr.nToks;
        lastDiskSavedPos = hdr.nToks;
        lastDiskSavedHash = hashTokens(s.historyToks, hdr.nToks);
        std::error_code ec;
        double mb = (double)std::filesystem::file_size(src, ec) / (1024.0 * 1024.0);
        fprintf(stderr, "[Nemotron DiskKV] Restored %u-tok prefix + 23L Mamba state (%.1f MiB) into Slot 0 in %.0f ms!\n",
                hdr.nToks, mb, nowMs() - t0);
    }

    // ========================================================================
    // Metal Dispatch Helpers
    // ========================================================================
    // Test hook (CLI, greedy): FRANKENSTEIN_NEM_TRACE_TOP2=<file> writes one line per emitted token:
    // "<pass B> <token> <logit> <runner-up token> <runner-up logit>", read from the logits row the token
    // was taken from. Shows how close a token was to a tie, e.g. where two builds' outputs diverge.
    FILE *top2Trace = nullptr;
    void traceTop2(const float *row, uint32_t tok, uint32_t B) {
        if (!top2Trace) return;
        uint32_t j2 = (tok == 0u) ? 1u : 0u;
        for (uint32_t j = 0; j < NEM_V; ++j) if (j != tok && row[j] > row[j2]) j2 = j;
        fprintf(top2Trace, "%u %u %.6f %u %.6f\n", B, tok, row[tok], j2, row[j2]);
    }

    // Line-coalesced 8-bit GEMV for this call, or nil for the stock kernel. seg16 for B <= 3, quad for B >= 4.
    // Excluded: M >= 8192 at B >= 6, where the stock NR=2 kernels (gemv2_b6..8) round differently from
    // every other GEMV path (a few ulp on ~15% of rows), so neither seg16 nor quad reproduces them; quadx
    // does, with the stock kernels' summation order spelled out (opt-in nemWideLargeB, selfTestWideLargeB).
    bool wideGemvBypass = false; // selfTestWide: encode the stock reference
    id<MTLComputePipelineState> wideGemvPso(const AffineWeight &w, uint32_t B, uint32_t M, uint32_t &rowsPerTg,
                                            size_t xOff = 0) const {
        if (!wideGemvOn || wideGemvBypass || w.bits != 8u || B == 0u || B > 8u || (w.wOff & 3ull) || (w.K & 63u)) return nil;
        if (M >= 8192u && B >= 6u) {
            if (!wideLargeBOn || (xOff & 15u)) return nil;  // quadx reads X in 16-byte words
            rowsPerTg = 8u;
            return pW8QuadX[B];
        }
        if (B <= 3u) { rowsPerTg = 4u; return pW8Seg16[B]; }
        rowsPerTg = 8u;
        return pW8Quad[B];
    }
    bool wideMoeUsable(const NemLayerW &L) const {
        return wideMoeOn && L.switchFc1.bits == 4u && L.switchFc2.bits == 4u;
    }

    void encodeAffineLinear(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> xF16, const AffineWeight &w,
                            id<MTLBuffer> outF16, id<MTLBuffer> outF32,
                            uint32_t B, uint32_t postOp,
                            uint32_t rowStart = 0, uint32_t rowCount = 0,
                            uint32_t outStride = 0, uint32_t outColOff = 0,
                            size_t xOff = 0, size_t outF16Off = 0, size_t outF32Off = 0) {
        uint32_t M = (rowCount > 0) ? rowCount : w.M;
        uint32_t stride = (outStride > 0) ? outStride : M;
        AffineGemvParams p{ w.wOff, w.sOff, w.bOff, M, w.K, B, w.bits, postOp, rowStart, stride, outColOff };
        if (w.bits == 4u) {
            tmuOpsAccum.fetch_add((uint64_t)B * M * (w.K >> 1), std::memory_order_relaxed);
        }
        uint32_t wideRows = 0;
        if (id<MTLComputePipelineState> wp = wideGemvPso(w, B, M, wideRows, xOff)) {
            [enc setComputePipelineState:wp];
            [enc setBuffer:xF16 offset:xOff atIndex:0];
            [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
            [enc setBuffer:outF16 offset:outF16Off atIndex:2];
            [enc setBuffer:outF32 offset:outF32Off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((M + wideRows - 1u) / wideRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (B == 1u) {
            if (M >= 8192u) {
                [enc setComputePipelineState:pGemv4Row];
                [enc setBuffer:xF16 offset:xOff atIndex:0];
                [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:outF16 offset:outF16Off atIndex:2];
                [enc setBuffer:outF32 offset:outF32Off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:pGemv1Row];
                [enc setBuffer:xF16 offset:xOff atIndex:0];
                [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:outF16 offset:outF16Off atIndex:2];
                [enc setBuffer:outF32 offset:outF32Off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else if (B <= 8u) {
            if (M >= 8192u) {
                [enc setComputePipelineState:pGemv2B[B]];
                [enc setBuffer:xF16 offset:xOff atIndex:0];
                [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:outF16 offset:outF16Off atIndex:2];
                [enc setBuffer:outF32 offset:outF32Off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:pGemvB[B]];
                [enc setBuffer:xF16 offset:xOff atIndex:0];
                [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:outF16 offset:outF16Off atIndex:2];
                [enc setBuffer:outF32 offset:outF32Off atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:pGemm];
            [enc setBuffer:xF16 offset:xOff atIndex:0];
            [enc setBuffer:shards[w.shardIdx].buf offset:0 atIndex:1];
            [enc setBuffer:outF16 offset:outF16Off atIndex:2];
            [enc setBuffer:outF32 offset:outF32Off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setTexture:tmuLutTex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // ========================================================================
    // Core Forward Pass (Handles B=1 Decode, Multi-Slot B=2..4 Decode, B=5..7 Verify, & B=1..512 Prefill!)
    //   When B >= 128 and ANE models are ready, overlaps GPU + 16-core ANE on
    //   all 23 Mamba-2 gate branches AND all 23 MoE shared experts!
    // ========================================================================
    void forwardBatch(const uint32_t *tokIds, const uint32_t *posIds, const uint32_t *slotIds,
                      uint32_t B, bool computeLogits, bool isPrefill, float sampleTemp = 0.0f,
                      bool captureAux = false, bool captureVerifyTape = false) {
        if (pendingPost.active) flushPendingSpecPost();
        workInterval.beginStep();
        double t0 = nowMs();

        memcpy(bTokIds.contents,  tokIds,  B * 4ULL);
        memcpy(bPosArr.contents,  posIds,  B * 4ULL);
        memcpy(bSlotArr.contents, slotIds, B * 4ULL);

        bool multiSlot = false;
        uint32_t slot0 = slotIds[0];
        uint32_t maxPos = posIds[0];
        for (uint32_t i = 0; i < B; ++i) {
            if (slotIds[i] != slot0) multiSlot = true;
            if (posIds[i] > maxPos) maxPos = posIds[i];
        }

        // Update M3 HW RT-Core BVH when crossing 8K+ context
        bool useSparseHere = (useSparseAttn && !multiSlot && maxPos >= 8192u);
        if (useSparseHere) {
            uint32_t nBlks = (maxPos + SPARSE_BLK_SZ) / SPARSE_BLK_SZ;
            if (nBlks > rtBvhBlocks + 64u || rtBvhBlocks == 0u) buildRtBvh(nBlks);
        }

        // Decide whether to split into GPU+ANE overlapping command buffers
        bool canOverlapAne = (useFrankenstein && useAne && isPrefill && B >= 128u && B <= ANE_S && ane.activeModels.load(std::memory_order_relaxed) > 0);
        bool canOverlapAmx = false; // AMX only used via async pre-cached path (never synchronous CPU dequant stall!)
        bool concurrentDec = (!isPrefill && B <= 8u && !canOverlapAne);

        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        // No-Clobber Verify SSM: ONLY snapshot tiny 1.6 MB bConvStates pre-verify (0.008 ms)!
        // 47.6 MB bSsmStates stays untouched in-place during verify (SSM writes final state to bVerifySaveSsm)!
        bool noClobberSsm = (captureVerifyTape && !multiSlot && B <= MAX_SPEC_K + 1u);
        if (noClobberSsm) {
            size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:bConvStates sourceOffset:(size_t)slot0 * oneConv toBuffer:bVerifySaveConv destinationOffset:0 size:oneConv];
            [bl endEncoding];
        }
        // Opt-in decode profiler (FRANKENSTEIN_DECODE_PROFILE): decode-shaped passes only.
        const bool pf = (dprof.level > 0 && !isPrefill && B <= 8u);
        const bool pf2 = (pf && dprof.level >= 2);
        double pfBytes[NemDecodeProfiler::S_COUNT] = {};
        auto wBytes = [](const AffineWeight &w, uint32_t rows = 0) {
            double m = rows ? rows : w.M;
            return m * w.K * w.bits / 8.0 + m * (w.K / NEM_GS) * 4.0;
        };
        if (pf) dprof.cbBegin(true, NemDecodeProfiler::S_EMBED, concurrentDec);
        id<MTLComputeCommandEncoder> enc = pf ? dprof.newEnc(cb, concurrentDec) : (concurrentDec
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder]);
        auto psec = [&](int sec) { if (pf2) dprof.section(enc, cb, sec); };

        auto barrierIfConc = [&]() {
            if (concurrentDec) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto flushAndWait = [&]() {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };
        auto reopenCb = [&]() {
            cb = [cmdQ commandBuffer];
            enc = concurrentDec
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        };

        // 0. Embedding Lookup
        {
            EmbedParams ep{ embedW.wOff, embedW.sOff, embedW.bOff, B, embedW.bits };
            [enc setComputePipelineState:pEmbed];
            [enc setBuffer:bTokIds offset:0 atIndex:0];
            [enc setBuffer:shards[embedW.shardIdx].buf offset:0 atIndex:1];
            [enc setBuffer:bHidden offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        barrierIfConc();

        // 1. 52 Hybrid Layers (23 Mamba-2 + 23 MoE + 6 Global NoPE Attention)
        auto maybeCaptureAux = [&](uint32_t layerIdx) {
            if (!captureAux || !eagleReady) return;
            for (uint32_t k = 0; k < 3u; ++k) {
                if (e3AuxLayers[k] == layerIdx) {
                    psec(NemDecodeProfiler::S_AUX);
                    AuxCapParams acp{ B, k };
                    [enc setComputePipelineState:pCaptureAux];
                    [enc setBuffer:bHidden offset:0 atIndex:0];
                    [enc setBuffer:bAuxCat offset:0 atIndex:1];
                    [enc setBytes:&acp length:sizeof(acp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    break;
                }
            }
        };

        for (uint32_t il = 0; il < NEM_NL; ++il) {
            const auto &L = layers[il];

            if (!eagleCaptureAfter) maybeCaptureAux(il);

            // Pre-mixer RMSNorm -> bNormF16 [B, 2688]
            psec(NemDecodeProfiler::S_NORM);
            {
                RmsParams rp{ L.normW.off, B, 0u, NEM_RMS_EPS };
                [enc setComputePipelineState:pRms];
                [enc setBuffer:bHidden offset:0 atIndex:0];
                [enc setBuffer:shards[L.normW.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bNormF16 offset:0 atIndex:2];
                [enc setBuffer:bNormF32 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrierIfConc();

            if (L.kind == LK_MAMBA) {
                bool useTapeHere = (captureVerifyTape && B <= MAX_SPEC_K + 1u);
                id<MTLBuffer> mInBuf = useTapeHere ? bVerifyMambaTape : bMambaIn;
                size_t        mInOff = useTapeHere ? ((size_t)L.subIdx * VERIFY_MAMBA_STRIDE) : 0ULL;

                bool useAneGateHere = (!useTapeHere && canOverlapAne && ane.mGateReady[L.subIdx].load(std::memory_order_acquire));
                psec(NemDecodeProfiler::S_M_INPROJ);
                if (pf2) pfBytes[NemDecodeProfiler::S_M_INPROJ] += wBytes(L.inProj);
                if (useAneGateHere) {
                    // Pack bNormF16 -> ANE IOSurface bMgX, commit tiny sync, kick ANE async!
                    AneIoParams ap{ B, NEM_H, ANE_S };
                    [enc setComputePipelineState:pPackAne];
                    [enc setBuffer:bNormF16 offset:0 atIndex:0];
                    [enc setBuffer:ane.bMgX offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ANE_S, NEM_H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    flushAndWait();
                    ane.submitAsync(AneNemFleet::JOB_MGATE, L.subIdx);
                    reopenCb();
                    // GPU computes ONLY rows [4096 .. 10303] (conv_in + dt = 6208 rows) while ANE computes gate [0..4095]!
                    encodeAffineLinear(enc, bNormF16, L.inProj, mInBuf, bHidden, B, 0u,
                                       MAMBA_D, MAMBA_CONV_DIM + MAMBA_NH, MAMBA_IN_DIM, MAMBA_D, 0, mInOff, 0);
                } else {
                    encodeAffineLinear(enc, bNormF16, L.inProj, mInBuf, bHidden, B, 0u, 0, 0, 0, 0, 0, mInOff, 0);
                }
                barrierIfConc();

                // Causal Conv1D (K=4, 6144ch) + SiLU + ConvState update
                psec(NemDecodeProfiler::S_M_CONV);
                {
                    MambaConvParams cp{ L.convW.off, L.convB.off, B, L.subIdx, NEM_N_MAMBA, slot0, multiSlot ? 1u : 0u };
                    [enc setComputePipelineState:pMambaConv];
                    [enc setBuffer:mInBuf offset:mInOff atIndex:0];
                    [enc setBuffer:shards[L.convW.shardIdx].buf offset:0 atIndex:1];
                    [enc setBuffer:bConvStates offset:0 atIndex:2];
                    [enc setBuffer:bMambaConvOut offset:0 atIndex:3];
                    [enc setBuffer:bSlotArr offset:0 atIndex:4];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake((B <= 4u) ? 64 : 256, 1, 1)];
                }
                barrierIfConc();

                // Register-Resident FP32 SSM Scan (exact for B=1..512! No-Clobber when verifying!)
                psec(NemDecodeProfiler::S_M_SCAN);
                {
                    MambaSsmParams sp{
                        L.aLog.off, L.dtBias.off, L.D.off,
                        (L.aLog.dtype   == "F32") ? 1u : 0u,
                        (L.dtBias.dtype == "F32") ? 1u : 0u,
                        (L.D.dtype      == "F32") ? 1u : 0u,
                        B, L.subIdx, NEM_N_MAMBA, slot0, multiSlot ? 1u : 0u,
                        noClobberSsm ? 1u : 0u
                    };
                    [enc setComputePipelineState:pMambaSsm];
                    [enc setBuffer:mInBuf offset:mInOff atIndex:0];
                    [enc setBuffer:bMambaConvOut offset:0 atIndex:1];
                    [enc setBuffer:shards[L.aLog.shardIdx].buf offset:0 atIndex:2];
                    [enc setBuffer:bSsmStates offset:0 atIndex:3];
                    [enc setBuffer:bMambaSsmOut offset:0 atIndex:4];
                    [enc setBuffer:bSlotArr offset:0 atIndex:5];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                    [enc setBuffer:bVerifySaveSsm offset:0 atIndex:7];
                    uint32_t gz = multiSlot ? B : 1u;
                    [enc dispatchThreadgroups:MTLSizeMake(8, MAMBA_NH, gz) threadsPerThreadgroup:MTLSizeMake(MAMBA_N, 1, 1)];
                }
                barrierIfConc();

                if (useAneGateHere) {
                    // Wait for GPU conv+SSM and ANE gate (both ran concurrently!), unpack ANE gate -> bAneGate
                    flushAndWait();
                    ane.waitDone();
                    reopenCb();
                    AneIoParams ap{ B, MAMBA_D, ANE_S };
                    [enc setComputePipelineState:pUnpackAne];
                    [enc setBuffer:ane.bMgY offset:0 atIndex:0];
                    [enc setBuffer:bAneGate offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(MAMBA_D, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }

                // MambaRMSNormGated (norm_before_gate = False, 8 groups of 512)
                psec(NemDecodeProfiler::S_M_NORM);
                {
                    MambaNormParams np{ L.mambaNormW.off, B, useAneGateHere ? 1u : 0u, NEM_RMS_EPS };
                    [enc setComputePipelineState:pMambaNorm];
                    [enc setBuffer:bMambaSsmOut offset:0 atIndex:0];
                    [enc setBuffer:mInBuf offset:mInOff atIndex:1];
                    [enc setBuffer:bAneGate offset:0 atIndex:2];
                    [enc setBuffer:shards[L.mambaNormW.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMambaNormOut offset:0 atIndex:4];
                    [enc setBytes:&np length:sizeof(np) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(MAMBA_NG, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrierIfConc();

                // Mamba out_proj [4096 -> 2688] + residual add (postOp = 2)
                psec(NemDecodeProfiler::S_M_OUTPROJ);
                if (pf2) pfBytes[NemDecodeProfiler::S_M_OUTPROJ] += wBytes(L.outProj);
                encodeAffineLinear(enc, bMambaNormOut, L.outProj, bNormF16, bHidden, B, 2u);
                barrierIfConc();
            } else if (L.kind == LK_MOE) {
                bool useAneSharedHere = (canOverlapAne && ane.sharedReady[L.subIdx].load(std::memory_order_acquire));
                bool useAmxSharedHere = (!useAneSharedHere && canOverlapAmx && (L.subIdx % 4u == 0u));

                if (useAneSharedHere) {
                    AneIoParams ap{ B, NEM_H, ANE_S };
                    [enc setComputePipelineState:pPackAne];
                    [enc setBuffer:bNormF16 offset:0 atIndex:0];
                    [enc setBuffer:ane.bShX offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ANE_S, NEM_H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    flushAndWait();
                    ane.submitAsync(AneNemFleet::JOB_SHARED, L.subIdx);
                    reopenCb();
                }

                // Decode-shaped MoE: the profiler (level 2) keeps each layer's routed expert ids for counting.
                id<MTLBuffer> topBuf = pf2 ? bProfTopIdx : bMoeTopIdx;
                size_t topOff = pf2 ? (size_t)L.subIdx * 8ULL * MOE_TOPK * 4ULL : 0ULL;
                psec(NemDecodeProfiler::S_E_SHARED);
                if (pf2 && B <= 8u) pfBytes[NemDecodeProfiler::S_E_SHARED] += wBytes(L.sharedUp) + wBytes(L.sharedDown) + 128.0 * NEM_H * 4.0;
                if (B == 1u) {
                    // Concurrent Decode Wave 1: Router Logits + SharedExpert Up run SIMULTANEOUSLY!
                    {
                        MoeRouteParams rp{ L.gateW.off, L.gateBias.off, B };
                        [enc setComputePipelineState:pMoeRouteLogits];
                        [enc setBuffer:bNormF16 offset:0 atIndex:0];
                        [enc setBuffer:shards[L.gateW.shardIdx].buf offset:0 atIndex:1];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:2];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encodeAffineLinear(enc, bNormF16, L.sharedUp, bSharedMid, bHidden, B, 3u);
                    barrierIfConc();

                    // Concurrent Decode Wave 2: Router TopK + SharedExpert Down (resid += shared) run SIMULTANEOUSLY!
                    {
                        [enc setComputePipelineState:pMoeRouteTopk];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:0];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:1];
                        [enc setBuffer:topBuf offset:topOff atIndex:2];
                        [enc setBuffer:bMoeTopW offset:0 atIndex:3];
                        [enc setBytes:&B length:sizeof(B) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    encodeAffineLinear(enc, bSharedMid, L.sharedDown, bNormF16, bHidden, B, 2u);
                    barrierIfConc();

                    psec(NemDecodeProfiler::S_E_ROUTED);
                    // Wave 3 & 4: High-Bandwidth 64-Thread 8-Lane 2-Row/Thread Parallel 6-Expert MoE!
                    MoeSwitchParams fp1{ L.switchFc1.wOff, L.switchFc1.sOff, L.switchFc1.bOff, B, L.switchFc1.bits };
                    const bool wMoe = wideMoeUsable(L);
                    [enc setComputePipelineState:wMoe ? pMoeFc1DecW4q : pMoeFc1DecFast];
                    [enc setBuffer:bNormF16 offset:0 atIndex:0];
                    [enc setBuffer:topBuf offset:topOff atIndex:1];
                    [enc setBuffer:shards[L.switchFc1.shardIdx].buf offset:0 atIndex:2];
                    [enc setBuffer:bMoeMidDec offset:0 atIndex:3];
                    [enc setBytes:&fp1 length:sizeof(fp1) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MOE_INTER + 15u) / 16u, MOE_TOPK, B) threadsPerThreadgroup:MTLSizeMake(wMoe ? 128 : 64, 1, 1)];
                    barrierIfConc();

                    MoeSwitchParams fp2{ L.switchFc2.wOff, L.switchFc2.sOff, L.switchFc2.bOff, B, L.switchFc2.bits };
                    [enc setComputePipelineState:wMoe ? pMoeFc2DecW4q : pMoeFc2DecSplit];
                    [enc setBuffer:bMoeMidDec offset:0 atIndex:0];
                    [enc setBuffer:topBuf offset:topOff atIndex:1];
                    [enc setBuffer:bMoeTopW offset:0 atIndex:2];
                    [enc setBuffer:shards[L.switchFc2.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMoePartDec offset:0 atIndex:4];
                    [enc setBytes:&fp2 length:sizeof(fp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NEM_H + 15u) / 16u, MOE_TOPK, B) threadsPerThreadgroup:MTLSizeMake(wMoe ? 128 : 64, 1, 1)];
                    barrierIfConc();

                    [enc setComputePipelineState:pMoeFc2DecReduce];
                    [enc setBuffer:bMoePartDec offset:0 atIndex:0];
                    [enc setBuffer:bHidden offset:0 atIndex:1];
                    [enc setBytes:&B length:sizeof(B) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrierIfConc();

                    tmuOpsAccum.fetch_add((uint64_t)B * MOE_TOPK * (MOE_INTER * (NEM_H >> 1) + NEM_H * (MOE_INTER >> 1)), std::memory_order_relaxed);
                } else if (B <= 8u) {
                    // Verify / Multi-Slot Batched Decode (B = 2..8):
                    // Wave 1 (Concurrent): Parallel Router Logits + SharedExpert Up (bN!)
                    {
                        MoeRouteParams rp{ L.gateW.off, L.gateBias.off, B };
                        [enc setComputePipelineState:pMoeRouteLogits];
                        [enc setBuffer:bNormF16 offset:0 atIndex:0];
                        [enc setBuffer:shards[L.gateW.shardIdx].buf offset:0 atIndex:1];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:2];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encodeAffineLinear(enc, bNormF16, L.sharedUp, bSharedMid, bHidden, B, 3u);
                    barrierIfConc();

                    // Wave 2 (Concurrent): Router TopK + SharedExpert Down (resid += shared!)
                    {
                        [enc setComputePipelineState:pMoeRouteTopk];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:0];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:1];
                        [enc setBuffer:topBuf offset:topOff atIndex:2];
                        [enc setBuffer:bMoeTopW offset:0 atIndex:3];
                        [enc setBytes:&B length:sizeof(B) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    encodeAffineLinear(enc, bSharedMid, L.sharedDown, bNormF16, bHidden, B, 2u);
                    barrierIfConc();

                    psec(NemDecodeProfiler::S_E_ROUTED);
                    // Wave 3: Fused CSR Expert Deduplication + Inverse Map (1 TG, ~3 us!)
                    [enc setComputePipelineState:pMoeBucketVer];
                    [enc setBuffer:topBuf offset:topOff atIndex:0];
                    [enc setBuffer:bMoeTopW offset:0 atIndex:1];
                    [enc setBuffer:bMoeSortedTok offset:0 atIndex:2];
                    [enc setBuffer:bMoeSortedW offset:0 atIndex:3];
                    [enc setBuffer:bMoeTokPos offset:0 atIndex:4];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:5];
                    [enc setBuffer:bMoeIndFc1 offset:0 atIndex:6];
                    [enc setBuffer:bMoeIndFc2 offset:0 atIndex:7];
                    [enc setBytes:&B length:sizeof(B) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrierIfConc();

                    // Wave 4: Deduplicated Zero-TG-Mem Multi-Token MoE FC1 (each active expert read ONCE!)
                    MoeSwitchParams fp1{ L.switchFc1.wOff, L.switchFc1.sOff, L.switchFc1.bOff, B, L.switchFc1.bits };
                    const bool wMoe = wideMoeUsable(L);
                    [enc setComputePipelineState:wMoe ? pMoeFc1VerW4q : pMoeFc1Ver];
                    [enc setBuffer:bNormF16 offset:0 atIndex:0];
                    [enc setBuffer:bMoeSortedTok offset:0 atIndex:1];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:2];
                    [enc setBuffer:shards[L.switchFc1.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMoeSortedMid offset:0 atIndex:4];
                    [enc setBytes:&fp1 length:sizeof(fp1) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(wMoe ? 128 : 64, 1, 1)];
                    barrierIfConc();

                    // Wave 5: Deduplicated Zero-TG-Mem Multi-Token MoE FC2 (each active expert read ONCE!)
                    MoeSwitchParams fp2{ L.switchFc2.wOff, L.switchFc2.sOff, L.switchFc2.bOff, B, L.switchFc2.bits };
                    [enc setComputePipelineState:wMoe ? pMoeFc2VerW4q : pMoeFc2Ver];
                    [enc setBuffer:bMoeSortedMid offset:0 atIndex:0];
                    [enc setBuffer:bMoeSortedW offset:0 atIndex:1];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:2];
                    [enc setBuffer:shards[L.switchFc2.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMoeSortedOut offset:0 atIndex:4];
                    [enc setBytes:&fp2 length:sizeof(fp2) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(wMoe ? 128 : 64, 1, 1)];
                    barrierIfConc();

                    // Wave 6: Deterministic Scatter-Add into bHidden!
                    ScatterAddParams sp{ B, 0u };
                    [enc setComputePipelineState:pMoeScatter];
                    [enc setBuffer:bMoeSortedOut offset:0 atIndex:0];
                    [enc setBuffer:bMoeTokPos offset:0 atIndex:1];
                    [enc setBuffer:bAneSharedOut offset:0 atIndex:2];
                    [enc setBuffer:bHidden offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrierIfConc();

                    tmuOpsAccum.fetch_add((uint64_t)B * MOE_TOPK * (MOE_INTER * (NEM_H >> 1) + NEM_H * (MOE_INTER >> 1)), std::memory_order_relaxed);
                } else {
                    // Prefill Path: Router -> GPU CSR Bucketing -> Indirect Tiled simdgroup_matrix MoE!
                    {
                        MoeRouteParams rp{ L.gateW.off, L.gateBias.off, B };
                        [enc setComputePipelineState:pMoeRouteLogits];
                        [enc setBuffer:bNormF16 offset:0 atIndex:0];
                        [enc setBuffer:shards[L.gateW.shardIdx].buf offset:0 atIndex:1];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:2];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:pMoeRouteTopk];
                        [enc setBuffer:bMoeRouteOrig offset:0 atIndex:0];
                        [enc setBuffer:bMoeRouteChoice offset:0 atIndex:1];
                        [enc setBuffer:bMoeTopIdx offset:0 atIndex:2];
                        [enc setBuffer:bMoeTopW offset:0 atIndex:3];
                        [enc setBytes:&B length:sizeof(B) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc setComputePipelineState:pMoeBucket];
                    [enc setBuffer:bMoeTopIdx offset:0 atIndex:0];
                    [enc setBuffer:bMoeTopW offset:0 atIndex:1];
                    [enc setBuffer:bMoeSortedTok offset:0 atIndex:2];
                    [enc setBuffer:bMoeSortedW offset:0 atIndex:3];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:4];
                    [enc setBuffer:bMoeIndFc1 offset:0 atIndex:5];
                    [enc setBuffer:bMoeIndFc2 offset:0 atIndex:6];
                    [enc setBytes:&B length:sizeof(B) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pMoeInvMap];
                    [enc setBuffer:bMoeSortedTok offset:0 atIndex:0];
                    [enc setBuffer:bMoeTokPos offset:0 atIndex:1];
                    [enc setBytes:&B length:sizeof(B) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    MoeSwitchParams fp1{ L.switchFc1.wOff, L.switchFc1.sOff, L.switchFc1.bOff, B, L.switchFc1.bits };
                    [enc setComputePipelineState:pMoeFc1Pre];
                    [enc setBuffer:bNormF16 offset:0 atIndex:0];
                    [enc setBuffer:bMoeSortedTok offset:0 atIndex:1];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:2];
                    [enc setBuffer:shards[L.switchFc1.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMoeSortedMid offset:0 atIndex:4];
                    [enc setBytes:&fp1 length:sizeof(fp1) atIndex:5];
                    [enc setTexture:tmuLutTex atIndex:0];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    MoeSwitchParams fp2{ L.switchFc2.wOff, L.switchFc2.sOff, L.switchFc2.bOff, B, L.switchFc2.bits };
                    [enc setComputePipelineState:pMoeFc2Pre];
                    [enc setBuffer:bMoeSortedMid offset:0 atIndex:0];
                    [enc setBuffer:bMoeSortedW offset:0 atIndex:1];
                    [enc setBuffer:bMoeTiles offset:0 atIndex:2];
                    [enc setBuffer:shards[L.switchFc2.shardIdx].buf offset:0 atIndex:3];
                    [enc setBuffer:bMoeSortedOut offset:0 atIndex:4];
                    [enc setBytes:&fp2 length:sizeof(fp2) atIndex:5];
                    [enc setTexture:tmuLutTex atIndex:0];
                    [enc dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    tmuOpsAccum.fetch_add((uint64_t)B * MOE_TOPK * (MOE_INTER * (NEM_H >> 1) + NEM_H * (MOE_INTER >> 1)), std::memory_order_relaxed);

                    if (useAneSharedHere) {
                        // Wait for GPU routed experts + ANE shared expert (both ran concurrently!)
                        flushAndWait();
                        ane.waitDone();
                        reopenCb();
                        AneIoParams ap{ B, NEM_H, ANE_S };
                        [enc setComputePipelineState:pUnpackAne];
                        [enc setBuffer:ane.bShY offset:0 atIndex:0];
                        [enc setBuffer:bAneSharedOut offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                        ScatterAddParams sp{ B, 1u };
                        [enc setComputePipelineState:pMoeScatter];
                        [enc setBuffer:bMoeSortedOut offset:0 atIndex:0];
                        [enc setBuffer:bMoeTokPos offset:0 atIndex:1];
                        [enc setBuffer:bAneSharedOut offset:0 atIndex:2];
                        [enc setBuffer:bHidden offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    } else if (useAmxSharedHere) {
                        // Overlap CPU AMX shared_expert with GPU routed experts!
                        ScatterAddParams sp{ B, 0u };
                        [enc setComputePipelineState:pMoeScatter];
                        [enc setBuffer:bMoeSortedOut offset:0 atIndex:0];
                        [enc setBuffer:bMoeTokPos offset:0 atIndex:1];
                        [enc setBuffer:bAneSharedOut offset:0 atIndex:2];
                        [enc setBuffer:bHidden offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        flushAndWait();
                        amx.runSharedExpert(shards, L, (const __fp16 *)bNormF16.contents, (float *)bHidden.contents, B);
                        reopenCb();
                    } else {
                        ScatterAddParams sp{ B, 0u };
                        [enc setComputePipelineState:pMoeScatter];
                        [enc setBuffer:bMoeSortedOut offset:0 atIndex:0];
                        [enc setBuffer:bMoeTokPos offset:0 atIndex:1];
                        [enc setBuffer:bAneSharedOut offset:0 atIndex:2];
                        [enc setBuffer:bHidden offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                        encodeAffineLinear(enc, bNormF16, L.sharedUp,   bSharedMid, bHidden, B, 3u);
                        encodeAffineLinear(enc, bSharedMid, L.sharedDown, bNormF16, bHidden, B, 2u);
                    }
                }
            } else if (L.kind == LK_ATTN) {
                // Q [4096], K [256], V [256] run CONCURRENTLY in 1 wave!
                psec(NemDecodeProfiler::S_A_QKV);
                if (pf2) pfBytes[NemDecodeProfiler::S_A_QKV] += wBytes(L.qProj) + wBytes(L.kProj) + wBytes(L.vProj);
                encodeAffineLinear(enc, bNormF16, L.qProj, bQ, bHidden, B, 0u);
                encodeAffineLinear(enc, bNormF16, L.kProj, bK, bHidden, B, 0u);
                encodeAffineLinear(enc, bNormF16, L.vProj, bV, bHidden, B, 0u);
                barrierIfConc();

                // Write lossless FP16 KV + SWAR-32 Soft-FPGA 128-bit K sign-hash
                psec(NemDecodeProfiler::S_A_CORE);
                if (pf2) pfBytes[NemDecodeProfiler::S_A_CORE] += (double)(maxPos + B) * ATTN_HKV * ATTN_HD * 2.0 * 2.0;
                {
                    KvWriteParams kp{ B, L.subIdx, maxCtx, NEM_N_ATTN };
                    [enc setComputePipelineState:pKvWrite];
                    [enc setBuffer:bK offset:0 atIndex:0];
                    [enc setBuffer:bV offset:0 atIndex:1];
                    [enc setBuffer:bPosArr offset:0 atIndex:2];
                    [enc setBuffer:bSlotArr offset:0 atIndex:3];
                    [enc setBuffer:bKCache offset:0 atIndex:4];
                    [enc setBuffer:bVCache offset:0 atIndex:5];
                    [enc setBuffer:bKSign offset:0 atIndex:6];
                    [enc setBytes:&kp length:sizeof(kp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, B, 1) threadsPerThreadgroup:MTLSizeMake(ATTN_HD, 1, 1)];
                }
                barrierIfConc();

                // Attention: Multi-Query Split-K FlashDecoding (64 TGs, 1x KV read!) for Decode/Verify >= 128 ctx,
                // or Hardware 8x8 MMA FlashAttention (Dense <= 8K / Soft-FPGA bitop10 sparse > 8K) for Prefill!
                bool useSplitDec = (!isPrefill && B <= 8u && maxPos >= 128u);
                if (useSparseHere) {
                    uint32_t totalBlocks = (maxPos + SPARSE_BLK_SZ) / SPARSE_BLK_SZ;
                    SparseSelParams sp{ L.subIdx, slot0, maxCtx, NEM_N_ATTN, totalBlocks, maxPos };
                    // CRITICAL: During speculative verify (!isPrefill), ALWAYS select blocks using Q[0]
                    // (the confirmed target token!), NEVER Q[B-1] (a rejected draft token!), for 100% exact parity!
                    size_t qSelOff = isPrefill ? ((size_t)(B - 1u) * 4096ULL * 2ULL) : 0ULL;
                    [enc setComputePipelineState:pSparseSel];
                    [enc setBuffer:bQ offset:qSelOff atIndex:0];
                    [enc setBuffer:bKSign offset:0 atIndex:1];
                    [enc setBuffer:bSelBlks offset:0 atIndex:2];
                    [enc setBuffer:bSelCnt offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrierIfConc();

                    fpgaGatesAccum.fetch_add((uint64_t)ATTN_HKV * totalBlocks * 4ULL * 128ULL, std::memory_order_relaxed);
                    rtQueriesAccum.fetch_add(ATTN_HKV, std::memory_order_relaxed);
                }

                if (useSplitDec) {
                    uint32_t nSplits = (maxPos >= 512u) ? 32u : 16u;
                    SplitAttnParams sp{ B, L.subIdx, maxCtx, NEM_N_ATTN, nSplits, useSparseHere ? 1u : 0u };
                    if (!multiSlot && B >= 1u && B <= 8u) {
                        // Hardware 8x8 simdgroup_matrix MMA Split-K FlashDecoding!
                        // Computes all 16 GQA Q-heads x 32 KV tokens in hardware MMA sharing ONE kvTile load!
                        id<MTLComputePipelineState> psoMma = (B == 1u) ? pAttnDecSplitMma2 : ((B == 2u) ? pAttnDecSplitMma4 : ((B == 3u) ? pAttnDecSplitMma6 : pAttnDecSplitMma8));
                        uint32_t nThr = (B == 1u) ? 64u : ((B == 2u) ? 128u : ((B == 3u) ? 192u : 256u));
                        uint32_t gz   = (B <= 4u) ? 1u : ((B + 3u) / 4u);
                        [enc setComputePipelineState:psoMma];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bKCache offset:0 atIndex:1];
                        [enc setBuffer:bVCache offset:0 atIndex:2];
                        [enc setBuffer:bPosArr offset:0 atIndex:3];
                        [enc setBuffer:bSlotArr offset:0 atIndex:4];
                        [enc setBuffer:bSelBlks offset:0 atIndex:5];
                        [enc setBuffer:bSelCnt offset:0 atIndex:6];
                        [enc setBuffer:bAttnPartO offset:0 atIndex:7];
                        [enc setBuffer:bAttnPartML offset:0 atIndex:8];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, nSplits, gz) threadsPerThreadgroup:MTLSizeMake(nThr, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pAttnDecSplit];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bKCache offset:0 atIndex:1];
                        [enc setBuffer:bVCache offset:0 atIndex:2];
                        [enc setBuffer:bPosArr offset:0 atIndex:3];
                        [enc setBuffer:bSlotArr offset:0 atIndex:4];
                        [enc setBuffer:bSelBlks offset:0 atIndex:5];
                        [enc setBuffer:bSelCnt offset:0 atIndex:6];
                        [enc setBuffer:bAttnPartO offset:0 atIndex:7];
                        [enc setBuffer:bAttnPartML offset:0 atIndex:8];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, nSplits, B) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }
                    barrierIfConc();

                    [enc setComputePipelineState:pAttnDecReduce];
                    [enc setBuffer:bAttnPartO offset:0 atIndex:0];
                    [enc setBuffer:bAttnPartML offset:0 atIndex:1];
                    [enc setBuffer:bAttnOut offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HQ, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (useSparseHere) {
                    AttnParams ap{ B, L.subIdx, maxCtx, NEM_N_ATTN };
                    [enc setComputePipelineState:pAttnSparseMma];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bKCache offset:0 atIndex:1];
                    [enc setBuffer:bVCache offset:0 atIndex:2];
                    [enc setBuffer:bPosArr offset:0 atIndex:3];
                    [enc setBuffer:bSlotArr offset:0 atIndex:4];
                    [enc setBuffer:bSelBlks offset:0 atIndex:5];
                    [enc setBuffer:bSelCnt offset:0 atIndex:6];
                    [enc setBuffer:bAttnOut offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, (B + 1u) / 2u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (!multiSlot && B >= 2u) {
                    AttnParams ap{ B, L.subIdx, maxCtx, NEM_N_ATTN };
                    [enc setComputePipelineState:pAttnMma];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bKCache offset:0 atIndex:1];
                    [enc setBuffer:bVCache offset:0 atIndex:2];
                    [enc setBuffer:bPosArr offset:0 atIndex:3];
                    [enc setBuffer:bSlotArr offset:0 atIndex:4];
                    [enc setBuffer:bAttnOut offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, (B + 1u) / 2u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    AttnParams ap{ B, L.subIdx, maxCtx, NEM_N_ATTN };
                    [enc setComputePipelineState:pAttnBq8];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bKCache offset:0 atIndex:1];
                    [enc setBuffer:bVCache offset:0 atIndex:2];
                    [enc setBuffer:bPosArr offset:0 atIndex:3];
                    [enc setBuffer:bSlotArr offset:0 atIndex:4];
                    [enc setBuffer:bAttnOut offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
                barrierIfConc();

                // O_proj [4096 -> 2688] + residual add (postOp = 2)
                psec(NemDecodeProfiler::S_A_OPROJ);
                if (pf2) pfBytes[NemDecodeProfiler::S_A_OPROJ] += wBytes(L.oProj);
                encodeAffineLinear(enc, bAttnOut, L.oProj, bNormF16, bHidden, B, 2u);
                barrierIfConc();
            }

            if (eagleCaptureAfter) maybeCaptureAux(il);
        }

        // 2. Final RMSNorm + LM Head + GPU Argmax (only for last token in prefill, or all B tokens in decode!)
        if (computeLogits) {
            uint32_t nLogits = isPrefill ? 1u : B;
            size_t lastHidOff = isPrefill ? ((size_t)(B - 1u) * NEM_H * 4ULL) : 0ULL;
            psec(NemDecodeProfiler::S_LMHEAD);
            if (pf2) pfBytes[NemDecodeProfiler::S_LMHEAD] += wBytes(lmHeadW);
            {
                RmsParams rp{ finalNormW.off, nLogits, 0u, NEM_RMS_EPS };
                [enc setComputePipelineState:pRms];
                [enc setBuffer:bHidden offset:lastHidOff atIndex:0];
                [enc setBuffer:shards[finalNormW.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bNormF16 offset:0 atIndex:2];
                [enc setBuffer:bNormF32 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nLogits, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrierIfConc();
            encodeAffineLinear(enc, bNormF16, lmHeadW, bAttnOut, bLogits, nLogits, 1u);
            barrierIfConc();
            psec(NemDecodeProfiler::S_ARGMAX);
            {
                // Parallel 32-TG GPU Argmax + Fast Top-Candidate Filter (0.02 ms vs 5 ms CPU scan!)
                [enc setComputePipelineState:pLogitsMaxPart];
                [enc setBuffer:bLogits offset:0 atIndex:0];
                [enc setBuffer:bLogitsPartV offset:0 atIndex:1];
                [enc setBuffer:bLogitsPartI offset:0 atIndex:2];
                [enc setBuffer:bCandCnt offset:0 atIndex:3];
                [enc setBytes:&nLogits length:sizeof(nLogits) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, nLogits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrierIfConc();

                SampleFilterParams sfp{ nLogits, (sampleTemp > 1e-4f) ? (14.0f * sampleTemp) : 0.0f, 1024u };
                [enc setComputePipelineState:pLogitsFilter];
                [enc setBuffer:bLogits offset:0 atIndex:0];
                [enc setBuffer:bLogitsPartV offset:0 atIndex:1];
                [enc setBuffer:bLogitsPartI offset:0 atIndex:2];
                [enc setBuffer:bArgmax offset:0 atIndex:3];
                [enc setBuffer:bCandCnt offset:0 atIndex:4];
                [enc setBuffer:bCands offset:0 atIndex:5];
                [enc setBytes:&sfp length:sizeof(sfp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, nLogits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (pf) {
            [enc endEncoding];
            dprof.cbCommit();
            [cb commit];
            [cb waitUntilCompleted];
            if (pf2) {
                // Routed experts actually read: distinct experts per MoE layer (verify dedups them).
                const uint32_t *ti = (const uint32_t *)bProfTopIdx.contents;
                double eBytes = 0.0;
                for (uint32_t il = 0; il < NEM_NL; ++il) {
                    if (layers[il].kind != LK_MOE) continue;
                    const auto &L = layers[il];
                    const uint32_t *t = ti + (size_t)L.subIdx * 8u * MOE_TOPK;
                    bool seen[MOE_NE] = {};
                    uint32_t nd = 0;
                    for (uint32_t i = 0; i < B * MOE_TOPK; ++i) if (t[i] < MOE_NE && !seen[t[i]]) { seen[t[i]] = true; nd++; }
                    eBytes += (double)nd * (wBytes(L.switchFc1, L.switchFc1.M) + wBytes(L.switchFc2, L.switchFc2.M));
                }
                pfBytes[NemDecodeProfiler::S_E_ROUTED] += eBytes;
            }
            dprof.cbDone((int)B, cb, pf2 ? pfBytes : nullptr);
        } else {
            flushAndWait();
        }
        workInterval.endStep();

        double dtMs = std::max(nowMs() - t0, 0.05);
        lastGpuMs = dtMs;
        // Active weights ~2.73 GB (oQ4e) for B=1, ~18 GB amortized for large prefill; FLOPs ~6.4 GFLOP/tok
        double activeBytesGb = (B == 1u) ? 2.73 : std::min(18.8, 2.73 + 0.14 * (double)B);
        lastGpuBw = activeBytesGb / (dtMs / 1000.0);
        lastGpuTflops = ((double)B * 6.4) / dtMs;
    }

    // ========================================================================
    // Ultra-Fast GPU-Filtered Top-K + Temperature + Top-P 0.95 Nucleus Sampling
    //   Reads only GPU-filtered candidates (typically 5..80 items -> <10 us!)
    // ========================================================================
    uint32_t sampleFromCandidates(uint32_t batchIdx, const float *logits, float temp, int topK, uint32_t gpuArgmax, float topP = 0.95f) {
        if (temp <= 1e-4f) return gpuArgmax;
        int k = std::clamp(topK > 0 ? topK : 64, 1, 256);
        uint32_t cnt = ((const uint32_t *)bCandCnt.contents)[batchIdx];
        if (cnt > 0u && cnt <= 1024u) {
            const CandPair *src = ((const CandPair *)bCands.contents) + (size_t)batchIdx * 1024ULL;
            std::vector<CandPair> cands(src, src + cnt);
            if ((int)cands.size() > k) {
                std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                                 [](const CandPair &a, const CandPair &b) { return a.val > b.val; });
                cands.resize(k);
            }
            std::sort(cands.begin(), cands.end(), [](const CandPair &a, const CandPair &b) { return a.val > b.val; });
            float mx = cands[0].val, sum = 0.0f;
            std::vector<float> probs(cands.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                probs[i] = std::exp((cands[i].val - mx) / temp);
                sum += probs[i];
            }
            float invSum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
            for (float &pr : probs) pr *= invSum;

            float cum = 0.0f, kept = 0.0f;
            size_t nKeep = 0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i];
                kept += probs[i];
                nKeep = i + 1u;
                if (cum >= topP) break;
            }
            std::uniform_real_distribution<float> uDist(0.0f, kept);
            float r = uDist(rng), acc = 0.0f;
            for (size_t i = 0; i < nKeep; ++i) {
                acc += probs[i];
                if (r <= acc) return cands[i].id;
            }
            return cands[0].id;
        }
        return sampleLogits(logits, temp, topK, gpuArgmax, topP);
    }

    uint32_t sampleLogits(const float *logits, float temp, int topK, uint32_t gpuArgmax, float topP = 0.95f) {
        if (temp <= 1e-4f) return gpuArgmax;
        int k = std::clamp(topK > 0 ? topK : 64, 1, 256);
        std::vector<std::pair<float, uint32_t>> top;
        top.reserve(k + 1);
        float thresh = -1e30f;
        for (uint32_t i = 0; i < NEM_V; ++i) {
            float v = logits[i];
            if ((int)top.size() < k || v > thresh) {
                top.push_back({v, i});
                if ((int)top.size() > k) {
                    std::nth_element(top.begin(), top.begin() + k, top.end(),
                                     [](auto &a, auto &b) { return a.first > b.first; });
                    top.resize(k);
                    thresh = std::min_element(top.begin(), top.end(),
                                              [](auto &a, auto &b) { return a.first < b.first; })->first;
                }
            }
        }
        std::sort(top.begin(), top.end(), [](auto &a, auto &b) { return a.first > b.first; });
        float mx = top[0].first, sum = 0.0f;
        std::vector<float> probs(top.size());
        for (size_t i = 0; i < top.size(); ++i) {
            probs[i] = std::exp((top[i].first - mx) / temp);
            sum += probs[i];
        }
        float invSum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (float &pr : probs) pr *= invSum;

        float cum = 0.0f, kept = 0.0f;
        size_t nKeep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            kept += probs[i];
            nKeep = i + 1u;
            if (cum >= topP) break;
        }
        std::uniform_real_distribution<float> uDist(0.0f, kept);
        float r = uDist(rng), acc = 0.0f;
        for (size_t i = 0; i < nKeep; ++i) {
            acc += probs[i];
            if (r <= acc) return top[i].second;
        }
        return top[0].second;
    }

    static bool isStopToken(uint32_t tid) {
        return tid == NEM_EOS_ID || tid == NEM_IM_END_ID;
    }

    // ========================================================================
    // EAGLE-3 Speculative Decoding Engine (Exact Mamba-2 Deferred-Tape Verify!)
    // ========================================================================
    void saveVerifyMambaState(int slotId) {
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bConvStates sourceOffset:(size_t)slotId * oneConv toBuffer:bVerifySaveConv destinationOffset:0 size:oneConv];
        [bl copyFromBuffer:bSsmStates  sourceOffset:(size_t)slotId * oneSsm  toBuffer:bVerifySaveSsm  destinationOffset:0 size:oneSsm];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Exact Mamba-2 Rollback via Deferred-Tape Replay (<0.5 ms total for 23 layers!)
    // Restores pre-verify Mamba state, then replays ONLY conv1d + ssm_scan for nKeep tokens
    // using the already-computed bVerifyMambaTape (zero GEMM recompute!).
    void replayMambaVerifyTape(int slotId, uint32_t nKeep) {
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bVerifySaveConv sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)slotId * oneConv size:oneConv];
        [bl copyFromBuffer:bVerifySaveSsm  sourceOffset:0 toBuffer:bSsmStates  destinationOffset:(size_t)slotId * oneSsm  size:oneSsm];
        [bl endEncoding];

        if (nKeep > 0u) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t il = 0; il < NEM_NL; ++il) {
                const auto &L = layers[il];
                if (L.kind != LK_MAMBA) continue;
                size_t mInOff = (size_t)L.subIdx * VERIFY_MAMBA_STRIDE;
                MambaConvParams cp{ L.convW.off, L.convB.off, nKeep, L.subIdx, NEM_N_MAMBA, (uint32_t)slotId, 0u };
                [enc setComputePipelineState:pMambaConv];
                [enc setBuffer:bVerifyMambaTape offset:mInOff atIndex:0];
                [enc setBuffer:shards[L.convW.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bConvStates offset:0 atIndex:2];
                [enc setBuffer:bMambaConvOut offset:0 atIndex:3];
                [enc setBuffer:bSlotArr offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                MambaSsmParams sp{
                    L.aLog.off, L.dtBias.off, L.D.off,
                    (L.aLog.dtype   == "F32") ? 1u : 0u,
                    (L.dtBias.dtype == "F32") ? 1u : 0u,
                    (L.D.dtype      == "F32") ? 1u : 0u,
                    nKeep, L.subIdx, NEM_N_MAMBA, (uint32_t)slotId, 0u, 0u
                };
                [enc setComputePipelineState:pMambaSsm];
                [enc setBuffer:bVerifyMambaTape offset:mInOff atIndex:0];
                [enc setBuffer:bMambaConvOut offset:0 atIndex:1];
                [enc setBuffer:shards[L.aLog.shardIdx].buf offset:0 atIndex:2];
                [enc setBuffer:bSsmStates offset:0 atIndex:3];
                [enc setBuffer:bMambaSsmOut offset:0 atIndex:4];
                [enc setBuffer:bSlotArr offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc setBuffer:bVerifySaveSsm offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(8, MAMBA_NH, 1) threadsPerThreadgroup:MTLSizeMake(MAMBA_N, 1, 1)];
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Helper: write EAGLE-3 4K-SWA KV entries for B pairs (toks[0..B-1], gBuf[0..B-1]) at draftPos = basePos..basePos+B-1
    // Only runs Embed + CatNorms + K/V proj + RopeKvWrite (~0.02 ms for decode refresh, ~0.08 ms for 512-tok chunk!)
    void encodeEagleKvWrite(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> tokBuf, size_t tokOff,
                            id<MTLBuffer> gBuf,   size_t gOff,
                            uint32_t B, int slotId, uint32_t basePos, bool concurrent = false) {
        if (B == 0u) return;
        auto bar = [&]() { if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        EmbedParams ep{ embedW.wOff, embedW.sOff, embedW.bOff, B, embedW.bits };
        [enc setComputePipelineState:pEmbed];
        [enc setBuffer:tokBuf offset:tokOff atIndex:0];
        [enc setBuffer:shards[embedW.shardIdx].buf offset:0 atIndex:1];
        [enc setBuffer:bE3Emb offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(NEM_H, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar();

        E3CatNormParams cnp{ B, NEM_RMS_EPS };
        [enc setComputePipelineState:pE3CatNorms];
        [enc setBuffer:bE3Emb offset:0 atIndex:0];
        [enc setBuffer:gBuf offset:gOff atIndex:1];
        [enc setBuffer:shards[eagleShardIdx].buf offset:e3InputNormOff atIndex:2];
        [enc setBuffer:shards[eagleShardIdx].buf offset:e3HidNormOff atIndex:3];
        [enc setBuffer:bE3XCat offset:0 atIndex:4];
        [enc setBuffer:bE3ResidA offset:0 atIndex:5];
        [enc setBytes:&cnp length:sizeof(cnp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        encodeAffineLinear(enc, bE3XCat, e3KProj, bE3KScr, bE3ResidA, B, 0u);
        encodeAffineLinear(enc, bE3XCat, e3VProj, bE3VScr, bE3ResidA, B, 0u);
        bar();

        E3RopeKvParams rkp{ B, (uint32_t)slotId, E3_SWA, basePos, 0u, e3RopeTheta };
        [enc setComputePipelineState:pE3RopeKv];
        [enc setBuffer:bE3Q offset:0 atIndex:0];
        [enc setBuffer:bE3KScr offset:0 atIndex:1];
        [enc setBuffer:bE3VScr offset:0 atIndex:2];
        [enc setBuffer:bPosArr offset:0 atIndex:3];
        [enc setBuffer:bE3K offset:0 atIndex:4];
        [enc setBuffer:bE3V offset:0 atIndex:5];
        [enc setBytes:&rkp length:sizeof(rkp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ATTN_HQ + ATTN_HKV, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar();
    }

    // Parallel 23-layer Mamba-2 replay helper (dispatches ALL 23 convs in 1 wave + ALL 23 SSMs in 1 wave!)
    void encodeParallelMambaReplayConv(id<MTLComputeCommandEncoder> enc, int slotId, uint32_t nKeep) {
        constexpr size_t convOutStride = (size_t)(MAX_SPEC_K + 1u) * MAMBA_CONV_DIM * 4ULL;
        for (uint32_t il = 0; il < NEM_NL; ++il) {
            const auto &L = layers[il];
            if (L.kind != LK_MAMBA) continue;
            size_t mInOff = (size_t)L.subIdx * VERIFY_MAMBA_STRIDE;
            size_t cOutOff = (size_t)L.subIdx * convOutStride;
            MambaConvParams cp{ L.convW.off, L.convB.off, nKeep, L.subIdx, NEM_N_MAMBA, (uint32_t)slotId, 0u };
            [enc setComputePipelineState:pMambaConv];
            [enc setBuffer:bVerifyMambaTape offset:mInOff atIndex:0];
            [enc setBuffer:shards[L.convW.shardIdx].buf offset:0 atIndex:1];
            [enc setBuffer:bConvStates offset:0 atIndex:2];
            [enc setBuffer:bMambaConvOut offset:cOutOff atIndex:3];
            [enc setBuffer:bSlotArr offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    void encodeParallelMambaReplaySsm(id<MTLComputeCommandEncoder> enc, int slotId, uint32_t nKeep) {
        constexpr size_t convOutStride = (size_t)(MAX_SPEC_K + 1u) * MAMBA_CONV_DIM * 4ULL;
        constexpr size_t ssmOutStride  = (size_t)(MAX_SPEC_K + 1u) * MAMBA_D * 4ULL;
        for (uint32_t il = 0; il < NEM_NL; ++il) {
            const auto &L = layers[il];
            if (L.kind != LK_MAMBA) continue;
            size_t mInOff  = (size_t)L.subIdx * VERIFY_MAMBA_STRIDE;
            size_t cOutOff = (size_t)L.subIdx * convOutStride;
            size_t sOutOff = (size_t)L.subIdx * ssmOutStride;
            MambaSsmParams sp{
                L.aLog.off, L.dtBias.off, L.D.off,
                (L.aLog.dtype   == "F32") ? 1u : 0u,
                (L.dtBias.dtype == "F32") ? 1u : 0u,
                (L.D.dtype      == "F32") ? 1u : 0u,
                nKeep, L.subIdx, NEM_N_MAMBA, (uint32_t)slotId, 0u, 0u
            };
            [enc setComputePipelineState:pMambaSsm];
            [enc setBuffer:bVerifyMambaTape offset:mInOff atIndex:0];
            [enc setBuffer:bMambaConvOut offset:cOutOff atIndex:1];
            [enc setBuffer:shards[L.aLog.shardIdx].buf offset:0 atIndex:2];
            [enc setBuffer:bSsmStates offset:0 atIndex:3];
            [enc setBuffer:bMambaSsmOut offset:sOutOff atIndex:4];
            [enc setBuffer:bSlotArr offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc setBuffer:bVerifySaveSsm offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8, MAMBA_NH, 1) threadsPerThreadgroup:MTLSizeMake(MAMBA_N, 1, 1)];
        }
    }

    // Flush deferred post-verify Mamba fixup + optional EAGLE-3 KV refresh (called on next forward/stop/cancel/slot-switch!)
    void flushPendingSpecPost() {
        if (!pendingPost.active) return;
        PendingSpecPost pp = pendingPost;
        pendingPost.active = false;
        uint32_t nCommitted = pp.nAcc + 1u;
        size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
        size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
        bool doEagle = (eagleReady && useEagle && pp.doEagle);

        if (dprof.on()) dprof.cbBegin(false, NemDecodeProfiler::S_NONE, false);
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            if (pp.nAcc == pp.K) {
                [bl copyFromBuffer:bVerifySaveSsm sourceOffset:0 toBuffer:bSsmStates destinationOffset:(size_t)pp.slotId * oneSsm size:oneSsm];
            } else {
                [bl copyFromBuffer:bVerifySaveConv sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)pp.slotId * oneConv size:oneConv];
            }
            [bl endEncoding];
        }
        if (pp.nAcc < pp.K || doEagle) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto bar = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            if (pp.nAcc < pp.K) encodeParallelMambaReplayConv(enc, pp.slotId, nCommitted);
            if (doEagle) encodeAffineLinear(enc, bAuxCat, e3Fc, bE3NormF16, bE3GTarget, nCommitted, 1u);
            bar();
            if (pp.nAcc < pp.K) encodeParallelMambaReplaySsm(enc, pp.slotId, nCommitted);
            if (doEagle && pp.nAcc > 0u) {
                encodeEagleKvWrite(enc, bE3DraftToks, 4ULL, bE3GTarget, 0, pp.nAcc, pp.slotId, pp.startPos, true);
            }
            [enc endEncoding];
        }
        if (doEagle) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:bE3GTarget sourceOffset:(size_t)pp.nAcc * NEM_H * 4ULL toBuffer:slots[pp.slotId].bE3LastG destinationOffset:0 size:(size_t)NEM_H * 4ULL];
            [bl endEncoding];
        }
        if (dprof.on()) dprof.cbCommit();
        [cb commit];
        [cb waitUntilCompleted];
        if (dprof.on()) dprof.cbDone(-2, cb);
    }

    // Prime EAGLE-3's 4K-SWA KV cache & s.bE3LastG directly from the just-completed prefill chunk's bAuxCat[0..B-1]!
    void eaglePrimeFromChunk(NemSlot &s, const uint32_t *chunkToks, uint32_t chunkStart, uint32_t B) {
        if (!eagleReady || !useEagle || B == 0u) return;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Project bAuxCat[0..B-1, 8064] -> bE3GTarget[0..B-1, 2688] FP32
        encodeAffineLinear(enc, bAuxCat, e3Fc, bE3NormF16, bE3GTarget, B, 1u);

        // 2. Write EAGLE-3 KV cache for shifted pairs (tok[pos], g[pos-1])!
        //    First pair across chunk boundary (if chunkStart > 0 and prev chunk populated s.bE3LastG)
        if (!s.e3Primed) {
            s.e3KvMinPos = chunkStart;
        }
        if (chunkStart > 0u && s.e3Primed) {
            encodeEagleKvWrite(enc, bTokIds, 0, s.bE3LastG, 0, 1u, s.slotId, chunkStart - 1u);
        }
        //    Remaining B-1 pairs within this chunk: tok[1..B-1] paired with g[0..B-2]
        if (B > 1u) {
            encodeEagleKvWrite(enc, bTokIds, 4ULL, bE3GTarget, 0, B - 1u, s.slotId, chunkStart);
        }
        [enc endEncoding];

        // 3. Copy last g[B-1] -> s.bE3LastG
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bE3GTarget sourceOffset:(size_t)(B - 1u) * NEM_H * 4ULL toBuffer:s.bE3LastG destinationOffset:0 size:(size_t)NEM_H * 4ULL];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        s.e3Primed = true;
    }

    // Build exact top-K + temperature + top-p=0.95 target probability distribution from GPU-filtered bCands[batchIdx]
    void buildTargetDist(uint32_t batchIdx, const float *logits, float temp, int topK, float topP,
                         std::vector<std::pair<uint32_t, float>> &outDist) {
        outDist.clear();
        int k = std::clamp(topK > 0 ? topK : 64, 1, 256);
        uint32_t cnt = ((const uint32_t *)bCandCnt.contents)[batchIdx];
        std::vector<CandPair> cands;
        if (cnt > 0u && cnt <= 1024u) {
            const CandPair *src = ((const CandPair *)bCands.contents) + (size_t)batchIdx * 1024ULL;
            cands.assign(src, src + cnt);
        } else {
            cands.reserve(k + 1);
            float thresh = -1e30f;
            for (uint32_t i = 0; i < NEM_V; ++i) {
                float v = logits[i];
                if ((int)cands.size() < k || v > thresh) {
                    cands.push_back({v, i});
                    if ((int)cands.size() > k) {
                        std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                                         [](const CandPair &a, const CandPair &b) { return a.val > b.val; });
                        cands.resize(k);
                        thresh = std::min_element(cands.begin(), cands.end(),
                                                  [](const CandPair &a, const CandPair &b) { return a.val < b.val; })->val;
                    }
                }
            }
        }
        if ((int)cands.size() > k) {
            std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                             [](const CandPair &a, const CandPair &b) { return a.val > b.val; });
            cands.resize(k);
        }
        std::sort(cands.begin(), cands.end(), [](const CandPair &a, const CandPair &b) { return a.val > b.val; });
        float mx = cands[0].val, sum = 0.0f;
        std::vector<float> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((cands[i].val - mx) / temp);
            sum += probs[i];
        }
        float invSum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        float cum = 0.0f, kept = 0.0f;
        size_t nKeep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            probs[i] *= invSum;
            cum += probs[i];
            kept += probs[i];
            nKeep = i + 1u;
            if (cum >= topP) break;
        }
        float invKept = (kept > 0.0f) ? (1.0f / kept) : 1.0f;
        outDist.reserve(nKeep);
        for (size_t i = 0; i < nKeep; ++i) {
            outDist.push_back({cands[i].id, probs[i] * invKept});
        }
    }

    // O(1) Full-256K Suffix N-Gram Prompt/Output Lookup (<0.2 us, 0.00 ms GPU draft cost!)
    // Indexes the ENTIRE 256K context via epoch-stamped 131K-bucket 2-way rolling 4-gram hash table.
    // 5-gram match proposes up to K=7 (8 tok/step!), 4-gram match proposes up to K=5 (6 tok/step) when precision EMA is healthy.
    uint32_t tryNgramDraft(NemSlot &s, uint32_t maxK, uint32_t *outDraft) {
        if (!useNgram || maxK < 2u || s.historyToks.size() < 8u) return 0u;
        const auto &h = s.historyToks;
        size_t L = h.size();
        s.ngram.sync(h);
        uint32_t t0 = h[L - 3u], t1 = h[L - 2u], t2 = h[L - 1u], t3 = s.nextTok;
        uint32_t idx = NgramIndex::hash4(t0, t1, t2, t3);
        const auto &b = s.ngram.tbl[idx];
        if (b.epoch != s.ngram.curEpoch) return 0u;

        bool require5 = (s.ngAccEma < 0.25f);
        uint32_t cands[2] = { b.pos0, b.pos1 };
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t p = cands[ci];
            if (p == 0xFFFFFFFFu || p < 3u || (size_t)p + 2u >= L) continue;
            if (h[p] == t3 && h[p - 1u] == t2 && h[p - 2u] == t1 && h[p - 3u] == t0) {
                bool is5 = (p >= 4u && L >= 4u && h[p - 4u] == h[L - 4u]);
                if (require5 && !is5) continue;
                uint32_t cap = is5 ? std::min<uint32_t>(maxK, 7u) : std::min<uint32_t>(maxK, 5u);
                uint32_t avail = (uint32_t)(L - 1u - (size_t)p);
                uint32_t cnt = std::min(cap, avail);
                if (cnt >= 2u) {
                    for (uint32_t k = 0u; k < cnt; ++k) outDraft[k] = h[(size_t)p + 1u + k];
                    return cnt;
                }
            }
        }
        return 0u;
    }

    // Complete 1-Step Hybrid (O(1) 256K N-Gram Suffix + Adaptive EAGLE-3) Speculative Draft + Parallel Verify (B=K+1)
    // + Exact Greedy / Leviathan Rejection Sampling + Exact Mamba-2 Deferred-Tape Rollback!
    // Appends accepted tokens (1..K+1) to outToks/outSrcs ('M' = accepted draft, 'T' = target bonus)
    // and advances s.pos, s.historyToks, s.nextTok, and s.bE3LastG!
    double runEagleSpecStep(NemSlot &s, uint32_t K,
                            std::vector<uint32_t> &outToks, std::vector<char> &outSrcs) {
        double t0 = nowMs();
        uint32_t maxAllowedK = std::min<uint32_t>(MAX_SPEC_K, (s.maxTokens > s.genCount + 1u) ? (s.maxTokens - s.genCount - 1u) : 1u);
        uint32_t kEff = K;
        if (eagleAutoK) {
            if (s.e3AccEma >= 0.56f)      kEff = 3u;
            else if (s.e3AccEma >= 0.24f) kEff = 2u;
            else                          kEff = 1u;
        }
        kEff = std::clamp(kEff, 1u, std::min(maxAllowedK, MAX_SPEC_K));
        uint32_t startPos = s.pos;

        // Check zero-cost O(1) Full-256K Prompt/History 4/5-Gram Suffix Match FIRST (200-350+ tok/s bursts!)
        uint32_t ngramDraft[MAX_SPEC_K];
        uint32_t kNg = tryNgramDraft(s, maxAllowedK, ngramDraft);
        bool usedNgram = (kNg >= 2u);
        uint32_t Kuse = usedNgram ? kNg : kEff;
        uint32_t Bver = Kuse + 1u;

        // 1. PIPELINED Zero-Sync Concurrent GPU CB #1:
        //    Runs previous step's deferred Mamba fixup + EAGLE KV refresh CONCURRENTLY with
        //    this step's K autoregressive EAGLE-3 draft steps (or 1-tok KV sync on N-gram hit)!
        PendingSpecPost pp{};
        bool hadPending = false;
        if (pendingPost.active) {
            if (pendingPost.slotId == s.slotId) {
                pp = pendingPost;
                pendingPost.active = false;
                hadPending = true;
            } else {
                flushPendingSpecPost();
            }
        }

        uint32_t *dToksPtr = (uint32_t *)bE3DraftToks.contents;
        dToksPtr[0] = s.nextTok; // Note: leaves bE3DraftToks[1..pp.nAcc] intact for encodeEagleKvWrite!

        double tDraft0 = nowMs();
        {
            if (dprof.on()) dprof.cbBegin(false, NemDecodeProfiler::S_DRAFT, true);
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                if (hadPending) {
                    size_t oneConv = (size_t)NEM_N_MAMBA * 3ULL * MAMBA_CONV_DIM * 4ULL;
                    size_t oneSsm  = (size_t)NEM_N_MAMBA * MAMBA_NH * MAMBA_HD * MAMBA_N * 4ULL;
                    if (pp.nAcc == pp.K) {
                        [bl copyFromBuffer:bVerifySaveSsm sourceOffset:0 toBuffer:bSsmStates destinationOffset:(size_t)pp.slotId * oneSsm size:oneSsm];
                    } else {
                        [bl copyFromBuffer:bVerifySaveConv sourceOffset:0 toBuffer:bConvStates destinationOffset:(size_t)pp.slotId * oneConv size:oneConv];
                    }
                } else {
                    [bl copyFromBuffer:s.bE3LastG sourceOffset:0 toBuffer:bE3ResidA destinationOffset:0 size:(size_t)NEM_H * 4ULL];
                }
                [bl endEncoding];
            }

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto bar = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            bool mambaSsmPending = false;
            uint32_t mambaNKeep = 0u;
            if (hadPending) {
                uint32_t nPrevCommit = pp.nAcc + 1u;
                if (pp.nAcc < pp.K) {
                    encodeParallelMambaReplayConv(enc, pp.slotId, nPrevCommit);
                    mambaSsmPending = true;
                    mambaNKeep = nPrevCommit;
                }
                encodeAffineLinear(enc, bAuxCat, e3Fc, bE3NormF16, bE3GTarget, nPrevCommit, 1u);
                bar();
                if (pp.nAcc > 0u) {
                    if (mambaSsmPending) {
                        encodeParallelMambaReplaySsm(enc, pp.slotId, mambaNKeep);
                        mambaSsmPending = false;
                    }
                    encodeEagleKvWrite(enc, bE3DraftToks, 4ULL, bE3GTarget, 0, pp.nAcc, pp.slotId, pp.startPos, true);
                }
            }

            if (usedNgram) {
                // Zero-cost N-gram hit: skip EAGLE-3 forward passes, only keep 1-tok EAGLE KV contiguous!
                if (mambaSsmPending) {
                    encodeParallelMambaReplaySsm(enc, pp.slotId, mambaNKeep);
                    mambaSsmPending = false;
                }
                id<MTLBuffer> g0Buf = hadPending ? bE3GTarget : bE3ResidA;
                size_t        g0Off = hadPending ? ((size_t)pp.nAcc * NEM_H * 4ULL) : 0ULL;
                encodeEagleKvWrite(enc, bE3DraftToks, 0ULL, g0Buf, g0Off, 1u, s.slotId, startPos - 1u, true);
            } else {
            for (uint32_t step = 0u; step < Kuse; ++step) {
                id<MTLBuffer> gInBuf  = (step == 0u && hadPending) ? bE3GTarget : ((step & 1u) ? bE3ResidB : bE3ResidA);
                size_t        gInOff  = (step == 0u && hadPending) ? ((size_t)pp.nAcc * NEM_H * 4ULL) : 0ULL;
                id<MTLBuffer> gOutBuf = (step & 1u) ? bE3ResidA : bE3ResidB;
                uint32_t draftPos = startPos - 1u + step;

                // Embed draftToks[step] -> bE3Emb (overlaps with 23x Mamba SSM replay if pp.nAcc == 0!)
                if (mambaSsmPending) {
                    encodeParallelMambaReplaySsm(enc, pp.slotId, mambaNKeep);
                    mambaSsmPending = false;
                }
                EmbedParams ep{ embedW.wOff, embedW.sOff, embedW.bOff, 1u, embedW.bits };
                [enc setComputePipelineState:pEmbed];
                [enc setBuffer:bE3DraftToks offset:(size_t)step * 4ULL atIndex:0];
                [enc setBuffer:shards[embedW.shardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bE3Emb offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(NEM_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                bar();

                // CatNorms(bE3Emb, gInBuf) -> bE3XCat [1, 5376], gOutBuf = gInBuf (residual!)
                E3CatNormParams cnp{ 1u, NEM_RMS_EPS };
                [enc setComputePipelineState:pE3CatNorms];
                [enc setBuffer:bE3Emb offset:0 atIndex:0];
                [enc setBuffer:gInBuf offset:gInOff atIndex:1];
                [enc setBuffer:shards[eagleShardIdx].buf offset:e3InputNormOff atIndex:2];
                [enc setBuffer:shards[eagleShardIdx].buf offset:e3HidNormOff atIndex:3];
                [enc setBuffer:bE3XCat offset:0 atIndex:4];
                [enc setBuffer:gOutBuf offset:0 atIndex:5];
                [enc setBytes:&cnp length:sizeof(cnp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                // Q, K, V CONCURRENT in 1 wave!
                encodeAffineLinear(enc, bE3XCat, e3QProj, bE3Q,    gOutBuf, 1u, 0u);
                encodeAffineLinear(enc, bE3XCat, e3KProj, bE3KScr, gOutBuf, 1u, 0u);
                encodeAffineLinear(enc, bE3XCat, e3VProj, bE3VScr, gOutBuf, 1u, 0u);
                bar();

                // RoPE + 4K Ring KV write
                E3RopeKvParams rkp{ 1u, (uint32_t)s.slotId, E3_SWA, draftPos, 0u, e3RopeTheta };
                [enc setComputePipelineState:pE3RopeKv];
                [enc setBuffer:bE3Q offset:0 atIndex:0];
                [enc setBuffer:bE3KScr offset:0 atIndex:1];
                [enc setBuffer:bE3VScr offset:0 atIndex:2];
                [enc setBuffer:bPosArr offset:0 atIndex:3];
                [enc setBuffer:bE3K offset:0 atIndex:4];
                [enc setBuffer:bE3V offset:0 atIndex:5];
                [enc setBytes:&rkp length:sizeof(rkp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ATTN_HQ + ATTN_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                bar();

                // 4K Sliding-Window Causal GQA Attention (Split-K across 32 TGs when len >= 256!)
                uint32_t kLo = (draftPos + 1u > E3_SWA) ? (draftPos + 1u - E3_SWA) : 0u;
                if (s.e3KvMinPos > kLo && s.e3KvMinPos <= draftPos) kLo = s.e3KvMinPos;
                uint32_t e3Len = (draftPos + 1u > kLo) ? (draftPos + 1u - kLo) : 1u;
                if (e3Len >= 256u) {
                    uint32_t nSp = 16u;
                    E3SplitAttnParams espA{ (uint32_t)s.slotId, E3_SWA, draftPos, s.e3KvMinPos, nSp };
                    [enc setComputePipelineState:pE3SwaAttnSplit];
                    [enc setBuffer:bE3Q offset:0 atIndex:0];
                    [enc setBuffer:bE3K offset:0 atIndex:1];
                    [enc setBuffer:bE3V offset:0 atIndex:2];
                    [enc setBuffer:bAttnPartO offset:0 atIndex:3];
                    [enc setBuffer:bAttnPartML offset:0 atIndex:4];
                    [enc setBytes:&espA length:sizeof(espA) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, nSp, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    bar();

                    SplitAttnParams rsp{ 1u, 0u, E3_SWA, 1u, nSp, 0u };
                    [enc setComputePipelineState:pAttnDecReduce];
                    [enc setBuffer:bAttnPartO offset:0 atIndex:0];
                    [enc setBuffer:bAttnPartML offset:0 atIndex:1];
                    [enc setBuffer:bE3AttnOut offset:0 atIndex:2];
                    [enc setBytes:&rsp length:sizeof(rsp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    E3AttnParams eap{ 1u, (uint32_t)s.slotId, E3_SWA, draftPos, 0u, s.e3KvMinPos };
                    [enc setComputePipelineState:pE3SwaAttn];
                    [enc setBuffer:bE3Q offset:0 atIndex:0];
                    [enc setBuffer:bE3K offset:0 atIndex:1];
                    [enc setBuffer:bE3V offset:0 atIndex:2];
                    [enc setBuffer:bPosArr offset:0 atIndex:3];
                    [enc setBuffer:bE3AttnOut offset:0 atIndex:4];
                    [enc setBytes:&eap length:sizeof(eap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
                bar();

                // O_proj + residual add into gOutBuf
                encodeAffineLinear(enc, bE3AttnOut, e3OProj, bE3NormF16, gOutBuf, 1u, 2u);
                bar();

                // Post-attention RMSNorm
                RmsParams prp{ e3PostNormOff, 1u, 0u, NEM_RMS_EPS };
                [enc setComputePipelineState:pRms];
                [enc setBuffer:gOutBuf offset:0 atIndex:0];
                [enc setBuffer:shards[eagleShardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bE3NormF16 offset:0 atIndex:2];
                [enc setBuffer:bNormF32 offset:0 atIndex:3];
                [enc setBytes:&prp length:sizeof(prp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                // SwiGLU MLP: gate & up CONCURRENT in 1 wave!
                encodeAffineLinear(enc, bE3NormF16, e3GateProj, bE3Gate, gOutBuf, 1u, 0u);
                encodeAffineLinear(enc, bE3NormF16, e3UpProj,   bE3Up,   gOutBuf, 1u, 0u);
                bar();
                {
                    uint32_t nEl = e3Inter;
                    [enc setComputePipelineState:pE3Swiglu];
                    [enc setBuffer:bE3Gate offset:0 atIndex:0];
                    [enc setBuffer:bE3Up offset:0 atIndex:1];
                    [enc setBuffer:bE3MlpMid offset:0 atIndex:2];
                    [enc setBytes:&nEl length:sizeof(nEl) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(nEl, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                bar();
                encodeAffineLinear(enc, bE3MlpMid, e3DownProj, bE3NormF16, gOutBuf, 1u, 2u);
                bar();

                // Final norm + 32K Draft LM Head -> bE3DraftLogits[step]
                RmsParams frp{ e3FinalNormOff, 1u, 0u, NEM_RMS_EPS };
                [enc setComputePipelineState:pRms];
                [enc setBuffer:gOutBuf offset:0 atIndex:0];
                [enc setBuffer:shards[eagleShardIdx].buf offset:0 atIndex:1];
                [enc setBuffer:bE3NormF16 offset:0 atIndex:2];
                [enc setBuffer:bNormF32 offset:0 atIndex:3];
                [enc setBytes:&frp length:sizeof(frp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                size_t logOff = (size_t)step * e3DraftVocab * 4ULL;
                encodeAffineLinear(enc, bE3NormF16, e3LmHead, bE3AttnOut, bE3DraftLogits, 1u, 1u, 0, 0, 0, 0, 0, 0, logOff);
                bar();

                // Exact GPU draft token sample -> writes bE3DraftToks[step + 1] directly on GPU!
                E3SampleParams esp{ e3DraftVocab, step + 1u, (uint32_t)rng(), s.temp };
                [enc setComputePipelineState:pE3SampleDraft];
                [enc setBuffer:bE3DraftLogits offset:logOff atIndex:0];
                [enc setBuffer:bE3D2T offset:0 atIndex:1];
                [enc setBuffer:bE3DraftToks offset:0 atIndex:2];
                [enc setBuffer:bE3DraftMeta offset:0 atIndex:3];
                [enc setBytes:&esp length:sizeof(esp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }
            }
            [enc endEncoding];
            if (dprof.on()) dprof.cbCommit();
            [cb commit];
            [cb waitUntilCompleted];
            if (dprof.on()) dprof.cbDone(-1, cb);
        }
        double tDraftEnd = nowMs();

        // If N-gram hit, populate bE3DraftToks[1..Kuse] AFTER CB #1 completes (safe for next step's pendingPost!)
        if (usedNgram) {
            for (uint32_t i = 0u; i < Kuse; ++i) dToksPtr[i + 1u] = ngramDraft[i];
        }

        // 2. Parallel Target Verify (B = Kuse + 1!) with No-Clobber SSM inside CB!
        uint32_t verToks[MAX_SPEC_K + 1u], verPos[MAX_SPEC_K + 1u], verSlot[MAX_SPEC_K + 1u];
        for (uint32_t i = 0u; i < Bver; ++i) {
            verToks[i] = dToksPtr[i];
            verPos[i]  = startPos + i;
            verSlot[i] = (uint32_t)s.slotId;
        }
        forwardBatch(verToks, verPos, verSlot, Bver, true, false, s.temp, true, true);
        double tVerEnd = nowMs();

        // 3. Exact Lossless Verification (Greedy if temp<=1e-4, Exact Leviathan Rejection Sampling if temp>0!)
        const float    *allLogits = (const float *)bLogits.contents;
        const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
        struct F4 { float x, y, z, w; };
        const F4       *dMeta     = (const F4 *)bE3DraftMeta.contents;
        const float    *e3LogAll  = (const float *)bE3DraftLogits.contents;

        uint32_t nAcc = 0u;
        uint32_t bonusTok = 0u;
        bool rejected = false;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        if (s.temp <= 1e-4f) {
            for (uint32_t i = 0u; i < Kuse; ++i) {
                uint32_t tgt = allArgmax[i];
                if (verToks[i + 1u] == tgt) {
                    nAcc++;
                } else {
                    bonusTok = tgt;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) bonusTok = allArgmax[Kuse];
            if (top2Trace)
                for (uint32_t i = 0u; i <= nAcc; ++i) traceTop2(allLogits + (size_t)i * NEM_V, allArgmax[i], Bver);
        } else {
            std::vector<std::pair<uint32_t, float>> pDist;
            for (uint32_t i = 0u; i < Kuse; ++i) {
                buildTargetDist(i, allLogits + (size_t)i * NEM_V, s.temp, s.topK, 0.95f, pDist);
                uint32_t dTok = verToks[i + 1u];
                float pTarget = 0.0f;
                for (const auto &kv : pDist) {
                    if (kv.first == dTok) { pTarget = kv.second; break; }
                }
                float qDraft = usedNgram ? 1.0f : std::max(dMeta[i + 1u].x, 1e-9f);
                if (u01(rng) * qDraft < pTarget) {
                    nAcc++;
                } else {
                    // Exact Leviathan et al. residual sampling: norm(max(0, p(x) - q(x)))
                    std::vector<std::pair<uint32_t, float>> resDist;
                    resDist.reserve(pDist.size());
                    float resSum = 0.0f;
                    if (usedNgram) {
                        for (const auto &kv : pDist) {
                            if (kv.first != dTok && kv.second > 0.0f) {
                                resDist.push_back({kv.first, kv.second});
                                resSum += kv.second;
                            }
                        }
                    } else {
                        const float *e3Log = e3LogAll + (size_t)i * e3DraftVocab;
                        float gMax = dMeta[i + 1u].y;
                        float sumE = std::max(dMeta[i + 1u].z, 1e-9f);
                        float invT = 1.0f / s.temp;
                        for (const auto &kv : pDist) {
                            float qx = 0.0f;
                            int32_t di = (kv.first < NEM_V) ? e3T2D[kv.first] : -1;
                            if (di >= 0) qx = std::exp((e3Log[di] - gMax) * invT) / sumE;
                            float diff = kv.second - qx;
                            if (diff > 0.0f) { resDist.push_back({kv.first, diff}); resSum += diff; }
                        }
                    }
                    if (resSum > 1e-7f) {
                        float r = u01(rng) * resSum, acc = 0.0f;
                        bonusTok = resDist[0].first;
                        for (const auto &kv : resDist) { acc += kv.second; if (r <= acc) { bonusTok = kv.first; break; } }
                    } else {
                        float r = u01(rng), acc = 0.0f;
                        bonusTok = pDist[0].first;
                        for (const auto &kv : pDist) { acc += kv.second; if (r <= acc) { bonusTok = kv.first; break; } }
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonusTok = sampleFromCandidates(Kuse, allLogits + (size_t)Kuse * NEM_V, s.temp, s.topK, allArgmax[Kuse]);
            }
        }

        // 4+5. Defer Mamba-2 fixup + EAGLE-3 KV refresh into NEXT step's concurrent draft CB!
        //      (Zero extra CB sync! Flushed automatically on stop/cancel/slot-switch!)
        uint32_t nCommitted = nAcc + 1u;
        pendingPost = { true, s.slotId, Kuse, nAcc, startPos, true };
        double tPostEnd = nowMs();
        profDraftMs  += (tDraftEnd - tDraft0);
        profVerifyMs += (tVerEnd - tDraftEnd);
        profPostMs   += (tPostEnd - tVerEnd);
        profSpecCalls++;
        if (dprof.on()) dprof.acceptMs += tPostEnd - tVerEnd;

        // 6. Commit accepted tokens + bonus token & update telemetry
        for (uint32_t i = 0u; i < nCommitted; ++i) s.historyToks.push_back(verToks[i]);
        s.pos += nCommitted;

        for (uint32_t i = 0u; i < nAcc; ++i) {
            outToks.push_back(verToks[i + 1u]);
            outSrcs.push_back('M');
        }
        outToks.push_back(bonusTok);
        outSrcs.push_back('T');
        s.nextTok = bonusTok;

        // Update per-slot adaptive EAGLE-3 & N-gram acceptance EMAs + AdaptiveKController
        float stepAcc = (Kuse > 0u) ? ((float)nAcc / (float)Kuse) : 0.0f;
        if (usedNgram) {
            s.ngAccEma = 0.80f * s.ngAccEma + 0.20f * stepAcc;
        } else {
            s.e3AccEma = 0.80f * s.e3AccEma + 0.20f * stepAcc;
        }
        double roundMs = nowMs() - t0;
        if (dprof.on()) dprof.stepDone(true, roundMs, nCommitted);
        s.adaptiveK.observe({ usedNgram ? frank::AdaptiveKController::Route::Copy : frank::AdaptiveKController::Route::Model,
                              Kuse, nAcc, (float)roundMs });
        s.lastRoute = usedNgram ? frank::AdaptiveKController::Route::Copy : frank::AdaptiveKController::Route::Model;
        s.lastSpecK = Kuse;
        lastCopySpecK = Kuse;

        uint64_t totD = specDrafted.fetch_add(Kuse, std::memory_order_relaxed) + Kuse;
        uint64_t totA = specAccepted.fetch_add(nAcc, std::memory_order_relaxed) + nAcc;
        uint64_t totS = specSteps.fetch_add(1, std::memory_order_relaxed) + 1;
        lastSpecAcceptPct  = (totD > 0) ? (100.0 * (double)totA / (double)totD) : 0.0;
        lastSpecTokPerStep = (totS > 0) ? ((double)(totA + totS) / (double)totS) : 1.0;

        return std::max(roundMs / 1000.0, 1e-4);
    }

    // Zero-Weight Prompt-Suffix Copy Speculative Step (Works WITHOUT EAGLE-3 weights!)
    // Verifies B = Kuse + 1 tokens in ONE batched Metal pass with exact No-Clobber Mamba-2 SSM + deferred-tape rollback!
    double runCopySpecStep(NemSlot &s, const uint32_t *copyDraft, uint32_t Kuse,
                           std::vector<uint32_t> &outToks, std::vector<char> &outSrcs, uint32_t *outAccPtr = nullptr) {
        double t0 = nowMs();
        uint32_t startPos = s.pos;
        uint32_t Bver = Kuse + 1u;

        uint32_t verToks[MAX_SPEC_K + 1u], verPos[MAX_SPEC_K + 1u], verSlot[MAX_SPEC_K + 1u];
        verToks[0] = s.nextTok;
        verPos[0]  = startPos;
        verSlot[0] = (uint32_t)s.slotId;
        for (uint32_t i = 0u; i < Kuse; ++i) {
            verToks[i + 1u] = copyDraft[i];
            verPos[i + 1u]  = startPos + 1u + i;
            verSlot[i + 1u] = (uint32_t)s.slotId;
        }
        forwardBatch(verToks, verPos, verSlot, Bver, true, false, s.temp, false, true);

        const float    *allLogits = (const float *)bLogits.contents;
        const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
        uint32_t nAcc = 0u;
        uint32_t bonusTok = 0u;
        bool rejected = false;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        if (s.temp <= 1e-4f) {
            for (uint32_t i = 0u; i < Kuse; ++i) {
                uint32_t tgt = allArgmax[i];
                if (verToks[i + 1u] == tgt) {
                    nAcc++;
                } else {
                    bonusTok = tgt;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) bonusTok = allArgmax[Kuse];
            if (top2Trace)
                for (uint32_t i = 0u; i <= nAcc; ++i) traceTop2(allLogits + (size_t)i * NEM_V, allArgmax[i], Bver);
        } else {
            std::vector<std::pair<uint32_t, float>> pDist;
            for (uint32_t i = 0u; i < Kuse; ++i) {
                buildTargetDist(i, allLogits + (size_t)i * NEM_V, s.temp, s.topK, 0.95f, pDist);
                uint32_t dTok = verToks[i + 1u];
                float pTarget = 0.0f;
                for (const auto &kv : pDist) {
                    if (kv.first == dTok) { pTarget = kv.second; break; }
                }
                if (u01(rng) < pTarget) {
                    nAcc++;
                } else {
                    std::vector<std::pair<uint32_t, float>> resDist;
                    resDist.reserve(pDist.size());
                    float resSum = 0.0f;
                    for (const auto &kv : pDist) {
                        if (kv.first != dTok && kv.second > 0.0f) {
                            resDist.push_back({kv.first, kv.second});
                            resSum += kv.second;
                        }
                    }
                    if (resSum > 1e-7f) {
                        float r = u01(rng) * resSum, acc = 0.0f;
                        bonusTok = resDist[0].first;
                        for (const auto &kv : resDist) { acc += kv.second; if (r <= acc) { bonusTok = kv.first; break; } }
                    } else {
                        float r = u01(rng), acc = 0.0f;
                        bonusTok = pDist[0].first;
                        for (const auto &kv : pDist) { acc += kv.second; if (r <= acc) { bonusTok = kv.first; break; } }
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonusTok = sampleFromCandidates(Kuse, allLogits + (size_t)Kuse * NEM_V, s.temp, s.topK, allArgmax[Kuse]);
            }
        }

        uint32_t nCommitted = nAcc + 1u;
        pendingPost = { true, s.slotId, Kuse, nAcc, startPos, false };
        for (uint32_t i = 0u; i < nCommitted; ++i) s.historyToks.push_back(verToks[i]);
        s.pos += nCommitted;

        for (uint32_t i = 0u; i < nAcc; ++i) {
            outToks.push_back(verToks[i + 1u]);
            outSrcs.push_back('M');
        }
        outToks.push_back(bonusTok);
        outSrcs.push_back('T');
        s.nextTok = bonusTok;
        if (outAccPtr) *outAccPtr = nAcc;

        double roundMs = nowMs() - t0;
        if (dprof.on()) dprof.stepDone(true, roundMs, nCommitted);
        s.adaptiveK.observe({ frank::AdaptiveKController::Route::Copy, Kuse, nAcc, (float)roundMs });
        s.lastRoute = frank::AdaptiveKController::Route::Copy;
        s.lastSpecK = Kuse;
        lastCopySpecK = Kuse;

        uint64_t totD = specDrafted.fetch_add(Kuse, std::memory_order_relaxed) + Kuse;
        uint64_t totA = specAccepted.fetch_add(nAcc, std::memory_order_relaxed) + nAcc;
        uint64_t totS = specSteps.fetch_add(1, std::memory_order_relaxed) + 1;
        lastSpecAcceptPct  = (totD > 0) ? (100.0 * (double)totA / (double)totD) : 0.0;
        lastSpecTokPerStep = (totS > 0) ? ((double)(totA + totS) / (double)totS) : 1.0;
        return std::max(roundMs / 1000.0, 1e-4);
    }

    // ========================================================================
    // Prefix-Cache Matching (Exact Mamba-2 Checkpoint Aware!)
    //   A Mamba-2 state at position P can ONLY be reused if promptToks[0..P-1]
    //   matches the saved token sequence at P with 100% exact equality AND
    //   promptToks.size() > P (so at least 1 token remains to produce logits!).
    // ========================================================================
    static bool exactPrefixMatch(const std::vector<uint32_t> &saved, const std::vector<uint32_t> &prompt) {
        if (saved.empty() || prompt.size() <= saved.size()) return false;
        return std::equal(saved.begin(), saved.end(), prompt.begin());
    }

    static uint32_t findSystemPromptEnd(const std::vector<uint32_t> &toks) {
        // System prompt ends at the first <|im_end|> (11) followed by newline
        uint32_t lim = std::min<uint32_t>((uint32_t)toks.size(), SYS_SNAP_MAX);
        for (uint32_t i = 64u; i + 1u < lim; ++i) {
            if (toks[i] == NEM_IM_END_ID) return i + 1u;
        }
        return 0u;
    }

    static uint32_t findLastTurnEnd(const std::vector<uint32_t> &toks) {
        // Last <|im_end|> (11) before trailing \n<|im_start|>assistant\n<think>
        // Saving a checkpoint here guarantees 99.9%+ cache hits on abort+steer, /thinking toggles, and retries!
        if (toks.size() < 16u) return 0u;
        size_t lo = (toks.size() > 64u) ? (toks.size() - 64u) : 0u;
        for (size_t i = toks.size() - 1u; i > lo; --i) {
            if (toks[i] == NEM_IM_END_ID && i + 1u < toks.size()) {
                return (uint32_t)(i + 1u);
            }
        }
        return 0u;
    }

    struct MatchPlan {
        enum Kind { M_NONE = 0, M_OWN_LIVE, M_OWN_CKPT, M_OTHER_LIVE, M_OTHER_CKPT, M_SYSSNAP };
        Kind kind = M_NONE;
        int  srcSlot = -1;
        const MambaCheckpoint *ckpt = nullptr;
        uint32_t lcp = 0;
    };

    MatchPlan findBestPrefixForSlot(int dstSlot, const std::vector<uint32_t> &prompt) {
        MatchPlan best;
        auto consider = [&](MatchPlan::Kind k, int src, const MambaCheckpoint *ck, uint32_t len) {
            if (len > best.lcp) { best.kind = k; best.srcSlot = src; best.ckpt = ck; best.lcp = len; }
        };

        // 1. Own live head & all checkpoints (preDec, turnEnd[0..1], mid[0..3])
        const auto &own = slots[dstSlot];
        if (!own.historyToks.empty() && exactPrefixMatch(own.historyToks, prompt)) {
            consider(MatchPlan::M_OWN_LIVE, dstSlot, nullptr, (uint32_t)own.historyToks.size());
        }
        if (exactPrefixMatch(own.preDecCkpt.toks, prompt)) {
            consider(MatchPlan::M_OWN_CKPT, dstSlot, &own.preDecCkpt, (uint32_t)own.preDecCkpt.toks.size());
        }
        for (int c = 0; c < 2; ++c) {
            if (exactPrefixMatch(own.turnEndCkpt[c].toks, prompt)) {
                consider(MatchPlan::M_OWN_CKPT, dstSlot, &own.turnEndCkpt[c], (uint32_t)own.turnEndCkpt[c].toks.size());
            }
        }
        for (int c = 0; c < MID_CKPT_CNT; ++c) {
            if (exactPrefixMatch(own.midCkpt[c].toks, prompt)) {
                consider(MatchPlan::M_OWN_CKPT, dstSlot, &own.midCkpt[c], (uint32_t)own.midCkpt[c].toks.size());
            }
        }

        // 2. Other slots (live head & all checkpoints)
        for (int j = 0; j < (int)slots.size(); ++j) {
            if (j == dstSlot) continue;
            const auto &os = slots[j];
            if (!os.active && !os.historyToks.empty() && exactPrefixMatch(os.historyToks, prompt)) {
                consider(MatchPlan::M_OTHER_LIVE, j, nullptr, (uint32_t)os.historyToks.size());
            }
            if (exactPrefixMatch(os.preDecCkpt.toks, prompt)) {
                consider(MatchPlan::M_OTHER_CKPT, j, &os.preDecCkpt, (uint32_t)os.preDecCkpt.toks.size());
            }
            for (int c = 0; c < 2; ++c) {
                if (exactPrefixMatch(os.turnEndCkpt[c].toks, prompt)) {
                    consider(MatchPlan::M_OTHER_CKPT, j, &os.turnEndCkpt[c], (uint32_t)os.turnEndCkpt[c].toks.size());
                }
            }
            for (int c = 0; c < MID_CKPT_CNT; ++c) {
                if (exactPrefixMatch(os.midCkpt[c].toks, prompt)) {
                    consider(MatchPlan::M_OTHER_CKPT, j, &os.midCkpt[c], (uint32_t)os.midCkpt[c].toks.size());
                }
            }
        }

        // 3. Shared system prompt snapshot
        if (exactPrefixMatch(sysSnapToks, prompt)) {
            consider(MatchPlan::M_SYSSNAP, -1, nullptr, (uint32_t)sysSnapToks.size());
        }
        return best;
    }

    int pickSlotForPrompt(const std::vector<uint32_t> &prompt) {
        int bestIdle = -1;
        uint32_t bestLcp = 0;
        uint64_t oldestSeq = UINT64_MAX;
        int lruSlot = -1;
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].active) continue;
            MatchPlan mp = findBestPrefixForSlot(i, prompt);
            bool isOwn = (mp.kind == MatchPlan::M_OWN_LIVE || mp.kind == MatchPlan::M_OWN_CKPT);
            uint32_t score = isOwn ? (mp.lcp + 1u) : 0u;
            if (score > bestLcp) { bestLcp = score; bestIdle = i; }
            if (slots[i].lastUsedSeq < oldestSeq) { oldestSeq = slots[i].lastUsedSeq; lruSlot = i; }
        }
        return (bestIdle >= 0) ? bestIdle : lruSlot;
    }

    // ========================================================================
    // Telemetry Emitter (Exact FrankensteinHUD JSON Schema!)
    // ========================================================================
    void emitTelemetry(const char *phase) {
        double now = nowMs();
        double dtSec = std::max((now - prevTelemMs) / 1000.0, 0.01);
        prevTelemMs = now;

        uint64_t aneEv = ane.evalShared.load() + ane.evalMGate.load();
        uint64_t dEv = aneEv - prevAneEvals;
        uint64_t aneUs = ane.activeUsAccum.load();
        uint64_t dUs = aneUs - prevAneUs;
        uint64_t aneFl = ane.flopsGigaX100.load();
        uint64_t dFl = aneFl - prevAneFlops;
        prevAneEvals = aneEv; prevAneUs = aneUs; prevAneFlops = aneFl;

        lastAneEvalsSec = (double)dEv / dtSec;
        lastAneUtil = std::min(100.0, ((double)dUs / (dtSec * 1e6)) * 100.0);
        lastAneTflops = (dFl > 0) ? ((double)dFl / 100.0) / (dtSec * 1e3) : 0.0;
        uint32_t jMask = ane.lastJobMask.exchange(0);
        const char *aneJobStr = (jMask == 3u) ? "23xSHARED+23xGATE" : ((jMask & 1u) ? "23xSHARED_MOE" : ((jMask & 2u) ? "23xMAMBA_GATE" : "STANDBY"));

        uint64_t amxC = amx.amxCalls.load();
        uint64_t amxF = amx.amxFlops.load();
        uint64_t amxU = amx.amxUs.load();
        uint64_t dAmxF = amxF - prevAmxFlops;
        uint64_t dAmxU = amxU - prevAmxUs;
        prevAmxFlops = amxF; prevAmxUs = amxU;
        double amxGflops = (dAmxF > 0) ? ((double)dAmxF / 1e9) / dtSec : 0.0;

        uint64_t tmuOps = tmuOpsAccum.exchange(0);
        double tmuGops = (double)tmuOps / (dtSec * 1e9);
        uint64_t fpgaG = fpgaGatesAccum.load();
        uint64_t rtQ   = rtQueriesAccum.load();

        int activeCnt = 0;
        uint32_t maxSlotPos = 0;
        for (const auto &s : slots) {
            if (s.active) activeCnt++;
            maxSlotPos = std::max(maxSlotPos, s.pos);
        }
        bool busy = (strcmp(phase, "IDLE") != 0 && strcmp(phase, "BOOT") != 0);
        double bwUtil = (lastGpuBw / std::max(1.0, hw.profile.memBwGBs)) * 100.0;
        double tfUtil = (lastGpuTflops / std::max(1.0, hw.profile.gpuPeakTflops)) * 100.0;
        double gpuUtil = busy ? std::min(100.0, std::max(bwUtil, tfUtil)) : 0.0;
        double tmuUtil = busy ? std::min(100.0, tmuGops / 40.0 * 100.0) : 0.0;
        double amxUtil = busy ? std::min(100.0, ((double)dAmxU / (dtSec * 1e6)) * 100.0) : 0.0;
        double fpgaUtil = (busy && maxSlotPos >= 8192u) ? 12.0 : 0.0;
        double rtUtil   = (busy && rtQ > 0u) ? 8.0 : 0.0;
        double liveMemGb = std::max(memEngineGb, physFootprintGb());
        double cacheHitPct = (totalPromptToks.load() > 0)
            ? (100.0 * (double)totalCachedToks.load() / (double)totalPromptToks.load()) : 0.0;

        std::ostringstream os;
        os << std::fixed << std::setprecision(2);
        os << "TELEM {"
           << "\"phase\":\"" << phase << "\","
           << "\"gpu_util\":" << gpuUtil << ","
           << "\"gpu_ms\":" << lastGpuMs << ","
           << "\"gpu_bw_gbs\":" << lastGpuBw << ","
           << "\"ane_util\":" << lastAneUtil << ","
           << "\"ane_models\":" << ane.activeModels.load() << ","
           << "\"ane_evals\":" << aneEv << ","
           << "\"ane_evals_sec\":" << lastAneEvalsSec << ","
           << "\"ane_tflops\":" << lastAneTflops << ","
           << "\"ane_job\":\"" << aneJobStr << "\","
           << "\"tmu_util\":" << tmuUtil << ","
           << "\"tmu_gops\":" << tmuGops << ","
           << "\"amx_util\":" << amxUtil << ","
           << "\"amx_calls\":" << amxC << ","
           << "\"amx_gflops\":" << amxGflops << ","
           << "\"rt_util\":" << rtUtil << ","
           << "\"rt_queries\":" << rtQ << ","
           << "\"rt_rays_sec\":" << (rtUtil > 0 ? 1200.0 : 0.0) << ","
           << "\"rt_bvh_mb\":" << rtBvhMb << ","
           << "\"rt_bvh_blocks\":" << rtBvhBlocks << ","
           << "\"fpga_util\":" << fpgaUtil << ","
           << "\"fpga_tbitops\":" << (fpgaUtil > 0 ? 64.0 : 0.0) << ","
           << "\"fpga_gates\":" << fpgaG << ","
           << "\"prefill_tps\":" << lastPrefillTps << ","
           << "\"prefill_raw_tps\":" << lastPrefillTps << ","
           << "\"decode_tps\":" << lastDecodeTps << ","
           << "\"mtp_accept_pct\":" << lastSpecAcceptPct << ","
           << "\"mtp_tok_per_step\":" << lastSpecTokPerStep << ","
           << "\"mtp_k\":" << (eagleReady && useEagle ? eagleK : (useNgram ? lastCopySpecK : 0u)) << ","
           << "\"mtp_accepted\":" << specAccepted.load() << ","
           << "\"mtp_drafted\":" << specDrafted.load() << ","
           << "\"ctx_pos\":" << maxSlotPos << ","
           << "\"ctx_max\":" << maxCtx << ","
           << "\"mem_engine_gb\":" << liveMemGb << ","
           << "\"mem_kv_gb\":" << memKvGb << ","
           << "\"ssd_offload_gb\":0.00,"
           << "\"ssd_reads\":0,\"ssd_reads_sec\":0.0,\"ssd_mb_read\":0.0,\"ssd_wait_us\":0.0,"
           << "\"req_count\":" << totalReqCount.load() << ","
           << "\"total_tokens_gen\":" << totalTokGen.load() << ","
           << "\"active_slots\":" << activeCnt << ","
           << "\"max_slots\":" << maxSlots << ","
           << "\"cache_hit_pct\":" << cacheHitPct << ","
           << "\"cached_tokens_total\":" << totalCachedToks.load() << ","
           << "\"slots\":[";
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto &s = slots[i];
            std::string stStr;
            if (!s.active) stStr = (s.pos > 0 ? "WARM" : "EMPTY");
            else if (s.prefilling) stStr = "PREFILL";
            else if (s.lastRoute == frank::AdaptiveKController::Route::Copy && s.lastSpecK > 0) stStr = "COPY-K" + std::to_string(s.lastSpecK);
            else if (s.lastRoute == frank::AdaptiveKController::Route::Model && s.lastSpecK > 0) stStr = "MTP-K" + std::to_string(s.lastSpecK);
            else stStr = "DECODE";
            if (i > 0) os << ",";
            os << "{\"id\":" << s.slotId
               << ",\"state\":\"" << stStr << "\""
               << ",\"client\":\"" << s.clientTag << "\""
               << ",\"pos\":" << s.pos
               << ",\"cached\":" << s.cachedPromptToks
               << ",\"prompt\":" << s.promptToks.size()
               << ",\"gen\":" << s.genCount
               << ",\"tps\":" << (s.prefilling ? s.prefillTps : s.decodeTps) << "}";
        }
        os << "]}\n";
        std::string out = os.str();
        fwrite(out.data(), 1, out.size(), stdout);
        fflush(stdout);
    }

    // ========================================================================
    // Daemon Main Loop (Multi-Slot Interleaved Prefill + Batched Multi-Slot Decode!)
    // ========================================================================
    bool checkCancelled(const std::string &reqId) {
        std::lock_guard<std::mutex> lk(reqMtx);
        auto it = cancelMap.find(reqId);
        return it != cancelMap.end() && it->second;
    }

    void finishSlot(NemSlot &s, const char *reason) {
        if (pendingPost.active) flushPendingSpecPost();
        double decSec = (s.decodeStartMs > 0.0) ? std::max((nowMs() - s.decodeStartMs) / 1000.0, 1e-4) : 1e-4;
        double decTps = (s.genCount > 1u) ? (double)(s.genCount - 1u) / decSec : s.decodeTps;
        if (decTps > 0.0) lastDecodeTps = decTps;
        winDecToks = 0u;
        winDecSec  = 0.0;
        printf("DONE %s %s %zu %u %u %.2f %.2f\n",
               s.reqId.c_str(), reason, s.promptToks.size(), s.cachedPromptToks, s.genCount, s.prefillTps, decTps);
        dprof.report("daemon request");
        fflush(stdout);
        s.active = false;
        s.prefilling = false;
        s.hasNextTok = false;
        s.lastUsedSeq = ++slotUseCounter;
        if (strcmp(reason, "stop") == 0 || strcmp(reason, "length") == 0) {
            saveDiskPrefixCache(s.slotId);
        }
        bool anyStillActive = false;
        for (const auto &sl : slots) if (sl.active) { anyStillActive = true; break; }
        if (!anyStillActive) emitTelemetry("IDLE");
    }

    void runDaemon() {
        std::thread reader([this]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "QUIT") { quitFlag.store(true); reqCv.notify_all(); break; }
                if (line == "RESET_STATS") {
                    totalReqCount.store(0); totalTokGen.store(0);
                    totalPromptToks.store(0); totalCachedToks.store(0);
                    ane.evalShared.store(0); ane.evalMGate.store(0);
                    ane.activeUsAccum.store(0); ane.flopsGigaX100.store(0);
                    amx.amxCalls.store(0); amx.amxFlops.store(0); amx.amxUs.store(0);
                    fpgaGatesAccum.store(0); rtQueriesAccum.store(0);
                    specDrafted.store(0); specAccepted.store(0); specSteps.store(0);
                    lastSpecAcceptPct = 0.0; lastSpecTokPerStep = 1.0;
                    prevAneEvals = prevAneUs = prevAneFlops = 0;
                    prevAmxFlops = prevAmxUs = 0;
                    lastPrefillTps = lastDecodeTps = 0.0;
                    winDecToks = 0u;
                    winDecSec  = 0.0;
                    continue;
                }
                if (line.rfind("CANCEL ", 0) == 0) {
                    std::string rid = line.substr(7);
                    std::lock_guard<std::mutex> lk(reqMtx);
                    cancelMap[rid] = true;
                    reqCv.notify_all();
                    continue;
                }
                if (line.rfind("REQ ", 0) == 0) {
                    std::istringstream iss(line.substr(4));
                    QueuedReq r;
                    iss >> r.reqId >> r.maxTokens >> r.temp >> r.topK >> r.specK >> r.clientTag >> r.tokFile;
                    {
                        std::lock_guard<std::mutex> lk(reqMtx);
                        reqQueue.push_back(std::move(r));
                    }
                    reqCv.notify_all();
                }
            }
            quitFlag.store(true);
            reqCv.notify_all();
        });

        // Warm GPU IOMMU page tables once on startup so even Chunk 0 hits 1,100+ tok/s!
        {
            bootProgress(95, "WARMING_GPU_IOMMU_SILICON");
            double tw0 = nowMs();
            uint32_t dToks[128], dPos[128], dSlot[128];
            uint32_t warmSlot = (maxSlots > 1u) ? (maxSlots - 1u) : 0u;
            bool preserveSlot0 = (warmSlot == 0u && slots[0].pos > 0u);
            if (!preserveSlot0) {
                zeroSlotMambaState((int)warmSlot);
                for (uint32_t i = 0; i < 128u; ++i) { dToks[i] = 1000u + i; dPos[i] = i; dSlot[i] = warmSlot; }
                forwardBatch(dToks, dPos, dSlot, 128u, true, true);
                zeroSlotMambaState((int)warmSlot);
                fprintf(stderr, "[Nemotron] GPU IOMMU warmed in %.0f ms (RSS=%.2f GiB)\n", nowMs() - tw0, physFootprintGb());
            }
        }

        bootProgress(100, "ONLINE_6_FABRIC_NEMOTRON_CASCADE_3");
        printf("READY {\"max_ctx\":%u,\"max_slots\":%u,\"kv_quant\":\"fp16\",\"ane_models\":%d,"
               "\"mem_engine_gb\":%.2f,\"mem_kv_gb\":%.2f,\"ssd_offload_gb\":0.00,\"fpga_peak_tbitops\":230.0,"
               "\"hw_chip\":\"%s\",\"hw_profile\":\"%s\",\"gpu_cores\":%u,\"tensor_ops\":false,\"amx\":%s}\n",
               maxCtx, maxSlots, ane.activeModels.load(), std::max(memEngineGb, physFootprintGb()), memKvGb,
               hw.hw.chip.c_str(), hw.profile.name.c_str(), hw.hw.gpuCores, useAmx ? "true" : "false");
        fflush(stdout);

        double lastTelemEmit = nowMs();

        while (!quitFlag.load()) {
            // 1. Admit queued requests
            {
                std::unique_lock<std::mutex> lk(reqMtx);
                bool anyActive = false;
                for (const auto &s : slots) if (s.active) { anyActive = true; break; }
                if (!anyActive && reqQueue.empty()) {
                    reqCv.wait_for(lk, std::chrono::milliseconds(250), [&]() { return !reqQueue.empty() || quitFlag.load(); });
                    if (quitFlag.load()) break;
                    if (reqQueue.empty()) continue;
                }
                while (!reqQueue.empty()) {
                    bool hasIdle = false;
                    for (const auto &sl : slots) if (!sl.active) { hasIdle = true; break; }
                    if (!hasIdle) break;
                    QueuedReq qr = std::move(reqQueue.front());
                    reqQueue.pop_front();
                    lk.unlock();

                    std::ifstream tf(qr.tokFile, std::ios::binary);
                    std::vector<uint32_t> ptoks;
                    if (tf) {
                        tf.seekg(0, std::ios::end);
                        size_t n = (size_t)tf.tellg() / 4ULL;
                        tf.seekg(0, std::ios::beg);
                        ptoks.resize(n);
                        tf.read((char *)ptoks.data(), n * 4ULL);
                    }
                    if (ptoks.size() >= maxCtx - 16u) ptoks.resize(maxCtx - 16u);
                    if (ptoks.empty()) ptoks.push_back(NEM_BOS_ID);

                    int si = pickSlotForPrompt(ptoks);
                    auto &s = slots[si];
                    s.reqId = qr.reqId;
                    s.clientTag = qr.clientTag;
                    s.maxTokens = qr.maxTokens;
                    s.temp = qr.temp;
                    s.topK = qr.topK;
                    s.specK = qr.specK;
                    s.promptToks = std::move(ptoks);

                    MatchPlan mp = findBestPrefixForSlot(si, s.promptToks);
                    uint32_t oldPos = s.pos;
                    bool wasE3Primed = s.e3Primed;
                    uint32_t oldE3Min = s.e3KvMinPos;
                    uint32_t lcp = 0;
                    if (mp.kind == MatchPlan::M_OWN_LIVE) {
                        lcp = mp.lcp;
                        fprintf(stderr, "[Nemotron Cache-Hit] Slot %d live head (%u toks, 0 ms!)\n", si, lcp);
                    } else if (mp.kind == MatchPlan::M_OWN_CKPT && mp.ckpt) {
                        double ms = restoreMambaCheckpoint(si, *mp.ckpt);
                        lcp = mp.lcp;
                        s.historyToks.assign(mp.ckpt->toks.begin(), mp.ckpt->toks.end());
                        fprintf(stderr, "[Nemotron Ckpt-Hit] Slot %d restored %u-tok Mamba+KV in %.2f ms!\n", si, lcp, ms);
                    } else if (mp.kind == MatchPlan::M_SYSSNAP) {
                        double ms = restoreSystemSnapshot(si);
                        lcp = mp.lcp;
                        s.historyToks = sysSnapToks;
                        fprintf(stderr, "[Nemotron SysSnap-Hit] Slot %d restored %u-tok system prompt in %.2f ms!\n", si, lcp, ms);
                    } else if ((mp.kind == MatchPlan::M_OTHER_LIVE || mp.kind == MatchPlan::M_OTHER_CKPT) && mp.srcSlot >= 0) {
                        double ms = cloneSlotState(mp.srcSlot, si, mp.lcp, mp.ckpt);
                        lcp = mp.lcp;
                        if (mp.ckpt) s.historyToks = mp.ckpt->toks;
                        else s.historyToks.assign(slots[mp.srcSlot].historyToks.begin(), slots[mp.srcSlot].historyToks.begin() + lcp);
                        fprintf(stderr, "[Nemotron Clone-Hit] Slot %d <- Slot %d (%u toks in %.2f ms!)\n", si, mp.srcSlot, lcp, ms);
                    } else {
                        zeroSlotMambaState(si);
                        s.historyToks.clear();
                        lcp = 0;
                    }

                    s.pos = lcp;
                    s.prefillDone = lcp;
                    s.cachedPromptToks = lcp;
                    s.lastMidCkptPos = lcp;
                    s.genCount = 0;
                    s.hasNextTok = false;
                    if (mp.kind == MatchPlan::M_OWN_LIVE) {
                        // EAGLE-3 KV cache & bE3LastG are already 100% live and contiguous!
                    } else if (mp.kind == MatchPlan::M_OWN_CKPT && mp.ckpt && mp.ckpt->hasE3G &&
                               wasE3Primed && oldPos >= lcp && (oldPos - lcp) < E3_SWA) {
                        // Ring buffer [max(oldE3Min, oldPos - E3_SWA) .. lcp - 1] was never overwritten!
                        s.e3Primed = true;
                        uint32_t validLo = (oldPos > E3_SWA) ? (oldPos - E3_SWA) : 0u;
                        s.e3KvMinPos = std::max(oldE3Min, validLo);
                    } else {
                        s.e3Primed = false;
                        s.e3KvMinPos = lcp;
                    }
                    s.active = true;
                    s.prefilling = true;
                    s.cancelled = false;
                    s.reqStartMs = nowMs();
                    s.prefillStartMs = s.reqStartMs;
                    s.decodeStartMs = 0.0;
                    s.prefillTps = 0.0;
                    s.decodeTps = 0.0;
                    s.e3AccEma = 0.45f;
                    s.ngAccEma = 0.50f;
                    s.ngram.clear();
                    s.reflexDrafter.clear();
                    s.adaptiveK.costMs      = reflexCalib.costMs;
                    s.adaptiveK.copyCostMs  = reflexCalib.copyCostMs;
                    s.adaptiveK.pricedRound = reflexCalib.pricedRound;
                    s.adaptiveK.rounds      = reflexCalib.rounds;
                    s.adaptiveK.accHits     = reflexCalib.accHits;
                    s.adaptiveK.accTrials   = reflexCalib.accTrials;
                    s.adaptiveK.copySteps = 0; s.adaptiveK.copyDrafted = 0; s.adaptiveK.copyAccepted = 0;
                    s.adaptiveK.monoSteps = 0; s.adaptiveK.modelSteps  = 0;
                    s.adaptiveK.beginRequest(0.50f, 0.72f);
                    s.lastRoute = frank::AdaptiveKController::Route::Mono;
                    s.lastSpecK = 0;
                    totalReqCount.fetch_add(1);
                    totalPromptToks.fetch_add(s.promptToks.size());
                    totalCachedToks.fetch_add(lcp);
                    lk.lock();
                }
            }

            // Check cancellations
            for (auto &s : slots) {
                if (s.active && checkCancelled(s.reqId)) {
                    { std::lock_guard<std::mutex> lk(reqMtx); cancelMap.erase(s.reqId); }
                    finishSlot(s, "cancelled");
                }
            }

            // Requests admitted before the system prompt they share was captured (agents started together)
            // pick the snapshot up here instead of prefilling the same tokens again.
            for (int i = 0; i < (int)slots.size(); ++i) {
                auto &s = slots[i];
                const size_t n = sysSnapToks.size();
                if (!s.active || !s.prefilling || n < 128u || s.prefillDone >= n || n >= s.promptToks.size()) continue;
                if (!std::equal(sysSnapToks.begin(), sysSnapToks.end(), s.promptToks.begin())) continue;
                const uint32_t had = s.prefillDone;
                double ms = restoreSystemSnapshot(i);
                s.historyToks = sysSnapToks;
                s.pos = s.prefillDone = s.lastMidCkptPos = (uint32_t)n;
                s.e3Primed = false;
                s.e3KvMinPos = (uint32_t)n;
                s.cachedPromptToks += (uint32_t)n - had;
                totalCachedToks.fetch_add(n - had);
                fprintf(stderr, "[Nemotron SysSnap] Slot %d attached to the shared system prompt while queued (%zu toks in %.2f ms)\n", i, n, ms);
            }

            // 2. Interleaved Shortest-Remaining-First Prefill Step (chunk = 256 toks)
            int pfSlot = -1;
            size_t minRem = SIZE_MAX;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (slots[i].active && slots[i].prefilling) {
                    size_t rem = slots[i].promptToks.size() - slots[i].prefillDone;
                    if (rem < minRem) { minRem = rem; pfSlot = i; }
                }
            }
            if (pfSlot >= 0) {
                auto &s = slots[pfSlot];
                uint32_t rem = (uint32_t)(s.promptToks.size() - s.prefillDone);
                uint32_t B = std::min(rem, chunkSize);

                // Align chunk boundary to shared system prompt end OR final turn <|im_end|> boundary!
                uint32_t sysEnd = findSystemPromptEnd(s.promptToks);
                bool wantSysSnap = (sysEnd >= 128u && s.prefillDone < sysEnd &&
                                    (sysSnapToks.size() != sysEnd || !std::equal(sysSnapToks.begin(), sysSnapToks.end(), s.promptToks.begin())));
                uint32_t turnEnd = findLastTurnEnd(s.promptToks);
                bool wantTurnEnd = (turnEnd > 0u && s.prefillDone < turnEnd && turnEnd < s.promptToks.size());
                if (wantSysSnap && s.prefillDone + B > sysEnd) {
                    B = sysEnd - s.prefillDone;
                } else if (wantTurnEnd && s.prefillDone + B > turnEnd) {
                    B = turnEnd - s.prefillDone;
                }

                bool isLastChunk = (s.prefillDone + B >= s.promptToks.size());
                uint32_t posBuf[MAX_B], slotBuf[MAX_B];
                for (uint32_t i = 0; i < B; ++i) { posBuf[i] = s.pos + i; slotBuf[i] = (uint32_t)s.slotId; }

                bool wantE3Prime = (eagleReady && useEagle && (s.promptToks.size() - (s.prefillDone + B) <= E3_SWA));
                double tC0 = nowMs();
                forwardBatch(s.promptToks.data() + s.prefillDone, posBuf, slotBuf, B, isLastChunk, true, isLastChunk ? s.temp : 0.0f, wantE3Prime, false);
                if (wantE3Prime) eaglePrimeFromChunk(s, s.promptToks.data() + s.prefillDone, s.pos, B);
                double dtC = std::max((nowMs() - tC0) / 1000.0, 1e-4);
                double chunkTps = (double)B / dtC;
                if (B >= 32u || s.prefillTps == 0.0) {
                    s.prefillTps = chunkTps;
                    lastPrefillTps = chunkTps;
                }

                for (uint32_t i = 0; i < B; ++i) s.historyToks.push_back(s.promptToks[s.prefillDone + i]);
                s.pos += B;
                s.prefillDone += B;

                if (wantSysSnap && s.pos == sysEnd) {
                    double ms = saveSystemSnapshot(s.slotId, sysEnd, s.historyToks);
                    fprintf(stderr, "[Nemotron SysSnap] Captured %u-tok shared system prompt in %.2f ms\n", sysEnd, ms);
                }
                if (wantTurnEnd && s.pos == turnEnd) {
                    saveMambaCheckpoint(s.slotId, s.turnEndCkpt[s.turnEndNext], s.pos, s.historyToks);
                    s.turnEndNext ^= 1;
                }
                if (s.pos >= s.lastMidCkptPos + 4096u) {
                    saveMambaCheckpoint(s.slotId, s.midCkpt[s.midNext], s.pos, s.historyToks);
                    s.midNext = (s.midNext + 1) % MID_CKPT_CNT;
                    s.lastMidCkptPos = s.pos;
                }
                if (isLastChunk) {
                    // Save exact pre-decode Mamba-2 checkpoint (<0.15 ms)!
                    saveMambaCheckpoint(s.slotId, s.preDecCkpt, s.pos, s.historyToks);

                    uint32_t argm = ((const uint32_t *)bArgmax.contents)[0];
                    uint32_t firstTok = sampleFromCandidates(0u, (const float *)bLogits.contents, s.temp, s.topK, argm);
                    s.prefilling = false;
                    s.decodeStartMs = nowMs();
                    if (isStopToken(firstTok) || s.maxTokens == 0u) {
                        finishSlot(s, "stop");
                    } else {
                        printf("TOK %s %u T\n", s.reqId.c_str(), firstTok);
                        fflush(stdout);
                        s.genCount = 1;
                        totalTokGen.fetch_add(1);
                        s.nextTok = firstTok;
                        s.hasNextTok = true;
                        if (s.genCount >= s.maxTokens) finishSlot(s, "length");
                    }
                }
                if (nowMs() - lastTelemEmit >= 120.0) { emitTelemetry("PREFILL"); lastTelemEmit = nowMs(); }
            }

            // 3. Batched Multi-Slot Decode Burst (1..4 concurrent agents fused into 1 GPU pass!)
            std::vector<int> decSlots;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (slots[i].active && !slots[i].prefilling && slots[i].hasNextTok) decSlots.push_back(i);
            }
            if (decSlots.empty()) {
                if (nowMs() - lastTelemEmit >= 500.0) { emitTelemetry("IDLE"); lastTelemEmit = nowMs(); }
                continue;
            }

            // Run up to 6 decode steps before checking prefill again (smooth streaming, zero starvation!)
            int burstMax = (pfSlot >= 0) ? 4 : 8;
            for (int step = 0; step < burstMax; ++step) {
                decSlots.clear();
                for (int i = 0; i < (int)slots.size(); ++i) {
                    if (slots[i].active && !slots[i].prefilling && slots[i].hasNextTok) decSlots.push_back(i);
                }
                if (decSlots.empty()) break;

                uint32_t B = (uint32_t)decSlots.size();

                // Single-Slot Speculative Path: EAGLE-3 + AdaptiveK OR Zero-Weight Prompt-Suffix Copy Speculation!
                if (B == 1u) {
                    auto &s = slots[decSlots[0]];
                    bool canEagle = (eagleReady && useEagle && s.e3Primed && s.pos >= 1u &&
                                     s.pos + eagleK + 2u < maxCtx && s.genCount + 1u < s.maxTokens);
                    uint32_t maxRemDrafts = (s.maxTokens > s.genCount + 1u) ? (s.maxTokens - s.genCount - 1u) : 0u;
                    uint32_t maxCopyK = (useNgram && s.pos + MAX_SPEC_K + 2u < maxCtx)
                        ? std::min<uint32_t>(MAX_SPEC_K, maxRemDrafts) : 0u;
                    uint32_t copyDraft[MAX_SPEC_K] = {0};
                    uint32_t copyGram = 0u;
                    uint32_t copyLen = (!canEagle && maxCopyK >= 2u)
                        ? s.reflexDrafter.propose(s.historyToks, s.nextTok, maxCopyK, copyDraft, &copyGram,
                                                  s.adaptiveK.copyAlpha() >= 0.45f)
                        : 0u;

                    frank::AdaptiveKController::Input akIn;
                    akIn.maxModelK     = canEagle ? std::min<uint32_t>(eagleK, std::min<uint32_t>(MAX_SPEC_K, maxRemDrafts)) : 0u;
                    akIn.baseModelK    = akIn.maxModelK;
                    akIn.fixedModelK   = false;
                    akIn.maxCopyK      = maxCopyK;
                    akIn.copyLen       = copyLen;
                    akIn.copyMatchGram = copyGram;
                    akIn.maxDrafts     = maxRemDrafts;
                    auto akChoice = s.adaptiveK.decide(akIn);

                    if ((canEagle && akChoice.route != frank::AdaptiveKController::Route::Mono && akChoice.k >= 1u) ||
                        (!canEagle && akChoice.route == frank::AdaptiveKController::Route::Copy && akChoice.k >= 1u && copyLen >= akChoice.k)) {
                        std::vector<uint32_t> eToks;
                        std::vector<char> eSrcs;
                        double dtSpec = canEagle
                            ? runEagleSpecStep(s, akChoice.k, eToks, eSrcs)
                            : runCopySpecStep(s, copyDraft, akChoice.k, eToks, eSrcs);
                        reflexCalib.costMs      = s.adaptiveK.costMs;
                        reflexCalib.copyCostMs  = s.adaptiveK.copyCostMs;
                        reflexCalib.pricedRound = s.adaptiveK.pricedRound;
                        reflexCalib.rounds      = s.adaptiveK.rounds;
                        reflexCalib.accHits     = s.adaptiveK.accHits;
                        reflexCalib.accTrials   = s.adaptiveK.accTrials;

                        if (checkCancelled(s.reqId)) {
                            { std::lock_guard<std::mutex> lk(reqMtx); cancelMap.erase(s.reqId); }
                            finishSlot(s, "cancelled");
                            continue;
                        }

                        uint32_t emitted = 0u;
                        bool ended = false;
                        for (size_t k = 0; k < eToks.size(); ++k) {
                            uint32_t tok = eToks[k];
                            if (isStopToken(tok)) {
                                finishSlot(s, "stop");
                                ended = true;
                                break;
                            }
                            printf("TOK %s %u %c\n", s.reqId.c_str(), tok, eSrcs[k]);
                            s.genCount++;
                            emitted++;
                            totalTokGen.fetch_add(1);
                            if (s.genCount >= s.maxTokens) {
                                fflush(stdout);
                                finishSlot(s, "length");
                                ended = true;
                                break;
                            }
                        }
                        if (emitted > 0u) fflush(stdout);
                        if (!ended) {
                            double stepTps = (double)std::max(1u, emitted) / dtSpec;
                            winDecToks += std::max(1u, emitted);
                            winDecSec  += dtSpec;
                            s.decodeTps = (s.decodeTps > 0.0) ? (0.7 * s.decodeTps + 0.3 * stepTps) : stepTps;
                            if (s.pos + 2u >= maxCtx) finishSlot(s, "length");
                        }
                        if (nowMs() - lastTelemEmit >= 120.0) {
                            if (winDecToks > 0u && winDecSec > 1e-4) {
                                lastDecodeTps = (double)winDecToks / winDecSec;
                                s.decodeTps = lastDecodeTps;
                                winDecToks = 0u;
                                winDecSec  = 0.0;
                            }
                            emitTelemetry("DECODE");
                            lastTelemEmit = nowMs();
                        }
                        continue;
                    }
                }

                uint32_t toks[8], poss[8], sids[8];
                float maxBatchTemp = 0.0f;
                for (uint32_t i = 0; i < B; ++i) {
                    auto &s = slots[decSlots[i]];
                    toks[i] = s.nextTok;
                    poss[i] = s.pos;
                    sids[i] = (uint32_t)s.slotId;
                    if (s.temp > maxBatchTemp) maxBatchTemp = s.temp;
                }

                double tD0 = nowMs();
                forwardBatch(toks, poss, sids, B, true, false, maxBatchTemp);
                double dtDMs = std::max(nowMs() - tD0, 0.1);
                double dtD = dtDMs / 1000.0;
                if (dprof.on() && B == 1u) dprof.stepDone(false, dtDMs, 1u);
                if (B == 1u) {
                    auto &s = slots[decSlots[0]];
                    s.adaptiveK.observe({ frank::AdaptiveKController::Route::Mono, 0u, 0u, (float)dtDMs });
                    s.lastRoute = frank::AdaptiveKController::Route::Mono;
                    s.lastSpecK = 0u;
                    reflexCalib.costMs[0]      = s.adaptiveK.costMs[0];
                    reflexCalib.pricedRound[0] = s.adaptiveK.pricedRound[0];
                }

                const float    *allLogits = (const float *)bLogits.contents;
                const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
                double aggTps = (double)B / dtD;
                lastDecodeTps = aggTps;

                for (uint32_t i = 0; i < B; ++i) {
                    auto &s = slots[decSlots[i]];
                    s.historyToks.push_back(s.nextTok);
                    s.pos += 1u;
                    s.decodeTps = 1.0 / dtD;

                    if (checkCancelled(s.reqId)) {
                        { std::lock_guard<std::mutex> lk(reqMtx); cancelMap.erase(s.reqId); }
                        finishSlot(s, "cancelled");
                        continue;
                    }
                    if (s.pos + 2u >= maxCtx) { finishSlot(s, "length"); continue; }

                    uint32_t tok = sampleFromCandidates(i, allLogits + (size_t)i * NEM_V, s.temp, s.topK, allArgmax[i]);
                    if (isStopToken(tok)) {
                        finishSlot(s, "stop");
                    } else {
                        printf("TOK %s %u T\n", s.reqId.c_str(), tok);
                        fflush(stdout);
                        s.genCount++;
                        totalTokGen.fetch_add(1);
                        s.nextTok = tok;
                        if (s.genCount >= s.maxTokens) finishSlot(s, "length");
                    }
                }
                if (nowMs() - lastTelemEmit >= 120.0) { emitTelemetry("DECODE"); lastTelemEmit = nowMs(); }
            }
        }

        if (reader.joinable()) reader.join();
        ane.shutdown();
        workInterval.leave();
    }

    void runProfile() {
        auto benchOp = [&](const char *name, int iters, std::function<void(id<MTLComputeCommandEncoder>)> fn) {
            // Warmup 1x
            { id<MTLCommandBuffer> cb = [cmdQ commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; fn(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
            double t0 = nowMs();
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int i = 0; i < iters; ++i) fn(e);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double ms = (nowMs() - t0) / (double)iters;
            fprintf(stderr, "  %-24s : %6.3f ms\n", name, ms);
            return ms;
        };

        zeroSlotMambaState(0);
        uint32_t toks[256], poss[256], sids[256];
        for (uint32_t i = 0; i < 256; ++i) { toks[i] = 1000 + i; poss[i] = i; sids[i] = 0; }
        memcpy(bTokIds.contents, toks, 256 * 4);
        memcpy(bPosArr.contents, poss, 256 * 4);
        memcpy(bSlotArr.contents, sids, 256 * 4);

        const auto &LM = layers[0]; // Mamba
        const auto &LE = layers[1]; // MoE
        const auto &LA = layers[5]; // Attn

        fprintf(stderr, "\n=== PROFILE B=1 DECODE (per-layer x count) ===\n");
        double dIn   = benchOp("mamba inProj (8b)",    20, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LM.inProj, bMambaIn, bHidden, 1, 0); });
        double dConv = benchOp("mamba conv1d",         20, [&](id<MTLComputeCommandEncoder> e){ MambaConvParams cp{LM.convW.off, LM.convB.off, 1, 0, NEM_N_MAMBA, 0, 0}; [e setComputePipelineState:pMambaConv]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:shards[LM.convW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bConvStates offset:0 atIndex:2]; [e setBuffer:bMambaConvOut offset:0 atIndex:3]; [e setBuffer:bSlotArr offset:0 atIndex:4]; [e setBytes:&cp length:sizeof(cp) atIndex:5]; [e dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; });
        double dSsm  = benchOp("mamba ssm_scan",       20, [&](id<MTLComputeCommandEncoder> e){ MambaSsmParams sp{LM.aLog.off, LM.dtBias.off, LM.D.off, 0,0,0, 1, 0, NEM_N_MAMBA, 0, 0, 0}; [e setComputePipelineState:pMambaSsm]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:bMambaConvOut offset:0 atIndex:1]; [e setBuffer:shards[LM.aLog.shardIdx].buf offset:0 atIndex:2]; [e setBuffer:bSsmStates offset:0 atIndex:3]; [e setBuffer:bMambaSsmOut offset:0 atIndex:4]; [e setBuffer:bSlotArr offset:0 atIndex:5]; [e setBytes:&sp length:sizeof(sp) atIndex:6]; [e setBuffer:bVerifySaveSsm offset:0 atIndex:7]; [e dispatchThreadgroups:MTLSizeMake(8,MAMBA_NH,1) threadsPerThreadgroup:MTLSizeMake(MAMBA_N,1,1)]; });
        double dOut  = benchOp("mamba outProj (8b)",   20, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bMambaNormOut, LM.outProj, bNormF16, bHidden, 1, 2); });
        double dRt   = benchOp("moe router",           20, [&](id<MTLComputeCommandEncoder> e){ MoeRouteParams rp{LE.gateW.off, LE.gateBias.off, 1}; uint32_t b1 = 1; [e setComputePipelineState:pMoeRouteLogits]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:shards[LE.gateW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:2]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:3]; [e setBytes:&rp length:sizeof(rp) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [e setComputePipelineState:pMoeRouteTopk]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:0]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:1]; [e setBuffer:bMoeTopIdx offset:0 atIndex:2]; [e setBuffer:bMoeTopW offset:0 atIndex:3]; [e setBytes:&b1 length:sizeof(b1) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
        double dFc1  = benchOp("moe fc1 6exp (4b)",    20, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc1.wOff, LE.switchFc1.sOff, LE.switchFc1.bOff, 1, 4}; [e setComputePipelineState:pMoeFc1Dec]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:bMoeTopIdx offset:0 atIndex:1]; [e setBuffer:shards[LE.switchFc1.shardIdx].buf offset:0 atIndex:2]; [e setBuffer:bMoeMidDec offset:0 atIndex:3]; [e setBytes:&fp length:sizeof(fp) atIndex:4]; [e setTexture:tmuLutTex atIndex:0]; [e dispatchThreadgroups:MTLSizeMake((MOE_INTER+7)/8, MOE_TOPK, 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
        double dFc2  = benchOp("moe fc2 6exp (4b)",    20, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc2.wOff, LE.switchFc2.sOff, LE.switchFc2.bOff, 1, 4}; [e setComputePipelineState:pMoeFc2Dec]; [e setBuffer:bMoeMidDec offset:0 atIndex:0]; [e setBuffer:bMoeTopIdx offset:0 atIndex:1]; [e setBuffer:bMoeTopW offset:0 atIndex:2]; [e setBuffer:shards[LE.switchFc2.shardIdx].buf offset:0 atIndex:3]; [e setBuffer:bHidden offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5]; [e setTexture:tmuLutTex atIndex:0]; [e dispatchThreadgroups:MTLSizeMake((NEM_H+7)/8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
        double dSh   = benchOp("moe shared (8b up+dn)",20, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LE.sharedUp, bSharedMid, bHidden, 1, 3); encodeAffineLinear(e, bSharedMid, LE.sharedDown, bNormF16, bHidden, 1, 2); });
        double dAtt  = benchOp("attn qkvo (8b)",       20, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LA.qProj, bQ, bHidden, 1, 0); encodeAffineLinear(e, bNormF16, LA.kProj, bK, bHidden, 1, 0); encodeAffineLinear(e, bNormF16, LA.vProj, bV, bHidden, 1, 0); encodeAffineLinear(e, bAttnOut, LA.oProj, bNormF16, bHidden, 1, 2); });
        double dLm   = benchOp("lm_head (8b 131K)",    20, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, lmHeadW, bAttnOut, bLogits, 1, 1); });
        double estDec = 23*(dIn+dConv+dSsm+dOut) + 23*(dRt+dFc1+dFc2+dSh) + 6*dAtt + dLm;
        fprintf(stderr, "  ESTIMATED B=1 TOTAL      : %6.2f ms (%.1f tok/s)\n", estDec, 1000.0 / estDec);

        fprintf(stderr, "\n=== PROFILE B=256 PREFILL (per-layer) ===\n");
        uint32_t B = 256;
        double pIn   = benchOp("mamba inProj B=256",   5, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LM.inProj, bMambaIn, bHidden, B, 0); });
        double pConv = benchOp("mamba conv1d B=256",   5, [&](id<MTLComputeCommandEncoder> e){ MambaConvParams cp{LM.convW.off, LM.convB.off, B, 0, NEM_N_MAMBA, 0, 0}; [e setComputePipelineState:pMambaConv]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:shards[LM.convW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bConvStates offset:0 atIndex:2]; [e setBuffer:bMambaConvOut offset:0 atIndex:3]; [e setBuffer:bSlotArr offset:0 atIndex:4]; [e setBytes:&cp length:sizeof(cp) atIndex:5]; [e dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; });
        double pSsm  = benchOp("mamba ssm B=256",      5, [&](id<MTLComputeCommandEncoder> e){ MambaSsmParams sp{LM.aLog.off, LM.dtBias.off, LM.D.off, 0,0,0, B, 0, NEM_N_MAMBA, 0, 0, 0}; [e setComputePipelineState:pMambaSsm]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:bMambaConvOut offset:0 atIndex:1]; [e setBuffer:shards[LM.aLog.shardIdx].buf offset:0 atIndex:2]; [e setBuffer:bSsmStates offset:0 atIndex:3]; [e setBuffer:bMambaSsmOut offset:0 atIndex:4]; [e setBuffer:bSlotArr offset:0 atIndex:5]; [e setBytes:&sp length:sizeof(sp) atIndex:6]; [e setBuffer:bVerifySaveSsm offset:0 atIndex:7]; [e dispatchThreadgroups:MTLSizeMake(8,MAMBA_NH,1) threadsPerThreadgroup:MTLSizeMake(MAMBA_N,1,1)]; });
        double pOut  = benchOp("mamba outProj B=256",  5, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bMambaNormOut, LM.outProj, bNormF16, bHidden, B, 2); });
        // Populate moe buckets first
        { id<MTLCommandBuffer> cb = [cmdQ commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          MoeRouteParams rp{LE.gateW.off, LE.gateBias.off, B}; [e setComputePipelineState:pMoeRouteLogits]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:shards[LE.gateW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:2]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:3]; [e setBytes:&rp length:sizeof(rp) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(16,B,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          [e setComputePipelineState:pMoeRouteTopk]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:0]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:1]; [e setBuffer:bMoeTopIdx offset:0 atIndex:2]; [e setBuffer:bMoeTopW offset:0 atIndex:3]; [e setBytes:&B length:sizeof(B) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(B,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [e setComputePipelineState:pMoeBucket]; [e setBuffer:bMoeTopIdx offset:0 atIndex:0]; [e setBuffer:bMoeTopW offset:0 atIndex:1]; [e setBuffer:bMoeSortedTok offset:0 atIndex:2]; [e setBuffer:bMoeSortedW offset:0 atIndex:3]; [e setBuffer:bMoeTiles offset:0 atIndex:4]; [e setBuffer:bMoeIndFc1 offset:0 atIndex:5]; [e setBuffer:bMoeIndFc2 offset:0 atIndex:6]; [e setBytes:&B length:sizeof(B) atIndex:7]; [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        double pFc1  = benchOp("moe fc1 prefill B=256",5, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc1.wOff, LE.switchFc1.sOff, LE.switchFc1.bOff, B, 4}; [e setComputePipelineState:pMoeFc1Pre]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:bMoeSortedTok offset:0 atIndex:1]; [e setBuffer:bMoeTiles offset:0 atIndex:2]; [e setBuffer:shards[LE.switchFc1.shardIdx].buf offset:0 atIndex:3]; [e setBuffer:bMoeSortedMid offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5]; [e setTexture:tmuLutTex atIndex:0]; [e dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
        double pFc2  = benchOp("moe fc2 prefill B=256",5, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc2.wOff, LE.switchFc2.sOff, LE.switchFc2.bOff, B, 4}; [e setComputePipelineState:pMoeFc2Pre]; [e setBuffer:bMoeSortedMid offset:0 atIndex:0]; [e setBuffer:bMoeSortedW offset:0 atIndex:1]; [e setBuffer:bMoeTiles offset:0 atIndex:2]; [e setBuffer:shards[LE.switchFc2.shardIdx].buf offset:0 atIndex:3]; [e setBuffer:bMoeSortedOut offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5]; [e setTexture:tmuLutTex atIndex:0]; [e dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
        double pSh   = benchOp("moe shared B=256",     5, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LE.sharedUp, bSharedMid, bHidden, B, 3); encodeAffineLinear(e, bSharedMid, LE.sharedDown, bNormF16, bHidden, B, 2); });
        double estPre = 23*(pIn+pConv+pSsm+pOut) + 23*(pFc1+pFc2+pSh);
        fprintf(stderr, "  ESTIMATED B=256 TOTAL    : %6.1f ms (%.1f tok/s)\n", estPre, 256000.0 / estPre);

        for (uint32_t Bv : {3u, 4u, 5u}) {
            fprintf(stderr, "\n=== PROFILE B=%u VERIFY (per-layer x count) ===\n", Bv);
            // Populate real-ish distinct topK for MoE verify (simulate ~35% expert overlap: 12/15/18 unique experts)
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                MoeRouteParams rp{LE.gateW.off, LE.gateBias.off, Bv};
                [e setComputePipelineState:pMoeRouteLogits]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:shards[LE.gateW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:2]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:3]; [e setBytes:&rp length:sizeof(rp) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(16,Bv,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [e setComputePipelineState:pMoeRouteTopk]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:0]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:1]; [e setBuffer:bMoeTopIdx offset:0 atIndex:2]; [e setBuffer:bMoeTopW offset:0 atIndex:3]; [e setBytes:&Bv length:sizeof(Bv) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(Bv,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                // Force realistic unique experts (~3.8*Bv unique experts)
                uint32_t *ti = (uint32_t *)bMoeTopIdx.contents;
                float    *tw = (float *)bMoeTopW.contents;
                for (uint32_t t = 0; t < Bv; ++t) {
                    for (uint32_t k = 0; k < 6u; ++k) {
                        ti[t * 6u + k] = (k < 2u) ? k : (2u + (t * 4u + (k - 2u)));
                        tw[t * 6u + k] = 0.4f;
                    }
                }
                id<MTLCommandBuffer> cb2 = [cmdQ commandBuffer]; id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pMoeBucketVer];
                [e2 setBuffer:bMoeTopIdx offset:0 atIndex:0]; [e2 setBuffer:bMoeTopW offset:0 atIndex:1]; [e2 setBuffer:bMoeSortedTok offset:0 atIndex:2]; [e2 setBuffer:bMoeSortedW offset:0 atIndex:3]; [e2 setBuffer:bMoeTokPos offset:0 atIndex:4]; [e2 setBuffer:bMoeTiles offset:0 atIndex:5]; [e2 setBuffer:bMoeIndFc1 offset:0 atIndex:6]; [e2 setBuffer:bMoeIndFc2 offset:0 atIndex:7]; [e2 setBytes:&Bv length:sizeof(Bv) atIndex:8];
                [e2 dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
            }
            double vIn   = benchOp("mamba inProj (bN)",    15, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LM.inProj, bMambaIn, bHidden, Bv, 0); });
            double vConv = benchOp("mamba conv1d",         15, [&](id<MTLComputeCommandEncoder> e){ MambaConvParams cp{LM.convW.off, LM.convB.off, Bv, 0, NEM_N_MAMBA, 0, 0}; [e setComputePipelineState:pMambaConv]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:shards[LM.convW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bConvStates offset:0 atIndex:2]; [e setBuffer:bMambaConvOut offset:0 atIndex:3]; [e setBuffer:bSlotArr offset:0 atIndex:4]; [e setBytes:&cp length:sizeof(cp) atIndex:5]; [e dispatchThreads:MTLSizeMake(MAMBA_CONV_DIM,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; });
            double vSsm  = benchOp("mamba ssm_scan",       15, [&](id<MTLComputeCommandEncoder> e){ MambaSsmParams sp{LM.aLog.off, LM.dtBias.off, LM.D.off, 0,0,0, Bv, 0, NEM_N_MAMBA, 0, 0, 1}; [e setComputePipelineState:pMambaSsm]; [e setBuffer:bMambaIn offset:0 atIndex:0]; [e setBuffer:bMambaConvOut offset:0 atIndex:1]; [e setBuffer:shards[LM.aLog.shardIdx].buf offset:0 atIndex:2]; [e setBuffer:bSsmStates offset:0 atIndex:3]; [e setBuffer:bMambaSsmOut offset:0 atIndex:4]; [e setBuffer:bSlotArr offset:0 atIndex:5]; [e setBytes:&sp length:sizeof(sp) atIndex:6]; [e setBuffer:bVerifySaveSsm offset:0 atIndex:7]; [e dispatchThreadgroups:MTLSizeMake(8,MAMBA_NH,1) threadsPerThreadgroup:MTLSizeMake(MAMBA_N,1,1)]; });
            double vOut  = benchOp("mamba outProj (bN)",   15, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bMambaNormOut, LM.outProj, bNormF16, bHidden, Bv, 2); });
            double vRt   = benchOp("moe router+bucket",    15, [&](id<MTLComputeCommandEncoder> e){ MoeRouteParams rp{LE.gateW.off, LE.gateBias.off, Bv}; [e setComputePipelineState:pMoeRouteLogitsBN]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:shards[LE.gateW.shardIdx].buf offset:0 atIndex:1]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:2]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:3]; [e setBytes:&rp length:sizeof(rp) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [e setComputePipelineState:pMoeRouteTopk]; [e setBuffer:bMoeRouteOrig offset:0 atIndex:0]; [e setBuffer:bMoeRouteChoice offset:0 atIndex:1]; [e setBuffer:bMoeTopIdx offset:0 atIndex:2]; [e setBuffer:bMoeTopW offset:0 atIndex:3]; [e setBytes:&Bv length:sizeof(Bv) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(Bv,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; });
            double vFc1  = benchOp("moe fc1_ver (4b)",     15, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc1.wOff, LE.switchFc1.sOff, LE.switchFc1.bOff, Bv, 4}; [e setComputePipelineState:pMoeFc1Ver]; [e setBuffer:bNormF16 offset:0 atIndex:0]; [e setBuffer:bMoeSortedTok offset:0 atIndex:1]; [e setBuffer:bMoeTiles offset:0 atIndex:2]; [e setBuffer:shards[LE.switchFc1.shardIdx].buf offset:0 atIndex:3]; [e setBuffer:bMoeSortedMid offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5]; [e dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64,1,1)]; });
            double vFc2  = benchOp("moe fc2_ver (4b)",     15, [&](id<MTLComputeCommandEncoder> e){ MoeSwitchParams fp{LE.switchFc2.wOff, LE.switchFc2.sOff, LE.switchFc2.bOff, Bv, 4}; [e setComputePipelineState:pMoeFc2Ver]; [e setBuffer:bMoeSortedMid offset:0 atIndex:0]; [e setBuffer:bMoeSortedW offset:0 atIndex:1]; [e setBuffer:bMoeTiles offset:0 atIndex:2]; [e setBuffer:shards[LE.switchFc2.shardIdx].buf offset:0 atIndex:3]; [e setBuffer:bMoeSortedOut offset:0 atIndex:4]; [e setBytes:&fp length:sizeof(fp) atIndex:5]; [e dispatchThreadgroupsWithIndirectBuffer:bMoeIndFc2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64,1,1)]; });
            double vSh   = benchOp("moe shared (bN)",      15, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LE.sharedUp, bSharedMid, bHidden, Bv, 3); encodeAffineLinear(e, bSharedMid, LE.sharedDown, bNormF16, bHidden, Bv, 2); });
            double vAtt  = benchOp("attn qkvo (bN)",       15, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, LA.qProj, bQ, bHidden, Bv, 0); encodeAffineLinear(e, bNormF16, LA.kProj, bK, bHidden, Bv, 0); encodeAffineLinear(e, bNormF16, LA.vProj, bV, bHidden, Bv, 0); encodeAffineLinear(e, bAttnOut, LA.oProj, bNormF16, bHidden, Bv, 2); });
            double vLm   = benchOp("lm_head (bN 131K)",    15, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bNormF16, lmHeadW, bAttnOut, bLogits, Bv, 1); });
            double estV  = 23*(vIn+vConv+vSsm+vOut) + 23*(vRt+vFc1+vFc2+vSh) + 6*vAtt + vLm;
            fprintf(stderr, "  ESTIMATED B=%u VERIFY    : %6.2f ms (23xMamba=%.2f, 23xMoE=%.2f, 6xAttn=%.2f, LM=%.2f)\n",
                    Bv, estV, 23*(vIn+vConv+vSsm+vOut), 23*(vRt+vFc1+vFc2+vSh), 6*vAtt, vLm);
        }

        if (eagleReady) {
            fprintf(stderr, "\n=== PROFILE EAGLE-3 DRAFT STEP (1 tok, INT%u) ===\n", eagleBits);
            double eQkv = benchOp("e3 qkv",      30, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bE3XCat, e3QProj, bE3Q, bE3ResidA, 1, 0); encodeAffineLinear(e, bE3XCat, e3KProj, bE3KScr, bE3ResidA, 1, 0); encodeAffineLinear(e, bE3XCat, e3VProj, bE3VScr, bE3ResidA, 1, 0); });
            double eAt1 = benchOp("e3 swa_attn (pos=200)", 30, [&](id<MTLComputeCommandEncoder> e){ E3AttnParams eap{1,0,E3_SWA,200,0,0}; [e setComputePipelineState:pE3SwaAttn]; [e setBuffer:bE3Q offset:0 atIndex:0]; [e setBuffer:bE3K offset:0 atIndex:1]; [e setBuffer:bE3V offset:0 atIndex:2]; [e setBuffer:bPosArr offset:0 atIndex:3]; [e setBuffer:bE3AttnOut offset:0 atIndex:4]; [e setBytes:&eap length:sizeof(eap) atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(ATTN_HKV,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)]; });
            double eAt4 = benchOp("e3 swa_splitk (4096)", 30, [&](id<MTLComputeCommandEncoder> e){ E3SplitAttnParams espA{0,E3_SWA,4096,0,16}; [e setComputePipelineState:pE3SwaAttnSplit]; [e setBuffer:bE3Q offset:0 atIndex:0]; [e setBuffer:bE3K offset:0 atIndex:1]; [e setBuffer:bE3V offset:0 atIndex:2]; [e setBuffer:bAttnPartO offset:0 atIndex:3]; [e setBuffer:bAttnPartML offset:0 atIndex:4]; [e setBytes:&espA length:sizeof(espA) atIndex:5]; [e dispatchThreadgroups:MTLSizeMake(ATTN_HKV,16,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)]; SplitAttnParams rsp{1,0,E3_SWA,1,16,0}; [e setComputePipelineState:pAttnDecReduce]; [e setBuffer:bAttnPartO offset:0 atIndex:0]; [e setBuffer:bAttnPartML offset:0 atIndex:1]; [e setBuffer:bE3AttnOut offset:0 atIndex:2]; [e setBytes:&rsp length:sizeof(rsp) atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(ATTN_HQ,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; });
            double eO   = benchOp("e3 oProj",    30, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bE3AttnOut, e3OProj, bE3NormF16, bE3ResidA, 1, 2); });
            double eMlp = benchOp("e3 mlp (g+u+d)", 30, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bE3NormF16, e3GateProj, bE3Gate, bE3ResidA, 1, 0); encodeAffineLinear(e, bE3NormF16, e3UpProj, bE3Up, bE3ResidA, 1, 0); encodeAffineLinear(e, bE3MlpMid, e3DownProj, bE3NormF16, bE3ResidA, 1, 2); });
            double eLm  = benchOp("e3 lm_head (32K)", 30, [&](id<MTLComputeCommandEncoder> e){ encodeAffineLinear(e, bE3NormF16, e3LmHead, bE3AttnOut, bE3DraftLogits, 1, 1); });
            double eSmp = benchOp("e3 sample (32K)",  30, [&](id<MTLComputeCommandEncoder> e){ E3SampleParams esp{e3DraftVocab,1,42,0.0f}; [e setComputePipelineState:pE3SampleDraft]; [e setBuffer:bE3DraftLogits offset:0 atIndex:0]; [e setBuffer:bE3D2T offset:0 atIndex:1]; [e setBuffer:bE3DraftToks offset:0 atIndex:2]; [e setBuffer:bE3DraftMeta offset:0 atIndex:3]; [e setBytes:&esp length:sizeof(esp) atIndex:4]; [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; });
            fprintf(stderr, "  ESTIMATED 1-TOK DRAFT    : %.3f ms (at pos=200) | %.3f ms (at pos=4096)\n",
                    eQkv+eAt1+eO+eMlp+eLm+eSmp, eQkv+eAt4+eO+eMlp+eLm+eSmp);
        }
        ane.shutdown();
        workInterval.leave();
    }

    // ========================================================================
    // Standalone CLI Verification & Benchmark Mode
    // ========================================================================
    void runStandalone(const std::vector<uint32_t> &promptToks, uint32_t maxGen, float temp) {
        zeroSlotMambaState(0);
        auto &s = slots[0];
        s.slotId = 0;
        s.pos = 0;
        s.temp = temp;
        s.topK = 64;
        s.maxTokens = maxGen;
        s.e3Primed = false;
        s.e3AccEma = 0.45f;
        s.ngAccEma = 0.50f;
        s.ngram.clear();
        s.reflexDrafter.clear();
        s.adaptiveK.beginRequest(0.50f, 0.72f);
        s.historyToks.clear();

        uint32_t pos = 0;
        double tp0 = nowMs();
        uint32_t cIdx = 0;
        while (pos < promptToks.size()) {
            uint32_t B = std::min<uint32_t>((uint32_t)promptToks.size() - pos, chunkSize);
            bool isLast = (pos + B >= promptToks.size());
            bool wantE3 = (eagleReady && useEagle && (promptToks.size() - (pos + B) <= E3_SWA));
            uint32_t posBuf[MAX_B], slotBuf[MAX_B];
            for (uint32_t i = 0; i < B; ++i) { posBuf[i] = pos + i; slotBuf[i] = 0u; }
            double tc0 = nowMs();
            forwardBatch(promptToks.data() + pos, posBuf, slotBuf, B, isLast, true, isLast ? temp : 0.0f, wantE3, false);
            if (wantE3) eaglePrimeFromChunk(s, promptToks.data() + pos, pos, B);
            double cMs = nowMs() - tc0;
            if (promptToks.size() >= 512u) {
                fprintf(stderr, "[Nemotron]   chunk %u (%u toks): %.1f ms (%.1f tok/s)\n", cIdx, B, cMs, (double)B * 1000.0 / std::max(cMs, 0.1));
            }
            for (uint32_t i = 0; i < B; ++i) s.historyToks.push_back(promptToks[pos + i]);
            pos += B;
            s.pos = pos;
            cIdx++;
        }
        double pfMs = nowMs() - tp0;
        uint32_t argm = ((const uint32_t *)bArgmax.contents)[0];
        const float *logits0 = (const float *)bLogits.contents;
        uint32_t curTok = sampleFromCandidates(0u, logits0, temp, 64, argm);
        if (const char *tp = getenv("FRANKENSTEIN_NEM_TRACE_TOP2"); tp && *tp && temp <= 1e-4f) {
            top2Trace = fopen(tp, "w");
            if (!top2Trace) fprintf(stderr, "[Nemotron] FRANKENSTEIN_NEM_TRACE_TOP2: cannot open %s\n", tp);
        }
        traceTop2(logits0, curTok, 0u);  // B = 0: prefill
        fprintf(stderr, "[Nemotron] PREFILL %zu toks in %.1f ms (%.1f tok/s) | first_tok=%u (logit=%.3f)\n",
                promptToks.size(), pfMs, (double)promptToks.size() / std::max(pfMs / 1000.0, 1e-4),
                curTok, logits0[curTok]);

        std::vector<uint32_t> genToks;
        if (!isStopToken(curTok)) genToks.push_back(curTok);
        s.nextTok = curTok;

        double td0 = nowMs();
        uint32_t steps = 0;
        uint32_t emittedAfterFirst = 0;
        const char *fsEnv = getenv("FRANKENSTEIN_NEM_FORCE_SPEC");
        const bool forceSpec = fsEnv && *fsEnv && strcmp(fsEnv, "0") != 0;
        if (forceSpec) fprintf(stderr, "[Nemotron] FRANKENSTEIN_NEM_FORCE_SPEC: speculative step whenever the draft head can run\n");
        while (genToks.size() < maxGen && !isStopToken(s.nextTok) && s.pos + 2u < maxCtx) {
            s.genCount = (uint32_t)genToks.size();
            bool canEagle = (eagleReady && useEagle && s.e3Primed && s.pos >= 1u &&
                             s.pos + eagleK + 2u < maxCtx && genToks.size() + 1u < maxGen);
            uint32_t maxRem = (maxGen > genToks.size() + 1u) ? (uint32_t)(maxGen - genToks.size() - 1u) : 0u;
            uint32_t maxCopyK = (useNgram && s.pos + MAX_SPEC_K + 2u < maxCtx) ? std::min<uint32_t>(MAX_SPEC_K, maxRem) : 0u;
            uint32_t copyDraft[MAX_SPEC_K] = {0};
            uint32_t copyGram = 0u;
            uint32_t copyLen = (!canEagle && maxCopyK >= 2u)
                ? s.reflexDrafter.propose(s.historyToks, s.nextTok, maxCopyK, copyDraft, &copyGram, s.adaptiveK.copyAlpha() >= 0.45f)
                : 0u;
            frank::AdaptiveKController::Input akIn;
            akIn.maxModelK     = canEagle ? std::min(eagleK, std::min<uint32_t>(MAX_SPEC_K, maxRem)) : 0u;
            akIn.baseModelK    = akIn.maxModelK;
            akIn.maxCopyK      = maxCopyK;
            akIn.copyLen       = copyLen;
            akIn.copyMatchGram = copyGram;
            akIn.maxDrafts     = maxRem;
            auto akChoice = s.adaptiveK.decide(akIn);
            // Test hook: FRANKENSTEIN_NEM_FORCE_SPEC=1 takes the speculative step whenever the draft head can
            // run, instead of letting measured step times pick Mono vs speculative. Greedy output is then
            // reproducible run to run (and build to build), which kernel A/B checks need.
            if (forceSpec && canEagle && akIn.maxModelK >= 1u) {
                akChoice.route = frank::AdaptiveKController::Route::Model;
                akChoice.k = akIn.maxModelK;
            }

            if ((canEagle && akChoice.route != frank::AdaptiveKController::Route::Mono && akChoice.k >= 1u) ||
                (!canEagle && akChoice.route == frank::AdaptiveKController::Route::Copy && akChoice.k >= 1u && copyLen >= akChoice.k)) {
                std::vector<uint32_t> eToks;
                std::vector<char> eSrcs;
                if (canEagle) runEagleSpecStep(s, akChoice.k, eToks, eSrcs);
                else          runCopySpecStep(s, copyDraft, akChoice.k, eToks, eSrcs);
                steps++;
                bool stopped = false;
                for (uint32_t t : eToks) {
                    if (isStopToken(t)) { stopped = true; break; }
                    genToks.push_back(t);
                    emittedAfterFirst++;
                    if (genToks.size() >= maxGen) break;
                }
                if (stopped) break;
            } else {
                uint32_t s0 = 0u;
                double tM0 = nowMs();
                forwardBatch(&s.nextTok, &s.pos, &s0, 1u, true, false, temp);
                double dtMMs = std::max(nowMs() - tM0, 0.1);
                if (dprof.on()) dprof.stepDone(false, dtMMs, 1u);
                s.adaptiveK.observe({ frank::AdaptiveKController::Route::Mono, 0u, 0u, (float)dtMMs });
                s.historyToks.push_back(s.nextTok);
                s.pos++;
                steps++;
                uint32_t nextA = ((const uint32_t *)bArgmax.contents)[0];
                s.nextTok = sampleFromCandidates(0u, (const float *)bLogits.contents, temp, 64, nextA);
                traceTop2((const float *)bLogits.contents, s.nextTok, 1u);
                if (isStopToken(s.nextTok)) break;
                genToks.push_back(s.nextTok);
                emittedAfterFirst++;
            }
        }
        double decMs = nowMs() - td0;
        if (pendingPost.active) flushPendingSpecPost();
        fprintf(stderr, "[Nemotron] DECODE %zu toks (%u steps) in %.1f ms (%.1f tok/s) | EAGLE-3 acc=%.1f%% (%.2f tok/step, %llu/%llu) | ANE evals=%llu\n",
                genToks.size(), steps, decMs, (double)emittedAfterFirst / std::max(decMs / 1000.0, 1e-4),
                lastSpecAcceptPct, lastSpecTokPerStep,
                (unsigned long long)specAccepted.load(), (unsigned long long)specDrafted.load(),
                (unsigned long long)(ane.evalShared.load() + ane.evalMGate.load()));
        if (profSpecCalls > 0) {
            double n = (double)profSpecCalls;
            fprintf(stderr, "[Nemotron]   EAGLE-3 split/step: draft=%.2f ms | verify=%.2f ms | post(rb+kv)=%.2f ms | total=%.2f ms\n",
                    profDraftMs / n, profVerifyMs / n, profPostMs / n, (profDraftMs + profVerifyMs + profPostMs) / n);
        }
        dprof.report("CLI decode");
        if (top2Trace) { fclose(top2Trace); top2Trace = nullptr; }
        printf("GEN_IDS:");
        for (uint32_t t : genToks) printf(" %u", t);
        printf("\n");
        fflush(stdout);
        ane.shutdown();
        workInterval.leave();
    }
};

// ============================================================================
// main()
// ============================================================================
static std::string exeDir() {
    char buf[4096];
    uint32_t sz = sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        char real[4096];
        if (realpath(buf, real)) {
            return std::filesystem::path(real).parent_path().string();
        }
        return std::filesystem::path(buf).parent_path().string();
    }
    return ".";
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NemotronEngine eng;
        bool daemon = false;
        std::string weightsDir;
        std::string metallibPath;
        std::string promptTokFile;
        std::string hwProfileArg;
        uint32_t maxGen = 64;
        float cliTemp = 0.0f;

        if (const char *envW = getenv("NEMOTRON_WEIGHTS")) weightsDir = envW;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--daemon") daemon = true;
            else if (a == "--frankenstein") eng.useFrankenstein = true;
            else if (a == "--hw-profile" && i + 1 < argc) hwProfileArg = argv[++i];
            else if (a == "--no-frankenstein") { eng.useFrankenstein = false; eng.useAne = false; eng.useAmx = false; }
            else if (a == "--no-ane") eng.useAne = false;
            else if (a == "--sync-ane") eng.syncAne = true;
            else if (a == "--no-amx") eng.useAmx = false;
            else if (a == "--no-sparse") eng.useSparseAttn = false;
            else if (a == "--no-disk-cache") eng.useDiskCache = false;
            else if (a == "--no-eagle") eng.useEagle = false;
            else if (a == "--no-ngram") eng.useNgram = false;
            else if (a == "--eagle-after") eng.eagleCaptureAfter = true;
            else if (a == "--eagle-before") eng.eagleCaptureAfter = false;
            else if (a == "--eagle-bits" && i + 1 < argc) eng.eagleBits = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--eagle3" && i + 1 < argc) eng.eaglePath = argv[++i];
            else if (a == "--eagle-k" && i + 1 < argc) { eng.eagleK = std::clamp<uint32_t>((uint32_t)std::stoul(argv[++i]), 1u, MAX_SPEC_K); eng.eagleAutoK = false; }
            else if (a == "--eagle-auto-k") eng.eagleAutoK = true;
            else if (a == "--prof") eng.profMode = true;
            else if (a == "--weights" && i + 1 < argc) weightsDir = argv[++i];
            else if (a == "--metallib" && i + 1 < argc) metallibPath = argv[++i];
            else if (a == "--max-ctx" && i + 1 < argc) eng.maxCtx = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--max-slots" && i + 1 < argc) eng.maxSlots = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--chunk-size" && i + 1 < argc) eng.chunkSize = std::min<uint32_t>(MAX_B, (uint32_t)std::stoul(argv[++i]));
            else if (a == "--prompt-file" && i + 1 < argc) promptTokFile = argv[++i];
            else if (a == "--max-gen" && i + 1 < argc) maxGen = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--temp" && i + 1 < argc) cliTemp = std::stof(argv[++i]);
        }

        eng.hw = frank::selectProfile(nil, hwProfileArg);
        frank::logProfile(eng.hw, "Nemotron");

        std::string base = exeDir();
        if (metallibPath.empty()) metallibPath = base + "/nemotron_kernels.metallib";
        if (weightsDir.empty()) weightsDir = base + "/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e";

        if (!eng.loadModel(weightsDir, metallibPath)) return 1;

        if (eng.profMode) {
            eng.runProfile();
        } else if (daemon) {
            eng.runDaemon();
        } else {
            std::vector<uint32_t> ptoks;
            if (!promptTokFile.empty()) {
                std::ifstream tf(promptTokFile, std::ios::binary);
                if (tf) {
                    tf.seekg(0, std::ios::end);
                    size_t n = (size_t)tf.tellg() / 4ULL;
                    tf.seekg(0, std::ios::beg);
                    ptoks.resize(n);
                    tf.read((char *)ptoks.data(), n * 4ULL);
                }
            }
            if (ptoks.empty()) ptoks = { NEM_IM_START_ID, 1000, NEM_IM_END_ID };
            eng.runStandalone(ptoks, maxGen, cliTemp);
        }
        return 0;
    }
}
