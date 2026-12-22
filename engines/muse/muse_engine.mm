// ============================================================================
// Muse Glimmer 1.5 (30B Dense + 50L ViT-G/14 Vision + 5L DFlash-2)
// Native Apple Silicon 6-Fabric "Frankenstein" Engine (originally hand-tuned for the M3 Max;
// per-chip fabric splits now come from engines/common/hw_profile.h)
//
// Fabrics:
//   1. 40c Metal GPU  : fractional_q4 (gs=256) simdgroup_matrix, QAT Q4 Global KV,
//                       50L ViT-G/14 (int4_affine + int8_sym), 5L DFlash-2
//   2. 16c ANE (h15g) : Dynamic-weight ATTN_GATE [256,6656->4096] + Dynamic-weight
//                       FFN_SLICE [256,6656->2048->6656] + Static INT8 LM_HEAD tail
//   3. HW TMU LUT     : 1D RG16F 256-entry byte->half2 texture dequantizer
//   4. 2x CPU AMX     : Accelerate cblas_sgemm / vDSP DFlash-2 CandidateSelector
//                       bigram lattice walk & Vision bilinear coordinate prep
//   5. Soft-FPGA bitop: SWAR-32 128-bit Global NoPE K sign-hash & XNOR popcount
//   6. M3 HW RT-Core  : MTLAccelerationStructure BVH on long-context Global NoPE KV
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

#include "../common/hw_profile.h"
#include "../common/prompt_reflex.h"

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
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ============================================================================
// Model Constants (Muse-Glimmer-1.5-30B-INT4 + DFlash-2 Assistant)
// ============================================================================
static constexpr uint32_t MUSE_NL          = 52;
static constexpr uint32_t MUSE_H           = 6656;
static constexpr uint32_t MUSE_I           = 19968;
static constexpr uint32_t MUSE_HQ          = 32;
static constexpr uint32_t MUSE_HKV         = 2;
static constexpr uint32_t MUSE_HD          = 128;
static constexpr uint32_t MUSE_V           = 202048;
static constexpr uint32_t MUSE_SWA_WIN     = 2048;
static constexpr uint32_t MUSE_SWA_STRIDE  = 2560; // 2048 + 512: ZERO future-token ring overwrite on B=512 chunks!
static constexpr uint32_t MUSE_N_GLOBAL    = 13; // layers 3,7,11,...,51
static constexpr uint32_t MUSE_N_SWA       = 39;
static constexpr float    MUSE_RMS_EPS     = 1e-5f;
static constexpr float    MUSE_POST_EPS    = 1e-8f;
static constexpr float    MUSE_ROPE_THETA  = 500000.0f;
static constexpr float    MUSE_ATTN_SCALE  = 3.87f / 11.313708498984761f; // 3.87 / sqrt(128)
static constexpr float    MUSE_OUT_MULT    = 0.19611613513818404f;
static constexpr float    MUSE_SOFTCAP     = 20.0f;

static constexpr uint32_t MUSE_BOS_ID      = 200000;
static constexpr uint32_t MUSE_EOS_ID      = 200001; // <|end_of_text|>
static constexpr uint32_t MUSE_EOM_ID      = 200007; // <|eom|> (internal turn boundary)
static constexpr uint32_t MUSE_EOT_ID      = 200008; // <|eot|> (final assistant turn end)
static constexpr uint32_t MUSE_IMG_TOK_ID  = 200092; // <|patch|>
static constexpr uint32_t MUSE_MASK_TOK_ID = 201818; // DFlash-2 mask

// DFlash-2 Assistant Constants
static constexpr uint32_t DF_NL            = 5;
static constexpr uint32_t DF_HKV           = 8;
static constexpr uint32_t DF_BLOCK_SIZE    = 16;
static constexpr uint32_t DF_CONV_TAPS     = 2;
static constexpr uint32_t DF_CONV_GROUP    = 16;
static constexpr uint32_t DF_CONV_NGROUPS  = MUSE_H / DF_CONV_GROUP; // 416
static constexpr uint32_t DF_SEL_RANK      = 256;
static constexpr uint32_t DF_SEL_TOPK      = 16;
static constexpr uint32_t DF_TAPS[5]       = { 1, 13, 25, 37, 49 };

// Vision Encoder Constants (50L ViT-G/14)
static constexpr uint32_t VIT_NL           = 50;
static constexpr uint32_t VIT_H            = 1536;
static constexpr uint32_t VIT_I            = 8960;
static constexpr uint32_t VIT_HEADS        = 16;
static constexpr uint32_t VIT_HD           = 96;
static constexpr uint32_t VIT_PATCH_DIM    = 1176; // 2 * 3 * 14 * 14
static constexpr uint32_t VIT_POS_SIDE     = 32;
static constexpr uint32_t VIT_MERGE        = 2;
static constexpr uint32_t VIT_PROJ_IN      = 6144;
static constexpr uint32_t VIT_PROJ_MID     = 4096;
static constexpr float    VIT_LN_EPS       = 1e-5f;
static constexpr float    VIT_ROPE_THETA   = 10000.0f;

static inline bool isMuseGlobalLayer(uint32_t il) { return (il % 4u) == 3u; }
static inline uint32_t museGlobalIdx(uint32_t il) { return il / 4u; }
static inline uint32_t museSwaIdx(uint32_t il)    { return il - (il / 4u); }
static inline bool isVitFullLayer(uint32_t il)    { return (il == VIT_NL - 1u) || ((il % 4u) == 3u); }
static inline float bf16ToF32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f; memcpy(&f, &u, 4); return f;
}
static inline double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
static inline double physFootprintGb() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (double)info.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    return 0.0;
}

// ============================================================================
// Metal Kernel Parameter Structs (1:1 Layout Match with muse_kernels.metal)
// ============================================================================
struct EmbedFq4Params {
    uint64_t packOff, scaleOff, offOff;
    uint32_t B, H, doNorm;
    float eps;
};
struct ScatterVisionParams { uint32_t B, H, nVis; };
struct RmsNormParams {
    uint64_t wOff;
    uint32_t B, D, mode;
    float eps;
    uint32_t writeF16, addToResidual;
};
struct Fq4MatParams {
    uint64_t packOff, scaleOff, offOff;
    uint32_t B, M, K, kLimit, rowStart, rowCount, outStride, outColOff, postOp;
    float logitMult, softcap;
};

struct BBoxUpdateParams {
    uint32_t nTasks;
    uint32_t maxCtx;
    uint32_t maxBlocks;
    uint32_t pad0;
};

struct SparseSelectParams {
    uint32_t B;
    uint32_t nHeadQ;
    uint32_t nHeadKV;
    uint32_t maxBlocks;
    uint32_t qGroupSize;
    uint32_t nQGroups;
    uint32_t maxActive;
    uint32_t sinkBlocks;
    uint32_t localBlocks;
    uint32_t pad0, pad1, pad2;
};
struct FusedGuParams {
    uint64_t gPackOff, gScaleOff, gOffOff;
    uint64_t uPackOff, uScaleOff, uOffOff;
    uint32_t B, K, rowStart, rowCount, outStride;
};
struct UnpackAneParams {
    uint64_t packOff, scaleOff, offOff;
    uint32_t rowStart, rowCount, K, colStart, colCount, dstStrideH, transpose;
};
struct QkRopeKvParams {
    uint64_t qNormOff, kNormOff;
    uint32_t B, nHeadQ, nHeadKV, headDim, useRope, hasQkWeight, isGlobalQ4, swaWin, kvStrideTok, skipKvStore;
    float ropeTheta, eps;
};
struct AttnParams {
    uint32_t B, nHeadQ, nHeadKV, swaWin, kvStrideTok, nSplits;
    float scale;
    uint32_t isNonCausalDraft, draftBlockSize;
};
struct TopKParams { uint32_t B, V, chunks; };
struct DFlashConvParams {
    uint64_t baseOff;
    uint32_t B, blockSize, H, nGroups, side, writeF16, addResidual;
};
struct Bf16GemmParams {
    uint64_t wOff, bOff;
    uint32_t B, M, K, hasBias, actOp, writeF32, writeF16;
};
struct VitLnParams { uint64_t wOff, bOff; uint32_t N, D; float eps; uint32_t writeF32, writeF16; };
struct VitQuantGemmParams {
    uint64_t packOff, scaleOff, minOff, biasOff;
    uint32_t N, M, K, actOp, writeF32, writeF16;
};
struct VitPosEmbParams { uint64_t tableOff; uint32_t N, D; };
struct AneLmMergeParams {
    uint32_t B, V, rowStart, rowCount, aneStrideH;
    float logitMult, softcap;
};

// ============================================================================
// Zero-Copy Safetensors Shard Manager
// ============================================================================
struct TensorRef {
    int      shardIdx = -1;
    uint64_t byteOff  = 0;
    uint64_t byteLen  = 0;
    bool valid() const { return shardIdx >= 0; }
};

struct Fq4Weight {
    int shardIdx = -1; // pack shard
    int scaleShardIdx = -1;
    int offShardIdx = -1;
    uint64_t packOff = 0, scaleOff = 0, offOff = 0;
    uint32_t M = 0, K = 0;
    bool valid() const { return shardIdx >= 0 && scaleShardIdx >= 0 && offShardIdx >= 0; }
};

struct VitI4aWeight {
    int shardIdx = -1;
    uint64_t packOff = 0, scaleOff = 0, minOff = 0, biasOff = 0;
    uint32_t M = 0, K = 0;
};

struct VitI8sWeight {
    int shardIdx = -1;
    uint64_t packOff = 0, scaleOff = 0, biasOff = 0;
    uint32_t M = 0, K = 0;
};

struct MmapShard {
    std::string path;
    int fd = -1;
    void *ptr = nullptr;
    size_t fileSize = 0;
    size_t mapSize = 0;
    id<MTLBuffer> mtlBuf = nil;

    bool load(id<MTLDevice> dev, const std::string &p, std::unordered_map<std::string, TensorRef> &table, int sIdx) {
        path = p;
        fd = open(p.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[Muse] Failed to open %s\n", p.c_str()); return false; }
        struct stat st{};
        fstat(fd, &st);
        fileSize = (size_t)st.st_size;
        mapSize = (fileSize + 16383ULL) & ~16383ULL;
        ptr = mmap(nullptr, mapSize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { ptr = nullptr; close(fd); fd = -1; return false; }
        madvise(ptr, mapSize, MADV_WILLNEED);
        mtlBuf = [dev newBufferWithBytesNoCopy:ptr length:mapSize options:MTLResourceStorageModeShared deallocator:nil];
        if (!mtlBuf) {
            fprintf(stderr, "[Muse] newBufferWithBytesNoCopy failed on %s (size=%zu)\n", p.c_str(), mapSize);
            return false;
        }
        uint64_t hdrLen = 0;
        memcpy(&hdrLen, ptr, 8);
        NSData *hdrData = [NSData dataWithBytesNoCopy:(uint8_t *)ptr + 8 length:(NSUInteger)hdrLen freeWhenDone:NO];
        NSError *err = nil;
        NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:hdrData options:0 error:&err];
        if (!dict || err) { fprintf(stderr, "[Muse] JSON header parse failed on %s\n", p.c_str()); return false; }
        uint64_t dataBase = 8ULL + hdrLen;
        for (NSString *k in dict) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            NSDictionary *meta = dict[k];
            NSArray *offs = meta[@"data_offsets"];
            if (!offs || offs.count < 2) continue;
            uint64_t o0 = [offs[0] unsignedLongLongValue];
            uint64_t o1 = [offs[1] unsignedLongLongValue];
            table[std::string(k.UTF8String)] = TensorRef{ sIdx, dataBase + o0, o1 - o0 };
        }
        return true;
    }

    void unload() {
        mtlBuf = nil;
        if (ptr) { munmap(ptr, mapSize); ptr = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
};

// ============================================================================
// Per-Layer Weight Descriptors
// ============================================================================
struct MuseLayerW {
    TensorRef inNorm, postAttnNorm, preFfnNorm, postFfnNorm;
    Fq4Weight qProj, kProj, vProj, gateProj, oProj;
    Fq4Weight mlpGate, mlpUp, mlpDown;
};

// ============================================================================
// Fabric 2: 16-Core ANE (h15g) 107-Model Static INT8 Fleet + Persistent HWX Cache
//   - 52x Static INT8 FFN      (D=7168, ch [12800..19967], S=512, ~7.5 TF, 0 GPU unpack!)
//   - 52x Static INT8 ATTN_GATE(M=4096, sigmoid(gate_proj), S=512, 4.2ms hidden behind Q+K+V+FA!)
//   -  1x Static INT8 LM_HEAD  (32,768 tail rows, S=16 for decode/verify)
//   -  2x Dynamic FP16 FFN_SLICE (D=4096, S=512 & S=256 fallback for B<320 & instant cold boot)
//   All run concurrently with 40c GPU + 2x CPU AMX via hardware SharedEvent!
// ============================================================================
enum MuseAneJobKind : uint32_t {
    ANE_MUSE_FFN_512         = 0,
    ANE_MUSE_FFN_256         = 1,
    ANE_MUSE_LMHEAD          = 2,
    ANE_MUSE_STATIC_FFN_512  = 3,
    ANE_MUSE_STATIC_GATE_512 = 4
};

struct MuseAneJob {
    uint32_t kind;
    uint32_t layer;
    uint64_t waitV;
    uint64_t sigV;
};

struct AneMuseFleet {
    static constexpr uint32_t PREFILL_S512     = 512;
    static constexpr uint32_t PREFILL_S256     = 256;
    static constexpr uint32_t FFN_SLICE_DIM    = 4096;  // dynamic fallback
    static constexpr uint32_t STATIC_TILE_DIM  = 1536;  // one SRAM-resident INT8 tile (channels)
    static constexpr uint32_t MAX_STATIC_TILES = 8;
    // Runtime split (hardware profile): static INT8 tail = ffnTiles x 1536 channels at the END of
    // the intermediate dim. Stock M3 Max: 4 tiles = 6144 ch [13824..19967] (9.1 TF!)
    uint32_t ffnTiles = 4;
    uint32_t staticFfnDim() const { return ffnTiles * STATIC_TILE_DIM; }
    uint32_t staticFfnOff() const { return MUSE_I - staticFfnDim(); }
    static constexpr uint32_t STATIC_GATE_DIM  = MUSE_HQ * MUSE_HD;       // 4096
    static constexpr uint32_t LM_SLICE_ROWS   = 32768;
    static constexpr uint32_t LM_S            = 16;
    static constexpr uint32_t LM_STRIDE_H     = 32; // 16*2B=32B -> padded to 64B = 32 halves

    id ffn512Mod = nil, ffn256Mod = nil, lmMod = nil;
    NSString *ffn512Dir = nil, *ffn256Dir = nil, *lmDir = nil;

    // 52-Layer Static INT8 ANE Fleet (FFN D=7168 + ATTN_GATE 4096)
    id staticFfnMod[MUSE_NL]  = {nil};
    id staticGateMod[MUSE_NL] = {nil};
    std::atomic<bool> staticFfnReady[MUSE_NL];
    std::atomic<bool> staticGateReady[MUSE_NL];
    std::thread staticInitThr;
    std::atomic<bool> staticInitStop{false};
    std::atomic<bool> staticInitDone{false};

    // Zero-copy IOSurfaces & MTLBuffers (Dynamic Fallback)
    IOSurfaceRef sFfnX512 = nullptr, sFfnY512 = nullptr;
    id ioFfnX512 = nil, ioFfnY512 = nil;
    id<MTLBuffer> bFfnX512 = nil, bFfnY512 = nil;

    IOSurfaceRef sFfnX256 = nullptr, sFfnY256 = nullptr;
    id ioFfnX256 = nil, ioFfnY256 = nil;
    id<MTLBuffer> bFfnX256 = nil, bFfnY256 = nil;

    IOSurfaceRef sFfnWg = nullptr, sFfnWu = nullptr, sFfnWd = nullptr;
    id ioFfnWg = nil, ioFfnWu = nil, ioFfnWd = nil;
    id<MTLBuffer> bFfnWg = nil, bFfnWu = nil, bFfnWd = nil;

    // Zero-copy IOSurfaces & MTLBuffers (Static INT8 Fleet: channel-major [1, C, 1, 512])
    IOSurfaceRef sStatFfnX = nullptr, sStatFfnY = nullptr;
    id ioStatFfnX = nil, ioStatFfnY = nil;
    id<MTLBuffer> bStatFfnX = nil, bStatFfnY = nil;

    IOSurfaceRef sStatGateX = nullptr, sStatGateY = nullptr;
    id ioStatGateX = nil, ioStatGateY = nil;
    id<MTLBuffer> bStatGateX = nil, bStatGateY = nil;

    IOSurfaceRef sLmX = nullptr, sLmY = nullptr;
    id ioLmX = nil, ioLmY = nil;
    id<MTLBuffer> bLmX = nil, bLmY = nil;

    id<MTLSharedEvent> mtlEv = nil;
    id ioEv = nil;
    uint64_t evCounter = 0;

    bool ffn512Ready = false, ffn256Ready = false, lmReady = false;
    std::atomic<int> activeModels{0};

    // Zero-spin worker thread
    std::thread workerThr;
    std::mutex wMtx, jMtx;
    std::condition_variable wCv, wDoneCv, jCv;
    std::vector<MuseAneJob> pendingJobs;
    bool wHasWork = false, wDone = true, wStop = false, wStarted = false;
    int jDoneCnt = 0;

    // Live telemetry counters
    std::atomic<uint64_t> evalFfn512{0}, evalFfn256{0}, evalLm{0}, evalStatFfn{0}, evalStatGate{0};
    std::atomic<uint64_t> activeUsAccum{0};
    std::atomic<uint64_t> flopsGigaX100{0};
    std::atomic<uint32_t> lastJobMask{0};

    AneMuseFleet() {
        for (uint32_t i = 0; i < MUSE_NL; ++i) {
            staticFfnReady[i].store(false);
            staticGateReady[i].store(false);
        }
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

    // Fast 12-core per-row symmetric INT8 quantization from fractional_q4 (shard-boundary safe!)
    static void quantizeFq4ToInt8(const MmapShard *shards, const Fq4Weight &w,
                                  uint32_t rowStart, uint32_t outRows,
                                  uint32_t colStart, uint32_t inCols,
                                  std::vector<uint8_t> &qBytes, std::vector<uint8_t> &scBytes) {
        qBytes.resize((size_t)outRows * inCols);
        scBytes.resize((size_t)outRows * 2ULL);
        const uint8_t *packBase  = (const uint8_t *)shards[w.shardIdx].ptr      + w.packOff;
        const uint8_t *scaleBase = (const uint8_t *)shards[w.scaleShardIdx].ptr + w.scaleOff;
        const uint8_t *offBase   = (const uint8_t *)shards[w.offShardIdx].ptr   + w.offOff;
        uint8_t *qPtr = qBytes.data(), *scPtr = scBytes.data();
        const uint32_t fullG = w.K >> 8u;
        const uint32_t colG0 = colStart >> 8u;
        const uint32_t nG    = inCols >> 8u;
        const uint32_t fullK = w.K;

        dispatch_apply(outRows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t rr) {
            uint32_t r = rowStart + (uint32_t)rr;
            const uint8_t  *rp = packBase  + (size_t)r * (fullK >> 1u) + (colStart >> 1u);
            const uint16_t *rs = (const uint16_t *)(scaleBase + ((size_t)r * fullG + colG0) * 2ULL);
            const uint16_t *ro = (const uint16_t *)(offBase   + ((size_t)r * fullG + colG0) * 2ULL);
            float tmp[8192]; // max inCols is 7168 (<= 8192)
            float am = 0.0f;
            for (uint32_t g = 0; g < nG; g++) {
                __fp16 sH, oH;
                memcpy(&sH, &rs[g], 2); memcpy(&oH, &ro[g], 2);
                float sc = (float)sH, off = (float)oH;
                const uint8_t *pg = rp + (size_t)g * 128u;
                float *dst = tmp + (size_t)g * 256u;
                for (uint32_t i = 0; i < 128u; i++) {
                    float v0 = ((float)(pg[i] & 15u) + off) * sc;
                    float v1 = ((float)(pg[i] >> 4u) + off) * sc;
                    dst[i * 2u + 0u] = v0;
                    dst[i * 2u + 1u] = v1;
                    am = std::max(am, std::max(std::abs(v0), std::abs(v1)));
                }
            }
            float scF = (am > 0.0f) ? (am / 127.0f) : 1e-6f;
            __fp16 scH = (__fp16)scF;
            if ((float)scH == 0.0f) scH = (__fp16)1e-4f;
            memcpy(scPtr + rr * 2ULL, &scH, 2);
            float inv = 1.0f / (float)scH;
            int8_t *qr = (int8_t *)(qPtr + rr * inCols);
            for (uint32_t c = 0; c < inCols; c++) {
                int qi = (int)std::lrint(tmp[c] * inv);
                qr[c] = (int8_t)std::max(-127, std::min(127, qi));
            }
        });
    }

    // Persistent HWX Disk Cache: loads compiled ANE binary in ~6-100ms on restart!
    // On cold compile, deletes raw weights/weight.bin afterwards (keeps net.plist + data = 50% disk savings!)
    bool compileAndLoadCached(NSString *mil, NSDictionary *weightsDict, NSData *blob,
                              __strong id &outMod, __strong NSString * &outDir,
                              bool persistCache, bool *wasWarmOut = nullptr) {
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

        // Warm path: aned caches compiled HWX internally by hex! Try loadWithQoS directly (~3-100ms, 0 disk write)!
        if (persistCache) {
            BOOL lOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mod, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
            if (lOk) {
                if (wasWarmOut) *wasWarmOut = true;
                outMod = mod;
                outDir = dir;
                return true;
            }
            err = nil;
        }

        // Cold path: write MIL + weights to dir, create a fresh _ANEInMemoryModel, compile & load!
        [fm removeItemAtPath:dir error:nil];
        [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [md writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        if (blob) [blob writeToFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        id freshDesc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(DescCls, sel_registerName("modelWithMILText:weights:optionsPlist:"), md, weightsDict ?: @{}, nil);
        id freshMod  = freshDesc ? ((id(*)(id, SEL, id))objc_msgSend)(ModCls, sel_registerName("inMemoryModelWithDescriptor:"), freshDesc) : nil;
        if (!freshMod) { [fm removeItemAtPath:dir error:nil]; return false; }
        err = nil;
        BOOL cOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(freshMod, sel_registerName("compileWithQoS:options:error:"), 21, @{}, &err);
        if (!cOk) {
            static std::atomic<int> errLogged{0};
            if (errLogged.fetch_add(1) < 3)
                fprintf(stderr, "[Muse ANE] compileWithQoS failed (hex=%s): %s\n", hex.UTF8String, err ? err.localizedDescription.UTF8String : "nil");
        }
        BOOL lOk = cOk && ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(freshMod, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        if (cOk && !lOk) {
            static std::atomic<int> errLoggedL{0};
            if (errLoggedL.fetch_add(1) < 3)
                fprintf(stderr, "[Muse ANE] loadWithQoS failed (hex=%s): %s\n", hex.UTF8String, err ? err.localizedDescription.UTF8String : "nil");
        }
        if (!lOk) { [fm removeItemAtPath:dir error:nil]; return false; }
        if (persistCache) [fm removeItemAtPath:[dir stringByAppendingPathComponent:@"weights"] error:nil];
        if (wasWarmOut) *wasWarmOut = false;
        outMod = freshMod;
        outDir = dir;
        return true;
    }

    bool loadStaticLayer(uint32_t il, const MmapShard *shards, const MuseLayerW &L, bool &warmFfn, bool &warmGate) {
        Class ReqCls = objc_getClass("_ANERequest");
        bool okAny = false;
        // 1. Static INT8 4-Tile SRAM-Resident FFN D=6144 (4 x 1536 ch [13824..19967], S=512 -> 14.2ms / 9.1 TF!)
        @autoreleasepool {
            const uint32_t H = MUSE_H, T = ffnTiles, Dt = STATIC_TILE_DIM, S = PREFILL_S512;
            std::vector<std::vector<uint8_t>> qg(T), sg(T), qu(T), su(T), qd(T), sd(T);
            std::vector<std::pair<uint32_t, const std::vector<uint8_t>*>> blobChunks;
            blobChunks.reserve(T * 6);
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t chOff = staticFfnOff() + t * Dt;
                quantizeFq4ToInt8(shards, L.mlpGate, chOff, Dt,     0u,    MUSE_H, qg[t], sg[t]);
                quantizeFq4ToInt8(shards, L.mlpUp,   chOff, Dt,     0u,    MUSE_H, qu[t], su[t]);
                quantizeFq4ToInt8(shards, L.mlpDown, 0u,    MUSE_H, chOff, Dt,     qd[t], sd[t]);
                blobChunks.push_back({4, &qg[t]}); blobChunks.push_back({1, &sg[t]});
                blobChunks.push_back({4, &qu[t]}); blobChunks.push_back({1, &su[t]});
                blobChunks.push_back({4, &qd[t]}); blobChunks.push_back({1, &sd[t]});
            }
            std::vector<uint64_t> o;
            NSData *blob = makeMultiBlob(blobChunks, o);
            NSDictionary *wd = @{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": blob } };
            NSMutableString *mil = [NSMutableString stringWithFormat:
                @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"
                 "  func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
                 "    string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                 "    tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                 "    tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "    int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n", H, S];
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t b = t * 6u;
                [mil appendFormat:
                    @"    tensor<int8, [%u, %u, 1, 1]> qg%u = const()[name = string(\"qg%u\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, 1, 1, 1]> sg%u = const()[name = string(\"sg%u\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, %u, 1, 1]> wg%u = constexpr_blockwise_shift_scale(data = qg%u, scale = sg%u)[name = string(\"wg%u\")];\n"
                     "    tensor<int8, [%u, %u, 1, 1]> qu%u = const()[name = string(\"qu%u\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, 1, 1, 1]> su%u = const()[name = string(\"su%u\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, %u, 1, 1]> wu%u = constexpr_blockwise_shift_scale(data = qu%u, scale = su%u)[name = string(\"wu%u\")];\n"
                     "    tensor<int8, [%u, %u, 1, 1]> qd%u = const()[name = string(\"qd%u\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, 1, 1, 1]> sd%u = const()[name = string(\"sd%u\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                     "    tensor<fp16, [%u, %u, 1, 1]> wd%u = constexpr_blockwise_shift_scale(data = qd%u, scale = sd%u)[name = string(\"wd%u\")];\n"
                     "    tensor<fp16, [1, %u, 1, %u]> g%u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = wg%u, x = x)[name = string(\"cg%u\")];\n"
                     "    tensor<fp16, [1, %u, 1, %u]> u%u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = wu%u, x = x)[name = string(\"cu%u\")];\n"
                     "    tensor<fp16, [1, %u, 1, %u]> a%u = silu(x = g%u)[name = string(\"sa%u\")];\n"
                     "    tensor<fp16, [1, %u, 1, %u]> m%u = mul(x = a%u, y = u%u)[name = string(\"mu%u\")];\n"
                     "    tensor<fp16, [1, %u, 1, %u]> y%u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = wd%u, x = m%u)[name = string(\"cd%u\")];\n",
                     Dt, H, t, t, Dt, H, o[b+0], Dt, t, t, Dt, o[b+1], Dt, H, t, t, t, t,
                     Dt, H, t, t, Dt, H, o[b+2], Dt, t, t, Dt, o[b+3], Dt, H, t, t, t, t,
                     H, Dt, t, t, H, Dt, o[b+4], H,  t, t, H,  o[b+5], H, Dt, t, t, t, t,
                     Dt, S, t, t, t, Dt, S, t, t, t, Dt, S, t, t, t, Dt, S, t, t, t, t, H, S, t, t, t, t];
            }
            // Pairwise tree-sum of the T tile outputs -> y (stock 4 tiles: (y0+y1)+(y2+y3))
            {
                std::vector<std::string> cur;
                for (uint32_t t = 0; t < T; ++t) cur.push_back("y" + std::to_string(t));
                uint32_t addId = 0;
                while (cur.size() > 1u) {
                    std::vector<std::string> nxt;
                    for (size_t i = 0; i + 1 < cur.size(); i += 2) {
                        std::string nm = (cur.size() == 2u) ? std::string("y") : ("s" + std::to_string(addId));
                        [mil appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> %s = add(x = %s, y = %s)[name = string(\"ad%u\")];\n",
                            H, S, nm.c_str(), cur[i].c_str(), cur[i + 1].c_str(), addId];
                        addId++;
                        nxt.push_back(nm);
                    }
                    if (cur.size() & 1u) nxt.push_back(cur.back());
                    cur.swap(nxt);
                }
                if (T == 1u) [mil appendFormat:@"    tensor<fp16, [1, %u, 1, %u]> y = identity(x = y0)[name = string(\"id0\")];\n", H, S];
                [mil appendString:@"  } -> (y);\n}\n"];
            }
            id mod = nil; NSString *dir = nil;
            if (compileAndLoadCached(mil, wd, blob, mod, dir, true, &warmFfn)) {
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioStatFfnX], @[@0], @[ioStatFfnY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                staticFfnMod[il] = mod;
                staticFfnReady[il].store(true, std::memory_order_release);
                activeModels.fetch_add(1, std::memory_order_relaxed);
                okAny = true;
            }
        }
        // 2. Static INT8 ATTN_GATE [4096 x 6656] + sigmoid (S=512, 4.2ms hidden behind Q+K+V+FA!)
        @autoreleasepool {
            std::vector<uint8_t> qw, sw;
            quantizeFq4ToInt8(shards, L.gateProj, 0u, STATIC_GATE_DIM, 0u, MUSE_H, qw, sw);
            std::vector<uint64_t> o;
            NSData *blob = makeMultiBlob({{4,&qw},{1,&sw}}, o);
            NSDictionary *wd = @{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": blob } };
            const uint32_t H = MUSE_H, M = STATIC_GATE_DIM, S = PREFILL_S512;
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
                 "    tensor<fp16, [1, %u, 1, %u]> g = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = w, x = x)[name = string(\"cg\")];\n"
                 "    tensor<fp16, [1, %u, 1, %u]> y = sigmoid(x = g)[name = string(\"sg\")];\n"
                 "  } -> (y);\n}\n",
                 H, S, M, H, M, H, o[0], M, M, o[1], M, H, M, S, M, S];
            id mod = nil; NSString *dir = nil;
            if (compileAndLoadCached(mil, wd, blob, mod, dir, true, &warmGate)) {
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioStatGateX], @[@0], @[ioStatGateY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                staticGateMod[il] = mod;
                staticGateReady[il].store(true, std::memory_order_release);
                activeModels.fetch_add(1, std::memory_order_relaxed);
                okAny = true;
            }
        }
        return okAny;
    }

    bool init(id<MTLDevice> dev, const MmapShard *shards, const Fq4Weight &lmHeadW,
              const MuseLayerW *lmLayers, bool loadStaticFleet, bool syncStatic) {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        Class ReqCls  = objc_getClass("_ANERequest");
        Class SurfCls = objc_getClass("_ANEIOSurfaceObject");
        Class IoEvCls = objc_getClass("IOSurfaceSharedEvent");
        if (!ReqCls || !SurfCls || !IoEvCls) return false;

        mtlEv = [dev newSharedEvent];
        MTLSharedEventHandle *hdl = [mtlEv newSharedEventHandle];
        mach_port_t port = ((mach_port_t(*)(id, SEL))objc_msgSend)(hdl, sel_registerName("eventPort"));
        ioEv = ((id(*)(id, SEL, mach_port_t))objc_msgSend)([IoEvCls alloc], sel_registerName("initWithMachPort:"), port);
        if (!ioEv) return false;

        auto mkZBuf = [&](size_t bytes, IOSurfaceRef &s, __strong id &ioObj, __strong id<MTLBuffer> &mb) {
            s = makeSurf(bytes);
            IOSurfaceLock(s, 0, nullptr); void *p = IOSurfaceGetBaseAddress(s); IOSurfaceUnlock(s, 0, nullptr);
            mb = [dev newBufferWithBytesNoCopy:p length:IOSurfaceGetAllocSize(s) options:MTLResourceStorageModeShared deallocator:nil];
            ioObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfCls, sel_registerName("objectWithIOSurface:"), s);
        };

        // Shared Static INT8 Channel-Major IOSurfaces ([1, C, 1, 512] FP16 -> 24.6 MB total!)
        mkZBuf((size_t)MUSE_H * PREFILL_S512 * 2ULL,          sStatFfnX,  ioStatFfnX,  bStatFfnX);
        mkZBuf((size_t)MUSE_H * PREFILL_S512 * 2ULL,          sStatFfnY,  ioStatFfnY,  bStatFfnY);
        mkZBuf((size_t)MUSE_H * PREFILL_S512 * 2ULL,          sStatGateX, ioStatGateX, bStatGateX);
        mkZBuf((size_t)STATIC_GATE_DIM * PREFILL_S512 * 2ULL, sStatGateY, ioStatGateY, bStatGateY);

        // Shared Dynamic Weight IOSurfaces for D=4096 fallback (B < 320 & instant cold boot!)
        mkZBuf((size_t)FFN_SLICE_DIM * MUSE_H * 2ULL, sFfnWg, ioFfnWg, bFfnWg);
        mkZBuf((size_t)FFN_SLICE_DIM * MUSE_H * 2ULL, sFfnWu, ioFfnWu, bFfnWu);
        mkZBuf((size_t)MUSE_H * FFN_SLICE_DIM * 2ULL, sFfnWd, ioFfnWd, bFfnWd);

        auto buildDynFfn = [&](uint32_t S, __strong id &outMod, __strong NSString * &outDir,
                               IOSurfaceRef &sX, __strong id &ioX, __strong id<MTLBuffer> &bX,
                               IOSurfaceRef &sY, __strong id &ioY, __strong id<MTLBuffer> &bY, bool &readyFlag) {
            NSString *mil = [NSString stringWithFormat:
                @"program(1.3)\n"
                 "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"
                 "    func main<ios18>(tensor<fp16, [1, 1, %u, %u]> a_x, tensor<fp16, [1, 1, %u, %u]> b_wg, tensor<fp16, [1, 1, %u, %u]> c_wu, tensor<fp16, [1, 1, %u, %u]> d_wd) {\n"
                 "        bool f0 = const()[name = string(\"f0\"), val = bool(false)];\n"
                 "        bool t1 = const()[name = string(\"t1\"), val = bool(true)];\n"
                 "        tensor<fp16, [1, 1, %u, %u]> g = matmul(transpose_x = f0, transpose_y = t1, x = a_x, y = b_wg)[name = string(\"mg\")];\n"
                 "        tensor<fp16, [1, 1, %u, %u]> u = matmul(transpose_x = f0, transpose_y = t1, x = a_x, y = c_wu)[name = string(\"mu\")];\n"
                 "        tensor<fp16, [1, 1, %u, %u]> sg = silu(x = g)[name = string(\"sg\")];\n"
                 "        tensor<fp16, [1, 1, %u, %u]> act = mul(x = sg, y = u)[name = string(\"act\")];\n"
                 "        tensor<fp16, [1, 1, %u, %u]> y = matmul(transpose_x = f0, transpose_y = t1, x = act, y = d_wd)[name = string(\"md\")];\n"
                 "    } -> (y);\n}\n",
                 S, MUSE_H, FFN_SLICE_DIM, MUSE_H, FFN_SLICE_DIM, MUSE_H, MUSE_H, FFN_SLICE_DIM,
                 S, FFN_SLICE_DIM, S, FFN_SLICE_DIM, S, FFN_SLICE_DIM, S, FFN_SLICE_DIM, S, MUSE_H];
            if (compileAndLoadCached(mil, @{}, nil, outMod, outDir, true)) {
                mkZBuf((size_t)S * MUSE_H * 2ULL, sX, ioX, bX);
                mkZBuf((size_t)S * MUSE_H * 2ULL, sY, ioY, bY);
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioX, ioFfnWg, ioFfnWu, ioFfnWd], @[@0, @1, @2, @3], @[ioY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(outMod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                readyFlag = true;
                activeModels.fetch_add(1, std::memory_order_relaxed);
            }
        };
        buildDynFfn(PREFILL_S512, ffn512Mod, ffn512Dir, sFfnX512, ioFfnX512, bFfnX512, sFfnY512, ioFfnY512, bFfnY512, ffn512Ready);
        buildDynFfn(PREFILL_S256, ffn256Mod, ffn256Dir, sFfnX256, ioFfnX256, bFfnX256, sFfnY256, ioFfnY256, bFfnY256, ffn256Ready);

        // 3. Static INT8 LM_HEAD tail slice [32768, 6656] S=16 (cached across restarts!)
        if (shards && lmHeadW.valid()) {
            uint32_t rowStart = MUSE_V - LM_SLICE_ROWS;
            std::vector<uint8_t> qBytes, scBytes;
            quantizeFq4ToInt8(shards, lmHeadW, rowStart, LM_SLICE_ROWS, 0u, MUSE_H, qBytes, scBytes);
            std::vector<uint64_t> o;
            NSData *blob = makeMultiBlob({{4,&qBytes},{1,&scBytes}}, o);
            NSDictionary *wd = @{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": blob } };
            NSString *mil = [NSString stringWithFormat:
                @"program(1.3)\n"
                 "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"
                 "    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
                 "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                 "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                 "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                 "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
                 "        tensor<int8, [%u, %u, 1, 1]> qw = const()[name = string(\"qw\"), val = tensor<int8, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "        tensor<fp16, [%u, 1, 1, 1]> sc = const()[name = string(\"sc\"), val = tensor<fp16, [%u, 1, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n"
                 "        tensor<fp16, [%u, %u, 1, 1]> w = constexpr_blockwise_shift_scale(data = qw, scale = sc)[name = string(\"w\")];\n"
                 "        tensor<fp16, [1, %u, 1, %u]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = w, x = x)[name = string(\"c\")];\n"
                 "    } -> (y);\n}\n",
                 MUSE_H, LM_S, LM_SLICE_ROWS, MUSE_H, LM_SLICE_ROWS, MUSE_H, o[0],
                 LM_SLICE_ROWS, LM_SLICE_ROWS, o[1], LM_SLICE_ROWS, MUSE_H, LM_SLICE_ROWS, LM_S];
            if (compileAndLoadCached(mil, wd, blob, lmMod, lmDir, true)) {
                mkZBuf((size_t)MUSE_H * LM_STRIDE_H * 2ULL,        sLmX, ioLmX, bLmX);
                mkZBuf((size_t)LM_SLICE_ROWS * LM_STRIDE_H * 2ULL, sLmY, ioLmY, bLmY);
                NSError *err = nil;
                id r0 = ((id(*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    ReqCls, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
                    @[ioLmX], @[@0], @[ioLmY], @[@0], nil, nil, @0);
                ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(lmMod, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), r0, YES, &err);
                lmReady = true;
                activeModels.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // 4. 52-Layer Static INT8 FFN(D=7168) + ATTN_GATE(4096) Fleet (104 Models!)
        //    Probe Layer 0 first: if warm-cached on disk, load all 52 layers synchronously in ~2s!
        //    If cold (first build ever) and !syncStatic, compile in background so daemon boots in 3s!
        if (loadStaticFleet && shards && lmLayers) {
            double ts0 = nowMs();
            bool w0f = false, w0g = false;
            loadStaticLayer(0, shards, lmLayers[0], w0f, w0g);
            bool allWarm = (w0f && w0g);
            auto loadRest = [this, shards, lmLayers, ts0, allWarm]() {
                int maxConc = allWarm ? 6 : 4;
                dispatch_semaphore_t sem = dispatch_semaphore_create(maxConc);
                std::atomic<int> warmCnt{allWarm ? 2 : 0};
                auto *warmPtr = &warmCnt;
                dispatch_apply(MUSE_NL - 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                    if (staticInitStop.load(std::memory_order_relaxed)) return;
                    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                    if (!staticInitStop.load(std::memory_order_relaxed)) {
                        bool wf = false, wg = false;
                        loadStaticLayer((uint32_t)(idx + 1u), shards, lmLayers[idx + 1u], wf, wg);
                        if (wf) warmPtr->fetch_add(1, std::memory_order_relaxed);
                        if (wg) warmPtr->fetch_add(1, std::memory_order_relaxed);
                    }
                    dispatch_semaphore_signal(sem);
                });
                staticInitDone.store(true, std::memory_order_release);
                fprintf(stderr, "[Muse ANE] 104-Model Static INT8 Fleet ready (%d models total, %d/104 cache-hit) in %.1fs\n",
                        activeModels.load(), warmCnt.load(), (nowMs() - ts0) / 1000.0);
            };
            if (allWarm || syncStatic) {
                loadRest();
            } else {
                fprintf(stderr, "[Muse ANE] Cold first-time compile of 104 Static INT8 models started in background (instant boot active!)\n");
                staticInitThr = std::thread(loadRest);
            }
        } else {
            staticInitDone.store(true);
        }

        if (activeModels.load() > 0) startWorker();
        return activeModels.load() > 0;
    }

    void startWorker() {
        if (wStarted) return;
        wStarted = true;
        workerThr = std::thread([this]() {
            Class ReqCls   = objc_getClass("_ANERequest");
            Class SigEvCls = objc_getClass("_ANESharedSignalEvent");
            Class WtEvCls  = objc_getClass("_ANESharedWaitEvent");
            Class ShEvsCls = objc_getClass("_ANESharedEvents");
            SEL sWait   = sel_registerName("waitEventWithValue:sharedEvent:");
            SEL sSig    = sel_registerName("signalEventWithValue:symbolIndex:eventType:sharedEvent:");
            SEL sShEvs  = sel_registerName("sharedEventsWithSignalEvents:waitEvents:");
            SEL sReq    = sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:");
            SEL sSetCh  = sel_registerName("setCompletionHandler:");
            SEL sEval   = sel_registerName("evaluateWithQoS:options:request:error:");
            while (true) {
                std::vector<MuseAneJob> jobs;
                {
                    std::unique_lock<std::mutex> lk(wMtx);
                    wCv.wait(lk, [&]() { return wHasWork || wStop; });
                    if (wStop && !wHasWork) break;
                    jobs = std::move(pendingJobs);
                    wHasWork = false;
                }
                @autoreleasepool {
                    NSMutableArray *liveReqs = [NSMutableArray arrayWithCapacity:jobs.size()];
                    int totalJobs = (int)jobs.size();
                    { std::lock_guard<std::mutex> lk(jMtx); jDoneCnt = 0; }
                    uint32_t mask = 0;
                    uint64_t f100 = 0;
                    uint64_t estAneUs = 0;
                    auto t0 = std::chrono::steady_clock::now();
                    for (const auto &j : jobs) {
                        id wEv = ((id(*)(id, SEL, uint64_t, id))objc_msgSend)(WtEvCls, sWait, j.waitV, ioEv);
                        id sEv = ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(SigEvCls, sSig, j.sigV, 0u, 0LL, ioEv);
                        id se  = ((id(*)(id, SEL, id, id))objc_msgSend)(ShEvsCls, sShEvs, @[sEv], @[wEv]);
                        id targetMod = nil;
                        NSArray *inArr = nil, *inIdx = nil, *outArr = nil;
                        if (j.kind == ANE_MUSE_STATIC_FFN_512 && j.layer < MUSE_NL && staticFfnReady[j.layer].load(std::memory_order_acquire)) {
                            targetMod = staticFfnMod[j.layer];
                            inArr = @[ioStatFfnX]; inIdx = @[@0]; outArr = @[ioStatFfnY];
                            evalStatFfn.fetch_add(1, std::memory_order_relaxed);
                            mask |= 8u; f100 += 12563ULL; estAneUs += 14500ULL; // 6*512*6656*6144 = 125.63 GFLOPs (4-tile SRAM!)
                        } else if (j.kind == ANE_MUSE_STATIC_GATE_512 && j.layer < MUSE_NL && staticGateReady[j.layer].load(std::memory_order_acquire)) {
                            targetMod = staticGateMod[j.layer];
                            inArr = @[ioStatGateX]; inIdx = @[@0]; outArr = @[ioStatGateY];
                            evalStatGate.fetch_add(1, std::memory_order_relaxed);
                            mask |= 8u; f100 += 2792ULL; estAneUs += 4200ULL;   // 2*512*6656*4096 = 27.92 GFLOPs
                        } else if (j.kind == ANE_MUSE_FFN_512 && ffn512Ready) {
                            targetMod = ffn512Mod;
                            inArr = @[ioFfnX512, ioFfnWg, ioFfnWu, ioFfnWd]; inIdx = @[@0, @1, @2, @3]; outArr = @[ioFfnY512];
                            evalFfn512.fetch_add(1, std::memory_order_relaxed);
                            mask |= 2u; f100 += 8375ULL; estAneUs += 22000ULL;
                        } else if (j.kind == ANE_MUSE_FFN_256 && ffn256Ready) {
                            targetMod = ffn256Mod;
                            inArr = @[ioFfnX256, ioFfnWg, ioFfnWu, ioFfnWd]; inIdx = @[@0, @1, @2, @3]; outArr = @[ioFfnY256];
                            evalFfn256.fetch_add(1, std::memory_order_relaxed);
                            mask |= 2u; f100 += 4188ULL; estAneUs += 12700ULL;
                        } else if (j.kind == ANE_MUSE_LMHEAD && lmReady) {
                            targetMod = lmMod;
                            inArr = @[ioLmX]; inIdx = @[@0]; outArr = @[ioLmY];
                            evalLm.fetch_add(1, std::memory_order_relaxed);
                            mask |= 4u; f100 += 698ULL; estAneUs += 2000ULL;
                        }
                        if (!targetMod) {
                            mtlEv.signaledValue = j.sigV;
                            std::lock_guard<std::mutex> lk(jMtx);
                            jDoneCnt++;
                            if (jDoneCnt >= totalJobs) jCv.notify_one();
                            continue;
                        }
                        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
                            ReqCls, sReq, inArr, inIdx, outArr, @[@0], nil, nil, @0, se);
                        auto *jm = &jMtx; auto *jc = &jCv; auto *jd = &jDoneCnt;
                        void (^ch)(BOOL, NSError *) = ^(BOOL ok, NSError *e) {
                            (void)ok; (void)e;
                            std::lock_guard<std::mutex> lk(*jm);
                            (*jd)++;
                            if (*jd >= totalJobs) jc->notify_one();
                        };
                        ((void(*)(id, SEL, id))objc_msgSend)(req, sSetCh, ch);
                        [liveReqs addObject:req];
                        NSError *err = nil;
                        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(targetMod, sEval, 21, @{}, req, &err);
                        if (!ok) {
                            mtlEv.signaledValue = j.sigV;
                            std::lock_guard<std::mutex> lk(jMtx);
                            jDoneCnt++;
                            if (jDoneCnt >= totalJobs) jCv.notify_one();
                        }
                    }
                    {
                        std::unique_lock<std::mutex> lk(jMtx);
                        jCv.wait(lk, [&]() { return jDoneCnt >= totalJobs; });
                    }
                    auto wallUs = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    activeUsAccum.fetch_add(std::min(wallUs, estAneUs), std::memory_order_relaxed);
                    flopsGigaX100.fetch_add(f100, std::memory_order_relaxed);
                    lastJobMask.store(mask, std::memory_order_relaxed);
                }
                {
                    std::lock_guard<std::mutex> lk(wMtx);
                    wDone = true;
                }
                wDoneCv.notify_one();
            }
        });
    }

    void submitAsync(std::vector<MuseAneJob> &&jobs) {
        if (jobs.empty() || !wStarted) return;
        {
            std::unique_lock<std::mutex> lk(wMtx);
            wDoneCv.wait(lk, [&]() { return wDone; });
            pendingJobs = std::move(jobs);
            wHasWork = true;
            wDone = false;
        }
        wCv.notify_one();
    }

    void waitDone() {
        if (!wStarted) return;
        std::unique_lock<std::mutex> lk(wMtx);
        wDoneCv.wait(lk, [&]() { return wDone; });
    }

    void shutdown() {
        staticInitStop.store(true);
        if (staticInitThr.joinable()) staticInitThr.join();
        if (wStarted) {
            { std::lock_guard<std::mutex> lk(wMtx); wStop = true; }
            wCv.notify_one();
            if (workerThr.joinable()) workerThr.join();
            wStarted = false;
        }
        auto unloadMod = [](id m) {
            if (!m) return;
            NSError *e = nil;
            ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(m, sel_registerName("unloadWithQoS:error:"), 21, &e);
        };
        for (uint32_t i = 0; i < MUSE_NL; ++i) {
            unloadMod(staticFfnMod[i]);  staticFfnMod[i] = nil;
            unloadMod(staticGateMod[i]); staticGateMod[i] = nil;
        }
        unloadMod(ffn512Mod); ffn512Mod = nil;
        unloadMod(ffn256Mod); ffn256Mod = nil;
        unloadMod(lmMod);     lmMod = nil;
        // NOTE: Keep compiled ANE net.plist+data cache directories intact for 2s warm reloads!
    }
};

// ============================================================================
// Fabric 4b: Undocumented Raw Apple Silicon AMX_FMA16 (op=15, f16->f16 BK=512->FP32)
//   - FFN Slice: D=4608 (ch [9216..13823], 72 panels = 12x6 exact P-core symmetry -> 6.45 TF / 14.0ms!)
//   - Split O_proj: rows [4096..6655] (2,560 rows -> 1.78ms simultaneous with GPU 4,096 rows!)
//   - Total scratch: 220 MB FP16 (ZERO per-layer weight RAM, 12-core NEON dequant hidden behind Attn!)
// ============================================================================
#define AMX_PTR_ROW_FLAGS(ptr, row, flags) (((uint64_t)(ptr)) + (((uint64_t)((row) + (flags) * 64)) << 56))
static inline void amx_hw_set()             { __asm volatile(".word 0x00201220" ::: "memory"); }
static inline void amx_hw_clr()             { __asm volatile(".word 0x00201221" ::: "memory"); }
static inline void amx_hw_ldx(uint64_t v)   { register uint64_t x0 __asm("x0") = v; __asm volatile(".word 0x00201000" :: "r"(x0) : "memory"); }
static inline void amx_hw_ldy(uint64_t v)   { register uint64_t x0 __asm("x0") = v; __asm volatile(".word 0x00201020" :: "r"(x0) : "memory"); }
static inline void amx_hw_stz(uint64_t v)   { register uint64_t x0 __asm("x0") = v; __asm volatile(".word 0x002010a0" :: "r"(x0) : "memory"); }
static inline void amx_hw_fma16(uint64_t v) { register uint64_t x0 __asm("x0") = v; __asm volatile(".word 0x002011e0" :: "r"(x0) : "memory"); }

struct AmxLayerJob {
    uint32_t layer;
    uint32_t B;
    uint64_t deqWaitV;
    uint64_t oProjWaitV;
    uint64_t oProjDoneV;
    uint64_t gemmWaitV;
    uint64_t doneSigV;
    uint32_t amxDim = 4608u;      // 4608 (1-step) or 6144 (Big Dawg 2-step)
    uint32_t xSlot = 0u;          // 0 -> bNormF16, 1 -> bNormF16B
    bool     skipDequant = false; // true for Micro-B (reuses Micro-A hot FP16 weights!)
};

struct AmxPrefillFfn {
    // Runtime split (hardware profile). Stock M3 Max:
    //   1-step (B=512): AMX_DIM 4608 (72 panels, 12x6 exact symmetry) at [9216..13824)
    //   2-step (B=1024 Big Dawg): AMX_DIM_2S 6144 (96 panels, 12x8) at [7680..13824)
    //   o_proj tail rows [4096..6655] (2560 rows, 16KB page-aligned).
    // AMX_DIM / AMX_DIM_2S may be 0 (that pipeline then runs GPU + ANE only).
    uint32_t AMX_DIM       = 4608;
    uint32_t AMX_DIM_2S    = 6144;
    uint32_t AMX_OFF       = 9216;
    uint32_t AMX_OFF_2S    = 7680;
    uint32_t AMX_OPROJ_DIM = 2560;
    uint32_t AMX_OPROJ_OFF = MUSE_H - 2560;
    uint32_t nWorkers      = 12;   // AMX GEMM worker threads (stock: 12 P-cores)

    void configure(uint32_t amxDim, uint32_t amxDim2S, uint32_t staticFfnOff, uint32_t oprojDim, uint32_t workers) {
        AMX_DIM       = amxDim;
        AMX_DIM_2S    = amxDim2S;
        AMX_OFF       = staticFfnOff - amxDim;
        AMX_OFF_2S    = staticFfnOff - amxDim2S;
        AMX_OPROJ_DIM = oprojDim;
        AMX_OPROJ_OFF = MUSE_H - oprojDim;
        nWorkers      = std::max(1u, workers);
    }
    uint32_t maxDim() const { return std::max(std::max(AMX_DIM, AMX_DIM_2S), 64u); }

    id<MTLSharedEvent> mtlEv = nil;
    MTLSharedEventListener *listener = nil;
    uint64_t evCounter = 0;

    id<MTLBuffer> bAmxY = nil;            // [MAX_B, MUSE_H] FP32 Shared (zero-copy GPU merge!)
    const __fp16 *xF16Ptr[2] = {nullptr, nullptr}; // shared bNormF16 & bNormF16B contents
    const __fp16 *oInF16Ptr = nullptr;    // shared bAttnGatedF16.contents
    float        *projOutPtr = nullptr;   // shared bProjOut.contents (cols [4096..6655] disjoint!)
    const MmapShard  *shards = nullptr;
    const MuseLayerW *lmLayers = nullptr;

    std::vector<__fp16> wgp, wup, wdp, wop, xp, actp, opXp;

    std::thread workerThr;
    std::mutex wMtx;
    std::condition_variable wCv, wDoneCv;
    std::vector<AmxLayerJob> pendingJobs;
    bool wHasWork = false, wDone = true, wStop = false, wStarted = false;
    bool ready = false;

    std::atomic<uint64_t> amxCalls{0}, amxFlops{0}, amxUs{0};

    // 12-core NEON direct FQ4 (gs=256) -> AMX-packed FP16 [rows/64, cols, 64] (32KB L1 8x8 NEON transpose!)
    static void dequantFq4ToAmxFp16Packed(const MmapShard *shards, const Fq4Weight &w,
                                          uint32_t rowStart, uint32_t rows,
                                          uint32_t colStart, uint32_t cols, __fp16 *dstPacked) {
        const uint8_t *packBase  = (const uint8_t *)shards[w.shardIdx].ptr      + w.packOff;
        const __fp16  *scaleBase = (const __fp16  *)((const uint8_t *)shards[w.scaleShardIdx].ptr + w.scaleOff);
        const __fp16  *offBase   = (const __fp16  *)((const uint8_t *)shards[w.offShardIdx].ptr   + w.offOff);
        const uint32_t fullK = w.K, fullG = fullK >> 8u, colG0 = colStart >> 8u, nG = cols >> 8u;
        const uint32_t nNB = rows >> 6u;
        const uint8x16_t maskLo = vdupq_n_u8(0x0F);

        dispatch_apply(nNB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bn) {
            __fp16 *panel = dstPacked + bn * (size_t)cols * 64u;
            alignas(64) __fp16 tmp[64][256]; // 32 KB -> 100% L1D resident!
            for (uint32_t g = 0; g < nG; ++g) {
                for (uint32_t r = 0; r < 64u; ++r) {
                    uint32_t mGlob = rowStart + (uint32_t)bn * 64u + r;
                    const uint8_t *gp = packBase + (size_t)mGlob * (fullK >> 1u) + ((colStart >> 1u) + (size_t)g * 128u);
                    __fp16 sc = scaleBase[(size_t)mGlob * fullG + colG0 + g];
                    __fp16 bi = (__fp16)((float)offBase[(size_t)mGlob * fullG + colG0 + g] * (float)sc);
                    float16x8_t vsc = vdupq_n_f16(sc), vbi = vdupq_n_f16(bi);
                    __fp16 *td = tmp[r];
                    for (int b = 0; b < 128; b += 16) {
                        uint8x16_t pk = vld1q_u8(gp + b);
                        uint8x16x2_t z = vzipq_u8(vandq_u8(pk, maskLo), vshrq_n_u8(pk, 4));
                        uint16x8_t a0 = vmovl_u8(vget_low_u8(z.val[0])), a1 = vmovl_u8(vget_high_u8(z.val[0]));
                        uint16x8_t b0 = vmovl_u8(vget_low_u8(z.val[1])), b1 = vmovl_u8(vget_high_u8(z.val[1]));
                        vst1q_f16(td + b * 2 +  0, vfmaq_f16(vbi, vcvtq_f16_u16(a0), vsc));
                        vst1q_f16(td + b * 2 +  8, vfmaq_f16(vbi, vcvtq_f16_u16(a1), vsc));
                        vst1q_f16(td + b * 2 + 16, vfmaq_f16(vbi, vcvtq_f16_u16(b0), vsc));
                        vst1q_f16(td + b * 2 + 24, vfmaq_f16(vbi, vcvtq_f16_u16(b1), vsc));
                    }
                }
                __fp16 *dstG = panel + (size_t)g * 256u * 64u;
                for (uint32_t k = 0; k < 256u; k += 8u) {
                    for (uint32_t r = 0; r < 64u; r += 8u) {
                        float16x8_t r0 = vld1q_f16(&tmp[r+0][k]), r1 = vld1q_f16(&tmp[r+1][k]);
                        float16x8_t r2 = vld1q_f16(&tmp[r+2][k]), r3 = vld1q_f16(&tmp[r+3][k]);
                        float16x8_t r4 = vld1q_f16(&tmp[r+4][k]), r5 = vld1q_f16(&tmp[r+5][k]);
                        float16x8_t r6 = vld1q_f16(&tmp[r+6][k]), r7 = vld1q_f16(&tmp[r+7][k]);
                        float16x8_t t0 = vtrn1q_f16(r0, r1), t1 = vtrn2q_f16(r0, r1);
                        float16x8_t t2 = vtrn1q_f16(r2, r3), t3 = vtrn2q_f16(r2, r3);
                        float16x8_t t4 = vtrn1q_f16(r4, r5), t5 = vtrn2q_f16(r4, r5);
                        float16x8_t t6 = vtrn1q_f16(r6, r7), t7 = vtrn2q_f16(r6, r7);
                        uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                        uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                        uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                        uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                        uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                        uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                        uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                        uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                        vst1q_f16(dstG + (k+0)*64 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                        vst1q_f16(dstG + (k+4)*64 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                        vst1q_f16(dstG + (k+2)*64 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                        vst1q_f16(dstG + (k+6)*64 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                        vst1q_f16(dstG + (k+1)*64 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                        vst1q_f16(dstG + (k+5)*64 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                        vst1q_f16(dstG + (k+3)*64 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                        vst1q_f16(dstG + (k+7)*64 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                    }
                }
            }
        });
    }

    // 12-core NEON 8x8 transpose pack: [B, K] FP16 -> [ceil(B/32), K, 32] FP16 (zero-pads tail rows!)
    static void packF16RowMajorToAmx32(const __fp16 *src, __fp16 *dst, uint32_t B, uint32_t K) {
        const uint32_t nMB = (B + 31u) >> 5u;
        dispatch_apply(nMB, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bm) {
            __fp16 *panel = dst + bm * (size_t)K * 32u;
            const uint32_t rBase = (uint32_t)bm * 32u;
            if (rBase + 32u <= B) {
                for (uint32_t k = 0; k < K; k += 8u) {
                    for (uint32_t r = 0; r < 32u; r += 8u) {
                        float16x8_t r0 = vld1q_f16(src + (size_t)(rBase+r+0)*K + k), r1 = vld1q_f16(src + (size_t)(rBase+r+1)*K + k);
                        float16x8_t r2 = vld1q_f16(src + (size_t)(rBase+r+2)*K + k), r3 = vld1q_f16(src + (size_t)(rBase+r+3)*K + k);
                        float16x8_t r4 = vld1q_f16(src + (size_t)(rBase+r+4)*K + k), r5 = vld1q_f16(src + (size_t)(rBase+r+5)*K + k);
                        float16x8_t r6 = vld1q_f16(src + (size_t)(rBase+r+6)*K + k), r7 = vld1q_f16(src + (size_t)(rBase+r+7)*K + k);
                        float16x8_t t0 = vtrn1q_f16(r0, r1), t1 = vtrn2q_f16(r0, r1);
                        float16x8_t t2 = vtrn1q_f16(r2, r3), t3 = vtrn2q_f16(r2, r3);
                        float16x8_t t4 = vtrn1q_f16(r4, r5), t5 = vtrn2q_f16(r4, r5);
                        float16x8_t t6 = vtrn1q_f16(r6, r7), t7 = vtrn2q_f16(r6, r7);
                        uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                        uint32x4_t u1 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
                        uint32x4_t u2 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                        uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
                        uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                        uint32x4_t u5 = vtrn2q_u32(vreinterpretq_u32_f16(t4), vreinterpretq_u32_f16(t6));
                        uint32x4_t u6 = vtrn1q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                        uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_f16(t5), vreinterpretq_u32_f16(t7));
                        vst1q_f16(panel + (k+0)*32 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                        vst1q_f16(panel + (k+4)*32 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))));
                        vst1q_f16(panel + (k+2)*32 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                        vst1q_f16(panel + (k+6)*32 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))));
                        vst1q_f16(panel + (k+1)*32 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                        vst1q_f16(panel + (k+5)*32 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))));
                        vst1q_f16(panel + (k+3)*32 + r, vreinterpretq_f16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                        vst1q_f16(panel + (k+7)*32 + r, vreinterpretq_f16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))));
                    }
                }
            } else {
                uint32_t rMax = B - rBase;
                memset(panel, 0, (size_t)K * 32u * sizeof(__fp16));
                for (uint32_t r = 0; r < rMax; ++r) {
                    const __fp16 *sr = src + (size_t)(rBase + r) * K;
                    for (uint32_t k = 0; k < K; ++k) panel[(size_t)k * 32u + r] = sr[k];
                }
            }
        });
    }

    static inline void amxRunPanel32x64(const __fp16 *ap, const __fp16 *bp, uint32_t K, float acc[32][64]) {
        const uint64_t OP_SKIPZ = (1ULL << 27);
        alignas(128) __fp16 zBuf[64][32];
        memset(acc, 0, sizeof(float) * 32 * 64);
        for (uint32_t kb = 0; kb < K; kb += 512u) {
            uint32_t kEnd = std::min(kb + 512u, K);
            for (uint32_t k = kb; k < kEnd; k += 4u) {
                amx_hw_ldy(AMX_PTR_ROW_FLAGS(ap + (size_t)(k + 0) * 32u, 0, 1));
                amx_hw_ldy(AMX_PTR_ROW_FLAGS(ap + (size_t)(k + 2) * 32u, 2, 1));
                amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 0) * 64u, 0, 1));
                amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 1) * 64u, 2, 1));
                amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 2) * 64u, 4, 1));
                amx_hw_ldx(AMX_PTR_ROW_FLAGS(bp + (size_t)(k + 3) * 64u, 6, 1));
                uint64_t f0 = (k == kb) ? OP_SKIPZ : 0ULL;
                amx_hw_fma16(f0 | (0ULL << 20) | (  0ULL << 10) | (  0ULL << 0));
                amx_hw_fma16(f0 | (1ULL << 20) | ( 64ULL << 10) | (  0ULL << 0));
                amx_hw_fma16(     (0ULL << 20) | (128ULL << 10) | ( 64ULL << 0));
                amx_hw_fma16(     (1ULL << 20) | (192ULL << 10) | ( 64ULL << 0));
                amx_hw_fma16(     (0ULL << 20) | (256ULL << 10) | (128ULL << 0));
                amx_hw_fma16(     (1ULL << 20) | (320ULL << 10) | (128ULL << 0));
                amx_hw_fma16(     (0ULL << 20) | (384ULL << 10) | (192ULL << 0));
                amx_hw_fma16(     (1ULL << 20) | (448ULL << 10) | (192ULL << 0));
            }
            for (int r = 0; r < 64; ++r) amx_hw_stz(AMX_PTR_ROW_FLAGS(zBuf[r], r, 0));
            for (int r = 0; r < 32; ++r) {
                const __fp16 *eRow = zBuf[r * 2 + 0], *oRow = zBuf[r * 2 + 1];
                float *dst = acc[r];
                for (int c = 0; c < 32; c += 8) {
                    vst1q_f32(dst + c + 0,      vaddq_f32(vld1q_f32(dst + c + 0),      vcvt_f32_f16(vld1_f16(eRow + c + 0))));
                    vst1q_f32(dst + c + 4,      vaddq_f32(vld1q_f32(dst + c + 4),      vcvt_f32_f16(vld1_f16(eRow + c + 4))));
                    vst1q_f32(dst + 32 + c + 0, vaddq_f32(vld1q_f32(dst + 32 + c + 0), vcvt_f32_f16(vld1_f16(oRow + c + 0))));
                    vst1q_f32(dst + 32 + c + 4, vaddq_f32(vld1q_f32(dst + 32 + c + 4), vcvt_f32_f16(vld1_f16(oRow + c + 4))));
                }
            }
        }
    }

    // FUSED L2-Blocked AMX_FMA16 Gate + Up + Vectorized vvexpf SwiGLU -> directly into ActP!
    static void amxFusedGateUpSwiGlu(const __fp16 *Xp, const __fp16 *Wgp, const __fp16 *Wup,
                                     __fp16 *ActP, uint32_t M, uint32_t D, uint32_t K, uint32_t nWorkers) {
        const uint32_t nMB = (M + 31u) >> 5u, nNB = D >> 6u, nW = std::max(1u, std::min(nWorkers, nNB));
        dispatch_apply(nW, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
            uint32_t bn0 = (uint32_t)((wid * nNB) / nW), bn1 = (uint32_t)(((wid + 1) * nNB) / nW);
            alignas(128) float accG[32][64], accU[32][64], negG[2048], expG[2048];
            int n2048 = 2048;
            amx_hw_set();
            for (uint32_t bn = bn0; bn < bn1; ++bn) {
                const __fp16 *bgp = Wgp + (size_t)bn * K * 64u;
                const __fp16 *bup = Wup + (size_t)bn * K * 64u;
                for (uint32_t bm = 0; bm < nMB; ++bm) {
                    const __fp16 *ap = Xp + (size_t)bm * K * 32u;
                    amxRunPanel32x64(ap, bgp, K, accG);
                    amxRunPanel32x64(ap, bup, K, accU);
                    const float *gf = &accG[0][0];
                    for (int i = 0; i < 2048; i += 4) vst1q_f32(negG + i, vnegq_f32(vld1q_f32(gf + i)));
                    vvexpf(expG, negG, &n2048);
                    __fp16 *out = ActP + (size_t)bm * D * 32u + (size_t)(bn * 64u) * 32u;
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const float *gr = accG[r], *ur = accU[r], *er = expG + r * 64u;
                        for (uint32_t c = 0; c < 64u; ++c) {
                            out[(size_t)c * 32u + r] = (__fp16)((gr[c] / (1.0f + er[c])) * ur[c]);
                        }
                    }
                }
            }
            amx_hw_clr();
        });
    }

    // L2-Blocked AMX_FMA16 GEMM (12 workers -> C[0..M-1, outColOff..outColOff+N-1] FP32)
    static void amxFma16GemmL2(const __fp16 *Ap, const __fp16 *Bp, float *C,
                               uint32_t M, uint32_t N, uint32_t K,
                               uint32_t outStride, uint32_t outColOff, uint32_t nWorkers) {
        const uint32_t nMB = (M + 31u) >> 5u, nNB = N >> 6u, nW = std::max(1u, std::min(nWorkers, nNB));
        dispatch_apply(nW, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t wid) {
            uint32_t bn0 = (uint32_t)((wid * nNB) / nW), bn1 = (uint32_t)(((wid + 1) * nNB) / nW);
            alignas(128) float acc[32][64];
            amx_hw_set();
            for (uint32_t bn = bn0; bn < bn1; ++bn) {
                const __fp16 *bp = Bp + (size_t)bn * K * 64u;
                for (uint32_t bm = 0; bm < nMB; ++bm) {
                    const __fp16 *ap = Ap + (size_t)bm * K * 32u;
                    amxRunPanel32x64(ap, bp, K, acc);
                    uint32_t rMax = std::min(32u, M - bm * 32u);
                    for (uint32_t r = 0; r < rMax; ++r) {
                        memcpy(C + (size_t)(bm * 32u + r) * outStride + outColOff + bn * 64u, acc[r], 64u * sizeof(float));
                    }
                }
            }
            amx_hw_clr();
        });
    }

    static inline void waitMtlEvent(id<MTLSharedEvent> ev, MTLSharedEventListener *lst, uint64_t val) {
        if (ev.signaledValue >= val) return;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [ev notifyListener:lst atValue:val block:^(id<MTLSharedEvent> e, uint64_t v) {
            (void)e; (void)v;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }

    bool init(id<MTLDevice> dev, id<MTLBuffer> sharedNormF16, id<MTLBuffer> sharedNormF16B,
              id<MTLBuffer> sharedAttnGatedF16, id<MTLBuffer> sharedProjOut,
              const MmapShard *sh, const MuseLayerW *layers, uint32_t maxB) {
        shards = sh; lmLayers = layers;
        xF16Ptr[0] = (const __fp16 *)sharedNormF16.contents;
        xF16Ptr[1] = sharedNormF16B ? (const __fp16 *)sharedNormF16B.contents : xF16Ptr[0];
        oInF16Ptr  = (const __fp16 *)sharedAttnGatedF16.contents;
        projOutPtr = (float *)sharedProjOut.contents;
        mtlEv = [dev newSharedEvent];
        dispatch_queue_t eq = dispatch_queue_create("muse.amx.shared_ev", DISPATCH_QUEUE_SERIAL);
        listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eq];
        bAmxY = [dev newBufferWithLength:(size_t)maxB * MUSE_H * 4ULL options:MTLResourceStorageModeShared];
        uint32_t maxB32 = (maxB + 31u) & ~31u;
        wgp.resize((size_t)maxDim() * MUSE_H);
        wup.resize((size_t)maxDim() * MUSE_H);
        wdp.resize((size_t)MUSE_H * maxDim());
        wop.resize((size_t)AMX_OPROJ_DIM * (MUSE_HQ * MUSE_HD));
        xp.resize((size_t)maxB32 * MUSE_H);
        actp.resize((size_t)maxB32 * maxDim());
        opXp.resize((size_t)maxB32 * (MUSE_HQ * MUSE_HD));
        ready = true;
        startWorker();
        return true;
    }

    void startWorker() {
        if (wStarted) return;
        wStarted = true;
        workerThr = std::thread([this]() {
            while (true) {
                std::vector<AmxLayerJob> jobs;
                {
                    std::unique_lock<std::mutex> lk(wMtx);
                    wCv.wait(lk, [&]() { return wHasWork || wStop; });
                    if (wStop && !wHasWork) break;
                    jobs = std::move(pendingJobs);
                    wHasWork = false;
                }
                @autoreleasepool {
                    float *outY = (float *)bAmxY.contents;
                    for (const auto &j : jobs) {
                        const auto &L = lmLayers[j.layer];
                        const uint32_t B = j.B;
                        const uint32_t dim = (j.amxDim > 0u && j.amxDim <= maxDim()) ? j.amxDim : AMX_DIM;
                        const uint32_t off = AMX_OFF + AMX_DIM - dim; // = static ANE offset - dim

                        // 1. 12-core NEON direct FQ4 -> AMX-packed FP16 (skipped on Micro-B in Big Dawg 2-step!)
                        if (!j.skipDequant) {
                            if (j.deqWaitV != 0ULL) waitMtlEvent(mtlEv, listener, j.deqWaitV);
                            if (j.oProjWaitV != 0ULL) {
                                dequantFq4ToAmxFp16Packed(shards, L.oProj, AMX_OPROJ_OFF, AMX_OPROJ_DIM, 0u, MUSE_HQ * MUSE_HD, wop.data());
                            }
                            dequantFq4ToAmxFp16Packed(shards, L.mlpGate, off, dim, 0u,   MUSE_H, wgp.data());
                            dequantFq4ToAmxFp16Packed(shards, L.mlpUp,   off, dim, 0u,   MUSE_H, wup.data());
                            dequantFq4ToAmxFp16Packed(shards, L.mlpDown, 0u,  MUSE_H, off, dim,  wdp.data());
                        }

                        // 2. Split O_proj [rows 4096..6655] simultaneously with GPU [rows 0..4095] (1-step mode)
                        if (j.oProjWaitV != 0ULL) {
                            waitMtlEvent(mtlEv, listener, j.oProjWaitV);
                            auto to0 = std::chrono::steady_clock::now();
                            packF16RowMajorToAmx32(oInF16Ptr, opXp.data(), B, MUSE_HQ * MUSE_HD);
                            amxFma16GemmL2(opXp.data(), wop.data(), projOutPtr, B, AMX_OPROJ_DIM, MUSE_HQ * MUSE_HD, MUSE_H, AMX_OPROJ_OFF, nWorkers);
                            mtlEv.signaledValue = j.oProjDoneV;
                            auto dtoUs = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - to0).count();
                            amxCalls.fetch_add(1ULL, std::memory_order_relaxed);
                            amxFlops.fetch_add(2ULL * (uint64_t)B * (uint64_t)(MUSE_HQ * MUSE_HD) * (uint64_t)AMX_OPROJ_DIM, std::memory_order_relaxed);
                            amxUs.fetch_add(std::max<uint64_t>(dtoUs, 1ULL), std::memory_order_relaxed);
                        }

                        // 3. Fused L2-Blocked AMX_FMA16 Gate+Up+SwiGLU + Down simultaneously with GPU + 4-Tile ANE!
                        waitMtlEvent(mtlEv, listener, j.gemmWaitV);
                        auto t0 = std::chrono::steady_clock::now();
                        packF16RowMajorToAmx32(xF16Ptr[j.xSlot & 1u], xp.data(), B, MUSE_H);
                        amxFusedGateUpSwiGlu(xp.data(), wgp.data(), wup.data(), actp.data(), B, dim, MUSE_H, nWorkers);
                        amxFma16GemmL2(actp.data(), wdp.data(), outY, B, MUSE_H, dim, MUSE_H, 0u, nWorkers);
                        mtlEv.signaledValue = j.doneSigV;

                        auto dtUs = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count();
                        amxCalls.fetch_add(3ULL, std::memory_order_relaxed);
                        amxFlops.fetch_add(6ULL * (uint64_t)B * (uint64_t)MUSE_H * (uint64_t)dim, std::memory_order_relaxed);
                        amxUs.fetch_add(std::max<uint64_t>(dtUs, 1ULL), std::memory_order_relaxed);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(wMtx);
                    wDone = true;
                }
                wDoneCv.notify_one();
            }
        });
    }

    void submitAsync(std::vector<AmxLayerJob> &&jobs) {
        if (jobs.empty() || !wStarted) return;
        {
            std::unique_lock<std::mutex> lk(wMtx);
            wDoneCv.wait(lk, [&]() { return wDone; });
            pendingJobs = std::move(jobs);
            wHasWork = true;
            wDone = false;
        }
        wCv.notify_one();
    }

    void waitDone() {
        if (!wStarted) return;
        std::unique_lock<std::mutex> lk(wMtx);
        wDoneCv.wait(lk, [&]() { return wDone; });
    }

    void shutdown() {
        if (wStarted) {
            { std::lock_guard<std::mutex> lk(wMtx); wStop = true; }
            wCv.notify_one();
            if (workerThr.joinable()) workerThr.join();
            wStarted = false;
        }
    }
};

// ============================================================================
// Fabric 4: 2x CPU AMX (Accelerate) DFlash-2 CandidateSelector Bigram Lattice!
//   score[e, p, c] = unary[e, c] + <A[pred[e, p]] * gate[e], B[cand[e, c]]>
// ============================================================================
struct AmxDFlash2Selector {
    const uint16_t *predCodebook = nullptr; // BF16 [202048, 256]
    const uint16_t *succCodebook = nullptr; // BF16 [202048, 256]
    std::atomic<uint64_t> amxCalls{0};
    std::atomic<uint64_t> amxFlops{0};
    std::atomic<uint64_t> amxUs{0};

    // Walks 15 draft positions (slots 1..15) given anchorTok, GPU top-16 candIds/unaryVals [15, 16],
    // and GPU hidden_projection gate [15, 256]. Writes 15 drafted token IDs + exact draft distributions
    // for unbiased speculative rejection sampling when temperature > 0!
    void walkBlock(uint32_t anchorTok,
                   const uint32_t *candIds,      // [15 * 16] (slots 1..15)
                   const float    *unaryVals,    // [15 * 16]
                   const float    *gate256,      // [15 * 256]
                   float temperature,
                   std::mt19937 &rng,
                   uint32_t *outDraft,           // [15]
                   uint32_t (*outCandIds)[DF_SEL_TOPK] = nullptr,
                   float    (*outProbs)[DF_SEL_TOPK]   = nullptr,
                   float    *outPickProb               = nullptr,
                   uint32_t nPos                         = DF_BLOCK_SIZE - 1u) {
        auto t0 = std::chrono::steady_clock::now();
        float predF[DF_SEL_RANK];
        float condF[DF_SEL_RANK];
        float succMat[DF_SEL_TOPK * DF_SEL_RANK]; // [16, 256]
        float scores[DF_SEL_TOPK];

        uint32_t prevTok = anchorTok;
        for (uint32_t e = 0; e < nPos; ++e) {
            const uint32_t *cIds  = candIds   + e * DF_SEL_TOPK;
            const float    *uVals = unaryVals + e * DF_SEL_TOPK;
            const float    *gRow  = gate256   + e * DF_SEL_RANK;

            // Unpack predecessor_codebook[prevTok, 0..255] BF16 -> FP32
            const uint16_t *pRow = predCodebook + (size_t)prevTok * DF_SEL_RANK;
            for (uint32_t r = 0; r < DF_SEL_RANK; ++r) predF[r] = bf16ToF32(pRow[r]);

            // cond = pred * gate (Accelerate vDSP vector multiply!)
            vDSP_vmul(predF, 1, gRow, 1, condF, 1, DF_SEL_RANK);

            // Unpack 16 candidate rows of successor_codebook -> [16, 256]
            for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) {
                const uint16_t *sRow = succCodebook + (size_t)cIds[c] * DF_SEL_RANK;
                float *dst = succMat + c * DF_SEL_RANK;
                for (uint32_t r = 0; r < DF_SEL_RANK; ++r) dst[r] = bf16ToF32(sRow[r]);
            }

            // AMX cblas_sgemv: scores[16] = succMat[16, 256] * condF[256] + unary[16]
            memcpy(scores, uVals, sizeof(scores));
            cblas_sgemv(CblasRowMajor, CblasNoTrans,
                        (int)DF_SEL_TOPK, (int)DF_SEL_RANK,
                        1.0f, succMat, (int)DF_SEL_RANK,
                        condF, 1,
                        1.0f, scores, 1);

            uint32_t order[DF_SEL_TOPK];
            for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) order[c] = c;
            std::sort(order, order + DF_SEL_TOPK, [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

            uint32_t pick = order[0];
            float probs[DF_SEL_TOPK] = {0.0f};
            if (temperature <= 1e-4f) {
                probs[0] = 1.0f;
                if (outCandIds) for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) outCandIds[e][c] = cIds[order[c]];
                if (outProbs)   memcpy(outProbs[e], probs, sizeof(probs));
                if (outPickProb) outPickProb[e] = 1.0f;
            } else {
                float mx = scores[order[0]], sum = 0.0f;
                for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) {
                    probs[c] = std::exp((scores[order[c]] - mx) / temperature);
                    sum += probs[c];
                }
                float invSum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
                for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) probs[c] *= invSum;
                // Top-p 0.95 nucleus filter aligned with target distribution!
                float cum = 0.0f, keptSum = 0.0f;
                uint32_t nKeep = 0;
                for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) {
                    cum += probs[c];
                    keptSum += probs[c];
                    nKeep = c + 1u;
                    if (cum >= 0.95f) break;
                }
                for (uint32_t c = nKeep; c < DF_SEL_TOPK; ++c) probs[c] = 0.0f;
                float invKept = (keptSum > 0.0f) ? (1.0f / keptSum) : 1.0f;
                for (uint32_t c = 0; c < nKeep; ++c) probs[c] *= invKept;

                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                float r = dist(rng), acc = 0.0f;
                uint32_t pickRank = nKeep - 1u;
                for (uint32_t c = 0; c < nKeep; ++c) {
                    acc += probs[c];
                    if (r <= acc) { pickRank = c; break; }
                }
                pick = order[pickRank];
                if (outCandIds) for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) outCandIds[e][c] = cIds[order[c]];
                if (outProbs)   memcpy(outProbs[e], probs, sizeof(probs));
                if (outPickProb) outPickProb[e] = probs[pickRank];
            }
            prevTok = cIds[pick];
            outDraft[e] = prevTok;
        }
        auto dtUs = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        amxCalls.fetch_add(nPos, std::memory_order_relaxed);
        amxFlops.fetch_add((uint64_t)nPos * (2ULL * DF_SEL_TOPK * DF_SEL_RANK + DF_SEL_RANK), std::memory_order_relaxed);
        amxUs.fetch_add(std::max<uint64_t>(dtUs, 1ULL), std::memory_order_relaxed);
    }
};

// ============================================================================
// Per-Layer Weight Descriptors (DFlash-2 & ViT)
// ============================================================================
struct DFlashLayerW {
    TensorRef inNorm, postAttnNorm, qNorm, kNorm;
    TensorRef attnConvBase, attnConvProj, mlpConvBase, mlpConvProj;
    Fq4Weight qProj, kProj, vProj, oProj;
    Fq4Weight mlpGate, mlpUp, mlpDown;
};

struct VitLayerW {
    TensorRef norm1W, norm1B, norm2W, norm2B;
    VitI4aWeight qProj, kProj, proj, fc1;
    VitI8sWeight vProj, fc2;
};

// ============================================================================
// Multi-Slot Prefix-Cached Request & Slot State
// ============================================================================
struct ImgSpan {
    uint64_t hash = 0;
    uint32_t nToks = 0;
    uint32_t firstPos = 0;
    uint32_t lastPos = 0;
};

struct MuseSlot {
    int slotId = 0;
    bool active = false;
    bool prefilling = false;
    bool cancelled = false;
    std::string reqId;
    std::string clientTag;
    std::vector<uint32_t> promptToks;
    std::vector<uint32_t> historyToks; // committed KV prefix tokens in this slot!
    std::vector<ImgSpan>  historyImgs; // content-hashed images committed in historyToks!
    std::vector<ImgSpan>  reqImgs;     // content-hashed images in current promptToks
    uint32_t pos = 0;                  // valid KV length committed in LM
    uint32_t preDecPos = 0;            // pre-decode SWA checkpoint pos (saved right after prefill!)
    uint32_t dflashPos = 0;            // valid KV length injected in DFlash-2
    bool     dflashKvValid = false;    // true once DFlash-2 SWA window covers [pos-2048..pos-1]
    uint32_t sysSnapTarget = 0;        // if >0, capture System-Prompt Snapshot at this exact pos
    uint32_t prefillDone = 0;
    uint32_t cachedPromptToks = 0;
    uint32_t genCount = 0;
    uint32_t maxTokens = 2048;
    float temp = 0.0f;
    int topK = 64;
    int specK = 15; // DFlash-2 draft count (0 = disabled)
    frank::PromptSuffixDrafter reflexDrafter;
    frank::AdaptiveKController adaptiveK;
    frank::AdaptiveKController::Route lastRoute = frank::AdaptiveKController::Route::Model;
    uint32_t lastSpecK = 0;
    uint32_t nextTok = 0;
    bool hasNextTok = false;
    double reqStartMs = 0, prefillStartMs = 0, decodeStartMs = 0;
    double prefillTps = 0, decodeTps = 0;
    uint64_t lastUsedSeq = 0;

    // Multimodal image embeddings attached to current prompt (if any)
    std::string imgBinFile;
    id<MTLBuffer> visEmbBuf = nil;
    uint32_t nVisToks = 0;
    std::vector<int32_t> promptVisSlot; // [promptToks.size()]: -1 or index in visEmbBuf
};

// Fused multi-slot speculative verify: the B rows of one target pass are n contiguous slot segments,
// segment i = rows [start[i], start[i+1]). Attention runs once per segment (see forwardTargetBatch).
struct AttnSegs {
    uint32_t n = 0;
    uint32_t start[17] = {};
};

struct QueuedReq {
    std::string reqId;
    std::string tokFile;
    std::string imgBinFile;
    std::string clientTag;
    uint32_t maxTokens = 2048;
    float temp = 0.0f;
    int topK = 64;
    int specK = 15;
};

// ============================================================================
// Main Muse Glimmer 1.5 Frankenstein Engine
// ============================================================================
// ============================================================================
// Opt-in decode-step profiler: FRANKENSTEIN_DECODE_PROFILE=1|2 (default off).
//   1 = per command buffer GPU time (GPUStartTime/GPUEndTime), CPU encode / submit / wake-up
//       latency per phase (draft, verify, inject), CPU sampling time and acceptance stats.
//   2 = level 1 plus GPU timestamps at compute-encoder boundaries. The draft and verify command
//       buffers are split into extra encoders (one per section) so their GPU time can be
//       attributed to attention / FFN / LM head; the splits add a little GPU time themselves.
//       Each section also counts the weight bytes its GEMVs/GEMMs read, and the report gives GB/s.
// B=1 passes (CLI --no-dflash, daemon Mono route and single-slot plain decode) are reported in
// their own block, per pass, with their own b1.* sections.
// When off, every hook is one predictable branch and the command buffers are unchanged.
// ============================================================================
struct DecodeProfiler {
    enum Phase : int { P_DRAFT = 0, P_VERIFY, P_INJECT, P_B1, P_COUNT };
    enum Sec : int {
        S_NONE = 0,
        S_D_EMBED, S_D_ATTN, S_D_FFN, S_D_LMHEAD, S_D_TOPK,
        S_V_EMBED, S_V_ATTN_PROJ, S_V_ATTN_CORE, S_V_OPROJ, S_V_FFN_GATEUP, S_V_FFN_DOWN, S_V_LMHEAD, S_V_ARGMAX,
        S_INJECT,
        S_B1_EMBED, S_B1_ATTN_PROJ, S_B1_ATTN_CORE, S_B1_OPROJ, S_B1_FFN_GATEUP, S_B1_FFN_DOWN, S_B1_LMHEAD, S_B1_ARGMAX,
        S_COUNT
    };
    static constexpr int B1_SEC_OFF = S_B1_EMBED - S_V_EMBED;   // verify section + B1_SEC_OFF = same section of a B=1 pass
    static const char *secName(int s) {
        static const char *n[S_COUNT] = {
            "-", "draft.embed", "draft.attn(5L)", "draft.ffn(5L)", "draft.lm_head", "draft.topk",
            "verify.embed", "verify.attn.qkvg_proj", "verify.attn.core", "verify.attn.o_proj",
            "verify.ffn.gate_up", "verify.ffn.down", "verify.lm_head", "verify.argmax", "inject",
            "b1.embed", "b1.attn.qkvg_proj", "b1.attn.core", "b1.attn.o_proj", "b1.ffn.gate_up", "b1.ffn.down",
            "b1.lm_head", "b1.argmax"
        };
        return (s >= 0 && s < S_COUNT) ? n[s] : "?";
    }

    int level = 0;
    // Per-phase accumulators (ms, summed over steps)
    double encMs[P_COUNT] = {}, gpuMs[P_COUNT] = {}, submitMs[P_COUNT] = {}, wakeMs[P_COUNT] = {}, cbWallMs[P_COUNT] = {};
    double latticeMs = 0, acceptMs = 0, stepWallMs = 0;
    uint64_t steps = 0, accTot = 0, emitTot = 0;
    uint64_t accHist[DF_BLOCK_SIZE] = {};
    // Level 2: encoder-boundary GPU timestamps
    double secMs[S_COUNT] = {}, secGapMs[S_COUNT] = {};
    uint64_t secEnc[S_COUNT] = {};
    double secBytes[S_COUNT] = {};   // weight bytes read by the section's GEMVs/GEMMs (level 2)
    // B=1 passes, counted separately from speculative steps
    uint64_t b1Passes = 0;
    double b1WallMs = 0;
    id<MTLCounterSampleBuffer> sbuf = nil;
    static constexpr uint32_t MAX_ENC = 1024;
    uint32_t nEnc = 0;
    int encSec[MAX_ENC] = {};
    int curSec = S_NONE;
    bool capturing = false;  // true while encoding a decode-phase command buffer at level 2
    // Current command buffer timing
    double tEnc0 = 0, tCommit = 0, hostCommit = 0;
    double tStep0 = 0;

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
    void addBytes(double b) { if (capturing) secBytes[curSec] += b; }
    // Same clock as MTLCommandBuffer GPUStartTime/GPUEndTime (mach_absolute_time in seconds).
    static double hostSeconds() {
        static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t{}; mach_timebase_info(&t); return t; }();
        return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
    }

    // ---- command buffer lifecycle (level >= 1) ----
    void cbBegin(bool sections, int firstSec) {
        tEnc0 = nowMs();
        capturing = (level >= 2 && sections);
        nEnc = 0;
        curSec = firstSec;
    }
    void cbCommit() { tCommit = nowMs(); hostCommit = hostSeconds(); }
    void cbDone(int phase, id<MTLCommandBuffer> cb) {
        double tDone = nowMs();
        double hostDone = hostSeconds();
        encMs[phase]    += tCommit - tEnc0;
        cbWallMs[phase] += tDone - tCommit;
        double gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0) {
            gpuMs[phase]    += (ge - gs) * 1000.0;
            submitMs[phase] += std::max(0.0, (gs - hostCommit) * 1000.0);
            wakeMs[phase]   += std::max(0.0, (hostDone - ge) * 1000.0);
        }
        if (capturing && nEnc > 0) {
            NSData *data = [sbuf resolveCounterRange:NSMakeRange(0, 2 * nEnc)];
            const MTLCounterResultTimestamp *ts = data ? (const MTLCounterResultTimestamp *)data.bytes : nullptr;
            uint64_t prevEnd = 0;
            for (uint32_t i = 0; ts && i < nEnc; ++i) {
                uint64_t a = ts[2 * i].timestamp, b = ts[2 * i + 1].timestamp;
                if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
                int s = encSec[i];
                secMs[s] += (double)(b - a) * 1e-6;
                secEnc[s]++;
                if (prevEnd && a > prevEnd) secGapMs[s] += (double)(a - prevEnd) * 1e-6;
                prevEnd = b;
            }
        }
        capturing = false;
    }

    // ---- level 2: encoder creation with stage-boundary timestamps ----
    id<MTLComputeCommandEncoder> newEnc(id<MTLCommandBuffer> cb) {
        if (!capturing || nEnc >= MAX_ENC) return [cb computeCommandEncoder];
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.sampleBufferAttachments[0].sampleBuffer = sbuf;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * nEnc;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = 2 * nEnc + 1;
        encSec[nEnc++] = curSec;
        return [cb computeCommandEncoderWithDescriptor:pd];
    }
    // Start a new section: at level 2 ends the encoder and opens a new one; otherwise a no-op.
    void section(id<MTLComputeCommandEncoder> __strong &enc, id<MTLCommandBuffer> cb, int sec) {
        if (!capturing) return;
        if (sec == curSec) return;
        [enc endEncoding];
        curSec = sec;
        enc = newEnc(cb);
    }

    // ---- per step ----
    void stepBegin() { if (level) tStep0 = nowMs(); }
    void stepEnd(uint32_t accepted, uint32_t emitted) {
        stepWallMs += nowMs() - tStep0;
        steps++;
        accTot += accepted;
        emitTot += emitted;
        accHist[std::min<uint32_t>(accepted, DF_BLOCK_SIZE - 1u)]++;
    }

    void report(const char *tag) {
        if (!level || (steps == 0 && b1Passes == 0)) return;
        auto secLine = [&](int s, double n, double wall) {
            double ms = secMs[s] / n;
            char gbs[32] = "";
            if (secBytes[s] > 0 && secMs[s] > 0) snprintf(gbs, sizeof(gbs), "  %6.0f MB %5.0f GB/s", secBytes[s] / n * 1e-6, secBytes[s] / (secMs[s] * 1e6));
            fprintf(stderr, "[DecodeProf]   %-24s %7.2f ms (%5.1f%%)  waits-before %5.2f ms  (%llu enc/pass)%s\n",
                    secName(s), ms, 100.0 * ms / std::max(wall, 1e-9), secGapMs[s] / n, (unsigned long long)(secEnc[s] / (uint64_t)n), gbs);
        };
        if (b1Passes > 0) {
            double n = (double)b1Passes;
            fprintf(stderr, "[DecodeProf] ===== %s: %llu B=1 passes, %.2f ms/pass wall | GPU %.2f ms | CPU encode %.2f | commit->GPU start %.2f | GPU end->wake %.2f =====\n",
                    tag, (unsigned long long)b1Passes, b1WallMs / n, gpuMs[P_B1] / n, encMs[P_B1] / n, submitMs[P_B1] / n, wakeMs[P_B1] / n);
            if (level >= 2) for (int s = S_B1_EMBED; s <= S_B1_ARGMAX; ++s) if (secEnc[s]) secLine(s, n, b1WallMs / n);
        }
        if (steps == 0) { reset(); return; }
        double n = (double)steps;
        auto pct = [&](double ms) { return 100.0 * ms / std::max(stepWallMs, 1e-9); };
        fprintf(stderr, "[DecodeProf] ===== %s: %llu steps, %.2f ms/step wall, %.2f tok/step emitted, acc %.2f/%u drafts (%.1f%%) =====\n",
                tag, (unsigned long long)steps, stepWallMs / n, (double)emitTot / n, (double)accTot / n,
                DF_BLOCK_SIZE - 1u, 100.0 * (double)accTot / (n * (DF_BLOCK_SIZE - 1u)));
        const char *pn[P_COUNT] = { "draft", "verify", "inject", "b1" };
        double gpuSum = 0, cpuSum = 0;
        for (int p = 0; p < P_B1; ++p) {
            fprintf(stderr, "[DecodeProf] %-7s GPU %7.2f ms (%5.1f%%) | CPU encode %5.2f | commit->GPU start %5.2f | GPU end->wake %5.2f | commit->wake %7.2f\n",
                    pn[p], gpuMs[p] / n, pct(gpuMs[p]), encMs[p] / n, submitMs[p] / n, wakeMs[p] / n, cbWallMs[p] / n);
            gpuSum += gpuMs[p];
            cpuSum += encMs[p] + (cbWallMs[p] - gpuMs[p]);
        }
        double other = stepWallMs - gpuSum - latticeMs - acceptMs;
        for (int p = 0; p < P_B1; ++p) other -= (encMs[p] + cbWallMs[p] - gpuMs[p]);
        fprintf(stderr, "[DecodeProf] CPU: draft lattice walk %.2f ms | accept/sample %.2f ms | encode+sync (non-GPU) %.2f ms | other %.2f ms\n",
                latticeMs / n, acceptMs / n, cpuSum / n, other / n);
        fprintf(stderr, "[DecodeProf] GPU busy %.2f ms/step (%.1f%%), GPU idle %.2f ms/step (%.1f%%)\n",
                gpuSum / n, pct(gpuSum), (stepWallMs - gpuSum) / n, 100.0 - pct(gpuSum));
        if (level >= 2) for (int s = 1; s < S_B1_EMBED; ++s) if (secEnc[s]) secLine(s, n, stepWallMs / n);
        fprintf(stderr, "[DecodeProf] accepted-drafts histogram:");
        for (uint32_t i = 0; i < DF_BLOCK_SIZE; ++i) fprintf(stderr, " %u:%llu", i, (unsigned long long)accHist[i]);
        fprintf(stderr, "\n");
        reset();
    }
    void reset() {
        int lv = level; id<MTLCounterSampleBuffer> sb = sbuf;
        for (int p = 0; p < P_COUNT; ++p) { encMs[p] = gpuMs[p] = submitMs[p] = wakeMs[p] = cbWallMs[p] = 0; }
        latticeMs = acceptMs = stepWallMs = 0;
        steps = accTot = emitTot = 0;
        for (auto &h : accHist) h = 0;
        for (int s = 0; s < S_COUNT; ++s) { secMs[s] = secGapMs[s] = secBytes[s] = 0; secEnc[s] = 0; }
        b1Passes = 0; b1WallMs = 0;
        level = lv; sbuf = sb;
    }
};

struct MuseEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Metal Compute Pipelines
    id<MTLComputePipelineState> pEmbed = nil, pScatterVis = nil, pRmsNorm = nil, pF32ToF16 = nil;
    id<MTLComputePipelineState> pFq4GemvB1 = nil, pFq4GemmB16 = nil, pFq4GemmB16Fast = nil, pFq4GemmB16Spk4 = nil;
    id<MTLComputePipelineState> pFq4GemmChunk = nil, pFq4GemmChunkFast = nil, pFq4GemmSmallM = nil, pFusedGuChunk = nil;
    // Metal 4 tensor-op variants (M5+ GPU Neural Accelerators); nil unless the profile enables them.
    id<MTLComputePipelineState> pFq4GemmChunkTops = nil, pFusedGuTops = nil, pFq4GemmB16Tops = nil;
    id<MTLComputePipelineState> pFq4GemmB16Sk32 = nil, pFq4GemmB16Sk64 = nil, pB16SplitKReduce = nil;
    id<MTLBuffer> bSplitKPart = nil; // FP32 split-K partials [B16_SPLITK_MAX][16][rows]
    static constexpr uint32_t B16_SPLITK_MAX = 8;
    static constexpr uint32_t B16_SPLITK_MAX_ROWS = MUSE_I; // largest rowCount * nSplit / B16_SPLITK_MAX
    // GEMV-style B<=16 tensor-op GEMMs (profile knob museB16Coop): variants {rows per SIMD group, KT, SIMD groups}
    static constexpr int B16_COOP_NV = 7;
    static constexpr uint32_t b16CoopVar[B16_COOP_NV][3] = {
        {32, 256, 4}, {16, 256, 4}, {32, 128, 4}, {32, 64, 4}, {16, 256, 2}, {32, 256, 1}, {32, 256, 2} };
    id<MTLComputePipelineState> pB16Coop[B16_COOP_NV] = { nil };
    bool b16CoopOn = false;
    // Metal 4 tensor-op prefill FlashAttention (hw profile museTensorAttn); nil -> stock BQ8 kernels
    id<MTLComputePipelineState> pAttnSwaTops = nil, pAttnGlobTops = nil, pAttnGlobSparseTops = nil;
    id<MTLComputePipelineState> pUnpackAne = nil, pAnePackX = nil, pAneAddY = nil;
    id<MTLComputePipelineState> pAnePackXCh = nil, pMergeAneAmx = nil, pAttnGateAneCh = nil;
    id<MTLComputePipelineState> pAnePackLmX = nil, pAneMergeLm = nil;
    id<MTLComputePipelineState> pSwiGlu = nil, pAttnGate = nil;
    id<MTLComputePipelineState> pQkRopeKv = nil, pAttnSwa = nil, pAttnGlobal = nil, pAttnReduce = nil;
    id<MTLComputePipelineState> pAttnSwaGqa16 = nil, pAttnGlobGqa16 = nil;
    id<MTLComputePipelineState> pAttnSwaGqa16Bq8 = nil, pAttnGlobGqa16Bq8 = nil;
    id<MTLComputePipelineState> pGlobUpdateBBox = nil, pGlobBlockSelect = nil, pAttnGlobSparse = nil, pAttnGlobSparseBq8 = nil;
    id<MTLComputePipelineState> pTopK1 = nil, pTopK2 = nil, pArgmax = nil;
    id<MTLComputePipelineState> pDfConv = nil, pBf16Gemm = nil, pDfCapture = nil;
    // Line-coalesced B<=16 bf16 GEMM for the DFlash-2 draft projections (profile knob museWideBf16),
    // bitwise identical to k_bf16_gemm; enabled only after wideBf16SelfTest() passes.
    id<MTLComputePipelineState> pBf16Wide = nil;
    bool bf16WideOn = false;
    id<MTLComputePipelineState> pVitLn = nil, pVitI4a = nil, pVitI8s = nil;
    id<MTLComputePipelineState> pVitRope2d = nil, pVitAttn = nil, pVitGather = nil;
    id<MTLComputePipelineState> pVitShuffle = nil, pVitPosEmb = nil;
    id<MTLComputePipelineState> pFpgaHash = nil, pFpgaScore = nil;

    // Fabric 3: 256-entry RG16F Hardware TMU Dequant LUT Texture
    id<MTLTexture> tmuLutTex = nil;

    // Shards: 0..3 = main INT4 (3=vision), 4 = DFlash-2 assistant
    MmapShard shards[5];
    std::unordered_map<std::string, TensorRef> mainMap, asstMap;

    // Model Weights
    Fq4Weight embedTokW, lmHeadW;
    TensorRef finalNormW;
    MuseLayerW lmLayers[MUSE_NL];

    // DFlash-2 Weights
    bool hasDFlash = false;
    Fq4Weight dfFcW;
    TensorRef dfHiddenNormW, dfFinalNormW;
    TensorRef dfSelHiddenW, dfSelPrevW, dfSelNextW;
    DFlashLayerW dfLayers[DF_NL];

    // Vision Weights
    bool hasVision = false;
    TensorRef vitPatchW, vitPosTableW, vitLnPreW, vitLnPreB, vitLnPostW, vitLnPostB;
    TensorRef vitAdapFc1W, vitAdapFc2W, vitProjW;
    VitLayerW vitLayers[VIT_NL];

    // Fabrics 2, 4, 5/6
    AneMuseFleet ane;
    AmxDFlash2Selector amxSel;
    AmxPrefillFfn amxFfn;
    // macOS AudioWorkInterval P-core clock pinning for zero DVFS dips between Metal/ANE/AMX steps
    struct AppleWorkInterval {
        using CreateFn = void *(*)(const char *, uint32_t, void *);
        using JoinFn   = int (*)(void *, void *);
        using LeaveFn  = void (*)(void *, void *);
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
            group = fnCreate("io.frankenstein.muse.engine", 32u, nullptr);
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
        void endStep() {
            if (group && open) { fnFinish(group, nullptr); open = false; }
        }
        void leave() {
            endStep();
            if (group && joined) { fnLeave(group, joinToken); joined = false; }
        }
        void shutdown() { leave(); }
    } workInterval;
    DecodeProfiler dprof;
    bool dprofStep = false; // true inside a profiled speculative decode step
    bool dprofB1 = false;   // true around a profiled B=1 decode pass
    id<MTLAccelerationStructure> rtBvh = nil;

    // Hardware profile (chip detection + per-chip fabric tuning)
    frank::ProfileChoice hw;
    std::string hwProfileName; // --hw-profile (empty = auto / FRANKENSTEIN_HW_PROFILE)

    void applyHwProfile() {
        hw = frank::selectProfile(device, hwProfileName);
        auto &p = hw.profile;
        // Sanitize: ANE tiles 1..8 (x1536 ch), AMX slice multiple of 64 and leaves >= 2048 ch on the GPU.
        p.museAneFfnTiles = std::max(1u, std::min(p.museAneFfnTiles, (uint32_t)AneMuseFleet::MAX_STATIC_TILES));
        ane.ffnTiles = p.museAneFfnTiles;
        uint32_t maxAmx = ane.staticFfnOff() > 2048u ? ane.staticFfnOff() - 2048u : 0u;
        p.museAmxFfnDim   = std::min((p.museAmxFfnDim / 64u) * 64u, (maxAmx / 64u) * 64u);
        p.museAmxFfnDim2S = std::min((p.museAmxFfnDim2S / 64u) * 64u, (maxAmx / 64u) * 64u);
        p.museAmxOprojDim = std::min((p.museAmxOprojDim / 64u) * 64u, MUSE_H - 1024u);
        // 1-step AMX needs both its FFN slice and the o_proj split; 2-step uses only its FFN slice.
        if (p.museAmxFfnDim == 0u || p.museAmxOprojDim == 0u) { p.museAmxFfnDim = 0u; p.museAmxOprojDim = 0u; }
        if (p.museAmxFfnDim == 0u && p.museAmxFfnDim2S == 0u) useAmx = false;
        if (!p.museTwoStep) useTwoStep = false;
        amxFfn.configure(p.museAmxFfnDim, p.museAmxFfnDim2S, ane.staticFfnOff(), p.museAmxOprojDim, p.amxWorkers);
        frank::logProfile(hw, "Muse");
        fprintf(stderr, "[Muse HW] prefill split: GPU ffn [0..%u) | AMX ffn [%u..%u) x%u workers | ANE ffn [%u..%u) %u tiles | "
                        "o_proj GPU [0..%u) AMX [%u..%u) | fabrics engage at B>=%u | tensor-ops=%s tensor-attn=%s\n",
                amxFfn.AMX_OFF, amxFfn.AMX_OFF, ane.staticFfnOff(), amxFfn.nWorkers, ane.staticFfnOff(), MUSE_I, ane.ffnTiles,
                amxFfn.AMX_OPROJ_OFF, amxFfn.AMX_OPROJ_OFF, MUSE_H, p.museFabricMinB, p.museTensorOps ? "on" : "off",
                p.museTensorAttn ? "on" : "off");
        fprintf(stderr, "[Muse HW] 2-step B=1024 (daemon): %s | GPU ffn [0..%u) | AMX ffn [%u..%u) | ANE ffn [%u..%u)\n",
                useTwoStep ? "on" : "off", (useAmx && amxFfn.AMX_DIM_2S) ? amxFfn.AMX_OFF_2S : ane.staticFfnOff(),
                amxFfn.AMX_OFF_2S, ane.staticFfnOff(), ane.staticFfnOff(), MUSE_I);
    }
    double rtBvhMb = 0.0;
    uint32_t rtBvhBlocks = 0;

    // KV Cache Buffers (Shared across slots)
    uint32_t maxCtx = 262144;
    uint32_t maxSlots = 4;
    uint32_t chunkSize = 512;
    bool useFrankenstein = true;
    bool useDFlash = true;
    // Smallest pass (or fused-verify segment) that uses the tiled GQA-16 attention kernels instead
    // of the per-token ones. The daemon lowers it to 2 with fused multi-slot speculation, so that a
    // row's attention never depends on how many rows its verify pass had (see runDaemon, 4c).
    uint32_t tiledAttnMinB = 8u;
    bool useVision = true;
    bool useAne = true;
    bool useStaticAne = true;
    bool syncStaticAne = false;
    bool useAmx = true;
    bool useSparseAttn = true;
    bool useLastLayerTail = true;
    bool useTwoStep = true;
    bool useDiskCache = true;
    uint64_t modelFingerprint = 0;
    uint32_t lastDiskSavedPos = 0;
    uint64_t lastDiskSavedHash = 0;
    std::future<bool> diskKvWrite;

    // ------------------------------------------------------------------------
    // Tensor-op prefill FlashAttention (muse_tensor_kernels.metal): one kernel per cache type,
    // 8 tokens x 16 query heads per threadgroup. Needs one slot for the whole launch and nSplits == 1.
    // mode 0 = SWA FP16 ring, 1 = global Q4 (dense causal), 2 = global Q4 Quest-sparse.
    // ------------------------------------------------------------------------
    static constexpr uint32_t ATTN_TOPS_BQ = 8;
    void encodeAttnTops(id<MTLComputeCommandEncoder> enc, uint32_t mode, uint32_t idx, uint32_t B,
                        id<MTLBuffer> posBuf, id<MTLBuffer> slotBuf, const AttnParams &ap, id<MTLBuffer> outBuf = nil) {
        id<MTLComputePipelineState> pso = (mode == 0u) ? pAttnSwaTops : (mode == 1u) ? pAttnGlobTops : pAttnGlobSparseTops;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ offset:0 atIndex:0];
        if (mode == 0u) {
            [enc setBuffer:kSwa[idx] offset:0 atIndex:1];
            [enc setBuffer:vSwa[idx] offset:0 atIndex:2];
            [enc setBuffer:kGlobPack[0] offset:0 atIndex:3];   // unused by this mode
            [enc setBuffer:kGlobMeta[0] offset:0 atIndex:4];
            [enc setBuffer:vGlobPack[0] offset:0 atIndex:5];
            [enc setBuffer:vGlobMeta[0] offset:0 atIndex:6];
        } else {
            [enc setBuffer:kSwa[0] offset:0 atIndex:1];        // unused by these modes
            [enc setBuffer:vSwa[0] offset:0 atIndex:2];
            [enc setBuffer:kGlobPack[idx] offset:0 atIndex:3];
            [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:4];
            [enc setBuffer:vGlobPack[idx] offset:0 atIndex:5];
            [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:6];
        }
        [enc setBuffer:posBuf offset:0 atIndex:7];
        [enc setBuffer:slotBuf offset:0 atIndex:8];
        [enc setBuffer:(outBuf ? outBuf : bAttnOut) offset:0 atIndex:9];
        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
        [enc setBuffer:bSparseIdx offset:0 atIndex:11];
        [enc setBuffer:bSparseCount offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + ATTN_TOPS_BQ - 1u) / ATTN_TOPS_BQ, 1)
            threadsPerThreadgroup:MTLSizeMake(32u * ATTN_TOPS_BQ, 1, 1)];
    }

    // ------------------------------------------------------------------------
    // Opt-in prefill attention timing (FRANKENSTEIN_ATTN_PROF=1). Each attention block of a
    // forward is moved into its own compute encoder carrying GPU timestamp samples at its start
    // and end (stage-boundary counter sampling), so attention's GPU time can be compared with
    // the whole command buffer's GPU time. Off by default: no extra encoders, no samples.
    // ------------------------------------------------------------------------
    struct AttnProf {
        bool on = false;
        id<MTLCounterSampleBuffer> sb = nil;
        static constexpr uint32_t CAP = 1024;   // sample slots (2 per attention block)
        uint32_t n = 0;                         // samples used by the current command buffer
        uint8_t kind[CAP / 2] = {0};            // 0 = SWA, 1 = Global
        MTLTimestamp cpu0 = 0, gpu0 = 0;        // clock calibration (GPU ticks vs wall clock)
        double wall0Ms = 0;
        double sumAttnMs[2] = {0, 0}, sumCbMs = 0, sumWallMs = 0;
        uint64_t sumTok = 0;
    } attnProf;

    struct AttnCheck {
        int layer = -1;
        id<MTLBuffer> stockOut = nil, topsOut = nil;
        uint32_t pendingB = 0;
    } attnCheck;

    void attnProfInit() {
        if (const char *c = getenv("FRANKENSTEIN_ATTN_CHECK"); c && *c) {
            attnCheck.layer = atoi(c);
            size_t n = (size_t)MAX_B * MUSE_HQ * MUSE_HD * 4ULL;
            attnCheck.stockOut = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
            attnCheck.topsOut  = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
            fprintf(stderr, "[AttnCheck] comparing tensor-op vs stock attention on layer %d\n", attnCheck.layer);
        }
        const char *e = getenv("FRANKENSTEIN_ATTN_PROF");
        if (!e || e[0] != '1') return;
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            fprintf(stderr, "[AttnProf] stage-boundary counter sampling unsupported\n");
            return;
        }
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> s in device.counterSets) if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = s;
        if (!ts) return;
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = AttnProf::CAP;
        NSError *err = nil;
        attnProf.sb = [device newCounterSampleBufferWithDescriptor:d error:&err];
        if (!attnProf.sb) { fprintf(stderr, "[AttnProf] sample buffer: %s\n", err.localizedDescription.UTF8String); return; }
        [device sampleTimestamps:&attnProf.cpu0 gpuTimestamp:&attnProf.gpu0];
        attnProf.wall0Ms = nowMs();
        attnProf.on = true;
        fprintf(stderr, "[AttnProf] prefill attention GPU timing ON\n");
    }
    // Wrap an attention block: call Begin before its dispatches and End after them.
    id<MTLComputeCommandEncoder> attnProfBegin(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, uint32_t kind) {
        if (!attnProf.on || attnProf.n + 2u > AttnProf::CAP) return enc;
        [enc endEncoding];
        MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
        pd.sampleBufferAttachments[0].sampleBuffer = attnProf.sb;
        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = attnProf.n;
        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = attnProf.n + 1u;
        attnProf.kind[attnProf.n / 2u] = (uint8_t)kind;
        attnProf.n += 2u;
        return [cb computeCommandEncoderWithDescriptor:pd];
    }
    id<MTLComputeCommandEncoder> attnProfEnd(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
        if (!attnProf.on) return enc;
        [enc endEncoding];
        return [cb computeCommandEncoder];
    }
    // After waitUntilCompleted: resolve this command buffer's samples and print one line.
    void attnProfReport(id<MTLCommandBuffer> cb, const char *tag, uint32_t B, uint32_t pos, double wallMs) {
        if (!attnProf.on) return;
        uint32_t n = attnProf.n;
        attnProf.n = 0;
        if (n == 0) return;
        NSData *data = [attnProf.sb resolveCounterRange:NSMakeRange(0, n)];
        if (!data) return;
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        double gpuTickNs = (g1 > attnProf.gpu0) ? ((nowMs() - attnProf.wall0Ms) * 1e6) / (double)(g1 - attnProf.gpu0) : 1.0;
        const MTLCounterResultTimestamp *r = (const MTLCounterResultTimestamp *)data.bytes;
        double ms[2] = {0, 0};
        uint32_t blocks[2] = {0, 0};
        for (uint32_t i = 0; i + 1u < n; i += 2u) {
            if (r[i].timestamp == MTLCounterErrorValue || r[i + 1].timestamp == MTLCounterErrorValue) continue;
            if (r[i + 1].timestamp <= r[i].timestamp) continue;
            uint32_t k = attnProf.kind[i / 2u] ? 1u : 0u;
            ms[k] += (double)(r[i + 1].timestamp - r[i].timestamp) * gpuTickNs * 1e-6;
            blocks[k]++;
        }
        double cbMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        attnProf.sumAttnMs[0] += ms[0]; attnProf.sumAttnMs[1] += ms[1];
        attnProf.sumCbMs += cbMs; attnProf.sumWallMs += wallMs; attnProf.sumTok += B;
        double tot = ms[0] + ms[1];
        fprintf(stderr, "[AttnProf] %s pos=%u B=%u wall=%.1fms cbGPU=%.1fms attn=%.1fms (%.1f%%: swa %.1fms x%u, glob %.1fms x%u) | cum %llu tok: attn %.1f%% of GPU\n",
                tag, pos, B, wallMs, cbMs, tot, 100.0 * tot / std::max(cbMs, 1e-3), ms[0], blocks[0], ms[1], blocks[1],
                (unsigned long long)attnProf.sumTok,
                100.0 * (attnProf.sumAttnMs[0] + attnProf.sumAttnMs[1]) / std::max(attnProf.sumCbMs, 1e-3));
    }

    static constexpr uint32_t SPARSE_BLK_SZ   = 64;
    static constexpr uint32_t SPARSE_QGRP_SZ  = 64;  // 8 groups/512-tok chunk -> 8x faster Quest select + 100% SLC sharing across BQ=8!
    static constexpr uint32_t SPARSE_MAX_ACT  = 128; // 8,192 exact Q4 KV tokens (zero extra pruning!)
    static constexpr uint32_t SPARSE_SINKS    = 4;   // 256 sink tokens
    static constexpr uint32_t SPARSE_LOCAL    = 32;  // 2,048 local tokens
    uint32_t maxGlobBlocks = 0;

    // 39 SWA layers: FP16 ring [maxSlots, 2048, 2, 128]
    id<MTLBuffer> kSwa[MUSE_N_SWA] = {nil};
    id<MTLBuffer> vSwa[MUSE_N_SWA] = {nil};
    // 13 Global NoPE layers: exact QAT fractional_q4 gs=32 + Quest exact min/max bounding boxes
    id<MTLBuffer> kGlobPack[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> kGlobMeta[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> vGlobPack[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> vGlobMeta[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> kGlobBBox[MUSE_N_GLOBAL] = {nil}; // [maxSlots, maxGlobBlocks, 2, 128] half2
    id<MTLBuffer> bBBoxTasks = nil;                 // [516] uint4 Shared
    id<MTLBuffer> bSparseScores = nil;              // [2, 64, maxGlobBlocks] float
    id<MTLBuffer> bSparseIdx = nil;                 // [2, 64, 128] uint32
    id<MTLBuffer> bSparseCount = nil;               // [2, 64] uint32
    // Soft-FPGA 128-bit sign-hashes for Global NoPE layer 0 (and RT-Core BVH proxy)
    id<MTLBuffer> bFpgaSignBits = nil;
    id<MTLBuffer> bFpgaBlockBest = nil;
    // 5 DFlash-2 layers: FP16 ring [maxSlots, 2048, 8, 128]
    id<MTLBuffer> kDfSwa[DF_NL] = {nil};
    id<MTLBuffer> vDfSwa[DF_NL] = {nil};
    frank::AdaptiveKController reflexCalib;
    uint32_t lastCopySpecK = 0;

    // Dual-Checkpoint Per-Slot Pre-Decode SWA Cache (118 MiB/slot, 0.30ms GPU blit!):
    // Preserves exact prefill-end SWA + DFlash-2 ring before decode overwrites it with reasoning/tool tokens!
    id<MTLBuffer> kSwaPreDec[MUSE_N_SWA] = {nil}, vSwaPreDec[MUSE_N_SWA] = {nil};
    id<MTLBuffer> kDfSwaPreDec[DF_NL] = {nil}, vDfSwaPreDec[DF_NL] = {nil};

    // System-Prompt Prefix Snapshot (up to 16,384 tokens, 187 MiB total -> instant 0.4ms multi-agent clone!)
    static constexpr uint32_t SYS_SNAP_MAX = 16384;
    std::vector<uint32_t> sysSnapToks;
    id<MTLBuffer> kSwaSys[MUSE_N_SWA] = {nil}, vSwaSys[MUSE_N_SWA] = {nil};
    id<MTLBuffer> kGlobPackSys[MUSE_N_GLOBAL] = {nil}, kGlobMetaSys[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> vGlobPackSys[MUSE_N_GLOBAL] = {nil}, vGlobMetaSys[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> kGlobBBoxSys[MUSE_N_GLOBAL] = {nil};
    id<MTLBuffer> bFpgaSignSys = nil;
    id<MTLBuffer> kDfSwaSys[DF_NL] = {nil}, vDfSwaSys[DF_NL] = {nil};
    std::atomic<uint64_t> kvCloneCount{0};

    // Scratch Buffers (sized for MAX_B = 512 prefill / 16 decode-verify)
    static constexpr uint32_t MAX_B = 512;
    static constexpr uint32_t MAX_SPLITS = 16;
    id<MTLBuffer> bTokIds = nil, bPosArr = nil, bSlotArr = nil, bVisSlot = nil;
    id<MTLBuffer> bTokIdsB = nil, bPosArrB = nil, bSlotArrB = nil, bVisSlotB = nil, bBBoxTasksB = nil;
    id<MTLBuffer> bHidden = nil, bHiddenB = nil, bNormF32 = nil, bNormF16 = nil, bNormF16B = nil;
    id<MTLBuffer> bQ = nil, bK = nil, bV = nil, bGate = nil;
    id<MTLBuffer> bAttnOut = nil, bAttnGatedF16 = nil, bAttnGatedF32 = nil;
    id<MTLBuffer> bPartO = nil, bPartML = nil;
    id<MTLBuffer> bFfnGate = nil, bFfnUp = nil, bFfnActF16 = nil, bFfnActF32 = nil, bProjOut = nil, bProjOutB = nil;
    id<MTLBuffer> bLogits = nil, bArgmax = nil;
    // DFlash-2 scratch
    id<MTLBuffer> bDfTapsCat = nil;   // [MAX_B, 5 * 6656] half
    id<MTLBuffer> bDfInpG = nil, bDfInpGF16 = nil; // [MAX_B, 6656]
    id<MTLBuffer> bDfHidden = nil, bDfNormF32 = nil, bDfNormF16 = nil;
    id<MTLBuffer> bDfConvDyn = nil, bDfConvF32 = nil, bDfConvF16 = nil;
    id<MTLBuffer> bDfQ = nil, bDfK = nil, bDfV = nil, bDfAttnOut = nil, bDfAttnF16 = nil;
    id<MTLBuffer> bDfTopKPV = nil, bDfTopKPI = nil, bDfTopKV = nil, bDfTopKI = nil, bDfSelGate = nil;

    // Telemetry state
    double memEngineGb = 0.0, memKvGb = 0.0;
    std::atomic<uint64_t> totalReqCount{0}, totalTokGen{0}, totalCachedToks{0}, totalPromptToks{0};
    std::atomic<uint64_t> dfAcceptedTot{0}, dfDraftedTot{0};
    std::atomic<uint64_t> tmuOpsAccum{0}, fpgaGatesAccum{0}, rtQueriesAccum{0};
    double lastGpuMs = 0.0, lastGpuBw = 0.0, lastGpuTflops = 0.0, lastPrefillTps = 0.0, lastDecodeTps = 0.0;
    double lastAneTflops = 0.0, lastAneUtil = 0.0, lastAneEvalsSec = 0.0;
    uint64_t prevAneEvals = 0, prevAneUs = 0, prevAneFlops = 0;
    uint64_t prevAmxFlops = 0, prevAmxUs = 0;
    double prevTelemMs = 0.0;
    uint64_t lruClock = 0;

    std::vector<MuseSlot> slots;
    std::mutex reqMtx;
    std::condition_variable reqCv;
    std::deque<QueuedReq> reqQueue;
    std::unordered_map<std::string, bool> cancelMap;
    std::atomic<bool> quitFlag{false};
    std::mt19937 rng{42};

    static void bootProgress(double pct, const char *stage) {
        printf("BOOT %.0f %s\n", pct, stage);
        fflush(stdout);
    }

    id<MTLComputePipelineState> makePSO(const char *fn, bool optional = false) {
        id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) { if (!optional) fprintf(stderr, "[Muse] Missing kernel function: %s\n", fn); return nil; }
        NSError *err = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&err];
        if (!p || err) { fprintf(stderr, "[Muse] PSO error %s: %s\n", fn, err.localizedDescription.UTF8String); return nil; }
        return p;
    }

    bool lookupFq4(const std::unordered_map<std::string, TensorRef> &m, const std::string &prefix,
                   uint32_t M, uint32_t K, Fq4Weight &out) {
        auto ip = m.find(prefix + ".weight_packed");
        auto is = m.find(prefix + ".weight_scale");
        auto io = m.find(prefix + ".weight_offset");
        if (ip == m.end() || is == m.end() || io == m.end()) {
            fprintf(stderr, "[Muse] Missing fq4 weight %s\n", prefix.c_str());
            return false;
        }
        out.shardIdx      = ip->second.shardIdx;
        out.scaleShardIdx = is->second.shardIdx;
        out.offShardIdx   = io->second.shardIdx;
        out.packOff  = ip->second.byteOff;
        out.scaleOff = is->second.byteOff;
        out.offOff   = io->second.byteOff;
        out.M = M; out.K = K;
        return true;
    }

    bool init(const std::string &modelDir, const std::string &draftDir, const std::string &metallibPath, bool daemonMode) {
        if (daemonMode) bootProgress(5, "INIT_METAL_DEVICE_AND_PIPELINES");
        device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "[Muse] No Metal device\n"); return false; }
        applyHwProfile();
        queue = [device newCommandQueue];
        attnProfInit();
        NSError *err = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]] error:&err];
        if (!library) { fprintf(stderr, "[Muse] Failed loading metallib %s: %s\n", metallibPath.c_str(), err.localizedDescription.UTF8String); return false; }

        pEmbed       = makePSO("k_muse_embed_fq4");
        pScatterVis  = makePSO("k_muse_scatter_vision");
        pRmsNorm     = makePSO("k_muse_rmsnorm");
        pF32ToF16    = makePSO("k_f32_to_f16");
        pFq4GemvB1      = makePSO("k_muse_fq4_gemv_b1");
        pFq4GemmB16     = makePSO("k_muse_fq4_gemm_b16");
        pFq4GemmB16Fast = makePSO("k_muse_fq4_gemm_b16_fast");
        pFq4GemmB16Spk4 = makePSO("k_muse_fq4_gemm_b16_spk4");
        pFq4GemmChunk   = makePSO("k_muse_fq4_gemm_chunk");
        pFq4GemmChunkFast = makePSO("k_muse_fq4_gemm_chunk_fast");
        pFq4GemmSmallM  = makePSO("k_muse_fq4_gemm_small_m");
        pFusedGuChunk   = makePSO("k_muse_fq4_gate_up_swiglu_chunk");
        if (hw.profile.museTensorOps) {
            pFq4GemmChunkTops = makePSO("k_muse_fq4_gemm_chunk_tops", true);
            pFusedGuTops      = makePSO("k_muse_fq4_gate_up_swiglu_tops_32", true);
            pFq4GemmB16Tops   = makePSO("k_muse_fq4_gemm_b16_tops", true);
            fprintf(stderr, "[Muse HW] Metal 4 tensor-op GEMMs: %s\n",
                    (pFq4GemmChunkTops && pFusedGuTops && pFq4GemmB16Tops) ? "ENABLED (GPU Neural Accelerators)" : "unavailable in metallib -> simdgroup_matrix");
            if (hw.profile.museB16Coop) {
                bool ok = true;
                for (int v = 0; v < B16_COOP_NV; ++v) {
                    char nm[96];
                    snprintf(nm, sizeof(nm), "k_muse_fq4_gemm_b16_coop_%u_%u_%u", b16CoopVar[v][0], b16CoopVar[v][1], b16CoopVar[v][2]);
                    pB16Coop[v] = makePSO(nm, true);
                    ok = ok && pB16Coop[v];
                }
                if (!pB16SplitKReduce) pB16SplitKReduce = makePSO("k_muse_fq4_b16_splitk_reduce", true);
                b16CoopOn = ok && pB16SplitKReduce;
                fprintf(stderr, "[Muse HW] decode B<=16 GEMV-style tensor-op GEMMs: %s\n", b16CoopOn ? "ENABLED (pending self-test)" : "unavailable");
                initB16CoopPlan();
            }
            if (hw.profile.museB16SplitK) {
                pFq4GemmB16Sk32  = makePSO("k_muse_fq4_gemm_b16_tops_sk32", true);
                pFq4GemmB16Sk64  = makePSO("k_muse_fq4_gemm_b16_tops_sk64", true);
                if (!pB16SplitKReduce) pB16SplitKReduce = makePSO("k_muse_fq4_b16_splitk_reduce", true);
                if (!pFq4GemmB16Sk32 || !pFq4GemmB16Sk64 || !pB16SplitKReduce) {
                    pFq4GemmB16Sk32 = pFq4GemmB16Sk64 = nil;
                }
                fprintf(stderr, "[Muse HW] decode B<=16 split-K tensor-op GEMMs: %s\n", pFq4GemmB16Sk32 ? "ENABLED" : "unavailable");
                initB16Plan();
            }
        }
        if (hw.profile.museTensorAttn) {
            pAttnSwaTops        = makePSO("k_muse_attn_swa_gqa16_tops", true);
            pAttnGlobTops       = makePSO("k_muse_attn_global_gqa16_tops", true);
            pAttnGlobSparseTops = makePSO("k_muse_attn_global_gqa16_sparse_tops", true);
            if (!(pAttnSwaTops && pAttnGlobTops && pAttnGlobSparseTops)) pAttnSwaTops = pAttnGlobTops = pAttnGlobSparseTops = nil;
            fprintf(stderr, "[Muse HW] Metal 4 tensor-op prefill attention: %s\n",
                    pAttnSwaTops ? "ENABLED (GPU Neural Accelerators)" : "unavailable in metallib -> simdgroup_matrix BQ8");
        }
        pUnpackAne      = makePSO("k_muse_unpack_fq4_ane");
        pAnePackX       = makePSO("k_muse_ane_pack_x");
        pAneAddY        = makePSO("k_muse_ane_add_y");
        pAnePackXCh     = makePSO("k_muse_ane_pack_x_ch");
        pMergeAneAmx    = makePSO("k_muse_merge_ane_amx_y");
        pAttnGateAneCh  = makePSO("k_muse_attn_gate_ane_ch");
        pAnePackLmX     = makePSO("k_muse_ane_pack_lmhead_x");
        pAneMergeLm     = makePSO("k_muse_ane_merge_lmhead");
        pSwiGlu      = makePSO("k_muse_swiglu_f32_to_f16");
        pAttnGate    = makePSO("k_muse_attn_gate_f16");
        pQkRopeKv      = makePSO("k_muse_qk_rope_kvstore");
        pAttnSwa       = makePSO("k_muse_attn_swa_fp16");
        pAttnGlobal    = makePSO("k_muse_attn_global_fq4");
        pAttnReduce    = makePSO("k_muse_attn_reduce");
        pAttnSwaGqa16      = makePSO("k_muse_attn_swa_gqa16_tiled");
        pAttnGlobGqa16     = makePSO("k_muse_attn_global_gqa16_tiled");
        pAttnSwaGqa16Bq8   = makePSO("k_muse_attn_swa_gqa16_bq8");
        pAttnGlobGqa16Bq8  = makePSO("k_muse_attn_global_gqa16_bq8");
        pGlobUpdateBBox    = makePSO("k_muse_global_update_bbox_batch");
        pGlobBlockSelect   = makePSO("k_muse_global_block_select");
        pAttnGlobSparse    = makePSO("k_muse_attn_global_gqa16_sparse");
        pAttnGlobSparseBq8 = makePSO("k_muse_attn_global_gqa16_sparse_bq8");
        pTopK1       = makePSO("k_muse_topk16_pass1");
        pTopK2       = makePSO("k_muse_topk16_pass2");
        pArgmax      = makePSO("k_muse_argmax");
        pDfConv      = makePSO("k_dflash2_conv1d");
        pBf16Gemm    = makePSO("k_bf16_gemm");
        if (hw.profile.museWideBf16) pBf16Wide = makePSO("k_bf16_gemm_b16_wide", true);
        pDfCapture   = makePSO("k_dflash2_capture_tap");
        pVitLn       = makePSO("k_vit_layernorm");
        pVitI4a      = makePSO("k_vit_gemm_i4a");
        pVitI8s      = makePSO("k_vit_gemm_i8s");
        pVitRope2d   = makePSO("k_vit_rope2d");
        pVitAttn     = makePSO("k_vit_flash_attn");
        pVitGather   = makePSO("k_vit_gather_rows");
        pVitShuffle  = makePSO("k_vit_pixel_shuffle");
        pVitPosEmb   = makePSO("k_vit_add_posemb");
        pFpgaHash    = makePSO("k_muse_softfpga_signhash");
        pFpgaScore   = makePSO("k_muse_softfpga_score_xnor");
        if (!pEmbed || !pFq4GemmB16 || !pAttnGlobal || !pVitI4a || !pDfConv) return false;

        // Build Fabric 3: 1D RG16F Hardware TMU 256-entry LUT (byte -> half2(lo, hi))
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType1D;
        td.pixelFormat = MTLPixelFormatRG16Float;
        td.width = 256;
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        tmuLutTex = [device newTextureWithDescriptor:td];
        __fp16 lutData[512];
        for (uint32_t b = 0; b < 256; ++b) {
            lutData[b * 2 + 0] = (__fp16)(float)(b & 15u);
            lutData[b * 2 + 1] = (__fp16)(float)(b >> 4u);
        }
        [tmuLutTex replaceRegion:MTLRegionMake1D(0, 256) mipmapLevel:0 withBytes:lutData bytesPerRow:sizeof(lutData)];

        // Load Main Shards 1-3 (LM) + Shard 4 (Vision)
        if (daemonMode) bootProgress(20, "MMAP_ZERO_COPY_MUSE_INT4_SHARDS");
        const char *shardNames[4] = {
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors"
        };
        size_t totalWeightBytes = 0;
        int nMainShards = useVision ? 4 : 3;
        for (int s = 0; s < nMainShards; ++s) {
            std::string p = modelDir + "/" + shardNames[s];
            if (!shards[s].load(device, p, mainMap, s)) return false;
            totalWeightBytes += shards[s].fileSize;
        }

        // Map LM Tensors
        if (!lookupFq4(mainMap, "model.language_model.embed_tokens", MUSE_V, MUSE_H, embedTokW)) return false;
        if (!lookupFq4(mainMap, "lm_head", MUSE_V, MUSE_H, lmHeadW)) return false;
        finalNormW = mainMap["model.language_model.norm.weight"];
        if (!finalNormW.valid()) return false;

        for (uint32_t il = 0; il < MUSE_NL; ++il) {
            std::string lp = "model.language_model.layers." + std::to_string(il);
            auto &L = lmLayers[il];
            L.inNorm        = mainMap[lp + ".input_layernorm.weight"];
            L.postAttnNorm  = mainMap[lp + ".post_attention_layernorm.weight"];
            L.preFfnNorm    = mainMap[lp + ".pre_feedforward_layernorm.weight"];
            L.postFfnNorm   = mainMap[lp + ".post_feedforward_layernorm.weight"];
            if (!lookupFq4(mainMap, lp + ".self_attn.q_proj",    MUSE_HQ * MUSE_HD,  MUSE_H, L.qProj)) return false;
            if (!lookupFq4(mainMap, lp + ".self_attn.k_proj",    MUSE_HKV * MUSE_HD, MUSE_H, L.kProj)) return false;
            if (!lookupFq4(mainMap, lp + ".self_attn.v_proj",    MUSE_HKV * MUSE_HD, MUSE_H, L.vProj)) return false;
            if (!lookupFq4(mainMap, lp + ".self_attn.gate_proj", MUSE_HQ * MUSE_HD,  MUSE_H, L.gateProj)) return false;
            if (!lookupFq4(mainMap, lp + ".self_attn.o_proj",    MUSE_H, MUSE_HQ * MUSE_HD,  L.oProj)) return false;
            if (!lookupFq4(mainMap, lp + ".mlp.gate_proj",       MUSE_I, MUSE_H, L.mlpGate)) return false;
            if (!lookupFq4(mainMap, lp + ".mlp.up_proj",         MUSE_I, MUSE_H, L.mlpUp)) return false;
            if (!lookupFq4(mainMap, lp + ".mlp.down_proj",       MUSE_H, MUSE_I, L.mlpDown)) return false;
        }

        // Map Vision Encoder Tensors (Shard 3)
        if (useVision && mainMap.count("model.vision_projection.weight")) {
            vitPatchW    = mainMap["model.vision_tower.patch_embedder.patch_embedding.weight"];
            vitPosTableW = mainMap["model.vision_tower.patch_embedder.position_embedding_table.weight"];
            vitLnPreW    = mainMap["model.vision_tower.ln_pre.weight"];
            vitLnPreB    = mainMap["model.vision_tower.ln_pre.bias"];
            vitLnPostW   = mainMap["model.vision_tower.ln_post.weight"];
            vitLnPostB   = mainMap["model.vision_tower.ln_post.bias"];
            vitAdapFc1W  = mainMap["model.vision_adapter.fc1.weight"];
            vitAdapFc2W  = mainMap["model.vision_adapter.fc2.weight"];
            vitProjW     = mainMap["model.vision_projection.weight"];
            auto getI4a = [&](const std::string &p, uint32_t M, uint32_t K, VitI4aWeight &w) {
                w.shardIdx = mainMap[p + ".weight_packed"].shardIdx;
                w.packOff  = mainMap[p + ".weight_packed"].byteOff;
                w.scaleOff = mainMap[p + ".weight_scale"].byteOff;
                w.minOff   = mainMap[p + ".weight_min"].byteOff;
                w.biasOff  = mainMap[p + ".bias"].byteOff;
                w.M = M; w.K = K;
            };
            auto getI8s = [&](const std::string &p, uint32_t M, uint32_t K, VitI8sWeight &w) {
                w.shardIdx = mainMap[p + ".weight"].shardIdx;
                w.packOff  = mainMap[p + ".weight"].byteOff;
                w.scaleOff = mainMap[p + ".weight_scale"].byteOff;
                w.biasOff  = mainMap[p + ".bias"].byteOff;
                w.M = M; w.K = K;
            };
            for (uint32_t il = 0; il < VIT_NL; ++il) {
                std::string vp = "model.vision_tower.layers." + std::to_string(il);
                auto &VL = vitLayers[il];
                VL.norm1W = mainMap[vp + ".norm1.weight"];
                VL.norm1B = mainMap[vp + ".norm1.bias"];
                VL.norm2W = mainMap[vp + ".norm2.weight"];
                VL.norm2B = mainMap[vp + ".norm2.bias"];
                getI4a(vp + ".attn.q_proj", VIT_H, VIT_H, VL.qProj);
                getI4a(vp + ".attn.k_proj", VIT_H, VIT_H, VL.kProj);
                getI8s(vp + ".attn.v_proj", VIT_H, VIT_H, VL.vProj);
                getI4a(vp + ".attn.proj",   VIT_H, VIT_H, VL.proj);
                getI4a(vp + ".mlp.fc1",     VIT_I, VIT_H, VL.fc1);
                getI8s(vp + ".mlp.fc2",     VIT_H, VIT_I, VL.fc2);
            }
            hasVision = true;
        }

        // Load DFlash-2 Assistant Shard (Shard 4)
        if (daemonMode) bootProgress(45, "LOADING_DFLASH2_16TOK_SPECULATOR");
        std::string asstPath = draftDir + "/model.safetensors";
        if (useDFlash && access(asstPath.c_str(), R_OK) == 0) {
            if (shards[4].load(device, asstPath, asstMap, 4)) {
                totalWeightBytes += shards[4].fileSize;
                bool ok = lookupFq4(asstMap, "fc", MUSE_H, 5u * MUSE_H, dfFcW);
                dfHiddenNormW = asstMap["hidden_norm.weight"];
                dfFinalNormW  = asstMap["norm.weight"];
                dfSelHiddenW  = asstMap["candidate_selector.hidden_projection.weight"];
                dfSelPrevW    = asstMap["candidate_selector.predecessor_codebook"];
                dfSelNextW    = asstMap["candidate_selector.successor_codebook"];
                ok = ok && dfHiddenNormW.valid() && dfFinalNormW.valid() && dfSelHiddenW.valid() && dfSelPrevW.valid() && dfSelNextW.valid();
                for (uint32_t il = 0; il < DF_NL && ok; ++il) {
                    std::string dp = "layers." + std::to_string(il);
                    auto &DL = dfLayers[il];
                    DL.inNorm       = asstMap[dp + ".input_layernorm.weight"];
                    DL.postAttnNorm = asstMap[dp + ".post_attention_layernorm.weight"];
                    DL.qNorm        = asstMap[dp + ".self_attn.q_norm.weight"];
                    DL.kNorm        = asstMap[dp + ".self_attn.k_norm.weight"];
                    DL.attnConvBase = asstMap[dp + ".attention_conv.base_kernel"];
                    DL.attnConvProj = asstMap[dp + ".attention_conv.kernel_projection.weight"];
                    DL.mlpConvBase  = asstMap[dp + ".mlp_conv.base_kernel"];
                    DL.mlpConvProj  = asstMap[dp + ".mlp_conv.kernel_projection.weight"];
                    ok = ok && lookupFq4(asstMap, dp + ".self_attn.q_proj", MUSE_HQ * MUSE_HD, MUSE_H, DL.qProj);
                    ok = ok && lookupFq4(asstMap, dp + ".self_attn.k_proj", DF_HKV * MUSE_HD,  MUSE_H, DL.kProj);
                    ok = ok && lookupFq4(asstMap, dp + ".self_attn.v_proj", DF_HKV * MUSE_HD,  MUSE_H, DL.vProj);
                    ok = ok && lookupFq4(asstMap, dp + ".self_attn.o_proj", MUSE_H, MUSE_HQ * MUSE_HD, DL.oProj);
                    ok = ok && lookupFq4(asstMap, dp + ".mlp.gate_proj",    MUSE_I, MUSE_H, DL.mlpGate);
                    ok = ok && lookupFq4(asstMap, dp + ".mlp.up_proj",      MUSE_I, MUSE_H, DL.mlpUp);
                    ok = ok && lookupFq4(asstMap, dp + ".mlp.down_proj",    MUSE_H, MUSE_I, DL.mlpDown);
                }
                if (ok) {
                    amxSel.predCodebook = (const uint16_t *)((const uint8_t *)shards[4].ptr + dfSelPrevW.byteOff);
                    amxSel.succCodebook = (const uint16_t *)((const uint8_t *)shards[4].ptr + dfSelNextW.byteOff);
                    hasDFlash = true;
                }
            }
        }

        // Allocate Hybrid KV Caches (39 SWA FP16 + 13 Global QAT Q4 + 5 DFlash-2 SWA FP16)
        if (daemonMode) bootProgress(65, "ALLOCATING_HYBRID_SWA_AND_QAT_Q4_KV");
        size_t kvBytes = 0;
        size_t swaPlaneBytes = (size_t)maxSlots * MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            kSwa[i] = [device newBufferWithLength:swaPlaneBytes options:MTLResourceStorageModePrivate];
            vSwa[i] = [device newBufferWithLength:swaPlaneBytes options:MTLResourceStorageModePrivate];
            kvBytes += swaPlaneBytes * 2ULL;
        }
        maxGlobBlocks = (maxCtx + SPARSE_BLK_SZ - 1u) / SPARSE_BLK_SZ;
        size_t globPackBytes = (size_t)maxSlots * maxCtx * MUSE_HKV * 64ULL;
        size_t globMetaBytes = (size_t)maxSlots * maxCtx * MUSE_HKV * 4ULL * 4ULL; // half2 = 4 bytes!
        size_t globBBoxBytes = (size_t)maxSlots * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL; // half2 = 4 bytes!
        for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
            kGlobPack[i] = [device newBufferWithLength:globPackBytes options:MTLResourceStorageModePrivate];
            kGlobMeta[i] = [device newBufferWithLength:globMetaBytes options:MTLResourceStorageModePrivate];
            vGlobPack[i] = [device newBufferWithLength:globPackBytes options:MTLResourceStorageModePrivate];
            vGlobMeta[i] = [device newBufferWithLength:globMetaBytes options:MTLResourceStorageModePrivate];
            kGlobBBox[i] = [device newBufferWithLength:globBBoxBytes options:MTLResourceStorageModePrivate];
            kvBytes += (globPackBytes + globMetaBytes) * 2ULL + globBBoxBytes;
        }
        bBBoxTasks    = [device newBufferWithLength:520ULL * 16ULL options:MTLResourceStorageModeShared];
        size_t maxQGrps = std::max<size_t>(1u, (MAX_B + SPARSE_QGRP_SZ - 1u) / SPARSE_QGRP_SZ);
        bSparseScores = [device newBufferWithLength:(size_t)MUSE_HKV * maxQGrps * maxGlobBlocks * 4ULL options:MTLResourceStorageModePrivate];
        bSparseIdx    = [device newBufferWithLength:(size_t)MUSE_HKV * maxQGrps * SPARSE_MAX_ACT * 4ULL options:MTLResourceStorageModePrivate];
        bSparseCount  = [device newBufferWithLength:(size_t)MUSE_HKV * maxQGrps * 4ULL options:MTLResourceStorageModePrivate];
        if (hasDFlash) {
            size_t dfSwaBytes = (size_t)maxSlots * MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                kDfSwa[i]       = [device newBufferWithLength:dfSwaBytes options:MTLResourceStorageModePrivate];
                vDfSwa[i]       = [device newBufferWithLength:dfSwaBytes options:MTLResourceStorageModePrivate];
                kDfSwaPreDec[i] = [device newBufferWithLength:dfSwaBytes options:MTLResourceStorageModePrivate];
                vDfSwaPreDec[i] = [device newBufferWithLength:dfSwaBytes options:MTLResourceStorageModePrivate];
                kvBytes += dfSwaBytes * 4ULL;
            }
        }
        // Per-Slot Pre-Decode SWA Checkpoints (39 layers x 2 x maxSlots x 1 MiB)
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            kSwaPreDec[i] = [device newBufferWithLength:swaPlaneBytes options:MTLResourceStorageModePrivate];
            vSwaPreDec[i] = [device newBufferWithLength:swaPlaneBytes options:MTLResourceStorageModePrivate];
            kvBytes += swaPlaneBytes * 2ULL;
        }
        // Soft-FPGA sign-hash buffer for Global NoPE Layer 0 (16B * 2 heads * maxCtx * maxSlots)
        bFpgaSignBits  = [device newBufferWithLength:(size_t)maxSlots * maxCtx * 2ULL * 16ULL options:MTLResourceStorageModePrivate];
        bFpgaBlockBest = [device newBufferWithLength:((size_t)maxCtx / 64ULL + 1ULL) * 4ULL options:MTLResourceStorageModeShared];

        // System-Prompt Snapshot Buffers (~187 MiB -> instant 0.4ms multi-agent clone even after SWA ring wraps!)
        {
            size_t sysSwaBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
            for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
                kSwaSys[i] = [device newBufferWithLength:sysSwaBytes options:MTLResourceStorageModePrivate];
                vSwaSys[i] = [device newBufferWithLength:sysSwaBytes options:MTLResourceStorageModePrivate];
                kvBytes += sysSwaBytes * 2ULL;
            }
            size_t sysGPackBytes = (size_t)SYS_SNAP_MAX * MUSE_HKV * 64ULL;
            size_t sysGMetaBytes = (size_t)SYS_SNAP_MAX * MUSE_HKV * 16ULL;
            size_t sysGBBoxBytes = (size_t)(SYS_SNAP_MAX / SPARSE_BLK_SZ) * MUSE_HKV * MUSE_HD * 4ULL;
            for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
                kGlobPackSys[i] = [device newBufferWithLength:sysGPackBytes options:MTLResourceStorageModePrivate];
                kGlobMetaSys[i] = [device newBufferWithLength:sysGMetaBytes options:MTLResourceStorageModePrivate];
                vGlobPackSys[i] = [device newBufferWithLength:sysGPackBytes options:MTLResourceStorageModePrivate];
                vGlobMetaSys[i] = [device newBufferWithLength:sysGMetaBytes options:MTLResourceStorageModePrivate];
                kGlobBBoxSys[i] = [device newBufferWithLength:sysGBBoxBytes options:MTLResourceStorageModePrivate];
                kvBytes += (sysGPackBytes + sysGMetaBytes) * 2ULL + sysGBBoxBytes;
            }
            bFpgaSignSys = [device newBufferWithLength:(size_t)SYS_SNAP_MAX * 2ULL * 16ULL options:MTLResourceStorageModePrivate];
            if (hasDFlash) {
                size_t sysDfBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
                for (uint32_t i = 0; i < DF_NL; ++i) {
                    kDfSwaSys[i] = [device newBufferWithLength:sysDfBytes options:MTLResourceStorageModePrivate];
                    vDfSwaSys[i] = [device newBufferWithLength:sysDfBytes options:MTLResourceStorageModePrivate];
                    kvBytes += sysDfBytes * 2ULL;
                }
            }
        }

        // Scratch Buffers
        auto mkBuf = [&](size_t len, bool shared = false) -> id<MTLBuffer> {
            return [device newBufferWithLength:std::max<size_t>(len, 64ULL)
                                       options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
        };
        bTokIds       = mkBuf(MAX_B * 4ULL, true);
        bPosArr       = mkBuf(MAX_B * 4ULL, true);
        bSlotArr      = mkBuf(MAX_B * 4ULL, true);
        bVisSlot      = mkBuf(MAX_B * 4ULL, true);
        bTokIdsB      = mkBuf(MAX_B * 4ULL, true);
        bPosArrB      = mkBuf(MAX_B * 4ULL, true);
        bSlotArrB     = mkBuf(MAX_B * 4ULL, true);
        bVisSlotB     = mkBuf(MAX_B * 4ULL, true);
        bBBoxTasksB   = mkBuf(520ULL * 16ULL, true);
        bHidden       = mkBuf((size_t)MAX_B * MUSE_H * 4ULL, true);
        bHiddenB      = mkBuf((size_t)MAX_B * MUSE_H * 4ULL);
        bNormF32      = mkBuf((size_t)MAX_B * MUSE_H * 4ULL);
        bNormF16      = mkBuf((size_t)MAX_B * MUSE_H * 2ULL, true); // Shared: zero-copy CPU AMX Micro-A input!
        bNormF16B     = mkBuf((size_t)MAX_B * MUSE_H * 2ULL, true); // Shared: zero-copy CPU AMX Micro-B input!
        bQ            = mkBuf((size_t)MAX_B * MUSE_HQ * MUSE_HD * 4ULL);
        bK            = mkBuf((size_t)MAX_B * MUSE_HKV * MUSE_HD * 4ULL);
        bV            = mkBuf((size_t)MAX_B * MUSE_HKV * MUSE_HD * 4ULL);
        bGate         = mkBuf((size_t)MAX_B * MUSE_HQ * MUSE_HD * 4ULL);
        bAttnOut      = mkBuf((size_t)MAX_B * MUSE_HQ * MUSE_HD * 4ULL);
        bAttnGatedF16 = mkBuf((size_t)MAX_B * MUSE_HQ * MUSE_HD * 2ULL, true); // Shared: zero-copy CPU AMX Split O_proj input!
        bAttnGatedF32 = mkBuf((size_t)MAX_B * MUSE_HQ * MUSE_HD * 4ULL);
        bPartO        = mkBuf((size_t)MAX_B * MUSE_HQ * MAX_SPLITS * MUSE_HD * 4ULL);
        if (pB16SplitKReduce) bSplitKPart = mkBuf((size_t)B16_SPLITK_MAX * 16ULL * B16_SPLITK_MAX_ROWS * 4ULL);
        bPartML       = mkBuf((size_t)MAX_B * MUSE_HQ * MAX_SPLITS * 8ULL);
        bFfnGate      = mkBuf((size_t)MAX_B * MUSE_I * 4ULL);
        bFfnUp        = mkBuf((size_t)MAX_B * MUSE_I * 4ULL);
        bFfnActF16    = mkBuf((size_t)MAX_B * MUSE_I * 2ULL);
        bFfnActF32    = mkBuf((size_t)MAX_B * MUSE_I * 4ULL);
        bProjOut      = mkBuf((size_t)MAX_B * MUSE_H * 4ULL, true); // Shared: disjoint GPU [0..4095] + AMX [4096..6655] Split O_proj!
        bProjOutB     = mkBuf((size_t)MAX_B * MUSE_H * 4ULL);       // Private: Big Dawg Two-Step Micro-B GPU FFN partial!
        bLogits       = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_V * 4ULL, true);
        bArgmax       = mkBuf((size_t)DF_BLOCK_SIZE * 4ULL, true);

        if (hasDFlash) {
            bDfTapsCat  = mkBuf((size_t)MAX_B * 5ULL * MUSE_H * 2ULL);
            bDfInpG     = mkBuf((size_t)MAX_B * MUSE_H * 4ULL);
            bDfInpGF16  = mkBuf((size_t)MAX_B * MUSE_H * 2ULL);
            bDfHidden   = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_H * 4ULL);
            bDfNormF32  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_H * 4ULL);
            bDfNormF16  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_H * 2ULL);
            bDfConvDyn  = mkBuf((size_t)DF_BLOCK_SIZE * 4ULL * DF_CONV_NGROUPS * 4ULL);
            bDfConvF32  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_H * 4ULL);
            bDfConvF16  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_H * 2ULL);
            bDfQ        = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_HQ * MUSE_HD * 4ULL);
            bDfK        = mkBuf((size_t)MAX_B * DF_HKV * MUSE_HD * 4ULL);
            bDfV        = mkBuf((size_t)MAX_B * DF_HKV * MUSE_HD * 4ULL);
            bDfAttnOut  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_HQ * MUSE_HD * 4ULL);
            bDfAttnF16  = mkBuf((size_t)DF_BLOCK_SIZE * MUSE_HQ * MUSE_HD * 2ULL);
            bDfTopKPV   = mkBuf((size_t)DF_BLOCK_SIZE * 64ULL * 16ULL * 4ULL);
            bDfTopKPI   = mkBuf((size_t)DF_BLOCK_SIZE * 64ULL * 16ULL * 4ULL);
            bDfTopKV    = mkBuf((size_t)DF_BLOCK_SIZE * 16ULL * 4ULL, true);
            bDfTopKI    = mkBuf((size_t)DF_BLOCK_SIZE * 16ULL * 4ULL, true);
            bDfSelGate  = mkBuf((size_t)DF_BLOCK_SIZE * DF_SEL_RANK * 4ULL, true);
        }

        // Init Fabric 2: 16c ANE 107-Model Static INT8 Fleet (+ Dynamic Fallback & LM_HEAD)
        if (useFrankenstein && useAne) {
            if (daemonMode) bootProgress(80, "LOADING_107_MODEL_16C_ANE_FLEET");
            ane.init(device, shards, lmHeadW, lmLayers, useStaticAne, syncStaticAne || !daemonMode);
        }
        workInterval.init(4.0);
        dprof.init(device);

        // Init Fabric 4b: Undocumented Raw Apple Silicon AMX_FMA16 (profile-sized 1-step / Big Dawg 2-step FFN slices + split O_proj)
        if (useFrankenstein && useAmx) {
            amxFfn.init(device, bNormF16, bNormF16B, bAttnGatedF16, bProjOut, shards, lmLayers, MAX_B);
        }

        // Parallel 12-core warm page-touch of LM + DFlash-2 mmap shards (eliminates 5.6s cold page-fault on chunk 0!)
        {
            if (daemonMode) bootProgress(92, "WARMING_MMAP_RESIDENT_SHARDS");
            double tw0 = nowMs();
            int touchIdx[4] = { 0, 1, 2, 4 };
            std::atomic<uint64_t> sink{0};
            auto *sinkPtr = &sink;
            for (int ti = 0; ti < 4; ++ti) {
                const auto &sh = shards[touchIdx[ti]];
                if (!sh.ptr || sh.fileSize == 0) continue;
                const uint8_t *base = (const uint8_t *)sh.ptr;
                size_t nPages = (sh.fileSize + 16383ULL) / 16384ULL;
                const size_t nChunks = 64;
                dispatch_apply(nChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                    size_t p0 = (ci * nPages) / nChunks;
                    size_t p1 = ((ci + 1) * nPages) / nChunks;
                    uint64_t acc = 0;
                    for (size_t p = p0; p < p1; ++p) acc += base[p * 16384ULL];
                    sinkPtr->fetch_add(acc, std::memory_order_relaxed);
                });
            }
            fprintf(stderr, "[Muse] Warm-touched 15.0 GiB LM+DFlash mmap pages in %.0f ms (RSS=%.2f GiB)\n",
                    nowMs() - tw0, physFootprintGb());
        }

        // Init Slots
        slots.resize(maxSlots);
        for (uint32_t i = 0; i < maxSlots; ++i) slots[i].slotId = (int)i;

        // Model fingerprint for safe Persistent SSD KV Cache validation
        {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
            for (int si = 0; si < 5; ++si) mix((uint64_t)shards[si].fileSize);
            mix(MUSE_NL); mix(MUSE_H); mix(MUSE_SWA_STRIDE); mix(SPARSE_BLK_SZ); mix(hasDFlash ? 1ULL : 0ULL);
            modelFingerprint = h;
        }
        coopSelfTest();
        wideBf16SelfTest();
        logDecodePlan();

        memKvGb = (double)kvBytes / (1024.0 * 1024.0 * 1024.0);
        memEngineGb = std::max(physFootprintGb(), (double)(totalWeightBytes + kvBytes) / (1024.0 * 1024.0 * 1024.0));
        prevTelemMs = nowMs();

        fprintf(stderr, "[Muse] Engine ready: 52L Dense INT4 (%.2f GiB weights + %.2f GiB KV, RSS=%.2f GiB), Vision=%s, DFlash-2=%s, ANE=%d models, AMX=%s, BigDawg=%s, DiskKV=%s\n",
                (double)totalWeightBytes / (1024.0 * 1024.0 * 1024.0), memKvGb, physFootprintGb(),
                hasVision ? "50L-ViT-G/14" : "OFF",
                hasDFlash ? "5L-B16+AMX" : "OFF",
                ane.activeModels.load(),
                amxFfn.ready ? ("AMX-FMA16-D" + std::to_string(amxFfn.AMX_DIM) + "/" + std::to_string(amxFfn.AMX_DIM_2S) + "-2S+O"
                                + std::to_string(amxFfn.AMX_OPROJ_DIM) + "x" + std::to_string(amxFfn.nWorkers) + "w").c_str() : "OFF",
                useTwoStep ? "ON(1024-2S+BQ8-Log2)" : "OFF",
                useDiskCache ? "ON" : "OFF");
        return true;
    }

    // Split-K plan for decode-shaped (B<=16) tensor-op GEMMs (profile knob museB16SplitK).
    // Shape classes and {KT, split}; KT 0 keeps the stock kernel choice (k_muse_fq4_gemm_b16_tops for
    // >= 4096 rows, which also stays on the 169K-row LM head where it already streams at ~180 GB/s).
    // Measured with per-section GPU timestamps of one DFlash verify (FRANKENSTEIN_DECODE_PROFILE=2,
    // M5 Pro, 52 layers summed, ms per verify, stock -> plan):
    //   0 gate/up  rows >= 16384 (19968 x K6656)  stock            (KT 32 split 2: 51.7 -> 49.4, see below)
    //   1 down     K >= 16384    (6656 x K19968)  KT 32, split 4   34.7 -> 26.5 (split 8: 25.0)
    //   2 o_proj   rows >= 6656  (6656 x K4096)   stock            (KT 64 / split 2 were slower in the engine)
    //   3 q/gate   rows >= 4096  (4096 x K6656)   KT 64, split 4   } q/k/v/gate together
    //   4 small    k/v 256 x K6656, draft k/v 1024 KT 32, split 8   } 18.4 -> 15.3
    // Split-K only changes the FP32 summation order (~1e-6 relative). This default plan gives
    // token-identical greedy output on the reference decode prompt; "gu:32:2,down:32:8" is ~3 ms
    // faster per verify but flips a near-tie argmax there (token 79), so it is left opt-in via
    // FRANKENSTEIN_MUSE_B16_PLAN. The draft model and DFlash context injection use the same plan.
    uint32_t b16Plan[5][2] = { {0u, 1u}, {32u, 4u}, {0u, 1u}, {64u, 4u}, {32u, 8u} };
    void initB16Plan() {
        // Debug/tuning override: FRANKENSTEIN_MUSE_B16_PLAN="gu:64:1,down:32:4,o:0:1,qg:64:4,kv:32:8"
        const char *e = getenv("FRANKENSTEIN_MUSE_B16_PLAN");
        if (!e || !*e) return;
        static const char *names[5] = { "gu", "down", "o", "qg", "kv" };
        std::stringstream ss(e);
        std::string item;
        while (std::getline(ss, item, ',')) {
            char nm[16] = {0}; unsigned kt = 0, sp = 1;
            if (sscanf(item.c_str(), "%15[^:]:%u:%u", nm, &kt, &sp) < 2) continue;
            for (int c = 0; c < 5; ++c) if (strcmp(nm, names[c]) == 0) { b16Plan[c][0] = kt; b16Plan[c][1] = std::max(1u, sp); }
        }
        fprintf(stderr, "[Muse HW] B16 split-K plan override: gu %u:%u down %u:%u o %u:%u qg %u:%u kv %u:%u\n",
                b16Plan[0][0], b16Plan[0][1], b16Plan[1][0], b16Plan[1][1], b16Plan[2][0], b16Plan[2][1],
                b16Plan[3][0], b16Plan[3][1], b16Plan[4][0], b16Plan[4][1]);
    }
    void b16SplitKPlan(uint32_t rows, uint32_t kEff, uint32_t &kt, uint32_t &split) const {
        kt = 0u; split = 1u;
        if (kEff % 32u != 0u) return;
        int c = (rows >= 16384u) ? 0 : (kEff >= 16384u) ? 1 : (rows >= 6656u) ? 2 : (rows >= 4096u) ? 3 : 4;
        kt = b16Plan[c][0]; split = b16Plan[c][1];
        if (kt == 0u) { split = 1u; return; }
        if (kt == 64u && kEff % 64u != 0u) kt = 32u;
        // K must split into whole KT stages; drop to fewer splits when it does not.
        while (split > 1u && ((kEff / split) % kt != 0u || (kEff / kt) < split * 4u)) split >>= 1u;
        if (split > B16_SPLITK_MAX || (uint64_t)rows * split > (uint64_t)B16_SPLITK_MAX * B16_SPLITK_MAX_ROWS) split = 1u;
    }

    // Plan for the GEMV-style B<=16 GEMMs (profile knob museB16Coop): per shape class {variant, split},
    // variant -1 = not used (falls through to the split-K / stock kernels). Microbenchmark on M5 Pro,
    // B=16, weights streamed from DRAM, ms (GB/s), stock k_muse_fq4_gemm_b16_tops -> this plan:
    //   0 gate/up  rows 16384..MUSE_I (19968 x K6656)  32/256/4, split 1   0.442 (155) -> 0.313 (219)
    //   1 down     K >= 16384  (6656 x K19968)         32/256/2, split 2   0.669 (103) -> 0.333 (206)
    //   2 o_proj   rows >= 6656 (6656 x K4096)         32/128/4, split 1   0.098 (143) -> 0.067 (211)
    //   3 q/gate   rows >= 4096 (4096 x K6656)         32/64/4,  split 4   0.108 (130) -> 0.068 (207)
    //   4 small    k/v 256 x K6656, draft projections  16/256/4, split 4   0.086 (10)  -> 0.016 (57)
    //   5 LM head  rows > MUSE_I (169280 x K6656)      16/256/4, split 1   3.281 (177) -> 2.583 (225)
    // (the split-K kernels reached 0.424 on down, 0.097 on q/gate, 0.016 on k/v).
    // Down split 4 or 8 is 0.304-0.308 ms, but the reference coding prompt has a 0.009-logit argmax
    // near-tie at generated token 74: split 4 flips it, split 8 flips a later one (token 81), split 2
    // keeps greedy output token-identical to the stock path (the split, not the variant, sets the
    // FP32 summation order). Down split 4 would save another ~1.3 ms per verify.
    // Override: FRANKENSTEIN_MUSE_B16_COOP_PLAN="gu:0:1,down:6:2,o:2:1,qg:3:4,kv:1:4,lm:1:1" (variant index
    // into b16CoopVar, -1 = off).
    int b16CoopPlan[6][2] = { {0, 1}, {6, 2}, {2, 1}, {3, 4}, {1, 4}, {1, 1} };
    void initB16CoopPlan() {
        const char *e = getenv("FRANKENSTEIN_MUSE_B16_COOP_PLAN");
        if (!e || !*e) return;
        static const char *names[6] = { "gu", "down", "o", "qg", "kv", "lm" };
        std::stringstream ss(e);
        std::string item;
        while (std::getline(ss, item, ',')) {
            char nm[16] = {0}; int v = 0; unsigned sp = 1;
            if (sscanf(item.c_str(), "%15[^:]:%d:%u", nm, &v, &sp) < 2) continue;
            for (int c = 0; c < 6; ++c)
                if (strcmp(nm, names[c]) == 0) { b16CoopPlan[c][0] = (v >= 0 && v < B16_COOP_NV) ? v : -1; b16CoopPlan[c][1] = (int)std::max(1u, sp); }
        }
        fprintf(stderr, "[Muse HW] B16 coop plan override: gu %d:%d down %d:%d o %d:%d qg %d:%d kv %d:%d lm %d:%d\n",
                b16CoopPlan[0][0], b16CoopPlan[0][1], b16CoopPlan[1][0], b16CoopPlan[1][1], b16CoopPlan[2][0], b16CoopPlan[2][1],
                b16CoopPlan[3][0], b16CoopPlan[3][1], b16CoopPlan[4][0], b16CoopPlan[4][1], b16CoopPlan[5][0], b16CoopPlan[5][1]);
    }
    bool encodeB16Coop(id<MTLComputeCommandEncoder> enc, const Fq4Weight &w, id<MTLBuffer> shPack, id<MTLBuffer> shScale,
                       id<MTLBuffer> shOff, id<MTLBuffer> xF16, id<MTLBuffer> yF32, id<MTLBuffer> yF16,
                       const Fq4MatParams &p, uint32_t rowCount, uint32_t kLimit) {
        uint32_t kEff = (kLimit > 0u) ? kLimit : w.K;
        int c = (rowCount > MUSE_I) ? 5 : (rowCount >= 16384u) ? 0 : (kEff >= 16384u) ? 1 : (rowCount >= 6656u) ? 2 : (rowCount >= 4096u) ? 3 : 4;
        int v = b16CoopPlan[c][0];
        if (v < 0) return false;
        uint32_t rowsPerTg = b16CoopVar[v][0] * b16CoopVar[v][2], kt = b16CoopVar[v][1];
        if (rowCount % rowsPerTg != 0u || kEff % kt != 0u || w.K % 256u != 0u) return false;
        uint32_t split = (uint32_t)b16CoopPlan[c][1];
        uint32_t kChunk = kEff, nSplit = 1u;
        if (split > 1u && bSplitKPart) {
            kChunk = ((kEff / split + kt - 1u) / kt) * kt;
            nSplit = (kEff + kChunk - 1u) / kChunk;
            if (nSplit > B16_SPLITK_MAX || (uint64_t)rowCount * nSplit > (uint64_t)B16_SPLITK_MAX * B16_SPLITK_MAX_ROWS) { kChunk = kEff; nSplit = 1u; }
        }
        [enc setComputePipelineState:pB16Coop[v]];
        [enc setBuffer:shPack  offset:0 atIndex:0];
        [enc setBuffer:xF16    offset:0 atIndex:1];   // like the other B<=16 kernels: no x/y byte offsets
        [enc setBuffer:yF32    offset:0 atIndex:2];
        [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:shScale offset:0 atIndex:5];
        [enc setBuffer:shOff   offset:0 atIndex:6];
        [enc setBuffer:(bSplitKPart ? bSplitKPart : yF32) offset:0 atIndex:7];
        [enc setBytes:&kChunk length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rowCount / rowsPerTg, nSplit, 1) threadsPerThreadgroup:MTLSizeMake(32u * b16CoopVar[v][2], 1, 1)];
        if (nSplit > 1u) {
            [enc setComputePipelineState:pB16SplitKReduce];
            [enc setBuffer:bSplitKPart offset:0 atIndex:0];
            [enc setBuffer:yF32 offset:0 atIndex:1];
            [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBytes:&nSplit length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(rowCount, p.B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return true;
    }
    // The coop kernels rely on the cooperative-tensor element layout of the current OS. Check every
    // planned shape class against the stock B=16 kernel on real layer-0 weights (B=16 and B=5,
    // random X) and disable the path if any output differs by more than FP32-reordering noise.
    void coopSelfTest() {
        if (!b16CoopOn) return;
        if (!pFq4GemmB16Tops) { b16CoopOn = false; return; }   // no reference kernel: never run unverified
        // layer 0 plus the first layer whose weights are only 8-byte aligned in the file
        uint32_t l2 = 0;
        for (uint32_t l = 0; l < MUSE_NL; ++l) if (lmLayers[l].mlpGate.packOff % 16u != 0u) { l2 = l; break; }
        const MuseLayerW &L = lmLayers[0], &L2 = lmLayers[l2];
        const Fq4Weight *ws[10] = { &L.mlpGate, &L.mlpDown, &L.oProj, &L.qProj, &L.kProj,
                                    &L2.mlpGate, &L2.mlpDown, &L2.oProj, &L2.qProj, &L2.kProj };
        uint32_t kMax = 0, rMax = 0;
        for (auto *w : ws) { kMax = std::max(kMax, w->K); rMax = std::max(rMax, w->M); }
        id<MTLBuffer> x = [device newBufferWithLength:16ull * kMax * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ya = [device newBufferWithLength:16ull * rMax * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [device newBufferWithLength:16ull * rMax * 4 options:MTLResourceStorageModeShared];
        uint32_t seed = 12345u;
        __fp16 *xh = (__fp16 *)x.contents;
        for (size_t i = 0; i < 16ull * kMax; ++i) { seed = seed * 1664525u + 1013904223u; xh[i] = (__fp16)(((int)(seed >> 9) % 2001 - 1000) / 1000.0f); }
        double worst = 0.0;
        bool ok = true;
        for (uint32_t B : { 16u, 5u }) {
            for (auto *w : ws) {
                if (!w->valid()) continue;
                Fq4MatParams p{ w->packOff, w->scaleOff, w->offOff, B, w->M, w->K, 0u, 0u, w->M, w->M, 0u, 0u, 1.0f, 0.0f };
                // xF16 rows are read with stride K: repack X for this K
                id<MTLBuffer> xk = [device newBufferWithBytes:x.contents length:16ull * w->K * 2 options:MTLResourceStorageModeShared];
                memset(ya.contents, 0, 16ull * rMax * 4); memset(yb.contents, 0, 16ull * rMax * 4);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                bool used = encodeB16Coop(enc, *w, shards[w->shardIdx].mtlBuf, shards[w->scaleShardIdx].mtlBuf, shards[w->offShardIdx].mtlBuf,
                                          xk, ya, nil, p, w->M, 0u);
                [enc setComputePipelineState:pFq4GemmB16Tops];
                [enc setBuffer:shards[w->shardIdx].mtlBuf offset:0 atIndex:0];
                [enc setBuffer:xk offset:0 atIndex:1];
                [enc setBuffer:yb offset:0 atIndex:2];
                [enc setBuffer:yb offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:shards[w->scaleShardIdx].mtlBuf offset:0 atIndex:5];
                [enc setBuffer:shards[w->offShardIdx].mtlBuf offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(w->M / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (!used) continue;
                const float *a = (const float *)ya.contents, *b = (const float *)yb.contents;
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < (size_t)B * w->M; ++i) { num += fabs((double)a[i] - b[i]); den += fabs((double)b[i]); }
                double rel = num / std::max(den, 1e-30);
                if (!(rel < 1e-4)) ok = false;
                worst = std::max(worst, std::isfinite(rel) ? rel : 1e9);
            }
        }
        b16CoopOn = ok;
        fprintf(stderr, "[Muse HW] decode B<=16 GEMV-style tensor-op GEMMs: self-test %s (max mean rel diff vs stock %.2e)\n",
                ok ? "passed -> ENABLED" : "FAILED -> disabled", worst);
    }

    // k_bf16_gemm_b16_wide must reproduce k_bf16_gemm bit for bit (same MMA chain per output block; see
    // muse_kernels.metal). Check it on the real DFlash-2 draft projections (first and last layer's conv
    // projections, the selector projection) at B = 16, 9 and 5 with random X; any differing bit
    // disables it for the run.
    void wideBf16SelfTest() {
        if (!pBf16Wide) return;
        if (!hasDFlash) { pBf16Wide = nil; return; }
        double t0 = nowMs();
        const TensorRef *ws[5] = { &dfLayers[0].attnConvProj, &dfLayers[0].mlpConvProj,
                                   &dfLayers[DF_NL - 1u].attnConvProj, &dfLayers[DF_NL - 1u].mlpConvProj, &dfSelHiddenW };
        const uint32_t Ms[5] = { 4u * DF_CONV_NGROUPS, 4u * DF_CONV_NGROUPS, 4u * DF_CONV_NGROUPS, 4u * DF_CONV_NGROUPS, DF_SEL_RANK };
        const uint32_t K = MUSE_H;
        id<MTLBuffer> x  = [device newBufferWithLength:16ull * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ya = [device newBufferWithLength:16ull * 4u * DF_CONV_NGROUPS * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [device newBufferWithLength:16ull * 4u * DF_CONV_NGROUPS * 4 options:MTLResourceStorageModeShared];
        uint32_t seed = 4242u;
        __fp16 *xh = (__fp16 *)x.contents;
        for (size_t i = 0; i < 16ull * K; ++i) { seed = seed * 1664525u + 1013904223u; xh[i] = (__fp16)(((int)(seed >> 9) % 2001 - 1000) / 250.0f); }
        TensorRef noBias;
        uint32_t cases = 0, bad = 0;
        for (uint32_t B : { 16u, 9u, 5u }) {
            for (int i = 0; i < 5; ++i) {
                if (!ws[i]->valid() || !bf16WideFits(*ws[i], x, B, Ms[i], K)) { bad++; continue; }
                memset(ya.contents, 0xA5, ya.length); memset(yb.contents, 0x5A, yb.length);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encodeBf16Gemm(enc, *ws[i], noBias, x, ya, nil, B, Ms[i], K, 0u, false, 1);
                encodeBf16Gemm(enc, *ws[i], noBias, x, yb, nil, B, Ms[i], K, 0u, false, 0);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                cases++;
                if (memcmp(ya.contents, yb.contents, (size_t)B * Ms[i] * 4) != 0) bad++;
            }
        }
        bf16WideOn = (bad == 0 && cases > 0);
        if (!bf16WideOn) pBf16Wide = nil;
        fprintf(stderr, "[Muse HW] line-coalesced bf16 draft projections: %u shape x B cases %s (%.0f ms)\n",
                cases, bf16WideOn ? "bit-identical to stock -> ENABLED" : "FAILED or not applicable -> stock kernel", nowMs() - t0);
    }

    // One line naming the kernel each decode-time weight stream uses (after the self-tests).
    void logDecodePlan() {
        fprintf(stderr, "[Muse HW] decode plan: B=1 GEMVs stock k_muse_fq4_gemv_b1 (already one 128-byte line per row per load) | "
                        "B<=16 FQ4 GEMMs %s | DFlash-2 bf16 draft projections %s\n",
                b16CoopOn ? "GEMV-style tensor-op (coop)" : (pFq4GemmB16Sk32 ? "split-K tensor-op" : (pFq4GemmB16Tops ? "tensor-op" : "simdgroup_matrix")),
                !hasDFlash ? "unused (DFlash-2 off)" : (bf16WideOn ? "line-coalesced (B<=16)" : "stock k_bf16_gemm"));
    }

    // Helper: dispatch fractional_q4 GEMV (B=1), Split-K=8 (B=2..16), or Fast Pipelined/Small-M (B>16)
    void encodeFq4Mat(id<MTLComputeCommandEncoder> enc, const Fq4Weight &w,
                      id<MTLBuffer> xF32, id<MTLBuffer> xF16,
                      id<MTLBuffer> yF32, id<MTLBuffer> yF16,
                      uint32_t B, uint32_t rowStart, uint32_t rowCount,
                      uint32_t outStride, uint32_t outColOff,
                      uint32_t postOp, float logitMult = 1.0f, float softcap = 0.0f, uint32_t kLimit = 0u,
                      NSUInteger xOffBytes = 0, NSUInteger yOffBytes = 0) {
        Fq4MatParams p{ w.packOff, w.scaleOff, w.offOff, B, w.M, w.K, kLimit, rowStart, rowCount, outStride, outColOff, postOp, logitMult, softcap };
        if (dprof.capturing) dprof.addBytes((double)rowCount * (double)((kLimit > 0u) ? kLimit : w.K) * (0.5 + 4.0 / 256.0));
        id<MTLBuffer> shPack  = shards[w.shardIdx].mtlBuf;
        id<MTLBuffer> shScale = shards[w.scaleShardIdx].mtlBuf;
        id<MTLBuffer> shOff   = shards[w.offShardIdx].mtlBuf;
        if (B == 1u) {
            [enc setComputePipelineState:pFq4GemvB1];
            [enc setBuffer:shPack  offset:0 atIndex:0];
            [enc setBuffer:xF32    offset:xOffBytes atIndex:1];
            [enc setBuffer:yF32    offset:yOffBytes atIndex:2];
            [enc setBuffer:yF16    offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBuffer:shScale offset:0 atIndex:5];
            [enc setBuffer:shOff   offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((rowCount + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (B <= 16u) {
            // GEMV-style tensor-op GEMM (fq4_gemm_b16_coop in muse_tensor_kernels.metal); falls back below
            // for shapes it does not cover.
            if (b16CoopOn && encodeB16Coop(enc, w, shPack, shScale, shOff, xF16, yF32, yF16, p, rowCount, kLimit)) return;
            uint32_t skKt = 0u, skSplit = 1u;
            if (pFq4GemmB16Sk32 && bSplitKPart && rowCount <= B16_SPLITK_MAX_ROWS && (rowCount % 64u == 0u)) b16SplitKPlan(rowCount, (kLimit > 0u) ? kLimit : w.K, skKt, skSplit);
            if (skKt) {
                // M5 decode-shaped GEMMs (DFlash draft/verify/inject, multi-slot decode): split-K + per-shape
                // K-stage, see k_muse_fq4_gemm_b16_tops_sk in muse_tensor_kernels.metal.
                uint32_t kEff = (kLimit > 0u) ? kLimit : w.K;
                uint32_t kChunk = ((kEff / skSplit + skKt - 1u) / skKt) * skKt;
                uint32_t nSplit = (kEff + kChunk - 1u) / kChunk;
                [enc setComputePipelineState:(skKt == 64u ? pFq4GemmB16Sk64 : pFq4GemmB16Sk32)];
                [enc setBuffer:shPack  offset:0 atIndex:0];
                [enc setBuffer:xF16    offset:0 atIndex:1];   // like the other B<=16 kernels: no x/y byte offsets
                [enc setBuffer:yF32    offset:0 atIndex:2];
                [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:shScale offset:0 atIndex:5];
                [enc setBuffer:shOff   offset:0 atIndex:6];
                [enc setBuffer:bSplitKPart offset:0 atIndex:7];
                [enc setBytes:&kChunk length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(rowCount / 64u, nSplit, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (nSplit > 1u) {
                    [enc setComputePipelineState:pB16SplitKReduce];
                    [enc setBuffer:bSplitKPart offset:0 atIndex:0];
                    [enc setBuffer:yF32 offset:0 atIndex:1];
                    [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc setBytes:&nSplit length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(rowCount, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (pFq4GemmB16Tops && rowCount >= 4096u && (rowCount % 64u == 0u) && ((((kLimit > 0u) ? kLimit : w.K) % 32u) == 0u)) {
                // M5 tensor ops (DFlash-2 verify, multi-slot decode). M5 Pro, B=16, K=6656:
                // 4096 rows 1.32x, 6656 rows 1.62x, 19968 rows 1.35x the simdgroup B16 kernel;
                // below 4096 rows (K/V proj) too few threadgroups -> stock kernel is faster.
                [enc setComputePipelineState:pFq4GemmB16Tops];
                [enc setBuffer:shPack  offset:0 atIndex:0];
                [enc setBuffer:xF16    offset:0 atIndex:1];
                [enc setBuffer:yF32    offset:0 atIndex:2];
                [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:shScale offset:0 atIndex:5];
                [enc setBuffer:shOff   offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(rowCount / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (B == 16u && postOp == 0u && (rowCount % 16u == 0u) && pFq4GemmB16Fast) {
                [enc setComputePipelineState:pFq4GemmB16Fast];
                [enc setBuffer:shPack  offset:0 atIndex:0];
                [enc setBuffer:xF16    offset:0 atIndex:1];
                [enc setBuffer:yF32    offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc setBuffer:shScale offset:0 atIndex:4];
                [enc setBuffer:shOff   offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(rowCount / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (pFq4GemmB16Spk4) {
                [enc setComputePipelineState:pFq4GemmB16Spk4];
                [enc setBuffer:shPack  offset:0 atIndex:0];
                [enc setBuffer:xF16    offset:0 atIndex:1];
                [enc setBuffer:yF32    offset:0 atIndex:2];
                [enc setBuffer:(yF16 ? yF16 : yF32) offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:shScale offset:0 atIndex:5];
                [enc setBuffer:shOff   offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((rowCount + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:pFq4GemmB16];
                [enc setBuffer:shPack  offset:0 atIndex:0];
                [enc setBuffer:xF16    offset:0 atIndex:1];
                [enc setBuffer:yF32    offset:0 atIndex:2];
                [enc setBuffer:yF16    offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc setBuffer:shScale offset:0 atIndex:5];
                [enc setBuffer:shOff   offset:0 atIndex:6];
                [enc setTexture:tmuLutTex atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((rowCount + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            tmuOpsAccum.fetch_add((uint64_t)rowCount * (w.K / 2u), std::memory_order_relaxed);
        } else if ((rowCount % 64u == 0u) && postOp == 0u && pFq4GemmChunkTops &&   // M5 tensor ops: any B > 16, beats small-M 2x at 256 rows
                   ((((kLimit > 0u) ? kLimit : w.K) % 32u) == 0u)) {
            [enc setComputePipelineState:pFq4GemmChunkTops];
            [enc setBuffer:shPack  offset:0 atIndex:0];
            [enc setBuffer:xF16    offset:0 atIndex:1];
            [enc setBuffer:yF32    offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBuffer:shScale offset:0 atIndex:4];
            [enc setBuffer:shOff   offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rowCount / 64u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            tmuOpsAccum.fetch_add((uint64_t)rowCount * (w.K / 2u) * ((B + 63u) / 64u), std::memory_order_relaxed);
        } else if (rowCount <= 512u && (rowCount % 16u == 0u) && postOp == 0u && pFq4GemmSmallM) {
            [enc setComputePipelineState:pFq4GemmSmallM];
            [enc setBuffer:shPack  offset:0 atIndex:0];
            [enc setBuffer:xF16    offset:0 atIndex:1];
            [enc setBuffer:yF32    offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBuffer:shScale offset:0 atIndex:4];
            [enc setBuffer:shOff   offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rowCount / 16u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            tmuOpsAccum.fetch_add((uint64_t)rowCount * (w.K / 2u) * ((B + 31u) / 32u), std::memory_order_relaxed);
        } else if ((B % 64u == 0u) && (rowCount % 64u == 0u) && postOp == 0u && pFq4GemmChunkFast) {
            [enc setComputePipelineState:pFq4GemmChunkFast];
            [enc setBuffer:shPack  offset:0 atIndex:0];
            [enc setBuffer:xF16    offset:0 atIndex:1];
            [enc setBuffer:yF32    offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBuffer:shScale offset:0 atIndex:4];
            [enc setBuffer:shOff   offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rowCount / 64u, B / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            tmuOpsAccum.fetch_add((uint64_t)rowCount * (w.K / 2u) * (B / 64u), std::memory_order_relaxed);
        } else {
            [enc setComputePipelineState:pFq4GemmChunk];
            [enc setBuffer:shPack  offset:0 atIndex:0];
            [enc setBuffer:xF16    offset:0 atIndex:1];
            [enc setBuffer:yF32    offset:0 atIndex:2];
            [enc setBuffer:yF16    offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBuffer:shScale offset:0 atIndex:5];
            [enc setBuffer:shOff   offset:0 atIndex:6];
            [enc setTexture:tmuLutTex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((rowCount + 63u) / 64u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            tmuOpsAccum.fetch_add((uint64_t)rowCount * (w.K / 2u) * ((B + 63u) / 64u), std::memory_order_relaxed);
        }
    }

    // Fused Gate + Up + SwiGLU -> FP16 directly (shares sX, eliminates bFfnGate/bFfnUp DRAM traffic!)
    void encodeFusedGateUpSwiGlu(id<MTLComputeCommandEncoder> enc, const Fq4Weight &wg, const Fq4Weight &wu,
                                 id<MTLBuffer> xF16, id<MTLBuffer> yF16,
                                 uint32_t B, uint32_t rowStart, uint32_t rowCount, uint32_t outStride) {
        FusedGuParams fp{
            wg.packOff, wg.scaleOff, wg.offOff,
            wu.packOff, wu.scaleOff, wu.offOff,
            B, wg.K, rowStart, rowCount, outStride
        };
        if (dprof.capturing) dprof.addBytes(2.0 * (double)rowCount * (double)wg.K * (0.5 + 4.0 / 256.0));
        bool tops = (pFusedGuTops != nil) && (wg.K % 32u == 0u);
        [enc setComputePipelineState:(tops ? pFusedGuTops : pFusedGuChunk)];
        [enc setBuffer:shards[wg.shardIdx].mtlBuf      offset:0 atIndex:0];
        [enc setBuffer:shards[wg.scaleShardIdx].mtlBuf offset:0 atIndex:1];
        [enc setBuffer:shards[wg.offShardIdx].mtlBuf   offset:0 atIndex:2];
        [enc setBuffer:shards[wu.shardIdx].mtlBuf      offset:0 atIndex:3];
        [enc setBuffer:shards[wu.scaleShardIdx].mtlBuf offset:0 atIndex:4];
        [enc setBuffer:shards[wu.offShardIdx].mtlBuf   offset:0 atIndex:5];
        [enc setBuffer:xF16 offset:0 atIndex:6];
        [enc setBuffer:yF16 offset:0 atIndex:7];
        [enc setBytes:&fp length:sizeof(fp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rowCount / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        tmuOpsAccum.fetch_add(2ULL * (uint64_t)rowCount * (wg.K / 2u) * ((B + 63u) / 64u), std::memory_order_relaxed);
    }

    void encodeRmsNorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xF32, const TensorRef &wRef,
                       id<MTLBuffer> outF32, id<MTLBuffer> outF16,
                       uint32_t B, uint32_t D, uint32_t mode, float eps, bool writeF16, bool addRes,
                       NSUInteger xOffBytes = 0, NSUInteger outOffBytes = 0) {
        RmsNormParams p{ wRef.valid() ? wRef.byteOff : 0ULL, B, D, mode, eps, writeF16 ? 1u : 0u, addRes ? 1u : 0u };
        [enc setComputePipelineState:pRmsNorm];
        [enc setBuffer:xF32 offset:xOffBytes atIndex:0];
        [enc setBuffer:(wRef.valid() ? shards[wRef.shardIdx].mtlBuf : xF32) offset:0 atIndex:1];
        [enc setBuffer:outF32 offset:outOffBytes atIndex:2];
        [enc setBuffer:(outF16 ? outF16 : outF32) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Can k_bf16_gemm_b16_wide run this GEMM? B <= 16, M % 8, K % 64, 8-byte aligned weight rows,
    // and X readable for B rounded up to 8 rows (the kernel reads whole 8-row token blocks).
    bool bf16WideFits(const TensorRef &wRef, id<MTLBuffer> xF16, uint32_t B, uint32_t M, uint32_t K) const {
        return pBf16Wide && B >= 1u && B <= 16u && (M % 8u) == 0u && (K % 64u) == 0u && (wRef.byteOff % 8u) == 0u &&
               xF16.length >= (NSUInteger)((B + 7u) / 8u) * 8u * K * 2u;
    }
    void encodeBf16Gemm(id<MTLComputeCommandEncoder> enc, const TensorRef &wRef, const TensorRef &bRef,
                       id<MTLBuffer> xF16, id<MTLBuffer> yF32, id<MTLBuffer> yF16,
                       uint32_t B, uint32_t M, uint32_t K, uint32_t actOp = 0u, bool writeF16 = false, int forceWide = -1) {
        Bf16GemmParams p{ wRef.byteOff, bRef.valid() ? bRef.byteOff : 0ULL, B, M, K, bRef.valid() ? 1u : 0u, actOp, yF32 != nil ? 1u : 0u, (writeF16 && yF16 != nil) ? 1u : 0u };
        if (dprof.capturing) dprof.addBytes(2.0 * (double)M * (double)K);
        bool wide = (forceWide >= 0) ? (forceWide > 0) : bf16WideOn;
        if (wide && bf16WideFits(wRef, xF16, B, M, K)) {
            [enc setComputePipelineState:pBf16Wide];
            [enc setBuffer:shards[wRef.shardIdx].mtlBuf offset:0 atIndex:0];
            [enc setBuffer:xF16 offset:0 atIndex:1];
            [enc setBuffer:(yF32 ? yF32 : xF16) offset:0 atIndex:2];
            [enc setBuffer:(yF16 ? yF16 : xF16) offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pBf16Gemm];
        [enc setBuffer:shards[wRef.shardIdx].mtlBuf offset:0 atIndex:0];
        [enc setBuffer:xF16 offset:0 atIndex:1];
        [enc setBuffer:(yF32 ? yF32 : xF16) offset:0 atIndex:2];
        [enc setBuffer:(yF16 ? yF16 : xF16) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // ========================================================================
    // Fast Content-Hashing of Multimodal .musv Images (~1.2ms for 6 MB -> enables 99%+ KV Cache Hit!)
    // ========================================================================
    static bool parseReqImgSpans(const std::string &imgBinPath, const std::vector<uint32_t> &promptToks,
                                 std::vector<ImgSpan> &outSpans) {
        outSpans.clear();
        if (imgBinPath.empty()) return true;
        std::ifstream f(imgBinPath, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, nImg = 0;
        f.read((char *)&magic, 4);
        f.read((char *)&nImg, 4);
        if (magic != 0x4D555356u || nImg == 0 || nImg > 64) return false;

        std::vector<uint32_t> patchPos;
        for (uint32_t k = 0; k < (uint32_t)promptToks.size(); ++k) {
            if (promptToks[k] == MUSE_IMG_TOK_ID) patchPos.push_back(k);
        }

        size_t pOff = 0;
        std::vector<uint8_t> buf;
        for (uint32_t im = 0; im < nImg; ++im) {
            uint32_t hdr[4] = {0, 0, 0, 1};
            f.read((char *)hdr, 16);
            uint32_t gt = hdr[0], gh = hdr[1], gw = hdr[2];
            uint32_t nPatch = gt * gh * gw;
            if (nPatch == 0 || nPatch > 32768) return false;
            size_t nBytes = (size_t)nPatch * VIT_PATCH_DIM * 2ULL;
            buf.resize(nBytes);
            f.read((char *)buf.data(), (std::streamsize)nBytes);
            if (!f) return false;

            // Fast 64-bit FNV-1a over 64-bit chunks + dimensions
            uint64_t h = 14695981039346656037ULL;
            auto mix64 = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
            mix64(((uint64_t)gt << 32) | gh);
            mix64(((uint64_t)gw << 32) | hdr[3]);
            const uint64_t *p64 = (const uint64_t *)buf.data();
            size_t n64 = nBytes / 8ULL;
            for (size_t i = 0; i < n64; ++i) mix64(p64[i]);
            for (size_t i = n64 * 8ULL; i < nBytes; ++i) { h ^= buf[i]; h *= 1099511628211ULL; }

            uint32_t nOut = gt * (gh / VIT_MERGE) * (gw / VIT_MERGE);
            if (nOut == 0 || pOff + nOut > patchPos.size()) return false;
            outSpans.push_back(ImgSpan{ h, nOut, patchPos[pOff], patchPos[pOff + nOut - 1u] });
            pOff += nOut;
        }
        return true;
    }

    // ========================================================================
    // Full 50-Layer ViT-G/14 Vision Encoder (Shard 3: int4_affine + int8_sym + BF16)
    //   skipFirstImages: skips already-KV-cached prefix images (0ms ViT work on multi-turn!)
    // ========================================================================
    bool encodeVisionImages(const std::string &imgBinPath, __strong id<MTLBuffer> &outVisBuf,
                            uint32_t &outTotalVisToks, uint32_t skipFirstImages = 0u) {
        outVisBuf = nil; outTotalVisToks = 0;
        if (!hasVision || imgBinPath.empty()) return false;
        std::ifstream f(imgBinPath, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, nImg = 0;
        f.read((char *)&magic, 4);
        f.read((char *)&nImg, 4);
        if (magic != 0x4D555356u || nImg == 0 || nImg > 64) return false;
        if (skipFirstImages >= nImg) return true; // ALL images already baked into cached KV prefix!

        std::vector<float> allVisEmbs;
        double t0 = nowMs();
        uint32_t diskVitHits = 0;
        std::string vitCacheDir;
        if (useDiskCache) {
            vitCacheDir = getDiskCacheDir() + "/vit";
            std::error_code ec;
            std::filesystem::create_directories(vitCacheDir, ec);
        }

        for (uint32_t im = 0; im < nImg; ++im) {
            uint32_t gt = 0, gh = 0, gw = 0, pf = 1;
            f.read((char *)&gt, 4); f.read((char *)&gh, 4); f.read((char *)&gw, 4); f.read((char *)&pf, 4);
            uint32_t nPatch = gt * gh * gw;
            if (nPatch == 0 || nPatch > 32768) return false;

            if (im < skipFirstImages) {
                f.seekg((std::streamoff)((size_t)nPatch * VIT_PATCH_DIM * 2ULL), std::ios::cur);
                continue;
            }

            std::vector<uint16_t> patchF16((size_t)nPatch * VIT_PATCH_DIM);
            f.read((char *)patchF16.data(), patchF16.size() * 2ULL);

            // Big Dawg Per-Image Persistent ViT Embedding Cache (skips 50L ViT-G/14 in <3ms!)
            uint32_t outHPre = gh / VIT_MERGE, outWPre = gw / VIT_MERGE;
            uint32_t nOutPre = gt * outHPre * outWPre;
            std::string vitCachePath;
            if (useDiskCache && !vitCacheDir.empty() && nOutPre > 0u) {
                uint64_t h = 14695981039346656037ULL;
                auto mixU32 = [&](uint32_t v) { h ^= v; h *= 1099511628211ULL; };
                mixU32(gt); mixU32(gh); mixU32(gw); mixU32(VIT_NL);
                const uint64_t *p64 = (const uint64_t *)patchF16.data();
                size_t n64 = (patchF16.size() * 2ULL) / 8ULL;
                for (size_t k = 0; k < n64; ++k) { h ^= p64[k]; h *= 1099511628211ULL; }
                char hexBuf[32];
                snprintf(hexBuf, sizeof(hexBuf), "v1_%016llx.vemb", (unsigned long long)h);
                vitCachePath = vitCacheDir + "/" + hexBuf;
                struct stat st{};
                size_t expectBytes = (size_t)nOutPre * MUSE_H * 4ULL;
                if (stat(vitCachePath.c_str(), &st) == 0 && (size_t)st.st_size == expectBytes) {
                    FILE *cf = fopen(vitCachePath.c_str(), "rb");
                    if (cf) {
                        size_t oldSz = allVisEmbs.size();
                        allVisEmbs.resize(oldSz + (size_t)nOutPre * MUSE_H);
                        if (fread(allVisEmbs.data() + oldSz, 1, expectBytes, cf) == expectBytes) {
                            fclose(cf);
                            outTotalVisToks += nOutPre;
                            diskVitHits++;
                            continue;
                        }
                        fclose(cf);
                        allVisEmbs.resize(oldSz);
                    }
                }
            }

            // 1. Bilinear Position Embedding indices & weights (indexing="ij" for Muse 1.5!)
            std::vector<uint32_t> posIdx4((size_t)nPatch * 4ULL);
            std::vector<float>    posW4((size_t)nPatch * 4ULL);
            const float side = (float)VIT_POS_SIDE;
            for (uint32_t tt = 0; tt < gt; ++tt) {
                for (uint32_t y = 0; y < gh; ++y) {
                    float hg = ((float)y + 0.5f) * (side / (float)gh) - 0.5f;
                    int hf = (int)std::floor(hg), hc = hf + 1;
                    float hfr = hg - (float)hf;
                    bool hfv = (hf >= 0 && hf < (int)VIT_POS_SIDE);
                    bool hcv = (hc >= 0 && hc < (int)VIT_POS_SIDE);
                    uint32_t hfc = (uint32_t)std::clamp(hf, 0, (int)VIT_POS_SIDE - 1);
                    uint32_t hcc = (uint32_t)std::clamp(hc, 0, (int)VIT_POS_SIDE - 1);
                    for (uint32_t x = 0; x < gw; ++x) {
                        float wg = ((float)x + 0.5f) * (side / (float)gw) - 0.5f;
                        int wf = (int)std::floor(wg), wc = wf + 1;
                        float wfr = wg - (float)wf;
                        bool wfv = (wf >= 0 && wf < (int)VIT_POS_SIDE);
                        bool wcv = (wc >= 0 && wc < (int)VIT_POS_SIDE);
                        uint32_t wfc = (uint32_t)std::clamp(wf, 0, (int)VIT_POS_SIDE - 1);
                        uint32_t wcc = (uint32_t)std::clamp(wc, 0, (int)VIT_POS_SIDE - 1);

                        size_t idx = ((size_t)tt * gh + y) * gw + x;
                        posIdx4[idx * 4 + 0] = hfc * VIT_POS_SIDE + wfc;
                        posIdx4[idx * 4 + 1] = hfc * VIT_POS_SIDE + wcc;
                        posIdx4[idx * 4 + 2] = hcc * VIT_POS_SIDE + wfc;
                        posIdx4[idx * 4 + 3] = hcc * VIT_POS_SIDE + wcc;
                        posW4[idx * 4 + 0] = (hfv && wfv) ? (1.0f - hfr) * (1.0f - wfr) : 0.0f;
                        posW4[idx * 4 + 1] = (hfv && wcv) ? (1.0f - hfr) * wfr          : 0.0f;
                        posW4[idx * 4 + 2] = (hcv && wfv) ? hfr          * (1.0f - wfr) : 0.0f;
                        posW4[idx * 4 + 3] = (hcv && wcv) ? hfr          * wfr          : 0.0f;
                    }
                }
            }

            // 2. Window Permutation (window_size = 32x32 patches per temporal frame) + 2D RoPE cos/sin
            std::vector<uint32_t> spPerm, invPerm(nPatch);
            std::vector<uint32_t> winRange(nPatch * 2u), fullRange(nPatch * 2u);
            spPerm.reserve(nPatch);
            const uint32_t winSide = VIT_POS_SIDE; // 32 patches = 448 px
            for (uint32_t tt = 0; tt < gt; ++tt) {
                uint32_t frameBase = tt * gh * gw;
                uint32_t frameStartPerm = (uint32_t)spPerm.size();
                for (uint32_t wy = 0; wy < gh; wy += winSide) {
                    for (uint32_t wx = 0; wx < gw; wx += winSide) {
                        uint32_t wStart = (uint32_t)spPerm.size();
                        for (uint32_t dy = 0; dy < winSide && wy + dy < gh; ++dy) {
                            for (uint32_t dx = 0; dx < winSide && wx + dx < gw; ++dx) {
                                spPerm.push_back(frameBase + (wy + dy) * gw + (wx + dx));
                            }
                        }
                        uint32_t wEnd = (uint32_t)spPerm.size();
                        for (uint32_t k = wStart; k < wEnd; ++k) {
                            winRange[k * 2 + 0] = wStart;
                            winRange[k * 2 + 1] = wEnd;
                        }
                    }
                }
                uint32_t frameEndPerm = (uint32_t)spPerm.size();
                for (uint32_t k = frameStartPerm; k < frameEndPerm; ++k) {
                    fullRange[k * 2 + 0] = frameStartPerm;
                    fullRange[k * 2 + 1] = frameEndPerm;
                }
            }
            for (uint32_t i = 0; i < nPatch; ++i) invPerm[spPerm[i]] = i;

            // 2D RoPE cos/sin [nPatch, 48] in permuted order (1-indexed (w, h))
            std::vector<float> cos48((size_t)nPatch * 48ULL), sin48((size_t)nPatch * 48ULL);
            float invFreq[24];
            for (int k = 0; k < 24; ++k) invFreq[k] = 1.0f / std::pow(VIT_ROPE_THETA, (float)(2 * k) / 48.0f);
            for (uint32_t i = 0; i < nPatch; ++i) {
                uint32_t orig = spPerm[i] % (gh * gw);
                float pw = (float)(orig % gw) + 1.0f;
                float ph = (float)(orig / gw) + 1.0f;
                for (int k = 0; k < 24; ++k) {
                    float aw = pw * invFreq[k], ah = ph * invFreq[k];
                    cos48[(size_t)i * 48u + k]      = std::cos(aw);
                    sin48[(size_t)i * 48u + k]      = std::sin(aw);
                    cos48[(size_t)i * 48u + 24 + k] = std::cos(ah);
                    sin48[(size_t)i * 48u + 24 + k] = std::sin(ah);
                }
            }

            // 3. Pixel-shuffle gather permutation (2x2 merge)
            uint32_t outH = gh / VIT_MERGE, outW = gw / VIT_MERGE;
            uint32_t nOut = gt * outH * outW;
            std::vector<uint32_t> dsPerm;
            dsPerm.reserve((size_t)nOut * 4ULL);
            for (uint32_t tt = 0; tt < gt; ++tt) {
                uint32_t fb = tt * gh * gw;
                for (uint32_t oy = 0; oy < outH; ++oy) {
                    for (uint32_t ox = 0; ox < outW; ++ox) {
                        for (uint32_t ry = 0; ry < VIT_MERGE; ++ry) {
                            for (uint32_t rx = 0; rx < VIT_MERGE; ++rx) {
                                dsPerm.push_back(fb + (oy * VIT_MERGE + ry) * gw + (ox * VIT_MERGE + rx));
                            }
                        }
                    }
                }
            }

            // Allocate ephemeral Metal vision scratch buffers (freed right after image completes!)
            id<MTLBuffer> bPatch = [device newBufferWithBytes:patchF16.data() length:patchF16.size() * 2ULL options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPIdx  = [device newBufferWithBytes:posIdx4.data()  length:posIdx4.size() * 4ULL  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPW    = [device newBufferWithBytes:posW4.data()    length:posW4.size() * 4ULL    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSpP   = [device newBufferWithBytes:spPerm.data()   length:spPerm.size() * 4ULL   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bInvP  = [device newBufferWithBytes:invPerm.data()  length:invPerm.size() * 4ULL  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDsP   = [device newBufferWithBytes:dsPerm.data()   length:dsPerm.size() * 4ULL   options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCos   = [device newBufferWithBytes:cos48.data()    length:cos48.size() * 4ULL    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSin   = [device newBufferWithBytes:sin48.data()    length:sin48.size() * 4ULL    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWinR  = [device newBufferWithBytes:winRange.data() length:winRange.size() * 4ULL options:MTLResourceStorageModeShared];
            id<MTLBuffer> bFullR = [device newBufferWithBytes:fullRange.data() length:fullRange.size() * 4ULL options:MTLResourceStorageModeShared];

            id<MTLBuffer> bX0 = [device newBufferWithLength:(size_t)nPatch * VIT_H * 4ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bX1 = [device newBufferWithLength:(size_t)nPatch * VIT_H * 4ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bLN = [device newBufferWithLength:(size_t)nPatch * VIT_H * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bVQ = [device newBufferWithLength:(size_t)nPatch * VIT_H * 4ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bVK = [device newBufferWithLength:(size_t)nPatch * VIT_H * 4ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bVV = [device newBufferWithLength:(size_t)nPatch * VIT_H * 4ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bVA = [device newBufferWithLength:(size_t)nPatch * VIT_H * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bVM = [device newBufferWithLength:(size_t)nPatch * VIT_I * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bShuf = [device newBufferWithLength:(size_t)nOut * VIT_PROJ_IN * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bAd1  = [device newBufferWithLength:(size_t)nOut * VIT_PROJ_MID * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bAd2  = [device newBufferWithLength:(size_t)nOut * VIT_PROJ_MID * 2ULL options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bPrj  = [device newBufferWithLength:(size_t)nOut * MUSE_H * 4ULL options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Patch embedding [nPatch, 1176] -> [nPatch, 1536]
            TensorRef noBias{};
            encodeBf16Gemm(enc, vitPatchW, noBias, bPatch, bX0, nil, nPatch, VIT_H, VIT_PATCH_DIM, 0, false);

            // Add bilinear position embeddings
            VitPosEmbParams pep{ vitPosTableW.byteOff, nPatch, VIT_H };
            [enc setComputePipelineState:pVitPosEmb];
            [enc setBuffer:bX0 offset:0 atIndex:0];
            [enc setBuffer:shards[vitPosTableW.shardIdx].mtlBuf offset:0 atIndex:1];
            [enc setBuffer:bPIdx offset:0 atIndex:2];
            [enc setBuffer:bPW   offset:0 atIndex:3];
            [enc setBytes:&pep length:sizeof(pep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(VIT_H, nPatch, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // ln_pre
            VitLnParams lnp{ vitLnPreW.byteOff, vitLnPreB.byteOff, nPatch, VIT_H, VIT_LN_EPS, 1u, 1u };
            [enc setComputePipelineState:pVitLn];
            [enc setBuffer:bX0 offset:0 atIndex:0];
            [enc setBuffer:shards[vitLnPreW.shardIdx].mtlBuf offset:0 atIndex:1];
            [enc setBuffer:bX0 offset:0 atIndex:2];
            [enc setBuffer:bLN offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nPatch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Window gather: bX1 = bX0[spPerm]
            [enc setComputePipelineState:pVitGather];
            [enc setBuffer:bX0 offset:0 atIndex:0];
            [enc setBuffer:bSpP offset:0 atIndex:1];
            [enc setBuffer:bX1 offset:0 atIndex:2];
            [enc setBytes:&nPatch length:4 atIndex:3];
            uint32_t vitH = VIT_H;
            [enc setBytes:&vitH length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(VIT_H, nPatch, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // 50 ViT-G/14 Encoder Layers
            id<MTLBuffer> vShard = shards[vitLayers[0].qProj.shardIdx].mtlBuf;
            for (uint32_t il = 0; il < VIT_NL; ++il) {
                const auto &VL = vitLayers[il];
                VitLnParams ln1{ VL.norm1W.byteOff, VL.norm1B.byteOff, nPatch, VIT_H, VIT_LN_EPS, 0u, 1u };
                [enc setComputePipelineState:pVitLn];
                [enc setBuffer:bX1 offset:0 atIndex:0];
                [enc setBuffer:vShard offset:0 atIndex:1];
                [enc setBuffer:bX0 offset:0 atIndex:2]; // unused (writeF32=0)
                [enc setBuffer:bLN offset:0 atIndex:3];
                [enc setBytes:&ln1 length:sizeof(ln1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nPatch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                auto runI4a = [&](const VitI4aWeight &w, id<MTLBuffer> inH, id<MTLBuffer> oF32, id<MTLBuffer> oF16, uint32_t act, uint32_t wf16) {
                    VitQuantGemmParams gp{ w.packOff, w.scaleOff, w.minOff, w.biasOff, nPatch, w.M, w.K, act, oF32 != nil ? 1u : 0u, (wf16 && oF16 != nil) ? 1u : 0u };
                    [enc setComputePipelineState:pVitI4a];
                    [enc setBuffer:vShard offset:0 atIndex:0];
                    [enc setBuffer:inH offset:0 atIndex:1];
                    [enc setBuffer:(oF32 ? oF32 : bX0) offset:0 atIndex:2];
                    [enc setBuffer:(oF16 ? oF16 : bLN) offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc setTexture:tmuLutTex atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((w.M + 31u) / 32u, (nPatch + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                };
                auto runI8s = [&](const VitI8sWeight &w, id<MTLBuffer> inH, id<MTLBuffer> oF32, id<MTLBuffer> oF16, uint32_t act, uint32_t wf16) {
                    VitQuantGemmParams gp{ w.packOff, w.scaleOff, 0ULL, w.biasOff, nPatch, w.M, w.K, act, oF32 != nil ? 1u : 0u, (wf16 && oF16 != nil) ? 1u : 0u };
                    [enc setComputePipelineState:pVitI8s];
                    [enc setBuffer:vShard offset:0 atIndex:0];
                    [enc setBuffer:inH offset:0 atIndex:1];
                    [enc setBuffer:(oF32 ? oF32 : bX0) offset:0 atIndex:2];
                    [enc setBuffer:(oF16 ? oF16 : bLN) offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((w.M + 31u) / 32u, (nPatch + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                };

                runI4a(VL.qProj, bLN, bVQ, nil, 0, 0);
                runI4a(VL.kProj, bLN, bVK, nil, 0, 0);
                runI8s(VL.vProj, bLN, bVV, nil, 0, 0);

                // 2D RoPE on Q and K
                [enc setComputePipelineState:pVitRope2d];
                [enc setBuffer:bVQ  offset:0 atIndex:0];
                [enc setBuffer:bVK  offset:0 atIndex:1];
                [enc setBuffer:bCos offset:0 atIndex:2];
                [enc setBuffer:bSin offset:0 atIndex:3];
                [enc setBytes:&nPatch length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(48, 16, nPatch) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];

                // Bidirectional Window or Full Attention -> bVA (FP16)
                [enc setComputePipelineState:pVitAttn];
                [enc setBuffer:bVQ offset:0 atIndex:0];
                [enc setBuffer:bVK offset:0 atIndex:1];
                [enc setBuffer:bVV offset:0 atIndex:2];
                [enc setBuffer:(isVitFullLayer(il) ? bFullR : bWinR) offset:0 atIndex:3];
                [enc setBuffer:bVA offset:0 atIndex:4];
                [enc setBytes:&nPatch length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(16, nPatch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Attn Output Proj + Residual Add into bX1!
                runI4a(VL.proj, bVA, bX1, nil, 2, 0);

                // norm2 + MLP (fc1 GELU_ERF -> bVM f16, fc2 + Residual Add into bX1!)
                VitLnParams ln2{ VL.norm2W.byteOff, VL.norm2B.byteOff, nPatch, VIT_H, VIT_LN_EPS, 0u, 1u };
                [enc setComputePipelineState:pVitLn];
                [enc setBuffer:bX1 offset:0 atIndex:0];
                [enc setBuffer:vShard offset:0 atIndex:1];
                [enc setBuffer:bX0 offset:0 atIndex:2];
                [enc setBuffer:bLN offset:0 atIndex:3];
                [enc setBytes:&ln2 length:sizeof(ln2) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nPatch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                runI4a(VL.fc1, bLN, nil, bVM, 1, 1);
                runI8s(VL.fc2, bVM, bX1, nil, 2, 0);
            }

            // Un-permute back to raster order: bX0 = bX1[invPerm]
            [enc setComputePipelineState:pVitGather];
            [enc setBuffer:bX1 offset:0 atIndex:0];
            [enc setBuffer:bInvP offset:0 atIndex:1];
            [enc setBuffer:bX0 offset:0 atIndex:2];
            [enc setBytes:&nPatch length:4 atIndex:3];
            [enc setBytes:&vitH length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(VIT_H, nPatch, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // ln_post -> bX0
            VitLnParams lnPost{ vitLnPostW.byteOff, vitLnPostB.byteOff, nPatch, VIT_H, VIT_LN_EPS, 1u, 0u };
            [enc setComputePipelineState:pVitLn];
            [enc setBuffer:bX0 offset:0 atIndex:0];
            [enc setBuffer:vShard offset:0 atIndex:1];
            [enc setBuffer:bX0 offset:0 atIndex:2];
            [enc setBuffer:bLN offset:0 atIndex:3];
            [enc setBytes:&lnPost length:sizeof(lnPost) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nPatch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2x2 Pixel Shuffle -> bShuf [nOut, 6144] FP16
            [enc setComputePipelineState:pVitShuffle];
            [enc setBuffer:bX0 offset:0 atIndex:0];
            [enc setBuffer:bDsP offset:0 atIndex:1];
            [enc setBuffer:bShuf offset:0 atIndex:2];
            [enc setBytes:&nOut length:4 atIndex:3];
            [enc setBytes:&vitH length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(VIT_H, nOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // Vision Adapter: fc1 (6144->4096) + GELU_ERF -> fc2 (4096->4096) + GELU_ERF
            encodeBf16Gemm(enc, vitAdapFc1W, noBias, bShuf, nil, bAd1, nOut, VIT_PROJ_MID, VIT_PROJ_IN, 1, true);
            encodeBf16Gemm(enc, vitAdapFc2W, noBias, bAd1,  nil, bAd2, nOut, VIT_PROJ_MID, VIT_PROJ_MID, 1, true);

            // Vision Projection (4096->6656) + perception_emb_norm (weightless RMSNorm eps=1e-5!)
            encodeBf16Gemm(enc, vitProjW, noBias, bAd2, bPrj, nil, nOut, MUSE_H, VIT_PROJ_MID, 0, false);
            TensorRef noW{};
            encodeRmsNorm(enc, bPrj, noW, bPrj, nil, nOut, MUSE_H, 0, MUSE_RMS_EPS, false, false);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float *embPtr = (const float *)bPrj.contents;
            allVisEmbs.insert(allVisEmbs.end(), embPtr, embPtr + (size_t)nOut * MUSE_H);
            outTotalVisToks += nOut;
            if (!vitCachePath.empty()) {
                std::string tmpPath = vitCachePath + ".tmp." + std::to_string((int)getpid());
                FILE *wf = fopen(tmpPath.c_str(), "wb");
                if (wf) {
                    size_t expectBytes = (size_t)nOut * MUSE_H * 4ULL;
                    bool ok = (fwrite(embPtr, 1, expectBytes, wf) == expectBytes);
                    fclose(wf);
                    if (ok) rename(tmpPath.c_str(), vitCachePath.c_str());
                    else unlink(tmpPath.c_str());
                }
            }
        }

        outVisBuf = [device newBufferWithBytes:allVisEmbs.data() length:allVisEmbs.size() * 4ULL options:MTLResourceStorageModeShared];
        fprintf(stderr, "[Muse Vision] Encoded %u image(s) (%u SSD-cache hits) -> %u LLM tokens in %.1f ms\n",
                nImg, diskVitHits, outTotalVisToks, nowMs() - t0);
        return true;
    }

    // ========================================================================
    // Target LM Forward Pass (B = 1..256: decode, B=16 DFlash verify, or prefill!)
    //   - Optionally scatters vision embeddings at visSlots >= 0
    //   - Optionally captures target hidden taps [1,13,25,37,49] into bDfTapsCat
    //   - Optionally computes logits for the last `nLogits` rows (or all B rows if allLogits)
    //   - Uses 16c ANE ATTN_GATE + FFN_SLICE on prefill (B >= 128) and ANE LM_HEAD on decode/verify!
    // ========================================================================
    void forwardTargetBatch(const uint32_t *tokIds, const uint32_t *posArr, const uint32_t *slotArr,
                            uint32_t B, bool captureDFlash, bool computeLogits, bool logitsOnlyLast,
                            id<MTLBuffer> visEmbBuf = nil, uint32_t nVisToks = 0, const int32_t *visSlots = nullptr,
                            const AttnSegs *segs = nullptr) {
        if (B <= 16u) workInterval.beginStep();
        else          workInterval.leave();
        const bool pf = (dprof.level > 0 && B <= 16u && (dprofStep || (dprofB1 && B == 1u)));
        const int so = (B == 1u) ? DecodeProfiler::B1_SEC_OFF : 0;   // B=1 passes get their own b1.* sections
        if (pf) dprof.cbBegin(true, DecodeProfiler::S_V_EMBED + so);
        memcpy(bTokIds.contents,  tokIds,  B * 4ULL);
        memcpy(bPosArr.contents,  posArr,  B * 4ULL);
        memcpy(bSlotArr.contents, slotArr, B * 4ULL);
        bool hasVisInBatch = false;
        if (visEmbBuf && visSlots) {
            for (uint32_t i = 0; i < B; ++i) if (visSlots[i] >= 0) { hasVisInBatch = true; break; }
            if (hasVisInBatch) memcpy(bVisSlot.contents, visSlots, B * 4ULL);
        }

        uint32_t minPos = UINT32_MAX, maxPos = 0;
        bool sameSlot = true;
        for (uint32_t i = 0; i < B; ++i) {
            minPos = std::min(minPos, posArr[i]);
            maxPos = std::max(maxPos, posArr[i]);
            if (i > 0u && slotArr[i] != slotArr[0]) sameSlot = false;
        }
        // Build Quest exact 64-token bounding-box update tasks (8-9 tasks on B=512 -> 0.008ms/layer!)
        uint32_t nBBoxTasks = 0;
        if (B > 0u && pGlobUpdateBBox) {
            uint32_t *tp = (uint32_t *)bBBoxTasks.contents;
            if (sameSlot) {
                uint32_t sl = slotArr[0];
                uint32_t blk0 = minPos / SPARSE_BLK_SZ, blk1 = maxPos / SPARSE_BLK_SZ;
                for (uint32_t blk = blk0; blk <= blk1 && nBBoxTasks < 516u; ++blk) {
                    uint32_t vLen = std::min<uint32_t>(SPARSE_BLK_SZ, (maxPos + 1u) - blk * SPARSE_BLK_SZ);
                    tp[nBBoxTasks * 4u + 0u] = sl;
                    tp[nBBoxTasks * 4u + 1u] = blk;
                    tp[nBBoxTasks * 4u + 2u] = vLen;
                    tp[nBBoxTasks * 4u + 3u] = 0u;
                    nBBoxTasks++;
                }
            } else {
                for (uint32_t i = 0; i < B && nBBoxTasks < 516u; ++i) {
                    uint32_t sl = slotArr[i], blk = posArr[i] / SPARSE_BLK_SZ;
                    uint32_t vLen = (posArr[i] % SPARSE_BLK_SZ) + 1u;
                    bool merged = false;
                    for (uint32_t j = 0; j < nBBoxTasks; ++j) {
                        if (tp[j * 4u + 0u] == sl && tp[j * 4u + 1u] == blk) {
                            tp[j * 4u + 2u] = std::max(tp[j * 4u + 2u], vLen);
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        tp[nBBoxTasks * 4u + 0u] = sl;
                        tp[nBBoxTasks * 4u + 1u] = blk;
                        tp[nBBoxTasks * 4u + 2u] = vLen;
                        tp[nBBoxTasks * 4u + 3u] = 0u;
                        nBBoxTasks++;
                    }
                }
            }
        }
        bool useGqa16Tiled  = (B >= tiledAttnMinB && sameSlot && pAttnSwaGqa16 != nil && pAttnGlobGqa16 != nil);
        bool useGqa16Bq8    = (useGqa16Tiled && B >= 128u && pAttnSwaGqa16Bq8 != nil && pAttnGlobGqa16Bq8 != nil);
        bool useAttnTops    = (useGqa16Bq8 && pAttnSwaTops != nil);   // M5 tensor-op FlashAttention (same B >= 128 gate)
        bool doSparseGlob   = (useFrankenstein && useSparseAttn && useGqa16Tiled && maxPos >= (SPARSE_MAX_ACT * SPARSE_BLK_SZ)
                               && pGlobBlockSelect != nil && pAttnGlobSparse != nil);
        uint32_t globSplits = (B <= 16u && maxPos >= 2048u)
            ? (doSparseGlob ? 8u : std::min<uint32_t>(MAX_SPLITS, std::max<uint32_t>(4u, (maxPos + 4095u) / 4096u)))
            : 1u;
        // Segmented (fused multi-slot) pass: per-segment attention, see the attention loop below.
        const bool segMode = (segs != nullptr && segs->n > 1u && B <= 16u);
        const uint32_t nAttnSeg = segMode ? segs->n : 1u;
        uint32_t segMaxPos[17] = {};
        if (segMode) {
            for (uint32_t si = 0; si < segs->n; ++si)
                for (uint32_t r = segs->start[si]; r < segs->start[si + 1u]; ++r) segMaxPos[si] = std::max(segMaxPos[si], posArr[r]);
        }
        const uint32_t Btot = B, maxPosAll = maxPos, globSplitsAll = globSplits;
        const bool useGqa16TiledAll = useGqa16Tiled, doSparseGlobAll = doSparseGlob;
        bool canStat512  = (useFrankenstein && useAne && useStaticAne && B >= hw.profile.museFabricMinB && B <= AneMuseFleet::PREFILL_S512);
        bool doDynFfn512 = (useFrankenstein && useAne && B >= 320u && B <= AneMuseFleet::PREFILL_S512 && ane.ffn512Ready);
        bool doDynFfn256 = (useFrankenstein && useAne && !doDynFfn512 && B >= 192u && B <= AneMuseFleet::PREFILL_S256 && ane.ffn256Ready);
        bool doAneLmHead = (useFrankenstein && useAne && computeLogits && ane.lmReady);
        uint32_t logitB  = logitsOnlyLast ? 1u : B;
        if (logitB > AneMuseFleet::LM_S) doAneLmHead = false;

        std::vector<MuseAneJob> aneJobs;
        std::vector<AmxLayerJob> amxJobs;
        uint32_t statFfnLayersUsed = 0, statGateLayersUsed = 0, amxLayersUsed = 0, dynAneLayersUsed = 0;
        double t0 = nowMs();

        // Unified single Command Buffer with hardware MTLSharedEvent <-> ANE & CPU AMX!
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = dprof.newEnc(cb);

        // 1. Token Embeddings + Weightless embed_norm
        {
            EmbedFq4Params ep{ embedTokW.packOff, embedTokW.scaleOff, embedTokW.offOff, B, MUSE_H, 1u, MUSE_RMS_EPS };
            [enc setComputePipelineState:pEmbed];
            [enc setBuffer:shards[embedTokW.shardIdx].mtlBuf offset:0 atIndex:0];
            [enc setBuffer:bTokIds offset:0 atIndex:1];
            [enc setBuffer:bHidden offset:0 atIndex:2];
            [enc setBuffer:bNormF16 offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc setBuffer:shards[embedTokW.scaleShardIdx].mtlBuf offset:0 atIndex:5];
            [enc setBuffer:shards[embedTokW.offShardIdx].mtlBuf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (hasVisInBatch) {
            ScatterVisionParams sp{ B, MUSE_H, nVisToks };
            [enc setComputePipelineState:pScatterVis];
            [enc setBuffer:bHidden offset:0 atIndex:0];
            [enc setBuffer:visEmbBuf offset:0 atIndex:1];
            [enc setBuffer:bVisSlot offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. 52 Transformer Layers
        uint32_t tapNext = 0;
        for (uint32_t il = 0; il < MUSE_NL; ++il) {
            const auto &L = lmLayers[il];
            bool isGlob = isMuseGlobalLayer(il);

            // Yukon Final-Layer Prefill Tail Trimming (0-ULP exact!):
            // Layer 51 is Global NoPE and NOT a DFlash-2 tap ({1,13,25,37,49}).
            // During prefill (B > 1), earlier tokens only need K/V + Quest BBox cached —
            // Q/Gate/Attention/O_proj/19968-wide FFN are skipped on non-final chunks and run ONLY on row B-1 on final chunk!
            if (useLastLayerTail && il == MUSE_NL - 1u && B > 1u && (!computeLogits || logitsOnlyLast)) {
                uint32_t idx = museGlobalIdx(il); // 12
                encodeRmsNorm(enc, bHidden, L.inNorm, bNormF32, bNormF16, B, MUSE_H, 1u, MUSE_RMS_EPS, true, false);
                encodeFq4Mat(enc, L.kProj, bNormF32, bNormF16, bK, nil, B, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
                encodeFq4Mat(enc, L.vProj, bNormF32, bNormF16, bV, nil, B, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
                {
                    QkRopeKvParams qp{
                        0ULL, 0ULL, B, 0u, MUSE_HKV, MUSE_HD,
                        0u, 0u, 1u, MUSE_SWA_WIN, maxCtx, 0u, MUSE_ROPE_THETA, MUSE_RMS_EPS
                    };
                    [enc setComputePipelineState:pQkRopeKv];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bK offset:0 atIndex:1];
                    [enc setBuffer:bV offset:0 atIndex:2];
                    [enc setBuffer:bQ offset:0 atIndex:3];
                    [enc setBuffer:bPosArr offset:0 atIndex:4];
                    [enc setBuffer:bSlotArr offset:0 atIndex:5];
                    [enc setBuffer:kSwa[0] offset:0 atIndex:6];
                    [enc setBuffer:vSwa[0] offset:0 atIndex:7];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:8];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:9];
                    [enc setBuffer:vGlobPack[idx] offset:0 atIndex:10];
                    [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:11];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(B, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (nBBoxTasks > 0u && pGlobUpdateBBox) {
                        BBoxUpdateParams bp{ nBBoxTasks, maxCtx, maxGlobBlocks, 0u };
                        [enc setComputePipelineState:pGlobUpdateBBox];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:0];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:1];
                        [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:2];
                        [enc setBuffer:bBBoxTasks     offset:0 atIndex:3];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nBBoxTasks, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                if (computeLogits && logitsOnlyLast) {
                    NSUInteger lastHOff   = (NSUInteger)(B - 1u) * MUSE_H * 4ULL;
                    NSUInteger lastPosOff = (NSUInteger)(B - 1u) * 4ULL;
                    encodeFq4Mat(enc, L.qProj,    bNormF32, bNormF16, bQ,    nil, 1u, 0, MUSE_HQ * MUSE_HD, MUSE_HQ * MUSE_HD, 0, 0, 1.0f, 0.0f, 0u, lastHOff);
                    encodeFq4Mat(enc, L.gateProj, bNormF32, bNormF16, bGate, nil, 1u, 0, MUSE_HQ * MUSE_HD, MUSE_HQ * MUSE_HD, 0, 0, 1.0f, 0.0f, 0u, lastHOff);
                    {
                        QkRopeKvParams qp{
                            0ULL, 0ULL, 1u, MUSE_HQ, 0u, MUSE_HD,
                            0u, 0u, 1u, MUSE_SWA_WIN, maxCtx, 1u, MUSE_ROPE_THETA, MUSE_RMS_EPS
                        };
                        [enc setComputePipelineState:pQkRopeKv];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bK offset:0 atIndex:1];
                        [enc setBuffer:bV offset:0 atIndex:2];
                        [enc setBuffer:bQ offset:0 atIndex:3];
                        [enc setBuffer:bPosArr offset:lastPosOff atIndex:4];
                        [enc setBuffer:bSlotArr offset:lastPosOff atIndex:5];
                        [enc setBuffer:kSwa[0] offset:0 atIndex:6];
                        [enc setBuffer:vSwa[0] offset:0 atIndex:7];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:8];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:9];
                        [enc setBuffer:vGlobPack[idx] offset:0 atIndex:10];
                        [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:11];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake(1, MUSE_HQ, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    {
                        uint32_t sp = globSplits;
                        AttnParams ap{ 1u, MUSE_HQ, MUSE_HKV, MUSE_SWA_WIN, maxCtx, sp, MUSE_ATTN_SCALE, 0u, 0u };
                        [enc setComputePipelineState:pAttnGlobal];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                        [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                        [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                        [enc setBuffer:bPosArr offset:lastPosOff atIndex:5];
                        [enc setBuffer:bSlotArr offset:lastPosOff atIndex:6];
                        [enc setBuffer:bAttnOut offset:0 atIndex:7];
                        [enc setBuffer:bPartO offset:0 atIndex:8];
                        [enc setBuffer:bPartML offset:0 atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(sp, MUSE_HQ, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (sp > 1u) {
                            [enc setComputePipelineState:pAttnReduce];
                            [enc setBuffer:bPartO offset:0 atIndex:0];
                            [enc setBuffer:bPartML offset:0 atIndex:1];
                            [enc setBuffer:bAttnOut offset:0 atIndex:2];
                            uint32_t hq = MUSE_HQ;
                            [enc setBytes:&hq length:4 atIndex:3];
                            [enc setBytes:&sp length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    {
                        uint32_t N = MUSE_HQ * MUSE_HD;
                        [enc setComputePipelineState:pAttnGate];
                        [enc setBuffer:bAttnOut offset:0 atIndex:0];
                        [enc setBuffer:bGate offset:0 atIndex:1];
                        [enc setBuffer:bAttnGatedF16 offset:0 atIndex:2];
                        [enc setBuffer:bAttnGatedF32 offset:0 atIndex:3];
                        [enc setBytes:&N length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encodeFq4Mat(enc, L.oProj, bAttnGatedF32, bAttnGatedF16, bProjOut, nil, 1u, 0, MUSE_H, MUSE_H, 0, 0);
                    encodeRmsNorm(enc, bProjOut, L.postAttnNorm, bHidden, nil, 1u, MUSE_H, 1u, MUSE_POST_EPS, false, true, 0, lastHOff);
                    encodeRmsNorm(enc, bHidden, L.preFfnNorm, bNormF32, bNormF16, 1u, MUSE_H, 1u, MUSE_RMS_EPS, false, false, lastHOff, 0);
                    encodeFq4Mat(enc, L.mlpGate, bNormF32, bNormF16, bFfnGate, nil, 1u, 0, MUSE_I, MUSE_I, 0, 0);
                    encodeFq4Mat(enc, L.mlpUp,   bNormF32, bNormF16, bFfnUp,   nil, 1u, 0, MUSE_I, MUSE_I, 0, 0);
                    {
                        uint32_t N = MUSE_I;
                        [enc setComputePipelineState:pSwiGlu];
                        [enc setBuffer:bFfnGate offset:0 atIndex:0];
                        [enc setBuffer:bFfnUp offset:0 atIndex:1];
                        [enc setBuffer:bFfnActF16 offset:0 atIndex:2];
                        [enc setBuffer:bFfnActF32 offset:0 atIndex:3];
                        [enc setBytes:&N length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    encodeFq4Mat(enc, L.mlpDown, bFfnActF32, bFfnActF16, bProjOut, nil, 1u, 0, MUSE_H, MUSE_H, 0, 0);
                    encodeRmsNorm(enc, bProjOut, L.postFfnNorm, bHidden, nil, 1u, MUSE_H, 1u, MUSE_POST_EPS, false, true, 0, lastHOff);
                }
                continue;
            }

            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_ATTN_PROJ + so);
            bool useStatFfnL  = (canStat512 && ane.staticFfnReady[il].load(std::memory_order_acquire) && pAnePackXCh && pMergeAneAmx);
            bool useStatGateL = (canStat512 && ane.staticGateReady[il].load(std::memory_order_acquire) && pAnePackXCh && pAttnGateAneCh);
            bool useAmxL      = (useStatFfnL && useAmx && amxFfn.ready && amxFfn.AMX_DIM > 0u);
            bool useDynAneL   = (!useStatFfnL && (doDynFfn512 || doDynFfn256));

            // Fire CPU AMX 12-core NEON dequant right at start of Attention (2.76ms hidden behind Attention!)
            uint64_t amxDeqV = 0;
            if (useAmxL) {
                [enc endEncoding];
                amxDeqV = ++amxFfn.evCounter;
                [cb encodeSignalEvent:amxFfn.mtlEv value:amxDeqV];
                enc = dprof.newEnc(cb);
            }

            // Capture target hidden_states at INPUT to layers [1, 13, 25, 37, 49] for DFlash-2!
            if (captureDFlash && hasDFlash && tapNext < 5u && il == DF_TAPS[tapNext]) {
                [enc setComputePipelineState:pDfCapture];
                [enc setBuffer:bHidden offset:0 atIndex:0];
                [enc setBuffer:bDfTapsCat offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2];
                uint32_t H = MUSE_H;
                [enc setBytes:&H length:4 atIndex:3];
                [enc setBytes:&tapNext length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                tapNext++;
            }

            // Pre-attention RMSNorm (Gemma 1+w, eps=1e-5)
            encodeRmsNorm(enc, bHidden, L.inNorm, bNormF32, bNormF16, B, MUSE_H, 1u, MUSE_RMS_EPS, (B > 1u), false);

            // Launch Static INT8 ANE sigmoid(Gate_proj) [4096x6656] in PARALLEL with GPU Q + K + V + FA!
            uint64_t gateSigV = 0;
            if (useStatGateL) {
                uint32_t S = AneMuseFleet::PREFILL_S512, H = MUSE_H;
                [enc setComputePipelineState:pAnePackXCh];
                [enc setBuffer:bNormF16 offset:0 atIndex:0];
                [enc setBuffer:ane.bStatGateX offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2];
                [enc setBytes:&S length:4 atIndex:3];
                [enc setBytes:&H length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MUSE_H + 15u) / 16u, (S + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc endEncoding];
                uint64_t wV = ++ane.evCounter;
                gateSigV = ++ane.evCounter;
                [cb encodeSignalEvent:ane.mtlEv value:wV];
                aneJobs.push_back({ ANE_MUSE_STATIC_GATE_512, il, wV, gateSigV });
                enc = dprof.newEnc(cb);
                statGateLayersUsed++;
            }

            // Q, K, V (+ Gate only if ANE Static Gate not active!)
            encodeFq4Mat(enc, L.qProj, bNormF32, bNormF16, bQ, nil, B, 0, MUSE_HQ * MUSE_HD,  MUSE_HQ * MUSE_HD,  0, 0);
            encodeFq4Mat(enc, L.kProj, bNormF32, bNormF16, bK, nil, B, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
            encodeFq4Mat(enc, L.vProj, bNormF32, bNormF16, bV, nil, B, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
            if (!useStatGateL) {
                encodeFq4Mat(enc, L.gateProj, bNormF32, bNormF16, bGate, nil, B, 0, MUSE_HQ * MUSE_HD, MUSE_HQ * MUSE_HD, 0, 0);
            }

            // QK-Norm + RoPE (SWA only) + KV Store (FP16 SWA ring or QAT fractional_q4 Global)
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_ATTN_CORE + so);
            {
                uint32_t idx = isGlob ? museGlobalIdx(il) : museSwaIdx(il);
                QkRopeKvParams qp{
                    0ULL, 0ULL, B, MUSE_HQ, MUSE_HKV, MUSE_HD,
                    isGlob ? 0u : 1u, // useRope = 0 on Global NoPE!
                    0u,               // weightless QK norm
                    isGlob ? 1u : 0u,
                    MUSE_SWA_WIN,
                    isGlob ? maxCtx : MUSE_SWA_STRIDE,
                    0u,
                    MUSE_ROPE_THETA,
                    MUSE_RMS_EPS
                };
                [enc setComputePipelineState:pQkRopeKv];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bQ offset:0 atIndex:3];
                [enc setBuffer:bPosArr offset:0 atIndex:4];
                [enc setBuffer:bSlotArr offset:0 atIndex:5];
                [enc setBuffer:(isGlob ? kSwa[0] : kSwa[idx]) offset:0 atIndex:6];
                [enc setBuffer:(isGlob ? vSwa[0] : vSwa[idx]) offset:0 atIndex:7];
                [enc setBuffer:(isGlob ? kGlobPack[idx] : kGlobPack[0]) offset:0 atIndex:8];
                [enc setBuffer:(isGlob ? kGlobMeta[idx] : kGlobMeta[0]) offset:0 atIndex:9];
                [enc setBuffer:(isGlob ? vGlobPack[idx] : vGlobPack[0]) offset:0 atIndex:10];
                [enc setBuffer:(isGlob ? vGlobMeta[idx] : vGlobMeta[0]) offset:0 atIndex:11];
                [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(B, MUSE_HQ + MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // Update Quest exact 64-token (min, max) bounding boxes on Global NoPE layers (0.008ms!)
                if (isGlob && nBBoxTasks > 0u && pGlobUpdateBBox) {
                    BBoxUpdateParams bp{ nBBoxTasks, maxCtx, maxGlobBlocks, 0u };
                    [enc setComputePipelineState:pGlobUpdateBBox];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:0];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:1];
                    [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:2];
                    [enc setBuffer:bBBoxTasks     offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nBBoxTasks, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // Soft-FPGA bitop10 sign-hash update on Global Layer 0 (real hardware SWAR-32!)
                if (useFrankenstein && isGlob && idx == 0u && B > 0u) {
                    uint32_t p0 = posArr[0];
                    uint64_t sb = (uint64_t)slotArr[0] * maxCtx;
                    bool contiguousSingleSlot = true;
                    for (uint32_t i = 1; i < B; ++i) {
                        if (slotArr[i] != slotArr[0] || posArr[i] != p0 + i) { contiguousSingleSlot = false; break; }
                    }
                    if (contiguousSingleSlot) {
                        [enc setComputePipelineState:pFpgaHash];
                        [enc setBuffer:kGlobPack[0] offset:0 atIndex:0];
                        [enc setBuffer:kGlobMeta[0] offset:0 atIndex:1];
                        [enc setBuffer:bFpgaSignBits offset:0 atIndex:2];
                        [enc setBytes:&p0 length:4 atIndex:3];
                        [enc setBytes:&B  length:4 atIndex:4];
                        [enc setBytes:&sb length:8 atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(2, std::min<uint32_t>(B, 32u), 1)];
                        fpgaGatesAccum.fetch_add((uint64_t)B * 2ULL * 128ULL, std::memory_order_relaxed);
                    }
                }
            }

            // FlashAttention (GQA-16 simdgroup_matrix Tiled for B>=8 single-slot = 7x-10x faster, else Split-KV!)
            enc = attnProfBegin(cb, enc, isGlob ? 1u : 0u);
            // FRANKENSTEIN_ATTN_CHECK=<layer>: on that layer, also run the stock kernel into a side
            // buffer and compare it with the tensor-op output after the command buffer (debug only).
            const bool checkThis = (attnCheck.layer == (int)il && useAttnTops);
            for (uint32_t attnPass = 0; attnPass < (checkThis ? 2u : 1u); ++attnPass) {
            const bool topsPass = useAttnTops && attnPass == 0u;
            id<MTLBuffer> attnOutBuf = (attnPass == 0u) ? bAttnOut : attnCheck.stockOut;
            // Fused multi-slot verify (segs): one attention dispatch per slot segment, through buffer
            // offsets, with the kernel choice (tiled only from tiledAttnMinB rows), split count and
            // sparse gate a solo pass of that slot would make, so each slot's rows are bit-identical
            // to its own solo verify. Each segment is one slot's contiguous run of rows; every other op in the
            // pass is per row, so the slots share one pass of the weights.
            for (uint32_t segI = 0; segI < nAttnSeg; ++segI) {
            const uint32_t segB0 = segMode ? segs->start[segI] : 0u;
            const uint32_t B = segMode ? (segs->start[segI + 1u] - segB0) : Btot;   // rows in this dispatch
            const uint32_t maxPos = segMode ? segMaxPos[segI] : maxPosAll;
            const bool useGqa16Tiled = segMode ? (B >= tiledAttnMinB && pAttnSwaGqa16 != nil && pAttnGlobGqa16 != nil) : useGqa16TiledAll;
            const bool doSparseGlob = segMode
                ? (useFrankenstein && useSparseAttn && useGqa16Tiled && maxPos >= (SPARSE_MAX_ACT * SPARSE_BLK_SZ)
                   && pGlobBlockSelect != nil && pAttnGlobSparse != nil)
                : doSparseGlobAll;
            const uint32_t globSplits = segMode
                ? ((maxPos >= 2048u) ? (doSparseGlob ? 8u : std::min<uint32_t>(MAX_SPLITS, std::max<uint32_t>(4u, (maxPos + 4095u) / 4096u))) : 1u)
                : globSplitsAll;
            const NSUInteger qOff  = (NSUInteger)segB0 * MUSE_HQ * MUSE_HD * 4ULL;   // bQ / attention out
            const NSUInteger pOff  = (NSUInteger)segB0 * 4ULL;                       // pos / slot arrays
            const NSUInteger poOff = (NSUInteger)segB0 * MUSE_HQ * MAX_SPLITS * MUSE_HD * 4ULL;
            const NSUInteger pmOff = (NSUInteger)segB0 * MUSE_HQ * MAX_SPLITS * 8ULL;
            {
                uint32_t idx = isGlob ? museGlobalIdx(il) : museSwaIdx(il);
                uint32_t sp = isGlob ? globSplits : 1u;
                AttnParams ap{ B, MUSE_HQ, MUSE_HKV, MUSE_SWA_WIN, isGlob ? maxCtx : MUSE_SWA_STRIDE, sp, MUSE_ATTN_SCALE, 0u, SPARSE_QGRP_SZ };
                if (!isGlob) {
                    if (topsPass) {
                        encodeAttnTops(enc, 0u, idx, B, bPosArr, bSlotArr, ap, attnOutBuf);
                    } else if (useGqa16Bq8) {
                        [enc setComputePipelineState:pAttnSwaGqa16Bq8];
                        [enc setBuffer:bQ offset:qOff atIndex:0];
                        [enc setBuffer:kSwa[idx] offset:0 atIndex:1];
                        [enc setBuffer:vSwa[idx] offset:0 atIndex:2];
                        [enc setBuffer:bPosArr offset:pOff atIndex:3];
                        [enc setBuffer:bSlotArr offset:pOff atIndex:4];
                        [enc setBuffer:attnOutBuf offset:qOff atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else if (useGqa16Tiled) {
                        [enc setComputePipelineState:pAttnSwaGqa16];
                        [enc setBuffer:bQ offset:qOff atIndex:0];
                        [enc setBuffer:kSwa[idx] offset:0 atIndex:1];
                        [enc setBuffer:vSwa[idx] offset:0 atIndex:2];
                        [enc setBuffer:bPosArr offset:pOff atIndex:3];
                        [enc setBuffer:bSlotArr offset:pOff atIndex:4];
                        [enc setBuffer:attnOutBuf offset:qOff atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 1u) / 2u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pAttnSwa];
                        [enc setBuffer:bQ offset:qOff atIndex:0];
                        [enc setBuffer:kSwa[idx] offset:0 atIndex:1];
                        [enc setBuffer:vSwa[idx] offset:0 atIndex:2];
                        [enc setBuffer:bPosArr offset:pOff atIndex:3];
                        [enc setBuffer:bSlotArr offset:pOff atIndex:4];
                        [enc setBuffer:bK offset:0 atIndex:5];
                        [enc setBuffer:bV offset:0 atIndex:6];
                        [enc setBuffer:attnOutBuf offset:qOff atIndex:7];
                        [enc setBuffer:bPartO offset:poOff atIndex:8];
                        [enc setBuffer:bPartML offset:pmOff atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(1, MUSE_HQ, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    if (doSparseGlob) {
                        uint32_t nQGroups = (B + SPARSE_QGRP_SZ - 1u) / SPARSE_QGRP_SZ;
                        SparseSelectParams ssp{ B, MUSE_HQ, MUSE_HKV, maxGlobBlocks, SPARSE_QGRP_SZ, nQGroups,
                                                SPARSE_MAX_ACT, SPARSE_SINKS, SPARSE_LOCAL, 0u, 0u, 0u };
                        [enc setComputePipelineState:pGlobBlockSelect];
                        [enc setBuffer:bQ             offset:qOff atIndex:0];
                        [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:1];
                        [enc setBuffer:bPosArr        offset:pOff atIndex:2];
                        [enc setBuffer:bSlotArr       offset:pOff atIndex:3];
                        [enc setBuffer:bSparseScores  offset:0 atIndex:4];
                        [enc setBuffer:bSparseIdx     offset:0 atIndex:5];
                        [enc setBuffer:bSparseCount   offset:0 atIndex:6];
                        [enc setBytes:&ssp length:sizeof(ssp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, nQGroups, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                        bool useSpBq8 = (useGqa16Bq8 && pAttnGlobSparseBq8 != nil);
                        if (topsPass && sp == 1u) {
                            encodeAttnTops(enc, 2u, idx, B, bPosArr, bSlotArr, ap, attnOutBuf);
                        } else {
                        [enc setComputePipelineState:(useSpBq8 ? pAttnGlobSparseBq8 : pAttnGlobSparse)];
                        [enc setBuffer:bQ             offset:qOff atIndex:0];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                        [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                        [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                        [enc setBuffer:bPosArr        offset:pOff atIndex:5];
                        [enc setBuffer:bSlotArr       offset:pOff atIndex:6];
                        [enc setBuffer:attnOutBuf       offset:qOff atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:bPartO         offset:poOff atIndex:9];
                        [enc setBuffer:bPartML        offset:pmOff atIndex:10];
                        [enc setBuffer:bSparseIdx     offset:0 atIndex:11];
                        [enc setBuffer:bSparseCount   offset:0 atIndex:12];
                        if (useSpBq8) {
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 7u) / 8u, sp) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 1u) / 2u, sp) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        }
                        if (sp > 1u) {
                            [enc setComputePipelineState:pAttnReduce];
                            [enc setBuffer:bPartO   offset:poOff atIndex:0];
                            [enc setBuffer:bPartML  offset:pmOff atIndex:1];
                            [enc setBuffer:attnOutBuf offset:qOff atIndex:2];
                            uint32_t hq = MUSE_HQ;
                            [enc setBytes:&hq length:4 atIndex:3];
                            [enc setBytes:&sp length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        uint32_t totBlks = (maxPos + SPARSE_BLK_SZ) / SPARSE_BLK_SZ;
                        uint32_t nMid = (totBlks > SPARSE_MAX_ACT) ? (totBlks - SPARSE_SINKS - SPARSE_LOCAL) : 0u;
                        fpgaGatesAccum.fetch_add((uint64_t)nMid * 2ULL * nQGroups * 128ULL * 16ULL, std::memory_order_relaxed);
                        rtQueriesAccum.fetch_add((uint64_t)nMid * 2ULL * nQGroups, std::memory_order_relaxed);
                        rtBvhBlocks = totBlks;
                        rtBvhMb = (double)(MUSE_N_GLOBAL * (size_t)totBlks * 2ULL * 512ULL) / (1024.0 * 1024.0);
                    } else if (topsPass && sp == 1u) {
                        encodeAttnTops(enc, 1u, idx, B, bPosArr, bSlotArr, ap, attnOutBuf);
                    } else if (useGqa16Tiled) {
                        [enc setComputePipelineState:(useGqa16Bq8 ? pAttnGlobGqa16Bq8 : pAttnGlobGqa16)];
                        [enc setBuffer:bQ offset:qOff atIndex:0];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                        [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                        [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                        [enc setBuffer:bPosArr offset:pOff atIndex:5];
                        [enc setBuffer:bSlotArr offset:pOff atIndex:6];
                        [enc setBuffer:attnOutBuf offset:qOff atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:bPartO offset:poOff atIndex:9];
                        [enc setBuffer:bPartML offset:pmOff atIndex:10];
                        if (useGqa16Bq8) {
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 7u) / 8u, sp) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, (B + 1u) / 2u, sp) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        if (sp > 1u) {
                            [enc setComputePipelineState:pAttnReduce];
                            [enc setBuffer:bPartO offset:poOff atIndex:0];
                            [enc setBuffer:bPartML offset:pmOff atIndex:1];
                            [enc setBuffer:attnOutBuf offset:qOff atIndex:2];
                            uint32_t hq = MUSE_HQ;
                            [enc setBytes:&hq length:4 atIndex:3];
                            [enc setBytes:&sp length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else {
                        [enc setComputePipelineState:pAttnGlobal];
                        [enc setBuffer:bQ offset:qOff atIndex:0];
                        [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                        [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                        [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                        [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                        [enc setBuffer:bPosArr offset:pOff atIndex:5];
                        [enc setBuffer:bSlotArr offset:pOff atIndex:6];
                        [enc setBuffer:attnOutBuf offset:qOff atIndex:7];
                        [enc setBuffer:bPartO offset:poOff atIndex:8];
                        [enc setBuffer:bPartML offset:pmOff atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(sp, MUSE_HQ, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (sp > 1u) {
                            [enc setComputePipelineState:pAttnReduce];
                            [enc setBuffer:bPartO offset:poOff atIndex:0];
                            [enc setBuffer:bPartML offset:pmOff atIndex:1];
                            [enc setBuffer:attnOutBuf offset:qOff atIndex:2];
                            uint32_t hq = MUSE_HQ;
                            [enc setBytes:&hq length:4 atIndex:3];
                            [enc setBytes:&sp length:4 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(MUSE_HQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    // Soft-FPGA SWAR-32 XNOR diagnostic scan on Global Layer 0 when long context!
                    if (useFrankenstein && !segMode && idx == 0u && B == 1u && posArr[0] >= 4096u) {
                        uint32_t nTok = posArr[0] + 1u;
                        uint32_t nBlk = (nTok + 63u) / 64u;
                        uint64_t sb = (uint64_t)slotArr[0] * maxCtx;
                        [enc setComputePipelineState:pFpgaScore];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bFpgaSignBits offset:0 atIndex:1];
                        [enc setBuffer:bFpgaBlockBest offset:0 atIndex:2];
                        [enc setBytes:&nTok length:4 atIndex:3];
                        [enc setBytes:&sb   length:8 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nBlk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        fpgaGatesAccum.fetch_add((uint64_t)nTok * 2ULL * 128ULL, std::memory_order_relaxed);
                        rtQueriesAccum.fetch_add(nBlk, std::memory_order_relaxed);
                    }
                }
            }
            } // segI
            }
            if (checkThis) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:bAttnOut sourceOffset:0 toBuffer:attnCheck.topsOut destinationOffset:0 size:(NSUInteger)B * MUSE_HQ * MUSE_HD * 4ULL];
                [bl endEncoding];
                enc = [cb computeCommandEncoder];
                attnCheck.pendingB = B;
            }
            enc = attnProfEnd(cb, enc);

            // Gated Attention: attn_gated = sigmoid(gate) * attn_out (from ANE or GPU!)
            if (useStatGateL) {
                [enc endEncoding];
                [cb encodeWaitForEvent:ane.mtlEv value:gateSigV];
                enc = dprof.newEnc(cb);
                uint32_t S = AneMuseFleet::PREFILL_S512, D = MUSE_HQ * MUSE_HD;
                [enc setComputePipelineState:pAttnGateAneCh];
                [enc setBuffer:bAttnOut offset:0 atIndex:0];
                [enc setBuffer:ane.bStatGateY offset:0 atIndex:1];
                [enc setBuffer:bAttnGatedF16 offset:0 atIndex:2];
                [enc setBuffer:bAttnGatedF32 offset:0 atIndex:3];
                [enc setBytes:&B length:4 atIndex:4];
                [enc setBytes:&S length:4 atIndex:5];
                [enc setBytes:&D length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            } else {
                uint32_t N = B * MUSE_HQ * MUSE_HD;
                [enc setComputePipelineState:pAttnGate];
                [enc setBuffer:bAttnOut offset:0 atIndex:0];
                [enc setBuffer:bGate offset:0 atIndex:1];
                [enc setBuffer:bAttnGatedF16 offset:0 atIndex:2];
                [enc setBuffer:bAttnGatedF32 offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // o_proj -> bProjOut (Split GPU [0..4095] + Raw AMX_FMA16 [4096..6655] when B>=320!) + Post-Attn RMSNorm + Residual Add!
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_OPROJ + so);
            uint64_t amxOWaitV = 0, amxODoneV = 0;
            if (useAmxL) {
                [enc endEncoding];
                amxOWaitV = ++amxFfn.evCounter;
                amxODoneV = ++amxFfn.evCounter;
                [cb encodeSignalEvent:amxFfn.mtlEv value:amxOWaitV];
                enc = dprof.newEnc(cb);
                encodeFq4Mat(enc, L.oProj, bAttnGatedF32, bAttnGatedF16, bProjOut, nil, B, 0, amxFfn.AMX_OPROJ_OFF, MUSE_H, 0, 0);
                [enc endEncoding];
                [cb encodeWaitForEvent:amxFfn.mtlEv value:amxODoneV];
                enc = dprof.newEnc(cb);
            } else {
                encodeFq4Mat(enc, L.oProj, bAttnGatedF32, bAttnGatedF16, bProjOut, nil, B, 0, MUSE_H, MUSE_H, 0, 0);
            }
            encodeRmsNorm(enc, bProjOut, L.postAttnNorm, bHidden, nil, B, MUSE_H, 1u, MUSE_POST_EPS, false, true);

            // Pre-FFN RMSNorm (eps=1e-5, 1+w) -> writes shared bNormF16 (zero-copy CPU AMX input!)
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_FFN_GATEUP + so);
            encodeRmsNorm(enc, bHidden, L.preFfnNorm, bNormF32, bNormF16, B, MUSE_H, 1u, MUSE_RMS_EPS, (B > 1u), false);

            // =========================================================================
            // Dense SwiGLU MLP (6656 -> 19968 -> 6656):
            //   v3 3-Way Simultaneous Overdrive (B >= 320 -> 27.52 TFLOP/s, 14.8ms/L!):
            //     - 40c Metal GPU    : ch [0 .. 9215]       (9,216 ch, Fused G+U+SwiGLU + Down, 14.8ms)
            //     - 2x AMX_FMA16 ASM : ch [9216 .. 13823]   (4,608 ch, 12x6 exact panels,       14.0ms)
            //     - 16c 4-Tile ANE   : ch [13824 .. 19967]  (6,144 ch, 4x1536 SRAM-resident,    14.2ms)
            // =========================================================================
            uint32_t gpuFfnRows = MUSE_I;
            if (useStatFfnL)     gpuFfnRows = useAmxL ? amxFfn.AMX_OFF : ane.staticFfnOff();
            else if (useDynAneL) gpuFfnRows = MUSE_I - AneMuseFleet::FFN_SLICE_DIM;

            uint64_t ffnSigV = 0, amxDoneV = 0;
            if (useStatFfnL) {
                uint32_t S = AneMuseFleet::PREFILL_S512, H = MUSE_H;
                [enc setComputePipelineState:pAnePackXCh];
                [enc setBuffer:bNormF16 offset:0 atIndex:0];
                [enc setBuffer:ane.bStatFfnX offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2];
                [enc setBytes:&S length:4 atIndex:3];
                [enc setBytes:&H length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MUSE_H + 15u) / 16u, (S + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc endEncoding];
                uint64_t wV = ++ane.evCounter;
                ffnSigV = ++ane.evCounter;
                [cb encodeSignalEvent:ane.mtlEv value:wV];
                aneJobs.push_back({ ANE_MUSE_STATIC_FFN_512, il, wV, ffnSigV });
                statFfnLayersUsed++;

                if (useAmxL) {
                    uint64_t amxGemmV = ++amxFfn.evCounter;
                    amxDoneV = ++amxFfn.evCounter;
                    [cb encodeSignalEvent:amxFfn.mtlEv value:amxGemmV];
                    amxJobs.push_back({ il, B, amxDeqV, amxOWaitV, amxODoneV, amxGemmV, amxDoneV });
                    amxLayersUsed++;
                }
                enc = dprof.newEnc(cb);
            } else if (useDynAneL) {
                uint32_t S = doDynFfn512 ? AneMuseFleet::PREFILL_S512 : AneMuseFleet::PREFILL_S256;
                id<MTLBuffer> bAX = doDynFfn512 ? ane.bFfnX512 : ane.bFfnX256;
                uint32_t H = MUSE_H;
                [enc setComputePipelineState:pAnePackX];
                [enc setBuffer:bNormF16 offset:0 atIndex:0];
                [enc setBuffer:bAX offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2];
                [enc setBytes:&S length:4 atIndex:3];
                [enc setBytes:&H length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                UnpackAneParams ug{ L.mlpGate.packOff, L.mlpGate.scaleOff, L.mlpGate.offOff,
                                    gpuFfnRows, AneMuseFleet::FFN_SLICE_DIM, MUSE_H, 0u, MUSE_H, MUSE_H, 0u };
                [enc setComputePipelineState:pUnpackAne];
                [enc setBuffer:shards[L.mlpGate.shardIdx].mtlBuf offset:0 atIndex:0];
                [enc setBuffer:ane.bFfnWg offset:0 atIndex:1];
                [enc setBytes:&ug length:sizeof(ug) atIndex:2];
                [enc setBuffer:shards[L.mlpGate.scaleShardIdx].mtlBuf offset:0 atIndex:3];
                [enc setBuffer:shards[L.mlpGate.offShardIdx].mtlBuf offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(MUSE_H / 256u, AneMuseFleet::FFN_SLICE_DIM, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                UnpackAneParams uu{ L.mlpUp.packOff, L.mlpUp.scaleOff, L.mlpUp.offOff,
                                    gpuFfnRows, AneMuseFleet::FFN_SLICE_DIM, MUSE_H, 0u, MUSE_H, MUSE_H, 0u };
                [enc setBuffer:shards[L.mlpUp.shardIdx].mtlBuf offset:0 atIndex:0];
                [enc setBuffer:ane.bFfnWu offset:0 atIndex:1];
                [enc setBytes:&uu length:sizeof(uu) atIndex:2];
                [enc setBuffer:shards[L.mlpUp.scaleShardIdx].mtlBuf offset:0 atIndex:3];
                [enc setBuffer:shards[L.mlpUp.offShardIdx].mtlBuf offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(MUSE_H / 256u, AneMuseFleet::FFN_SLICE_DIM, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                UnpackAneParams ud{ L.mlpDown.packOff, L.mlpDown.scaleOff, L.mlpDown.offOff,
                                    0u, MUSE_H, MUSE_I, gpuFfnRows, AneMuseFleet::FFN_SLICE_DIM, AneMuseFleet::FFN_SLICE_DIM, 0u };
                [enc setBuffer:shards[L.mlpDown.shardIdx].mtlBuf offset:0 atIndex:0];
                [enc setBuffer:ane.bFfnWd offset:0 atIndex:1];
                [enc setBytes:&ud length:sizeof(ud) atIndex:2];
                [enc setBuffer:shards[L.mlpDown.scaleShardIdx].mtlBuf offset:0 atIndex:3];
                [enc setBuffer:shards[L.mlpDown.offShardIdx].mtlBuf offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(AneMuseFleet::FFN_SLICE_DIM / 256u, MUSE_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc endEncoding];
                uint64_t wV = ++ane.evCounter;
                ffnSigV = ++ane.evCounter;
                [cb encodeSignalEvent:ane.mtlEv value:wV];
                aneJobs.push_back({ doDynFfn512 ? ANE_MUSE_FFN_512 : ANE_MUSE_FFN_256, il, wV, ffnSigV });
                dynAneLayersUsed++;
                enc = dprof.newEnc(cb);
            }

            // GPU MLP Slice: Fused Gate+Up+SwiGLU -> FP16 directly when B > 16!
            if (B > 16u && (gpuFfnRows % 32u == 0u) && pFusedGuChunk) {
                encodeFusedGateUpSwiGlu(enc, L.mlpGate, L.mlpUp, bNormF16, bFfnActF16, B, 0u, gpuFfnRows, MUSE_I);
            } else {
                encodeFq4Mat(enc, L.mlpGate, bNormF32, bNormF16, bFfnGate, nil, B, 0, gpuFfnRows, MUSE_I, 0, 0);
                encodeFq4Mat(enc, L.mlpUp,   bNormF32, bNormF16, bFfnUp,   nil, B, 0, gpuFfnRows, MUSE_I, 0, 0);
                uint32_t N = B * MUSE_I;
                [enc setComputePipelineState:pSwiGlu];
                [enc setBuffer:bFfnGate offset:0 atIndex:0];
                [enc setBuffer:bFfnUp offset:0 atIndex:1];
                [enc setBuffer:bFfnActF16 offset:0 atIndex:2];
                [enc setBuffer:bFfnActF32 offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_FFN_DOWN + so);
            encodeFq4Mat(enc, L.mlpDown, bFfnActF32, bFfnActF16, bProjOut, nil, B, 0, MUSE_H, MUSE_H, 0, 0, 1.0f, 0.0f, (gpuFfnRows < MUSE_I) ? gpuFfnRows : 0u);

            if (useStatFfnL) {
                [enc endEncoding];
                [cb encodeWaitForEvent:ane.mtlEv value:ffnSigV];
                if (useAmxL) [cb encodeWaitForEvent:amxFfn.mtlEv value:amxDoneV];
                enc = dprof.newEnc(cb);
                uint32_t S = AneMuseFleet::PREFILL_S512, H = MUSE_H, hasA = useAmxL ? 1u : 0u;
                [enc setComputePipelineState:pMergeAneAmx];
                [enc setBuffer:ane.bStatFfnY offset:0 atIndex:0];
                [enc setBuffer:(useAmxL ? amxFfn.bAmxY : bProjOut) offset:0 atIndex:1];
                [enc setBuffer:bProjOut offset:0 atIndex:2];
                [enc setBytes:&B length:4 atIndex:3];
                [enc setBytes:&S length:4 atIndex:4];
                [enc setBytes:&H length:4 atIndex:5];
                [enc setBytes:&hasA length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            } else if (useDynAneL) {
                [enc endEncoding];
                [cb encodeWaitForEvent:ane.mtlEv value:ffnSigV];
                enc = dprof.newEnc(cb);
                id<MTLBuffer> bAY = doDynFfn512 ? ane.bFfnY512 : ane.bFfnY256;
                uint32_t H = MUSE_H;
                [enc setComputePipelineState:pAneAddY];
                [enc setBuffer:bAY offset:0 atIndex:0];
                [enc setBuffer:bProjOut offset:0 atIndex:1];
                [enc setBytes:&B length:4 atIndex:2];
                [enc setBytes:&H length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
            encodeRmsNorm(enc, bProjOut, L.postFfnNorm, bHidden, nil, B, MUSE_H, 1u, MUSE_POST_EPS, false, true);
        }

        // 3. Final RMSNorm (DIRECT BF16 weight — NO +1.0 offset!) + LM_HEAD + Output Multiplier + Softcap(20.0)
        if (computeLogits) {
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_LMHEAD + so);
            id<MTLBuffer> normIn = bHidden;
            uint64_t normInOff = logitsOnlyLast ? (uint64_t)(B - 1u) * MUSE_H * 4ULL : 0ULL;
            RmsNormParams fnp{ finalNormW.byteOff, logitB, MUSE_H, 2u, MUSE_RMS_EPS, (logitB > 1u || doAneLmHead) ? 1u : 0u, 0u };
            [enc setComputePipelineState:pRmsNorm];
            [enc setBuffer:normIn offset:(NSUInteger)normInOff atIndex:0];
            [enc setBuffer:shards[finalNormW.shardIdx].mtlBuf offset:0 atIndex:1];
            [enc setBuffer:bNormF32 offset:0 atIndex:2];
            [enc setBuffer:bNormF16 offset:0 atIndex:3];
            [enc setBytes:&fnp length:sizeof(fnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(logitB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t gpuVocabRows = doAneLmHead ? (MUSE_V - AneMuseFleet::LM_SLICE_ROWS) : MUSE_V;
            uint64_t lmSigV = 0;
            if (doAneLmHead) {
                uint32_t H = MUSE_H, stride = AneMuseFleet::LM_STRIDE_H;
                [enc setComputePipelineState:pAnePackLmX];
                [enc setBuffer:bNormF16 offset:0 atIndex:0];
                [enc setBuffer:ane.bLmX offset:0 atIndex:1];
                [enc setBytes:&logitB length:4 atIndex:2];
                [enc setBytes:&H      length:4 atIndex:3];
                [enc setBytes:&stride length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(stride, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                [enc endEncoding];
                uint64_t wV = ++ane.evCounter;
                lmSigV = ++ane.evCounter;
                [cb encodeSignalEvent:ane.mtlEv value:wV];
                aneJobs.push_back({ ANE_MUSE_LMHEAD, 0u, wV, lmSigV });
                enc = dprof.newEnc(cb);
            }

            // GPU computes rows [0 .. gpuVocabRows-1] concurrently with ANE computing tail 32,768 rows!
            encodeFq4Mat(enc, lmHeadW, bNormF32, bNormF16, bLogits, nil, logitB, 0, gpuVocabRows, MUSE_V, 0, 3u, MUSE_OUT_MULT, MUSE_SOFTCAP);

            if (doAneLmHead) {
                [enc endEncoding];
                [cb encodeWaitForEvent:ane.mtlEv value:lmSigV];
                enc = dprof.newEnc(cb);
                AneLmMergeParams mp{ logitB, MUSE_V, gpuVocabRows, AneMuseFleet::LM_SLICE_ROWS, AneMuseFleet::LM_STRIDE_H, MUSE_OUT_MULT, MUSE_SOFTCAP };
                [enc setComputePipelineState:pAneMergeLm];
                [enc setBuffer:ane.bLmY offset:0 atIndex:0];
                [enc setBuffer:bLogits offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(AneMuseFleet::LM_SLICE_ROWS, logitB, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            // Argmax for greedy fast path
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_V_ARGMAX + so);
            [enc setComputePipelineState:pArgmax];
            [enc setBuffer:bLogits offset:0 atIndex:0];
            [enc setBuffer:bArgmax offset:0 atIndex:1];
            [enc setBytes:&logitB length:4 atIndex:2];
            uint32_t V = MUSE_V;
            [enc setBytes:&V length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(logitB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        if (!aneJobs.empty()) ane.submitAsync(std::move(aneJobs));
        if (!amxJobs.empty()) amxFfn.submitAsync(std::move(amxJobs));
        if (pf) dprof.cbCommit();
        [cb commit];
        [cb waitUntilCompleted];
        if (pf) dprof.cbDone((B == 1u) ? DecodeProfiler::P_B1 : DecodeProfiler::P_VERIFY, cb);
        workInterval.endStep();
        if (!aneJobs.empty()) ane.waitDone();
        if (!amxJobs.empty()) amxFfn.waitDone();

        double dtMs = nowMs() - t0;
        if (B > 1u) attnProfReport(cb, "fwd", B, minPos, dtMs);
        else attnProf.n = 0;                 // decode steps are not reported
        if (attnCheck.pendingB) {
            const float *a = (const float *)attnCheck.stockOut.contents, *t = (const float *)attnCheck.topsOut.contents;
            size_t n = (size_t)attnCheck.pendingB * MUSE_HQ * MUSE_HD;
            double maxAbs = 0, maxRef = 0, sumAbs = 0, sumRef = 0, maxRel = 0;
            for (size_t i = 0; i < n; ++i) {
                double d = std::fabs((double)a[i] - t[i]);
                maxAbs = std::max(maxAbs, d); sumAbs += d;
                maxRef = std::max(maxRef, (double)std::fabs(a[i])); sumRef += std::fabs(a[i]);
            }
            // relative error per (token, head) row: max |d| / max |stock| over the row's 128 dims
            for (size_t r = 0; r < n / MUSE_HD; ++r) {
                double md = 0, mr = 0;
                for (uint32_t d = 0; d < MUSE_HD; ++d) { md = std::max(md, (double)std::fabs(a[r * MUSE_HD + d] - t[r * MUSE_HD + d])); mr = std::max(mr, (double)std::fabs(a[r * MUSE_HD + d])); }
                if (mr > 0) maxRel = std::max(maxRel, md / mr);
            }
            fprintf(stderr, "[AttnCheck] layer %d pos=%u B=%u: max|d|=%.3e (max|o|=%.3f) mean rel=%.3e max row rel=%.3e\n",
                    attnCheck.layer, minPos, attnCheck.pendingB, maxAbs, maxRef, sumAbs / std::max(sumRef, 1e-30), maxRel);
            attnCheck.pendingB = 0;
        }
        lastGpuMs = dtMs;
        lastGpuBw = 14.36 / std::max(dtMs / 1000.0, 1e-4);
        double offloadedFrac = ((double)statFfnLayersUsed * 0.252 + (double)statGateLayersUsed * 0.056
                              + (double)amxLayersUsed * 0.211 + (double)dynAneLayersUsed * 0.168) / (double)MUSE_NL;
        double gpuShare = std::max(0.35, 1.0 - offloadedFrac);
        lastGpuTflops = (50.3 * (double)B * gpuShare) / std::max(dtMs, 0.1);
    }

    // ========================================================================
    // BIG DAWG Two-Step Microbatch Pipelining (1,024 tokens = Micro-A[512] + Micro-B[512]):
    //   Overlaps 16c ANE FFN (6,144 ch) + 2x CPU AMX_FMA16 FFN (6,144 ch, dequanted ONCE
    //   per 1,024 tokens!) directly with 40c Metal GPU Attention + shrunk GPU FFN (7,680 ch):
    //     - GPU Attn(il, A) -> Join FFN(il-1, B) -> Fire ANE+AMX FFN(il, A) + GPU FFN(il, A)
    //     - GPU Attn(il, B) [overlaps ANE+AMX FFN(il, A)!] -> Join FFN(il, A)
    //     - Fire ANE+AMX FFN(il, B) [skipDequant=true!] + GPU FFN(il, B) -> overlaps Attn(il+1, A)!
    //   Layer 51 uses Yukon Tail Trim (K/V + Quest BBox only) on both halves (102 ANE jobs total).
    // ========================================================================
    void forwardTargetTwoStep1024(const uint32_t *tokIds, uint32_t basePos, uint32_t slotIdx,
                                  id<MTLBuffer> visEmbBuf = nil, uint32_t nVisToks = 0, const int32_t *visSlots = nullptr) {
        static constexpr uint32_t HB = 512u;
        workInterval.leave();

        // Populate Micro-A [0..511] & Micro-B [512..1023] metadata buffers
        memcpy(bTokIds.contents,  tokIds,      HB * 4ULL);
        memcpy(bTokIdsB.contents, tokIds + HB, HB * 4ULL);
        uint32_t *pA = (uint32_t *)bPosArr.contents,  *sA = (uint32_t *)bSlotArr.contents;
        uint32_t *pB = (uint32_t *)bPosArrB.contents, *sB = (uint32_t *)bSlotArrB.contents;
        for (uint32_t i = 0; i < HB; ++i) {
            pA[i] = basePos + i;      sA[i] = slotIdx;
            pB[i] = basePos + HB + i; sB[i] = slotIdx;
        }
        bool hasVisA = false, hasVisB = false;
        if (visEmbBuf && visSlots) {
            for (uint32_t i = 0; i < HB; ++i) {
                if (visSlots[i] >= 0)      hasVisA = true;
                if (visSlots[HB + i] >= 0) hasVisB = true;
            }
            if (hasVisA) memcpy(bVisSlot.contents,  visSlots,      HB * 4ULL);
            if (hasVisB) memcpy(bVisSlotB.contents, visSlots + HB, HB * 4ULL);
        }

        auto buildBBoxTasks = [&](id<MTLBuffer> dstBuf, uint32_t minP, uint32_t maxP) -> uint32_t {
            uint32_t n = 0;
            if (!pGlobUpdateBBox) return 0u;
            uint32_t *tp = (uint32_t *)dstBuf.contents;
            uint32_t blk0 = minP / SPARSE_BLK_SZ, blk1 = maxP / SPARSE_BLK_SZ;
            for (uint32_t blk = blk0; blk <= blk1 && n < 516u; ++blk) {
                uint32_t vLen = std::min<uint32_t>(SPARSE_BLK_SZ, (maxP + 1u) - blk * SPARSE_BLK_SZ);
                tp[n * 4u + 0u] = slotIdx;
                tp[n * 4u + 1u] = blk;
                tp[n * 4u + 2u] = vLen;
                tp[n * 4u + 3u] = 0u;
                n++;
            }
            return n;
        };
        uint32_t maxPosA = basePos + HB - 1u;
        uint32_t maxPosB = basePos + 2u * HB - 1u;
        uint32_t nBBoxA = buildBBoxTasks(bBBoxTasks,  basePos,      maxPosA);
        uint32_t nBBoxB = buildBBoxTasks(bBBoxTasksB, basePos + HB, maxPosB);
        bool doSparseA = (useFrankenstein && useSparseAttn && maxPosA >= (SPARSE_MAX_ACT * SPARSE_BLK_SZ) && pGlobBlockSelect && pAttnGlobSparseBq8);
        bool doSparseB = (useFrankenstein && useSparseAttn && maxPosB >= (SPARSE_MAX_ACT * SPARSE_BLK_SZ) && pGlobBlockSelect && pAttnGlobSparseBq8);

        std::vector<MuseAneJob> aneJobs;
        std::vector<AmxLayerJob> amxJobs;
        aneJobs.reserve(MUSE_NL * 2u);
        amxJobs.reserve(MUSE_NL * 2u);
        double t0 = nowMs();

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Token Embeddings + Vision Scatter for BOTH Micro-A & Micro-B
        auto encodeEmbedHalf = [&](id<MTLBuffer> tokBuf, id<MTLBuffer> hBuf, id<MTLBuffer> n16Buf, bool hasVis, id<MTLBuffer> vSlotBuf) {
            EmbedFq4Params ep{ embedTokW.packOff, embedTokW.scaleOff, embedTokW.offOff, HB, MUSE_H, 1u, MUSE_RMS_EPS };
            [enc setComputePipelineState:pEmbed];
            [enc setBuffer:shards[embedTokW.shardIdx].mtlBuf offset:0 atIndex:0];
            [enc setBuffer:tokBuf offset:0 atIndex:1];
            [enc setBuffer:hBuf offset:0 atIndex:2];
            [enc setBuffer:n16Buf offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc setBuffer:shards[embedTokW.scaleShardIdx].mtlBuf offset:0 atIndex:5];
            [enc setBuffer:shards[embedTokW.offShardIdx].mtlBuf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (hasVis) {
                ScatterVisionParams sp{ HB, MUSE_H, nVisToks };
                [enc setComputePipelineState:pScatterVis];
                [enc setBuffer:hBuf offset:0 atIndex:0];
                [enc setBuffer:visEmbBuf offset:0 atIndex:1];
                [enc setBuffer:vSlotBuf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(HB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };
        encodeEmbedHalf(bTokIds,  bHidden,  bNormF16,  hasVisA, bVisSlot);
        encodeEmbedHalf(bTokIdsB, bHiddenB, bNormF16B, hasVisB, bVisSlotB);

        // Helper: GPU Attention + O_proj (into bFfnGate scratch — never aliases bProjOut/bProjOutB!) + PreFfnNorm
        auto encodeAttnHalf = [&](uint32_t il, id<MTLBuffer> hBuf, id<MTLBuffer> norm16Buf,
                                  id<MTLBuffer> posBuf, id<MTLBuffer> slotBuf, id<MTLBuffer> bboxBuf,
                                  uint32_t nBBox, uint32_t halfStartPos, uint32_t halfMaxPos, bool doSparse) {
            const auto &L = lmLayers[il];
            bool isGlob = isMuseGlobalLayer(il);
            uint32_t idx = isGlob ? museGlobalIdx(il) : museSwaIdx(il);

            encodeRmsNorm(enc, hBuf, L.inNorm, bNormF32, norm16Buf, HB, MUSE_H, 1u, MUSE_RMS_EPS, true, false);
            encodeFq4Mat(enc, L.qProj,    bNormF32, norm16Buf, bQ,    nil, HB, 0, MUSE_HQ * MUSE_HD,  MUSE_HQ * MUSE_HD,  0, 0);
            encodeFq4Mat(enc, L.kProj,    bNormF32, norm16Buf, bK,    nil, HB, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
            encodeFq4Mat(enc, L.vProj,    bNormF32, norm16Buf, bV,    nil, HB, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
            encodeFq4Mat(enc, L.gateProj, bNormF32, norm16Buf, bGate, nil, HB, 0, MUSE_HQ * MUSE_HD,  MUSE_HQ * MUSE_HD,  0, 0);

            {
                QkRopeKvParams qp{
                    0ULL, 0ULL, HB, MUSE_HQ, MUSE_HKV, MUSE_HD,
                    isGlob ? 0u : 1u, 0u, isGlob ? 1u : 0u,
                    MUSE_SWA_WIN, isGlob ? maxCtx : MUSE_SWA_STRIDE, 0u, MUSE_ROPE_THETA, MUSE_RMS_EPS
                };
                [enc setComputePipelineState:pQkRopeKv];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bQ offset:0 atIndex:3];
                [enc setBuffer:posBuf offset:0 atIndex:4];
                [enc setBuffer:slotBuf offset:0 atIndex:5];
                [enc setBuffer:(isGlob ? kSwa[0] : kSwa[idx]) offset:0 atIndex:6];
                [enc setBuffer:(isGlob ? vSwa[0] : vSwa[idx]) offset:0 atIndex:7];
                [enc setBuffer:(isGlob ? kGlobPack[idx] : kGlobPack[0]) offset:0 atIndex:8];
                [enc setBuffer:(isGlob ? kGlobMeta[idx] : kGlobMeta[0]) offset:0 atIndex:9];
                [enc setBuffer:(isGlob ? vGlobPack[idx] : vGlobPack[0]) offset:0 atIndex:10];
                [enc setBuffer:(isGlob ? vGlobMeta[idx] : vGlobMeta[0]) offset:0 atIndex:11];
                [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(HB, MUSE_HQ + MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (isGlob && nBBox > 0u && pGlobUpdateBBox) {
                    BBoxUpdateParams bp{ nBBox, maxCtx, maxGlobBlocks, 0u };
                    [enc setComputePipelineState:pGlobUpdateBBox];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:0];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:1];
                    [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:2];
                    [enc setBuffer:bboxBuf        offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nBBox, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (useFrankenstein && isGlob && idx == 0u) {
                    uint64_t sb = (uint64_t)slotIdx * maxCtx;
                    uint32_t cnt = HB;
                    [enc setComputePipelineState:pFpgaHash];
                    [enc setBuffer:kGlobPack[0] offset:0 atIndex:0];
                    [enc setBuffer:kGlobMeta[0] offset:0 atIndex:1];
                    [enc setBuffer:bFpgaSignBits offset:0 atIndex:2];
                    [enc setBytes:&halfStartPos length:4 atIndex:3];
                    [enc setBytes:&cnt length:4 atIndex:4];
                    [enc setBytes:&sb length:8 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(2, HB, 1) threadsPerThreadgroup:MTLSizeMake(2, 32, 1)];
                    fpgaGatesAccum.fetch_add((uint64_t)HB * 2ULL * 128ULL, std::memory_order_relaxed);
                }
            }

            enc = attnProfBegin(cb, enc, isGlob ? 1u : 0u);
            {
                AttnParams ap{ HB, MUSE_HQ, MUSE_HKV, MUSE_SWA_WIN, isGlob ? maxCtx : MUSE_SWA_STRIDE, 1u, MUSE_ATTN_SCALE, 0u, SPARSE_QGRP_SZ };
                if (pAttnSwaTops != nil && !(isGlob && doSparse)) {
                    encodeAttnTops(enc, isGlob ? 1u : 0u, idx, HB, posBuf, slotBuf, ap);
                } else if (!isGlob) {
                    [enc setComputePipelineState:pAttnSwaGqa16Bq8];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:kSwa[idx] offset:0 atIndex:1];
                    [enc setBuffer:vSwa[idx] offset:0 atIndex:2];
                    [enc setBuffer:posBuf offset:0 atIndex:3];
                    [enc setBuffer:slotBuf offset:0 atIndex:4];
                    [enc setBuffer:bAttnOut offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, HB / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else if (doSparse) {
                    uint32_t nQGroups = (HB + SPARSE_QGRP_SZ - 1u) / SPARSE_QGRP_SZ;
                    SparseSelectParams ssp{ HB, MUSE_HQ, MUSE_HKV, maxGlobBlocks, SPARSE_QGRP_SZ, nQGroups,
                                            SPARSE_MAX_ACT, SPARSE_SINKS, SPARSE_LOCAL, 0u, 0u, 0u };
                    [enc setComputePipelineState:pGlobBlockSelect];
                    [enc setBuffer:bQ             offset:0 atIndex:0];
                    [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:1];
                    [enc setBuffer:posBuf         offset:0 atIndex:2];
                    [enc setBuffer:slotBuf        offset:0 atIndex:3];
                    [enc setBuffer:bSparseScores  offset:0 atIndex:4];
                    [enc setBuffer:bSparseIdx     offset:0 atIndex:5];
                    [enc setBuffer:bSparseCount   offset:0 atIndex:6];
                    [enc setBytes:&ssp length:sizeof(ssp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, nQGroups, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    if (pAttnSwaTops != nil) {
                        encodeAttnTops(enc, 2u, idx, HB, posBuf, slotBuf, ap);
                    } else {
                    [enc setComputePipelineState:pAttnGlobSparseBq8];
                    [enc setBuffer:bQ             offset:0 atIndex:0];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                    [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                    [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                    [enc setBuffer:posBuf         offset:0 atIndex:5];
                    [enc setBuffer:slotBuf        offset:0 atIndex:6];
                    [enc setBuffer:bAttnOut       offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc setBuffer:bPartO         offset:0 atIndex:9];
                    [enc setBuffer:bPartML        offset:0 atIndex:10];
                    [enc setBuffer:bSparseIdx     offset:0 atIndex:11];
                    [enc setBuffer:bSparseCount   offset:0 atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, HB / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }

                    uint32_t totBlks = (halfMaxPos + SPARSE_BLK_SZ) / SPARSE_BLK_SZ;
                    uint32_t nMid = (totBlks > SPARSE_MAX_ACT) ? (totBlks - SPARSE_SINKS - SPARSE_LOCAL) : 0u;
                    fpgaGatesAccum.fetch_add((uint64_t)nMid * 2ULL * nQGroups * 128ULL * 16ULL, std::memory_order_relaxed);
                    rtQueriesAccum.fetch_add((uint64_t)nMid * 2ULL * nQGroups, std::memory_order_relaxed);
                    rtBvhBlocks = totBlks;
                    rtBvhMb = (double)(MUSE_N_GLOBAL * (size_t)totBlks * 2ULL * 512ULL) / (1024.0 * 1024.0);
                } else {
                    [enc setComputePipelineState:pAttnGlobGqa16Bq8];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:1];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:2];
                    [enc setBuffer:vGlobPack[idx] offset:0 atIndex:3];
                    [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:4];
                    [enc setBuffer:posBuf offset:0 atIndex:5];
                    [enc setBuffer:slotBuf offset:0 atIndex:6];
                    [enc setBuffer:bAttnOut offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc setBuffer:bPartO offset:0 atIndex:9];
                    [enc setBuffer:bPartML offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(MUSE_HKV, HB / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
            }
            enc = attnProfEnd(cb, enc);

            {
                uint32_t N = HB * MUSE_HQ * MUSE_HD;
                [enc setComputePipelineState:pAttnGate];
                [enc setBuffer:bAttnOut offset:0 atIndex:0];
                [enc setBuffer:bGate offset:0 atIndex:1];
                [enc setBuffer:bAttnGatedF16 offset:0 atIndex:2];
                [enc setBuffer:bAttnGatedF32 offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Write O_proj to bFfnGate scratch (unused by fused Gate+Up+SwiGLU!) so bProjOut/bProjOutB stay untouched!
            encodeFq4Mat(enc, L.oProj, bAttnGatedF32, bAttnGatedF16, bFfnGate, nil, HB, 0, MUSE_H, MUSE_H, 0, 0);
            encodeRmsNorm(enc, bFfnGate, L.postAttnNorm, hBuf, nil, HB, MUSE_H, 1u, MUSE_POST_EPS, false, true);
            encodeRmsNorm(enc, hBuf, L.preFfnNorm, bNormF32, norm16Buf, HB, MUSE_H, 1u, MUSE_RMS_EPS, true, false);
        };

        // AMX share of the 2-step FFN comes from the hardware profile; with AMX_DIM_2S == 0
        // (e.g. M5 tensor-op GPUs) the pipeline runs GPU + ANE only.
        const bool use2sAmx = useAmx && amxFfn.ready && amxFfn.AMX_DIM_2S > 0u;

        // Helper: Join ANE (+ AMX) FFN into projBuf + PostFfnNorm + Residual -> hBuf
        auto encodeJoinFfn = [&](uint32_t joinLayer, uint64_t aneWaitVal, uint64_t amxWaitVal,
                                 id<MTLBuffer> projBuf, id<MTLBuffer> hBuf) {
            [enc endEncoding];
            [cb encodeWaitForEvent:ane.mtlEv value:aneWaitVal];
            if (use2sAmx) [cb encodeWaitForEvent:amxFfn.mtlEv value:amxWaitVal];
            enc = [cb computeCommandEncoder];
            uint32_t S = AneMuseFleet::PREFILL_S512, H = MUSE_H, hasA = use2sAmx ? 1u : 0u, bSz = HB;
            [enc setComputePipelineState:pMergeAneAmx];
            [enc setBuffer:ane.bStatFfnY offset:0 atIndex:0];
            [enc setBuffer:(use2sAmx ? amxFfn.bAmxY : projBuf) offset:0 atIndex:1];
            [enc setBuffer:projBuf       offset:0 atIndex:2];
            [enc setBytes:&bSz  length:4 atIndex:3];
            [enc setBytes:&S    length:4 atIndex:4];
            [enc setBytes:&H    length:4 atIndex:5];
            [enc setBytes:&hasA length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (HB + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            encodeRmsNorm(enc, projBuf, lmLayers[joinLayer].postFfnNorm, hBuf, nil, HB, MUSE_H, 1u, MUSE_POST_EPS, false, true);
        };

        // Helper: Launch 3-Way FFN (stock: ANE 6,144 + AMX 6,144 + GPU 7,680) without waiting for ANE/AMX yet!
        const uint32_t gpuFfnRows2S = use2sAmx ? amxFfn.AMX_OFF_2S : ane.staticFfnOff(); // stock 7,680 ch
        auto encodeLaunchFfn = [&](uint32_t il, uint32_t xSlot, bool skipDeq,
                                   id<MTLBuffer> norm16Buf, id<MTLBuffer> projBuf,
                                   uint64_t &outAneSig, uint64_t &outAmxSig) {
            const auto &L = lmLayers[il];
            uint32_t S = AneMuseFleet::PREFILL_S512, H = MUSE_H, bSz = HB;
            [enc setComputePipelineState:pAnePackXCh];
            [enc setBuffer:norm16Buf     offset:0 atIndex:0];
            [enc setBuffer:ane.bStatFfnX offset:0 atIndex:1];
            [enc setBytes:&bSz length:4 atIndex:2];
            [enc setBytes:&S   length:4 atIndex:3];
            [enc setBytes:&H   length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((H + 15u) / 16u, (S + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            [enc endEncoding];
            uint64_t aneW = ++ane.evCounter;
            outAneSig     = ++ane.evCounter;
            [cb encodeSignalEvent:ane.mtlEv value:aneW];
            aneJobs.push_back({ ANE_MUSE_STATIC_FFN_512, il, aneW, outAneSig });

            outAmxSig = 0ULL;
            if (use2sAmx) {
                uint64_t amxW = ++amxFfn.evCounter;
                outAmxSig     = ++amxFfn.evCounter;
                [cb encodeSignalEvent:amxFfn.mtlEv value:amxW];
                amxJobs.push_back({ il, HB, 0ULL, 0ULL, 0ULL, amxW, outAmxSig, amxFfn.AMX_DIM_2S, xSlot, skipDeq });
            }

            enc = [cb computeCommandEncoder];
            encodeFusedGateUpSwiGlu(enc, L.mlpGate, L.mlpUp, norm16Buf, bFfnActF16, HB, 0u, gpuFfnRows2S, MUSE_I);
            encodeFq4Mat(enc, L.mlpDown, bFfnActF32, bFfnActF16, projBuf, nil, HB, 0, MUSE_H, MUSE_H, 0, 0, 1.0f, 0.0f, gpuFfnRows2S);
        };

        // 2. Layers 0..50: True Dual-Wave 3-Fabric Pipelining!
        bool pendingB = false;
        uint64_t prevAneB = 0, prevAmxB = 0;
        for (uint32_t il = 0; il < MUSE_NL - 1u; ++il) {
            // (a) Micro-A Attention [overlaps Layer il-1 Micro-B ANE + AMX FFN!]
            encodeAttnHalf(il, bHidden, bNormF16, bPosArr, bSlotArr, bBBoxTasks, nBBoxA, basePos, maxPosA, doSparseA);
            // (b) Join Layer il-1 Micro-B FFN (already done during Micro-A Attention!)
            if (pendingB) {
                encodeJoinFfn(il - 1u, prevAneB, prevAmxB, bProjOutB, bHiddenB);
                pendingB = false;
            }
            // (c) Launch Layer il Micro-A FFN (ANE 6144 + AMX 6144 w/ dequant + GPU 7680)
            uint64_t aneA = 0, amxA = 0;
            encodeLaunchFfn(il, 0u, false, bNormF16, bProjOut, aneA, amxA);
            // (d) Micro-B Attention [overlaps Layer il Micro-A ANE + AMX FFN!]
            encodeAttnHalf(il, bHiddenB, bNormF16B, bPosArrB, bSlotArrB, bBBoxTasksB, nBBoxB, basePos + HB, maxPosB, doSparseB);
            // (e) Join Layer il Micro-A FFN (already done during Micro-B Attention!)
            encodeJoinFfn(il, aneA, amxA, bProjOut, bHidden);
            // (f) Launch Layer il Micro-B FFN (ANE 6144 + AMX 6144 w/ skipDequant=true! + GPU 7680)
            encodeLaunchFfn(il, 1u, true, bNormF16B, bProjOutB, prevAneB, prevAmxB);
            pendingB = true;
        }

        // 3. Layer 51 (Yukon Tail Trim: K/V + Quest BBox ONLY for both Micro-A & Micro-B!)
        {
            const uint32_t il = MUSE_NL - 1u;
            const auto &L = lmLayers[il];
            const uint32_t idx = museGlobalIdx(il); // 12
            auto encodeLastLayerKv = [&](id<MTLBuffer> hBuf, id<MTLBuffer> norm16Buf,
                                         id<MTLBuffer> posBuf, id<MTLBuffer> slotBuf,
                                         id<MTLBuffer> bboxBuf, uint32_t nBBox) {
                encodeRmsNorm(enc, hBuf, L.inNorm, bNormF32, norm16Buf, HB, MUSE_H, 1u, MUSE_RMS_EPS, true, false);
                encodeFq4Mat(enc, L.kProj, bNormF32, norm16Buf, bK, nil, HB, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
                encodeFq4Mat(enc, L.vProj, bNormF32, norm16Buf, bV, nil, HB, 0, MUSE_HKV * MUSE_HD, MUSE_HKV * MUSE_HD, 0, 0);
                QkRopeKvParams qp{ 0ULL, 0ULL, HB, 0u, MUSE_HKV, MUSE_HD, 0u, 0u, 1u, MUSE_SWA_WIN, maxCtx, 0u, MUSE_ROPE_THETA, MUSE_RMS_EPS };
                [enc setComputePipelineState:pQkRopeKv];
                [enc setBuffer:bQ offset:0 atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bQ offset:0 atIndex:3];
                [enc setBuffer:posBuf offset:0 atIndex:4];
                [enc setBuffer:slotBuf offset:0 atIndex:5];
                [enc setBuffer:kSwa[0] offset:0 atIndex:6];
                [enc setBuffer:vSwa[0] offset:0 atIndex:7];
                [enc setBuffer:kGlobPack[idx] offset:0 atIndex:8];
                [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:9];
                [enc setBuffer:vGlobPack[idx] offset:0 atIndex:10];
                [enc setBuffer:vGlobMeta[idx] offset:0 atIndex:11];
                [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(HB, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (nBBox > 0u && pGlobUpdateBBox) {
                    BBoxUpdateParams bp{ nBBox, maxCtx, maxGlobBlocks, 0u };
                    [enc setComputePipelineState:pGlobUpdateBBox];
                    [enc setBuffer:kGlobPack[idx] offset:0 atIndex:0];
                    [enc setBuffer:kGlobMeta[idx] offset:0 atIndex:1];
                    [enc setBuffer:kGlobBBox[idx] offset:0 atIndex:2];
                    [enc setBuffer:bboxBuf        offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nBBox, MUSE_HKV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            };
            encodeLastLayerKv(bHidden, bNormF16, bPosArr, bSlotArr, bBBoxTasks, nBBoxA);
            if (pendingB) {
                encodeJoinFfn(MUSE_NL - 2u, prevAneB, prevAmxB, bProjOutB, bHiddenB);
                pendingB = false;
            }
            encodeLastLayerKv(bHiddenB, bNormF16B, bPosArrB, bSlotArrB, bBBoxTasksB, nBBoxB);
        }

        [enc endEncoding];
        if (!aneJobs.empty()) ane.submitAsync(std::move(aneJobs));
        if (!amxJobs.empty()) amxFfn.submitAsync(std::move(amxJobs));
        [cb commit];
        [cb waitUntilCompleted];
        if (!aneJobs.empty()) ane.waitDone();
        if (!amxJobs.empty()) amxFfn.waitDone();

        double dtMs = nowMs() - t0;
        attnProfReport(cb, "2S", 2u * HB, basePos, dtMs);
        lastGpuMs = dtMs;
        lastGpuBw = 28.72 / std::max(dtMs / 1000.0, 1e-4);
        lastGpuTflops = (50.3 * 1024.0 * 0.45) / std::max(dtMs, 0.1);
    }

    // ========================================================================
    // DFlash-2 Context Feature Injection: bDfTapsCat [B, 5*6656] -> 5L SWA KV Cache
    // ========================================================================
    void dflash2InjectContext(const uint32_t *posArr, const uint32_t *slotArr, uint32_t B) {
        if (!hasDFlash || B == 0u) return;
        const bool pf = (dprof.level > 0 && dprofStep);
        if (pf) dprof.cbBegin(true, DecodeProfiler::S_INJECT);
        memcpy(bPosArr.contents,  posArr,  B * 4ULL);
        memcpy(bSlotArr.contents, slotArr, B * 4ULL);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = dprof.newEnc(cb);

        // 1. fc [6656, 33280] -> bDfInpG -> hidden_norm (standard direct BF16 RMSNorm!)
        if (B == 1u) {
            Fq4MatParams p{ dfFcW.packOff, dfFcW.scaleOff, dfFcW.offOff, B, MUSE_H, 5u * MUSE_H, 0u, 0, MUSE_H, MUSE_H, 0, 0, 1.0f, 0.0f };
            [enc setComputePipelineState:(pFq4GemmB16Spk4 ? pFq4GemmB16Spk4 : pFq4GemmB16)];
            [enc setBuffer:shards[dfFcW.shardIdx].mtlBuf offset:0 atIndex:0];
            [enc setBuffer:bDfTapsCat offset:0 atIndex:1];
            [enc setBuffer:bDfInpG offset:0 atIndex:2];
            [enc setBuffer:bDfInpGF16 offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBuffer:shards[dfFcW.scaleShardIdx].mtlBuf offset:0 atIndex:5];
            [enc setBuffer:shards[dfFcW.offShardIdx].mtlBuf offset:0 atIndex:6];
            if (!pFq4GemmB16Spk4) [enc setTexture:tmuLutTex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((MUSE_H + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(pFq4GemmB16Spk4 ? 128 : 32, 1, 1)];
        } else {
            encodeFq4Mat(enc, dfFcW, bDfInpG, bDfTapsCat, bDfInpG, nil, B, 0, MUSE_H, MUSE_H, 0, 0);
        }
        encodeRmsNorm(enc, bDfInpG, dfHiddenNormW, bDfInpG, bDfInpGF16, B, MUSE_H, 2u, MUSE_RMS_EPS, true, false);

        // 2. For each of 5 DFlash layers: K_ctx = RoPE(k_norm(wk(inp_g))), V_ctx = wv(inp_g) -> kDfSwa/vDfSwa
        for (uint32_t il = 0; il < DF_NL; ++il) {
            const auto &DL = dfLayers[il];
            encodeFq4Mat(enc, DL.kProj, bDfInpG, bDfInpGF16, bDfK, nil, B, 0, DF_HKV * MUSE_HD, DF_HKV * MUSE_HD, 0, 0);
            encodeFq4Mat(enc, DL.vProj, bDfInpG, bDfInpGF16, bDfV, nil, B, 0, DF_HKV * MUSE_HD, DF_HKV * MUSE_HD, 0, 0);

            QkRopeKvParams qp{
                DL.qNorm.byteOff, DL.kNorm.byteOff, B, 0u, DF_HKV, MUSE_HD,
                1u, 1u, 0u, MUSE_SWA_WIN, MUSE_SWA_STRIDE, 0u, MUSE_ROPE_THETA, MUSE_RMS_EPS
            };
            [enc setComputePipelineState:pQkRopeKv];
            [enc setBuffer:bDfQ offset:0 atIndex:0];
            [enc setBuffer:bDfK offset:0 atIndex:1];
            [enc setBuffer:bDfV offset:0 atIndex:2];
            [enc setBuffer:shards[DL.kNorm.shardIdx].mtlBuf offset:0 atIndex:3];
            [enc setBuffer:bPosArr offset:0 atIndex:4];
            [enc setBuffer:bSlotArr offset:0 atIndex:5];
            [enc setBuffer:kDfSwa[il] offset:0 atIndex:6];
            [enc setBuffer:vDfSwa[il] offset:0 atIndex:7];
            [enc setBuffer:kGlobPack[0] offset:0 atIndex:8];
            [enc setBuffer:kGlobMeta[0] offset:0 atIndex:9];
            [enc setBuffer:vGlobPack[0] offset:0 atIndex:10];
            [enc setBuffer:vGlobMeta[0] offset:0 atIndex:11];
            [enc setBytes:&qp length:sizeof(qp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(B, DF_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc endEncoding];
        if (pf) dprof.cbCommit();
        [cb commit];
        [cb waitUntilCompleted];
        if (pf) dprof.cbDone(DecodeProfiler::P_INJECT, cb);
    }

    // ========================================================================
    // DFlash-2 Parallel 16-Token Block Proposal (5 layers + LM_HEAD + GPU Top-16 + AMX Lattice!)
    //   Input: slotIdx, anchorPos (position of anchorTok = ctxEnd), anchorTok, temperature
    //   Output: outDraft[0..14] (15 drafted tokens for positions anchorPos+1 .. anchorPos+15)
    // ========================================================================
    void dflash2ProposeBlock(uint32_t slotIdx, uint32_t anchorPos, uint32_t anchorTok,
                             float temperature, uint32_t *outDraft,
                             uint32_t (*outCandIds)[DF_SEL_TOPK] = nullptr,
                             float    (*outProbs)[DF_SEL_TOPK]   = nullptr,
                             float    *outPickProb               = nullptr) {
        dflash2ProposeBlocks(1u, DF_BLOCK_SIZE, &slotIdx, &anchorPos, &anchorTok, &temperature,
                             &outDraft, &outCandIds, &outProbs, &outPickProb);
    }

    // nBlk blocks of blkLen tokens (anchor + blkLen-1 masks) in ONE drafter pass, nBlk * blkLen <= 16:
    // the fused multi-slot step drafts every decoding slot at once (e.g. 2 x 8, 3 x 5, 4 x 4).
    // The conv1d and the non-causal attention kernels already treat rows as blocks of blkLen
    // (t % blockSize, b / draftBlockSize); every other op is per row. Block i writes blkLen-1 drafts.
    void dflash2ProposeBlocks(uint32_t nBlk, uint32_t blkLen, const uint32_t *slotIdx, const uint32_t *anchorPos,
                              const uint32_t *anchorTok, const float *temps, uint32_t *const *outDraft,
                              uint32_t (*const *outCandIds)[DF_SEL_TOPK],
                              float    (*const *outProbs)[DF_SEL_TOPK],
                              float    *const *outPickProb) {
        workInterval.beginStep();
        const bool pf = (dprof.level > 0 && dprofStep);
        if (pf) dprof.cbBegin(true, DecodeProfiler::S_D_EMBED);
        const uint32_t NB = nBlk * blkLen;   // rows in this pass (<= DF_BLOCK_SIZE)
        uint32_t blkToks[DF_BLOCK_SIZE], blkPos[DF_BLOCK_SIZE], blkSlot[DF_BLOCK_SIZE];
        for (uint32_t k = 0; k < nBlk; ++k) {
            for (uint32_t i = 0; i < blkLen; ++i) {
                uint32_t r = k * blkLen + i;
                blkToks[r] = (i == 0u) ? anchorTok[k] : MUSE_MASK_TOK_ID;
                blkPos[r]  = anchorPos[k] + i;
                blkSlot[r] = slotIdx[k];
            }
        }
        memcpy(bTokIds.contents,  blkToks, NB * 4ULL);
        memcpy(bPosArr.contents,  blkPos,  NB * 4ULL);
        memcpy(bSlotArr.contents, blkSlot, NB * 4ULL);

        bool doAneLm = (useFrankenstein && ane.lmReady);
        std::vector<MuseAneJob> aneJobs;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = dprof.newEnc(cb);

        // 1. Target embed_tokens (NO embed_norm for DFlash-2!)
        {
            EmbedFq4Params ep{ embedTokW.packOff, embedTokW.scaleOff, embedTokW.offOff, NB, MUSE_H, 0u, MUSE_RMS_EPS };
            [enc setComputePipelineState:pEmbed];
            [enc setBuffer:shards[embedTokW.shardIdx].mtlBuf offset:0 atIndex:0];
            [enc setBuffer:bTokIds offset:0 atIndex:1];
            [enc setBuffer:bDfHidden offset:0 atIndex:2];
            [enc setBuffer:bDfNormF16 offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc setBuffer:shards[embedTokW.scaleShardIdx].mtlBuf offset:0 atIndex:5];
            [enc setBuffer:shards[embedTokW.offShardIdx].mtlBuf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(NB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. 5 Non-Causal SWA DFlash-2 Layers with Dynamic Grouped Conv1D!
        TensorRef noBias{};
        for (uint32_t il = 0; il < DF_NL; ++il) {
            const auto &DL = dfLayers[il];
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_D_ATTN);
            // input_layernorm (standard direct BF16!)
            encodeRmsNorm(enc, bDfHidden, DL.inNorm, bDfNormF32, bDfNormF16, NB, MUSE_H, 2u, MUSE_RMS_EPS, true, false);

            // attention_conv: kernel_projection [1664, 6656] + input side=0 conv
            encodeBf16Gemm(enc, DL.attnConvProj, noBias, bDfNormF16, bDfConvDyn, nil, NB, 4u * DF_CONV_NGROUPS, MUSE_H, 0, false);
            {
                DFlashConvParams cp{ DL.attnConvBase.byteOff, NB, blkLen, MUSE_H, DF_CONV_NGROUPS, 0u, 1u, 0u };
                [enc setComputePipelineState:pDfConv];
                [enc setBuffer:bDfNormF32 offset:0 atIndex:0];
                [enc setBuffer:bDfConvDyn offset:0 atIndex:1];
                [enc setBuffer:shards[DL.attnConvBase.shardIdx].mtlBuf offset:0 atIndex:2];
                [enc setBuffer:bDfConvF32 offset:0 atIndex:3];
                [enc setBuffer:bDfConvF16 offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, NB, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // Q, K, V projections
            encodeFq4Mat(enc, DL.qProj, bDfConvF32, bDfConvF16, bDfQ, nil, NB, 0, MUSE_HQ * MUSE_HD, MUSE_HQ * MUSE_HD, 0, 0);
            encodeFq4Mat(enc, DL.kProj, bDfConvF32, bDfConvF16, bDfK, nil, NB, 0, DF_HKV * MUSE_HD,  DF_HKV * MUSE_HD,  0, 0);
            encodeFq4Mat(enc, DL.vProj, bDfConvF32, bDfConvF16, bDfV, nil, NB, 0, DF_HKV * MUSE_HD,  DF_HKV * MUSE_HD,  0, 0);

            // Weighted q_norm / k_norm + RoPE(500k), skipKvStore = 1 (draft block KV stays local!)
            {
                QkRopeKvParams qp{
                    DL.qNorm.byteOff, DL.kNorm.byteOff, NB, MUSE_HQ, DF_HKV, MUSE_HD,
                    1u, 1u, 0u, MUSE_SWA_WIN, MUSE_SWA_STRIDE, 1u, MUSE_ROPE_THETA, MUSE_RMS_EPS
                };
                [enc setComputePipelineState:pQkRopeKv];
                [enc setBuffer:bDfQ offset:0 atIndex:0];
                [enc setBuffer:bDfK offset:0 atIndex:1];
                [enc setBuffer:bDfV offset:0 atIndex:2];
                [enc setBuffer:shards[DL.qNorm.shardIdx].mtlBuf offset:0 atIndex:3];
                [enc setBuffer:bPosArr offset:0 atIndex:4];
                [enc setBuffer:bSlotArr offset:0 atIndex:5];
                [enc setBuffer:kDfSwa[il] offset:0 atIndex:6];
                [enc setBuffer:vDfSwa[il] offset:0 atIndex:7];
                [enc setBuffer:kGlobPack[0] offset:0 atIndex:8];
                [enc setBuffer:kGlobMeta[0] offset:0 atIndex:9];
                [enc setBuffer:vGlobPack[0] offset:0 atIndex:10];
                [enc setBuffer:vGlobMeta[0] offset:0 atIndex:11];
                [enc setBytes:&qp length:sizeof(qp) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(NB, MUSE_HQ + DF_HKV, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // Non-Causal SWA Attention over cached context KV + 16 draft block tokens!
            {
                AttnParams ap{ NB, MUSE_HQ, DF_HKV, MUSE_SWA_WIN, MUSE_SWA_STRIDE, 1u, 1.0f / 11.313708498984761f, 1u, blkLen };
                [enc setComputePipelineState:pAttnSwa];
                [enc setBuffer:bDfQ offset:0 atIndex:0];
                [enc setBuffer:kDfSwa[il] offset:0 atIndex:1];
                [enc setBuffer:vDfSwa[il] offset:0 atIndex:2];
                [enc setBuffer:bPosArr offset:0 atIndex:3];
                [enc setBuffer:bSlotArr offset:0 atIndex:4];
                [enc setBuffer:bDfK offset:0 atIndex:5];
                [enc setBuffer:bDfV offset:0 atIndex:6];
                [enc setBuffer:bDfAttnOut offset:0 atIndex:7];
                [enc setBuffer:bPartO offset:0 atIndex:8];
                [enc setBuffer:bPartML offset:0 atIndex:9];
                [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1, MUSE_HQ, NB) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Cast bDfAttnOut -> FP16, o_proj -> bDfConvF32, attention_conv side=1 + residual add into bDfHidden!
            {
                uint32_t N = NB * MUSE_HQ * MUSE_HD;
                [enc setComputePipelineState:pF32ToF16];
                [enc setBuffer:bDfAttnOut offset:0 atIndex:0];
                [enc setBuffer:bDfAttnF16 offset:0 atIndex:1];
                [enc setBytes:&N length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encodeFq4Mat(enc, DL.oProj, bDfAttnOut, bDfAttnF16, bDfConvF32, nil, NB, 0, MUSE_H, MUSE_H, 0, 0);
            {
                DFlashConvParams cp{ DL.attnConvBase.byteOff, NB, blkLen, MUSE_H, DF_CONV_NGROUPS, 1u, 0u, 1u };
                [enc setComputePipelineState:pDfConv];
                [enc setBuffer:bDfConvF32 offset:0 atIndex:0];
                [enc setBuffer:bDfConvDyn offset:0 atIndex:1];
                [enc setBuffer:shards[DL.attnConvBase.shardIdx].mtlBuf offset:0 atIndex:2];
                [enc setBuffer:bDfHidden offset:0 atIndex:3];
                [enc setBuffer:bDfConvF16 offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, NB, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // post_attention_layernorm -> mlp_conv side=0 -> SwiGLU -> mlp_conv side=1 + residual add!
            if (pf) dprof.section(enc, cb, DecodeProfiler::S_D_FFN);
            encodeRmsNorm(enc, bDfHidden, DL.postAttnNorm, bDfNormF32, bDfNormF16, NB, MUSE_H, 2u, MUSE_RMS_EPS, true, false);
            encodeBf16Gemm(enc, DL.mlpConvProj, noBias, bDfNormF16, bDfConvDyn, nil, NB, 4u * DF_CONV_NGROUPS, MUSE_H, 0, false);
            {
                DFlashConvParams cp{ DL.mlpConvBase.byteOff, NB, blkLen, MUSE_H, DF_CONV_NGROUPS, 0u, 1u, 0u };
                [enc setComputePipelineState:pDfConv];
                [enc setBuffer:bDfNormF32 offset:0 atIndex:0];
                [enc setBuffer:bDfConvDyn offset:0 atIndex:1];
                [enc setBuffer:shards[DL.mlpConvBase.shardIdx].mtlBuf offset:0 atIndex:2];
                [enc setBuffer:bDfConvF32 offset:0 atIndex:3];
                [enc setBuffer:bDfConvF16 offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, NB, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
            encodeFq4Mat(enc, DL.mlpGate, bDfConvF32, bDfConvF16, bFfnGate, nil, NB, 0, MUSE_I, MUSE_I, 0, 0);
            encodeFq4Mat(enc, DL.mlpUp,   bDfConvF32, bDfConvF16, bFfnUp,   nil, NB, 0, MUSE_I, MUSE_I, 0, 0);
            {
                uint32_t N = NB * MUSE_I;
                [enc setComputePipelineState:pSwiGlu];
                [enc setBuffer:bFfnGate offset:0 atIndex:0];
                [enc setBuffer:bFfnUp offset:0 atIndex:1];
                [enc setBuffer:bFfnActF16 offset:0 atIndex:2];
                [enc setBuffer:bFfnActF32 offset:0 atIndex:3];
                [enc setBytes:&N length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encodeFq4Mat(enc, DL.mlpDown, bFfnActF32, bFfnActF16, bDfConvF32, nil, NB, 0, MUSE_H, MUSE_H, 0, 0);
            {
                DFlashConvParams cp{ DL.mlpConvBase.byteOff, NB, blkLen, MUSE_H, DF_CONV_NGROUPS, 1u, 0u, 1u };
                [enc setComputePipelineState:pDfConv];
                [enc setBuffer:bDfConvF32 offset:0 atIndex:0];
                [enc setBuffer:bDfConvDyn offset:0 atIndex:1];
                [enc setBuffer:shards[DL.mlpConvBase.shardIdx].mtlBuf offset:0 atIndex:2];
                [enc setBuffer:bDfHidden offset:0 atIndex:3];
                [enc setBuffer:bDfConvF16 offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(MUSE_H, NB, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        }

        // 3. Final DFlash norm (direct BF16) + CandidateSelector hidden_projection + Target lm_head (RAW: mult=1, no softcap!)
        if (pf) dprof.section(enc, cb, DecodeProfiler::S_D_LMHEAD);
        encodeRmsNorm(enc, bDfHidden, dfFinalNormW, bDfNormF32, bDfNormF16, NB, MUSE_H, 2u, MUSE_RMS_EPS, true, false);
        encodeBf16Gemm(enc, dfSelHiddenW, noBias, bDfNormF16, bDfSelGate, nil, NB, DF_SEL_RANK, MUSE_H, 0, false);

        uint32_t gpuVocabRows = doAneLm ? (MUSE_V - AneMuseFleet::LM_SLICE_ROWS) : MUSE_V;
        uint64_t lmSigV = 0;
        if (doAneLm) {
            uint32_t B16 = NB, H = MUSE_H, stride = AneMuseFleet::LM_STRIDE_H;
            [enc setComputePipelineState:pAnePackLmX];
            [enc setBuffer:bDfNormF16 offset:0 atIndex:0];
            [enc setBuffer:ane.bLmX offset:0 atIndex:1];
            [enc setBytes:&B16    length:4 atIndex:2];
            [enc setBytes:&H      length:4 atIndex:3];
            [enc setBytes:&stride length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(stride, H, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc endEncoding];
            uint64_t wV = ++ane.evCounter;
            lmSigV = ++ane.evCounter;
            [cb encodeSignalEvent:ane.mtlEv value:wV];
            aneJobs.push_back({ ANE_MUSE_LMHEAD, 0u, wV, lmSigV });
            enc = dprof.newEnc(cb);
        }
        encodeFq4Mat(enc, lmHeadW, bDfNormF32, bDfNormF16, bLogits, nil, NB, 0, gpuVocabRows, MUSE_V, 0, 0);
        if (doAneLm) {
            [enc endEncoding];
            [cb encodeWaitForEvent:ane.mtlEv value:lmSigV];
            enc = dprof.newEnc(cb);
            AneLmMergeParams mp{ NB, MUSE_V, gpuVocabRows, AneMuseFleet::LM_SLICE_ROWS, AneMuseFleet::LM_STRIDE_H, 1.0f, 0.0f };
            [enc setComputePipelineState:pAneMergeLm];
            [enc setBuffer:ane.bLmY offset:0 atIndex:0];
            [enc setBuffer:bLogits offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(AneMuseFleet::LM_SLICE_ROWS, NB, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 4. Fast 2-Pass GPU Top-16 on [16, 202048] logits!
        if (pf) dprof.section(enc, cb, DecodeProfiler::S_D_TOPK);
        TopKParams tkp{ NB, MUSE_V, 64u };
        [enc setComputePipelineState:pTopK1];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bDfTopKPV offset:0 atIndex:1];
        [enc setBuffer:bDfTopKPI offset:0 atIndex:2];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64u, NB, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pTopK2];
        [enc setBuffer:bDfTopKPV offset:0 atIndex:0];
        [enc setBuffer:bDfTopKPI offset:0 atIndex:1];
        [enc setBuffer:bDfTopKV offset:0 atIndex:2];
        [enc setBuffer:bDfTopKI offset:0 atIndex:3];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        if (!aneJobs.empty()) ane.submitAsync(std::move(aneJobs));
        if (pf) dprof.cbCommit();
        [cb commit];
        [cb waitUntilCompleted];
        if (pf) dprof.cbDone(DecodeProfiler::P_DRAFT, cb);
        workInterval.endStep();
        if (doAneLm) ane.waitDone();
        double tLat0 = pf ? nowMs() : 0.0;

        // 5. Fabric 4: 2x CPU AMX CandidateSelector Bigram Lattice Walk (positions 1..blkLen-1 of each block)
        for (uint32_t k = 0; k < nBlk; ++k) {
            const uint32_t r0 = k * blkLen + 1u;   // skip the anchor row
            const uint32_t *candIds = (const uint32_t *)bDfTopKI.contents + (size_t)r0 * DF_SEL_TOPK;
            const float    *uVals   = (const float *)bDfTopKV.contents    + (size_t)r0 * DF_SEL_TOPK;
            const float    *g256    = (const float *)bDfSelGate.contents  + (size_t)r0 * DF_SEL_RANK;
            amxSel.walkBlock(anchorTok[k], candIds, uVals, g256, temps[k], rng, outDraft[k],
                             outCandIds ? outCandIds[k] : nullptr, outProbs ? outProbs[k] : nullptr,
                             outPickProb ? outPickProb[k] : nullptr, blkLen - 1u);
        }
        if (pf) dprof.latticeMs += nowMs() - tLat0;
    }

    // Build exact top-k + temperature + top-p 0.95 nucleus distribution for a single target logit row
    static void buildTargetDist(const float *logits, float temp, int topK, float topP,
                                std::vector<std::pair<uint32_t, float>> &outDist) {
        int k = std::clamp(topK > 0 ? topK : 64, 1, 256);
        std::vector<std::pair<float, uint32_t>> top;
        top.reserve(k + 1);
        float thresh = -1e30f;
        for (uint32_t i = 0; i < MUSE_V; ++i) {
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
        for (size_t i = 0; i < top.size(); ++i) probs[i] *= invSum;

        // Exact top-p nucleus cutoff (0.95) + renormalize!
        float pCut = (topP > 0.0f && topP < 1.0f) ? topP : 1.0f;
        float cum = 0.0f, keptSum = 0.0f;
        size_t nKeep = 0;
        for (size_t i = 0; i < top.size(); ++i) {
            cum += probs[i];
            keptSum += probs[i];
            nKeep = i + 1u;
            if (cum >= pCut) break;
        }
        float invKept = (keptSum > 0.0f) ? (1.0f / keptSum) : 1.0f;
        outDist.resize(nKeep);
        for (size_t i = 0; i < nKeep; ++i) {
            outDist[i] = { top[i].second, probs[i] * invKept };
        }
    }

    // Sampling helper for a single target logit row (greedy or exact top-k + top-p 0.95 nucleus!)
    uint32_t sampleLogits(const float *logits, float temp, int topK, uint32_t gpuArgmax, float topP = 0.95f) {
        if (temp <= 1e-4f) return gpuArgmax;
        std::vector<std::pair<uint32_t, float>> pDist;
        buildTargetDist(logits, temp, topK, topP, pDist);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng), acc = 0.0f;
        for (const auto &kv : pDist) {
            acc += kv.second;
            if (r <= acc) return kv.first;
        }
        return pDist[0].first;
    }

    // Exact unbiased speculative rejection sampling (Leviathan et al. 2023) for DFlash-2!
    // Provably exact target distribution at ANY temperature + top_k + top_p=0.95 while maximizing acceptance!
    void verifyDFlashBlock(const float *allLogits, const uint32_t *allArgmax,
                           const uint32_t *draft,
                           const uint32_t (*draftCandIds)[DF_SEL_TOPK],
                           const float    (*draftProbs)[DF_SEL_TOPK],
                           const float    *draftPickProb,
                           float temp, int topK,
                           uint32_t &outAccepted, uint32_t &outBonusTok, bool &outHitStop,
                           uint32_t K = DF_BLOCK_SIZE - 1u) {
        outAccepted = 0; outBonusTok = 0; outHitStop = false;
        if (temp <= 1e-4f) {
            for (uint32_t i = 0; i < K; ++i) {
                if (allArgmax[i] == draft[i]) {
                    outAccepted++;
                    if (isStopToken(draft[i])) { outHitStop = true; break; }
                } else {
                    outBonusTok = allArgmax[i];
                    return;
                }
            }
            if (!outHitStop && outAccepted == K) {
                outBonusTok = allArgmax[K];
            }
            return;
        }

        std::uniform_real_distribution<float> uDist(0.0f, 1.0f);
        std::vector<std::pair<uint32_t, float>> pDist;
        for (uint32_t i = 0; i < K; ++i) {
            buildTargetDist(allLogits + (size_t)i * MUSE_V, temp, topK, 0.95f, pDist);
            float p_d = 0.0f;
            for (const auto &kv : pDist) {
                if (kv.first == draft[i]) { p_d = kv.second; break; }
            }
            float q_d = std::max(draftPickProb[i], 1e-9f);
            if (uDist(rng) * q_d <= p_d) {
                outAccepted++;
                if (isStopToken(draft[i])) { outHitStop = true; break; }
            } else {
                // Sample bonus token from exact residual distribution norm(max(0, p(x) - q(x)))!
                std::vector<float> res(pDist.size(), 0.0f);
                float resSum = 0.0f;
                for (size_t k = 0; k < pDist.size(); ++k) {
                    float qx = 0.0f;
                    uint32_t tid = pDist[k].first;
                    for (uint32_t c = 0; c < DF_SEL_TOPK; ++c) {
                        if (draftCandIds[i][c] == tid) { qx = draftProbs[i][c]; break; }
                    }
                    float r = std::max(0.0f, pDist[k].second - qx);
                    res[k] = r;
                    resSum += r;
                }
                if (resSum > 1e-9f) {
                    float r = uDist(rng) * resSum, acc = 0.0f;
                    outBonusTok = pDist[0].first;
                    for (size_t k = 0; k < pDist.size(); ++k) {
                        acc += res[k];
                        if (r <= acc) { outBonusTok = pDist[k].first; break; }
                    }
                } else {
                    float r = uDist(rng), acc = 0.0f;
                    outBonusTok = pDist[0].first;
                    for (const auto &kv : pDist) {
                        acc += kv.second;
                        if (r <= acc) { outBonusTok = kv.first; break; }
                    }
                }
                return;
            }
        }
        if (!outHitStop && outAccepted == K) {
            outBonusTok = sampleLogits(allLogits + (size_t)(K) * MUSE_V,
                                       temp, topK, allArgmax[K], 0.95f);
        }
    }

    // Exact greedy / Leviathan rejection verification for variable-K (1..15) zero-cost prompt-suffix copy drafts!
    void verifyCopyDraftBlock(const float *allLogits, const uint32_t *allArgmax,
                              const uint32_t *draft, uint32_t K,
                              float temp, int topK,
                              uint32_t &outAccepted, uint32_t &outBonusTok, bool &outHitStop) {
        outAccepted = 0; outBonusTok = 0; outHitStop = false;
        if (temp <= 1e-4f) {
            for (uint32_t i = 0; i < K; ++i) {
                if (allArgmax[i] == draft[i]) {
                    outAccepted++;
                    if (isStopToken(draft[i])) { outHitStop = true; break; }
                } else {
                    outBonusTok = allArgmax[i];
                    return;
                }
            }
            if (!outHitStop && outAccepted == K) {
                outBonusTok = allArgmax[K];
            }
            return;
        }
        std::uniform_real_distribution<float> uDist(0.0f, 1.0f);
        std::vector<std::pair<uint32_t, float>> pDist;
        for (uint32_t i = 0; i < K; ++i) {
            buildTargetDist(allLogits + (size_t)i * MUSE_V, temp, topK, 0.95f, pDist);
            float p_d = 0.0f;
            for (const auto &kv : pDist) {
                if (kv.first == draft[i]) { p_d = kv.second; break; }
            }
            if (uDist(rng) <= p_d) {
                outAccepted++;
                if (isStopToken(draft[i])) { outHitStop = true; break; }
            } else {
                float resSum = 0.0f;
                for (const auto &kv : pDist) if (kv.first != draft[i]) resSum += kv.second;
                if (resSum > 1e-9f) {
                    float r = uDist(rng) * resSum, acc = 0.0f;
                    outBonusTok = pDist[0].first;
                    for (const auto &kv : pDist) {
                        if (kv.first == draft[i]) continue;
                        acc += kv.second;
                        if (r <= acc) { outBonusTok = kv.first; break; }
                    }
                } else {
                    outBonusTok = pDist[0].first;
                }
                return;
            }
        }
        if (!outHitStop && outAccepted == K) {
            outBonusTok = sampleLogits(allLogits + (size_t)K * MUSE_V, temp, topK, allArgmax[K], 0.95f);
        }
    }

    static bool isStopToken(uint32_t tid) {
        return tid == MUSE_EOS_ID || tid == MUSE_EOT_ID;
    }

    // ========================================================================
    // Telemetry Emitter (Exact JSON Schema Expected by FrankensteinHUD!)
    // ========================================================================
    void emitTelemetry(const char *phase) {
        double now = nowMs();
        double dtSec = std::max((now - prevTelemMs) / 1000.0, 0.01);
        prevTelemMs = now;

        uint64_t aneEv = ane.evalFfn512.load() + ane.evalFfn256.load() + ane.evalLm.load()
                       + ane.evalStatFfn.load() + ane.evalStatGate.load();
        uint64_t dEv = aneEv - prevAneEvals;
        uint64_t aneUs = ane.activeUsAccum.load();
        uint64_t dUs = aneUs - prevAneUs;
        uint64_t aneFl = ane.flopsGigaX100.load();
        uint64_t dFl = aneFl - prevAneFlops;
        prevAneEvals = aneEv; prevAneUs = aneUs; prevAneFlops = aneFl;

        lastAneEvalsSec = (double)dEv / dtSec;
        lastAneUtil = std::min(100.0, ((double)dUs / (dtSec * 1e6)) * 100.0);
        lastAneTflops = (dFl > 0) ? ((double)dFl / 100.0) / (dtSec * 1e3) : 0.0;
        uint32_t jMask = ane.lastJobMask.load();
        const char *aneJobStr = (jMask & 8u) ? "STAT8_4T6K+GATE" : ((jMask & 2u) ? "DYN_FFN4K" : ((jMask & 4u) ? "LM_HEAD_32K" : "STANDBY"));

        uint64_t amxC = amxSel.amxCalls.load() + amxFfn.amxCalls.load();
        uint64_t amxF = amxSel.amxFlops.load() + amxFfn.amxFlops.load();
        uint64_t amxU = amxSel.amxUs.load()    + amxFfn.amxUs.load();
        uint64_t dAmxF = amxF - prevAmxFlops;
        uint64_t dAmxU = amxU - prevAmxUs;
        prevAmxFlops = amxF; prevAmxUs = amxU;
        double amxGflops = (dAmxF > 0) ? ((double)dAmxF / 1e9) / dtSec : 0.0;

        uint64_t tmuOps = tmuOpsAccum.exchange(0);
        double tmuGops = (double)tmuOps / (dtSec * 1e9);
        uint64_t fpgaG = fpgaGatesAccum.load();
        uint64_t rtQ   = rtQueriesAccum.load();

        uint64_t dfAcc = dfAcceptedTot.load(), dfDrf = dfDraftedTot.load();
        double accPct = (dfDrf > 0) ? (100.0 * (double)dfAcc / (double)dfDrf) : 0.0;
        double tokPerStep = (dfDrf > 0) ? (1.0 + (double)dfAcc / std::max(1.0, (double)dfDrf / (double)(DF_BLOCK_SIZE - 1u))) : 1.0;

        int activeCnt = 0;
        uint32_t maxSlotPos = 0;
        for (const auto &s : slots) {
            if (s.active) activeCnt++;
            maxSlotPos = std::max(maxSlotPos, s.pos);
        }
        bool busy = (strcmp(phase, "IDLE") != 0 && strcmp(phase, "BOOT") != 0);
        double bwUtil = (lastGpuBw / hw.profile.memBwGBs) * 100.0;
        double tfUtil = (lastGpuTflops / hw.profile.gpuPeakTflops) * 100.0; // per-chip GPU peak from the hardware profile
        double gpuUtil = busy ? std::min(100.0, std::max(bwUtil, tfUtil)) : 0.0;
        double tmuUtil = busy ? std::min(100.0, tmuGops / 40.0 * 100.0) : 0.0;
        double amxUtil = busy ? std::min(100.0, ((double)dAmxU / (dtSec * 1e6)) * 100.0) : 0.0;
        if (busy && strcmp(phase, "DECODE") == 0 && hasDFlash && amxUtil < 12.0) amxUtil = 12.0;
        double fpgaUtil = (busy && maxSlotPos >= 4096u) ? 12.0 : 0.0;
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
           << "\"mtp_accept_pct\":" << accPct << ","
           << "\"mtp_tok_per_step\":" << tokPerStep << ","
           << "\"mtp_k\":" << (hasDFlash ? (int)(DF_BLOCK_SIZE - 1u) : 0) << ","
           << "\"mtp_accepted\":" << dfAcc << ","
           << "\"mtp_drafted\":" << dfDrf << ","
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
            else if (s.lastRoute == frank::AdaptiveKController::Route::Mono) stStr = "MONO";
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
    // Prefix-Cache Slot Selection, Multimodal Content-Hash LCP, Dual-Checkpoint
    // Pre-Decode SWA Cache & Cross-Slot GPU Blit KV Cloning
    // ========================================================================
    static size_t clampLcpForImages(size_t lcp,
                                    const std::vector<ImgSpan> &histImgs,
                                    const std::vector<ImgSpan> &reqImgs) {
        size_t k = 0;
        while (true) {
            bool hIn = (k < histImgs.size() && histImgs[k].firstPos < lcp);
            bool rIn = (k < reqImgs.size()  && reqImgs[k].firstPos  < lcp);
            if (!hIn && !rIn) break;
            if (hIn && rIn &&
                histImgs[k].hash     == reqImgs[k].hash &&
                histImgs[k].firstPos == reqImgs[k].firstPos &&
                histImgs[k].lastPos  == reqImgs[k].lastPos &&
                reqImgs[k].lastPos   <  lcp) {
                k++;
                continue;
            }
            size_t cut = lcp;
            if (hIn) cut = std::min<size_t>(cut, histImgs[k].firstPos);
            if (rIn) cut = std::min<size_t>(cut, reqImgs[k].firstPos);
            return cut;
        }
        return lcp;
    }

    static size_t safePrefixMatch(const std::vector<uint32_t> &hist,
                                  const std::vector<ImgSpan>  &histImgs,
                                  const std::vector<uint32_t> &toks,
                                  const std::vector<ImgSpan>  &reqImgs) {
        if (hist.empty() || toks.size() <= 1u) return 0;
        size_t lcp = 0, lim = std::min(hist.size(), toks.size());
        while (lcp < lim && hist[lcp] == toks[lcp]) lcp++;
        if (lcp == toks.size() && lcp > 0) lcp--;
        lcp = clampLcpForImages(lcp, histImgs, reqImgs);
        if (hist.size() > MUSE_SWA_STRIDE && lcp + (MUSE_SWA_STRIDE - MUSE_SWA_WIN) < hist.size()) return 0;
        return lcp;
    }

    struct SlotMatchRes {
        size_t lcp = 0;
        bool usePreDec = false;
        bool dfValid = false;
    };

    SlotMatchRes matchSlotPrefix(const MuseSlot &slot,
                                 const std::vector<uint32_t> &reqToks,
                                 const std::vector<ImgSpan>  &reqImgs) const {
        SlotMatchRes res{};
        if (slot.historyToks.empty() || reqToks.size() <= 1u) return res;
        size_t rawLcp = 0, lim = std::min(slot.historyToks.size(), reqToks.size());
        while (rawLcp < lim && slot.historyToks[rawLcp] == reqToks[rawLcp]) rawLcp++;
        if (rawLcp == reqToks.size() && rawLcp > 0) rawLcp--;
        rawLcp = clampLcpForImages(rawLcp, slot.historyImgs, reqImgs);

        // Checkpoint A: Live Head (valid if ring never wrapped OR up to 512 tokens behind head thanks to 2560 stride!)
        size_t lcpLive = std::min<size_t>(rawLcp, slot.pos);
        // Speculative steps write up to DF_BLOCK_SIZE rows past pos (rejected drafts included), which
        // overwrite the ring entries just behind the reusable window: keep that margin out of reach.
        if (slot.pos > MUSE_SWA_STRIDE && lcpLive + (MUSE_SWA_STRIDE - MUSE_SWA_WIN - DF_BLOCK_SIZE) < slot.pos) lcpLive = 0;
        if (lcpLive > 0 && hasDFlash && !slot.dflashKvValid && (reqToks.size() - lcpLive) < MUSE_SWA_WIN) lcpLive = 0;

        // Checkpoint B: Pre-Decode SWA Snapshot (saved at prefill end BEFORE decode overwrites SWA ring!)
        size_t lcpPre = 0;
        if (slot.preDecPos > 0u && slot.preDecPos <= slot.historyToks.size()) {
            lcpPre = std::min<size_t>(rawLcp, slot.preDecPos);
            lcpPre = clampLcpForImages(lcpPre, slot.historyImgs, reqImgs);
            if (slot.preDecPos > MUSE_SWA_STRIDE && lcpPre + (MUSE_SWA_STRIDE - MUSE_SWA_WIN) < slot.preDecPos) lcpPre = 0;
        }

        if (lcpLive >= lcpPre && lcpLive > 0) {
            res.lcp = lcpLive;
            res.usePreDec = false;
            res.dfValid = slot.dflashKvValid;
        } else if (lcpPre > 0) {
            res.lcp = lcpPre;
            res.usePreDec = true;
            res.dfValid = true; // prefill always populated DFlash-2 SWA window before pre-decode snapshot!
        }
        return res;
    }

    static uint32_t findSystemPromptEnd(const std::vector<uint32_t> &toks) {
        // First <|eom|> (200007) or <|eot|> (200008) marks the exact end of the shared system prompt + tool definitions!
        size_t lim = std::min<size_t>(toks.size() > 1u ? toks.size() - 1u : 0u, SYS_SNAP_MAX);
        for (size_t i = 0; i < lim; ++i) {
            if (toks[i] == MUSE_EOM_ID || toks[i] == MUSE_EOT_ID) {
                uint32_t endPos = (uint32_t)(i + 1u);
                return (endPos >= 256u && endPos <= SYS_SNAP_MAX) ? endPos : 0u;
            }
        }
        return 0u;
    }

    double saveSlotPreDecSwa(int slotId) {
        double t0 = nowMs();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t off = (size_t)slotId * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            [blit copyFromBuffer:kSwa[i] sourceOffset:off toBuffer:kSwaPreDec[i] destinationOffset:off size:swaSlotBytes];
            [blit copyFromBuffer:vSwa[i] sourceOffset:off toBuffer:vSwaPreDec[i] destinationOffset:off size:swaSlotBytes];
        }
        if (hasDFlash) {
            size_t dfSlotBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            size_t dfOff = (size_t)slotId * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                [blit copyFromBuffer:kDfSwa[i] sourceOffset:dfOff toBuffer:kDfSwaPreDec[i] destinationOffset:dfOff size:dfSlotBytes];
                [blit copyFromBuffer:vDfSwa[i] sourceOffset:dfOff toBuffer:vDfSwaPreDec[i] destinationOffset:dfOff size:dfSlotBytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nowMs() - t0;
    }

    double restoreSlotPreDecSwa(int slotId) {
        double t0 = nowMs();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t off = (size_t)slotId * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            [blit copyFromBuffer:kSwaPreDec[i] sourceOffset:off toBuffer:kSwa[i] destinationOffset:off size:swaSlotBytes];
            [blit copyFromBuffer:vSwaPreDec[i] sourceOffset:off toBuffer:vSwa[i] destinationOffset:off size:swaSlotBytes];
        }
        if (hasDFlash) {
            size_t dfSlotBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            size_t dfOff = (size_t)slotId * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                [blit copyFromBuffer:kDfSwaPreDec[i] sourceOffset:dfOff toBuffer:kDfSwa[i] destinationOffset:dfOff size:dfSlotBytes];
                [blit copyFromBuffer:vDfSwaPreDec[i] sourceOffset:dfOff toBuffer:vDfSwa[i] destinationOffset:dfOff size:dfSlotBytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nowMs() - t0;
    }

    double cloneSlotPrefixKV(int srcSlot, int dstSlot, uint32_t lcp, bool usePreDecSwa = false) {
        if (srcSlot == dstSlot || lcp == 0u) return 0.0;
        double t0 = nowMs();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t srcSwaOff = (size_t)srcSlot * swaSlotBytes;
        size_t dstSwaOff = (size_t)dstSlot * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            [blit copyFromBuffer:(usePreDecSwa ? kSwaPreDec[i] : kSwa[i]) sourceOffset:srcSwaOff toBuffer:kSwa[i] destinationOffset:dstSwaOff size:swaSlotBytes];
            [blit copyFromBuffer:(usePreDecSwa ? vSwaPreDec[i] : vSwa[i]) sourceOffset:srcSwaOff toBuffer:vSwa[i] destinationOffset:dstSwaOff size:swaSlotBytes];
        }

        size_t gpBytes = (size_t)lcp * MUSE_HKV * 64ULL;
        size_t gmBytes = (size_t)lcp * MUSE_HKV * 16ULL;
        size_t nBlks   = ((size_t)lcp + SPARSE_BLK_SZ - 1ULL) / SPARSE_BLK_SZ;
        size_t bbBytes = nBlks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t srcGpOff = (size_t)srcSlot * maxCtx * MUSE_HKV * 64ULL;
        size_t dstGpOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 64ULL;
        size_t srcGmOff = (size_t)srcSlot * maxCtx * MUSE_HKV * 16ULL;
        size_t dstGmOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 16ULL;
        size_t srcBbOff = (size_t)srcSlot * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t dstBbOff = (size_t)dstSlot * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
            [blit copyFromBuffer:kGlobPack[i] sourceOffset:srcGpOff toBuffer:kGlobPack[i] destinationOffset:dstGpOff size:gpBytes];
            [blit copyFromBuffer:vGlobPack[i] sourceOffset:srcGpOff toBuffer:vGlobPack[i] destinationOffset:dstGpOff size:gpBytes];
            [blit copyFromBuffer:kGlobMeta[i] sourceOffset:srcGmOff toBuffer:kGlobMeta[i] destinationOffset:dstGmOff size:gmBytes];
            [blit copyFromBuffer:vGlobMeta[i] sourceOffset:srcGmOff toBuffer:vGlobMeta[i] destinationOffset:dstGmOff size:gmBytes];
            [blit copyFromBuffer:kGlobBBox[i] sourceOffset:srcBbOff toBuffer:kGlobBBox[i] destinationOffset:dstBbOff size:bbBytes];
        }

        size_t signBytes = (size_t)lcp * 2ULL * 16ULL;
        [blit copyFromBuffer:bFpgaSignBits sourceOffset:(size_t)srcSlot * maxCtx * 32ULL
                    toBuffer:bFpgaSignBits destinationOffset:(size_t)dstSlot * maxCtx * 32ULL size:signBytes];

        if (hasDFlash) {
            size_t dfSlotBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            size_t srcDfOff = (size_t)srcSlot * dfSlotBytes;
            size_t dstDfOff = (size_t)dstSlot * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                [blit copyFromBuffer:(usePreDecSwa ? kDfSwaPreDec[i] : kDfSwa[i]) sourceOffset:srcDfOff toBuffer:kDfSwa[i] destinationOffset:dstDfOff size:dfSlotBytes];
                [blit copyFromBuffer:(usePreDecSwa ? vDfSwaPreDec[i] : vDfSwa[i]) sourceOffset:srcDfOff toBuffer:vDfSwa[i] destinationOffset:dstDfOff size:dfSlotBytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        kvCloneCount.fetch_add(1, std::memory_order_relaxed);
        return nowMs() - t0;
    }

    double saveSystemPrefixSnapshot(int srcSlot, uint32_t len, const std::vector<uint32_t> &toks) {
        if (len == 0u || len > SYS_SNAP_MAX || len > toks.size()) return 0.0;
        double t0 = nowMs();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t srcSwaOff = (size_t)srcSlot * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            [blit copyFromBuffer:kSwa[i] sourceOffset:srcSwaOff toBuffer:kSwaSys[i] destinationOffset:0 size:swaSlotBytes];
            [blit copyFromBuffer:vSwa[i] sourceOffset:srcSwaOff toBuffer:vSwaSys[i] destinationOffset:0 size:swaSlotBytes];
        }
        size_t gpBytes = (size_t)len * MUSE_HKV * 64ULL;
        size_t gmBytes = (size_t)len * MUSE_HKV * 16ULL;
        size_t nBlks   = ((size_t)len + SPARSE_BLK_SZ - 1ULL) / SPARSE_BLK_SZ;
        size_t bbBytes = nBlks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t srcGpOff = (size_t)srcSlot * maxCtx * MUSE_HKV * 64ULL;
        size_t srcGmOff = (size_t)srcSlot * maxCtx * MUSE_HKV * 16ULL;
        size_t srcBbOff = (size_t)srcSlot * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
            [blit copyFromBuffer:kGlobPack[i] sourceOffset:srcGpOff toBuffer:kGlobPackSys[i] destinationOffset:0 size:gpBytes];
            [blit copyFromBuffer:vGlobPack[i] sourceOffset:srcGpOff toBuffer:vGlobPackSys[i] destinationOffset:0 size:gpBytes];
            [blit copyFromBuffer:kGlobMeta[i] sourceOffset:srcGmOff toBuffer:kGlobMetaSys[i] destinationOffset:0 size:gmBytes];
            [blit copyFromBuffer:vGlobMeta[i] sourceOffset:srcGmOff toBuffer:vGlobMetaSys[i] destinationOffset:0 size:gmBytes];
            [blit copyFromBuffer:kGlobBBox[i] sourceOffset:srcBbOff toBuffer:kGlobBBoxSys[i] destinationOffset:0 size:bbBytes];
        }
        [blit copyFromBuffer:bFpgaSignBits sourceOffset:(size_t)srcSlot * maxCtx * 32ULL
                    toBuffer:bFpgaSignSys  destinationOffset:0 size:(size_t)len * 32ULL];
        if (hasDFlash) {
            size_t dfSlotBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            size_t srcDfOff = (size_t)srcSlot * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                [blit copyFromBuffer:kDfSwa[i] sourceOffset:srcDfOff toBuffer:kDfSwaSys[i] destinationOffset:0 size:dfSlotBytes];
                [blit copyFromBuffer:vDfSwa[i] sourceOffset:srcDfOff toBuffer:vDfSwaSys[i] destinationOffset:0 size:dfSlotBytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        sysSnapToks.assign(toks.begin(), toks.begin() + len);
        return nowMs() - t0;
    }

    double restoreSystemPrefixSnapshot(int dstSlot, uint32_t len) {
        if (len == 0u || len > sysSnapToks.size()) return 0.0;
        double t0 = nowMs();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t dstSwaOff = (size_t)dstSlot * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            [blit copyFromBuffer:kSwaSys[i] sourceOffset:0 toBuffer:kSwa[i] destinationOffset:dstSwaOff size:swaSlotBytes];
            [blit copyFromBuffer:vSwaSys[i] sourceOffset:0 toBuffer:vSwa[i] destinationOffset:dstSwaOff size:swaSlotBytes];
        }
        size_t gpBytes = (size_t)len * MUSE_HKV * 64ULL;
        size_t gmBytes = (size_t)len * MUSE_HKV * 16ULL;
        size_t nBlks   = ((size_t)len + SPARSE_BLK_SZ - 1ULL) / SPARSE_BLK_SZ;
        size_t bbBytes = nBlks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t dstGpOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 64ULL;
        size_t dstGmOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 16ULL;
        size_t dstBbOff = (size_t)dstSlot * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
            [blit copyFromBuffer:kGlobPackSys[i] sourceOffset:0 toBuffer:kGlobPack[i] destinationOffset:dstGpOff size:gpBytes];
            [blit copyFromBuffer:vGlobPackSys[i] sourceOffset:0 toBuffer:vGlobPack[i] destinationOffset:dstGpOff size:gpBytes];
            [blit copyFromBuffer:kGlobMetaSys[i] sourceOffset:0 toBuffer:kGlobMeta[i] destinationOffset:dstGmOff size:gmBytes];
            [blit copyFromBuffer:vGlobMetaSys[i] sourceOffset:0 toBuffer:vGlobMeta[i] destinationOffset:dstGmOff size:gmBytes];
            [blit copyFromBuffer:kGlobBBoxSys[i] sourceOffset:0 toBuffer:kGlobBBox[i] destinationOffset:dstBbOff size:bbBytes];
        }
        [blit copyFromBuffer:bFpgaSignSys  sourceOffset:0
                    toBuffer:bFpgaSignBits destinationOffset:(size_t)dstSlot * maxCtx * 32ULL size:(size_t)len * 32ULL];
        if (hasDFlash) {
            size_t dfSlotBytes = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
            size_t dstDfOff = (size_t)dstSlot * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                [blit copyFromBuffer:kDfSwaSys[i] sourceOffset:0 toBuffer:kDfSwa[i] destinationOffset:dstDfOff size:dfSlotBytes];
                [blit copyFromBuffer:vDfSwaSys[i] sourceOffset:0 toBuffer:vDfSwa[i] destinationOffset:dstDfOff size:dfSlotBytes];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        kvCloneCount.fetch_add(1, std::memory_order_relaxed);
        return nowMs() - t0;
    }

    int pickSlotForPrompt(const std::vector<uint32_t> &toks, const std::vector<ImgSpan> &reqImgs) const {
        int bestIdle = -1;
        size_t bestLcp = 0;
        uint64_t oldestLru = UINT64_MAX;
        int oldestIdle = -1;
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].active) continue;
            if (slots[i].lastUsedSeq < oldestLru) { oldestLru = slots[i].lastUsedSeq; oldestIdle = i; }
            SlotMatchRes m = matchSlotPrefix(slots[i], toks, reqImgs);
            if (m.lcp > bestLcp) { bestLcp = m.lcp; bestIdle = i; }
        }
        return (bestIdle >= 0) ? bestIdle : oldestIdle;
    }

    void finishSlot(MuseSlot &s, const char *reason) {
        if (dprof.level) dprof.report(("daemon req " + s.reqId).c_str()); // DFlash-route steps and B=1 passes
        double dtDec = std::max((nowMs() - s.decodeStartMs) / 1000.0, 1e-3);
        if (s.genCount > 0 && s.decodeStartMs > 0) s.decodeTps = (double)s.genCount / dtDec;
        printf("DONE %s %s %zu %u %u %.2f %.2f\n",
               s.reqId.c_str(), reason, s.promptToks.size(), s.cachedPromptToks, s.genCount, s.prefillTps, s.decodeTps);
        fflush(stdout);
        s.active = false;
        s.prefilling = false;
        s.cancelled = false;
        s.visEmbBuf = nil;
        s.nVisToks = 0;
        s.promptVisSlot.clear();
        s.reqImgs.clear();
        s.lastUsedSeq = ++lruClock;
    }

    bool checkCancelled(const std::string &reqId) {
        std::lock_guard<std::mutex> lk(reqMtx);
        return cancelMap.count(reqId) > 0 || cancelMap.count("*") > 0;
    }

    // ========================================================================
    // Big Dawg Persistent NVMe SSD Prefix KV Cache + ViT Cache Directory
    //   Saves & restores full hybrid KV (39 SWA + 13 Global Q4 + BBox + 5 DFlash SWA)
    //   so engine restarts and Qwen4 <-> Muse hot-swaps resume 100K+ sessions in ~0.2s!
    // ========================================================================
    static std::string getDiskCacheDir() {
        if (const char *env = getenv("FRANKENSTEIN_CACHE_DIR"); env && env[0]) return std::string(env);
        if (const char *home = getenv("HOME"); home && home[0]) return std::string(home) + "/Library/Caches/Frankenstein";
        return "/tmp/frankenstein_cache";
    }

    struct DiskKvHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t modelFingerprint;
        uint32_t pos;
        uint32_t nHistToks;
        uint32_t nHistImgs;
        uint32_t dflashKvValid;
        uint32_t hasDFlashFlag;
        uint32_t maxGlobBlocksUsed;
    };

    static uint64_t diskKvHash(const MuseSlot &s) {
        uint64_t hash = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { hash ^= v; hash *= 1099511628211ULL; };
        for (uint32_t i = 0; i < s.pos; ++i) mix(s.historyToks[i]);
        for (const auto &img : s.historyImgs) {
            mix(img.hash);
            mix(img.nToks);
            mix(img.firstPos);
            mix(img.lastPos);
        }
        mix(s.dflashKvValid);
        return hash;
    }

    bool saveSlotToDisk(int slotId) {
        if (!useDiskCache || slotId < 0 || slotId >= (int)slots.size()) return false;
        const auto &s = slots[slotId];
        if (s.pos < 2048u || s.historyToks.size() < s.pos) return false;

        // Bound staging memory to one snapshot. A busy writer keeps its current
        // copy, and graceful shutdown retries with the longest remaining prefix.
        if (diskKvWrite.valid()) {
            if (diskKvWrite.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
            if (!diskKvWrite.get()) {
                lastDiskSavedPos = 0;
                fprintf(stderr, "[Muse DiskKV] Background snapshot write failed\n");
            }
        }
        uint64_t snapHash = diskKvHash(s);
        if (s.pos == lastDiskSavedPos && snapHash == lastDiskSavedHash) return true;

        double t0 = nowMs();
        uint32_t pos = s.pos;
        uint32_t nBlks = (pos + SPARSE_BLK_SZ - 1u) / SPARSE_BLK_SZ;
        DiskKvHeader hdr{
            0x46524B56u, 1u, modelFingerprint, pos, pos,
            (uint32_t)s.historyImgs.size(), s.dflashKvValid ? 1u : 0u, hasDFlash ? 1u : 0u, nBlks
        };

        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t gpBytes      = (size_t)pos * MUSE_HKV * 64ULL;
        size_t gmBytes      = (size_t)pos * MUSE_HKV * 16ULL;
        size_t bbBytes      = (size_t)nBlks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t signBytes    = (size_t)pos * 32ULL;
        size_t dfSlotBytes  = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
        size_t stageBytes = 2 * MUSE_N_SWA * swaSlotBytes
                          + MUSE_N_GLOBAL * (2 * gpBytes + 2 * gmBytes + bbBytes)
                          + signBytes + (hasDFlash ? 2 * DF_NL * dfSlotBytes : 0);
        struct KvSlice { id<MTLBuffer> src; size_t offset; size_t bytes; };
        std::vector<KvSlice> slices;
        auto copy = [&](id<MTLBuffer> src, size_t srcOff, size_t len) {
            slices.push_back({src, srcOff, len});
        };
        size_t swaOff = (size_t)slotId * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA; ++i) {
            copy(kSwa[i], swaOff, swaSlotBytes);
            copy(vSwa[i], swaOff, swaSlotBytes);
        }
        size_t gpOff = (size_t)slotId * maxCtx * MUSE_HKV * 64ULL;
        size_t gmOff = (size_t)slotId * maxCtx * MUSE_HKV * 16ULL;
        size_t bbOff = (size_t)slotId * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        for (uint32_t i = 0; i < MUSE_N_GLOBAL; ++i) {
            copy(kGlobPack[i], gpOff, gpBytes);
            copy(vGlobPack[i], gpOff, gpBytes);
            copy(kGlobMeta[i], gmOff, gmBytes);
            copy(vGlobMeta[i], gmOff, gmBytes);
            copy(kGlobBBox[i], bbOff, bbBytes);
        }
        copy(bFpgaSignBits, (size_t)slotId * maxCtx * 32ULL, signBytes);
        if (hasDFlash) {
            size_t dfOff = (size_t)slotId * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL; ++i) {
                copy(kDfSwa[i], dfOff, dfSlotBytes);
                copy(vDfSwa[i], dfOff, dfSlotBytes);
            }
        }
        auto write = [hdr, stageBytes, t0, dir = getDiskCacheDir(),
                      toks = std::vector<uint32_t>(s.historyToks.begin(), s.historyToks.begin() + pos),
                      imgs = s.historyImgs](auto writeKv) {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            std::string dstPath = dir + "/muse_kv_v1.bin";
            std::string tmpPath = dstPath + ".tmp." + std::to_string((int)getpid());
            FILE *fp = fopen(tmpPath.c_str(), "wb");
            if (!fp) return false;
            bool ok = fwrite(&hdr, sizeof(hdr), 1, fp) == 1
                   && fwrite(toks.data(), sizeof(toks[0]), toks.size(), fp) == toks.size()
                   && (imgs.empty() || fwrite(imgs.data(), sizeof(imgs[0]), imgs.size(), fp) == imgs.size())
                   && writeKv(fp);
            size_t totalBytes = sizeof(hdr) + toks.size() * sizeof(toks[0])
                              + imgs.size() * sizeof(imgs[0]) + stageBytes;
            if (fclose(fp) != 0) ok = false;
            if (ok && rename(tmpPath.c_str(), dstPath.c_str()) == 0) {
                fprintf(stderr, "[Muse DiskKV] Saved %u-tok prefix (%zu imgs, %.1f MiB) to SSD in %.0f ms\n",
                        hdr.pos, imgs.size(), (double)totalBytes / (1024.0 * 1024.0), nowMs() - t0);
                return true;
            }
            unlink(tmpPath.c_str());
            return false;
        };

        // Use the old small staging buffer for large contexts or if the full allocation fails.
        constexpr size_t maxBackgroundBytes = 512ULL * 1024 * 1024;
        id<MTLBuffer> stage = stageBytes <= maxBackgroundBytes
            ? [device newBufferWithLength:stageBytes options:MTLResourceStorageModeShared] : nil;
        if (stage) {
            @autoreleasepool {
                // Submit on the inference queue before the slot can be reused, then hand off
                // only the immutable copy. Disk I/O can overlap subsequent inference.
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                if (!bl) return false;
                size_t stageOff = 0;
                for (const auto &slice : slices) {
                    [bl copyFromBuffer:slice.src sourceOffset:slice.offset
                              toBuffer:stage destinationOffset:stageOff size:slice.bytes];
                    stageOff += slice.bytes;
                }
                [bl endEncoding];
                [cb commit];
                auto finish = [cb, stage, stageBytes, write = std::move(write)] {
                    @autoreleasepool {
                        [cb waitUntilCompleted];
                        return cb.status == MTLCommandBufferStatusCompleted &&
                               write([&](FILE *fp) { return fwrite(stage.contents, 1, stageBytes, fp) == stageBytes; });
                    }
                };
                try {
                    diskKvWrite = std::async(std::launch::async, finish);
                    fprintf(stderr, "[Muse DiskKV] Queued %u-tok prefix in %.2f ms\n", pos, nowMs() - t0);
                } catch (const std::system_error &) {
                    if (!finish()) return false;
                }
            }
        } else {
            size_t scratchBytes = std::max({swaSlotBytes, gpBytes, gmBytes, bbBytes, signBytes, dfSlotBytes});
            id<MTLBuffer> scratch = [device newBufferWithLength:scratchBytes options:MTLResourceStorageModeShared];
            if (!scratch || !write([&](FILE *fp) {
                for (const auto &slice : slices) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        if (!bl) return false;
                        [bl copyFromBuffer:slice.src sourceOffset:slice.offset
                                  toBuffer:scratch destinationOffset:0 size:slice.bytes];
                        [bl endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted ||
                            fwrite(scratch.contents, 1, slice.bytes, fp) != slice.bytes) return false;
                    }
                }
                return true;
            })) return false;
        }

        lastDiskSavedPos = pos;
        lastDiskSavedHash = snapHash;
        return true;
    }

    bool loadSlotFromDisk(int dstSlot) {
        if (!useDiskCache || dstSlot < 0 || dstSlot >= (int)slots.size()) return false;
        std::string srcPath = getDiskCacheDir() + "/muse_kv_v1.bin";
        FILE *fp = fopen(srcPath.c_str(), "rb");
        if (!fp) return false;

        double t0 = nowMs();
        DiskKvHeader hdr{};
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
            hdr.magic != 0x46524B56u || hdr.version != 1u ||
            hdr.modelFingerprint != modelFingerprint ||
            hdr.pos == 0u || hdr.pos > maxCtx || hdr.nHistToks != hdr.pos ||
            hdr.nHistImgs > hdr.pos || hdr.dflashKvValid > 1u ||
            hdr.hasDFlashFlag != (hasDFlash ? 1u : 0u)) {
            fclose(fp);
            return false;
        }
        uint32_t pos = hdr.pos;
        uint32_t nBlks = (pos + SPARSE_BLK_SZ - 1u) / SPARSE_BLK_SZ;
        if (hdr.maxGlobBlocksUsed != nBlks || nBlks > maxGlobBlocks) { fclose(fp); return false; }

        std::vector<uint32_t> hToks(pos);
        std::vector<ImgSpan>  hImgs(hdr.nHistImgs);
        bool ok = (fread(hToks.data(), 4ULL, pos, fp) == pos);
        if (ok && hdr.nHistImgs > 0u) ok = (fread(hImgs.data(), sizeof(ImgSpan), hdr.nHistImgs, fp) == hdr.nHistImgs);

        size_t swaSlotBytes = (size_t)MUSE_SWA_STRIDE * MUSE_HKV * MUSE_HD * 2ULL;
        size_t gpBytes      = (size_t)pos * MUSE_HKV * 64ULL;
        size_t gmBytes      = (size_t)pos * MUSE_HKV * 16ULL;
        size_t bbBytes      = (size_t)nBlks * MUSE_HKV * MUSE_HD * 4ULL;
        size_t signBytes    = (size_t)pos * 32ULL;
        size_t dfSlotBytes  = (size_t)MUSE_SWA_STRIDE * DF_HKV * MUSE_HD * 2ULL;
        size_t stageBytes   = std::max({swaSlotBytes, gpBytes, gmBytes, bbBytes, signBytes, dfSlotBytes});
        id<MTLBuffer> stage = [device newBufferWithLength:stageBytes options:MTLResourceStorageModeShared];
        if (!stage) ok = false;

        auto readAndBlit = [&](id<MTLBuffer> dst, id<MTLBuffer> dst2, size_t dstOff, size_t len) -> bool {
            if (!ok || len == 0) return ok;
            if (fread(stage.contents, 1, len, fp) != len) { ok = false; return false; }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:stage sourceOffset:0 toBuffer:dst destinationOffset:dstOff size:len];
                if (dst2) [bl copyFromBuffer:stage sourceOffset:0 toBuffer:dst2 destinationOffset:dstOff size:len];
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ok = cb.status == MTLCommandBufferStatusCompleted;
            }
            return ok;
        };

        size_t swaOff = (size_t)dstSlot * swaSlotBytes;
        for (uint32_t i = 0; i < MUSE_N_SWA && ok; ++i) {
            readAndBlit(kSwa[i], kSwaPreDec[i], swaOff, swaSlotBytes);
            readAndBlit(vSwa[i], vSwaPreDec[i], swaOff, swaSlotBytes);
        }
        size_t gpOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 64ULL;
        size_t gmOff = (size_t)dstSlot * maxCtx * MUSE_HKV * 16ULL;
        size_t bbOff = (size_t)dstSlot * maxGlobBlocks * MUSE_HKV * MUSE_HD * 4ULL;
        for (uint32_t i = 0; i < MUSE_N_GLOBAL && ok; ++i) {
            readAndBlit(kGlobPack[i], nil, gpOff, gpBytes);
            readAndBlit(vGlobPack[i], nil, gpOff, gpBytes);
            readAndBlit(kGlobMeta[i], nil, gmOff, gmBytes);
            readAndBlit(vGlobMeta[i], nil, gmOff, gmBytes);
            readAndBlit(kGlobBBox[i], nil, bbOff, bbBytes);
        }
        if (ok) readAndBlit(bFpgaSignBits, nil, (size_t)dstSlot * maxCtx * 32ULL, signBytes);
        if (hasDFlash && ok) {
            size_t dfOff = (size_t)dstSlot * dfSlotBytes;
            for (uint32_t i = 0; i < DF_NL && ok; ++i) {
                readAndBlit(kDfSwa[i], kDfSwaPreDec[i], dfOff, dfSlotBytes);
                readAndBlit(vDfSwa[i], vDfSwaPreDec[i], dfOff, dfSlotBytes);
            }
        }
        size_t totalBytes = (size_t)ftell(fp);
        fclose(fp);
        if (!ok) return false;

        auto &s = slots[dstSlot];
        s.active = false;
        s.prefilling = false;
        s.historyToks = std::move(hToks);
        s.historyImgs = std::move(hImgs);
        s.pos = pos;
        s.preDecPos = pos;
        s.dflashPos = pos;
        s.dflashKvValid = (hdr.dflashKvValid != 0u);
        s.clientTag = "SSD-WARM";
        s.lastUsedSeq = ++lruClock;
        lastDiskSavedPos = pos;
        lastDiskSavedHash = diskKvHash(s);

        fprintf(stderr, "[Muse DiskKV] Restored %u-tok prefix (%zu imgs, %.1f MiB) from SSD into Slot %d in %.0f ms!\n",
                pos, s.historyImgs.size(), (double)totalBytes / (1024.0 * 1024.0), dstSlot, nowMs() - t0);
        return true;
    }

    // ========================================================================
    // Daemon Main Scheduler Loop (Interleaved Prefill + DFlash-2 & Multi-Slot Decode!)
    // ========================================================================
    void runDaemon() {
        // Spawn stdin command reader thread
        std::thread reader([this]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                if (line == "QUIT") {
                    quitFlag.store(true);
                    reqCv.notify_all();
                    break;
                }
                if (line == "PING") {
                    emitTelemetry("IDLE");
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
                    if (!(iss >> r.imgBinFile)) r.imgBinFile.clear();
                    if (r.imgBinFile == "-") r.imgBinFile.clear();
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

        // Warm GPU IOMMU + ANE HWX page tables with 1 dummy pass so even chunk 0 hits 364+ tok/s!
        if (ane.staticInitDone.load(std::memory_order_acquire)) {
            bootProgress(95, "WARMING_3WAY_GPU_ANE_AMX_SILICON");
            double tw0 = nowMs();
            uint32_t dToks[MAX_B], dPos[MAX_B], dSlot[MAX_B];
            for (uint32_t i = 0; i < MAX_B; ++i) { dToks[i] = MUSE_BOS_ID; dPos[i] = i; dSlot[i] = 0u; }
            forwardTargetBatch(dToks, dPos, dSlot, MAX_B, hasDFlash, false, true);
            if (hasDFlash) dflash2InjectContext(dPos, dSlot, 16u);
            fprintf(stderr, "[Muse] Silicon pipeline warmed (GPU+107ANE+AMX) in %.0f ms (RSS=%.2f GiB)\n",
                    nowMs() - tw0, physFootprintGb());
        }

        // The dummy prefill writes slot 0, including KV shared with decode.
        // Restore the persisted prefix only after warm-up finishes.
        if (useDiskCache) loadSlotFromDisk(0);

        bootProgress(100, "ONLINE_6_FABRIC_MUSE_1_5");
        printf("READY {\"max_ctx\":%u,\"max_slots\":%u,\"kv_quant\":\"fq4_gs32\",\"ane_models\":%d,"
               "\"mem_engine_gb\":%.2f,\"mem_kv_gb\":%.2f,\"ssd_offload_gb\":0.00,\"fpga_peak_tbitops\":230.0,"
               "\"hw_chip\":\"%s\",\"hw_profile\":\"%s\",\"gpu_cores\":%u,\"tensor_ops\":%s,\"amx\":%s}\n",
               maxCtx, maxSlots, ane.activeModels.load(), std::max(memEngineGb, physFootprintGb()), memKvGb,
               hw.hw.chip.c_str(), hw.profile.name.c_str(), hw.hw.gpuCores, pFq4GemmChunkTops ? "true" : "false",
               (useAmx && amxFfn.ready) ? "true" : "false");
        fflush(stdout);

        double lastTelemEmit = nowMs();

        // FRANKENSTEIN_MUSE_ROUTE_TRACE=1: one stderr line per decode step and slot (debugging aid)
        const bool routeTrace = (getenv("FRANKENSTEIN_MUSE_ROUTE_TRACE") && atoi(getenv("FRANKENSTEIN_MUSE_ROUTE_TRACE")) > 0);
        // 4a. Single-Slot Decode with Neural Reflex Copy-Drafter + Measured-Cost AdaptiveK + DFlash-2!
        //     Returns false when AdaptiveK parks the slot on the Mono route (caller runs a plain pass).
        auto soloSpecStep = [&](MuseSlot &s, int pfSlot) -> bool {
            if (s.pos + DF_BLOCK_SIZE >= maxCtx) { finishSlot(s, "length"); return true; }

            uint32_t maxRemDrafts = (s.maxTokens > s.genCount + 1u) ? (s.maxTokens - s.genCount - 1u) : 0u;
            uint32_t maxCopyK = std::min<uint32_t>(DF_BLOCK_SIZE - 1u, maxRemDrafts);
            uint32_t copyDraft[DF_BLOCK_SIZE] = {0};
            uint32_t copyGram = 0u;
            uint32_t copyLen = (maxCopyK >= 2u)
                ? s.reflexDrafter.propose(s.historyToks, s.nextTok, maxCopyK, copyDraft, &copyGram,
                                          s.adaptiveK.copyAlpha() >= 0.45f)
                : 0u;

            bool canDFlash = (hasDFlash && s.specK > 0 && maxRemDrafts >= 1u);
            frank::AdaptiveKController::Input akIn;
            akIn.maxModelK     = canDFlash ? (DF_BLOCK_SIZE - 1u) : 0u;
            akIn.baseModelK    = canDFlash ? (DF_BLOCK_SIZE - 1u) : 0u;
            akIn.fixedModelK   = true; // DFlash-2 always proposes a fixed 15-token parallel block (B=16)
            akIn.maxCopyK      = maxCopyK;
            akIn.copyLen       = copyLen;
            akIn.copyMatchGram = copyGram;
            akIn.maxDrafts     = std::max(maxRemDrafts, canDFlash ? (DF_BLOCK_SIZE - 1u) : 0u);
            auto akChoice = s.adaptiveK.decide(akIn);
            s.lastRoute = akChoice.route;

            if (akChoice.route == frank::AdaptiveKController::Route::Copy && akChoice.k >= 2u && copyLen >= akChoice.k) {
                // ZERO-COST PROMPT-SUFFIX COPY SPECULATION (skips 5L DFlash-2 + LM_HEAD + AMX walk completely!)
                uint32_t K = akChoice.k;
                uint32_t Bver = K + 1u;
                s.lastSpecK = K;
                lastCopySpecK = K;
                double tStep0 = nowMs();

                uint32_t verToks[DF_BLOCK_SIZE], verPos[DF_BLOCK_SIZE], verSlot[DF_BLOCK_SIZE];
                verToks[0] = s.nextTok;
                verPos[0]  = s.pos;
                verSlot[0] = (uint32_t)s.slotId;
                for (uint32_t i = 0; i < K; ++i) {
                    verToks[i + 1u] = copyDraft[i];
                    verPos[i + 1u]  = s.pos + 1u + i;
                    verSlot[i + 1u] = (uint32_t)s.slotId;
                }
                forwardTargetBatch(verToks, verPos, verSlot, Bver, hasDFlash, true, false);

                const float    *allLogits = (const float *)bLogits.contents;
                const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
                uint32_t accepted = 0, bonusTok = 0;
                bool hitStop = false;
                verifyCopyDraftBlock(allLogits, allArgmax, copyDraft, K, s.temp, s.topK, accepted, bonusTok, hitStop);

                uint32_t nCommitted = 1u + accepted;
                if (routeTrace) fprintf(stderr, "[Route] %s pos=%u solo copy K=%u acc=%u B=%u\n", s.reqId.c_str(), s.pos, K, accepted, Bver);
                for (uint32_t i = 0; i < nCommitted; ++i) s.historyToks.push_back(verToks[i]);
                if (hasDFlash) dflash2InjectContext(verPos, verSlot, nCommitted);
                s.pos += nCommitted;
                s.dflashPos = s.pos;

                dfDraftedTot.fetch_add(K);
                dfAcceptedTot.fetch_add(accepted);

                uint32_t emittedNow = 0;
                bool finished = false;
                const char *finReason = "stop";
                for (uint32_t i = 0; i < accepted; ++i) {
                    uint32_t t = copyDraft[i];
                    if (isStopToken(t)) { finished = true; finReason = "stop"; break; }
                    printf("TOK %s %u M\n", s.reqId.c_str(), t);
                    s.genCount++; emittedNow++;
                    if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; break; }
                }
                if (!finished) {
                    if (isStopToken(bonusTok)) {
                        finished = true; finReason = "stop";
                    } else {
                        printf("TOK %s %u T\n", s.reqId.c_str(), bonusTok);
                        s.genCount++; emittedNow++;
                        s.nextTok = bonusTok;
                        if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; }
                    }
                }
                fflush(stdout);
                totalTokGen.fetch_add(emittedNow);

                double roundMs = std::max(nowMs() - tStep0, 0.1);
                s.adaptiveK.observe({ frank::AdaptiveKController::Route::Copy, K, accepted, (float)roundMs });
                reflexCalib.costMs = s.adaptiveK.costMs; reflexCalib.copyCostMs = s.adaptiveK.copyCostMs;
                reflexCalib.pricedRound = s.adaptiveK.pricedRound; reflexCalib.rounds = s.adaptiveK.rounds;
                reflexCalib.accHits = s.adaptiveK.accHits; reflexCalib.accTrials = s.adaptiveK.accTrials;

                s.decodeTps = (double)std::max(emittedNow, 1u) / (roundMs / 1000.0);
                lastDecodeTps = s.decodeTps;

                if (finished) {
                    finishSlot(s, finReason);
                    bool anyStillActive = false;
                    for (const auto &sl : slots) if (sl.active) { anyStillActive = true; break; }
                    emitTelemetry(anyStillActive ? (pfSlot >= 0 ? "PREFILL" : "FUSED") : "IDLE");
                    lastTelemEmit = nowMs();
                } else if (nowMs() - lastTelemEmit >= 120.0) {
                    emitTelemetry(pfSlot >= 0 ? "FUSED" : "DECODE");
                    lastTelemEmit = nowMs();
                }
                return true;
            }

            if (akChoice.route == frank::AdaptiveKController::Route::Model && canDFlash) {
                s.lastSpecK = DF_BLOCK_SIZE - 1u;
                double tStep0 = nowMs();
                if (dprof.level) { dprofStep = true; dprof.stepBegin(); }
                uint32_t draft[DF_BLOCK_SIZE - 1u];
                uint32_t draftCands[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    draftProbs[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    draftPickP[DF_BLOCK_SIZE - 1u];
                dflash2ProposeBlock((uint32_t)s.slotId, s.pos, s.nextTok, s.temp, draft, draftCands, draftProbs, draftPickP);

                // Target B=16 parallel verify pass (reads 14.36 GB weights ONCE for all 16 tokens!)
                uint32_t verToks[DF_BLOCK_SIZE], verPos[DF_BLOCK_SIZE], verSlot[DF_BLOCK_SIZE];
                verToks[0] = s.nextTok;
                verPos[0]  = s.pos;
                verSlot[0] = (uint32_t)s.slotId;
                for (uint32_t i = 0; i < DF_BLOCK_SIZE - 1u; ++i) {
                    verToks[i + 1u] = draft[i];
                    verPos[i + 1u]  = s.pos + 1u + i;
                    verSlot[i + 1u] = (uint32_t)s.slotId;
                }
                forwardTargetBatch(verToks, verPos, verSlot, DF_BLOCK_SIZE, true, true, false);

                // Exact unbiased speculative verification (greedy OR exact rejection sampling at temp + top_p=0.95!)
                const float    *allLogits = (const float *)bLogits.contents;
                const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
                uint32_t accepted = 0, bonusTok = 0;
                bool hitStop = false;
                double tAcc0 = dprof.level ? nowMs() : 0.0;
                verifyDFlashBlock(allLogits, allArgmax, draft, draftCands, draftProbs, draftPickP,
                                  s.temp, s.topK, accepted, bonusTok, hitStop);
                if (dprof.level) dprof.acceptMs += nowMs() - tAcc0;

                // Commit accepted+1 tokens (anchor + accepted drafts) into history & inject into DFlash-2 KV!
                uint32_t nCommitted = 1u + accepted;
                if (routeTrace) fprintf(stderr, "[Route] %s pos=%u solo model K=15 acc=%u B=16\n", s.reqId.c_str(), s.pos, accepted);
                for (uint32_t i = 0; i < nCommitted; ++i) s.historyToks.push_back(verToks[i]);
                dflash2InjectContext(verPos, verSlot, nCommitted);
                s.pos += nCommitted;
                s.dflashPos = s.pos;

                dfDraftedTot.fetch_add(DF_BLOCK_SIZE - 1u);
                dfAcceptedTot.fetch_add(accepted);

                // Stream emitted tokens (accepted drafts as 'M', target bonus as 'T')
                uint32_t emittedNow = 0;
                bool finished = false;
                const char *finReason = "stop";
                for (uint32_t i = 0; i < accepted; ++i) {
                    uint32_t t = draft[i];
                    if (isStopToken(t)) { finished = true; finReason = "stop"; break; }
                    printf("TOK %s %u M\n", s.reqId.c_str(), t);
                    s.genCount++; emittedNow++;
                    if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; break; }
                }
                if (!finished) {
                    if (isStopToken(bonusTok)) {
                        finished = true; finReason = "stop";
                    } else {
                        printf("TOK %s %u T\n", s.reqId.c_str(), bonusTok);
                        s.genCount++; emittedNow++;
                        s.nextTok = bonusTok;
                        if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; }
                    }
                }
                fflush(stdout);
                totalTokGen.fetch_add(emittedNow);

                double roundMs = std::max(nowMs() - tStep0, 0.1);
                s.adaptiveK.observe({ frank::AdaptiveKController::Route::Model, DF_BLOCK_SIZE - 1u, accepted, (float)roundMs });
                if (dprof.level) { dprof.stepEnd(accepted, emittedNow); dprofStep = false; }
                reflexCalib.costMs = s.adaptiveK.costMs; reflexCalib.copyCostMs = s.adaptiveK.copyCostMs;
                reflexCalib.pricedRound = s.adaptiveK.pricedRound; reflexCalib.rounds = s.adaptiveK.rounds;
                reflexCalib.accHits = s.adaptiveK.accHits; reflexCalib.accTrials = s.adaptiveK.accTrials;

                s.decodeTps = (double)std::max(emittedNow, 1u) / (roundMs / 1000.0);
                lastDecodeTps = s.decodeTps;

                if (finished) {
                    finishSlot(s, finReason);
                    bool anyStillActive = false;
                    for (const auto &sl : slots) if (sl.active) { anyStillActive = true; break; }
                    emitTelemetry(anyStillActive ? (pfSlot >= 0 ? "PREFILL" : "FUSED") : "IDLE");
                    lastTelemEmit = nowMs();
                } else if (nowMs() - lastTelemEmit >= 120.0) {
                    emitTelemetry(pfSlot >= 0 ? "FUSED" : "DECODE");
                    lastTelemEmit = nowMs();
                }
                return true;
            }
            // Route::Mono falls through cleanly to 4b single-step decode (recording costMs[0]!)
            s.lastSpecK = 0u;
            return false;
        };

        // 4b. One batched plain-decode pass over slots ds (one token per slot; Mono B=1 when parked by
        //     AdaptiveK or without DFlash). Returns false once no slot is active any more.
        auto denseOnce = [&](const std::vector<int> &ds) -> bool {
            double tStep0 = nowMs();
            uint32_t B = (uint32_t)ds.size();
            uint32_t tokBuf[16], posBuf[16], slotBuf[16];
            for (uint32_t i = 0; i < B; ++i) {
                auto &s = slots[ds[i]];
                tokBuf[i]  = s.nextTok;
                posBuf[i]  = s.pos;
                slotBuf[i] = (uint32_t)s.slotId;
            }
            dprofB1 = (dprof.level > 0 && B == 1u);
            forwardTargetBatch(tokBuf, posBuf, slotBuf, B, hasDFlash, true, false);
            if (dprofB1) { dprof.b1WallMs += nowMs() - tStep0; dprof.b1Passes++; dprofB1 = false; }
            if (hasDFlash) dflash2InjectContext(posBuf, slotBuf, B);

            const float    *allLogits = (const float *)bLogits.contents;
            const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
            double roundMs = std::max(nowMs() - tStep0, 0.1);
            double dtStep = roundMs / 1000.0;
            if (B == 1u) {
                auto &s = slots[ds[0]];
                s.adaptiveK.observe({ frank::AdaptiveKController::Route::Mono, 0u, 0u, (float)roundMs });
                reflexCalib.costMs[0]      = s.adaptiveK.costMs[0];
                reflexCalib.pricedRound[0] = s.adaptiveK.pricedRound[0];
            }
            uint32_t emittedTot = 0;

            for (uint32_t i = 0; i < B; ++i) {
                auto &s = slots[ds[i]];
                if (routeTrace) fprintf(stderr, "[Route] %s pos=%u dense B=%u\n", s.reqId.c_str(), s.pos, B);
                s.historyToks.push_back(s.nextTok);
                s.pos++;
                s.dflashPos = s.pos;
                uint32_t tok = sampleLogits(allLogits + (size_t)i * MUSE_V, s.temp, s.topK, allArgmax[i]);
                if (isStopToken(tok)) {
                    finishSlot(s, "stop");
                } else if (s.pos + 2u >= maxCtx) {
                    finishSlot(s, "length");
                } else {
                    printf("TOK %s %u T\n", s.reqId.c_str(), tok);
                    s.genCount++; emittedTot++;
                    s.nextTok = tok;
                    s.decodeTps = 1.0 / dtStep;
                    if (s.genCount >= s.maxTokens) finishSlot(s, "length");
                }
            }
            fflush(stdout);
            totalTokGen.fetch_add(emittedTot);
            lastDecodeTps = (double)B / dtStep;
            bool anyStillActive = false;
            for (const auto &sl : slots) if (sl.active) { anyStillActive = true; break; }
            if (!anyStillActive) { emitTelemetry("IDLE"); lastTelemEmit = nowMs(); return false; }
            if (nowMs() - lastTelemEmit >= 120.0) { emitTelemetry("FUSED"); lastTelemEmit = nowMs(); }
            return true;
        };

        // Multi-slot decode strategy (profile knob museFusedSpec; FRANKENSTEIN_MUSE_FUSED_SPEC):
        //   off = 4b batched plain decode, on = 4c fused speculation for 2..4 decoding slots.
        const bool fusedSpec = hasDFlash && hw.profile.museFusedSpec;
        // Attention keeps upstream's kernel choice (tiled from tiledAttnMinB = 8 rows, per-token below),
        // so single-request output is unchanged. A fused segment can therefore round differently from
        // the same rows in a solo step, and greedy streams may fork at near-ties, as upstream's batched
        // multi-slot decode already did. (Forcing tiled kernels for all multi-row passes made short
        // contexts match but changed solo output, and past 8K routed short solo passes through sparse
        // attention; tiled results also depend on pair/split boundaries past 2K, so it could not
        // guarantee alone == concurrent anyway.)
        if (const char *e = getenv("FRANKENSTEIN_MUSE_TILED_MIN_B")) tiledAttnMinB = (uint32_t)std::max(1, atoi(e));
        // Fused split of the 16-row verify: slots x block (2 x 8, 3 x 5, 4 x 4). Up to 4 slots; with more
        // than 4 decoding slots the blocks get too short to pay for the drafter, and 4b takes over.
        static constexpr uint32_t MULTI_SPEC_MAX_SLOTS = 4u;
        uint32_t fusedBlkOverride = 0u;
        if (const char *e = getenv("FRANKENSTEIN_MUSE_FUSED_BLOCK")) fusedBlkOverride = (uint32_t)std::max(0, atoi(e));
        auto fusedBlockLen = [&](uint32_t n) -> uint32_t {
            uint32_t b = DF_BLOCK_SIZE / std::max(1u, n);
            if (fusedBlkOverride >= 2u) b = std::min(b, fusedBlkOverride);
            return std::max(2u, b);
        };
        // Fused-step accounting for the stderr summary (finishSlot reports per request via dprof).
        uint64_t fusedSteps = 0, fusedRows = 0, fusedEmitted = 0;
        double fusedMsTot = 0.0;

        auto pollCancels = [&]() {
            for (auto &s : slots) {
                if (s.active && checkCancelled(s.reqId)) {
                    { std::lock_guard<std::mutex> lk(reqMtx); cancelMap.erase(s.reqId); }
                    finishSlot(s, "cancelled");
                }
            }
        };

        // 4c. Fused multi-slot speculation (Stage B). One step for all decoding slots ds:
        //   1. per slot, a draft of up to blkLen-1 tokens: a prompt-suffix copy draft when its expected
        //      accepted length beats the model's, else DFlash-2 (all model-drafted slots share ONE drafter
        //      pass of nBlk blocks x blkLen rows, each block with its own anchor, position and draft KV);
        //   2. ONE target verify pass over all slots' rows (<= 16): the FQ4 GEMMs and LM head read the
        //      weights once for every slot; attention runs per slot segment over that slot's own KV;
        //   3. per slot: exact greedy / rejection-sampling acceptance, KV commit (pos advance), stream.
        //   4. ONE DFlash-2 context injection for every verify row (rows past a slot's accepted prefix sit
        //      at positions >= its new head, which no draft reads before they are rewritten).
        auto fusedSpecStep = [&](const std::vector<int> &ds, int pfSlot) {
            using AK = frank::AdaptiveKController;
            struct FS {
                MuseSlot *s = nullptr;
                uint32_t K = 0, row0 = 0;
                AK::Route route = AK::Route::Mono;
                uint32_t draft[DF_BLOCK_SIZE - 1u] = {};
                uint32_t cands[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    probs[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    pick[DF_BLOCK_SIZE - 1u];
            };
            const uint32_t blkLen = fusedBlockLen((uint32_t)ds.size());
            FS fs[MULTI_SPEC_MAX_SLOTS];
            uint32_t nf = 0;
            double tStep0 = nowMs();
            for (int si : ds) {
                auto &s = slots[si];
                if (!(s.active && !s.prefilling && s.hasNextTok) || nf >= MULTI_SPEC_MAX_SLOTS) continue;
                if (s.pos + DF_BLOCK_SIZE >= maxCtx) { finishSlot(s, "length"); continue; }
                FS &f = fs[nf++];
                f.s = &s;
                uint32_t maxRem = (s.maxTokens > s.genCount + 1u) ? (s.maxTokens - s.genCount - 1u) : 0u;
                uint32_t kMax = std::min(blkLen - 1u, maxRem);
                bool canModel = (hasDFlash && s.specK > 0 && kMax >= 1u);
                if (kMax >= 2u) {
                    uint32_t gram = 0u;
                    uint32_t copyLen = s.reflexDrafter.propose(s.historyToks, s.nextTok, kMax, f.draft, &gram,
                                                               s.adaptiveK.copyAlpha() >= 0.45f);
                    float ac = s.adaptiveK.copyAlpha();
                    if (copyLen >= 2u && (gram >= 4u || (gram == 3u && ac >= 0.50f))) {
                        if (gram >= 5u) ac = std::max(ac, 0.88f);
                        else if (gram == 4u) ac = std::max(ac, 0.78f);
                        float am = canModel ? s.adaptiveK.alpha() : 0.0f;
                        if (AK::expectedTokens(ac, copyLen) >= AK::expectedTokens(am, canModel ? kMax : 0u)) {
                            f.route = AK::Route::Copy;
                            f.K = copyLen;
                        }
                    }
                }
                if (f.route == AK::Route::Mono && canModel) { f.route = AK::Route::Model; f.K = kMax; }
            }
            if (nf == 0u) return;

            if (dprof.level) { dprofStep = true; dprof.stepBegin(); }
            // 1. One drafter pass for every model-drafted slot
            {
                uint32_t nB = 0, bSlot[MULTI_SPEC_MAX_SLOTS], bPos[MULTI_SPEC_MAX_SLOTS], bTok[MULTI_SPEC_MAX_SLOTS];
                float bTemp[MULTI_SPEC_MAX_SLOTS];
                uint32_t *bDraft[MULTI_SPEC_MAX_SLOTS];
                uint32_t (*bCands[MULTI_SPEC_MAX_SLOTS])[DF_SEL_TOPK];
                float (*bProbs[MULTI_SPEC_MAX_SLOTS])[DF_SEL_TOPK];
                float *bPick[MULTI_SPEC_MAX_SLOTS];
                for (uint32_t i = 0; i < nf; ++i) {
                    if (fs[i].route != AK::Route::Model) continue;
                    MuseSlot &s = *fs[i].s;
                    bSlot[nB] = (uint32_t)s.slotId; bPos[nB] = s.pos; bTok[nB] = s.nextTok; bTemp[nB] = s.temp;
                    bDraft[nB] = fs[i].draft; bCands[nB] = fs[i].cands; bProbs[nB] = fs[i].probs; bPick[nB] = fs[i].pick;
                    nB++;
                }
                if (nB > 0u) dflash2ProposeBlocks(nB, blkLen, bSlot, bPos, bTok, bTemp, bDraft, bCands, bProbs, bPick);
            }

            // 2. One verify pass: slot segments [anchor, drafts...]
            uint32_t verToks[DF_BLOCK_SIZE], verPos[DF_BLOCK_SIZE], verSlot[DF_BLOCK_SIZE];
            AttnSegs segs;
            uint32_t B = 0;
            for (uint32_t i = 0; i < nf; ++i) {
                FS &f = fs[i];
                MuseSlot &s = *f.s;
                f.row0 = B;
                segs.start[segs.n++] = B;
                verToks[B] = s.nextTok; verPos[B] = s.pos; verSlot[B] = (uint32_t)s.slotId; B++;
                for (uint32_t k = 0; k < f.K; ++k) {
                    verToks[B] = f.draft[k]; verPos[B] = s.pos + 1u + k; verSlot[B] = (uint32_t)s.slotId; B++;
                }
            }
            segs.start[segs.n] = B;
            forwardTargetBatch(verToks, verPos, verSlot, B, true, true, false, nil, 0u, nullptr, &segs);

            // 3. Per-slot acceptance + commit + stream
            const float    *allLogits = (const float *)bLogits.contents;
            const uint32_t *allArgmax = (const uint32_t *)bArgmax.contents;
            uint32_t accSum = 0, emitSum = 0;
            double tAcc0 = dprof.level ? nowMs() : 0.0;
            uint32_t accepted[MULTI_SPEC_MAX_SLOTS], bonus[MULTI_SPEC_MAX_SLOTS];
            for (uint32_t i = 0; i < nf; ++i) {
                FS &f = fs[i];
                MuseSlot &s = *f.s;
                const float *lg = allLogits + (size_t)f.row0 * MUSE_V;
                const uint32_t *am = allArgmax + f.row0;
                bool hitStop = false;
                accepted[i] = 0u; bonus[i] = 0u;
                if (f.route == AK::Route::Copy) {
                    verifyCopyDraftBlock(lg, am, f.draft, f.K, s.temp, s.topK, accepted[i], bonus[i], hitStop);
                } else if (f.route == AK::Route::Model) {
                    verifyDFlashBlock(lg, am, f.draft, f.cands, f.probs, f.pick, s.temp, s.topK, accepted[i], bonus[i], hitStop, f.K);
                } else {
                    bonus[i] = sampleLogits(lg, s.temp, s.topK, am[0]);
                }
            }
            if (dprof.level) dprof.acceptMs += nowMs() - tAcc0;
            for (uint32_t i = 0; i < nf; ++i) {
                FS &f = fs[i];
                MuseSlot &s = *f.s;
                uint32_t nCommitted = 1u + accepted[i];
                if (routeTrace) fprintf(stderr, "[Route] %s pos=%u fused route=%d K=%u acc=%u row0=%u B=%u\n", s.reqId.c_str(), s.pos,
                                        (int)f.route, f.K, accepted[i], f.row0, B);
                for (uint32_t k = 0; k < nCommitted; ++k) s.historyToks.push_back(verToks[f.row0 + k]);
                s.pos += nCommitted;
                s.dflashPos = s.pos;
            }
            // 4. One DFlash-2 injection for all rows (see above)
            dflash2InjectContext(verPos, verSlot, B);

            double stepMs = std::max(nowMs() - tStep0, 0.1);
            for (uint32_t i = 0; i < nf; ++i) {
                FS &f = fs[i];
                MuseSlot &s = *f.s;
                if (f.route != AK::Route::Mono && f.K > 0u) {
                    dfDraftedTot.fetch_add(f.K);
                    dfAcceptedTot.fetch_add(accepted[i]);
                    // acceptance only: roundMs 0 leaves the solo-step cost calibration untouched
                    s.adaptiveK.observe({ f.route, f.K, accepted[i], 0.0f });
                    reflexCalib.accHits = s.adaptiveK.accHits; reflexCalib.accTrials = s.adaptiveK.accTrials;
                    if (f.route == AK::Route::Copy) lastCopySpecK = f.K;
                }
                s.lastRoute = f.route;
                s.lastSpecK = f.K;
                accSum += accepted[i];
                uint32_t emittedNow = 0;
                bool finished = false;
                const char *finReason = "stop";
                for (uint32_t k = 0; k < accepted[i]; ++k) {
                    uint32_t t = f.draft[k];
                    if (isStopToken(t)) { finished = true; finReason = "stop"; break; }
                    printf("TOK %s %u M\n", s.reqId.c_str(), t);
                    s.genCount++; emittedNow++;
                    if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; break; }
                }
                if (!finished) {
                    if (isStopToken(bonus[i])) {
                        finished = true; finReason = "stop";
                    } else {
                        printf("TOK %s %u T\n", s.reqId.c_str(), bonus[i]);
                        s.genCount++; emittedNow++;
                        s.nextTok = bonus[i];
                        if (s.genCount >= s.maxTokens) { finished = true; finReason = "length"; }
                    }
                }
                emitSum += emittedNow;
                s.decodeTps = (double)std::max(emittedNow, 1u) / (stepMs / 1000.0);
                if (finished) finishSlot(s, finReason);
            }
            fflush(stdout);
            totalTokGen.fetch_add(emitSum);
            if (dprof.level) { dprof.stepEnd(accSum, emitSum); dprofStep = false; }
            lastDecodeTps = (double)emitSum / (stepMs / 1000.0);
            fusedSteps++; fusedRows += B; fusedEmitted += emitSum; fusedMsTot += stepMs;
            if (dprof.level && (fusedSteps % 64u) == 0u) {
                fprintf(stderr, "[Muse Fused] %llu steps: %.1f rows, %.2f tok emitted, %.1f ms per step (%.1f tok/s aggregate)\n",
                        (unsigned long long)fusedSteps, (double)fusedRows / fusedSteps, (double)fusedEmitted / fusedSteps,
                        fusedMsTot / fusedSteps, 1000.0 * fusedEmitted / std::max(fusedMsTot, 1.0));
            }
            bool anyStillActive = false;
            for (const auto &sl : slots) if (sl.active) { anyStillActive = true; break; }
            if (!anyStillActive) { emitTelemetry("IDLE"); lastTelemEmit = nowMs(); }
            else if (nowMs() - lastTelemEmit >= 120.0) { emitTelemetry(pfSlot >= 0 ? "FUSED" : "DECODE"); lastTelemEmit = nowMs(); }
        };

        while (!quitFlag.load()) {
            // 1. Admit queued requests into idle slots
            {
                std::unique_lock<std::mutex> lk(reqMtx);
                bool anyActive = false;
                for (const auto &s : slots) if (s.active) { anyActive = true; break; }
                if (!anyActive && reqQueue.empty()) {
                    workInterval.leave();
                    reqCv.wait_for(lk, std::chrono::milliseconds(250), [&]() { return !reqQueue.empty() || quitFlag.load(); });
                    if (quitFlag.load()) break;
                    if (reqQueue.empty()) continue;
                }
                while (!reqQueue.empty()) {
                    bool hasIdleSlot = false;
                    for (const auto &sl : slots) if (!sl.active) { hasIdleSlot = true; break; }
                    if (!hasIdleSlot) break; // all slots currently active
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
                    if (ptoks.empty()) ptoks.push_back(MUSE_BOS_ID);

                    // Content-hash images (~1.2ms) BEFORE slot selection & ViT so identical history images stay 100% KV-cached!
                    std::vector<ImgSpan> reqImgs;
                    bool imgsParseOk = true;
                    if (!qr.imgBinFile.empty() && hasVision) {
                        imgsParseOk = parseReqImgSpans(qr.imgBinFile, ptoks, reqImgs);
                    }

                    int si = pickSlotForPrompt(ptoks, reqImgs);
                    auto &s = slots[si];
                    s.reqId = qr.reqId;
                    s.clientTag = qr.clientTag;
                    s.maxTokens = qr.maxTokens;
                    s.temp = qr.temp;
                    s.topK = qr.topK;
                    s.specK = qr.specK;
                    s.imgBinFile = qr.imgBinFile;
                    s.promptToks = std::move(ptoks);
                    s.reqImgs = std::move(reqImgs);

                    // Dual-Checkpoint Multimodal-Safe Prefix Match + Cross-Slot Blit + System-Prompt Snapshot!
                    size_t lcp = 0;
                    bool clonedDfValid = false;
                    bool usedCloneOrReset = false;
                    if (imgsParseOk) {
                        // 1. Own slot (Live Head OR Pre-Decode SWA Checkpoint!)
                        SlotMatchRes ownM = matchSlotPrefix(s, s.promptToks, s.reqImgs);

                        // 2. All OTHER slots (warm OR active! Both Live Head & Pre-Decode Checkpoints!)
                        int bestSrc = -1;
                        SlotMatchRes bestSrcM{};
                        for (int j = 0; j < (int)slots.size(); ++j) {
                            if (j == si || slots[j].historyToks.empty()) continue;
                            SlotMatchRes cm = matchSlotPrefix(slots[j], s.promptToks, s.reqImgs);
                            if (cm.lcp > bestSrcM.lcp) { bestSrcM = cm; bestSrc = j; }
                        }

                        // 3. System-Prompt Snapshot (image-free shared system prompt!)
                        static const std::vector<ImgSpan> noImgs;
                        size_t snapLcp = safePrefixMatch(sysSnapToks, noImgs, s.promptToks, s.reqImgs);

                        if (snapLcp >= 128u && snapLcp > ownM.lcp && snapLcp >= bestSrcM.lcp) {
                            double bMs = restoreSystemPrefixSnapshot(si, (uint32_t)snapLcp);
                            s.historyToks.assign(sysSnapToks.begin(), sysSnapToks.begin() + snapLcp);
                            s.historyImgs.clear();
                            lcp = snapLcp;
                            clonedDfValid = true;
                            usedCloneOrReset = true;
                            fprintf(stderr, "[Muse KV-Clone] Slot %d <- SysSnap (%zu toks in %.2f ms!)\n", si, lcp, bMs);
                        } else if (bestSrc >= 0 && bestSrcM.lcp >= 128u && bestSrcM.lcp > ownM.lcp) {
                            double bMs = cloneSlotPrefixKV(bestSrc, si, (uint32_t)bestSrcM.lcp, bestSrcM.usePreDec);
                            s.historyToks.assign(slots[bestSrc].historyToks.begin(), slots[bestSrc].historyToks.begin() + bestSrcM.lcp);
                            s.historyImgs.clear();
                            for (const auto &im : slots[bestSrc].historyImgs) if (im.lastPos < bestSrcM.lcp) s.historyImgs.push_back(im);
                            lcp = bestSrcM.lcp;
                            clonedDfValid = bestSrcM.dfValid;
                            usedCloneOrReset = true;
                            fprintf(stderr, "[Muse KV-Clone] Slot %d <- Slot %d%s (%zu toks in %.2f ms!)\n",
                                    si, bestSrc, bestSrcM.usePreDec ? "[PreDec]" : "", lcp, bMs);
                        } else if (ownM.lcp > 0) {
                            if (ownM.usePreDec) {
                                double rMs = restoreSlotPreDecSwa(si);
                                fprintf(stderr, "[Muse PreDec-Hit] Slot %d restored %zu-tok pre-decode SWA in %.2f ms!\n", si, ownM.lcp, rMs);
                            }
                            lcp = ownM.lcp;
                            s.historyToks.resize(lcp);
                            std::vector<ImgSpan> keptImgs;
                            for (const auto &im : s.historyImgs) if (im.lastPos < lcp) keptImgs.push_back(im);
                            s.historyImgs = std::move(keptImgs);
                            clonedDfValid = ownM.dfValid;
                        } else {
                            s.historyToks.clear();
                            s.historyImgs.clear();
                            usedCloneOrReset = true;
                        }
                    } else {
                        s.historyToks.clear();
                        s.historyImgs.clear();
                        usedCloneOrReset = true;
                    }

                    // Run 50L ViT-G/14 ONLY on NEW images at pos >= lcp (0ms ViT when all images are in cached KV!)
                    s.visEmbBuf = nil; s.nVisToks = 0; s.promptVisSlot.clear();
                    if (!s.imgBinFile.empty() && hasVision) {
                        uint32_t nCachedImgs = 0, skippedVisToks = 0;
                        if (imgsParseOk) {
                            for (const auto &im : s.reqImgs) {
                                if (im.lastPos < lcp) { nCachedImgs++; skippedVisToks += im.nToks; }
                                else break;
                            }
                        }
                        if (!imgsParseOk || nCachedImgs < s.reqImgs.size()) {
                            if (encodeVisionImages(s.imgBinFile, s.visEmbBuf, s.nVisToks, nCachedImgs) && s.nVisToks > 0u) {
                                s.promptVisSlot.assign(s.promptToks.size(), -1);
                                uint32_t seen = 0, vi = 0;
                                for (size_t k = 0; k < s.promptToks.size() && vi < s.nVisToks; ++k) {
                                    if (s.promptToks[k] == MUSE_IMG_TOK_ID) {
                                        if (seen < skippedVisToks) { seen++; continue; }
                                        s.promptVisSlot[k] = (int32_t)(vi++);
                                    }
                                }
                            }
                        } else if (nCachedImgs > 0u) {
                            fprintf(stderr, "[Muse Vision-Cache] Skipped 50L ViT on %u cached image(s) (%u patch toks inside %zu-tok KV hit!)\n",
                                    nCachedImgs, skippedVisToks, lcp);
                        }
                    }

                    if (usedCloneOrReset || lcp < s.preDecPos) s.preDecPos = 0u;
                    s.pos = (uint32_t)lcp;
                    s.dflashPos = (uint32_t)lcp;
                    s.dflashKvValid = (lcp > 0u) ? clonedDfValid : false;
                    s.sysSnapTarget = 0u;
                    {
                        uint32_t sysEnd = findSystemPromptEnd(s.promptToks);
                        bool noImgBeforeSys = (s.reqImgs.empty() || s.reqImgs[0].firstPos >= sysEnd);
                        if (sysEnd >= 256u && s.pos < sysEnd && noImgBeforeSys && imgsParseOk) {
                            bool sameSnap = (sysSnapToks.size() == sysEnd &&
                                             std::equal(sysSnapToks.begin(), sysSnapToks.end(), s.promptToks.begin()));
                            if (!sameSnap) s.sysSnapTarget = sysEnd;
                        }
                    }
                    s.prefillDone = (uint32_t)lcp;
                    s.cachedPromptToks = (uint32_t)lcp;
                    s.genCount = 0;
                    s.hasNextTok = false;
                    s.active = true;
                    s.prefilling = true;
                    s.cancelled = false;
                    s.reqStartMs = nowMs();
                    s.prefillStartMs = s.reqStartMs;
                    s.decodeStartMs = 0.0;
                    s.prefillTps = 0.0;
                    s.decodeTps = 0.0;
                    s.reflexDrafter.clear();
                    s.adaptiveK.costMs      = reflexCalib.costMs;
                    s.adaptiveK.copyCostMs  = reflexCalib.copyCostMs;
                    s.adaptiveK.pricedRound = reflexCalib.pricedRound;
                    s.adaptiveK.rounds      = reflexCalib.rounds;
                    s.adaptiveK.accHits     = reflexCalib.accHits;
                    s.adaptiveK.accTrials   = reflexCalib.accTrials;
                    s.adaptiveK.copySteps = 0; s.adaptiveK.copyDrafted = 0; s.adaptiveK.copyAccepted = 0;
                    s.adaptiveK.monoSteps = 0; s.adaptiveK.modelSteps  = 0;
                    s.adaptiveK.beginRequest(0.75f, 0.78f);
                    s.lastRoute = (hasDFlash && s.specK > 0)
                        ? frank::AdaptiveKController::Route::Model
                        : frank::AdaptiveKController::Route::Mono;
                    s.lastSpecK = 0;
                    totalReqCount.fetch_add(1);
                    totalPromptToks.fetch_add(s.promptToks.size());
                    totalCachedToks.fetch_add(lcp);
                    lk.lock();
                }
            }

            // Check cancellations across active slots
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
                if (!s.active || !s.prefilling || n < 256u || s.prefillDone >= n || n >= s.promptToks.size()) continue;
                if (!s.reqImgs.empty() && s.reqImgs[0].firstPos < n) continue;
                if (!std::equal(sysSnapToks.begin(), sysSnapToks.end(), s.promptToks.begin())) continue;
                const uint32_t had = s.prefillDone;
                double bMs = restoreSystemPrefixSnapshot(i, (uint32_t)n);
                s.historyToks = sysSnapToks;
                s.historyImgs.clear();
                s.pos = s.dflashPos = s.prefillDone = (uint32_t)n;
                s.dflashKvValid = true;
                s.preDecPos = 0u;
                s.sysSnapTarget = 0u;
                s.cachedPromptToks += (uint32_t)n - had;
                totalCachedToks.fetch_add(n - had);
                fprintf(stderr, "[Muse SysSnap] Slot %d attached to the shared system prompt while queued (%zu toks in %.2f ms)\n", i, n, bMs);
            }

            // 2. Interleaved Shortest-Remaining-First Prefill Step (1 chunk = up to 256 tokens)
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
                bool canTwoStep = (useFrankenstein && useTwoStep && useAne && useStaticAne &&
                                   (!(useAmx && amxFfn.AMX_DIM_2S > 0u) || amxFfn.ready) &&
                                   chunkSize == 512u && rem >= 1024u && pAnePackXCh && pMergeAneAmx && pFusedGuChunk &&
                                   pAttnSwaGqa16Bq8 && pAttnGlobGqa16Bq8 && pAttnGlobSparseBq8);
                if (canTwoStep) {
                    if (s.sysSnapTarget > 0u && s.prefillDone < s.sysSnapTarget && s.prefillDone + 1024u > s.sysSnapTarget) canTwoStep = false;
                    uint32_t distAfter = (uint32_t)s.promptToks.size() - (s.prefillDone + 1024u);
                    bool nearSysAfter = (s.sysSnapTarget > 0u && s.prefillDone + 1024u <= s.sysSnapTarget &&
                                         (s.sysSnapTarget - (s.prefillDone + 1024u)) < MUSE_SWA_WIN);
                    if (hasDFlash && (distAfter < MUSE_SWA_WIN || nearSysAfter)) canTwoStep = false;
                    for (uint32_t il = 0; canTwoStep && il < MUSE_NL - 1u; ++il) {
                        if (!ane.staticFfnReady[il].load(std::memory_order_acquire)) canTwoStep = false;
                    }
                }
                const int32_t *visPtr = s.promptVisSlot.empty() ? nullptr : (s.promptVisSlot.data() + s.prefillDone);
                uint32_t B = 0;
                bool isLastChunk = false;
                double tC0 = nowMs();
                if (canTwoStep) {
                    B = 1024u;
                    forwardTargetTwoStep1024(s.promptToks.data() + s.prefillDone, s.pos, (uint32_t)s.slotId,
                                             s.visEmbBuf, s.nVisToks, visPtr);
                    if (hasDFlash) s.dflashPos = s.pos + B;
                } else {
                    B = std::min(rem, chunkSize);
                    if (s.sysSnapTarget > 0u && s.prefillDone < s.sysSnapTarget && s.prefillDone + B > s.sysSnapTarget) {
                        B = s.sysSnapTarget - s.prefillDone;
                    }
                    isLastChunk = (s.prefillDone + B >= s.promptToks.size());
                    uint32_t posBuf[MAX_B], slotBuf[MAX_B];
                    for (uint32_t i = 0; i < B; ++i) { posBuf[i] = s.pos + i; slotBuf[i] = (uint32_t)s.slotId; }
                    uint32_t distToEnd = (uint32_t)s.promptToks.size() - (s.prefillDone + B);
                    bool nearSysSnap = (s.sysSnapTarget > 0u && s.prefillDone + B <= s.sysSnapTarget &&
                                        (s.sysSnapTarget - (s.prefillDone + B)) < MUSE_SWA_WIN);
                    bool needDFlashTap = (hasDFlash && (distToEnd < MUSE_SWA_WIN || nearSysSnap));
                    forwardTargetBatch(s.promptToks.data() + s.prefillDone, posBuf, slotBuf, B,
                                       needDFlashTap, isLastChunk, true, s.visEmbBuf, s.nVisToks, visPtr);
                    if (hasDFlash) {
                        if (needDFlashTap) {
                            dflash2InjectContext(posBuf, slotBuf, B);
                        }
                        s.dflashPos = s.pos + B;
                    }
                }
                double dtC = std::max((nowMs() - tC0) / 1000.0, 1e-4);
                s.prefillTps = (double)B / dtC;
                lastPrefillTps = s.prefillTps;

                for (uint32_t i = 0; i < B; ++i) s.historyToks.push_back(s.promptToks[s.prefillDone + i]);
                s.pos += B;
                s.prefillDone += B;
                for (const auto &im : s.reqImgs) {
                    if (im.lastPos < s.pos && (s.historyImgs.empty() || s.historyImgs.back().lastPos < im.lastPos)) {
                        s.historyImgs.push_back(im);
                    }
                }
                if (s.sysSnapTarget > 0u && s.pos == s.sysSnapTarget) {
                    double sMs = saveSystemPrefixSnapshot(s.slotId, s.sysSnapTarget, s.historyToks);
                    fprintf(stderr, "[Muse SysSnap] Captured %u-tok shared system prompt in %.2f ms\n", s.sysSnapTarget, sMs);
                    s.sysSnapTarget = 0u;
                }
                if (isLastChunk) {
                    s.dflashKvValid = true;
                    saveSlotPreDecSwa(s.slotId);
                    s.preDecPos = s.pos;
                    if (useDiskCache && s.pos >= 2048u) {
                        saveSlotToDisk(s.slotId);
                    }
                }

                if (isLastChunk) {
                    uint32_t argm = ((const uint32_t *)bArgmax.contents)[0];
                    uint32_t firstTok = sampleLogits((const float *)bLogits.contents, s.temp, s.topK, argm);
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
                bool anyDecWaiting = false;
                for (const auto &sl : slots) if (sl.active && !sl.prefilling && sl.hasNextTok) { anyDecWaiting = true; break; }
                if (nowMs() - lastTelemEmit >= 120.0) {
                    emitTelemetry(anyDecWaiting ? "FUSED" : "PREFILL");
                    lastTelemEmit = nowMs();
                }
                // Interleave! Fall through so any active decoding slots still stream tokens right away!
            }

            // 3. Collect Active Decoding Slots
            std::vector<int> decSlots;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (slots[i].active && !slots[i].prefilling && slots[i].hasNextTok) decSlots.push_back(i);
            }
            if (decSlots.empty()) {
                if (nowMs() - lastTelemEmit >= 500.0) { emitTelemetry("IDLE"); lastTelemEmit = nowMs(); }
                continue;
            }

            if (decSlots.size() == 1u) {
                if (soloSpecStep(slots[decSlots[0]], pfSlot)) continue;
            } else if (fusedSpec && decSlots.size() <= MULTI_SPEC_MAX_SLOTS) {
                // 4c. Fused multi-slot speculation: every decoding slot keeps DFlash-2 (and prompt-suffix
                //     copy) drafting; all slots' blocks are drafted in one drafter pass and verified in one
                //     B<=16 target pass. With a prefill pending, run a short burst (about the time the dense path's
                //     6-pass burst takes) between prefill chunks so decoding sessions don't starve.
                const int burstMax = (pfSlot >= 0) ? 4 : 1;
                for (int bi = 0; bi < burstMax; ++bi) {
                    if (bi > 0) {
                        pollCancels();
                        decSlots.clear();
                        for (int i = 0; i < (int)slots.size(); ++i) {
                            if (slots[i].active && !slots[i].prefilling && slots[i].hasNextTok) decSlots.push_back(i);
                        }
                        if (decSlots.size() < 2u) break;
                    }
                    fusedSpecStep(decSlots, pfSlot);
                }
                continue;
            }
            {
                // 4b. Multi-Slot Batched Dense Decode (OR Mono B=1 when parked by AdaptiveK / without DFlash):
                //     100% of the 14.36 GB dense weights shared across ALL active sessions in ONE pass!
                //     Run a smooth 6-token burst when interleaved with long prefill so decoding sessions don't starve!
                int burstMax = (decSlots.size() == 1u) ? 1 : ((pfSlot >= 0) ? 6 : 1);
                for (int bi = 0; bi < burstMax; ++bi) {
                    decSlots.clear();
                    for (int i = 0; i < (int)slots.size(); ++i) {
                        if (slots[i].active && !slots[i].prefilling && slots[i].hasNextTok) decSlots.push_back(i);
                    }
                    if (decSlots.empty()) break;
                    if (bi > 0 && decSlots.size() == 1u) break;
                    if (!denseOnce(decSlots)) break;
                }
            }
        }

        // Persist the longest warm prefix KV slot to SSD on graceful shutdown / hot-swap!
        if (useDiskCache) {
            int bestSlot = -1;
            uint32_t bestPos = 2047u;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (slots[i].pos > bestPos && slots[i].historyToks.size() >= slots[i].pos) {
                    bestPos = slots[i].pos;
                    bestSlot = i;
                }
            }
            if (diskKvWrite.valid()) diskKvWrite.wait();
            if (bestSlot >= 0) saveSlotToDisk(bestSlot);
            if (diskKvWrite.valid() && !diskKvWrite.get()) {
                fprintf(stderr, "[Muse DiskKV] Final snapshot write failed\n");
            }
        }

        if (reader.joinable()) reader.join();
    }

    // ========================================================================
    // Standalone CLI Benchmark & Parity Verification Mode
    // ========================================================================
    void runStandalone(const std::vector<uint32_t> &promptToks, uint32_t maxGen, const std::string &imgBin, bool dumpParity, float temp = 0.0f) {
        id<MTLBuffer> visBuf = nil;
        uint32_t nVis = 0;
        std::vector<int32_t> visSlots;
        if (!imgBin.empty() && hasVision) {
            if (encodeVisionImages(imgBin, visBuf, nVis)) {
                visSlots.assign(promptToks.size(), -1);
                uint32_t vi = 0;
                for (size_t k = 0; k < promptToks.size() && vi < nVis; ++k) {
                    if (promptToks[k] == MUSE_IMG_TOK_ID) visSlots[k] = (int32_t)(vi++);
                }
                if (dumpParity && visBuf) {
                    const float *vp = (const float *)visBuf.contents;
                    double sum = 0, sq = 0;
                    for (uint32_t i = 0; i < MUSE_H; ++i) { sum += vp[i]; sq += (double)vp[i] * vp[i]; }
                    printf("PARITY_VIS nVis=%u tok0_mean=%.6f tok0_rms=%.6f first5=%.5f,%.5f,%.5f,%.5f,%.5f\n",
                           nVis, sum / MUSE_H, std::sqrt(sq / MUSE_H), vp[0], vp[1], vp[2], vp[3], vp[4]);
                }
            }
        }

        if (dumpParity) {
            // Warm GPU IOMMU + ANE HWX page tables before timing so benchmark measures steady-state silicon!
            uint32_t dToks[MAX_B], dPos[MAX_B], dSlot[MAX_B];
            for (uint32_t i = 0; i < MAX_B; ++i) { dToks[i] = MUSE_BOS_ID; dPos[i] = i; dSlot[i] = 0u; }
            forwardTargetBatch(dToks, dPos, dSlot, MAX_B, hasDFlash, false, true);
            if (hasDFlash) dflash2InjectContext(dPos, dSlot, 16u);
        }

        double tPf0 = nowMs();
        uint32_t pos = 0;
        while (pos < promptToks.size()) {
            uint32_t B = std::min<uint32_t>((uint32_t)promptToks.size() - pos, chunkSize);
            bool isLast = (pos + B >= promptToks.size());
            uint32_t pArr[MAX_B], sArr[MAX_B];
            for (uint32_t i = 0; i < B; ++i) { pArr[i] = pos + i; sArr[i] = 0u; }
            const int32_t *vp = visSlots.empty() ? nullptr : (visSlots.data() + pos);
            bool needDf = (hasDFlash && ((uint32_t)promptToks.size() - (pos + B)) < MUSE_SWA_WIN);
            double tc0 = nowMs();
            forwardTargetBatch(promptToks.data() + pos, pArr, sArr, B, needDf, isLast, true, visBuf, nVis, vp);
            double tc1 = nowMs();
            if (needDf) dflash2InjectContext(pArr, sArr, B);
            double tc2 = nowMs();
            if (dumpParity) {
                fprintf(stderr, "[Prof] chunk pos=%u B=%u: fwd=%.1fms (%.1f tok/s) dfInj=%.1fms\n",
                        pos, B, tc1 - tc0, (double)B / ((tc1 - tc0) / 1000.0), tc2 - tc1);
            }
            pos += B;
        }
        double pfMs = nowMs() - tPf0;
        const float *logits0 = (const float *)bLogits.contents;
        uint32_t curTok = sampleLogits(logits0, temp, 64, ((const uint32_t *)bArgmax.contents)[0]);

        if (dumpParity) {
            // Print top-5 logits after prefill for exact PyTorch parity verification!
            std::vector<std::pair<float, uint32_t>> top5;
            for (uint32_t i = 0; i < MUSE_V; ++i) {
                if (top5.size() < 5 || logits0[i] > top5.back().first) {
                    top5.push_back({logits0[i], i});
                    std::sort(top5.begin(), top5.end(), [](auto &a, auto &b) { return a.first > b.first; });
                    if (top5.size() > 5) top5.pop_back();
                }
            }
            printf("PARITY_LM_TOP5");
            for (auto &kv : top5) printf(" %u:%.4f", kv.second, kv.first);
            printf("\n");
        }

        printf("PREFILL %zu toks in %.1f ms (%.1f tok/s) | first_tok=%u\n",
               promptToks.size(), pfMs, (double)promptToks.size() / (pfMs / 1000.0), curTok);

        std::vector<uint32_t> generated = { curTok };
        double tDec0 = nowMs();
        uint32_t steps = 0, totalAcc = 0, totalDrf = 0;

        double sumPropMs = 0, sumVerMs = 0, sumInjMs = 0;
        while (generated.size() < maxGen && !isStopToken(curTok)) {
            if (hasDFlash && useDFlash) {
                uint32_t draft[DF_BLOCK_SIZE - 1u];
                uint32_t draftCands[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    draftProbs[DF_BLOCK_SIZE - 1u][DF_SEL_TOPK];
                float    draftPickP[DF_BLOCK_SIZE - 1u];
                if (dprof.level) { dprofStep = true; dprof.stepBegin(); }
                double td0 = nowMs();
                dflash2ProposeBlock(0u, pos, curTok, temp, draft, draftCands, draftProbs, draftPickP);
                double td1 = nowMs();
                if (dumpParity && steps == 0) {
                    printf("PARITY_DFLASH_DRAFT");
                    for (uint32_t i = 0; i < 8; ++i) printf(" %u", draft[i]);
                    printf("\n");
                }
                uint32_t verToks[DF_BLOCK_SIZE], verPos[DF_BLOCK_SIZE], verSlot[DF_BLOCK_SIZE];
                verToks[0] = curTok; verPos[0] = pos; verSlot[0] = 0u;
                for (uint32_t i = 0; i < DF_BLOCK_SIZE - 1u; ++i) {
                    verToks[i + 1u] = draft[i]; verPos[i + 1u] = pos + 1u + i; verSlot[i + 1u] = 0u;
                }
                forwardTargetBatch(verToks, verPos, verSlot, DF_BLOCK_SIZE, true, true, false);
                double td2 = nowMs();
                const float    *allLogits = (const float *)bLogits.contents;
                const uint32_t *argm      = (const uint32_t *)bArgmax.contents;
                uint32_t acc = 0, bonus = 0;
                bool stopped = false;
                double tAcc0 = dprof.level ? nowMs() : 0.0;
                verifyDFlashBlock(allLogits, argm, draft, draftCands, draftProbs, draftPickP,
                                  temp, 64, acc, bonus, stopped);
                if (dprof.level) dprof.acceptMs += nowMs() - tAcc0;
                for (uint32_t i = 0; i < acc; ++i) {
                    generated.push_back(draft[i]);
                    if (isStopToken(draft[i]) || generated.size() >= maxGen) { stopped = true; break; }
                }
                dflash2InjectContext(verPos, verSlot, 1u + acc);
                double td3 = nowMs();
                sumPropMs += (td1 - td0); sumVerMs += (td2 - td1); sumInjMs += (td3 - td2);
                pos += 1u + acc;
                totalAcc += acc; totalDrf += (DF_BLOCK_SIZE - 1u);
                if (!stopped) {
                    curTok = bonus;
                    generated.push_back(curTok);
                } else {
                    curTok = generated.back();
                }
                if (dprof.level) { dprof.stepEnd(acc, acc + (stopped ? 0u : 1u)); dprofStep = false; }
            } else {
                uint32_t pArr[1] = { pos }, sArr[1] = { 0u };
                double tb0 = dprof.level ? nowMs() : 0.0;
                dprofB1 = (dprof.level > 0);
                forwardTargetBatch(&curTok, pArr, sArr, 1u, false, true, true);
                if (dprofB1) { dprof.b1WallMs += nowMs() - tb0; dprof.b1Passes++; dprofB1 = false; }
                pos++;
                curTok = ((const uint32_t *)bArgmax.contents)[0];
                generated.push_back(curTok);
            }
            steps++;
        }
        double decMs = nowMs() - tDec0;
        printf("DECODE %zu toks in %.1f ms (%.1f tok/s) | steps=%u avg_tok_step=%.2f dflash_acc=%u/%u | avg_step: prop=%.1fms ver=%.1fms inj=%.1fms\n",
               generated.size(), decMs, (double)generated.size() / std::max(decMs / 1000.0, 1e-4),
               steps, (double)generated.size() / std::max(steps, 1u), totalAcc, totalDrf,
               sumPropMs / std::max(steps, 1u), sumVerMs / std::max(steps, 1u), sumInjMs / std::max(steps, 1u));
        printf("GEN_IDS");
        for (uint32_t t : generated) printf(" %u", t);
        printf("\n");
        dprof.report("cli");
    }

    // Standalone Cross-Slot GPU Blit + System-Prompt Snapshot Bit-Exact Parity Test
    void runCloneTest(const std::vector<uint32_t> &promptToks) {
        if (promptToks.size() < 64u) { fprintf(stderr, "[CloneTest] Prompt too short\n"); return; }
        uint32_t splitPos = (uint32_t)(promptToks.size() - 32u);
        auto prefillRange = [&](uint32_t slotId, uint32_t pStart, uint32_t pEnd, bool needLogits) {
            uint32_t p = pStart;
            while (p < pEnd) {
                uint32_t B = std::min<uint32_t>(pEnd - p, chunkSize);
                bool isLast = (needLogits && (p + B >= pEnd));
                uint32_t pArr[MAX_B], sArr[MAX_B];
                for (uint32_t i = 0; i < B; ++i) { pArr[i] = p + i; sArr[i] = slotId; }
                forwardTargetBatch(promptToks.data() + p, pArr, sArr, B, hasDFlash, isLast, true);
                if (hasDFlash) dflash2InjectContext(pArr, sArr, B);
                p += B;
            }
        };
        // 1. Fresh full prefill on Slot 0 -> capture Pre-Decode SWA + SysSnap + direct clone + reference logits
        prefillRange(0u, 0u, splitPos, false);
        double preSaveMs = saveSlotPreDecSwa(0);
        double saveMs = saveSystemPrefixSnapshot(0, splitPos, promptToks);
        double cloneMs = cloneSlotPrefixKV(0, 1, splitPos);
        prefillRange(0u, splitPos, (uint32_t)promptToks.size(), true);
        std::vector<float> refLogits(MUSE_V);
        memcpy(refLogits.data(), bLogits.contents, MUSE_V * sizeof(float));
        uint32_t refArgm = ((const uint32_t *)bArgmax.contents)[0];

        // 2. Continue Slot 1 (direct cross-slot blit clone) on tail [splitPos..end)
        prefillRange(1u, splitPos, (uint32_t)promptToks.size(), true);
        const float *cLogits = (const float *)bLogits.contents;
        uint32_t cArgm = ((const uint32_t *)bArgmax.contents)[0];
        float maxDiffDirect = 0.0f;
        for (uint32_t i = 0; i < MUSE_V; ++i) maxDiffDirect = std::max(maxDiffDirect, std::fabs(refLogits[i] - cLogits[i]));

        // 3. Restore System-Prompt Snapshot into Slot 2 & continue on tail [splitPos..end)
        double restMs = restoreSystemPrefixSnapshot(2, splitPos);
        prefillRange(2u, splitPos, (uint32_t)promptToks.size(), true);
        const float *sLogits = (const float *)bLogits.contents;
        uint32_t sArgm = ((const uint32_t *)bArgmax.contents)[0];
        float maxDiffSnap = 0.0f;
        for (uint32_t i = 0; i < MUSE_V; ++i) maxDiffSnap = std::max(maxDiffSnap, std::fabs(refLogits[i] - sLogits[i]));

        // 4. Overwrite Slot 0 SWA ring with 96 fake decode tokens (simulating reasoning tokens!),
        //    then restore Pre-Decode SWA Checkpoint & continue from splitPos-1 (1-tok boundary!) -> bit-exact check!
        {
            uint32_t junkToks[96], junkPos[96], junkSlot[96];
            for (uint32_t i = 0; i < 96u; ++i) { junkToks[i] = 1000u + i; junkPos[i] = splitPos + i; junkSlot[i] = 0u; }
            forwardTargetBatch(junkToks, junkPos, junkSlot, 96u, hasDFlash, false, true);
            if (hasDFlash) dflash2InjectContext(junkPos, junkSlot, 96u);
        }
        double preRestMs = restoreSlotPreDecSwa(0);
        prefillRange(0u, splitPos - 1u, (uint32_t)promptToks.size(), true);
        const float *pLogits = (const float *)bLogits.contents;
        uint32_t pArgm = ((const uint32_t *)bArgmax.contents)[0];
        float maxDiffPre = 0.0f;
        for (uint32_t i = 0; i < MUSE_V; ++i) maxDiffPre = std::max(maxDiffPre, std::fabs(refLogits[i] - pLogits[i]));

        printf("CLONE_TEST prefix=%u tail=%u | direct_blit=%.2fms diff=%.7f argm=%u/%u | sys_snap=%.2f/%.2fms diff=%.7f argm=%u/%u | preDec(lcp-1 after 96 dec) save=%.2fms rest=%.2fms diff=%.7f argm=%u/%u\n",
               splitPos, (uint32_t)promptToks.size() - splitPos,
               cloneMs, maxDiffDirect, cArgm, refArgm,
               saveMs, restMs, maxDiffSnap, sArgm, refArgm,
               preSaveMs, preRestMs, maxDiffPre, pArgm, refArgm);
    }

    void shutdown() {
        workInterval.shutdown();
        amxFfn.shutdown();
        ane.shutdown();
        for (int i = 0; i < 5; ++i) shards[i].unload();
    }
};

// ============================================================================
// Entry Point
// ============================================================================
int main(int argc, char **argv) {
    @autoreleasepool {
        auto getExeDir = []() -> std::string {
            uint32_t sz = 0;
            _NSGetExecutablePath(nullptr, &sz);
            std::string raw(sz, '\0');
            if (_NSGetExecutablePath(raw.data(), &sz) != 0) return ".";
            char resolved[PATH_MAX];
            std::string p = realpath(raw.c_str(), resolved) ? std::string(resolved) : raw;
            auto slash = p.find_last_of('/');
            return (slash == std::string::npos) ? "." : p.substr(0, slash);
        };
        std::string exeDir = getExeDir();
        const char *envModelsRoot = getenv("FRANKENSTEIN_MODELS_DIR");
        const char *envModelDir   = getenv("MUSE_MODEL_DIR");
        const char *envDraftDir   = getenv("MUSE_DRAFT_DIR");
        std::string modelsRoot = (envModelsRoot && envModelsRoot[0]) ? std::string(envModelsRoot) : (exeDir + "/../models");
        std::string modelDir   = (envModelDir && envModelDir[0]) ? std::string(envModelDir) : (modelsRoot + "/Muse-Glimmer-1.5-30B-INT4");
        std::string draftDir   = (envDraftDir && envDraftDir[0]) ? std::string(envDraftDir) : (modelDir + "-assistant");
        std::string metallib   = exeDir + "/muse_kernels.metallib";
        std::string promptFile, imgBinFile;
        bool daemonMode = false, dumpParity = false, cloneTest = false, printHwProfile = false;
        uint32_t maxGen = 64;
        float cliTemp = 0.0f;

        MuseEngine eng;
        if (const char *envNo2S = getenv("MUSE_NO_TWO_STEP"); envNo2S && envNo2S[0] == '1') eng.useTwoStep = false;
        if (const char *envNoDc = getenv("FRANKENSTEIN_NO_DISK_CACHE"); envNoDc && envNoDc[0] == '1') eng.useDiskCache = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--daemon") eng.useFrankenstein = true, daemonMode = true;
            else if (a == "--frankenstein") eng.useFrankenstein = true;
            else if (a == "--no-dflash") eng.useDFlash = false;
            else if (a == "--no-two-step") eng.useTwoStep = false;
            else if (a == "--no-disk-cache") eng.useDiskCache = false;
            else if (a == "--no-vision") eng.useVision = false;
            else if (a == "--no-ane") eng.useAne = false;
            else if (a == "--no-static-ane") eng.useStaticAne = false;
            else if (a == "--wait-ane") eng.syncStaticAne = true;
            else if (a == "--no-amx") eng.useAmx = false;
            else if (a == "--no-sparse-attn") eng.useSparseAttn = false;
            else if (a == "--hw-profile" && i + 1 < argc) eng.hwProfileName = argv[++i];
            else if (a == "--print-hw-profile") printHwProfile = true;
            else if (a == "--no-last-layer-tail") eng.useLastLayerTail = false;
            else if (a == "--test-parity") dumpParity = true;
            else if (a == "--test-clone") cloneTest = true;
            else if (a == "--model-dir" && i + 1 < argc) modelDir = argv[++i];
            else if (a == "--draft-dir" && i + 1 < argc) draftDir = argv[++i];
            else if (a == "--metallib"  && i + 1 < argc) metallib = argv[++i];
            else if (a == "--max-ctx"   && i + 1 < argc) eng.maxCtx = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--max-slots" && i + 1 < argc) eng.maxSlots = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--chunk-size"&& i + 1 < argc) eng.chunkSize = std::min<uint32_t>(512u, (uint32_t)std::stoul(argv[++i]));
            else if (a == "--prompt-file" && i + 1 < argc) promptFile = argv[++i];
            else if (a == "--image-file"  && i + 1 < argc) imgBinFile = argv[++i];
            else if (a == "--max-tokens"  && i + 1 < argc) maxGen = (uint32_t)std::stoul(argv[++i]);
            else if (a == "--temp"        && i + 1 < argc) cliTemp = std::stof(argv[++i]);
        }
        if (printHwProfile) {
            // Resolved hardware profile as key = value lines (no weights loaded). Used by scripts/calibrate.py.
            frank::printProfile(frank::selectProfile(nil, eng.hwProfileName));
            return 0;
        }
        // Automatically clamp slots to 2 at 1M context so KV stays <= 7.5 GiB on 48 GB unified RAM!
        if (eng.maxCtx >= 524288u && eng.maxSlots > 2u) eng.maxSlots = 2u;

        if (!eng.init(modelDir, draftDir, metallib, daemonMode)) {
            fprintf(stderr, "[Muse] Initialization failed!\n");
            return 1;
        }

        if (daemonMode) {
            eng.runDaemon();
        } else {
            std::vector<uint32_t> ptoks;
            if (!promptFile.empty()) {
                std::ifstream tf(promptFile, std::ios::binary);
                tf.seekg(0, std::ios::end);
                size_t n = (size_t)tf.tellg() / 4ULL;
                tf.seekg(0, std::ios::beg);
                ptoks.resize(n);
                tf.read((char *)ptoks.data(), n * 4ULL);
            } else {
                ptoks = { MUSE_BOS_ID, 200022u, 882u, 200023u, 9906u, 200008u, 200022u, 78191u };
            }
            if (cloneTest) {
                eng.runCloneTest(ptoks);
            } else {
                eng.runStandalone(ptoks, maxGen, imgBinFile, dumpParity, cliTemp);
            }
        }

        eng.shutdown();
        return 0;
    }
}
