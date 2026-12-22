#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

constant float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant half E2M1_H[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// Hardware TMU 1D Texture Dequantizer is optimal for B=4 (1 TMU op feeds 8 half4 FMAs -> -10..27% faster!),
// while B=1 / single-token kernels use constant-register E2M1_LUT[16] to avoid 32-way divergent TMU bank stalls!
inline float mxfp4_block_dot_f4(uint4 pack, device const float4* xb) {
    uint ws[4] = { pack.x, pack.y, pack.z, pack.w };
    float blk = 0.0f;
    for (int i = 0; i < 4; ++i) {
        uint w = ws[i];
        blk += dot(float4(E2M1_LUT[w & 15u], E2M1_LUT[(w >> 4) & 15u], E2M1_LUT[(w >> 8) & 15u], E2M1_LUT[(w >> 12) & 15u]), xb[i * 2 + 0])
             + dot(float4(E2M1_LUT[(w >> 16) & 15u], E2M1_LUT[(w >> 20) & 15u], E2M1_LUT[(w >> 24) & 15u], E2M1_LUT[(w >> 28) & 15u]), xb[i * 2 + 1]);
    }
    return blk;
}

inline float q4_block_dot_f4(uint4 pack, device const float4* xb) {
    uint ws[4] = { pack.x, pack.y, pack.z, pack.w };
    float blk = 0.0f;
    for (int i = 0; i < 4; ++i) {
        uint w = ws[i];
        float4 w0 = float4(int(w & 15u) - 8, int((w >> 4) & 15u) - 8, int((w >> 8) & 15u) - 8, int((w >> 12) & 15u) - 8);
        float4 w1 = float4(int((w >> 16) & 15u) - 8, int((w >> 20) & 15u) - 8, int((w >> 24) & 15u) - 8, int((w >> 28) & 15u) - 8);
        blk += dot(w0, xb[i * 2 + 0]) + dot(w1, xb[i * 2 + 1]);
    }
    return blk;
}

// ============================================================================
// Qwen4-35B-A3B-MXFP4xFP8 Hand-Tuned Apple Silicon Metal Kernels
// - Direct OCP MXFP4 (FP4 E2M1 + uint8 E8M0 scale/32) on zero-copy safetensors
// - Arbitrary-alignment safe via packed_uint4 / packed_ushort4
// - 4-stream Hyper-Connections, PLE dilated conv1d, Gated DeltaNet, QSA, Fused Top-8 MoE
// ============================================================================

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float e8m0_to_f32(uchar s) {
    // 2^(s - 127); exact IEEE bit-shift for 1..254, subnormal 2^-127 for 0
    return (s == 0u) ? 5.877471754e-39f : as_type<float>(uint(s) << 23u);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ============================================================================
// 1. Embedding lookup + repeat 4x into hyper-connection stream [4, 2048]
// ============================================================================
kernel void k_embed_repeat4(device const uchar* shard      [[buffer(0)]],
                            device float* hyperOut         [[buffer(1)]],
                            constant ulong& embedByteOff   [[buffer(2)]],
                            constant uint& tokenId         [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= 2048u) return;
    device const ushort* row = (device const ushort*)(shard + embedByteOff + (ulong)tokenId * 4096ul);
    float v = bf16_to_f32(row[gid]);
    hyperOut[0u * 2048u + gid] = v;
    hyperOut[1u * 2048u + gid] = v;
    hyperOut[2u * 2048u + gid] = v;
    hyperOut[3u * 2048u + gid] = v;
}

// ============================================================================
// 2. Group-wise RMSNorm: x[G * D] -> y[G * D], weight is BF16, zero-centered (1 + w)
//    Dispatch: G threadgroups x 256 threads (D = 2048 -> 8 elements/thread)
// ============================================================================
kernel void k_group_rmsnorm(device const float* X        [[buffer(0)]],
                            device const uchar* shard    [[buffer(1)]],
                            device float* Y              [[buffer(2)]],
                            constant ulong& wByteOff     [[buffer(3)]],
                            constant uint& groupSize     [[buffer(4)]],
                            constant float& eps          [[buffer(5)]],
                            uint tid  [[thread_position_in_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem[8];
    uint base = tgid * groupSize;
    float sumSq = 0.0f;
    for (uint i = tid; i < groupSize; i += 256u) {
        float v = X[base + i];
        sumSq += v * v;
    }
    float sgSum = simd_sum(sumSq);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
        smem[0] = rsqrt(tot / float(groupSize) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = smem[0];
    device const ushort* W = (device const ushort*)(shard + wByteOff);
    for (uint i = tid; i < groupSize; i += 256u) {
        float w = 1.0f + bf16_to_f32(W[base + i]);
        Y[base + i] = X[base + i] * invRms * w;
    }
}

// ============================================================================
// 3. High-bandwidth BF16 GEMV (360+ GB/s): Y[M] = W_bf16[M, K] * X[K]
//    mode: 0 = raw, 1 = silu(y / 4.0) [HC down], 2 = 2.0 * sigmoid(y / 4.0) [HC inject]
//    Dispatch: ceil(M / 8) TGs x 256 threads (8 SIMD-groups = 8 rows/TG)
// ============================================================================
struct Bf16GemvParams {
    ulong wByteOff;
    uint M;
    uint K;
    uint mode;
};

kernel void k_bf16_gemv(device const uchar* shard      [[buffer(0)]],
                        device const float4* X         [[buffer(1)]],
                        device float* Y                [[buffer(2)]],
                        constant Bf16GemvParams& p     [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]],
                        uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint K4 = p.K >> 2u;
    device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + p.wByteOff + (ulong)row * (ulong)p.K * 2ul);

    float acc = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        ushort4 raw = ushort4(rowW[k]);
        float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                           bf16_to_f32(raw.z), bf16_to_f32(raw.w));
        acc += dot(wf, X[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.mode == 1u)      acc = silu_f32(acc * 0.25f);
        else if (p.mode == 2u) acc = 2.0f * sigmoid_f32(acc * 0.25f);
        Y[row] = acc;
    }
}

// Optional Q8_0 GEMV for --fast-bf16 mode (quantizes LM_HEAD + Hyper-Connections to Q8_0 on load!)
// Block size = 32: 32 int8 weights + 1 float16 scale = 34 bytes/block (or separate packed scale array!)
struct Q8GemvParams {
    uint M;
    uint K;
    uint mode;
};

kernel void k_q8_gemv(device const uint4* Wq         [[buffer(0)]], // 2 uint4s = 32 int8 weights/block
                      device const half* Ws          [[buffer(1)]], // [M, K/32]
                      device const float4* X         [[buffer(2)]],
                      device float* Y                [[buffer(3)]],
                      constant Q8GemvParams& p       [[buffer(4)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u; // K / 32
    device const uint4* rowW = Wq + (ulong)row * (ulong)(Kb << 1u);
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        uint4 p0 = rowW[b * 2u + 0u];
        uint4 p1 = rowW[b * 2u + 1u];
        device const float4* xb = X + b * 8u;
        float blk = dot(float4(as_type<char4>(p0.x)), xb[0])
                  + dot(float4(as_type<char4>(p0.y)), xb[1])
                  + dot(float4(as_type<char4>(p0.z)), xb[2])
                  + dot(float4(as_type<char4>(p0.w)), xb[3])
                  + dot(float4(as_type<char4>(p1.x)), xb[4])
                  + dot(float4(as_type<char4>(p1.y)), xb[5])
                  + dot(float4(as_type<char4>(p1.z)), xb[6])
                  + dot(float4(as_type<char4>(p1.w)), xb[7]);
        acc += blk * sc;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.mode == 1u)      acc = silu_f32(acc * 0.25f);
        else if (p.mode == 2u) acc = 2.0f * sigmoid_f32(acc * 0.25f);
        Y[row] = acc;
    }
}

// ============================================================================
// 3b. High-Occupancy 1-Row-Per-TG BF16 & Q8 GEMV (saturates all 40 GPU cores
//     for small-M, large-K matrices: HC mixDown [256, 8192], blkInject [4, 8192],
//     MoE router [256, 2048], sharedGate [1, 2048]!)
//     Fused HC mode: tg 0..255 = mixDown (silu(y/4)), tg 256..259 = blkInject (2*sig(y/4))!
// ============================================================================
struct HcDownInjParams {
    ulong downOff;
    ulong injOff;
    uint  hasInj;
    uint  pad;
};

kernel void k_hc_down_inj_bf16(device const uchar* shardDown [[buffer(0)]],
                               device const uchar* shardInj  [[buffer(1)]],
                               device const float4* X        [[buffer(2)]], // [8192/4 = 2048]
                               device float* hcMidOut        [[buffer(3)]], // [256]
                               device float* injWOut         [[buffer(4)]], // [4]
                               constant HcDownInjParams& p   [[buffer(5)]],
                               uint tid  [[thread_position_in_threadgroup]], // 0..255
                               uint tgid [[threadgroup_position_in_grid]]) { // 0..259
    threadgroup float red[8];
    bool isInj = (tgid >= 256u);
    uint row = isInj ? (tgid - 256u) : tgid;
    device const uchar* base = isInj ? (shardInj + p.injOff) : (shardDown + p.downOff);
    device const packed_ushort4* rowW = (device const packed_ushort4*)(base + (ulong)row * 16384ul);

    float acc = 0.0f;
    for (uint k = tid; k < 2048u; k += 256u) {
        ushort4 raw = ushort4(rowW[k]);
        float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                           bf16_to_f32(raw.z), bf16_to_f32(raw.w));
        acc += dot(wf, X[k]);
    }
    float s = simd_sum(acc);
    if ((tid & 31u) == 0u) red[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        if (isInj) injWOut[row] = 2.0f * sigmoid_f32(tot * 0.25f);
        else       hcMidOut[row] = silu_f32(tot * 0.25f);
    }
}

kernel void k_hc_down_inj_q8(device const uint4* downQ     [[buffer(0)]],
                             device const half*  downS     [[buffer(1)]], // [256, 256]
                             device const uchar* shardInj  [[buffer(2)]],
                             device const float4* X        [[buffer(3)]], // [2048]
                             device float* hcMidOut        [[buffer(4)]], // [256]
                             device float* injWOut         [[buffer(5)]], // [4]
                             constant HcDownInjParams& p   [[buffer(6)]],
                             uint tid  [[thread_position_in_threadgroup]], // 0..255
                             uint tgid [[threadgroup_position_in_grid]]) { // 0..259
    threadgroup float red[8];
    bool isInj = (tgid >= 256u);
    float acc = 0.0f;
    if (isInj) {
        uint row = tgid - 256u;
        device const packed_ushort4* rowW = (device const packed_ushort4*)(shardInj + p.injOff + (ulong)row * 16384ul);
        for (uint k = tid; k < 2048u; k += 256u) {
            ushort4 raw = ushort4(rowW[k]);
            float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                               bf16_to_f32(raw.z), bf16_to_f32(raw.w));
            acc += dot(wf, X[k]);
        }
    } else {
        uint row = tgid;
        float sc = float(downS[(ulong)row * 256ul + tid]);
        uint4 p0 = downQ[(ulong)row * 512ul + tid * 2u + 0u];
        uint4 p1 = downQ[(ulong)row * 512ul + tid * 2u + 1u];
        device const float4* xb = X + tid * 8u;
        float blk = dot(float4(as_type<char4>(p0.x)), xb[0])
                  + dot(float4(as_type<char4>(p0.y)), xb[1])
                  + dot(float4(as_type<char4>(p0.z)), xb[2])
                  + dot(float4(as_type<char4>(p0.w)), xb[3])
                  + dot(float4(as_type<char4>(p1.x)), xb[4])
                  + dot(float4(as_type<char4>(p1.y)), xb[5])
                  + dot(float4(as_type<char4>(p1.z)), xb[6])
                  + dot(float4(as_type<char4>(p1.w)), xb[7]);
        acc = blk * sc;
    }
    float s = simd_sum(acc);
    if ((tid & 31u) == 0u) red[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        if (isInj) injWOut[tgid - 256u] = 2.0f * sigmoid_f32(tot * 0.25f);
        else       hcMidOut[tgid] = silu_f32(tot * 0.25f);
    }
}

// High-occupancy 1-row/TG BF16 router + shared gate fused into ONE dispatch! (257 TGs x 128 threads!)
struct RouterGemvParams {
    ulong routerOff;
    ulong sharedOff;
};

kernel void k_router_gemv_fused(device const uchar* shardR   [[buffer(0)]],
                                device const uchar* shardS   [[buffer(1)]],
                                device const float4* X       [[buffer(2)]], // [512]
                                device float* routerLogits   [[buffer(3)]], // [256]
                                device float* sharedRaw      [[buffer(4)]], // [1]
                                constant RouterGemvParams& p [[buffer(5)]],
                                uint tid  [[thread_position_in_threadgroup]], // 0..127
                                uint tgid [[threadgroup_position_in_grid]]) { // 0..256
    threadgroup float red[4];
    bool isSh = (tgid == 256u);
    device const packed_ushort4* rowW = isSh
        ? (device const packed_ushort4*)(shardS + p.sharedOff)
        : (device const packed_ushort4*)(shardR + p.routerOff + (ulong)tgid * 4096ul);
    float acc = 0.0f;
    for (uint k = tid; k < 512u; k += 128u) {
        ushort4 raw = ushort4(rowW[k]);
        float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                           bf16_to_f32(raw.z), bf16_to_f32(raw.w));
        acc += dot(wf, X[k]);
    }
    float s = simd_sum(acc);
    if ((tid & 31u) == 0u) red[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3];
        if (isSh) sharedRaw[0] = tot;
        else      routerLogits[tgid] = tot;
    }
}

// ============================================================================
// 4. Fused Hyper-Connection Up-Project + Stream Mix:
//    W_up [8192, 256] BF16 * hc_mid [256] -> sigmoid * hyper_normed[4, 2048] -> mean -> mixed [2048]
//    Dispatch: ceil(2048 / 8) = 256 TGs x 256 threads (1 SIMD computes 1 output col j across all 4 streams!)
// ============================================================================
kernel void k_hc_up_and_mix(device const uchar* shard       [[buffer(0)]],
                            device const float4* hcMid      [[buffer(1)]], // [256/4]
                            device const float* hyperNormed [[buffer(2)]], // [4 * 2048]
                            device float* mixedOut          [[buffer(3)]], // [2048]
                            constant ulong& wUpByteOff      [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint tg   [[threadgroup_position_in_grid]]) {
    uint col = tg * 8u + sg; // 0..2047
    if (col >= 2048u) return;

    // 4 streams: rows (s * 2048 + col), K = 256 (K4 = 64 -> 2 float4s per lane!)
    float4 sAcc = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * 2048u + col;
        device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + wUpByteOff + (ulong)row * 512ul);
        float a = 0.0f;
        for (uint k = lane; k < 64u; k += 32u) {
            ushort4 raw = ushort4(rowW[k]);
            float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                               bf16_to_f32(raw.z), bf16_to_f32(raw.w));
            a += dot(wf, hcMid[k]);
        }
        a = simd_sum(a);
        if (s == 0u) sAcc.x = a;
        else if (s == 1u) sAcc.y = a;
        else if (s == 2u) sAcc.z = a;
        else sAcc.w = a;
    }
    if (lane == 0u) {
        float m = 0.25f * (
            sigmoid_f32(sAcc.x) * hyperNormed[0u * 2048u + col] +
            sigmoid_f32(sAcc.y) * hyperNormed[1u * 2048u + col] +
            sigmoid_f32(sAcc.z) * hyperNormed[2u * 2048u + col] +
            sigmoid_f32(sAcc.w) * hyperNormed[3u * 2048u + col]
        );
        mixedOut[col] = m;
    }
}

// Q8_0 version of HC Up-and-Mix for --fast-bf16 mode
kernel void k_hc_up_and_mix_q8(device const char4* Wq          [[buffer(0)]],
                               device const half* Ws           [[buffer(1)]], // [8192, 8]
                               device const float4* hcMid      [[buffer(2)]],
                               device const float* hyperNormed [[buffer(3)]],
                               device float* mixedOut          [[buffer(4)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint tg   [[threadgroup_position_in_grid]]) {
    uint col = tg * 8u + sg;
    if (col >= 2048u) return;
    float4 sAcc = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * 2048u + col;
        device const char4* rowW = Wq + (ulong)row * 64ul;
        device const half* rowS  = Ws + (ulong)row * 8ul;
        float a = 0.0f;
        // 8 blocks of 32 -> lanes 0..7 each do 1 block, or all 32 lanes do 2 char4s each!
        for (uint k = lane; k < 64u; k += 32u) {
            float sc = float(rowS[k >> 3u]);
            a += dot(float4(rowW[k]), hcMid[k]) * sc;
        }
        a = simd_sum(a);
        if (s == 0u) sAcc.x = a;
        else if (s == 1u) sAcc.y = a;
        else if (s == 2u) sAcc.z = a;
        else sAcc.w = a;
    }
    if (lane == 0u) {
        mixedOut[col] = 0.25f * (
            sigmoid_f32(sAcc.x) * hyperNormed[0u * 2048u + col] +
            sigmoid_f32(sAcc.y) * hyperNormed[1u * 2048u + col] +
            sigmoid_f32(sAcc.z) * hyperNormed[2u * 2048u + col] +
            sigmoid_f32(sAcc.w) * hyperNormed[3u * 2048u + col]
        );
    }
}

// ============================================================================
// 5. Hyper-Connection Inject: hyperState[s, j] += blockOut[j] * injW[s]
// ============================================================================
kernel void k_hc_inject(device float* hyperState    [[buffer(0)]], // [4 * 2048]
                        device const float* blkOut  [[buffer(1)]], // [2048]
                        device const float* injW    [[buffer(2)]], // [4]
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= 2048u) return;
    float v = blkOut[gid];
    hyperState[0u * 2048u + gid] += v * injW[0];
    hyperState[1u * 2048u + gid] += v * injW[1];
    hyperState[2u * 2048u + gid] += v * injW[2];
    hyperState[3u * 2048u + gid] += v * injW[3];
}

// ============================================================================
// 6. High-bandwidth OCP MXFP4 GEMV (362+ GB/s): Y[M] = W_mxfp4[M, K] * X[K]
//    K must be multiple of 32. Uses packed_uint4 for arbitrary byte alignment!
// ============================================================================
struct Mxfp4GemvParams {
    ulong packByteOff;
    ulong scaleByteOff;
    uint M;
    uint K; // full K (blocks = K / 32)
};

kernel void k_mxfp4_gemv(device const uchar* shard      [[buffer(0)]],
                         device const float4* X         [[buffer(1)]],
                         device float* Y                [[buffer(2)]],
                         constant Mxfp4GemvParams& p    [[buffer(3)]],
                         texture1d<half, access::read> lut [[texture(0)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u; // K / 32
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        acc += mxfp4_block_dot_f4(uint4(rowWp[b]), X + b * 8u) * scale;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

// 6b. Fused MXFP4 GEMV + HC Inject epilogue (eliminates k_hc_inject barrier on dnOut & qsaO!)
kernel void k_mxfp4_gemv_hc_inject(device const uchar* shard      [[buffer(0)]],
                                   device const float4* X         [[buffer(1)]],
                                   device float* hyperState       [[buffer(2)]], // [4 * 2048]
                                   device const float* injW       [[buffer(3)]], // [4]
                                   constant Mxfp4GemvParams& p    [[buffer(4)]],
                                   texture1d<half, access::read> lut [[texture(0)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        acc += mxfp4_block_dot_f4(uint4(rowWp[b]), X + b * 8u) * scale;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        hyperState[0u * 2048u + row] += acc * injW[0];
        hyperState[1u * 2048u + row] += acc * injW[1];
        hyperState[2u * 2048u + row] += acc * injW[2];
        hyperState[3u * 2048u + row] += acc * injW[3];
    }
}

// 6c. Fused MXFP4 GEMV + Causal Conv1d(k=4, silu) for DeltaNet in_proj_qkv [8192, 2048]!
//     Eliminates 30 separate conv1d launches + 30 full-GPU barriers!
struct Mxfp4ConvParams {
    ulong packByteOff;
    ulong scaleByteOff;
    ulong convWByteOff;
    uint M;
    uint K;
};

kernel void k_mxfp4_gemv_conv_silu(device const uchar* shard      [[buffer(0)]],
                                   device const uchar* shardConv  [[buffer(1)]],
                                   device const float4* X         [[buffer(2)]],
                                   device float* Y                [[buffer(3)]],
                                   device float* convState        [[buffer(4)]], // [3 * 8192]
                                   constant Mxfp4ConvParams& p    [[buffer(5)]],
                                   texture1d<half, access::read> lut [[texture(0)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        acc += mxfp4_block_dot_f4(uint4(rowWp[b]), X + b * 8u) * scale;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);
        ushort4 rw = ushort4(wAll[row]);
        float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
        float h0 = convState[0u * 8192u + row];
        float h1 = convState[1u * 8192u + row];
        float h2 = convState[2u * 8192u + row];
        convState[0u * 8192u + row] = h1;
        convState[1u * 8192u + row] = h2;
        convState[2u * 8192u + row] = acc;
        Y[row] = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * acc);
    }
}

// ============================================================================
// 7. PLE (Layer 1 N-Gram) Gate + Norm + Dilated Causal Conv1d (k=4, d=3) + Add
// ============================================================================
// Step 7a: Compute gated_value[4, 2048] from keyNormed[4,2048], queryNormed[4,2048], pleVal[2048]
// Dispatch: 4 TGs x 256 threads (1 TG per stream)
kernel void k_ple_gate(device const float* keyNormed   [[buffer(0)]], // [4 * 2048]
                       device const float* queryNormed [[buffer(1)]], // [4 * 2048]
                       device const float* pleVal      [[buffer(2)]], // [2048]
                       device float* gatedVal          [[buffer(3)]], // [4 * 2048]
                       uint tid  [[thread_position_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem[8];
    uint base = tgid * 2048u;
    float d = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        d += keyNormed[base + i] * queryNormed[base + i];
    }
    float sgSum = simd_sum(d);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g = (smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]) * rsqrt(2048.0f);
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        g = sqrt(max(fabs(g), 1e-6f)) * sgn;
        smem[0] = sigmoid_f32(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = smem[0];
    for (uint i = tid; i < 2048u; i += 256u) {
        gatedVal[base + i] = gate * pleVal[i];
    }
}

// Step 7b: Dilated causal conv1d (kernel=4, dilation=3, histLen=9) + silu + residual into hyperState!
// convHist layout: [9 * 8192] (slot 0 = oldest t-9 ... slot 8 = t-1)
// conv1d.weight layout: [8192, 4] BF16 (w[0]=t-9, w[1]=t-6, w[2]=t-3, w[3]=t)
kernel void k_ple_dilated_conv_add(device float* hyperState      [[buffer(0)]], // [8192]
                                   device const float* gatedVal  [[buffer(1)]], // [8192]
                                   device const float* gvNormed  [[buffer(2)]], // [8192]
                                   device float* convHist        [[buffer(3)]], // [9 * 8192]
                                   device const uchar* shard     [[buffer(4)]],
                                   constant ulong& convWByteOff  [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    float h0 = convHist[0u * 8192u + gid]; // t-9
    float h1 = convHist[1u * 8192u + gid]; // t-8
    float h2 = convHist[2u * 8192u + gid]; // t-7
    float h3 = convHist[3u * 8192u + gid]; // t-6
    float h4 = convHist[4u * 8192u + gid]; // t-5
    float h5 = convHist[5u * 8192u + gid]; // t-4
    float h6 = convHist[6u * 8192u + gid]; // t-3
    float h7 = convHist[7u * 8192u + gid]; // t-2
    float h8 = convHist[8u * 8192u + gid]; // t-1
    float cur = gvNormed[gid];             // t

    float c = w0 * h0 + w1 * h3 + w2 * h6 + w3 * cur;
    hyperState[gid] += gatedVal[gid] + silu_f32(c);

    // Shift history left by 1
    convHist[0u * 8192u + gid] = h1;
    convHist[1u * 8192u + gid] = h2;
    convHist[2u * 8192u + gid] = h3;
    convHist[3u * 8192u + gid] = h4;
    convHist[4u * 8192u + gid] = h5;
    convHist[5u * 8192u + gid] = h6;
    convHist[6u * 8192u + gid] = h7;
    convHist[7u * 8192u + gid] = h8;
    convHist[8u * 8192u + gid] = cur;
}

// ============================================================================
// 8. Gated DeltaNet: Causal Conv1d (k=4, d=1, silu) + Recurrent State Step + RMSNormGated(sigmoid)
// ============================================================================
kernel void k_deltanet_conv_silu(device float* mixedQKV         [[buffer(0)]], // [8192] in-place!
                                 device float* convState        [[buffer(1)]], // [3 * 8192] (t-3, t-2, t-1)
                                 device const uchar* shard      [[buffer(2)]],
                                 constant ulong& convWByteOff   [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    float h0 = convState[0u * 8192u + gid];
    float h1 = convState[1u * 8192u + gid];
    float h2 = convState[2u * 8192u + gid];
    float cur = mixedQKV[gid];

    convState[0u * 8192u + gid] = h1;
    convState[1u * 8192u + gid] = h2;
    convState[2u * 8192u + gid] = cur;

    float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
    mixedQKV[gid] = silu_f32(y);
}

// Gated DeltaNet Recurrent Step + RMSNormGated (output_gate_type = sigmoid!)
// Single-Pass Register-Resident S: 32 TGs (h=0..31) x 512 threads (128 cols j x 4 chunks of 32 rows!)
// Reads S ONCE and writes S ONCE -> cuts DRAM traffic 33% and removes 2nd sweep completely!
struct DeltaNetStepParams {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
};

kernel void k_deltanet_step(device const float* mixedQKV    [[buffer(0)]], // [2048 q | 2048 k | 4096 v]
                            device const float* zBuf        [[buffer(1)]], // [32 * 128]
                            device const float* aBuf        [[buffer(2)]], // [32]
                            device const float* bBuf        [[buffer(3)]], // [32]
                            device float* recState          [[buffer(4)]], // [32 * 128 * 128] FP32 (h, i, j)
                            device const uchar* shard       [[buffer(5)]],
                            device float* coreOut           [[buffer(6)]], // [32 * 128]
                            constant DeltaNetStepParams& p  [[buffer(7)]],
                            uint tid  [[thread_position_in_threadgroup]],  // 0..511
                            uint h    [[threadgroup_position_in_grid]]) {  // 0..31
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][128];

    uint j = tid & 127u; // 0..127
    uint c = tid >> 7u;  // 0..3 (SIMD-group uniform!)
    uint kh = h >> 1u;

    float qv = 0.0f, kv = 0.0f;
    if (c == 0u) {
        qv = mixedQKV[kh * 128u + j];
        kv = mixedQKV[2048u + kh * 128u + j];
        float qSq = simd_sum(qv * qv);
        float kSq = simd_sum(kv * kv);
        if ((j & 31u) == 0u) { redQ[j >> 5u] = qSq; redK[j >> 5u] = kSq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c == 0u) {
        float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
        float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
        qSh[j] = qv * qInv;
        kSh[j] = kv * kInv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);
    float g    = -exp(aLog) * softplus_f32(aBuf[h] + dtB);
    float dec  = exp(g);
    float beta = sigmoid_f32(bBuf[h]);

    device float* S = recState + (ulong)h * 16384ul;
    uint iBase = c * 32u;

    // Single read pass into 32 registers!
    float sReg[32];
    float kvPart = 0.0f;
    for (uint r = 0u; r < 32u; ++r) {
        float s = S[(iBase + r) * 128u + j] * dec;
        sReg[r] = s;
        kvPart += s * kSh[iBase + r];
    }
    colRed[c][j] = kvPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
    float vv = mixedQKV[4096u + h * 128u + j];
    float delta = (vv - kvMem) * beta;

    // Single write pass from registers!
    float outPart = 0.0f;
    for (uint r = 0u; r < 32u; ++r) {
        float sNew = sReg[r] + kSh[iBase + r] * delta;
        S[(iBase + r) * 128u + j] = sNew;
        outPart += sNew * qSh[iBase + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    colRed[c][j] = outPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float outJ = 0.0f;
    if (c == 0u) {
        outJ = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float oSq = simd_sum(outJ * outJ);
        if ((j & 31u) == 0u) redQ[j >> 5u] = oSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c == 0u) {
        float invRms = rsqrt((redQ[0] + redQ[1] + redQ[2] + redQ[3]) / 128.0f + p.eps);
        float nw = bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[j]);
        float zv = zBuf[h * 128u + j];
        coreOut[h * 128u + j] = (outJ * invRms * nw) * sigmoid_f32(zv);
    }
}

// ============================================================================
// 9. QSA Full Attention: Q/K Norm + Partial RoPE (64/256, theta=1e7) + KV Cache + GQA + Sigmoid Gate
// ============================================================================
struct QsaPrepParams {
    ulong qNormOff;
    ulong kNormOff;
    uint pos;
    uint maxSeq;
    float eps;
    float ropeTheta;
};

// Dispatch: 18 TGs (0..15 = Q heads + gate split, 16..17 = K heads + KV store) x 256 threads
kernel void k_qsa_prep_kv(device const float* qRaw      [[buffer(0)]], // [16 * 512] -> per-head [256 q | 256 gate]
                          device const float* kRaw      [[buffer(1)]], // [2 * 256]
                          device const float* vRaw      [[buffer(2)]], // [2 * 256]
                          device const uchar* shard     [[buffer(3)]],
                          device float* qOut            [[buffer(4)]], // [16 * 256]
                          device float* gateOut         [[buffer(5)]], // [16 * 256]
                          device half* kCache           [[buffer(6)]], // [2 * maxSeq * 256]
                          device half* vCache           [[buffer(7)]], // [2 * maxSeq * 256]
                          constant QsaPrepParams& p     [[buffer(8)]],
                          uint d    [[thread_position_in_threadgroup]], // 0..255
                          uint tgid [[threadgroup_position_in_grid]]) { // 0..17
    threadgroup float buf[256];
    threadgroup float red[8];

    bool isQ = (tgid < 16u);
    uint h = isQ ? tgid : (tgid - 16u);
    float x = isQ ? qRaw[h * 512u + d] : kRaw[h * 256u + d];
    if (isQ) gateOut[h * 256u + d] = qRaw[h * 512u + 256u + d];

    // RMSNorm (1 + w)
    float sq = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        red[0] = rsqrt(tot / 256.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong nOff = isQ ? p.qNormOff : p.kNormOff;
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + nOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial RoPE on first 64 dims (pairs (d, d+32) for d in 0..31)
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(p.pos) * invFreq;
        float c = cos(ang), s = sin(ang);
        if (d < 32u) y = buf[d] * c - buf[d + 32u] * s;
        else         y = buf[d] * c + buf[d - 32u] * s;
    }

    if (isQ) {
        qOut[h * 256u + d] = y;
    } else {
        ulong dstOff = ((ulong)h * (ulong)p.maxSeq + (ulong)p.pos) * 256ul + d;
        kCache[dstOff] = half(y);
        vCache[dstOff] = half(vRaw[h * 256u + d]);
    }
}

// QSA Indexer key compression + scoring for seqLen > 2048 (and exact full causal attention for seqLen <= 2048!)
struct QsaIdxUpdateParams {
    ulong qNormOff;
    ulong kNormOff;
    uint pos;
    uint maxGroups;
    float eps;
    float ropeTheta;
};

// Updates QSA indexer tail & writes compressed mean key every 4 tokens (group_size = 4, head_dim = 128)
// Dispatch: 1 TG x 128 threads
kernel void k_qsa_indexer_update(device const float* idxQK      [[buffer(0)]], // [4*128 q | 128 k]
                                 device const uchar* shard      [[buffer(1)]],
                                 device float* tailBuf          [[buffer(2)]], // [4 * 128]
                                 device half* compKCache        [[buffer(3)]], // [maxGroups * 128]
                                 device float* idxQOut          [[buffer(4)]], // [4 * 128]
                                 constant QsaIdxUpdateParams& p [[buffer(5)]],
                                 uint d [[thread_position_in_threadgroup]]) { // 0..127
    threadgroup float buf[128];
    threadgroup float red[4];

    // 1. Normalize + RoPE all 4 indexer query heads
    for (uint h = 0u; h < 4u; ++h) {
        float x = idxQK[h * 128u + d];
        float sq = simd_sum(x * x);
        if ((d & 31u) == 0u) red[d >> 5u] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
        float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
        buf[d] = x * invRms * w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = buf[d];
        if (d < 64u) {
            uint idx = (d < 32u) ? d : (d - 32u);
            float ang = float(p.pos) / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
            float c = cos(ang), s = sin(ang);
            y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
        }
        idxQOut[h * 128u + d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Append k to tailBuf[slot]
    uint slot = p.pos & 3u;
    tailBuf[slot * 128u + d] = idxQK[512u + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. When group completes (slot == 3), mean -> k_layernorm -> RoPE(group_start) -> store compKCache[g]
    if (slot == 3u) {
        uint g = p.pos >> 2u;
        uint gStart = g << 2u;
        float m = 0.25f * (tailBuf[0u*128u + d] + tailBuf[1u*128u + d] + tailBuf[2u*128u + d] + tailBuf[3u*128u + d]);
        float sq = simd_sum(m * m);
        if ((d & 31u) == 0u) red[d >> 5u] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
        float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
        buf[d] = m * invRms * w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y = buf[d];
        if (d < 64u) {
            uint idx = (d < 32u) ? d : (d - 32u);
            float ang = float(gStart) / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
            float c = cos(ang), s = sin(ang);
            y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
        }
        if (g < p.maxGroups) compKCache[(ulong)g * 128ul + d] = half(y);
    }
}

// QSA GQA Attention + Sigmoid Output Gate!
// Zero-Barrier 8-Way Parallel FlashDecoding: 16 TGs (1 per Q head) x 256 threads (8 SIMD-groups)!
// Each SIMD-group owns 1/8th of seqLen; each lane owns 8 dims (two float4s / half4s) -> ZERO barriers in loop!
struct QsaAttnParams {
    uint seqLen;   // pos + 1
    uint maxSeq;
    uint budget;   // 2048
};

kernel void k_qsa_attend(device const float* qIn        [[buffer(0)]], // [16 * 256]
                         device const float* gateIn     [[buffer(1)]], // [16 * 256]
                         device const half* kCache      [[buffer(2)]], // [2 * maxSeq * 256]
                         device const half* vCache      [[buffer(3)]], // [2 * maxSeq * 256]
                         device const float* idxQ       [[buffer(4)]], // [4 * 128]
                         device const half* compKCache  [[buffer(5)]], // [maxGroups * 128]
                         device float* attnOut          [[buffer(6)]], // [16 * 256]
                         constant QsaAttnParams& p      [[buffer(7)]],
                         uint lane [[thread_index_in_simdgroup]],      // 0..31
                         uint sg   [[simdgroup_index_in_threadgroup]], // 0..7
                         uint h    [[threadgroup_position_in_grid]]) { // 0..15
    threadgroup float  smM[8];
    threadgroup float  smL[8];
    threadgroup float4 smO0[8][32];
    threadgroup float4 smO1[8][32];

    uint kvh = h >> 3u;
    device const float4* qHead4 = (device const float4*)(qIn + h * 256u);
    float4 q0 = qHead4[lane * 2u + 0u] * 0.0625f; // 1 / sqrt(256)
    float4 q1 = qHead4[lane * 2u + 1u] * 0.0625f;

    device const half4* kBase = (device const half4*)(kCache + (ulong)kvh * (ulong)p.maxSeq * 256ul);
    device const half4* vBase = (device const half4*)(vCache + (ulong)kvh * (ulong)p.maxSeq * 256ul);

    uint startT = (p.seqLen > p.budget) ? (p.seqLen - p.budget) : 0u;
    float mMax = -1e30f;
    float lSum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint t = startT + sg; t < p.seqLen; t += 8u) {
        device const half4* kt = kBase + (ulong)t * 64ul;
        device const half4* vt = vBase + (ulong)t * 64ul;
        float prod = dot(q0, float4(kt[lane * 2u + 0u])) + dot(q1, float4(kt[lane * 2u + 1u]));
        float score = simd_sum(prod);

        float mNew = max(mMax, score);
        float alpha = exp(mMax - mNew);
        float w = exp(score - mNew);
        lSum = lSum * alpha + w;
        o0 = o0 * alpha + w * float4(vt[lane * 2u + 0u]);
        o1 = o1 * alpha + w * float4(vt[lane * 2u + 1u]);
        mMax = mNew;
    }

    if (lane == 0u) { smM[sg] = mMax; smL[sg] = lSum; }
    smO0[sg][lane] = o0;
    smO1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gMax = -1e30f;
        for (uint s = 0u; s < 8u; ++s) gMax = max(gMax, smM[s]);
        float gL = 0.0f;
        float4 gO0 = float4(0.0f), gO1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (smL[s] > 0.0f) {
                float sc = exp(smM[s] - gMax);
                gL  += smL[s] * sc;
                gO0 += smO0[s][lane] * sc;
                gO1 += smO1[s][lane] * sc;
            }
        }
        float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
        float4 r0 = gO0 * invL;
        float4 r1 = gO1 * invL;
        device const float4* gt4 = (device const float4*)(gateIn + h * 256u);
        float4 g0 = gt4[lane * 2u + 0u];
        float4 g1 = gt4[lane * 2u + 1u];
        device float4* out4 = (device float4*)(attnOut + h * 256u);
        out4[lane * 2u + 0u] = float4(r0.x * sigmoid_f32(g0.x), r0.y * sigmoid_f32(g0.y),
                                      r0.z * sigmoid_f32(g0.z), r0.w * sigmoid_f32(g0.w));
        out4[lane * 2u + 1u] = float4(r1.x * sigmoid_f32(g1.x), r1.y * sigmoid_f32(g1.y),
                                      r1.z * sigmoid_f32(g1.z), r1.w * sigmoid_f32(g1.w));
    }
}

// ============================================================================
// 10. GPU-Side MoE Router Softmax + Parallel Warp-Cooperative Top-8 + Normalize
//     ZERO CPU sync! Dispatch: 1 TG x 256 threads
// ============================================================================
kernel void k_router_softmax_topk(device const float* routerLogits [[buffer(0)]], // [256]
                                  device const float* sharedRaw    [[buffer(1)]], // [1]
                                  device uint* topIdxOut           [[buffer(2)]], // [8]
                                  device float* topWOut            [[buffer(3)]], // [9] (0..7 routed, 8 shared gate)
                                  uint e [[thread_position_in_threadgroup]]) {    // 0..255
    threadgroup float red[8];
    threadgroup float smV[8];
    threadgroup uint  smI[8];
    threadgroup uint  smWinI;

    float acc = routerLogits[e];
    if (e == 0u) topWOut[8] = sigmoid_f32(sharedRaw[0]);

    // Softmax over 256 logits in FP32
    float m = simd_max(acc);
    if ((e & 31u) == 0u) red[e >> 5u] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxL = max(max(max(red[0], red[1]), max(red[2], red[3])),
                     max(max(red[4], red[5]), max(red[6], red[7])));
    float ex = exp(acc - maxL);
    float s = simd_sum(ex);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((e & 31u) == 0u) red[e >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sumE = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
    float p = ex / sumE;

    // Parallel Warp-Cooperative Top-8 (separate smV[8] -> zero WAR hazard on red[8]!)
    float sumW = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        float bv = p;
        uint  bi = e;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((e & 31u) == 0u) { smV[e >> 5u] = bv; smI[e >> 5u] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e == 0u) {
            float wv = smV[0]; uint wi = smI[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (smV[w] > wv || (smV[w] == wv && smI[w] < wi)) { wv = smV[w]; wi = smI[w]; }
            }
            smWinI = wi;
            topIdxOut[k] = wi;
            topWOut[k] = wv;
            sumW += wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e == smWinI) p = -2.0f;
    }
    if (e == 0u) {
        float invS = (sumW > 0.0f) ? (1.0f / sumW) : 1.0f;
        for (uint k = 0u; k < 8u; ++k) topWOut[k] *= invS;
    }
}

// ============================================================================
// 11. Fused GPU-Driven 8 Routed Experts + 1 Shared Expert (ZERO CPU SYNC!)
//     Handles Layer 38 spanning shard2 & shard3 seamlessly via per-proj shard flags!
// ============================================================================
struct ExpertDesc {
    ulong gatePackOff;
    ulong gateScaleOff;
    ulong upPackOff;
    ulong upScaleOff;
    ulong downPackOff;
    ulong downScaleOff;
    uint  shardMask; // bit0=gate, bit1=up, bit2=down (0 = shard2, 1 = shard3)
    uint  pad;
};

// Stage 11a: Fused Gate + Up + SiLU * Up for ALL 9 experts (0..7 routed + 8 shared)!
// Dispatch: (512 / 8 = 64) x 9 TGs (tg.x = row block, tg.y = expert slot 0..8) x 256 threads
kernel void k_moe_gate_up_swiglu(device const uchar* shard2     [[buffer(0)]],
                                 device const uchar* shard3     [[buffer(1)]],
                                 device const ExpertDesc* table [[buffer(2)]], // [257] (0..255 routed, 256 shared)
                                 device const uint* topIdx      [[buffer(3)]], // [8]
                                 device const float4* X         [[buffer(4)]], // [2048/4]
                                 device float* midOut           [[buffer(5)]], // [9 * 512]
                                 texture1d<half, access::read> lut [[texture(0)]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]],
                                 uint2 tg  [[threadgroup_position_in_grid]]) {
    uint slot = tg.y; // 0..7 routed, 8 shared
    uint row  = tg.x * 8u + sg; // 0..511
    if (row >= 512u) return;

    uint eid = (slot < 8u) ? topIdx[slot] : 256u;
    ExpertDesc ed = table[eid];

    device const uchar* gBase = ((ed.shardMask & 1u) != 0u) ? shard3 : shard2;
    device const uchar* uBase = ((ed.shardMask & 2u) != 0u) ? shard3 : shard2;

    device const packed_uint4* gWp = (device const packed_uint4*)(gBase + ed.gatePackOff + (ulong)row * 1024ul);
    device const uchar*        gWs = gBase + ed.gateScaleOff + (ulong)row * 64ul;
    device const packed_uint4* uWp = (device const packed_uint4*)(uBase + ed.upPackOff + (ulong)row * 1024ul);
    device const uchar*        uWs = uBase + ed.upScaleOff + (ulong)row * 64ul;

    float gAcc = 0.0f, uAcc = 0.0f;
    for (uint b = lane; b < 64u; b += 32u) {
        float gs = e8m0_to_f32(gWs[b]);
        float us = e8m0_to_f32(uWs[b]);
        device const float4* xb = X + b * 8u;
        gAcc += mxfp4_block_dot_f4(uint4(gWp[b]), xb) * gs;
        uAcc += mxfp4_block_dot_f4(uint4(uWp[b]), xb) * us;
    }
    gAcc = simd_sum(gAcc);
    uAcc = simd_sum(uAcc);
    if (lane == 0u) midOut[slot * 512u + row] = silu_f32(gAcc) * uAcc;
}

// Stage 11b: Fused Down-Projection + Weighted Sum + HC Inject epilogue!
kernel void k_moe_down_sum_hc_inject(device const uchar* shard2     [[buffer(0)]],
                                     device const uchar* shard3     [[buffer(1)]],
                                     device const ExpertDesc* table [[buffer(2)]], // [257]
                                     device const uint* topIdx      [[buffer(3)]], // [8]
                                     device const float* topW       [[buffer(4)]], // [9]
                                     device const float4* midIn     [[buffer(5)]], // [9 * 512 / 4]
                                     device float* hyperState       [[buffer(6)]], // [4 * 2048]
                                     device const float* injW       [[buffer(7)]], // [4]
                                     texture1d<half, access::read> lut [[texture(0)]],
                                     uint tid  [[thread_position_in_threadgroup]], // 0..127
                                     uint lane [[thread_index_in_simdgroup]],      // 0..31
                                     uint sg   [[simdgroup_index_in_threadgroup]], // 0..3
                                     uint tg   [[threadgroup_position_in_grid]]) { // 0..255
    threadgroup ulong tgPackOff[9];
    threadgroup ulong tgScaleOff[9];
    threadgroup uint  tgShardBit[9];
    threadgroup float tgWeight[9];
    threadgroup float tgInjW[4];

    if (tid < 9u) {
        uint eid = (tid < 8u) ? topIdx[tid] : 256u;
        ExpertDesc ed = table[eid];
        tgPackOff[tid]  = ed.downPackOff;
        tgScaleOff[tid] = ed.downScaleOff;
        tgShardBit[tid] = (ed.shardMask >> 2u) & 1u;
        tgWeight[tid]   = topW[tid];
    }
    if (tid < 4u) tgInjW[tid] = injW[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = lane >> 4u;
    uint b   = lane & 15u;
    uint row = tg * 8u + sg * 2u + sub;
    if (row >= 2048u) return;

    float total = 0.0f;
    for (uint slot = 0u; slot < 9u; ++slot) {
        device const uchar* dBase = (tgShardBit[slot] != 0u) ? shard3 : shard2;
        float sc = e8m0_to_f32(dBase[tgScaleOff[slot] + (ulong)row * 16ul + b]) * tgWeight[slot];
        device const packed_uint4* wp = (device const packed_uint4*)(dBase + tgPackOff[slot] + (ulong)row * 256ul);
        total += mxfp4_block_dot_f4(uint4(wp[b]), midIn + slot * 128u + b * 8u) * sc;
    }
    // 16-lane half-warp reduction (4 shuffles, zero shared mem!)
    total += simd_shuffle_xor(total, 8u);
    total += simd_shuffle_xor(total, 4u);
    total += simd_shuffle_xor(total, 2u);
    total += simd_shuffle_xor(total, 1u);

    if (b == 0u) {
        hyperState[0u * 2048u + row] += total * tgInjW[0];
        hyperState[1u * 2048u + row] += total * tgInjW[1];
        hyperState[2u * 2048u + row] += total * tgInjW[2];
        hyperState[3u * 2048u + row] += total * tgInjW[3];
    }
}

// Stage 11b (legacy non-fused kept for Layer 39 parity test):
kernel void k_moe_down_sum(device const uchar* shard2     [[buffer(0)]],
                           device const uchar* shard3     [[buffer(1)]],
                           device const ExpertDesc* table [[buffer(2)]], // [257]
                           device const uint* topIdx      [[buffer(3)]], // [8]
                           device const float* topW       [[buffer(4)]], // [9] (0..7 routed, 8 shared gate)
                           device const float4* midIn     [[buffer(5)]], // [9 * 512 / 4]
                           device float* outY             [[buffer(6)]], // [2048]
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]],
                           uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= 2048u) return;

    float total = 0.0f;
    // K = 512 -> 16 MXFP4 blocks. Lanes 0..15 do half a block? Even better:
    // Each of 32 lanes handles 1 half-block (16 weights = 8 bytes = packed_uint2 = 4 float4s)!
    // That keeps ALL 32 lanes 100% busy with zero wasted lanes!
    uint b = lane >> 1u;      // block 0..15
    uint halfIdx = lane & 1u; // 0 = first 16 weights (2 uints), 1 = second 16 weights (2 uints)

    for (uint slot = 0u; slot < 9u; ++slot) {
        uint eid = (slot < 8u) ? topIdx[slot] : 256u;
        float weight = topW[slot];
        ExpertDesc ed = table[eid];
        device const uchar* dBase = ((ed.shardMask & 4u) != 0u) ? shard3 : shard2;

        float sc = e8m0_to_f32(dBase[ed.downScaleOff + (ulong)row * 16ul + b]);
        device const packed_uint2* wp = (device const packed_uint2*)(dBase + ed.downPackOff + (ulong)row * 256ul + b * 16ul + halfIdx * 8ul);
        uint2 pack = uint2(*wp);
        device const float4* xb = midIn + slot * 128u + b * 8u + halfIdx * 4u;

        uint w0 = pack.x, w1 = pack.y;
        float p = dot(float4(E2M1_LUT[w0 & 15u], E2M1_LUT[(w0>>4)&15u], E2M1_LUT[(w0>>8)&15u], E2M1_LUT[(w0>>12)&15u]), xb[0])
                + dot(float4(E2M1_LUT[(w0>>16)&15u], E2M1_LUT[(w0>>20)&15u], E2M1_LUT[(w0>>24)&15u], E2M1_LUT[(w0>>28)&15u]), xb[1])
                + dot(float4(E2M1_LUT[w1 & 15u], E2M1_LUT[(w1>>4)&15u], E2M1_LUT[(w1>>8)&15u], E2M1_LUT[(w1>>12)&15u]), xb[2])
                + dot(float4(E2M1_LUT[(w1>>16)&15u], E2M1_LUT[(w1>>20)&15u], E2M1_LUT[(w1>>24)&15u], E2M1_LUT[(w1>>28)&15u]), xb[3]);
        total += (p * sc) * weight;
    }
    total = simd_sum(total);
    if (lane == 0u) outY[row] = total;
}

// ============================================================================
// 12. GPU Argmax over 248,320 logits (2-stage fast reduction -> 4-byte readback!)
// ============================================================================
kernel void k_argmax_stage1(device const float* logits [[buffer(0)]],
                            device float* blockMax     [[buffer(1)]],
                            device uint* blockIdx      [[buffer(2)]],
                            constant uint& N           [[buffer(3)]],
                            uint tid  [[thread_position_in_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    uint stride = 256u * 256u; // 256 TGs x 256 threads = 65536
    uint start = tgid * 256u + tid;
    float bestV = -1e30f;
    uint  bestI = 0u;
    for (uint i = start; i < N; i += stride) {
        float v = logits[i];
        if (v > bestV) { bestV = v; bestI = i; }
    }
    // Warp reduce
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        blockMax[tgid] = bv;
        blockIdx[tgid] = bi;
    }
}

kernel void k_argmax_stage2(device const float* blockMax [[buffer(0)]],
                            device const uint* blockIdx  [[buffer(1)]],
                            device uint* outToken        [[buffer(2)]],
                            uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    float bestV = blockMax[tid];
    uint  bestI = blockIdx[tid];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        outToken[0] = bi;
    }
}

// ============================================================================
// 13. Fast GPU On-Load BF16 -> Q8_0 Quantizer (optional --fast-q8 mode for lm_head + HC!)
// ============================================================================
kernel void k_quantize_bf16_to_q8(device const uchar* shard [[buffer(0)]],
                                  device char* dstQ         [[buffer(1)]],
                                  device half* dstS         [[buffer(2)]],
                                  constant ulong& srcOff    [[buffer(3)]],
                                  constant uint& numBlocks  [[buffer(4)]], // total 32-element blocks
                                  uint b [[thread_position_in_grid]]) {
    if (b >= numBlocks) return;
    device const packed_ushort4* src = (device const packed_ushort4*)(shard + srcOff + (ulong)b * 64ul);
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) {
        ushort4 r = ushort4(src[i]);
        vals[i*4+0] = bf16_to_f32(r.x);
        vals[i*4+1] = bf16_to_f32(r.y);
        vals[i*4+2] = bf16_to_f32(r.z);
        vals[i*4+3] = bf16_to_f32(r.w);
        amax = max(amax, max(max(fabs(vals[i*4+0]), fabs(vals[i*4+1])),
                             max(fabs(vals[i*4+2]), fabs(vals[i*4+3]))));
    }
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dstS[b] = half(sc);
    device char* out = dstQ + (ulong)b * 32ul;
    for (int i = 0; i < 32; ++i) {
        int q = int(rint(vals[i] * inv));
        out[i] = char(clamp(q, -127, 127));
    }
}

// ============================================================================
// 14. Fast GPU On-Load BF16 -> Symmetric Q4_0 Quantizer + Q4_0 GEMV for lm_head!
//     Shrinks lm_head from 1,017 MB -> 286 MB (saves ~731 MB/token -> ~175+ tok/s!)
//     Block size = 32: 16 bytes packed uint8 (signed -8..+7 offset by +8) + 1 half scale
// ============================================================================
kernel void k_quantize_bf16_to_q4(device const uchar* shard [[buffer(0)]],
                                  device uchar* dstQ        [[buffer(1)]], // [numBlocks * 16]
                                  device half* dstS         [[buffer(2)]], // [numBlocks]
                                  constant ulong& srcOff    [[buffer(3)]],
                                  constant uint& numBlocks  [[buffer(4)]],
                                  uint b [[thread_position_in_grid]]) {
    if (b >= numBlocks) return;
    device const packed_ushort4* src = (device const packed_ushort4*)(shard + srcOff + (ulong)b * 64ul);
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) {
        ushort4 r = ushort4(src[i]);
        vals[i*4+0] = bf16_to_f32(r.x);
        vals[i*4+1] = bf16_to_f32(r.y);
        vals[i*4+2] = bf16_to_f32(r.z);
        vals[i*4+3] = bf16_to_f32(r.w);
        amax = max(amax, max(max(fabs(vals[i*4+0]), fabs(vals[i*4+1])),
                             max(fabs(vals[i*4+2]), fabs(vals[i*4+3]))));
    }
    float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
    float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    dstS[b] = half(sc);
    device uchar* out = dstQ + (ulong)b * 16ul;
    for (int i = 0; i < 16; ++i) {
        int q0 = clamp(int(rint(vals[i*2+0] * inv)), -7, 7) + 8;
        int q1 = clamp(int(rint(vals[i*2+1] * inv)), -7, 7) + 8;
        out[i] = uchar((q0 & 15) | ((q1 & 15) << 4));
    }
}

kernel void k_q4_gemv(device const uint4* Wq         [[buffer(0)]], // 16 bytes = 32 Q4 weights/block
                      device const half* Ws          [[buffer(1)]], // [M, K/32]
                      device const float4* X         [[buffer(2)]],
                      device float* Y                [[buffer(3)]],
                      constant Q8GemvParams& p       [[buffer(4)]],
                      texture1d<half, access::read> lut [[texture(0)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]],
                      uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)Kb;
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        acc += q4_block_dot_f4(rowW[b], X + b * 8u) * sc;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}


// ============================================================================
// 15. BRANCHLESS HALF4-INTERLEAVED BATCHED (B = 1..4) & EXACT QWEN4 MTP KERNELS
//     - Activations packed as half4[K] (1 coalesced 8B load = all 4 tokens!)
//     - ZERO branches inside inner loops, 2x Apple Silicon FP16 FMA throughput,
//       half the L1/L2 cache footprint, 100% threadgroup-resident MoE dedup!
// ============================================================================

struct H4Pair { half4 a; half4 b; }; // 16 bytes = 1 coalesced 128-bit load!

struct EmbedBParams {
    ulong embedByteOff;
    uint  B;
    uint  tokIds[4];
};

struct EmbedFromBufParams {
    ulong embedByteOff;
    uint  tokIndex;
    uint  pad;
};

kernel void k_embed_repeat4_b(device const uchar* shard [[buffer(0)]],
                              device float* hyperOut    [[buffer(1)]], // [B * 8192]
                              constant EmbedBParams& p  [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= p.B) return;
    device const ushort* row = (device const ushort*)(shard + p.embedByteOff + (ulong)p.tokIds[t] * 4096ul);
    float v = bf16_to_f32(row[d]);
    uint base = t * 8192u;
    hyperOut[base + 0u * 2048u + d] = v;
    hyperOut[base + 1u * 2048u + d] = v;
    hyperOut[base + 2u * 2048u + d] = v;
    hyperOut[base + 3u * 2048u + d] = v;
}

kernel void k_embed_single_b(device const uchar* shard [[buffer(0)]],
                             device float* embOut      [[buffer(1)]], // [B * 2048]
                             constant EmbedBParams& p  [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, t = gid.y;
    if (d >= 2048u || t >= p.B) return;
    device const ushort* row = (device const ushort*)(shard + p.embedByteOff + (ulong)p.tokIds[t] * 4096ul);
    embOut[t * 2048u + d] = bf16_to_f32(row[d]);
}

kernel void k_embed_single_from_buf(device const uchar* shard      [[buffer(0)]],
                                    device const uint* tokBuf      [[buffer(1)]],
                                    device float* embOut           [[buffer(2)]], // [2048]
                                    constant EmbedFromBufParams& p [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid >= 2048u) return;
    uint tokId = tokBuf[p.tokIndex];
    device const ushort* row = (device const ushort*)(shard + p.embedByteOff + (ulong)tokId * 4096ul);
    embOut[gid] = bf16_to_f32(row[gid]);
}

kernel void k_copy_float4(device const float4* src [[buffer(0)]],
                          device float4* dst       [[buffer(1)]],
                          constant uint& srcOff4   [[buffer(2)]],
                          constant uint& count4    [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count4) return;
    dst[gid] = src[srcOff4 + gid];
}

// Fast 1-us packer: [B, K] float -> [K] half4 (zero-pads unused lanes >= B!)
kernel void k_pack_f32_to_h4(device const float* src [[buffer(0)]],
                             device half4* dst       [[buffer(1)]],
                             constant uint2& p       [[buffer(2)]], // x=K, y=B
                             uint k [[thread_position_in_grid]]) {
    if (k >= p.x) return;
    uint K = p.x, B = p.y;
    half h0 = half(src[k]);
    half h1 = (B > 1u) ? half(src[K + k])      : 0.0h;
    half h2 = (B > 2u) ? half(src[2u * K + k]) : 0.0h;
    half h3 = (B > 3u) ? half(src[3u * K + k]) : 0.0h;
    dst[k] = half4(h0, h1, h2, h3);
}

// Batched Group RMSNorm -> writes float Y[B, G*D] AND optional interleaved half4 yH4[G*D]!
struct GroupRmsBParams {
    ulong wByteOff;
    uint  G;
    uint  D;
    float eps;
    uint  B;
    uint  writeH4;
};

kernel void k_group_rmsnorm_b(device const float* X        [[buffer(0)]],
                              device const uchar* shard    [[buffer(1)]],
                              device float* Y              [[buffer(2)]],
                              device half* yH4             [[buffer(3)]], // [G*D * 4] halves
                              constant GroupRmsBParams& p  [[buffer(4)]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem[8];
    uint g = tgid.x;
    uint t = tgid.y;
    uint wBase = g * p.D;
    uint xBase = t * (p.G * p.D) + wBase;
    float sumSq = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = X[xBase + i];
        sumSq += v * v;
    }
    float sgSum = simd_sum(sumSq);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
        smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = smem[0];
    device const ushort* W = (device const ushort*)(shard + p.wByteOff);
    for (uint i = tid; i < p.D; i += 256u) {
        float val = X[xBase + i] * invRms * (1.0f + bf16_to_f32(W[wBase + i]));
        Y[xBase + i] = val;
        if (p.writeH4 != 0u) {
            uint grp = t >> 2u;
            uint sub = t & 3u;
            uint hOff = (grp * (p.G * p.D) + wBase + i) * 4u;
            yH4[hOff + sub] = half(val);
            if (sub == 0u) {
                uint rem = p.B - (grp << 2u);
                if (rem < 2u) yH4[hOff + 1u] = 0.0h;
                if (rem < 3u) yH4[hOff + 2u] = 0.0h;
                if (rem < 4u) yH4[hOff + 3u] = 0.0h;
            }
        }
    }
}


// Batched HC Down + Inject (BF16 & Q8): reads interleaved Xh[8192] half4, writes hcMidH4[256] half4 + injW[B*4]!
struct HcDownInjBParams {
    ulong downOff;
    ulong injOff;
    uint  hasInj;
    uint  B;
};

kernel void k_hc_down_inj_bf16_b(device const uchar* shardDown [[buffer(0)]],
                                 device const uchar* shardInj  [[buffer(1)]],
                                 device const half4* Xh        [[buffer(2)]], // [8192] half4 (64 KiB!)
                                 device half4* hcMidH4Out      [[buffer(3)]], // [256] half4
                                 device float* injWOut         [[buffer(4)]], // [B * 4]
                                 constant HcDownInjBParams& p  [[buffer(5)]],
                                 uint tid  [[thread_position_in_threadgroup]],
                                 uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 red4[8];
    bool isInj = (tgid >= 256u);
    uint row = isInj ? (tgid - 256u) : tgid;
    device const uchar* base = isInj ? (shardInj + p.injOff) : (shardDown + p.downOff);
    device const packed_ushort4* rowW = (device const packed_ushort4*)(base + (ulong)row * 16384ul);

    float4 acc = float4(0.0f);
    for (uint k4 = tid; k4 < 2048u; k4 += 256u) {
        ushort4 raw = ushort4(rowW[k4]);
        device const half4* xk = Xh + k4 * 4u;
        acc = fma(float4(xk[0]), bf16_to_f32(raw.x), acc);
        acc = fma(float4(xk[1]), bf16_to_f32(raw.y), acc);
        acc = fma(float4(xk[2]), bf16_to_f32(raw.z), acc);
        acc = fma(float4(xk[3]), bf16_to_f32(raw.w), acc);
    }
    float4 s4 = simd_sum(acc);
    if ((tid & 31u) == 0u) red4[tid >> 5u] = s4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 tot = (red4[0]+red4[1]+red4[2]+red4[3]+red4[4]+red4[5]+red4[6]+red4[7]) * 0.25f;
        if (isInj) {
            injWOut[0u * 4u + row] = 2.0f * sigmoid_f32(tot.x);
            if (p.B > 1u) injWOut[1u * 4u + row] = 2.0f * sigmoid_f32(tot.y);
            if (p.B > 2u) injWOut[2u * 4u + row] = 2.0f * sigmoid_f32(tot.z);
            if (p.B > 3u) injWOut[3u * 4u + row] = 2.0f * sigmoid_f32(tot.w);
        } else {
            hcMidH4Out[row] = half4(silu_f32(tot.x),
                                    p.B > 1u ? silu_f32(tot.y) : 0.0f,
                                    p.B > 2u ? silu_f32(tot.z) : 0.0f,
                                    p.B > 3u ? silu_f32(tot.w) : 0.0f);
        }
    }
}


kernel void k_hc_down_inj_q8_b(device const uint4* downQ     [[buffer(0)]],
                               device const half*  downS     [[buffer(1)]],
                               device const uchar* shardInj  [[buffer(2)]],
                               device const half4* Xh        [[buffer(3)]], // [8192] half4
                               device half4* hcMidH4Out      [[buffer(4)]], // [256] half4
                               device float* injWOut         [[buffer(5)]], // [B * 4]
                               constant HcDownInjBParams& p  [[buffer(6)]],
                               uint tid  [[thread_position_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 red4[8];
    bool isInj = (tgid >= 256u);
    float4 acc = float4(0.0f);
    if (isInj) {
        uint row = tgid - 256u;
        device const packed_ushort4* rowW = (device const packed_ushort4*)(shardInj + p.injOff + (ulong)row * 16384ul);
        for (uint k4 = tid; k4 < 2048u; k4 += 256u) {
            ushort4 raw = ushort4(rowW[k4]);
            device const half4* xk = Xh + k4 * 4u;
            acc = fma(float4(xk[0]), bf16_to_f32(raw.x), acc);
            acc = fma(float4(xk[1]), bf16_to_f32(raw.y), acc);
            acc = fma(float4(xk[2]), bf16_to_f32(raw.z), acc);
            acc = fma(float4(xk[3]), bf16_to_f32(raw.w), acc);
        }
    } else {
        uint row = tgid;
        float sc = float(downS[(ulong)row * 256ul + tid]);
        uint4 p0 = downQ[(ulong)row * 512ul + tid * 2u + 0u];
        uint4 p1 = downQ[(ulong)row * 512ul + tid * 2u + 1u];
        device const H4Pair* xp = (device const H4Pair*)(Xh + tid * 32u);
        half4 blk = half4(0.0h);
        uint words[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
        for (int i = 0; i < 8; ++i) {
            char4 q = as_type<char4>(words[i]);
            H4Pair x0 = xp[i * 2 + 0];
            H4Pair x1 = xp[i * 2 + 1];
            blk = fma(half4(half(q.x)), x0.a, blk);
            blk = fma(half4(half(q.y)), x0.b, blk);
            blk = fma(half4(half(q.z)), x1.a, blk);
            blk = fma(half4(half(q.w)), x1.b, blk);
        }
        acc = float4(blk) * sc;
    }
    float4 s4 = simd_sum(acc);
    if ((tid & 31u) == 0u) red4[tid >> 5u] = s4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 tot = (red4[0]+red4[1]+red4[2]+red4[3]+red4[4]+red4[5]+red4[6]+red4[7]) * 0.25f;
        if (isInj) {
            uint row = tgid - 256u;
            injWOut[0u * 4u + row] = 2.0f * sigmoid_f32(tot.x);
            if (p.B > 1u) injWOut[1u * 4u + row] = 2.0f * sigmoid_f32(tot.y);
            if (p.B > 2u) injWOut[2u * 4u + row] = 2.0f * sigmoid_f32(tot.z);
            if (p.B > 3u) injWOut[3u * 4u + row] = 2.0f * sigmoid_f32(tot.w);
        } else {
            hcMidH4Out[tgid] = half4(silu_f32(tot.x),
                                     p.B > 1u ? silu_f32(tot.y) : 0.0f,
                                     p.B > 2u ? silu_f32(tot.z) : 0.0f,
                                     p.B > 3u ? silu_f32(tot.w) : 0.0f);
        }
    }
}


// Batched HC Up + Stream Mix -> writes interleaved mixedOutH4[2048] half4 (16 KiB!) directly!
struct HcUpBParams {
    ulong wUpByteOff;
    uint  B;
    uint  pad;
};

kernel void k_hc_up_and_mix_b(device const uchar* shard       [[buffer(0)]],
                              device const half4* hcMidH4     [[buffer(1)]], // [256] half4 (2 KiB!)
                              device const float* hyperNormed [[buffer(2)]], // [B * 8192]
                              device half4* mixedOutH4        [[buffer(3)]], // [2048] half4 (16 KiB!)
                              device half* mixedOutF16        [[buffer(4)]], // [B * 2048] half (for 1-tok MoE!)
                              constant HcUpBParams& p         [[buffer(5)]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint tg   [[threadgroup_position_in_grid]]) {
    uint col = tg * 8u + sg;
    if (col >= 2048u) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * 2048u + col;
        device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + p.wUpByteOff + (ulong)row * 512ul);
        float4 sa = float4(0.0f);
        for (uint k4 = lane; k4 < 64u; k4 += 32u) {
            ushort4 raw = ushort4(rowW[k4]);
            device const half4* xk = hcMidH4 + k4 * 4u;
            sa = fma(float4(xk[0]), bf16_to_f32(raw.x), sa);
            sa = fma(float4(xk[1]), bf16_to_f32(raw.y), sa);
            sa = fma(float4(xk[2]), bf16_to_f32(raw.z), sa);
            sa = fma(float4(xk[3]), bf16_to_f32(raw.w), sa);
        }
        float4 v = simd_sum(sa);
        if (lane == 0u) {
            uint off = s * 2048u + col;
            acc.x += sigmoid_f32(v.x) * hyperNormed[off];
            if (p.B > 1u) acc.y += sigmoid_f32(v.y) * hyperNormed[8192u + off];
            if (p.B > 2u) acc.z += sigmoid_f32(v.z) * hyperNormed[16384u + off];
            if (p.B > 3u) acc.w += sigmoid_f32(v.w) * hyperNormed[24576u + off];
        }
    }
    if (lane == 0u) {
        acc *= 0.25f;
        half h0 = half(acc.x);
        half h1 = (p.B > 1u) ? half(acc.y) : 0.0h;
        half h2 = (p.B > 2u) ? half(acc.z) : 0.0h;
        half h3 = (p.B > 3u) ? half(acc.w) : 0.0h;
        mixedOutH4[col] = half4(h0, h1, h2, h3);
        mixedOutF16[col] = h0;
        if (p.B > 1u) mixedOutF16[2048u + col] = h1;
        if (p.B > 2u) mixedOutF16[4096u + col] = h2;
        if (p.B > 3u) mixedOutF16[6144u + col] = h3;
    }
}

kernel void k_hc_up_and_mix_q8_b(device const char4* Wq          [[buffer(0)]],
                                 device const half* Ws           [[buffer(1)]],
                                 device const half4* hcMidH4     [[buffer(2)]], // [256] half4
                                 device const float* hyperNormed [[buffer(3)]], // [B * 8192]
                                 device half4* mixedOutH4        [[buffer(4)]], // [2048] half4
                                 device half* mixedOutF16        [[buffer(5)]], // [B * 2048] half
                                 constant uint& B                [[buffer(6)]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]],
                                 uint tg   [[threadgroup_position_in_grid]]) {
    uint col = tg * 8u + sg;
    if (col >= 2048u) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * 2048u + col;
        device const char4* rowW = Wq + (ulong)row * 64ul;
        device const half*  rowS = Ws + (ulong)row * 8ul;
        float4 sa = float4(0.0f);
        for (uint k4 = lane; k4 < 64u; k4 += 32u) {
            float sc = float(rowS[k4 >> 3u]);
            char4 q = rowW[k4];
            device const half4* xk = hcMidH4 + k4 * 4u;
            half4 blk = fma(half4(half(q.x)), xk[0], half4(0.0h));
            blk = fma(half4(half(q.y)), xk[1], blk);
            blk = fma(half4(half(q.z)), xk[2], blk);
            blk = fma(half4(half(q.w)), xk[3], blk);
            sa += float4(blk) * sc;
        }
        float4 v = simd_sum(sa);
        if (lane == 0u) {
            uint off = s * 2048u + col;
            acc.x += sigmoid_f32(v.x) * hyperNormed[off];
            if (B > 1u) acc.y += sigmoid_f32(v.y) * hyperNormed[8192u + off];
            if (B > 2u) acc.z += sigmoid_f32(v.z) * hyperNormed[16384u + off];
            if (B > 3u) acc.w += sigmoid_f32(v.w) * hyperNormed[24576u + off];
        }
    }
    if (lane == 0u) {
        acc *= 0.25f;
        half h0 = half(acc.x);
        half h1 = (B > 1u) ? half(acc.y) : 0.0h;
        half h2 = (B > 2u) ? half(acc.z) : 0.0h;
        half h3 = (B > 3u) ? half(acc.w) : 0.0h;
        mixedOutH4[col] = half4(h0, h1, h2, h3);
        mixedOutF16[col] = h0;
        if (B > 1u) mixedOutF16[2048u + col] = h1;
        if (B > 2u) mixedOutF16[4096u + col] = h2;
        if (B > 3u) mixedOutF16[6144u + col] = h3;
    }
}

// Branchless half4-interleaved MXFP4 GEMV with 128-bit H4Pair loads!
struct Mxfp4GemvBParams {
    ulong packByteOff;
    ulong scaleByteOff;
    uint  M;
    uint  K;
    uint  B;
    uint  pad;
};

// Hardware TMU 1D texture dequantizer for half4 (246-260 GB/s at B=4, +22..42% faster, 0.00e+00 err!)
inline half4 mxfp4_block_dot_h4(uint4 pack, device const half4* xb, texture1d<half, access::read> lut) {
    device const H4Pair* xp = (device const H4Pair*)xb;
    half4 blk = half4(0.0h);
    uint ws[4] = { pack.x, pack.y, pack.z, pack.w };
    for (int i = 0; i < 4; ++i) {
        uchar4 u = as_type<uchar4>(ws[i]);
        int o = i * 4;
        half2 d0 = lut.read(uint(u.x)).xy, d1 = lut.read(uint(u.y)).xy;
        half2 d2 = lut.read(uint(u.z)).xy, d3 = lut.read(uint(u.w)).xy;
        H4Pair x0 = xp[o + 0], x1 = xp[o + 1], x2 = xp[o + 2], x3 = xp[o + 3];
        blk = fma(half4(d0.x), x0.a, blk); blk = fma(half4(d0.y), x0.b, blk);
        blk = fma(half4(d1.x), x1.a, blk); blk = fma(half4(d1.y), x1.b, blk);
        blk = fma(half4(d2.x), x2.a, blk); blk = fma(half4(d2.y), x2.b, blk);
        blk = fma(half4(d3.x), x3.a, blk); blk = fma(half4(d3.y), x3.b, blk);
    }
    return blk;
}

// Ultra-fast single-token MXFP4 block dot: ONLY 4x 128-bit loads + constant E2M1_LUT + 8x float4 dots!
inline float mxfp4_block_dot_h1(uint4 pack, device const H4Pair* xp, texture1d<half, access::read> lut) {
    (void)lut;
    float blk = 0.0f;
    uint ws[4] = { pack.x, pack.y, pack.z, pack.w };
    for (int i = 0; i < 4; ++i) {
        uint w = ws[i];
        H4Pair x = xp[i];
        float4 w0 = float4(E2M1_LUT[ w        & 15u], E2M1_LUT[(w >>  4) & 15u],
                           E2M1_LUT[(w >>  8) & 15u], E2M1_LUT[(w >> 12) & 15u]);
        float4 w1 = float4(E2M1_LUT[(w >> 16) & 15u], E2M1_LUT[(w >> 20) & 15u],
                           E2M1_LUT[(w >> 24) & 15u], E2M1_LUT[(w >> 28) & 15u]);
        blk += dot(w0, float4(x.a)) + dot(w1, float4(x.b));
    }
    return blk;
}

kernel void k_mxfp4_gemv_b(device const uchar* shard      [[buffer(0)]],
                           device const half4* Xh         [[buffer(1)]], // [K] half4
                           device float* Y                [[buffer(2)]], // [B * M]
                           constant Mxfp4GemvBParams& p   [[buffer(3)]],
                           texture1d<half, access::read> lut [[texture(0)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]],
                           uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        half4 blk = mxfp4_block_dot_h4(uint4(rowWp[b]), Xh + b * 32u, lut);
        acc += float4(blk) * scale;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        uint st = (p.pad != 0u) ? p.pad : p.M;
        Y[row] = v.x;
        if (p.B > 1u) Y[st + row] = v.y;
        if (p.B > 2u) Y[2u * st + row] = v.z;
        if (p.B > 3u) Y[3u * st + row] = v.w;
    }
}

kernel void k_mxfp4_gemv_hc_inject_b(device const uchar* shard      [[buffer(0)]],
                                     device const half4* Xh         [[buffer(1)]], // [K] half4
                                     device float* hyperState       [[buffer(2)]], // [B * 8192]
                                     device const float* injW       [[buffer(3)]], // [B * 4]
                                     constant Mxfp4GemvBParams& p   [[buffer(4)]],
                                     texture1d<half, access::read> lut [[texture(0)]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        half4 blk = mxfp4_block_dot_h4(uint4(rowWp[b]), Xh + b * 32u, lut);
        acc += float4(blk) * scale;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        hyperState[0u * 2048u + row] += v.x * injW[0]; hyperState[1u * 2048u + row] += v.x * injW[1];
        hyperState[2u * 2048u + row] += v.x * injW[2]; hyperState[3u * 2048u + row] += v.x * injW[3];
        if (p.B > 1u) {
            hyperState[8192u + 0u * 2048u + row] += v.y * injW[4]; hyperState[8192u + 1u * 2048u + row] += v.y * injW[5];
            hyperState[8192u + 2u * 2048u + row] += v.y * injW[6]; hyperState[8192u + 3u * 2048u + row] += v.y * injW[7];
        }
        if (p.B > 2u) {
            hyperState[16384u + 0u * 2048u + row] += v.z * injW[8];  hyperState[16384u + 1u * 2048u + row] += v.z * injW[9];
            hyperState[16384u + 2u * 2048u + row] += v.z * injW[10]; hyperState[16384u + 3u * 2048u + row] += v.z * injW[11];
        }
        if (p.B > 3u) {
            hyperState[24576u + 0u * 2048u + row] += v.w * injW[12]; hyperState[24576u + 1u * 2048u + row] += v.w * injW[13];
            hyperState[24576u + 2u * 2048u + row] += v.w * injW[14]; hyperState[24576u + 3u * 2048u + row] += v.w * injW[15];
        }
    }
}


struct Mxfp4ConvBParams {
    ulong packByteOff;
    ulong scaleByteOff;
    ulong convWByteOff;
    uint  M;
    uint  K;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[4];
};

kernel void k_mxfp4_gemv_conv_silu_b(device const uchar* shard      [[buffer(0)]],
                                     device const uchar* shardConv  [[buffer(1)]],
                                     device const half4* Xh         [[buffer(2)]], // [K] half4
                                     device float* Y                [[buffer(3)]], // [B * 8192]
                                     device float* convStates       [[buffer(4)]], // [5 * 3 * 8192]
                                     constant Mxfp4ConvBParams& p   [[buffer(5)]],
                                     texture1d<half, access::read> lut [[texture(0)]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        half4 blk = mxfp4_block_dot_h4(uint4(rowWp[b]), Xh + b * 32u, lut);
        acc += float4(blk) * scale;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);
        ushort4 rw = ushort4(wAll[row]);
        float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
        ulong inBase = (ulong)p.inSlot * 24576ul;
        float h0 = convStates[inBase + 0u * 8192u + row];
        float h1 = convStates[inBase + 1u * 8192u + row];
        float h2 = convStates[inBase + 2u * 8192u + row];
        float vals[4] = { v.x, v.y, v.z, v.w };
        for (uint t = 0u; t < p.B; ++t) {
            float cur = vals[t];
            Y[t * 8192u + row] = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur);
            h0 = h1; h1 = h2; h2 = cur;
            if (p.writeAll != 0u || t + 1u == p.B) {
                ulong oBase = (ulong)p.outSlots[t] * 24576ul;
                convStates[oBase + 0u * 8192u + row] = h0;
                convStates[oBase + 1u * 8192u + row] = h1;
                convStates[oBase + 2u * 8192u + row] = h2;
            }
        }
    }
}


// Batched DeltaNet Recurrent Step -> writes interleaved coreOutH4[4096] half4 directly!
struct DeltaNetStepBParams {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[4];
};

// Keep plain decoding on its existing arithmetic. MTP uses a consistent sum
// order for batch prefill, fallback decode, and draft verification.
#define QWEN4_DELTANET_STEP_B k_deltanet_step_b
#define QWEN4_DELTANET_STEP_B_MTP 0
#include "qwen4_deltanet_step_b.h"
#undef QWEN4_DELTANET_STEP_B_MTP
#undef QWEN4_DELTANET_STEP_B

#define QWEN4_DELTANET_STEP_B k_deltanet_step_b_mtp
#define QWEN4_DELTANET_STEP_B_MTP 1
#include "qwen4_deltanet_step_b.h"
#undef QWEN4_DELTANET_STEP_B_MTP
#undef QWEN4_DELTANET_STEP_B

// Batched PLE Gate & Dilated Causal Conv1d
kernel void k_ple_gate_b(device const float* keyNormed   [[buffer(0)]],
                         device const float* queryNormed [[buffer(1)]],
                         device const float* pleVal      [[buffer(2)]],
                         device float* gatedVal          [[buffer(3)]],
                         uint tid   [[thread_index_in_threadgroup]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem[8];
    uint s = tgid.x, t = tgid.y;
    uint base = t * 8192u + s * 2048u;
    uint vBase = t * 2048u;
    float d = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) d += keyNormed[base + i] * queryNormed[base + i];
    float sgSum = simd_sum(d);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g = (smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]) * rsqrt(2048.0f);
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        g = sqrt(max(fabs(g), 1e-6f)) * sgn;
        smem[0] = sigmoid_f32(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = smem[0];
    for (uint i = tid; i < 2048u; i += 256u) gatedVal[base + i] = gate * pleVal[vBase + i];
}

struct PleConvBParams {
    ulong convWByteOff;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[4];
};

kernel void k_ple_dilated_conv_add_b(device float* hyperState      [[buffer(0)]],
                                     device const float* gatedVal  [[buffer(1)]],
                                     device const float* gvNormed  [[buffer(2)]],
                                     device float* convHists       [[buffer(3)]],
                                     device const uchar* shard     [[buffer(4)]],
                                     constant PleConvBParams& p    [[buffer(5)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    ulong inBase = (ulong)p.inSlot * 73728ul;
    float h[9];
    for (uint i = 0u; i < 9u; ++i) h[i] = convHists[inBase + i * 8192u + gid];

    for (uint t = 0u; t < p.B; ++t) {
        float cur = gvNormed[t * 8192u + gid];
        float c = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        hyperState[t * 8192u + gid] += gatedVal[t * 8192u + gid] + silu_f32(c);
        for (uint i = 0u; i < 8u; ++i) h[i] = h[i + 1u];
        h[8] = cur;
        if (p.writeAll != 0u || t + 1u == p.B) {
            ulong oBase = (ulong)p.outSlots[t] * 73728ul;
            for (uint i = 0u; i < 9u; ++i) convHists[oBase + i * 8192u + gid] = h[i];
        }
    }
}


// Batched QSA Prep KV + Causal Attend -> writes interleaved coreOutH4[4096] half4 directly!
kernel void k_qsa_prep_kv_b(device const float* qRaw      [[buffer(0)]],
                            device const float* kRaw      [[buffer(1)]],
                            device const float* vRaw      [[buffer(2)]],
                            device const uchar* shard     [[buffer(3)]],
                            device float* qOut            [[buffer(4)]],
                            device float* gateOut         [[buffer(5)]],
                            device half* kCache           [[buffer(6)]],
                            device half* vCache           [[buffer(7)]],
                            constant QsaPrepParams& p     [[buffer(8)]],
                            uint d     [[thread_index_in_threadgroup]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y;
    uint pos = p.pos + t;

    bool isQ = (tgid.x < 16u);
    uint h = isQ ? tgid.x : (tgid.x - 16u);
    float x = isQ ? qRaw[t * 8192u + h * 512u + d] : kRaw[t * 512u + h * 256u + d];
    if (isQ) gateOut[t * 4096u + h * 256u + d] = qRaw[t * 8192u + h * 512u + 256u + d];

    float sq = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        red[0] = rsqrt(tot / 256.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong nOff = isQ ? p.qNormOff : p.kNormOff;
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + nOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(pos) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    if (isQ) {
        qOut[t * 4096u + h * 256u + d] = y;
    } else {
        ulong dstOff = ((ulong)h * (ulong)p.maxSeq + (ulong)pos) * 256ul + d;
        kCache[dstOff] = half(y);
        vCache[dstOff] = half(vRaw[t * 512u + h * 256u + d]);
    }
}

struct QsaAttnBParams {
    uint seqLen;
    uint maxSeq;
    uint budget;
    uint B;
};

kernel void k_qsa_attend_b(device const float* qIn        [[buffer(0)]],
                           device const float* gateIn     [[buffer(1)]],
                           device const half* kCache      [[buffer(2)]],
                           device const half* vCache      [[buffer(3)]],
                           device half* attnOutH4         [[buffer(4)]], // [4096 * 4] halves!
                           constant QsaAttnBParams& p     [[buffer(5)]],
                           uint lane  [[thread_index_in_simdgroup]],
                           uint sg    [[simdgroup_index_in_threadgroup]],
                           uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float  smM[8];
    threadgroup float  smL[8];
    threadgroup float4 smO0[8][32];
    threadgroup float4 smO1[8][32];

    uint h = tgid.x, bi = tgid.y;
    uint seqLenT = p.seqLen + bi;
    uint kvh = h >> 3u;
    device const float4* qHead4 = (device const float4*)(qIn + bi * 4096u + h * 256u);
    float4 q0 = qHead4[lane * 2u + 0u] * 0.0625f;
    float4 q1 = qHead4[lane * 2u + 1u] * 0.0625f;

    device const half4* kBase = (device const half4*)(kCache + (ulong)kvh * (ulong)p.maxSeq * 256ul);
    device const half4* vBase = (device const half4*)(vCache + (ulong)kvh * (ulong)p.maxSeq * 256ul);

    uint startT = (seqLenT > p.budget) ? (seqLenT - p.budget) : 0u;
    float mMax = -1e30f;
    float lSum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint t = startT + sg; t < seqLenT; t += 8u) {
        device const half4* kt = kBase + (ulong)t * 64ul;
        device const half4* vt = vBase + (ulong)t * 64ul;
        float score = simd_sum(dot(q0, float4(kt[lane * 2u])) + dot(q1, float4(kt[lane * 2u + 1u])));
        float mNew = max(mMax, score);
        float alpha = exp(mMax - mNew);
        float w = exp(score - mNew);
        lSum = lSum * alpha + w;
        o0 = o0 * alpha + w * float4(vt[lane * 2u]);
        o1 = o1 * alpha + w * float4(vt[lane * 2u + 1u]);
        mMax = mNew;
    }

    if (lane == 0u) { smM[sg] = mMax; smL[sg] = lSum; }
    smO0[sg][lane] = o0;
    smO1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gMax = -1e30f;
        for (uint s = 0u; s < 8u; ++s) gMax = max(gMax, smM[s]);
        float gL = 0.0f;
        float4 gO0 = float4(0.0f), gO1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (smL[s] > 0.0f) {
                float sc = exp(smM[s] - gMax);
                gL  += smL[s] * sc;
                gO0 += smO0[s][lane] * sc;
                gO1 += smO1[s][lane] * sc;
            }
        }
        float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
        float4 r0 = gO0 * invL, r1 = gO1 * invL;
        device const float4* gt4 = (device const float4*)(gateIn + bi * 4096u + h * 256u);
        float4 g0 = gt4[lane * 2u], g1 = gt4[lane * 2u + 1u];
        float vals[8] = {
            r0.x * sigmoid_f32(g0.x), r0.y * sigmoid_f32(g0.y), r0.z * sigmoid_f32(g0.z), r0.w * sigmoid_f32(g0.w),
            r1.x * sigmoid_f32(g1.x), r1.y * sigmoid_f32(g1.y), r1.z * sigmoid_f32(g1.z), r1.w * sigmoid_f32(g1.w)
        };
        uint dBase = h * 256u + lane * 8u;
        for (uint i = 0u; i < 8u; ++i) {
            uint hOff = (dBase + i) * 4u;
            attnOutH4[hOff + bi] = half(vals[i]);
            if (bi == 0u) {
                if (p.B < 2u) attnOutH4[hOff + 1u] = 0.0h;
                if (p.B < 3u) attnOutH4[hOff + 2u] = 0.0h;
                if (p.B < 4u) attnOutH4[hOff + 3u] = 0.0h;
            }
        }
    }
}


// Batched MoE Router + Shared Gate (BF16, reads interleaved Xh[2048] half4!)
struct RouterGemvBParams {
    ulong routerOff;
    ulong sharedOff;
    uint  B;
    uint  pad;
};

kernel void k_router_gemv_fused_b(device const uchar* shardR    [[buffer(0)]],
                                  device const uchar* shardS    [[buffer(1)]],
                                  device const half4* Xh        [[buffer(2)]], // [2048] half4
                                  device float* routerLogits    [[buffer(3)]], // [B * 256]
                                  device float* sharedRaw       [[buffer(4)]], // [B]
                                  constant RouterGemvBParams& p [[buffer(5)]],
                                  uint tid  [[thread_position_in_threadgroup]],
                                  uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 red4[4];
    bool isSh = (tgid == 256u);
    device const packed_ushort4* rowW = isSh
        ? (device const packed_ushort4*)(shardS + p.sharedOff)
        : (device const packed_ushort4*)(shardR + p.routerOff + (ulong)tgid * 4096ul);
    float4 acc = float4(0.0f);
    for (uint k4 = tid; k4 < 512u; k4 += 128u) {
        ushort4 raw = ushort4(rowW[k4]);
        device const half4* xk = Xh + k4 * 4u;
        acc = fma(float4(xk[0]), bf16_to_f32(raw.x), acc);
        acc = fma(float4(xk[1]), bf16_to_f32(raw.y), acc);
        acc = fma(float4(xk[2]), bf16_to_f32(raw.z), acc);
        acc = fma(float4(xk[3]), bf16_to_f32(raw.w), acc);
    }
    float4 s4 = simd_sum(acc);
    if ((tid & 31u) == 0u) red4[tid >> 5u] = s4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 tot = red4[0]+red4[1]+red4[2]+red4[3];
        if (isSh) {
            sharedRaw[0] = tot.x;
            if (p.B > 1u) sharedRaw[1] = tot.y;
            if (p.B > 2u) sharedRaw[2] = tot.z;
            if (p.B > 3u) sharedRaw[3] = tot.w;
        } else {
            routerLogits[0u * 256u + tgid] = tot.x;
            if (p.B > 1u) routerLogits[1u * 256u + tgid] = tot.y;
            if (p.B > 2u) routerLogits[2u * 256u + tgid] = tot.z;
            if (p.B > 3u) routerLogits[3u * 256u + tgid] = tot.w;
        }
    }
}


// 100% THREADGROUP-RESIDENT GPU Softmax + Top-8 + Expert Dedup (ZERO device linear-search stalls!)
struct UniqExpert {
    uint   eid;
    uint   tokMask;
    uint   pad0;
    uint   pad1;
    float4 w4; // w4[t] = routing weight (or shared sigmoid gate) if active, 0.0f if inactive!
};

struct RouterDedupParams {
    uint B;
    uint includeShared;
};

// ZERO-BARRIER PARALLEL-WARP Softmax + Top-8 + O(1) Prefix-Sum Dedup!
// All B<=4 tokens run SIMULTANEOUSLY in 4 SIMD-groups (8 logits/lane in registers, 0 barriers in top-8!),
// then all 256 threads compact active experts in O(1) via simd_prefix_exclusive_sum!
kernel void k_router_softmax_topk_dedup_b(device const float* routerLogits [[buffer(0)]],
                                          device const float* sharedRaw    [[buffer(1)]],
                                          device float* sharedGateOut      [[buffer(2)]],
                                          device UniqExpert* uniqOut       [[buffer(3)]],
                                          device uint* numUniqOut          [[buffer(4)]],
                                          constant RouterDedupParams& p    [[buffer(5)]],
                                          uint tid  [[thread_position_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint   allIdx[4][8];
    threadgroup float  allW[4][8];
    threadgroup float  shG[4];
    threadgroup uint   tgWarpCnt[8];
    threadgroup uint   tgWarpOff[8];

    // Phase 1: SIMD-groups 0..B-1 process ALL B tokens IN PARALLEL with ZERO threadgroup barriers!
    if (sg < p.B) {
        uint t = sg;
        if (lane == 0u) {
            float g = sigmoid_f32(sharedRaw[t]);
            shG[t] = g;
            sharedGateOut[t] = g;
        }
        device const float* lg = routerLogits + t * 256u;
        float p0 = lg[lane +   0u], p1 = lg[lane +  32u], p2 = lg[lane +  64u], p3 = lg[lane +  96u];
        float p4 = lg[lane + 128u], p5 = lg[lane + 160u], p6 = lg[lane + 192u], p7 = lg[lane + 224u];

        float lMax = max(max(max(p0, p1), max(p2, p3)), max(max(p4, p5), max(p6, p7)));
        float maxL = simd_max(lMax);
        p0 = exp(p0 - maxL); p1 = exp(p1 - maxL); p2 = exp(p2 - maxL); p3 = exp(p3 - maxL);
        p4 = exp(p4 - maxL); p5 = exp(p5 - maxL); p6 = exp(p6 - maxL); p7 = exp(p7 - maxL);

        float sumE = simd_sum((p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7));
        float invE = 1.0f / sumE;
        p0 *= invE; p1 *= invE; p2 *= invE; p3 *= invE;
        p4 *= invE; p5 *= invE; p6 *= invE; p7 *= invE;

        float sumW = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float bv = p0; uint bi = lane;
            if (p1 > bv) { bv = p1; bi = lane +  32u; }
            if (p2 > bv) { bv = p2; bi = lane +  64u; }
            if (p3 > bv) { bv = p3; bi = lane +  96u; }
            if (p4 > bv) { bv = p4; bi = lane + 128u; }
            if (p5 > bv) { bv = p5; bi = lane + 160u; }
            if (p6 > bv) { bv = p6; bi = lane + 192u; }
            if (p7 > bv) { bv = p7; bi = lane + 224u; }

            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(bv, off);
                uint  oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            uint  winI = simd_broadcast_first(bi);
            float winV = simd_broadcast_first(bv);
            if (lane == 0u) {
                allIdx[t][k] = winI;
                allW[t][k]   = winV;
                sumW += winV;
            }
            if ((winI & 31u) == lane) {
                uint w8 = winI >> 5u;
                if      (w8 == 0u) p0 = -2.0f;
                else if (w8 == 1u) p1 = -2.0f;
                else if (w8 == 2u) p2 = -2.0f;
                else if (w8 == 3u) p3 = -2.0f;
                else if (w8 == 4u) p4 = -2.0f;
                else if (w8 == 5u) p5 = -2.0f;
                else if (w8 == 6u) p6 = -2.0f;
                else               p7 = -2.0f;
            }
        }
        if (lane == 0u) {
            float invS = (sumW > 0.0f) ? (1.0f / sumW) : 1.0f;
            for (uint k = 0u; k < 8u; ++k) allW[t][k] *= invS;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: All 256 threads (1 per expert e=tid) check broadcast allIdx[t][k] + O(1) prefix-sum compact!
    uint myMask = 0u;
    float4 myW4 = float4(0.0f);
    for (uint t = 0u; t < p.B; ++t) {
        for (uint k = 0u; k < 8u; ++k) {
            if (allIdx[t][k] == tid) {
                myMask |= (1u << t);
                float wt = allW[t][k];
                if      (t == 0u) myW4.x = wt;
                else if (t == 1u) myW4.y = wt;
                else if (t == 2u) myW4.z = wt;
                else              myW4.w = wt;
            }
        }
    }

    uint active  = (myMask != 0u) ? 1u : 0u;
    uint laneOff = simd_prefix_exclusive_sum(active);
    uint warpSum = simd_sum(active);
    if (lane == 0u) tgWarpCnt[sg] = warpSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        if (p.includeShared != 0u) {
            uniqOut[0].eid     = 256u;
            uniqOut[0].tokMask = (1u << p.B) - 1u;
            uniqOut[0].pad0    = 0u;
            uniqOut[0].pad1    = 0u;
            uniqOut[0].w4      = float4(shG[0], p.B > 1u ? shG[1] : 0.0f, p.B > 2u ? shG[2] : 0.0f, p.B > 3u ? shG[3] : 0.0f);
            run = 1u;
        }
        for (uint w = 0u; w < 8u; ++w) {
            tgWarpOff[w] = run;
            run += tgWarpCnt[w];
        }
        numUniqOut[0] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active != 0u) {
        uint slot = tgWarpOff[sg] + laneOff;
        uniqOut[slot].eid     = tid;
        uniqOut[slot].tokMask = myMask;
        uniqOut[slot].pad0    = 0u;
        uniqOut[slot].pad1    = 0u;
        uniqOut[slot].w4      = myW4;
    }
}

// Group work by expert. Use the FP32 dot for every routed token so the
// result does not depend on other tokens selecting the same expert.
kernel void k_moe_gate_up_swiglu_dedup(device const uchar* shard2       [[buffer(0)]],
                                       device const uchar* shard3       [[buffer(1)]],
                                       device const ExpertDesc* table   [[buffer(2)]],
                                       device const UniqExpert* uniqIn  [[buffer(3)]],
                                       device const uint* numUniqIn     [[buffer(4)]],
                                       device const half* xF16          [[buffer(5)]], // [B * 2048]
                                       device half* midOut               [[buffer(6)]], // [33 * 4 * 512]
                                       texture1d<half, access::read> lut [[texture(0)]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg   [[simdgroup_index_in_threadgroup]],
                                       uint2 tg  [[threadgroup_position_in_grid]]) {
    uint u = tg.y;
    if (u >= numUniqIn[0]) return;
    uint row = tg.x * 8u + sg;
    if (row >= 512u) return;

    UniqExpert ue = uniqIn[u];
    ExpertDesc ed = table[ue.eid];
    device const uchar* gBase = ((ed.shardMask & 1u) != 0u) ? shard3 : shard2;
    device const uchar* uBase = ((ed.shardMask & 2u) != 0u) ? shard3 : shard2;

    device const packed_uint4* gWp = (device const packed_uint4*)(gBase + ed.gatePackOff + (ulong)row * 1024ul);
    device const uchar*        gWs = gBase + ed.gateScaleOff + (ulong)row * 64ul;
    device const packed_uint4* uWp = (device const packed_uint4*)(uBase + ed.upPackOff + (ulong)row * 1024ul);
    device const uchar*        uWs = uBase + ed.upScaleOff + (ulong)row * 64ul;

    uint mask = ue.tokMask;
    for (uint active = mask; active != 0u; active &= active - 1u) {
        uint tok = ctz(active);
        device const H4Pair* x1 = (device const H4Pair*)(xF16 + tok * 2048u);
        float gAcc = 0.0f, uAcc = 0.0f;
        for (uint b = lane; b < 64u; b += 32u) {
            float gs = e8m0_to_f32(gWs[b]);
            float us = e8m0_to_f32(uWs[b]);
            device const H4Pair* xb1 = x1 + b * 4u;
            gAcc += mxfp4_block_dot_h1(uint4(gWp[b]), xb1, lut) * gs;
            uAcc += mxfp4_block_dot_h1(uint4(uWp[b]), xb1, lut) * us;
        }
        float gv = simd_sum(gAcc);
        float uv = simd_sum(uAcc);
        if (lane == 0u) midOut[(u * 4u + tok) * 512u + row] = half(silu_f32(gv) * uv);
    }
}


inline float4 mxfp4_gate_up_weights(uint word) {
    return float4(E2M1_LUT[word & 15u], E2M1_LUT[(word >> 4u) & 15u],
                  E2M1_LUT[(word >> 8u) & 15u], E2M1_LUT[(word >> 12u) & 15u]);
}

template <uint N>
inline void moe_gate_up_shared_weights(device const packed_uint4* gWp,
                                       device const packed_uint4* uWp,
                                       device const uchar* gWs, device const uchar* uWs,
                                       device const half* xF16, device half* midOut,
                                       uint mask, uint row, uint lane) {
    uint tokens[N];
    for (uint t = 0; t < N; t++) {
        tokens[t] = ctz(mask);
        mask &= mask - 1u;
    }
    float gAcc[N] = {}, uAcc[N] = {};
    for (uint block = lane; block < 64u; block += 32u) {
        uint4 gp = uint4(gWp[block]), up = uint4(uWp[block]);
        float gs = e8m0_to_f32(gWs[block]), us = e8m0_to_f32(uWs[block]);
        float gb[N] = {}, ub[N] = {};
        for (uint word = 0; word < 4u; word++) {
            float4 ga = mxfp4_gate_up_weights(gp[word]), gz = mxfp4_gate_up_weights(gp[word] >> 16u);
            float4 ua = mxfp4_gate_up_weights(up[word]), uz = mxfp4_gate_up_weights(up[word] >> 16u);
            for (uint t = 0; t < N; t++) {
                device const H4Pair* x = (device const H4Pair*)(xF16 + tokens[t] * 2048u);
                H4Pair pair = x[block * 4u + word];
                float4 a = float4(pair.a), z = float4(pair.b);
                gb[t] += dot(ga, a) + dot(gz, z);
                ub[t] += dot(ua, a) + dot(uz, z);
            }
        }
        for (uint t = 0; t < N; t++) {
            gAcc[t] += gb[t] * gs;
            uAcc[t] += ub[t] * us;
        }
    }
    for (uint t = 0; t < N; t++) {
        float g = simd_sum(gAcc[t]), u = simd_sum(uAcc[t]);
        if (lane == 0u) midOut[tokens[t] * 512u + row] = half(silu_f32(g) * u);
    }
}

// Dequantize gate/up weights once per expert row, keeping each token's FP32 reduction independent.
kernel void k_moe_gate_up_swiglu_dedup_reuse(device const uchar* shard2       [[buffer(0)]],
                                       device const uchar* shard3       [[buffer(1)]],
                                       device const ExpertDesc* table   [[buffer(2)]],
                                       device const UniqExpert* uniqIn  [[buffer(3)]],
                                       device const uint* numUniqIn     [[buffer(4)]],
                                       device const half* xF16          [[buffer(5)]], // [B * 2048]
                                       device half* midOut               [[buffer(6)]], // [33 * 4 * 512]
                                       texture1d<half, access::read> lut [[texture(0)]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg   [[simdgroup_index_in_threadgroup]],
                                       uint2 tg  [[threadgroup_position_in_grid]]) {
    uint u = tg.y;
    if (u >= numUniqIn[0]) return;
    uint row = tg.x * 8u + sg;
    if (row >= 512u) return;

    UniqExpert ue = uniqIn[u];
    ExpertDesc ed = table[ue.eid];
    device const uchar* gBase = (ed.shardMask & 1u) ? shard3 : shard2;
    device const uchar* uBase = (ed.shardMask & 2u) ? shard3 : shard2;
    device const packed_uint4* gWp = (device const packed_uint4*)(gBase + ed.gatePackOff + (ulong)row * 1024ul);
    device const packed_uint4* uWp = (device const packed_uint4*)(uBase + ed.upPackOff + (ulong)row * 1024ul);
    device const uchar* gWs = gBase + ed.gateScaleOff + (ulong)row * 64ul;
    device const uchar* uWs = uBase + ed.upScaleOff + (ulong)row * 64ul;
    device half* out = midOut + u * 4u * 512u;

    switch (popcount(ue.tokMask)) {
        case 1: {
            uint tok = ctz(ue.tokMask);
            device const H4Pair* x = (device const H4Pair*)(xF16 + tok * 2048u);
            float g = 0.0f, uAcc = 0.0f;
            for (uint block = lane; block < 64u; block += 32u) {
                device const H4Pair* xb = x + block * 4u;
                g += mxfp4_block_dot_h1(uint4(gWp[block]), xb, lut) * e8m0_to_f32(gWs[block]);
                uAcc += mxfp4_block_dot_h1(uint4(uWp[block]), xb, lut) * e8m0_to_f32(uWs[block]);
            }
            g = simd_sum(g); uAcc = simd_sum(uAcc);
            if (lane == 0u) out[tok * 512u + row] = half(silu_f32(g) * uAcc);
            break;
        }
        case 2: moe_gate_up_shared_weights<2>(gWp, uWp, gWs, uWs, xF16, out, ue.tokMask, row, lane); break;
        case 3: moe_gate_up_shared_weights<3>(gWp, uWp, gWs, uWs, xF16, out, ue.tokMask, row, lane); break;
        case 4: moe_gate_up_shared_weights<4>(gWp, uWp, gWs, uWs, xF16, out, ue.tokMask, row, lane); break;
    }
}


// Deduplicated MoE Down + Weighted Sum + HC Inject, with the same FP32 dot for every token.
kernel void k_moe_down_sum_hc_inject_dedup(device const uchar* shard2       [[buffer(0)]],
                                           device const uchar* shard3       [[buffer(1)]],
                                           device const ExpertDesc* table   [[buffer(2)]],
                                           device const UniqExpert* uniqIn  [[buffer(3)]],
                                           device const uint* numUniqIn     [[buffer(4)]],
                                           device const half* midIn        [[buffer(5)]], // [33 * 4 * 512]
                                           device float* hyperState         [[buffer(6)]], // [B * 8192]
                                           device const float* injW         [[buffer(7)]], // [B * 4]
                                           constant uint& B                 [[buffer(8)]],
                                           texture1d<half, access::read> lut [[texture(0)]],
                                           uint tid  [[thread_position_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg   [[simdgroup_index_in_threadgroup]],
                                           uint tg   [[threadgroup_position_in_grid]]) {
    threadgroup ulong  tgPackOff[33];
    threadgroup ulong  tgScaleOff[33];
    threadgroup uint   tgShardBit[33];
    threadgroup uint   tgMask[33];
    threadgroup float4 tgW4[33];
    threadgroup float  tgInjW[16];

    uint nU = numUniqIn[0];
    if (tid < 16u && tid < B * 4u) tgInjW[tid] = injW[tid];
    if (tid < nU) {
        UniqExpert ue = uniqIn[tid];
        ExpertDesc ed = table[ue.eid];
        tgPackOff[tid]  = ed.downPackOff;
        tgScaleOff[tid] = ed.downScaleOff;
        tgShardBit[tid] = (ed.shardMask >> 2u) & 1u;
        tgMask[tid]     = ue.tokMask;
        tgW4[tid]       = ue.w4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = lane >> 4u;
    uint b   = lane & 15u;
    uint row = tg * 8u + sg * 2u + sub;
    if (row >= 2048u) return;

    float4 total = float4(0.0f);
    for (uint u = 0u; u < nU; ++u) {
        device const uchar* dBase = (tgShardBit[u] != 0u) ? shard3 : shard2;
        float sc = e8m0_to_f32(dBase[tgScaleOff[u] + (ulong)row * 16ul + b]);
        device const packed_uint4* wp = (device const packed_uint4*)(dBase + tgPackOff[u] + (ulong)row * 256ul);
        uint4 pack = uint4(wp[b]);
        for (uint active = tgMask[u]; active != 0u; active &= active - 1u) {
            uint tok = ctz(active);
            device const H4Pair* mid = (device const H4Pair*)(midIn + (u * 4u + tok) * 512u + b * 32u);
            float blk = mxfp4_block_dot_h1(pack, mid, lut);
            float4 w4 = tgW4[u];
            if      (tok == 0u) total.x += blk * (w4.x * sc);
            else if (tok == 1u) total.y += blk * (w4.y * sc);
            else if (tok == 2u) total.z += blk * (w4.z * sc);
            else                total.w += blk * (w4.w * sc);
        }
    }
    total += simd_shuffle_xor(total, 8u);
    total += simd_shuffle_xor(total, 4u);
    total += simd_shuffle_xor(total, 2u);
    total += simd_shuffle_xor(total, 1u);
    if (b == 0u) {
        hyperState[0u * 2048u + row] += total.x * tgInjW[0]; hyperState[1u * 2048u + row] += total.x * tgInjW[1];
        hyperState[2u * 2048u + row] += total.x * tgInjW[2]; hyperState[3u * 2048u + row] += total.x * tgInjW[3];
        if (B > 1u) {
            hyperState[8192u + 0u * 2048u + row] += total.y * tgInjW[4]; hyperState[8192u + 1u * 2048u + row] += total.y * tgInjW[5];
            hyperState[8192u + 2u * 2048u + row] += total.y * tgInjW[6]; hyperState[8192u + 3u * 2048u + row] += total.y * tgInjW[7];
        }
        if (B > 2u) {
            hyperState[16384u + 0u * 2048u + row] += total.z * tgInjW[8];  hyperState[16384u + 1u * 2048u + row] += total.z * tgInjW[9];
            hyperState[16384u + 2u * 2048u + row] += total.z * tgInjW[10]; hyperState[16384u + 3u * 2048u + row] += total.z * tgInjW[11];
        }
        if (B > 3u) {
            hyperState[24576u + 0u * 2048u + row] += total.w * tgInjW[12]; hyperState[24576u + 1u * 2048u + row] += total.w * tgInjW[13];
            hyperState[24576u + 2u * 2048u + row] += total.w * tgInjW[14]; hyperState[24576u + 3u * 2048u + row] += total.w * tgInjW[15];
        }
    }
}


// Branchless half4 BF16 GEMV (for LM_HEAD, MTP QSA q/k/v, MTP fc_embedding)
struct Bf16GemvBParams {
    ulong wByteOff;
    uint  M;
    uint  K;
    uint  B;
};

kernel void k_bf16_gemv_b(device const uchar* shard      [[buffer(0)]],
                          device const half4* Xh         [[buffer(1)]], // [K] half4
                          device float* Y                [[buffer(2)]], // [B * M]
                          constant Bf16GemvBParams& p    [[buffer(3)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint K4 = p.K >> 2u;
    device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + p.wByteOff + (ulong)row * (ulong)p.K * 2ul);
    float4 acc = float4(0.0f);
    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        ushort4 raw = ushort4(rowW[k4]);
        device const half4* xk = Xh + k4 * 4u;
        acc = fma(float4(xk[0]), bf16_to_f32(raw.x), acc);
        acc = fma(float4(xk[1]), bf16_to_f32(raw.y), acc);
        acc = fma(float4(xk[2]), bf16_to_f32(raw.z), acc);
        acc = fma(float4(xk[3]), bf16_to_f32(raw.w), acc);
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = v.x;
        if (p.B > 1u) Y[p.M + row] = v.y;
        if (p.B > 2u) Y[2u * p.M + row] = v.z;
        if (p.B > 3u) Y[3u * p.M + row] = v.w;
    }
}

// Branchless half4 BF16 GEMV + HC Inject epilogue (for MTP QSA o_proj & MTP BF16 shared_expert.down_proj!)
struct Bf16HcInjBParams {
    ulong wByteOff;
    uint  M;
    uint  K;
    uint  B;
    uint  useScale;
    uint  pad;
};

kernel void k_bf16_gemv_hc_inject_b(device const uchar* shard      [[buffer(0)]],
                                    device const half4* Xh         [[buffer(1)]], // [K] half4
                                    device float* hyperState       [[buffer(2)]], // [B * 8192]
                                    device const float* injW       [[buffer(3)]], // [B * 4]
                                    device const float* scaleBuf   [[buffer(4)]], // [B]
                                    constant Bf16HcInjBParams& p   [[buffer(5)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint K4 = p.K >> 2u;
    device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + p.wByteOff + (ulong)row * (ulong)p.K * 2ul);
    float4 acc = float4(0.0f);
    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        ushort4 raw = ushort4(rowW[k4]);
        device const half4* xk = Xh + k4 * 4u;
        acc = fma(float4(xk[0]), bf16_to_f32(raw.x), acc);
        acc = fma(float4(xk[1]), bf16_to_f32(raw.y), acc);
        acc = fma(float4(xk[2]), bf16_to_f32(raw.z), acc);
        acc = fma(float4(xk[3]), bf16_to_f32(raw.w), acc);
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        if (p.useScale != 0u) {
            v.x *= scaleBuf[0];
            if (p.B > 1u) v.y *= scaleBuf[1];
            if (p.B > 2u) v.z *= scaleBuf[2];
            if (p.B > 3u) v.w *= scaleBuf[3];
        }
        hyperState[0u * 2048u + row] += v.x * injW[0]; hyperState[1u * 2048u + row] += v.x * injW[1];
        hyperState[2u * 2048u + row] += v.x * injW[2]; hyperState[3u * 2048u + row] += v.x * injW[3];
        if (p.B > 1u) {
            hyperState[8192u + 0u * 2048u + row] += v.y * injW[4]; hyperState[8192u + 1u * 2048u + row] += v.y * injW[5];
            hyperState[8192u + 2u * 2048u + row] += v.y * injW[6]; hyperState[8192u + 3u * 2048u + row] += v.y * injW[7];
        }
        if (p.B > 2u) {
            hyperState[16384u + 0u * 2048u + row] += v.z * injW[8];  hyperState[16384u + 1u * 2048u + row] += v.z * injW[9];
            hyperState[16384u + 2u * 2048u + row] += v.z * injW[10]; hyperState[16384u + 3u * 2048u + row] += v.z * injW[11];
        }
        if (p.B > 3u) {
            hyperState[24576u + 0u * 2048u + row] += v.w * injW[12]; hyperState[24576u + 1u * 2048u + row] += v.w * injW[13];
            hyperState[24576u + 2u * 2048u + row] += v.w * injW[14]; hyperState[24576u + 3u * 2048u + row] += v.w * injW[15];
        }
    }
}


// MTP BF16 Shared Expert Gate + Up + SwiGLU -> writes half4 Yh[512] directly!
struct Bf16SwigluBParams {
    ulong gateOff;
    ulong upOff;
    uint  M;
    uint  K;
    uint  B;
    uint  pad;
};

kernel void k_bf16_swiglu_gate_up_b(device const uchar* shard       [[buffer(0)]],
                                    device const half4* Xh          [[buffer(1)]], // [K] half4
                                    device half4* Yh                [[buffer(2)]], // [M] half4
                                    constant Bf16SwigluBParams& p   [[buffer(3)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint K4 = p.K >> 2u;
    device const packed_ushort4* gW = (device const packed_ushort4*)(shard + p.gateOff + (ulong)row * (ulong)p.K * 2ul);
    device const packed_ushort4* uW = (device const packed_ushort4*)(shard + p.upOff   + (ulong)row * (ulong)p.K * 2ul);
    float4 ga = float4(0.0f), ua = float4(0.0f);
    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        ushort4 gr = ushort4(gW[k4]), ur = ushort4(uW[k4]);
        device const half4* xk = Xh + k4 * 4u;
        float4 x0 = float4(xk[0]), x1 = float4(xk[1]), x2 = float4(xk[2]), x3 = float4(xk[3]);
        ga = fma(x0, bf16_to_f32(gr.x), ga); ua = fma(x0, bf16_to_f32(ur.x), ua);
        ga = fma(x1, bf16_to_f32(gr.y), ga); ua = fma(x1, bf16_to_f32(ur.y), ua);
        ga = fma(x2, bf16_to_f32(gr.z), ga); ua = fma(x2, bf16_to_f32(ur.z), ua);
        ga = fma(x3, bf16_to_f32(gr.w), ga); ua = fma(x3, bf16_to_f32(ur.w), ua);
    }
    float4 gv = simd_sum(ga);
    float4 uv = simd_sum(ua);
    if (lane == 0u) {
        Yh[row] = half4(silu_f32(gv.x) * uv.x,
                        p.B > 1u ? silu_f32(gv.y) * uv.y : 0.0f,
                        p.B > 2u ? silu_f32(gv.z) * uv.z : 0.0f,
                        p.B > 3u ? silu_f32(gv.w) * uv.w : 0.0f);
    }
}

// MTP Fusion: fc_hidden [2048, 2048] applied per stream s=0..3 + add eProj[t, row]!
kernel void k_mtp_fc_hidden_fuse_b(device const uchar* shard     [[buffer(0)]],
                                   device const float4* hNormed  [[buffer(1)]],
                                   device const float* eProj     [[buffer(2)]],
                                   device float* mtpHyperOut     [[buffer(3)]],
                                   constant ulong& fcHidOff      [[buffer(4)]],
                                   uint lane  [[thread_index_in_simdgroup]],
                                   uint sg    [[simdgroup_index_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    uint row = tgid.x * 8u + sg;
    uint t   = tgid.y;
    if (row >= 2048u) return;
    device const packed_ushort4* rowW = (device const packed_ushort4*)(shard + fcHidOff + (ulong)row * 4096ul);
    float4 acc = float4(0.0f);
    uint tBase = t * 2048u;
    for (uint k = lane; k < 512u; k += 32u) {
        ushort4 raw = ushort4(rowW[k]);
        float4 wf = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                           bf16_to_f32(raw.z), bf16_to_f32(raw.w));
        acc.x += dot(wf, hNormed[tBase + 0u * 512u + k]);
        acc.y += dot(wf, hNormed[tBase + 1u * 512u + k]);
        acc.z += dot(wf, hNormed[tBase + 2u * 512u + k]);
        acc.w += dot(wf, hNormed[tBase + 3u * 512u + k]);
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        float ep = eProj[t * 2048u + row];
        mtpHyperOut[t * 8192u + 0u * 2048u + row] = v.x + ep;
        mtpHyperOut[t * 8192u + 1u * 2048u + row] = v.y + ep;
        mtpHyperOut[t * 8192u + 2u * 2048u + row] = v.z + ep;
        mtpHyperOut[t * 8192u + 3u * 2048u + row] = v.w + ep;
    }
}

// Branchless half4 Q8_0 and Q4_0 GEMV for LM_HEAD (reads 286 MB ONCE -> ~0.95 ms for ALL 4 tokens!)
struct QuantGemvBParams {
    uint M;
    uint K;
    uint B;
    uint pad;
};

kernel void k_q8_gemv_b(device const uint4* Wq         [[buffer(0)]],
                        device const half* Ws          [[buffer(1)]],
                        device const half4* Xh         [[buffer(2)]], // [K] half4
                        device float* Y                [[buffer(3)]], // [B * M]
                        constant QuantGemvBParams& p   [[buffer(4)]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]],
                        uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)(Kb << 1u);
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        uint4 p0 = rowW[b * 2u + 0u];
        uint4 p1 = rowW[b * 2u + 1u];
        device const H4Pair* xp = (device const H4Pair*)(Xh + b * 32u);
        half4 blk = half4(0.0h);
        uint words[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
        for (int i = 0; i < 8; ++i) {
            char4 q = as_type<char4>(words[i]);
            H4Pair x0 = xp[i * 2 + 0];
            H4Pair x1 = xp[i * 2 + 1];
            blk = fma(half4(half(q.x)), x0.a, blk);
            blk = fma(half4(half(q.y)), x0.b, blk);
            blk = fma(half4(half(q.z)), x1.a, blk);
            blk = fma(half4(half(q.w)), x1.b, blk);
        }
        acc += float4(blk) * sc;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        uint st = (p.pad != 0u) ? p.pad : p.M;
        Y[row] = v.x;
        if (p.B > 1u) Y[st + row] = v.y;
        if (p.B > 2u) Y[2u * st + row] = v.z;
        if (p.B > 3u) Y[3u * st + row] = v.w;
    }
}

kernel void k_q4_gemv_b(device const uint4* Wq         [[buffer(0)]],
                        device const half* Ws          [[buffer(1)]],
                        device const half4* Xh         [[buffer(2)]], // [K] half4 (16 KiB!)
                        device float* Y                [[buffer(3)]], // [B * M]
                        constant QuantGemvBParams& p   [[buffer(4)]],
                        texture1d<half, access::read> lut [[texture(0)]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]],
                        uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)Kb;
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        half4 blk = mxfp4_block_dot_h4(rowW[b], Xh + b * 32u, lut);
        acc += float4(blk) * sc;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        uint st = (p.pad != 0u) ? p.pad : p.M;
        Y[row] = v.x;
        if (p.B > 1u) Y[st + row] = v.y;
        if (p.B > 2u) Y[2u * st + row] = v.z;
        if (p.B > 3u) Y[3u * st + row] = v.w;
    }
}

// Batched Argmax Stage 1 & 2: grid = (256, B) -> (B, 1), writes outTokens[B]
kernel void k_argmax_stage1_b(device const float* logits [[buffer(0)]],
                              device float* blockMax     [[buffer(1)]],
                              device uint* blockIdx      [[buffer(2)]],
                              constant uint& N           [[buffer(3)]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    uint t = tgid.y;
    device const float* lg = logits + (ulong)t * (ulong)N;
    uint stride = 65536u;
    uint start = tgid.x * 256u + tid;
    float bestV = -1e30f;
    uint  bestI = 0u;
    for (uint i = start; i < N; i += stride) {
        float v = lg[i];
        if (v > bestV) { bestV = v; bestI = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        blockMax[t * 256u + tgid.x] = bv;
        blockIdx[t * 256u + tgid.x] = bi;
    }
}

kernel void k_argmax_stage2_b(device const float* blockMax [[buffer(0)]],
                              device const uint* blockIdx  [[buffer(1)]],
                              device uint* outTokens       [[buffer(2)]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint t    [[threadgroup_position_in_grid]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    float bestV = blockMax[t * 256u + tid];
    uint  bestI = blockIdx[t * 256u + tid];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        outTokens[t] = bi;
    }
}

// ============================================================================
// 16. FRANKENSTEIN MULTI-FABRIC KERNELS (Live ANE h15g + M3 Hardware RT/BVH)
// ============================================================================

// Inject real Qwen4 mtp.layers.0.mlp.shared_expert output computed on the 16-core Apple Neural Engine (ane0)
// directly into bMtpHyper! ANE IOSurface layout: [1, 2048, 1, S] fp16 with rowStrideHalf (32 halfs = 64B).
struct AneHcInjParams {
    uint B;
    uint rowStrideHalf;
};

kernel void k_ane_hc_inject_b(device const half* aneOut      [[buffer(0)]], // [2048 * rowStrideHalf]
                              device float* hyperState       [[buffer(1)]], // [B * 8192]
                              device const float* injW       [[buffer(2)]], // [B * 4]
                              device const float* sharedGate [[buffer(3)]], // [B]
                              constant AneHcInjParams& p     [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= 2048u) return;
    device const half* ch = aneOut + (ulong)row * (ulong)p.rowStrideHalf;
    for (uint t = 0u; t < p.B; ++t) {
        float v = float(ch[t]) * sharedGate[t];
        uint hBase = t * 8192u;
        uint iBase = t * 4u;
        hyperState[hBase + 0u * 2048u + row] += v * injW[iBase + 0u];
        hyperState[hBase + 1u * 2048u + row] += v * injW[iBase + 1u];
        hyperState[hBase + 2u * 2048u + row] += v * injW[iBase + 2u];
        hyperState[hBase + 3u * 2048u + row] += v * injW[iBase + 3u];
    }
}

// M3 Hardware RT-Core BVH QSA Sparse-Attention KV-Page Retriever (intersector<triangle_data>)
// Dispatches 16 TGs (1 per QSA head) x nRays threads firing parallel Fibonacci-cap rays on M3 RT cores!
struct QsaRtParams {
    uint  nRays;
    float capSinMax;
};

kernel void k_qsa_rt_parallel(primitive_acceleration_structure bvh [[buffer(0)]],
                              device const float4* Q3            [[buffer(1)]], // [16] 3D unit query dirs
                              device const float4* Q128          [[buffer(2)]], // [16 * 32]
                              device const half4*  Kcent         [[buffer(3)]], // [N * 32]
                              device uint*  hitIdsOut            [[buffer(4)]], // [16 * nRays]
                              device float* hitScoresOut         [[buffer(5)]], // [16 * nRays]
                              constant QsaRtParams& p            [[buffer(6)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint h   [[threadgroup_position_in_grid]]) {
    float3 dir0 = normalize(Q3[h].xyz);
    float3 up = (fabs(dir0.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t1 = normalize(cross(up, dir0));
    float3 t2 = cross(dir0, t1);

    float u = (float(tid) + 0.5f) / float(p.nRays);
    float rad = sqrt(u) * p.capSinMax;
    float phi = float(tid) * 2.39996323f;
    float3 d = normalize(dir0 * sqrt(max(0.0f, 1.0f - rad * rad)) + (t1 * cos(phi) + t2 * sin(phi)) * rad);

    intersector<triangle_data> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);

    ray r;
    r.origin = float3(0.0f);
    r.direction = d;
    r.min_distance = 0.5f;
    r.max_distance = 1.5f;

    auto res = inter.intersect(r, bvh);
    uint outIdx = h * p.nRays + tid;
    if (res.type != intersection_type::none) {
        uint pid = res.primitive_id;
        device const float4* qh = Q128 + h * 32u;
        device const half4*  kn = Kcent + pid * 32u;
        float dotv = 0.0f;
        for (uint j = 0u; j < 32u; ++j) dotv += dot(qh[j], float4(kn[j]));
        hitIdsOut[outIdx] = pid;
        hitScoresOut[outIdx] = dotv;
    } else {
        hitIdsOut[outIdx] = 0xFFFFFFFFu;
        hitScoresOut[outIdx] = -1e30f;
    }
}

// ============================================================================
// 17. 1M-CONTEXT QSA SPARSE-ATTENTION INDEXER & Q4_0/Q8_0/FP16 KV CACHE
//     Supports up to 1,048,576 tokens (262,144 groups) in ~27.8 GB total RAM!
// ============================================================================

struct QsaPrepQuantParams {
    ulong qNormOff;
    ulong kNormOff;
    uint  pos;
    uint  maxSeq;
    float eps;
    float ropeTheta;
    uint  kvQuant; // 0 = FP16, 1 = Q8_0, 2 = Q4_0
    uint  pad;     // aneStrideHalf for k_qsa_prep_q_from_ane_b
    int   ropeDelta;
    uint  pad2;
};

// Grid: (18, B) TGs x 256 threads (8 SIMD-groups x 32 dims -> exact 1 warp per 32-elem quant block!)
kernel void k_qsa_prep_kv_quant_b(device const float* qRaw        [[buffer(0)]],
                                  device const float* kRaw        [[buffer(1)]],
                                  device const float* vRaw        [[buffer(2)]],
                                  device const uchar* shard       [[buffer(3)]],
                                  device float* qOut              [[buffer(4)]],
                                  device float* gateOut           [[buffer(5)]],
                                  device uchar* kCacheQ           [[buffer(6)]],
                                  device half*  kCacheS           [[buffer(7)]],
                                  device uchar* vCacheQ           [[buffer(8)]],
                                  device half*  vCacheS           [[buffer(9)]],
                                  constant QsaPrepQuantParams& p  [[buffer(10)]],
                                  uint d     [[thread_index_in_threadgroup]],
                                  uint lane  [[thread_index_in_simdgroup]],
                                  uint sg    [[simdgroup_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y;
    uint pos = p.pos + t;

    bool isQ = (tgid.x < 16u);
    uint h = isQ ? tgid.x : (tgid.x - 16u);
    float x = isQ ? qRaw[t * 8192u + h * 512u + d] : kRaw[t * 512u + h * 256u + d];
    if (isQ) gateOut[t * 4096u + h * 256u + d] = qRaw[t * 8192u + h * 512u + 256u + d];

    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        red[0] = rsqrt(tot / 256.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong nOff = isQ ? p.qNormOff : p.kNormOff;
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + nOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(int(pos) + p.ropeDelta) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    if (isQ) {
        qOut[t * 4096u + h * 256u + d] = y;
    } else {
        float vv = vRaw[t * 512u + h * 256u + d];
        ulong tokIdx = (ulong)h * (ulong)p.maxSeq + (ulong)pos;
        if (p.kvQuant == 0u) {
            ((device half*)kCacheQ)[tokIdx * 256ul + d] = half(y);
            ((device half*)vCacheQ)[tokIdx * 256ul + d] = half(vv);
        } else if (p.kvQuant == 1u) {
            // Q8_0 per 32-elem SIMD-group (zero barriers!)
            float amK = simd_max(fabs(y));
            float scK = (amK > 0.0f) ? (amK / 127.0f) : 1.0f;
            float ivK = (amK > 0.0f) ? (127.0f / amK) : 0.0f;
            ((device char*)kCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(y * ivK)), -127, 127));
            if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);

            float amV = simd_max(fabs(vv));
            float scV = (amV > 0.0f) ? (amV / 127.0f) : 1.0f;
            float ivV = (amV > 0.0f) ? (127.0f / amV) : 0.0f;
            ((device char*)vCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(vv * ivV)), -127, 127));
            if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
        } else {
            // Q4_0 per 32-elem SIMD-group: 16B packed + 2B scale (zero barriers!)
            float amK = simd_max(fabs(y));
            float scK = (amK > 0.0f) ? (amK / 7.0f) : 1.0f;
            float ivK = (amK > 0.0f) ? (7.0f / amK) : 0.0f;
            int qk0 = clamp(int(rint(y * ivK)), -7, 7) + 8;
            int qk1 = simd_shuffle_down(qk0, 1u);
            if ((lane & 1u) == 0u) kCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qk0 & 15) | ((qk1 & 15) << 4));
            if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);

            float amV = simd_max(fabs(vv));
            float scV = (amV > 0.0f) ? (amV / 7.0f) : 1.0f;
            float ivV = (amV > 0.0f) ? (7.0f / amV) : 0.0f;
            int qv0 = clamp(int(rint(vv * ivV)), -7, 7) + 8;
            int qv1 = simd_shuffle_down(qv0, 1u);
            if ((lane & 1u) == 0u) vCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qv0 & 15) | ((qv1 & 15) << 4));
            if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
        }
    }
}


// Rollback-safe Batched QSA Indexer Update (B = 1..4) -> writes Q8_0 compKCache + zeroes 2048-bin histBuf!
struct QsaIdxUpdateBParams {
    ulong qNormOff;
    ulong kNormOff;
    uint  basePos;
    uint  maxGroups;
    float eps;
    float ropeTheta;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  zeroHist;
    uint  outSlots[4];
    int   ropeDelta;
    uint  pad2;
};

// Dispatch: 1 TG x 128 threads (4 SIMD-groups x 32 dims -> exact 1 warp per 32-elem Q8_0 block!)
kernel void k_qsa_idx_update_q8_b(device const float* idxQK        [[buffer(0)]], // [B * 640]
                                  device const uchar* shard        [[buffer(1)]],
                                  device float* tailRing           [[buffer(2)]], // [5 * 4 * 128]
                                  device char*  compKQ             [[buffer(3)]], // [maxGroups * 128]
                                  device half*  compKS             [[buffer(4)]], // [maxGroups * 4]
                                  device float* idxQOut            [[buffer(5)]], // [B * 512]
                                  device uint*  histBuf            [[buffer(6)]], // [B * 2048]
                                  constant QsaIdxUpdateBParams& p  [[buffer(7)]],
                                  uint d    [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[128];
    threadgroup float red[4];

    if (p.zeroHist != 0u) {
        uint totalH = p.B * 2048u;
        for (uint i = d; i < totalH; i += 128u) histBuf[i] = 0u;
    }

    ulong inBase = (ulong)p.inSlot * 512ul;
    float t0 = tailRing[inBase + 0u * 128u + d];
    float t1 = tailRing[inBase + 1u * 128u + d];
    float t2 = tailRing[inBase + 2u * 128u + d];
    float t3 = tailRing[inBase + 3u * 128u + d];

    float qW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    float kW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    float invFreq = (d < 64u) ? (1.0f / pow(p.ropeTheta, float(((d < 32u) ? d : (d - 32u)) * 2u) / 64.0f)) : 0.0f;

    for (uint bi = 0u; bi < p.B; ++bi) {
        uint pos = p.basePos + bi;
        device const float* qk = idxQK + bi * 640u;

        // 1. Normalize + partial-RoPE all 4 indexer query heads
        for (uint h = 0u; h < 4u; ++h) {
            float x = qk[h * 128u + d];
            float sq = simd_sum(x * x);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = x * invRms * qW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = float(int(pos) + p.ropeDelta) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            idxQOut[bi * 512u + h * 128u + d] = y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Append k to 4-token compression group tail
        float kv = qk[512u + d];
        uint slot = pos & 3u;
        if      (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else                 t3 = kv;

        // 3. When group completes (slot == 3), mean -> k_layernorm -> RoPE(gStart) -> Q8_0 store!
        if (slot == 3u) {
            uint g = pos >> 2u;
            uint gStart = g << 2u;
            float m = 0.25f * (t0 + t1 + t2 + t3);
            float sq = simd_sum(m * m);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = m * invRms * kW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = float(int(gStart) + p.ropeDelta) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            if (g < p.maxGroups) {
                float am = simd_max(fabs(y));
                float sc = (am > 0.0f) ? (am / 127.0f) : 1.0f;
                float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                compKQ[(ulong)g * 128ul + d] = char(clamp(int(rint(y * iv)), -127, 127));
                if (lane == 0u) compKS[(ulong)g * 4ul + sg] = half(sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.writeAll != 0u || bi + 1u == p.B) {
            ulong oBase = (ulong)p.outSlots[bi] * 512ul;
            tailRing[oBase + 0u * 128u + d] = t0;
            tailRing[oBase + 1u * 128u + d] = t1;
            tailRing[oBase + 2u * 128u + d] = t2;
            tailRing[oBase + 3u * 128u + d] = t3;
        }
    }
}


// Exact QSA Indexer Scoring + 2048-Bin Monotonic FP32 Histogram (B = 1..4, up to 262,144 groups!)
// Grid: (ceil(maxGroupsT / 64), B) x 256 threads (4 threads per group = 128-byte coalesced Q8_0 reads!)
struct QsaIdxScoreParams {
    uint baseSeqLen; // basePos + 1
    uint scoreStride;
};

kernel void k_qsa_idx_score_hist_q8(device const float* idxQ       [[buffer(0)]], // [B * 512]
                                    device const uint4* compKQ     [[buffer(1)]], // [maxGroups * 8] (128B/group)
                                    device const half*  compKS     [[buffer(2)]], // [maxGroups * 4]
                                    device float* scoresOut        [[buffer(3)]], // [B * scoreStride]
                                    device atomic_uint* histBuf    [[buffer(4)]], // [B * 2048]
                                    constant QsaIdxScoreParams& p  [[buffer(5)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 qSh[4][32]; // 2 KiB: all 4 indexer query heads cached once per TG!
    uint bi = tgid.y;
    uint nGroups = (p.baseSeqLen + bi) >> 2u;
    if (tid < 128u) {
        uint h = tid >> 5u;
        uint j = tid & 31u;
        qSh[h][j] = ((device const float4*)(idxQ + bi * 512u + h * 128u))[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g = tgid.x * 64u + (tid >> 2u);
    uint qLane = tid & 3u; // 0..3 -> owns 32 dims (8 float4s = 2 uint4s of int8 + 1 half scale!)
    uint myBin = 0u;
    if (g < nGroups) {
        float sc = float(compKS[(ulong)g * 4ul + qLane]);
        uint4 p0 = compKQ[(ulong)g * 8ul + qLane * 2u + 0u];
        uint4 p1 = compKQ[(ulong)g * 8ul + qLane * 2u + 1u];
        float4 k0 = float4(as_type<char4>(p0.x)), k1 = float4(as_type<char4>(p0.y));
        float4 k2 = float4(as_type<char4>(p0.z)), k3 = float4(as_type<char4>(p0.w));
        float4 k4 = float4(as_type<char4>(p1.x)), k5 = float4(as_type<char4>(p1.y));
        float4 k6 = float4(as_type<char4>(p1.z)), k7 = float4(as_type<char4>(p1.w));

        uint o = qLane * 8u;
        float d0 = (dot(k0, qSh[0][o+0]) + dot(k1, qSh[0][o+1]) + dot(k2, qSh[0][o+2]) + dot(k3, qSh[0][o+3])
                  + dot(k4, qSh[0][o+4]) + dot(k5, qSh[0][o+5]) + dot(k6, qSh[0][o+6]) + dot(k7, qSh[0][o+7])) * sc;
        float d1 = (dot(k0, qSh[1][o+0]) + dot(k1, qSh[1][o+1]) + dot(k2, qSh[1][o+2]) + dot(k3, qSh[1][o+3])
                  + dot(k4, qSh[1][o+4]) + dot(k5, qSh[1][o+5]) + dot(k6, qSh[1][o+6]) + dot(k7, qSh[1][o+7])) * sc;
        float d2 = (dot(k0, qSh[2][o+0]) + dot(k1, qSh[2][o+1]) + dot(k2, qSh[2][o+2]) + dot(k3, qSh[2][o+3])
                  + dot(k4, qSh[2][o+4]) + dot(k5, qSh[2][o+5]) + dot(k6, qSh[2][o+6]) + dot(k7, qSh[2][o+7])) * sc;
        float d3 = (dot(k0, qSh[3][o+0]) + dot(k1, qSh[3][o+1]) + dot(k2, qSh[3][o+2]) + dot(k3, qSh[3][o+3])
                  + dot(k4, qSh[3][o+4]) + dot(k5, qSh[3][o+5]) + dot(k6, qSh[3][o+6]) + dot(k7, qSh[3][o+7])) * sc;

        // 4-lane quad reduction (2 warp shuffles, zero barriers!)
        d0 += simd_shuffle_xor(d0, 2u); d0 += simd_shuffle_xor(d0, 1u);
        d1 += simd_shuffle_xor(d1, 2u); d1 += simd_shuffle_xor(d1, 1u);
        d2 += simd_shuffle_xor(d2, 2u); d2 += simd_shuffle_xor(d2, 1u);
        d3 += simd_shuffle_xor(d3, 2u); d3 += simd_shuffle_xor(d3, 1u);

        if (qLane == 0u) {
            float s = (g < 4u)
                ? as_type<float>(2046u << 20u) // Pin sink groups 0..3 (tokens 0..15: effort header + prompt start)
                : (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * 0.0883883476f; // 1 / sqrt(128)
            scoresOut[(ulong)bi * p.scoreStride + g] = s;
            myBin = min(2047u, as_type<uint>(s) >> 20u);
        }
    }
    // Skip bin==0 completely (~65% of groups!) and warp-coalesce matching non-zero bins (up to 8x fewer global atomics!)
    uint sameMask = 0u;
    for (uint k = 0u; k < 32u; k += 4u) {
        uint ob = simd_shuffle(myBin, k);
        if (ob == myBin) sameMask |= (1u << k);
    }
    uint laneId = tid & 31u;
    if (myBin > 0u && ctz(sameMask) == laneId) {
        atomic_fetch_add_explicit(&histBuf[bi * 2048u + myBin], popcount(sameMask), memory_order_relaxed);
    }
}

// Multi-Query (B=2..4) Single-Read QSA Indexer Scorer + Coalesced Histogram:
// Reads compKQ/compKS ONCE from unified RAM across all B queries (2x-4x less DRAM traffic at 120K-1M context!)
struct QsaIdxScoreMbParams {
    uint baseSeqLen;
    uint scoreStride;
    uint B;
    uint pad;
};

kernel void k_qsa_idx_score_hist_q8_mb(device const float* idxQ          [[buffer(0)]], // [B * 512]
                                       device const uint4* compKQ        [[buffer(1)]], // [maxGroups * 8]
                                       device const half*  compKS        [[buffer(2)]], // [maxGroups * 4]
                                       device float* scoresOut           [[buffer(3)]], // [B * scoreStride]
                                       device atomic_uint* histBuf       [[buffer(4)]], // [B * 2048]
                                       constant QsaIdxScoreMbParams& p   [[buffer(5)]],
                                       uint tid  [[thread_index_in_threadgroup]],
                                       uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 qSh[4][4][32]; // 8 KiB: B<=4 queries x 4 heads x 32 float4s
    uint B = min(p.B, 4u);
    uint totalQ = B * 128u;
    for (uint idx = tid; idx < totalQ; idx += 256u) {
        uint bi = idx >> 7u;
        uint rem = idx & 127u;
        uint h = rem >> 5u;
        uint j = rem & 31u;
        qSh[bi][h][j] = ((device const float4*)(idxQ + bi * 512u + h * 128u))[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint maxG = (p.baseSeqLen + B - 1u) >> 2u;
    uint g = tgid * 64u + (tid >> 2u);
    uint qLane = tid & 3u;
    uint laneId = tid & 31u;

    float sc = 0.0f;
    float4 k0 = float4(0.0f), k1 = float4(0.0f), k2 = float4(0.0f), k3 = float4(0.0f);
    float4 k4 = float4(0.0f), k5 = float4(0.0f), k6 = float4(0.0f), k7 = float4(0.0f);
    if (g < maxG) {
        sc = float(compKS[(ulong)g * 4ul + qLane]);
        uint4 p0 = compKQ[(ulong)g * 8ul + qLane * 2u + 0u];
        uint4 p1 = compKQ[(ulong)g * 8ul + qLane * 2u + 1u];
        k0 = float4(as_type<char4>(p0.x)); k1 = float4(as_type<char4>(p0.y));
        k2 = float4(as_type<char4>(p0.z)); k3 = float4(as_type<char4>(p0.w));
        k4 = float4(as_type<char4>(p1.x)); k5 = float4(as_type<char4>(p1.y));
        k6 = float4(as_type<char4>(p1.z)); k7 = float4(as_type<char4>(p1.w));
    }
    uint o = qLane * 8u;

    for (uint bi = 0u; bi < B; ++bi) {
        uint nGroups = (p.baseSeqLen + bi) >> 2u;
        uint myBin = 0u;
        if (g < nGroups) {
            float d0 = (dot(k0, qSh[bi][0][o+0]) + dot(k1, qSh[bi][0][o+1]) + dot(k2, qSh[bi][0][o+2]) + dot(k3, qSh[bi][0][o+3])
                      + dot(k4, qSh[bi][0][o+4]) + dot(k5, qSh[bi][0][o+5]) + dot(k6, qSh[bi][0][o+6]) + dot(k7, qSh[bi][0][o+7])) * sc;
            float d1 = (dot(k0, qSh[bi][1][o+0]) + dot(k1, qSh[bi][1][o+1]) + dot(k2, qSh[bi][1][o+2]) + dot(k3, qSh[bi][1][o+3])
                      + dot(k4, qSh[bi][1][o+4]) + dot(k5, qSh[bi][1][o+5]) + dot(k6, qSh[bi][1][o+6]) + dot(k7, qSh[bi][1][o+7])) * sc;
            float d2 = (dot(k0, qSh[bi][2][o+0]) + dot(k1, qSh[bi][2][o+1]) + dot(k2, qSh[bi][2][o+2]) + dot(k3, qSh[bi][2][o+3])
                      + dot(k4, qSh[bi][2][o+4]) + dot(k5, qSh[bi][2][o+5]) + dot(k6, qSh[bi][2][o+6]) + dot(k7, qSh[bi][2][o+7])) * sc;
            float d3 = (dot(k0, qSh[bi][3][o+0]) + dot(k1, qSh[bi][3][o+1]) + dot(k2, qSh[bi][3][o+2]) + dot(k3, qSh[bi][3][o+3])
                      + dot(k4, qSh[bi][3][o+4]) + dot(k5, qSh[bi][3][o+5]) + dot(k6, qSh[bi][3][o+6]) + dot(k7, qSh[bi][3][o+7])) * sc;
            d0 += simd_shuffle_xor(d0, 2u); d0 += simd_shuffle_xor(d0, 1u);
            d1 += simd_shuffle_xor(d1, 2u); d1 += simd_shuffle_xor(d1, 1u);
            d2 += simd_shuffle_xor(d2, 2u); d2 += simd_shuffle_xor(d2, 1u);
            d3 += simd_shuffle_xor(d3, 2u); d3 += simd_shuffle_xor(d3, 1u);
            if (qLane == 0u) {
                float s = (g < 4u)
                    ? as_type<float>(2046u << 20u)
                    : (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * 0.0883883476f;
                scoresOut[(ulong)bi * p.scoreStride + g] = s;
                myBin = min(2047u, as_type<uint>(s) >> 20u);
            }
        }
        uint sameMask = 0u;
        for (uint k = 0u; k < 32u; k += 4u) {
            uint ob = simd_shuffle(myBin, k);
            if (ob == myBin) sameMask |= (1u << k);
        }
        if (myBin > 0u && ctz(sameMask) == laneId) {
            atomic_fetch_add_explicit(&histBuf[bi * 2048u + myBin], popcount(sameMask), memory_order_relaxed);
        }
    }
}

// Find exact Top-512 histogram threshold bin in 2 microseconds! Grid: B TGs x 256 threads
kernel void k_qsa_idx_top512_thresh(device const uint* histBuf [[buffer(0)]], // [B * 2048]
                                    device uint* metaOut       [[buffer(1)]], // [B * 4]: threshBin, strictCnt, outCnt=0, eqCnt=0
                                    uint tid [[thread_position_in_threadgroup]],
                                    uint bi  [[threadgroup_position_in_grid]]) {
    threadgroup uint hSh[2048];
    for (uint i = tid; i < 2048u; i += 256u) hSh[i] = histBuf[bi * 2048u + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cum = 0u;
        uint th = 0u;
        uint strictCnt = 0u;
        bool found = false;
        for (int b = 2047; b >= 1; --b) {
            uint c = hSh[b];
            if (cum + c >= 512u) {
                th = uint(b);
                strictCnt = cum;
                found = true;
                break;
            }
            cum += c;
        }
        if (!found) {
            th = 0u;
            strictCnt = cum;
        }
        metaOut[bi * 4u + 0u] = th;
        metaOut[bi * 4u + 1u] = strictCnt;
        metaOut[bi * 4u + 2u] = 0u;
        metaOut[bi * 4u + 3u] = 0u;
    }
}

// Deterministic Top-512 group compaction (count + scatter). The old single-pass collect handed out output
// slots with atomic_fetch_add, so (a) the order of selGroups depended on GPU scheduling, which changed the
// FP accumulation order in the sparse attention, and (b) when more groups tied in the threshold bin than
// there were free slots, WHICH ties got in depended on scheduling too. Above 2,048 tokens that made greedy
// output vary run to run. Now the selection is the strict-above-threshold groups plus the lowest-index
// threshold-bin groups, written in ascending group order: identical every run.
//
// Pass 1: per 256-group block, count strict (bin > th) and tie (bin == th) groups. Packed (strict | tie << 16)
// into blockCnt[bi * 2048 + block], which reuses the per-query 2048-bin histogram region (dead once the
// threshold kernel has run; it is re-zeroed before every scoring pass). 1M context = 262,144 groups = 1,024
// blocks, so it always fits. Grid: (ceil(maxGroupsT / 256), B) x 256 threads.
// The params only need {baseSeqLen, scoreStride}: QsaIdxScoreParams and QsaIdxSbParams share that prefix.
inline uint qsa_top512_bin(device const float* scoresRow, uint g) {
    return min(2047u, as_type<uint>(scoresRow[g]) >> 20u);
}

kernel void k_qsa_idx_top512_count(device const float* scoresIn  [[buffer(0)]],
                                   device const uint* metaBuf    [[buffer(1)]], // [B * 4]: threshBin, strictCnt
                                   device uint* blockCnt         [[buffer(2)]], // [B * 2048] (histogram region)
                                   constant QsaIdxScoreParams& p [[buffer(3)]],
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint sgCnt[8];
    uint bi = tgid.y;
    uint nGroups = (p.baseSeqLen + bi) >> 2u;
    uint g = tgid.x * 256u + tid;
    uint th = metaBuf[bi * 4u + 0u];
    uint v = 0u;
    if (g < nGroups) {
        uint bin = qsa_top512_bin(scoresIn + (ulong)bi * p.scoreStride, g);
        v = (bin > th) ? 1u : ((bin == th) ? 0x10000u : 0u);
    }
    v = simd_sum(v); // <= 32 per field per simdgroup: no carry between the 16-bit halves
    if (lane == 0u) sgCnt[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint t = 0u;
        for (uint i = 0u; i < 8u; ++i) t += sgCnt[i];
        blockCnt[bi * 2048u + tgid.x] = t;
    }
}

// Pass 2: each block sums the counts of the blocks before it (exclusive prefix), ranks its own groups with
// a threadgroup scan and writes them to fixed slots. Grid identical to pass 1.
// direct = true (k_qsa_idx_top512_select*): no pass 1; each block recounts the scores of the blocks before it.
// The host uses that up to 32 blocks (8,192 groups, ~32K tokens), so short contexts keep one dispatch.
inline void qsa_top512_scatter(device const float* scoresRow, device const uint* blockCntRow, device uint* selOut,
                               uint nGroups, uint th, uint strictCnt, uint blk, bool direct,
                               uint tid, uint lane, uint sg,
                               threadgroup uint2* sgTot, threadgroup uint2* sgBase) {
    // Exclusive prefix over earlier blocks (split fields: the tie total can exceed 16 bits at long context).
    uint2 acc = uint2(0u);
    if (direct) {
        uint end = min(blk * 256u, nGroups);
        for (uint g = tid; g < end; g += 256u) {
            uint bin = qsa_top512_bin(scoresRow, g);
            acc += uint2(bin > th ? 1u : 0u, bin == th ? 1u : 0u);
        }
    } else {
        for (uint j = tid; j < blk; j += 256u) {
            uint c = blockCntRow[j];
            acc += uint2(c & 0xFFFFu, c >> 16u);
        }
    }
    acc = uint2(simd_sum(acc.x), simd_sum(acc.y));
    if (lane == 0u) sgTot[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 base = uint2(0u);
    for (uint i = 0u; i < 8u; ++i) base += sgTot[i];
    // Nothing of this block can land in a slot: every strict group before it already used up strictCnt
    // and the tie slots are full. Uniform across the threadgroup, so the early return is safe.
    if (base.x >= strictCnt && strictCnt + base.y >= 512u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup); // sgTot is reused below

    uint g = blk * 256u + tid;
    uint isS = 0u, isE = 0u;
    if (g < nGroups) {
        uint bin = qsa_top512_bin(scoresRow, g);
        isS = (bin > th) ? 1u : 0u;
        isE = (bin == th) ? 1u : 0u;
    }
    uint rS = simd_prefix_exclusive_sum(isS);
    uint rE = simd_prefix_exclusive_sum(isE);
    uint2 tot = uint2(simd_sum(isS), simd_sum(isE));
    if (lane == 0u) sgTot[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint2 run = uint2(0u);
        for (uint i = 0u; i < 8u; ++i) { sgBase[i] = run; run += sgTot[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isS != 0u) {
        uint slot = base.x + sgBase[sg].x + rS; // < strictCnt < 512
        if (slot < 512u) selOut[slot] = g;
    } else if (isE != 0u) {
        uint slot = strictCnt + base.y + sgBase[sg].y + rE;
        if (slot < 512u) selOut[slot] = g;
    }
}

kernel void k_qsa_idx_top512_scatter(device const float* scoresIn  [[buffer(0)]],
                                     device const uint* metaBuf    [[buffer(1)]], // [B * 4]
                                     device uint* selGroupsOut     [[buffer(2)]], // [B * 512]
                                     constant QsaIdxScoreParams& p [[buffer(3)]],
                                     device const uint* blockCnt   [[buffer(4)]], // [B * 2048] from pass 1
                                     uint tid  [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter(scoresIn + (ulong)bi * p.scoreStride, blockCnt + bi * 2048u, selGroupsOut + bi * 512u,
                       (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, false,
                       tid, lane, sg, sgTot, sgBase);
}

// Single-pass variant (no k_qsa_idx_top512_count before it), for up to 32 blocks.
kernel void k_qsa_idx_top512_select(device const float* scoresIn  [[buffer(0)]],
                                    device const uint* metaBuf    [[buffer(1)]], // [B * 4]
                                    device uint* selGroupsOut     [[buffer(2)]], // [B * 512]
                                    constant QsaIdxScoreParams& p [[buffer(3)]],
                                    uint tid  [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter(scoresIn + (ulong)bi * p.scoreStride, nullptr, selGroupsOut + bi * 512u,
                       (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, true,
                       tid, lane, sg, sgTot, sgBase);
}

// Unified 1M-Context Sparse FlashDecoding Attention (FP16 / Q8_0 / Q4_0 KV + Exact QSA Top-512 Groups + Tail!)
// Grid: (16, B) TGs x 256 threads (8-way zero-barrier FlashDecoding!)
struct QsaAttnSparseParams {
    uint baseSeqLen; // basePos + 1
    uint maxSeq;
    uint budget;     // 2048
    uint B;
    uint kvQuant;    // 0 = FP16, 1 = Q8_0, 2 = Q4_0
    uint writeH4;    // 0 = float attnOut [B*4096], 1 = interleaved half4 attnOutH4 [4096*4]
};

kernel void k_qsa_attend_sparse_b(device const float* qIn         [[buffer(0)]],
                                  device const float* gateIn      [[buffer(1)]],
                                  device const uchar* kCacheQ     [[buffer(2)]],
                                  device const half*  kCacheS     [[buffer(3)]],
                                  device const uchar* vCacheQ     [[buffer(4)]],
                                  device const half*  vCacheS     [[buffer(5)]],
                                  device const uint*  selGroups   [[buffer(6)]], // [B * 512]
                                  device float* attnOutF32        [[buffer(7)]], // [B * 4096] (used if writeH4==0)
                                  device half*  attnOutH4         [[buffer(8)]], // [4096 * 4] (used if writeH4==1)
                                  constant QsaAttnSparseParams& p [[buffer(9)]],
                                  uint lane  [[thread_index_in_simdgroup]],
                                  uint sg    [[simdgroup_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float  smM[8];
    threadgroup float  smL[8];
    threadgroup float4 smO0[8][32];
    threadgroup float4 smO1[8][32];

    uint h = tgid.x, bi = tgid.y;
    uint seqLenT = p.baseSeqLen + bi;
    uint completeGroups = seqLenT >> 2u;
    bool useSparse = (completeGroups > 512u);
    uint tailLen = seqLenT & 3u;
    uint totalAttend = useSparse ? (2048u + tailLen) : seqLenT;

    uint kvh = h >> 3u;
    device const float4* qHead4 = (device const float4*)(qIn + bi * 4096u + h * 256u);
    float4 q0 = qHead4[lane * 2u + 0u] * 0.0625f;
    float4 q1 = qHead4[lane * 2u + 1u] * 0.0625f;

    ulong headTokOff = (ulong)kvh * (ulong)p.maxSeq;
    float mMax = -1e30f;
    float lSum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint idx = sg; idx < totalAttend; idx += 8u) {
        uint t;
        if (!useSparse) {
            t = idx;
        } else if (idx < 2048u) {
            uint g = selGroups[bi * 512u + (idx >> 2u)];
            t = (g << 2u) | (idx & 3u);
        } else {
            t = (completeGroups << 2u) + (idx - 2048u);
        }
        ulong tokIdx = headTokOff + (ulong)t;
        float4 k0, k1, v0, v1;
        if (p.kvQuant == 0u) {
            device const half4* kt = ((device const half4*)kCacheQ) + tokIdx * 64ul;
            device const half4* vt = ((device const half4*)vCacheQ) + tokIdx * 64ul;
            k0 = float4(kt[lane * 2u + 0u]); k1 = float4(kt[lane * 2u + 1u]);
            v0 = float4(vt[lane * 2u + 0u]); v1 = float4(vt[lane * 2u + 1u]);
        } else if (p.kvQuant == 1u) {
            float ksc = float(kCacheS[tokIdx * 8ul + (lane >> 2u)]);
            float vsc = float(vCacheS[tokIdx * 8ul + (lane >> 2u)]);
            device const char4* kt = ((device const char4*)kCacheQ) + tokIdx * 64ul;
            device const char4* vt = ((device const char4*)vCacheQ) + tokIdx * 64ul;
            k0 = float4(kt[lane * 2u + 0u]) * ksc; k1 = float4(kt[lane * 2u + 1u]) * ksc;
            v0 = float4(vt[lane * 2u + 0u]) * vsc; v1 = float4(vt[lane * 2u + 1u]) * vsc;
        } else {
            // Q4_0: 1 single 32-bit load = all 8 dims for this lane! (4x less KV bandwidth than FP16!)
            float ksc = float(kCacheS[tokIdx * 8ul + (lane >> 2u)]);
            float vsc = float(vCacheS[tokIdx * 8ul + (lane >> 2u)]);
            uint kw = ((device const uint*)kCacheQ)[tokIdx * 32ul + lane];
            uint vw = ((device const uint*)vCacheQ)[tokIdx * 32ul + lane];
            k0 = float4(int(kw&15u)-8, int((kw>>4)&15u)-8, int((kw>>8)&15u)-8, int((kw>>12)&15u)-8) * ksc;
            k1 = float4(int((kw>>16)&15u)-8, int((kw>>20)&15u)-8, int((kw>>24)&15u)-8, int((kw>>28)&15u)-8) * ksc;
            v0 = float4(int(vw&15u)-8, int((vw>>4)&15u)-8, int((vw>>8)&15u)-8, int((vw>>12)&15u)-8) * vsc;
            v1 = float4(int((vw>>16)&15u)-8, int((vw>>20)&15u)-8, int((vw>>24)&15u)-8, int((vw>>28)&15u)-8) * vsc;
        }

        float score = simd_sum(dot(q0, k0) + dot(q1, k1));
        float mNew = max(mMax, score);
        float alpha = exp(mMax - mNew);
        float w = exp(score - mNew);
        lSum = lSum * alpha + w;
        o0 = o0 * alpha + w * v0;
        o1 = o1 * alpha + w * v1;
        mMax = mNew;
    }

    if (lane == 0u) { smM[sg] = mMax; smL[sg] = lSum; }
    smO0[sg][lane] = o0;
    smO1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gMax = -1e30f;
        for (uint s = 0u; s < 8u; ++s) gMax = max(gMax, smM[s]);
        float gL = 0.0f;
        float4 gO0 = float4(0.0f), gO1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (smL[s] > 0.0f) {
                float sc = exp(smM[s] - gMax);
                gL  += smL[s] * sc;
                gO0 += smO0[s][lane] * sc;
                gO1 += smO1[s][lane] * sc;
            }
        }
        float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
        float4 r0 = gO0 * invL, r1 = gO1 * invL;
        device const float4* gt4 = (device const float4*)(gateIn + bi * 4096u + h * 256u);
        float4 g0 = gt4[lane * 2u], g1 = gt4[lane * 2u + 1u];
        float4 out0 = float4(r0.x * sigmoid_f32(g0.x), r0.y * sigmoid_f32(g0.y), r0.z * sigmoid_f32(g0.z), r0.w * sigmoid_f32(g0.w));
        float4 out1 = float4(r1.x * sigmoid_f32(g1.x), r1.y * sigmoid_f32(g1.y), r1.z * sigmoid_f32(g1.z), r1.w * sigmoid_f32(g1.w));
        if (p.writeH4 == 0u) {
            device float4* dst4 = (device float4*)(attnOutF32 + bi * 4096u + h * 256u);
            dst4[lane * 2u + 0u] = out0;
            dst4[lane * 2u + 1u] = out1;
        } else if (p.writeH4 == 2u) {
            // Row-major FP16 [B, 4096] directly into attnOutH4 (zero pack kernel for simdgroup_matrix qsaO!)
            device half4* dst4 = (device half4*)(attnOutH4 + (ulong)bi * 4096ul + h * 256u);
            dst4[lane * 2u + 0u] = half4(out0);
            dst4[lane * 2u + 1u] = half4(out1);
        } else {
            float vals[8] = { out0.x, out0.y, out0.z, out0.w, out1.x, out1.y, out1.z, out1.w };
            uint dBase = h * 256u + lane * 8u;
            uint grp = bi >> 2u;
            uint sub = bi & 3u;
            for (uint i = 0u; i < 8u; ++i) {
                uint hOff = (grp * 4096u + dBase + i) * 4u;
                attnOutH4[hOff + sub] = half(vals[i]);
                if (sub == 0u) {
                    uint rem = p.B - (grp << 2u);
                    if (rem < 2u) attnOutH4[hOff + 1u] = 0.0h;
                    if (rem < 3u) attnOutH4[hOff + 2u] = 0.0h;
                    if (rem < 4u) attnOutH4[hOff + 3u] = 0.0h;
                }
            }
        }
    }
}

// ============================================================================
// 18. HIGH-THROUGHPUT CHUNKED MULTI-FABRIC PREFILL (T = 1..512, simdgroup_matrix!)
//     - Hardware 8x8 simdgroup_matrix FP16xFP16->FP32 GEMMs for MXFP4 / BF16 / Q8_0
//     - 128-TG (32 heads x 4 col-tiles) Register-Resident Exact DeltaNet Recurrence
//     - 16-query Coalesced Q8_0 QSA Indexer + O(1) Sparse FlashAttention
//     - Zero-Atomic Token-Grouped Batched MoE (1 weight read per expert per chunk!)
// ============================================================================

struct EmbedChunkParams {
    ulong embedByteOff;
    uint  T;
    uint  pad;
};

// Grid: (8, T) TGs x 256 threads
kernel void k_embed_repeat4_chunk(device const uchar* shard     [[buffer(0)]],
                                  device const uint* tokIds     [[buffer(1)]],
                                  device float* hyperOut        [[buffer(2)]], // [T * 8192]
                                  constant EmbedChunkParams& p  [[buffer(3)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid.y;
    uint d = tgid.x * 256u + tid;
    if (t >= p.T || d >= 2048u) return;
    uint tok = tokIds[t];
    device const ushort* row = (device const ushort*)(shard + p.embedByteOff + (ulong)tok * 4096ul);
    float v = bf16_to_f32(row[d]);
    ulong base = (ulong)t * 8192ul;
    hyperOut[base + 0u * 2048u + d] = v;
    hyperOut[base + 1u * 2048u + d] = v;
    hyperOut[base + 2u * 2048u + d] = v;
    hyperOut[base + 3u * 2048u + d] = v;
}

struct GroupRmsChunkParams {
    ulong wByteOff;
    uint  G;
    uint  D;
    float eps;
    uint  T;
    uint  writeF32;
    uint  writeF16;
};

// Grid: (G, T) TGs x 256 threads
kernel void k_group_rmsnorm_chunk(device const float* X          [[buffer(0)]],
                                  device const uchar* shard      [[buffer(1)]],
                                  device float* Yf32             [[buffer(2)]],
                                  device half*  Yf16             [[buffer(3)]],
                                  constant GroupRmsChunkParams& p[[buffer(4)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float smem[8];
    uint g = tgid.x, t = tgid.y;
    if (t >= p.T) return;
    ulong base = ((ulong)t * p.G + g) * p.D;
    float sumSq = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = X[base + i];
        sumSq += v * v;
    }
    float sgSum = simd_sum(sumSq);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
        smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = smem[0];
    device const ushort* W = (device const ushort*)(shard + p.wByteOff) + g * p.D;
    for (uint i = tid; i < p.D; i += 256u) {
        float val = X[base + i] * invRms * (1.0f + bf16_to_f32(W[i]));
        if (p.writeF32 != 0u) Yf32[base + i] = val;
        if (p.writeF16 != 0u) Yf16[base + i] = half(val);
    }
}

// Generic BF16 simdgroup_matrix GEMM: Y[T, M] = X_f16[T, K] * W_bf16[M, K]^T
// Tile: BT=32, BM=32, BK=32 (4 SIMD-groups = 128 threads, 4.6 KiB SRAM -> max occupancy!)
// postOp: 0=raw f32, 1=silu(y*0.25) -> f16 (HC down), 2=2*sigmoid(y*0.25) -> f32 (HC inj), 3=raw f16
struct GemmBf16ChunkParams {
    ulong wByteOff;
    uint  T;
    uint  M;
    uint  K;
    uint  postOp;
    uint  pad;
};

// Generic BF16 simdgroup_matrix GEMM: Y[T, M] = X_f16[T, K] * W_bf16[M, K]^T
// Tile: BT=64, BM=32, BK=32 (4 SIMD-groups = 128 threads -> 2x fewer W loads & barriers!)
// Grid: (ceil(M/32), ceil(T/64)) x 128 threads
kernel void k_gemm_bf16_chunk(device const uchar* shard        [[buffer(0)]],
                              device const half*  X            [[buffer(1)]], // [T, K]
                              device float* Yf32               [[buffer(2)]], // [T, M]
                              device half*  Yf16               [[buffer(3)]], // [T, M]
                              constant GemmBf16ChunkParams& p  [[buffer(4)]],
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        struct { half sX[64][36]; half sW[32][36]; } i;
        float sOut[64][32];
    } sm;
    threadgroup half (&sX)[64][36] = sm.i.sX;
    threadgroup half (&sW)[32][36] = sm.i.sW;
    threadgroup float (&sOut)[64][32] = sm.sOut;

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 64u;
    uint sgT = sg >> 1u; // 0..1 -> t 0..31 or 32..63
    uint sgM = sg & 1u;  // 0..1 -> m 0..15 or 16..31

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);

    uint rLoc = tid >> 2u;       // 0..31
    uint qLoc = (tid & 3u) * 8u; // 0, 8, 16, 24
    bool hasHi = (tBase + 32u < p.T);
    bool hasQ2 = (tBase + 16u < p.T);

    for (uint kb = 0u; kb < p.K; kb += 32u) {
        // Load 64 rows of sX (2 rows per 4-thread group; skip hi half when T <= tBase+32!)
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            uint tGlob = tBase + tr;
            if (tGlob < p.T) {
                device const half4* xp = (device const half4*)(X + (ulong)tGlob * p.K + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        uint mGlob = mBase + rLoc;
        if (mGlob < p.M) {
            device const packed_ushort4* wp = (device const packed_ushort4*)(shard + p.wByteOff + ((ulong)mGlob * p.K + kb + qLoc) * 2ul);
            ushort4 w0 = ushort4(wp[0]), w1 = ushort4(wp[1]);
            sW[qLoc + 0u][rLoc] = half(bf16_to_f32(w0.x)); sW[qLoc + 1u][rLoc] = half(bf16_to_f32(w0.y));
            sW[qLoc + 2u][rLoc] = half(bf16_to_f32(w0.z)); sW[qLoc + 3u][rLoc] = half(bf16_to_f32(w0.w));
            sW[qLoc + 4u][rLoc] = half(bf16_to_f32(w1.x)); sW[qLoc + 5u][rLoc] = half(bf16_to_f32(w1.y));
            sW[qLoc + 6u][rLoc] = half(bf16_to_f32(w1.z)); sW[qLoc + 7u][rLoc] = half(bf16_to_f32(w1.w));
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 32u + 0u][kk],  36);
                simdgroup_load(a1, &sX[sgT * 32u + 8u][kk],  36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u],  36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u],  36);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                if (sgT != 0u || hasQ2) {
                    simdgroup_half8x8 a2, a3;
                    simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                    simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 32u + 0u][sgM * 16u + 0u],  32);
    simdgroup_store(c01, &sOut[sgT * 32u + 0u][sgM * 16u + 8u],  32);
    simdgroup_store(c10, &sOut[sgT * 32u + 8u][sgM * 16u + 0u],  32);
    simdgroup_store(c11, &sOut[sgT * 32u + 8u][sgM * 16u + 8u],  32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32);
    simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32);
    simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        uint tGlob = tBase + tr;
        if (tGlob < p.T) {
            for (uint i = 0u; i < 8u; ++i) {
                uint mGlob = mBase + qLoc + i;
                if (mGlob < p.M) {
                    float y = sOut[tr][qLoc + i];
                    if (p.postOp == 0u)      Yf32[(ulong)tGlob * p.M + mGlob] = y;
                    else if (p.postOp == 1u) Yf16[(ulong)tGlob * p.M + mGlob] = half(silu_f32(y * 0.25f));
                    else if (p.postOp == 2u) Yf32[(ulong)tGlob * p.M + mGlob] = 2.0f * sigmoid_f32(y * 0.25f);
                    else                     Yf16[(ulong)tGlob * p.M + mGlob] = half(y);
                }
            }
        }
    }
}

// Generic Q8_0 simdgroup_matrix GEMM (BT=64, BM=32, BK=32)
struct GemmQ8ChunkParams {
    uint T;
    uint M;
    uint K;
    uint postOp;
};

kernel void k_gemm_q8_chunk(device const char* Wq            [[buffer(0)]],
                            device const half* Ws            [[buffer(1)]],
                            device const half* X             [[buffer(2)]],
                            device float* Yf32               [[buffer(3)]],
                            device half*  Yf16               [[buffer(4)]],
                            constant GemmQ8ChunkParams& p    [[buffer(5)]],
                            uint tid   [[thread_index_in_threadgroup]],
                            uint sg    [[simdgroup_index_in_threadgroup]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        struct { half sX[64][36]; half sW[32][36]; } i;
        float sOut[64][32];
    } sm;
    threadgroup half (&sX)[64][36] = sm.i.sX;
    threadgroup half (&sW)[32][36] = sm.i.sW;
    threadgroup float (&sOut)[64][32] = sm.sOut;

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 64u;
    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint Kb = p.K >> 5u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);
    uint rLoc = tid >> 2u;
    uint qLoc = (tid & 3u) * 8u;
    bool hasHi = (tBase + 32u < p.T);
    bool hasQ2 = (tBase + 16u < p.T);

    for (uint b = 0u; b < Kb; ++b) {
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            uint tGlob = tBase + tr;
            if (tGlob < p.T) {
                device const half4* xp = (device const half4*)(X + (ulong)tGlob * p.K + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        uint mGlob = mBase + rLoc;
        if (mGlob < p.M) {
            half sc = Ws[(ulong)mGlob * Kb + b];
            device const char4* wp = (device const char4*)(Wq + (ulong)mGlob * p.K + kb + qLoc);
            char4 q0 = wp[0], q1 = wp[1];
            sW[qLoc + 0u][rLoc] = half(q0.x) * sc; sW[qLoc + 1u][rLoc] = half(q0.y) * sc;
            sW[qLoc + 2u][rLoc] = half(q0.z) * sc; sW[qLoc + 3u][rLoc] = half(q0.w) * sc;
            sW[qLoc + 4u][rLoc] = half(q1.x) * sc; sW[qLoc + 5u][rLoc] = half(q1.y) * sc;
            sW[qLoc + 6u][rLoc] = half(q1.z) * sc; sW[qLoc + 7u][rLoc] = half(q1.w) * sc;
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 32u + 0u][kk],  36);
                simdgroup_load(a1, &sX[sgT * 32u + 8u][kk],  36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u],  36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u],  36);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                if (sgT != 0u || hasQ2) {
                    simdgroup_half8x8 a2, a3;
                    simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                    simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 32u + 0u][sgM * 16u + 0u],  32);
    simdgroup_store(c01, &sOut[sgT * 32u + 0u][sgM * 16u + 8u],  32);
    simdgroup_store(c10, &sOut[sgT * 32u + 8u][sgM * 16u + 0u],  32);
    simdgroup_store(c11, &sOut[sgT * 32u + 8u][sgM * 16u + 8u],  32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32);
    simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32);
    simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        uint tGlob = tBase + tr;
        if (tGlob < p.T) {
            for (uint i = 0u; i < 8u; ++i) {
                uint mGlob = mBase + qLoc + i;
                if (mGlob < p.M) {
                    float y = sOut[tr][qLoc + i];
                    if (p.postOp == 0u)      Yf32[(ulong)tGlob * p.M + mGlob] = y;
                    else if (p.postOp == 1u) Yf16[(ulong)tGlob * p.M + mGlob] = half(silu_f32(y * 0.25f));
                    else if (p.postOp == 2u) Yf32[(ulong)tGlob * p.M + mGlob] = 2.0f * sigmoid_f32(y * 0.25f);
                    else                     Yf16[(ulong)tGlob * p.M + mGlob] = half(y);
                }
            }
        }
    }
}

// Fused Hyper-Connection Up + Mix using simdgroup_matrix (BF16 & Q8_0 variants!)
// Grid: (2048/32 = 64, ceil(T/32)) x 128 threads -> writes mixedOut[T, 2048] half!
struct HcUpChunkParams {
    ulong wUpByteOff;
    uint  T;
    uint  useQ8;
    uint  writeAne; // 0=no, 1=also write zero-copy channel-first [2048, 512] into aneIn0/1!
    uint  aneStrideHalf;
};

kernel void k_hc_up_mix_chunk(device const uchar* shard       [[buffer(0)]],
                              device const char*  Wq          [[buffer(1)]],
                              device const half*  Ws          [[buffer(2)]],
                              device const half*  hcMid       [[buffer(3)]], // [T, 256]
                              device const half*  hyperNorm   [[buffer(4)]], // [T, 8192]
                              device half*  mixedOut          [[buffer(5)]], // [T, 2048]
                              constant HcUpChunkParams& p     [[buffer(6)]],
                              device half*  aneIn0            [[buffer(7)]], // zero-copy IOSurface t=0..511
                              device half*  aneIn1            [[buffer(8)]], // zero-copy IOSurface t=512..1023
                              device half*  aneIn2            [[buffer(9)]], // zero-copy IOSurface t=1024..1535
                              device half*  aneIn3            [[buffer(10)]],// zero-copy IOSurface t=1536..2047
                              uint tid   [[thread_index_in_threadgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sX[32][36];
    threadgroup half  sW[32][36];
    threadgroup float sOut[32][32];

    uint colBase = tgid.x * 32u;
    uint tBase   = tgid.y * 32u;
    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u;
    uint qLoc = (tid & 3u) * 8u;
    uint tGlob = tBase + rLoc;

    float mixAcc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint s = 0u; s < 4u; ++s) {
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
        uint rowBase = s * 2048u + colBase;
        for (uint b = 0u; b < 8u; ++b) { // K = 256 = 8 blocks of 32
            uint kb = b << 5u;
            if (tGlob < p.T) {
                device const half4* xp = (device const half4*)(hcMid + (ulong)tGlob * 256ul + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[rLoc][qLoc + 0u] = v0.x; sX[rLoc][qLoc + 1u] = v0.y; sX[rLoc][qLoc + 2u] = v0.z; sX[rLoc][qLoc + 3u] = v0.w;
                sX[rLoc][qLoc + 4u] = v1.x; sX[rLoc][qLoc + 5u] = v1.y; sX[rLoc][qLoc + 6u] = v1.z; sX[rLoc][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[rLoc][qLoc + i] = 0.0h;
            }
            uint mGlob = rowBase + rLoc;
            if (p.useQ8 != 0u) {
                half sc = Ws[(ulong)mGlob * 8ul + b];
                device const char4* wp = (device const char4*)(Wq + (ulong)mGlob * 256ul + kb + qLoc);
                char4 q0 = wp[0], q1 = wp[1];
                sW[qLoc + 0u][rLoc] = half(q0.x) * sc; sW[qLoc + 1u][rLoc] = half(q0.y) * sc;
                sW[qLoc + 2u][rLoc] = half(q0.z) * sc; sW[qLoc + 3u][rLoc] = half(q0.w) * sc;
                sW[qLoc + 4u][rLoc] = half(q1.x) * sc; sW[qLoc + 5u][rLoc] = half(q1.y) * sc;
                sW[qLoc + 6u][rLoc] = half(q1.z) * sc; sW[qLoc + 7u][rLoc] = half(q1.w) * sc;
            } else {
                device const packed_ushort4* wp = (device const packed_ushort4*)(shard + p.wUpByteOff + ((ulong)mGlob * 256ul + kb + qLoc) * 2ul);
                ushort4 w0 = ushort4(wp[0]), w1 = ushort4(wp[1]);
                sW[qLoc + 0u][rLoc] = half(bf16_to_f32(w0.x)); sW[qLoc + 1u][rLoc] = half(bf16_to_f32(w0.y));
                sW[qLoc + 2u][rLoc] = half(bf16_to_f32(w0.z)); sW[qLoc + 3u][rLoc] = half(bf16_to_f32(w0.w));
                sW[qLoc + 4u][rLoc] = half(bf16_to_f32(w1.x)); sW[qLoc + 5u][rLoc] = half(bf16_to_f32(w1.y));
                sW[qLoc + 6u][rLoc] = half(bf16_to_f32(w1.z)); sW[qLoc + 7u][rLoc] = half(bf16_to_f32(w1.w));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
                simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u], 36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u], 36);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(c00, &sOut[sgT * 16u + 0u][sgM * 16u + 0u], 32);
        simdgroup_store(c01, &sOut[sgT * 16u + 0u][sgM * 16u + 8u], 32);
        simdgroup_store(c10, &sOut[sgT * 16u + 8u][sgM * 16u + 0u], 32);
        simdgroup_store(c11, &sOut[sgT * 16u + 8u][sgM * 16u + 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tGlob < p.T) {
            ulong hOff = (ulong)tGlob * 8192ul + s * 2048ul + colBase + qLoc;
            for (uint i = 0u; i < 8u; ++i) {
                mixAcc[i] += sigmoid_f32(sOut[rLoc][qLoc + i]) * float(hyperNorm[hOff + i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tGlob < p.T) {
        ulong dst = (ulong)tGlob * 2048ul + colBase + qLoc;
        for (uint i = 0u; i < 8u; ++i) {
            half h = half(mixAcc[i] * 0.25f);
            mixedOut[dst + i] = h;
            if (p.writeAne != 0u) {
                uint c = colBase + qLoc + i;
                uint hIdx = tGlob >> 9u;
                uint tLoc = tGlob & 511u;
                device half* dstAne = (hIdx == 0u) ? aneIn0 : ((hIdx == 1u) ? aneIn1 : ((hIdx == 2u) ? aneIn2 : aneIn3));
                if (p.writeAne == 1u) dstAne[(ulong)c * p.aneStrideHalf + tLoc] = h;
                else                  dstAne[(ulong)tLoc * 2048ul + c] = h;
            }
        }
    }
}

// Generic OCP MXFP4 simdgroup_matrix GEMM: Y[T, M] = X_f16[T, K] * W_mxfp4[M, K]^T
// Tile: BT=32, BM=32, BK=32 (exact 1 MXFP4 block per K-step, 128 threads, 4.6 KiB SRAM!)
// postOp: 0=raw f32 (Yf32), 1=raw f16 (Yf16), 2=fused HC inject into hyperState[T, 4, 2048] using injW[T, 4]!
struct GemmMxfp4ChunkParams {
    ulong packByteOff;
    ulong scaleByteOff;
    uint  T;
    uint  M;
    uint  K;
    uint  postOp;
};

// Arithmetic E2M1 nibble -> half. Bit-exact with E2M1_H LUT (values 0,0.5,1,1.5,2,3,4,6 + sign)
// but avoids dynamic constant-array indexing (which compiles to select chains / spills on Apple GPU).
// mag>=2: value = (1 + 0.5*(mag&1)) * 2^((mag>>1)-1)  ->  half bits 0x3800 + ((mag>>1)<<10) + ((mag&1)<<9)
inline half mxfp4_nib_half(uint n) {
    uint mag = n & 7u;
    half v;
    if (mag >= 2u) {
        v = as_type<half>(ushort(0x3800u + ((mag >> 1u) << 10u) + ((mag & 1u) << 9u)));
    } else {
        v = (mag == 1u) ? 0.5h : 0.0h;
    }
    return (n & 8u) ? -v : v;
}

// Generic OCP MXFP4 simdgroup_matrix GEMM: Y[T, M] = X_f16[T, K] * W_mxfp4[M, K]^T
// Tile: BT=64, BM=32, BK=32 + 1 KiB Hardware TMU RG16F FP4->FP16 dequantizer!
// Grid: (ceil(M/32), ceil(T/64)) x 128 threads
kernel void k_gemm_mxfp4_chunk(device const uchar* shard        [[buffer(0)]],
                               device const half*  X            [[buffer(1)]], // [T, K]
                               device float* Yf32               [[buffer(2)]], // [T, M] or hyperState[T, 8192]
                               device half*  Yf16               [[buffer(3)]], // [T, M]
                               device const float* injW         [[buffer(4)]], // [T, 4] (used if postOp==2)
                               constant GemmMxfp4ChunkParams& p [[buffer(5)]],
                               texture1d<half, access::read> lut [[texture(0)]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint sg    [[simdgroup_index_in_threadgroup]],
                               uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        struct { half sX[64][36]; half sW[32][36]; } i;
        float sOut[64][32];
    } sm;
    threadgroup half (&sX)[64][36] = sm.i.sX;
    threadgroup half (&sW)[32][36] = sm.i.sW;
    threadgroup float (&sOut)[64][32] = sm.sOut;

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 64u;
    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint Kb = p.K >> 5u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);
    uint rLoc = tid >> 2u;       // 0..31
    uint qIdx = tid & 3u;        // 0..3
    uint qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;
    bool hasHi = (tBase + 32u < p.T);
    bool hasQ2 = (tBase + 16u < p.T);

    for (uint b = 0u; b < Kb; ++b) {
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            uint tGlob = tBase + tr;
            if (tGlob < p.T) {
                device const half4* xp = (device const half4*)(X + (ulong)tGlob * p.K + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        if (mGlob < p.M) {
            half sc = half(e8m0_to_f32(shard[p.scaleByteOff + (ulong)mGlob * Kb + b]));
            uint w = as_type<uint>(uchar4(*(device const packed_uchar4*)(shard + p.packByteOff + (ulong)mGlob * (p.K >> 1u) + b * 16u + qIdx * 4u)));
            sW[qLoc + 0u][rLoc] = mxfp4_nib_half(w & 15u) * sc; sW[qLoc + 1u][rLoc] = mxfp4_nib_half((w >>  4) & 15u) * sc;
            sW[qLoc + 2u][rLoc] = mxfp4_nib_half((w >>  8) & 15u) * sc; sW[qLoc + 3u][rLoc] = mxfp4_nib_half((w >> 12) & 15u) * sc;
            sW[qLoc + 4u][rLoc] = mxfp4_nib_half((w >> 16) & 15u) * sc; sW[qLoc + 5u][rLoc] = mxfp4_nib_half((w >> 20) & 15u) * sc;
            sW[qLoc + 6u][rLoc] = mxfp4_nib_half((w >> 24) & 15u) * sc; sW[qLoc + 7u][rLoc] = mxfp4_nib_half((w >> 28) & 15u) * sc;
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 32u + 0u][kk],  36);
                simdgroup_load(a1, &sX[sgT * 32u + 8u][kk],  36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u],  36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u],  36);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                if (sgT != 0u || hasQ2) {
                    simdgroup_half8x8 a2, a3;
                    simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                    simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 32u + 0u][sgM * 16u + 0u],  32);
    simdgroup_store(c01, &sOut[sgT * 32u + 0u][sgM * 16u + 8u],  32);
    simdgroup_store(c10, &sOut[sgT * 32u + 8u][sgM * 16u + 0u],  32);
    simdgroup_store(c11, &sOut[sgT * 32u + 8u][sgM * 16u + 8u],  32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32);
    simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32);
    simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        uint tGlob = tBase + tr;
        if (tGlob < p.T) {
            if (p.postOp == 2u) {
                float iw0 = injW[tGlob * 4u + 0u], iw1 = injW[tGlob * 4u + 1u];
                float iw2 = injW[tGlob * 4u + 2u], iw3 = injW[tGlob * 4u + 3u];
                ulong hBase = (ulong)tGlob * 8192ul;
                for (uint i = 0u; i < 8u; ++i) {
                    uint mGlob = mBase + qLoc + i;
                    if (mGlob < 2048u) {
                        float y = sOut[tr][qLoc + i];
                        Yf32[hBase + 0u * 2048u + mGlob] += iw0 * y;
                        Yf32[hBase + 1u * 2048u + mGlob] += iw1 * y;
                        Yf32[hBase + 2u * 2048u + mGlob] += iw2 * y;
                        Yf32[hBase + 3u * 2048u + mGlob] += iw3 * y;
                    }
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    uint mGlob = mBase + qLoc + i;
                    if (mGlob < p.M) {
                        float y = sOut[tr][qLoc + i];
                        if (p.postOp == 0u) Yf32[(ulong)tGlob * p.M + mGlob] = y;
                        else                Yf16[(ulong)tGlob * p.M + mGlob] = half(y);
                    }
                }
            }
        }
    }
}

// Chunked PLE Dilated Causal Conv1d + Residual Add (T = 1..512)
struct ConvChunkParams {
    ulong convWByteOff;
    uint  T;
    uint  inSlot;
    uint  outSlot;
    uint  pad;
};

kernel void k_ple_dilated_conv_add_chunk(device float* hyperState      [[buffer(0)]],
                                         device const float* gatedVal  [[buffer(1)]],
                                         device const float* gvNormed  [[buffer(2)]],
                                         device float* convHists       [[buffer(3)]],
                                         device const uchar* shard     [[buffer(4)]],
                                         constant ConvChunkParams& p   [[buffer(5)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    ulong inBase = (ulong)p.inSlot * 73728ul;
    float h[9];
    for (uint i = 0u; i < 9u; ++i) h[i] = convHists[inBase + i * 8192u + gid];

    for (uint t = 0u; t < p.T; ++t) {
        ulong off = (ulong)t * 8192ul + gid;
        float cur = gvNormed[off];
        float c = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        hyperState[off] += gatedVal[off] + silu_f32(c);
        for (uint i = 0u; i < 8u; ++i) h[i] = h[i + 1u];
        h[8] = cur;
    }
    ulong oBase = (ulong)p.outSlot * 73728ul;
    for (uint i = 0u; i < 9u; ++i) convHists[oBase + i * 8192u + gid] = h[i];
}

// Chunked DeltaNet Causal Conv1d + SiLU in-place over mixedQKV[T, 8192]
kernel void k_deltanet_conv_silu_chunk(device float* mixedQKV        [[buffer(0)]],
                                       device float* convStates      [[buffer(1)]], // [5 * 3 * 8192]
                                       device const uchar* shard     [[buffer(2)]],
                                       constant ConvChunkParams& p   [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    ulong inBase = (ulong)p.inSlot * 24576ul;
    float h0 = convStates[inBase + 0u * 8192u + gid];
    float h1 = convStates[inBase + 1u * 8192u + gid];
    float h2 = convStates[inBase + 2u * 8192u + gid];

    for (uint t = 0u; t < p.T; ++t) {
        ulong off = (ulong)t * 8192ul + gid;
        float cur = mixedQKV[off];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        mixedQKV[off] = silu_f32(y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    ulong oBase = (ulong)p.outSlot * 24576ul;
    convStates[oBase + 0u * 8192u + gid] = h0;
    convStates[oBase + 1u * 8192u + gid] = h1;
    convStates[oBase + 2u * 8192u + gid] = h2;
}

// 128-TG (32 heads x 4 column-tiles of 32 cols) Register-Resident Exact DeltaNet Recurrence!
// Reads 2 MiB state ONCE and writes 2 MiB state ONCE per T-token chunk -> saturates ALL 40 M3 Max GPU cores!
struct DeltaNetChunkParams {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
    uint  T;
    uint  inSlot;
    uint  outSlot;
    uint  pad;
};

// Grid: (32 heads, 4 col-tiles) x 128 threads (4 SIMD-groups x 32 lanes)
kernel void k_deltanet_step_chunk(device const float* mixedQKV      [[buffer(0)]], // [T * 8192]
                                  device const float* aBuf          [[buffer(1)]], // [T * 32]
                                  device const float* bBuf          [[buffer(2)]], // [T * 32]
                                  device float* recStates           [[buffer(3)]], // [5 * 32 * 16384]
                                  device const uchar* shard         [[buffer(4)]],
                                  device float* dnRawOut            [[buffer(5)]], // [T * 4096]
                                  constant DeltaNetChunkParams& p   [[buffer(6)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint lane  [[thread_index_in_simdgroup]],
                                  uint sg    [[simdgroup_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][32];

    uint h = tgid.x;
    uint j = tgid.y * 32u + lane; // column 0..127 (each warp lane owns 1 col!)
    uint kh = h >> 1u;
    uint iBase = sg * 32u;        // each of 4 warps owns 32 rows of S[128, 128]!

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);

    device const float* Sin = recStates + ((ulong)p.inSlot * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sin[(iBase + r) * 128u + j];

    for (uint t = 0u; t < p.T; ++t) {
        device const float* qkvT = mixedQKV + (ulong)t * 8192ul;
        float qv = qkvT[kh * 128u + tid];
        float kv = qkvT[2048u + kh * 128u + tid];
        float qSq = simd_sum(qv * qv);
        float kSq = simd_sum(kv * kv);
        if (lane == 0u) { redQ[sg] = qSq; redK[sg] = kSq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
        float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
        qSh[tid] = qv * qInv;
        kSh[tid] = kv * kInv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g    = -exp(aLog) * softplus_f32(aBuf[t * 32u + h] + dtB);
        float dec  = exp(g);
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s = sReg[r] * dec;
            sReg[r] = s;
            kvPart += s * kSh[iBase + r];
        }
        colRed[sg][lane] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kvMem = colRed[0][lane] + colRed[1][lane] + colRed[2][lane] + colRed[3][lane];
        float vv = qkvT[4096u + h * 128u + j];
        float delta = (vv - kvMem) * beta;

        float outPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sNew = sReg[r] + kSh[iBase + r] * delta;
            sReg[r] = sNew;
            outPart += sNew * qSh[iBase + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        colRed[sg][lane] = outPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            dnRawOut[(ulong)t * 4096ul + h * 128u + j] = colRed[0][lane] + colRed[1][lane] + colRed[2][lane] + colRed[3][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Sout = recStates + ((ulong)p.outSlot * 32ul + (ulong)h) * 16384ul;
    for (uint r = 0u; r < 32u; ++r) Sout[(iBase + r) * 128u + j] = sReg[r];
}

// Split QK Conv1d+SiLU -> writes contiguous qkOut[T, 4096] (reads stride qkvStride = 4096 or 8192!)
struct ConvSplitParams {
    ulong convWByteOff;
    uint  T;
    uint  inSlot;
    uint  outSlot;
    uint  qkvStride;   // 4096 (ANE split) or 8192 (GPU-only)
    uint  fromAne;     // 0=GPU mixedQKV[t*8192 + 4096 + gid], 1=ANE aneOut0/1[gid * aneStrideHalf + t]
    uint  aneStrideHalf;
    uint  pad;
};

kernel void k_deltanet_conv_silu_qk_chunk(device const float* mixedQKV      [[buffer(0)]],
                                          device float* qkOut               [[buffer(1)]], // [T, 4096]
                                          device float* convStates          [[buffer(2)]], // [5 * 3 * 8192]
                                          device const uchar* shard         [[buffer(3)]],
                                          constant ConvSplitParams& p       [[buffer(4)]],
                                          uint gid [[thread_position_in_grid]]) {
    if (gid >= 4096u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
    ulong inBase = (ulong)p.inSlot * 24576ul;
    float h0 = convStates[inBase + 0u * 8192u + gid];
    float h1 = convStates[inBase + 1u * 8192u + gid];
    float h2 = convStates[inBase + 2u * 8192u + gid];
    for (uint t = 0u; t < p.T; ++t) {
        float cur = mixedQKV[(ulong)t * p.qkvStride + gid];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        qkOut[(ulong)t * 4096ul + gid] = silu_f32(y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    ulong oBase = (ulong)p.outSlot * 24576ul;
    convStates[oBase + 0u * 8192u + gid] = h0;
    convStates[oBase + 1u * 8192u + gid] = h1;
    convStates[oBase + 2u * 8192u + gid] = h2;
}

// Pre-L2-normalize Q (with 1/sqrt(128)) and K in-place inside qkBuf[T, 4096] -> enables ZERO-BARRIER DeltaNet!
// Grid: (32, T) x 128 threads (tgid.x 0..15 = Q heads, 16..31 = K heads)
kernel void k_deltanet_norm_qk_chunk(device float* qkBuf     [[buffer(0)]], // [T, 4096]
                                     constant uint& T        [[buffer(1)]],
                                     uint tid   [[thread_index_in_threadgroup]],
                                     uint lane  [[thread_index_in_simdgroup]],
                                     uint sg    [[simdgroup_index_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint t = tgid.y;
    if (t >= T) return;
    bool isQ = (tgid.x < 16u);
    uint kh  = isQ ? tgid.x : (tgid.x - 16u);
    ulong off = (ulong)t * 4096ul + (isQ ? 0ul : 2048ul) + kh * 128u + tid;
    float v = qkBuf[off];
    float sq = simd_sum(v * v);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(red[0] + red[1] + red[2] + red[3] + 1e-6f);
    if (isQ) inv *= rsqrt(128.0f);
    qkBuf[off] = v * inv;
}

// Split V Conv1d+SiLU -> reads directly from ANE zero-copy [0..4095, stride] OR GPU mixedQKV -> writes vOut[T, 4096]!
kernel void k_deltanet_conv_silu_v_chunk(device const float* mixedQKV      [[buffer(0)]],
                                         device const half*  aneOut0       [[buffer(1)]],
                                         device const half*  aneOut1       [[buffer(2)]],
                                         device float* vOut                [[buffer(3)]], // [T, 4096]
                                         device float* convStates          [[buffer(4)]], // [5 * 3 * 8192]
                                         device const uchar* shard         [[buffer(5)]],
                                         constant ConvSplitParams& p       [[buffer(6)]],
                                         device const half*  aneOut2       [[buffer(7)]],
                                         device const half*  aneOut3       [[buffer(8)]],
                                         uint gid [[thread_position_in_grid]]) {
    if (gid >= 4096u) return;
    uint ch = 4096u + gid;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[ch]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
    ulong inBase = (ulong)p.inSlot * 24576ul;
    float h0 = convStates[inBase + 0u * 8192u + ch];
    float h1 = convStates[inBase + 1u * 8192u + ch];
    float h2 = convStates[inBase + 2u * 8192u + ch];
    for (uint t = 0u; t < p.T; ++t) {
        float cur;
        if (p.fromAne != 0u) {
            if (gid < 2048u) {
                cur = mixedQKV[(ulong)t * p.qkvStride + ch]; // GPU computed Q+K+V[0..2047] (6144 ch)!
            } else {
                ulong aCh = (ulong)(gid - 2048u); // ANE computed V[2048..4095] at rows 0..2047!
                uint hIdx = t >> 9u, tLoc = t & 511u;
                device const half* srcA = (hIdx == 0u) ? aneOut0 : ((hIdx == 1u) ? aneOut1 : ((hIdx == 2u) ? aneOut2 : aneOut3));
                cur = float(srcA[aCh * p.aneStrideHalf + tLoc]);
            }
        } else {
            cur = mixedQKV[(ulong)t * 8192ul + ch];
        }
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        vOut[(ulong)t * 4096ul + gid] = silu_f32(y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    ulong oBase = (ulong)p.outSlot * 24576ul;
    convStates[oBase + 0u * 8192u + ch] = h0;
    convStates[oBase + 1u * 8192u + ch] = h1;
    convStates[oBase + 2u * 8192u + ch] = h2;
}

// ZERO-BARRIER WARP-PER-COLUMN float4 EXACT DELTANET RECURRENCE!
// Grid: (32 heads, 32 col-tiles of 4 cols) = 1,024 TGs x 128 threads (4 warps/TG, 1 warp = 1 column j!)
// Only 4 float registers/thread (sReg = float4), ZERO threadgroup_barrier() inside the T-token loop!
kernel void k_deltanet_step_chunk_fast(device const float* qkNorm        [[buffer(0)]], // [T, 4096] (0..2047=Q, 2048..4095=K)
                                       device const float* vBuf          [[buffer(1)]], // [T, 4096]
                                       device const float* aBuf          [[buffer(2)]], // [T, 32]
                                       device const float* bBuf          [[buffer(3)]], // [T, 32]
                                       device float* recStates           [[buffer(4)]], // [5 * 32 * 16384]
                                       device const uchar* shard         [[buffer(5)]],
                                       device float* dnRawOut            [[buffer(6)]], // [T, 4096]
                                       constant DeltaNetChunkParams& p   [[buffer(7)]],
                                       uint lane  [[thread_index_in_simdgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    uint h  = tgid.x;
    uint kh = h >> 1u;
    uint j  = tgid.y * 4u + sg; // column 0..127 owned by this warp!
    uint i0 = lane * 4u;        // rows i0..i0+3 owned by this lane!

    float negExpALog = -exp(bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]));
    float dtB        = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);

    device const float* Sin = recStates + ((ulong)p.inSlot * 32ul + (ulong)h) * 16384ul;
    float4 sReg = float4(Sin[(i0 + 0u) * 128u + j],
                         Sin[(i0 + 1u) * 128u + j],
                         Sin[(i0 + 2u) * 128u + j],
                         Sin[(i0 + 3u) * 128u + j]);

    uint qHeadOff = kh * 128u + i0;
    uint kHeadOff = 2048u + kh * 128u + i0;
    uint vColOff  = h * 128u + j;

    for (uint t = 0u; t < p.T; ++t) {
        ulong t4k = (ulong)t * 4096ul;
        float4 q4 = *(device const float4*)(qkNorm + t4k + qHeadOff);
        float4 k4 = *(device const float4*)(qkNorm + t4k + kHeadOff);

        float dec  = exp(negExpALog * softplus_f32(aBuf[t * 32u + h] + dtB));
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        sReg *= dec;
        float kvMem = simd_sum(dot(sReg, k4));
        float delta = (vBuf[t4k + vColOff] - kvMem) * beta;
        sReg += k4 * delta;
        float outV = simd_sum(dot(sReg, q4));
        if (lane == 0u) dnRawOut[t4k + vColOff] = outV;
    }

    device float* Sout = recStates + ((ulong)p.outSlot * 32ul + (ulong)h) * 16384ul;
    Sout[(i0 + 0u) * 128u + j] = sReg.x;
    Sout[(i0 + 1u) * 128u + j] = sReg.y;
    Sout[(i0 + 2u) * 128u + j] = sReg.z;
    Sout[(i0 + 3u) * 128u + j] = sReg.w;
}

// DeltaNet 1-Centered RMSNorm + Sigmoid Gate (reads Z from GPU zBuf OR directly from zero-copy ANE bAneOut[4096..8191, stride]!)
kernel void k_deltanet_norm_gate_chunk(device const float* dnRaw        [[buffer(0)]],
                                       device const float* zBuf         [[buffer(1)]],
                                       device const uchar* shard        [[buffer(2)]],
                                       device half* coreOutF16          [[buffer(3)]], // [T * 4096]
                                       constant DeltaNetChunkParams& p  [[buffer(4)]],
                                       device const half* aneOut0       [[buffer(5)]],
                                       device const half* aneOut1       [[buffer(6)]],
                                       device const half* aneOut2       [[buffer(7)]],
                                       device const half* aneOut3       [[buffer(8)]],
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint lane  [[thread_index_in_simdgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[4];
    uint h = tgid.x, t = tgid.y;
    if (t >= p.T) return;
    ulong off = (ulong)t * 4096ul + h * 128u + tid;
    float o = dnRaw[off];
    float sq = simd_sum(o * o);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
    float nw = bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[tid]);
    float zv;
    if (p.pad != 0u) { // p.pad = aneStrideHalf when Z comes directly from ANE [2048..6143, aneStrideHalf]!
        ulong zCh = 2048ul + h * 128u + tid;
        uint hIdx = t >> 9u, tLoc = t & 511u;
        device const half* srcA = (hIdx == 0u) ? aneOut0 : ((hIdx == 1u) ? aneOut1 : ((hIdx == 2u) ? aneOut2 : aneOut3));
        zv = float(srcA[zCh * p.pad + tLoc]);
    } else {
        zv = zBuf[off];
    }
    coreOutF16[off] = half((o * invRms * nw) * sigmoid_f32(zv));
}

// Split QSA Prep for Concurrent ANE qsaQ:
// 1) KV-only (runs on GPU while ANE computes 100% of qsaQ [8192]!) -> Grid (2, T) x 256 threads
kernel void k_qsa_prep_kv_only_b(device const float* kRaw        [[buffer(0)]],
                                 device const float* vRaw        [[buffer(1)]],
                                 device const uchar* shard       [[buffer(2)]],
                                 device uchar* kCacheQ           [[buffer(3)]],
                                 device half*  kCacheS           [[buffer(4)]],
                                 device uchar* vCacheQ           [[buffer(5)]],
                                 device half*  vCacheS           [[buffer(6)]],
                                 constant QsaPrepQuantParams& p  [[buffer(7)]],
                                 uint d     [[thread_index_in_threadgroup]],
                                 uint lane  [[thread_index_in_simdgroup]],
                                 uint sg    [[simdgroup_index_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y, h = tgid.x;
    uint pos = p.pos + t;
    float x = kRaw[(ulong)t * 512ul + h * 256u + d];
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / 256.0f + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(int(pos) + p.ropeDelta) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    float vv = vRaw[(ulong)t * 512ul + h * 256u + d];
    ulong tokIdx = (ulong)h * (ulong)p.maxSeq + (ulong)pos;
    if (p.kvQuant == 0u) {
        ((device half*)kCacheQ)[tokIdx * 256ul + d] = half(y);
        ((device half*)vCacheQ)[tokIdx * 256ul + d] = half(vv);
    } else if (p.kvQuant == 1u) {
        float amK = simd_max(fabs(y));
        float scK = (amK > 0.0f) ? (amK / 127.0f) : 1.0f, ivK = (amK > 0.0f) ? (127.0f / amK) : 0.0f;
        ((device char*)kCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(y * ivK)), -127, 127));
        if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
        float amV = simd_max(fabs(vv));
        float scV = (amV > 0.0f) ? (amV / 127.0f) : 1.0f, ivV = (amV > 0.0f) ? (127.0f / amV) : 0.0f;
        ((device char*)vCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(vv * ivV)), -127, 127));
        if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
    } else {
        float amK = simd_max(fabs(y));
        float scK = (amK > 0.0f) ? (amK / 7.0f) : 1.0f, ivK = (amK > 0.0f) ? (7.0f / amK) : 0.0f;
        int qk0 = clamp(int(rint(y * ivK)), -7, 7) + 8, qk1 = simd_shuffle_down(qk0, 1u);
        if ((lane & 1u) == 0u) kCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qk0 & 15) | ((qk1 & 15) << 4));
        if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
        float amV = simd_max(fabs(vv));
        float scV = (amV > 0.0f) ? (amV / 7.0f) : 1.0f, ivV = (amV > 0.0f) ? (7.0f / amV) : 0.0f;
        int qv0 = clamp(int(rint(vv * ivV)), -7, 7) + 8, qv1 = simd_shuffle_down(qv0, 1u);
        if ((lane & 1u) == 0u) vCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qv0 & 15) | ((qv1 & 15) << 4));
        if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
    }
}

// 2) Q-only reading heads 0..3 from GPU qRawGpu [T, 2048] & heads 4..15 from zero-copy ANE bAneOut0/1 [6144, p.pad]!
kernel void k_qsa_prep_q_from_ane_b(device const half* aneOut0      [[buffer(0)]],
                                    device const half* aneOut1      [[buffer(1)]],
                                    device const uchar* shard       [[buffer(2)]],
                                    device float* qOut              [[buffer(3)]],
                                    device float* gateOut           [[buffer(4)]],
                                    constant QsaPrepQuantParams& p  [[buffer(5)]],
                                    device const float* qRawGpu     [[buffer(6)]],
                                    device const half* aneOut2      [[buffer(7)]],
                                    device const half* aneOut3      [[buffer(8)]],
                                    uint d     [[thread_index_in_threadgroup]],
                                    uint lane  [[thread_index_in_simdgroup]],
                                    uint sg    [[simdgroup_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y, h = tgid.x;
    uint pos = p.pos + t;
    float x, gv;
    if (h < 4u) {
        x  = qRawGpu[(ulong)t * 2048ul + h * 512u + d];
        gv = qRawGpu[(ulong)t * 2048ul + h * 512u + 256u + d];
    } else {
        uint stride = p.pad; // aneStrideHalf (= 512)
        ulong qCh = (ulong)((h - 4u) * 512u + d);
        ulong gCh = (ulong)((h - 4u) * 512u + 256u + d);
        uint hIdx = t >> 9u, tLoc = t & 511u;
        device const half* srcA = (hIdx == 0u) ? aneOut0 : ((hIdx == 1u) ? aneOut1 : ((hIdx == 2u) ? aneOut2 : aneOut3));
        x  = float(srcA[qCh * stride + tLoc]);
        gv = float(srcA[gCh * stride + tLoc]);
    }
    gateOut[(ulong)t * 4096ul + h * 256u + d] = gv;
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / 256.0f + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(int(pos) + p.ropeDelta) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    qOut[(ulong)t * 4096ul + h * 256u + d] = y;
}

// Chunked QSA Indexer Q normalization+RoPE (parallel across T & 4 heads!)
// Grid: (4 heads, T) x 128 threads
struct QsaIdxChunkParams {
    ulong qNormOff;
    ulong kNormOff;
    uint  basePos;
    uint  maxGroups;
    float eps;
    float ropeTheta;
    uint  T;
    uint  inSlot;
    uint  outSlot;
    uint  pad;
    int   ropeDelta;
    uint  pad2;
};

kernel void k_qsa_idx_q_chunk(device const float* idxQK        [[buffer(0)]], // [T * 640]
                              device const uchar* shard        [[buffer(1)]],
                              device float* idxQOut            [[buffer(2)]], // [T * 512]
                              constant QsaIdxChunkParams& p    [[buffer(3)]],
                              uint d     [[thread_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[128];
    threadgroup float red[4];
    uint h = tgid.x, t = tgid.y;
    if (t >= p.T) return;
    float x = idxQK[(ulong)t * 640ul + h * 128u + d];
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
    float qW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    buf[d] = x * invRms * qW;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = float(int(p.basePos + t) + p.ropeDelta) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    idxQOut[(ulong)t * 512ul + h * 128u + d] = y;
}

// Chunked QSA Indexer K 4-token compression -> Q8_0 compKQ/S + tailRing[outSlot]
// Grid: 1 TG x 128 threads
kernel void k_qsa_idx_k_tail_chunk(device const float* idxQK        [[buffer(0)]],
                                   device const uchar* shard        [[buffer(1)]],
                                   device float* tailRing           [[buffer(2)]],
                                   device char*  compKQ             [[buffer(3)]],
                                   device half*  compKS             [[buffer(4)]],
                                   constant QsaIdxChunkParams& p    [[buffer(5)]],
                                   uint d    [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[128];
    threadgroup float red[4];
    ulong inBase = (ulong)p.inSlot * 512ul;
    float t0 = tailRing[inBase + 0u * 128u + d];
    float t1 = tailRing[inBase + 1u * 128u + d];
    float t2 = tailRing[inBase + 2u * 128u + d];
    float t3 = tailRing[inBase + 3u * 128u + d];
    float kW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    float invFreq = (d < 64u) ? (1.0f / pow(p.ropeTheta, float(((d < 32u) ? d : (d - 32u)) * 2u) / 64.0f)) : 0.0f;

    for (uint ti = 0u; ti < p.T; ++ti) {
        uint pos = p.basePos + ti;
        float kv = idxQK[(ulong)ti * 640ul + 512u + d];
        uint slot = pos & 3u;
        if      (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else                 t3 = kv;

        if (slot == 3u) {
            uint g = pos >> 2u;
            uint gStart = g << 2u;
            float m = 0.25f * (t0 + t1 + t2 + t3);
            float sq = simd_sum(m * m);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = m * invRms * kW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = float(int(gStart) + p.ropeDelta) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            if (g < p.maxGroups) {
                float am = simd_max(fabs(y));
                float sc = (am > 0.0f) ? (am / 127.0f) : 1.0f;
                float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                compKQ[(ulong)g * 128ul + d] = char(clamp(int(rint(y * iv)), -127, 127));
                if (lane == 0u) compKS[(ulong)g * 4ul + sg] = half(sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    ulong oBase = (ulong)p.outSlot * 512ul;
    tailRing[oBase + 0u * 128u + d] = t0;
    tailRing[oBase + 1u * 128u + d] = t1;
    tailRing[oBase + 2u * 128u + d] = t2;
    tailRing[oBase + 3u * 128u + d] = t3;
}

// Zero u32 buffer helper
kernel void k_zero_u32(device uint* buf [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) buf[gid] = 0u;
}

// 16-Query Coalesced QSA Indexer Scoring + Histogram (reads compK ONCE for 16 queries = 16x less DRAM traffic!)
struct QsaIdxSbParams {
    uint baseSeqLen;  // basePos + 1 + tOff
    uint scoreStride; // maxGroups
    uint tOff;
    uint sbLen;       // 1..16
};

// Grid: (ceil(maxGroupsEnd / 64), 1) x 256 threads
kernel void k_qsa_idx_score_hist_sb16(device const float* idxQ       [[buffer(0)]], // [T * 512]
                                      device const uint4* compKQ     [[buffer(1)]],
                                      device const half*  compKS     [[buffer(2)]],
                                      device float* scoresOut        [[buffer(3)]], // [sbLen * scoreStride]
                                      device atomic_uint* histBuf    [[buffer(4)]], // [sbLen * 2048]
                                      constant QsaIdxSbParams& p     [[buffer(5)]],
                                      uint tid  [[thread_index_in_threadgroup]],
                                      uint tgid [[threadgroup_position_in_grid]]) {
    uint maxG = (p.baseSeqLen + p.sbLen - 1u) >> 2u;
    uint g = tgid * 64u + (tid >> 2u);
    uint qLane = tid & 3u;
    uint laneId = tid & 31u;

    float sc = 0.0f;
    float4 k0 = float4(0.0f), k1 = float4(0.0f), k2 = float4(0.0f), k3 = float4(0.0f);
    float4 k4 = float4(0.0f), k5 = float4(0.0f), k6 = float4(0.0f), k7 = float4(0.0f);
    if (g < maxG) {
        sc = float(compKS[(ulong)g * 4ul + qLane]);
        uint4 p0 = compKQ[(ulong)g * 8ul + qLane * 2u + 0u];
        uint4 p1 = compKQ[(ulong)g * 8ul + qLane * 2u + 1u];
        k0 = float4(as_type<char4>(p0.x)); k1 = float4(as_type<char4>(p0.y));
        k2 = float4(as_type<char4>(p0.z)); k3 = float4(as_type<char4>(p0.w));
        k4 = float4(as_type<char4>(p1.x)); k5 = float4(as_type<char4>(p1.y));
        k6 = float4(as_type<char4>(p1.z)); k7 = float4(as_type<char4>(p1.w));
    }
    uint o = qLane * 8u;

    for (uint bi = 0u; bi < p.sbLen; ++bi) {
        uint nGroups = (p.baseSeqLen + bi) >> 2u;
        uint myBin = 0u;
        if (g < nGroups) {
            device const float4* qBase = (device const float4*)(idxQ + (ulong)(p.tOff + bi) * 512ul);
            device const float4* q0 = qBase + 0u  + o;
            device const float4* q1 = qBase + 32u + o;
            device const float4* q2 = qBase + 64u + o;
            device const float4* q3 = qBase + 96u + o;
            float d0 = (dot(k0, q0[0]) + dot(k1, q0[1]) + dot(k2, q0[2]) + dot(k3, q0[3])
                      + dot(k4, q0[4]) + dot(k5, q0[5]) + dot(k6, q0[6]) + dot(k7, q0[7])) * sc;
            float d1 = (dot(k0, q1[0]) + dot(k1, q1[1]) + dot(k2, q1[2]) + dot(k3, q1[3])
                      + dot(k4, q1[4]) + dot(k5, q1[5]) + dot(k6, q1[6]) + dot(k7, q1[7])) * sc;
            float d2 = (dot(k0, q2[0]) + dot(k1, q2[1]) + dot(k2, q2[2]) + dot(k3, q2[3])
                      + dot(k4, q2[4]) + dot(k5, q2[5]) + dot(k6, q2[6]) + dot(k7, q2[7])) * sc;
            float d3 = (dot(k0, q3[0]) + dot(k1, q3[1]) + dot(k2, q3[2]) + dot(k3, q3[3])
                      + dot(k4, q3[4]) + dot(k5, q3[5]) + dot(k6, q3[6]) + dot(k7, q3[7])) * sc;
            d0 += simd_shuffle_xor(d0, 2u); d0 += simd_shuffle_xor(d0, 1u);
            d1 += simd_shuffle_xor(d1, 2u); d1 += simd_shuffle_xor(d1, 1u);
            d2 += simd_shuffle_xor(d2, 2u); d2 += simd_shuffle_xor(d2, 1u);
            d3 += simd_shuffle_xor(d3, 2u); d3 += simd_shuffle_xor(d3, 1u);
            if (qLane == 0u) {
                float s = (g < 4u)
                    ? as_type<float>(2046u << 20u)
                    : (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * 0.0883883476f;
                scoresOut[(ulong)bi * p.scoreStride + g] = s;
                myBin = min(2047u, as_type<uint>(s) >> 20u);
            }
        }
        uint sameMask = 0u;
        for (uint k = 0u; k < 32u; k += 4u) {
            uint ob = simd_shuffle(myBin, k);
            if (ob == myBin) sameMask |= (1u << k);
        }
        if (myBin > 0u && ctz(sameMask) == laneId) {
            atomic_fetch_add_explicit(&histBuf[bi * 2048u + myBin], popcount(sameMask), memory_order_relaxed);
        }
    }
}

// Prefill super-block variants of k_qsa_idx_top512_scatter / _select: output rows at tOff + bi.
kernel void k_qsa_idx_top512_scatter_sb(device const float* scoresIn  [[buffer(0)]],
                                        device const uint* metaBuf    [[buffer(1)]], // [sbLen * 4]
                                        device uint* selGroupsOut     [[buffer(2)]], // [T * 512]
                                        constant QsaIdxSbParams& p    [[buffer(3)]],
                                        device const uint* blockCnt   [[buffer(4)]], // [sbLen * 2048]
                                        uint tid  [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter(scoresIn + (ulong)bi * p.scoreStride, blockCnt + bi * 2048u, selGroupsOut + (p.tOff + bi) * 512u,
                       (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, false,
                       tid, lane, sg, sgTot, sgBase);
}

kernel void k_qsa_idx_top512_select_sb(device const float* scoresIn  [[buffer(0)]],
                                       device const uint* metaBuf    [[buffer(1)]], // [sbLen * 4]
                                       device uint* selGroupsOut     [[buffer(2)]], // [T * 512]
                                       constant QsaIdxSbParams& p    [[buffer(3)]],
                                       uint tid  [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg   [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter(scoresIn + (ulong)bi * p.scoreStride, nullptr, selGroupsOut + (p.tOff + bi) * 512u,
                       (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, true,
                       tid, lane, sg, sgTot, sgBase);
}

// Chunked Sparse QSA FlashAttention -> writes row-major half coreOut[T, 4096]!
// Grid: (16 heads, T) x 256 threads
kernel void k_qsa_attend_sparse_chunk(device const float* qIn         [[buffer(0)]],
                                      device const float* gateIn      [[buffer(1)]],
                                      device const uchar* kCacheQ     [[buffer(2)]],
                                      device const half*  kCacheS     [[buffer(3)]],
                                      device const uchar* vCacheQ     [[buffer(4)]],
                                      device const half*  vCacheS     [[buffer(5)]],
                                      device const uint*  selGroups   [[buffer(6)]], // [T * 512]
                                      device half* attnOutF16         [[buffer(7)]], // [T * 4096]
                                      constant QsaAttnSparseParams& p [[buffer(8)]],
                                      uint lane  [[thread_index_in_simdgroup]],
                                      uint sg    [[simdgroup_index_in_threadgroup]],
                                      uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float  smM[8];
    threadgroup float  smL[8];
    threadgroup float4 smO0[8][32];
    threadgroup float4 smO1[8][32];

    uint h = tgid.x, bi = tgid.y;
    if (bi >= p.B) return;
    uint seqLenT = p.baseSeqLen + bi;
    uint completeGroups = seqLenT >> 2u;
    bool useSparse = (completeGroups > 512u);
    uint tailLen = seqLenT & 3u;
    uint totalAttend = useSparse ? (2048u + tailLen) : seqLenT;

    uint kvh = h >> 3u;
    device const float4* qHead4 = (device const float4*)(qIn + (ulong)bi * 4096ul + h * 256u);
    float4 q0 = qHead4[lane * 2u + 0u] * 0.0625f;
    float4 q1 = qHead4[lane * 2u + 1u] * 0.0625f;

    ulong headTokOff = (ulong)kvh * (ulong)p.maxSeq;
    float mMax = -1e30f;
    float lSum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint idx = sg; idx < totalAttend; idx += 8u) {
        uint t;
        if (!useSparse) {
            t = idx;
        } else if (idx < 2048u) {
            uint g = selGroups[bi * 512u + (idx >> 2u)];
            t = (g << 2u) | (idx & 3u);
        } else {
            t = (completeGroups << 2u) + (idx - 2048u);
        }
        ulong tokIdx = headTokOff + (ulong)t;
        float4 k0, k1, v0, v1;
        if (p.kvQuant == 0u) {
            device const half4* kt = ((device const half4*)kCacheQ) + tokIdx * 64ul;
            device const half4* vt = ((device const half4*)vCacheQ) + tokIdx * 64ul;
            k0 = float4(kt[lane * 2u + 0u]); k1 = float4(kt[lane * 2u + 1u]);
            v0 = float4(vt[lane * 2u + 0u]); v1 = float4(vt[lane * 2u + 1u]);
        } else if (p.kvQuant == 1u) {
            float ksc = float(kCacheS[tokIdx * 8ul + (lane >> 2u)]);
            float vsc = float(vCacheS[tokIdx * 8ul + (lane >> 2u)]);
            device const char4* kt = ((device const char4*)kCacheQ) + tokIdx * 64ul;
            device const char4* vt = ((device const char4*)vCacheQ) + tokIdx * 64ul;
            k0 = float4(kt[lane * 2u + 0u]) * ksc; k1 = float4(kt[lane * 2u + 1u]) * ksc;
            v0 = float4(vt[lane * 2u + 0u]) * vsc; v1 = float4(vt[lane * 2u + 1u]) * vsc;
        } else {
            float ksc = float(kCacheS[tokIdx * 8ul + (lane >> 2u)]);
            float vsc = float(vCacheS[tokIdx * 8ul + (lane >> 2u)]);
            uint kw = ((device const uint*)kCacheQ)[tokIdx * 32ul + lane];
            uint vw = ((device const uint*)vCacheQ)[tokIdx * 32ul + lane];
            k0 = float4(int(kw&15u)-8, int((kw>>4)&15u)-8, int((kw>>8)&15u)-8, int((kw>>12)&15u)-8) * ksc;
            k1 = float4(int((kw>>16)&15u)-8, int((kw>>20)&15u)-8, int((kw>>24)&15u)-8, int((kw>>28)&15u)-8) * ksc;
            v0 = float4(int(vw&15u)-8, int((vw>>4)&15u)-8, int((vw>>8)&15u)-8, int((vw>>12)&15u)-8) * vsc;
            v1 = float4(int((vw>>16)&15u)-8, int((vw>>20)&15u)-8, int((vw>>24)&15u)-8, int((vw>>28)&15u)-8) * vsc;
        }
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));
        float mNew = max(mMax, score);
        float alpha = exp(mMax - mNew);
        float w = exp(score - mNew);
        lSum = lSum * alpha + w;
        o0 = o0 * alpha + w * v0;
        o1 = o1 * alpha + w * v1;
        mMax = mNew;
    }

    if (lane == 0u) { smM[sg] = mMax; smL[sg] = lSum; }
    smO0[sg][lane] = o0;
    smO1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gMax = -1e30f;
        for (uint s = 0u; s < 8u; ++s) gMax = max(gMax, smM[s]);
        float gL = 0.0f;
        float4 gO0 = float4(0.0f), gO1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (smL[s] > 0.0f) {
                float sc = exp(smM[s] - gMax);
                gL  += smL[s] * sc;
                gO0 += smO0[s][lane] * sc;
                gO1 += smO1[s][lane] * sc;
            }
        }
        float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
        float4 r0 = gO0 * invL, r1 = gO1 * invL;
        device const float4* gt4 = (device const float4*)(gateIn + (ulong)bi * 4096ul + h * 256u);
        float4 g0 = gt4[lane * 2u], g1 = gt4[lane * 2u + 1u];
        device half4* dst4 = (device half4*)(attnOutF16 + (ulong)bi * 4096ul + h * 256u);
        dst4[lane * 2u + 0u] = half4(r0.x * sigmoid_f32(g0.x), r0.y * sigmoid_f32(g0.y), r0.z * sigmoid_f32(g0.z), r0.w * sigmoid_f32(g0.w));
        dst4[lane * 2u + 1u] = half4(r1.x * sigmoid_f32(g1.x), r1.y * sigmoid_f32(g1.y), r1.z * sigmoid_f32(g1.z), r1.w * sigmoid_f32(g1.w));
    }
}

// ============================================================================
// TOKEN-GROUPED BATCHED MoE FOR CHUNKED PREFILL (Zero-Atomic, 1 Weight Read/Expert!)
// ============================================================================

// Step 1: Softmax + Top-8 per token + atomic expert histogram count!
// Grid: (T, 1) x 256 threads
kernel void k_moe_route_count_chunk(device const float* routerLogits [[buffer(0)]], // [T * 256]
                                    device const float* sharedRaw    [[buffer(1)]], // [T]
                                    device uint*  topIdxOut          [[buffer(2)]], // [T * 8]
                                    device float* topWOut            [[buffer(3)]], // [T * 8]
                                    device float* sharedGateOut      [[buffer(4)]], // [T]
                                    device atomic_uint* expCounts    [[buffer(5)]], // [256]
                                    uint tid  [[thread_index_in_threadgroup]],
                                    uint t    [[threadgroup_position_in_grid]]) {
    threadgroup float probs[256];
    threadgroup float smMax[8];
    threadgroup float smSum[8];

    float x = routerLogits[(ulong)t * 256ul + tid];
    float m = simd_max(x);
    if ((tid & 31u) == 0u) smMax[tid >> 5u] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gMax = max(max(max(smMax[0], smMax[1]), max(smMax[2], smMax[3])),
                     max(max(smMax[4], smMax[5]), max(smMax[6], smMax[7])));
    float ex = exp(x - gMax);
    float s = simd_sum(ex);
    if ((tid & 31u) == 0u) smSum[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gSum = smSum[0]+smSum[1]+smSum[2]+smSum[3]+smSum[4]+smSum[5]+smSum[6]+smSum[7];
    probs[tid] = ex / gSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint  bestI[8];
        float bestV[8];
        for (int k = 0; k < 8; ++k) { bestI[k] = 0u; bestV[k] = -1.0f; }
        for (uint e = 0u; e < 256u; ++e) {
            float p = probs[e];
            if (p > bestV[7]) {
                int j = 7;
                while (j > 0 && p > bestV[j - 1]) {
                    bestV[j] = bestV[j - 1];
                    bestI[j] = bestI[j - 1];
                    --j;
                }
                bestV[j] = p;
                bestI[j] = e;
            }
        }
        float wSum = bestV[0]+bestV[1]+bestV[2]+bestV[3]+bestV[4]+bestV[5]+bestV[6]+bestV[7];
        float invW = 1.0f / max(wSum, 1e-12f);
        for (uint k = 0u; k < 8u; ++k) {
            topIdxOut[t * 8u + k] = bestI[k];
            topWOut[t * 8u + k]   = bestV[k] * invW;
            atomic_fetch_add_explicit(&expCounts[bestI[k]], 1u, memory_order_relaxed);
        }
        sharedGateOut[t] = sigmoid_f32(sharedRaw[t]);
    }
}

// Step 2: Exclusive prefix sum of expCounts[256] -> expOffs[257]
// Grid: 1 TG x 256 threads
kernel void k_moe_prefix_sum_chunk(device const uint* expCounts [[buffer(0)]],
                                   device uint* expOffs         [[buffer(1)]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint cSh[256];
    cSh[tid] = expCounts[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            expOffs[e] = acc;
            acc += cSh[e];
        }
        expOffs[256] = acc;
    }
}

// Step 3: Scatter token inputs into contiguous per-expert buckets + record tokBucketSlot[t*8 + k]!
// A bucket holds its tokens in token order: the slot is the number of earlier tokens routed to the same expert
// (a token's 8 experts are distinct). The order matters, because the first 128 tokens of the heaviest experts
// run on the ANE and the rest on the GPU, which round differently; with slots handed out by an atomic cursor
// that split changed from run to run.
// Grid: (T, 8) x 256 threads
kernel void k_moe_gather_buckets_chunk(device const half* mixedIn        [[buffer(0)]], // [T, 2048]
                                       device const uint4* topIdx        [[buffer(1)]], // [T, 8]
                                       device const uint* expOffs        [[buffer(2)]], // [257]
                                       device half* moeInBuckets         [[buffer(3)]], // [T*8, 2048]
                                       device uint* tokBucketSlot        [[buffer(4)]], // [T, 8]
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint lane  [[thread_index_in_simdgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint sgCnt[8];
    uint t = tgid.x, k = tgid.y;
    uint eid = topIdx[t * 2u + (k >> 2u)][k & 3u];
    uint c = 0u;
    for (uint j = tid; j < t; j += 256u) {
        c += (any(topIdx[j * 2u] == eid) || any(topIdx[j * 2u + 1u] == eid)) ? 1u : 0u;
    }
    c = simd_sum(c);
    if (lane == 0u) sgCnt[sg] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = expOffs[eid] + sgCnt[0] + sgCnt[1] + sgCnt[2] + sgCnt[3] + sgCnt[4] + sgCnt[5] + sgCnt[6] + sgCnt[7];
    if (tid == 0u) tokBucketSlot[t * 8u + k] = slot;
    device const half4* src = (device const half4*)(mixedIn + (ulong)t * 2048ul);
    device half4*       dst = (device half4*)(moeInBuckets + (ulong)slot * 2048ul);
    dst[tid]        = src[tid];
    dst[tid + 256u] = src[tid + 256u];
}

// Step 4a: Token-Grouped Fused Gate+Up+SwiGLU MXFP4 simdgroup_matrix (BT=32, BM=32, BK=32 + Hardware TMU!)
// Covers up to 32 tokens per expert in ONE SINGLE WEIGHT PASS (99.5% of experts at T=512!)
// Step 4a: 4-Warp BT=32 BM=16 Zero-Spill Token-Grouped MoE Gate+Up+SwiGLU (4.8 KiB SRAM = 4 TGs/core, 4 accum/warp!)
// Grid: (512/16 = 32, 256 experts) x 128 threads (sg 0..3: sgT = sg>>1 -> 2x16=32 tokens, sgGU = sg&1 -> Gate or Up ONLY!)
kernel void k_moe_gate_up_chunk(device const uchar* shard2      [[buffer(0)]],
                                device const uchar* shard3      [[buffer(1)]],
                                device const ExpertDesc* table  [[buffer(2)]],
                                device const uint* expCounts    [[buffer(3)]],
                                device const uint* expOffs      [[buffer(4)]],
                                device const half* moeIn        [[buffer(5)]], // [T*8, 2048]
                                device half* moeMid             [[buffer(6)]], // [T*8, 512]
                                texture1d<half, access::read> lut [[texture(0)]],
                                uint tid   [[thread_index_in_threadgroup]],
                                uint sg    [[simdgroup_index_in_threadgroup]],
                                uint2 tgid [[threadgroup_position_in_grid]]) {
    uint eid = tgid.y;
    uint cnt = expCounts[eid];
    if (cnt == 0u) return;

    threadgroup union {
        struct { half sX[32][36]; half sWg[32][20]; half sWu[32][20]; } i;
        struct { float sOg[32][16]; float sOu[32][16]; } o;
    } sm;
    threadgroup half (&sX)[32][36]   = sm.i.sX;
    threadgroup half (&sWg)[32][20]  = sm.i.sWg;
    threadgroup half (&sWu)[32][20]  = sm.i.sWu;
    threadgroup float (&sOg)[32][16] = sm.o.sOg;
    threadgroup float (&sOu)[32][16] = sm.o.sOu;

    uint start = expOffs[eid];
    uint mBase = tgid.x * 16u;
    ExpertDesc ed = table[eid];
    device const uchar* shG = (ed.shardMask & 1u) ? shard3 : shard2;
    device const uchar* shU = (ed.shardMask & 2u) ? shard3 : shard2;

    uint sgT  = sg >> 1u;  // 0..1 -> token rows 0..15, 16..31 (exact match to M_e=32 at T=1024!)
    uint sgGU = sg & 1u;   // 0 = Gate ONLY, 1 = Up ONLY -> ONLY 4 accum/warp (ZERO register spill!)
    uint xRow = tid >> 2u; // 0..31
    uint qIdx = tid & 3u;  // 0..3
    uint qLoc = qIdx * 8u; // 0, 8, 16, 24

    uint wRow  = (tid >> 2u) & 15u;
    uint mGlob = mBase + wRow;
    bool isUpLoad = (tid >= 64u);

    for (uint tOff = 0u; tOff < cnt; tOff += 32u) {
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

        for (uint b = 0u; b < 64u; ++b) {
            uint kb = b << 5u;
            if (tOff + xRow < cnt) {
                device const half4* xp = (device const half4*)(moeIn + (ulong)(start + tOff + xRow) * 2048ul + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[xRow][qLoc + 0u] = v0.x; sX[xRow][qLoc + 1u] = v0.y; sX[xRow][qLoc + 2u] = v0.z; sX[xRow][qLoc + 3u] = v0.w;
                sX[xRow][qLoc + 4u] = v1.x; sX[xRow][qLoc + 5u] = v1.y; sX[xRow][qLoc + 6u] = v1.z; sX[xRow][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[xRow][qLoc + i] = 0.0h;
            }
            if (!isUpLoad) {
                half sG = half(e8m0_to_f32(shG[ed.gateScaleOff + (ulong)mGlob * 64ul + b]));
                uint wg = as_type<uint>(uchar4(*(device const packed_uchar4*)(shG + ed.gatePackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u)));
                sWg[qLoc + 0u][wRow] = E2M1_H[ wg        & 15u] * sG; sWg[qLoc + 1u][wRow] = E2M1_H[(wg >>  4) & 15u] * sG;
                sWg[qLoc + 2u][wRow] = E2M1_H[(wg >>  8) & 15u] * sG; sWg[qLoc + 3u][wRow] = E2M1_H[(wg >> 12) & 15u] * sG;
                sWg[qLoc + 4u][wRow] = E2M1_H[(wg >> 16) & 15u] * sG; sWg[qLoc + 5u][wRow] = E2M1_H[(wg >> 20) & 15u] * sG;
                sWg[qLoc + 6u][wRow] = E2M1_H[(wg >> 24) & 15u] * sG; sWg[qLoc + 7u][wRow] = E2M1_H[(wg >> 28) & 15u] * sG;
            } else {
                half sU = half(e8m0_to_f32(shU[ed.upScaleOff + (ulong)mGlob * 64ul + b]));
                uint wu = as_type<uint>(uchar4(*(device const packed_uchar4*)(shU + ed.upPackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u)));
                sWu[qLoc + 0u][wRow] = E2M1_H[ wu        & 15u] * sU; sWu[qLoc + 1u][wRow] = E2M1_H[(wu >>  4) & 15u] * sU;
                sWu[qLoc + 2u][wRow] = E2M1_H[(wu >>  8) & 15u] * sU; sWu[qLoc + 3u][wRow] = E2M1_H[(wu >> 12) & 15u] * sU;
                sWu[qLoc + 4u][wRow] = E2M1_H[(wu >> 16) & 15u] * sU; sWu[qLoc + 5u][wRow] = E2M1_H[(wu >> 20) & 15u] * sU;
                sWu[qLoc + 6u][wRow] = E2M1_H[(wu >> 24) & 15u] * sU; sWu[qLoc + 7u][wRow] = E2M1_H[(wu >> 28) & 15u] * sU;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgGU == 0u) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, bw0, bw1;
                    simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
                    simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
                    simdgroup_load(bw0, &sWg[kk][0u], 20);
                    simdgroup_load(bw1, &sWg[kk][8u], 20);
                    simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                    simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
                }
            } else {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, bw0, bw1;
                    simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
                    simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
                    simdgroup_load(bw0, &sWu[kk][0u], 20);
                    simdgroup_load(bw1, &sWu[kk][8u], 20);
                    simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                    simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgGU == 0u) {
            simdgroup_store(c00, &sOg[sgT * 16u + 0u][0u], 16);
            simdgroup_store(c01, &sOg[sgT * 16u + 0u][8u], 16);
            simdgroup_store(c10, &sOg[sgT * 16u + 8u][0u], 16);
            simdgroup_store(c11, &sOg[sgT * 16u + 8u][8u], 16);
        } else {
            simdgroup_store(c00, &sOu[sgT * 16u + 0u][0u], 16);
            simdgroup_store(c01, &sOu[sgT * 16u + 0u][8u], 16);
            simdgroup_store(c10, &sOu[sgT * 16u + 8u][0u], 16);
            simdgroup_store(c11, &sOu[sgT * 16u + 8u][8u], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tOff + xRow < cnt) {
            uint col4 = qIdx * 4u;
            device half* dst = moeMid + (ulong)(start + tOff + xRow) * 512ul + mBase + col4;
            for (uint i = 0u; i < 4u; ++i) dst[i] = half(silu_f32(sOg[xRow][col4 + i]) * sOu[xRow][col4 + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Step 4b: Shared Expert Fused Gate+Up+SwiGLU MXFP4 simdgroup_matrix (BT=32, BM=32 + TMU!)
// Grid: (512/32 = 16, ceil(T/32)) x 128 threads
kernel void k_moe_shared_gate_up_chunk(device const uchar* shard2      [[buffer(0)]],
                                       device const uchar* shard3      [[buffer(1)]],
                                       device const ExpertDesc* table  [[buffer(2)]],
                                       device const half* mixedIn      [[buffer(3)]], // [T, 2048]
                                       device half* shMidOut           [[buffer(4)]], // [T, 512]
                                       constant uint& T                [[buffer(5)]],
                                       texture1d<half, access::read> lut [[texture(0)]],
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sX[32][36];
    threadgroup half  sW[32][36];
    threadgroup float sOg[32][32];
    threadgroup float sOu[32][32];

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 32u;
    ExpertDesc ed = table[256];
    device const uchar* shG = (ed.shardMask & 1u) ? shard3 : shard2;
    device const uchar* shU = (ed.shardMask & 2u) ? shard3 : shard2;

    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u, qIdx = tid & 3u, qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;

    simdgroup_float8x8 g00(0.0f), g01(0.0f), g10(0.0f), g11(0.0f);
    simdgroup_float8x8 u00(0.0f), u01(0.0f), u10(0.0f), u11(0.0f);

    for (uint b = 0u; b < 64u; ++b) {
        uint kb = b << 5u;
        if (tBase + rLoc < T) {
            device const half4* xp = (device const half4*)(mixedIn + (ulong)(tBase + rLoc) * 2048ul + kb + qLoc);
            half4 v0 = xp[0], v1 = xp[1];
            sX[rLoc][qLoc + 0u] = v0.x; sX[rLoc][qLoc + 1u] = v0.y; sX[rLoc][qLoc + 2u] = v0.z; sX[rLoc][qLoc + 3u] = v0.w;
            sX[rLoc][qLoc + 4u] = v1.x; sX[rLoc][qLoc + 5u] = v1.y; sX[rLoc][qLoc + 6u] = v1.z; sX[rLoc][qLoc + 7u] = v1.w;
        } else {
            for (uint i = 0u; i < 8u; ++i) sX[rLoc][qLoc + i] = 0.0h;
        }
        {
            half scG = half(e8m0_to_f32(shG[ed.gateScaleOff + (ulong)mGlob * 64ul + b]));
            device const uchar* bpG = shG + ed.gatePackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u;
            half2 d0 = lut.read(uint(bpG[0])).xy * scG; half2 d1 = lut.read(uint(bpG[1])).xy * scG;
            half2 d2 = lut.read(uint(bpG[2])).xy * scG; half2 d3 = lut.read(uint(bpG[3])).xy * scG;
            sW[qLoc + 0u][rLoc] = d0.x; sW[qLoc + 1u][rLoc] = d0.y;
            sW[qLoc + 2u][rLoc] = d1.x; sW[qLoc + 3u][rLoc] = d1.y;
            sW[qLoc + 4u][rLoc] = d2.x; sW[qLoc + 5u][rLoc] = d2.y;
            sW[qLoc + 6u][rLoc] = d3.x; sW[qLoc + 7u][rLoc] = d3.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bw0, bw1;
            simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
            simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
            simdgroup_load(bw0, &sW[kk][sgM * 16u + 0u], 36);
            simdgroup_load(bw1, &sW[kk][sgM * 16u + 8u], 36);
            simdgroup_multiply_accumulate(g00, a0, bw0, g00); simdgroup_multiply_accumulate(g01, a0, bw1, g01);
            simdgroup_multiply_accumulate(g10, a1, bw0, g10); simdgroup_multiply_accumulate(g11, a1, bw1, g11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            half scU = half(e8m0_to_f32(shU[ed.upScaleOff + (ulong)mGlob * 64ul + b]));
            device const uchar* bpU = shU + ed.upPackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u;
            half2 d0 = lut.read(uint(bpU[0])).xy * scU; half2 d1 = lut.read(uint(bpU[1])).xy * scU;
            half2 d2 = lut.read(uint(bpU[2])).xy * scU; half2 d3 = lut.read(uint(bpU[3])).xy * scU;
            sW[qLoc + 0u][rLoc] = d0.x; sW[qLoc + 1u][rLoc] = d0.y;
            sW[qLoc + 2u][rLoc] = d1.x; sW[qLoc + 3u][rLoc] = d1.y;
            sW[qLoc + 4u][rLoc] = d2.x; sW[qLoc + 5u][rLoc] = d2.y;
            sW[qLoc + 6u][rLoc] = d3.x; sW[qLoc + 7u][rLoc] = d3.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bw0, bw1;
            simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
            simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
            simdgroup_load(bw0, &sW[kk][sgM * 16u + 0u], 36);
            simdgroup_load(bw1, &sW[kk][sgM * 16u + 8u], 36);
            simdgroup_multiply_accumulate(u00, a0, bw0, u00); simdgroup_multiply_accumulate(u01, a0, bw1, u01);
            simdgroup_multiply_accumulate(u10, a1, bw0, u10); simdgroup_multiply_accumulate(u11, a1, bw1, u11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g00, &sOg[sgT * 16u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(g01, &sOg[sgT * 16u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(g10, &sOg[sgT * 16u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(g11, &sOg[sgT * 16u + 8u][sgM * 16u + 8u], 32);
    simdgroup_store(u00, &sOu[sgT * 16u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(u01, &sOu[sgT * 16u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(u10, &sOu[sgT * 16u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(u11, &sOu[sgT * 16u + 8u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tBase + rLoc < T) {
        device half* dst = shMidOut + (ulong)(tBase + rLoc) * 512ul + mBase + qLoc;
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(silu_f32(sOg[rLoc][qLoc + i]) * sOu[rLoc][qLoc + i]);
    }
}

// Step 5a: 4-Warp BT=32 BM=32 Token-Grouped Down-Proj MXFP4 (4.6 KiB SRAM = 6 TGs/core, 118ms champion!)
// Grid: (2048/32 = 64, 256 experts) x 128 threads
kernel void k_moe_down_chunk(device const uchar* shard2      [[buffer(0)]],
                             device const uchar* shard3      [[buffer(1)]],
                             device const ExpertDesc* table  [[buffer(2)]],
                             device const uint* expCounts    [[buffer(3)]],
                             device const uint* expOffs      [[buffer(4)]],
                             device const half* moeMid       [[buffer(5)]], // [T*8, 512]
                             device half* moeOut             [[buffer(6)]], // [T*8, 2048]
                             texture1d<half, access::read> lut [[texture(0)]],
                             uint tid   [[thread_index_in_threadgroup]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]]) {
    uint eid = tgid.y;
    uint cnt = expCounts[eid];
    if (cnt == 0u) return;

    threadgroup union {
        struct { half sX[32][36]; half sW[32][36]; } i;
        float sOut[32][32];
    } sm;
    threadgroup half (&sX)[32][36]   = sm.i.sX;
    threadgroup half (&sW)[32][36]   = sm.i.sW;
    threadgroup float (&sOut)[32][32] = sm.sOut;

    uint start = expOffs[eid];
    uint mBase = tgid.x * 32u;
    ExpertDesc ed = table[eid];
    device const uchar* shD = (ed.shardMask & 4u) ? shard3 : shard2;

    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u, qIdx = tid & 3u, qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;

    for (uint tOff = 0u; tOff < cnt; tOff += 32u) {
        simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
        for (uint b = 0u; b < 16u; ++b) {
            uint kb = b << 5u;
            if (tOff + rLoc < cnt) {
                device const half4* xp = (device const half4*)(moeMid + (ulong)(start + tOff + rLoc) * 512ul + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[rLoc][qLoc + 0u] = v0.x; sX[rLoc][qLoc + 1u] = v0.y; sX[rLoc][qLoc + 2u] = v0.z; sX[rLoc][qLoc + 3u] = v0.w;
                sX[rLoc][qLoc + 4u] = v1.x; sX[rLoc][qLoc + 5u] = v1.y; sX[rLoc][qLoc + 6u] = v1.z; sX[rLoc][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[rLoc][qLoc + i] = 0.0h;
            }
            half sD = half(e8m0_to_f32(shD[ed.downScaleOff + (ulong)mGlob * 16ul + b]));
            uint wd = as_type<uint>(uchar4(*(device const packed_uchar4*)(shD + ed.downPackOff + (ulong)mGlob * 256ul + b * 16u + qIdx * 4u)));
            sW[qLoc + 0u][rLoc] = E2M1_H[ wd        & 15u] * sD; sW[qLoc + 1u][rLoc] = E2M1_H[(wd >>  4) & 15u] * sD;
            sW[qLoc + 2u][rLoc] = E2M1_H[(wd >>  8) & 15u] * sD; sW[qLoc + 3u][rLoc] = E2M1_H[(wd >> 12) & 15u] * sD;
            sW[qLoc + 4u][rLoc] = E2M1_H[(wd >> 16) & 15u] * sD; sW[qLoc + 5u][rLoc] = E2M1_H[(wd >> 20) & 15u] * sD;
            sW[qLoc + 6u][rLoc] = E2M1_H[(wd >> 24) & 15u] * sD; sW[qLoc + 7u][rLoc] = E2M1_H[(wd >> 28) & 15u] * sD;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, bw0, bw1;
                simdgroup_load(a0,  &sX[sgT * 16u + 0u][kk], 36);
                simdgroup_load(a1,  &sX[sgT * 16u + 8u][kk], 36);
                simdgroup_load(bw0, &sW[kk][sgM * 16u + 0u], 36);
                simdgroup_load(bw1, &sW[kk][sgM * 16u + 8u], 36);
                simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c00, &sOut[sgT * 16u + 0u][sgM * 16u + 0u], 32);
        simdgroup_store(c01, &sOut[sgT * 16u + 0u][sgM * 16u + 8u], 32);
        simdgroup_store(c10, &sOut[sgT * 16u + 8u][sgM * 16u + 0u], 32);
        simdgroup_store(c11, &sOut[sgT * 16u + 8u][sgM * 16u + 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tOff + rLoc < cnt) {
            device half* dst = moeOut + (ulong)(start + tOff + rLoc) * 2048ul + mBase + qLoc;
            for (uint i = 0u; i < 8u; ++i) dst[i] = half(sOut[rLoc][qLoc + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Step 5b: Shared Expert Down-Proj MXFP4 simdgroup_matrix (BT=32, BM=32 + TMU!)
// Grid: (2048/32 = 64, ceil(T/32)) x 128 threads
kernel void k_moe_shared_down_chunk(device const uchar* shard2      [[buffer(0)]],
                                    device const uchar* shard3      [[buffer(1)]],
                                    device const ExpertDesc* table  [[buffer(2)]],
                                    device const half* shMid        [[buffer(3)]], // [T, 512]
                                    device float* shOutF32          [[buffer(4)]], // [T, 2048]
                                    constant uint& T                [[buffer(5)]],
                                    texture1d<half, access::read> lut [[texture(0)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint sg    [[simdgroup_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sX[32][36];
    threadgroup half  sW[32][36];
    threadgroup float sOut[32][32];

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 32u;
    ExpertDesc ed = table[256];
    device const uchar* shD = (ed.shardMask & 4u) ? shard3 : shard2;

    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u, qIdx = tid & 3u, qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    for (uint b = 0u; b < 16u; ++b) {
        uint kb = b << 5u;
        if (tBase + rLoc < T) {
            device const half4* xp = (device const half4*)(shMid + (ulong)(tBase + rLoc) * 512ul + kb + qLoc);
            half4 v0 = xp[0], v1 = xp[1];
            sX[rLoc][qLoc + 0u] = v0.x; sX[rLoc][qLoc + 1u] = v0.y; sX[rLoc][qLoc + 2u] = v0.z; sX[rLoc][qLoc + 3u] = v0.w;
            sX[rLoc][qLoc + 4u] = v1.x; sX[rLoc][qLoc + 5u] = v1.y; sX[rLoc][qLoc + 6u] = v1.z; sX[rLoc][qLoc + 7u] = v1.w;
        } else {
            for (uint i = 0u; i < 8u; ++i) sX[rLoc][qLoc + i] = 0.0h;
        }
        half scD = half(e8m0_to_f32(shD[ed.downScaleOff + (ulong)mGlob * 16ul + b]));
        device const uchar* bpD = shD + ed.downPackOff + (ulong)mGlob * 256ul + b * 16u + qIdx * 4u;
        half2 d0 = lut.read(uint(bpD[0])).xy * scD; half2 d1 = lut.read(uint(bpD[1])).xy * scD;
        half2 d2 = lut.read(uint(bpD[2])).xy * scD; half2 d3 = lut.read(uint(bpD[3])).xy * scD;
        sW[qLoc + 0u][rLoc] = d0.x; sW[qLoc + 1u][rLoc] = d0.y;
        sW[qLoc + 2u][rLoc] = d1.x; sW[qLoc + 3u][rLoc] = d1.y;
        sW[qLoc + 4u][rLoc] = d2.x; sW[qLoc + 5u][rLoc] = d2.y;
        sW[qLoc + 6u][rLoc] = d3.x; sW[qLoc + 7u][rLoc] = d3.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bw0, bw1;
            simdgroup_load(a0,  &sX[sgT * 16u + 0u][kk], 36);
            simdgroup_load(a1,  &sX[sgT * 16u + 8u][kk], 36);
            simdgroup_load(bw0, &sW[kk][sgM * 16u + 0u], 36);
            simdgroup_load(bw1, &sW[kk][sgM * 16u + 8u], 36);
            simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
            simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 16u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(c01, &sOut[sgT * 16u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(c10, &sOut[sgT * 16u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(c11, &sOut[sgT * 16u + 8u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tBase + rLoc < T) {
        device float* dst = shOutF32 + (ulong)(tBase + rLoc) * 2048ul + mBase + qLoc;
        for (uint i = 0u; i < 8u; ++i) dst[i] = sOut[rLoc][qLoc + i];
    }
}

// Unpack layer's MXFP4 SharedExpert (table[256]: gate [512,2048], up [512,2048], down [2048,512])
// directly into zero-copy ANE IOSurface buffers in 0.02 ms! Grid: 98,304 threads (1 thread = 1 MXFP4 32-elem block!)
kernel void k_unpack_sh_to_ane(device const uchar* shard2      [[buffer(0)]],
                               device const uchar* shard3      [[buffer(1)]],
                               device const ExpertDesc* table  [[buffer(2)]],
                               device half* dstWg              [[buffer(3)]], // [512, 2048]
                               device half* dstWu              [[buffer(4)]], // [512, 2048]
                               device half* dstWd              [[buffer(5)]], // [2048, 512]
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= 98304u) return;
    ExpertDesc ed = table[256];
    uint which = gid >> 15u; // 0=gate, 1=up, 2=down
    uint blk   = gid & 32767u;
    device const uchar* sh;
    ulong pOff, sOff;
    device half* dst;
    if (which == 0u) {
        sh = (ed.shardMask & 1u) ? shard3 : shard2;
        pOff = ed.gatePackOff; sOff = ed.gateScaleOff; dst = dstWg;
    } else if (which == 1u) {
        sh = (ed.shardMask & 2u) ? shard3 : shard2;
        pOff = ed.upPackOff; sOff = ed.upScaleOff; dst = dstWu;
    } else {
        sh = (ed.shardMask & 4u) ? shard3 : shard2;
        pOff = ed.downPackOff; sOff = ed.downScaleOff; dst = dstWd;
    }
    half sc = half(e8m0_to_f32(sh[sOff + blk]));
    device const packed_uchar4* wp = (device const packed_uchar4*)(sh + pOff + (ulong)blk * 16ul);
    device half4* out4 = (device half4*)(dst + (ulong)blk * 32ul);
    for (uint i = 0u; i < 4u; ++i) {
        uint w = as_type<uint>(uchar4(wp[i]));
        out4[i * 2u + 0u] = half4(E2M1_H[ w        & 15u], E2M1_H[(w >>  4) & 15u],
                                  E2M1_H[(w >>  8) & 15u], E2M1_H[(w >> 12) & 15u]) * sc;
        out4[i * 2u + 1u] = half4(E2M1_H[(w >> 16) & 15u], E2M1_H[(w >> 20) & 15u],
                                  E2M1_H[(w >> 24) & 15u], E2M1_H[(w >> 28) & 15u]) * sc;
    }
}

// Step 6b: Deterministic Combine reading SharedExpert directly from zero-copy ANE row-major FP16 [512, 2048] buffers!
kernel void k_moe_combine_hc_inj_ane_chunk(device const half*  moeOut        [[buffer(0)]], // [T*8, 2048]
                                           device const uint*  tokBucketSlot [[buffer(1)]], // [T, 8]
                                           device const float* topW          [[buffer(2)]], // [T, 8]
                                           device const half*  shAne0        [[buffer(3)]], // [512, 2048]
                                           device const half*  shAne1        [[buffer(4)]], // [512, 2048]
                                           device const float* sharedGate    [[buffer(5)]], // [T]
                                           device const float* injW          [[buffer(6)]], // [T, 4]
                                           device float* hyperState          [[buffer(7)]], // [T, 8192]
                                           device const half*  shAne2        [[buffer(8)]], // [512, 2048]
                                           device const half*  shAne3        [[buffer(9)]], // [512, 2048]
                                           uint tid   [[thread_index_in_threadgroup]],
                                           uint2 tgid [[threadgroup_position_in_grid]]) {
    uint col = tgid.x * 256u + tid;
    uint t   = tgid.y;
    uint hIdx = t >> 9u, tLoc = t & 511u;
    device const half* srcS = (hIdx == 0u) ? shAne0 : ((hIdx == 1u) ? shAne1 : ((hIdx == 2u) ? shAne2 : shAne3));
    float sh = float(srcS[(ulong)tLoc * 2048ul + col]);
    float sum = sharedGate[t] * sh;
    for (uint k = 0u; k < 8u; ++k) {
        uint slot = tokBucketSlot[t * 8u + k];
        sum += topW[t * 8u + k] * float(moeOut[(ulong)slot * 2048ul + col]);
    }
    ulong hBase = (ulong)t * 8192ul;
    hyperState[hBase + 0u * 2048u + col] += injW[t * 4u + 0u] * sum;
    hyperState[hBase + 1u * 2048u + col] += injW[t * 4u + 1u] * sum;
    hyperState[hBase + 2u * 2048u + col] += injW[t * 4u + 2u] * sum;
    hyperState[hBase + 3u * 2048u + col] += injW[t * 4u + 3u] * sum;
}

// Pack row-major FP16 [B, 2048] (or FP32 [1, 2048] when isF32!=0) -> channel-first zero-copy ANE IOSurface [2048, rowStrideHalf]!
struct PackAneChanParams {
    uint B;
    uint rowStrideHalf;
    uint isF32;
    uint pad;
};
kernel void k_pack_to_ane_chan(device const half*  srcF16 [[buffer(0)]],
                               device const float* srcF32 [[buffer(1)]],
                               device half* dstAne        [[buffer(2)]],
                               constant PackAneChanParams& p [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= 2048u) return;
    device half* row = dstAne + (ulong)gid * p.rowStrideHalf;
    if (p.isF32 != 0u) {
        for (uint t = 0u; t < p.B; ++t) row[t] = half(srcF32[(ulong)t * 2048ul + gid]);
    } else {
        for (uint t = 0u; t < p.B; ++t) row[t] = srcF16[(ulong)t * 2048ul + gid];
    }
}

// Merge ANE LM_HEAD slice [sliceRows, rowStrideHalf] FP16 -> bLogits[t * V + rowOff + r] float!
// Grid: (ceil(sliceRows/256), B) x 256 threads
struct MergeLmHeadParams {
    uint vocabSize;
    uint rowOff;
    uint sliceRows;
    uint rowStrideHalf;
};
kernel void k_merge_ane_lmhead(device const half* aneOut      [[buffer(0)]],
                               device float* logits           [[buffer(1)]],
                               constant MergeLmHeadParams& p  [[buffer(2)]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint2 tgid [[threadgroup_position_in_grid]]) {
    uint r = tgid.x * 256u + tid;
    uint t = tgid.y;
    if (r < p.sliceRows) {
        logits[(ulong)t * p.vocabSize + p.rowOff + r] = float(aneOut[(ulong)r * p.rowStrideHalf + t]);
    }
}

// Step 6: Deterministic Zero-Atomic Combine (8 routed + 1 shared) + Fused HC Inject into hyperState[T, 4, 2048]!
// Grid: (2048/256 = 8, T) x 256 threads
kernel void k_moe_combine_hc_inj_chunk(device const half*  moeOut        [[buffer(0)]], // [T*8, 2048]
                                       device const uint*  tokBucketSlot [[buffer(1)]], // [T, 8]
                                       device const float* topW          [[buffer(2)]], // [T, 8]
                                       device const float* shOutF32      [[buffer(3)]], // [T, 2048]
                                       device const float* sharedGate    [[buffer(4)]], // [T]
                                       device const float* injW          [[buffer(5)]], // [T, 4]
                                       device float* hyperState          [[buffer(6)]], // [T, 8192]
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    uint col = tgid.x * 256u + tid;
    uint t   = tgid.y;
    float sum = sharedGate[t] * shOutF32[(ulong)t * 2048ul + col];
    for (uint k = 0u; k < 8u; ++k) {
        uint slot = tokBucketSlot[t * 8u + k];
        sum += topW[t * 8u + k] * float(moeOut[(ulong)slot * 2048ul + col]);
    }
    ulong hBase = (ulong)t * 8192ul;
    hyperState[hBase + 0u * 2048u + col] += injW[t * 4u + 0u] * sum;
    hyperState[hBase + 1u * 2048u + col] += injW[t * 4u + 1u] * sum;
    hyperState[hBase + 2u * 2048u + col] += injW[t * 4u + 2u] * sum;
    hyperState[hBase + 3u * 2048u + col] += injW[t * 4u + 3u] * sum;
}

// Optional: Convert FP32 buffer [T * D] -> FP16 [T * D] (for PLE / ANE interop)
kernel void k_f32_to_f16_chunk(device const float* src [[buffer(0)]],
                               device half* dst        [[buffer(1)]],
                               constant uint& n        [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = half(src[gid]);
}

// Convert ANE [2048, rowStrideHalf] FP16 output (for up to 128 tokens at offset tOff) -> shOutF32[T, 2048]!
struct AneChunkUnpackParams {
    uint tOff;
    uint S;
    uint rowStrideHalf;
    uint pad;
};

kernel void k_ane_unpack_sh_chunk(device const half* aneOut      [[buffer(0)]], // [2048, rowStrideHalf]
                                  device float* shOutF32         [[buffer(1)]], // [T, 2048]
                                  constant AneChunkUnpackParams& p [[buffer(2)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    uint col = tgid.x * 256u + tid;
    uint s   = tgid.y;
    if (col < 2048u && s < p.S) {
        shOutF32[(ulong)(p.tOff + s) * 2048ul + col] = float(aneOut[(ulong)col * p.rowStrideHalf + s]);
    }
}

// Single embedding lookup for T tokens -> embOut[T, 2048] float (for chunked MTP prefill extend!)
kernel void k_embed_single_chunk(device const uchar* shard     [[buffer(0)]],
                                 device const uint* tokIds     [[buffer(1)]],
                                 device float* embOut          [[buffer(2)]], // [T * 2048]
                                 constant EmbedChunkParams& p  [[buffer(3)]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid.y;
    uint d = tgid.x * 256u + tid;
    if (t >= p.T || d >= 2048u) return;
    uint tok = tokIds[t];
    device const ushort* row = (device const ushort*)(shard + p.embedByteOff + (ulong)tok * 4096ul);
    embOut[(ulong)t * 2048ul + d] = bf16_to_f32(row[d]);
}

// Generic chunked HC inject: hyperState[t, s, col] += injW[t, s] * blkOut[t, col]
kernel void k_hc_inject_chunk(device float* hyperState      [[buffer(0)]], // [T * 8192]
                              device const float* blkOut    [[buffer(1)]], // [T * 2048]
                              device const float* injW      [[buffer(2)]], // [T * 4]
                              uint tid   [[thread_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    uint col = tgid.x * 256u + tid;
    uint t   = tgid.y;
    float y = blkOut[(ulong)t * 2048ul + col];
    ulong hBase = (ulong)t * 8192ul;
    hyperState[hBase + 0u * 2048u + col] += injW[t * 4u + 0u] * y;
    hyperState[hBase + 1u * 2048u + col] += injW[t * 4u + 1u] * y;
    hyperState[hBase + 2u * 2048u + col] += injW[t * 4u + 2u] * y;
    hyperState[hBase + 3u * 2048u + col] += injW[t * 4u + 3u] * y;
}

// Elementwise SwiGLU: out[i] = half(silu(g[i]) * u[i])
kernel void k_swiglu_f32_to_f16(device const float* g [[buffer(0)]],
                                device const float* u [[buffer(1)]],
                                device half* dst      [[buffer(2)]],
                                constant uint& n      [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = half(silu_f32(g[gid]) * u[gid]);
}

// ============================================================================
// 19. LIVE 2-LEVEL 4-TREE ORTHOGONAL M3 HARDWARE RT-CORE 1M QSA INDEXER
//     - 4 orthogonal 3D LSH subspaces (2x pure NoPE + 2x low-RoPE/NoPE)
//     - 8 compressed groups (32 tokens) per BVH primitive -> 32,768 tris at 1M!
//     - Norm-ordered radial shells + multi-hit ray peeling (4 hits/ray)
//     - Stage 1: Hardware RT cores gather ~512-1024 candidate blocks (<=8K groups)
//     - Stage 2: Exact Qwen4 relu(Q @ compK^T).sum(4) rerank -> exact Top-512!
// ============================================================================

struct RtBuildParams {
    uint nGroups;
    uint nBlocks;
    uint maxBlocks;
    uint pad;
};

// Build 4 orthogonal BVH triangle vertex buffers directly on GPU from Q8_0 compKQ/S!
// Grid: (ceil(nBlocks / 64), 4 trees) x 64 threads
kernel void k_rt_build_tris_q8(device const char* compKQ      [[buffer(0)]], // [maxGroups * 128]
                               device const half* compKS      [[buffer(1)]], // [maxGroups * 4]
                               device const float* rtProj     [[buffer(2)]], // [4 * 3 * 128]
                               device float* vertsOut         [[buffer(3)]], // [4 * maxBlocks * 9]
                               constant RtBuildParams& p      [[buffer(4)]],
                               uint tid   [[thread_index_in_threadgroup]],
                               uint2 tgid [[threadgroup_position_in_grid]]) {
    uint blk = tgid.x * 64u + tid;
    uint tr  = tgid.y;
    if (blk >= p.nBlocks || tr >= 4u) return;

    uint g0 = blk * 8u;
    uint g1 = min(p.nGroups, g0 + 8u);
    float invCnt = 1.0f / float(max(1u, g1 - g0));

    device const float* p0 = rtProj + (tr * 3u + 0u) * 128u;
    device const float* p1 = rtProj + (tr * 3u + 1u) * 128u;
    device const float* p2 = rtProj + (tr * 3u + 2u) * 128u;

    float3 sumV = float3(0.0f);
    float maxNorm = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        float nSq = 0.0f;
        float3 gv = float3(0.0f);
        device const char* kq = compKQ + (ulong)g * 128ul;
        device const half* ks = compKS + (ulong)g * 4ul;
        for (uint b = 0u; b < 4u; ++b) {
            float sc = float(ks[b]);
            uint dBase = b * 32u;
            for (uint i = 0u; i < 32u; ++i) {
                float kv = float(kq[dBase + i]) * sc;
                nSq += kv * kv;
                gv.x += p0[dBase + i] * kv;
                gv.y += p1[dBase + i] * kv;
                gv.z += p2[dBase + i] * kv;
            }
        }
        sumV += gv;
        maxNorm = max(maxNorm, sqrt(nSq));
    }
    sumV *= invCnt;
    float len = length(sumV);
    float3 dir = (len > 1e-6f) ? (sumV / len) : float3(0.0f, 0.0f, 1.0f);

    // Norm-ordered radial shell in [1.0, 1.5] with deterministic per-block jitter -> zero exact-radius ties!
    float h = fract(sin(float(blk) * 12.9898f + float(tr) * 78.233f) * 43758.5453f);
    float r = 1.0f + 0.35f / (1.0f + 0.15f * maxNorm) + 0.15f * h;
    float triR = sqrt((4.0f * 3.14159265f / float(max(p.nBlocks, 1024u))) / 1.299038f) * 1.65f * r;

    float3 up = (fabs(dir.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t1 = normalize(cross(up, dir));
    float3 t2 = cross(dir, t1);
    float3 ctr = dir * r;

    ulong vBase = ((ulong)tr * (ulong)p.maxBlocks + (ulong)blk) * 9ul;
    // Equilateral triangle vertices at angles 0, 2pi/3, 4pi/3
    float3 v0 = ctr + t1 * triR;
    float3 v1 = ctr + (t1 * -0.5f + t2 * 0.8660254f) * triR;
    float3 v2 = ctr + (t1 * -0.5f - t2 * 0.8660254f) * triR;
    vertsOut[vBase + 0ul] = v0.x; vertsOut[vBase + 1ul] = v0.y; vertsOut[vBase + 2ul] = v0.z;
    vertsOut[vBase + 3ul] = v1.x; vertsOut[vBase + 4ul] = v1.y; vertsOut[vBase + 5ul] = v1.z;
    vertsOut[vBase + 6ul] = v2.x; vertsOut[vBase + 7ul] = v2.y; vertsOut[vBase + 8ul] = v2.z;
}

struct RtTraceParams {
    uint  baseSeqLen;  // basePos + 1
    uint  builtBlocks; // number of blocks currently in the 4 BVHs
    uint  bitWords;    // ceil(maxBlocks / 32)
    uint  maxCands;    // e.g. 1024 blocks (= 8,192 groups!)
    uint  nRays;       // e.g. 64 rays per (head, tree) = 1,024 parallel rays/token!
    float capSinMax;   // e.g. 0.58f
    uint  peelSteps;   // e.g. 4 radial hits per ray!
    uint  pad;
};

inline void rt_try_add_cand(uint blk, uint bi, uint bitWords, uint maxCands,
                            device atomic_uint* candBits,
                            device uint* candList,
                            device atomic_uint* candCount) {
    uint w = blk >> 5u;
    uint mask = 1u << (blk & 31u);
    uint old = atomic_fetch_or_explicit(&candBits[bi * bitWords + w], mask, memory_order_relaxed);
    if ((old & mask) == 0u) {
        uint slot = atomic_fetch_add_explicit(&candCount[bi], 1u, memory_order_relaxed);
        if (slot < maxCands) candList[bi * maxCands + slot] = blk;
    }
}

// Stage 1: Fire 16 TGs (4 heads x 4 orthogonal BVH trees) x nRays threads on M3 Hardware RT Cores!
// Grid: (16, B) x nRays threads (nRays = 64 or 128)
kernel void k_qsa_rt_trace_cands(primitive_acceleration_structure bvh0 [[buffer(0)]],
                                 primitive_acceleration_structure bvh1 [[buffer(1)]],
                                 primitive_acceleration_structure bvh2 [[buffer(2)]],
                                 primitive_acceleration_structure bvh3 [[buffer(3)]],
                                 device const float* idxQ              [[buffer(4)]], // [B * 512]
                                 device const float* rtProj            [[buffer(5)]], // [4 * 3 * 128]
                                 device atomic_uint* candBits          [[buffer(6)]], // [B * bitWords]
                                 device uint* candList                 [[buffer(7)]], // [B * maxCands]
                                 device atomic_uint* candCount         [[buffer(8)]], // [B]
                                 constant RtTraceParams& p             [[buffer(9)]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float3 dirSh;

    uint tr = tgid.x >> 2u; // 0..3
    uint h  = tgid.x & 3u;  // 0..3
    uint bi = tgid.y;

    uint nGroups = (p.baseSeqLen + bi) >> 2u;
    uint curBlocks = (nGroups + 7u) >> 3u;

    // TG (tr=0, h=0): pin first 4 sink blocks + last 60 recent blocks + any newly decoded post-BVH blocks!
    if (tgid.x == 0u) {
        if (tid < 4u && tid < curBlocks) {
            rt_try_add_cand(tid, bi, p.bitWords, p.maxCands, candBits, candList, candCount);
        }
        uint recStart = (curBlocks > 60u) ? (curBlocks - 60u) : 0u;
        uint recBlk = recStart + tid;
        if (tid < 60u && recBlk < curBlocks) {
            rt_try_add_cand(recBlk, bi, p.bitWords, p.maxCands, candBits, candList, candCount);
        }
        // Any blocks decoded since last BVH build
        for (uint b = p.builtBlocks + tid; b < curBlocks; b += p.nRays) {
            rt_try_add_cand(b, bi, p.bitWords, p.maxCands, candBits, candList, candCount);
        }
    }

    // Project 128-D query head h into 3D subspace tr (done by first 32 threads via simd_sum!)
    if (tid < 32u) {
        device const float* qh = idxQ + bi * 512u + h * 128u;
        device const float* p0 = rtProj + (tr * 3u + 0u) * 128u;
        device const float* p1 = rtProj + (tr * 3u + 1u) * 128u;
        device const float* p2 = rtProj + (tr * 3u + 2u) * 128u;
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        for (uint d = tid; d < 128u; d += 32u) {
            float qv = qh[d];
            vx += p0[d] * qv; vy += p1[d] * qv; vz += p2[d] * qv;
        }
        vx = simd_sum(vx); vy = simd_sum(vy); vz = simd_sum(vz);
        if (tid == 0u) {
            float3 v = float3(vx, vy, vz);
            float l = length(v);
            dirSh = (l > 1e-6f) ? (v / l) : float3(0.0f, 0.0f, 1.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.builtBlocks == 0u || tid >= p.nRays) return;

    float3 dir0 = dirSh;
    float3 up = (fabs(dir0.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t1 = normalize(cross(up, dir0));
    float3 t2 = cross(dir0, t1);

    float u = (float(tid) + 0.5f) / float(p.nRays);
    float rad = sqrt(u) * p.capSinMax;
    float phi = float(tid) * 2.39996323f;
    float3 d = normalize(dir0 * sqrt(max(0.0f, 1.0f - rad * rad)) + (t1 * cos(phi) + t2 * sin(phi)) * rad);

    intersector<triangle_data> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);

    ray r;
    r.origin = float3(0.0f);
    r.direction = d;
    r.min_distance = 0.85f;
    r.max_distance = 1.65f;

    for (uint step = 0u; step < p.peelSteps; ++step) {
        auto res = (tr == 0u) ? inter.intersect(r, bvh0)
                 : ((tr == 1u) ? inter.intersect(r, bvh1)
                 : ((tr == 2u) ? inter.intersect(r, bvh2) : inter.intersect(r, bvh3)));
        if (res.type == intersection_type::none) break;
        uint pid = res.primitive_id;
        if (pid < curBlocks) {
            rt_try_add_cand(pid, bi, p.bitWords, p.maxCands, candBits, candList, candCount);
        }
        r.min_distance = res.distance + 1e-4f;
        if (r.min_distance >= r.max_distance) break;
    }
}

struct RtRerankParams {
    uint baseSeqLen;
    uint maxCands; // e.g. 1024 -> maxCandGroups = 8192
};

// Stage 2a: Exact Qwen4 relu(Q @ compK^T).sum(4) rerank ONLY over RT candidate blocks + 2048-bin histogram!
// Grid: (ceil(maxCands * 8 / 64), B) x 256 threads
kernel void k_qsa_rt_rerank_hist_q8(device const float* idxQ         [[buffer(0)]], // [B * 512]
                                    device const uint4* compKQ       [[buffer(1)]],
                                    device const half*  compKS       [[buffer(2)]],
                                    device const uint*  candList     [[buffer(3)]], // [B * maxCands]
                                    device const uint*  candCount    [[buffer(4)]], // [B]
                                    device float* candScoresOut      [[buffer(5)]], // [B * maxCands * 8]
                                    device uint*  candGroupsOut      [[buffer(6)]], // [B * maxCands * 8]
                                    device atomic_uint* histBuf      [[buffer(7)]], // [B * 2048]
                                    constant RtRerankParams& p       [[buffer(8)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 qSh[4][32];
    uint bi = tgid.y;
    uint nCands = min(candCount[bi], p.maxCands);
    uint nCandG = nCands * 8u;
    uint ci = tgid.x * 64u + (tid >> 2u);
    if (tid < 128u) {
        uint h = tid >> 5u, j = tid & 31u;
        qSh[h][j] = ((device const float4*)(idxQ + bi * 512u + h * 128u))[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ci >= nCandG) return;
    uint qLane = tid & 3u;
    uint blk = candList[bi * p.maxCands + (ci >> 3u)];
    uint g   = (blk << 3u) | (ci & 7u);
    uint nGroups = (p.baseSeqLen + bi) >> 2u;
    uint strideG = p.maxCands * 8u;
    if (g >= nGroups) {
        if (qLane == 0u) {
            candScoresOut[bi * strideG + ci] = -1.0f;
            candGroupsOut[bi * strideG + ci] = 0xFFFFFFFFu;
        }
        return;
    }

    float sc = float(compKS[(ulong)g * 4ul + qLane]);
    uint4 p0 = compKQ[(ulong)g * 8ul + qLane * 2u + 0u];
    uint4 p1 = compKQ[(ulong)g * 8ul + qLane * 2u + 1u];
    float4 k0 = float4(as_type<char4>(p0.x)), k1 = float4(as_type<char4>(p0.y));
    float4 k2 = float4(as_type<char4>(p0.z)), k3 = float4(as_type<char4>(p0.w));
    float4 k4 = float4(as_type<char4>(p1.x)), k5 = float4(as_type<char4>(p1.y));
    float4 k6 = float4(as_type<char4>(p1.z)), k7 = float4(as_type<char4>(p1.w));

    uint o = qLane * 8u;
    float d0 = (dot(k0, qSh[0][o+0]) + dot(k1, qSh[0][o+1]) + dot(k2, qSh[0][o+2]) + dot(k3, qSh[0][o+3])
              + dot(k4, qSh[0][o+4]) + dot(k5, qSh[0][o+5]) + dot(k6, qSh[0][o+6]) + dot(k7, qSh[0][o+7])) * sc;
    float d1 = (dot(k0, qSh[1][o+0]) + dot(k1, qSh[1][o+1]) + dot(k2, qSh[1][o+2]) + dot(k3, qSh[1][o+3])
              + dot(k4, qSh[1][o+4]) + dot(k5, qSh[1][o+5]) + dot(k6, qSh[1][o+6]) + dot(k7, qSh[1][o+7])) * sc;
    float d2 = (dot(k0, qSh[2][o+0]) + dot(k1, qSh[2][o+1]) + dot(k2, qSh[2][o+2]) + dot(k3, qSh[2][o+3])
              + dot(k4, qSh[2][o+4]) + dot(k5, qSh[2][o+5]) + dot(k6, qSh[2][o+6]) + dot(k7, qSh[2][o+7])) * sc;
    float d3 = (dot(k0, qSh[3][o+0]) + dot(k1, qSh[3][o+1]) + dot(k2, qSh[3][o+2]) + dot(k3, qSh[3][o+3])
              + dot(k4, qSh[3][o+4]) + dot(k5, qSh[3][o+5]) + dot(k6, qSh[3][o+6]) + dot(k7, qSh[3][o+7])) * sc;

    d0 += simd_shuffle_xor(d0, 2u); d0 += simd_shuffle_xor(d0, 1u);
    d1 += simd_shuffle_xor(d1, 2u); d1 += simd_shuffle_xor(d1, 1u);
    d2 += simd_shuffle_xor(d2, 2u); d2 += simd_shuffle_xor(d2, 1u);
    d3 += simd_shuffle_xor(d3, 2u); d3 += simd_shuffle_xor(d3, 1u);

    if (qLane == 0u) {
        float s = (g < 4u)
            ? as_type<float>(2046u << 20u)
            : (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * 0.0883883476f;
        candScoresOut[bi * strideG + ci] = s;
        candGroupsOut[bi * strideG + ci] = g;
        uint bin = min(2047u, as_type<uint>(s) >> 20u);
        atomic_fetch_add_explicit(&histBuf[bi * 2048u + bin], 1u, memory_order_relaxed);
    }
}

// Stage 2b: Collect Top-512 exact group IDs from RT reranked candidates!
// Grid: (ceil(maxCands * 8 / 256), B) x 256 threads
kernel void k_qsa_rt_top512_collect(device const float* candScores  [[buffer(0)]],
                                    device const uint*  candGroups  [[buffer(1)]],
                                    device const uint*  candCount   [[buffer(2)]],
                                    device atomic_uint* metaBuf     [[buffer(3)]], // [B * 4]
                                    device uint* selGroupsOut       [[buffer(4)]], // [B * 512]
                                    constant RtRerankParams& p      [[buffer(5)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    uint bi = tgid.y;
    uint nCands = min(candCount[bi], p.maxCands);
    uint ci = tgid.x * 256u + tid;
    if (ci >= nCands * 8u) return;
    uint strideG = p.maxCands * 8u;
    uint g = candGroups[bi * strideG + ci];
    if (g == 0xFFFFFFFFu) return;
    float s = candScores[bi * strideG + ci];
    uint th        = atomic_load_explicit(&metaBuf[bi * 4u + 0u], memory_order_relaxed);
    uint strictCnt = atomic_load_explicit(&metaBuf[bi * 4u + 1u], memory_order_relaxed);
    uint bin = min(2047u, as_type<uint>(s) >> 20u);
    if (bin > th) {
        uint slot = atomic_fetch_add_explicit(&metaBuf[bi * 4u + 2u], 1u, memory_order_relaxed);
        if (slot < 512u) selGroupsOut[bi * 512u + slot] = g;
    } else if (bin == th) {
        uint eq = atomic_fetch_add_explicit(&metaBuf[bi * 4u + 3u], 1u, memory_order_relaxed);
        uint slot = strictCnt + eq;
        if (slot < 512u) selGroupsOut[bi * 512u + slot] = g;
    }
}


// ============================================================================
// 20. PREFILL TURBO (ANE DynRouted E=16xS=128 + Flat-Tile BT=64 GPU MoE)
//     & TRUE FUSED B=1..16 MULTI-SESSION DECODE + BATCHED (32, S) DELTANET
// ============================================================================

// Step 20A-1: Pick Top-16 heaviest experts for 16-core ANE DynRouted (E=16, S=128)
// and emit flat load-balanced BT=64 GPU tile list (ZERO tail stragglers across all 40 cores!)
// Grid: 1 TG x 256 threads (< 3 us!)
kernel void k_moe_plan_tiles_chunk(device const uint* expCounts  [[buffer(0)]], // [256]
                                   device uint* aneExpIds        [[buffer(1)]], // [16]
                                   device uint* aneExpCnt        [[buffer(2)]], // [16]
                                   device uint* gpuTiles         [[buffer(3)]], // [1024] packed (eid<<16)|tOff
                                   device uint* tileCount        [[buffer(4)]], // [1]
                                   constant uint& aneSlots       [[buffer(5)]], // 0 or 16
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tgCnt[256];
    threadgroup uint tgTaken[256];
    threadgroup uint tgMaxV[8];
    threadgroup uint tgMaxI[8];
    threadgroup uint tgWarpSum[8];
    threadgroup uint tgWarpOff[8];

    uint myCnt = expCounts[tid];
    tgCnt[tid] = myCnt;
    tgTaken[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < aneSlots; ++s) {
        uint v = (tgTaken[tid] == 0u) ? tgCnt[tid] : 0u;
        uint id = tid;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            uint ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) { tgMaxV[sg] = v; tgMaxI[sg] = id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bv = tgMaxV[0], bi = tgMaxI[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (tgMaxV[w] > bv || (tgMaxV[w] == bv && tgMaxI[w] < bi)) { bv = tgMaxV[w]; bi = tgMaxI[w]; }
            }
            aneExpIds[s] = bi;
            uint tk = min(bv, 128u);
            aneExpCnt[s] = tk;
            if (tk > 0u) tgTaken[bi] = tk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint taken = tgTaken[tid];
    uint rem = (myCnt > taken) ? (myCnt - taken) : 0u;
    uint nT = (rem + 63u) >> 6u;
    uint lOff = simd_prefix_exclusive_sum(nT);
    uint wSum = simd_sum(nT);
    if (lane == 0u) tgWarpSum[sg] = wSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        for (uint w = 0u; w < 8u; ++w) { tgWarpOff[w] = run; run += tgWarpSum[w]; }
        tileCount[0] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = tgWarpOff[sg] + lOff;
    for (uint k = 0u; k < nT; ++k) {
        gpuTiles[base + k] = (tid << 16u) | (taken + k * 64u);
    }
}

// Step 20A-2: Unpack Top-16 routed experts' MXFP4 weights directly into zero-copy ANE IOSurfaces!
// Dispatch: threads = (98304, 16, 1), threadsPerTG = (256, 1, 1)
kernel void k_pack_routed_w_to_ane(device const uchar* shard2      [[buffer(0)]],
                                   device const uchar* shard3      [[buffer(1)]],
                                   device const ExpertDesc* table  [[buffer(2)]],
                                   device const uint* aneExpIds    [[buffer(3)]],
                                   device half* dstWg              [[buffer(4)]], // [16, 512, 2048]
                                   device half* dstWu              [[buffer(5)]], // [16, 512, 2048]
                                   device half* dstWd              [[buffer(6)]], // [16, 2048, 512]
                                   uint2 gid [[thread_position_in_grid]]) {
    uint blkAll = gid.x;
    uint slot   = gid.y;
    if (blkAll >= 98304u || slot >= 16u) return;
    uint eid = aneExpIds[slot];
    ExpertDesc ed = table[eid];
    uint which = blkAll >> 15u; // 0=gate, 1=up, 2=down
    uint blk   = blkAll & 32767u;
    device const uchar* sh;
    ulong pOff, sOff;
    device half* dst;
    ulong slotOff = (ulong)slot * 1048576ul; // 512 * 2048 = 1,048,576 halves
    if (which == 0u) {
        sh = (ed.shardMask & 1u) ? shard3 : shard2;
        pOff = ed.gatePackOff; sOff = ed.gateScaleOff; dst = dstWg + slotOff;
    } else if (which == 1u) {
        sh = (ed.shardMask & 2u) ? shard3 : shard2;
        pOff = ed.upPackOff; sOff = ed.upScaleOff; dst = dstWu + slotOff;
    } else {
        sh = (ed.shardMask & 4u) ? shard3 : shard2;
        pOff = ed.downPackOff; sOff = ed.downScaleOff; dst = dstWd + slotOff;
    }
    half sc = half(e8m0_to_f32(sh[sOff + blk]));
    device const packed_uchar4* wp = (device const packed_uchar4*)(sh + pOff + (ulong)blk * 16ul);
    device half4* out4 = (device half4*)(dst + (ulong)blk * 32ul);
    for (uint i = 0u; i < 4u; ++i) {
        uint w = as_type<uint>(uchar4(wp[i]));
        out4[i * 2u + 0u] = half4(E2M1_H[ w        & 15u], E2M1_H[(w >>  4) & 15u],
                                  E2M1_H[(w >>  8) & 15u], E2M1_H[(w >> 12) & 15u]) * sc;
        out4[i * 2u + 1u] = half4(E2M1_H[(w >> 16) & 15u], E2M1_H[(w >> 20) & 15u],
                                  E2M1_H[(w >> 24) & 15u], E2M1_H[(w >> 28) & 15u]) * sc;
    }
}

// Step 20A-3: Pack Top-16 routed experts' token activations into zero-copy ANE bRtX [16, 128, 2048]!
// Grid: (128, 16, 1) x 256 threads
kernel void k_pack_routed_x_to_ane(device const half4* moeIn     [[buffer(0)]], // [T*8, 512] half4
                                   device const uint*  expOffs   [[buffer(1)]],
                                   device const uint*  aneExpIds [[buffer(2)]],
                                   device const uint*  aneExpCnt [[buffer(3)]],
                                   device half4* dstRtX          [[buffer(4)]], // [16 * 128, 512] half4
                                   uint tid   [[thread_index_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid.x, slot = tgid.y;
    uint cnt = aneExpCnt[slot];
    ulong dstBase = ((ulong)slot * 128ul + t) * 512ul;
    if (t < cnt) {
        uint eid = aneExpIds[slot];
        ulong srcBase = (ulong)(expOffs[eid] + t) * 512ul;
        dstRtX[dstBase + tid]        = moeIn[srcBase + tid];
        dstRtX[dstBase + tid + 256u] = moeIn[srcBase + tid + 256u];
    } else {
        dstRtX[dstBase + tid]        = half4(0.0h);
        dstRtX[dstBase + tid + 256u] = half4(0.0h);
    }
}

// Step 20A-4: Scatter ANE DynRouted outputs bRtY [16, 128, 2048] -> moeOut [expOffs[eid] + t, 2048]!
// Grid: (128, 16, 1) x 256 threads
kernel void k_scatter_ane_routed(device const half4* srcRtY    [[buffer(0)]],
                                 device const uint*  expOffs   [[buffer(1)]],
                                 device const uint*  aneExpIds [[buffer(2)]],
                                 device const uint*  aneExpCnt [[buffer(3)]],
                                 device half4* moeOut          [[buffer(4)]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid.x, slot = tgid.y;
    uint cnt = aneExpCnt[slot];
    if (t >= cnt) return;
    uint eid = aneExpIds[slot];
    ulong srcBase = ((ulong)slot * 128ul + t) * 512ul;
    ulong dstBase = (ulong)(expOffs[eid] + t) * 512ul;
    moeOut[dstBase + tid]        = srcRtY[srcBase + tid];
    moeOut[dstBase + tid + 256u] = srcRtY[srcBase + tid + 256u];
}

// Step 20A-5: Flat-Tile BT=64 BM=16 8-Accum-Per-Warp MoE Gate+Up+SwiGLU (ZERO tail stragglers!)
// Grid: (32, maxTiles, 1) x 128 threads (8 KiB union SRAM = high occupancy, 1.33x higher FMA/LDS!)
kernel void k_moe_gate_up_flat_chunk(device const uchar* shard2      [[buffer(0)]],
                                     device const uchar* shard3      [[buffer(1)]],
                                     device const ExpertDesc* table  [[buffer(2)]],
                                     device const uint* expCounts    [[buffer(3)]],
                                     device const uint* expOffs      [[buffer(4)]],
                                     device const uint* gpuTiles     [[buffer(5)]],
                                     device const uint* tileCount    [[buffer(6)]],
                                     device const half* moeIn        [[buffer(7)]],
                                     device half* moeMid             [[buffer(8)]],
                                     uint tid   [[thread_index_in_threadgroup]],
                                     uint sg    [[simdgroup_index_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tileCount[0]) return;
    uint packed = gpuTiles[tgid.y];
    uint eid  = packed >> 16u;
    uint tOff = packed & 0xFFFFu;
    uint cnt  = expCounts[eid];
    if (tOff >= cnt) return;

    threadgroup union {
        struct { half sX[64][36]; half sWg[32][20]; half sWu[32][20]; } i;
        struct { float sOg[64][16]; float sOu[64][16]; } o;
    } sm;
    threadgroup half (&sX)[64][36]   = sm.i.sX;
    threadgroup half (&sWg)[32][20]  = sm.i.sWg;
    threadgroup half (&sWu)[32][20]  = sm.i.sWu;
    threadgroup float (&sOg)[64][16] = sm.o.sOg;
    threadgroup float (&sOu)[64][16] = sm.o.sOu;

    uint start = expOffs[eid];
    uint mBase = tgid.x * 16u;
    ExpertDesc ed = table[eid];
    device const uchar* shG = (ed.shardMask & 1u) ? shard3 : shard2;
    device const uchar* shU = (ed.shardMask & 2u) ? shard3 : shard2;

    uint sgT  = sg >> 1u;  // 0..1 -> token rows 0..31 or 32..63
    uint sgGU = sg & 1u;   // 0 = Gate, 1 = Up
    uint rLoc = tid >> 2u; // 0..31
    uint qIdx = tid & 3u;
    uint qLoc = qIdx * 8u;
    uint wRow  = rLoc & 15u;
    uint mGlob = mBase + wRow;
    bool isUpLoad = (tid >= 64u);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);
    bool hasHi = (tOff + 32u < cnt);

    for (uint b = 0u; b < 64u; ++b) {
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            if (tOff + tr < cnt) {
                device const half4* xp = (device const half4*)(moeIn + (ulong)(start + tOff + tr) * 2048ul + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        if (!isUpLoad) {
            half sG = half(e8m0_to_f32(shG[ed.gateScaleOff + (ulong)mGlob * 64ul + b]));
            uint wg = as_type<uint>(uchar4(*(device const packed_uchar4*)(shG + ed.gatePackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u)));
            sWg[qLoc + 0u][wRow] = E2M1_H[ wg        & 15u] * sG; sWg[qLoc + 1u][wRow] = E2M1_H[(wg >>  4) & 15u] * sG;
            sWg[qLoc + 2u][wRow] = E2M1_H[(wg >>  8) & 15u] * sG; sWg[qLoc + 3u][wRow] = E2M1_H[(wg >> 12) & 15u] * sG;
            sWg[qLoc + 4u][wRow] = E2M1_H[(wg >> 16) & 15u] * sG; sWg[qLoc + 5u][wRow] = E2M1_H[(wg >> 20) & 15u] * sG;
            sWg[qLoc + 6u][wRow] = E2M1_H[(wg >> 24) & 15u] * sG; sWg[qLoc + 7u][wRow] = E2M1_H[(wg >> 28) & 15u] * sG;
        } else {
            half sU = half(e8m0_to_f32(shU[ed.upScaleOff + (ulong)mGlob * 64ul + b]));
            uint wu = as_type<uint>(uchar4(*(device const packed_uchar4*)(shU + ed.upPackOff + (ulong)mGlob * 1024ul + b * 16u + qIdx * 4u)));
            sWu[qLoc + 0u][wRow] = E2M1_H[ wu        & 15u] * sU; sWu[qLoc + 1u][wRow] = E2M1_H[(wu >>  4) & 15u] * sU;
            sWu[qLoc + 2u][wRow] = E2M1_H[(wu >>  8) & 15u] * sU; sWu[qLoc + 3u][wRow] = E2M1_H[(wu >> 12) & 15u] * sU;
            sWu[qLoc + 4u][wRow] = E2M1_H[(wu >> 16) & 15u] * sU; sWu[qLoc + 5u][wRow] = E2M1_H[(wu >> 20) & 15u] * sU;
            sWu[qLoc + 6u][wRow] = E2M1_H[(wu >> 24) & 15u] * sU; sWu[qLoc + 7u][wRow] = E2M1_H[(wu >> 28) & 15u] * sU;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            if (sgGU == 0u) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, a2, a3, bw0, bw1;
                    simdgroup_load(a0, &sX[sgT * 32u +  0u][kk], 36);
                    simdgroup_load(a1, &sX[sgT * 32u +  8u][kk], 36);
                    simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                    simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                    simdgroup_load(bw0, &sWg[kk][0u], 20);
                    simdgroup_load(bw1, &sWg[kk][8u], 20);
                    simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                    simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
                    simdgroup_multiply_accumulate(c20, a2, bw0, c20); simdgroup_multiply_accumulate(c21, a2, bw1, c21);
                    simdgroup_multiply_accumulate(c30, a3, bw0, c30); simdgroup_multiply_accumulate(c31, a3, bw1, c31);
                }
            } else {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, a2, a3, bw0, bw1;
                    simdgroup_load(a0, &sX[sgT * 32u +  0u][kk], 36);
                    simdgroup_load(a1, &sX[sgT * 32u +  8u][kk], 36);
                    simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                    simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                    simdgroup_load(bw0, &sWu[kk][0u], 20);
                    simdgroup_load(bw1, &sWu[kk][8u], 20);
                    simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                    simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
                    simdgroup_multiply_accumulate(c20, a2, bw0, c20); simdgroup_multiply_accumulate(c21, a2, bw1, c21);
                    simdgroup_multiply_accumulate(c30, a3, bw0, c30); simdgroup_multiply_accumulate(c31, a3, bw1, c31);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgGU == 0u) {
        simdgroup_store(c00, &sOg[sgT * 32u +  0u][0u], 16); simdgroup_store(c01, &sOg[sgT * 32u +  0u][8u], 16);
        simdgroup_store(c10, &sOg[sgT * 32u +  8u][0u], 16); simdgroup_store(c11, &sOg[sgT * 32u +  8u][8u], 16);
        simdgroup_store(c20, &sOg[sgT * 32u + 16u][0u], 16); simdgroup_store(c21, &sOg[sgT * 32u + 16u][8u], 16);
        simdgroup_store(c30, &sOg[sgT * 32u + 24u][0u], 16); simdgroup_store(c31, &sOg[sgT * 32u + 24u][8u], 16);
    } else {
        simdgroup_store(c00, &sOu[sgT * 32u +  0u][0u], 16); simdgroup_store(c01, &sOu[sgT * 32u +  0u][8u], 16);
        simdgroup_store(c10, &sOu[sgT * 32u +  8u][0u], 16); simdgroup_store(c11, &sOu[sgT * 32u +  8u][8u], 16);
        simdgroup_store(c20, &sOu[sgT * 32u + 16u][0u], 16); simdgroup_store(c21, &sOu[sgT * 32u + 16u][8u], 16);
        simdgroup_store(c30, &sOu[sgT * 32u + 24u][0u], 16); simdgroup_store(c31, &sOu[sgT * 32u + 24u][8u], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col4 = qIdx * 4u;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        if (tOff + tr < cnt) {
            device half* dst = moeMid + (ulong)(start + tOff + tr) * 512ul + mBase + col4;
            for (uint i = 0u; i < 4u; ++i) dst[i] = half(silu_f32(sOg[tr][col4 + i]) * sOu[tr][col4 + i]);
        }
    }
}

// Step 20A-6: Flat-Tile BT=64 BM=32 8-Accum-Per-Warp MoE Down-Proj (matches 8.1 TFLOPS k_gemm_mxfp4_chunk!)
// Grid: (64, maxTiles, 1) x 128 threads
kernel void k_moe_down_flat_chunk(device const uchar* shard2      [[buffer(0)]],
                                  device const uchar* shard3      [[buffer(1)]],
                                  device const ExpertDesc* table  [[buffer(2)]],
                                  device const uint* expCounts    [[buffer(3)]],
                                  device const uint* expOffs      [[buffer(4)]],
                                  device const uint* gpuTiles     [[buffer(5)]],
                                  device const uint* tileCount    [[buffer(6)]],
                                  device const half* moeMid       [[buffer(7)]],
                                  device half* moeOut             [[buffer(8)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint sg    [[simdgroup_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.y >= tileCount[0]) return;
    uint packed = gpuTiles[tgid.y];
    uint eid  = packed >> 16u;
    uint tOff = packed & 0xFFFFu;
    uint cnt  = expCounts[eid];
    if (tOff >= cnt) return;

    threadgroup union {
        struct { half sX[64][36]; half sW[32][36]; } i;
        float sOut[64][32];
    } sm;
    threadgroup half (&sX)[64][36]   = sm.i.sX;
    threadgroup half (&sW)[32][36]   = sm.i.sW;
    threadgroup float (&sOut)[64][32] = sm.sOut;

    uint start = expOffs[eid];
    uint mBase = tgid.x * 32u;
    ExpertDesc ed = table[eid];
    device const uchar* shD = (ed.shardMask & 4u) ? shard3 : shard2;

    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u, qIdx = tid & 3u, qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);
    bool hasHi = (tOff + 32u < cnt);

    for (uint b = 0u; b < 16u; ++b) { // K = 512 = 16 blocks of 32
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            if (tOff + tr < cnt) {
                device const half4* xp = (device const half4*)(moeMid + (ulong)(start + tOff + tr) * 512ul + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        half sc = half(e8m0_to_f32(shD[ed.downScaleOff + (ulong)mGlob * 16ul + b]));
        uint w = as_type<uint>(uchar4(*(device const packed_uchar4*)(shD + ed.downPackOff + (ulong)mGlob * 256ul + b * 16u + qIdx * 4u)));
        sW[qLoc + 0u][rLoc] = E2M1_H[ w        & 15u] * sc; sW[qLoc + 1u][rLoc] = E2M1_H[(w >>  4) & 15u] * sc;
        sW[qLoc + 2u][rLoc] = E2M1_H[(w >>  8) & 15u] * sc; sW[qLoc + 3u][rLoc] = E2M1_H[(w >> 12) & 15u] * sc;
        sW[qLoc + 4u][rLoc] = E2M1_H[(w >> 16) & 15u] * sc; sW[qLoc + 5u][rLoc] = E2M1_H[(w >> 20) & 15u] * sc;
        sW[qLoc + 6u][rLoc] = E2M1_H[(w >> 24) & 15u] * sc; sW[qLoc + 7u][rLoc] = E2M1_H[(w >> 28) & 15u] * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, bw0, bw1;
                simdgroup_load(a0, &sX[sgT * 32u +  0u][kk], 36);
                simdgroup_load(a1, &sX[sgT * 32u +  8u][kk], 36);
                simdgroup_load(a2, &sX[sgT * 32u + 16u][kk], 36);
                simdgroup_load(a3, &sX[sgT * 32u + 24u][kk], 36);
                simdgroup_load(bw0, &sW[kk][sgM * 16u + 0u], 36);
                simdgroup_load(bw1, &sW[kk][sgM * 16u + 8u], 36);
                simdgroup_multiply_accumulate(c00, a0, bw0, c00); simdgroup_multiply_accumulate(c01, a0, bw1, c01);
                simdgroup_multiply_accumulate(c10, a1, bw0, c10); simdgroup_multiply_accumulate(c11, a1, bw1, c11);
                simdgroup_multiply_accumulate(c20, a2, bw0, c20); simdgroup_multiply_accumulate(c21, a2, bw1, c21);
                simdgroup_multiply_accumulate(c30, a3, bw0, c30); simdgroup_multiply_accumulate(c31, a3, bw1, c31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 32u +  0u][sgM * 16u + 0u], 32); simdgroup_store(c01, &sOut[sgT * 32u +  0u][sgM * 16u + 8u], 32);
    simdgroup_store(c10, &sOut[sgT * 32u +  8u][sgM * 16u + 0u], 32); simdgroup_store(c11, &sOut[sgT * 32u +  8u][sgM * 16u + 8u], 32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32); simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32); simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        if (tOff + tr < cnt) {
            device half* dst = moeOut + (ulong)(start + tOff + tr) * 2048ul + mBase + qLoc;
            for (uint i = 0u; i < 8u; ++i) dst[i] = half(sOut[tr][qLoc + i]);
        }
    }
}

// ----------------------------------------------------------------------------
// 20B. TRUE FUSED B=1..16 MULTI-SESSION DECODE ENGINE (1 weight read across all B!)
//      Activation layout: Xh[g * K + k] where g = 0..nG-1 (nG = (B+3)/4 = 1..4)!
// ----------------------------------------------------------------------------

// Pack row-major half [B, K] -> grouped half4 [nG, K] (tear-free, ~2 us!)
kernel void k_pack_f16_to_h4_b16(device const half* srcF16 [[buffer(0)]],
                                 device half4* dstH4       [[buffer(1)]],
                                 constant uint2& kb        [[buffer(2)]], // x=K, y=B
                                 uint gid [[thread_position_in_grid]]) {
    uint K = kb.x, B = kb.y;
    if (gid >= K) return;
    uint nG = (B + 3u) >> 2u;
    for (uint g = 0u; g < nG; ++g) {
        uint t0 = g << 2u;
        half h0 = (t0 + 0u < B) ? srcF16[(ulong)(t0 + 0u) * K + gid] : 0.0h;
        half h1 = (t0 + 1u < B) ? srcF16[(ulong)(t0 + 1u) * K + gid] : 0.0h;
        half h2 = (t0 + 2u < B) ? srcF16[(ulong)(t0 + 2u) * K + gid] : 0.0h;
        half h3 = (t0 + 3u < B) ? srcF16[(ulong)(t0 + 3u) * K + gid] : 0.0h;
        dstH4[g * K + gid] = half4(h0, h1, h2, h3);
    }
}

// Fused HC Down + Inject Q8 for B = 1..16 (1 weight read across all 4..16 sessions!)
kernel void k_hc_down_inj_q8_b16(device const uint4* downQ     [[buffer(0)]],
                                 device const half*  downS     [[buffer(1)]],
                                 device const uchar* shardInj  [[buffer(2)]],
                                 device const half4* Xh        [[buffer(3)]], // [nG * 8192]
                                 device half4* hcMidH4Out      [[buffer(4)]], // [nG * 256]
                                 device float* injWOut         [[buffer(5)]], // [B * 4]
                                 constant HcDownInjBParams& p  [[buffer(6)]],
                                 uint tid  [[thread_position_in_threadgroup]],
                                 uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 red4[8][4];
    uint nG = (p.B + 3u) >> 2u;
    bool isInj = (tgid >= 256u);
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    if (isInj) {
        uint row = tgid - 256u;
        device const packed_ushort4* rowW = (device const packed_ushort4*)(shardInj + p.injOff + (ulong)row * 16384ul);
        for (uint k4 = tid; k4 < 2048u; k4 += 256u) {
            ushort4 raw = ushort4(rowW[k4]);
            float w0 = bf16_to_f32(raw.x), w1 = bf16_to_f32(raw.y), w2 = bf16_to_f32(raw.z), w3 = bf16_to_f32(raw.w);
            for (uint g = 0u; g < nG; ++g) {
                device const half4* xk = Xh + g * 8192u + k4 * 4u;
                acc[g] = fma(float4(xk[0]), w0, acc[g]);
                acc[g] = fma(float4(xk[1]), w1, acc[g]);
                acc[g] = fma(float4(xk[2]), w2, acc[g]);
                acc[g] = fma(float4(xk[3]), w3, acc[g]);
            }
        }
    } else {
        uint row = tgid;
        float sc = float(downS[(ulong)row * 256ul + tid]);
        uint4 p0 = downQ[(ulong)row * 512ul + tid * 2u + 0u];
        uint4 p1 = downQ[(ulong)row * 512ul + tid * 2u + 1u];
        uint words[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
        for (uint g = 0u; g < nG; ++g) {
            device const H4Pair* xp = (device const H4Pair*)(Xh + g * 8192u + tid * 32u);
            half4 blk = half4(0.0h);
            for (int i = 0; i < 8; ++i) {
                char4 q = as_type<char4>(words[i]);
                H4Pair x0 = xp[i * 2 + 0], x1 = xp[i * 2 + 1];
                blk = fma(half4(half(q.x)), x0.a, blk);
                blk = fma(half4(half(q.y)), x0.b, blk);
                blk = fma(half4(half(q.z)), x1.a, blk);
                blk = fma(half4(half(q.w)), x1.b, blk);
            }
            acc[g] = float4(blk) * sc;
        }
    }
    uint sg = tid >> 5u;
    for (uint g = 0u; g < nG; ++g) {
        float4 s4 = simd_sum(acc[g]);
        if ((tid & 31u) == 0u) red4[sg][g] = s4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint g = 0u; g < nG; ++g) {
            float4 tot = (red4[0][g]+red4[1][g]+red4[2][g]+red4[3][g]+red4[4][g]+red4[5][g]+red4[6][g]+red4[7][g]) * 0.25f;
            uint t0 = g << 2u;
            if (isInj) {
                uint row = tgid - 256u;
                if (t0 + 0u < p.B) injWOut[(t0 + 0u) * 4u + row] = 2.0f * sigmoid_f32(tot.x);
                if (t0 + 1u < p.B) injWOut[(t0 + 1u) * 4u + row] = 2.0f * sigmoid_f32(tot.y);
                if (t0 + 2u < p.B) injWOut[(t0 + 2u) * 4u + row] = 2.0f * sigmoid_f32(tot.z);
                if (t0 + 3u < p.B) injWOut[(t0 + 3u) * 4u + row] = 2.0f * sigmoid_f32(tot.w);
            } else {
                hcMidH4Out[g * 256u + tgid] = half4(
                    t0 + 0u < p.B ? silu_f32(tot.x) : 0.0f,
                    t0 + 1u < p.B ? silu_f32(tot.y) : 0.0f,
                    t0 + 2u < p.B ? silu_f32(tot.z) : 0.0f,
                    t0 + 3u < p.B ? silu_f32(tot.w) : 0.0f);
            }
        }
    }
}

// Fused HC Up + Mix Q8 for B = 1..16 (1 weight read across all B!)
kernel void k_hc_up_and_mix_q8_b16(device const char4* Wq          [[buffer(0)]],
                                   device const half* Ws           [[buffer(1)]],
                                   device const half4* hcMidH4     [[buffer(2)]], // [nG * 256]
                                   device const float* hyperNormed [[buffer(3)]], // [B * 8192]
                                   device half4* mixedOutH4        [[buffer(4)]], // [nG * 2048]
                                   device half* mixedOutF16        [[buffer(5)]], // [B * 2048]
                                   constant uint& B                [[buffer(6)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint tg   [[threadgroup_position_in_grid]]) {
    uint col = tg * 8u + sg;
    if (col >= 2048u) return;
    uint nG = (B + 3u) >> 2u;
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint s = 0u; s < 4u; ++s) {
        uint row = s * 2048u + col;
        device const char4* rowW = Wq + (ulong)row * 64ul;
        device const half*  rowS = Ws + (ulong)row * 8ul;
        float4 sa[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        for (uint k4 = lane; k4 < 64u; k4 += 32u) {
            float sc = float(rowS[k4 >> 3u]);
            char4 q = rowW[k4];
            half qx = half(q.x), qy = half(q.y), qz = half(q.z), qw = half(q.w);
            for (uint g = 0u; g < nG; ++g) {
                device const half4* xk = hcMidH4 + g * 256u + k4 * 4u;
                half4 blk = fma(half4(qx), xk[0], half4(0.0h));
                blk = fma(half4(qy), xk[1], blk);
                blk = fma(half4(qz), xk[2], blk);
                blk = fma(half4(qw), xk[3], blk);
                sa[g] += float4(blk) * sc;
            }
        }
        for (uint g = 0u; g < nG; ++g) {
            float4 v = simd_sum(sa[g]);
            if (lane == 0u) {
                uint t0 = g << 2u;
                uint off = s * 2048u + col;
                if (t0 + 0u < B) acc[g].x += sigmoid_f32(v.x) * hyperNormed[(t0 + 0u) * 8192u + off];
                if (t0 + 1u < B) acc[g].y += sigmoid_f32(v.y) * hyperNormed[(t0 + 1u) * 8192u + off];
                if (t0 + 2u < B) acc[g].z += sigmoid_f32(v.z) * hyperNormed[(t0 + 2u) * 8192u + off];
                if (t0 + 3u < B) acc[g].w += sigmoid_f32(v.w) * hyperNormed[(t0 + 3u) * 8192u + off];
            }
        }
    }
    if (lane == 0u) {
        for (uint g = 0u; g < nG; ++g) {
            float4 a = acc[g] * 0.25f;
            uint t0 = g << 2u;
            half h0 = (t0 + 0u < B) ? half(a.x) : 0.0h;
            half h1 = (t0 + 1u < B) ? half(a.y) : 0.0h;
            half h2 = (t0 + 2u < B) ? half(a.z) : 0.0h;
            half h3 = (t0 + 3u < B) ? half(a.w) : 0.0h;
            mixedOutH4[g * 2048u + col] = half4(h0, h1, h2, h3);
            if (t0 + 0u < B) mixedOutF16[(t0 + 0u) * 2048u + col] = h0;
            if (t0 + 1u < B) mixedOutF16[(t0 + 1u) * 2048u + col] = h1;
            if (t0 + 2u < B) mixedOutF16[(t0 + 2u) * 2048u + col] = h2;
            if (t0 + 3u < B) mixedOutF16[(t0 + 3u) * 2048u + col] = h3;
        }
    }
}

// Fused MXFP4 GEMV for B = 1..16 (1 weight read from DRAM for ALL B sessions!)
kernel void k_mxfp4_gemv_b16(device const uchar* shard      [[buffer(0)]],
                             device const half4* Xh         [[buffer(1)]], // [nG * K]
                             device float* Y                [[buffer(2)]], // [B * st]
                             constant Mxfp4GemvBParams& p   [[buffer(3)]],
                             texture1d<half, access::read> lut [[texture(0)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    uint nG = (p.B + 3u) >> 2u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        uint4 pack = uint4(rowWp[b]);
        for (uint g = 0u; g < nG; ++g) {
            half4 blk = mxfp4_block_dot_h4(pack, Xh + g * p.K + b * 32u, lut);
            acc[g] += float4(blk) * scale;
        }
    }
    uint st = (p.pad != 0u) ? p.pad : p.M;
    for (uint g = 0u; g < nG; ++g) {
        float4 v = simd_sum(acc[g]);
        if (lane == 0u) {
            uint t0 = g << 2u;
            if (t0 + 0u < p.B) Y[(ulong)(t0 + 0u) * st + row] = v.x;
            if (t0 + 1u < p.B) Y[(ulong)(t0 + 1u) * st + row] = v.y;
            if (t0 + 2u < p.B) Y[(ulong)(t0 + 2u) * st + row] = v.z;
            if (t0 + 3u < p.B) Y[(ulong)(t0 + 3u) * st + row] = v.w;
        }
    }
}

// Fused MXFP4 GEMV + HC Inject for B = 1..16 (1 weight read from DRAM for ALL B sessions!)
kernel void k_mxfp4_gemv_hc_inject_b16(device const uchar* shard      [[buffer(0)]],
                                       device const half4* Xh         [[buffer(1)]], // [nG * K]
                                       device float* hyperState       [[buffer(2)]], // [B * 8192]
                                       device const float* injW       [[buffer(3)]], // [B * 4]
                                       constant Mxfp4GemvBParams& p   [[buffer(4)]],
                                       texture1d<half, access::read> lut [[texture(0)]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg   [[simdgroup_index_in_threadgroup]],
                                       uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    uint nG = (p.B + 3u) >> 2u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        uint4 pack = uint4(rowWp[b]);
        for (uint g = 0u; g < nG; ++g) {
            half4 blk = mxfp4_block_dot_h4(pack, Xh + g * p.K + b * 32u, lut);
            acc[g] += float4(blk) * scale;
        }
    }
    for (uint g = 0u; g < nG; ++g) {
        float4 v = simd_sum(acc[g]);
        if (lane == 0u) {
            uint t0 = g << 2u;
            float vals[4] = { v.x, v.y, v.z, v.w };
            for (uint sub = 0u; sub < 4u; ++sub) {
                uint t = t0 + sub;
                if (t < p.B) {
                    float vv = vals[sub];
                    ulong hBase = (ulong)t * 8192ul;
                    hyperState[hBase + 0u * 2048u + row] += vv * injW[t * 4u + 0u];
                    hyperState[hBase + 1u * 2048u + row] += vv * injW[t * 4u + 1u];
                    hyperState[hBase + 2u * 2048u + row] += vv * injW[t * 4u + 2u];
                    hyperState[hBase + 3u * 2048u + row] += vv * injW[t * 4u + 3u];
                }
            }
        }
    }
}

// Multi-Session Fused MXFP4 QKV + Causal Conv1d + SiLU (nSess sessions x tPerSess tokens = B <= 16!)
struct Mxfp4ConvSessParams {
    ulong packByteOff;
    ulong scaleByteOff;
    ulong convWByteOff;
    uint  M;
    uint  K;
    uint  B;
    uint  nSess;
    uint  tPerSess;
};

kernel void k_mxfp4_gemv_conv_silu_sess_b16(device const uchar* shard       [[buffer(0)]],
                                            device const uchar* shardConv   [[buffer(1)]],
                                            device const half4* Xh          [[buffer(2)]], // [nG * K]
                                            device float* Y                 [[buffer(3)]], // [B * 8192]
                                            device float* convStates        [[buffer(4)]], // [nSess * 3 * 8192]
                                            constant Mxfp4ConvSessParams& p [[buffer(5)]],
                                            texture1d<half, access::read> lut [[texture(0)]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg   [[simdgroup_index_in_threadgroup]],
                                            uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    uint nG = (p.B + 3u) >> 2u;
    device const packed_uint4* rowWp = (device const packed_uint4*)(shard + p.packByteOff + (ulong)row * (ulong)(p.K >> 1u));
    device const uchar* rowWs = shard + p.scaleByteOff + (ulong)row * (ulong)Kb;

    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint b = lane; b < Kb; b += 32u) {
        float scale = e8m0_to_f32(rowWs[b]);
        uint4 pack = uint4(rowWp[b]);
        for (uint g = 0u; g < nG; ++g) {
            half4 blk = mxfp4_block_dot_h4(pack, Xh + g * p.K + b * 32u, lut);
            acc[g] += float4(blk) * scale;
        }
    }
    float vals[16];
    for (uint g = 0u; g < nG; ++g) {
        float4 v = simd_sum(acc[g]);
        vals[g * 4u + 0u] = v.x; vals[g * 4u + 1u] = v.y;
        vals[g * 4u + 2u] = v.z; vals[g * 4u + 3u] = v.w;
    }
    if (lane == 0u) {
        device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);
        ushort4 rw = ushort4(wAll[row]);
        float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
        for (uint s = 0u; s < p.nSess; ++s) {
            ulong sBase = (ulong)s * 24576ul;
            float h0 = convStates[sBase + 0u * 8192u + row];
            float h1 = convStates[sBase + 1u * 8192u + row];
            float h2 = convStates[sBase + 2u * 8192u + row];
            for (uint k = 0u; k < p.tPerSess; ++k) {
                uint t = s * p.tPerSess + k;
                float cur = vals[t];
                Y[(ulong)t * 8192ul + row] = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur);
                h0 = h1; h1 = h2; h2 = cur;
            }
            convStates[sBase + 0u * 8192u + row] = h0;
            convStates[sBase + 1u * 8192u + row] = h1;
            convStates[sBase + 2u * 8192u + row] = h2;
        }
    }
}

// Batched Parallel Multi-Session DeltaNet Recurrence!
// Grid: (32 heads, nSess, 1) x 512 threads -> runs ALL nSess independent DeltaNet states in ONE dispatch!
struct DeltaNetSessParams {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
    uint  B;
    uint  nSess;
    uint  tPerSess;
    uint  pad;
};

kernel void k_deltanet_step_sess_b16(device const float* mixedQKV     [[buffer(0)]], // [B * 8192]
                                     device const float* zBuf         [[buffer(1)]], // [B * 4096]
                                     device const float* aBuf         [[buffer(2)]], // [B * 32]
                                     device const float* bBuf         [[buffer(3)]], // [B * 32]
                                     device float* recStates          [[buffer(4)]], // [nSess * 32 * 16384]
                                     device const uchar* shard        [[buffer(5)]],
                                     device half* coreOutF16          [[buffer(6)]], // [B * 4096] row-major FP16
                                     constant DeltaNetSessParams& p   [[buffer(7)]],
                                     uint tid   [[thread_index_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][128];

    uint h = tgid.x;
    uint s = tgid.y;
    uint j = tid & 127u;
    uint c = tid >> 7u;
    uint kh = h >> 1u;
    uint iBase = c * 32u;

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);
    float nw   = (c == 0u) ? bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[j]) : 0.0f;

    device float* Sbuf = recStates + ((ulong)s * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sbuf[(iBase + r) * 128u + j];

    for (uint k = 0u; k < p.tPerSess; ++k) {
        uint t = s * p.tPerSess + k;
        device const float* qkvT = mixedQKV + (ulong)t * 8192ul;
        float qv = 0.0f, kv = 0.0f;
        if (c == 0u) {
            qv = qkvT[kh * 128u + j];
            kv = qkvT[2048u + kh * 128u + j];
            float qSq = simd_sum(qv * qv), kSq = simd_sum(kv * kv);
            if ((j & 31u) == 0u) { redQ[j >> 5u] = qSq; redK[j >> 5u] = kSq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
            float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
            qSh[j] = qv * qInv;
            kSh[j] = kv * kInv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dec  = exp(-exp(aLog) * softplus_f32(aBuf[t * 32u + h] + dtB));
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sv = sReg[r] * dec;
            sReg[r] = sv;
            kvPart += sv * kSh[iBase + r];
        }
        colRed[c][j] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float delta = (qkvT[4096u + h * 128u + j] - kvMem) * beta;

        float outPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float sNew = sReg[r] + kSh[iBase + r] * delta;
            sReg[r] = sNew;
            outPart += sNew * qSh[iBase + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        colRed[c][j] = outPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float outJ = 0.0f;
        if (c == 0u) {
            outJ = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float oSq = simd_sum(outJ * outJ);
            if ((j & 31u) == 0u) redQ[j >> 5u] = oSq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float invRms = rsqrt((redQ[0] + redQ[1] + redQ[2] + redQ[3]) / 128.0f + p.eps);
            float zv = zBuf[(ulong)t * 4096ul + h * 128u + j];
            coreOutF16[(ulong)t * 4096ul + h * 128u + j] = half((outJ * invRms * nw) * sigmoid_f32(zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0u; r < 32u; ++r) Sbuf[(iBase + r) * 128u + j] = sReg[r];
}

// Fused Router + Shared Gate GEMV for B = 1..16 (1 BF16 weight read!)
kernel void k_router_gemv_fused_b16(device const uchar* shardR    [[buffer(0)]],
                                    device const uchar* shardS    [[buffer(1)]],
                                    device const half4* Xh        [[buffer(2)]], // [nG * 2048]
                                    device float* routerLogits    [[buffer(3)]], // [B * 256]
                                    device float* sharedRaw       [[buffer(4)]], // [B]
                                    constant RouterGemvBParams& p [[buffer(5)]],
                                    uint tid  [[thread_position_in_threadgroup]],
                                    uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float4 red4[4][4];
    uint nG = (p.B + 3u) >> 2u;
    bool isSh = (tgid == 256u);
    device const packed_ushort4* rowW = isSh
        ? (device const packed_ushort4*)(shardS + p.sharedOff)
        : (device const packed_ushort4*)(shardR + p.routerOff + (ulong)tgid * 4096ul);
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint k4 = tid; k4 < 512u; k4 += 128u) {
        ushort4 raw = ushort4(rowW[k4]);
        float w0 = bf16_to_f32(raw.x), w1 = bf16_to_f32(raw.y), w2 = bf16_to_f32(raw.z), w3 = bf16_to_f32(raw.w);
        for (uint g = 0u; g < nG; ++g) {
            device const half4* xk = Xh + g * 2048u + k4 * 4u;
            acc[g] = fma(float4(xk[0]), w0, acc[g]);
            acc[g] = fma(float4(xk[1]), w1, acc[g]);
            acc[g] = fma(float4(xk[2]), w2, acc[g]);
            acc[g] = fma(float4(xk[3]), w3, acc[g]);
        }
    }
    uint sg = tid >> 5u;
    for (uint g = 0u; g < nG; ++g) {
        float4 s4 = simd_sum(acc[g]);
        if ((tid & 31u) == 0u) red4[sg][g] = s4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint g = 0u; g < nG; ++g) {
            float4 tot = red4[0][g] + red4[1][g] + red4[2][g] + red4[3][g];
            uint t0 = g << 2u;
            if (isSh) {
                if (t0 + 0u < p.B) sharedRaw[t0 + 0u] = tot.x;
                if (t0 + 1u < p.B) sharedRaw[t0 + 1u] = tot.y;
                if (t0 + 2u < p.B) sharedRaw[t0 + 2u] = tot.z;
                if (t0 + 3u < p.B) sharedRaw[t0 + 3u] = tot.w;
            } else {
                if (t0 + 0u < p.B) routerLogits[(t0 + 0u) * 256u + tgid] = tot.x;
                if (t0 + 1u < p.B) routerLogits[(t0 + 1u) * 256u + tgid] = tot.y;
                if (t0 + 2u < p.B) routerLogits[(t0 + 2u) * 256u + tgid] = tot.z;
                if (t0 + 3u < p.B) routerLogits[(t0 + 3u) * 256u + tgid] = tot.w;
            }
        }
    }
}

struct UniqExpert16 {
    uint   eid;
    uint   tokMask;
    uint   pad0;
    uint   pad1;
    float4 w4[4]; // 16 token weights (4 groups of float4)
};

// Parallel-Warp Softmax + Top-8 + O(1) Expert Deduplication across B = 1..16 tokens!
kernel void k_router_softmax_topk_dedup_b16(device const float* routerLogits [[buffer(0)]],
                                            device const float* sharedRaw    [[buffer(1)]],
                                            device float* sharedGateOut      [[buffer(2)]],
                                            device UniqExpert16* uniqOut     [[buffer(3)]],
                                            device uint* numUniqOut          [[buffer(4)]],
                                            constant RouterDedupParams& p    [[buffer(5)]],
                                            uint tid  [[thread_position_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint  allIdx[16][8];
    threadgroup float allW[16][8];
    threadgroup float shG[16];
    threadgroup uint  tgWarpCnt[8];
    threadgroup uint  tgWarpOff[8];

    for (uint t = sg; t < p.B; t += 8u) {
        if (lane == 0u) {
            float g = sigmoid_f32(sharedRaw[t]);
            shG[t] = g;
            sharedGateOut[t] = g;
        }
        device const float* lg = routerLogits + t * 256u;
        float p0 = lg[lane +   0u], p1 = lg[lane +  32u], p2 = lg[lane +  64u], p3 = lg[lane +  96u];
        float p4 = lg[lane + 128u], p5 = lg[lane + 160u], p6 = lg[lane + 192u], p7 = lg[lane + 224u];
        float maxL = simd_max(max(max(max(p0, p1), max(p2, p3)), max(max(p4, p5), max(p6, p7))));
        p0 = exp(p0 - maxL); p1 = exp(p1 - maxL); p2 = exp(p2 - maxL); p3 = exp(p3 - maxL);
        p4 = exp(p4 - maxL); p5 = exp(p5 - maxL); p6 = exp(p6 - maxL); p7 = exp(p7 - maxL);
        float invE = 1.0f / simd_sum((p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7));
        p0 *= invE; p1 *= invE; p2 *= invE; p3 *= invE;
        p4 *= invE; p5 *= invE; p6 *= invE; p7 *= invE;

        float sumW = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float bv = p0; uint bi = lane;
            if (p1 > bv) { bv = p1; bi = lane +  32u; }
            if (p2 > bv) { bv = p2; bi = lane +  64u; }
            if (p3 > bv) { bv = p3; bi = lane +  96u; }
            if (p4 > bv) { bv = p4; bi = lane + 128u; }
            if (p5 > bv) { bv = p5; bi = lane + 160u; }
            if (p6 > bv) { bv = p6; bi = lane + 192u; }
            if (p7 > bv) { bv = p7; bi = lane + 224u; }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(bv, off);
                uint  oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            uint winI = simd_broadcast_first(bi);
            float winV = simd_broadcast_first(bv);
            if (lane == 0u) { allIdx[t][k] = winI; allW[t][k] = winV; sumW += winV; }
            if ((winI & 31u) == lane) {
                uint w8 = winI >> 5u;
                if      (w8 == 0u) p0 = -2.0f; else if (w8 == 1u) p1 = -2.0f;
                else if (w8 == 2u) p2 = -2.0f; else if (w8 == 3u) p3 = -2.0f;
                else if (w8 == 4u) p4 = -2.0f; else if (w8 == 5u) p5 = -2.0f;
                else if (w8 == 6u) p6 = -2.0f; else               p7 = -2.0f;
            }
        }
        if (lane == 0u) {
            float invS = (sumW > 0.0f) ? (1.0f / sumW) : 1.0f;
            for (uint k = 0u; k < 8u; ++k) allW[t][k] *= invS;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint myMask = 0u;
    float myW[16];
    for (uint t = 0u; t < 16u; ++t) myW[t] = 0.0f;
    for (uint t = 0u; t < p.B; ++t) {
        for (uint k = 0u; k < 8u; ++k) {
            if (allIdx[t][k] == tid) {
                myMask |= (1u << t);
                myW[t] = allW[t][k];
            }
        }
    }
    uint active = (myMask != 0u) ? 1u : 0u;
    uint laneOff = simd_prefix_exclusive_sum(active);
    uint warpSum = simd_sum(active);
    if (lane == 0u) tgWarpCnt[sg] = warpSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        if (p.includeShared != 0u) {
            uniqOut[0].eid = 256u;
            uniqOut[0].tokMask = (p.B >= 16u) ? 0xFFFFu : ((1u << p.B) - 1u);
            uniqOut[0].pad0 = 0u; uniqOut[0].pad1 = 0u;
            for (uint g = 0u; g < 4u; ++g) {
                uint t0 = g << 2u;
                uniqOut[0].w4[g] = float4(
                    t0 + 0u < p.B ? shG[t0 + 0u] : 0.0f, t0 + 1u < p.B ? shG[t0 + 1u] : 0.0f,
                    t0 + 2u < p.B ? shG[t0 + 2u] : 0.0f, t0 + 3u < p.B ? shG[t0 + 3u] : 0.0f);
            }
            run = 1u;
        }
        for (uint w = 0u; w < 8u; ++w) { tgWarpOff[w] = run; run += tgWarpCnt[w]; }
        numUniqOut[0] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active != 0u) {
        uint slot = tgWarpOff[sg] + laneOff;
        uniqOut[slot].eid = tid;
        uniqOut[slot].tokMask = myMask;
        uniqOut[slot].pad0 = 0u; uniqOut[slot].pad1 = 0u;
        for (uint g = 0u; g < 4u; ++g) {
            uniqOut[slot].w4[g] = float4(myW[g*4u+0u], myW[g*4u+1u], myW[g*4u+2u], myW[g*4u+3u]);
        }
    }
}

// Low-Register Deduplicated MoE Gate+Up+SwiGLU for B = 1..16!
//   - Drops 20-reg UniqExpert16 copy (only reads eid+tokMask!)
//   - cnt <= 3 (~85% of experts at B=8..16): zero-TMU sparse h1 loop directly over active tokens!
//   - cnt >= 4 (shared/hot experts): splits Gate then Up to reuse float4 acc[4] (half register pressure!)
kernel void k_moe_gate_up_swiglu_dedup_b16(device const uchar* shard2         [[buffer(0)]],
                                           device const uchar* shard3         [[buffer(1)]],
                                           device const ExpertDesc* table     [[buffer(2)]],
                                           device const UniqExpert16* uniqIn  [[buffer(3)]],
                                           device const uint* numUniqIn       [[buffer(4)]],
                                           device const half4* Xh             [[buffer(5)]], // [nG * 2048]
                                           device const half* xF16            [[buffer(6)]], // [B * 2048]
                                           device half4* midOutH4             [[buffer(7)]], // [maxUniq * 4 * 512]
                                           texture1d<half, access::read> lut  [[texture(0)]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg   [[simdgroup_index_in_threadgroup]],
                                           uint2 tg  [[threadgroup_position_in_grid]]) {
    threadgroup float4 tgG[8][4];
    uint u = tg.y;
    if (u >= numUniqIn[0]) return;
    uint row = tg.x * 8u + sg;
    if (row >= 512u) return;

    uint eid  = uniqIn[u].eid;
    uint mask = uniqIn[u].tokMask;
    ExpertDesc ed = table[eid];
    device const uchar* gBase = ((ed.shardMask & 1u) != 0u) ? shard3 : shard2;
    device const uchar* uBase = ((ed.shardMask & 2u) != 0u) ? shard3 : shard2;

    device const packed_uint4* gWp = (device const packed_uint4*)(gBase + ed.gatePackOff + (ulong)row * 1024ul);
    device const uchar*        gWs = gBase + ed.gateScaleOff + (ulong)row * 64ul;
    device const packed_uint4* uWp = (device const packed_uint4*)(uBase + ed.upPackOff + (ulong)row * 1024ul);
    device const uchar*        uWs = uBase + ed.upScaleOff + (ulong)row * 64ul;

    uint cnt = popcount(mask);
    if (cnt <= 3u) {
        uint mTmp = mask;
        uint t0 = ctz(mTmp); mTmp &= (mTmp - 1u);
        uint t1 = (cnt >= 2u) ? ctz(mTmp) : 0u; if (cnt >= 2u) mTmp &= (mTmp - 1u);
        uint t2 = (cnt >= 3u) ? ctz(mTmp) : 0u;
        device const H4Pair* x0 = (device const H4Pair*)(xF16 + (ulong)t0 * 2048ul);
        device const H4Pair* x1 = (device const H4Pair*)(xF16 + (ulong)t1 * 2048ul);
        device const H4Pair* x2 = (device const H4Pair*)(xF16 + (ulong)t2 * 2048ul);
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
        for (uint b = lane; b < 64u; b += 32u) {
            float gs = e8m0_to_f32(gWs[b]);
            float us = e8m0_to_f32(uWs[b]);
            uint4 gp = uint4(gWp[b]), up = uint4(uWp[b]);
            uint bo = b * 4u;
            g0 += mxfp4_block_dot_h1(gp, x0 + bo, lut) * gs;
            u0 += mxfp4_block_dot_h1(up, x0 + bo, lut) * us;
            if (cnt >= 2u) {
                g1 += mxfp4_block_dot_h1(gp, x1 + bo, lut) * gs;
                u1 += mxfp4_block_dot_h1(up, x1 + bo, lut) * us;
            }
            if (cnt >= 3u) {
                g2 += mxfp4_block_dot_h1(gp, x2 + bo, lut) * gs;
                u2 += mxfp4_block_dot_h1(up, x2 + bo, lut) * us;
            }
        }
        device half* dst = (device half*)(midOutH4 + (ulong)u * 2048ul);
        float gv0 = simd_sum(g0), uv0 = simd_sum(u0);
        if (lane == 0u) dst[0u * 512u + row] = half(silu_f32(gv0) * uv0);
        if (cnt >= 2u) {
            float gv1 = simd_sum(g1), uv1 = simd_sum(u1);
            if (lane == 0u) dst[1u * 512u + row] = half(silu_f32(gv1) * uv1);
        }
        if (cnt >= 3u) {
            float gv2 = simd_sum(g2), uv2 = simd_sum(u2);
            if (lane == 0u) dst[2u * 512u + row] = half(silu_f32(gv2) * uv2);
        }
    } else {
        uint gMask = ((mask & 0x000Fu) ? 1u : 0u) | ((mask & 0x00F0u) ? 2u : 0u)
                   | ((mask & 0x0F00u) ? 4u : 0u) | ((mask & 0xF000u) ? 8u : 0u);
        float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        for (uint b = lane; b < 64u; b += 32u) {
            float gs = e8m0_to_f32(gWs[b]);
            uint4 gp = uint4(gWp[b]);
            for (uint g = 0u; g < 4u; ++g) {
                if (((gMask >> g) & 1u) != 0u) {
                    acc[g] += float4(mxfp4_block_dot_h4(gp, Xh + g * 2048u + b * 32u, lut)) * gs;
                }
            }
        }
        for (uint g = 0u; g < 4u; ++g) {
            if (((gMask >> g) & 1u) != 0u) {
                float4 gv = simd_sum(acc[g]);
                if (lane == 0u) tgG[sg][g] = gv;
            }
            acc[g] = float4(0.0f);
        }
        for (uint b = lane; b < 64u; b += 32u) {
            float us = e8m0_to_f32(uWs[b]);
            uint4 up = uint4(uWp[b]);
            for (uint g = 0u; g < 4u; ++g) {
                if (((gMask >> g) & 1u) != 0u) {
                    acc[g] += float4(mxfp4_block_dot_h4(up, Xh + g * 2048u + b * 32u, lut)) * us;
                }
            }
        }
        for (uint g = 0u; g < 4u; ++g) {
            if (((gMask >> g) & 1u) != 0u) {
                float4 uv = simd_sum(acc[g]);
                if (lane == 0u) {
                    float4 gv = tgG[sg][g];
                    midOutH4[((ulong)u * 4ul + g) * 512ul + row] = half4(
                        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
                        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w);
                }
            }
        }
    }
}

// Deduplicated MoE Down + Weighted Sum + HC Inject for B = 1..16 (1 weight read per unique expert!)
// Grid: (256, 1, 1) x 128 threads
kernel void k_moe_down_sum_hc_inject_dedup_b16(device const uchar* shard2        [[buffer(0)]],
                                               device const uchar* shard3        [[buffer(1)]],
                                               device const ExpertDesc* table    [[buffer(2)]],
                                               device const UniqExpert16* uniqIn [[buffer(3)]],
                                               device const uint* numUniqIn      [[buffer(4)]],
                                               device const half4* midInH4       [[buffer(5)]], // [maxUniq * 4 * 512]
                                               device float* hyperState          [[buffer(6)]], // [B * 8192]
                                               device const float* injW          [[buffer(7)]], // [B * 4]
                                               constant uint& B                  [[buffer(8)]],
                                               texture1d<half, access::read> lut [[texture(0)]],
                                               uint tid  [[thread_position_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint sg   [[simdgroup_index_in_threadgroup]],
                                               uint tg   [[threadgroup_position_in_grid]]) {
    threadgroup ulong tgPackOff[129];
    threadgroup ulong tgScaleOff[129];
    threadgroup uint  tgShardBit[129];
    threadgroup uint  tgMask[129];
    threadgroup float tgInjW[64];

    uint nU = min(numUniqIn[0], 129u);
    if (tid < B * 4u) tgInjW[tid] = injW[tid];
    for (uint i = tid; i < nU; i += 128u) {
        UniqExpert16 ue = uniqIn[i];
        ExpertDesc ed = table[ue.eid];
        tgPackOff[i]  = ed.downPackOff;
        tgScaleOff[i] = ed.downScaleOff;
        tgShardBit[i] = (ed.shardMask >> 2u) & 1u;
        tgMask[i]     = ue.tokMask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = lane >> 4u;
    uint b   = lane & 15u;
    uint row = tg * 8u + sg * 2u + sub;
    if (row >= 2048u) return;

    uint nG = (B + 3u) >> 2u;
    float4 total[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint u = 0u; u < nU; ++u) {
        device const uchar* dBase = (tgShardBit[u] != 0u) ? shard3 : shard2;
        float sc = e8m0_to_f32(dBase[tgScaleOff[u] + (ulong)row * 16ul + b]);
        device const packed_uint4* wp = (device const packed_uint4*)(dBase + tgPackOff[u] + (ulong)row * 256ul);
        uint4 pack = uint4(wp[b]);
        uint mask = tgMask[u];
        uint cnt = popcount(mask);
        if (cnt <= 3u) {
            uint mTmp = mask;
            device const half* mBase = (device const half*)(midInH4 + (ulong)u * 2048ul) + b * 32u;
            for (uint k = 0u; k < cnt; ++k) {
                uint tok = ctz(mTmp); mTmp &= (mTmp - 1u);
                float blk = mxfp4_block_dot_h1(pack, (device const H4Pair*)(mBase + k * 512u), lut);
                uint g = tok >> 2u, subT = tok & 3u;
                float4 w4 = uniqIn[u].w4[g];
                if      (subT == 0u) total[g].x += blk * (w4.x * sc);
                else if (subT == 1u) total[g].y += blk * (w4.y * sc);
                else if (subT == 2u) total[g].z += blk * (w4.z * sc);
                else                 total[g].w += blk * (w4.w * sc);
            }
        } else {
            for (uint g = 0u; g < nG; ++g) {
                if (((mask >> (g * 4u)) & 15u) != 0u) {
                    half4 blk = mxfp4_block_dot_h4(pack, midInH4 + ((ulong)u * 4ul + g) * 512ul + b * 32u, lut);
                    total[g] += float4(blk) * (uniqIn[u].w4[g] * sc);
                }
            }
        }
    }
    for (uint g = 0u; g < nG; ++g) {
        total[g] += simd_shuffle_xor(total[g], 8u);
        total[g] += simd_shuffle_xor(total[g], 4u);
        total[g] += simd_shuffle_xor(total[g], 2u);
        total[g] += simd_shuffle_xor(total[g], 1u);
        if (b == 0u) {
            uint t0 = g << 2u;
            float vals[4] = { total[g].x, total[g].y, total[g].z, total[g].w };
            for (uint k = 0u; k < 4u; ++k) {
                uint t = t0 + k;
                if (t < B) {
                    float vv = vals[k];
                    ulong hBase = (ulong)t * 8192ul;
                    hyperState[hBase + 0u * 2048u + row] += vv * tgInjW[t * 4u + 0u];
                    hyperState[hBase + 1u * 2048u + row] += vv * tgInjW[t * 4u + 1u];
                    hyperState[hBase + 2u * 2048u + row] += vv * tgInjW[t * 4u + 2u];
                    hyperState[hBase + 3u * 2048u + row] += vv * tgInjW[t * 4u + 3u];
                }
            }
        }
    }
}

// Fused Q4_0 LM_HEAD GEMV for B = 1..16 (1 weight read from DRAM across ALL B sessions, supports p.pad stride for ANE Split!)
kernel void k_q4_gemv_b16(device const uint4* Wq         [[buffer(0)]],
                          device const half* Ws          [[buffer(1)]],
                          device const half4* Xh         [[buffer(2)]], // [nG * K]
                          device float* Y                [[buffer(3)]], // [B * st]
                          constant QuantGemvBParams& p   [[buffer(4)]],
                          texture1d<half, access::read> lut [[texture(0)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint tg   [[threadgroup_position_in_grid]]) {
    uint row = tg * 8u + sg;
    if (row >= p.M) return;
    uint Kb = p.K >> 5u;
    uint nG = (p.B + 3u) >> 2u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)Kb;
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        uint4 pack = rowW[b];
        for (uint g = 0u; g < nG; ++g) {
            half4 blk = mxfp4_block_dot_h4(pack, Xh + g * p.K + b * 32u, lut);
            acc[g] += float4(blk) * sc;
        }
    }
    uint st = (p.pad != 0u) ? p.pad : p.M;
    for (uint g = 0u; g < nG; ++g) {
        float4 v = simd_sum(acc[g]);
        if (lane == 0u) {
            uint t0 = g << 2u;
            if (t0 + 0u < p.B) Y[(ulong)(t0 + 0u) * st + row] = v.x;
            if (t0 + 1u < p.B) Y[(ulong)(t0 + 1u) * st + row] = v.y;
            if (t0 + 2u < p.B) Y[(ulong)(t0 + 2u) * st + row] = v.z;
            if (t0 + 3u < p.B) Y[(ulong)(t0 + 3u) * st + row] = v.w;
        }
    }
}

// Broadcast-add [T, 2048] eProj into all 4 streams of [T, 4, 2048] mtpHyper (replaces GEMV fcHid in chunked MTP prefill!)
kernel void k_add_bcast4_f32(device float4* mtpHyper    [[buffer(0)]], // [T * 4 * 512] float4
                             device const float4* eProj [[buffer(1)]], // [T * 512] float4
                             constant uint& T           [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x, t = gid.y;
    if (d4 >= 512u || t >= T) return;
    float4 ep = eProj[(ulong)t * 512ul + d4];
    ulong base = (ulong)t * 2048ul;
    mtpHyper[base + 0u * 512u + d4] += ep;
    mtpHyper[base + 1u * 512u + d4] += ep;
    mtpHyper[base + 2u * 512u + d4] += ep;
    mtpHyper[base + 3u * 512u + d4] += ep;
}

// In-place per-session causal Conv1d + SiLU on bMsQkv[B, 8192] after simdgroup_matrix dnQkv!
// Dispatch: threads = (8192, 1, 1), threadsPerTG = (256, 1, 1)
kernel void k_dn_conv_silu_sess_inplace(device float* qkvBuf              [[buffer(0)]], // [B * 8192]
                                        device float* convStates          [[buffer(1)]], // [nSess * 3 * 8192]
                                        device const uchar* shardConv     [[buffer(2)]],
                                        constant Mxfp4ConvSessParams& p   [[buffer(3)]],
                                        uint row [[thread_position_in_grid]]) {
    if (row >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);
    ushort4 rw = ushort4(wAll[row]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);
    for (uint s = 0u; s < p.nSess; ++s) {
        ulong sBase = (ulong)s * 24576ul;
        float h0 = convStates[sBase + 0u * 8192u + row];
        float h1 = convStates[sBase + 1u * 8192u + row];
        float h2 = convStates[sBase + 2u * 8192u + row];
        for (uint k = 0u; k < p.tPerSess; ++k) {
            uint t = s * p.tPerSess + k;
            float cur = qkvBuf[(ulong)t * 8192ul + row];
            qkvBuf[(ulong)t * 8192ul + row] = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur);
            h0 = h1; h1 = h2; h2 = cur;
        }
        convStates[sBase + 0u * 8192u + row] = h0;
        convStates[sBase + 1u * 8192u + row] = h1;
        convStates[sBase + 2u * 8192u + row] = h2;
    }
}

// ============================================================================
// SECTION 21: SOFT-FPGA (Apple9 bitop 32x SWAR LUT2) Binary KV-Index Sign-Hash
//   Executes 32x bit-sliced 1-bit LUT2 boolean gates (XNOR/AND/OR/XOR) across
//   the M3 Max Int32 ALU lanes (163,840 parallel 1-bit gates/cycle) to compute
//   live 128-bit binary Hamming signatures over QSA compressed indexer keys!
// ============================================================================
struct BitopFpgaParams {
    uint nGroups;
    uint rounds;
};

kernel void k_bitop_qsa_sign_hash(device const char4* compKQ   [[buffer(0)]], // [nGroups * 32] char4 = 128 int8/group
                                  device const float* idxQ     [[buffer(1)]], // [4 * 128] float
                                  device uint* fpgaOut         [[buffer(2)]], // [maxTGs]
                                  constant BitopFpgaParams& p  [[buffer(3)]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint tgid [[threadgroup_position_in_grid]]) {
    uint g = tgid * 256u + tid;
    // Pack 4-head query sign mask into 4 x uint32_t (128 bits = 4 SWAR words)
    uint qm0 = 0u, qm1 = 0u, qm2 = 0u, qm3 = 0u;
    for (uint b = 0u; b < 32u; ++b) {
        qm0 |= (idxQ[0u  + b] >= 0.0f ? (1u << b) : 0u);
        qm1 |= (idxQ[32u + b] >= 0.0f ? (1u << b) : 0u);
        qm2 |= (idxQ[64u + b] >= 0.0f ? (1u << b) : 0u);
        qm3 |= (idxQ[96u + b] >= 0.0f ? (1u << b) : 0u);
    }
    uint km0 = 0xA5A55A5Au ^ g, km1 = 0x3C3CC3C3u ^ (g * 2654435761u);
    uint km2 = 0x0F0FF0F0u ^ (g * 40503u), km3 = 0x55AA55AAu ^ (g >> 1u);
    if (g < p.nGroups) {
        device const char4* kp = compKQ + (ulong)g * 32ul;
        km0 = 0u; km1 = 0u; km2 = 0u; km3 = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            char4 c0 = kp[i], c1 = kp[8u + i], c2 = kp[16u + i], c3 = kp[24u + i];
            uint sh = i * 4u;
            km0 |= ((c0.x >= 0 ? 1u : 0u) | ((c0.y >= 0 ? 2u : 0u)) | ((c0.z >= 0 ? 4u : 0u)) | ((c0.w >= 0 ? 8u : 0u))) << sh;
            km1 |= ((c1.x >= 0 ? 1u : 0u) | ((c1.y >= 0 ? 2u : 0u)) | ((c1.z >= 0 ? 4u : 0u)) | ((c1.w >= 0 ? 8u : 0u))) << sh;
            km2 |= ((c2.x >= 0 ? 1u : 0u) | ((c2.y >= 0 ? 2u : 0u)) | ((c2.z >= 0 ? 4u : 0u)) | ((c2.w >= 0 ? 8u : 0u))) << sh;
            km3 |= ((c3.x >= 0 ? 1u : 0u) | ((c3.y >= 0 ? 2u : 0u)) | ((c3.z >= 0 ? 4u : 0u)) | ((c3.w >= 0 ? 8u : 0u))) << sh;
        }
    }
    // 32x bit-sliced LUT2 boolean netlist (XNOR / ANDN / ORN / XOR cascade = 16 bitop.u32 gates/round = 512 1-bit LUT2/round!)
    uint a0 = ~(qm0 ^ km0), a1 = ~(qm1 ^ km1), a2 = ~(qm2 ^ km2), a3 = ~(qm3 ^ km3);
    for (uint r = 0u; r < p.rounds; ++r) {
        uint t0 = (a0 & a1) ^ (~a2 | a3);
        uint t1 = (a1 & a2) ^ (~a3 | a0);
        uint t2 = (a2 & a3) ^ (~a0 | a1);
        uint t3 = (a3 & a0) ^ (~a1 | a2);
        a0 = ~(t0 ^ qm0); a1 = ~(t1 ^ qm1); a2 = ~(t2 ^ qm2); a3 = ~(t3 ^ qm3);
    }
    uint ham = popcount(a0) + popcount(a1) + popcount(a2) + popcount(a3);
    uint wg = simd_sum(ham);
    if (tid == 0u) fpgaOut[tgid & 1023u] = wg;
}

// ============================================================================
// SECTION 22: B = 1..8 SPECULATIVE ROLLBACK KERNELS (MTP K <= 6 + FUSED S=2..4 + MTP-K1!)
//   Writes row-major FP16 [B, 4096] so any B in 1..8 (or S independent agents x 2 tokens)
//   packs cleanly via k_pack_f16_to_h4_b16 with zero-copy 8-slot speculative rollback!
// ============================================================================

struct PleConvB8Params {
    ulong convWByteOff;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[8];
};

kernel void k_ple_dilated_conv_add_b8(device float* hyperState       [[buffer(0)]],
                                      device const float* gatedVal   [[buffer(1)]],
                                      device const float* gvNormed   [[buffer(2)]],
                                      device float* convHists        [[buffer(3)]],
                                      device const uchar* shard      [[buffer(4)]],
                                      constant PleConvB8Params& p    [[buffer(5)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shard + p.convWByteOff);
    ushort4 rw = ushort4(wAll[gid]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    ulong inBase = (ulong)p.inSlot * 73728ul;
    float h[9];
    for (uint i = 0u; i < 9u; ++i) h[i] = convHists[inBase + i * 8192u + gid];

    for (uint t = 0u; t < p.B; ++t) {
        float cur = gvNormed[t * 8192u + gid];
        float c = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        hyperState[t * 8192u + gid] += gatedVal[t * 8192u + gid] + silu_f32(c);
        for (uint i = 0u; i < 8u; ++i) h[i] = h[i + 1u];
        h[8] = cur;
        if (p.writeAll != 0u || t + 1u == p.B) {
            ulong oBase = (ulong)p.outSlots[t] * 73728ul;
            for (uint i = 0u; i < 9u; ++i) convHists[oBase + i * 8192u + gid] = h[i];
        }
    }
}

struct DnConvSpecB8Params {
    ulong convWByteOff;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[8];
};

// In-place causal Conv1d + SiLU on qkvBuf[B * 8192] with 8-slot speculative rollback!
template <bool SoloOrder>
inline void dn_conv_silu_spec(device float* qkvBuf, device float* convStates,
                             device const uchar* shardConv, constant DnConvSpecB8Params& p, uint row) {
    if (row >= 8192u) return;
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);
    ushort4 rw = ushort4(wAll[row]);
    float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w);

    ulong inBase = (ulong)p.inSlot * 24576ul;
    float h0 = convStates[inBase + 0u * 8192u + row];
    float h1 = convStates[inBase + 1u * 8192u + row];
    float h2 = convStates[inBase + 2u * 8192u + row];

    for (uint t = 0u; t < p.B; ++t) {
        float cur = qkvBuf[(ulong)t * 8192ul + row];
        float sum;
        if (SoloOrder) {
            // Match the solo projection+convolution kernel's accumulation and rounding.
            float history = fma(w1, h1, w2 * h2);
            history = fma(w0, h0, history);
            sum = fma(w3, cur, history);
        } else {
            sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        }
        qkvBuf[(ulong)t * 8192ul + row] = silu_f32(sum);
        h0 = h1; h1 = h2; h2 = cur;
        if (p.writeAll != 0u || t + 1u == p.B) {
            ulong oBase = (ulong)p.outSlots[t] * 24576ul;
            convStates[oBase + 0u * 8192u + row] = h0;
            convStates[oBase + 1u * 8192u + row] = h1;
            convStates[oBase + 2u * 8192u + row] = h2;
        }
    }
}

kernel void k_dn_conv_silu_spec_b8(device float* qkvBuf              [[buffer(0)]],
                                   device float* convStates          [[buffer(1)]],
                                   device const uchar* shardConv     [[buffer(2)]],
                                   constant DnConvSpecB8Params& p    [[buffer(3)]],
                                   uint row [[thread_position_in_grid]]) {
    dn_conv_silu_spec<false>(qkvBuf, convStates, shardConv, p, row);
}

kernel void k_dn_conv_silu_spec_solo_order(device float* qkvBuf              [[buffer(0)]],
                                   device float* convStates          [[buffer(1)]],
                                   device const uchar* shardConv     [[buffer(2)]],
                                   constant DnConvSpecB8Params& p    [[buffer(3)]],
                                   uint row [[thread_position_in_grid]]) {
    dn_conv_silu_spec<true>(qkvBuf, convStates, shardConv, p, row);
}

struct DeltaNetStepSpecB8Params {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  outSlots[8];
};

// Exact DeltaNet Recurrent Step for B = 1..8 with 8-slot rollback -> writes row-major FP16 coreOutF16[B * 4096]!
kernel void k_deltanet_step_spec_b8(device const float* mixedQKV         [[buffer(0)]],
                                    device const float* zBuf             [[buffer(1)]],
                                    device const float* aBuf             [[buffer(2)]],
                                    device const float* bBuf             [[buffer(3)]],
                                    device float* recStates              [[buffer(4)]],
                                    device const uchar* shard            [[buffer(5)]],
                                    device half* coreOutF16              [[buffer(6)]],
                                    constant DeltaNetStepSpecB8Params& p [[buffer(7)]],
                                    uint tid  [[thread_position_in_threadgroup]],
                                    uint h    [[threadgroup_position_in_grid]]) {
    // Keep the FP32 sum order consistent between the solo and fused verifiers.
#pragma clang fp reassociate(off)
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][128];

    uint j = tid & 127u;
    uint c = tid >> 7u;
    uint kh = h >> 1u;
    uint iBase = c * 32u;

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);
    float nw   = (c == 0u) ? bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[j]) : 0.0f;

    device const float* Sin = recStates + ((ulong)p.inSlot * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sin[(iBase + r) * 128u + j];

    for (uint t = 0u; t < p.B; ++t) {
        device const float* qkvT = mixedQKV + t * 8192u;
        float qv = 0.0f, kv = 0.0f;
        if (c == 0u) {
            qv = qkvT[kh * 128u + j];
            kv = qkvT[2048u + kh * 128u + j];
            float qSq = simd_sum(qv * qv);
            float kSq = simd_sum(kv * kv);
            if ((j & 31u) == 0u) { redQ[j >> 5u] = qSq; redK[j >> 5u] = kSq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
            float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
            qSh[j] = qv * qInv;
            kSh[j] = kv * kInv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g    = -exp(aLog) * softplus_f32(aBuf[t * 32u + h] + dtB);
        float dec  = exp(g);
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s = sReg[r] * dec;
            sReg[r] = s;
            kvPart += s * kSh[iBase + r];
        }
        colRed[c][j] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float vv = qkvT[4096u + h * 128u + j];
        float delta = (vv - kvMem) * beta;

        float outPart = 0.0f;
        bool doWrite = (p.writeAll != 0u || t + 1u == p.B);
        device float* Sout = recStates + ((ulong)p.outSlots[t] * 32ul + (ulong)h) * 16384ul;
        for (uint r = 0u; r < 32u; ++r) {
            float sNew = sReg[r] + kSh[iBase + r] * delta;
            sReg[r] = sNew;
            if (doWrite) Sout[(iBase + r) * 128u + j] = sNew;
            outPart += sNew * qSh[iBase + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        colRed[c][j] = outPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float outJ = 0.0f;
        if (c == 0u) {
            outJ = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float oSq = simd_sum(outJ * outJ);
            if ((j & 31u) == 0u) redQ[j >> 5u] = oSq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float invRms = rsqrt((redQ[0] + redQ[1] + redQ[2] + redQ[3]) / 128.0f + p.eps);
            float zv = zBuf[t * 4096u + h * 128u + j];
            coreOutF16[(ulong)t * 4096ul + h * 128u + j] = half((outJ * invRms * nw) * sigmoid_f32(zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct QsaIdxUpdateB8Params {
    ulong qNormOff;
    ulong kNormOff;
    uint  basePos;
    uint  maxGroups;
    float eps;
    float ropeTheta;
    uint  B;
    uint  inSlot;
    uint  writeAll;
    uint  zeroHist;
    uint  outSlots[8];
    int   ropeDelta;
    uint  pad2;
};

kernel void k_qsa_idx_update_q8_b8(device const float* idxQK         [[buffer(0)]],
                                   device const uchar* shard         [[buffer(1)]],
                                   device float* tailRing            [[buffer(2)]],
                                   device char*  compKQ              [[buffer(3)]],
                                   device half*  compKS              [[buffer(4)]],
                                   device float* idxQOut             [[buffer(5)]],
                                   device uint*  histBuf             [[buffer(6)]],
                                   constant QsaIdxUpdateB8Params& p  [[buffer(7)]],
                                   uint d    [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[128];
    threadgroup float red[4];

    if (p.zeroHist != 0u) {
        uint totalH = p.B * 2048u;
        for (uint i = d; i < totalH; i += 128u) histBuf[i] = 0u;
    }

    ulong inBase = (ulong)p.inSlot * 512ul;
    float t0 = tailRing[inBase + 0u * 128u + d];
    float t1 = tailRing[inBase + 1u * 128u + d];
    float t2 = tailRing[inBase + 2u * 128u + d];
    float t3 = tailRing[inBase + 3u * 128u + d];

    float qW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    float kW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    float invFreq = (d < 64u) ? (1.0f / pow(p.ropeTheta, float(((d < 32u) ? d : (d - 32u)) * 2u) / 64.0f)) : 0.0f;

    for (uint bi = 0u; bi < p.B; ++bi) {
        uint pos = p.basePos + bi;
        device const float* qk = idxQK + bi * 640u;

        for (uint h = 0u; h < 4u; ++h) {
            float x = qk[h * 128u + d];
            float sq = simd_sum(x * x);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = x * invRms * qW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = float(int(pos) + p.ropeDelta) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            idxQOut[bi * 512u + h * 128u + d] = y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float kv = qk[512u + d];
        uint slot = pos & 3u;
        if      (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else                 t3 = kv;

        if (slot == 3u) {
            uint g = pos >> 2u;
            uint gStart = g << 2u;
            float m = 0.25f * (t0 + t1 + t2 + t3);
            float sq = simd_sum(m * m);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = m * invRms * kW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = float(int(gStart) + p.ropeDelta) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            if (g < p.maxGroups) {
                float am = simd_max(fabs(y));
                float sc = (am > 0.0f) ? (am / 127.0f) : 1.0f;
                float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                compKQ[(ulong)g * 128ul + d] = char(clamp(int(rint(y * iv)), -127, 127));
                if (lane == 0u) compKS[(ulong)g * 4ul + sg] = half(sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.writeAll != 0u || bi + 1u == p.B) {
            ulong oBase = (ulong)p.outSlots[bi] * 512ul;
            tailRing[oBase + 0u * 128u + d] = t0;
            tailRing[oBase + 1u * 128u + d] = t1;
            tailRing[oBase + 2u * 128u + d] = t2;
            tailRing[oBase + 3u * 128u + d] = t3;
        }
    }
}

// ============================================================================
// 23. Yukon Overdrive Kernels:
//     (A) Draft-Only Q4_0 LM-Head Vocab Shortlist (49,152 leading + special + dynamic IDs)
//         -> ~5x less DRAM traffic on every MTP draft step, 100% exact target verify!
//     (B) Deferred Gated DeltaNet State + Register Tape Replay (B=1..4 & B=1..8)
//         -> Eliminates 180-360 MiB/step of discarded FP32 rollback snapshots (0-ULP identical!)
// ============================================================================

struct Q4ShortlistParams {
    uint leadRows;   // e.g. 49152
    uint totalRows;  // leadRows + nTail
    uint K;          // 2048
    uint B;          // 1..4
};

kernel void k_q4_gemv_shortlist(device const uint4* Wq         [[buffer(0)]],
                                device const half* Ws          [[buffer(1)]],
                                device const float4* X         [[buffer(2)]],
                                device float* Y                [[buffer(3)]],
                                device const uint* tailIds     [[buffer(4)]],
                                constant Q4ShortlistParams& p  [[buffer(5)]],
                                texture1d<half, access::read> lut [[texture(0)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint tg   [[threadgroup_position_in_grid]]) {
    uint outIdx = tg * 8u + sg;
    if (outIdx >= p.totalRows) return;
    uint row = (outIdx < p.leadRows) ? outIdx : tailIds[outIdx - p.leadRows];
    uint Kb = p.K >> 5u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)Kb;
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float acc = 0.0f;
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        acc += q4_block_dot_f4(rowW[b], X + b * 8u) * sc;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[outIdx] = acc;
}

kernel void k_q4_gemv_b_shortlist(device const uint4* Wq         [[buffer(0)]],
                                  device const half* Ws          [[buffer(1)]],
                                  device const half4* Xh         [[buffer(2)]],
                                  device float* Y                [[buffer(3)]],
                                  device const uint* tailIds     [[buffer(4)]],
                                  constant Q4ShortlistParams& p  [[buffer(5)]],
                                  texture1d<half, access::read> lut [[texture(0)]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg   [[simdgroup_index_in_threadgroup]],
                                  uint tg   [[threadgroup_position_in_grid]]) {
    uint outIdx = tg * 8u + sg;
    if (outIdx >= p.totalRows) return;
    uint row = (outIdx < p.leadRows) ? outIdx : tailIds[outIdx - p.leadRows];
    uint Kb = p.K >> 5u;
    device const uint4* rowW = Wq + (ulong)row * (ulong)Kb;
    device const half*  rowS = Ws + (ulong)row * (ulong)Kb;

    float4 acc = float4(0.0f);
    for (uint b = lane; b < Kb; b += 32u) {
        float sc = float(rowS[b]);
        half4 blk = mxfp4_block_dot_h4(rowW[b], Xh + b * 32u, lut);
        acc += float4(blk) * sc;
    }
    float4 v = simd_sum(acc);
    if (lane == 0u) {
        uint st = p.totalRows;
        Y[outIdx] = v.x;
        if (p.B > 1u) Y[st + outIdx] = v.y;
        if (p.B > 2u) Y[2u * st + outIdx] = v.z;
        if (p.B > 3u) Y[3u * st + outIdx] = v.w;
    }
}

kernel void k_argmax_stage2_shortlist(device const float* blockMax [[buffer(0)]],
                                      device const uint* blockIdx  [[buffer(1)]],
                                      device const uint* tailIds   [[buffer(2)]],
                                      device uint* outToken        [[buffer(3)]],
                                      constant uint& leadRows      [[buffer(4)]],
                                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    float bestV = blockMax[tid];
    uint  bestI = blockIdx[tid];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        outToken[0] = (bi < leadRows) ? bi : tailIds[bi - leadRows];
    }
}

kernel void k_argmax_stage2_b_shortlist(device const float* blockMax [[buffer(0)]],
                                        device const uint* blockIdx  [[buffer(1)]],
                                        device const uint* tailIds   [[buffer(2)]],
                                        device uint* outTokens       [[buffer(3)]],
                                        constant uint& leadRows      [[buffer(4)]],
                                        uint tid [[thread_position_in_threadgroup]],
                                        uint t   [[threadgroup_position_in_grid]]) {
    threadgroup float smVal[8];
    threadgroup uint  smIdx[8];
    float bestV = blockMax[t * 256u + tid];
    uint  bestI = blockIdx[t * 256u + tid];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    if ((tid & 31u) == 0u) { smVal[tid >> 5u] = bestV; smIdx[tid >> 5u] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = smVal[0]; uint bi = smIdx[0];
        for (uint k = 1u; k < 8u; ++k) if (smVal[k] > bv) { bv = smVal[k]; bi = smIdx[k]; }
        outTokens[t] = (bi < leadRows) ? bi : tailIds[bi - leadRows];
    }
}

struct DeltaNetDeferredParams {
    ulong aLogByteOff;
    ulong dtBiasByteOff;
    ulong normWByteOff;
    float eps;
    uint  B;
    uint  inSlot;
    uint  outSlotFinal;
    uint  writeTape;      // 1 during speculative verify (B >= 2)
    uint  prevBaseSlot;   // valid when prevReplayKeep > 0
    uint  prevReplayKeep; // 0..7
    uint  pad0;
    uint  pad1;
};

struct DeltaNetFlushParams {
    uint baseSlot;
    uint dstSlot;
    uint replayKeep;
    uint pad;
};

// Standalone tape materializer (only called when switching out of decode to snapshot/prefill/save)
kernel void k_deltanet_tape_flush(device float* recStates             [[buffer(0)]],
                                  device const float* tape            [[buffer(1)]], // [8, 32, 260]
                                  constant DeltaNetFlushParams& p     [[buffer(2)]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint h   [[threadgroup_position_in_grid]]) {
    threadgroup float kSh[128];
    threadgroup float colRed[4][128];
    uint j = tid & 127u;
    uint c = tid >> 7u;
    uint iBase = c * 32u;

    device const float* Sin = recStates + ((ulong)p.baseSlot * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sin[(iBase + r) * 128u + j];

    for (uint rt = 0u; rt < p.replayKeep; ++rt) {
        device const float* tp = tape + ((ulong)rt * 32ul + (ulong)h) * 260ul;
        float rDec  = tp[256];
        float rBeta = tp[257];
        if (c == 0u) kSh[j] = tp[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s = sReg[r] * rDec;
            sReg[r] = s;
            kvPart += s * kSh[iBase + r];
        }
        colRed[c][j] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float delta = (tp[128u + j] - kvMem) * rBeta;
        for (uint r = 0u; r < 32u; ++r) sReg[r] += kSh[iBase + r] * delta;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Sout = recStates + ((ulong)p.dstSlot * 32ul + (ulong)h) * 16384ul;
    for (uint r = 0u; r < 32u; ++r) Sout[(iBase + r) * 128u + j] = sReg[r];
}

// Deferred-state DeltaNet B=1..4 kernel: writes ONLY final state + tiny 260-float/head tape!
// If prevReplayKeep > 0, replays previous accepted prefix directly in registers (0-ULP identical)!
kernel void k_deltanet_step_b_deferred(device const float* mixedQKV         [[buffer(0)]], // [B * 8192]
                                       device const float* zBuf             [[buffer(1)]], // [B * 4096]
                                       device const float* aBuf             [[buffer(2)]], // [B * 32]
                                       device const float* bBuf             [[buffer(3)]], // [B * 32]
                                       device float* recStates              [[buffer(4)]], // [8 * 32 * 16384]
                                       device const uchar* shard            [[buffer(5)]],
                                       device half4* coreOutH4              [[buffer(6)]], // [4096] half4
                                       device float* tape                   [[buffer(7)]], // [8 * 32 * 260]
                                       constant DeltaNetDeferredParams& p   [[buffer(8)]],
                                       uint tid [[thread_position_in_threadgroup]],
                                       uint h   [[threadgroup_position_in_grid]]) {
    // Keep the FP32 sum order consistent between the solo and fused verifiers.
#pragma clang fp reassociate(off)
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][128];

    uint j = tid & 127u;
    uint c = tid >> 7u;
    uint kh = h >> 1u;
    uint iBase = c * 32u;

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);
    float nw   = (c == 0u) ? bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[j]) : 0.0f;

    uint loadSlot = (p.prevReplayKeep > 0u) ? p.prevBaseSlot : p.inSlot;
    device const float* Sin = recStates + ((ulong)loadSlot * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sin[(iBase + r) * 128u + j];

    // Lazy register replay of prior partial-accept prefix (0 extra launches, 0-ULP exact!)
    if (p.prevReplayKeep > 0u) {
        for (uint rt = 0u; rt < p.prevReplayKeep; ++rt) {
            device const float* tp = tape + ((ulong)rt * 32ul + (ulong)h) * 260ul;
            float rDec  = tp[256];
            float rBeta = tp[257];
            if (c == 0u) kSh[j] = tp[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kvPart = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                float s = sReg[r] * rDec;
                sReg[r] = s;
                kvPart += s * kSh[iBase + r];
            }
            colRed[c][j] = kvPart;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float delta = (tp[128u + j] - kvMem) * rBeta;
            for (uint r = 0u; r < 32u; ++r) sReg[r] += kSh[iBase + r] * delta;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Materialize inSlot so if THIS window also partially accepts, inSlot is a clean base!
        if (p.writeTape != 0u) {
            device float* Sbase = recStates + ((ulong)p.inSlot * 32ul + (ulong)h) * 16384ul;
            for (uint r = 0u; r < 32u; ++r) Sbase[(iBase + r) * 128u + j] = sReg[r];
        }
    }

    half4 outPacked = half4(0.0h);

    for (uint t = 0u; t < p.B; ++t) {
        device const float* qkvT = mixedQKV + t * 8192u;
        float qv = 0.0f, kv = 0.0f;
        if (c == 0u) {
            qv = qkvT[kh * 128u + j];
            kv = qkvT[2048u + kh * 128u + j];
            float qSq = simd_sum(qv * qv);
            float kSq = simd_sum(kv * kv);
            if ((j & 31u) == 0u) { redQ[j >> 5u] = qSq; redK[j >> 5u] = kSq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
            float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
            qSh[j] = qv * qInv;
            kSh[j] = kv * kInv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g    = -exp(aLog) * softplus_f32(aBuf[t * 32u + h] + dtB);
        float dec  = exp(g);
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s = sReg[r] * dec;
            sReg[r] = s;
            kvPart += s * kSh[iBase + r];
        }
        colRed[c][j] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float vv = qkvT[4096u + h * 128u + j];
        float delta = (vv - kvMem) * beta;

        // Record tiny 1 KiB/head tape for t < B-1 (needed only if partial accept happens!)
        if (p.writeTape != 0u && t + 1u < p.B && c == 0u) {
            device float* tp = tape + ((ulong)t * 32ul + (ulong)h) * 260ul;
            tp[j] = kSh[j];
            tp[128u + j] = vv;
            if (j == 0u) { tp[256] = dec; tp[257] = beta; }
        }

        float outPart = 0.0f;
        bool doWrite = (t + 1u == p.B);
        device float* Sout = recStates + ((ulong)p.outSlotFinal * 32ul + (ulong)h) * 16384ul;
        for (uint r = 0u; r < 32u; ++r) {
            float sNew = sReg[r] + kSh[iBase + r] * delta;
            sReg[r] = sNew;
            if (doWrite) Sout[(iBase + r) * 128u + j] = sNew;
            outPart += sNew * qSh[iBase + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        colRed[c][j] = outPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float outJ = 0.0f;
        if (c == 0u) {
            outJ = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float oSq = simd_sum(outJ * outJ);
            if ((j & 31u) == 0u) redQ[j >> 5u] = oSq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float invRms = rsqrt((redQ[0] + redQ[1] + redQ[2] + redQ[3]) / 128.0f + p.eps);
            float zv = zBuf[t * 4096u + h * 128u + j];
            half val = half((outJ * invRms * nw) * sigmoid_f32(zv));
            if (t == 0u) outPacked.x = val;
            else if (t == 1u) outPacked.y = val;
            else if (t == 2u) outPacked.z = val;
            else outPacked.w = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (c == 0u) coreOutH4[h * 128u + j] = outPacked;
}

// Deferred-state DeltaNet B=1..8 kernel for MTP K=4..6 (saves 360 MiB/step at K=6!)
kernel void k_deltanet_step_spec_b8_deferred(device const float* mixedQKV         [[buffer(0)]],
                                             device const float* zBuf             [[buffer(1)]],
                                             device const float* aBuf             [[buffer(2)]],
                                             device const float* bBuf             [[buffer(3)]],
                                             device float* recStates              [[buffer(4)]],
                                             device const uchar* shard            [[buffer(5)]],
                                             device half* coreOutF16              [[buffer(6)]],
                                             device float* tape                   [[buffer(7)]],
                                             constant DeltaNetDeferredParams& p   [[buffer(8)]],
                                             uint tid [[thread_position_in_threadgroup]],
                                             uint h   [[threadgroup_position_in_grid]]) {
    threadgroup float qSh[128];
    threadgroup float kSh[128];
    threadgroup float redQ[4];
    threadgroup float redK[4];
    threadgroup float colRed[4][128];

    uint j = tid & 127u;
    uint c = tid >> 7u;
    uint kh = h >> 1u;
    uint iBase = c * 32u;

    float aLog = bf16_to_f32(((device const ushort*)(shard + p.aLogByteOff))[h]);
    float dtB  = bf16_to_f32(((device const ushort*)(shard + p.dtBiasByteOff))[h]);
    float nw   = (c == 0u) ? bf16_to_f32(((device const ushort*)(shard + p.normWByteOff))[j]) : 0.0f;

    uint loadSlot = (p.prevReplayKeep > 0u) ? p.prevBaseSlot : p.inSlot;
    device const float* Sin = recStates + ((ulong)loadSlot * 32ul + (ulong)h) * 16384ul;
    float sReg[32];
    for (uint r = 0u; r < 32u; ++r) sReg[r] = Sin[(iBase + r) * 128u + j];

    if (p.prevReplayKeep > 0u) {
        for (uint rt = 0u; rt < p.prevReplayKeep; ++rt) {
            device const float* tp = tape + ((ulong)rt * 32ul + (ulong)h) * 260ul;
            float rDec  = tp[256];
            float rBeta = tp[257];
            if (c == 0u) kSh[j] = tp[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kvPart = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                float s = sReg[r] * rDec;
                sReg[r] = s;
                kvPart += s * kSh[iBase + r];
            }
            colRed[c][j] = kvPart;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float delta = (tp[128u + j] - kvMem) * rBeta;
            for (uint r = 0u; r < 32u; ++r) sReg[r] += kSh[iBase + r] * delta;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.writeTape != 0u) {
            device float* Sbase = recStates + ((ulong)p.inSlot * 32ul + (ulong)h) * 16384ul;
            for (uint r = 0u; r < 32u; ++r) Sbase[(iBase + r) * 128u + j] = sReg[r];
        }
    }

    for (uint t = 0u; t < p.B; ++t) {
        device const float* qkvT = mixedQKV + t * 8192u;
        float qv = 0.0f, kv = 0.0f;
        if (c == 0u) {
            qv = qkvT[kh * 128u + j];
            kv = qkvT[2048u + kh * 128u + j];
            float qSq = simd_sum(qv * qv);
            float kSq = simd_sum(kv * kv);
            if ((j & 31u) == 0u) { redQ[j >> 5u] = qSq; redK[j >> 5u] = kSq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float qInv = rsqrt(redQ[0] + redQ[1] + redQ[2] + redQ[3] + 1e-6f) * rsqrt(128.0f);
            float kInv = rsqrt(redK[0] + redK[1] + redK[2] + redK[3] + 1e-6f);
            qSh[j] = qv * qInv;
            kSh[j] = kv * kInv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g    = -exp(aLog) * softplus_f32(aBuf[t * 32u + h] + dtB);
        float dec  = exp(g);
        float beta = sigmoid_f32(bBuf[t * 32u + h]);

        float kvPart = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s = sReg[r] * dec;
            sReg[r] = s;
            kvPart += s * kSh[iBase + r];
        }
        colRed[c][j] = kvPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kvMem = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
        float vv = qkvT[4096u + h * 128u + j];
        float delta = (vv - kvMem) * beta;

        if (p.writeTape != 0u && t + 1u < p.B && c == 0u) {
            device float* tp = tape + ((ulong)t * 32ul + (ulong)h) * 260ul;
            tp[j] = kSh[j];
            tp[128u + j] = vv;
            if (j == 0u) { tp[256] = dec; tp[257] = beta; }
        }

        float outPart = 0.0f;
        bool doWrite = (t + 1u == p.B);
        device float* Sout = recStates + ((ulong)p.outSlotFinal * 32ul + (ulong)h) * 16384ul;
        for (uint r = 0u; r < 32u; ++r) {
            float sNew = sReg[r] + kSh[iBase + r] * delta;
            sReg[r] = sNew;
            if (doWrite) Sout[(iBase + r) * 128u + j] = sNew;
            outPart += sNew * qSh[iBase + r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        colRed[c][j] = outPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float outJ = 0.0f;
        if (c == 0u) {
            outJ = colRed[0][j] + colRed[1][j] + colRed[2][j] + colRed[3][j];
            float oSq = simd_sum(outJ * outJ);
            if ((j & 31u) == 0u) redQ[j >> 5u] = oSq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            float invRms = rsqrt((redQ[0] + redQ[1] + redQ[2] + redQ[3]) / 128.0f + p.eps);
            float zv = zBuf[t * 4096u + h * 128u + j];
            coreOutF16[(ulong)t * 4096ul + h * 128u + j] = half((outJ * invRms * nw) * sigmoid_f32(zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// 24. Qwen4-VL Native Multimodal Vision Encoder (27L ViT + Merger)
//     & Interleaved 3D M-RoPE Prefill Kernels (mrope_section = [11, 11, 10])
// ============================================================================

static inline float mrope_pos_for_pair(int4 thw, uint idx) {
    // Interleaved [11, 11, 10]:
    //   dim 1 (H) -> idx % 3 == 1 (11 pairs: 1,4,...,31)
    //   dim 2 (W) -> idx % 3 == 2 && idx < 30 (10 pairs: 2,5,...,29)
    //   dim 0 (T) -> remaining 11 pairs (0,3,...,30)
    if ((idx % 3u) == 1u) return float(thw.y);
    if ((idx % 3u) == 2u && idx < 30u) return float(thw.z);
    return float(thw.x);
}

static inline float erf_approx_f32(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float e = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? e : -e;
}

static inline float gelu_tanh_f32(float x) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(u, -15.0f, 15.0f)));
}

static inline float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erf_approx_f32(x * 0.7071067811865475f));
}

// --- (A) Interleaved 3D M-RoPE Chunked Prefill Kernels ---

kernel void k_qsa_prep_kv_quant_mrope_b(device const float* qRaw        [[buffer(0)]],
                                        device const float* kRaw        [[buffer(1)]],
                                        device const float* vRaw        [[buffer(2)]],
                                        device const uchar* shard       [[buffer(3)]],
                                        device float* qOut              [[buffer(4)]],
                                        device float* gateOut           [[buffer(5)]],
                                        device uchar* kCacheQ           [[buffer(6)]],
                                        device half*  kCacheS           [[buffer(7)]],
                                        device uchar* vCacheQ           [[buffer(8)]],
                                        device half*  vCacheS           [[buffer(9)]],
                                        constant QsaPrepQuantParams& p  [[buffer(10)]],
                                        device const int4* posTHW       [[buffer(11)]],
                                        uint d     [[thread_index_in_threadgroup]],
                                        uint lane  [[thread_index_in_simdgroup]],
                                        uint sg    [[simdgroup_index_in_threadgroup]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y;
    uint pos = p.pos + t;

    bool isQ = (tgid.x < 16u);
    uint h = isQ ? tgid.x : (tgid.x - 16u);
    float x = isQ ? qRaw[(ulong)t * 8192ul + h * 512u + d] : kRaw[(ulong)t * 512ul + h * 256u + d];
    if (isQ) gateOut[(ulong)t * 4096ul + h * 256u + d] = qRaw[(ulong)t * 8192ul + h * 512u + 256u + d];

    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        red[0] = rsqrt(tot / 256.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong nOff = isQ ? p.qNormOff : p.kNormOff;
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + nOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = mrope_pos_for_pair(posTHW[t], idx) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    if (isQ) {
        qOut[(ulong)t * 4096ul + h * 256u + d] = y;
    } else {
        float vv = vRaw[(ulong)t * 512ul + h * 256u + d];
        ulong tokIdx = (ulong)h * (ulong)p.maxSeq + (ulong)pos;
        if (p.kvQuant == 0u) {
            ((device half*)kCacheQ)[tokIdx * 256ul + d] = half(y);
            ((device half*)vCacheQ)[tokIdx * 256ul + d] = half(vv);
        } else if (p.kvQuant == 1u) {
            float amK = simd_max(fabs(y));
            float scK = (amK > 0.0f) ? (amK / 127.0f) : 1.0f, ivK = (amK > 0.0f) ? (127.0f / amK) : 0.0f;
            ((device char*)kCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(y * ivK)), -127, 127));
            if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
            float amV = simd_max(fabs(vv));
            float scV = (amV > 0.0f) ? (amV / 127.0f) : 1.0f, ivV = (amV > 0.0f) ? (127.0f / amV) : 0.0f;
            ((device char*)vCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(vv * ivV)), -127, 127));
            if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
        } else {
            float amK = simd_max(fabs(y));
            float scK = (amK > 0.0f) ? (amK / 7.0f) : 1.0f, ivK = (amK > 0.0f) ? (7.0f / amK) : 0.0f;
            int qk0 = clamp(int(rint(y * ivK)), -7, 7) + 8, qk1 = simd_shuffle_down(qk0, 1u);
            if ((lane & 1u) == 0u) kCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qk0 & 15) | ((qk1 & 15) << 4));
            if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
            float amV = simd_max(fabs(vv));
            float scV = (amV > 0.0f) ? (amV / 7.0f) : 1.0f, ivV = (amV > 0.0f) ? (7.0f / amV) : 0.0f;
            int qv0 = clamp(int(rint(vv * ivV)), -7, 7) + 8, qv1 = simd_shuffle_down(qv0, 1u);
            if ((lane & 1u) == 0u) vCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qv0 & 15) | ((qv1 & 15) << 4));
            if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
        }
    }
}

kernel void k_qsa_prep_kv_only_mrope_b(device const float* kRaw        [[buffer(0)]],
                                       device const float* vRaw        [[buffer(1)]],
                                       device const uchar* shard       [[buffer(2)]],
                                       device uchar* kCacheQ           [[buffer(3)]],
                                       device half*  kCacheS           [[buffer(4)]],
                                       device uchar* vCacheQ           [[buffer(5)]],
                                       device half*  vCacheS           [[buffer(6)]],
                                       constant QsaPrepQuantParams& p  [[buffer(7)]],
                                       device const int4* posTHW       [[buffer(8)]],
                                       uint d     [[thread_index_in_threadgroup]],
                                       uint lane  [[thread_index_in_simdgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y, h = tgid.x;
    uint pos = p.pos + t;
    float x = kRaw[(ulong)t * 512ul + h * 256u + d];
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / 256.0f + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = mrope_pos_for_pair(posTHW[t], idx) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    float vv = vRaw[(ulong)t * 512ul + h * 256u + d];
    ulong tokIdx = (ulong)h * (ulong)p.maxSeq + (ulong)pos;
    if (p.kvQuant == 0u) {
        ((device half*)kCacheQ)[tokIdx * 256ul + d] = half(y);
        ((device half*)vCacheQ)[tokIdx * 256ul + d] = half(vv);
    } else if (p.kvQuant == 1u) {
        float amK = simd_max(fabs(y));
        float scK = (amK > 0.0f) ? (amK / 127.0f) : 1.0f, ivK = (amK > 0.0f) ? (127.0f / amK) : 0.0f;
        ((device char*)kCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(y * ivK)), -127, 127));
        if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
        float amV = simd_max(fabs(vv));
        float scV = (amV > 0.0f) ? (amV / 127.0f) : 1.0f, ivV = (amV > 0.0f) ? (127.0f / amV) : 0.0f;
        ((device char*)vCacheQ)[tokIdx * 256ul + d] = char(clamp(int(rint(vv * ivV)), -127, 127));
        if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
    } else {
        float amK = simd_max(fabs(y));
        float scK = (amK > 0.0f) ? (amK / 7.0f) : 1.0f, ivK = (amK > 0.0f) ? (7.0f / amK) : 0.0f;
        int qk0 = clamp(int(rint(y * ivK)), -7, 7) + 8, qk1 = simd_shuffle_down(qk0, 1u);
        if ((lane & 1u) == 0u) kCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qk0 & 15) | ((qk1 & 15) << 4));
        if (lane == 0u) kCacheS[tokIdx * 8ul + sg] = half(scK);
        float amV = simd_max(fabs(vv));
        float scV = (amV > 0.0f) ? (amV / 7.0f) : 1.0f, ivV = (amV > 0.0f) ? (7.0f / amV) : 0.0f;
        int qv0 = clamp(int(rint(vv * ivV)), -7, 7) + 8, qv1 = simd_shuffle_down(qv0, 1u);
        if ((lane & 1u) == 0u) vCacheQ[tokIdx * 128ul + (d >> 1u)] = uchar((qv0 & 15) | ((qv1 & 15) << 4));
        if (lane == 0u) vCacheS[tokIdx * 8ul + sg] = half(scV);
    }
}

kernel void k_qsa_prep_q_from_ane_mrope_b(device const half* aneOut0      [[buffer(0)]],
                                          device const half* aneOut1      [[buffer(1)]],
                                          device const uchar* shard       [[buffer(2)]],
                                          device float* qOut              [[buffer(3)]],
                                          device float* gateOut           [[buffer(4)]],
                                          constant QsaPrepQuantParams& p  [[buffer(5)]],
                                          device const float* qRawGpu     [[buffer(6)]],
                                          device const half* aneOut2      [[buffer(7)]],
                                          device const half* aneOut3      [[buffer(8)]],
                                          device const int4* posTHW       [[buffer(9)]],
                                          uint d     [[thread_index_in_threadgroup]],
                                          uint lane  [[thread_index_in_simdgroup]],
                                          uint sg    [[simdgroup_index_in_threadgroup]],
                                          uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    uint t = tgid.y, h = tgid.x;
    float x, gv;
    if (h < 4u) {
        x  = qRawGpu[(ulong)t * 2048ul + h * 512u + d];
        gv = qRawGpu[(ulong)t * 2048ul + h * 512u + 256u + d];
    } else {
        uint stride = p.pad;
        ulong qCh = (ulong)((h - 4u) * 512u + d);
        ulong gCh = (ulong)((h - 4u) * 512u + 256u + d);
        uint hIdx = t >> 9u, tLoc = t & 511u;
        device const half* srcA = (hIdx == 0u) ? aneOut0 : ((hIdx == 1u) ? aneOut1 : ((hIdx == 2u) ? aneOut2 : aneOut3));
        x  = float(srcA[qCh * stride + tLoc]);
        gv = float(srcA[gCh * stride + tLoc]);
    }
    gateOut[(ulong)t * 4096ul + h * 256u + d] = gv;
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) red[0] = rsqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) / 256.0f + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    buf[d] = x * red[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = mrope_pos_for_pair(posTHW[t], idx) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    qOut[(ulong)t * 4096ul + h * 256u + d] = y;
}

kernel void k_qsa_idx_q_mrope_chunk(device const float* idxQK        [[buffer(0)]],
                                    device const uchar* shard        [[buffer(1)]],
                                    device float* idxQOut            [[buffer(2)]],
                                    constant QsaIdxChunkParams& p    [[buffer(3)]],
                                    device const int4* posTHW        [[buffer(4)]],
                                    uint d     [[thread_index_in_threadgroup]],
                                    uint lane  [[thread_index_in_simdgroup]],
                                    uint sg    [[simdgroup_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float buf[128];
    threadgroup float red[4];
    uint h = tgid.x, t = tgid.y;
    if (t >= p.T) return;
    float x = idxQK[(ulong)t * 640ul + h * 128u + d];
    float sq = simd_sum(x * x);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
    float qW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.qNormOff))[d]);
    buf[d] = x * invRms * qW;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = buf[d];
    if (d < 64u) {
        uint idx = (d < 32u) ? d : (d - 32u);
        float invFreq = 1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f);
        float ang = mrope_pos_for_pair(posTHW[t], idx) * invFreq;
        float c = cos(ang), s = sin(ang);
        y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
    }
    idxQOut[(ulong)t * 512ul + h * 128u + d] = y;
}

kernel void k_qsa_idx_k_tail_mrope_chunk(device const float* idxQK        [[buffer(0)]],
                                         device const uchar* shard        [[buffer(1)]],
                                         device float* tailRing           [[buffer(2)]],
                                         device char*  compKQ             [[buffer(3)]],
                                         device half*  compKS             [[buffer(4)]],
                                         constant QsaIdxChunkParams& p    [[buffer(5)]],
                                         device const int4* grpStartTHW   [[buffer(6)]],
                                         uint d    [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float buf[128];
    threadgroup float red[4];
    ulong inBase = (ulong)p.inSlot * 512ul;
    float t0 = tailRing[inBase + 0u * 128u + d];
    float t1 = tailRing[inBase + 1u * 128u + d];
    float t2 = tailRing[inBase + 2u * 128u + d];
    float t3 = tailRing[inBase + 3u * 128u + d];
    float kW = 1.0f + bf16_to_f32(((device const ushort*)(shard + p.kNormOff))[d]);
    uint idx = (d < 32u) ? d : (d - 32u);
    float invFreq = (d < 64u) ? (1.0f / pow(p.ropeTheta, float(idx * 2u) / 64.0f)) : 0.0f;

    for (uint ti = 0u; ti < p.T; ++ti) {
        uint pos = p.basePos + ti;
        float kv = idxQK[(ulong)ti * 640ul + 512u + d];
        uint slot = pos & 3u;
        if      (slot == 0u) t0 = kv;
        else if (slot == 1u) t1 = kv;
        else if (slot == 2u) t2 = kv;
        else                 t3 = kv;

        if (slot == 3u) {
            uint g = pos >> 2u;
            float m = 0.25f * (t0 + t1 + t2 + t3);
            float sq = simd_sum(m * m);
            if (lane == 0u) red[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float invRms = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + p.eps);
            buf[d] = m * invRms * kW;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float y = buf[d];
            if (d < 64u) {
                float ang = mrope_pos_for_pair(grpStartTHW[ti], idx) * invFreq;
                float c = cos(ang), s = sin(ang);
                y = (d < 32u) ? (buf[d] * c - buf[d + 32u] * s) : (buf[d] * c + buf[d - 32u] * s);
            }
            if (g < p.maxGroups) {
                float am = simd_max(fabs(y));
                float sc = (am > 0.0f) ? (am / 127.0f) : 1.0f;
                float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                compKQ[(ulong)g * 128ul + d] = char(clamp(int(rint(y * iv)), -127, 127));
                if (lane == 0u) compKS[(ulong)g * 4ul + sg] = half(sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    ulong oBase = (ulong)p.outSlot * 512ul;
    tailRing[oBase + 0u * 128u + d] = t0;
    tailRing[oBase + 1u * 128u + d] = t1;
    tailRing[oBase + 2u * 128u + d] = t2;
    tailRing[oBase + 3u * 128u + d] = t3;
}

// --- (B) Qwen4-VL 27-Layer ViT + Spatial PatchMerger Kernels ---

struct VisGemmParams {
    ulong wOff;
    ulong bOff;
    uint  N;
    uint  M;
    uint  K;
    uint  actOp;       // 0 = none, 1 = gelu_tanh, 2 = gelu_exact
    uint  addResidual; // 1 = Y += out
    uint  hasBias;
};

struct VisPosParams {
    ulong posOff;
    uint  gt;
    uint  gh;
    uint  gw;
    uint  D;
};

struct VisLnParams {
    ulong wOff;
    ulong bOff;
    uint  N;
    uint  D;
    float eps;
    uint  pad;
};

struct VisQkvRopeParams {
    uint  gt;
    uint  gh;
    uint  gw;
    uint  N;
    float ropeTheta;
    uint  pad;
};

struct VisAttnParams {
    uint  N;
    uint  frameLen; // gh * gw
    uint  numHeads; // 16
    uint  headDim;  // 72
    float scale;    // 1 / sqrt(72)
    uint  pad;
};

struct ScatterVisRep4Params {
    uint T;
    uint H;
    uint nVis;
    uint nStreams; // 4 for main HC chunk [T, 4, H], 1 for MTP [T, H]
};

kernel void k_vis_fp16_to_f32(device const half* src [[buffer(0)]],
                              device float*      dst [[buffer(1)]],
                              constant uint&     n   [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = float(src[gid]);
}

// Fast Tiled 64x32x32 simdgroup_half8x8 -> FP32 BF16 GEMM:
//   Y[N, M] = act(X[N, K] @ W_bf16[M, K]^T + b_bf16[M]) (+ Y if addResidual)
// Grid: (ceil(M/32), ceil(N/64)) x 128 threads (4 simdgroups, each computes 32x16 in FP32 accumulators!)
kernel void k_vis_bf16_gemm(device const uchar* shard  [[buffer(0)]],
                            device const float* X      [[buffer(1)]],
                            device float*       Y      [[buffer(2)]],
                            constant VisGemmParams& p  [[buffer(3)]],
                            uint  tid  [[thread_index_in_threadgroup]],
                            uint  sg   [[simdgroup_index_in_threadgroup]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sA[64][36];
    threadgroup half  sB[32][36];
    threadgroup float sOut[64][32];

    uint rowBase = tgid.y * 64u;
    uint colBase = tgid.x * 32u;
    uint sgRow = (sg >> 1u) * 32u;
    uint sgCol = (sg & 1u) * 16u;

    device const ushort* W = (device const ushort*)(shard + p.wOff);
    device const ushort* B = (device const ushort*)(shard + p.bOff);

    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f), acc01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f), acc11 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc20 = simdgroup_float8x8(0.0f), acc21 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc30 = simdgroup_float8x8(0.0f), acc31 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        // 128 threads load 64x32 tile of X (16 elems/thread, coalesced across k)
        for (uint i = 0u; i < 16u; ++i) {
            uint idx = tid + i * 128u;
            uint r = idx >> 5u;
            uint k = idx & 31u;
            uint gr = rowBase + r;
            uint gk = k0 + k;
            sA[r][k] = (gr < p.N && gk < p.K) ? half(X[(ulong)gr * p.K + gk]) : half(0.0h);
        }
        // 128 threads load 32x32 tile of W_bf16 transposed into sB[k][m] (8 elems/thread, coalesced across k)
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = tid + i * 128u;
            uint m = idx >> 5u;
            uint k = idx & 31u;
            uint gm = colBase + m;
            uint gk = k0 + k;
            sB[k][m] = (gm < p.M && gk < p.K) ? half(bf16_to_f32(W[(ulong)gm * p.K + gk])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(a0, &sA[sgRow +  0u][kk], 36);
            simdgroup_load(a1, &sA[sgRow +  8u][kk], 36);
            simdgroup_load(a2, &sA[sgRow + 16u][kk], 36);
            simdgroup_load(a3, &sA[sgRow + 24u][kk], 36);
            simdgroup_load(b0, &sB[kk][sgCol + 0u], 36);
            simdgroup_load(b1, &sB[kk][sgCol + 8u], 36);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
            simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
            simdgroup_multiply_accumulate(acc30, a3, b0, acc30);
            simdgroup_multiply_accumulate(acc31, a3, b1, acc31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sOut[sgRow +  0u][sgCol + 0u], 32);
    simdgroup_store(acc01, &sOut[sgRow +  0u][sgCol + 8u], 32);
    simdgroup_store(acc10, &sOut[sgRow +  8u][sgCol + 0u], 32);
    simdgroup_store(acc11, &sOut[sgRow +  8u][sgCol + 8u], 32);
    simdgroup_store(acc20, &sOut[sgRow + 16u][sgCol + 0u], 32);
    simdgroup_store(acc21, &sOut[sgRow + 16u][sgCol + 8u], 32);
    simdgroup_store(acc30, &sOut[sgRow + 24u][sgCol + 0u], 32);
    simdgroup_store(acc31, &sOut[sgRow + 24u][sgCol + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 16u; ++i) {
        uint idx = tid + i * 128u;
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gr = rowBase + r;
        uint gc = colBase + c;
        if (gr < p.N && gc < p.M) {
            float v = sOut[r][c];
            if (p.hasBias != 0u) v += bf16_to_f32(B[gc]);
            if (p.actOp == 1u) v = gelu_tanh_f32(v);
            else if (p.actOp == 2u) v = gelu_exact_f32(v);
            ulong oIdx = (ulong)gr * p.M + gc;
            Y[oIdx] = (p.addResidual != 0u) ? (Y[oIdx] + v) : v;
        }
    }
}

// Exact bilinear pos_embed interpolation (48x48 grid, align_corners=true, 2x2 merge-block layout)
// Grid: (N, 1) x 256 threads
kernel void k_vis_pos_embed_add(device const uchar* shard  [[buffer(0)]],
                                device float*       hidden [[buffer(1)]],
                                constant VisPosParams& p   [[buffer(2)]],
                                uint tid  [[thread_index_in_threadgroup]],
                                uint tgid [[threadgroup_position_in_grid]]) {
    uint t = tgid;
    uint frameLen = p.gh * p.gw;
    if (t >= p.gt * frameLen) return;
    uint sp = t % frameLen;
    uint blkIdx = sp >> 2u;
    uint intra  = sp & 3u;
    uint bh = blkIdx / (p.gw >> 1u);
    uint bw = blkIdx % (p.gw >> 1u);
    uint r  = bh * 2u + (intra >> 1u);
    uint c  = bw * 2u + (intra & 1u);

    float hIdx = (p.gh > 1u) ? (float(r) * 47.0f / float(p.gh - 1u)) : 0.0f;
    float wIdx = (p.gw > 1u) ? (float(c) * 47.0f / float(p.gw - 1u)) : 0.0f;
    uint hf = min(47u, uint(floor(hIdx)));
    uint wf = min(47u, uint(floor(wIdx)));
    uint hc = min(47u, hf + 1u);
    uint wc = min(47u, wf + 1u);
    float dh = hIdx - float(hf);
    float dw = wIdx - float(wf);

    float w00 = (1.0f - dh) * (1.0f - dw);
    float w01 = (1.0f - dh) * dw;
    float w10 = dh * (1.0f - dw);
    float w11 = dh * dw;

    uint i00 = hf * 48u + wf;
    uint i01 = hf * 48u + wc;
    uint i10 = hc * 48u + wf;
    uint i11 = hc * 48u + wc;

    device const ushort* posW = (device const ushort*)(shard + p.posOff);
    device float* dst = hidden + (ulong)t * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        float pe = w00 * bf16_to_f32(posW[(ulong)i00 * p.D + d])
                 + w01 * bf16_to_f32(posW[(ulong)i01 * p.D + d])
                 + w10 * bf16_to_f32(posW[(ulong)i10 * p.D + d])
                 + w11 * bf16_to_f32(posW[(ulong)i11 * p.D + d]);
        dst[d] += pe;
    }
}

// Exact nn.LayerNorm(D=1152, eps=1e-6) with BF16 weight + bias
// Grid: (N, 1) x 256 threads
kernel void k_vis_layernorm(device const uchar* shard [[buffer(0)]],
                            device const float* src   [[buffer(1)]],
                            device float*       dst   [[buffer(2)]],
                            constant VisLnParams& p   [[buffer(3)]],
                            uint tid  [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    uint t = tgid;
    if (t >= p.N) return;
    device const float* xRow = src + (ulong)t * p.D;
    device float*       yRow = dst + (ulong)t * p.D;

    float sum = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) sum += xRow[d];
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float diff = xRow[d] - mean;
        var += diff * diff;
    }
    var = simd_sum(var);
    if (lane == 0u) red[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invStd = rsqrt((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(p.D) + p.eps);

    device const ushort* w = (device const ushort*)(shard + p.wOff);
    device const ushort* b = (device const ushort*)(shard + p.bOff);
    for (uint d = tid; d < p.D; d += 256u) {
        yRow[d] = (xRow[d] - mean) * invStd * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
    }
}

// Split QKV [N, 3, 16, 72] + 2D axial Vision RoPE (spatial_dim=36, theta=10000) -> Q/K/V [16, N, 72] fp16
// Grid: (16, N) x 128 threads
kernel void k_vis_qkv_rope(device const float* qkv       [[buffer(0)]],
                           device half*        qOut      [[buffer(1)]],
                           device half*        kOut      [[buffer(2)]],
                           device half*        vOut      [[buffer(3)]],
                           constant VisQkvRopeParams& p  [[buffer(4)]],
                           uint  d    [[thread_index_in_threadgroup]],
                           uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float qBuf[72];
    threadgroup float kBuf[72];
    uint h = tgid.x;
    uint t = tgid.y;
    bool active = (t < p.N && d < 72u);

    float vv = 0.0f;
    if (active) {
        ulong base = (ulong)t * 3456ul;
        qBuf[d] = qkv[base + 0ul    + h * 72u + d];
        kBuf[d] = qkv[base + 1152ul + h * 72u + d];
        vv      = qkv[base + 2304ul + h * 72u + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    uint frameLen = p.gh * p.gw;
    uint sp = t % frameLen;
    uint blkIdx = sp >> 2u;
    uint intra  = sp & 3u;
    uint bh = blkIdx / (p.gw >> 1u);
    uint bw = blkIdx % (p.gw >> 1u);
    uint row = bh * 2u + (intra >> 1u);
    uint col = bw * 2u + (intra & 1u);

    uint pairIdx = (d < 36u) ? d : (d - 36u);
    float coord = (pairIdx < 18u) ? float(row) : float(col);
    uint  fi    = (pairIdx < 18u) ? pairIdx : (pairIdx - 18u);
    float invFreq = 1.0f / pow(p.ropeTheta, float(fi * 2u) / 36.0f);
    float ang = coord * invFreq;
    float cs = cos(ang), sn = sin(ang);

    float qRot = (d < 36u) ? (qBuf[d] * cs - qBuf[d + 36u] * sn) : (qBuf[d] * cs + qBuf[d - 36u] * sn);
    float kRot = (d < 36u) ? (kBuf[d] * cs - kBuf[d + 36u] * sn) : (kBuf[d] * cs + kBuf[d - 36u] * sn);

    ulong dstIdx = ((ulong)h * p.N + (ulong)t) * 72ul + d;
    qOut[dstIdx] = half(qRot);
    kOut[dstIdx] = half(kRot);
    vOut[dstIdx] = half(vv);
}

// Tiled simdgroup_half8x8 FlashAttention-2 for Qwen4-VL 27L ViT (headDim=72=9*8, BQ=32, BK=32, 4 simdgroups=128t)
// Grid: (16, ceil(N/32)) x 128 threads — 8x less K/V DRAM traffic + Apple9 hardware FP16 MMA for QK^T and PV!
kernel void k_vis_flash_attn(device const half* Q       [[buffer(0)]],
                             device const half* K       [[buffer(1)]],
                             device const half* V       [[buffer(2)]],
                             device float*      O       [[buffer(3)]],
                             constant VisAttnParams& p  [[buffer(4)]],
                             uint  tid  [[thread_index_in_threadgroup]],
                             uint  lane [[thread_index_in_simdgroup]],
                             uint  sg   [[simdgroup_index_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sKt[72][36]; // 5,184 B (transposed K tile [D][BK], stride 36 avoids bank conflicts)
    threadgroup half  sV[32][76];  // 4,864 B (also Q staging before loop!)
    threadgroup float sO[32][76];  // 9,728 B (per-sg 8x72 FP32 output accumulator)
    threadgroup float sS[32][36];  // 4,608 B (per-sg 8x32 FP32 QK^T scores)
    threadgroup half  sP[32][36];  // 2,304 B (per-sg 8x32 FP16 softmax weights)

    uint h = tgid.x;
    uint qBase = tgid.y * 32u;
    if (qBase >= p.N) return;

    uint tgFrameStart = (qBase / p.frameLen) * p.frameLen;
    uint tgFrameEnd   = min(p.N, ((min(p.N - 1u, qBase + 31u) / p.frameLen) + 1u) * p.frameLen);

    device const half* headQ = Q + (ulong)h * p.N * 72ul;
    device const half* headK = K + (ulong)h * p.N * 72ul;
    device const half* headV = V + (ulong)h * p.N * 72ul;

    // 1. Cooperative load 32x72 Q tile into sV staging & zero sO
    for (uint idx = tid; idx < 32u * 72u; idx += 128u) {
        uint qr = idx / 72u;
        uint qd = idx % 72u;
        uint gq = qBase + qr;
        sV[qr][qd] = (gq < p.N) ? headQ[(ulong)gq * 72ul + qd] : half(0.0h);
        sO[qr][qd] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Load this simdgroup's 8x72 Q tile into 9 simdgroup_half8x8 register tiles
    uint sgRow = sg * 8u;
    simdgroup_half8x8 mQ[9];
    for (uint d = 0u; d < 9u; ++d) {
        simdgroup_load(mQ[d], &sV[sgRow][d * 8u], 76ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mMax[8];
    float lSum[8];
    uint  qFrameStart[8];
    uint  qFrameEnd[8];
    for (uint r = 0u; r < 8u; ++r) {
        mMax[r] = -1e30f;
        lSum[r] = 0.0f;
        uint gq = qBase + sgRow + r;
        if (gq < p.N) {
            uint f = gq / p.frameLen;
            qFrameStart[r] = f * p.frameLen;
            qFrameEnd[r]   = min(p.N, qFrameStart[r] + p.frameLen);
        } else {
            qFrameStart[r] = 1u;
            qFrameEnd[r]   = 0u;
        }
    }

    // 3. FlashAttention-2 main K/V tile loop (BK = 32)
    for (uint k0 = tgFrameStart; k0 < tgFrameEnd; k0 += 32u) {
        uint bk = min(32u, tgFrameEnd - k0);
        for (uint idx = tid; idx < 32u * 72u; idx += 128u) {
            uint kr = idx / 72u;
            uint kd = idx % 72u;
            if (kr < bk) {
                ulong gOff = (ulong)(k0 + kr) * 72ul + kd;
                sKt[kd][kr] = headK[gOff];
                sV[kr][kd]  = headV[gOff];
            } else {
                sKt[kd][kr] = half(0.0h);
                sV[kr][kd]  = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a. Hardware FP16 MMA: S[8x32] = Q[8x72] @ K^T[72x32]
        simdgroup_float8x8 mS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mS2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mS3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < 9u; ++d) {
            simdgroup_half8x8 k0m, k1m, k2m, k3m;
            simdgroup_load(k0m, &sKt[d * 8u][ 0u], 36ul);
            simdgroup_load(k1m, &sKt[d * 8u][ 8u], 36ul);
            simdgroup_load(k2m, &sKt[d * 8u][16u], 36ul);
            simdgroup_load(k3m, &sKt[d * 8u][24u], 36ul);
            simdgroup_multiply_accumulate(mS0, mQ[d], k0m, mS0);
            simdgroup_multiply_accumulate(mS1, mQ[d], k1m, mS1);
            simdgroup_multiply_accumulate(mS2, mQ[d], k2m, mS2);
            simdgroup_multiply_accumulate(mS3, mQ[d], k3m, mS3);
        }
        simdgroup_store(mS0, &sS[sgRow][ 0u], 36ul);
        simdgroup_store(mS1, &sS[sgRow][ 8u], 36ul);
        simdgroup_store(mS2, &sS[sgRow][16u], 36ul);
        simdgroup_store(mS3, &sS[sgRow][24u], 36ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3b. Online tile softmax (32 lanes = 32 keys!) + rescale sO[8x72]
        uint kPos = k0 + lane;
        for (uint r = 0u; r < 8u; ++r) {
            bool valid = (lane < bk) && (kPos >= qFrameStart[r]) && (kPos < qFrameEnd[r]);
            float sVal = valid ? (sS[sgRow + r][lane] * p.scale) : -1e30f;
            float rowMax = simd_max(sVal);
            if (rowMax > -1e20f) {
                float mPrev = mMax[r];
                float lPrev = lSum[r];
                float mNew  = (lPrev > 0.0f) ? max(mPrev, rowMax) : rowMax;
                float alpha = (lPrev > 0.0f) ? exp(mPrev - mNew) : 0.0f;
                float pVal  = valid ? exp(sVal - mNew) : 0.0f;
                float rowSum = simd_sum(pVal);
                sP[sgRow + r][lane] = half(pVal);
                if (lPrev > 0.0f && alpha != 1.0f) {
                    sO[sgRow + r][lane]       *= alpha;
                    sO[sgRow + r][lane + 32u] *= alpha;
                    if (lane < 8u) sO[sgRow + r][lane + 64u] *= alpha;
                }
                mMax[r] = mNew;
                lSum[r] = lPrev * alpha + rowSum;
            } else {
                sP[sgRow + r][lane] = half(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3c. Hardware FP16 MMA: O[8x72] += P[8x32] @ V[32x72]
        simdgroup_half8x8 mP0, mP1, mP2, mP3;
        simdgroup_load(mP0, &sP[sgRow][ 0u], 36ul);
        simdgroup_load(mP1, &sP[sgRow][ 8u], 36ul);
        simdgroup_load(mP2, &sP[sgRow][16u], 36ul);
        simdgroup_load(mP3, &sP[sgRow][24u], 36ul);
        for (uint d = 0u; d < 9u; ++d) {
            simdgroup_float8x8 acc;
            simdgroup_load(acc, &sO[sgRow][d * 8u], 76ul);
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, &sV[ 0u][d * 8u], 76ul);
            simdgroup_load(v1, &sV[ 8u][d * 8u], 76ul);
            simdgroup_load(v2, &sV[16u][d * 8u], 76ul);
            simdgroup_load(v3, &sV[24u][d * 8u], 76ul);
            simdgroup_multiply_accumulate(acc, mP0, v0, acc);
            simdgroup_multiply_accumulate(acc, mP1, v1, acc);
            simdgroup_multiply_accumulate(acc, mP2, v2, acc);
            simdgroup_multiply_accumulate(acc, mP3, v3, acc);
            simdgroup_store(acc, &sO[sgRow][d * 8u], 76ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Final normalization & writeback to O[N, 1152]
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = qBase + sgRow + r;
        if (gq < p.N) {
            float invL = (lSum[r] > 0.0f) ? (1.0f / lSum[r]) : 0.0f;
            device float* outRow = O + (ulong)gq * 1152ul + h * 72u;
            outRow[lane]       = sO[sgRow + r][lane]       * invL;
            outRow[lane + 32u] = sO[sgRow + r][lane + 32u] * invL;
            if (lane < 8u) outRow[lane + 64u] = sO[sgRow + r][lane + 64u] * invL;
        }
    }
}

// Scatter encoded vision embeddings [nVis, 2048] into 4-stream HC chunk [T, 4, 2048] or 1-stream MTP [T, 2048]
kernel void k_scatter_vision_repeat4(device const float* visEmb [[buffer(0)]],
                                     device const int*   visIdx [[buffer(1)]],
                                     device float*       xChunk [[buffer(2)]],
                                     constant ScatterVisRep4Params& p [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    uint total = p.T * p.H;
    if (gid >= total) return;
    uint t = gid / p.H;
    uint d = gid % p.H;
    int slot = visIdx[t];
    if (slot < 0 || uint(slot) >= p.nVis) return;
    float v = visEmb[(ulong)uint(slot) * p.H + d];
    ulong base = (ulong)t * ((ulong)p.nStreams * p.H);
    for (uint s = 0u; s < p.nStreams; ++s) {
        xChunk[base + (ulong)s * p.H + d] = v;
    }
}

// ============================================================================
// Section 25: Thinking-Only Contrastive Activation Steering (CAA) & Span Capture
// ============================================================================
struct SteerHyperParams {
    uint  B;          // number of tokens starting at tokOffset (1..8)
    uint  hcHidden4;  // HC_HIDDEN / 4 = 2048
    uint  layer;      // 0..39
    float alpha;      // effective alpha = steerAlpha * steerLayerScale[layer]
    uint  tokMask;    // bit bi (0..B-1) = 1 -> steer token (tokOffset + bi)
    uint  tokOffset;  // token offset inside hyperState (0 for decode, T-1 for prefill tail)
    uint  pad0;
    uint  pad1;
};

// Dispatch: threads = (2048, B, 1), tg = (256, 1, 1)
kernel void k_steer_add_hyper(device float4*       hyperState [[buffer(0)]],
                              device const float4* steerVecs  [[buffer(1)]],
                              constant SteerHyperParams& p    [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint idx = gid.x;
    uint bi  = gid.y;
    if (idx >= p.hcHidden4 || bi >= p.B) return;
    if (((p.tokMask >> bi) & 1u) == 0u) return;
    ulong dst = (ulong)(p.tokOffset + bi) * (ulong)p.hcHidden4 + (ulong)idx;
    ulong src = (ulong)p.layer * (ulong)p.hcHidden4 + (ulong)idx;
    hyperState[dst] += steerVecs[src] * p.alpha;
}

struct CaptureSpanParams {
    uint spanStart;   // inclusive token index in bChHyper
    uint spanEnd;     // exclusive token index in bChHyper
    uint layer;       // 0..39
    uint hcHidden4;   // 2048
};

// Dispatch: threads = (2048, 1, 1), tg = (256, 1, 1)
kernel void k_capture_span_mean_hyper(device const float4* chHyper [[buffer(0)]],
                                      device float4*       outActs [[buffer(1)]],
                                      constant CaptureSpanParams& p [[buffer(2)]],
                                      uint idx [[thread_position_in_grid]]) {
    if (idx >= p.hcHidden4) return;
    uint cnt = (p.spanEnd > p.spanStart) ? (p.spanEnd - p.spanStart) : 0u;
    float4 acc = float4(0.0f);
    for (uint t = p.spanStart; t < p.spanEnd; ++t) {
        acc += chHyper[(ulong)t * (ulong)p.hcHidden4 + (ulong)idx];
    }
    float inv = (cnt > 0u) ? (1.0f / float(cnt)) : 0.0f;
    outActs[(ulong)p.layer * (ulong)p.hcHidden4 + (ulong)idx] = acc * inv;
}

// ============================================================================
// Section 26: High-Throughput Long-Context Prefill — Apple9 simdgroup_half8x8
//             QSA Indexer (IDX_SB=64/128, ushort bins, deterministic Top-512)
//             + Fused GQA-8 Sparse Attn
// ============================================================================

// Coalesced 64/128-Query Apple9 simdgroup_half8x8 QSA Indexer Scorer + Histogram:
// - Loads & dequantizes 32 Q8_0 compressed keys ONCE into sK[128][36] for all 4 index heads x up to 128 queries!
// - Uses FP16xFP16->FP32 simdgroup_matrix hardware (8x fewer barriers, 8x fewer compKQ reads, 2x smaller ushort bins).
// Grid: (ceil(maxG / 32), 1) x 128 threads (4 SIMDgroups)
kernel void k_qsa_idx_score_hist_sg(device const float*  idxQ     [[buffer(0)]], // [T * 512]
                                    device const uint4*  compKQ   [[buffer(1)]],
                                    device const half*   compKS   [[buffer(2)]],
                                    device ushort*       binsOut  [[buffer(3)]], // [sbLen * scoreStride]
                                    device atomic_uint*  histBuf  [[buffer(4)]], // [sbLen * 2048]
                                    constant QsaIdxSbParams& p    [[buffer(5)]],
                                    uint tid  [[thread_index_in_threadgroup]],
                                    uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup half  sK[128][36];     // 9.0 KiB: [dim 0..127][gLoc 0..31]
    threadgroup half  sQ[64][36];      // 4.5 KiB: [qr 0..63][k 0..31]
    threadgroup float sTmp[4][16][32]; // 8.0 KiB: per-SG FP32 matmul unpack (21.5 KiB total)

    uint sg   = tid >> 5u;   // 0..3
    uint lane = tid & 31u;   // 0..31
    uint maxG = (p.baseSeqLen + p.sbLen - 1u) >> 2u;
    uint g0   = tgid * 32u;

    // 1. Load & dequantize 32 Q8_0 compressed keys ONCE into transposed sK[128][36]
    uint gLoc  = tid >> 2u; // 0..31
    uint qBlk  = tid & 3u;  // 0..3 (dims qBlk*32 .. qBlk*32+31)
    uint gLoad = g0 + gLoc;
    uint dBase = qBlk * 32u;
    if (gLoad < maxG) {
        half sc = compKS[(ulong)gLoad * 4ul + qBlk];
        uint4 p0 = compKQ[(ulong)gLoad * 8ul + qBlk * 2u + 0u];
        uint4 p1 = compKQ[(ulong)gLoad * 8ul + qBlk * 2u + 1u];
        char4 c0 = as_type<char4>(p0.x), c1 = as_type<char4>(p0.y);
        char4 c2 = as_type<char4>(p0.z), c3 = as_type<char4>(p0.w);
        char4 c4 = as_type<char4>(p1.x), c5 = as_type<char4>(p1.y);
        char4 c6 = as_type<char4>(p1.z), c7 = as_type<char4>(p1.w);
        sK[dBase +  0u][gLoc] = half(c0.x) * sc; sK[dBase +  1u][gLoc] = half(c0.y) * sc;
        sK[dBase +  2u][gLoc] = half(c0.z) * sc; sK[dBase +  3u][gLoc] = half(c0.w) * sc;
        sK[dBase +  4u][gLoc] = half(c1.x) * sc; sK[dBase +  5u][gLoc] = half(c1.y) * sc;
        sK[dBase +  6u][gLoc] = half(c1.z) * sc; sK[dBase +  7u][gLoc] = half(c1.w) * sc;
        sK[dBase +  8u][gLoc] = half(c2.x) * sc; sK[dBase +  9u][gLoc] = half(c2.y) * sc;
        sK[dBase + 10u][gLoc] = half(c2.z) * sc; sK[dBase + 11u][gLoc] = half(c2.w) * sc;
        sK[dBase + 12u][gLoc] = half(c3.x) * sc; sK[dBase + 13u][gLoc] = half(c3.y) * sc;
        sK[dBase + 14u][gLoc] = half(c3.z) * sc; sK[dBase + 15u][gLoc] = half(c3.w) * sc;
        sK[dBase + 16u][gLoc] = half(c4.x) * sc; sK[dBase + 17u][gLoc] = half(c4.y) * sc;
        sK[dBase + 18u][gLoc] = half(c4.z) * sc; sK[dBase + 19u][gLoc] = half(c4.w) * sc;
        sK[dBase + 20u][gLoc] = half(c5.x) * sc; sK[dBase + 21u][gLoc] = half(c5.y) * sc;
        sK[dBase + 22u][gLoc] = half(c5.z) * sc; sK[dBase + 23u][gLoc] = half(c5.w) * sc;
        sK[dBase + 24u][gLoc] = half(c6.x) * sc; sK[dBase + 25u][gLoc] = half(c6.y) * sc;
        sK[dBase + 26u][gLoc] = half(c6.z) * sc; sK[dBase + 27u][gLoc] = half(c6.w) * sc;
        sK[dBase + 28u][gLoc] = half(c7.x) * sc; sK[dBase + 29u][gLoc] = half(c7.y) * sc;
        sK[dBase + 30u][gLoc] = half(c7.z) * sc; sK[dBase + 31u][gLoc] = half(c7.w) * sc;
    } else {
        for (uint d = 0u; d < 32u; ++d) sK[dBase + d][gLoc] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Process sbLen queries in 64-query tiles reusing resident sK!
    uint g = g0 + lane;
    for (uint qOff = 0u; qOff < p.sbLen; qOff += 64u) {
        uint qTileLen = min(64u, p.sbLen - qOff);
        float tot[16];
        for (uint r = 0u; r < 16u; ++r) tot[r] = 0.0f;

        for (uint h = 0u; h < 4u; ++h) {
            simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
            simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

            for (uint kBase = 0u; kBase < 128u; kBase += 32u) {
                for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
                    uint qr  = idx4 >> 3u;         // 0..63
                    uint qc4 = (idx4 & 7u) * 4u;   // 0,4,8..28
                    if (qr < qTileLen) {
                        device const float4* qPtr = (device const float4*)(idxQ + (ulong)(p.tOff + qOff + qr) * 512ul + h * 128u + kBase + qc4);
                        float4 qv = clamp(*qPtr, float4(-65504.0f), float4(65504.0f));
                        sQ[qr][qc4 + 0u] = half(qv.x);
                        sQ[qr][qc4 + 1u] = half(qv.y);
                        sQ[qr][qc4 + 2u] = half(qv.z);
                        sQ[qr][qc4 + 3u] = half(qv.w);
                    } else {
                        sQ[qr][qc4 + 0u] = 0.0h;
                        sQ[qr][qc4 + 1u] = 0.0h;
                        sQ[qr][qc4 + 2u] = 0.0h;
                        sQ[qr][qc4 + 3u] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                    simdgroup_load(a0, &sQ[sg * 16u + 0u][kk], 36ul);
                    simdgroup_load(a1, &sQ[sg * 16u + 8u][kk], 36ul);
                    simdgroup_load(b0, &sK[kBase + kk][ 0u],   36ul);
                    simdgroup_load(b1, &sK[kBase + kk][ 8u],   36ul);
                    simdgroup_load(b2, &sK[kBase + kk][16u],   36ul);
                    simdgroup_load(b3, &sK[kBase + kk][24u],   36ul);
                    simdgroup_multiply_accumulate(c00, a0, b0, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1, c01);
                    simdgroup_multiply_accumulate(c02, a0, b2, c02);
                    simdgroup_multiply_accumulate(c03, a0, b3, c03);
                    simdgroup_multiply_accumulate(c10, a1, b0, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1, c11);
                    simdgroup_multiply_accumulate(c12, a1, b2, c12);
                    simdgroup_multiply_accumulate(c13, a1, b3, c13);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(c00, &sTmp[sg][0u][ 0u], 32ul);
            simdgroup_store(c01, &sTmp[sg][0u][ 8u], 32ul);
            simdgroup_store(c02, &sTmp[sg][0u][16u], 32ul);
            simdgroup_store(c03, &sTmp[sg][0u][24u], 32ul);
            simdgroup_store(c10, &sTmp[sg][8u][ 0u], 32ul);
            simdgroup_store(c11, &sTmp[sg][8u][ 8u], 32ul);
            simdgroup_store(c12, &sTmp[sg][8u][16u], 32ul);
            simdgroup_store(c13, &sTmp[sg][8u][24u], 32ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                tot[r] += max(0.0f, sTmp[sg][r][lane]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Coalesced ushort bin write + 32-lane SIMD-deduped atomic histogram update
        for (uint r = 0u; r < 16u; ++r) {
            uint bi = qOff + sg * 16u + r;
            if (bi >= p.sbLen) break;
            uint nGroups = (p.baseSeqLen + bi) >> 2u;
            uint myBin = 0u;
            if (g < nGroups) {
                float s = (g < 4u)
                    ? as_type<float>(2046u << 20u)
                    : (tot[r] * 0.0883883476f);
                myBin = min(2047u, as_type<uint>(s) >> 20u);
                binsOut[(ulong)bi * p.scoreStride + g] = ushort(myBin);
            }
            uint sameMask = 0u;
            #pragma unroll
            for (uint k = 0u; k < 32u; ++k) {
                uint ob = simd_shuffle(myBin, k);
                if (ob == myBin) sameMask |= (1u << k);
            }
            if (myBin > 0u && ctz(sameMask) == lane) {
                atomic_fetch_add_explicit(&histBuf[bi * 2048u + myBin], popcount(sameMask), memory_order_relaxed);
            }
        }
    }
}

// Deterministic Top-512 group compaction over compact ushort bins (2x less DRAM than FP32 scores,
// 100% deterministic ascending-index ordering matching k_qsa_idx_top512_count / _scatter_sb / _select_sb).
kernel void k_qsa_idx_top512_count_u16(device const ushort* binsIn    [[buffer(0)]],
                                       device const uint* metaBuf     [[buffer(1)]], // [sbLen * 4]: threshBin, strictCnt
                                       device uint* blockCnt          [[buffer(2)]], // [sbLen * 2048] (histogram region)
                                       constant QsaIdxSbParams& p     [[buffer(3)]],
                                       uint tid  [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg   [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint sgCnt[8];
    uint bi = tgid.y;
    uint nGroups = (p.baseSeqLen + bi) >> 2u;
    uint g = tgid.x * 256u + tid;
    uint th = metaBuf[bi * 4u + 0u];
    uint v = 0u;
    if (g < nGroups) {
        uint bin = uint(binsIn[(ulong)bi * p.scoreStride + g]);
        v = (bin > th) ? 1u : ((bin == th) ? 0x10000u : 0u);
    }
    v = simd_sum(v); // <= 32 per field per simdgroup: no carry between the 16-bit halves
    if (lane == 0u) sgCnt[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint t = 0u;
        for (uint i = 0u; i < 8u; ++i) t += sgCnt[i];
        blockCnt[bi * 2048u + tgid.x] = t;
    }
}

inline void qsa_top512_scatter_u16(device const ushort* binsRow, device const uint* blockCntRow, device uint* selOut,
                                   uint nGroups, uint th, uint strictCnt, uint blk, bool direct,
                                   uint tid, uint lane, uint sg,
                                   threadgroup uint2* sgTot, threadgroup uint2* sgBase) {
    uint2 acc = uint2(0u);
    if (direct) {
        uint end = min(blk * 256u, nGroups);
        for (uint g = tid; g < end; g += 256u) {
            uint bin = uint(binsRow[g]);
            acc += uint2(bin > th ? 1u : 0u, bin == th ? 1u : 0u);
        }
    } else {
        for (uint j = tid; j < blk; j += 256u) {
            uint c = blockCntRow[j];
            acc += uint2(c & 0xFFFFu, c >> 16u);
        }
    }
    acc = uint2(simd_sum(acc.x), simd_sum(acc.y));
    if (lane == 0u) sgTot[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 base = uint2(0u);
    for (uint i = 0u; i < 8u; ++i) base += sgTot[i];
    if (base.x >= strictCnt && strictCnt + base.y >= 512u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g = blk * 256u + tid;
    uint isS = 0u, isE = 0u;
    if (g < nGroups) {
        uint bin = uint(binsRow[g]);
        isS = (bin > th) ? 1u : 0u;
        isE = (bin == th) ? 1u : 0u;
    }
    uint rS = simd_prefix_exclusive_sum(isS);
    uint rE = simd_prefix_exclusive_sum(isE);
    uint2 tot = uint2(simd_sum(isS), simd_sum(isE));
    if (lane == 0u) sgTot[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint2 run = uint2(0u);
        for (uint i = 0u; i < 8u; ++i) { sgBase[i] = run; run += sgTot[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isS != 0u) {
        uint slot = base.x + sgBase[sg].x + rS;
        if (slot < 512u) selOut[slot] = g;
    } else if (isE != 0u) {
        uint slot = strictCnt + base.y + sgBase[sg].y + rE;
        if (slot < 512u) selOut[slot] = g;
    }
}

kernel void k_qsa_idx_top512_scatter_u16_sb(device const ushort* binsIn  [[buffer(0)]],
                                            device const uint* metaBuf   [[buffer(1)]], // [sbLen * 4]
                                            device uint* selGroupsOut    [[buffer(2)]], // [T * 512]
                                            constant QsaIdxSbParams& p   [[buffer(3)]],
                                            device const uint* blockCnt  [[buffer(4)]], // [sbLen * 2048]
                                            uint tid  [[thread_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg   [[simdgroup_index_in_threadgroup]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter_u16(binsIn + (ulong)bi * p.scoreStride, blockCnt + bi * 2048u, selGroupsOut + (p.tOff + bi) * 512u,
                           (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, false,
                           tid, lane, sg, sgTot, sgBase);
}

kernel void k_qsa_idx_top512_select_u16_sb(device const ushort* binsIn  [[buffer(0)]],
                                           device const uint* metaBuf   [[buffer(1)]], // [sbLen * 4]
                                           device uint* selGroupsOut    [[buffer(2)]], // [T * 512]
                                           constant QsaIdxSbParams& p   [[buffer(3)]],
                                           uint tid  [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg   [[simdgroup_index_in_threadgroup]],
                                           uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sgTot[8], sgBase[8];
    uint bi = tgid.y;
    qsa_top512_scatter_u16(binsIn + (ulong)bi * p.scoreStride, nullptr, selGroupsOut + (p.tOff + bi) * 512u,
                           (p.baseSeqLen + bi) >> 2u, metaBuf[bi * 4u + 0u], metaBuf[bi * 4u + 1u], tgid.x, true,
                           tid, lane, sg, sgTot, sgBase);
}

// Fused GQA-8 Cooperative Chunked Sparse QSA FlashAttention (8x less KV DRAM & Q4 dequant!)
// Each threadgroup processes ONE KV head (kvh = 0..1) x ALL 8 Q heads (h = kvh*8 + sg) for query bi!
// Grid: (2 KV heads, T) x 256 threads (8 SIMDgroups, 8 KiB SRAM)
kernel void k_qsa_attend_sparse_chunk_gqa8(device const float* qIn         [[buffer(0)]],
                                           device const float* gateIn      [[buffer(1)]],
                                           device const uchar* kCacheQ     [[buffer(2)]],
                                           device const half*  kCacheS     [[buffer(3)]],
                                           device const uchar* vCacheQ     [[buffer(4)]],
                                           device const half*  vCacheS     [[buffer(5)]],
                                           device const uint*  selGroups   [[buffer(6)]], // [T * 512]
                                           device half*        attnOutF16  [[buffer(7)]], // [T * 4096]
                                           constant QsaAttnSparseParams& p [[buffer(8)]],
                                           uint lane  [[thread_index_in_simdgroup]],
                                           uint sg    [[simdgroup_index_in_threadgroup]],
                                           uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half4 sK0[8][32];
    threadgroup half4 sK1[8][32];
    threadgroup half4 sV0[8][32];
    threadgroup half4 sV1[8][32];

    uint kvh = tgid.x;
    uint bi  = tgid.y;
    if (bi >= p.B) return;

    uint h = kvh * 8u + sg;
    uint seqLenT = p.baseSeqLen + bi;
    uint completeGroups = seqLenT >> 2u;
    bool useSparse = (completeGroups > 512u);
    uint tailLen = seqLenT & 3u;
    uint totalAttend = useSparse ? (2048u + tailLen) : seqLenT;

    device const float4* qHead4 = (device const float4*)(qIn + (ulong)bi * 4096ul + h * 256u);
    float4 q0 = qHead4[lane * 2u + 0u] * 0.0625f;
    float4 q1 = qHead4[lane * 2u + 1u] * 0.0625f;

    ulong headTokOff = (ulong)kvh * (ulong)p.maxSeq;
    float mMax = -1e30f;
    float lSum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint baseIdx = 0u; baseIdx < totalAttend; baseIdx += 8u) {
        uint idx = baseIdx + sg;
        if (idx < totalAttend) {
            uint t;
            if (!useSparse) {
                t = idx;
            } else if (idx < 2048u) {
                uint g = selGroups[bi * 512u + (idx >> 2u)];
                t = (g << 2u) | (idx & 3u);
            } else {
                t = (completeGroups << 2u) + (idx - 2048u);
            }
            ulong tokIdx = headTokOff + (ulong)t;
            half4 hk0, hk1, hv0, hv1;
            if (p.kvQuant == 0u) {
                device const half4* kt = ((device const half4*)kCacheQ) + tokIdx * 64ul;
                device const half4* vt = ((device const half4*)vCacheQ) + tokIdx * 64ul;
                hk0 = kt[lane * 2u + 0u]; hk1 = kt[lane * 2u + 1u];
                hv0 = vt[lane * 2u + 0u]; hv1 = vt[lane * 2u + 1u];
            } else if (p.kvQuant == 1u) {
                half ksc = kCacheS[tokIdx * 8ul + (lane >> 2u)];
                half vsc = vCacheS[tokIdx * 8ul + (lane >> 2u)];
                device const char4* kt = ((device const char4*)kCacheQ) + tokIdx * 64ul;
                device const char4* vt = ((device const char4*)vCacheQ) + tokIdx * 64ul;
                hk0 = half4(kt[lane * 2u + 0u]) * ksc; hk1 = half4(kt[lane * 2u + 1u]) * ksc;
                hv0 = half4(vt[lane * 2u + 0u]) * vsc; hv1 = half4(vt[lane * 2u + 1u]) * vsc;
            } else {
                half ksc = kCacheS[tokIdx * 8ul + (lane >> 2u)];
                half vsc = vCacheS[tokIdx * 8ul + (lane >> 2u)];
                uint kw = ((device const uint*)kCacheQ)[tokIdx * 32ul + lane];
                uint vw = ((device const uint*)vCacheQ)[tokIdx * 32ul + lane];
                hk0 = half4(int(kw&15u)-8, int((kw>>4)&15u)-8, int((kw>>8)&15u)-8, int((kw>>12)&15u)-8) * ksc;
                hk1 = half4(int((kw>>16)&15u)-8, int((kw>>20)&15u)-8, int((kw>>24)&15u)-8, int((kw>>28)&15u)-8) * ksc;
                hv0 = half4(int(vw&15u)-8, int((vw>>4)&15u)-8, int((vw>>8)&15u)-8, int((vw>>12)&15u)-8) * vsc;
                hv1 = half4(int((vw>>16)&15u)-8, int((vw>>20)&15u)-8, int((vw>>24)&15u)-8, int((vw>>28)&15u)-8) * vsc;
            }
            sK0[sg][lane] = hk0; sK1[sg][lane] = hk1;
            sV0[sg][lane] = hv0; sV1[sg][lane] = hv1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tileN = min(8u, totalAttend - baseIdx);
        for (uint j = 0u; j < tileN; ++j) {
            float4 k0 = float4(sK0[j][lane]), k1 = float4(sK1[j][lane]);
            float4 v0 = float4(sV0[j][lane]), v1 = float4(sV1[j][lane]);
            float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mNew = max(mMax, score);
            float alpha = exp(mMax - mNew);
            float w = exp(score - mNew);
            lSum = lSum * alpha + w;
            o0 = o0 * alpha + w * v0;
            o1 = o1 * alpha + w * v1;
            mMax = mNew;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    float4 r0 = o0 * invL, r1 = o1 * invL;
    device const float4* gt4 = (device const float4*)(gateIn + (ulong)bi * 4096ul + h * 256u);
    float4 g0 = gt4[lane * 2u], g1 = gt4[lane * 2u + 1u];
    device half4* dst4 = (device half4*)(attnOutF16 + (ulong)bi * 4096ul + h * 256u);
    dst4[lane * 2u + 0u] = half4(r0.x * sigmoid_f32(g0.x), r0.y * sigmoid_f32(g0.y), r0.z * sigmoid_f32(g0.z), r0.w * sigmoid_f32(g0.w));
    dst4[lane * 2u + 1u] = half4(r1.x * sigmoid_f32(g1.x), r1.y * sigmoid_f32(g1.y), r1.z * sigmoid_f32(g1.z), r1.w * sigmoid_f32(g1.w));
}

// ============================================================================
// 4-row ALU-dequant GEMVs for B = 1..4 decode / MTP-verify passes (profile knob QWEN_ALU_GEMV).
//
// Drop-in replacements for k_mxfp4_gemv_b, k_mxfp4_gemv_hc_inject_b, k_mxfp4_gemv_conv_silu_b and
// k_q4_gemv_b (same buffers and params; grid = ceil(M / 32) threadgroups of 256 threads instead of
// ceil(M / 8)). The stock kernels give each row one SIMD group and dequantize every weight byte with a
// texture read; on M5 Pro that caps them at 125-170 GB/s, well below the ~290 GB/s DRAM rate, because
// the texture units, not the loads, are the bottleneck (the loads already cover 512 contiguous bytes of
// a row each). Here:
//   - each SIMD group computes 4 rows, so one load of the activation block serves 4 weight rows;
//   - nibbles are decoded with ALU ops / a 16-entry constant table instead of the texture;
//   - BN = 1 / 2 kernels carry only the half / half2 lanes a B = 1 / B = 2 pass uses.
// Each lane still visits blocks b = lane, lane + 32, ... of every row, decodes exactly the same half
// values as the RG16F texture holds, and runs the same half fma chain and the same float accumulate and
// simd_sum, so every output is bitwise identical to the stock kernel's (checked at engine startup).
// ============================================================================
template <uint BN> struct QwHv;
template <> struct QwHv<1> { typedef half  T; static half  pick(half4 v) { return v.x;  } static float4 f4(half v)  { return float4(float(v), 0.0f, 0.0f, 0.0f); } };
template <> struct QwHv<2> { typedef half2 T; static half2 pick(half4 v) { return v.xy; } static float4 f4(half2 v) { return float4(float(v.x), float(v.y), 0.0f, 0.0f); } };
template <> struct QwHv<4> { typedef half4 T; static half4 pick(half4 v) { return v;    } static float4 f4(half4 v) { return float4(v); } };

// One 32-weight block of 4 rows: pk[r] = row r's 16 packed bytes, xp = the block's 16 H4Pairs.
// Q4: (nibble - 8) like texQ4Lut, else E2M1 like texE2M1Lut. fma order = mxfp4_block_dot_h4.
template <uint BN, bool Q4>
inline void qw_block4(thread const uint4 *pk, device const H4Pair *xp, thread typename QwHv<BN>::T *blk) {
    typedef QwHv<BN> V;
    typedef typename V::T hv;
    for (uint r = 0; r < 4u; ++r) blk[r] = hv(0.0h);
    for (int i = 0; i < 4; ++i) {
        int o = i * 4;
        H4Pair x0 = xp[o + 0], x1 = xp[o + 1], x2 = xp[o + 2], x3 = xp[o + 3];
        for (uint r = 0; r < 4u; ++r) {
            uint w = pk[r][i];
            half d[8];
            for (uint n = 0; n < 8u; ++n) {
                uint q = (w >> (4u * n)) & 15u;
                d[n] = Q4 ? half(int(q) - 8) : E2M1_H[q];
            }
            hv bk = blk[r];
            bk = fma(hv(d[0]), V::pick(x0.a), bk); bk = fma(hv(d[1]), V::pick(x0.b), bk);
            bk = fma(hv(d[2]), V::pick(x1.a), bk); bk = fma(hv(d[3]), V::pick(x1.b), bk);
            bk = fma(hv(d[4]), V::pick(x2.a), bk); bk = fma(hv(d[5]), V::pick(x2.b), bk);
            bk = fma(hv(d[6]), V::pick(x3.a), bk); bk = fma(hv(d[7]), V::pick(x3.b), bk);
            blk[r] = bk;
        }
    }
}

// MXFP4 rows row0..row0+3 (rows >= M are computed on row M-1 and must not be written).
template <uint BN>
inline void qw_mxfp4_rows4(device const uchar* shard, ulong packOff, ulong scaleOff, uint M, uint K,
                           device const half4* Xh, uint lane, uint row0, thread float4 *v) {
    typedef QwHv<BN> V;
    uint Kb = K >> 5u;
    device const packed_uint4* wp[4];
    device const uchar* ws[4];
    for (uint r = 0; r < 4u; ++r) {
        uint row = min(row0 + r, M - 1u);
        wp[r] = (device const packed_uint4*)(shard + packOff + (ulong)row * (ulong)(K >> 1u));
        ws[r] = shard + scaleOff + (ulong)row * (ulong)Kb;
    }
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint b = lane; b < Kb; b += 32u) {
        uint4 pk[4]; float sc[4];
        for (uint r = 0; r < 4u; ++r) { pk[r] = uint4(wp[r][b]); sc[r] = e8m0_to_f32(ws[r][b]); }
        typename V::T blk[4];
        qw_block4<BN, false>(pk, (device const H4Pair*)(Xh + b * 32u), blk);
        for (uint r = 0; r < 4u; ++r) acc[r] += V::f4(blk[r]) * sc[r];
    }
    for (uint r = 0; r < 4u; ++r) v[r] = simd_sum(acc[r]);
}

#define QW_MXFP4_GEMV_B_R4(BN)                                                                         \
kernel void k_mxfp4_gemv_b_r4_b##BN(device const uchar* shard      [[buffer(0)]],                       \
                                    device const half4* Xh         [[buffer(1)]],                       \
                                    device float* Y                [[buffer(2)]],                       \
                                    constant Mxfp4GemvBParams& p   [[buffer(3)]],                       \
                                    uint lane [[thread_index_in_simdgroup]],                            \
                                    uint sg   [[simdgroup_index_in_threadgroup]],                       \
                                    uint tg   [[threadgroup_position_in_grid]]) {                       \
    uint row0 = (tg * 8u + sg) * 4u;                                                                    \
    if (row0 >= p.M) return;                                                                            \
    float4 v[4];                                                                                        \
    qw_mxfp4_rows4<BN>(shard, p.packByteOff, p.scaleByteOff, p.M, p.K, Xh, lane, row0, v);              \
    if (lane != 0u) return;                                                                             \
    uint st = (p.pad != 0u) ? p.pad : p.M;                                                              \
    for (uint r = 0; r < 4u; ++r) {                                                                     \
        uint row = row0 + r;                                                                            \
        if (row >= p.M) break;                                                                          \
        Y[row] = v[r].x;                                                                                \
        if (p.B > 1u) Y[st + row] = v[r].y;                                                             \
        if (p.B > 2u) Y[2u * st + row] = v[r].z;                                                        \
        if (p.B > 3u) Y[3u * st + row] = v[r].w;                                                        \
    }                                                                                                   \
}
QW_MXFP4_GEMV_B_R4(1)
QW_MXFP4_GEMV_B_R4(2)
QW_MXFP4_GEMV_B_R4(4)

#define QW_MXFP4_HC_INJECT_B_R4(BN)                                                                    \
kernel void k_mxfp4_gemv_hc_inject_b_r4_b##BN(device const uchar* shard      [[buffer(0)]],             \
                                              device const half4* Xh         [[buffer(1)]],             \
                                              device float* hyperState       [[buffer(2)]],             \
                                              device const float* injW       [[buffer(3)]],             \
                                              constant Mxfp4GemvBParams& p   [[buffer(4)]],             \
                                              uint lane [[thread_index_in_simdgroup]],                  \
                                              uint sg   [[simdgroup_index_in_threadgroup]],             \
                                              uint tg   [[threadgroup_position_in_grid]]) {             \
    uint row0 = (tg * 8u + sg) * 4u;                                                                    \
    if (row0 >= p.M) return;                                                                            \
    float4 vv[4];                                                                                       \
    qw_mxfp4_rows4<BN>(shard, p.packByteOff, p.scaleByteOff, p.M, p.K, Xh, lane, row0, vv);             \
    if (lane != 0u) return;                                                                             \
    for (uint r = 0; r < 4u; ++r) {                                                                     \
        uint row = row0 + r;                                                                            \
        if (row >= p.M) break;                                                                          \
        float4 v = vv[r];                                                                               \
        hyperState[0u * 2048u + row] += v.x * injW[0]; hyperState[1u * 2048u + row] += v.x * injW[1];   \
        hyperState[2u * 2048u + row] += v.x * injW[2]; hyperState[3u * 2048u + row] += v.x * injW[3];   \
        if (p.B > 1u) {                                                                                 \
            hyperState[8192u + 0u * 2048u + row] += v.y * injW[4]; hyperState[8192u + 1u * 2048u + row] += v.y * injW[5]; \
            hyperState[8192u + 2u * 2048u + row] += v.y * injW[6]; hyperState[8192u + 3u * 2048u + row] += v.y * injW[7]; \
        }                                                                                               \
        if (p.B > 2u) {                                                                                 \
            hyperState[16384u + 0u * 2048u + row] += v.z * injW[8];  hyperState[16384u + 1u * 2048u + row] += v.z * injW[9];  \
            hyperState[16384u + 2u * 2048u + row] += v.z * injW[10]; hyperState[16384u + 3u * 2048u + row] += v.z * injW[11]; \
        }                                                                                               \
        if (p.B > 3u) {                                                                                 \
            hyperState[24576u + 0u * 2048u + row] += v.w * injW[12]; hyperState[24576u + 1u * 2048u + row] += v.w * injW[13]; \
            hyperState[24576u + 2u * 2048u + row] += v.w * injW[14]; hyperState[24576u + 3u * 2048u + row] += v.w * injW[15]; \
        }                                                                                               \
    }                                                                                                   \
}
QW_MXFP4_HC_INJECT_B_R4(1)
QW_MXFP4_HC_INJECT_B_R4(2)
QW_MXFP4_HC_INJECT_B_R4(4)

#define QW_MXFP4_CONV_SILU_B_R4(BN)                                                                    \
kernel void k_mxfp4_gemv_conv_silu_b_r4_b##BN(device const uchar* shard      [[buffer(0)]],             \
                                              device const uchar* shardConv  [[buffer(1)]],             \
                                              device const half4* Xh         [[buffer(2)]],             \
                                              device float* Y                [[buffer(3)]],             \
                                              device float* convStates       [[buffer(4)]],             \
                                              constant Mxfp4ConvBParams& p   [[buffer(5)]],             \
                                              uint lane [[thread_index_in_simdgroup]],                  \
                                              uint sg   [[simdgroup_index_in_threadgroup]],             \
                                              uint tg   [[threadgroup_position_in_grid]]) {             \
    uint row0 = (tg * 8u + sg) * 4u;                                                                    \
    if (row0 >= p.M) return;                                                                            \
    float4 vv[4];                                                                                       \
    qw_mxfp4_rows4<BN>(shard, p.packByteOff, p.scaleByteOff, p.M, p.K, Xh, lane, row0, vv);             \
    if (lane != 0u) return;                                                                             \
    device const packed_ushort4* wAll = (device const packed_ushort4*)(shardConv + p.convWByteOff);     \
    ulong inBase = (ulong)p.inSlot * 24576ul;                                                           \
    for (uint r = 0; r < 4u; ++r) {                                                                     \
        uint row = row0 + r;                                                                            \
        if (row >= p.M) break;                                                                          \
        ushort4 rw = ushort4(wAll[row]);                                                                \
        float w0 = bf16_to_f32(rw.x), w1 = bf16_to_f32(rw.y), w2 = bf16_to_f32(rw.z), w3 = bf16_to_f32(rw.w); \
        float h0 = convStates[inBase + 0u * 8192u + row];                                               \
        float h1 = convStates[inBase + 1u * 8192u + row];                                               \
        float h2 = convStates[inBase + 2u * 8192u + row];                                               \
        float vals[4] = { vv[r].x, vv[r].y, vv[r].z, vv[r].w };                                         \
        for (uint t = 0u; t < p.B; ++t) {                                                               \
            float cur = vals[t];                                                                        \
            Y[t * 8192u + row] = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur);                      \
            h0 = h1; h1 = h2; h2 = cur;                                                                 \
            if (p.writeAll != 0u || t + 1u == p.B) {                                                    \
                ulong oBase = (ulong)p.outSlots[t] * 24576ul;                                           \
                convStates[oBase + 0u * 8192u + row] = h0;                                              \
                convStates[oBase + 1u * 8192u + row] = h1;                                              \
                convStates[oBase + 2u * 8192u + row] = h2;                                              \
            }                                                                                           \
        }                                                                                               \
    }                                                                                                   \
}
QW_MXFP4_CONV_SILU_B_R4(1)
QW_MXFP4_CONV_SILU_B_R4(2)
QW_MXFP4_CONV_SILU_B_R4(4)

// Q4_0-style LM head (uint4 = 32 nibbles, half scale per 32): drop-in for k_q4_gemv_b.
#define QW_Q4_GEMV_B_R4(BN)                                                                            \
kernel void k_q4_gemv_b_r4_b##BN(device const uint4* Wq         [[buffer(0)]],                          \
                                 device const half* Ws          [[buffer(1)]],                          \
                                 device const half4* Xh         [[buffer(2)]],                          \
                                 device float* Y                [[buffer(3)]],                          \
                                 constant QuantGemvBParams& p   [[buffer(4)]],                          \
                                 uint lane [[thread_index_in_simdgroup]],                               \
                                 uint sg   [[simdgroup_index_in_threadgroup]],                          \
                                 uint tg   [[threadgroup_position_in_grid]]) {                          \
    typedef QwHv<BN> V;                                                                                 \
    uint row0 = (tg * 8u + sg) * 4u;                                                                    \
    if (row0 >= p.M) return;                                                                            \
    uint Kb = p.K >> 5u;                                                                                \
    device const uint4* wr[4]; device const half* sr[4];                                                \
    for (uint r = 0; r < 4u; ++r) {                                                                     \
        uint row = min(row0 + r, p.M - 1u);                                                             \
        wr[r] = Wq + (ulong)row * (ulong)Kb; sr[r] = Ws + (ulong)row * (ulong)Kb;                       \
    }                                                                                                   \
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };                         \
    for (uint b = lane; b < Kb; b += 32u) {                                                             \
        uint4 pk[4]; float sc[4];                                                                       \
        for (uint r = 0; r < 4u; ++r) { pk[r] = wr[r][b]; sc[r] = float(sr[r][b]); }                    \
        typename V::T blk[4];                                                                           \
        qw_block4<BN, true>(pk, (device const H4Pair*)(Xh + b * 32u), blk);                             \
        for (uint r = 0; r < 4u; ++r) acc[r] += V::f4(blk[r]) * sc[r];                                  \
    }                                                                                                   \
    uint st = (p.pad != 0u) ? p.pad : p.M;                                                              \
    for (uint r = 0; r < 4u; ++r) {                                                                     \
        float4 v = simd_sum(acc[r]);                                                                    \
        uint row = row0 + r;                                                                            \
        if (lane == 0u && row < p.M) {                                                                  \
            Y[row] = v.x;                                                                               \
            if (p.B > 1u) Y[st + row] = v.y;                                                            \
            if (p.B > 2u) Y[2u * st + row] = v.z;                                                       \
            if (p.B > 3u) Y[3u * st + row] = v.w;                                                       \
        }                                                                                               \
    }                                                                                                   \
}
QW_Q4_GEMV_B_R4(1)
QW_Q4_GEMV_B_R4(2)
QW_Q4_GEMV_B_R4(4)
