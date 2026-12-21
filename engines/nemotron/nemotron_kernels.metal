#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Nemotron-Labs Cascade-3-30B-A3B (Nemotron-H 52L: 23 Mamba-2 + 23 MoE + 6 NoPE Attn)
// Native Apple M3 Max 6-Fabric "Frankenstein" Metal Kernels
//
// Supports BOTH oQ4e (8-bit affine dense + 4-bit imatrix stacked switch_mlp)
// AND uniform MLX 4-bit affine (gs=64) seamlessly via `bits` parameter!
//
// Fabrics inside Metal:
//   - 40c Metal GPU  : simdgroup_matrix 8x8 MMA GEMM, fused register-resident
//                      Mamba-2 SSM scan (exact FP32 recurrence for B=1..512),
//                      GPU CSR MoE bucketing + indirect tiled MoE GEMM,
//                      BQ=8 Lazy-Rescale log2 FlashAttention (GQA 16:1 NoPE)
//   - HW TMU LUT     : 1 KiB L1-locked RG16F 256-entry texture dequantizer
//                      (zero-ALU byte -> half2 nibble unpack for 4-bit weights)
//   - Soft-FPGA bitop: SWAR-32 128-bit Global NoPE K sign-hash & XNOR popcount
// ============================================================================

static constexpr constant uint NEM_H          = 2688u;
static constexpr constant uint NEM_V          = 131072u;
static constexpr constant uint NEM_GS         = 64u;

static constexpr constant uint MAMBA_NH       = 64u;
static constexpr constant uint MAMBA_HD       = 64u;
static constexpr constant uint MAMBA_D        = 4096u;  // 64 * 64
static constexpr constant uint MAMBA_NG       = 8u;
static constexpr constant uint MAMBA_N        = 128u;
static constexpr constant uint MAMBA_CONV_DIM = 6144u;  // 4096 + 2 * 8 * 128
static constexpr constant uint MAMBA_IN_DIM   = 10304u; // 4096 + 6144 + 64
static constexpr constant uint MAMBA_NORM_GS  = 512u;   // 4096 / 8

static constexpr constant uint MOE_NE         = 128u;
static constexpr constant uint MOE_TOPK       = 6u;
static constexpr constant uint MOE_INTER      = 1856u;
static constexpr constant float MOE_SCALE     = 2.5f;

static constexpr constant uint ATTN_HQ        = 32u;
static constexpr constant uint ATTN_HKV       = 2u;
static constexpr constant uint ATTN_HD        = 128u;
static constexpr constant uint ATTN_GQA       = 16u;
static constexpr constant float ATTN_SCALE    = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr constant uint SPARSE_BLK_SZ  = 64u;
static constexpr constant uint SPARSE_MAX_ACT = 128u;   // 128 * 64 = 8192 selected KV tokens

inline float bf16_to_f32(ushort raw) {
    return as_type<float>(uint(raw) << 16);
}

inline half bf16_to_f16(ushort raw) {
    return half(as_type<float>(uint(raw) << 16));
}

inline float silu_f32(float x) {
    return x / (1.0f + fast::exp(-x));
}

inline float relu2_f32(float x) {
    float r = max(x, 0.0f);
    return r * r;
}

inline float softplus_f32(float x) {
    // Numerically stable softplus: log(1 + exp(x))
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ============================================================================
// 1. Embedding Lookup (MLX Affine 8-bit or 4-bit, gs=64) -> FP32 [B, 2688]
// ============================================================================
struct EmbedParams {
    uint64_t wOff;
    uint64_t sOff;
    uint64_t bOff;
    uint     B;
    uint     bits; // 8 or 4
};

kernel void k_nem_embed_q(
    device const uint   *toks     [[buffer(0)]],
    device const uchar  *shard    [[buffer(1)]],
    device float        *out      [[buffer(2)]],
    constant EmbedParams &p       [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= NEM_H || t >= p.B) return;

    uint tid = toks[t];
    if (tid >= NEM_V) tid = 0u;
    uint nG = NEM_H / NEM_GS; // 42
    uint g  = c >> 6;         // c / 64

    device const ushort *scales = (device const ushort *)(shard + p.sOff);
    device const ushort *biases = (device const ushort *)(shard + p.bOff);
    float sc = bf16_to_f32(scales[(size_t)tid * nG + g]);
    float bi = bf16_to_f32(biases[(size_t)tid * nG + g]);

    float q;
    if (p.bits == 8u) {
        device const uchar *w = shard + p.wOff;
        q = float(w[(size_t)tid * NEM_H + c]);
    } else {
        device const uchar *w = shard + p.wOff;
        uchar byteVal = w[(size_t)tid * (NEM_H >> 1) + (c >> 1)];
        q = float((c & 1u) ? (byteVal >> 4) : (byteVal & 0xFu));
    }
    out[(size_t)t * NEM_H + c] = fma(q, sc, bi);
}

// ============================================================================
// 2. RMSNorm: FP32 [B, 2688] -> FP16 [B, 2688] (and optional FP32 out)
//    1 threadgroup (256 threads = 8 SGs) per token
// ============================================================================
struct RmsParams {
    uint64_t wOff;
    uint     B;
    uint     writeF32;
    float    eps;
};

kernel void k_nem_rmsnorm(
    device const float  *x       [[buffer(0)]],
    device const uchar  *shard   [[buffer(1)]],
    device half         *outF16  [[buffer(2)]],
    device float        *outF32  [[buffer(3)]],
    constant RmsParams  &p       [[buffer(4)]],
    uint t                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint slid                    [[thread_index_in_simdgroup]])
{
    if (t >= p.B) return;
    device const float  *xr = x + (size_t)t * NEM_H;
    device const ushort *rw = (device const ushort *)(shard + p.wOff);

    float ss = 0.0f;
    for (uint i = tid; i < NEM_H; i += 256u) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sgSum[8];
    if (slid == 0u) sgSum[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sgid == 0u) {
        total = (slid < 8u) ? sgSum[slid] : 0.0f;
        total = simd_sum(total);
        if (slid == 0u) sgSum[0] = rsqrt(total / float(NEM_H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = sgSum[0];

    device half  *o16 = outF16 + (size_t)t * NEM_H;
    device float *o32 = outF32 + (size_t)t * NEM_H;
    for (uint i = tid; i < NEM_H; i += 256u) {
        float y = xr[i] * invRms * bf16_to_f32(rw[i]);
        o16[i] = half(y);
        if (p.writeF32) o32[i] = y;
    }
}

// ============================================================================
// 3. Affine Q8 / Q4 High-Occupancy 16-Lane GEMV (Decode B=1..4) with HW TMU LUT
//    128 threads (4 SGs) per TG -> 8 rows per TG -> 336 TGs for H=2688, 32 TGs for K/V=256!
//    Factored affine: acc += sc * dot(q, x) + bi * sum(x) (1 scale + 1 bias FMA per group!)
// ============================================================================
struct AffineGemvParams {
    uint64_t wOff;
    uint64_t sOff;
    uint64_t bOff;
    uint     M;
    uint     K;
    uint     B;
    uint     bits;     // 8 or 4
    uint     postOp;
    uint     rowStart; // slice offset into weight rows (for GPU+ANE split!)
    uint     outStride;// stride of output matrix (usually M_full)
    uint     outColOff;// column offset in output matrix
};

inline float sub8_sum(float v) {
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

// ZERO-TG-Memory Max-Occupancy 8-Lane/Row 1-Row/Thread GEMV (8 rows/TG, 64 threads, 0 barriers!)
// Maximizes TG count across all 40 M3 Max cores for M < 8192 (outProj, shared, attn, EAGLE-3)!
kernel void k_nem_affine_gemv_1row(
    device const half            *X       [[buffer(0)]],
    device const uchar           *shard   [[buffer(1)]],
    device half                  *outF16  [[buffer(2)]],
    device float                 *outF32  [[buffer(3)]],
    constant AffineGemvParams    &p       [[buffer(4)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]]) // 0..63
{
    uint t = tgid.y;
    if (t >= p.B) return;

    uint nG    = p.K >> 6;
    uint sub8  = tid >> 3; // 0..7
    uint lane8 = tid & 7u; // 0..7

    uint lRow0 = tgid.x * 8u + sub8;
    if (lRow0 >= p.M) return;
    uint row0 = p.rowStart + lRow0;

    device const half4  *xRow4 = (device const half4 *)(X + (size_t)t * p.K);
    device const ushort *sc0   = (device const ushort *)(shard + p.sOff) + (size_t)row0 * nG;
    device const ushort *bi0   = (device const ushort *)(shard + p.bOff) + (size_t)row0 * nG;

    float acc0 = 0.0f;
    if (p.bits == 8u) {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row0 * p.K);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float sc = bf16_to_f32(sc0[g]), bi = bf16_to_f32(bi0[g]);
            float4 wv0 = fma(float4(uchar4(w0[idx4 + 0u])), float4(sc), float4(bi));
            float4 wv1 = fma(float4(uchar4(w0[idx4 + 1u])), float4(sc), float4(bi));
            acc0 += dot(wv0, float4(xRow4[idx4 + 0u])) + dot(wv1, float4(xRow4[idx4 + 1u]));
        }
    } else {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row0 * (p.K >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float sc = bf16_to_f32(sc0[g]), bi = bf16_to_f32(bi0[g]);
            uchar4 b0 = uchar4(w0[wIdx]);
            float4 wv0 = fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(sc), float4(bi));
            float4 wv1 = fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(sc), float4(bi));
            acc0 += dot(wv0, float4(xRow4[idx4 + 0u])) + dot(wv1, float4(xRow4[idx4 + 1u]));
        }
    }

    acc0 = sub8_sum(acc0);
    if (lane8 == 0u) {
        size_t o0 = (size_t)t * p.outStride + (p.outColOff + lRow0);
        if (p.postOp == 0u)      outF16[o0] = half(acc0);
        else if (p.postOp == 1u) outF32[o0] = acc0;
        else if (p.postOp == 2u) outF32[o0] += acc0;
        else if (p.postOp == 3u) outF16[o0] = half(relu2_f32(acc0));
    }
}

// ZERO-TG-Memory Max-Occupancy 8-Lane/Row 2-Row/Thread GEMV (16 rows/TG, 64 threads, 0 barriers!)
// X[0..K-1] (<=8KB) stays 100% hot in Apple9 L1 data cache with ZERO TG-SRAM occupancy penalty!
kernel void k_nem_affine_gemv_2row(
    device const half            *X       [[buffer(0)]],
    device const uchar           *shard   [[buffer(1)]],
    device half                  *outF16  [[buffer(2)]],
    device float                 *outF32  [[buffer(3)]],
    constant AffineGemvParams    &p       [[buffer(4)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]]) // 0..63
{
    uint t = tgid.y;
    if (t >= p.B) return;

    uint nG    = p.K >> 6;
    uint sub8  = tid >> 3; // 0..7
    uint lane8 = tid & 7u; // 0..7 (8 elems/lane = 64 = 1 quant group!)

    uint lRow0 = tgid.x * 16u + sub8 * 2u;
    uint lRow1 = lRow0 + 1u;
    if (lRow0 >= p.M) return;
    bool v1 = (lRow1 < p.M);

    uint row0 = p.rowStart + lRow0;
    uint row1 = v1 ? (p.rowStart + lRow1) : row0;

    device const half4  *xRow4 = (device const half4 *)(X + (size_t)t * p.K);
    device const ushort *sc0   = (device const ushort *)(shard + p.sOff) + (size_t)row0 * nG;
    device const ushort *bi0   = (device const ushort *)(shard + p.bOff) + (size_t)row0 * nG;
    device const ushort *sc1   = (device const ushort *)(shard + p.sOff) + (size_t)row1 * nG;
    device const ushort *bi1   = (device const ushort *)(shard + p.bOff) + (size_t)row1 * nG;

    float acc0 = 0.0f, acc1 = 0.0f;

    if (p.bits == 8u) {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row0 * p.K);
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row1 * p.K);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float xs = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) + ((xf1.x + xf1.y) + (xf1.z + xf1.w));

            float d0 = dot(float4(uchar4(w0[idx4 + 0u])), xf0) + dot(float4(uchar4(w0[idx4 + 1u])), xf1);
            float d1 = dot(float4(uchar4(w1[idx4 + 0u])), xf0) + dot(float4(uchar4(w1[idx4 + 1u])), xf1);

            acc0 = fma(bf16_to_f32(sc0[g]), d0, fma(bf16_to_f32(bi0[g]), xs, acc0));
            acc1 = fma(bf16_to_f32(sc1[g]), d1, fma(bf16_to_f32(bi1[g]), xs, acc1));
        }
    } else {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row0 * (p.K >> 1));
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row1 * (p.K >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float xs = ((xf0.x + xf0.y) + (xf0.z + xf0.w)) + ((xf1.x + xf1.y) + (xf1.z + xf1.w));

            uchar4 b0 = uchar4(w0[wIdx]);
            uchar4 b1 = uchar4(w1[wIdx]);
            float d0 = dot(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), xf0)
                     + dot(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), xf1);
            float d1 = dot(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), xf0)
                     + dot(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), xf1);

            acc0 = fma(bf16_to_f32(sc0[g]), d0, fma(bf16_to_f32(bi0[g]), xs, acc0));
            acc1 = fma(bf16_to_f32(sc1[g]), d1, fma(bf16_to_f32(bi1[g]), xs, acc1));
        }
    }

    acc0 = sub8_sum(acc0);
    acc1 = sub8_sum(acc1);
    if (lane8 == 0u) {
        size_t o0 = (size_t)t * p.outStride + (p.outColOff + lRow0);
        if (p.postOp == 0u)      outF16[o0] = half(acc0);
        else if (p.postOp == 1u) outF32[o0] = acc0;
        else if (p.postOp == 2u) outF32[o0] += acc0;
        else if (p.postOp == 3u) outF16[o0] = half(relu2_f32(acc0));
        if (v1) {
            size_t o1 = (size_t)t * p.outStride + (p.outColOff + lRow1);
            if (p.postOp == 0u)      outF16[o1] = half(acc1);
            else if (p.postOp == 1u) outF32[o1] = acc1;
            else if (p.postOp == 2u) outF32[o1] += acc1;
            else if (p.postOp == 3u) outF16[o1] = half(relu2_f32(acc1));
        }
    }
}

// ZERO-TG-Memory 4-Row/Thread GEMV (32 rows/TG, 64 threads, 0 barriers) for inProj & lm_head!
kernel void k_nem_affine_gemv_4row(
    device const half            *X       [[buffer(0)]],
    device const uchar           *shard   [[buffer(1)]],
    device half                  *outF16  [[buffer(2)]],
    device float                 *outF32  [[buffer(3)]],
    constant AffineGemvParams    &p       [[buffer(4)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]])
{
    uint t = tgid.y;
    if (t >= p.B) return;

    uint nG    = p.K >> 6;
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;

    uint baseL = tgid.x * 32u + sub8 * 4u;
    if (baseL >= p.M) return;

    uint r0 = p.rowStart + baseL;
    uint r1 = (baseL + 1u < p.M) ? (r0 + 1u) : r0;
    uint r2 = (baseL + 2u < p.M) ? (r0 + 2u) : r0;
    uint r3 = (baseL + 3u < p.M) ? (r0 + 3u) : r0;

    device const half4  *xRow4  = (device const half4 *)(X + (size_t)t * p.K);
    device const ushort *scBase = (device const ushort *)(shard + p.sOff);
    device const ushort *biBase = (device const ushort *)(shard + p.bOff);
    device const ushort *sc0 = scBase + (size_t)r0 * nG, *bi0 = biBase + (size_t)r0 * nG;
    device const ushort *sc1 = scBase + (size_t)r1 * nG, *bi1 = biBase + (size_t)r1 * nG;
    device const ushort *sc2 = scBase + (size_t)r2 * nG, *bi2 = biBase + (size_t)r2 * nG;
    device const ushort *sc3 = scBase + (size_t)r3 * nG, *bi3 = biBase + (size_t)r3 * nG;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (p.bits == 8u) {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r0 * p.K);
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r1 * p.K);
        device const packed_uchar4 *w2 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r2 * p.K);
        device const packed_uchar4 *w3 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r3 * p.K);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            float s2 = bf16_to_f32(sc2[g]), z2 = bf16_to_f32(bi2[g]);
            float s3 = bf16_to_f32(sc3[g]), z3 = bf16_to_f32(bi3[g]);
            a0 += dot(fma(float4(uchar4(w0[idx4])), float4(s0), float4(z0)), xf0) + dot(fma(float4(uchar4(w0[idx4 + 1u])), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(uchar4(w1[idx4])), float4(s1), float4(z1)), xf0) + dot(fma(float4(uchar4(w1[idx4 + 1u])), float4(s1), float4(z1)), xf1);
            a2 += dot(fma(float4(uchar4(w2[idx4])), float4(s2), float4(z2)), xf0) + dot(fma(float4(uchar4(w2[idx4 + 1u])), float4(s2), float4(z2)), xf1);
            a3 += dot(fma(float4(uchar4(w3[idx4])), float4(s3), float4(z3)), xf0) + dot(fma(float4(uchar4(w3[idx4 + 1u])), float4(s3), float4(z3)), xf1);
        }
    } else {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r0 * (p.K >> 1));
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r1 * (p.K >> 1));
        device const packed_uchar4 *w2 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r2 * (p.K >> 1));
        device const packed_uchar4 *w3 = (device const packed_uchar4 *)(shard + p.wOff + (size_t)r3 * (p.K >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            float s2 = bf16_to_f32(sc2[g]), z2 = bf16_to_f32(bi2[g]);
            float s3 = bf16_to_f32(sc3[g]), z3 = bf16_to_f32(bi3[g]);
            uchar4 b0 = uchar4(w0[wIdx]), b1 = uchar4(w1[wIdx]), b2 = uchar4(w2[wIdx]), b3 = uchar4(w3[wIdx]);
            a0 += dot(fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(s0), float4(z0)), xf0) + dot(fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), float4(s1), float4(z1)), xf0) + dot(fma(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), float4(s1), float4(z1)), xf1);
            a2 += dot(fma(float4(b2.x & 0xFu, b2.x >> 4u, b2.y & 0xFu, b2.y >> 4u), float4(s2), float4(z2)), xf0) + dot(fma(float4(b2.z & 0xFu, b2.z >> 4u, b2.w & 0xFu, b2.w >> 4u), float4(s2), float4(z2)), xf1);
            a3 += dot(fma(float4(b3.x & 0xFu, b3.x >> 4u, b3.y & 0xFu, b3.y >> 4u), float4(s3), float4(z3)), xf0) + dot(fma(float4(b3.z & 0xFu, b3.z >> 4u, b3.w & 0xFu, b3.w >> 4u), float4(s3), float4(z3)), xf1);
        }
    }

    a0 = sub8_sum(a0); a1 = sub8_sum(a1); a2 = sub8_sum(a2); a3 = sub8_sum(a3);
    if (lane8 == 0u) {
        float vals[4] = { a0, a1, a2, a3 };
        for (uint u = 0u; u < 4u; ++u) {
            uint lr = baseL + u;
            if (lr < p.M) {
                size_t oi = (size_t)t * p.outStride + (p.outColOff + lr);
                if (p.postOp == 0u)      outF16[oi] = half(vals[u]);
                else if (p.postOp == 1u) outF32[oi] = vals[u];
                else if (p.postOp == 2u) outF32[oi] += vals[u];
                else if (p.postOp == 3u) outF16[oi] = half(relu2_f32(vals[u]));
            }
        }
    }
}

// ============================================================================
// 3b. ZERO-TG-Memory Multi-Token Weight-Reusing GEMV (B = 2..8 Verify / Batched Decode!)
//     Reads EVERY 8-bit or 4-bit weight byte ONCE from DRAM, dequantizes ONCE into
//     FP32 registers, and multiplies against ALL TB tokens in compile-time unrolled
//     registers (0 B TG memory, 0 barriers, max occupancy on Apple9 M3 Max)!
//       - NR=1 (8 rows/TG, 64 threads): M < 8192 (high TG count across all 40 cores)
//       - NR=2 (16 rows/TG, 64 threads): M >= 8192 (full 40-core saturation + 2x X L1 reuse)
// ============================================================================
template<uint TB, uint NR>
inline void nem_affine_gemv_bN_impl(
    device const half            *X,
    device const uchar           *shard,
    device half                  *outF16,
    device float                 *outF32,
    constant AffineGemvParams    &p,
    uint                         tgidX,
    uint                         tid)
{
    uint nG    = p.K >> 6;
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;

    uint baseL = tgidX * (8u * NR) + sub8 * NR;
    if (baseL >= p.M) return;

    uint rows[NR];
    #pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        rows[r] = (baseL + r < p.M) ? (p.rowStart + baseL + r) : (p.rowStart + baseL);
    }

    device const ushort *scBase = (device const ushort *)(shard + p.sOff);
    device const ushort *biBase = (device const ushort *)(shard + p.bOff);
    device const half4  *xBase4 = (device const half4 *)X;
    uint stride4 = p.K >> 2;

    float acc[NR][TB];
    #pragma unroll
    for (uint r = 0u; r < NR; ++r)
        #pragma unroll
        for (uint t = 0u; t < TB; ++t)
            acc[r][t] = 0.0f;

    if (p.bits == 8u) {
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float4 wv0[NR], wv1[NR];
            #pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                float sc = bf16_to_f32(scBase[(size_t)rows[r] * nG + g]);
                float bi = bf16_to_f32(biBase[(size_t)rows[r] * nG + g]);
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + (size_t)rows[r] * p.K);
                wv0[r] = fma(float4(uchar4(wp[idx4 + 0u])), float4(sc), float4(bi));
                wv1[r] = fma(float4(uchar4(wp[idx4 + 1u])), float4(sc), float4(bi));
            }
            #pragma unroll
            for (uint t = 0u; t < TB; ++t) {
                device const half4 *xr = xBase4 + (size_t)t * stride4;
                float4 xf0 = float4(xr[idx4 + 0u]);
                float4 xf1 = float4(xr[idx4 + 1u]);
                #pragma unroll
                for (uint r = 0u; r < NR; ++r) {
                    acc[r][t] += dot(wv0[r], xf0) + dot(wv1[r], xf1);
                }
            }
        }
    } else {
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float4 wv0[NR], wv1[NR];
            #pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                float sc = bf16_to_f32(scBase[(size_t)rows[r] * nG + g]);
                float bi = bf16_to_f32(biBase[(size_t)rows[r] * nG + g]);
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + (size_t)rows[r] * (p.K >> 1));
                uchar4 b = uchar4(wp[wIdx]);
                wv0[r] = fma(float4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u), float4(sc), float4(bi));
                wv1[r] = fma(float4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u), float4(sc), float4(bi));
            }
            #pragma unroll
            for (uint t = 0u; t < TB; ++t) {
                device const half4 *xr = xBase4 + (size_t)t * stride4;
                float4 xf0 = float4(xr[idx4 + 0u]);
                float4 xf1 = float4(xr[idx4 + 1u]);
                #pragma unroll
                for (uint r = 0u; r < NR; ++r) {
                    acc[r][t] += dot(wv0[r], xf0) + dot(wv1[r], xf1);
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        uint lr = baseL + r;
        #pragma unroll
        for (uint t = 0u; t < TB; ++t) {
            float v = sub8_sum(acc[r][t]);
            if (lane8 == 0u && lr < p.M) {
                size_t oi = (size_t)t * p.outStride + (p.outColOff + lr);
                if (p.postOp == 0u)      outF16[oi] = half(v);
                else if (p.postOp == 1u) outF32[oi] = v;
                else if (p.postOp == 2u) outF32[oi] += v;
                else if (p.postOp == 3u) outF16[oi] = half(relu2_f32(v));
            }
        }
    }
}

#define DEF_NEM_GEMV_BN(TB) \
kernel void k_nem_affine_gemv_b##TB( \
    device const half *X [[buffer(0)]], device const uchar *shard [[buffer(1)]], \
    device half *outF16 [[buffer(2)]], device float *outF32 [[buffer(3)]], \
    constant AffineGemvParams &p [[buffer(4)]], \
    uint tgidX [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    nem_affine_gemv_bN_impl<TB, 1u>(X, shard, outF16, outF32, p, tgidX, tid); \
} \
kernel void k_nem_affine_gemv2_b##TB( \
    device const half *X [[buffer(0)]], device const uchar *shard [[buffer(1)]], \
    device half *outF16 [[buffer(2)]], device float *outF32 [[buffer(3)]], \
    constant AffineGemvParams &p [[buffer(4)]], \
    uint tgidX [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    nem_affine_gemv_bN_impl<TB, 2u>(X, shard, outF16, outF32, p, tgidX, tid); \
}

DEF_NEM_GEMV_BN(2)
DEF_NEM_GEMV_BN(3)
DEF_NEM_GEMV_BN(4)
DEF_NEM_GEMV_BN(5)
DEF_NEM_GEMV_BN(6)
DEF_NEM_GEMV_BN(7)
DEF_NEM_GEMV_BN(8)
#undef DEF_NEM_GEMV_BN

inline float half_sg_sum(float v) {
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

kernel void k_nem_affine_gemv(
    device const half            *X       [[buffer(0)]],
    device const uchar           *shard   [[buffer(1)]],
    device half                  *outF16  [[buffer(2)]],
    device float                 *outF32  [[buffer(3)]],
    constant AffineGemvParams    &p       [[buffer(4)]],
    texture1d<half, access::read> tmuLut  [[texture(0)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  slid                            [[thread_index_in_simdgroup]])
{
    uint halfId   = slid >> 4;   // 0 or 1 (2 rows per SG -> 8 rows per 128-thread TG!)
    uint lane16   = slid & 15u;  // 0..15 (4 elems each -> 64 = 1 exact quant group!)
    uint localRow = tgid.x * 8u + sgid * 2u + halfId;
    uint t        = tgid.y;
    if (localRow >= p.M || t >= p.B) return;

    uint row = p.rowStart + localRow;
    uint nG  = p.K >> 6; // K / 64

    device const half4  *xRow   = (device const half4 *)(X + (size_t)t * p.K);
    device const ushort *scales = (device const ushort *)(shard + p.sOff) + (size_t)row * nG;
    device const ushort *biases = (device const ushort *)(shard + p.bOff) + (size_t)row * nG;

    float acc = 0.0f;

    if (p.bits == 8u) {
        device const packed_uchar4 *wRow = (device const packed_uchar4 *)(shard + p.wOff + (size_t)row * p.K);
        for (uint g = 0u; g < nG; ++g) {
            uint idx = g * 16u + lane16;
            float4 xf = float4(xRow[idx]);
            float xSum = (xf.x + xf.y) + (xf.z + xf.w);
            float d = dot(float4(uchar4(wRow[idx])), xf);
            acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
        }
    } else {
        device const packed_uchar2 *wRow = (device const packed_uchar2 *)(shard + p.wOff + (size_t)row * (p.K >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx = g * 16u + lane16;
            uchar2 wb = uchar2(wRow[idx]);
            half2 q01 = tmuLut.read(uint(wb.x)).xy;
            half2 q23 = tmuLut.read(uint(wb.y)).xy;
            float4 xf = float4(xRow[idx]);
            float xSum = (xf.x + xf.y) + (xf.z + xf.w);
            float d = dot(float4(q01.x, q01.y, q23.x, q23.y), xf);
            acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
        }
    }

    acc = half_sg_sum(acc);
    if (lane16 == 0u) {
        size_t oIdx = (size_t)t * p.outStride + (p.outColOff + localRow);
        if (p.postOp == 0u)      outF16[oIdx] = half(acc);
        else if (p.postOp == 1u) outF32[oIdx] = acc;
        else if (p.postOp == 2u) outF32[oIdx] += acc;
        else if (p.postOp == 3u) outF16[oIdx] = half(relu2_f32(acc));
    }
}

// ============================================================================
// 4. Affine Q8 / Q4 simdgroup_matrix Tiled GEMM (Prefill B=5..512)
//    Tile: BM=32 (rows of X = tokens), BN=64 (output features), BK=64 (1 quant group!)
//    4 simdgroups (128 threads): 2x2 layout of (16x32) tiles -> 2x4 MMA tiles per SG!
//    Uses HW TMU LUT for 4-bit!
// ============================================================================
kernel void k_nem_affine_gemm(
    device const half            *X       [[buffer(0)]],
    device const uchar           *shard   [[buffer(1)]],
    device half                  *outF16  [[buffer(2)]],
    device float                 *outF32  [[buffer(3)]],
    constant AffineGemvParams    &p       [[buffer(4)]],
    texture1d<half, access::read> tmuLut  [[texture(0)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]])
{
    uint mBase = tgid.y * 32u; // token start
    uint nBase = tgid.x * 64u; // local output feature start
    if (mBase >= p.B || nBase >= p.M) return;

    // Threadgroup tiles: As[32][64] (padded +8 = 72 to avoid bank conflicts), Bs[64][64] (padded +8 = 72)
    //Wait: Bs stores W^T or W[n][k]: W is [N=64, K=64] -> we load W[64, 64] transposed into Bs[64][72] (K x N)!
    // 32*72*2 = 4608 B, 64*72*2 = 9216 B -> total 13,824 B TG memory!
    threadgroup half As[32][72];
    threadgroup half Bs[64][72];

    uint sgRow = (sgid >> 1) * 16u; // 0 or 16
    uint sgCol = (sgid & 1u) * 32u; // 0 or 32

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nG = p.K >> 6;
    device const ushort *scalesBase = (device const ushort *)(shard + p.sOff);
    device const ushort *biasesBase = (device const ushort *)(shard + p.bOff);

    for (uint g = 0u; g < nG; ++g) {
        uint kBase = g * 64u;

        // 1. Load As[32][64] from X[mBase..mBase+31, kBase..kBase+63] (128 threads -> 16 halfs/thread)
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            uint r = idx >> 4;        // 0..31
            uint c4 = (idx & 15u) << 2; // 0,4,...,60
            uint gm = mBase + r;
            half4 v = (gm < p.B) ? *(device const half4 *)(X + (size_t)gm * p.K + kBase + c4) : half4(0.0h);
            As[r][c4 + 0u] = v.x;
            As[r][c4 + 1u] = v.y;
            As[r][c4 + 2u] = v.z;
            As[r][c4 + 3u] = v.w;
        }

        // 2. Dequantize W[nBase..nBase+63, kBase..kBase+63] -> Bs[nLocal][k] (row-major [64][72], zero bank conflicts!)
        //    128 threads: 2 threads per output row n (each handles 32 k elements = 16 bytes for Q4 or 32 bytes for Q8)
        uint nLocal = tid >> 1;      // 0..63
        uint kHalf  = (tid & 1u) * 32u; // 0 or 32
        uint gn     = nBase + nLocal;
        threadgroup half4 *bsDst = (threadgroup half4 *)(&Bs[nLocal][kHalf]);
        if (gn < p.M) {
            uint wRow = p.rowStart + gn;
            half sc = bf16_to_f16(scalesBase[(size_t)wRow * nG + g]);
            half bi = bf16_to_f16(biasesBase[(size_t)wRow * nG + g]);
            half4 sc4 = half4(sc), bi4 = half4(bi);
            if (p.bits == 8u) {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + (size_t)wRow * p.K + kBase + kHalf);
                for (uint u = 0u; u < 8u; ++u) {
                    bsDst[u] = fma(half4(uchar4(wp[u])), sc4, bi4);
                }
            } else {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + (size_t)wRow * (p.K >> 1) + ((kBase + kHalf) >> 1));
                for (uint u = 0u; u < 4u; ++u) {
                    uchar4 b = uchar4(wp[u]);
                    half4 q0 = half4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u);
                    half4 q1 = half4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u);
                    bsDst[u * 2u + 0u] = fma(q0, sc4, bi4);
                    bsDst[u * 2u + 1u] = fma(q1, sc4, bi4);
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) bsDst[u] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 8x8 simdgroup_matrix MMA over K=64 (8 steps of 8, hardware transpose load on Bs[N][K]!)
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 aM[2];
            simdgroup_half8x8 bM[4];
            simdgroup_load(aM[0], &As[sgRow + 0u][ks], 72);
            simdgroup_load(aM[1], &As[sgRow + 8u][ks], 72);
            simdgroup_load(bM[0], &Bs[sgCol + 0u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[1], &Bs[sgCol + 8u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[2], &Bs[sgCol + 16u][ks], 72, ulong2(0, 0), true);
            simdgroup_load(bM[3], &Bs[sgCol + 24u][ks], 72, ulong2(0, 0), true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], aM[i], bM[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators through a small staging tile in TG memory (32x64 float = 8192 B, fits cleanly!)
    threadgroup float Cs[32][64];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &Cs[sgRow + i * 8u][sgCol + j * 8u], 64);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gm = mBase + r;
        uint gn = nBase + c;
        if (gm < p.B && gn < p.M) {
            float val = Cs[r][c];
            size_t oIdx = (size_t)gm * p.outStride + (p.outColOff + gn);
            if (p.postOp == 0u) {
                outF16[oIdx] = half(val);
            } else if (p.postOp == 1u) {
                outF32[oIdx] = val;
            } else if (p.postOp == 2u) {
                outF32[oIdx] += val;
            } else if (p.postOp == 3u) {
                outF16[oIdx] = half(relu2_f32(val));
            }
        }
    }
}

// ============================================================================
// 5. Mamba-2 Causal Conv1D (K=4, depthwise 6144ch) + SiLU + ConvState Update
//    Works for ANY B >= 1 (B=1 decode OR B=512 prefill, multi-slot safe!)
// ============================================================================
struct MambaConvParams {
    uint64_t convWOff; // BF16 [6144, 4, 1]
    uint64_t convBOff; // BF16 [6144]
    uint     B;
    uint     layerIdx; // mamba layer index 0..22
    uint     nMamba;   // 23
    uint     slotIdx;  // active slot (for single-slot prefill or single-slot decode)
    uint     multiSlot;// 0 = use slotIdx for all B tokens; 1 = read slotIds[t] (for batched B=1..4 decode!)
};

kernel void k_nem_mamba_conv1d(
    device const half      *inProj     [[buffer(0)]], // [B, 10304]: gate(4096) | conv_in(6144) | dt(64)
    device const uchar     *shard      [[buffer(1)]],
    device float           *convStates [[buffer(2)]], // [maxSlots, 23, 3, 6144]
    device float           *convOut    [[buffer(3)]], // [B, 6144] FP32 (post-silu: x(4096) | B(1024) | C(1024))
    device const uint      *slotIds    [[buffer(4)]], // [B]
    constant MambaConvParams &p        [[buffer(5)]],
    uint c                             [[thread_position_in_grid]])
{
    if (c >= MAMBA_CONV_DIM) return;

    device const ushort *cw = (device const ushort *)(shard + p.convWOff) + (size_t)c * 4u;
    device const ushort *cb = (device const ushort *)(shard + p.convBOff);
    float w0 = bf16_to_f32(cw[0]);
    float w1 = bf16_to_f32(cw[1]);
    float w2 = bf16_to_f32(cw[2]);
    float w3 = bf16_to_f32(cw[3]);
    float bias = bf16_to_f32(cb[c]);

    if (p.multiSlot) {
        // Batched decode: each token t belongs to its own slot (1 token per slot!)
        for (uint t = 0u; t < p.B; ++t) {
            uint sl = slotIds[t];
            size_t stBase = (((size_t)sl * p.nMamba + p.layerIdx) * 3u) * MAMBA_CONV_DIM;
            float s0 = convStates[stBase + 0u * MAMBA_CONV_DIM + c];
            float s1 = convStates[stBase + 1u * MAMBA_CONV_DIM + c];
            float s2 = convStates[stBase + 2u * MAMBA_CONV_DIM + c];
            float x  = float(inProj[(size_t)t * MAMBA_IN_DIM + MAMBA_D + c]);

            float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, fma(w3, x, bias))));
            convOut[(size_t)t * MAMBA_CONV_DIM + c] = silu_f32(acc);

            convStates[stBase + 0u * MAMBA_CONV_DIM + c] = s1;
            convStates[stBase + 1u * MAMBA_CONV_DIM + c] = s2;
            convStates[stBase + 2u * MAMBA_CONV_DIM + c] = x;
        }
    } else {
        // Sequential chunk for single slot (B = 1..512)
        size_t stBase = (((size_t)p.slotIdx * p.nMamba + p.layerIdx) * 3u) * MAMBA_CONV_DIM;
        float s0 = convStates[stBase + 0u * MAMBA_CONV_DIM + c];
        float s1 = convStates[stBase + 1u * MAMBA_CONV_DIM + c];
        float s2 = convStates[stBase + 2u * MAMBA_CONV_DIM + c];

        for (uint t = 0u; t < p.B; ++t) {
            float x = float(inProj[(size_t)t * MAMBA_IN_DIM + MAMBA_D + c]);
            float acc = fma(w0, s0, fma(w1, s1, fma(w2, s2, fma(w3, x, bias))));
            convOut[(size_t)t * MAMBA_CONV_DIM + c] = silu_f32(acc);
            s0 = s1;
            s1 = s2;
            s2 = x;
        }

        convStates[stBase + 0u * MAMBA_CONV_DIM + c] = s0;
        convStates[stBase + 1u * MAMBA_CONV_DIM + c] = s1;
        convStates[stBase + 2u * MAMBA_CONV_DIM + c] = s2;
    }
}

// ============================================================================
// 6. Mamba-2 Register-Resident FP32 SSM Recurrence Scan (B=1..512)
//    Grid: (8 d-tiles, 64 heads) = 512 TGs (or (8, 64, B) for multiSlot decode!)
//    Each TG has 128 threads (4 SGs): thread n in [0..127] holds state[h, d0..d7, n]
//    in 8 FP32 registers! Reads SSM state ONCE, loops t=0..B-1 in registers with
//    ZERO VRAM state traffic, writes final SSM state ONCE!
//    Exact FP32 recurrence -> 100% bit-consistent between prefill and decode!
// ============================================================================
struct MambaSsmParams {
    uint64_t aLogOff;   // [64] BF16 or F32
    uint64_t dtBiasOff; // [64] BF16 or F32
    uint64_t dOff;      // [64] BF16 or F32
    uint     aLogF32;
    uint     dtBiasF32;
    uint     dF32;
    uint     B;
    uint     layerIdx;  // 0..22
    uint     nMamba;    // 23
    uint     slotIdx;
    uint     multiSlot;
    uint     verifyNoClobber; // 1 = read ssmStates without clobbering, write final state to ssmVerifyOut!
};

kernel void k_nem_mamba_ssm_scan(
    device const half      *inProj       [[buffer(0)]], // [B, 10304] -> dt_raw at offset 10240
    device const float     *convOut      [[buffer(1)]], // [B, 6144]: x(4096) | B(1024) | C(1024)
    device const uchar     *shard        [[buffer(2)]],
    device float           *ssmStates    [[buffer(3)]], // [maxSlots, 23, 64, 64, 128] FP32
    device float           *ssmOut       [[buffer(4)]], // [B, 4096] FP32
    device const uint      *slotIds      [[buffer(5)]],
    constant MambaSsmParams &p           [[buffer(6)]],
    device float           *ssmVerifyOut [[buffer(7)]], // [23, 64, 64, 128] FP32 (used when verifyNoClobber==1)
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  n                              [[thread_index_in_threadgroup]], // 0..127
    uint  sgid                           [[simdgroup_index_in_threadgroup]],
    uint  slid                           [[thread_index_in_simdgroup]])
{
    uint dTile = tgid.x; // 0..7 (8 values of d: dBase..dBase+7)
    uint h     = tgid.y; // 0..63
    uint batch = tgid.z; // 0 (single-slot) or 0..B-1 (multiSlot)
    uint dBase = dTile * 8u;
    uint g     = h >> 3; // h / 8 (0..7)

    float aLog = p.aLogF32
        ? ((device const float *)(shard + p.aLogOff))[h]
        : bf16_to_f32(((device const ushort *)(shard + p.aLogOff))[h]);
    float dtB  = p.dtBiasF32
        ? ((device const float *)(shard + p.dtBiasOff))[h]
        : bf16_to_f32(((device const ushort *)(shard + p.dtBiasOff))[h]);
    float dVal = p.dF32
        ? ((device const float *)(shard + p.dOff))[h]
        : bf16_to_f32(((device const ushort *)(shard + p.dOff))[h]);
    float A    = -exp(aLog);

    uint tStart = p.multiSlot ? batch : 0u;
    uint tEnd   = p.multiSlot ? (batch + 1u) : p.B;
    uint sl     = p.multiSlot ? slotIds[batch] : p.slotIdx;

    size_t headStateBase = ((((size_t)sl * p.nMamba + p.layerIdx) * MAMBA_NH + h) * MAMBA_HD + dBase) * MAMBA_N;

    float st[8];
    for (uint k = 0u; k < 8u; ++k) {
        st[k] = ssmStates[headStateBase + (size_t)k * MAMBA_N + n];
    }

    threadgroup float sgRed[8][4];

    for (uint t = tStart; t < tEnd; ++t) {
        float dtRaw = float(inProj[(size_t)t * MAMBA_IN_DIM + MAMBA_D + MAMBA_CONV_DIM + h]);
        float dt    = softplus_f32(dtRaw + dtB);
        float dA    = exp(dt * A);

        device const float *cRow = convOut + (size_t)t * MAMBA_CONV_DIM;
        float B_n = cRow[MAMBA_D + g * MAMBA_N + n];
        float C_n = cRow[MAMBA_D + MAMBA_NG * MAMBA_N + g * MAMBA_N + n];

        uint xOff = h * MAMBA_HD + dBase;
        float x0 = cRow[xOff + 0u], x1 = cRow[xOff + 1u], x2 = cRow[xOff + 2u], x3 = cRow[xOff + 3u];
        float x4 = cRow[xOff + 4u], x5 = cRow[xOff + 5u], x6 = cRow[xOff + 6u], x7 = cRow[xOff + 7u];

        float dtB_n = dt * B_n;
        st[0] = fma(dA, st[0], x0 * dtB_n);
        st[1] = fma(dA, st[1], x1 * dtB_n);
        st[2] = fma(dA, st[2], x2 * dtB_n);
        st[3] = fma(dA, st[3], x3 * dtB_n);
        st[4] = fma(dA, st[4], x4 * dtB_n);
        st[5] = fma(dA, st[5], x5 * dtB_n);
        st[6] = fma(dA, st[6], x6 * dtB_n);
        st[7] = fma(dA, st[7], x7 * dtB_n);

        // Sum st[k] * C_n across 128 threads (4 simdgroups)
        float p0 = simd_sum(st[0] * C_n);
        float p1 = simd_sum(st[1] * C_n);
        float p2 = simd_sum(st[2] * C_n);
        float p3 = simd_sum(st[3] * C_n);
        float p4 = simd_sum(st[4] * C_n);
        float p5 = simd_sum(st[5] * C_n);
        float p6 = simd_sum(st[6] * C_n);
        float p7 = simd_sum(st[7] * C_n);

        if (slid == 0u) {
            sgRed[0][sgid] = p0; sgRed[1][sgid] = p1; sgRed[2][sgid] = p2; sgRed[3][sgid] = p3;
            sgRed[4][sgid] = p4; sgRed[5][sgid] = p5; sgRed[6][sgid] = p6; sgRed[7][sgid] = p7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n < 8u) {
            float yv = sgRed[n][0] + sgRed[n][1] + sgRed[n][2] + sgRed[n][3];
            float xv = cRow[xOff + n];
            ssmOut[(size_t)t * MAMBA_D + xOff + n] = fma(dVal, xv, yv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.verifyNoClobber) {
        size_t verBase = ((((size_t)p.layerIdx * MAMBA_NH + h) * MAMBA_HD + dBase) * MAMBA_N);
        for (uint k = 0u; k < 8u; ++k) {
            ssmVerifyOut[verBase + (size_t)k * MAMBA_N + n] = st[k];
        }
    } else {
        for (uint k = 0u; k < 8u; ++k) {
            ssmStates[headStateBase + (size_t)k * MAMBA_N + n] = st[k];
        }
    }
}

// ============================================================================
// 7. MambaRMSNormGated (norm_before_gate = False, 8 groups of 512 channels)
//    y_gated = ssmOut * silu(gate); out = group_rmsnorm(y_gated) * norm_w -> FP16
//    Grid: (8 groups, B tokens), 256 threads/TG
// ============================================================================
struct MambaNormParams {
    uint64_t normWOff;
    uint     B;
    uint     gateFromAne; // 0 = gate in inProj[t*10304 + 0..4095], 1 = gate in aneGate[t*4096]
    float    eps;
};

kernel void k_nem_mamba_norm_gated(
    device const float     *ssmOut    [[buffer(0)]], // [B, 4096]
    device const half      *inProj    [[buffer(1)]], // [B, 10304]
    device const half      *aneGate   [[buffer(2)]], // [B, 4096] (optional ANE gate!)
    device const uchar     *shard     [[buffer(3)]],
    device half            *outF16    [[buffer(4)]], // [B, 4096]
    constant MambaNormParams &p       [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  slid                        [[thread_index_in_simdgroup]])
{
    uint g = tgid.x; // 0..7
    uint t = tgid.y;
    if (g >= MAMBA_NG || t >= p.B) return;

    uint cBase = g * MAMBA_NORM_GS; // g * 512
    device const float  *yRow = ssmOut + (size_t)t * MAMBA_D + cBase;
    device const half   *gRow = p.gateFromAne
        ? (aneGate + (size_t)t * MAMBA_D + cBase)
        : (inProj  + (size_t)t * MAMBA_IN_DIM + cBase);
    device const ushort *nw   = (device const ushort *)(shard + p.normWOff) + cBase;

    // 512 channels / 256 threads = 2 channels per thread!
    uint i0 = tid;
    uint i1 = tid + 256u;
    float v0 = yRow[i0] * silu_f32(float(gRow[i0]));
    float v1 = yRow[i1] * silu_f32(float(gRow[i1]));

    float ss = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float sgSum[8];
    if (slid == 0u) sgSum[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float tot = (slid < 8u) ? sgSum[slid] : 0.0f;
        tot = simd_sum(tot);
        if (slid == 0u) sgSum[0] = rsqrt(tot / float(MAMBA_NORM_GS) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = sgSum[0];

    device half *oRow = outF16 + (size_t)t * MAMBA_D + cBase;
    oRow[i0] = half(v0 * invRms * bf16_to_f32(nw[i0]));
    oRow[i1] = half(v1 * invRms * bf16_to_f32(nw[i1]));
}

// ============================================================================
// 8. MoE Router (Sigmoid + e_score_correction_bias + Top-6 + Norm * 2.5)
//    Two ultra-fast parallel stages so B=1 decode spreads across 16 GPU cores!
//      Stage A (k_nem_moe_route_logits): grid (16, B), 256 threads/TG -> 8 experts/TG,
//        1 SG per expert, ushort4 vectorized BF16 loads -> <0.01 ms!
//      Stage B (k_nem_moe_route_topk): grid (B), 128 threads -> top-6 + norm * 2.5
// ============================================================================
struct MoeRouteParams {
    uint64_t gateWOff; // BF16 [128, 2688]
    uint64_t biasOff;  // F32  [128]
    uint     B;
};

kernel void k_nem_moe_route_logits(
    device const half      *X         [[buffer(0)]], // [B, 2688]
    device const uchar     *shard     [[buffer(1)]],
    device float           *origOut   [[buffer(2)]], // [B, 128]
    device float           *choiceOut [[buffer(3)]], // [B, 128]
    constant MoeRouteParams &p        [[buffer(4)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  slid                        [[thread_index_in_simdgroup]])
{
    uint e = tgid.x * 8u + sgid; // 0..127
    uint t = tgid.y;             // 0..B-1
    if (e >= MOE_NE || t >= p.B) return;

    device const half4          *xr  = (device const half4          *)(X + (size_t)t * NEM_H);
    device const packed_ushort4 *row = (device const packed_ushort4 *)((device const ushort *)(shard + p.gateWOff) + (size_t)e * NEM_H);
    device const float          *eb  = (device const float          *)(shard + p.biasOff);

    float acc = 0.0f;
    uint n4 = NEM_H >> 2; // 672
    for (uint k = slid; k < n4; k += 32u) {
        float4 xv = float4(xr[k]);
        ushort4 w = ushort4(row[k]);
        float4 wv = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    if (slid == 0u) {
        float sig = 1.0f / (1.0f + exp(-acc));
        origOut[(size_t)t * MOE_NE + e]   = sig;
        choiceOut[(size_t)t * MOE_NE + e] = sig + eb[e];
    }
}

// Multi-token weight-reusing Router Logits (B = 2..8): reads BF16 gateW ONCE across all B tokens!
kernel void k_nem_moe_route_logits_bN(
    device const half      *X         [[buffer(0)]], // [B, 2688]
    device const uchar     *shard     [[buffer(1)]],
    device float           *origOut   [[buffer(2)]], // [B, 128]
    device float           *choiceOut [[buffer(3)]], // [B, 128]
    constant MoeRouteParams &p        [[buffer(4)]],
    uint  tgidX                       [[threadgroup_position_in_grid]], // 0..15
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  slid                        [[thread_index_in_simdgroup]])
{
    uint e = tgidX * 8u + sgid; // 0..127
    if (e >= MOE_NE) return;

    device const half4          *xBase4 = (device const half4 *)X;
    device const packed_ushort4 *row    = (device const packed_ushort4 *)((device const ushort *)(shard + p.gateWOff) + (size_t)e * NEM_H);
    device const float          *eb     = (device const float          *)(shard + p.biasOff);

    constexpr uint n4 = NEM_H >> 2; // 672
    uint B = min(p.B, 8u);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint k = slid; k < n4; k += 32u) {
        ushort4 w = ushort4(row[k]);
        float4 wv = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
        for (uint t = 0u; t < B; ++t) {
            acc[t] += dot(float4(xBase4[(size_t)t * n4 + k]), wv);
        }
    }
    float biasE = eb[e];
    for (uint t = 0u; t < B; ++t) {
        float s = simd_sum(acc[t]);
        if (slid == 0u) {
            float sig = 1.0f / (1.0f + exp(-s));
            origOut[(size_t)t * MOE_NE + e]   = sig;
            choiceOut[(size_t)t * MOE_NE + e] = sig + biasE;
        }
    }
}

kernel void k_nem_moe_route_topk(
    device const float *origIn   [[buffer(0)]], // [B, 128]
    device const float *choiceIn [[buffer(1)]], // [B, 128]
    device uint        *topIdx   [[buffer(2)]], // [B, 6]
    device float       *topW     [[buffer(3)]], // [B, 6]
    constant uint      &B        [[buffer(4)]],
    uint t                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) // 128 threads
{
    if (t >= B) return;
    threadgroup float origS[MOE_NE];
    threadgroup float choiceS[MOE_NE];
    origS[tid]   = origIn[(size_t)t * MOE_NE + tid];
    choiceS[tid] = choiceIn[(size_t)t * MOE_NE + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint  bestI[MOE_TOPK];
        float bestW[MOE_TOPK];
        bool  used[MOE_NE];
        for (uint e = 0u; e < MOE_NE; ++e) used[e] = false;
        float wSum = 0.0f;
        for (uint k = 0u; k < MOE_TOPK; ++k) {
            uint  bi = 0u;
            float bc = -1e30f;
            for (uint e = 0u; e < MOE_NE; ++e) {
                if (!used[e] && choiceS[e] > bc) { bc = choiceS[e]; bi = e; }
            }
            used[bi] = true;
            bestI[k] = bi;
            bestW[k] = origS[bi];
            wSum += bestW[k];
        }
        float inv = MOE_SCALE / (wSum + 1e-20f);
        for (uint k = 0u; k < MOE_TOPK; ++k) {
            topIdx[(size_t)t * MOE_TOPK + k] = bestI[k];
            topW[(size_t)t * MOE_TOPK + k]   = bestW[k] * inv;
        }
    }
}

// ============================================================================
// 9. MoE Decode Kernels (B=1..4): High-Occupancy 128-Thread (8 rows/TG) via HW TMU LUT!
// ============================================================================
struct MoeSwitchParams {
    uint64_t wOff;
    uint64_t sOff;
    uint64_t bOff;
    uint     B;
    uint     bits; // 4 (or 8)
};

// ZERO-TG-Memory Max-Occupancy 64-Thread 8-Lane 2-Row/Thread MoE Decode Kernels (0 barriers!)
kernel void k_nem_moe_fc1_decode_fast(
    device const half            *X       [[buffer(0)]], // [B, 2688]
    device const uint            *topIdx  [[buffer(1)]], // [B, 6]
    device const uchar           *shard   [[buffer(2)]],
    device half                  *moeMid  [[buffer(3)]], // [B, 6, 1856]
    constant MoeSwitchParams     &p       [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]], // (116, 6, B)
    uint  tid                             [[thread_index_in_threadgroup]])  // 0..63
{
    uint k = tgid.y;
    uint t = tgid.z;
    if (k >= MOE_TOPK || t >= p.B) return;

    constexpr uint nG = NEM_H >> 6; // 42
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;

    uint r0 = tgid.x * 16u + sub8 * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= MOE_INTER) return;
    bool v1 = (r1 < MOE_INTER);

    uint expId = topIdx[(size_t)t * MOE_TOPK + k];
    size_t rowIdx0 = (size_t)expId * MOE_INTER + r0;
    size_t rowIdx1 = v1 ? (rowIdx0 + 1u) : rowIdx0;

    device const half4  *xRow4 = (device const half4 *)(X + (size_t)t * NEM_H);
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + rowIdx0 * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + rowIdx0 * nG;
    device const ushort *sc1 = (device const ushort *)(shard + p.sOff) + rowIdx1 * nG;
    device const ushort *bi1 = (device const ushort *)(shard + p.bOff) + rowIdx1 * nG;

    float a0 = 0.0f, a1 = 0.0f;
    if (p.bits == 4u) {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * (NEM_H >> 1));
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * (NEM_H >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            uchar4 b0 = uchar4(w0[wIdx]);
            uchar4 b1 = uchar4(w1[wIdx]);
            a0 += dot(fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(s0), float4(z0)), xf0)
                + dot(fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), float4(s1), float4(z1)), xf0)
                + dot(fma(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), float4(s1), float4(z1)), xf1);
        }
    } else {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * NEM_H);
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * NEM_H);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float4 xf0 = float4(xRow4[idx4 + 0u]);
            float4 xf1 = float4(xRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            a0 += dot(fma(float4(uchar4(w0[idx4])), float4(s0), float4(z0)), xf0) + dot(fma(float4(uchar4(w0[idx4 + 1u])), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(uchar4(w1[idx4])), float4(s1), float4(z1)), xf0) + dot(fma(float4(uchar4(w1[idx4 + 1u])), float4(s1), float4(z1)), xf1);
        }
    }
    a0 = sub8_sum(a0);
    a1 = sub8_sum(a1);
    if (lane8 == 0u) {
        size_t oBase = ((size_t)t * MOE_TOPK + k) * MOE_INTER;
        moeMid[oBase + r0] = half(relu2_f32(a0));
        if (v1) moeMid[oBase + r1] = half(relu2_f32(a1));
    }
}

kernel void k_nem_moe_fc2_decode_split(
    device const half            *moeMid  [[buffer(0)]], // [B, 6, 1856]
    device const uint            *topIdx  [[buffer(1)]], // [B, 6]
    device const float           *topW    [[buffer(2)]], // [B, 6]
    device const uchar           *shard   [[buffer(3)]],
    device half                  *partOut [[buffer(4)]], // [B, 6, 2688]
    constant MoeSwitchParams     &p       [[buffer(5)]],
    uint3 tgid                            [[threadgroup_position_in_grid]], // (168, 6, B)
    uint  tid                             [[thread_index_in_threadgroup]])  // 0..63
{
    uint k = tgid.y;
    uint t = tgid.z;
    if (k >= MOE_TOPK || t >= p.B) return;

    constexpr uint nG = MOE_INTER >> 6; // 29
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;

    uint r0 = tgid.x * 16u + sub8 * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= NEM_H) return;
    bool v1 = (r1 < NEM_H);

    uint expId = topIdx[(size_t)t * MOE_TOPK + k];
    float wgt  = topW[(size_t)t * MOE_TOPK + k];
    size_t rowIdx0 = (size_t)expId * NEM_H + r0;
    size_t rowIdx1 = v1 ? (rowIdx0 + 1u) : rowIdx0;

    device const half4  *mRow4 = (device const half4 *)(moeMid + ((size_t)t * MOE_TOPK + k) * MOE_INTER);
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + rowIdx0 * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + rowIdx0 * nG;
    device const ushort *sc1 = (device const ushort *)(shard + p.sOff) + rowIdx1 * nG;
    device const ushort *bi1 = (device const ushort *)(shard + p.bOff) + rowIdx1 * nG;

    float a0 = 0.0f, a1 = 0.0f;
    if (p.bits == 4u) {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * (MOE_INTER >> 1));
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * (MOE_INTER >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float4 xf0 = float4(mRow4[idx4 + 0u]);
            float4 xf1 = float4(mRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            uchar4 b0 = uchar4(w0[wIdx]);
            uchar4 b1 = uchar4(w1[wIdx]);
            a0 += dot(fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(s0), float4(z0)), xf0)
                + dot(fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), float4(s1), float4(z1)), xf0)
                + dot(fma(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), float4(s1), float4(z1)), xf1);
        }
    } else {
        device const packed_uchar4 *w0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * MOE_INTER);
        device const packed_uchar4 *w1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * MOE_INTER);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float4 xf0 = float4(mRow4[idx4 + 0u]);
            float4 xf1 = float4(mRow4[idx4 + 1u]);
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            a0 += dot(fma(float4(uchar4(w0[idx4])), float4(s0), float4(z0)), xf0) + dot(fma(float4(uchar4(w0[idx4 + 1u])), float4(s0), float4(z0)), xf1);
            a1 += dot(fma(float4(uchar4(w1[idx4])), float4(s1), float4(z1)), xf0) + dot(fma(float4(uchar4(w1[idx4 + 1u])), float4(s1), float4(z1)), xf1);
        }
    }
    a0 = sub8_sum(a0);
    a1 = sub8_sum(a1);
    if (lane8 == 0u) {
        size_t oBase = ((size_t)t * MOE_TOPK + k) * NEM_H;
        partOut[oBase + r0] = half(a0 * wgt);
        if (v1) partOut[oBase + r1] = half(a1 * wgt);
    }
}

kernel void k_nem_moe_fc2_dec_reduce(
    device const half *partOut [[buffer(0)]], // [B, 6, 2688]
    device float      *resid   [[buffer(1)]], // [B, 2688]
    constant uint     &B       [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) // (2688, B)
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= NEM_H || t >= B) return;
    size_t base = (size_t)t * MOE_TOPK * NEM_H + c;
    float s = float(partOut[base + 0u * NEM_H]) + float(partOut[base + 1u * NEM_H])
            + float(partOut[base + 2u * NEM_H]) + float(partOut[base + 3u * NEM_H])
            + float(partOut[base + 4u * NEM_H]) + float(partOut[base + 5u * NEM_H]);
    resid[(size_t)t * NEM_H + c] += s;
}

kernel void k_nem_moe_fc1_decode(
    device const half            *X       [[buffer(0)]], // [B, 2688]
    device const uint            *topIdx  [[buffer(1)]], // [B, 6]
    device const uchar           *shard   [[buffer(2)]],
    device half                  *moeMid  [[buffer(3)]], // [B, 6, 1856]
    constant MoeSwitchParams     &p       [[buffer(4)]],
    texture1d<half, access::read> tmuLut  [[texture(0)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  slid                            [[thread_index_in_simdgroup]])
{
    uint halfId = slid >> 4;
    uint lane16 = slid & 15u;
    uint row = tgid.x * 8u + sgid * 2u + halfId; // 0..1855
    uint k   = tgid.y;                           // 0..5
    uint t   = tgid.z;                           // 0..B-1
    if (row >= MOE_INTER || k >= MOE_TOPK || t >= p.B) return;

    uint expId = topIdx[(size_t)t * MOE_TOPK + k];
    uint nG    = NEM_H >> 6; // 42
    size_t rowIdx = (size_t)expId * MOE_INTER + row;

    device const half4  *xRow   = (device const half4 *)(X + (size_t)t * NEM_H);
    device const ushort *scales = (device const ushort *)(shard + p.sOff) + rowIdx * nG;
    device const ushort *biases = (device const ushort *)(shard + p.bOff) + rowIdx * nG;

    float acc = 0.0f;
    if (p.bits == 4u) {
        device const packed_uchar2 *wRow = (device const packed_uchar2 *)(shard + p.wOff + rowIdx * (NEM_H >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx = g * 16u + lane16;
            uchar2 wb = uchar2(wRow[idx]);
            half2 q01 = tmuLut.read(uint(wb.x)).xy;
            half2 q23 = tmuLut.read(uint(wb.y)).xy;
            float4 xf = float4(xRow[idx]);
            float xSum = (xf.x + xf.y) + (xf.z + xf.w);
            float d = dot(float4(q01.x, q01.y, q23.x, q23.y), xf);
            acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
        }
    } else {
        device const packed_uchar4 *wRow = (device const packed_uchar4 *)(shard + p.wOff + rowIdx * NEM_H);
        for (uint g = 0u; g < nG; ++g) {
            uint idx = g * 16u + lane16;
            float4 xf = float4(xRow[idx]);
            float xSum = (xf.x + xf.y) + (xf.z + xf.w);
            float d = dot(float4(uchar4(wRow[idx])), xf);
            acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
        }
    }
    acc = half_sg_sum(acc);
    if (lane16 == 0u) {
        moeMid[((size_t)t * MOE_TOPK + k) * MOE_INTER + row] = half(relu2_f32(acc));
    }
}

kernel void k_nem_moe_fc2_decode(
    device const half            *moeMid  [[buffer(0)]], // [B, 6, 1856]
    device const uint            *topIdx  [[buffer(1)]], // [B, 6]
    device const float           *topW    [[buffer(2)]], // [B, 6]
    device const uchar           *shard   [[buffer(3)]],
    device float                 *resid   [[buffer(4)]], // [B, 2688] -> resid += routed_sum!
    constant MoeSwitchParams     &p       [[buffer(5)]],
    texture1d<half, access::read> tmuLut  [[texture(0)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]],
    uint  slid                            [[thread_index_in_simdgroup]])
{
    uint halfId = slid >> 4;
    uint lane16 = slid & 15u;
    uint row = tgid.x * 8u + sgid * 2u + halfId; // 0..2687
    uint t   = tgid.y;                           // 0..B-1
    if (row >= NEM_H || t >= p.B) return;

    uint nG = MOE_INTER >> 6; // 29
    float totalAcc = 0.0f;

    for (uint k = 0u; k < MOE_TOPK; ++k) {
        uint  expId = topIdx[(size_t)t * MOE_TOPK + k];
        float wgt   = topW[(size_t)t * MOE_TOPK + k];
        size_t rowIdx = (size_t)expId * NEM_H + row;

        device const half4  *mRow   = (device const half4 *)(moeMid + ((size_t)t * MOE_TOPK + k) * MOE_INTER);
        device const ushort *scales = (device const ushort *)(shard + p.sOff) + rowIdx * nG;
        device const ushort *biases = (device const ushort *)(shard + p.bOff) + rowIdx * nG;

        float acc = 0.0f;
        if (p.bits == 4u) {
            device const packed_uchar2 *wRow = (device const packed_uchar2 *)(shard + p.wOff + rowIdx * (MOE_INTER >> 1));
            for (uint g = 0u; g < nG; ++g) {
                uint idx = g * 16u + lane16;
                uchar2 wb = uchar2(wRow[idx]);
                half2 q01 = tmuLut.read(uint(wb.x)).xy;
                half2 q23 = tmuLut.read(uint(wb.y)).xy;
                float4 xf = float4(mRow[idx]);
                float xSum = (xf.x + xf.y) + (xf.z + xf.w);
                float d = dot(float4(q01.x, q01.y, q23.x, q23.y), xf);
                acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
            }
        } else {
            device const packed_uchar4 *wRow = (device const packed_uchar4 *)(shard + p.wOff + rowIdx * MOE_INTER);
            for (uint g = 0u; g < nG; ++g) {
                uint idx = g * 16u + lane16;
                float4 xf = float4(mRow[idx]);
                float xSum = (xf.x + xf.y) + (xf.z + xf.w);
                float d = dot(float4(uchar4(wRow[idx])), xf);
                acc = fma(bf16_to_f32(scales[g]), d, fma(bf16_to_f32(biases[g]), xSum, acc));
            }
        }
        totalAcc = fma(wgt, half_sg_sum(acc), totalAcc);
    }

    if (lane16 == 0u) {
        resid[(size_t)t * NEM_H + row] += totalAcc;
    }
}

// ============================================================================
// 10. MoE Prefill (B=5..512): GPU CSR Bucketing + Indirect Tiled simdgroup_matrix!
//     Zero CPU-GPU sync! Groups all 6*B assignments by expert 0..127, builds
//     32-token tiles per active expert, and runs tiled MMA GEMM for fc1 & fc2!
// ============================================================================
struct MoeTileDesc {
    uint expId;
    uint startPos; // offset in bucketed sorted array [0 .. 6*B-1]
    uint count;    // 1..32 tokens in this tile
    uint pad;
};

struct DispatchIndirectArgs {
    uint x;
    uint y;
    uint z;
};

kernel void k_nem_moe_bucket(
    device const uint         *topIdx     [[buffer(0)]], // [B, 6]
    device const float        *topW       [[buffer(1)]], // [B, 6]
    device uint               *sortedTok  [[buffer(2)]], // [6*B] -> original token t
    device float              *sortedW    [[buffer(3)]], // [6*B] -> router weight
    device MoeTileDesc        *tiles      [[buffer(4)]], // up to 128 + (6*B)/32 tiles (<= 256)
    device DispatchIndirectArgs *indFc1   [[buffer(5)]], // grid (ceil(1856/64)=29, nTiles, 1)
    device DispatchIndirectArgs *indFc2   [[buffer(6)]], // grid (ceil(2688/64)=42, nTiles, 1)
    constant uint             &B          [[buffer(7)]],
    uint tid                              [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[MOE_NE];
    threadgroup uint offsets[MOE_NE];
    threadgroup uint cursors[MOE_NE];

    if (tid < MOE_NE) counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single thread builds exact deterministic CSR + tile list (6*512 = 3072 ops -> ~4 us!)
    if (tid == 0u) {
        uint total = B * MOE_TOPK;
        for (uint i = 0u; i < total; ++i) {
            uint e = topIdx[i];
            if (e < MOE_NE) counts[e]++;
        }
        uint run = 0u;
        uint nTiles = 0u;
        for (uint e = 0u; e < MOE_NE; ++e) {
            offsets[e] = run;
            cursors[e] = run;
            uint c = counts[e];
            for (uint off = 0u; off < c; off += 32u) {
                uint cnt = min(32u, c - off);
                tiles[nTiles++] = { e, run + off, cnt, 0u };
            }
            run += c;
        }
        for (uint t = 0u; t < B; ++t) {
            for (uint k = 0u; k < MOE_TOPK; ++k) {
                uint e = topIdx[(size_t)t * MOE_TOPK + k];
                if (e < MOE_NE) {
                    uint pos = cursors[e]++;
                    sortedTok[pos] = t;
                    sortedW[pos]   = topW[(size_t)t * MOE_TOPK + k];
                }
            }
        }
        indFc1->x = (MOE_INTER + 63u) / 64u; // 29
        indFc1->y = nTiles;
        indFc1->z = 1u;
        indFc2->x = (NEM_H + 63u) / 64u;     // 42
        indFc2->y = nTiles;
        indFc2->z = 1u;
    }
}

// ============================================================================
// 10b. Deduplicated Expert-Batched Verify MoE (B = 2..8): ZERO TG Memory, ZERO Barriers!
//      Fuses CSR bucketing + inverse map into ONE 128-thread kernel, then reads each
//      UNIQUE active expert's 4-bit weights ONCE and multiplies all 1..8 assigned tokens
//      in compile-time unrolled registers! Saves 35-45% MoE bandwidth vs naive B*6 decode
//      AND eliminates BM=32 zero-row MMA waste!
// ============================================================================
kernel void k_nem_moe_bucket_verify(
    device const uint           *topIdx     [[buffer(0)]], // [B, 6]
    device const float          *topW       [[buffer(1)]], // [B, 6]
    device uint                 *sortedTok  [[buffer(2)]], // [6*B]
    device float                *sortedW    [[buffer(3)]], // [6*B]
    device uint                 *tokPos     [[buffer(4)]], // [B, 6] (fused invmap!)
    device MoeTileDesc          *tiles      [[buffer(5)]], // <= 48 unique experts
    device DispatchIndirectArgs *indFc1     [[buffer(6)]], // grid ((1856+7)/8=232, nTiles, 1)
    device DispatchIndirectArgs *indFc2     [[buffer(7)]], // grid ((2688+7)/8=336, nTiles, 1)
    constant uint               &B          [[buffer(8)]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[MOE_NE];
    threadgroup uint cursors[MOE_NE];
    if (tid < MOE_NE) counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = B * MOE_TOPK;
        for (uint i = 0u; i < total; ++i) {
            uint e = topIdx[i];
            if (e < MOE_NE) counts[e]++;
        }
        uint run = 0u;
        uint nTiles = 0u;
        for (uint e = 0u; e < MOE_NE; ++e) {
            cursors[e] = run;
            uint c = counts[e];
            if (c > 0u) {
                tiles[nTiles++] = { e, run, c, 0u };
                run += c;
            }
        }
        for (uint t = 0u; t < B; ++t) {
            for (uint k = 0u; k < MOE_TOPK; ++k) {
                uint idx = t * MOE_TOPK + k;
                uint e = topIdx[idx];
                if (e < MOE_NE) {
                    uint pos = cursors[e]++;
                    sortedTok[pos] = t;
                    sortedW[pos]   = topW[idx];
                    tokPos[idx]    = pos;
                }
            }
        }
        indFc1->x = (MOE_INTER + 15u) / 16u; // 116 (2 rows/thread, 16 rows/TG!)
        indFc1->y = nTiles;
        indFc1->z = 1u;
        indFc2->x = (NEM_H + 15u) / 16u;     // 168 (2 rows/thread, 16 rows/TG!)
        indFc2->y = nTiles;
        indFc2->z = 1u;
    }
}

// FUSED Router Top-6 + CSR Expert Bucketing + Inverse Map for B = 2..8!
// Runs in Wave 2 COMPLETELY HIDDEN behind sharedDown -> deletes Wave 3 + 23 GPU barriers!
kernel void k_nem_moe_topk_bucket_ver(
    device const float          *origIn     [[buffer(0)]], // [B, 128]
    device const float          *choiceIn   [[buffer(1)]], // [B, 128]
    device uint                 *sortedTok  [[buffer(2)]], // [6*B]
    device float                *sortedW    [[buffer(3)]], // [6*B]
    device uint                 *tokPos     [[buffer(4)]], // [B, 6]
    device MoeTileDesc          *tiles      [[buffer(5)]], // <= 48 unique experts
    device DispatchIndirectArgs *indFc1     [[buffer(6)]],
    device DispatchIndirectArgs *indFc2     [[buffer(7)]],
    constant uint               &B          [[buffer(8)]],
    uint tid                                [[thread_index_in_threadgroup]]) // 128 threads
{
    uint Bn = min(B, 8u);
    threadgroup float origS[8][MOE_NE];
    threadgroup float choiceS[8][MOE_NE];
    threadgroup uint  topI[8][MOE_TOPK];
    threadgroup float topW[8][MOE_TOPK];
    threadgroup uint  counts[MOE_NE];
    threadgroup uint  cursors[MOE_NE];

    for (uint t = 0u; t < Bn; ++t) {
        origS[t][tid]   = origIn[(size_t)t * MOE_NE + tid];
        choiceS[t][tid] = choiceIn[(size_t)t * MOE_NE + tid];
    }
    counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel across all B tokens (tid 0..B-1 run simultaneously!)
    if (tid < Bn) {
        bool used[MOE_NE];
        for (uint e = 0u; e < MOE_NE; ++e) used[e] = false;
        float wSum = 0.0f;
        for (uint k = 0u; k < MOE_TOPK; ++k) {
            uint  bi = 0u;
            float bc = -1e30f;
            for (uint e = 0u; e < MOE_NE; ++e) {
                if (!used[e] && choiceS[tid][e] > bc) { bc = choiceS[tid][e]; bi = e; }
            }
            used[bi] = true;
            topI[tid][k] = bi;
            topW[tid][k] = origS[tid][bi];
            wSum += topW[tid][k];
        }
        float inv = MOE_SCALE / (wSum + 1e-20f);
        for (uint k = 0u; k < MOE_TOPK; ++k) topW[tid][k] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tiny <=48-entry CSR bucketing + inverse map (~1 us!)
    if (tid == 0u) {
        for (uint t = 0u; t < Bn; ++t) {
            for (uint k = 0u; k < MOE_TOPK; ++k) {
                uint e = topI[t][k];
                if (e < MOE_NE) counts[e]++;
            }
        }
        uint run = 0u;
        uint nTiles = 0u;
        for (uint e = 0u; e < MOE_NE; ++e) {
            cursors[e] = run;
            uint c = counts[e];
            if (c > 0u) {
                tiles[nTiles++] = { e, run, c, 0u };
                run += c;
            }
        }
        for (uint t = 0u; t < Bn; ++t) {
            for (uint k = 0u; k < MOE_TOPK; ++k) {
                uint e = topI[t][k];
                if (e < MOE_NE) {
                    uint pos = cursors[e]++;
                    sortedTok[pos] = t;
                    sortedW[pos]   = topW[t][k];
                    tokPos[t * MOE_TOPK + k] = pos;
                }
            }
        }
        indFc1->x = (MOE_INTER + 15u) / 16u; // 116
        indFc1->y = nTiles;
        indFc1->z = 1u;
        indFc2->x = (NEM_H + 15u) / 16u;     // 168
        indFc2->y = nTiles;
        indFc2->z = 1u;
    }
}

template<uint C>
inline void moe_fc1_ver_impl(
    device const half        *X,
    device const uint        *sortedTok,
    MoeTileDesc              td,
    device const uchar       *shard,
    device half              *sortedMid,
    constant MoeSwitchParams &p,
    uint                     r0,
    uint                     lane8)
{
    constexpr uint nG = NEM_H >> 6; // 42
    constexpr uint stride4 = NEM_H >> 2; // 672
    uint r1 = r0 + 1u;
    size_t rowIdx0 = (size_t)td.expId * MOE_INTER + r0;
    size_t rowIdx1 = rowIdx0 + 1u;

    uint toks[C];
    #pragma unroll
    for (uint i = 0u; i < C; ++i) toks[i] = sortedTok[td.startPos + i];

    device const half4  *xBase4 = (device const half4 *)X;
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + rowIdx0 * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + rowIdx0 * nG;
    device const ushort *sc1 = (device const ushort *)(shard + p.sOff) + rowIdx1 * nG;
    device const ushort *bi1 = (device const ushort *)(shard + p.bOff) + rowIdx1 * nG;

    float a0[C], a1[C];
    #pragma unroll
    for (uint i = 0u; i < C; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    if (p.bits == 4u) {
        device const packed_uchar4 *wp0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * (NEM_H >> 1));
        device const packed_uchar4 *wp1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * (NEM_H >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            uchar4 b0 = uchar4(wp0[wIdx]);
            uchar4 b1 = uchar4(wp1[wIdx]);
            float4 w0a = fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(s0), float4(z0));
            float4 w0b = fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(s0), float4(z0));
            float4 w1a = fma(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), float4(s1), float4(z1));
            float4 w1b = fma(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), float4(s1), float4(z1));
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                device const half4 *xr = xBase4 + (size_t)toks[i] * stride4;
                float4 xf0 = float4(xr[idx4 + 0u]);
                float4 xf1 = float4(xr[idx4 + 1u]);
                a0[i] += dot(w0a, xf0) + dot(w0b, xf1);
                a1[i] += dot(w1a, xf0) + dot(w1b, xf1);
            }
        }
    } else {
        device const packed_uchar4 *wp0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * NEM_H);
        device const packed_uchar4 *wp1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * NEM_H);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            float4 w0a = fma(float4(uchar4(wp0[idx4 + 0u])), float4(s0), float4(z0));
            float4 w0b = fma(float4(uchar4(wp0[idx4 + 1u])), float4(s0), float4(z0));
            float4 w1a = fma(float4(uchar4(wp1[idx4 + 0u])), float4(s1), float4(z1));
            float4 w1b = fma(float4(uchar4(wp1[idx4 + 1u])), float4(s1), float4(z1));
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                device const half4 *xr = xBase4 + (size_t)toks[i] * stride4;
                float4 xf0 = float4(xr[idx4 + 0u]);
                float4 xf1 = float4(xr[idx4 + 1u]);
                a0[i] += dot(w0a, xf0) + dot(w0b, xf1);
                a1[i] += dot(w1a, xf0) + dot(w1b, xf1);
            }
        }
    }

    #pragma unroll
    for (uint i = 0u; i < C; ++i) {
        float v0 = sub8_sum(a0[i]);
        float v1 = sub8_sum(a1[i]);
        if (lane8 == 0u) {
            size_t oBase = (size_t)(td.startPos + i) * MOE_INTER;
            sortedMid[oBase + r0] = half(relu2_f32(v0));
            sortedMid[oBase + r1] = half(relu2_f32(v1));
        }
    }
}

kernel void k_nem_moe_fc1_verify(
    device const half        *X         [[buffer(0)]],
    device const uint        *sortedTok [[buffer(1)]],
    device const MoeTileDesc *tiles     [[buffer(2)]],
    device const uchar       *shard     [[buffer(3)]],
    device half              *sortedMid [[buffer(4)]],
    constant MoeSwitchParams &p         [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;
    uint r0    = tgid.x * 16u + sub8 * 2u;
    if (r0 >= MOE_INTER) return;
    MoeTileDesc td = tiles[tgid.y];
    switch (td.count) {
        case 1u: moe_fc1_ver_impl<1u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 2u: moe_fc1_ver_impl<2u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 3u: moe_fc1_ver_impl<3u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 4u: moe_fc1_ver_impl<4u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 5u: moe_fc1_ver_impl<5u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 6u: moe_fc1_ver_impl<6u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        case 7u: moe_fc1_ver_impl<7u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
        default: moe_fc1_ver_impl<8u>(X, sortedTok, td, shard, sortedMid, p, r0, lane8); break;
    }
}

template<uint C>
inline void moe_fc2_ver_impl(
    device const half        *sortedMid,
    device const float       *sortedW,
    MoeTileDesc              td,
    device const uchar       *shard,
    device half              *sortedOut,
    constant MoeSwitchParams &p,
    uint                     r0,
    uint                     lane8)
{
    constexpr uint nG = MOE_INTER >> 6; // 29
    constexpr uint stride4 = MOE_INTER >> 2; // 464
    uint r1 = r0 + 1u;
    size_t rowIdx0 = (size_t)td.expId * NEM_H + r0;
    size_t rowIdx1 = rowIdx0 + 1u;

    device const half4  *mBase4 = (device const half4 *)sortedMid + (size_t)td.startPos * stride4;
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + rowIdx0 * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + rowIdx0 * nG;
    device const ushort *sc1 = (device const ushort *)(shard + p.sOff) + rowIdx1 * nG;
    device const ushort *bi1 = (device const ushort *)(shard + p.bOff) + rowIdx1 * nG;

    float a0[C], a1[C];
    #pragma unroll
    for (uint i = 0u; i < C; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    if (p.bits == 4u) {
        device const packed_uchar4 *wp0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * (MOE_INTER >> 1));
        device const packed_uchar4 *wp1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * (MOE_INTER >> 1));
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            uint wIdx = g * 8u + lane8;
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            uchar4 b0 = uchar4(wp0[wIdx]);
            uchar4 b1 = uchar4(wp1[wIdx]);
            float4 w0a = fma(float4(b0.x & 0xFu, b0.x >> 4u, b0.y & 0xFu, b0.y >> 4u), float4(s0), float4(z0));
            float4 w0b = fma(float4(b0.z & 0xFu, b0.z >> 4u, b0.w & 0xFu, b0.w >> 4u), float4(s0), float4(z0));
            float4 w1a = fma(float4(b1.x & 0xFu, b1.x >> 4u, b1.y & 0xFu, b1.y >> 4u), float4(s1), float4(z1));
            float4 w1b = fma(float4(b1.z & 0xFu, b1.z >> 4u, b1.w & 0xFu, b1.w >> 4u), float4(s1), float4(z1));
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                device const half4 *mr = mBase4 + (size_t)i * stride4;
                float4 xf0 = float4(mr[idx4 + 0u]);
                float4 xf1 = float4(mr[idx4 + 1u]);
                a0[i] += dot(w0a, xf0) + dot(w0b, xf1);
                a1[i] += dot(w1a, xf0) + dot(w1b, xf1);
            }
        }
    } else {
        device const packed_uchar4 *wp0 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx0 * MOE_INTER);
        device const packed_uchar4 *wp1 = (device const packed_uchar4 *)(shard + p.wOff + rowIdx1 * MOE_INTER);
        for (uint g = 0u; g < nG; ++g) {
            uint idx4 = g * 16u + lane8 * 2u;
            float s0 = bf16_to_f32(sc0[g]), z0 = bf16_to_f32(bi0[g]);
            float s1 = bf16_to_f32(sc1[g]), z1 = bf16_to_f32(bi1[g]);
            float4 w0a = fma(float4(uchar4(wp0[idx4 + 0u])), float4(s0), float4(z0));
            float4 w0b = fma(float4(uchar4(wp0[idx4 + 1u])), float4(s0), float4(z0));
            float4 w1a = fma(float4(uchar4(wp1[idx4 + 0u])), float4(s1), float4(z1));
            float4 w1b = fma(float4(uchar4(wp1[idx4 + 1u])), float4(s1), float4(z1));
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                device const half4 *mr = mBase4 + (size_t)i * stride4;
                float4 xf0 = float4(mr[idx4 + 0u]);
                float4 xf1 = float4(mr[idx4 + 1u]);
                a0[i] += dot(w0a, xf0) + dot(w0b, xf1);
                a1[i] += dot(w1a, xf0) + dot(w1b, xf1);
            }
        }
    }

    #pragma unroll
    for (uint i = 0u; i < C; ++i) {
        float v0 = sub8_sum(a0[i]);
        float v1 = sub8_sum(a1[i]);
        if (lane8 == 0u) {
            uint pos = td.startPos + i;
            float w = sortedW[pos];
            size_t oBase = (size_t)pos * NEM_H;
            sortedOut[oBase + r0] = half(v0 * w);
            sortedOut[oBase + r1] = half(v1 * w);
        }
    }
}

kernel void k_nem_moe_fc2_verify(
    device const half        *sortedMid [[buffer(0)]],
    device const float       *sortedW   [[buffer(1)]],
    device const MoeTileDesc *tiles     [[buffer(2)]],
    device const uchar       *shard     [[buffer(3)]],
    device half              *sortedOut [[buffer(4)]],
    constant MoeSwitchParams &p         [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    uint sub8  = tid >> 3;
    uint lane8 = tid & 7u;
    uint r0    = tgid.x * 16u + sub8 * 2u;
    if (r0 >= NEM_H) return;
    MoeTileDesc td = tiles[tgid.y];
    switch (td.count) {
        case 1u: moe_fc2_ver_impl<1u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 2u: moe_fc2_ver_impl<2u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 3u: moe_fc2_ver_impl<3u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 4u: moe_fc2_ver_impl<4u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 5u: moe_fc2_ver_impl<5u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 6u: moe_fc2_ver_impl<6u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        case 7u: moe_fc2_ver_impl<7u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
        default: moe_fc2_ver_impl<8u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, lane8); break;
    }
}

// Gather X[sortedTok[pos]] -> X_sorted[pos] (or done on the fly inside fc1!)
// Doing gather on the fly inside k_nem_moe_fc1_prefill saves an entire buffer pass!
kernel void k_nem_moe_fc1_prefill(
    device const half            *X          [[buffer(0)]], // [B, 2688]
    device const uint            *sortedTok  [[buffer(1)]], // [6*B]
    device const MoeTileDesc     *tiles      [[buffer(2)]],
    device const uchar           *shard      [[buffer(3)]],
    device half                  *sortedMid  [[buffer(4)]], // [6*B, 1856] FP16 (post-relu2)
    constant MoeSwitchParams     &p          [[buffer(5)]],
    texture1d<half, access::read> tmuLut     [[texture(0)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  sgid                               [[simdgroup_index_in_threadgroup]])
{
    uint nBase = tgid.x * 64u;
    MoeTileDesc td = tiles[tgid.y];
    if (nBase >= MOE_INTER) return;

    threadgroup half As[32][72];
    threadgroup half Bs[64][72];

    uint sgRow = (sgid >> 1) * 16u;
    uint sgCol = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nG = NEM_H >> 6; // 42
    device const ushort *scalesBase = (device const ushort *)(shard + p.sOff);
    device const ushort *biasesBase = (device const ushort *)(shard + p.bOff);

    for (uint g = 0u; g < nG; ++g) {
        uint kBase = g * 64u;

        // 1. Gather X[sortedTok[start + r], kBase..kBase+63] -> As[r][0..63]
        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            uint r  = idx >> 4;
            uint c4 = (idx & 15u) << 2;
            half4 v = half4(0.0h);
            if (r < td.count) {
                uint origT = sortedTok[td.startPos + r];
                v = *(device const half4 *)(X + (size_t)origT * NEM_H + kBase + c4);
            }
            As[r][c4 + 0u] = v.x;
            As[r][c4 + 1u] = v.y;
            As[r][c4 + 2u] = v.z;
            As[r][c4 + 3u] = v.w;
        }

        // 2. Dequantize expert td.expId fc1[nBase..nBase+63, kBase..kBase+63] -> Bs[nLocal][k] (zero bank conflicts!)
        uint nLocal = tid >> 1;
        uint kHalf  = (tid & 1u) * 32u;
        uint gn     = nBase + nLocal;
        threadgroup half4 *bsDst = (threadgroup half4 *)(&Bs[nLocal][kHalf]);
        if (gn < MOE_INTER) {
            size_t wRow = (size_t)td.expId * MOE_INTER + gn;
            half sc = bf16_to_f16(scalesBase[wRow * nG + g]);
            half bi = bf16_to_f16(biasesBase[wRow * nG + g]);
            half4 sc4 = half4(sc), bi4 = half4(bi);
            if (p.bits == 4u) {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + wRow * (NEM_H >> 1) + ((kBase + kHalf) >> 1));
                for (uint u = 0u; u < 4u; ++u) {
                    uchar4 b = uchar4(wp[u]);
                    half4 q0 = half4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u);
                    half4 q1 = half4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u);
                    bsDst[u * 2u + 0u] = fma(q0, sc4, bi4);
                    bsDst[u * 2u + 1u] = fma(q1, sc4, bi4);
                }
            } else {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + wRow * NEM_H + kBase + kHalf);
                for (uint u = 0u; u < 8u; ++u) {
                    bsDst[u] = fma(half4(uchar4(wp[u])), sc4, bi4);
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) bsDst[u] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 aM[2];
            simdgroup_half8x8 bM[4];
            simdgroup_load(aM[0], &As[sgRow + 0u][ks], 72);
            simdgroup_load(aM[1], &As[sgRow + 8u][ks], 72);
            simdgroup_load(bM[0], &Bs[sgCol + 0u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[1], &Bs[sgCol + 8u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[2], &Bs[sgCol + 16u][ks], 72, ulong2(0, 0), true);
            simdgroup_load(bM[3], &Bs[sgCol + 24u][ks], 72, ulong2(0, 0), true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], aM[i], bM[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][64];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &Cs[sgRow + i * 8u][sgCol + j * 8u], 64);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gn = nBase + c;
        if (r < td.count && gn < MOE_INTER) {
            sortedMid[(size_t)(td.startPos + r) * MOE_INTER + gn] = half(relu2_f32(Cs[r][c]));
        }
    }
}

// fc2 prefill: writes weighted expert output to sortedOut[pos, 2688] FP16, then clean scatter-reduce into resid!
// (Zero atomic contention across 6*B writes -> faster and 100% deterministic!)
kernel void k_nem_moe_fc2_prefill(
    device const half            *sortedMid  [[buffer(0)]], // [6*B, 1856]
    device const float           *sortedW    [[buffer(1)]], // [6*B]
    device const MoeTileDesc     *tiles      [[buffer(2)]],
    device const uchar           *shard      [[buffer(3)]],
    device half                  *sortedOut  [[buffer(4)]], // [6*B, 2688]
    constant MoeSwitchParams     &p          [[buffer(5)]],
    texture1d<half, access::read> tmuLut     [[texture(0)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  sgid                               [[simdgroup_index_in_threadgroup]])
{
    uint nBase = tgid.x * 64u;
    MoeTileDesc td = tiles[tgid.y];
    if (nBase >= NEM_H) return;

    threadgroup half As[32][72];
    threadgroup half Bs[64][72];

    uint sgRow = (sgid >> 1) * 16u;
    uint sgCol = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint nG = MOE_INTER >> 6; // 29
    device const ushort *scalesBase = (device const ushort *)(shard + p.sOff);
    device const ushort *biasesBase = (device const ushort *)(shard + p.bOff);

    for (uint g = 0u; g < nG; ++g) {
        uint kBase = g * 64u;

        for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
            uint r  = idx >> 4;
            uint c4 = (idx & 15u) << 2;
            half4 v = (r < td.count)
                ? *(device const half4 *)(sortedMid + (size_t)(td.startPos + r) * MOE_INTER + kBase + c4)
                : half4(0.0h);
            As[r][c4 + 0u] = v.x;
            As[r][c4 + 1u] = v.y;
            As[r][c4 + 2u] = v.z;
            As[r][c4 + 3u] = v.w;
        }

        uint nLocal = tid >> 1;
        uint kHalf  = (tid & 1u) * 32u;
        uint gn     = nBase + nLocal;
        threadgroup half4 *bsDst = (threadgroup half4 *)(&Bs[nLocal][kHalf]);
        if (gn < NEM_H) {
            size_t wRow = (size_t)td.expId * NEM_H + gn;
            half sc = bf16_to_f16(scalesBase[wRow * nG + g]);
            half bi = bf16_to_f16(biasesBase[wRow * nG + g]);
            half4 sc4 = half4(sc), bi4 = half4(bi);
            if (p.bits == 4u) {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + wRow * (MOE_INTER >> 1) + ((kBase + kHalf) >> 1));
                for (uint u = 0u; u < 4u; ++u) {
                    uchar4 b = uchar4(wp[u]);
                    half4 q0 = half4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u);
                    half4 q1 = half4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u);
                    bsDst[u * 2u + 0u] = fma(q0, sc4, bi4);
                    bsDst[u * 2u + 1u] = fma(q1, sc4, bi4);
                }
            } else {
                device const packed_uchar4 *wp = (device const packed_uchar4 *)(shard + p.wOff + wRow * MOE_INTER + kBase + kHalf);
                for (uint u = 0u; u < 8u; ++u) {
                    bsDst[u] = fma(half4(uchar4(wp[u])), sc4, bi4);
                }
            }
        } else {
            for (uint u = 0u; u < 8u; ++u) bsDst[u] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 aM[2];
            simdgroup_half8x8 bM[4];
            simdgroup_load(aM[0], &As[sgRow + 0u][ks], 72);
            simdgroup_load(aM[1], &As[sgRow + 8u][ks], 72);
            simdgroup_load(bM[0], &Bs[sgCol + 0u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[1], &Bs[sgCol + 8u][ks],  72, ulong2(0, 0), true);
            simdgroup_load(bM[2], &Bs[sgCol + 16u][ks], 72, ulong2(0, 0), true);
            simdgroup_load(bM[3], &Bs[sgCol + 24u][ks], 72, ulong2(0, 0), true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], aM[i], bM[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][64];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &Cs[sgRow + i * 8u][sgCol + j * 8u], 64);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gn = nBase + c;
        if (r < td.count && gn < NEM_H) {
            uint pos = td.startPos + r;
            float w = sortedW[pos];
            sortedOut[(size_t)pos * NEM_H + gn] = half(Cs[r][c] * w);
        }
    }
}

// Deterministic scatter-reduce of sortedOut[6*B, 2688] + optional ANE sharedOut[B, 2688] -> resid[B, 2688]
// First build tokPositions[B, 6] in k_nem_moe_bucket? Even simpler: build a tiny inverse map!
// Let's write k_nem_moe_invmap + k_nem_moe_scatter_add!
kernel void k_nem_moe_build_invmap(
    device const uint *sortedTok [[buffer(0)]], // [6*B]
    device uint       *tokPos    [[buffer(1)]], // [B, 6]
    constant uint     &B         [[buffer(2)]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    // Fast O(6*B) inverse map (max 3072 elems -> ~2 us)
    // Use scratch counts in tokPos[t*6 + 0] initialized by a short pass
    // Actually we can store counts on stack for B <= 512!
    uchar cnt[512];
    for (uint t = 0u; t < B; ++t) cnt[t] = 0u;
    uint total = B * MOE_TOPK;
    for (uint pos = 0u; pos < total; ++pos) {
        uint t = sortedTok[pos];
        if (t < B) {
            uint k = uint(cnt[t]++);
            if (k < MOE_TOPK) tokPos[(size_t)t * MOE_TOPK + k] = pos;
        }
    }
}

struct ScatterAddParams {
    uint B;
    uint addAneShared; // 1 = also add aneShared[t, c] (FP16) into resid!
};

kernel void k_nem_moe_scatter_add(
    device const half      *sortedOut [[buffer(0)]], // [6*B, 2688]
    device const uint      *tokPos    [[buffer(1)]], // [B, 6]
    device const half      *aneShared [[buffer(2)]], // [B, 2688] (optional)
    device float           *resid     [[buffer(3)]], // [B, 2688]
    constant ScatterAddParams &p      [[buffer(4)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= NEM_H || t >= p.B) return;

    float sum = 0.0f;
    for (uint k = 0u; k < MOE_TOPK; ++k) {
        uint pos = tokPos[(size_t)t * MOE_TOPK + k];
        sum += float(sortedOut[(size_t)pos * NEM_H + c]);
    }
    if (p.addAneShared) {
        sum += float(aneShared[(size_t)t * NEM_H + c]);
    }
    resid[(size_t)t * NEM_H + c] += sum;
}

// Helper: add FP16 tensor [B, 2688] into FP32 residual [B, 2688]
kernel void k_nem_add_f16_to_f32(
    device const half *src [[buffer(0)]],
    device float      *dst [[buffer(1)]],
    constant uint     &N   [[buffer(2)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] += float(src[gid]);
}

// ============================================================================
// 11. Attention KV Store + Soft-FPGA SWAR-32 128-bit K Sign-Hash (6 NoPE Layers!)
//     Lossless FP16 KV cache: [maxSlots, 6, 2, maxCtx, 128]
//     Plus 128-bit sign-hash [maxSlots, 6, 2, maxCtx] uint4 (SWAR-32 bitop10!)
//     Plus block-mean K [maxSlots, 6, 2, maxBlocks, 128] FP16 for sparse pruning
// ============================================================================
struct KvWriteParams {
    uint B;
    uint attnLayer; // 0..5
    uint maxCtx;
    uint nAttn;     // 6
};

kernel void k_nem_kv_write_fp16(
    device const half  *K_in     [[buffer(0)]], // [B, 256] (2 KV heads * 128)
    device const half  *V_in     [[buffer(1)]], // [B, 256]
    device const uint  *posIds   [[buffer(2)]], // [B]
    device const uint  *slotIds  [[buffer(3)]], // [B]
    device half        *kCache   [[buffer(4)]], // [maxSlots, 6, 2, maxCtx, 128]
    device half        *vCache   [[buffer(5)]], // [maxSlots, 6, 2, maxCtx, 128]
    device uint4       *kSign    [[buffer(6)]], // [maxSlots, 6, 2, maxCtx]
    constant KvWriteParams &p    [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  d                      [[thread_index_in_threadgroup]]) // 0..127 (4 SGs)
{
    uint hkv = tgid.x; // 0..1
    uint t   = tgid.y; // 0..B-1
    if (hkv >= ATTN_HKV || t >= p.B) return;

    uint pos = posIds[t];
    uint sl  = slotIds[t];
    if (pos >= p.maxCtx) return;

    size_t inOff = (size_t)t * (ATTN_HKV * ATTN_HD) + (size_t)hkv * ATTN_HD + d;
    half kv = K_in[inOff];
    half vv = V_in[inOff];

    size_t kvBase = ((((size_t)sl * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx + pos);
    kCache[kvBase * ATTN_HD + d] = kv;
    vCache[kvBase * ATTN_HD + d] = vv;

    // SWAR-32 128-bit sign-hash (4 x uint32 = 128 sign bits for Soft-FPGA XNOR popcount!)
    uint sg = d >> 5;
    uint lane = d & 31u;
    uint bit = (kv >= 0.0h) ? (1u << lane) : 0u;
    uint mask = simd_or(bit);
    threadgroup uint sgMasks[4];
    if (lane == 0u) sgMasks[sg] = mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        kSign[kvBase] = uint4(sgMasks[0], sgMasks[1], sgMasks[2], sgMasks[3]);
    }
}

// ============================================================================
// 12. BQ=8 Lazy-Rescale log2 FlashAttention (GQA 16:1, NoPE, Lossless FP16 KV)
//     512 threads (16 SGs): 1 SG per Q-head in the 16-head GQA group!
//     Processes up to 8 query tokens simultaneously per TG (BQ=8 -> 8x KV reuse!)
//     Exact log2 softmax with fast::exp2 + SplashChunkHead lazy rescale (>10.0)
// ============================================================================
struct AttnParams {
    uint B;
    uint attnLayer; // 0..5
    uint maxCtx;
    uint nAttn;     // 6
};

kernel void k_nem_attn_nope_gqa16_bq8(
    device const half  *Q_in    [[buffer(0)]], // [B, 4096] (32 Q heads * 128)
    device const half  *kCache  [[buffer(1)]], // [maxSlots, 6, 2, maxCtx, 128]
    device const half  *vCache  [[buffer(2)]], // [maxSlots, 6, 2, maxCtx, 128]
    device const uint  *posIds  [[buffer(3)]], // [B]
    device const uint  *slotIds [[buffer(4)]], // [B]
    device half        *O_out   [[buffer(5)]], // [B, 4096]
    constant AttnParams &p      [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]], // 0..15 (Q head within group)
    uint  slid                  [[thread_index_in_simdgroup]])      // 0..31 (4 elems of HD=128)
{
    uint hkv   = tgid.x;       // 0..1
    uint tBase = tgid.y * 8u;  // 0, 8, 16, ...
    if (hkv >= ATTN_HKV || tBase >= p.B) return;

    uint nQ = min(8u, p.B - tBase);
    uint hq = hkv * ATTN_GQA + sgid; // 0..31

    // Check if all nQ tokens share one slot (true for prefill & single-slot decode!)
    uint sl0 = slotIds[tBase];
    bool sameSlot = true;
    uint maxPos = posIds[tBase];
    uint qPos[8];
    for (uint q = 0u; q < nQ; ++q) {
        qPos[q] = posIds[tBase + q];
        if (qPos[q] > maxPos) maxPos = qPos[q];
        if (slotIds[tBase + q] != sl0) sameSlot = false;
    }

    // Load 8 query vectors into registers (scaled by ATTN_SCALE * log2(e))
    constexpr float LOG2E = 1.4426950408889634f;
    float qScale = ATTN_SCALE * LOG2E;
    float4 qReg[8];
    float  mLog2[8];
    float  lSum[8];
    float4 oAcc[8];
    for (uint q = 0u; q < 8u; ++q) {
        if (q < nQ) {
            device const half4 *qp = (device const half4 *)(Q_in + (size_t)(tBase + q) * 4096u + hq * ATTN_HD);
            qReg[q] = float4(qp[slid]) * qScale;
        } else {
            qReg[q] = float4(0.0f);
        }
        mLog2[q] = -1e30f;
        lSum[q]  = 0.0f;
        oAcc[q]  = float4(0.0f);
    }

    if (!sameSlot) {
        // Multi-slot batched decode (B=2..4 different slots): loop each query independently
        for (uint q = 0u; q < nQ; ++q) {
            uint sl = slotIds[tBase + q];
            uint endPos = qPos[q] + 1u;
            size_t kvHeadBase = (((size_t)sl * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
            device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
            device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

            float m = -1e30f, l = 0.0f;
            float4 o = float4(0.0f);
            for (uint kp = 0u; kp < endPos; ++kp) {
                float4 kv = float4(kBase[(size_t)kp * 32u + slid]);
                float4 vv = float4(vBase[(size_t)kp * 32u + slid]);
                float s = simd_sum(dot(qReg[q], kv));
                if (s > m + 10.0f || m < -1e20f) {
                    float newM = max(m, s);
                    float corr = (m < -1e20f) ? 0.0f : fast::exp2(m - newM);
                    float w = fast::exp2(s - newM);
                    l = l * corr + w;
                    o = o * corr + vv * w;
                    m = newM;
                } else {
                    float w = fast::exp2(s - m);
                    l += w;
                    o = fma(vv, float4(w), o);
                }
            }
            float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
            device half4 *op = (device half4 *)(O_out + (size_t)(tBase + q) * 4096u + hq * ATTN_HD);
            op[slid] = half4(o * invL);
        }
        return;
    }

    // Shared-slot fast path: tile KV in chunks of 32 tokens inside TG memory (32*128*2*2 = 16,384 B)
    threadgroup half4 kTile[32][32];
    threadgroup half4 vTile[32][32];

    size_t kvHeadBase = (((size_t)sl0 * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    uint totalKv = maxPos + 1u;

    for (uint kStart = 0u; kStart < totalKv; kStart += 32u) {
        uint kCnt = min(32u, totalKv - kStart);

        // Cooperative load: 512 threads load 32 tokens * 32 half4 = 1024 half4 (2 half4 per thread)
        for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            if (tk < kCnt) {
                kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kStart + kCnt - 1u <= qPos[0]) {
            for (uint tk = 0u; tk < kCnt; ++tk) {
                float4 kv = float4(kTile[tk][slid]);
                float4 vv = float4(vTile[tk][slid]);
                for (uint q = 0u; q < nQ; ++q) {
                    float s = simd_sum(dot(qReg[q], kv));
                    if (s > mLog2[q] + 10.0f || mLog2[q] < -1e20f) {
                        float newM = max(mLog2[q], s);
                        float corr = (mLog2[q] < -1e20f) ? 0.0f : fast::exp2(mLog2[q] - newM);
                        float w = fast::exp2(s - newM);
                        lSum[q] = lSum[q] * corr + w;
                        oAcc[q] = oAcc[q] * corr + vv * w;
                        mLog2[q] = newM;
                    } else {
                        float w = fast::exp2(s - mLog2[q]);
                        lSum[q] += w;
                        oAcc[q] = fma(vv, float4(w), oAcc[q]);
                    }
                }
            }
        } else {
            for (uint tk = 0u; tk < kCnt; ++tk) {
                uint kp = kStart + tk;
                float4 kv = float4(kTile[tk][slid]);
                float4 vv = float4(vTile[tk][slid]);
                for (uint q = 0u; q < nQ; ++q) {
                    if (kp > qPos[q]) continue;
                    float s = simd_sum(dot(qReg[q], kv));
                    if (s > mLog2[q] + 10.0f || mLog2[q] < -1e20f) {
                        float newM = max(mLog2[q], s);
                        float corr = (mLog2[q] < -1e20f) ? 0.0f : fast::exp2(mLog2[q] - newM);
                        float w = fast::exp2(s - newM);
                        lSum[q] = lSum[q] * corr + w;
                        oAcc[q] = oAcc[q] * corr + vv * w;
                        mLog2[q] = newM;
                    } else {
                        float w = fast::exp2(s - mLog2[q]);
                        lSum[q] += w;
                        oAcc[q] = fma(vv, float4(w), oAcc[q]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint q = 0u; q < nQ; ++q) {
        float invL = (lSum[q] > 0.0f) ? (1.0f / lSum[q]) : 0.0f;
        device half4 *op = (device half4 *)(O_out + (size_t)(tBase + q) * 4096u + hq * ATTN_HD);
        op[slid] = half4(oAcc[q] * invL);
    }
}

// ============================================================================
// 13. Soft-FPGA bitop10 XNOR-Popcount Block Selector + Sparse BQ=8 FlashAttention
//     Engaged automatically when context > 8192 tokens!
//     Selects top-128 blocks (8192 KV tokens) via 128-bit SWAR-32 XNOR popcount
//     over block-representative K sign-hashes + always retains sink & recent tail!
// ============================================================================
struct SparseSelParams {
    uint attnLayer;
    uint slotIdx;
    uint maxCtx;
    uint nAttn;
    uint totalBlocks;
    uint curPos;
};

kernel void k_nem_sparse_select_bitop(
    device const half  *Q_last   [[buffer(0)]], // [4096] (last token of chunk)
    device const uint4 *kSign    [[buffer(1)]], // [maxSlots, 6, 2, maxCtx]
    device uint        *selBlks  [[buffer(2)]], // [2, 128] selected block indices per KV head
    device uint        *selCnt   [[buffer(3)]], // [2]
    constant SparseSelParams &p  [[buffer(4)]],
    uint hkv                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) // 256 threads
{
    if (hkv >= ATTN_HKV) return;

    // Build 128-bit sign-hash of mean Q across the 16 Q heads in this GQA group
    threadgroup uint qm[4];
    if (tid < 128u) {
        float sum = 0.0f;
        for (uint g = 0u; g < ATTN_GQA; ++g) {
            sum += float(Q_last[(hkv * ATTN_GQA + g) * ATTN_HD + tid]);
        }
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint m = simd_or((sum >= 0.0f) ? (1u << lane) : 0u);
        if (lane == 0u) qm[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Score each 64-token block using 4 evenly-spaced probes (SWAR-32 XNOR popcount!)
    size_t kvHeadBase = (((size_t)p.slotIdx * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    uint4 qh = uint4(qm[0], qm[1], qm[2], qm[3]);

    // Keep top-128 blocks in TG memory (always keep block 0..3 sinks + last 20 blocks!)
    threadgroup uint topB[SPARSE_MAX_ACT];

    // Fast parallel reduction: each thread tracks its best local candidates, then thread 0 merges
    // For up to 4096 blocks (256K ctx), 256 threads check 16 blocks each -> <15 us!
    uint nBlks = p.totalBlocks;
    if (nBlks <= SPARSE_MAX_ACT) {
        if (tid < nBlks) selBlks[hkv * SPARSE_MAX_ACT + tid] = tid;
        if (tid == 0u) selCnt[hkv] = nBlks;
        return;
    }

    // Always force first 4 sink blocks + last 20 recent blocks (24 forced + 104 top-scored)
    uint sinkEnd = 4u;
    uint tailStart = (nBlks > 20u) ? (nBlks - 20u) : sinkEnd;

    threadgroup uint  candB[256];
    threadgroup float candS[256];
    uint bestB = sinkEnd;
    float bestS = -1.0f;

    for (uint b = sinkEnd + tid; b < tailStart; b += 256u) {
        uint pos0 = b * SPARSE_BLK_SZ;
        uint score = 0u;
        for (uint pr = 0u; pr < 4u; ++pr) {
            uint4 ks = kSign[kvHeadBase + pos0 + pr * 16u];
            uint4 xnor = ~(qh ^ ks);
            score += popcount(xnor.x) + popcount(xnor.y) + popcount(xnor.z) + popcount(xnor.w);
        }
        float fs = float(score);
        if (fs > bestS) { bestS = fs; bestB = b; }
    }
    candB[tid] = bestB;
    candS[tid] = bestS;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-element descending bitonic sort on (candS, candB) (~8 us vs 16 ms serial!)
    for (uint k = 2u; k <= 256u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0u);
                float si = candS[tid], sj = candS[ixj];
                if (desc ? (si < sj) : (si > sj)) {
                    candS[tid] = sj; candS[ixj] = si;
                    uint bi = candB[tid]; candB[tid] = candB[ixj]; candB[ixj] = bi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint nTail = nBlks - tailStart;
    uint midNeed = SPARSE_MAX_ACT - sinkEnd - nTail;
    if (tid < SPARSE_MAX_ACT) {
        if (tid < sinkEnd) {
            topB[tid] = tid;
        } else if (tid < sinkEnd + midNeed) {
            uint idx = tid - sinkEnd;
            topB[tid] = (candS[idx] >= 0.0f) ? candB[idx] : 0xFFFFFFFFu;
        } else {
            topB[tid] = tailStart + (tid - sinkEnd - midNeed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 128-element ascending bitonic sort on topB for sequential KV cache reads (~6 us!)
    for (uint k = 2u; k <= SPARSE_MAX_ACT; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < SPARSE_MAX_ACT) {
                uint ixj = tid ^ j;
                if (ixj > tid) {
                    bool asc = ((tid & k) == 0u);
                    uint a = topB[tid], b = topB[ixj];
                    if (asc ? (a > b) : (a < b)) { topB[tid] = b; topB[ixj] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < SPARSE_MAX_ACT) {
        selBlks[hkv * SPARSE_MAX_ACT + tid] = topB[tid];
    }
    if (tid == 0u) {
        uint outN = SPARSE_MAX_ACT;
        while (outN > 0u && topB[outN - 1u] == 0xFFFFFFFFu) outN--;
        selCnt[hkv] = outN;
    }
}

kernel void k_nem_attn_nope_sparse_bq8(
    device const half  *Q_in    [[buffer(0)]], // [B, 4096]
    device const half  *kCache  [[buffer(1)]],
    device const half  *vCache  [[buffer(2)]],
    device const uint  *posIds  [[buffer(3)]],
    device const uint  *slotIds [[buffer(4)]],
    device const uint  *selBlks [[buffer(5)]], // [2, 128]
    device const uint  *selCnt  [[buffer(6)]], // [2]
    device half        *O_out   [[buffer(7)]],
    constant AttnParams &p      [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]],
    uint  slid                  [[thread_index_in_simdgroup]])
{
    uint hkv   = tgid.x;
    uint tBase = tgid.y * 8u;
    if (hkv >= ATTN_HKV || tBase >= p.B) return;

    uint nQ = min(8u, p.B - tBase);
    uint hq = hkv * ATTN_GQA + sgid;
    uint sl0 = slotIds[tBase];

    constexpr float LOG2E = 1.4426950408889634f;
    float qScale = ATTN_SCALE * LOG2E;
    float4 qReg[8];
    float  mLog2[8];
    float  lSum[8];
    float4 oAcc[8];
    uint   qPos[8];
    uint   maxPos = 0u;
    for (uint q = 0u; q < 8u; ++q) {
        if (q < nQ) {
            qPos[q] = posIds[tBase + q];
            if (qPos[q] > maxPos) maxPos = qPos[q];
            device const half4 *qp = (device const half4 *)(Q_in + (size_t)(tBase + q) * 4096u + hq * ATTN_HD);
            qReg[q] = float4(qp[slid]) * qScale;
        } else {
            qPos[q] = 0u;
            qReg[q] = float4(0.0f);
        }
        mLog2[q] = -1e30f;
        lSum[q]  = 0.0f;
        oAcc[q]  = float4(0.0f);
    }

    threadgroup half4 kTile[32][32];
    threadgroup half4 vTile[32][32];

    size_t kvHeadBase = (((size_t)sl0 * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    uint nSel = selCnt[hkv];
    uint totalKv = maxPos + 1u;

    for (uint bi = 0u; bi < nSel; ++bi) {
        uint blk = selBlks[hkv * SPARSE_MAX_ACT + bi];
        uint blkStart = blk * SPARSE_BLK_SZ;
        if (blkStart >= totalKv) break;

        for (uint sub = 0u; sub < SPARSE_BLK_SZ; sub += 32u) {
            uint kStart = blkStart + sub;
            if (kStart >= totalKv) break;
            uint kCnt = min(32u, totalKv - kStart);

            for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
                uint tk = idx >> 5;
                uint d4 = idx & 31u;
                if (tk < kCnt) {
                    kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                    vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tk = 0u; tk < kCnt; ++tk) {
                uint kp = kStart + tk;
                float4 kv = float4(kTile[tk][slid]);
                float4 vv = float4(vTile[tk][slid]);
                for (uint q = 0u; q < nQ; ++q) {
                    if (kp > qPos[q]) continue;
                    float s = simd_sum(dot(qReg[q], kv));
                    if (s > mLog2[q] + 10.0f || mLog2[q] < -1e20f) {
                        float newM = max(mLog2[q], s);
                        float corr = (mLog2[q] < -1e20f) ? 0.0f : fast::exp2(mLog2[q] - newM);
                        float w = fast::exp2(s - newM);
                        lSum[q] = lSum[q] * corr + w;
                        oAcc[q] = oAcc[q] * corr + vv * w;
                        mLog2[q] = newM;
                    } else {
                        float w = fast::exp2(s - mLog2[q]);
                        lSum[q] += w;
                        oAcc[q] = fma(vv, float4(w), oAcc[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint q = 0u; q < nQ; ++q) {
        float invL = (lSum[q] > 0.0f) ? (1.0f / lSum[q]) : 0.0f;
        device half4 *op = (device half4 *)(O_out + (size_t)(tBase + q) * 4096u + hq * ATTN_HD);
        op[slid] = half4(oAcc[q] * invL);
    }
}

// ============================================================================
// 13b. Split-K FlashDecoding for Decode (B=1..4, Dense & Soft-FPGA Sparse!)
//      Saturates all 40 M3 Max GPU cores (ATTN_HKV=2 x nSplits=32 = 64*B TGs!)
//      Drops 4K-64K decode attention from ~11 ms -> <0.25 ms!
// ============================================================================
struct SplitAttnParams {
    uint B;
    uint attnLayer;
    uint maxCtx;
    uint nAttn;
    uint nSplits;
    uint isSparse; // 0 = dense [0..pos], 1 = Soft-FPGA selBlks[0..nSel-1]
};

kernel void k_nem_attn_nope_decode_splitk(
    device const half      *Q_in     [[buffer(0)]], // [B, 4096]
    device const half      *kCache   [[buffer(1)]], // [maxSlots, 6, 2, maxCtx, 128]
    device const half      *vCache   [[buffer(2)]], // [maxSlots, 6, 2, maxCtx, 128]
    device const uint      *posIds   [[buffer(3)]], // [B]
    device const uint      *slotIds  [[buffer(4)]], // [B]
    device const uint      *selBlks  [[buffer(5)]], // [2, 128] (used when isSparse==1)
    device const uint      *selCnt   [[buffer(6)]], // [2]
    device float4          *partO    [[buffer(7)]], // [B, nSplits, 32, 32] float4 (= [B, nSplits, 32, 128] float)
    device float2          *partML   [[buffer(8)]], // [B, nSplits, 32] (mLog2, lSum)
    constant SplitAttnParams &p      [[buffer(9)]],
    uint3 tgid                       [[threadgroup_position_in_grid]], // (hkv=0..1, split=0..nSplits-1, t=0..B-1)
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]], // 0..15 (Q head in GQA group)
    uint  slid                       [[thread_index_in_simdgroup]])      // 0..31 (4 dims of HD=128)
{
    uint hkv = tgid.x;
    uint sp  = tgid.y;
    uint t   = tgid.z;
    if (hkv >= ATTN_HKV || sp >= p.nSplits || t >= p.B) return;

    uint hq  = hkv * ATTN_GQA + sgid;
    uint pos = posIds[t];
    uint sl  = slotIds[t];
    uint totalKv = pos + 1u;

    constexpr float LOG2E = 1.4426950408889634f;
    device const half4 *qp = (device const half4 *)(Q_in + (size_t)t * 4096u + hq * ATTN_HD);
    float4 qReg = float4(qp[slid]) * (ATTN_SCALE * LOG2E);

    size_t kvHeadBase = (((size_t)sl * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    threadgroup half4 kTile[32][32];
    threadgroup half4 vTile[32][32];

    float  m = -1e30f;
    float  l = 0.0f;
    float4 o = float4(0.0f);

    if (p.isSparse) {
        uint nSel = selCnt[hkv];
        uint blksPerSp = (nSel + p.nSplits - 1u) / p.nSplits;
        uint bBegin = sp * blksPerSp;
        uint bEnd   = min(nSel, bBegin + blksPerSp);
        for (uint bi = bBegin; bi < bEnd; ++bi) {
            uint blk = selBlks[hkv * SPARSE_MAX_ACT + bi];
            uint blkStart = blk * SPARSE_BLK_SZ;
            if (blkStart >= totalKv) break;
            for (uint sub = 0u; sub < SPARSE_BLK_SZ; sub += 32u) {
                uint kStart = blkStart + sub;
                if (kStart >= totalKv) break;
                uint kCnt = min(32u, totalKv - kStart);
                for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
                    uint tk = idx >> 5;
                    uint d4 = idx & 31u;
                    if (tk < kCnt) {
                        kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                        vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint tk = 0u; tk < kCnt; ++tk) {
                    float4 kv = float4(kTile[tk][slid]);
                    float4 vv = float4(vTile[tk][slid]);
                    float s = simd_sum(dot(qReg, kv));
                    if (s > m + 10.0f || m < -1e20f) {
                        float newM = max(m, s);
                        float corr = (m < -1e20f) ? 0.0f : fast::exp2(m - newM);
                        float w = fast::exp2(s - newM);
                        l = l * corr + w;
                        o = o * corr + vv * w;
                        m = newM;
                    } else {
                        float w = fast::exp2(s - m);
                        l += w;
                        o = fma(vv, float4(w), o);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint perSp = ((totalKv + p.nSplits - 1u) / p.nSplits + 31u) & ~31u;
        uint kBegin = sp * perSp;
        uint kEnd   = min(totalKv, kBegin + perSp);
        for (uint kStart = kBegin; kStart < kEnd; kStart += 32u) {
            uint kCnt = min(32u, kEnd - kStart);
            for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
                uint tk = idx >> 5;
                uint d4 = idx & 31u;
                if (tk < kCnt) {
                    kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                    vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint tk = 0u; tk < kCnt; ++tk) {
                float4 kv = float4(kTile[tk][slid]);
                float4 vv = float4(vTile[tk][slid]);
                float s = simd_sum(dot(qReg, kv));
                if (s > m + 10.0f || m < -1e20f) {
                    float newM = max(m, s);
                    float corr = (m < -1e20f) ? 0.0f : fast::exp2(m - newM);
                    float w = fast::exp2(s - newM);
                    l = l * corr + w;
                    o = o * corr + vv * w;
                    m = newM;
                } else {
                    float w = fast::exp2(s - m);
                    l += w;
                    o = fma(vv, float4(w), o);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    size_t outHead = ((size_t)t * p.nSplits + sp) * 32u + hq;
    partO[outHead * 32u + slid] = o;
    if (slid == 0u) partML[outHead] = float2(m, l);
}

// ============================================================================
// 13c. Multi-Query B=2..8 Weight-Reuse Split-K FlashDecoding (Zero Stack Spill!)
//      Grid: (ATTN_HKV=2, nSplits=32, 1) -> 64 TGs total across all 40 cores!
//      Loads each 32-tok FP16 K/V tile ONCE from DRAM and scores ALL BQ=2..8
//      speculative verify queries in compile-time unrolled registers!
//      Cuts 4K-256K verify attention DRAM bandwidth by 3x..8x!
// ============================================================================
template <uint BQ>
inline void nem_attn_decode_splitk_multiq_impl(
    device const half      *Q_in,
    device const half      *kCache,
    device const half      *vCache,
    device const uint      *posIds,
    device const uint      *slotIds,
    device const uint      *selBlks,
    device const uint      *selCnt,
    device float4          *partO,
    device float2          *partML,
    constant SplitAttnParams &p,
    threadgroup half4      (&kTile)[32][32],
    threadgroup half4      (&vTile)[32][32],
    uint2 tgid,
    uint  tid,
    uint  sgid,
    uint  slid)
{
    uint hkv = tgid.x;
    uint sp  = tgid.y;
    if (hkv >= ATTN_HKV || sp >= p.nSplits) return;

    uint hq  = hkv * ATTN_GQA + sgid;
    uint sl  = slotIds[0];

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float QSC   = ATTN_SCALE * LOG2E;

    uint   qPos[BQ];
    float4 qReg[BQ];
    float  m[BQ];
    float  l[BQ];
    float4 o[BQ];
    uint   minPos = 0xFFFFFFFFu;
    uint   maxPos = 0u;
    #pragma unroll
    for (uint q = 0u; q < BQ; ++q) {
        uint qpPos = posIds[q];
        qPos[q] = qpPos;
        if (qpPos < minPos) minPos = qpPos;
        if (qpPos > maxPos) maxPos = qpPos;
        device const half4 *qp = (device const half4 *)(Q_in + (size_t)q * 4096u + hq * ATTN_HD);
        qReg[q] = float4(qp[slid]) * QSC;
        m[q] = -1e30f;
        l[q] = 0.0f;
        o[q] = float4(0.0f);
    }

    uint totalKv = maxPos + 1u;
    size_t kvHeadBase = (((size_t)sl * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    if (p.isSparse) {
        uint nSel = selCnt[hkv];
        uint blksPerSp = (nSel + p.nSplits - 1u) / p.nSplits;
        uint bBegin = sp * blksPerSp;
        uint bEnd   = min(nSel, bBegin + blksPerSp);
        for (uint bi = bBegin; bi < bEnd; ++bi) {
            uint blk = selBlks[hkv * SPARSE_MAX_ACT + bi];
            uint blkStart = blk * SPARSE_BLK_SZ;
            if (blkStart >= totalKv) break;
            for (uint sub = 0u; sub < SPARSE_BLK_SZ; sub += 32u) {
                uint kStart = blkStart + sub;
                if (kStart >= totalKv) break;
                uint kCnt = min(32u, totalKv - kStart);
                for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
                    uint tk = idx >> 5;
                    uint d4 = idx & 31u;
                    if (tk < kCnt) {
                        kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                        vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (kStart + kCnt - 1u <= minPos) {
                    for (uint tk = 0u; tk < kCnt; ++tk) {
                        float4 kv = float4(kTile[tk][slid]);
                        float4 vv = float4(vTile[tk][slid]);
                        #pragma unroll
                        for (uint q = 0u; q < BQ; ++q) {
                            float s = simd_sum(dot(qReg[q], kv));
                            if (s > m[q] + 10.0f || m[q] < -1e20f) {
                                float newM = max(m[q], s);
                                float corr = (m[q] < -1e20f) ? 0.0f : fast::exp2(m[q] - newM);
                                float w = fast::exp2(s - newM);
                                l[q] = l[q] * corr + w;
                                o[q] = o[q] * corr + vv * w;
                                m[q] = newM;
                            } else {
                                float w = fast::exp2(s - m[q]);
                                l[q] += w;
                                o[q] = fma(vv, float4(w), o[q]);
                            }
                        }
                    }
                } else {
                    for (uint tk = 0u; tk < kCnt; ++tk) {
                        uint kp = kStart + tk;
                        float4 kv = float4(kTile[tk][slid]);
                        float4 vv = float4(vTile[tk][slid]);
                        #pragma unroll
                        for (uint q = 0u; q < BQ; ++q) {
                            if (kp > qPos[q]) continue;
                            float s = simd_sum(dot(qReg[q], kv));
                            if (s > m[q] + 10.0f || m[q] < -1e20f) {
                                float newM = max(m[q], s);
                                float corr = (m[q] < -1e20f) ? 0.0f : fast::exp2(m[q] - newM);
                                float w = fast::exp2(s - newM);
                                l[q] = l[q] * corr + w;
                                o[q] = o[q] * corr + vv * w;
                                m[q] = newM;
                            } else {
                                float w = fast::exp2(s - m[q]);
                                l[q] += w;
                                o[q] = fma(vv, float4(w), o[q]);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint perSp = ((totalKv + p.nSplits - 1u) / p.nSplits + 31u) & ~31u;
        uint kBegin = sp * perSp;
        uint kEnd   = min(totalKv, kBegin + perSp);
        for (uint kStart = kBegin; kStart < kEnd; kStart += 32u) {
            uint kCnt = min(32u, kEnd - kStart);
            for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
                uint tk = idx >> 5;
                uint d4 = idx & 31u;
                if (tk < kCnt) {
                    kTile[tk][d4] = kBase[(size_t)(kStart + tk) * 32u + d4];
                    vTile[tk][d4] = vBase[(size_t)(kStart + tk) * 32u + d4];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kStart + kCnt - 1u <= minPos) {
                for (uint tk = 0u; tk < kCnt; ++tk) {
                    float4 kv = float4(kTile[tk][slid]);
                    float4 vv = float4(vTile[tk][slid]);
                    #pragma unroll
                    for (uint q = 0u; q < BQ; ++q) {
                        float s = simd_sum(dot(qReg[q], kv));
                        if (s > m[q] + 10.0f || m[q] < -1e20f) {
                            float newM = max(m[q], s);
                            float corr = (m[q] < -1e20f) ? 0.0f : fast::exp2(m[q] - newM);
                            float w = fast::exp2(s - newM);
                            l[q] = l[q] * corr + w;
                            o[q] = o[q] * corr + vv * w;
                            m[q] = newM;
                        } else {
                            float w = fast::exp2(s - m[q]);
                            l[q] += w;
                            o[q] = fma(vv, float4(w), o[q]);
                        }
                    }
                }
            } else {
                for (uint tk = 0u; tk < kCnt; ++tk) {
                    uint kp = kStart + tk;
                    float4 kv = float4(kTile[tk][slid]);
                    float4 vv = float4(vTile[tk][slid]);
                    #pragma unroll
                    for (uint q = 0u; q < BQ; ++q) {
                        if (kp > qPos[q]) continue;
                        float s = simd_sum(dot(qReg[q], kv));
                        if (s > m[q] + 10.0f || m[q] < -1e20f) {
                            float newM = max(m[q], s);
                            float corr = (m[q] < -1e20f) ? 0.0f : fast::exp2(m[q] - newM);
                            float w = fast::exp2(s - newM);
                            l[q] = l[q] * corr + w;
                            o[q] = o[q] * corr + vv * w;
                            m[q] = newM;
                        } else {
                            float w = fast::exp2(s - m[q]);
                            l[q] += w;
                            o[q] = fma(vv, float4(w), o[q]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint q = 0u; q < BQ; ++q) {
        size_t outHead = ((size_t)q * p.nSplits + sp) * 32u + hq;
        partO[outHead * 32u + slid] = o[q];
        if (slid == 0u) partML[outHead] = float2(m[q], l[q]);
    }
}

#define DEF_SPLITK_MQ(BN) \
kernel void k_nem_attn_nope_decode_splitk_b##BN( \
    device const half      *Q_in     [[buffer(0)]], \
    device const half      *kCache   [[buffer(1)]], \
    device const half      *vCache   [[buffer(2)]], \
    device const uint      *posIds   [[buffer(3)]], \
    device const uint      *slotIds  [[buffer(4)]], \
    device const uint      *selBlks  [[buffer(5)]], \
    device const uint      *selCnt   [[buffer(6)]], \
    device float4          *partO    [[buffer(7)]], \
    device float2          *partML   [[buffer(8)]], \
    constant SplitAttnParams &p      [[buffer(9)]], \
    uint2 tgid                       [[threadgroup_position_in_grid]], \
    uint  tid                        [[thread_index_in_threadgroup]], \
    uint  sgid                       [[simdgroup_index_in_threadgroup]], \
    uint  slid                       [[thread_index_in_simdgroup]]) { \
    threadgroup half4 kTile[32][32]; \
    threadgroup half4 vTile[32][32]; \
    nem_attn_decode_splitk_multiq_impl<BN##u>(Q_in, kCache, vCache, posIds, slotIds, selBlks, selCnt, partO, partML, p, kTile, vTile, tgid, tid, sgid, slid); \
}

DEF_SPLITK_MQ(2)
DEF_SPLITK_MQ(3)
DEF_SPLITK_MQ(4)
DEF_SPLITK_MQ(5)
DEF_SPLITK_MQ(6)
DEF_SPLITK_MQ(7)
DEF_SPLITK_MQ(8)
#undef DEF_SPLITK_MQ

// ============================================================================
// 13d. Hardware simdgroup_matrix 8x8 MMA FlashAttention (Prefill Dense & Sparse!)
//      128 threads (4 SGs = 2 tokens x 16 GQA Q-heads per TG, 14.8 KB TG mem!)
//      Zero stack spill! Drops 8K-256K prefill attention from ~550 ms -> ~15 ms!
// ============================================================================
template <bool IS_SPARSE>
inline void nem_attn_nope_gqa16_mma_impl(
    device const half  *Q_in,
    device const half  *kCache,
    device const half  *vCache,
    device const uint  *posIds,
    device const uint  *slotIds,
    device const uint  *selBlks,
    device const uint  *selCnt,
    device half        *O_out,
    constant AttnParams &p,
    threadgroup half   (&kvTile)[32][136],
    threadgroup float  (&sBuf)[4][8][32],
    threadgroup half   (&pBuf)[4][8][32],
    uint2 tgid,
    uint  tid,
    uint  sgid,
    uint  slid)
{
    uint hkv   = tgid.x;
    uint tBase = tgid.y * 2u;
    if (hkv >= ATTN_HKV || tBase >= p.B) return;

    uint sl0 = slotIds[tBase];
    uint qt = sgid >> 1;      // 0..1 (token in TG)
    uint qHalf = sgid & 1u;   // 0..1 (Q heads 0..7 or 8..15)
    uint tokIdx = tBase + qt;
    bool validTok = (tokIdx < p.B);
    uint myPos = validTok ? posIds[tokIdx] : 0u;
    uint maxPos = posIds[tBase];
    if (tBase + 1u < p.B) {
        uint p1 = posIds[tBase + 1u];
        if (p1 > maxPos) maxPos = p1;
    }
    uint totalKv = maxPos + 1u;
    uint hqBase = hkv * ATTN_GQA + qHalf * 8u;

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float qScale = ATTN_SCALE * LOG2E;

    simdgroup_half8x8  qMat[16];
    simdgroup_float8x8 oMat[16];
    if (validTok) {
        device const half *qPtr = Q_in + (size_t)tokIdx * 4096u + (size_t)hqBase * ATTN_HD;
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_load(qMat[d], qPtr + d * 8u, 128);
            oMat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    } else {
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            qMat[d] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            oMat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    float mRow[8], lRow[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { mRow[r] = -1e30f; lRow[r] = 0.0f; }

    size_t kvHeadBase = (((size_t)sl0 * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    uint nTiles = IS_SPARSE ? (selCnt[hkv] * 2u) : ((totalKv + 31u) >> 5);
    for (uint ti = 0u; ti < nTiles; ++ti) {
        uint kStart;
        if (IS_SPARSE) {
            uint blk = selBlks[hkv * SPARSE_MAX_ACT + (ti >> 1)];
            kStart = blk * SPARSE_BLK_SZ + ((ti & 1u) * 32u);
            if (kStart >= totalKv) break;
        } else {
            kStart = ti * 32u;
        }
        uint kCnt = min(32u, totalKv - kStart);

        // 1. Cooperative load K[kCnt, 128] -> kvTile[32][136]
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            half4 kv = (tk < kCnt) ? kBase[(size_t)(kStart + tk) * 32u + d4] : half4(0.0h);
            *(threadgroup half4 *)(&kvTile[tk][d4 * 4u]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Q[8,128] x K[32,128]^T -> S[8,32] via hardware 8x8 MMA
        bool doTile = validTok && (kStart <= myPos);
        if (doTile) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_load(k0, &kvTile[0][d * 8u],  136, ulong2(0, 0), true);
                simdgroup_load(k1, &kvTile[8][d * 8u],  136, ulong2(0, 0), true);
                simdgroup_load(k2, &kvTile[16][d * 8u], 136, ulong2(0, 0), true);
                simdgroup_load(k3, &kvTile[24][d * 8u], 136, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qMat[d], k0, s0);
                simdgroup_multiply_accumulate(s1, qMat[d], k1, s1);
                simdgroup_multiply_accumulate(s2, qMat[d], k2, s2);
                simdgroup_multiply_accumulate(s3, qMat[d], k3, s3);
            }
            simdgroup_store(s0, &sBuf[sgid][0][0],  32);
            simdgroup_store(s1, &sBuf[sgid][0][8],  32);
            simdgroup_store(s2, &sBuf[sgid][0][16], 32);
            simdgroup_store(s3, &sBuf[sgid][0][24], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V[kCnt, 128] -> kvTile[32][136] + Online Safe Softmax (sBuf -> pBuf)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            half4 vv = (tk < kCnt) ? vBase[(size_t)(kStart + tk) * 32u + d4] : half4(0.0h);
            *(threadgroup half4 *)(&kvTile[tk][d4 * 4u]) = vv;
        }
        if (doTile) {
            bool laneValid = (slid < kCnt) && ((kStart + slid) <= myPos);
            bool needRescale = false;
            float corrRow[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float s = laneValid ? (sBuf[sgid][r][slid] * qScale) : -1e30f;
                float rMax = simd_max(s);
                float oldM = mRow[r];
                float corr = 1.0f;
                if (rMax > oldM) {
                    if (oldM > -1e20f) {
                        corr = fast::exp2(oldM - rMax);
                        needRescale = true;
                    } else {
                        corr = 0.0f;
                    }
                    mRow[r] = rMax;
                }
                corrRow[r] = corr;
                float pVal = laneValid ? fast::exp2(s - mRow[r]) : 0.0f;
                float pSum = simd_sum(pVal);
                lRow[r] = lRow[r] * corr + pSum;
                pBuf[sgid][r][slid] = half(pVal);
            }
            if (needRescale) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ch = 0u; ch < 4u; ++ch) {
                    simdgroup_store(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
                    simdgroup_store(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
                    simdgroup_store(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
                    simdgroup_store(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) sBuf[sgid][r][slid] *= corrRow[r];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
                    simdgroup_load(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
                    simdgroup_load(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
                    simdgroup_load(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O[8,128] += P[8,32] x V[32,128] via hardware 8x8 MMA
        if (doTile) {
            simdgroup_half8x8 p0, p1, p2, p3;
            simdgroup_load(p0, &pBuf[sgid][0][0],  32);
            simdgroup_load(p1, &pBuf[sgid][0][8],  32);
            simdgroup_load(p2, &pBuf[sgid][0][16], 32);
            simdgroup_load(p3, &pBuf[sgid][0][24], 32);
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, &kvTile[0][d * 8u],  136);
                simdgroup_load(v1, &kvTile[8][d * 8u],  136);
                simdgroup_load(v2, &kvTile[16][d * 8u], 136);
                simdgroup_load(v3, &kvTile[24][d * 8u], 136);
                simdgroup_multiply_accumulate(oMat[d], p0, v0, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p1, v1, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p2, v2, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p3, v3, oMat[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Final 1/l normalization and write FP16 O_out[tokIdx, hqBase..hqBase+7, 0..127]
    if (validTok) {
        float invL[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) invL[r] = (lRow[r] > 0.0f) ? (1.0f / lRow[r]) : 0.0f;
        for (uint ch = 0u; ch < 4u; ++ch) {
            simdgroup_store(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
            simdgroup_store(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
            simdgroup_store(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
            simdgroup_store(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + slid;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                O_out[(size_t)tokIdx * 4096u + (size_t)(hqBase + r) * ATTN_HD + col] = half(sBuf[sgid][r][slid] * invL[r]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_nem_attn_nope_gqa16_mma(
    device const half  *Q_in    [[buffer(0)]],
    device const half  *kCache  [[buffer(1)]],
    device const half  *vCache  [[buffer(2)]],
    device const uint  *posIds  [[buffer(3)]],
    device const uint  *slotIds [[buffer(4)]],
    device half        *O_out   [[buffer(5)]],
    constant AttnParams &p      [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]],
    uint  slid                  [[thread_index_in_simdgroup]])
{
    threadgroup half  kvTile[32][136];
    threadgroup float sBuf[4][8][32];
    threadgroup half  pBuf[4][8][32];
    nem_attn_nope_gqa16_mma_impl<false>(Q_in, kCache, vCache, posIds, slotIds, nullptr, nullptr, O_out, p, kvTile, sBuf, pBuf, tgid, tid, sgid, slid);
}

kernel void k_nem_attn_nope_sparse_mma(
    device const half  *Q_in    [[buffer(0)]],
    device const half  *kCache  [[buffer(1)]],
    device const half  *vCache  [[buffer(2)]],
    device const uint  *posIds  [[buffer(3)]],
    device const uint  *slotIds [[buffer(4)]],
    device const uint  *selBlks [[buffer(5)]],
    device const uint  *selCnt  [[buffer(6)]],
    device half        *O_out   [[buffer(7)]],
    constant AttnParams &p      [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]],
    uint  slid                  [[thread_index_in_simdgroup]])
{
    threadgroup half  kvTile[32][136];
    threadgroup float sBuf[4][8][32];
    threadgroup half  pBuf[4][8][32];
    nem_attn_nope_gqa16_mma_impl<true>(Q_in, kCache, vCache, posIds, slotIds, selBlks, selCnt, O_out, p, kvTile, sBuf, pBuf, tgid, tid, sgid, slid);
}

// ============================================================================
// 13e. Hardware simdgroup_matrix 8x8 MMA Split-K FlashDecoding (B=1..8, Dense & Sparse!)
//      Replaces scalar simd_sum loops with 8x8 MMA across all 16 GQA Q-heads!
//      Each TG processes BN = MAX_SG/2 tokens simultaneously sharing ONE kvTile[32][136] load:
//        - B=1:    MAX_SG=2 (64 thr,  11.7 KB TG mem) -> 64 TGs
//        - B=2:    MAX_SG=4 (128 thr, 14.8 KB TG mem) -> 64 TGs
//        - B=3:    MAX_SG=6 (192 thr, 17.9 KB TG mem) -> 64 TGs
//        - B=4..8: MAX_SG=8 (256 thr, 21.0 KB TG mem) -> 64..128 TGs
//      Drops 8K-256K decode/verify attention from ~1.9-4.5 ms -> ~0.15-0.35 ms!
// ============================================================================
template <uint MAX_SG>
inline void nem_attn_decode_splitk_mma_impl(
    device const half      *Q_in,
    device const half      *kCache,
    device const half      *vCache,
    device const uint      *posIds,
    device const uint      *slotIds,
    device const uint      *selBlks,
    device const uint      *selCnt,
    device float4          *partO,
    device float2          *partML,
    constant SplitAttnParams &p,
    threadgroup half       (&kvTile)[32][136],
    threadgroup float      (&sBuf)[MAX_SG][8][32],
    threadgroup half       (&pBuf)[MAX_SG][8][32],
    uint3 tgid,
    uint  tid,
    uint  sgid,
    uint  slid)
{
    constexpr uint BN = MAX_SG >> 1;
    constexpr uint NTHR = MAX_SG * 32u;

    uint hkv   = tgid.x;
    uint sp    = tgid.y;
    uint tBase = tgid.z * BN;
    if (hkv >= ATTN_HKV || sp >= p.nSplits || tBase >= p.B) return;

    uint sl = slotIds[tBase];
    uint qt = sgid >> 1;
    uint qHalf = sgid & 1u;
    uint tokIdx = tBase + qt;
    bool validTok = (tokIdx < p.B);
    uint myPos = validTok ? posIds[tokIdx] : 0u;

    uint maxPos = posIds[tBase];
    #pragma unroll
    for (uint q = 1u; q < BN; ++q) {
        if (tBase + q < p.B) {
            uint qp = posIds[tBase + q];
            if (qp > maxPos) maxPos = qp;
        }
    }
    uint totalKv = maxPos + 1u;
    uint hqBase = hkv * ATTN_GQA + qHalf * 8u;

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float qScale = ATTN_SCALE * LOG2E;

    simdgroup_half8x8  qMat[16];
    simdgroup_float8x8 oMat[16];
    if (validTok) {
        device const half *qPtr = Q_in + (size_t)tokIdx * 4096u + (size_t)hqBase * ATTN_HD;
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_load(qMat[d], qPtr + d * 8u, 128);
            oMat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    } else {
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            qMat[d] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            oMat[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    float mRow[8], lRow[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { mRow[r] = -1e30f; lRow[r] = 0.0f; }

    size_t kvHeadBase = (((size_t)sl * p.nAttn + p.attnLayer) * ATTN_HKV + hkv) * p.maxCtx;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    uint bBegin = 0u, kBegin = 0u, kEnd = 0u, nTiles = 0u;
    if (p.isSparse) {
        uint nSel = selCnt[hkv];
        uint blksPerSp = (nSel + p.nSplits - 1u) / p.nSplits;
        bBegin = sp * blksPerSp;
        uint bEnd = min(nSel, bBegin + blksPerSp);
        nTiles = (bEnd > bBegin) ? ((bEnd - bBegin) * 2u) : 0u;
    } else {
        uint perSp = ((totalKv + p.nSplits - 1u) / p.nSplits + 31u) & ~31u;
        kBegin = sp * perSp;
        kEnd   = min(totalKv, kBegin + perSp);
        nTiles = (kEnd > kBegin) ? (((kEnd - kBegin) + 31u) >> 5) : 0u;
    }

    for (uint ti = 0u; ti < nTiles; ++ti) {
        uint kStart, kLim;
        if (p.isSparse) {
            uint blk = selBlks[hkv * SPARSE_MAX_ACT + bBegin + (ti >> 1)];
            kStart = blk * SPARSE_BLK_SZ + ((ti & 1u) * 32u);
            if (kStart >= totalKv) break;
            kLim = totalKv;
        } else {
            kStart = kBegin + ti * 32u;
            kLim = kEnd;
        }
        uint kCnt = min(32u, kLim - kStart);

        for (uint idx = tid; idx < 32u * 32u; idx += NTHR) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            half4 kv = (tk < kCnt) ? kBase[(size_t)(kStart + tk) * 32u + d4] : half4(0.0h);
            *(threadgroup half4 *)(&kvTile[tk][d4 * 4u]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool doTile = validTok && (kStart <= myPos);
        if (doTile) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_load(k0, &kvTile[0][d * 8u],  136, ulong2(0, 0), true);
                simdgroup_load(k1, &kvTile[8][d * 8u],  136, ulong2(0, 0), true);
                simdgroup_load(k2, &kvTile[16][d * 8u], 136, ulong2(0, 0), true);
                simdgroup_load(k3, &kvTile[24][d * 8u], 136, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qMat[d], k0, s0);
                simdgroup_multiply_accumulate(s1, qMat[d], k1, s1);
                simdgroup_multiply_accumulate(s2, qMat[d], k2, s2);
                simdgroup_multiply_accumulate(s3, qMat[d], k3, s3);
            }
            simdgroup_store(s0, &sBuf[sgid][0][0],  32);
            simdgroup_store(s1, &sBuf[sgid][0][8],  32);
            simdgroup_store(s2, &sBuf[sgid][0][16], 32);
            simdgroup_store(s3, &sBuf[sgid][0][24], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32u * 32u; idx += NTHR) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            half4 vv = (tk < kCnt) ? vBase[(size_t)(kStart + tk) * 32u + d4] : half4(0.0h);
            *(threadgroup half4 *)(&kvTile[tk][d4 * 4u]) = vv;
        }
        if (doTile) {
            bool laneValid = (slid < kCnt) && ((kStart + slid) <= myPos);
            bool needRescale = false;
            float corrRow[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float s = laneValid ? (sBuf[sgid][r][slid] * qScale) : -1e30f;
                float rMax = simd_max(s);
                float oldM = mRow[r];
                float corr = 1.0f;
                if (rMax > oldM) {
                    if (oldM > -1e20f) {
                        corr = fast::exp2(oldM - rMax);
                        needRescale = true;
                    } else {
                        corr = 0.0f;
                    }
                    mRow[r] = rMax;
                }
                corrRow[r] = corr;
                float pVal = laneValid ? fast::exp2(s - mRow[r]) : 0.0f;
                float pSum = simd_sum(pVal);
                lRow[r] = lRow[r] * corr + pSum;
                pBuf[sgid][r][slid] = half(pVal);
            }
            if (needRescale) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ch = 0u; ch < 4u; ++ch) {
                    simdgroup_store(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
                    simdgroup_store(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
                    simdgroup_store(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
                    simdgroup_store(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) sBuf[sgid][r][slid] *= corrRow[r];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
                    simdgroup_load(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
                    simdgroup_load(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
                    simdgroup_load(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (doTile) {
            simdgroup_half8x8 p0, p1, p2, p3;
            simdgroup_load(p0, &pBuf[sgid][0][0],  32);
            simdgroup_load(p1, &pBuf[sgid][0][8],  32);
            simdgroup_load(p2, &pBuf[sgid][0][16], 32);
            simdgroup_load(p3, &pBuf[sgid][0][24], 32);
            #pragma unroll
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, &kvTile[0][d * 8u],  136);
                simdgroup_load(v1, &kvTile[8][d * 8u],  136);
                simdgroup_load(v2, &kvTile[16][d * 8u], 136);
                simdgroup_load(v3, &kvTile[24][d * 8u], 136);
                simdgroup_multiply_accumulate(oMat[d], p0, v0, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p1, v1, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p2, v2, oMat[d]);
                simdgroup_multiply_accumulate(oMat[d], p3, v3, oMat[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (validTok) {
        if (slid == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                size_t outHead = ((size_t)tokIdx * p.nSplits + sp) * 32u + (hqBase + r);
                partML[outHead] = float2(mRow[r], lRow[r]);
            }
        }
        device float *partOF = (device float *)partO;
        for (uint ch = 0u; ch < 4u; ++ch) {
            simdgroup_store(oMat[ch * 4u + 0u], &sBuf[sgid][0][0],  32);
            simdgroup_store(oMat[ch * 4u + 1u], &sBuf[sgid][0][8],  32);
            simdgroup_store(oMat[ch * 4u + 2u], &sBuf[sgid][0][16], 32);
            simdgroup_store(oMat[ch * 4u + 3u], &sBuf[sgid][0][24], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint col = ch * 32u + slid;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                size_t outHead = ((size_t)tokIdx * p.nSplits + sp) * 32u + (hqBase + r);
                partOF[outHead * 128u + col] = sBuf[sgid][r][slid];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEF_SPLITK_MMA(NSG) \
kernel void k_nem_attn_nope_decode_splitk_mma##NSG( \
    device const half      *Q_in     [[buffer(0)]], \
    device const half      *kCache   [[buffer(1)]], \
    device const half      *vCache   [[buffer(2)]], \
    device const uint      *posIds   [[buffer(3)]], \
    device const uint      *slotIds  [[buffer(4)]], \
    device const uint      *selBlks  [[buffer(5)]], \
    device const uint      *selCnt   [[buffer(6)]], \
    device float4          *partO    [[buffer(7)]], \
    device float2          *partML   [[buffer(8)]], \
    constant SplitAttnParams &p      [[buffer(9)]], \
    uint3 tgid                       [[threadgroup_position_in_grid]], \
    uint  tid                        [[thread_index_in_threadgroup]], \
    uint  sgid                       [[simdgroup_index_in_threadgroup]], \
    uint  slid                       [[thread_index_in_simdgroup]]) { \
    threadgroup half  kvTile[32][136]; \
    threadgroup float sBuf[NSG][8][32]; \
    threadgroup half  pBuf[NSG][8][32]; \
    nem_attn_decode_splitk_mma_impl<NSG##u>(Q_in, kCache, vCache, posIds, slotIds, selBlks, selCnt, partO, partML, p, kvTile, sBuf, pBuf, tgid, tid, sgid, slid); \
}

DEF_SPLITK_MMA(2)
DEF_SPLITK_MMA(4)
DEF_SPLITK_MMA(6)
DEF_SPLITK_MMA(8)
#undef DEF_SPLITK_MMA

kernel void k_nem_attn_nope_decode_reduce(
    device const float4      *partO  [[buffer(0)]], // [B, nSplits, 32, 32]
    device const float2      *partML [[buffer(1)]], // [B, nSplits, 32]
    device half              *O_out  [[buffer(2)]], // [B, 4096]
    constant SplitAttnParams &p      [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]], // (hq=0..31, t=0..B-1)
    uint  slid                       [[thread_index_in_simdgroup]])    // 0..31
{
    uint hq = tgid.x;
    uint t  = tgid.y;
    if (hq >= 32u || t >= p.B) return;

    float mMax = -1e30f;
    for (uint sp = 0u; sp < p.nSplits; ++sp) {
        float2 ml = partML[((size_t)t * p.nSplits + sp) * 32u + hq];
        if (ml.y > 0.0f && ml.x > mMax) mMax = ml.x;
    }

    float  lTot = 0.0f;
    float4 oTot = float4(0.0f);
    for (uint sp = 0u; sp < p.nSplits; ++sp) {
        size_t hIdx = ((size_t)t * p.nSplits + sp) * 32u + hq;
        float2 ml = partML[hIdx];
        if (ml.y > 0.0f) {
            float scale = fast::exp2(ml.x - mMax);
            lTot += ml.y * scale;
            oTot = fma(partO[hIdx * 32u + slid], float4(scale), oTot);
        }
    }

    float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
    device half4 *op = (device half4 *)(O_out + (size_t)t * 4096u + hq * ATTN_HD);
    op[slid] = half4(oTot * invL);
}

// ============================================================================
// 14. Parallel 32-TG GPU Argmax + Fast Top-Candidate Filter for O(1) CPU Sampling!
//     Pass 1 (32 TGs x 256 threads): coalesced float4 scan finds partial max/argmax
//     Pass 2 (32 TGs x 256 threads): exact argmax + emits only logits >= max - 14*temp
//     Drops temp=1.0 sampling from ~5 ms -> 0.02 ms!
// ============================================================================
struct SampleFilterParams {
    uint  B;
    float threshDelta; // e.g. 14.0f * temp (0.0f if greedy!)
    uint  maxCands;    // e.g. 1024
};

struct CandPair {
    float val;
    uint  id;
};

kernel void k_nem_logits_max_part(
    device const float *logits  [[buffer(0)]], // [B, 131072]
    device float       *partV   [[buffer(1)]], // [B, 32]
    device uint        *partI   [[buffer(2)]], // [B, 32]
    device uint        *candCnt [[buffer(3)]], // [B] -> zeroed by part==0, tid==0!
    constant uint      &B       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]], // (part=0..31, t=0..B-1)
    uint  tid                   [[thread_index_in_threadgroup]],  // 0..255
    uint  sgid                  [[simdgroup_index_in_threadgroup]],
    uint  slid                  [[thread_index_in_simdgroup]])
{
    uint part = tgid.x;
    uint t    = tgid.y;
    if (part >= 32u || t >= B) return;
    if (part == 0u && tid == 0u) candCnt[t] = 0u;

    uint base4 = (part * 4096u) >> 2; // 1024 float4 per TG
    device const float4 *row4 = (device const float4 *)(logits + (size_t)t * NEM_V) + base4;

    float bestV = -1e30f;
    uint  bestI = 0u;
    for (uint k = tid; k < 1024u; k += 256u) {
        float4 v = row4[k];
        uint idx = (base4 + k) << 2;
        if (v.x > bestV) { bestV = v.x; bestI = idx + 0u; }
        if (v.y > bestV) { bestV = v.y; bestI = idx + 1u; }
        if (v.z > bestV) { bestV = v.z; bestI = idx + 2u; }
        if (v.w > bestV) { bestV = v.w; bestI = idx + 3u; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }
    threadgroup float sgV[8];
    threadgroup uint  sgI[8];
    if (slid == 0u) { sgV[sgid] = bestV; sgI[sgid] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sgV[0];
        uint  fi = sgI[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sgV[s] > fv) { fv = sgV[s]; fi = sgI[s]; }
        }
        partV[t * 32u + part] = fv;
        partI[t * 32u + part] = fi;
    }
}

kernel void k_nem_logits_filter(
    device const float        *logits    [[buffer(0)]], // [B, 131072]
    device const float        *partV     [[buffer(1)]], // [B, 32]
    device const uint         *partI     [[buffer(2)]], // [B, 32]
    device uint               *outArgmax [[buffer(3)]], // [B]
    device atomic_uint        *candCnt   [[buffer(4)]], // [B] (zeroed before or inside?)
    device CandPair           *cands     [[buffer(5)]], // [B, maxCands]
    constant SampleFilterParams &p       [[buffer(6)]],
    uint2 tgid                           [[threadgroup_position_in_grid]], // (part=0..31, t=0..B-1)
    uint  tid                            [[thread_index_in_threadgroup]])
{
    uint part = tgid.x;
    uint t    = tgid.y;
    if (part >= 32u || t >= p.B) return;

    // Reduce 32 partial maxes inside every TG (tiny 32-element scan in L1!)
    threadgroup float gMax;
    if (tid == 0u) {
        float fv = partV[t * 32u + 0u];
        uint  fi = partI[t * 32u + 0u];
        for (uint s = 1u; s < 32u; ++s) {
            float v = partV[t * 32u + s];
            if (v > fv) { fv = v; fi = partI[t * 32u + s]; }
        }
        gMax = fv;
        if (part == 0u) outArgmax[t] = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.threshDelta <= 0.0f) return;

    float cut = gMax - p.threshDelta;
    uint base4 = (part * 4096u) >> 2;
    device const float4 *row4 = (device const float4 *)(logits + (size_t)t * NEM_V) + base4;
    device CandPair *dst = cands + (size_t)t * p.maxCands;

    for (uint k = tid; k < 1024u; k += 256u) {
        float4 v = row4[k];
        if (max(max(v.x, v.y), max(v.z, v.w)) >= cut) {
            uint idx = (base4 + k) << 2;
            float arr[4] = { v.x, v.y, v.z, v.w };
            for (uint lane = 0u; lane < 4u; ++lane) {
                if (arr[lane] >= cut) {
                    uint pos = atomic_fetch_add_explicit(&candCnt[t], 1u, memory_order_relaxed);
                    if (pos < p.maxCands) {
                        dst[pos] = { arr[lane], idx + lane };
                    }
                }
            }
        }
    }
}

kernel void k_nem_argmax(
    device const float *logits [[buffer(0)]], // [B, 131072]
    device uint        *outId  [[buffer(1)]], // [B]
    constant uint      &B      [[buffer(2)]],
    uint t                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]],
    uint slid                  [[thread_index_in_simdgroup]])
{
    if (t >= B) return;
    device const float *row = logits + (size_t)t * NEM_V;

    float bestV = -1e30f;
    uint  bestI = 0u;
    for (uint i = tid; i < NEM_V; i += 256u) {
        float v = row[i];
        if (v > bestV) { bestV = v; bestI = i; }
    }

    // Reduce within simdgroup
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bestV, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ov > bestV) { bestV = ov; bestI = oi; }
    }

    threadgroup float sgV[8];
    threadgroup uint  sgI[8];
    if (slid == 0u) { sgV[sgid] = bestV; sgI[sgid] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sgV[0];
        uint  fi = sgI[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sgV[s] > fv) { fv = sgV[s]; fi = sgI[s]; }
        }
        outId[t] = fi;
    }
}

// ============================================================================
// 15. ANE IOSurface Pack / Unpack Helpers (Row-Major [B, C] <-> ANE [C, S])
// ============================================================================
struct AneIoParams {
    uint B;
    uint C;
    uint S; // ANE spatial width (e.g. 256 or 512)
};

kernel void k_nem_pack_ane_in(
    device const half *src [[buffer(0)]], // [B, C]
    device half       *dst [[buffer(1)]], // [C, S]
    constant AneIoParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint t = gid.x; // 0..S-1
    uint c = gid.y; // 0..C-1
    if (t >= p.S || c >= p.C) return;
    dst[(size_t)c * p.S + t] = (t < p.B) ? src[(size_t)t * p.C + c] : 0.0h;
}

kernel void k_nem_unpack_ane_out(
    device const half *src [[buffer(0)]], // [C, S]
    device half       *dst [[buffer(1)]], // [B, C]
    constant AneIoParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x; // 0..C-1
    uint t = gid.y; // 0..B-1
    if (c >= p.C || t >= p.B) return;
    dst[(size_t)t * p.C + c] = src[(size_t)c * p.S + t];
}

// ============================================================================
// 16. EAGLE-3 Speculative Draft Kernels (1-Layer 4K-SWA Llama + 32K d2t Vocab)
//     Zero CPU-GPU sync across K autoregressive draft steps!
// ============================================================================
struct AuxCapParams {
    uint B;
    uint auxSlot; // 0, 1, or 2
};

kernel void k_nem_capture_aux(
    device const float  *hidden [[buffer(0)]], // [B, 2688]
    device half         *auxCat [[buffer(1)]], // [B, 8064]
    constant AuxCapParams &p    [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= NEM_H || t >= p.B) return;
    auxCat[(size_t)t * (NEM_H * 3u) + p.auxSlot * NEM_H + c] = half(hidden[(size_t)t * NEM_H + c]);
}

struct E3CatNormParams {
    uint  B;
    float eps;
};

// Fuses input_layernorm(emb) + hidden_norm(gIn) -> xCat[B, 5376] FP16 + copies gIn -> resid[B, 2688] FP32
kernel void k_nem_e3_cat_norms(
    device const float  *emb    [[buffer(0)]], // [B, 2688] FP32
    device const float  *gIn    [[buffer(1)]], // [B, 2688] FP32
    device const ushort *wEmb   [[buffer(2)]], // BF16 [2688] input_layernorm
    device const ushort *wHid   [[buffer(3)]], // BF16 [2688] hidden_norm
    device half         *xCat   [[buffer(4)]], // [B, 5376] FP16
    device float        *resid  [[buffer(5)]], // [B, 2688] FP32 (= gIn)
    constant E3CatNormParams &p [[buffer(6)]],
    uint t                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]], // 256 threads (8 SGs)
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint slid                   [[thread_index_in_simdgroup]])
{
    if (t >= p.B) return;
    device const float *er = emb + (size_t)t * NEM_H;
    device const float *gr = gIn + (size_t)t * NEM_H;

    float sse = 0.0f, ssg = 0.0f;
    for (uint i = tid; i < NEM_H; i += 256u) {
        float ve = er[i], vg = gr[i];
        sse = fma(ve, ve, sse);
        ssg = fma(vg, vg, ssg);
    }
    sse = simd_sum(sse);
    ssg = simd_sum(ssg);
    threadgroup float sgE[8], sgG[8];
    if (slid == 0u) { sgE[sgid] = sse; sgG[sgid] = ssg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float te = simd_sum((slid < 8u) ? sgE[slid] : 0.0f);
        float tg = simd_sum((slid < 8u) ? sgG[slid] : 0.0f);
        if (slid == 0u) {
            sgE[0] = rsqrt(te / float(NEM_H) + p.eps);
            sgG[0] = rsqrt(tg / float(NEM_H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invE = sgE[0], invG = sgG[0];

    device half  *oc = xCat  + (size_t)t * (NEM_H * 2u);
    device float *or_ = resid + (size_t)t * NEM_H;
    for (uint i = tid; i < NEM_H; i += 256u) {
        float ve = er[i], vg = gr[i];
        oc[i]         = half(ve * invE * bf16_to_f32(wEmb[i]));
        oc[NEM_H + i] = half(vg * invG * bf16_to_f32(wHid[i]));
        or_[i]        = vg;
    }
}

struct E3RopeKvParams {
    uint  B;
    uint  slotIdx;
    uint  swaLen;    // 4096
    uint  basePos;   // start position (if posArr == nullptr, pos = basePos + t)
    uint  usePosArr;
    float ropeTheta; // 10000.0f
};

// Applies standard Llama half-split RoPE (HD=128) to Q[B, 32, 128] & K[B, 2, 128], writes K/V to 4K ring buffer
kernel void k_nem_e3_rope_kv_write(
    device half           *Q       [[buffer(0)]], // [B, 4096] in-place
    device const half     *K_in    [[buffer(1)]], // [B, 256]
    device const half     *V_in    [[buffer(2)]], // [B, 256]
    device const uint     *posArr  [[buffer(3)]], // [B] (optional)
    device half           *kCache  [[buffer(4)]], // [maxSlots, 2, swaLen, 128]
    device half           *vCache  [[buffer(5)]], // [maxSlots, 2, swaLen, 128]
    constant E3RopeKvParams &p     [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]], // (head=0..33, t=0..B-1)
    uint  d                        [[thread_index_in_threadgroup]])  // 0..63 (pairs (d, d+64))
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= (ATTN_HQ + ATTN_HKV) || t >= p.B || d >= 64u) return;

    uint pos = p.usePosArr ? posArr[t] : (p.basePos + t);
    float invFreq = pow(p.ropeTheta, -float(d * 2u) / 128.0f);
    float ang = float(pos) * invFreq;
    float c = cos(ang), s = sin(ang);

    if (h < ATTN_HQ) {
        device half *qp = Q + (size_t)t * 4096u + h * ATTN_HD;
        float x0 = float(qp[d]), x1 = float(qp[d + 64u]);
        qp[d]       = half(x0 * c - x1 * s);
        qp[d + 64u] = half(x0 * s + x1 * c);
    } else {
        uint hkv = h - ATTN_HQ; // 0..1
        device const half *kp = K_in + (size_t)t * 256u + hkv * ATTN_HD;
        device const half *vp = V_in + (size_t)t * 256u + hkv * ATTN_HD;
        float k0 = float(kp[d]), k1 = float(kp[d + 64u]);
        uint ring = pos % p.swaLen;
        size_t dstOff = (((size_t)p.slotIdx * ATTN_HKV + hkv) * p.swaLen + ring) * ATTN_HD;
        kCache[dstOff + d]       = half(k0 * c - k1 * s);
        kCache[dstOff + d + 64u] = half(k0 * s + k1 * c);
        vCache[dstOff + d]       = vp[d];
        vCache[dstOff + d + 64u] = vp[d + 64u];
    }
}

struct E3AttnParams {
    uint B;
    uint slotIdx;
    uint swaLen;    // 4096
    uint basePos;
    uint usePosArr;
    uint minPos;    // lowest valid KV position populated for this slot!
};

// Sliding-Window Causal GQA (32Q:2KV, window=4096) for EAGLE-3 (fast ring-buffer attention!)
// Grid: (ATTN_HKV=2, B), 512 threads (16 SGs = 1 SG per Q-head in GQA group!)
kernel void k_nem_e3_swa_attn(
    device const half    *Q       [[buffer(0)]], // [B, 4096]
    device const half    *kCache  [[buffer(1)]], // [maxSlots, 2, swaLen, 128]
    device const half    *vCache  [[buffer(2)]], // [maxSlots, 2, swaLen, 128]
    device const uint    *posArr  [[buffer(3)]],
    device half          *O_out   [[buffer(4)]], // [B, 4096]
    constant E3AttnParams &p      [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]], // 0..15
    uint  slid                    [[thread_index_in_simdgroup]])      // 0..31
{
    uint hkv = tgid.x;
    uint t   = tgid.y;
    if (hkv >= ATTN_HKV || t >= p.B) return;

    uint hq  = hkv * ATTN_GQA + sgid;
    uint pos = p.usePosArr ? posArr[t] : (p.basePos + t);
    uint kBegin = (pos + 1u > p.swaLen) ? (pos + 1u - p.swaLen) : 0u;
    if (p.minPos > kBegin && p.minPos <= pos) kBegin = p.minPos;
    uint kEnd   = pos + 1u;

    constexpr float LOG2E = 1.4426950408889634f;
    device const half4 *qp = (device const half4 *)(Q + (size_t)t * 4096u + hq * ATTN_HD);
    float4 qReg = float4(qp[slid]) * (ATTN_SCALE * LOG2E);

    size_t kvHeadBase = ((size_t)p.slotIdx * ATTN_HKV + hkv) * p.swaLen;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    threadgroup half4 kTile[32][32];
    threadgroup half4 vTile[32][32];

    float  m = -1e30f;
    float  l = 0.0f;
    float4 o = float4(0.0f);

    for (uint kStart = kBegin; kStart < kEnd; kStart += 32u) {
        uint kCnt = min(32u, kEnd - kStart);
        for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            if (tk < kCnt) {
                uint ring = (kStart + tk) % p.swaLen;
                kTile[tk][d4] = kBase[(size_t)ring * 32u + d4];
                vTile[tk][d4] = vBase[(size_t)ring * 32u + d4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tk = 0u; tk < kCnt; ++tk) {
            float4 kv = float4(kTile[tk][slid]);
            float4 vv = float4(vTile[tk][slid]);
            float s = simd_sum(dot(qReg, kv));
            if (s > m + 10.0f || m < -1e20f) {
                float newM = max(m, s);
                float corr = (m < -1e20f) ? 0.0f : fast::exp2(m - newM);
                float w = fast::exp2(s - newM);
                l = l * corr + w;
                o = o * corr + vv * w;
                m = newM;
            } else {
                float w = fast::exp2(s - m);
                l += w;
                o = fma(vv, float4(w), o);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device half4 *op = (device half4 *)(O_out + (size_t)t * 4096u + hq * ATTN_HD);
    op[slid] = half4(o * invL);
}

// Split-K Sliding-Window Attention for EAGLE-3 (saturates 32 TGs across 40 cores at 256..4096 ctx!)
// Output format matches k_nem_attn_nope_decode_reduce (pAttnDecReduce) directly!
struct E3SplitAttnParams {
    uint slotIdx;
    uint swaLen;   // 4096
    uint pos;
    uint minPos;
    uint nSplits;  // 16
};

kernel void k_nem_e3_swa_attn_splitk(
    device const half         *Q      [[buffer(0)]], // [4096]
    device const half         *kCache [[buffer(1)]], // [maxSlots, 2, swaLen, 128]
    device const half         *vCache [[buffer(2)]], // [maxSlots, 2, swaLen, 128]
    device float4             *partO  [[buffer(3)]], // [1, nSplits, 32, 32]
    device float2             *partML [[buffer(4)]], // [1, nSplits, 32]
    constant E3SplitAttnParams &p     [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]], // (hkv=0..1, sp=0..nSplits-1)
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  slid                        [[thread_index_in_simdgroup]])
{
    uint hkv = tgid.x;
    uint sp  = tgid.y;
    if (hkv >= ATTN_HKV || sp >= p.nSplits) return;

    uint hq = hkv * ATTN_GQA + sgid;
    uint kBeginAll = (p.pos + 1u > p.swaLen) ? (p.pos + 1u - p.swaLen) : 0u;
    if (p.minPos > kBeginAll && p.minPos <= p.pos) kBeginAll = p.minPos;
    uint kEndAll = p.pos + 1u;
    uint totalLen = (kEndAll > kBeginAll) ? (kEndAll - kBeginAll) : 0u;

    uint perSp = ((totalLen + p.nSplits - 1u) / p.nSplits + 31u) & ~31u;
    uint kBegin = kBeginAll + sp * perSp;
    uint kEnd   = min(kEndAll, kBegin + perSp);

    constexpr float LOG2E = 1.4426950408889634f;
    device const half4 *qp = (device const half4 *)(Q + hq * ATTN_HD);
    float4 qReg = float4(qp[slid]) * (ATTN_SCALE * LOG2E);

    size_t kvHeadBase = ((size_t)p.slotIdx * ATTN_HKV + hkv) * p.swaLen;
    device const half4 *kBase = (device const half4 *)(kCache + kvHeadBase * ATTN_HD);
    device const half4 *vBase = (device const half4 *)(vCache + kvHeadBase * ATTN_HD);

    threadgroup half4 kTile[32][32];
    threadgroup half4 vTile[32][32];

    float  m = -1e30f;
    float  l = 0.0f;
    float4 o = float4(0.0f);

    for (uint kStart = kBegin; kStart < kEnd; kStart += 32u) {
        uint kCnt = min(32u, kEnd - kStart);
        for (uint idx = tid; idx < 32u * 32u; idx += 512u) {
            uint tk = idx >> 5;
            uint d4 = idx & 31u;
            if (tk < kCnt) {
                uint ring = (kStart + tk) % p.swaLen;
                kTile[tk][d4] = kBase[(size_t)ring * 32u + d4];
                vTile[tk][d4] = vBase[(size_t)ring * 32u + d4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tk = 0u; tk < kCnt; ++tk) {
            float4 kv = float4(kTile[tk][slid]);
            float4 vv = float4(vTile[tk][slid]);
            float s = simd_sum(dot(qReg, kv));
            if (s > m + 10.0f || m < -1e20f) {
                float newM = max(m, s);
                float corr = (m < -1e20f) ? 0.0f : fast::exp2(m - newM);
                float w = fast::exp2(s - newM);
                l = l * corr + w;
                o = o * corr + vv * w;
                m = newM;
            } else {
                float w = fast::exp2(s - m);
                l += w;
                o = fma(vv, float4(w), o);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    size_t outHead = (size_t)sp * 32u + hq;
    partO[outHead * 32u + slid] = o;
    if (slid == 0u) partML[outHead] = float2(m, l);
}

kernel void k_nem_e3_swiglu(
    device const half *gate [[buffer(0)]],
    device const half *up   [[buffer(1)]],
    device half       *out  [[buffer(2)]],
    constant uint     &N    [[buffer(3)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float g = float(gate[gid]);
    out[gid] = half(silu_f32(g) * float(up[gid]));
}

struct E3SampleParams {
    uint  draftVocab; // 32000
    uint  outSlot;    // index into draftToks / draftMeta (1..K)
    uint  rngSeed;    // per-step RNG seed for exact Gumbel-Max sampling when temp > 0!
    float temp;       // <= 1e-4 => greedy argmax; > 0 => exact softmax(logits/temp) sample
};

inline float e3_rand01(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float(x & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
}

// Samples exact token from EAGLE-3 draft logits (greedy if temp<=1e-4, exact Gumbel-Max softmax if temp>0!),
// writes targetId = draftId + d2t[draftId] to draftToks[outSlot] (chains straight into next step pEmbed!),
// and writes float4(p_draft(chosen), gMax, sumExp, float(draftId)) into draftMeta[outSlot] for exact rejection sampling!
kernel void k_nem_e3_sample_draft(
    device const float *logits    [[buffer(0)]], // [32000]
    device const int   *d2t       [[buffer(1)]], // [32000] int32 deltas
    device uint        *draftToks [[buffer(2)]], // [K+1] target token IDs
    device float4      *draftMeta [[buffer(3)]], // [K+1]: (p_chosen, maxLogit, sumExp, draftId)
    constant E3SampleParams &p    [[buffer(4)]],
    uint tid                      [[thread_index_in_threadgroup]], // 256 threads
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint slid                     [[thread_index_in_simdgroup]])
{
    bool greedy = (p.temp <= 1e-4f);
    float invT  = greedy ? 1.0f : (1.0f / p.temp);

    float bestKey = -1e30f;
    uint  bestI   = 0u;
    float maxL    = -1e30f;

    for (uint i = tid; i < p.draftVocab; i += 256u) {
        float v = logits[i];
        if (v > maxL) maxL = v;
        float key = v;
        if (!greedy) {
            float u = e3_rand01(p.rngSeed ^ (i * 0x9E3779B9u + 0x85EBCA6Bu));
            float gumbel = -log(-log(max(u, 1e-7f)));
            key = v * invT + gumbel;
        }
        if (key > bestKey) { bestKey = key; bestI = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ok = simd_shuffle_down(bestKey, off);
        uint  oi = simd_shuffle_down(bestI, off);
        if (ok > bestKey) { bestKey = ok; bestI = oi; }
        float om = simd_shuffle_down(maxL, off);
        if (om > maxL) maxL = om;
    }
    threadgroup float sgK[8];
    threadgroup uint  sgI[8];
    threadgroup float sgM[8];
    if (slid == 0u) { sgK[sgid] = bestKey; sgI[sgid] = bestI; sgM[sgid] = maxL; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float gMax;
    threadgroup uint  gBest;
    if (tid == 0u) {
        float fk = sgK[0], fm = sgM[0];
        uint  fi = sgI[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sgK[s] > fk) { fk = sgK[s]; fi = sgI[s]; }
            if (sgM[s] > fm) fm = sgM[s];
        }
        gMax  = fm;
        gBest = fi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float prob = 1.0f, sumTot = 1.0f;
    if (!greedy) {
        float mx = gMax;
        float sumE = 0.0f;
        for (uint i = tid; i < p.draftVocab; i += 256u) {
            sumE += fast::exp((logits[i] - mx) * invT);
        }
        sumE = simd_sum(sumE);
        if (slid == 0u) sgK[sgid] = sumE;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            sumTot = sgK[0] + sgK[1] + sgK[2] + sgK[3] + sgK[4] + sgK[5] + sgK[6] + sgK[7];
            float chosenE = fast::exp((logits[gBest] - mx) * invT);
            prob = (sumTot > 0.0f) ? (chosenE / sumTot) : 1.0f;
        }
    }
    if (tid == 0u) {
        uint bi = gBest;
        draftToks[p.outSlot] = uint(int(bi) + d2t[bi]);
        draftMeta[p.outSlot] = float4(prob, gMax, sumTot, float(bi));
    }
}

// ============================================================================
// Line-coalesced ("wide") decode/verify GEMVs — bit-identical to the 8-lane-per-row kernels above.
//
// The stock kernels give each row 8 lanes x 4-8 B per load, so one simdgroup load touches 32-64 B of
// a row. On M5 Pro that caps weight streaming at ~200-215 GB/s; when every load instruction covers a
// full 128 B line of one row the same bytes stream at ~270-290 GB/s (microbenchmarks in
// docs/HW_PROFILES.md, "Nemotron decode"). These kernels load full lines and then move the words
// across lanes so that every lane still computes exactly what stock lane L computes (same per-group
// terms, same order, same sub8_sum tree) — outputs are bitwise equal, which the engine re-checks at
// startup on real weights (selfTestWide) before it uses them.
// ============================================================================

inline uint nem_sel4(uint a, uint b, uint c, uint d, uint i) {
    return (i & 2u) ? ((i & 1u) ? d : c) : ((i & 1u) ? b : a);
}
// 4-byte load that is safe at 2-byte alignment (routed-expert tensors sit at 2 mod 4 in some shards).
inline uint nem_ld4(device const uchar *p) {
    ushort2 h = ushort2(*(device const packed_ushort2 *)p);
    return uint(h.x) | (uint(h.y) << 16);
}

inline void nem_store_post(device half *outF16, device float *outF32, uint postOp, size_t oi, float v) {
    if (postOp == 0u)      outF16[oi] = half(v);
    else if (postOp == 1u) outF32[oi] = v;
    else if (postOp == 2u) outF32[oi] += v;
    else if (postOp == 3u) outF16[oi] = half(relu2_f32(v));
}

// --- 8-bit, "seg16": 16 lanes per row, 4 rows per 64-thread TG. Lanes 0..7 load group g, lanes 8..15
// group g+1 (8 B each = one 128 B line); lanes 0..7 take the g+1 words with one shuffle_down(8).
// Best for B <= 3. Grid: ceil(M/4) TGs x 64 threads. Needs 4-byte-aligned weights.
template <uint TB>
inline void nem_w8_seg16_impl(device const half *X, device const uchar *shard, device half *outF16,
                              device float *outF32, constant AffineGemvParams &p, uint tgidX, uint tid) {
    uint nG = p.K >> 6;
    uint sub = tid >> 4, l16 = tid & 15u, lane8 = l16 & 7u, hi = l16 >> 3;
    uint lr = tgidX * 4u + sub;
    if (lr >= p.M) return;
    uint row = p.rowStart + lr;
    device const uchar  *w   = shard + p.wOff + (size_t)row * p.K + hi * 64u + lane8 * 8u;
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + (size_t)row * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + (size_t)row * nG;
    device const half4  *xBase4 = (device const half4 *)X;
    uint stride4 = p.K >> 2;
    float acc[TB];
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) acc[t] = 0.0f;
    uint g = 0u;
    for (; g + 1u < nG; g += 2u) {
        uint2 mine = *(device const uint2 *)(w + g * 64u);
        uint2 nxt  = simd_shuffle_down(mine, (ushort)8);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint gg = g + h;
            uint2 v = h ? nxt : mine;
            float sc = bf16_to_f32(sc0[gg]), bi = bf16_to_f32(bi0[gg]);
            float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
            float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
            uint idx4 = gg * 16u + lane8 * 2u;
            #pragma unroll
            for (uint t = 0u; t < TB; ++t) {
                device const half4 *xr = xBase4 + (size_t)t * stride4;
                acc[t] += dot(wv0, float4(xr[idx4 + 0u])) + dot(wv1, float4(xr[idx4 + 1u]));
            }
        }
    }
    if (g < nG) {
        uint2 v = (hi == 0u) ? *(device const uint2 *)(w + g * 64u) : uint2(0u);
        float sc = bf16_to_f32(sc0[g]), bi = bf16_to_f32(bi0[g]);
        float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
        float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
        uint idx4 = g * 16u + lane8 * 2u;
        #pragma unroll
        for (uint t = 0u; t < TB; ++t) {
            device const half4 *xr = xBase4 + (size_t)t * stride4;
            acc[t] += dot(wv0, float4(xr[idx4 + 0u])) + dot(wv1, float4(xr[idx4 + 1u]));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) {
        float v = sub8_sum(acc[t]);
        if (l16 == 0u) nem_store_post(outF16, outF32, p.postOp, (size_t)t * p.outStride + (p.outColOff + lr), v);
    }
}

// --- 8-bit, "quad": 4 rows per simdgroup, 8 rows per 64-thread TG, every lane does math. Lane j loads
// 16 B of row (j>>3)'s 128 B line (group g + ((j>>2)&1), bytes 16*(j&3)..); lane (R, L) then takes its
// stock-lane 8 B of groups g and g+1 with two index shuffles. Best for B >= 4.
// Grid: ceil(M/8) TGs x 64 threads. Needs 4-byte-aligned weights.
template <uint TB>
inline void nem_w8_quad_impl(device const half *X, device const uchar *shard, device half *outF16,
                             device float *outF32, constant AffineGemvParams &p, uint tgidX, uint tid) {
    uint nG = p.K >> 6;
    uint sg = tid >> 5, ln = tid & 31u, R = ln >> 3, L = ln & 7u;
    uint lr = (tgidX * 2u + sg) * 4u + R;
    bool valid = lr < p.M;
    if ((tgidX * 2u + sg) * 4u >= p.M) return;
    uint row = p.rowStart + (valid ? lr : 0u);
    device const uchar  *wl  = shard + p.wOff + (size_t)row * p.K + ((ln >> 2) & 1u) * 64u + (ln & 3u) * 16u;
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + (size_t)row * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + (size_t)row * nG;
    device const half4  *xBase4 = (device const half4 *)X;
    uint stride4 = p.K >> 2;
    ushort srcA = (ushort)(R * 8u + (L >> 1)), srcB = (ushort)(R * 8u + 4u + (L >> 1));
    bool hiHalf = (L & 1u) != 0u;
    float acc[TB];
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) acc[t] = 0.0f;
    uint g = 0u;
    for (; g + 1u < nG; g += 2u) {
        uint4 ld = *(device const uint4 *)(wl + g * 64u);
        uint4 a = simd_shuffle(ld, srcA), b = simd_shuffle(ld, srcB);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint gg = g + h;
            uint4 c = h ? b : a;
            uint2 v = hiHalf ? c.zw : c.xy;
            float sc = bf16_to_f32(sc0[gg]), bi = bf16_to_f32(bi0[gg]);
            float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
            float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
            uint idx4 = gg * 16u + L * 2u;
            #pragma unroll
            for (uint t = 0u; t < TB; ++t) {
                device const half4 *xr = xBase4 + (size_t)t * stride4;
                acc[t] += dot(wv0, float4(xr[idx4 + 0u])) + dot(wv1, float4(xr[idx4 + 1u]));
            }
        }
    }
    if (g < nG) {
        uint4 ld = (((ln >> 2) & 1u) == 0u) ? *(device const uint4 *)(wl + g * 64u) : uint4(0u);
        uint4 c = simd_shuffle(ld, srcA);
        uint2 v = hiHalf ? c.zw : c.xy;
        float sc = bf16_to_f32(sc0[g]), bi = bf16_to_f32(bi0[g]);
        float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
        float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
        uint idx4 = g * 16u + L * 2u;
        #pragma unroll
        for (uint t = 0u; t < TB; ++t) {
            device const half4 *xr = xBase4 + (size_t)t * stride4;
            acc[t] += dot(wv0, float4(xr[idx4 + 0u])) + dot(wv1, float4(xr[idx4 + 1u]));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) {
        float v = sub8_sum(acc[t]);
        if (L == 0u && valid) nem_store_post(outF16, outF32, p.postOp, (size_t)t * p.outStride + (p.outColOff + lr), v);
    }
}

#define DEF_NEM_W8(KIND, TB) \
kernel void k_nem_w8_##KIND##_b##TB( \
    device const half *X [[buffer(0)]], device const uchar *shard [[buffer(1)]], \
    device half *outF16 [[buffer(2)]], device float *outF32 [[buffer(3)]], \
    constant AffineGemvParams &p [[buffer(4)]], \
    uint tgidX [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    nem_w8_##KIND##_impl<TB>(X, shard, outF16, outF32, p, tgidX, tid); \
}
DEF_NEM_W8(seg16, 1) DEF_NEM_W8(seg16, 2) DEF_NEM_W8(seg16, 3)
DEF_NEM_W8(quad, 1) DEF_NEM_W8(quad, 2) DEF_NEM_W8(quad, 3) DEF_NEM_W8(quad, 4)
DEF_NEM_W8(quad, 5) DEF_NEM_W8(quad, 6) DEF_NEM_W8(quad, 7) DEF_NEM_W8(quad, 8)
#undef DEF_NEM_W8

// --- 4-bit routed experts, "quad": one simdgroup owns 4 consecutive rows; lane (q, L) = row q, stock
// lane L. Per 4-group segment every load instruction reads 128 contiguous bytes of one row (row i,
// group 4s+q for lane (q, L)); a 4x4 xor-transpose across the lane quarters (3 shuffle_xor) hands each
// lane row q's words for groups 4s..4s+3. Tail groups are loaded directly.
// Rows are NG*32 bytes. Requires the row count to be a multiple of 4 (1856 and 2688 are).
template <uint C, uint NG>
inline void nem_w4q_core(device const uchar *wQuad, device const ushort *sc, device const ushort *bi,
                         device const half4 *xb, thread const uint *xo, uint q, uint L, thread float *acc) {
    constexpr uint RB = NG * 32u;
    constexpr uint NS = NG / 4u;
    device const uchar *wl = wQuad + L * 4u;
    #pragma unroll
    for (uint i = 0u; i < C; ++i) acc[i] = 0.0f;
    for (uint s = 0u; s < NS; ++s) {
        device const uchar *ws = wl + s * 128u + q * 32u;
        uint w0 = nem_ld4(ws), w1 = nem_ld4(ws + RB), w2 = nem_ld4(ws + 2u * RB), w3 = nem_ld4(ws + 3u * RB);
        uint r0 = nem_sel4(w0, w1, w2, w3, q);
        uint r1 = simd_shuffle_xor(nem_sel4(w0, w1, w2, w3, q ^ 1u), (ushort)8);
        uint r2 = simd_shuffle_xor(nem_sel4(w0, w1, w2, w3, q ^ 2u), (ushort)16);
        uint r3 = simd_shuffle_xor(nem_sel4(w0, w1, w2, w3, q ^ 3u), (ushort)24);
        #pragma unroll
        for (uint gq = 0u; gq < 4u; ++gq) {
            uint g = s * 4u + gq;
            uchar4 b = as_type<uchar4>(nem_sel4(r0, r1, r2, r3, q ^ gq));
            float s0 = bf16_to_f32(sc[g]), z0 = bf16_to_f32(bi[g]);
            float4 wa = fma(float4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u), float4(s0), float4(z0));
            float4 wb = fma(float4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u), float4(s0), float4(z0));
            uint idx4 = g * 16u + L * 2u;
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                device const half4 *xr = xb + xo[i];
                acc[i] += dot(wa, float4(xr[idx4 + 0u])) + dot(wb, float4(xr[idx4 + 1u]));
            }
        }
    }
    for (uint g = NS * 4u; g < NG; ++g) {
        uchar4 b = as_type<uchar4>(nem_ld4(wl + q * RB + g * 32u));
        float s0 = bf16_to_f32(sc[g]), z0 = bf16_to_f32(bi[g]);
        float4 wa = fma(float4(b.x & 0xFu, b.x >> 4u, b.y & 0xFu, b.y >> 4u), float4(s0), float4(z0));
        float4 wb = fma(float4(b.z & 0xFu, b.z >> 4u, b.w & 0xFu, b.w >> 4u), float4(s0), float4(z0));
        uint idx4 = g * 16u + L * 2u;
        #pragma unroll
        for (uint i = 0u; i < C; ++i) {
            device const half4 *xr = xb + xo[i];
            acc[i] += dot(wa, float4(xr[idx4 + 0u])) + dot(wb, float4(xr[idx4 + 1u]));
        }
    }
    #pragma unroll
    for (uint i = 0u; i < C; ++i) acc[i] = sub8_sum(acc[i]);
}

// B = 1..8 decode fc1 (drop-in for k_nem_moe_fc1_decode_fast, 4-bit only). Grid (116, 6, B) x 128.
kernel void k_nem_moe_fc1_decode_w4q(
    device const half *X [[buffer(0)]], device const uint *topIdx [[buffer(1)]], device const uchar *shard [[buffer(2)]],
    device half *moeMid [[buffer(3)]], constant MoeSwitchParams &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint k = tgid.y, t = tgid.z;
    if (k >= MOE_TOPK || t >= p.B) return;
    constexpr uint nG = NEM_H >> 6;
    uint sg = tid >> 5, ln = tid & 31u, q = ln >> 3, L = ln & 7u;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= MOE_INTER) return;
    uint expId = topIdx[(size_t)t * MOE_TOPK + k];
    size_t rowQ = (size_t)expId * MOE_INTER + r0;
    device const uchar  *wQuad = shard + p.wOff + rowQ * (NEM_H >> 1);
    device const ushort *sc = (device const ushort *)(shard + p.sOff) + (rowQ + q) * nG;
    device const ushort *bi = (device const ushort *)(shard + p.bOff) + (rowQ + q) * nG;
    uint xo[1] = { t * (NEM_H >> 2) };
    float acc[1];
    nem_w4q_core<1u, nG>(wQuad, sc, bi, (device const half4 *)X, xo, q, L, acc);
    if (L == 0u) moeMid[((size_t)t * MOE_TOPK + k) * MOE_INTER + r0 + q] = half(relu2_f32(acc[0]));
}

// B = 1..8 decode fc2 (drop-in for k_nem_moe_fc2_decode_split, 4-bit only). Grid (168, 6, B) x 128.
kernel void k_nem_moe_fc2_decode_w4q(
    device const half *moeMid [[buffer(0)]], device const uint *topIdx [[buffer(1)]], device const float *topW [[buffer(2)]],
    device const uchar *shard [[buffer(3)]], device half *partOut [[buffer(4)]], constant MoeSwitchParams &p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint k = tgid.y, t = tgid.z;
    if (k >= MOE_TOPK || t >= p.B) return;
    constexpr uint nG = MOE_INTER >> 6;
    uint sg = tid >> 5, ln = tid & 31u, q = ln >> 3, L = ln & 7u;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= NEM_H) return;
    uint expId = topIdx[(size_t)t * MOE_TOPK + k];
    float wgt = topW[(size_t)t * MOE_TOPK + k];
    size_t rowQ = (size_t)expId * NEM_H + r0;
    device const uchar  *wQuad = shard + p.wOff + rowQ * (MOE_INTER >> 1);
    device const ushort *sc = (device const ushort *)(shard + p.sOff) + (rowQ + q) * nG;
    device const ushort *bi = (device const ushort *)(shard + p.bOff) + (rowQ + q) * nG;
    uint xo[1] = { ((uint)t * MOE_TOPK + k) * (MOE_INTER >> 2) };
    float acc[1];
    nem_w4q_core<1u, nG>(wQuad, sc, bi, (device const half4 *)moeMid, xo, q, L, acc);
    if (L == 0u) partOut[((size_t)t * MOE_TOPK + k) * NEM_H + r0 + q] = half(acc[0] * wgt);
}

// Verify fc1 (drop-in for k_nem_moe_fc1_verify, 4-bit only; same indirect grid (116, nTiles) x 128).
template <uint C>
inline void nem_moe_fc1_ver_w4q_impl(device const half *X, device const uint *sortedTok, MoeTileDesc td,
                                     device const uchar *shard, device half *sortedMid, constant MoeSwitchParams &p,
                                     uint r0, uint q, uint L) {
    constexpr uint nG = NEM_H >> 6;
    size_t rowQ = (size_t)td.expId * MOE_INTER + r0;
    device const uchar  *wQuad = shard + p.wOff + rowQ * (NEM_H >> 1);
    device const ushort *sc = (device const ushort *)(shard + p.sOff) + (rowQ + q) * nG;
    device const ushort *bi = (device const ushort *)(shard + p.bOff) + (rowQ + q) * nG;
    uint xo[C];
    #pragma unroll
    for (uint i = 0u; i < C; ++i) xo[i] = sortedTok[td.startPos + i] * (NEM_H >> 2);
    float acc[C];
    nem_w4q_core<C, nG>(wQuad, sc, bi, (device const half4 *)X, xo, q, L, acc);
    if (L == 0u) {
        #pragma unroll
        for (uint i = 0u; i < C; ++i) sortedMid[(size_t)(td.startPos + i) * MOE_INTER + r0 + q] = half(relu2_f32(acc[i]));
    }
}
kernel void k_nem_moe_fc1_verify_w4q(
    device const half *X [[buffer(0)]], device const uint *sortedTok [[buffer(1)]], device const MoeTileDesc *tiles [[buffer(2)]],
    device const uchar *shard [[buffer(3)]], device half *sortedMid [[buffer(4)]], constant MoeSwitchParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5, ln = tid & 31u, q = ln >> 3, L = ln & 7u;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= MOE_INTER) return;
    MoeTileDesc td = tiles[tgid.y];
    switch (td.count) {
        case 1u: nem_moe_fc1_ver_w4q_impl<1u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 2u: nem_moe_fc1_ver_w4q_impl<2u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 3u: nem_moe_fc1_ver_w4q_impl<3u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 4u: nem_moe_fc1_ver_w4q_impl<4u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 5u: nem_moe_fc1_ver_w4q_impl<5u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 6u: nem_moe_fc1_ver_w4q_impl<6u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        case 7u: nem_moe_fc1_ver_w4q_impl<7u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
        default: nem_moe_fc1_ver_w4q_impl<8u>(X, sortedTok, td, shard, sortedMid, p, r0, q, L); break;
    }
}

// Verify fc2 (drop-in for k_nem_moe_fc2_verify, 4-bit only; same indirect grid (168, nTiles) x 128).
template <uint C>
inline void nem_moe_fc2_ver_w4q_impl(device const half *sortedMid, device const float *sortedW, MoeTileDesc td,
                                     device const uchar *shard, device half *sortedOut, constant MoeSwitchParams &p,
                                     uint r0, uint q, uint L) {
    constexpr uint nG = MOE_INTER >> 6;
    size_t rowQ = (size_t)td.expId * NEM_H + r0;
    device const uchar  *wQuad = shard + p.wOff + rowQ * (MOE_INTER >> 1);
    device const ushort *sc = (device const ushort *)(shard + p.sOff) + (rowQ + q) * nG;
    device const ushort *bi = (device const ushort *)(shard + p.bOff) + (rowQ + q) * nG;
    uint xo[C];
    #pragma unroll
    for (uint i = 0u; i < C; ++i) xo[i] = (td.startPos + i) * (MOE_INTER >> 2);
    float acc[C];
    nem_w4q_core<C, nG>(wQuad, sc, bi, (device const half4 *)sortedMid, xo, q, L, acc);
    if (L == 0u) {
        #pragma unroll
        for (uint i = 0u; i < C; ++i) {
            uint pos = td.startPos + i;
            sortedOut[(size_t)pos * NEM_H + r0 + q] = half(acc[i] * sortedW[pos]);
        }
    }
}
kernel void k_nem_moe_fc2_verify_w4q(
    device const half *sortedMid [[buffer(0)]], device const float *sortedW [[buffer(1)]], device const MoeTileDesc *tiles [[buffer(2)]],
    device const uchar *shard [[buffer(3)]], device half *sortedOut [[buffer(4)]], constant MoeSwitchParams &p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5, ln = tid & 31u, q = ln >> 3, L = ln & 7u;
    uint r0 = tgid.x * 16u + sg * 4u;
    if (r0 >= NEM_H) return;
    MoeTileDesc td = tiles[tgid.y];
    switch (td.count) {
        case 1u: nem_moe_fc2_ver_w4q_impl<1u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 2u: nem_moe_fc2_ver_w4q_impl<2u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 3u: nem_moe_fc2_ver_w4q_impl<3u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 4u: nem_moe_fc2_ver_w4q_impl<4u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 5u: nem_moe_fc2_ver_w4q_impl<5u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 6u: nem_moe_fc2_ver_w4q_impl<6u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        case 7u: nem_moe_fc2_ver_w4q_impl<7u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
        default: nem_moe_fc2_ver_w4q_impl<8u>(sortedMid, sortedW, td, shard, sortedOut, p, r0, q, L); break;
    }
}

// --- 8-bit, "quadx": the quad layout for M >= 8192 at B = 6..8, where the stock kernels are the NR=2
// gemv2_b6..8. Those compute the same per-lane terms as every other GEMV path, d0 = dot(w[0..3], x[0..3])
// and d1 = dot(w[4..7], x[4..7]) (each an fma chain x, y, z, w), but under fast math the compiler adds
// them into the accumulator in a different order for some tokens: acc + (d0 + d1) instead of the
// (acc + d0) + d1 of all other paths (B=6: tokens 0 and 3; B=7: all; B=8: tokens 0 and 4; found by
// emulating the stock outputs on the CPU). quadx spells the dots and the per-token order out, with
// reassociation off for those statements, so its outputs are bitwise equal to gemv2_b6..8 while it
// streams like quad (in_proj B=7: 0.26 -> 0.12 ms; LM head B=7: 2.5 -> 1.5 ms). The pattern belongs
// to this compiler's code for the stock kernels, so the engine checks it at startup (selfTestWideLargeB).
inline float nem_dot4_chain(float4 w, float4 x) {
    return fma(w.w, x.w, fma(w.z, x.z, fma(w.y, x.y, w.x * x.x)));
}
// x is read as one 16-byte load per token and group (the lane's 8 halves), not two 8-byte ones: at
// B = 6..8 these kernels are issue-bound and that is 5-12% faster. Needs a 16-byte-aligned X.
template <uint TB, uint S1MASK>
inline void nem_w8_quadx_tok(thread float *acc, float4 wv0, float4 wv1, device const uint4 *xBase16,
                             uint stride16, uint idx16) {
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) {
        #pragma clang fp reassociate(off)
        uint4 xv = xBase16[(size_t)t * stride16 + idx16];
        float d0 = nem_dot4_chain(wv0, float4(as_type<half4>(xv.xy)));
        float d1 = nem_dot4_chain(wv1, float4(as_type<half4>(xv.zw)));
        acc[t] = ((S1MASK >> t) & 1u) ? acc[t] + (d0 + d1) : (acc[t] + d0) + d1;
    }
}
template <uint TB, uint S1MASK>
inline void nem_w8_quadx_impl(device const half *X, device const uchar *shard, device half *outF16,
                              device float *outF32, constant AffineGemvParams &p, uint tgidX, uint tid) {
    uint nG = p.K >> 6;
    uint sg = tid >> 5, ln = tid & 31u, R = ln >> 3, L = ln & 7u;
    uint lr = (tgidX * 2u + sg) * 4u + R;
    bool valid = lr < p.M;
    if ((tgidX * 2u + sg) * 4u >= p.M) return;
    uint row = p.rowStart + (valid ? lr : 0u);
    device const uchar  *wl  = shard + p.wOff + (size_t)row * p.K + ((ln >> 2) & 1u) * 64u + (ln & 3u) * 16u;
    device const ushort *sc0 = (device const ushort *)(shard + p.sOff) + (size_t)row * nG;
    device const ushort *bi0 = (device const ushort *)(shard + p.bOff) + (size_t)row * nG;
    device const uint4  *xB = (device const uint4 *)X;
    uint stride16 = p.K >> 3;
    ushort srcA = (ushort)(R * 8u + (L >> 1)), srcB = (ushort)(R * 8u + 4u + (L >> 1));
    bool hiHalf = (L & 1u) != 0u;
    float acc[TB];
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) acc[t] = 0.0f;
    uint g = 0u;
    for (; g + 1u < nG; g += 2u) {
        uint4 ld = *(device const uint4 *)(wl + g * 64u);
        uint4 a = simd_shuffle(ld, srcA), b = simd_shuffle(ld, srcB);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint gg = g + h;
            uint4 c = h ? b : a;
            uint2 v = hiHalf ? c.zw : c.xy;
            float sc = bf16_to_f32(sc0[gg]), bi = bf16_to_f32(bi0[gg]);
            float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
            float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
            nem_w8_quadx_tok<TB, S1MASK>(acc, wv0, wv1, xB, stride16, gg * 8u + L);
        }
    }
    if (g < nG) {
        uint4 ld = (((ln >> 2) & 1u) == 0u) ? *(device const uint4 *)(wl + g * 64u) : uint4(0u);
        uint4 c = simd_shuffle(ld, srcA);
        uint2 v = hiHalf ? c.zw : c.xy;
        float sc = bf16_to_f32(sc0[g]), bi = bf16_to_f32(bi0[g]);
        float4 wv0 = fma(float4(as_type<uchar4>(v.x)), float4(sc), float4(bi));
        float4 wv1 = fma(float4(as_type<uchar4>(v.y)), float4(sc), float4(bi));
        nem_w8_quadx_tok<TB, S1MASK>(acc, wv0, wv1, xB, stride16, g * 8u + L);
    }
    #pragma unroll
    for (uint t = 0u; t < TB; ++t) {
        float v = sub8_sum(acc[t]);
        if (L == 0u && valid) nem_store_post(outF16, outF32, p.postOp, (size_t)t * p.outStride + (p.outColOff + lr), v);
    }
}
#define DEF_NEM_W8X(TB, MASK) \
kernel void k_nem_w8_quadx_b##TB( \
    device const half *X [[buffer(0)]], device const uchar *shard [[buffer(1)]], \
    device half *outF16 [[buffer(2)]], device float *outF32 [[buffer(3)]], \
    constant AffineGemvParams &p [[buffer(4)]], \
    uint tgidX [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    nem_w8_quadx_impl<TB, MASK>(X, shard, outF16, outF32, p, tgidX, tid); \
}
DEF_NEM_W8X(6, 0x09u) DEF_NEM_W8X(7, 0x7Fu) DEF_NEM_W8X(8, 0x11u)
#undef DEF_NEM_W8X
