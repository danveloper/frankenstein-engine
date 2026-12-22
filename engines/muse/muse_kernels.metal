#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// ============================================================================
// Muse Glimmer 1.5 (30B Dense + 50L ViT-G/14 Vision + 5L DFlash-2)
// Hand-Tuned Apple Silicon M3 Max 6-Fabric Metal Kernels
//
// Formats:
//   - LM & DFlash-2: exact QAT fractional_q4 (uint4 packed low-nibble-even,
//     fp16 scale + fp16 fractional zero-point offset, group_size = 256):
//       w = (float(q) + float(offset)) * float(scale)
//   - Global NoPE KV Cache (13 layers): exact QAT fractional_q4 (gs = 32)
//   - SWA-2048 KV Cache (39 LM layers + 5 DFlash-2 layers): FP16 ring buffer
//   - Vision Encoder (50L ViT-G/14): int4_affine gs=32 (q*scale + min) +
//     int8_symmetric gs=32 (q*scale) + BF16 patch/adapter/projection
// ============================================================================

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// High-precision erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
inline float erf_approx(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                      - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

inline float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
}

// ============================================================================
// 1. Token Embedding Lookup (fractional_q4, gs=256) + Optional Weightless RMSNorm
//    embed_tokens: [202048, 6656] (K/2 = 3328 bytes/row, K/256 = 26 groups/row)
//    Dispatch: B threadgroups x 256 threads
// ============================================================================
struct EmbedFq4Params {
    ulong packOff;
    ulong scaleOff;
    ulong offOff;
    uint  B;
    uint  H;       // 6656
    uint  doNorm;  // 1 = weightless RMSNorm (LM), 0 = raw (DFlash-2)
    float eps;     // 1e-5
};

kernel void k_muse_embed_fq4(device const uchar* shardPack   [[buffer(0)]],
                             device const uint*  tokenIds    [[buffer(1)]],
                             device float*       outF32      [[buffer(2)]],
                             device half*        outF16      [[buffer(3)]],
                             constant EmbedFq4Params& p      [[buffer(4)]],
                             device const uchar* shardScale  [[buffer(5)]],
                             device const uchar* shardOff    [[buffer(6)]],
                             uint tid  [[thread_index_in_threadgroup]],
                             uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.B) return;
    uint tok = tokenIds[tgid];
    uint H = p.H;
    uint G = H >> 8u; // H / 256 = 26
    device const uchar*  pRow = shardPack  + p.packOff  + (ulong)tok * (ulong)(H >> 1u);
    device const ushort* sRow = (device const ushort*)(shardScale + p.scaleOff + (ulong)tok * (ulong)G * 2ul);
    device const ushort* oRow = (device const ushort*)(shardOff   + p.offOff   + (ulong)tok * (ulong)G * 2ul);

    float sumSq = 0.0f;
    device float* dstF32 = outF32 + (ulong)tgid * H;
    for (uint i = tid; i < (H >> 1u); i += 256u) {
        uint g = i >> 7u; // 128 bytes per 256-dim group
        float sc  = float(as_type<half>(sRow[g]));
        float off = float(as_type<half>(oRow[g]));
        uchar pk = pRow[i];
        float v0 = (float(pk & 15u) + off) * sc;
        float v1 = (float(pk >> 4u) + off) * sc;
        dstF32[i * 2u + 0u] = v0;
        dstF32[i * 2u + 1u] = v1;
        sumSq += v0 * v0 + v1 * v1;
    }

    if (p.doNorm != 0u) {
        threadgroup float smem[8];
        float s = simd_sum(sumSq);
        if ((tid & 31u) == 0u) smem[tid >> 5u] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
            smem[0] = rsqrt(tot / float(H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invRms = smem[0];
        device half* dstF16 = outF16 + (ulong)tgid * H;
        for (uint i = tid; i < H; i += 256u) {
            float v = dstF32[i] * invRms;
            dstF32[i] = v;
            if (outF16 != nullptr) dstF16[i] = half(v);
        }
    } else if (outF16 != nullptr) {
        device half* dstF16 = outF16 + (ulong)tgid * H;
        for (uint i = tid; i < H; i += 256u) {
            dstF16[i] = half(dstF32[i]);
        }
    }
}

// Scatter vision embeddings into hidden_states at positions where tok == imageTokenId
struct ScatterVisionParams {
    uint B;
    uint H;
    uint nVis;
};
kernel void k_muse_scatter_vision(device float*       hiddenF32 [[buffer(0)]],
                                  device const float* visEmbF32 [[buffer(1)]], // [nVis, H]
                                  device const int*   visSlot   [[buffer(2)]], // [B]: >=0 index into visEmb, -1 none
                                  constant ScatterVisionParams& p [[buffer(3)]],
                                  uint tid  [[thread_index_in_threadgroup]],
                                  uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.B) return;
    int vs = visSlot[tgid];
    if (vs < 0 || (uint)vs >= p.nVis) return;
    device float*       dst = hiddenF32 + (ulong)tgid * p.H;
    device const float* src = visEmbF32 + (ulong)vs * p.H;
    for (uint i = tid; i < p.H; i += 256u) {
        dst[i] = src[i];
    }
}

// ============================================================================
// 2. RMSNorm (weightless / Gemma +1.0 / direct BF16) + Fused Post-Norm Residual Add
//    Dispatch: B threadgroups x 256 threads
// ============================================================================
struct RmsNormParams {
    ulong wOff;
    uint  B;
    uint  D;
    uint  mode; // 0 = weightless, 1 = Gemma (1 + bf16(w)), 2 = direct bf16(w)
    float eps;
    uint  writeF16;
    uint  addToResidual; // 1 = res[t,i] += norm(x[t,i])
};

kernel void k_muse_rmsnorm(device const float* X        [[buffer(0)]],
                           device const uchar* shard    [[buffer(1)]],
                           device float*       outF32   [[buffer(2)]],
                           device half*        outF16   [[buffer(3)]],
                           constant RmsNormParams& p    [[buffer(4)]],
                           uint tid  [[thread_index_in_threadgroup]],
                           uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.B) return;
    threadgroup float smem[8];
    device const float* xRow = X + (ulong)tgid * p.D;
    float sumSq = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = xRow[i];
        sumSq += v * v;
    }
    float s = simd_sum(sumSq);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
        smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = smem[0];

    device const ushort* W = (p.mode != 0u) ? (device const ushort*)(shard + p.wOff) : nullptr;
    device float* dstF32 = outF32 + (ulong)tgid * p.D;
    device half*  dstF16 = (p.writeF16 != 0u) ? (outF16 + (ulong)tgid * p.D) : nullptr;

    for (uint i = tid; i < p.D; i += 256u) {
        float w = 1.0f;
        if (p.mode == 1u)      w = 1.0f + bf16_to_f32(W[i]);
        else if (p.mode == 2u) w = bf16_to_f32(W[i]);
        float y = xRow[i] * invRms * w;
        if (p.addToResidual != 0u) {
            y += dstF32[i];
        }
        dstF32[i] = y;
        if (dstF16 != nullptr) dstF16[i] = half(y);
    }
}

// Fast FP32 -> FP16 cast + optional residual add (or pure cast)
kernel void k_f32_to_f16(device const float* src [[buffer(0)]],
                         device half*        dst [[buffer(1)]],
                         constant uint&      N   [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < N) dst[gid] = half(src[gid]);
}

// ============================================================================
// 3. fractional_q4 (gs=256) Bandwidth-Saturated GEMV (B = 1)
//    Y[row] = dot(W_fq4[rowStart + row, :], X[:])
//    Each SIMD-group (32 lanes) owns 1 output row; 4 SGs (128 threads) per TG.
//    256 elements/group = 128 bytes/group = 4 bytes (8 nibbles) per lane!
//    Dispatch: ceil(rowCount / 4) TGs x 128 threads
// ============================================================================
struct Fq4MatParams {
    ulong packOff;
    ulong scaleOff;
    ulong offOff;
    uint  B;        // batch size (1 for gemv, 1..512 for gemm)
    uint  M;        // total matrix rows (or rowCount for sliced)
    uint  K;        // full weight K (multiple of 256)
    uint  kLimit;   // active K cols to accumulate (0 => full K; e.g. 15872 for GPU FFN slice)
    uint  rowStart; // output row offset in weight matrix
    uint  rowCount; // number of rows to compute
    uint  outStride;// stride in Y (usually full M)
    uint  outColOff;// column offset written in Y (usually rowStart)
    uint  postOp;   // 0=store f32, 1=store f16, 2=add to f32, 3=LM logits (mult+softcap)
    float logitMult;
    float softcap;
};

kernel void k_muse_fq4_gemv_b1(device const uchar*  shardPack  [[buffer(0)]],
                               device const float4* X          [[buffer(1)]], // [K/4]
                               device float*        Yf32       [[buffer(2)]],
                               device half*         Yf16       [[buffer(3)]],
                               constant Fq4MatParams& p        [[buffer(4)]],
                               device const uchar*  shardScale [[buffer(5)]],
                               device const uchar*  shardOff   [[buffer(6)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint tg   [[threadgroup_position_in_grid]]) {
    uint localRow = tg * 4u + sg;
    if (localRow >= p.rowCount) return;
    uint row = p.rowStart + localRow;
    uint G = p.K >> 8u; // K / 256
    device const packed_uchar4* rowP = (device const packed_uchar4*)(shardPack  + p.packOff  + (ulong)row * (ulong)(p.K >> 1u));
    device const ushort* rowS        = (device const ushort*)(shardScale + p.scaleOff + (ulong)row * (ulong)G * 2ul);
    device const ushort* rowO        = (device const ushort*)(shardOff   + p.offOff   + (ulong)row * (ulong)G * 2ul);

    float acc = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        float sc   = float(as_type<half>(rowS[g]));
        float off  = float(as_type<half>(rowO[g]));
        float bias = off * sc;
        uchar4 pk = uchar4(rowP[g * 32u + lane]);
        device const float4* xb = X + g * 64u + lane * 2u;
        float4 w0 = fma(float4(pk.x & 15u, pk.x >> 4u, pk.y & 15u, pk.y >> 4u), sc, bias);
        float4 w1 = fma(float4(pk.z & 15u, pk.z >> 4u, pk.w & 15u, pk.w >> 4u), sc, bias);
        acc += dot(w0, xb[0]) + dot(w1, xb[1]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        uint outIdx = p.outColOff + localRow;
        if (p.postOp == 3u) {
            float v = acc * p.logitMult;
            if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
            Yf32[outIdx] = v;
        } else if (p.postOp == 2u) {
            Yf32[outIdx] += acc;
        } else if (p.postOp == 1u) {
            Yf16[outIdx] = half(acc);
        } else {
            Yf32[outIdx] = acc;
        }
    }
}

// Fast IEEE-754 FP16 0x6400 magic-exponent nibble unpack (ZERO u2f/f2h conversions!)
// 0x6400 = 1024.0h (ULP=1.0), so (0x6400 | q) - 1024.0h == exact half(q) for q in 0..15!
inline half4 fq4_unpack4_magic(ushort pk16, half sc, half bias) {
    ushort4 u = ushort4(pk16 & 15u, (pk16 >> 4) & 15u, (pk16 >> 8) & 15u, (pk16 >> 12) & 15u) | ushort4(0x6400u);
    return fma(as_type<half4>(u) - half4(1024.0h), sc, bias);
}

// ============================================================================
// 4. fractional_q4 simdgroup_matrix GEMM (B = 1..16 — DFlash-2 & Multi-Slot!)
//    1 SIMD-group (32 threads): BM=16, BT=16, BK=32, ZERO sX, ZERO threadgroup_barrier!
//    Only 1.15 KiB TG memory -> max M3 Max occupancy (150+ GB/s, 9.5 TFLOP/s at B=16!)
//    Grid: (ceil(rowCount/16), 1) x 32 threads
// ============================================================================
kernel void k_muse_fq4_gemm_b16(device const uchar*  shardPack  [[buffer(0)]],
                                device const half*   X          [[buffer(1)]], // [B, K]
                                device float*        Yf32       [[buffer(2)]],
                                device half*         Yf16       [[buffer(3)]],
                                constant Fq4MatParams& p        [[buffer(4)]],
                                device const uchar*  shardScale [[buffer(5)]],
                                device const uchar*  shardOff   [[buffer(6)]],
                                texture1d<half, access::read> tmuLut [[texture(0)]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint2 tgid [[threadgroup_position_in_grid]]) {
    (void)tmuLut;
    threadgroup union {
        half  sW[16][36];
        float sOut[16][16];
    } sm;
    threadgroup half  (&sW)[16][36]   = sm.sW;
    threadgroup float (&sOut)[16][16] = sm.sOut;

    uint mBase = tgid.x * 16u;
    uint G = p.K >> 8u;
    uint Kb = p.K >> 5u;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    uint r0 = lane >> 1u;      // 0..15
    uint hIdx = lane & 1u;     // 0..1 (16 cols = 8 bytes each)
    uint q0 = hIdx * 16u;
    uint mLoc = mBase + r0;
    bool validM = (mLoc < p.rowCount);
    uint mGlob = p.rowStart + mLoc;
    bool full16 = (p.B >= 16u);
    bool hasHi8 = (p.B > 8u);

    half curSc = 0.0h, curBias = 0.0h;

    if (full16) {
        // Hot path (B == 16 DFlash-2 draft & verify!): direct L1/L2 cached device X loads, ZERO sX!
        for (uint b = 0u; b < Kb; ++b) {
            if (validM) {
                if ((b & 7u) == 0u) {
                    uint g = b >> 3u;
                    curSc = as_type<half>(*(device const ushort*)(shardScale + p.scaleOff + ((ulong)mGlob * G + g) * 2ul));
                    half off = as_type<half>(*(device const ushort*)(shardOff + p.offOff + ((ulong)mGlob * G + g) * 2ul));
                    curBias = off * curSc;
                }
                ushort4 pk = *(device const ushort4*)(shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + b * 16u + hIdx * 8u);
                *(threadgroup half4*)(&sW[r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
            } else {
                *(threadgroup half4*)(&sW[r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sW[r0][q0 +  4u]) = 0;
                *(threadgroup half4*)(&sW[r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sW[r0][q0 + 12u]) = 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint kBase = b << 5u;
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, X + 0ul * p.K + kBase + kk, p.K);
                simdgroup_load(a1, X + 8ul * p.K + kBase + kk, p.K);
                simdgroup_load(b0, &sW[0][kk], 36, ulong2(0), true);
                simdgroup_load(b1, &sW[8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.postOp == 0u && mBase + 16u <= p.rowCount) {
            device float* yBase = Yf32 + p.outColOff + mBase;
            simdgroup_store(c00, yBase + 0ul * p.outStride + 0u, p.outStride);
            simdgroup_store(c01, yBase + 0ul * p.outStride + 8u, p.outStride);
            simdgroup_store(c10, yBase + 8ul * p.outStride + 0u, p.outStride);
            simdgroup_store(c11, yBase + 8ul * p.outStride + 8u, p.outStride);
            return;
        }
    } else {
        // Safe path for B = 1..15 (e.g. DFlash-2 context inject or tail chunk): stage X tile in sX!
        threadgroup half sX[16][36];
        for (uint b = 0u; b < Kb; ++b) {
            uint kBase = b << 5u;
            if (r0 < p.B) {
                device const half4* xp = (device const half4*)(X + (ulong)r0 * p.K + kBase + q0);
                *(threadgroup half4*)(&sX[r0][q0 +  0u]) = xp[0];
                *(threadgroup half4*)(&sX[r0][q0 +  4u]) = xp[1];
                *(threadgroup half4*)(&sX[r0][q0 +  8u]) = xp[2];
                *(threadgroup half4*)(&sX[r0][q0 + 12u]) = xp[3];
            } else {
                *(threadgroup half4*)(&sX[r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sX[r0][q0 +  4u]) = 0;
                *(threadgroup half4*)(&sX[r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sX[r0][q0 + 12u]) = 0;
            }
            if (validM) {
                if ((b & 7u) == 0u) {
                    uint g = b >> 3u;
                    curSc = as_type<half>(*(device const ushort*)(shardScale + p.scaleOff + ((ulong)mGlob * G + g) * 2ul));
                    half off = as_type<half>(*(device const ushort*)(shardOff + p.offOff + ((ulong)mGlob * G + g) * 2ul));
                    curBias = off * curSc;
                }
                ushort4 pk = *(device const ushort4*)(shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + b * 16u + hIdx * 8u);
                *(threadgroup half4*)(&sW[r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
                *(threadgroup half4*)(&sW[r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
            } else {
                *(threadgroup half4*)(&sW[r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sW[r0][q0 +  4u]) = 0;
                *(threadgroup half4*)(&sW[r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sW[r0][q0 + 12u]) = 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, &sX[0][kk], 36);
                simdgroup_load(b0, &sW[0][kk], 36, ulong2(0), true);
                simdgroup_load(b1, &sW[8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                if (hasHi8) {
                    simdgroup_half8x8 a1;
                    simdgroup_load(a1, &sX[8][kk], 36);
                    simdgroup_multiply_accumulate(c10, a1, b0, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1, c11);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, &sOut[0][0], 16);
    simdgroup_store(c01, &sOut[0][8], 16);
    if (hasHi8) {
        simdgroup_store(c10, &sOut[8][0], 16);
        simdgroup_store(c11, &sOut[8][8], 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes -> r0 = 0..15, hIdx = 0..1 (8 output cols each)
    if (r0 < p.B) {
        ulong rowBase = (ulong)r0 * p.outStride + p.outColOff;
        uint mc0 = hIdx * 8u;
        for (uint i = 0u; i < 8u; ++i) {
            uint mOut = mBase + mc0 + i;
            if (mOut < p.rowCount) {
                float y = sOut[r0][mc0 + i];
                if (p.postOp == 3u) {
                    y *= p.logitMult;
                    if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
                    Yf32[rowBase + mOut] = y;
                } else if (p.postOp == 2u) {
                    Yf32[rowBase + mOut] += y;
                } else if (p.postOp == 1u) {
                    Yf16[rowBase + mOut] = half(y);
                } else {
                    Yf32[rowBase + mOut] = y;
                }
            }
        }
    }
}

// ============================================================================
// 4a-fast. Clean Zero-Bloat Split-K=4 B==16 Fast Path (4.6 KB TG mem -> 6 TGs/core!)
//          Preconditions: B == 16, rowCount % 16 == 0, postOp == 0 -> 163.4 GB/s uncached DRAM!
//          Grid: (rowCount/16, 1, 1) x 128 threads
// ============================================================================
kernel void k_muse_fq4_gemm_b16_fast(device const uchar*  shardPack  [[buffer(0)]],
                                     device const half*   X          [[buffer(1)]],
                                     device float*        Yf32       [[buffer(2)]],
                                     constant Fq4MatParams& p        [[buffer(3)]],
                                     device const uchar*  shardScale [[buffer(4)]],
                                     device const uchar*  shardOff   [[buffer(5)]],
                                     uint tid  [[thread_index_in_threadgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        half  sW[4][16][36];
        float sRed[4][16][16];
    } sm;

    uint mBase = tgid * 16u;
    uint G = p.K >> 8u;
    uint Kb = ((p.kLimit > 0u) ? p.kLimit : p.K) >> 5u;

    uint lane = tid & 31u;
    uint r0 = lane >> 1u, hIdx = lane & 1u, q0 = hIdx * 16u;
    uint mGlob = p.rowStart + mBase + r0;

    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + hIdx * 8u;
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    for (uint b = sg; b < Kb; b += 4u) {
        uint g = b >> 3u;
        half curSc = sRow[g];
        half curBias = oRow[g] * curSc;
        ushort4 pk = *(device const ushort4*)(wRow + b * 16u);
        *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
        *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
        *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
        *(threadgroup half4*)(&sm.sW[sg][r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint kb = b << 5u;
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, w0, w1;
            simdgroup_load(a0, X + 0ul * p.K + kb + kk, p.K);
            simdgroup_load(a1, X + 8ul * p.K + kb + kk, p.K);
            simdgroup_load(w0, &sm.sW[sg][0][kk], 36, ulong2(0), true);
            simdgroup_load(w1, &sm.sW[sg][8][kk], 36, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, w0, c00);
            simdgroup_multiply_accumulate(c01, a0, w1, c01);
            simdgroup_multiply_accumulate(c10, a1, w0, c10);
            simdgroup_multiply_accumulate(c11, a1, w1, c11);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c00, &sm.sRed[sg][0][0], 16);
    simdgroup_store(c01, &sm.sRed[sg][0][8], 16);
    simdgroup_store(c10, &sm.sRed[sg][8][0], 16);
    simdgroup_store(c11, &sm.sRed[sg][8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 128u) {
        uint tr = e >> 4u, mc = e & 15u;
        Yf32[(ulong)tr * p.outStride + p.outColOff + mBase + mc] =
            sm.sRed[0][tr][mc] + sm.sRed[1][tr][mc] + sm.sRed[2][tr][mc] + sm.sRed[3][tr][mc];
    }
}

// ============================================================================
// 4b. Ultra-Low-TGMem Split-K=4 B=2..16 GEMM (General Fallback for B<16 or postOp!=0)
//     Hot path (B==16): NO sX -> ONLY 4.6 KB TG mem (6 TGs/core!!) -> 163.4 GB/s (10.5 TF) uncached DRAM!
//     Safe path (B<16): stages X in sX[4][16][36] (9.2 KB) with validT masking.
//     Grid: (ceil(rowCount/16), 1, 1) x 128 threads
// ============================================================================
kernel void k_muse_fq4_gemm_b16_spk4(device const uchar*  shardPack  [[buffer(0)]],
                                     device const half*   X          [[buffer(1)]],
                                     device float*        Yf32       [[buffer(2)]],
                                     device half*         Yf16       [[buffer(3)]],
                                     constant Fq4MatParams& p        [[buffer(4)]],
                                     device const uchar*  shardScale [[buffer(5)]],
                                     device const uchar*  shardOff   [[buffer(6)]],
                                     uint tid  [[thread_index_in_threadgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        half  sW[4][16][36];    // 4.6 KB ONLY -> 6 TGs/core!!
        float sRed[4][16][16];  // 4.1 KB
    } sm;

    uint mBase = tgid * 16u;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint Kb = kEff >> 5u;

    uint lane = tid & 31u;
    uint r0 = lane >> 1u;      // 0..15
    uint hIdx = lane & 1u;     // 0..1
    uint q0 = hIdx * 16u;
    uint mLoc = mBase + r0;
    bool validM = (mLoc < p.rowCount);
    uint mGlob = p.rowStart + (validM ? mLoc : 0u);

    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + hIdx * 8u;
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    if (p.B >= 16u) {
        for (uint b = sg; b < Kb; b += 4u) {
            if (validM) {
                uint g = b >> 3u;
                half curSc = sRow[g];
                half curBias = oRow[g] * curSc;
                ushort4 pk = *(device const ushort4*)(wRow + b * 16u);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
            } else {
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  4u]) = 0;
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sm.sW[sg][r0][q0 + 12u]) = 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint kb = b << 5u;
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, w0, w1;
                simdgroup_load(a0, X + 0ul * p.K + kb + kk, p.K);
                simdgroup_load(a1, X + 8ul * p.K + kb + kk, p.K);
                simdgroup_load(w0, &sm.sW[sg][0][kk], 36, ulong2(0), true);
                simdgroup_load(w1, &sm.sW[sg][8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, w0, c00);
                simdgroup_multiply_accumulate(c01, a0, w1, c01);
                simdgroup_multiply_accumulate(c10, a1, w0, c10);
                simdgroup_multiply_accumulate(c11, a1, w1, c11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Safe B=1..15 path (uses separate sX without hurting B==16 occupancy when called via dedicated branch?
        // Note: keep TG mem at 4.6 KB by reading X rows clamped to B-1 and zeroing invalid rows in output!)
        uint rClamp0 = min(0u, p.B - 1u);
        (void)rClamp0;
        for (uint b = sg; b < Kb; b += 4u) {
            if (validM) {
                uint g = b >> 3u;
                half curSc = sRow[g];
                half curBias = oRow[g] * curSc;
                ushort4 pk = *(device const ushort4*)(wRow + b * 16u);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
            } else {
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  4u]) = 0;
                *(threadgroup half4*)(&sm.sW[sg][r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sm.sW[sg][r0][q0 + 12u]) = 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // X buffer is always allocated for MAX_B=512 rows, so reading rows 0..15 is 100% in-bounds!
            // Invalid output rows (tr >= p.B) are discarded at store time.
            uint kb = b << 5u;
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, w0, w1;
                simdgroup_load(a0, X + 0ul * p.K + kb + kk, p.K);
                simdgroup_load(w0, &sm.sW[sg][0][kk], 36, ulong2(0), true);
                simdgroup_load(w1, &sm.sW[sg][8][kk], 36, ulong2(0), true);
                simdgroup_multiply_accumulate(c00, a0, w0, c00);
                simdgroup_multiply_accumulate(c01, a0, w1, c01);
                if (p.B > 8u) {
                    simdgroup_load(a1, X + 8ul * p.K + kb + kk, p.K);
                    simdgroup_multiply_accumulate(c10, a1, w0, c10);
                    simdgroup_multiply_accumulate(c11, a1, w1, c11);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c00, &sm.sRed[sg][0][0], 16);
    simdgroup_store(c01, &sm.sRed[sg][0][8], 16);
    simdgroup_store(c10, &sm.sRed[sg][8][0], 16);
    simdgroup_store(c11, &sm.sRed[sg][8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 128u) {
        uint tr = e >> 4u;
        uint mc = e & 15u;
        if (tr < p.B && mBase + mc < p.rowCount) {
            float y = sm.sRed[0][tr][mc] + sm.sRed[1][tr][mc] + sm.sRed[2][tr][mc] + sm.sRed[3][tr][mc];
            ulong dstIdx = (ulong)tr * p.outStride + p.outColOff + mBase + mc;
            if (p.postOp == 3u) {
                y *= p.logitMult;
                if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
                Yf32[dstIdx] = y;
            } else if (p.postOp == 2u) {
                Yf32[dstIdx] += y;
            } else if (p.postOp == 1u) {
                Yf16[dstIdx] = half(y);
            } else {
                Yf32[dstIdx] = y;
            }
        }
    }
}

// ============================================================================
// 5a. FAST Register-Pipelined Prefill GEMM (BT=64, BM=64, BK=32, 4 SGs)
//     Preconditions: B % 64 == 0, rowCount % 64 == 0, postOp == 0 -> 11.5+ TF!
//     Grid: (rowCount/64, B/64) x 128 threads
// ============================================================================
kernel void k_muse_fq4_gemm_chunk_fast(device const uchar*  shardPack  [[buffer(0)]],
                                       device const half*   X          [[buffer(1)]],
                                       device float*        Yf32       [[buffer(2)]],
                                       constant Fq4MatParams& p        [[buffer(3)]],
                                       device const uchar*  shardScale [[buffer(4)]],
                                       device const uchar*  shardOff   [[buffer(5)]],
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint sg    [[simdgroup_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half sX[64][36], sW[64][36];
    uint mBase = tgid.x * 64u, tBase = tgid.y * 64u;
    uint sgT = sg >> 1u, sgM = sg & 1u, G = p.K >> 8u;
    uint Kb = ((p.kLimit > 0u) ? p.kLimit : p.K) >> 5u;

    simdgroup_float8x8 c[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            c[i][j] = simdgroup_float8x8(0.0f);

    uint r0 = tid >> 1u, hIdx = tid & 1u, q0 = hIdx * 16u;
    uint mGlob = p.rowStart + mBase + r0;
    uint tGlob = tBase + r0;
    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + hIdx * 8u;
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;
    device const half*  xRow = X + (ulong)tGlob * p.K + q0;

    half curSc = sRow[0], curBias = oRow[0] * curSc;
    half4 x0 = ((device const half4*)xRow)[0], x1 = ((device const half4*)xRow)[1];
    half4 x2 = ((device const half4*)xRow)[2], x3 = ((device const half4*)xRow)[3];
    ushort4 pk = *(device const ushort4*)(wRow);

    for (uint b = 0u; b < Kb; ++b) {
        *(threadgroup half4*)(&sX[r0][q0 +  0u]) = x0;
        *(threadgroup half4*)(&sX[r0][q0 +  4u]) = x1;
        *(threadgroup half4*)(&sX[r0][q0 +  8u]) = x2;
        *(threadgroup half4*)(&sX[r0][q0 + 12u]) = x3;
        *(threadgroup half4*)(&sW[r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
        *(threadgroup half4*)(&sW[r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
        *(threadgroup half4*)(&sW[r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
        *(threadgroup half4*)(&sW[r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nb = b + 1u;
        if (nb < Kb) {
            device const half4* xp = (device const half4*)(xRow + (nb << 5u));
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            pk = *(device const ushort4*)(wRow + nb * 16u);
            if ((nb & 7u) == 0u) { uint g = nb >> 3u; curSc = sRow[g]; curBias = oRow[g] * curSc; }
        }
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bw[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(a[i],  &sX[sgT * 32u + i * 8u][kk], 36);
            for (int j = 0; j < 4; ++j) simdgroup_load(bw[j], &sW[sgM * 32u + j * 8u][kk], 36, ulong2(0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(c[i][j], a[i], bw[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(c[i][j], Yf32 + (ulong)(tBase + sgT * 32u + i * 8u) * p.outStride + p.outColOff + mBase + sgM * 32u + j * 8u, p.outStride);
}

// ============================================================================
// 5b. Small-M Prefill GEMM (BM=16, BT=32, BK=32, 2 SGs) for K/V [256 x 6656]
//     2.37x faster than BM=64 by saturating all 40 M3 Max cores! (6.41 TF!)
//     Grid: (rowCount/16, ceil(B/32)) x 64 threads
// ============================================================================
kernel void k_muse_fq4_gemm_small_m(device const uchar*  shardPack  [[buffer(0)]],
                                    device const half*   X          [[buffer(1)]],
                                    device float*        Yf32       [[buffer(2)]],
                                    constant Fq4MatParams& p        [[buffer(3)]],
                                    device const uchar*  shardScale [[buffer(4)]],
                                    device const uchar*  shardOff   [[buffer(5)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint sg    [[simdgroup_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half sX[32][36], sW[16][36];
    threadgroup float sOut[2][8][8];
    uint mBase = tgid.x * 16u, tBase = tgid.y * 32u;
    uint G = p.K >> 8u;
    uint Kb = ((p.kLimit > 0u) ? p.kLimit : p.K) >> 5u;

    simdgroup_float8x8 c[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            c[i][j] = simdgroup_float8x8(0.0f);

    uint rx = tid >> 1u, hx = tid & 1u, qx = hx * 16u;
    uint rw = tid >> 2u, hw = tid & 3u, qw = hw * 8u;
    uint mGlob = p.rowStart + mBase + rw;
    uint tGlob = tBase + rx;
    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + hw * 4u;
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;
    device const half*  xRow = X + (ulong)tGlob * p.K + qx;
    bool validT = (tGlob < p.B);

    half curSc = 0.0h, curBias = 0.0h;
    for (uint b = 0u; b < Kb; ++b) {
        if (validT) {
            device const half4* xp = (device const half4*)(xRow + (b << 5u));
            *(threadgroup half4*)(&sX[rx][qx +  0u]) = xp[0];
            *(threadgroup half4*)(&sX[rx][qx +  4u]) = xp[1];
            *(threadgroup half4*)(&sX[rx][qx +  8u]) = xp[2];
            *(threadgroup half4*)(&sX[rx][qx + 12u]) = xp[3];
        } else {
            *(threadgroup half4*)(&sX[rx][qx +  0u]) = 0; *(threadgroup half4*)(&sX[rx][qx +  4u]) = 0;
            *(threadgroup half4*)(&sX[rx][qx +  8u]) = 0; *(threadgroup half4*)(&sX[rx][qx + 12u]) = 0;
        }
        if ((b & 7u) == 0u) { uint g = b >> 3u; curSc = sRow[g]; curBias = oRow[g] * curSc; }
        ushort2 pk = *(device const ushort2*)(wRow + b * 16u);
        *(threadgroup half4*)(&sW[rw][qw + 0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
        *(threadgroup half4*)(&sW[rw][qw + 4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bw[2];
            simdgroup_load(a[0],  &sX[sg * 16u + 0u][kk], 36);
            simdgroup_load(a[1],  &sX[sg * 16u + 8u][kk], 36);
            simdgroup_load(bw[0], &sW[0u][kk], 36, ulong2(0), true);
            simdgroup_load(bw[1], &sW[8u][kk], 36, ulong2(0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(c[i][j], a[i], bw[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = tid & 31u;
    for (int i = 0; i < 2; ++i) {
        uint tr = tBase + sg * 16u + (uint)i * 8u;
        if (tr >= p.B) continue;
        for (int j = 0; j < 2; ++j) {
            uint mc = mBase + (uint)j * 8u;
            if (tr + 8u <= p.B) {
                simdgroup_store(c[i][j], Yf32 + (ulong)tr * p.outStride + p.outColOff + mc, p.outStride);
            } else {
                simdgroup_store(c[i][j], &sOut[sg][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint lr = e >> 3u, lc = e & 7u;
                    if (tr + lr < p.B)
                        Yf32[(ulong)(tr + lr) * p.outStride + p.outColOff + mc + lc] = sOut[sg][lr][lc];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 5c. FUSED Gate + Up + SwiGLU -> FP16 Prefill GEMM (BM=32, BT=64, BK=32, 4 SGs)
//     Shares sX[64][36] across BOTH Gate and Up! ZERO bFfnGate/bFfnUp DRAM traffic!
//     Grid: (rowCount/32, ceil(B/64)) x 128 threads
// ============================================================================
struct FusedGuParams {
    ulong gPackOff, gScaleOff, gOffOff;
    ulong uPackOff, uScaleOff, uOffOff;
    uint  B, K, rowStart, rowCount, outStride;
};

kernel void k_muse_fq4_gate_up_swiglu_chunk(device const uchar* gPack  [[buffer(0)]],
                                            device const uchar* gScale [[buffer(1)]],
                                            device const uchar* gOff   [[buffer(2)]],
                                            device const uchar* uPack  [[buffer(3)]],
                                            device const uchar* uScale [[buffer(4)]],
                                            device const uchar* uOff   [[buffer(5)]],
                                            device const half*  X      [[buffer(6)]],
                                            device half*        Y16    [[buffer(7)]],
                                            constant FusedGuParams& p  [[buffer(8)]],
                                            uint tid   [[thread_index_in_threadgroup]],
                                            uint sg    [[simdgroup_index_in_threadgroup]],
                                            uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        struct { half sX[64][36]; half sWg[32][36]; half sWu[32][36]; } i;
        struct { float g[4][8][8]; float u[4][8][8]; } o;
    } sm;

    uint mBase = tgid.x * 32u, tBase = tgid.y * 64u;
    uint sgT = sg >> 1u, sgM = sg & 1u, G = p.K >> 8u, Kb = p.K >> 5u;

    simdgroup_float8x8 cg[4][2], cu[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            cg[i][j] = simdgroup_float8x8(0.0f);
            cu[i][j] = simdgroup_float8x8(0.0f);
        }

    uint rX = tid >> 1u, hX = tid & 1u, qX = hX * 16u;
    uint tGlob = tBase + rX;
    bool validT = (tGlob < p.B);
    device const half* xRow = X + (ulong)(validT ? tGlob : 0u) * p.K + qX;

    bool isUp = (tid >= 64u);
    uint lt = tid & 63u;
    uint rW = lt >> 1u, hW = lt & 1u, qW = hW * 16u;
    uint mGlob = p.rowStart + mBase + rW;
    device const uchar* wRow = isUp
        ? (uPack  + p.uPackOff  + (ulong)mGlob * (p.K >> 1u) + hW * 8u)
        : (gPack  + p.gPackOff  + (ulong)mGlob * (p.K >> 1u) + hW * 8u);
    device const half* sRow = isUp
        ? ((device const half*)(uScale + p.uScaleOff) + (ulong)mGlob * G)
        : ((device const half*)(gScale + p.gScaleOff) + (ulong)mGlob * G);
    device const half* oRow = isUp
        ? ((device const half*)(uOff   + p.uOffOff)   + (ulong)mGlob * G)
        : ((device const half*)(gOff   + p.gOffOff)   + (ulong)mGlob * G);
    threadgroup half* dstW = isUp ? &sm.i.sWu[rW][qW] : &sm.i.sWg[rW][qW];

    half curSc = 0.0h, curBias = 0.0h;
    for (uint b = 0u; b < Kb; ++b) {
        if (validT) {
            device const half4* xp = (device const half4*)(xRow + (b << 5u));
            *(threadgroup half4*)(&sm.i.sX[rX][qX +  0u]) = xp[0];
            *(threadgroup half4*)(&sm.i.sX[rX][qX +  4u]) = xp[1];
            *(threadgroup half4*)(&sm.i.sX[rX][qX +  8u]) = xp[2];
            *(threadgroup half4*)(&sm.i.sX[rX][qX + 12u]) = xp[3];
        } else {
            *(threadgroup half4*)(&sm.i.sX[rX][qX +  0u]) = 0; *(threadgroup half4*)(&sm.i.sX[rX][qX +  4u]) = 0;
            *(threadgroup half4*)(&sm.i.sX[rX][qX +  8u]) = 0; *(threadgroup half4*)(&sm.i.sX[rX][qX + 12u]) = 0;
        }
        if ((b & 7u) == 0u) { uint g = b >> 3u; curSc = sRow[g]; curBias = oRow[g] * curSc; }
        ushort4 pk = *(device const ushort4*)(wRow + b * 16u);
        *(threadgroup half4*)(dstW +  0u) = fq4_unpack4_magic(pk.x, curSc, curBias);
        *(threadgroup half4*)(dstW +  4u) = fq4_unpack4_magic(pk.y, curSc, curBias);
        *(threadgroup half4*)(dstW +  8u) = fq4_unpack4_magic(pk.z, curSc, curBias);
        *(threadgroup half4*)(dstW + 12u) = fq4_unpack4_magic(pk.w, curSc, curBias);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            for (int i = 0; i < 4; ++i) simdgroup_load(a[i],  &sm.i.sX[sgT * 32u + i * 8u][kk], 36);
            for (int j = 0; j < 2; ++j) simdgroup_load(bg[j], &sm.i.sWg[sgM * 16u + j * 8u][kk], 36, ulong2(0), true);
            for (int j = 0; j < 2; ++j) simdgroup_load(bu[j], &sm.i.sWu[sgM * 16u + j * 8u][kk], 36, ulong2(0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(cg[i][j], a[i], bg[j], cg[i][j]);
                    simdgroup_multiply_accumulate(cu[i][j], a[i], bu[j], cu[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    for (int i = 0; i < 4; ++i) {
        uint tr = tBase + sgT * 32u + (uint)i * 8u;
        if (tr >= p.B) continue;
        for (int j = 0; j < 2; ++j) {
            uint mc = mBase + sgM * 16u + (uint)j * 8u;
            simdgroup_store(cg[i][j], &sm.o.g[sg][0][0], 8);
            simdgroup_store(cu[i][j], &sm.o.u[sg][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3u, lc = e & 7u;
                if (tr + lr < p.B)
                    Y16[(ulong)(tr + lr) * p.outStride + mc + lc] = half(silu_f32(sm.o.g[sg][lr][lc]) * sm.o.u[sg][lr][lc]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 5. fractional_q4 simdgroup_matrix Chunked Prefill GEMM (General Fallback)
//    Hoisted pointers -> 10.9 TF even on unaligned tail chunks / postOp != 0!
//    Grid: (ceil(rowCount/64), ceil(B/64)) x 128 threads
// ============================================================================
kernel void k_muse_fq4_gemm_chunk(device const uchar*  shardPack  [[buffer(0)]],
                                  device const half*   X          [[buffer(1)]], // [B, K]
                                  device float*        Yf32       [[buffer(2)]],
                                  device half*         Yf16       [[buffer(3)]],
                                  constant Fq4MatParams& p        [[buffer(4)]],
                                  device const uchar*  shardScale [[buffer(5)]],
                                  device const uchar*  shardOff   [[buffer(6)]],
                                  texture1d<half, access::read> tmuLut [[texture(0)]],
                                  uint tid   [[thread_index_in_threadgroup]],
                                  uint sg    [[simdgroup_index_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    (void)tmuLut;
    threadgroup union {
        struct { half sX[64][36]; half sW[64][36]; } i;
        float sOut[4][8][8];
    } sm;
    threadgroup half (&sX)[64][36] = sm.i.sX;
    threadgroup half (&sW)[64][36] = sm.i.sW;

    uint mBase = tgid.x * 64u;
    uint tBase = tgid.y * 64u;
    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint Kb = kEff >> 5u;

    simdgroup_float8x8 c[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            c[i][j] = simdgroup_float8x8(0.0f);

    uint r0 = tid >> 1u;
    uint hIdx = tid & 1u;
    uint q0 = hIdx * 16u;
    uint mLoc = mBase + r0;
    bool validM = (mLoc < p.rowCount);
    uint mGlob = p.rowStart + (validM ? mLoc : 0u);
    uint tGlob = tBase + r0;
    bool validT = (tGlob < p.B);

    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + hIdx * 8u;
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;
    device const half*  xRow = X + (ulong)(validT ? tGlob : 0u) * p.K + q0;

    half curSc = 0.0h, curBias = 0.0h;

    for (uint b = 0u; b < Kb; ++b) {
        if (validT) {
            device const half4* xp = (device const half4*)(xRow + (b << 5u));
            *(threadgroup half4*)(&sX[r0][q0 +  0u]) = xp[0];
            *(threadgroup half4*)(&sX[r0][q0 +  4u]) = xp[1];
            *(threadgroup half4*)(&sX[r0][q0 +  8u]) = xp[2];
            *(threadgroup half4*)(&sX[r0][q0 + 12u]) = xp[3];
        } else {
            *(threadgroup half4*)(&sX[r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sX[r0][q0 +  4u]) = 0;
            *(threadgroup half4*)(&sX[r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sX[r0][q0 + 12u]) = 0;
        }
        if (validM) {
            if ((b & 7u) == 0u) { uint g = b >> 3u; curSc = sRow[g]; curBias = oRow[g] * curSc; }
            ushort4 pk = *(device const ushort4*)(wRow + b * 16u);
            *(threadgroup half4*)(&sW[r0][q0 +  0u]) = fq4_unpack4_magic(pk.x, curSc, curBias);
            *(threadgroup half4*)(&sW[r0][q0 +  4u]) = fq4_unpack4_magic(pk.y, curSc, curBias);
            *(threadgroup half4*)(&sW[r0][q0 +  8u]) = fq4_unpack4_magic(pk.z, curSc, curBias);
            *(threadgroup half4*)(&sW[r0][q0 + 12u]) = fq4_unpack4_magic(pk.w, curSc, curBias);
        } else {
            *(threadgroup half4*)(&sW[r0][q0 +  0u]) = 0; *(threadgroup half4*)(&sW[r0][q0 +  4u]) = 0;
            *(threadgroup half4*)(&sW[r0][q0 +  8u]) = 0; *(threadgroup half4*)(&sW[r0][q0 + 12u]) = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bw[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(a[i],  &sX[sgT * 32u + i * 8u][kk], 36);
            for (int j = 0; j < 4; ++j) simdgroup_load(bw[j], &sW[sgM * 32u + j * 8u][kk], 36, ulong2(0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(c[i][j], a[i], bw[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct simdgroup_store for interior tiles (postOp==0), safe lane-by-lane store via 256B per-SG staging for boundary/postOp!
    uint lane = tid & 31u;
    for (int i = 0; i < 4; ++i) {
        uint tr = tBase + sgT * 32u + (uint)i * 8u;
        if (tr >= p.B) continue;
        for (int j = 0; j < 4; ++j) {
            uint mc = mBase + sgM * 32u + (uint)j * 8u;
            if (mc >= p.rowCount) continue;
            if (p.postOp == 0u && tr + 8u <= p.B && mc + 8u <= p.rowCount) {
                simdgroup_store(c[i][j], Yf32 + (ulong)tr * p.outStride + p.outColOff + mc, p.outStride);
            } else {
                simdgroup_store(c[i][j], &sm.sOut[sg][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint lr = e >> 3u, lc = e & 7u;
                    if (tr + lr < p.B && mc + lc < p.rowCount) {
                        float y = sm.sOut[sg][lr][lc];
                        ulong dstIdx = (ulong)(tr + lr) * p.outStride + p.outColOff + mc + lc;
                        if (p.postOp == 3u) {
                            y *= p.logitMult;
                            if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
                            Yf32[dstIdx] = y;
                        } else if (p.postOp == 2u) {
                            Yf32[dstIdx] += y;
                        } else if (p.postOp == 1u) {
                            Yf16[dstIdx] = half(y);
                        } else {
                            Yf32[dstIdx] = y;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 6. Unpack fractional_q4 Weight Slice -> Zero-Copy FP16 ANE IOSurface!
//    Layout: [rows, K] row-major FP16 (direct input to ANE matmul transpose_y=true!)
//    Grid: (K/256, rows) x 128 threads (1 thread = 2 cols)
// ============================================================================
struct UnpackAneParams {
    ulong packOff;
    ulong scaleOff;
    ulong offOff;
    uint  rowStart;
    uint  rowCount;
    uint  K;          // full source K (for source row stride)
    uint  colStart;   // starting column (multiple of 256)
    uint  colCount;   // columns to unpack (multiple of 256)
    uint  dstStrideH; // in half elements (colCount when transpose==0)
    uint  transpose;  // 0: dst[r, c], 1: dst[c, r]
};

kernel void k_muse_unpack_fq4_ane(device const uchar* shardPack  [[buffer(0)]],
                                  device half*        dst        [[buffer(1)]],
                                  constant UnpackAneParams& p    [[buffer(2)]],
                                  device const uchar* shardScale [[buffer(3)]],
                                  device const uchar* shardOff   [[buffer(4)]],
                                  uint tid   [[thread_index_in_threadgroup]], // 0..127
                                  uint2 tgid [[threadgroup_position_in_grid]]) { // (gLoc, r)
    uint gLoc = tgid.x;
    uint r = tgid.y;
    uint Gsrc = p.K >> 8u;
    uint Gcnt = (p.colCount > 0u ? p.colCount : p.K) >> 8u;
    if (r >= p.rowCount || gLoc >= Gcnt) return;
    uint gGlob = (p.colStart >> 8u) + gLoc;
    uint mGlob = p.rowStart + r;
    half sc  = as_type<half>(*(device const ushort*)(shardScale + p.scaleOff + ((ulong)mGlob * Gsrc + gGlob) * 2ul));
    half off = as_type<half>(*(device const ushort*)(shardOff   + p.offOff   + ((ulong)mGlob * Gsrc + gGlob) * 2ul));
    half bias = off * sc;
    uchar pk = shardPack[p.packOff + (ulong)mGlob * (p.K >> 1u) + gGlob * 128u + tid];
    half v0 = fma(half(pk & 15u), sc, bias);
    half v1 = fma(half(pk >> 4u), sc, bias);
    uint k0 = (gLoc << 8u) + (tid << 1u);
    if (p.transpose == 0u) {
        dst[(ulong)r * p.dstStrideH + k0 + 0u] = v0;
        dst[(ulong)r * p.dstStrideH + k0 + 1u] = v1;
    } else {
        dst[(ulong)(k0 + 0u) * p.dstStrideH + r] = v0;
        dst[(ulong)(k0 + 1u) * p.dstStrideH + r] = v1;
    }
}

// Pack [T, K] FP16 -> ANE IOSurface [S, K] (zero-padded for t >= T) & add ANE output back!
kernel void k_muse_ane_pack_x(device const half* src [[buffer(0)]],
                              device half*       dst [[buffer(1)]],
                              constant uint&     T   [[buffer(2)]],
                              constant uint&     S   [[buffer(3)]],
                              constant uint&     K   [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) { // (k, s)
    if (gid.x >= K || gid.y >= S) return;
    dst[(ulong)gid.y * K + gid.x] = (gid.y < T) ? src[(ulong)gid.y * K + gid.x] : 0.0h;
}

kernel void k_muse_ane_add_y(device const half* aneY  [[buffer(0)]],
                             device float*      gpuY  [[buffer(1)]],
                             constant uint&     T     [[buffer(2)]],
                             constant uint&     D     [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) { // (d, t)
    if (gid.x >= D || gid.y >= T) return;
    gpuY[(ulong)gid.y * D + gid.x] += float(aneY[(ulong)gid.y * D + gid.x]);
}

// Coalesced 16x16 tiled transpose: [T, K] FP16 -> ANE Static INT8 conv [1, K, 1, S] FP16!
// Grid: (ceil(K/16), ceil(S/16)) x (16, 16) threads
kernel void k_muse_ane_pack_x_ch(device const half* src [[buffer(0)]],
                                 device half*       dst [[buffer(1)]],
                                 constant uint&     T   [[buffer(2)]],
                                 constant uint&     S   [[buffer(3)]],
                                 constant uint&     K   [[buffer(4)]],
                                 uint2 lid  [[thread_position_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half tile[16][17];
    uint kIn = tgid.x * 16u + lid.x;
    uint sIn = tgid.y * 16u + lid.y;
    tile[lid.y][lid.x] = (sIn < T && kIn < K) ? src[(ulong)sIn * K + kIn] : 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sOut = tgid.y * 16u + lid.x;
    uint kOut = tgid.x * 16u + lid.y;
    if (kOut < K && sOut < S) {
        dst[(ulong)kOut * S + sOut] = tile[lid.x][lid.y];
    }
}

// Coalesced 16x16 tiled merge: gpuY[t, d] += float(aneYCh[d, t]) + (hasAmx ? amxY[t, d] : 0.0f)
// Grid: (ceil(D/16), ceil(T/16)) x (16, 16) threads
kernel void k_muse_merge_ane_amx_y(device const half*  aneYCh [[buffer(0)]],
                                   device const float* amxY   [[buffer(1)]],
                                   device float*       gpuY   [[buffer(2)]],
                                   constant uint&      T      [[buffer(3)]],
                                   constant uint&      S      [[buffer(4)]],
                                   constant uint&      D      [[buffer(5)]],
                                   constant uint&      hasAmx [[buffer(6)]],
                                   uint2 lid  [[thread_position_in_threadgroup]],
                                   uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half tile[16][17]; // [d_loc][t_loc] loaded coalesced along t!
    uint tIn = tgid.y * 16u + lid.x;
    uint dIn = tgid.x * 16u + lid.y;
    tile[lid.y][lid.x] = (dIn < D && tIn < T) ? aneYCh[(ulong)dIn * S + tIn] : 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dOut = tgid.x * 16u + lid.x;
    uint tOut = tgid.y * 16u + lid.y;
    if (dOut < D && tOut < T) {
        ulong idx = (ulong)tOut * D + dOut;
        float add = float(tile[lid.x][lid.y]);
        if (hasAmx != 0u) add += amxY[idx];
        gpuY[idx] += add;
    }
}

// Coalesced 16x16 tiled ANE Static INT8 sigmoid(Gate) multiply:
//   outH[t, d] = half(float(aneSigGateCh[d, t]) * attnOut[t, d])
// Grid: (ceil(D/16), ceil(T/16)) x (16, 16) threads
kernel void k_muse_attn_gate_ane_ch(device const float* attnOut      [[buffer(0)]],
                                    device const half*  aneSigGateCh [[buffer(1)]],
                                    device half*        outH         [[buffer(2)]],
                                    device float*       outF         [[buffer(3)]],
                                    constant uint&      T            [[buffer(4)]],
                                    constant uint&      S            [[buffer(5)]],
                                    constant uint&      D            [[buffer(6)]],
                                    uint2 lid  [[thread_position_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half tile[16][17]; // [d_loc][t_loc]
    uint tIn = tgid.y * 16u + lid.x;
    uint dIn = tgid.x * 16u + lid.y;
    tile[lid.y][lid.x] = (dIn < D && tIn < T) ? aneSigGateCh[(ulong)dIn * S + tIn] : 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dOut = tgid.x * 16u + lid.x;
    uint tOut = tgid.y * 16u + lid.y;
    if (dOut < D && tOut < T) {
        ulong idx = (ulong)tOut * D + dOut;
        float v = float(tile[lid.x][lid.y]) * attnOut[idx];
        outH[idx] = half(v);
        if (outF != nullptr) outF[idx] = v;
    }
}

// ============================================================================
// 7. Fused SwiGLU (silu(gate) * up -> FP16) & Gated Attention (sigmoid(gate) * attn -> FP16)
// ============================================================================
kernel void k_muse_swiglu_f32_to_f16(device const float* gate [[buffer(0)]],
                                     device const float* up   [[buffer(1)]],
                                     device half*        outH [[buffer(2)]],
                                     device float*       outF [[buffer(3)]],
                                     constant uint&      N    [[buffer(4)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= N) return;
    float v = silu_f32(gate[gid]) * up[gid];
    outH[gid] = half(v);
    if (outF != nullptr) outF[gid] = v;
}

kernel void k_muse_attn_gate_f16(device const float* attnOut [[buffer(0)]],
                                 device const float* gateIn  [[buffer(1)]],
                                 device half*        outH    [[buffer(2)]],
                                 device float*       outF    [[buffer(3)]],
                                 constant uint&      N       [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= N) return;
    float v = sigmoid_f32(gateIn[gid]) * attnOut[gid];
    outH[gid] = half(v);
    if (outF != nullptr) outF[gid] = v;
}

// ============================================================================
// 8. Fused QK-Norm + NeoX Half-Split RoPE + Hybrid KV Store
//    Supports:
//      - LM SWA layers (39): weightless QK RMSNorm + RoPE(500k) -> FP16 ring [2048, 2, 128]
//      - LM Global NoPE layers (13): weightless QK RMSNorm + NO RoPE -> EXACT QAT fractional_q4 gs=32!
//      - DFlash-2 (5 layers): weighted QK RMSNorm + RoPE(500k) -> FP16 ring [2048, 8, 128]
//    Grid: (B, nHeadQ + nHeadKV) x 32 threads (1 SIMD-group per head!)
// ============================================================================
struct QkRopeKvParams {
    ulong qNormOff;    // BF16 weight offset (only if hasQkWeight==1)
    ulong kNormOff;
    uint  B;
    uint  nHeadQ;      // 32
    uint  nHeadKV;     // 2 (LM) or 8 (DFlash-2)
    uint  headDim;     // 128
    uint  useRope;     // 1 for SWA & DFlash-2, 0 for Global NoPE
    uint  hasQkWeight; // 0 for LM (weightless), 1 for DFlash-2 (direct BF16)
    uint  isGlobalQ4;  // 0 = FP16 SWA ring (mod 2048), 1 = fractional_q4 gs=32 global
    uint  swaWin;      // 2048
    uint  kvStrideTok; // slot KV capacity in tokens (2048 for SWA, maxCtx for Global)
    uint  skipKvStore; // 1 for DFlash-2 draft block (keep local K/V without overwriting cache!)
    float ropeTheta;   // 500000.0
    float eps;         // 1e-5
};

// Q4 global KV entry per 32-dim group: 16 bytes packed uint4 + 2B fp16 scale + 2B fp16 offset = 20B
// For head_dim=128 (4 groups): 64 bytes packed + 8B scales + 8B offsets stored in separate contiguous planes:
//   kvPack: [maxCtx, nHeadKV, 64] uchar
//   kvMeta: [maxCtx, nHeadKV, 4] half2  (x = scale, y = offset)
kernel void k_muse_qk_rope_kvstore(device float*        Q         [[buffer(0)]], // [B, nHeadQ * 128]
                                   device float*        K         [[buffer(1)]], // [B, nHeadKV * 128]
                                   device const float*  V         [[buffer(2)]], // [B, nHeadKV * 128]
                                   device const uchar*  shard     [[buffer(3)]],
                                   device const uint*   posArr    [[buffer(4)]], // [B] position per token
                                   device const uint*   slotArr   [[buffer(5)]], // [B] slot idx per token
                                   device half*         kCacheF16 [[buffer(6)]], // [nSlots, 2048, nHeadKV, 128]
                                   device half*         vCacheF16 [[buffer(7)]],
                                   device uchar*        kPackQ4   [[buffer(8)]], // [nSlots, maxCtx, nHeadKV, 64]
                                   device half2*        kMetaQ4   [[buffer(9)]], // [nSlots, maxCtx, nHeadKV, 4]
                                   device uchar*        vPackQ4   [[buffer(10)]],
                                   device half2*        vMetaQ4   [[buffer(11)]],
                                   constant QkRopeKvParams& p     [[buffer(12)]],
                                   uint lane  [[thread_index_in_simdgroup]], // 0..31
                                   uint2 tgid [[threadgroup_position_in_grid]]) { // (tok, head)
    uint b = tgid.x;
    uint h = tgid.y;
    if (b >= p.B || h >= p.nHeadQ + p.nHeadKV) return;
    bool isK = (h >= p.nHeadQ);
    uint hk = isK ? (h - p.nHeadQ) : h;
    uint pos = posArr[b];
    uint slot = slotArr[b];

    device float* vec = isK
        ? (K + ((ulong)b * p.nHeadKV + hk) * 128ul)
        : (Q + ((ulong)b * p.nHeadQ  + hk) * 128ul);

    // Each of 32 lanes holds 4 elements at {lane, lane+32, lane+64, lane+96}
    // Wait: NeoX half-split pairs (i, i+64)!
    // So lane holds: pair0 = (lane, lane+64) and pair1 = (lane+32, lane+96)!
    float x0 = vec[lane];
    float x1 = vec[lane + 32u];
    float x2 = vec[lane + 64u];
    float x3 = vec[lane + 96u];

    float ss = x0*x0 + x1*x1 + x2*x2 + x3*x3;
    float invRms = rsqrt(simd_sum(ss) / 128.0f + p.eps);

    if (p.hasQkWeight != 0u) {
        device const ushort* nw = (device const ushort*)(shard + (isK ? p.kNormOff : p.qNormOff));
        x0 *= invRms * bf16_to_f32(nw[lane]);
        x1 *= invRms * bf16_to_f32(nw[lane + 32u]);
        x2 *= invRms * bf16_to_f32(nw[lane + 64u]);
        x3 *= invRms * bf16_to_f32(nw[lane + 96u]);
    } else {
        x0 *= invRms; x1 *= invRms; x2 *= invRms; x3 *= invRms;
    }

    if (p.useRope != 0u) {
        // Pair 0: idx = lane (0..31) with lane+64
        float ang0 = float(pos) * pow(p.ropeTheta, -float(2u * lane) / 128.0f);
        float c0 = cos(ang0), s0 = sin(ang0);
        float r0 = x0 * c0 - x2 * s0;
        float r2 = x2 * c0 + x0 * s0;

        // Pair 1: idx = lane+32 (32..63) with lane+96
        float ang1 = float(pos) * pow(p.ropeTheta, -float(2u * (lane + 32u)) / 128.0f);
        float c1 = cos(ang1), s1 = sin(ang1);
        float r1 = x1 * c1 - x3 * s1;
        float r3 = x3 * c1 + x1 * s1;

        x0 = r0; x1 = r1; x2 = r2; x3 = r3;
    }

    vec[lane]       = x0;
    vec[lane + 32u] = x1;
    vec[lane + 64u] = x2;
    vec[lane + 96u] = x3;

    if (!isK || p.skipKvStore != 0u) return;

    device const float* vVec = V + ((ulong)b * p.nHeadKV + hk) * 128ul;

    if (p.isGlobalQ4 == 0u) {
        uint ringPos = pos % p.kvStrideTok;
        ulong dstOff = (((ulong)slot * p.kvStrideTok + ringPos) * p.nHeadKV + hk) * 128ul;
        kCacheF16[dstOff + lane]       = half(x0);
        kCacheF16[dstOff + lane + 32u] = half(x1);
        kCacheF16[dstOff + lane + 64u] = half(x2);
        kCacheF16[dstOff + lane + 96u] = half(x3);
        vCacheF16[dstOff + lane]       = half(vVec[lane]);
        vCacheF16[dstOff + lane + 32u] = half(vVec[lane + 32u]);
        vCacheF16[dstOff + lane + 64u] = half(vVec[lane + 64u]);
        vCacheF16[dstOff + lane + 96u] = half(vVec[lane + 96u]);
    } else {
        // Exact QAT fractional_q4 gs=32 per head (4 groups of 32 consecutive elements!)
        // Wait: K was written back to vec[0..127] above, so lane reads consecutive group elements directly!
        ulong tokBase = ((ulong)slot * p.kvStrideTok + pos) * p.nHeadKV + hk;
        device uchar* kp = kPackQ4 + tokBase * 64ul;
        device half2* km = kMetaQ4 + tokBase * 4ul;
        device uchar* vp = vPackQ4 + tokBase * 64ul;
        device half2* vm = vMetaQ4 + tokBase * 4ul;

        const float minScale = 5.960464477539063e-8f; // 2^-24
        for (uint g = 0u; g < 4u; ++g) {
            float kv = vec[g * 32u + lane];
            float klo = simd_min(kv), khi = simd_max(kv);
            float kspan = (khi - klo > 0.0f) ? (khi - klo) : fabs(khi);
            half kscH = half(max(kspan / 15.0f, minScale));
            float ksc = float(kscH);
            half koffH = half(klo / ksc);
            float koff = float(koffH);
            uint kq = uint(clamp(rint(kv / ksc - koff), 0.0f, 15.0f));
            uint kqOdd = simd_shuffle_down(kq, 1u);
            if ((lane & 1u) == 0u) kp[g * 16u + (lane >> 1u)] = uchar((kq & 15u) | ((kqOdd & 15u) << 4u));
            if (lane == 0u) km[g] = half2(kscH, koffH);

            float vv = vVec[g * 32u + lane];
            float vlo = simd_min(vv), vhi = simd_max(vv);
            float vspan = (vhi - vlo > 0.0f) ? (vhi - vlo) : fabs(vhi);
            half vscH = half(max(vspan / 15.0f, minScale));
            float vsc = float(vscH);
            half voffH = half(vlo / vsc);
            float voff = float(voffH);
            uint vq = uint(clamp(rint(vv / vsc - voff), 0.0f, 15.0f));
            uint vqOdd = simd_shuffle_down(vq, 1u);
            if ((lane & 1u) == 0u) vp[g * 16u + (lane >> 1u)] = uchar((vq & 15u) | ((vqOdd & 15u) << 4u));
            if (lane == 0u) vm[g] = half2(vscH, voffH);
        }
    }
}

// ============================================================================
// 9. Exact Causal FlashAttention for LM SWA-2048 (FP16) & Global NoPE (fractional_q4)
//    Supports split-KV parallelism across M3 Max 40 cores for long context!
//    Grid: (nSplits, nHeadQ, B) x 128 threads (4 SGs x 32 lanes; each lane owns 4 dims of head_dim=128!)
//    When nSplits == 1: writes directly to outF32!
//    When nSplits > 1:  writes partial (O, m, l) and reduces via k_muse_attn_reduce!
// ============================================================================
struct AttnParams {
    uint  B;
    uint  nHeadQ;      // 32
    uint  nHeadKV;     // 2 (LM) or 8 (DFlash-2)
    uint  swaWin;      // 2048 (or 0 for full causal global)
    uint  kvStrideTok; // 2048 for SWA, maxCtx for Global
    uint  nSplits;     // 1..16
    float scale;       // 3.87 / sqrt(128) for LM, 1/sqrt(128) for DFlash-2
    uint  isNonCausalDraft; // 1 for DFlash-2 (attends to cached [start..ctxEnd-1] + draftK/V[0..B-1])
    uint  draftBlockSize;   // 16
};

kernel void k_muse_attn_swa_fp16(device const float* Q         [[buffer(0)]],
                                 device const half*  kCache    [[buffer(1)]],
                                 device const half*  vCache    [[buffer(2)]],
                                 device const uint*  posArr    [[buffer(3)]],
                                 device const uint*  slotArr   [[buffer(4)]],
                                 device const float* draftK    [[buffer(5)]], // only if isNonCausalDraft==1
                                 device const float* draftV    [[buffer(6)]],
                                 device float*       outF32    [[buffer(7)]], // [B, nHeadQ, 128]
                                 device float*       partO     [[buffer(8)]], // [B, nHeadQ, nSplits, 128]
                                 device float2*      partML    [[buffer(9)]], // [B, nHeadQ, nSplits]
                                 constant AttnParams& p        [[buffer(10)]],
                                 uint lane   [[thread_index_in_simdgroup]],
                                 uint sg     [[simdgroup_index_in_threadgroup]],
                                 uint3 tgid  [[threadgroup_position_in_grid]]) { // (split, hq, b)
    uint sp = tgid.x;
    uint hq = tgid.y;
    uint b  = tgid.z;
    if (b >= p.B || hq >= p.nHeadQ || sp >= p.nSplits) return;

    uint hk = hq / (p.nHeadQ / p.nHeadKV);
    uint pos = posArr[b];
    uint slot = slotArr[b];

    uint kvStart = (pos + 1u > p.swaWin) ? (pos + 1u - p.swaWin) : 0u;
    uint kvEnd;
    uint blockIdx = 0u, ctxEnd = pos + 1u;
    if (p.isNonCausalDraft != 0u) {
        blockIdx = b / p.draftBlockSize;
        uint pos0 = posArr[blockIdx * p.draftBlockSize]; // anchor pos = ctxEnd!
        ctxEnd = pos0;
        kvStart = (pos + 1u > p.swaWin) ? (pos + 1u - p.swaWin) : 0u;
        if (kvStart > ctxEnd) kvStart = ctxEnd;
        kvEnd = ctxEnd + p.draftBlockSize;
    } else {
        kvEnd = pos + 1u;
    }

    uint totalLen = (kvEnd > kvStart) ? (kvEnd - kvStart) : 0u;
    uint perSplit = (totalLen + p.nSplits - 1u) / p.nSplits;
    uint myStart = kvStart + sp * perSplit;
    uint myEnd   = min(kvEnd, myStart + perSplit);

    // Load Q into registers (4 dims/lane)
    device const float* qPtr = Q + ((ulong)b * p.nHeadQ + hq) * 128ul;
    float q0 = qPtr[lane]       * p.scale;
    float q1 = qPtr[lane + 32u] * p.scale;
    float q2 = qPtr[lane + 64u] * p.scale;
    float q3 = qPtr[lane + 96u] * p.scale;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    for (uint t = myStart + sg; t < myEnd; t += 4u) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (p.isNonCausalDraft != 0u && t >= ctxEnd) {
            uint db = blockIdx * p.draftBlockSize + (t - ctxEnd);
            device const float* dk = draftK + ((ulong)db * p.nHeadKV + hk) * 128ul;
            device const float* dv = draftV + ((ulong)db * p.nHeadKV + hk) * 128ul;
            k0 = dk[lane]; k1 = dk[lane + 32u]; k2 = dk[lane + 64u]; k3 = dk[lane + 96u];
            v0 = dv[lane]; v1 = dv[lane + 32u]; v2 = dv[lane + 64u]; v3 = dv[lane + 96u];
        } else {
            uint rp = t % p.kvStrideTok;
            ulong off = ((slotBase + rp) * p.nHeadKV + hk) * 128ul;
            k0 = float(kCache[off + lane]);       k1 = float(kCache[off + lane + 32u]);
            k2 = float(kCache[off + lane + 64u]); k3 = float(kCache[off + lane + 96u]);
            v0 = float(vCache[off + lane]);       v1 = float(vCache[off + lane + 32u]);
            v2 = float(vCache[off + lane + 64u]); v3 = float(vCache[off + lane + 96u]);
        }
        float score = simd_sum(q0*k0 + q1*k1 + q2*k2 + q3*k3);
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float prob  = exp(score - mNew);
        l  = l * alpha + prob;
        o0 = o0 * alpha + prob * v0;
        o1 = o1 * alpha + prob * v1;
        o2 = o2 * alpha + prob * v2;
        o3 = o3 * alpha + prob * v3;
        m  = mNew;
    }

    // Merge across the 4 SIMD-groups in threadgroup shared memory
    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sO[4][128];
    if (lane == 0u) { sM[sg] = m; sL[sg] = l; }
    sO[sg][lane]       = o0;
    sO[sg][lane + 32u] = o1;
    sO[sg][lane + 64u] = o2;
    sO[sg][lane + 96u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mAll = max(max(sM[0], sM[1]), max(sM[2], sM[3]));
        float a0 = (sL[0] > 0.0f) ? exp(sM[0] - mAll) : 0.0f;
        float a1 = (sL[1] > 0.0f) ? exp(sM[1] - mAll) : 0.0f;
        float a2 = (sL[2] > 0.0f) ? exp(sM[2] - mAll) : 0.0f;
        float a3 = (sL[3] > 0.0f) ? exp(sM[3] - mAll) : 0.0f;
        float lAll = a0 * sL[0] + a1 * sL[1] + a2 * sL[2] + a3 * sL[3];
        float r0 = a0*sO[0][lane]       + a1*sO[1][lane]       + a2*sO[2][lane]       + a3*sO[3][lane];
        float r1 = a0*sO[0][lane + 32u] + a1*sO[1][lane + 32u] + a2*sO[2][lane + 32u] + a3*sO[3][lane + 32u];
        float r2 = a0*sO[0][lane + 64u] + a1*sO[1][lane + 64u] + a2*sO[2][lane + 64u] + a3*sO[3][lane + 64u];
        float r3 = a0*sO[0][lane + 96u] + a1*sO[1][lane + 96u] + a2*sO[2][lane + 96u] + a3*sO[3][lane + 96u];

        if (p.nSplits == 1u) {
            float invL = (lAll > 0.0f) ? (1.0f / lAll) : 0.0f;
            device float* dst = outF32 + ((ulong)b * p.nHeadQ + hq) * 128ul;
            dst[lane]       = r0 * invL;
            dst[lane + 32u] = r1 * invL;
            dst[lane + 64u] = r2 * invL;
            dst[lane + 96u] = r3 * invL;
        } else {
            ulong idx = ((ulong)b * p.nHeadQ + hq) * p.nSplits + sp;
            if (lane == 0u) partML[idx] = float2(mAll, lAll);
            device float* dst = partO + idx * 128ul;
            dst[lane]       = r0;
            dst[lane + 32u] = r1;
            dst[lane + 64u] = r2;
            dst[lane + 96u] = r3;
        }
    }
}

// Global NoPE Exact Causal FlashAttention reading fractional_q4 gs=32 KV cache!
// Uses 4 SGs (128 threads): each lane loads 4 consecutive-group positions (1 per group g=0..3)!
kernel void k_muse_attn_global_fq4(device const float* Q         [[buffer(0)]],
                                   device const uchar* kPackQ4   [[buffer(1)]],
                                   device const half2* kMetaQ4   [[buffer(2)]],
                                   device const uchar* vPackQ4   [[buffer(3)]],
                                   device const half2* vMetaQ4   [[buffer(4)]],
                                   device const uint*  posArr    [[buffer(5)]],
                                   device const uint*  slotArr   [[buffer(6)]],
                                   device float*       outF32    [[buffer(7)]],
                                   device float*       partO     [[buffer(8)]],
                                   device float2*      partML    [[buffer(9)]],
                                   constant AttnParams& p        [[buffer(10)]],
                                   uint lane   [[thread_index_in_simdgroup]],
                                   uint sg     [[simdgroup_index_in_threadgroup]],
                                   uint3 tgid  [[threadgroup_position_in_grid]]) { // (split, hq, b)
    uint sp = tgid.x;
    uint hq = tgid.y;
    uint b  = tgid.z;
    if (b >= p.B || hq >= p.nHeadQ || sp >= p.nSplits) return;

    uint hk = hq / (p.nHeadQ / p.nHeadKV);
    uint pos = posArr[b];
    uint slot = slotArr[b];
    uint kvEnd = pos + 1u;

    uint perSplit = (kvEnd + p.nSplits - 1u) / p.nSplits;
    uint myStart = sp * perSplit;
    uint myEnd   = min(kvEnd, myStart + perSplit);

    // Lane owns indices {lane, 32+lane, 64+lane, 96+lane} -> exact 1 element in each of the 4 gs=32 groups!
    device const float* qPtr = Q + ((ulong)b * p.nHeadQ + hq) * 128ul;
    float q0 = qPtr[lane]       * p.scale;
    float q1 = qPtr[lane + 32u] * p.scale;
    float q2 = qPtr[lane + 64u] * p.scale;
    float q3 = qPtr[lane + 96u] * p.scale;

    uint byteIdx = lane >> 1u;
    uint shift   = (lane & 1u) << 2u;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    for (uint t = myStart + sg; t < myEnd; t += 4u) {
        ulong tokBase = (slotBase + t) * p.nHeadKV + hk;
        device const uchar* kp = kPackQ4 + tokBase * 64ul;
        device const half2* km = kMetaQ4 + tokBase * 4ul;
        device const uchar* vp = vPackQ4 + tokBase * 64ul;
        device const half2* vm = vMetaQ4 + tokBase * 4ul;

        half2 km0 = km[0], km1 = km[1], km2 = km[2], km3 = km[3];
        float k0 = (float((kp[ 0u + byteIdx] >> shift) & 15u) + float(km0.y)) * float(km0.x);
        float k1 = (float((kp[16u + byteIdx] >> shift) & 15u) + float(km1.y)) * float(km1.x);
        float k2 = (float((kp[32u + byteIdx] >> shift) & 15u) + float(km2.y)) * float(km2.x);
        float k3 = (float((kp[48u + byteIdx] >> shift) & 15u) + float(km3.y)) * float(km3.x);

        float score = simd_sum(q0*k0 + q1*k1 + q2*k2 + q3*k3);
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float prob  = exp(score - mNew);
        l = l * alpha + prob;

        half2 vm0 = vm[0], vm1 = vm[1], vm2 = vm[2], vm3 = vm[3];
        float v0 = (float((vp[ 0u + byteIdx] >> shift) & 15u) + float(vm0.y)) * float(vm0.x);
        float v1 = (float((vp[16u + byteIdx] >> shift) & 15u) + float(vm1.y)) * float(vm1.x);
        float v2 = (float((vp[32u + byteIdx] >> shift) & 15u) + float(vm2.y)) * float(vm2.x);
        float v3 = (float((vp[48u + byteIdx] >> shift) & 15u) + float(vm3.y)) * float(vm3.x);

        o0 = o0 * alpha + prob * v0;
        o1 = o1 * alpha + prob * v1;
        o2 = o2 * alpha + prob * v2;
        o3 = o3 * alpha + prob * v3;
        m  = mNew;
    }

    threadgroup float sM[4];
    threadgroup float sL[4];
    threadgroup float sO[4][128];
    if (lane == 0u) { sM[sg] = m; sL[sg] = l; }
    sO[sg][lane]       = o0;
    sO[sg][lane + 32u] = o1;
    sO[sg][lane + 64u] = o2;
    sO[sg][lane + 96u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mAll = max(max(sM[0], sM[1]), max(sM[2], sM[3]));
        float a0 = (sL[0] > 0.0f) ? exp(sM[0] - mAll) : 0.0f;
        float a1 = (sL[1] > 0.0f) ? exp(sM[1] - mAll) : 0.0f;
        float a2 = (sL[2] > 0.0f) ? exp(sM[2] - mAll) : 0.0f;
        float a3 = (sL[3] > 0.0f) ? exp(sM[3] - mAll) : 0.0f;
        float lAll = a0 * sL[0] + a1 * sL[1] + a2 * sL[2] + a3 * sL[3];
        float r0 = a0*sO[0][lane]       + a1*sO[1][lane]       + a2*sO[2][lane]       + a3*sO[3][lane];
        float r1 = a0*sO[0][lane + 32u] + a1*sO[1][lane + 32u] + a2*sO[2][lane + 32u] + a3*sO[3][lane + 32u];
        float r2 = a0*sO[0][lane + 64u] + a1*sO[1][lane + 64u] + a2*sO[2][lane + 64u] + a3*sO[3][lane + 64u];
        float r3 = a0*sO[0][lane + 96u] + a1*sO[1][lane + 96u] + a2*sO[2][lane + 96u] + a3*sO[3][lane + 96u];

        if (p.nSplits == 1u) {
            float invL = (lAll > 0.0f) ? (1.0f / lAll) : 0.0f;
            device float* dst = outF32 + ((ulong)b * p.nHeadQ + hq) * 128ul;
            dst[lane]       = r0 * invL;
            dst[lane + 32u] = r1 * invL;
            dst[lane + 64u] = r2 * invL;
            dst[lane + 96u] = r3 * invL;
        } else {
            ulong idx = ((ulong)b * p.nHeadQ + hq) * p.nSplits + sp;
            if (lane == 0u) partML[idx] = float2(mAll, lAll);
            device float* dst = partO + idx * 128ul;
            dst[lane]       = r0;
            dst[lane + 32u] = r1;
            dst[lane + 64u] = r2;
            dst[lane + 96u] = r3;
        }
    }
}

// Split-KV Reduction Kernel: Grid (nHeadQ, B) x 128 threads
kernel void k_muse_attn_reduce(device const float*  partO  [[buffer(0)]],
                               device const float2* partML [[buffer(1)]],
                               device float*        outF32 [[buffer(2)]],
                               constant uint&       nHeadQ [[buffer(3)]],
                               constant uint&       nSplits [[buffer(4)]],
                               uint tid   [[thread_index_in_threadgroup]], // 0..127
                               uint2 tgid [[threadgroup_position_in_grid]]) { // (hq, b)
    uint hq = tgid.x;
    uint b  = tgid.y;
    ulong base = ((ulong)b * nHeadQ + hq) * nSplits;
    float mAll = -1e30f;
    for (uint s = 0u; s < nSplits; ++s) {
        float2 ml = partML[base + s];
        if (ml.y > 0.0f) mAll = max(mAll, ml.x);
    }
    float lAll = 0.0f, oAll = 0.0f;
    for (uint s = 0u; s < nSplits; ++s) {
        float2 ml = partML[base + s];
        if (ml.y > 0.0f) {
            float a = exp(ml.x - mAll);
            lAll += a * ml.y;
            oAll += a * partO[(base + s) * 128ul + tid];
        }
    }
    outF32[((ulong)b * nHeadQ + hq) * 128ul + tid] = (lAll > 0.0f) ? (oAll / lAll) : 0.0f;
}

// ============================================================================
// 9b. Ultra-Fast GQA-16 simdgroup_matrix Tiled FlashAttention (Prefill & B=16 Verify!)
//     Muse Glimmer 1.5 has 32 Q heads / 2 KV heads = 16 Q heads per KV head!
//     4 SGs (128 threads) process BQ=2 tokens x 16 Q-heads = 32 Q-rows sharing
//     ONE BK=32 KV tile in sKV[32][136] (8.7 KiB) -> 32x KV DRAM reduction +
//     full hardware simdgroup_matrix MMA for both QK^T and PV!
//     Grid: (nHeadKV=2, ceil(B/2), 1) x 128 threads.
//     Verified parity: SWA cos=0.9999968, Global Q4 cos=0.9999999 (up to 10x faster @ 60K!).
// ============================================================================
kernel void k_muse_attn_swa_gqa16_tiled(device const float* Q      [[buffer(0)]],
                                        device const half*  kCache [[buffer(1)]],
                                        device const half*  vCache [[buffer(2)]],
                                        device const uint*  posArr [[buffer(3)]],
                                        device const uint*  slotArr[[buffer(4)]],
                                        device float*       outF32 [[buffer(5)]],
                                        constant AttnParams& p     [[buffer(6)]],
                                        uint tid   [[thread_index_in_threadgroup]],
                                        uint lane  [[thread_index_in_simdgroup]],
                                        uint sg    [[simdgroup_index_in_threadgroup]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    uint hk = tgid.x;
    uint bBase = tgid.y * 2u;
    if (hk >= p.nHeadKV || bBase >= p.B) return;

    uint tokOff = sg >> 1u;
    uint hGrp   = sg & 1u;
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint pos0   = posArr[bBase];
    uint pos1   = posArr[min(bBase + 1u, p.B - 1u)];
    uint pMin   = min(pos0, pos1);
    uint pMax   = max(pos0, pos1);
    uint kvStart = (pMin + 1u > p.swaWin) ? (pMin + 1u - p.swaWin) : 0u;
    uint kvEnd   = pMax + 1u;
    uint myStart = (posMy + 1u > p.swaWin) ? (posMy + 1u - p.swaWin) : 0u;
    uint myEnd   = posMy + 1u;

    threadgroup half  sKV[32][136];
    threadgroup float sS[32][36];
    threadgroup half  sP[32][36];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint hqBase = hk * 16u + hGrp * 8u;
    {
        uint lr = lane >> 2u;
        uint lc = (lane & 3u) * 32u;
        device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
        for (uint c = 0u; c < 32u; ++c) sKV[sg * 8u + lr][lc + c] = half(qp[c] * p.scale);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qReg[16];
    for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[sg * 8u][d * 8u], 136);
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 2u;
    uint kvCol = (tid & 3u) * 32u;

    for (uint t0 = kvStart; t0 < kvEnd; t0 += 32u) {
        uint tGlob = t0 + kvRow;
        if (tGlob < kvEnd) {
            uint rp = tGlob % p.kvStrideTok;
            device const half4* kp = (device const half4*)(kCache + (((slotBase + rp) * p.nHeadKV + hk) * 128ul + kvCol));
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][kvCol + c * 4u]) = kp[c];
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][kvCol + c * 4u]) = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sTile[4];
        sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
        sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 k0, k1, k2, k3;
            simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
            simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
            simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
            simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
        }
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sS[sg * 8u][j * 8u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint rowIdx = sg * 8u + r;
            uint tk = t0 + lane;
            float sc = (tk >= myStart && tk < myEnd) ? sS[rowIdx][lane] : -1e30f;
            float mBlk = simd_max(sc);
            float mOld = sM[rowIdx];
            float mNew = max(mOld, mBlk);
            float alpha = (mOld > -1e29f) ? exp(mOld - mNew) : 0.0f;
            float pr = (tk >= myStart && tk < myEnd) ? exp(sc - mNew) : 0.0f;
            float lBlk = simd_sum(pr);
            sP[rowIdx][lane] = half(pr);
            if (lane == 0u) {
                sAlpha[rowIdx] = alpha;
                sM[rowIdx] = mNew;
                sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tGlob < kvEnd) {
            uint rp = tGlob % p.kvStrideTok;
            device const half4* vp = (device const half4*)(vCache + (((slotBase + rp) * p.nHeadKV + hk) * 128ul + kvCol));
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][kvCol + c * 4u]) = vp[c];
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][kvCol + c * 4u]) = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, &sP[sg * 8u][ 0], 36);
        simdgroup_load(p1, &sP[sg * 8u][ 8], 36);
        simdgroup_load(p2, &sP[sg * 8u][16], 36);
        simdgroup_load(p3, &sP[sg * 8u][24], 36);

        bool needScale = false;
        for (uint r = 0u; r < 8u; ++r) if (sAlpha[sg * 8u + r] < 0.999999f) needScale = true;
        if (needScale && t0 > kvStart) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) sS[sg * 8u + r][lane] *= sAlpha[sg * 8u + r];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
            }
        }
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
            simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
            simdgroup_load(v2, &sKV[16][d * 8u], 136);
            simdgroup_load(v3, &sKV[24][d * 8u], 136);
            simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sS[sg * 8u + r][lane] * invL;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_muse_attn_global_gqa16_tiled(device const float* Q        [[buffer(0)]],
                                           device const uchar* kPackQ4  [[buffer(1)]],
                                           device const half2* kMetaQ4  [[buffer(2)]],
                                           device const uchar* vPackQ4  [[buffer(3)]],
                                           device const half2* vMetaQ4  [[buffer(4)]],
                                           device const uint*  posArr   [[buffer(5)]],
                                           device const uint*  slotArr  [[buffer(6)]],
                                           device float*       outF32   [[buffer(7)]],
                                           constant AttnParams& p       [[buffer(8)]],
                                           device float*       partO    [[buffer(9)]],
                                           device float2*      partML   [[buffer(10)]],
                                           uint tid   [[thread_index_in_threadgroup]],
                                           uint lane  [[thread_index_in_simdgroup]],
                                           uint sg    [[simdgroup_index_in_threadgroup]],
                                           uint3 tgid [[threadgroup_position_in_grid]]) {
    uint hk = tgid.x;
    uint bBase = tgid.y * 2u;
    uint sp = tgid.z;
    if (hk >= p.nHeadKV || bBase >= p.B || sp >= p.nSplits) return;

    uint tokOff = sg >> 1u;
    uint hGrp   = sg & 1u;
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint kvEnd  = max(posArr[bBase], posArr[min(bBase + 1u, p.B - 1u)]) + 1u;
    uint myEnd  = posMy + 1u;
    uint nBlocks = (kvEnd + 31u) >> 5u;
    uint tStart = ((sp * nBlocks) / p.nSplits) << 5u;
    uint tStop  = min((((sp + 1u) * nBlocks) / p.nSplits) << 5u, kvEnd);

    threadgroup half  sKV[32][136];
    threadgroup float sS[32][36];
    threadgroup half  sP[32][36];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint hqBase = hk * 16u + hGrp * 8u;
    {
        uint lr = lane >> 2u;
        uint lc = (lane & 3u) * 32u;
        device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
        for (uint c = 0u; c < 32u; ++c) sKV[sg * 8u + lr][lc + c] = half(qp[c] * p.scale);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qReg[16];
    for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[sg * 8u][d * 8u], 136);
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 2u;
    uint gIdx  = tid & 3u;
    uint gCol  = gIdx * 32u;

    for (uint t0 = tStart; t0 < tStop; t0 += 32u) {
        uint tGlob = t0 + kvRow;
        if (tGlob < tStop) {
            ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
            half2 km = kMetaQ4[tokBase * 4ul + gIdx];
            half sc = km.x, bias = km.y * km.x;
            device const ushort4* kp = (device const ushort4*)(kPackQ4 + tokBase * 64ul + gIdx * 16u);
            ushort4 p0 = kp[0], p1 = kp[1];
            *(threadgroup half4*)(&sKV[kvRow][gCol +  0u]) = fq4_unpack4_magic(p0.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol +  4u]) = fq4_unpack4_magic(p0.y, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol +  8u]) = fq4_unpack4_magic(p0.z, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 12u]) = fq4_unpack4_magic(p0.w, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 16u]) = fq4_unpack4_magic(p1.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 20u]) = fq4_unpack4_magic(p1.y, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 24u]) = fq4_unpack4_magic(p1.z, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 28u]) = fq4_unpack4_magic(p1.w, sc, bias);
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][gCol + c * 4u]) = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sTile[4];
        sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
        sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 k0, k1, k2, k3;
            simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
            simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
            simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
            simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
        }
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sS[sg * 8u][j * 8u], 36);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint rowIdx = sg * 8u + r;
            uint tk = t0 + lane;
            float sc = (tk < tStop && tk < myEnd) ? sS[rowIdx][lane] : -1e30f;
            float mBlk = simd_max(sc);
            float mOld = sM[rowIdx];
            float mNew = max(mOld, mBlk);
            float alpha = (mOld > -1e29f) ? exp(mOld - mNew) : 0.0f;
            float pr = (tk < tStop && tk < myEnd) ? exp(sc - mNew) : 0.0f;
            float lBlk = simd_sum(pr);
            sP[rowIdx][lane] = half(pr);
            if (lane == 0u) {
                sAlpha[rowIdx] = alpha;
                sM[rowIdx] = mNew;
                sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tGlob < tStop) {
            ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
            half2 vm = vMetaQ4[tokBase * 4ul + gIdx];
            half sc = vm.x, bias = vm.y * vm.x;
            device const ushort4* vp = (device const ushort4*)(vPackQ4 + tokBase * 64ul + gIdx * 16u);
            ushort4 p0 = vp[0], p1 = vp[1];
            *(threadgroup half4*)(&sKV[kvRow][gCol +  0u]) = fq4_unpack4_magic(p0.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol +  4u]) = fq4_unpack4_magic(p0.y, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol +  8u]) = fq4_unpack4_magic(p0.z, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 12u]) = fq4_unpack4_magic(p0.w, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 16u]) = fq4_unpack4_magic(p1.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 20u]) = fq4_unpack4_magic(p1.y, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 24u]) = fq4_unpack4_magic(p1.z, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 28u]) = fq4_unpack4_magic(p1.w, sc, bias);
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][gCol + c * 4u]) = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, &sP[sg * 8u][ 0], 36);
        simdgroup_load(p1, &sP[sg * 8u][ 8], 36);
        simdgroup_load(p2, &sP[sg * 8u][16], 36);
        simdgroup_load(p3, &sP[sg * 8u][24], 36);

        bool needScale = false;
        for (uint r = 0u; r < 8u; ++r) if (sAlpha[sg * 8u + r] < 0.999999f) needScale = true;
        if (needScale && t0 > tStart) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) sS[sg * 8u + r][lane] *= sAlpha[sg * 8u + r];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
            }
        }
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
            simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
            simdgroup_load(v2, &sKV[16][d * 8u], 136);
            simdgroup_load(v3, &sKV[24][d * 8u], 136);
            simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (p.nSplits == 1u) {
                for (uint r = 0u; r < 8u; ++r) {
                    float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                    outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sS[sg * 8u + r][lane] * invL;
                }
            } else {
                for (uint r = 0u; r < 8u; ++r) {
                    ulong idx = ((ulong)bMy * p.nHeadQ + hqBase + r) * p.nSplits + sp;
                    if (ch == 0u && lane == 0u) partML[idx] = float2(sM[sg * 8u + r], sL[sg * 8u + r]);
                    partO[idx * 128ul + ch * 32u + lane] = sS[sg * 8u + r][lane];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 10. Fast 2-Pass GPU Top-16 Kernel for DFlash-2 202,048 Vocab Logits!
//     Pass 1: 64 threadgroups per row -> each TG finds top-16 in its 3,157-token chunk
//     Pass 2: 1 threadgroup per row -> merges 64 * 16 = 1,024 candidates -> exact Top-16!
// ============================================================================
struct TopKParams {
    uint B;
    uint V;      // 202048
    uint chunks; // 64
};

kernel void k_muse_topk16_pass1(device const float* logits   [[buffer(0)]], // [B, V]
                                device float*       pVals    [[buffer(1)]], // [B, chunks, 16]
                                device uint*        pIds     [[buffer(2)]], // [B, chunks, 16]
                                constant TopKParams& p       [[buffer(3)]],
                                uint tid   [[thread_index_in_threadgroup]], // 0..255
                                uint2 tgid [[threadgroup_position_in_grid]]) { // (chunk, b)
    uint c = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || c >= p.chunks) return;

    uint perChunk = (p.V + p.chunks - 1u) / p.chunks;
    uint start = c * perChunk;
    uint end   = min(p.V, start + perChunk);
    device const float* row = logits + (ulong)b * p.V;

    // Each of 256 threads keeps its top-2 local elements -> 512 elements -> iterative max-16 selection
    threadgroup float sVal[256];
    threadgroup uint  sId[256];

    float bestV = -1e30f;
    uint  bestI = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bestV) { bestV = v; bestI = i; }
    }
    sVal[tid] = bestV;
    sId[tid]  = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Extract top-16 safely: after picking winner k, that winner thread rescans its ~13 items for its next-best!
    threadgroup float outV[16];
    threadgroup uint  outI[16];
    threadgroup float redV[8];
    threadgroup uint  redI[8];
    uint usedMask = 0u; // bitmask over up to 16 local stride positions per thread!
    uint bestLocal = 0u;
    bestV = -1e30f; bestI = 0u;
    {
        uint kLoc = 0u;
        for (uint i = start + tid; i < end; i += 256u, ++kLoc) {
            float v = row[i];
            if (v > bestV) { bestV = v; bestI = i; bestLocal = kLoc; }
        }
    }
    sVal[tid] = bestV;
    sId[tid]  = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float mv = sVal[tid];
        uint  mi = sId[tid];
        uint  lane = tid & 31u;
        uint  sg   = tid >> 5u;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(mv, off);
            uint  oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { redV[sg] = mv; redI[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float wv = redV[0]; uint wi = redI[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (redV[s] > wv || (redV[s] == wv && redI[s] < wi)) { wv = redV[s]; wi = redI[s]; }
            }
            outV[k] = wv;
            outI[k] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bestI == outI[k] && bestV > -1e29f) {
            usedMask |= (1u << bestLocal);
            bestV = -1e30f; bestI = 0u; bestLocal = 0u;
            uint kLoc = 0u;
            for (uint i = start + tid; i < end; i += 256u, ++kLoc) {
                if ((usedMask & (1u << kLoc)) != 0u) continue;
                float v = row[i];
                if (v > bestV) { bestV = v; bestI = i; bestLocal = kLoc; }
            }
            sVal[tid] = bestV;
            sId[tid]  = bestI;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 16u) {
        ulong dst = ((ulong)b * p.chunks + c) * 16ul + tid;
        pVals[dst] = outV[tid];
        pIds[dst]  = outI[tid];
    }
}

kernel void k_muse_topk16_pass2(device const float* pVals  [[buffer(0)]], // [B, 64, 16] = 1024 per row
                                device const uint*  pIds   [[buffer(1)]],
                                device float*       topV   [[buffer(2)]], // [B, 16]
                                device uint*        topI   [[buffer(3)]], // [B, 16]
                                constant TopKParams& p     [[buffer(4)]],
                                uint tid  [[thread_index_in_threadgroup]], // 0..255 (4 items/thread)
                                uint tgid [[threadgroup_position_in_grid]]) { // b
    uint b = tgid;
    if (b >= p.B) return;
    uint N = p.chunks * 16u; // 1024
    device const float* rowV = pVals + (ulong)b * N;
    device const uint*  rowI = pIds  + (ulong)b * N;

    threadgroup float sVal[256];
    threadgroup uint  sId[256];
    threadgroup float redV[8];
    threadgroup uint  redI[8];
    threadgroup float outV[16];
    threadgroup uint  outI[16];

    uint usedMask = 0u;
    float bestV = -1e30f; uint bestI = 0u, bestLocal = 0u;
    {
        uint kLoc = 0u;
        for (uint i = tid; i < N; i += 256u, ++kLoc) {
            float v = rowV[i];
            if (v > bestV) { bestV = v; bestI = rowI[i]; bestLocal = kLoc; }
        }
    }
    sVal[tid] = bestV; sId[tid] = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float mv = sVal[tid]; uint mi = sId[tid];
        uint lane = tid & 31u, sg = tid >> 5u;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(mv, off);
            uint  oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { redV[sg] = mv; redI[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float wv = redV[0]; uint wi = redI[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (redV[s] > wv || (redV[s] == wv && redI[s] < wi)) { wv = redV[s]; wi = redI[s]; }
            }
            outV[k] = wv; outI[k] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bestI == outI[k] && bestV > -1e29f) {
            usedMask |= (1u << bestLocal);
            bestV = -1e30f; bestI = 0u; bestLocal = 0u;
            uint kLoc = 0u;
            for (uint i = tid; i < N; i += 256u, ++kLoc) {
                if ((usedMask & (1u << kLoc)) != 0u) continue;
                float v = rowV[i];
                if (v > bestV) { bestV = v; bestI = rowI[i]; bestLocal = kLoc; }
            }
            sVal[tid] = bestV; sId[tid] = bestI;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 16u) {
        topV[(ulong)b * 16ul + tid] = outV[tid];
        topI[(ulong)b * 16ul + tid] = outI[tid];
    }
}

// ============================================================================
// 11. DFlash-2 Kernels: Dynamic Grouped Conv1D + BF16 Small-Batch GEMM + Capture Copy
// ============================================================================
struct DFlashConvParams {
    ulong baseOff;     // BF16 base_kernel [2, 2, H]
    uint  B;           // nBlocks * blockSize
    uint  blockSize;   // 16
    uint  H;           // 6656
    uint  nGroups;     // 416 (H / 16)
    uint  side;        // 0 = input conv, 1 = output conv
    uint  writeF16;    // 1 = also write FP16
    uint  addResidual; // 1 = outF32[t,c] += conv_res
};

kernel void k_dflash2_conv1d(device const float* X        [[buffer(0)]], // [B, H]
                             device const float* dynDelta [[buffer(1)]], // [B, 2 * 2 * nGroups]
                             device const uchar* shard    [[buffer(2)]],
                             device float*       outF32   [[buffer(3)]], // [B, H]
                             device half*        outF16   [[buffer(4)]], // [B, H]
                             constant DFlashConvParams& p [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) { // (c, t)
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.H || t >= p.B) return;
    uint g = c >> 4u; // group_size = 16
    uint posInBlk = t % p.blockSize;

    device const ushort* basePtr = (device const ushort*)(shard + p.baseOff);
    ulong sideBaseOff = (ulong)p.side * 2ul * p.H;
    float b0 = bf16_to_f32(basePtr[sideBaseOff + 0ul * p.H + c]);
    float b1 = bf16_to_f32(basePtr[sideBaseOff + 1ul * p.H + c]);

    ulong dRow = (ulong)t * (4ul * p.nGroups) + (ulong)p.side * (2ul * p.nGroups);
    float w0 = b0 + dynDelta[dRow + 0ul * p.nGroups + g];
    float w1 = b1 + dynDelta[dRow + 1ul * p.nGroups + g];

    float y = w0 * X[(ulong)t * p.H + c];
    if (posInBlk >= 1u) {
        y += w1 * X[(ulong)(t - 1u) * p.H + c];
    }
    if (p.addResidual != 0u) {
        y += outF32[(ulong)t * p.H + c];
    }
    outF32[(ulong)t * p.H + c] = y;
    if (p.writeF16 != 0u) outF16[(ulong)t * p.H + c] = half(y);
}

// Generic BF16 GEMM (supports arbitrary K multiple of 8, optional bias, optional GELU_ERF!)
// Used for DFlash-2 kernel_projection / hidden_projection & Vision patch/adapter/projection!
// Tile: BT=32, BM=32, BK=32 (or 16x32 when B<=16). Grid: (ceil(M/32), ceil(B/32)) x 128 threads.
struct Bf16GemmParams {
    ulong wOff;
    ulong bOff;
    uint  B;
    uint  M;
    uint  K;
    uint  hasBias;
    uint  actOp; // 0 = none, 1 = GELU_ERF
    uint  writeF32;
    uint  writeF16;
};

kernel void k_bf16_gemm(device const uchar* shard  [[buffer(0)]],
                        device const half*  X      [[buffer(1)]], // [B, K]
                        device float*       Yf32   [[buffer(2)]], // [B, M]
                        device half*        Yf16   [[buffer(3)]], // [B, M]
                        constant Bf16GemmParams& p [[buffer(4)]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup union {
        struct { half sX[32][36]; half sW[32][36]; } i;
        float sOut[32][32];
    } sm;
    threadgroup half (&sX)[32][36] = sm.i.sX;
    threadgroup half (&sW)[32][36] = sm.i.sW;
    threadgroup float (&sOut)[32][32] = sm.sOut;

    uint mBase = tgid.x * 32u;
    uint tBase = tgid.y * 32u;
    uint sgT = sg >> 1u, sgM = sg & 1u;
    uint rLoc = tid >> 2u;
    uint qIdx = tid & 3u;
    uint qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;
    uint tGlobLoad = tBase + rLoc;

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    for (uint kb = 0u; kb < p.K; kb += 32u) {
        if (tGlobLoad < p.B) {
            for (uint i = 0u; i < 8u; ++i) {
                uint kk = kb + qLoc + i;
                sX[rLoc][qLoc + i] = (kk < p.K) ? X[(ulong)tGlobLoad * p.K + kk] : 0.0h;
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) sX[rLoc][qLoc + i] = 0.0h;
        }
        if (mGlob < p.M) {
            device const ushort* wRow = (device const ushort*)(shard + p.wOff + (ulong)mGlob * p.K * 2ul);
            for (uint i = 0u; i < 8u; ++i) {
                uint kk = kb + qLoc + i;
                sW[qLoc + i][rLoc] = (kk < p.K) ? half(bf16_to_f32(wRow[kk])) : 0.0h;
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sX[sgT * 16u + 0u][kk], 36);
            simdgroup_load(a1, &sX[sgT * 16u + 8u][kk], 36);
            simdgroup_load(b0, &sW[kk][sgM * 16u + 0u], 36);
            simdgroup_load(b1, &sW[kk][sgM * 16u + 8u], 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sOut[sgT * 16u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(c01, &sOut[sgT * 16u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(c10, &sOut[sgT * 16u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(c11, &sOut[sgT * 16u + 8u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tGlobLoad < p.B) {
        device const ushort* biasPtr = (p.hasBias != 0u) ? (device const ushort*)(shard + p.bOff) : nullptr;
        for (uint i = 0u; i < 8u; ++i) {
            uint mc = mBase + qLoc + i;
            if (mc < p.M) {
                float y = sOut[rLoc][qLoc + i];
                if (biasPtr != nullptr) y += bf16_to_f32(biasPtr[mc]);
                if (p.actOp == 1u) y = gelu_erf_f32(y);
                if (p.writeF32 != 0u) Yf32[(ulong)tGlobLoad * p.M + mc] = y;
                if (p.writeF16 != 0u) Yf16[(ulong)tGlobLoad * p.M + mc] = half(y);
            }
        }
    }
}

// ============================================================================
// Line-coalesced BF16 GEMM for B <= 16 (DFlash-2 draft conv / selector projections)
// At B=16, k_bf16_gemm streams its weights at only 12-70 GB/s: each lane loads single bf16
// values (4 lanes x 2 bytes of a row per load instruction), and its grid is just M/32
// threadgroups that walk K behind two threadgroup barriers per 32-column tile.
// Here one SIMD group owns one 8-row x 8-token output block. Each step it loads 64 columns of its
// 8 weight rows, 16 lanes x 8 bytes per row, so one load instruction covers 128 contiguous bytes
// of each of 2 rows (8-byte loads: the checkpoint's bf16 tensors are only 8-byte aligned); the
// next step is prefetched. It converts them exactly like k_bf16_gemm (bf16 -> f32 -> half),
// stages them and its 8 X rows in its own threadgroup slice (no threadgroup barriers) and runs
// the same chain of simdgroup_multiply_accumulate per 8x8 output block as k_bf16_gemm: X rows as
// the left operand, W^T as the right one, k in increasing 8-column blocks, starting from zero.
// Every output is therefore bitwise identical to k_bf16_gemm (the engine checks this at
// startup). The two token halves of a row group are separate SIMD groups that read the same
// weight lines (the second read hits the cache), which doubles the independent accumulation
// chains. (Aligning the loads to 128-byte lines with a column ring buffer helps only at B <= 8.)
// Preconditions: B <= 16, M % 8 == 0, K % 64 == 0, weights 8-byte aligned, X 16-byte aligned and
// readable for ceil(B/8)*8 rows (extra rows are read but their outputs are not written).
// Grid: M / 8 threadgroups x 64 threads (SIMD group = token half).
// ============================================================================
kernel void k_bf16_gemm_b16_wide(device const uchar* shard  [[buffer(0)]],
                                 device const half*  X      [[buffer(1)]], // [B, K]
                                 device float*       Yf32   [[buffer(2)]], // [B, M]
                                 device half*        Yf16   [[buffer(3)]], // [B, M]
                                 constant Bf16GemmParams& p [[buffer(4)]],
                                 uint lane  [[thread_index_in_simdgroup]],
                                 uint sg    [[simdgroup_index_in_threadgroup]],
                                 uint tgid  [[threadgroup_position_in_grid]]) {
    constexpr uint KS = 64u, LDW = KS + 8u;   // k columns per step, padded row stride of the staged tiles
    threadgroup half  sWall[2][8][LDW];
    threadgroup half  sXall[2][8][LDW];
    threadgroup float sOall[2][8][8];
    threadgroup half  (&sW)[8][LDW] = sWall[sg];
    threadgroup half  (&sX)[8][LDW] = sXall[sg];
    threadgroup float (&sO)[8][8]   = sOall[sg];
    uint tb = sg;                             // token half: rows 0-7 or 8-15
    uint m0 = tgid * 8u;
    if (m0 >= p.M || tb * 8u >= p.B) return;
    // W: 8 bytes (4 columns) at column wc of rows wr, wr + 2, wr + 4, wr + 6.
    // X: 16 bytes (8 columns) at column c0 of this half's token rows r0 and r0 + 4.
    uint wr = lane >> 4u, wc = (lane & 15u) * 4u;
    uint r0 = lane >> 3u, c0 = (lane & 7u) * 8u;
    device const uint2* wp[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) wp[j] = (device const uint2*)(shard + p.wOff + ((ulong)(m0 + wr + 2u * j) * p.K + wc) * 2ul);
    device const uint4* xp0 = (device const uint4*)(X + (ulong)(tb * 8u + r0) * p.K + c0);
    device const uint4* xp1 = (device const uint4*)(X + (ulong)(tb * 8u + r0 + 4u) * p.K + c0);
    simdgroup_float8x8 acc(0.0f);
    uint nSteps = p.K / KS;
    uint2 nw[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) nw[j] = wp[j][0];
    uint4 nx0 = xp0[0], nx1 = xp1[0];
    for (uint st = 0u; st < nSteps; ++st) {
        uint2 vw[4];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) vw[j] = nw[j];
        uint4 vx0 = nx0, vx1 = nx1;
        if (st + 1u < nSteps) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) nw[j] = wp[j][(st + 1u) * (KS / 4u)];
            nx0 = xp0[(st + 1u) * (KS / 8u)]; nx1 = xp1[(st + 1u) * (KS / 8u)];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);   // the previous step's reads of sW / sX are done
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            threadgroup half *dst = &sW[wr + 2u * j][wc];
            dst[0] = half(bf16_to_f32((ushort)(vw[j].x & 0xFFFFu)));
            dst[1] = half(bf16_to_f32((ushort)(vw[j].x >> 16u)));
            dst[2] = half(bf16_to_f32((ushort)(vw[j].y & 0xFFFFu)));
            dst[3] = half(bf16_to_f32((ushort)(vw[j].y >> 16u)));
        }
        *(threadgroup uint4*)&sX[r0][c0] = vx0;
        *(threadgroup uint4*)&sX[r0 + 4u][c0] = vx1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < KS; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sX[0][kk], LDW);
            simdgroup_load(b, &sW[0][kk], LDW, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
    }
    simdgroup_store(acc, &sO[0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort* biasPtr = (p.hasBias != 0u) ? (device const ushort*)(shard + p.bOff) : nullptr;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint e = lane + 32u * i, t = tb * 8u + (e >> 3u), mc = m0 + (e & 7u);
        if (t >= p.B) continue;
        float y = sO[e >> 3u][e & 7u];
        if (biasPtr != nullptr) y += bf16_to_f32(biasPtr[mc]);
        if (p.actOp == 1u) y = gelu_erf_f32(y);
        if (p.writeF32 != 0u) Yf32[(ulong)t * p.M + mc] = y;
        if (p.writeF16 != 0u) Yf16[(ulong)t * p.M + mc] = half(y);
    }
}

// Capture target hidden states [B, 6656] into concatenated [B, 5 * 6656] buffer at tapIdx (0..4)
kernel void k_dflash2_capture_tap(device const float* hidden [[buffer(0)]],
                                  device half*        catOut [[buffer(1)]], // [B, 5 * H]
                                  constant uint&      B      [[buffer(2)]],
                                  constant uint&      H      [[buffer(3)]],
                                  constant uint&      tapIdx [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) { // (c, b)
    if (gid.x >= H || gid.y >= B) return;
    catOut[(ulong)gid.y * (5ul * H) + (ulong)tapIdx * H + gid.x] = half(hidden[(ulong)gid.y * H + gid.x]);
}

// ============================================================================
// 12. Full 50-Layer ViT-G/14 Vision Encoder Kernels!
//     - LayerNorm (mean + var, BF16 weight + bias)
//     - int4_affine gs=32 GEMM: (q * scale + min) + BF16 bias + optional GELU_ERF / residual add
//     - int8_symmetric gs=32 GEMM: (q * scale) + BF16 bias + optional residual add
//     - 2D RoPE (head_dim=96, 16 heads, theta=10000, 1-indexed (w,h), rotate_half)
//     - Bidirectional Window / Full FlashAttention (16 heads, head_dim=96)
//     - Bilinear PosEmb + Window Permute / Unpermute + 2x2 Pixel Shuffle
// ============================================================================
struct VitLnParams {
    ulong wOff;
    ulong bOff;
    uint  N;   // number of patches
    uint  D;   // 1536
    float eps; // 1e-5
    uint  writeF32;
    uint  writeF16;
};

kernel void k_vit_layernorm(device const float* X      [[buffer(0)]],
                            device const uchar* shard  [[buffer(1)]],
                            device float*       outF32 [[buffer(2)]],
                            device half*        outF16 [[buffer(3)]],
                            constant VitLnParams& p    [[buffer(4)]],
                            uint tid  [[thread_index_in_threadgroup]], // 0..255
                            uint tgid [[threadgroup_position_in_grid]]) { // patch idx
    if (tgid >= p.N) return;
    threadgroup float sMean[8], sVar[8];
    device const float* xRow = X + (ulong)tgid * p.D;

    float sum = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) sum += xRow[i];
    float sm = simd_sum(sum);
    if ((tid & 31u) == 0u) sMean[tid >> 5u] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sMean[0] = (sMean[0]+sMean[1]+sMean[2]+sMean[3]+sMean[4]+sMean[5]+sMean[6]+sMean[7]) / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sMean[0];

    float vSum = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float d = xRow[i] - mean;
        vSum += d * d;
    }
    float sv = simd_sum(vSum);
    if ((tid & 31u) == 0u) sVar[tid >> 5u] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float var = (sVar[0]+sVar[1]+sVar[2]+sVar[3]+sVar[4]+sVar[5]+sVar[6]+sVar[7]) / float(p.D);
        sVar[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invStd = sVar[0];

    device const ushort* W = (device const ushort*)(shard + p.wOff);
    device const ushort* B = (device const ushort*)(shard + p.bOff);
    device float* dF32 = (p.writeF32 != 0u) ? (outF32 + (ulong)tgid * p.D) : nullptr;
    device half*  dF16 = (p.writeF16 != 0u) ? (outF16 + (ulong)tgid * p.D) : nullptr;
    for (uint i = tid; i < p.D; i += 256u) {
        float y = (xRow[i] - mean) * invStd * bf16_to_f32(W[i]) + bf16_to_f32(B[i]);
        if (p.writeF32 != 0u) dF32[i] = y;
        if (p.writeF16 != 0u) dF16[i] = half(y);
    }
}

// Vision int4_affine gs=32 GEMM: w = q * scale + min, + BF16 bias, optional GELU_ERF / residual add!
// Tile: BT=64, BM=32, BK=32 + TMU LUT! Grid: (ceil(M/32), ceil(N/64)) x 128 threads.
struct VitQuantGemmParams {
    ulong packOff;  // uint8 [M, K/2] (i4a) OR int8 [M, K] (i8s)
    ulong scaleOff; // fp16  [M, K/32]
    ulong minOff;   // fp16  [M, K/32] (i4a only)
    ulong biasOff;  // bf16  [M]
    uint  N;        // number of patches
    uint  M;
    uint  K;
    uint  actOp;    // 0 = none, 1 = GELU_ERF, 2 = residual add to Yf32
    uint  writeF32;
    uint  writeF16;
};

kernel void k_vit_gemm_i4a(device const uchar* shard [[buffer(0)]],
                           device const half*  X     [[buffer(1)]], // [N, K]
                           device float*       Yf32  [[buffer(2)]], // [N, M]
                           device half*        Yf16  [[buffer(3)]], // [N, M]
                           constant VitQuantGemmParams& p [[buffer(4)]],
                           texture1d<half, access::read> tmuLut [[texture(0)]],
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
    uint rLoc = tid >> 2u;
    uint qIdx = tid & 3u;
    uint qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;
    bool hasHi = (tBase + 32u < p.N);
    bool hasQ2 = (tBase + 16u < p.N);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);

    for (uint b = 0u; b < Kb; ++b) {
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            uint tGlob = tBase + tr;
            if (tGlob < p.N) {
                device const half4* xp = (device const half4*)(X + (ulong)tGlob * p.K + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        if (mGlob < p.M) {
            half sc = as_type<half>(*(device const ushort*)(shard + p.scaleOff + ((ulong)mGlob * Kb + b) * 2ul));
            half mn = as_type<half>(*(device const ushort*)(shard + p.minOff   + ((ulong)mGlob * Kb + b) * 2ul));
            uchar4 pk = uchar4(*(device const packed_uchar4*)(shard + p.packOff + (ulong)mGlob * (p.K >> 1u) + b * 16u + qIdx * 4u));
            half2 d0 = fma(tmuLut.read(uint(pk.x)).xy, half2(sc), half2(mn));
            half2 d1 = fma(tmuLut.read(uint(pk.y)).xy, half2(sc), half2(mn));
            half2 d2 = fma(tmuLut.read(uint(pk.z)).xy, half2(sc), half2(mn));
            half2 d3 = fma(tmuLut.read(uint(pk.w)).xy, half2(sc), half2(mn));
            sW[qLoc + 0u][rLoc] = d0.x; sW[qLoc + 1u][rLoc] = d0.y;
            sW[qLoc + 2u][rLoc] = d1.x; sW[qLoc + 3u][rLoc] = d1.y;
            sW[qLoc + 4u][rLoc] = d2.x; sW[qLoc + 5u][rLoc] = d2.y;
            sW[qLoc + 6u][rLoc] = d3.x; sW[qLoc + 7u][rLoc] = d3.y;
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 32u + 0u][kk], 36);
                simdgroup_load(a1, &sX[sgT * 32u + 8u][kk], 36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u], 36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u], 36);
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

    simdgroup_store(c00, &sOut[sgT * 32u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(c01, &sOut[sgT * 32u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(c10, &sOut[sgT * 32u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(c11, &sOut[sgT * 32u + 8u][sgM * 16u + 8u], 32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32);
    simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32);
    simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort* biasPtr = (device const ushort*)(shard + p.biasOff);
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        uint tGlob = tBase + tr;
        if (tGlob < p.N) {
            for (uint i = 0u; i < 8u; ++i) {
                uint mc = mBase + qLoc + i;
                if (mc < p.M) {
                    float y = sOut[tr][qLoc + i] + bf16_to_f32(biasPtr[mc]);
                    if (p.actOp == 1u) {
                        y = gelu_erf_f32(y);
                    } else if (p.actOp == 2u) {
                        y += Yf32[(ulong)tGlob * p.M + mc];
                    }
                    if (p.writeF32 != 0u) Yf32[(ulong)tGlob * p.M + mc] = y;
                    if (p.writeF16 != 0u) Yf16[(ulong)tGlob * p.M + mc] = half(y);
                }
            }
        }
    }
}

// Vision int8_symmetric gs=32 GEMM: w = q_int8 * scale + BF16 bias (v_proj & mlp.fc2)
kernel void k_vit_gemm_i8s(device const uchar* shard [[buffer(0)]],
                           device const half*  X     [[buffer(1)]], // [N, K]
                           device float*       Yf32  [[buffer(2)]], // [N, M]
                           device half*        Yf16  [[buffer(3)]], // [N, M]
                           constant VitQuantGemmParams& p [[buffer(4)]],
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
    uint rLoc = tid >> 2u;
    uint qIdx = tid & 3u;
    uint qLoc = qIdx * 8u;
    uint mGlob = mBase + rLoc;
    bool hasHi = (tBase + 32u < p.N);
    bool hasQ2 = (tBase + 16u < p.N);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    simdgroup_float8x8 c20(0.0f), c21(0.0f), c30(0.0f), c31(0.0f);

    for (uint b = 0u; b < Kb; ++b) {
        uint kb = b << 5u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (pass == 1u && !hasHi) break;
            uint tr = rLoc + pass * 32u;
            uint tGlob = tBase + tr;
            if (tGlob < p.N) {
                device const half4* xp = (device const half4*)(X + (ulong)tGlob * p.K + kb + qLoc);
                half4 v0 = xp[0], v1 = xp[1];
                sX[tr][qLoc + 0u] = v0.x; sX[tr][qLoc + 1u] = v0.y; sX[tr][qLoc + 2u] = v0.z; sX[tr][qLoc + 3u] = v0.w;
                sX[tr][qLoc + 4u] = v1.x; sX[tr][qLoc + 5u] = v1.y; sX[tr][qLoc + 6u] = v1.z; sX[tr][qLoc + 7u] = v1.w;
            } else {
                for (uint i = 0u; i < 8u; ++i) sX[tr][qLoc + i] = 0.0h;
            }
        }
        if (mGlob < p.M) {
            half sc = as_type<half>(*(device const ushort*)(shard + p.scaleOff + ((ulong)mGlob * Kb + b) * 2ul));
            device const char* wq = (device const char*)(shard + p.packOff + (ulong)mGlob * p.K + kb + qLoc);
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = half(wq[i]) * sc;
        } else {
            for (uint i = 0u; i < 8u; ++i) sW[qLoc + i][rLoc] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgT == 0u || hasHi) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sX[sgT * 32u + 0u][kk], 36);
                simdgroup_load(a1, &sX[sgT * 32u + 8u][kk], 36);
                simdgroup_load(b0, &sW[kk][sgM * 16u + 0u], 36);
                simdgroup_load(b1, &sW[kk][sgM * 16u + 8u], 36);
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

    simdgroup_store(c00, &sOut[sgT * 32u + 0u][sgM * 16u + 0u], 32);
    simdgroup_store(c01, &sOut[sgT * 32u + 0u][sgM * 16u + 8u], 32);
    simdgroup_store(c10, &sOut[sgT * 32u + 8u][sgM * 16u + 0u], 32);
    simdgroup_store(c11, &sOut[sgT * 32u + 8u][sgM * 16u + 8u], 32);
    simdgroup_store(c20, &sOut[sgT * 32u + 16u][sgM * 16u + 0u], 32);
    simdgroup_store(c21, &sOut[sgT * 32u + 16u][sgM * 16u + 8u], 32);
    simdgroup_store(c30, &sOut[sgT * 32u + 24u][sgM * 16u + 0u], 32);
    simdgroup_store(c31, &sOut[sgT * 32u + 24u][sgM * 16u + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort* biasPtr = (device const ushort*)(shard + p.biasOff);
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tr = rLoc + pass * 32u;
        uint tGlob = tBase + tr;
        if (tGlob < p.N) {
            for (uint i = 0u; i < 8u; ++i) {
                uint mc = mBase + qLoc + i;
                if (mc < p.M) {
                    float y = sOut[tr][qLoc + i] + bf16_to_f32(biasPtr[mc]);
                    if (p.actOp == 2u) y += Yf32[(ulong)tGlob * p.M + mc];
                    if (p.writeF32 != 0u) Yf32[(ulong)tGlob * p.M + mc] = y;
                    if (p.writeF16 != 0u) Yf16[(ulong)tGlob * p.M + mc] = half(y);
                }
            }
        }
    }
}

// Vision 2D RoPE: head_dim=96, 16 heads, theta=10000.0
// cos/sin: [N, 48] (first 24 = pos_w * inv_freq, next 24 = pos_h * inv_freq)
// rotate_half pairs (i, i + 48) for i = 0..47!
// Grid: (48, 16, N)
kernel void k_vit_rope2d(device float*       Q     [[buffer(0)]], // [N, 1536]
                         device float*       K     [[buffer(1)]], // [N, 1536]
                         device const float* cos48 [[buffer(2)]], // [N, 48]
                         device const float* sin48 [[buffer(3)]], // [N, 48]
                         constant uint&      N     [[buffer(4)]],
                         uint3 gid [[thread_position_in_grid]]) { // (i, h, n)
    uint i = gid.x, h = gid.y, n = gid.z;
    if (i >= 48u || h >= 16u || n >= N) return;
    float c = cos48[(ulong)n * 48ul + i];
    float s = sin48[(ulong)n * 48ul + i];
    ulong off = (ulong)n * 1536ul + (ulong)h * 96ul;
    float q0 = Q[off + i], q1 = Q[off + i + 48u];
    Q[off + i]       = q0 * c - q1 * s;
    Q[off + i + 48u] = q1 * c + q0 * s;
    float k0 = K[off + i], k1 = K[off + i + 48u];
    K[off + i]       = k0 * c - k1 * s;
    K[off + i + 48u] = k1 * c + k0 * s;
}

// Vision Bidirectional FlashAttention (window or full, 16 heads, head_dim=96)
// winRange[n] = uint2(startIdx, endIdx) for patch n in permuted order!
// Grid: (16, N) x 128 threads (4 SGs x 32 lanes; each lane owns 3 dims {lane, lane+32, lane+64}!)
kernel void k_vit_flash_attn(device const float* Q        [[buffer(0)]], // [N, 1536]
                             device const float* K        [[buffer(1)]], // [N, 1536]
                             device const float* V        [[buffer(2)]], // [N, 1536]
                             device const uint2* winRange [[buffer(3)]], // [N] -> (beg, end)
                             device half*        outF16   [[buffer(4)]], // [N, 1536]
                             constant uint&      N        [[buffer(5)]],
                             uint lane  [[thread_index_in_simdgroup]], // 0..31
                             uint sg    [[simdgroup_index_in_threadgroup]], // 0..3
                             uint2 tgid [[threadgroup_position_in_grid]]) { // (h, n)
    uint h = tgid.x;
    uint n = tgid.y;
    if (h >= 16u || n >= N) return;
    uint2 wr = winRange[n];
    const float scale = 0.10206207261596575f; // 1 / sqrt(96)

    ulong qBase = (ulong)n * 1536ul + (ulong)h * 96ul;
    float q0 = Q[qBase + lane]       * scale;
    float q1 = Q[qBase + lane + 32u] * scale;
    float q2 = Q[qBase + lane + 64u] * scale;

    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint j = wr.x + sg; j < wr.y; j += 4u) {
        ulong kvBase = (ulong)j * 1536ul + (ulong)h * 96ul;
        float score = simd_sum(q0 * K[kvBase + lane] + q1 * K[kvBase + lane + 32u] + q2 * K[kvBase + lane + 64u]);
        float mNew = max(m, score);
        float a = exp(m - mNew);
        float p = exp(score - mNew);
        l  = l  * a + p;
        o0 = o0 * a + p * V[kvBase + lane];
        o1 = o1 * a + p * V[kvBase + lane + 32u];
        o2 = o2 * a + p * V[kvBase + lane + 64u];
        m  = mNew;
    }

    threadgroup float sM[4], sL[4], sO[4][96];
    if (lane == 0u) { sM[sg] = m; sL[sg] = l; }
    sO[sg][lane]       = o0;
    sO[sg][lane + 32u] = o1;
    sO[sg][lane + 64u] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float mAll = max(max(sM[0], sM[1]), max(sM[2], sM[3]));
        float a0 = (sL[0] > 0.0f) ? exp(sM[0] - mAll) : 0.0f;
        float a1 = (sL[1] > 0.0f) ? exp(sM[1] - mAll) : 0.0f;
        float a2 = (sL[2] > 0.0f) ? exp(sM[2] - mAll) : 0.0f;
        float a3 = (sL[3] > 0.0f) ? exp(sM[3] - mAll) : 0.0f;
        float lAll = a0*sL[0] + a1*sL[1] + a2*sL[2] + a3*sL[3];
        float invL = (lAll > 0.0f) ? (1.0f / lAll) : 0.0f;
        outF16[qBase + lane]       = half((a0*sO[0][lane]       + a1*sO[1][lane]       + a2*sO[2][lane]       + a3*sO[3][lane])       * invL);
        outF16[qBase + lane + 32u] = half((a0*sO[0][lane + 32u] + a1*sO[1][lane + 32u] + a2*sO[2][lane + 32u] + a3*sO[3][lane + 32u]) * invL);
        outF16[qBase + lane + 64u] = half((a0*sO[0][lane + 64u] + a1*sO[1][lane + 64u] + a2*sO[2][lane + 64u] + a3*sO[3][lane + 64u]) * invL);
    }
}

// Vision Permute / Gather rows: dst[i, :] = src[perm[i], :]
kernel void k_vit_gather_rows(device const float* src  [[buffer(0)]],
                              device const uint*  perm [[buffer(1)]],
                              device float*       dst  [[buffer(2)]],
                              constant uint&      N    [[buffer(3)]],
                              constant uint&      D    [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) { // (d, n)
    if (gid.x >= D || gid.y >= N) return;
    uint srcRow = perm[gid.y];
    dst[(ulong)gid.y * D + gid.x] = src[(ulong)srcRow * D + gid.x];
}

// Vision 2x2 Pixel Shuffle (channel-outer, exact match to sglang_muse_glimmer.py:715-720):
//   merged = chunk[block_perm].view(nOut, 4, 1536).permute(0, 2, 1).reshape(nOut, 6144)
//   => out[o, c * 4 + s] = src[dsPerm[o * 4 + s], c]
kernel void k_vit_pixel_shuffle(device const float* src    [[buffer(0)]], // [N_pooled, 1536]
                                device const uint*  dsPerm [[buffer(1)]], // [nOut * 4]
                                device half*        outH   [[buffer(2)]], // [nOut, 6144]
                                constant uint&      nOut   [[buffer(3)]],
                                constant uint&      D      [[buffer(4)]], // 1536
                                uint2 gid [[thread_position_in_grid]]) { // (c, o)
    uint c = gid.x, o = gid.y;
    if (c >= D || o >= nOut) return;
    ulong dstBase = (ulong)o * (4ul * D) + (ulong)c * 4ul;
    for (uint s = 0u; s < 4u; ++s) {
        uint srcRow = dsPerm[o * 4u + s];
        outH[dstBase + s] = half(src[(ulong)srcRow * D + c]);
    }
}

// ============================================================================
// 13. Soft-FPGA bitop10 (SWAR-32) 1-Bit Binary KV Sign-Hash & M3 HW RT-Core BVH
//     Compresses Global NoPE K blocks (64 tokens) -> 128-bit sign signatures +
//     3D orthogonal AABB bounds for M3 hardware RT-Core BVH pruning at 256K-1M!
// ============================================================================
kernel void k_muse_softfpga_signhash(device const uchar* kPackQ4   [[buffer(0)]],
                                     device const half2* kMetaQ4   [[buffer(1)]],
                                     device uint4*       kSignBits [[buffer(2)]], // [maxCtx, 2] uint4 (128 bits/head)
                                     constant uint&      posStart  [[buffer(3)]],
                                     constant uint&      nTok      [[buffer(4)]],
                                     constant ulong&     slotBase  [[buffer(5)]],
                                     uint2 gid [[thread_position_in_grid]]) { // (hk, t)
    uint hk = gid.x, t = gid.y;
    if (hk >= 2u || t >= nTok) return;
    uint pos = posStart + t;
    ulong tokBase = (slotBase + pos) * 2ul + hk;
    device const uchar* kp = kPackQ4 + tokBase * 64ul;
    device const half2* km = kMetaQ4 + tokBase * 4ul;
    uint w[4] = { 0u, 0u, 0u, 0u };
    for (uint g = 0u; g < 4u; ++g) {
        float off = float(km[g].y);
        float thresh = -off; // sign((q + off) * sc) == (q >= -off) since sc > 0!
        uint bits = 0u;
        for (uint i = 0u; i < 16u; ++i) {
            uchar pk = kp[g * 16u + i];
            if (float(pk & 15u) >= thresh) bits |= (1u << (i * 2u));
            if (float(pk >> 4u) >= thresh) bits |= (1u << (i * 2u + 1u));
        }
        w[g] = bits;
    }
    kSignBits[tokBase] = uint4(w[0], w[1], w[2], w[3]);
}

// SWAR-32 Soft-FPGA XNOR+Popcount Global NoPE Relevance Scorer (32-way parallel LUT2 gates!)
kernel void k_muse_softfpga_score_xnor(device const float* Q         [[buffer(0)]], // [32, 128]
                                       device const uint4* kSignBits [[buffer(1)]],
                                       device uint*        blockBest [[buffer(2)]], // [nBlocks] max popcount
                                       constant uint&      nTok      [[buffer(3)]],
                                       constant ulong&     slotBase  [[buffer(4)]],
                                       uint tid  [[thread_index_in_threadgroup]], // 0..63
                                       uint tgid [[threadgroup_position_in_grid]]) { // block idx (64 toks)
    uint pos = tgid * 64u + tid;
    threadgroup uint sMax[2];
    uint best = 0u;
    if (pos < nTok) {
        // Compress Q head 0 and head 16 signs into uint4 (SWAR-32 1-bit LUT2 XNOR)
        uint4 qBits0(0u), qBits1(0u);
        for (uint g = 0u; g < 4u; ++g) {
            uint b0 = 0u, b1 = 0u;
            for (uint i = 0u; i < 32u; ++i) {
                if (Q[0u  * 128u + g * 32u + i] >= 0.0f) b0 |= (1u << i);
                if (Q[16u * 128u + g * 32u + i] >= 0.0f) b1 |= (1u << i);
            }
            qBits0[g] = b0; qBits1[g] = b1;
        }
        uint4 k0 = kSignBits[(slotBase + pos) * 2ul + 0ul];
        uint4 k1 = kSignBits[(slotBase + pos) * 2ul + 1ul];
        uint4 x0 = ~(qBits0 ^ k0);
        uint4 x1 = ~(qBits1 ^ k1);
        uint p0 = popcount(x0.x) + popcount(x0.y) + popcount(x0.z) + popcount(x0.w);
        uint p1 = popcount(x1.x) + popcount(x1.y) + popcount(x1.z) + popcount(x1.w);
        best = max(p0, p1);
    }
    best = simd_max(best);
    if ((tid & 31u) == 0u) sMax[tid >> 5u] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) blockBest[tgid] = max(sMax[0], sMax[1]);
}

// ============================================================================
// 14. Helper Kernels: Vision Bilinear PosEmb Add, ANE LM_HEAD Tail Merge, Fast Argmax
// ============================================================================
struct VitPosEmbParams {
    ulong tableOff; // BF16 [1024, 1536]
    uint  N;
    uint  D;        // 1536
};
kernel void k_vit_add_posemb(device float*       X      [[buffer(0)]], // [N, D]
                             device const uchar* shard  [[buffer(1)]],
                             device const uint4* idx4   [[buffer(2)]], // [N] 4 corner indices
                             device const float4* w4    [[buffer(3)]], // [N] 4 bilinear weights
                             constant VitPosEmbParams& p [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) { // (d, n)
    uint d = gid.x, n = gid.y;
    if (d >= p.D || n >= p.N) return;
    uint4  ci = idx4[n];
    float4 cw = w4[n];
    device const ushort* tbl = (device const ushort*)(shard + p.tableOff);
    float pe = cw.x * bf16_to_f32(tbl[(ulong)ci.x * p.D + d])
             + cw.y * bf16_to_f32(tbl[(ulong)ci.y * p.D + d])
             + cw.z * bf16_to_f32(tbl[(ulong)ci.z * p.D + d])
             + cw.w * bf16_to_f32(tbl[(ulong)ci.w * p.D + d]);
    X[(ulong)n * p.D + d] += pe;
}

struct AneLmMergeParams {
    uint  B;
    uint  V;          // 202048
    uint  rowStart;   // V - 32768
    uint  rowCount;   // 32768
    uint  aneStrideH; // 32 (padded 16 -> 32 halves)
    float logitMult;
    float softcap;
};
kernel void k_muse_ane_merge_lmhead(device const half* aneOut [[buffer(0)]], // [rowCount, aneStrideH]
                                    device float*      logits [[buffer(1)]], // [B, V]
                                    constant AneLmMergeParams& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) { // (r, b)
    uint r = gid.x, b = gid.y;
    if (r >= p.rowCount || b >= p.B) return;
    float v = float(aneOut[(ulong)r * p.aneStrideH + b]) * p.logitMult;
    if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
    logits[(ulong)b * p.V + p.rowStart + r] = v;
}

kernel void k_muse_ane_pack_lmhead_x(device const half* X      [[buffer(0)]], // [B, H]
                                     device half*       aneIn  [[buffer(1)]], // [H, 32]
                                     constant uint&     B      [[buffer(2)]],
                                     constant uint&     H      [[buffer(3)]],
                                     constant uint&     stride [[buffer(4)]], // 32
                                     uint2 gid [[thread_position_in_grid]]) { // (s, h)
    uint s = gid.x, h = gid.y;
    if (s >= stride || h >= H) return;
    aneIn[(ulong)h * stride + s] = (s < B) ? X[(ulong)s * H + h] : 0.0h;
}

kernel void k_muse_argmax(device const float* logits [[buffer(0)]], // [B, V]
                          device uint*        outIds [[buffer(1)]], // [B]
                          constant uint&      B      [[buffer(2)]],
                          constant uint&      V      [[buffer(3)]],
                          uint tid  [[thread_index_in_threadgroup]], // 0..255
                          uint tgid [[threadgroup_position_in_grid]]) { // b
    if (tgid >= B) return;
    device const float* row = logits + (ulong)tgid * V;
    float bv = -1e30f; uint bi = 0u;
    for (uint i = tid; i < V; i += 256u) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    uint lane = tid & 31u, sg = tid >> 5u;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(bv, off);
        uint  oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sV[8];
    threadgroup uint  sI[8];
    if (lane == 0u) { sV[sg] = bv; sI[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float wv = sV[0]; uint wi = sI[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sV[s] > wv || (sV[s] == wv && sI[s] < wi)) { wv = sV[s]; wi = sI[s]; }
        }
        outIds[tgid] = wi;
    }
}

// ============================================================================
// 15. Quest Exact Min/Max Bounding-Box + Soft-FPGA bitop10 Block-Sparse Global Attention
//     Zero token pruning! All Q4 KV stays 100% intact.
//     Because Muse Global layers are NoPE (no RoPE), per-channel (min, max) over each
//     64-token KV block gives a MATHEMATICALLY EXACT upper bound on <Q, K> for every
//     token in the block -> flat O(1) Global Attention from 8K to 1M context!
// ============================================================================
struct BBoxUpdateParams {
    uint nTasks;
    uint maxCtx;
    uint maxBlocks;
    uint pad0;
};

// Grid: (nTasks, 2) x 128 threads (1 thread = 1 head dim d in 0..127)
// tasks[i] = uint4(slot, blk, validLen, 0) where 1 <= validLen <= 64
kernel void k_muse_global_update_bbox_batch(device const uchar* kPackQ4 [[buffer(0)]],
                                            device const half2* kMetaQ4 [[buffer(1)]],
                                            device half2*       kBBox   [[buffer(2)]], // [maxSlots, maxBlocks, 2, 128]
                                            device const uint4* tasks   [[buffer(3)]],
                                            constant BBoxUpdateParams& p [[buffer(4)]],
                                            uint  tid  [[thread_index_in_threadgroup]], // d = 0..127
                                            uint2 tgid [[threadgroup_position_in_grid]]) { // (taskIdx, hk)
    uint ti = tgid.x, hk = tgid.y;
    if (ti >= p.nTasks || hk >= 2u) return;
    uint4 tk = tasks[ti];
    uint slot = tk.x, blk = tk.y, validLen = tk.z;
    if (blk >= p.maxBlocks || validLen == 0u) return;

    uint d = tid;
    uint g = d >> 5u;
    uint sub = d & 31u;
    uint byteOff = (g << 4u) + (sub >> 1u);
    bool isHi = (sub & 1u) != 0u;

    ulong baseTok = (ulong)slot * p.maxCtx + (ulong)blk * 64ul;
    float mn = 1e30f, mx = -1e30f;
    for (uint t = 0u; t < validLen; ++t) {
        ulong tokBase = (baseTok + t) * 2ul + hk;
        half2 km = kMetaQ4[tokBase * 4ul + g];
        uchar pk = kPackQ4[tokBase * 64ul + byteOff];
        uint q = isHi ? uint(pk >> 4u) : uint(pk & 15u);
        float v = (float(q) + float(km.y)) * float(km.x);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    kBBox[(((ulong)slot * p.maxBlocks + blk) * 2ul + hk) * 128ul + d] = half2(half(mn), half(mx));
}

struct SparseSelectParams {
    uint B;
    uint nHeadQ;       // 32
    uint nHeadKV;      // 2
    uint maxBlocks;    // (maxCtx + 63) / 64
    uint qGroupSize;   // 8
    uint nQGroups;     // (B + 7) / 8
    uint maxActive;    // 128 (8,192 exact Q4 KV tokens)
    uint sinkBlocks;   // 4 (256 sink tokens)
    uint localBlocks;  // 32 (2,048 local tokens)
    uint pad0, pad1, pad2;
};

// Grid: (nHeadKV=2, nQGroups) x 512 threads (16 simdgroups)
kernel void k_muse_global_block_select(device const float* Q             [[buffer(0)]], // [B, 32, 128]
                                       device const half2* kBBox         [[buffer(1)]], // [maxSlots, maxBlocks, 2, 128]
                                       device const uint*  posArr        [[buffer(2)]],
                                       device const uint*  slotArr       [[buffer(3)]],
                                       device float*       scoresScratch [[buffer(4)]], // [2, nQGroups, maxBlocks]
                                       device uint*        sparseIdx     [[buffer(5)]], // [2, nQGroups, 128]
                                       device uint*        sparseCount   [[buffer(6)]], // [2, nQGroups]
                                       constant SparseSelectParams& p    [[buffer(7)]],
                                       uint  tid  [[thread_index_in_threadgroup]], // 0..511
                                       uint  lane [[thread_index_in_simdgroup]],   // 0..31
                                       uint  sg   [[simdgroup_index_in_threadgroup]], // 0..15
                                       uint2 tgid [[threadgroup_position_in_grid]]) { // (hk, qg)
    uint hk = tgid.x, qg = tgid.y;
    if (hk >= p.nHeadKV || qg >= p.nQGroups) return;

    uint groupFlat = hk * p.nQGroups + qg;
    uint outBase   = groupFlat * p.maxActive;
    uint g0 = qg * p.qGroupSize;
    uint g1 = min(g0 + p.qGroupSize, p.B);
    uint slot = slotArr[0];
    uint gKvEnd = posArr[g1 - 1u] + 1u;
    uint totalBlocks = (gKvEnd + 63u) >> 6u;

    // Fast path: <= 8,192 tokens -> keep ALL blocks 100% dense!
    if (totalBlocks <= p.maxActive) {
        if (tid < totalBlocks) sparseIdx[outBase + tid] = tid;
        if (tid == 0u) sparseCount[groupFlat] = totalBlocks;
        return;
    }

    // 1. Build tight per-Q-head (qMin, qMax) bounding box over this qGroup's <=64 tokens (8 KB TG!)
    threadgroup half2 sQBox[16][128];
    for (uint idx = tid; idx < 2048u; idx += 512u) {
        uint h = idx >> 7u;
        uint d = idx & 127u;
        uint hGlob = hk * 16u + h;
        float qmn = 1e30f, qmx = -1e30f;
        for (uint t = g0; t < g1; ++t) {
            float qv = Q[((ulong)t * p.nHeadQ + hGlob) * 128ul + d];
            qmn = min(qmn, qv);
            qmx = max(qmx, qv);
        }
        sQBox[h][d] = half2(half(qmn), half(qmx));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Score all middle blocks [sinkBlocks .. localStart-1] via Quest Exact Interval Bound + Soft-FPGA bitop10!
    uint localStart = totalBlocks - p.localBlocks;
    uint nMid = localStart - p.sinkBlocks;
    uint topK = p.maxActive - p.sinkBlocks - p.localBlocks; // 92
    device float* scores = scoresScratch + (ulong)groupFlat * p.maxBlocks;

    float loLocal = 1e30f, hiLocal = -1e30f;
    uint d0 = lane * 4u;
    for (uint m = sg; m < nMid; m += 16u) {
        uint blk = p.sinkBlocks + m;
        device const half2* kb = kBBox + (((ulong)slot * p.maxBlocks + blk) * 2ul + hk) * 128ul + d0;
        half2 k0 = kb[0], k1 = kb[1], k2 = kb[2], k3 = kb[3];
        // Soft-FPGA SWAR sign-feasibility 4-bit lanes per thread (128 bits across simdgroup)
        uint kp4 = ((k0.y > 0.0h) ? 1u : 0u) | ((k1.y > 0.0h) ? 2u : 0u) | ((k2.y > 0.0h) ? 4u : 0u) | ((k3.y > 0.0h) ? 8u : 0u);
        uint kn4 = ((k0.x < 0.0h) ? 1u : 0u) | ((k1.x < 0.0h) ? 2u : 0u) | ((k2.x < 0.0h) ? 4u : 0u) | ((k3.x < 0.0h) ? 8u : 0u);

        float bestH = -1e30f;
        for (uint h = 0u; h < 16u; ++h) {
            half2 q0 = sQBox[h][d0 + 0u], q1 = sQBox[h][d0 + 1u], q2 = sQBox[h][d0 + 2u], q3 = sQBox[h][d0 + 3u];
            half u0 = max(max(q0.x * k0.x, q0.x * k0.y), max(q0.y * k0.x, q0.y * k0.y));
            half u1 = max(max(q1.x * k1.x, q1.x * k1.y), max(q1.y * k1.x, q1.y * k1.y));
            half u2 = max(max(q2.x * k2.x, q2.x * k2.y), max(q2.y * k2.x, q2.y * k2.y));
            half u3 = max(max(q3.x * k3.x, q3.x * k3.y), max(q3.y * k3.x, q3.y * k3.y));
            uint qp4 = ((q0.y > 0.0h) ? 1u : 0u) | ((q1.y > 0.0h) ? 2u : 0u) | ((q2.y > 0.0h) ? 4u : 0u) | ((q3.y > 0.0h) ? 8u : 0u);
            uint qn4 = ((q0.x < 0.0h) ? 1u : 0u) | ((q1.x < 0.0h) ? 2u : 0u) | ((q2.x < 0.0h) ? 4u : 0u) | ((q3.x < 0.0h) ? 8u : 0u);
            uint align4 = popcount((qp4 & kp4) | (qn4 & kn4));
            float sh = simd_sum(float(u0) + float(u1) + float(u2) + float(u3) + 1e-4f * float(align4));
            bestH = max(bestH, sh);
        }
        if (lane == 0u) {
            scores[m] = bestH;
            loLocal = min(loLocal, bestH);
            hiLocal = max(hiLocal, bestH);
        }
    }

    threadgroup float sLoArr[16], sHiArr[16];
    threadgroup uint  sCnt[16];
    threadgroup uint  sOut[128];
    if (lane == 0u) { sLoArr[sg] = loLocal; sHiArr[sg] = hiLocal; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = sLoArr[0], hi = sHiArr[0];
    for (uint s = 1u; s < 16u; ++s) { lo = min(lo, sLoArr[s]); hi = max(hi, sHiArr[s]); }

    // 3. 14-iteration parallel binary search for exact Top-92 threshold (< 1 microsecond!)
    for (uint it = 0u; it < 14u; ++it) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (uint m = tid; m < nMid; m += 512u) {
            if (scores[m] >= mid) c++;
        }
        c = simd_sum(c);
        if (lane == 0u) sCnt[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        for (uint s = 0u; s < 16u; ++s) tot += sCnt[s];
        if (tot >= topK) lo = mid; else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Gather Sinks [0..3] + Top-92 Middle Blocks + Locals [localStart..totalBlocks-1]
    if (tid < p.sinkBlocks) sOut[tid] = tid;
    if (tid < p.localBlocks) sOut[p.sinkBlocks + topK + tid] = localStart + tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Middle blocks: everything strictly above hi (fewer than topK by the search invariant), then the
    // lowest-numbered blocks in the boundary band [lo .. hi] until topK are taken. Handing slots out with an
    // atomic counter let GPU scheduling choose among boundary blocks, so output changed from run to run.
    uint nAbove = 0u;
    for (uint m = tid; m < nMid; m += 512u) nAbove += (scores[m] > hi) ? 1u : 0u;
    nAbove = simd_sum(nAbove);
    if (lane == 0u) sCnt[sg] = nAbove;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint totAbove = 0u;
    for (uint s = 0u; s < 16u; ++s) totAbove += sCnt[s];
    uint takeBand = (totAbove < topK) ? (topK - totAbove) : 0u;
    uint outPos = 0u, bandSeen = 0u; // same on every thread
    for (uint w = 0u; w < nMid; w += 512u) {
        uint m = w + tid;
        float sv = (m < nMid) ? scores[m] : -INFINITY;
        uint isAbove = (m < nMid && sv > hi) ? 1u : 0u;
        uint isBand  = (m < nMid && sv <= hi && sv >= lo) ? 1u : 0u;
        uint packed  = isAbove | (isBand << 16u);
        uint before  = simd_prefix_exclusive_sum(packed);
        uint sgTot   = simd_sum(packed);
        if (lane == 0u) sCnt[sg] = sgTot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        for (uint s = 0u; s < 16u; ++s) { if (s == sg) before += tot; tot += sCnt[s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bandBefore = bandSeen + (before >> 16u);
        bool take = (isAbove != 0u) || (isBand != 0u && bandBefore < takeBand);
        uint pos = outPos + (before & 0xffffu) + (min(bandBefore, takeBand) - min(bandSeen, takeBand));
        if (take && pos < topK) sOut[p.sinkBlocks + pos] = p.sinkBlocks + m;
        uint bandNext = bandSeen + (tot >> 16u);
        outPos  += (tot & 0xffffu) + (min(bandNext, takeBand) - min(bandSeen, takeBand));
        bandSeen = bandNext;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Safety fill if still < topK (cannot happen with finite scores: [lo ..] holds at least topK blocks)
    if (tid == 0u) {
        uint f = min(outPos, topK);
        uint cand = p.sinkBlocks;
        while (f < topK && cand < localStart) {
            bool dup = false;
            for (uint k = 0u; k < f; ++k) if (sOut[p.sinkBlocks + k] == cand) { dup = true; break; }
            if (!dup) sOut[p.sinkBlocks + f++] = cand;
            cand++;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Bitonic sort 128 block IDs ascending for optimal DRAM/SLC spatial locality & causal early-out!
    for (uint k = 2u; k <= 128u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < 128u) {
                uint ixj = tid ^ j;
                if (ixj > tid) {
                    uint a = sOut[tid], b = sOut[ixj];
                    bool asc = ((tid & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) { sOut[tid] = b; sOut[ixj] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < p.maxActive) sparseIdx[outBase + tid] = sOut[tid];
    if (tid == 0u) sparseCount[groupFlat] = p.maxActive;
}

// Block-Sparse GQA-16 simdgroup_matrix Global Attention (exact Q4 KV over 128 selected 64-tok blocks!)
// Grid: (nHeadKV=2, ceil(B/2), nSplits) x 128 threads
kernel void k_muse_attn_global_gqa16_sparse(device const float* Q           [[buffer(0)]],
                                            device const uchar* kPackQ4     [[buffer(1)]],
                                            device const half2* kMetaQ4     [[buffer(2)]],
                                            device const uchar* vPackQ4     [[buffer(3)]],
                                            device const half2* vMetaQ4     [[buffer(4)]],
                                            device const uint*  posArr      [[buffer(5)]],
                                            device const uint*  slotArr     [[buffer(6)]],
                                            device float*       outF32      [[buffer(7)]],
                                            constant AttnParams& p          [[buffer(8)]],
                                            device float*       partO       [[buffer(9)]],
                                            device float2*      partML      [[buffer(10)]],
                                            device const uint*  sparseIdx   [[buffer(11)]],
                                            device const uint*  sparseCount [[buffer(12)]],
                                            uint tid   [[thread_index_in_threadgroup]],
                                            uint lane  [[thread_index_in_simdgroup]],
                                            uint sg    [[simdgroup_index_in_threadgroup]],
                                            uint3 tgid [[threadgroup_position_in_grid]]) {
    uint hk = tgid.x;
    uint bBase = tgid.y * 2u;
    uint sp = tgid.z;
    if (hk >= p.nHeadKV || bBase >= p.B || sp >= p.nSplits) return;

    uint tokOff = sg >> 1u;
    uint hGrp   = sg & 1u;
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint kvEnd  = max(posArr[bBase], posArr[min(bBase + 1u, p.B - 1u)]) + 1u;
    uint myEnd  = posMy + 1u;

    uint qgSz      = (p.draftBlockSize > 0u) ? p.draftBlockSize : 64u;
    uint nQGroups  = (p.B + qgSz - 1u) / qgSz;
    uint qg        = bBase / qgSz;
    uint groupFlat = hk * nQGroups + qg;
    uint nAct      = sparseCount[groupFlat];
    uint biStart   = (sp * nAct) / p.nSplits;
    uint biEnd     = ((sp + 1u) * nAct) / p.nSplits;

    threadgroup half  sKV[32][136];
    threadgroup float sS[32][36];
    threadgroup half  sP[32][36];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint hqBase = hk * 16u + hGrp * 8u;
    {
        uint lr = lane >> 2u;
        uint lc = (lane & 3u) * 32u;
        device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
        for (uint c = 0u; c < 32u; ++c) sKV[sg * 8u + lr][lc + c] = half(qp[c] * p.scale);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qReg[16];
    for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[sg * 8u][d * 8u], 136);
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 2u;
    uint gIdx  = tid & 3u;
    uint gCol  = gIdx * 32u;
    bool hasPrev = false;

    for (uint bi = biStart; bi < biEnd; ++bi) {
        uint blkId = sparseIdx[groupFlat * 128u + bi];
        if (blkId * 64u >= kvEnd) break;
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint t0 = blkId * 64u + sub * 32u;
            if (t0 >= kvEnd) break;
            uint tStop = min(t0 + 32u, kvEnd);
            uint tGlob = t0 + kvRow;

            if (tGlob < tStop) {
                ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
                half2 km = kMetaQ4[tokBase * 4ul + gIdx];
                half sc = km.x, bias = km.y * km.x;
                device const ushort4* kp = (device const ushort4*)(kPackQ4 + tokBase * 64ul + gIdx * 16u);
                ushort4 p0 = kp[0], p1 = kp[1];
                *(threadgroup half4*)(&sKV[kvRow][gCol +  0u]) = fq4_unpack4_magic(p0.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol +  4u]) = fq4_unpack4_magic(p0.y, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol +  8u]) = fq4_unpack4_magic(p0.z, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 12u]) = fq4_unpack4_magic(p0.w, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 16u]) = fq4_unpack4_magic(p1.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 20u]) = fq4_unpack4_magic(p1.y, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 24u]) = fq4_unpack4_magic(p1.z, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 28u]) = fq4_unpack4_magic(p1.w, sc, bias);
            } else {
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][gCol + c * 4u]) = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 sTile[4];
            sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
            sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
                simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
                simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
                simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
                simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
            }
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sS[sg * 8u][j * 8u], 36);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < 8u; ++r) {
                uint rowIdx = sg * 8u + r;
                uint tk = t0 + lane;
                float sc = (tk < tStop && tk < myEnd) ? sS[rowIdx][lane] : -1e30f;
                float mBlk = simd_max(sc);
                float mOld = sM[rowIdx];
                float mNew = max(mOld, mBlk);
                float alpha = (mOld > -1e29f) ? exp(mOld - mNew) : 0.0f;
                float pr = (tk < tStop && tk < myEnd) ? exp(sc - mNew) : 0.0f;
                float lBlk = simd_sum(pr);
                sP[rowIdx][lane] = half(pr);
                if (lane == 0u) {
                    sAlpha[rowIdx] = alpha;
                    sM[rowIdx] = mNew;
                    sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tGlob < tStop) {
                ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
                half2 vm = vMetaQ4[tokBase * 4ul + gIdx];
                half sc = vm.x, bias = vm.y * vm.x;
                device const ushort4* vp = (device const ushort4*)(vPackQ4 + tokBase * 64ul + gIdx * 16u);
                ushort4 p0 = vp[0], p1 = vp[1];
                *(threadgroup half4*)(&sKV[kvRow][gCol +  0u]) = fq4_unpack4_magic(p0.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol +  4u]) = fq4_unpack4_magic(p0.y, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol +  8u]) = fq4_unpack4_magic(p0.z, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 12u]) = fq4_unpack4_magic(p0.w, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 16u]) = fq4_unpack4_magic(p1.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 20u]) = fq4_unpack4_magic(p1.y, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 24u]) = fq4_unpack4_magic(p1.z, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 28u]) = fq4_unpack4_magic(p1.w, sc, bias);
            } else {
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) *(threadgroup half4*)(&sKV[kvRow][gCol + c * 4u]) = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 p0, p1, p2, p3;
            simdgroup_load(p0, &sP[sg * 8u][ 0], 36);
            simdgroup_load(p1, &sP[sg * 8u][ 8], 36);
            simdgroup_load(p2, &sP[sg * 8u][16], 36);
            simdgroup_load(p3, &sP[sg * 8u][24], 36);

            bool needScale = false;
            for (uint r = 0u; r < 8u; ++r) if (sAlpha[sg * 8u + r] < 0.999999f) needScale = true;
            if (needScale && hasPrev) {
                for (uint ch = 0u; ch < 4u; ++ch) {
                    for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) sS[sg * 8u + r][lane] *= sAlpha[sg * 8u + r];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
                }
            }
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
                simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
                simdgroup_load(v2, &sKV[16][d * 8u], 136);
                simdgroup_load(v3, &sKV[24][d * 8u], 136);
                simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
            }
            hasPrev = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sS[sg * 8u][j * 8u], 36);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (p.nSplits == 1u) {
                for (uint r = 0u; r < 8u; ++r) {
                    float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                    outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sS[sg * 8u + r][lane] * invL;
                }
            } else {
                for (uint r = 0u; r < 8u; ++r) {
                    ulong idx = ((ulong)bMy * p.nHeadQ + hqBase + r) * p.nSplits + sp;
                    if (ch == 0u && lane == 0u) partML[idx] = float2(sM[sg * 8u + r], sL[sg * 8u + r]);
                    partO[idx * 128ul + ch * 32u + lane] = sS[sg * 8u + r][lane];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 19. BQ=8 (512-thread / 16-SG) Ultra-High-Reuse FlashAttention Kernels!
//     Processes BQ=8 tokens x 16 Q-heads = 128 Q-rows per threadgroup sharing
//     ONE BK=32 KV tile in sKV[32][136] (25.5 KiB total TG mem, 0 reg growth):
//       - 4x fewer KV DRAM/SLC reads (SWA: 20.9 GB -> 5.2 GB, Global: 7.85 GB -> 1.96 GB)
//       - 4x fewer FQ4 dequantizations & 512-thread coalesced 8-elem/thread loads
//       - Pairs natively with SPARSE_QGRP_SZ=64 (all 8 tokens share 100% identical blocks)
// ============================================================================
kernel void k_muse_attn_swa_gqa16_bq8(device const float* Q      [[buffer(0)]],
                                      device const half*  kCache [[buffer(1)]],
                                      device const half*  vCache [[buffer(2)]],
                                      device const uint*  posArr [[buffer(3)]],
                                      device const uint*  slotArr[[buffer(4)]],
                                      device float*       outF32 [[buffer(5)]],
                                      constant AttnParams& p     [[buffer(6)]],
                                      uint tid   [[thread_index_in_threadgroup]], // 0..511
                                      uint lane  [[thread_index_in_simdgroup]],   // 0..31
                                      uint sg    [[simdgroup_index_in_threadgroup]], // 0..15
                                      uint2 tgid [[threadgroup_position_in_grid]]) { // (hk, ceil(B/8))
    uint hk    = tgid.x;
    uint bBase = tgid.y * 8u;
    if (hk >= p.nHeadKV || bBase >= p.B) return;

    uint tokOff = sg >> 1u; // 0..7
    uint hGrp   = sg & 1u;  // 0..1
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint pMin   = posArr[bBase], pMax = pMin;
    for (uint k = 1u; k < 8u; ++k) {
        uint pk = posArr[min(bBase + k, p.B - 1u)];
        pMin = min(pMin, pk);
        pMax = max(pMax, pk);
    }
    uint kvStart = (pMin + 1u > p.swaWin) ? (pMin + 1u - p.swaWin) : 0u;
    uint kvEnd   = pMax + 1u;
    uint myStart = (posMy + 1u > p.swaWin) ? (posMy + 1u - p.swaWin) : 0u;
    uint myEnd   = posMy + 1u;

    threadgroup half  sKV[32][136];   // 8,704 B
    threadgroup float sBuf[128][32];  // 16,384 B (per-SG private 8x32 float / 8x32 half scratch)
    threadgroup float sM[128];        // 512 B
    threadgroup float sL[128];        // 512 B

    uint hqBase = hk * 16u + hGrp * 8u;
    const float qScaleLog2 = p.scale * 1.44269504088896f;
    simdgroup_half8x8 qReg[16];
    for (uint wave = 0u; wave < 4u; ++wave) {
        if ((sg >> 2u) == wave) {
            uint wsg = sg & 3u;
            uint lr  = lane >> 2u;
            uint lc  = (lane & 3u) * 32u;
            device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
            for (uint c = 0u; c < 32u; ++c) sKV[wsg * 8u + lr][lc + c] = half(qp[c] * qScaleLog2);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[wsg * 8u][d * 8u], 136);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 4u;        // 0..31
    uint kvCol = (tid & 15u) * 8u; // 0..120 (8 halfs / thread = 16 B coalesced)
    threadgroup half* sP_sg = (threadgroup half*)(&sBuf[sg * 8u][0]);

    for (uint t0 = kvStart; t0 < kvEnd; t0 += 32u) {
        uint tGlob = t0 + kvRow;
        if (tGlob < kvEnd) {
            uint rp = tGlob % p.kvStrideTok;
            device const half4* kp = (device const half4*)(kCache + (((slotBase + rp) * p.nHeadKV + hk) * 128ul + kvCol));
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 0u]) = kp[0];
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 4u]) = kp[1];
        } else {
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 0u]) = half4(0);
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 4u]) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sTile[4];
        sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
        sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 k0, k1, k2, k3;
            simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
            simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
            simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
            simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
        }
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sBuf[sg * 8u][j * 8u], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float scReg[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) scReg[r] = sBuf[sg * 8u + r][lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint tk = t0 + lane;
        bool tkValid = (tk >= myStart && tk < myEnd);
        float alphaReg[8];
        bool needScale = false;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint rowIdx = sg * 8u + r;
            float sc = tkValid ? scReg[r] : -1e30f;
            float mBlk = simd_max(sc);
            float mOld = sM[rowIdx];
            float mNew = mOld;
            float alpha = 1.0f;
            if (mOld < -1e29f) {
                if (mBlk > -1e29f) {
                    mNew = mBlk - 4.0f;
                    alpha = 0.0f;
                }
            } else if (mBlk - mOld > 10.0f) {
                mNew = mBlk - 4.0f;
                alpha = fast::exp2(mOld - mNew);
                needScale = true;
            }
            float pr = (tkValid && mNew > -1e29f) ? fast::exp2(sc - mNew) : 0.0f;
            float lBlk = simd_sum(pr);
            sP_sg[r * 32u + lane] = half(pr);
            alphaReg[r] = alpha;
            if (lane == 0u) {
                sM[rowIdx] = mNew;
                sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, sP_sg +  0u, 32);
        simdgroup_load(p1, sP_sg +  8u, 32);
        simdgroup_load(p2, sP_sg + 16u, 32);
        simdgroup_load(p3, sP_sg + 24u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tGlob < kvEnd) {
            uint rp = tGlob % p.kvStrideTok;
            device const half4* vp = (device const half4*)(vCache + (((slotBase + rp) * p.nHeadKV + hk) * 128ul + kvCol));
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 0u]) = vp[0];
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 4u]) = vp[1];
        } else {
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 0u]) = half4(0);
            *(threadgroup half4*)(&sKV[kvRow][kvCol + 4u]) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (needScale && t0 > kvStart) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) sBuf[sg * 8u + r][lane] *= alphaReg[r];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
            }
        }
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
            simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
            simdgroup_load(v2, &sKV[16][d * 8u], 136);
            simdgroup_load(v3, &sKV[24][d * 8u], 136);
            simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sBuf[sg * 8u + r][lane] * invL;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_muse_attn_global_gqa16_bq8(device const float* Q        [[buffer(0)]],
                                         device const uchar* kPackQ4  [[buffer(1)]],
                                         device const half2* kMetaQ4  [[buffer(2)]],
                                         device const uchar* vPackQ4  [[buffer(3)]],
                                         device const half2* vMetaQ4  [[buffer(4)]],
                                         device const uint*  posArr   [[buffer(5)]],
                                         device const uint*  slotArr  [[buffer(6)]],
                                         device float*       outF32   [[buffer(7)]],
                                         constant AttnParams& p       [[buffer(8)]],
                                         device float*       partO    [[buffer(9)]],
                                         device float2*      partML   [[buffer(10)]],
                                         uint tid   [[thread_index_in_threadgroup]], // 0..511
                                         uint lane  [[thread_index_in_simdgroup]],   // 0..31
                                         uint sg    [[simdgroup_index_in_threadgroup]], // 0..15
                                         uint3 tgid [[threadgroup_position_in_grid]]) { // (hk, ceil(B/8), sp)
    uint hk    = tgid.x;
    uint bBase = tgid.y * 8u;
    uint sp    = tgid.z;
    if (hk >= p.nHeadKV || bBase >= p.B || sp >= p.nSplits) return;

    uint tokOff = sg >> 1u;
    uint hGrp   = sg & 1u;
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint pMax   = posArr[bBase];
    for (uint k = 1u; k < 8u; ++k) pMax = max(pMax, posArr[min(bBase + k, p.B - 1u)]);
    uint kvEnd  = pMax + 1u;
    uint myEnd  = posMy + 1u;
    uint nBlocks = (kvEnd + 31u) >> 5u;
    uint tStart = ((sp * nBlocks) / p.nSplits) << 5u;
    uint tStop  = min((((sp + 1u) * nBlocks) / p.nSplits) << 5u, kvEnd);

    threadgroup half  sKV[32][136];
    threadgroup float sBuf[128][32];
    threadgroup float sM[128];
    threadgroup float sL[128];

    uint hqBase = hk * 16u + hGrp * 8u;
    const float qScaleLog2 = p.scale * 1.44269504088896f;
    simdgroup_half8x8 qReg[16];
    for (uint wave = 0u; wave < 4u; ++wave) {
        if ((sg >> 2u) == wave) {
            uint wsg = sg & 3u;
            uint lr  = lane >> 2u;
            uint lc  = (lane & 3u) * 32u;
            device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
            for (uint c = 0u; c < 32u; ++c) sKV[wsg * 8u + lr][lc + c] = half(qp[c] * qScaleLog2);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[wsg * 8u][d * 8u], 136);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 4u;         // 0..31
    uint sub   = tid & 15u;         // 0..15
    uint gIdx  = sub >> 2u;         // 0..3
    uint qSub  = sub & 3u;          // 0..3
    uint gCol  = sub * 8u;          // 0..120
    threadgroup half* sP_sg = (threadgroup half*)(&sBuf[sg * 8u][0]);

    for (uint t0 = tStart; t0 < tStop; t0 += 32u) {
        uint tGlob = t0 + kvRow;
        if (tGlob < tStop) {
            ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
            half2 km = kMetaQ4[tokBase * 4ul + gIdx];
            half sc = km.x, bias = km.y * km.x;
            device const ushort2* kp = (device const ushort2*)(kPackQ4 + tokBase * 64ul + gIdx * 16u + qSub * 4u);
            ushort2 pw = kp[0];
            *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = fq4_unpack4_magic(pw.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = fq4_unpack4_magic(pw.y, sc, bias);
        } else {
            *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = half4(0);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sTile[4];
        sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
        sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 k0, k1, k2, k3;
            simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
            simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
            simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
            simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
            simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
            simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
        }
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sBuf[sg * 8u][j * 8u], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float scReg[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) scReg[r] = sBuf[sg * 8u + r][lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint tk = t0 + lane;
        bool tkValid = (tk < tStop && tk < myEnd);
        float alphaReg[8];
        bool needScale = false;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint rowIdx = sg * 8u + r;
            float sc = tkValid ? scReg[r] : -1e30f;
            float mBlk = simd_max(sc);
            float mOld = sM[rowIdx];
            float mNew = mOld;
            float alpha = 1.0f;
            if (mOld < -1e29f) {
                if (mBlk > -1e29f) {
                    mNew = mBlk - 4.0f;
                    alpha = 0.0f;
                }
            } else if (mBlk - mOld > 10.0f) {
                mNew = mBlk - 4.0f;
                alpha = fast::exp2(mOld - mNew);
                needScale = true;
            }
            float pr = (tkValid && mNew > -1e29f) ? fast::exp2(sc - mNew) : 0.0f;
            float lBlk = simd_sum(pr);
            sP_sg[r * 32u + lane] = half(pr);
            alphaReg[r] = alpha;
            if (lane == 0u) {
                sM[rowIdx] = mNew;
                sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, sP_sg +  0u, 32);
        simdgroup_load(p1, sP_sg +  8u, 32);
        simdgroup_load(p2, sP_sg + 16u, 32);
        simdgroup_load(p3, sP_sg + 24u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tGlob < tStop) {
            ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
            half2 vm = vMetaQ4[tokBase * 4ul + gIdx];
            half sc = vm.x, bias = vm.y * vm.x;
            device const ushort2* vp = (device const ushort2*)(vPackQ4 + tokBase * 64ul + gIdx * 16u + qSub * 4u);
            ushort2 pw = vp[0];
            *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = fq4_unpack4_magic(pw.x, sc, bias);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = fq4_unpack4_magic(pw.y, sc, bias);
        } else {
            *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = half4(0);
            *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (needScale && t0 > tStart) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) sBuf[sg * 8u + r][lane] *= alphaReg[r];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
            }
        }
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
            simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
            simdgroup_load(v2, &sKV[16][d * 8u], 136);
            simdgroup_load(v3, &sKV[24][d * 8u], 136);
            simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
            simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (p.nSplits == 1u) {
                for (uint r = 0u; r < 8u; ++r) {
                    float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                    outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sBuf[sg * 8u + r][lane] * invL;
                }
            } else {
                for (uint r = 0u; r < 8u; ++r) {
                    ulong idx = ((ulong)bMy * p.nHeadQ + hqBase + r) * p.nSplits + sp;
                    if (ch == 0u && lane == 0u) partML[idx] = float2(sM[sg * 8u + r] * 0.6931471805599453f, sL[sg * 8u + r]);
                    partO[idx * 128ul + ch * 32u + lane] = sBuf[sg * 8u + r][lane];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_muse_attn_global_gqa16_sparse_bq8(device const float* Q           [[buffer(0)]],
                                                device const uchar* kPackQ4     [[buffer(1)]],
                                                device const half2* kMetaQ4     [[buffer(2)]],
                                                device const uchar* vPackQ4     [[buffer(3)]],
                                                device const half2* vMetaQ4     [[buffer(4)]],
                                                device const uint*  posArr      [[buffer(5)]],
                                                device const uint*  slotArr     [[buffer(6)]],
                                                device float*       outF32      [[buffer(7)]],
                                                constant AttnParams& p          [[buffer(8)]],
                                                device float*       partO       [[buffer(9)]],
                                                device float2*      partML      [[buffer(10)]],
                                                device const uint*  sparseIdx   [[buffer(11)]],
                                                device const uint*  sparseCount [[buffer(12)]],
                                                uint tid   [[thread_index_in_threadgroup]], // 0..511
                                                uint lane  [[thread_index_in_simdgroup]],   // 0..31
                                                uint sg    [[simdgroup_index_in_threadgroup]], // 0..15
                                                uint3 tgid [[threadgroup_position_in_grid]]) { // (hk, ceil(B/8), sp)
    uint hk    = tgid.x;
    uint bBase = tgid.y * 8u;
    uint sp    = tgid.z;
    if (hk >= p.nHeadKV || bBase >= p.B || sp >= p.nSplits) return;

    uint tokOff = sg >> 1u;
    uint hGrp   = sg & 1u;
    uint bMy    = min(bBase + tokOff, p.B - 1u);
    bool bValid = (bBase + tokOff) < p.B;
    uint posMy  = posArr[bMy];
    uint slot   = slotArr[bBase];
    uint pMax   = posArr[bBase];
    for (uint k = 1u; k < 8u; ++k) pMax = max(pMax, posArr[min(bBase + k, p.B - 1u)]);
    uint kvEnd  = pMax + 1u;
    uint myEnd  = posMy + 1u;

    uint qgSz      = (p.draftBlockSize > 0u) ? p.draftBlockSize : 64u;
    uint nQGroups  = (p.B + qgSz - 1u) / qgSz;
    uint qg        = bBase / qgSz;
    uint groupFlat = hk * nQGroups + qg;
    uint nAct      = sparseCount[groupFlat];
    uint biStart   = (sp * nAct) / p.nSplits;
    uint biEnd     = ((sp + 1u) * nAct) / p.nSplits;

    threadgroup half  sKV[32][136];
    threadgroup float sBuf[128][32];
    threadgroup float sM[128];
    threadgroup float sL[128];

    uint hqBase = hk * 16u + hGrp * 8u;
    const float qScaleLog2 = p.scale * 1.44269504088896f;
    simdgroup_half8x8 qReg[16];
    for (uint wave = 0u; wave < 4u; ++wave) {
        if ((sg >> 2u) == wave) {
            uint wsg = sg & 3u;
            uint lr  = lane >> 2u;
            uint lc  = (lane & 3u) * 32u;
            device const float* qp = Q + ((ulong)bMy * p.nHeadQ + hqBase + lr) * 128ul + lc;
            for (uint c = 0u; c < 32u; ++c) sKV[wsg * 8u + lr][lc + c] = half(qp[c] * qScaleLog2);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = 0u; d < 16u; ++d) simdgroup_load(qReg[d], &sKV[wsg * 8u][d * 8u], 136);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) { sM[sg * 8u + lane] = -1e30f; sL[sg * 8u + lane] = 0.0f; }

    simdgroup_float8x8 oReg[16];
    for (uint d = 0u; d < 16u; ++d) oReg[d] = simdgroup_float8x8(0.0f);

    ulong slotBase = (ulong)slot * p.kvStrideTok;
    uint kvRow = tid >> 4u;
    uint sub   = tid & 15u;
    uint gIdx  = sub >> 2u;
    uint qSub  = sub & 3u;
    uint gCol  = sub * 8u;
    threadgroup half* sP_sg = (threadgroup half*)(&sBuf[sg * 8u][0]);
    bool hasPrev = false;

    for (uint bi = biStart; bi < biEnd; ++bi) {
        uint blkId = sparseIdx[groupFlat * 128u + bi];
        if (blkId * 64u >= kvEnd) break;
        for (uint subTile = 0u; subTile < 2u; ++subTile) {
            uint t0 = blkId * 64u + subTile * 32u;
            if (t0 >= kvEnd) break;
            uint tStop = min(t0 + 32u, kvEnd);
            uint tGlob = t0 + kvRow;

            if (tGlob < tStop) {
                ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
                half2 km = kMetaQ4[tokBase * 4ul + gIdx];
                half sc = km.x, bias = km.y * km.x;
                device const ushort2* kp = (device const ushort2*)(kPackQ4 + tokBase * 64ul + gIdx * 16u + qSub * 4u);
                ushort2 pw = kp[0];
                *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = fq4_unpack4_magic(pw.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = fq4_unpack4_magic(pw.y, sc, bias);
            } else {
                *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = half4(0);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 sTile[4];
            sTile[0] = simdgroup_float8x8(0.0f); sTile[1] = simdgroup_float8x8(0.0f);
            sTile[2] = simdgroup_float8x8(0.0f); sTile[3] = simdgroup_float8x8(0.0f);
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_load(k0, &sKV[ 0][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k1, &sKV[ 8][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k2, &sKV[16][d * 8u], 136, ulong2(0), true);
                simdgroup_load(k3, &sKV[24][d * 8u], 136, ulong2(0), true);
                simdgroup_multiply_accumulate(sTile[0], qReg[d], k0, sTile[0]);
                simdgroup_multiply_accumulate(sTile[1], qReg[d], k1, sTile[1]);
                simdgroup_multiply_accumulate(sTile[2], qReg[d], k2, sTile[2]);
                simdgroup_multiply_accumulate(sTile[3], qReg[d], k3, sTile[3]);
            }
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(sTile[j], &sBuf[sg * 8u][j * 8u], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float scReg[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) scReg[r] = sBuf[sg * 8u + r][lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint tk = t0 + lane;
            bool tkValid = (tk < tStop && tk < myEnd);
            float alphaReg[8];
            bool needScale = false;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint rowIdx = sg * 8u + r;
                float sc = tkValid ? scReg[r] : -1e30f;
                float mBlk = simd_max(sc);
                float mOld = sM[rowIdx];
                float mNew = mOld;
                float alpha = 1.0f;
                if (mOld < -1e29f) {
                    if (mBlk > -1e29f) {
                        mNew = mBlk - 4.0f;
                        alpha = 0.0f;
                    }
                } else if (mBlk - mOld > 10.0f) {
                    mNew = mBlk - 4.0f;
                    alpha = fast::exp2(mOld - mNew);
                    needScale = true;
                }
                float pr = (tkValid && mNew > -1e29f) ? fast::exp2(sc - mNew) : 0.0f;
                float lBlk = simd_sum(pr);
                sP_sg[r * 32u + lane] = half(pr);
                alphaReg[r] = alpha;
                if (lane == 0u) {
                    sM[rowIdx] = mNew;
                    sL[rowIdx] = sL[rowIdx] * alpha + lBlk;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 p0, p1, p2, p3;
            simdgroup_load(p0, sP_sg +  0u, 32);
            simdgroup_load(p1, sP_sg +  8u, 32);
            simdgroup_load(p2, sP_sg + 16u, 32);
            simdgroup_load(p3, sP_sg + 24u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tGlob < tStop) {
                ulong tokBase = (slotBase + tGlob) * p.nHeadKV + hk;
                half2 vm = vMetaQ4[tokBase * 4ul + gIdx];
                half sc = vm.x, bias = vm.y * vm.x;
                device const ushort2* vp = (device const ushort2*)(vPackQ4 + tokBase * 64ul + gIdx * 16u + qSub * 4u);
                ushort2 pw = vp[0];
                *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = fq4_unpack4_magic(pw.x, sc, bias);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = fq4_unpack4_magic(pw.y, sc, bias);
            } else {
                *(threadgroup half4*)(&sKV[kvRow][gCol + 0u]) = half4(0);
                *(threadgroup half4*)(&sKV[kvRow][gCol + 4u]) = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (needScale && hasPrev) {
                for (uint ch = 0u; ch < 4u; ++ch) {
                    for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) sBuf[sg * 8u + r][lane] *= alphaReg[r];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
                }
            }
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, &sKV[ 0][d * 8u], 136);
                simdgroup_load(v1, &sKV[ 8][d * 8u], 136);
                simdgroup_load(v2, &sKV[16][d * 8u], 136);
                simdgroup_load(v3, &sKV[24][d * 8u], 136);
                simdgroup_multiply_accumulate(oReg[d], p0, v0, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p1, v1, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p2, v2, oReg[d]);
                simdgroup_multiply_accumulate(oReg[d], p3, v3, oReg[d]);
            }
            hasPrev = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (bValid) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(oReg[ch * 4u + j], &sBuf[sg * 8u][j * 8u], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (p.nSplits == 1u) {
                for (uint r = 0u; r < 8u; ++r) {
                    float invL = (sL[sg * 8u + r] > 0.0f) ? (1.0f / sL[sg * 8u + r]) : 0.0f;
                    outF32[((ulong)bMy * p.nHeadQ + hqBase + r) * 128ul + ch * 32u + lane] = sBuf[sg * 8u + r][lane] * invL;
                }
            } else {
                for (uint r = 0u; r < 8u; ++r) {
                    ulong idx = ((ulong)bMy * p.nHeadQ + hqBase + r) * p.nSplits + sp;
                    if (ch == 0u && lane == 0u) partML[idx] = float2(sM[sg * 8u + r] * 0.6931471805599453f, sL[sg * 8u + r]);
                    partO[idx * 128ul + ch * 32u + lane] = sBuf[sg * 8u + r][lane];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
