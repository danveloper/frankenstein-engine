// ============================================================================
// Muse Glimmer 1.5 — Metal 4 Tensor-Op Prefill GEMMs (Apple10 / M5+)
//
// Same math as k_muse_fq4_gemm_chunk_fast and k_muse_fq4_gate_up_swiglu_chunk in
// muse_kernels.metal (fractional_q4, gs=256: w = (q + offset) * scale), but the
// inner product runs through MetalPerformancePrimitives matmul2d, which the M5
// GPU executes on its per-core Neural Accelerators instead of simdgroup_matrix
// ALU pipes. Weights are still dequantized tile-by-tile into threadgroup memory
// (exactly like the stock kernels), so numerics match the stock path up to FP32
// accumulation order.
//
// Compiled with -std=metal4.0 into the same metallib as muse_kernels.metal.
// The engine only selects these when the hardware profile enables tensor ops.
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Fq4MatParamsT {
    ulong packOff;
    ulong scaleOff;
    ulong offOff;
    uint  B;
    uint  M;
    uint  K;
    uint  kLimit;
    uint  rowStart;
    uint  rowCount;
    uint  outStride;
    uint  outColOff;
    uint  postOp;
    float logitMult;
    float softcap;
};

struct FusedGuParamsT {
    ulong gPackOff, gScaleOff, gOffOff;
    ulong uPackOff, uScaleOff, uOffOff;
    uint  B, K, rowStart, rowCount, outStride;
};

inline half4 fq4t_unpack4(ushort pk16, half sc, half bias) {
    ushort4 u = ushort4(pk16 & 15u, (pk16 >> 4) & 15u, (pk16 >> 8) & 15u, (pk16 >> 12) & 15u) | ushort4(0x6400u);
    return fma(as_type<half4>(u) - half4(1024.0h), sc, bias);
}

inline float silu_t(float x) { return x / (1.0f + exp(-x)); }

// Tuned on M5 Pro (20-core GPU) with a microbenchmark of a [512 x 6656] x [6656 x 4096] FQ4 GEMM:
//   64x64 tile, K-depth 32 per stage, register prefetch of the next stage, 4 simdgroups -> 22.2 TFLOP/s
//   (stock simdgroup_matrix kernel: 7.1). K-depth 64: 19.3, 128: 13.8; 8 simdgroups: 21.0;
//   128-token tiles: 19.3-20.9; no prefetch: 20.7-21.9.
constant constexpr int TOPS_KT = 32;

// ============================================================================
// Y[B, rows] (FP32) = X[B, K] (FP16) * W[rows, K]^T  (fractional_q4)
// Preconditions: rowCount % 64 == 0, postOp == 0, kLimit (or K) % 32 == 0. Any B (rows past B are
// masked), so it also covers the last partial chunk and short prompts.
// Grid: (rowCount/64, ceil(B/64)) x 128 threads.
// ============================================================================
kernel void k_muse_fq4_gemm_chunk_tops(device const uchar*  shardPack  [[buffer(0)]],
                                       device const half*   X          [[buffer(1)]],
                                       device float*        Yf32       [[buffer(2)]],
                                       constant Fq4MatParamsT& p       [[buffer(3)]],
                                       device const uchar*  shardScale [[buffer(4)]],
                                       device const uchar*  shardOff   [[buffer(5)]],
                                       uint tid   [[thread_index_in_threadgroup]],
                                       uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half sX[64 * TOPS_KT];
    threadgroup half sW[64 * TOPS_KT];

    uint mBase = tgid.x * 64u, tBase = tgid.y * 64u;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint nStages = kEff / (uint)TOPS_KT;

    // 2 threads per row, 16 K-elements each (for both the X and the W tile).
    uint r0 = tid >> 1u, q0 = (tid & 1u) * 16u;
    uint mGlob = p.rowStart + mBase + r0;
    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + (q0 >> 1u);
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;
    bool validT = (tBase + r0) < p.B;
    device const half*  xRow = X + (ulong)(validT ? (tBase + r0) : 0u) * p.K + q0;

    half4 x0, x1, x2, x3; ushort4 pk; half sc, bias;
    auto load = [&](uint s) {
        uint k0 = s * (uint)TOPS_KT;
        if (validT) {
            device const half4* xp = (device const half4*)(xRow + k0);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        } else {
            x0 = x1 = x2 = x3 = half4(0.0h);
        }
        pk = *(device const ushort4*)(wRow + (k0 >> 1u));
        uint g = (k0 + q0) >> 8u; sc = sRow[g]; bias = oRow[g] * sc;
    };

    // A = X tile [64 tok][KT] -> extents (K, M); B = W tile [64 rows][KT] -> extents (K, N), transposed.
    using TgTile = tensor<threadgroup half, extents<int32_t, TOPS_KT, 64>, tensor_inline>;
    TgTile tA(sX, extents<int32_t, TOPS_KT, 64>());
    TgTile tB(sW, extents<int32_t, TOPS_KT, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, TOPS_KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    load(0u);
    for (uint s = 0u; s < nStages; ++s) {
        threadgroup half4 *dx = (threadgroup half4 *)(sX + r0 * TOPS_KT + q0);
        dx[0] = x0; dx[1] = x1; dx[2] = x2; dx[3] = x3;
        threadgroup half4 *dw = (threadgroup half4 *)(sW + r0 * TOPS_KT + q0);
        dw[0] = fq4t_unpack4(pk.x, sc, bias); dw[1] = fq4t_unpack4(pk.y, sc, bias);
        dw[2] = fq4t_unpack4(pk.z, sc, bias); dw[3] = fq4t_unpack4(pk.w, sc, bias);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < nStages) load(s + 1u);   // next stage's loads are in flight during the matmul
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i); // [0] = column (row of W), [1] = token
        uint t = tBase + (uint)idx[1];
        if (t < p.B) Yf32[(ulong)t * p.outStride + p.outColOff + mBase + (uint)idx[0]] = cT[i];
    }
}

// ============================================================================
// Fused Gate + Up + SwiGLU -> FP16 (tensor-op version of k_muse_fq4_gate_up_swiglu_chunk)
// Tile: 64 tokens x BMG rows of gate and of up (sharing the staged X tile).
// Preconditions: rowCount % BMG == 0, K % 32 == 0.
// Grid: (rowCount/BMG, ceil(B/64)) x 128 threads.
// ============================================================================
template <int BMG>
kernel void fq4_gate_up_swiglu_tops(device const uchar* gPack  [[buffer(0)]],
                                    device const uchar* gScale [[buffer(1)]],
                                    device const uchar* gOff   [[buffer(2)]],
                                    device const uchar* uPack  [[buffer(3)]],
                                    device const uchar* uScale [[buffer(4)]],
                                    device const uchar* uOff   [[buffer(5)]],
                                    device const half*  X      [[buffer(6)]],
                                    device half*        Y16    [[buffer(7)]],
                                    constant FusedGuParamsT& p [[buffer(8)]],
                                    uint tid   [[thread_index_in_threadgroup]],
                                    uint2 tgid [[threadgroup_position_in_grid]]) {
    // W staging: threads 0..63 -> gate, 64..127 -> up. 64 threads cover BMG rows x 32 K.
    constexpr int TPR = 64 / BMG;          // threads per W row (2 for BMG=32, 1 for BMG=64)
    constexpr int EPW = TOPS_KT / TPR;     // weights per thread (16 or 32)
    threadgroup half sX[64 * TOPS_KT];
    threadgroup half sWg[BMG * TOPS_KT];
    threadgroup half sWu[BMG * TOPS_KT];

    uint mBase = tgid.x * (uint)BMG, tBase = tgid.y * 64u;
    uint G = p.K >> 8u;
    uint nStages = p.K / (uint)TOPS_KT;

    // X staging: 2 threads per token row, 16 halves each.
    uint rX = tid >> 1u, qX = (tid & 1u) * 16u;
    uint tGlob = tBase + rX;
    bool validT = (tGlob < p.B);
    device const half* xRow = X + (ulong)(validT ? tGlob : 0u) * p.K + qX;

    bool isUp = (tid >= 64u);
    uint lt = tid & 63u;
    uint rW = lt / (uint)TPR, qW = (lt % (uint)TPR) * (uint)EPW;
    uint mGlob = p.rowStart + mBase + rW;
    device const uchar* wRow = (isUp ? (uPack + p.uPackOff) : (gPack + p.gPackOff)) + (ulong)mGlob * (p.K >> 1u) + (qW >> 1u);
    device const half*  sRow = (device const half*)(isUp ? (uScale + p.uScaleOff) : (gScale + p.gScaleOff)) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(isUp ? (uOff + p.uOffOff) : (gOff + p.gOffOff)) + (ulong)mGlob * G;
    threadgroup half *sWdst = isUp ? sWu : sWg;

    half4 x0, x1, x2, x3; ushort4 pk[EPW / 16]; half sc, bias;
    auto load = [&](uint s) {
        uint k0 = s * (uint)TOPS_KT;
        if (validT) {
            device const half4* xp = (device const half4*)(xRow + k0);
            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
        } else {
            x0 = x1 = x2 = x3 = half4(0.0h);
        }
        device const ushort4* wp = (device const ushort4*)(wRow + (k0 >> 1u));
        #pragma clang loop unroll(full)
        for (int i = 0; i < EPW / 16; ++i) pk[i] = wp[i];
        uint g = (k0 + qW) >> 8u; sc = sRow[g]; bias = oRow[g] * sc;
    };

    using XTile = tensor<threadgroup half, extents<int32_t, TOPS_KT, 64>, tensor_inline>;
    using WTile = tensor<threadgroup half, extents<int32_t, TOPS_KT, BMG>, tensor_inline>;
    XTile tA(sX, extents<int32_t, TOPS_KT, 64>());
    WTile tG(sWg, extents<int32_t, TOPS_KT, BMG>());
    WTile tU(sWu, extents<int32_t, TOPS_KT, BMG>());
    constexpr auto desc = matmul2d_descriptor(64, BMG, TOPS_KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<XTile, WTile, float>();
    auto cU = op.template get_destination_cooperative_tensor<XTile, WTile, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    load(0u);
    for (uint s = 0u; s < nStages; ++s) {
        threadgroup half4 *dx = (threadgroup half4 *)(sX + rX * TOPS_KT + qX);
        dx[0] = x0; dx[1] = x1; dx[2] = x2; dx[3] = x3;
        threadgroup half4 *dw = (threadgroup half4 *)(sWdst + rW * TOPS_KT + qW);
        #pragma clang loop unroll(full)
        for (int i = 0; i < EPW / 16; ++i) {
            dw[4 * i + 0] = fq4t_unpack4(pk[i].x, sc, bias); dw[4 * i + 1] = fq4t_unpack4(pk[i].y, sc, bias);
            dw[4 * i + 2] = fq4t_unpack4(pk[i].z, sc, bias); dw[4 * i + 3] = fq4t_unpack4(pk[i].w, sc, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < nStages) load(s + 1u);
        op.run(tA, tG, cG);
        op.run(tA, tU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (!cG.is_valid_element(i)) continue;
        auto idx = cG.get_multidimensional_index(i); // [0] = row of W, [1] = token
        uint t = tBase + (uint)idx[1];
        if (t < p.B)
            Y16[(ulong)t * p.outStride + mBase + (uint)idx[0]] = half(silu_t(cG[i]) * cU[i]);
    }
}

#define GU_INST(BMG) \
  template [[host_name("k_muse_fq4_gate_up_swiglu_tops_" #BMG)]] kernel void fq4_gate_up_swiglu_tops<BMG>( \
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, \
    device const uchar*, device const half*, device half*, constant FusedGuParamsT&, uint, uint2);
GU_INST(32)
GU_INST(64)

// ============================================================================
// Small-batch (2..16 tokens) tensor-op GEMM for DFlash-2 verify and multi-slot decode.
// Y[B<=16, rows] = X[B, K] * W[rows, K]^T with the same post-ops as k_muse_fq4_gemm_b16:
//   0 = store f32, 1 = store f16, 2 = add to f32, 3 = LM logits (mult + softcap).
// M5 Pro microbenchmark (16 x 6656 x 19968): 0.43 ms vs 0.61 ms for k_muse_fq4_gemm_b16_fast.
// Preconditions: rowCount % 64 == 0, kLimit (or K) % 32 == 0, B <= 16.
// Grid: (rowCount/64, 1) x 128 threads.
// ============================================================================
kernel void k_muse_fq4_gemm_b16_tops(device const uchar*  shardPack  [[buffer(0)]],
                                     device const half*   X          [[buffer(1)]],
                                     device float*        Yf32       [[buffer(2)]],
                                     device half*         Yf16       [[buffer(3)]],
                                     constant Fq4MatParamsT& p       [[buffer(4)]],
                                     device const uchar*  shardScale [[buffer(5)]],
                                     device const uchar*  shardOff   [[buffer(6)]],
                                     uint tid   [[thread_index_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup half sX[16 * TOPS_KT];
    threadgroup half sW[64 * TOPS_KT];

    uint mBase = tgid.x * 64u;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint nStages = kEff / (uint)TOPS_KT;

    // X: 8 threads per token row, 4 halves each. W: 2 threads per row, 16 weights each.
    uint rX = tid >> 3u, qX = (tid & 7u) * 4u;
    bool validT = rX < p.B;
    device const half* xRow = X + (ulong)(validT ? rX : 0u) * p.K + qX;
    uint rW = tid >> 1u, qW = (tid & 1u) * 16u;
    uint mGlob = p.rowStart + mBase + rW;
    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + (qW >> 1u);
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;

    half4 xv; ushort4 pk; half sc, bias;
    auto load = [&](uint s) {
        uint k0 = s * (uint)TOPS_KT;
        xv = validT ? *(device const half4*)(xRow + k0) : half4(0.0h);
        pk = *(device const ushort4*)(wRow + (k0 >> 1u));
        uint g = (k0 + qW) >> 8u; sc = sRow[g]; bias = oRow[g] * sc;
    };

    using XTile = tensor<threadgroup half, extents<int32_t, TOPS_KT, 16>, tensor_inline>;
    using WTile = tensor<threadgroup half, extents<int32_t, TOPS_KT, 64>, tensor_inline>;
    XTile tA(sX, extents<int32_t, TOPS_KT, 16>());
    WTile tB(sW, extents<int32_t, TOPS_KT, 64>());
    constexpr auto desc = matmul2d_descriptor(16, 64, TOPS_KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    load(0u);
    for (uint s = 0u; s < nStages; ++s) {
        *(threadgroup half4 *)(sX + rX * TOPS_KT + qX) = xv;
        threadgroup half4 *dw = (threadgroup half4 *)(sW + rW * TOPS_KT + qW);
        dw[0] = fq4t_unpack4(pk.x, sc, bias); dw[1] = fq4t_unpack4(pk.y, sc, bias);
        dw[2] = fq4t_unpack4(pk.z, sc, bias); dw[3] = fq4t_unpack4(pk.w, sc, bias);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < nStages) load(s + 1u);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i); // [0] = row of W, [1] = token
        uint t = (uint)idx[1];
        if (t >= p.B) continue;
        ulong o = (ulong)t * p.outStride + p.outColOff + mBase + (uint)idx[0];
        float y = cT[i];
        if (p.postOp == 3u) {
            y *= p.logitMult;
            if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
            Yf32[o] = y;
        } else if (p.postOp == 2u) {
            Yf32[o] += y;
        } else if (p.postOp == 1u) {
            Yf16[o] = half(y);
        } else {
            Yf32[o] = y;
        }
    }
}

// ============================================================================
// Split-K variant of k_muse_fq4_gemm_b16_tops for decode-shaped (B <= 16) GEMMs.
// At B = 16 the per-row work is small, so the stock kernel is limited by how many threadgroups it
// can keep streaming weights: rows/64 threadgroups is only 64-104 for q/gate/o/down, and 4 for
// K/V. Splitting K over grid.y multiplies the threadgroup count; a second dispatch
// (k_muse_fq4_b16_splitk_reduce) sums the FP32 partials in a fixed order, so results are
// deterministic. KT = K-elements per stage (32 or 64; 64 halves the barriers per weight byte).
// M5 Pro, B = 16, 1 GB weight pool (DRAM, not SLC), ms per GEMM, stock tops -> this kernel:
//   down 6656 x K19968: 0.675 -> 0.424 (split 4)   q/gate 4096 x K6656: 0.110 -> 0.097 (split 4)
//   gate/up 19968 x K6656: 0.440 -> 0.415 (KT 64)  o 6656 x K4096: 0.096 -> 0.087 (KT 64)
//   k/v 256 x K6656: 0.038 (stock spk4) -> 0.016 (split 8)
// Preconditions: rowCount % 64 == 0, kChunk % KT == 0, (kLimit or K) % KT == 0, B <= 16.
// grid.y == 1: applies postOp and writes Y directly. grid.y > 1: writes partials
// Ypart[split][16][rowCount] (FP32) for the reduce kernel.
// Grid: (rowCount/64, nSplit) x 128 threads.
// ============================================================================
template <int KT>
kernel void fq4_gemm_b16_tops_sk(device const uchar*  shardPack  [[buffer(0)]],
                                 device const half*   X          [[buffer(1)]],
                                 device float*        Yf32       [[buffer(2)]],
                                 device half*         Yf16       [[buffer(3)]],
                                 constant Fq4MatParamsT& p       [[buffer(4)]],
                                 device const uchar*  shardScale [[buffer(5)]],
                                 device const uchar*  shardOff   [[buffer(6)]],
                                 device float*        Ypart      [[buffer(7)]],
                                 constant uint&       kChunk     [[buffer(8)]],
                                 uint tid   [[thread_index_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint2 ntg  [[threadgroups_per_grid]]) {
    constexpr int WPT = KT / 2;        // weights per thread per stage (2 threads per W row)
    constexpr int NPK = WPT / 16;      // ushort4 loads per thread per stage
    constexpr int XPT = KT / 8;        // X halves per thread per stage (8 threads per token row)
    constexpr int NXV = XPT / 4;
    threadgroup half sX[16 * KT];
    threadgroup half sW[64 * KT];

    uint mBase = tgid.x * 64u;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint kBeg = tgid.y * kChunk;
    uint kEnd = min(kEff, kBeg + kChunk);
    uint nStages = (kEnd > kBeg) ? (kEnd - kBeg) / (uint)KT : 0u;

    uint rX = tid >> 3u, qX = (tid & 7u) * (uint)XPT;
    bool validT = rX < p.B;
    device const half* xRow = X + (ulong)(validT ? rX : 0u) * p.K + qX;
    uint rW = tid >> 1u, qW = (tid & 1u) * (uint)WPT;
    uint mGlob = p.rowStart + mBase + rW;
    device const uchar* wRow = shardPack + p.packOff + (ulong)mGlob * (p.K >> 1u) + (qW >> 1u);
    device const half*  sRow = (device const half*)(shardScale + p.scaleOff) + (ulong)mGlob * G;
    device const half*  oRow = (device const half*)(shardOff   + p.offOff)   + (ulong)mGlob * G;

    half4 xv[NXV]; ushort4 pk[NPK]; half sc, bias;
    auto load = [&](uint s) {
        uint k0 = kBeg + s * (uint)KT;
        #pragma clang loop unroll(full)
        for (int i = 0; i < NXV; ++i) xv[i] = validT ? ((device const half4*)(xRow + k0))[i] : half4(0.0h);
        #pragma clang loop unroll(full)
        for (int i = 0; i < NPK; ++i) pk[i] = ((device const ushort4*)(wRow + (k0 >> 1u)))[i];
        uint g = (k0 + qW) >> 8u; sc = sRow[g]; bias = oRow[g] * sc;
    };

    using XTile = tensor<threadgroup half, extents<int32_t, KT, 16>, tensor_inline>;
    using WTile = tensor<threadgroup half, extents<int32_t, KT, 64>, tensor_inline>;
    XTile tA(sX, extents<int32_t, KT, 16>());
    WTile tB(sW, extents<int32_t, KT, 64>());
    constexpr auto desc = matmul2d_descriptor(16, 64, KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<XTile, WTile, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    if (nStages > 0u) load(0u);
    for (uint s = 0u; s < nStages; ++s) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < NXV; ++i) *(threadgroup half4 *)(sX + rX * KT + qX + 4 * i) = xv[i];
        threadgroup half4 *dw = (threadgroup half4 *)(sW + rW * KT + qW);
        #pragma clang loop unroll(full)
        for (int i = 0; i < NPK; ++i) {
            dw[4 * i + 0] = fq4t_unpack4(pk[i].x, sc, bias); dw[4 * i + 1] = fq4t_unpack4(pk[i].y, sc, bias);
            dw[4 * i + 2] = fq4t_unpack4(pk[i].z, sc, bias); dw[4 * i + 3] = fq4t_unpack4(pk[i].w, sc, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < nStages) load(s + 1u);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool split = ntg.y > 1u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i); // [0] = row of W, [1] = token
        uint t = (uint)idx[1];
        if (t >= p.B) continue;
        uint m = mBase + (uint)idx[0];
        float y = cT[i];
        if (split) { Ypart[((ulong)tgid.y * 16u + t) * p.rowCount + m] = y; continue; }
        ulong o = (ulong)t * p.outStride + p.outColOff + m;
        if (p.postOp == 3u) {
            y *= p.logitMult;
            if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
            Yf32[o] = y;
        } else if (p.postOp == 2u) {
            Yf32[o] += y;
        } else if (p.postOp == 1u) {
            Yf16[o] = half(y);
        } else {
            Yf32[o] = y;
        }
    }
}

#define B16SK_INST(KT) \
  template [[host_name("k_muse_fq4_gemm_b16_tops_sk" #KT)]] kernel void fq4_gemm_b16_tops_sk<KT>( \
    device const uchar*, device const half*, device float*, device half*, constant Fq4MatParamsT&, \
    device const uchar*, device const uchar*, device float*, constant uint&, uint, uint2, uint2);
B16SK_INST(32)
B16SK_INST(64)

// Sums the split-K partials of fq4_gemm_b16_tops_sk in split order and applies postOp.
// Grid: threads (rowCount, B) in threadgroups of 256 x 1.
kernel void k_muse_fq4_b16_splitk_reduce(device const float* Ypart [[buffer(0)]],
                                         device float*       Yf32  [[buffer(1)]],
                                         device half*        Yf16  [[buffer(2)]],
                                         constant Fq4MatParamsT& p [[buffer(3)]],
                                         constant uint&      nSplit [[buffer(4)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    uint m = gid.x, t = gid.y;
    if (m >= p.rowCount || t >= p.B) return;
    float y = 0.0f;
    for (uint s = 0u; s < nSplit; ++s) y += Ypart[((ulong)s * 16u + t) * p.rowCount + m];
    ulong o = (ulong)t * p.outStride + p.outColOff + m;
    if (p.postOp == 3u) {
        y *= p.logitMult;
        if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
        Yf32[o] = y;
    } else if (p.postOp == 2u) {
        Yf32[o] += y;
    } else if (p.postOp == 1u) {
        Yf16[o] = half(y);
    } else {
        Yf32[o] = y;
    }
}

// ============================================================================
// GEMV-style B<=16 FQ4 GEMM on the tensor units ("coop"): no threadgroup memory, no barriers.
//   Y^T[MR x 16] += W[MR x 32] * X^T[32 x 16] per matmul, one SIMD group per MR weight rows.
// The k_muse_fq4_gemm_b16_tops* kernels stage dequantised weights in threadgroup memory behind
// barriers and stream 100-160 GB/s at B=16 (the stage loop is the limit: without the matmul it
// still runs at ~163 GB/s). Here both matmul operands are cooperative tensors filled straight
// from device memory, so each SIMD group streams its own rows independently, like the B=1 GEMV.
//
// In the hardware layout of a 32x32 (or 16x32) left / 32x16 right cooperative tensor, each lane
// owns 4-element k-runs at k = 4*kq + 16*j (kq = 0..3, lane dependent) for a fixed set of rows
// (rowBase + 8*s), and the same k set in both operands. The contraction only pairs equal k, so
// k can be permuted inside a KT tile as long as W and X use the same permutation: the lane's
// run (r, j) of matmul r maps to source column kq*(KT/4) + 4*(2r + j). Each lane then reads one
// contiguous KT/8-byte chunk per weight row and step (4 lanes cover a row's KT/2 bytes), and
// matching 4-half runs of X. The engine checks this kernel against the stock B=16 kernel on
// real weights at startup and disables it if they disagree (see coopSelfTest).
//
// grid.y == 1: applies postOp; grid.y > 1: split-K over grid.y, FP32 partials
// Ypart[split][16][rowCount], summed by k_muse_fq4_b16_splitk_reduce.
// Preconditions: rowCount % (MR*SGS) == 0, kChunk % KT == 0, (kLimit or K) % KT == 0, KT <= 256.
// Grid: (rowCount / (MR*SGS), nSplit) x (32*SGS) threads.
// ============================================================================
template <int MR, int KT, int SGS>
kernel void fq4_gemm_b16_coop(device const uchar*  shardPack  [[buffer(0)]],
                              device const half*   X          [[buffer(1)]],
                              device float*        Yf32       [[buffer(2)]],
                              device half*         Yf16       [[buffer(3)]],
                              constant Fq4MatParamsT& p       [[buffer(4)]],
                              device const uchar*  shardScale [[buffer(5)]],
                              device const uchar*  shardOff   [[buffer(6)]],
                              device float*        Ypart      [[buffer(7)]],
                              constant uint&       kChunk     [[buffer(8)]],
                              uint sg    [[simdgroup_index_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint2 ntg  [[threadgroups_per_grid]]) {
    constexpr int NS = MR / 8;             // weight rows per lane
    constexpr int CB = KT / 8;             // bytes per lane per row per step
    constexpr int R  = KT / 32;            // K=32 matmuls per step
    static_assert(MR == 16 || MR == 32, "MR 16 or 32");
    static_assert(CB == 8 || CB == 16 || CB == 32, "KT 64, 128 or 256");
    uint mBase = (tgid.x * (uint)SGS + sg) * (uint)MR;
    uint G = p.K >> 8u;
    uint kEff = (p.kLimit > 0u) ? p.kLimit : p.K;
    uint kBeg = tgid.y * kChunk;
    uint kEnd = min(kEff, kBeg + kChunk);
    uint nSteps = (kEnd > kBeg) ? (kEnd - kBeg) / (uint)KT : 0u;

    constexpr auto desc = matmul2d_descriptor(MR, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto w  = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto xv = op.template get_right_input_cooperative_tensor<half, half, float>();
    using LT = tensor<threadgroup half, extents<int32_t, 32, MR>, tensor_inline>;
    using RT = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<LT, RT, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    // Per-lane constants of the hardware layout.
    uint kq      = ((uint)w.get_multidimensional_index((uint16_t)0)[0] & 15u) >> 2u;
    uint rowBase = (uint)w.get_multidimensional_index((uint16_t)0)[1] & 7u;
    device const uchar* wrow[NS];
    device const half*  srow[NS];
    device const half*  orow[NS];
    #pragma clang loop unroll(full)
    for (int s = 0; s < NS; ++s) {
        uint mG = p.rowStart + mBase + rowBase + 8u * (uint)s;
        wrow[s] = shardPack + p.packOff + (ulong)mG * (p.K >> 1u) + (kBeg >> 1u) + kq * (uint)CB;
        srow[s] = (device const half*)(shardScale + p.scaleOff) + (ulong)mG * G;
        orow[s] = (device const half*)(shardOff + p.offOff) + (ulong)mG * G;
    }
    uint xkq   = ((uint)xv.get_multidimensional_index((uint16_t)0)[0] & 15u) >> 2u;
    uint nBase = (uint)xv.get_multidimensional_index((uint16_t)0)[1] & 7u;
    device const half* xrow[2];
    bool xok[2];
    #pragma clang loop unroll(full)
    for (int s2 = 0; s2 < 2; ++s2) {
        uint n = nBase + 8u * (uint)s2;
        xok[s2] = n < p.B;
        xrow[s2] = X + (ulong)(xok[s2] ? n : 0u) * p.K + kBeg + xkq * (uint)(KT / 4);
    }

    using chunk_t = typename metal::conditional<CB == 8, uint2, uint4>::type;
    constexpr int NC = (CB >= 16) ? CB / 16 : 1;
    chunk_t pk[NS][NC];
    auto load = [&](uint st) {
        #pragma clang loop unroll(full)
        for (int s = 0; s < NS; ++s)
            #pragma clang loop unroll(full)
            for (int c = 0; c < NC; ++c) pk[s][c] = ((device const chunk_t*)(wrow[s] + st * (uint)(KT / 2)))[c];
    };
    if (nSteps > 0u) load(0u);
    for (uint st = 0u; st < nSteps; ++st) {
        uint k0 = kBeg + st * (uint)KT;
        uint g = (k0 + kq * (uint)(KT / 4)) >> 8u;
        half sc[NS], bias[NS];
        #pragma clang loop unroll(full)
        for (int s = 0; s < NS; ++s) { sc[s] = srow[s][g]; bias[s] = orow[s][g] * sc[s]; }
        chunk_t cur[NS][NC];
        #pragma clang loop unroll(full)
        for (int s = 0; s < NS; ++s)
            #pragma clang loop unroll(full)
            for (int c = 0; c < NC; ++c) cur[s][c] = pk[s][c];
        if (st + 1u < nSteps) load(st + 1u);   // prefetch the next step's weights
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < w.get_capacity() / 4; ++e) {
                auto d = w.get_multidimensional_index((uint16_t)(e * 4));
                uint s = ((uint)d[1]) >> 3u, j = ((uint)d[0]) >> 4u;
                uint q = 2u * (uint)r + j;     // 4-nibble group within the lane's chunk
                ushort u;
                if constexpr (CB == 8) { uint2 v = cur[s][0]; u = (ushort)((q < 2u ? v.x : v.y) >> (16u * (q & 1u))); }
                else {
                    uint4 v = cur[s][q >> 3u]; uint jj = q & 7u;
                    uint word = jj < 4u ? (jj < 2u ? v.x : v.y) : (jj < 6u ? v.z : v.w);
                    u = (ushort)(word >> (16u * (jj & 1u)));
                }
                half4 h = fq4t_unpack4(u, sc[s], bias[s]);
                w[e * 4 + 0] = h.x; w[e * 4 + 1] = h.y; w[e * 4 + 2] = h.z; w[e * 4 + 3] = h.w;
            }
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < xv.get_capacity() / 4; ++e) {
                auto d = xv.get_multidimensional_index((uint16_t)(e * 4));
                uint s2 = ((uint)d[1]) >> 3u, j = ((uint)d[0]) >> 4u;
                half4 h = xok[s2] ? *(device const half4*)(xrow[s2] + st * (uint)KT + 4u * (2u * (uint)r + j)) : half4(0.0h);
                xv[e * 4 + 0] = h.x; xv[e * 4 + 1] = h.y; xv[e * 4 + 2] = h.z; xv[e * 4 + 3] = h.w;
            }
            op.run(w, xv, cT);
        }
    }
    bool split = ntg.y > 1u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        uint t = (uint)idx[0];
        if (t >= p.B) continue;
        uint m = mBase + (uint)idx[1];
        float y = cT[i];
        if (split) { Ypart[((ulong)tgid.y * 16u + t) * p.rowCount + m] = y; continue; }
        ulong o = (ulong)t * p.outStride + p.outColOff + m;
        if (p.postOp == 3u) {
            y *= p.logitMult;
            if (p.softcap > 0.0f) y = p.softcap * tanh(y / p.softcap);
            Yf32[o] = y;
        } else if (p.postOp == 2u) {
            Yf32[o] += y;
        } else if (p.postOp == 1u) {
            Yf16[o] = half(y);
        } else {
            Yf32[o] = y;
        }
    }
}

#define B16COOP_INST(MR, KT, SGS) \
  template [[host_name("k_muse_fq4_gemm_b16_coop_" #MR "_" #KT "_" #SGS)]] kernel void fq4_gemm_b16_coop<MR, KT, SGS>( \
    device const uchar*, device const half*, device float*, device half*, constant Fq4MatParamsT&, \
    device const uchar*, device const uchar*, device float*, constant uint&, uint, uint2, uint2);
B16COOP_INST(32, 256, 4)
B16COOP_INST(16, 256, 4)
B16COOP_INST(32, 128, 4)
B16COOP_INST(32, 64, 4)
B16COOP_INST(16, 256, 2)
B16COOP_INST(32, 256, 1)
B16COOP_INST(32, 256, 2)
