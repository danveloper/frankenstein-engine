// Included by qwen4_kernels.metal for the regular and MTP batch kernels.
kernel void QWEN4_DELTANET_STEP_B(device const float* mixedQKV      [[buffer(0)]], // [B * 8192]
                              device const float* zBuf          [[buffer(1)]], // [B * 4096]
                              device const float* aBuf          [[buffer(2)]], // [B * 32]
                              device const float* bBuf          [[buffer(3)]], // [B * 32]
                              device float* recStates           [[buffer(4)]], // [5 * 32 * 16384]
                              device const uchar* shard         [[buffer(5)]],
                              device half4* coreOutH4           [[buffer(6)]], // [4096] half4!
                              constant DeltaNetStepBParams& p   [[buffer(7)]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint h    [[threadgroup_position_in_grid]]) {
#if QWEN4_DELTANET_STEP_B_MTP
    // Match the FP32 sum order of both MTP verifiers.
#pragma clang fp reassociate(off)
#endif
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
