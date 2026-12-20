# Hardware profiles

The engines were originally hand-tuned for one machine: an Apple M3 Max (40-core GPU, 12P+4E CPU).
The prefill split between the GPU, the Neural Engine (ANE) and the CPU's AMX units, the AMX thread
count and the telemetry peaks were all constants for that chip. They now come from a per-chip
**hardware profile**, chosen at startup.

The code is in `engines/common/hw_profile.h` (header-only, shared by both engines).
See [inference performance on M5 Max](INFERENCE_PERF.md) for daemon and decode benchmarks.

## How a profile is chosen

1. `--hw-profile <name>` on the engine command line, or `FRANKENSTEIN_HW_PROFILE=<name>`.
2. Otherwise the detected chip name and GPU core count are matched against the built-in profiles
   ("Apple M5 Pro" with a 20-core GPU matches `m5-pro`).
3. Otherwise a profile is derived from the closest tuned profile of the same GPU generation:
   M5-family chips (Metal GPU family Apple10, which has tensor ops) start from `m5-pro`, and older
   chips start from `m3-max`. The derived profile scales the GPU peak by core count and sets the
   AMX worker count to the number of performance cores. It is marked "untuned".
4. `FRANKENSTEIN_*` environment variables then override single knobs (see below).
5. Tensor ops are forced off on GPUs that do not support them.

Detection uses `machdep.cpu.brand_string` and `hw.perflevelN.*` from sysctl, the IOKit
`AGXAccelerator` `gpu-core-count`, and `MTLDevice supportsFamily`.

Both engines log what they picked:

```
[Muse HW] Apple M5 Pro | 20-core GPU (Apple10) | CPU 6S+12P (3 big clusters) | 64 GB -> profile 'm5-pro' (matched)
[Muse HW] prefill split: GPU ffn [0..12288) | AMX ffn [12288..12288) x6 workers | ANE ffn [12288..19968) 5 tiles | ...
[Muse HW] Metal 4 tensor-op GEMMs: ENABLED (GPU Neural Accelerators)
[Qwen4 HW] fabrics: ANE=on AMX=on MTP-K=3 (profile)
```

The Muse daemon's `READY` packet and the HUD's `GET /health` also report `hw_chip`, `hw_profile`,
`gpu_cores`, `tensor_ops` and `amx`.

## Built-in profiles

| Knob | `m3-max` (stock) | `m5-pro` | Env override (`FRANKENSTEIN_` + …) |
|---|---|---|---|
| Muse ANE static FFN tiles (×1536 ch) | 4 | **5** | `MUSE_ANE_FFN_TILES` |
| Muse AMX FFN slice, B=512 chunks (ch) | 4608 | **0 (off)** | `MUSE_AMX_FFN_DIM` |
| Muse AMX FFN slice, two-step B=1024 daemon prefill (ch) | 6144 | **0 (off)** | `MUSE_AMX_FFN_DIM_2S` |
| Muse two-step B=1024 daemon prefill | on | on | `MUSE_TWO_STEP` |
| Muse AMX o_proj rows | 2560 | **0 (off)** | `MUSE_AMX_OPROJ_DIM` |
| Smallest chunk that uses ANE/AMX | 320 | 320 | `MUSE_FABRIC_MIN_B` |
| AMX worker threads | 12 | 6 | `AMX_WORKERS` |
| Muse Metal 4 tensor-op GEMMs | off | **on** | `MUSE_TENSOR_OPS` |
| Qwen4 default MTP depth | 3 | 3 | `QWEN_MTP_K` |
| Qwen4 ANE fleet under `--frankenstein` | on | on | `QWEN_ANE` |
| Qwen4 AMX PLE under `--frankenstein` | on | on | `QWEN_AMX` |
| Telemetry GPU peak (TFLOP/s) | 14.3 | 22.0 | `GPU_PEAK_TFLOPS` |
| Telemetry memory bandwidth (GB/s) | 380 | 300 | — |

If either AMX dimension is 0, Muse skips the AMX prefill path entirely, and does not allocate its
FP16 weight copies.

Running the `m3-max` profile reproduces the upstream code path exactly: on an M5 Pro, forcing it
gives bit-identical Muse logits to the unmodified upstream build.

## M5-specific: Metal 4 tensor ops (GPU Neural Accelerators)

The M5 GPU has a matrix unit in each core, the Neural Accelerator. Shaders reach it through
Metal 4 tensor ops (`MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`). The stock kernels use
`simdgroup_matrix`, which runs on the regular ALUs and never touches these units.

`engines/muse/muse_tensor_kernels.metal` adds three kernels. They are compiled with `-std=metal4.0`
into the same metallib; toolchains without Metal 4 skip them with a warning.

| Kernel | Replaces | Used for |
|---|---|---|
| `k_muse_fq4_gemm_chunk_tops` | `k_muse_fq4_gemm_chunk_fast`, `_small_m`, `_chunk` (postOp 0) | prefill q/k/v/o and down projections, any B > 16 |
| `k_muse_fq4_gate_up_swiglu_tops_32` | `k_muse_fq4_gate_up_swiglu_chunk` | prefill fused gate+up+SwiGLU |
| `k_muse_fq4_gemm_b16_tops` | `k_muse_fq4_gemm_b16*` (≥ 4096 rows) | DFlash-2 draft and verify, multi-slot decode (B ≤ 16) |

Each kernel still dequantises the fractional_q4 weights tile by tile into threadgroup memory,
exactly as the stock kernels do, so the weight format is unchanged. Only the inner product moves to
`matmul2d`, which accumulates in FP32.

### Microbenchmarks (M5 Pro, 20-core GPU)

All runs use FQ4 weights with K = 6656, against an FP64 reference. "Error" is mean |error| divided by
mean |reference|.

| Shape (tokens × rows) | Stock simdgroup | Tensor ops | Speed-up | Error stock / tensor |
|---|---|---|---|---|
| 512 × 4096 GEMM | 7.1 TFLOP/s | 22.2 TFLOP/s | 3.1× | 1.3e-6 / 6.5e-7 |
| 512 × 4096 fused gate+up+SwiGLU | 7.2 TFLOP/s | 20.8 TFLOP/s | 2.9× | 1.8e-4 / 1.8e-4 (FP16 output) |
| 512 × 256 (K/V proj) | 6.2 (small-M) | 12.1 | 2.0× | |
| 16 × 4096 | 0.132 ms | 0.100 ms | 1.32× | |
| 16 × 6656 | 0.211 ms | 0.130 ms | 1.62× | |
| 16 × 19968 | 0.599 ms | 0.443 ms | 1.35× | |
| 16 × 256 | 0.036 ms | 0.078 ms | 0.46× (so stock stays below 4096 rows) | |

Tile search for the 512-token GEMM (TFLOP/s):

| Configuration | TFLOP/s |
|---|---|
| 64×64 tile, K-stage 32, 4 simdgroups, register prefetch (chosen) | 22.2 |
| Same without prefetch | 20.7–21.9 |
| K-stage 64 | 19.3 |
| K-stage 128 | 13.8 |
| 8 simdgroups | 21.0 |
| 128-token tiles | 19.3–20.9 |
| 128×128 tiles | ≤ 12.3 |
| K-stage 16 | 17.4 |

The tensor-op kernels are at least as accurate as the stock ones. End-to-end, Muse logits move by
about 1e-3 relative (FP32 accumulation order), the first token is unchanged, and greedy output
matches token for token until the first near-tie.

## How `m5-pro` was tuned

Muse prefill was swept with `FRANKENSTEIN_*` overrides on a 6,259-token prompt
(`--chunk-size 512 --test-parity`), using the median steady-state B=512 chunk.

Without tensor ops (the upstream kernels, stock split ≈ 191–198 tok/s):

| Change | tok/s |
|---|---|
| AMX workers 6 or 18 (instead of 12) | 209 |
| ANE tiles 5 | 221 |
| ANE tiles 3 | 196 |
| AMX FFN 3072 | 200 |
| AMX FFN 6144 | 180 |

With tensor ops:

| Split | tok/s |
|---|---|
| Stock split | 240–315 |
| AMX off, ANE 3 tiles | 308 |
| AMX off, ANE 4 tiles | 319–342 |
| **AMX off, ANE 5 tiles** | **366** |
| AMX off, ANE 6 tiles | 360 |
| GPU only | 252 |

Once the GPU runs FFN at about 22 TFLOP/s, the CPU AMX slice finishes after the GPU does, so it
only adds a synchronisation point. Taking that work back onto the GPU and giving the ANE one more
SRAM-resident INT8 tile is the best split.

### Two-step daemon prefill

In daemon mode (the HUD and OpenAI server), upstream prefills 1,024 tokens per step as two
pipelined 512-token halves: one half's attention overlaps the other half's GPU + ANE + AMX FFN.
Stock splits each half's FFN as GPU 7,680 / AMX 6,144 / ANE 6,144 channels. The profile now sizes
this split too. With AMX at 0 the step runs GPU + ANE only, and the ANE share follows
`MUSE_ANE_FFN_TILES`.

Measured with the daemon (`REQ` over stdin, `--no-disk-cache`), prefill speed = prompt tokens / time
to first token, on 6,259- and 16,384-token prompts, 2–3 runs each:

| Two-step split on M5 Pro (tensor ops on) | 6K tok/s | 16K tok/s |
|---|---|---|
| Two-step off (B=512 chunks, ANE 5 tiles) | 346–348 | 334–338 |
| AMX 6144 (stock size), ANE 5 tiles | 216–280 | 239–240 |
| AMX 3072, ANE 5 tiles | 333–340 | 321–326 |
| **AMX off, ANE 5 tiles** | **340–426** | **318–352** |
| AMX off, ANE 4 tiles | 347–400 | 331–333 |
| AMX off, ANE 6 tiles | 331–392 | 319–365 |
| AMX off, ANE 7 / 8 tiles | 335–339 / 342–343 | 325–328 / 346 |

As with B=512 chunks, the AMX slice only slows the M5 down. The tile counts from 4 to 8 are within
run-to-run noise of each other, so the profile keeps 5 tiles, which is also the best for B=512 chunks.
The first request after a tile change runs slower because the ANE compiles the new tile models.

### Qwen4

For Qwen4, decode (`--fast-q4 --frankenstein`, 60-token prompt, 200 tokens) was about 116 tok/s
whether the ANE and AMX are on or off. MTP K=2 gives 109 tok/s and K=3 gives 116. On an
11,154-token prompt, the ANE and AMX help: prefill runs at 525 vs 483 tok/s, and decode at 98 vs
84–90 tok/s, so they stay on.

Qwen4 keeps the upstream kernels. Its decode is close to memory-bandwidth-bound: a 4-token verify
spends 7.3 ms in MoE GEMMs, against about 5.7 ms needed just to read the weights. Its prefill does
about 6 GFLOP per token, so it is not limited by matmul throughput either. Porting its MXFP4 MoE
kernels to tensor ops is left for later.

## End-to-end results (M5 Pro, 64 GB)

### Against upstream `78fe8ad` (two-step daemon pipeline)

The current upstream build compared with this branch's `m5-pro` profile, on the same machine. Daemon
rows use the method from the two-step section above. Ranges cover 2–5 runs.

| Benchmark | Upstream | `m5-pro` | Gain |
|---|---|---|---|
| Muse daemon prefill, 6,259 tokens | 185–204 tok/s | 340–426 tok/s | 1.8–2.1× |
| Muse daemon prefill, 16,384 tokens | 187–195 tok/s | 318–352 tok/s | 1.7–1.8× |
| Muse daemon decode, greedy (256 tokens) | 18.6 tok/s | 22.2–22.8 tok/s | 1.2× |
| Muse CLI prefill, 2,159 tokens | 157 tok/s | 402 tok/s | 2.6× |
| Qwen4 decode, 60-token prompt (200 tokens) | 124.6–125.0 tok/s | 124.9–125.4 tok/s | same output |

With `--hw-profile m3-max`, this branch gives the same Muse logits as upstream
(`PARITY_LM_TOP5` identical) and the same Qwen4 output.

### Against upstream `f411e58` (before the two-step pipeline)

These compare the then-current upstream build with the `m5-pro` profile, on the same machine and the
same prompts. Ranges cover 2–3 runs; thermals cause 5–10% run-to-run variation.

| Benchmark | Upstream (stock M3 Max tuning) | `m5-pro` | Gain |
|---|---|---|---|
| Muse prefill, 2,159 tokens | 156 tok/s | 397–440 tok/s | 2.5–2.8× |
| Muse prefill, 6,259 tokens | 186 tok/s | 352–410 tok/s | 1.9–2.2× |
| Muse time to first token, 186-token prompt | 3.55 s | 0.60–0.62 s | 5.7× |
| Muse prefill, 61,189 tokens | 176 tok/s | 323–341 tok/s | 1.8–1.9× |
| Muse 61K needle recall | "PURPLE-OTTER-777?" (near miss) | "PURPLE-OTTER-7731" (exact) | |
| Muse DFlash decode step (draft + verify) | 171 ms | 137–139 ms | 1.24× |
| Muse decode, greedy (256 tokens) | 21.4 tok/s | 32.3–32.7 tok/s | 1.5×* |
| Muse decode, temperature 0.8 (256 tokens) | 21.0 tok/s | 24.1–24.3 tok/s | 1.15× |
| Qwen4 decode, 60-token prompt | 115 tok/s | 116 tok/s | (bandwidth-bound) |

\* Of the greedy gain, 1.24× comes from faster steps. The rest is from a different speculative
acceptance pattern on this prompt (4.49 vs 3.66 tokens per step).

## Adding a profile for another chip

1. Run with a forced base profile and override knobs one at a time, for example
   `FRANKENSTEIN_MUSE_ANE_FFN_TILES=5 FRANKENSTEIN_MUSE_AMX_FFN_DIM=0 ./run.sh --headless --model muse -- --prompt-file p.tok --max-tokens 1 --chunk-size 512 --test-parity`.
   Compare the steady `[Prof] chunk ... B=512` lines, and check that `PARITY_LM_TOP5` stays close.
2. Add a block to `builtinProfiles()` in `engines/common/hw_profile.h`. Its `name` must be the chip
   slug (lower-case, spaces to `-`, without "Apple", e.g. `m4-max`), and `gpuCoresHint` must be the
   GPU core count.
3. Changing the number of ANE tiles makes the first run compile new ANE models; they are cached after
   that.
