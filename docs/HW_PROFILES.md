# Hardware profiles

The engines were originally hand-tuned for one machine: an Apple M3 Max (40-core GPU, 12P+4E CPU).
The prefill split between the GPU, the Neural Engine (ANE) and the CPU's AMX units, the AMX thread
count and the telemetry peaks were all constants for that chip. They now come from a per-chip
**hardware profile**, chosen at startup.

The code is in `engines/common/hw_profile.h` (header-only, shared by both engines).

## How a profile is chosen

1. `--hw-profile <name>` on the engine command line, or `FRANKENSTEIN_HW_PROFILE=<name>`, with a
   built-in profile name. Two special names: `builtin` ignores the local calibrated profile below,
   and `local` (or the file's own name, e.g. `calibrated-m5-pro`) forces it even if it was made on
   another chip.
2. Otherwise a **local calibrated profile** (written by `./run.sh --calibrate`, see
   [Adding a profile for another chip](#adding-a-profile-for-another-chip)) is used if its chip name
   and GPU core count match this machine. Its knobs are applied on top of the profile that steps
   3 and 4 would pick, so a knob missing from the file keeps its built-in value.
3. Otherwise the detected chip name and GPU core count are matched against the built-in profiles
   ("Apple M5 Pro" with a 20-core GPU matches `m5-pro`).
4. Otherwise a profile is derived from the closest tuned profile of the same GPU generation:
   M5-family chips (Metal GPU family Apple10, which has tensor ops) start from `m5-pro`, and older
   chips start from `m3-max`. The derived profile scales the GPU peak by core count and sets the
   AMX worker count to the number of performance cores. It is marked "untuned".
5. `FRANKENSTEIN_*` environment variables then override single knobs (see below), whatever the
   source.
6. Tensor ops are forced off on GPUs that do not support them.

Detection uses `machdep.cpu.brand_string` and `hw.perflevelN.*` from sysctl, the IOKit
`AGXAccelerator` `gpu-core-count`, and `MTLDevice supportsFamily`.

Both engines log what they picked:

```
[Muse HW] Apple M5 Pro | 20-core GPU (Apple10) | CPU 6S+12P (3 big clusters) | 64 GB -> profile 'm5-pro' (matched)
[Muse HW] prefill split: GPU ffn [0..12288) | AMX ffn [12288..12288) x6 workers | ANE ffn [12288..19968) 5 tiles | ... | tensor-ops=on tensor-attn=on
[Muse HW] Metal 4 tensor-op GEMMs: ENABLED (GPU Neural Accelerators)
[Muse HW] Metal 4 tensor-op prefill attention: ENABLED (GPU Neural Accelerators)
[Qwen4 HW] fabrics: ANE=on AMX=on MTP-K=3 (profile)
[Nemotron HW] decode plan: 8-bit dense GEMV line-coalesced (seg16 B=1-3, quad B=4-8; M>=8192 stock at B>=6) | 4-bit routed experts line-coalesced (decode B=1, verify B=2-8) | tensor ops: none used (hw has them)
```

With a calibrated profile the first line names it, its date and the file:

```
[Muse HW] Apple M5 Pro | 20-core GPU (Apple10) | CPU 6S+12P (3 big clusters) | 64 GB -> profile 'calibrated-m5-pro' (calibrated 2026-12-20, 7 knobs over m5-pro [matched], /Users/you/.config/frankenstein-engine/hw_profile.conf)
```

A calibrated file that does not match the chip is reported (`ignoring calibrated profile ...`) and
skipped. `muse_engine --print-hw-profile` and `qwen4_engine --print-hw-profile` print the resolved
profile as `key = value` lines without loading any weights.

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
| Muse split-K tensor-op GEMMs for decode (B ≤ 16, needs tensor ops) | off | **on** | `MUSE_B16_SPLITK` |
| Muse GEMV-style tensor-op GEMMs for decode (B ≤ 16, needs tensor ops; replaces split-K where it applies) | off | **on** | `MUSE_B16_COOP` |
| Muse Metal 4 tensor-op prefill attention | off | **on** | `MUSE_TENSOR_ATTN` |
| Muse line-coalesced bf16 GEMM for the DFlash-2 draft projections (B ≤ 16) | off | **on** | `MUSE_WIDE_BF16` |
| Muse daemon: fused multi-slot speculation with 2–4 decoding requests ([Muse concurrency](#muse-concurrency)) | off | **on** | `MUSE_FUSED_SPEC` |
| Nemotron line-coalesced 8-bit dense GEMVs for decode/verify (B ≤ 8) | off | **on** | `NEM_WIDE_GEMV` |
| Nemotron line-coalesced 4-bit routed-expert kernels for decode/verify (B ≤ 8) | off | **on** | `NEM_WIDE_MOE` |
| Nemotron line-coalesced 8-bit GEMVs also for M ≥ 8192 at B = 6–8 (needs `NEM_WIDE_GEMV`; bit-identical with this Metal compiler, otherwise within a tolerance) | off | **on** | `NEM_WIDE_LARGE_B` |
| Qwen4 default MTP depth | 3 | 3 | `QWEN_MTP_K` |
| Qwen4 ANE fleet under `--frankenstein` | on | on | `QWEN_ANE` |
| Qwen4 AMX PLE under `--frankenstein` | on | on | `QWEN_AMX` |
| Qwen4 ALU-dequant 4-row dense GEMVs + LM head for decode/verify (B ≤ 4) | off | **on** | `QWEN_ALU_GEMV` |
| Telemetry GPU peak (TFLOP/s) | 14.3 | 22.0 | `GPU_PEAK_TFLOPS` |
| Telemetry memory bandwidth (GB/s) | 380 | 300 | `MEM_BW_GBS` |

If either AMX dimension is 0, Muse skips the AMX prefill path entirely, and does not allocate its
FP16 weight copies.

Running the `m3-max` profile reproduces the upstream code path exactly: on an M5 Pro, forcing it
gives bit-identical Muse logits to the unmodified upstream build, and the same Nemotron token IDs.
Derived profiles keep the Nemotron knobs, `MUSE_WIDE_BF16`, and `MUSE_FUSED_SPEC` off.
The 40-core M5 Max and 30-core M3 Max enable `QWEN_ALU_GEMV` after the startup
self-test. The other derived profiles keep it off. Set `FRANKENSTEIN_QWEN_ALU_GEMV=0`
to use the stock decode GEMVs for a run.

## M5-specific: Metal 4 tensor ops (GPU Neural Accelerators)

The M5 GPU has a matrix unit in each core, the Neural Accelerator. Shaders reach it through
Metal 4 tensor ops (`MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`). The stock kernels use
`simdgroup_matrix`, which runs on the regular ALUs and never touches these units.

`engines/muse/muse_tensor_kernels.metal` adds three GEMM kernels (below) and the prefill attention
kernels (next section). They are compiled with `-std=metal4.0` into the same metallib; toolchains
without Metal 4 skip them with a warning, and the engine falls back to the stock kernels.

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

### Prefill attention (`MUSE_TENSOR_ATTN`)

With the GEMMs on the Neural Accelerators, prefill attention became the part of a chunk that grows
with context: the stock BQ8 FlashAttention kernels (`simdgroup_matrix`) run at about 4.5–5 TFLOP/s,
and on long prompts they took about a quarter of the GPU time of every 512-token chunk.

`muse_tensor_kernels.metal` adds one tensor-op FlashAttention kernel, instantiated for the three
prefill cases:

| Kernel | Replaces | Cache |
|---|---|---|
| `k_muse_attn_swa_gqa16_tops` | `k_muse_attn_swa_gqa16_bq8` | 39 sliding-window layers, FP16 ring (2,048 window) |
| `k_muse_attn_global_gqa16_tops` | `k_muse_attn_global_gqa16_bq8` | 13 global layers, fractional_q4 cache, dense causal |
| `k_muse_attn_global_gqa16_sparse_tops` | `k_muse_attn_global_gqa16_sparse_bq8` | global layers past 8,192 tokens (Quest-selected 64-token blocks) |

A threadgroup handles one KV head, 8 tokens and their 16 query heads (8 simdgroups, one token
each). 32-key K and V tiles are staged in threadgroup memory and shared by all 128 query rows; the
next tile's loads are issued into registers before the current tile's matmuls. Each simdgroup runs
`S = Q·Kᵀ` (16×32, K = 128) and `O += P·V` (16×128, K = 32) with `matmul2d`; Q stays in a cooperative
input tensor for the whole kernel and O in a cooperative destination. The math is the stock
kernels': Q is pre-scaled by `scale·log2(e)` and rounded to half, the Q4 cache is dequantised with
the same half arithmetic, S and O accumulate in FP32, the online softmax works in the exp2 domain
with the same lazy rescale (the running max only moves when a tile exceeds it by more than 10), P is
rounded to half for PV, and the masks (window, causal, sparse block lists) and KV ranges per
8-token group are identical. It is used for single-slot chunks of B ≥ 128 (the same gate as the
BQ8 kernels): CLI chunks and both halves of the two-step daemon step. Smaller batches, decode and
DFlash verify keep the stock kernels.

Microbenchmark, B = 512 chunk, 32 query heads, 2 KV heads, against the stock BQ8 kernels on the same
inputs (K/V written by the engine's own QK-norm/RoPE/KV-store kernel; median of 10; ranges are two
sessions):

| Case | Stock BQ8 | Tensor ops | Speed-up |
|---|---|---|---|
| SWA, chunk at 0 (causal 512) | 0.61–0.66 ms | 0.20–0.24 ms | 2.5–3.3× |
| SWA, chunk at 1,536 | 3.24–3.33 ms (4.6 TFLOP/s) | 1.01–1.12 ms (13.4–15.0) | 2.9–3.3× |
| SWA, full 2,048 window (chunk at 15,872) | 3.61–3.73 ms (4.7 TFLOP/s) | 1.11–1.26 ms (13.7–15.5) | 2.9–3.4× |
| Q4 global, chunk at 1,536 | 3.16–3.21 ms (4.7 TFLOP/s) | 0.90 ms (16.7) | 3.5× |
| Q4 global, chunk at 7,680 | 13.5 ms (4.9 TFLOP/s) | 3.89–3.94 ms (17.0) | 3.5× |
| Q4 sparse global, chunk at 15,872 (128 blocks) | 13.9 ms | 4.07–4.16 ms (16.5–16.8) | 3.3–3.4× |
| Q4 sparse global, chunk at 60,416 | 13.9–14.0 ms | 4.04–4.25 ms (16.1–17.0) | 3.3–3.5× |

Variants tried: 4 simdgroups (4 tokens) per threadgroup was 1.5× slower on SWA (each K/V tile is
reused by half as many rows) and the same on Q4; without the register prefetch SWA was 1.5 ms. A
single 4-simdgroup `matmul2d` per tile is not possible because cooperative input tensors need a
single simdgroup.

Numerics on the same inputs: tensor ops vs stock differ by a mean relative 4e-6–5e-5 (max
2.6e-3 absolute on outputs up to 4.5), and both are equally far from an FP64 reference computed from
the same half-rounded Q and dequantised K/V (mean relative 7e-5 for SWA, 2e-4 for Q4; this is the
half rounding of P that both kernels share). On the real model (`FRANKENSTEIN_ATTN_CHECK`, below),
layers 0, 3, 26 and 47 of the 2,159-token parity prompt agree with the stock kernel to a mean
relative 1e-6–7e-6 and at most 9e-4 of the row maximum.

`--test-parity` on the 2,159-token prompt:

| Configuration | `PARITY_LM_TOP5` |
|---|---|
| `m3-max` (stock, upstream) | `328:18.2747 1043:8.7942 200023:8.3950 38:7.8670 43:7.6956` |
| `m3-max` + tensor-op attention only | `328:18.2541 1043:8.7852 200023:8.4454 38:7.8666 43:7.7505` |
| `m5-pro` with `MUSE_TENSOR_ATTN=0` (GEMMs only) | `328:18.3253 1043:8.8909 200023:8.4505 38:7.9435 43:7.8222` |
| `m5-pro` | `328:18.2918 1043:9.1185 200023:8.6209 38:8.1944 43:8.1756` |

On its own the attention kernel moves the top logits by at most 0.055, less than the tensor-op GEMMs
did (0.05–0.13). Combined with them, the perturbations compound through the 52 layers to at most
0.35; the top-5 order is unchanged.

#### End-to-end effect

Attention's share of GPU time over a whole CLI prefill (`FRANKENSTEIN_ATTN_PROF=1`; the 16K figure is
from the first 16K tokens of the 61K prompt):

| Prompt | Stock BQ8 | Tensor ops | Per 512-token chunk, at the end of the prompt |
|---|---|---|---|
| 2,159 tokens | 5.6% | 2.3% | 162 → 60 ms (chunk at 1,536) |
| 16,384 tokens | 20.0% | 7.4% | 360 → 120 ms |
| 61,189 tokens | 24.0% | 8.9% | 355–390 → 120–148 ms |

In the daemon's two-step B = 1,024 steps at 9–12K tokens, attention went from 807–818 ms (25%) to
262–267 ms (9.6%) per step.

Prefill throughput, `m5-pro` with `MUSE_TENSOR_ATTN=0` against `=1`, same build, runs alternated on
the same machine (two runs each, five for the daemon at 2K):

| Prompt | CLI, B = 512 chunks | Daemon, two-step |
|---|---|---|
| 2,159 tokens | 437–441 → 438–455 tok/s (+2%) | 341–376 → 373–402 tok/s (+7%, median of 5; noisy) |
| 16,384 tokens | 344–347 → 374–377 tok/s (+9%) | 323–325 → 363–369 tok/s (+12%) |
| 61,189 tokens | 321–329 → 372–373 tok/s (+15%) | 314–316 → 352–358 tok/s (+13%) |

Daemon prefill is measured as prompt tokens over time to first token, with a different prompt per
request so the prefix cache never hits. At 2K the last chunk (fewer than 128 tokens) still runs on the
stock kernel, and attention was only 6% of the time to begin with.

Greedy output: through the daemon, the 2,159-token and 16,384-token prompts give the same 48 tokens
with and without the kernel. On the 61K needle prompt the answers are coherent either way, but
long-context runs are not deterministic even on the stock path (two stock runs at 16K differ by up to
0.44 in the second logit, and at 61K by 0.12 in the top logit), so they are not token-for-token
comparable. Of two tensor-op runs, one recalled "PURPLE-OTTER-7731" exactly and one said it
could not find a passphrase; two stock runs answered "PURPLE-OTTER-7777" and "PURPLE-RAINBOW-??". On the real model, layers 3 (global,
sparse past 8K) and 40 (SWA) match the stock kernel in every chunk of the 16K prompt (mean relative
4e-6–8e-6, at most 6.4e-4 of the row maximum), so the kernel does not drift at long context.

#### Measuring attention's share of prefill

Two opt-in debug switches (off by default, no cost when unset):

- `FRANKENSTEIN_ATTN_PROF=1` moves every prefill attention block into its own compute encoder with
  GPU timestamps at its start and end (stage-boundary counter sampling) and prints, per forward,
  the command buffer's GPU time and the SWA and global attention time:
  `[AttnProf] fwd pos=15360 B=512 wall=1474.6ms cbGPU=1473.4ms attn=359.6ms (24.4%: swa 170.7ms x39, glob 189.0ms x12) | cum 16384 tok: attn 20.0% of GPU`.
  It covers CLI chunks (`fwd`) and daemon two-step steps (`2S`).
- `FRANKENSTEIN_ATTN_CHECK=<layer>` runs the stock kernel next to the tensor-op one on that layer of
  every CLI chunk and prints the difference.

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

Qwen4 keeps the upstream MoE kernels. Its MoE is close to memory-bandwidth-bound: a 4-token verify
spends 7.1 ms in the routed and shared experts at about 200 GB/s. Its dense decode GEMVs were not, and
`QWEN_ALU_GEMV` replaces them (see [Qwen4 decode](#qwen4-decode-where-a-speculative-step-goes)). Its prefill does
about 6 GFLOP per token, so it is not limited by matmul throughput either. Porting its MXFP4 MoE
kernels to tensor ops is left for later.

Its prefill attention (`k_qsa_attend_sparse_chunk`, 10 of 40 layers) is not ported either. Each
token attends to its own top-2,048 selection of KV positions, so tokens in a chunk share no K/V tiles,
and the tile reuse that makes the Muse kernel fast does not exist. A tensor-op version would have to
work one token at a time (8 query heads sharing a 256-dimension KV head), with gathered K/V rows.

## Muse decode: where one speculative step goes

### Profiling a decode step

`FRANKENSTEIN_DECODE_PROFILE=1` (CLI or daemon) prints a per-step breakdown to stderr when a
decode finishes. It is off by default; when off, each hook is a single branch and the command
buffers are unchanged.
In the daemon, DFlash-2 (model-draft) steps and single-slot B=1 passes (the adaptive controller's
Mono route) are profiled; steps routed to prompt-suffix copy drafts are not counted. B=1 passes
(also the CLI with `--no-dflash`) get their own block in the report, per pass, with `b1.*` sections.

- Level 1: GPU time of each command buffer (`GPUStartTime`/`GPUEndTime`) for the draft, verify
  and inject passes, CPU encode time, commit-to-GPU-start and GPU-end-to-wake latency, CPU time in
  the draft lattice walk and in acceptance/sampling, and an accepted-drafts histogram.
- Level 2: adds GPU timestamps at compute-encoder boundaries (`MTLCounterSampleBuffer`), and the
  weight bytes each section's GEMVs/GEMMs read, so each section reports GB/s. The draft
  and verify command buffers are split into one encoder per section (attention projections,
  attention core, o_proj, FFN gate+up, FFN down, LM head), which costs about 2% of the step.

### Breakdown on M5 Pro (greedy, 186-token coding prompt, 256 tokens)

One step = draft 15 tokens (DFlash-2, 5 layers + LM head), verify 16 tokens (B=16 forward of the
52-layer target), accept, then inject the accepted tokens' features into the draft KV cache.
Level-2 runs, ms per step (wall 142.2 → 131.4 ms at level 2; 139.3 → 130.6 ms at level 1). The
unchanged o_proj / gate+up kernels show the run-to-run noise of about ±3%:

| Phase | Before | % | After (`MUSE_B16_SPLITK`) |
|---|---|---|---|
| Draft (GPU) | 19.3 | 13.6 | 17.9 |
| &nbsp;&nbsp;attention, 5 layers | 4.3 | 3.0 | 4.1 |
| &nbsp;&nbsp;FFN, 5 layers | 10.6 | 7.5 | 9.3 |
| &nbsp;&nbsp;LM head (GPU rows; ANE tail rows in parallel) | 4.2 | 2.9 | 4.2 |
| Verify (GPU) | 119.6 | 84.1 | 110.7 |
| &nbsp;&nbsp;q/k/v/gate projections | 18.4 | 13.0 | 15.3 |
| &nbsp;&nbsp;attention core (QK-norm, RoPE, KV store, FlashAttention, gating) | 4.4 | 3.1 | 4.7 |
| &nbsp;&nbsp;o_proj (unchanged kernel) | 6.4 | 4.5 | 6.9 |
| &nbsp;&nbsp;FFN gate + up (+ SwiGLU, norm; unchanged kernel) | 50.5 | 35.5 | 52.0 |
| &nbsp;&nbsp;FFN down | 34.7 | 24.4 | 26.5 |
| &nbsp;&nbsp;LM head (GPU rows; ANE tail rows in parallel) | 3.9 | 2.7 | 3.9 |
| Inject (GPU) | 1.5 | 1.1 | 1.2 |
| CPU encode + submit + wake-up, all 3 passes | 1.5 | 1.1 | 1.6 |
| Draft lattice walk (CPU, Accelerate) + accept | 0.2 | 0.1 | 0.1 |
| GPU idle | 1.8 | 1.2 | 1.7 |

The GPU is busy 99% of the step. CPU work, command-buffer submit/wait and synchronisation are
about 1.5 ms per step together, so merging command buffers or overlapping draft and verify on
the CPU side cannot save much. The ANE (LM-head tail rows) never stalls the GPU (under 0.05 ms of
waits), and AMX is not used during decode on `m5-pro` (the lattice walk is about 0.1 ms).

The verify pass reads about 13.6 GB of FQ4 weights, which takes about 45 ms at 300 GB/s. It takes
110–120 ms because the B=16 GEMMs stream weights at only 100–160 GB/s, while the B=1 GEMV
reaches 260–285 GB/s on the same matrices. A microbenchmark with a weight pool larger than the SLC
shows the limit is the stage loop (load → dequantise → threadgroup store → barrier), not the
tensor units: the same kernel with the matmul removed still runs at only 163 GB/s.

### Split-K B ≤ 16 GEMMs (`MUSE_B16_SPLITK`)

At B=16 the stock tensor-op kernel launches rows/64 threadgroups, which is 64–104 for
q/gate/o/down and 4 for the K/V projections. `k_muse_fq4_gemm_b16_tops_sk` splits K across
`grid.y`, and a second dispatch sums the FP32 partials in a fixed order. The shape plan in
`b16SplitKPlan()` keeps the stock kernel where it was already best (gate/up, o_proj, LM head):

| GEMM (B=16) | Plan | Microbenchmark, ms | Engine, ms per verify (52 layers) |
|---|---|---|---|
| down 6656 × K19968 | KT 32, split 4 | 0.675 → 0.424 | 34.7 → 26.5 |
| q/gate 4096 × K6656 | KT 64, split 4 | 0.110 → 0.097 | } 18.4 → 15.3 |
| k/v 256 × K6656 | KT 32, split 8 | 0.038 → 0.016 | } |

The draft model and the DFlash context injection (including its 6656 × K33280 `fc`) use the same
plan. `FRANKENSTEIN_MUSE_B16_PLAN="gu:32:2,down:32:8,o:0:1,qg:64:4,kv:32:8"` overrides it
(KT 0 = stock kernel). `gu:32:2,down:32:8` saves another ~3 ms per verify, but it flips a
near-tie argmax in the reference prompt (token 79), so the default keeps output token-identical.

| Greedy decode, 256 tokens | Before | After |
|---|---|---|
| CLI, 186-token coding prompt | 26.1–26.4 tok/s (139–140 ms/step) | 27.8–28.1 tok/s (129–130 ms/step) |
| Daemon, same prompt (two runs) | 25.5 / 25.4 tok/s (145.2 ms/step, 3.70 tok/step) | 28.2 / 28.3 tok/s (139.4 ms/step, 3.92 tok/step) |
| Daemon, `dbench.py` decode request (two runs) | 22.3 / 22.5 tok/s (146.9 ms/step, 3.27 tok/step) | 29.4 / 29.3 tok/s (138.3 ms/step, 4.05 tok/step) |
| Greedy output, CLI | | identical (256/256 tokens) |
| `PARITY_LM_TOP5` (m5-pro / forced m3-max) | | unchanged |

In the daemon, part of the gain is a change in acceptance, because the greedy text changes after
about 76–81 tokens. That stretch of the reference prompt contains near-ties that flip whenever
the FP32 summation order changes anywhere: with split-K off, the daemon's output already differs
from the CLI's at token 76 (the daemon prefills with the two-step B=1024 path, the CLI in B=512
chunks). With split-K on, the daemon matches the CLI up to token 126. The step-time change
(4–6% in the daemon, 7% in the CLI) is the part that does not depend on the prompt.

### GEMV-style B ≤ 16 GEMMs (`MUSE_B16_COOP`)

`k_muse_fq4_gemm_b16_coop_<MR>_<KT>_<SGS>` (`muse_tensor_kernels.metal`) drops the threadgroup
stage loop. Each SIMD group owns MR = 16 or 32 weight rows and streams them straight from device
memory into a cooperative-tensor `matmul2d` operand (W as the left M×32 operand, the 16 activation
rows as the right 32×16 operand, FP32 accumulator), with no threadgroup memory and no barriers,
like the B=1 GEMV. The trick that makes the loads contiguous: in the hardware layout each lane
holds fixed 4-element k-runs of both operands, and the contraction only pairs equal k, so k is
permuted inside a KT tile identically for W and X. Each lane then reads one KT/8-byte chunk per
row and step. Apple does not document the layout, so at startup the engine compares every planned
shape class against the stock kernel on real weights (B=16 and B=5, two layers with different
file alignment) and disables the path if the mean relative difference reaches 1e-4 (it is 1.4e-6).

Removing the dequantisation entirely does not speed it up, so the remaining limit is the issue
rate of these small matmuls, not the ALU work. Other layouts were slower: X as the left operand
(121 GB/s), several row blocks per SIMD group, preloading X, KT 512 (register spills). Per-shape
plan (`b16CoopPlan` in `muse_engine.mm`), microbenchmark with weights streamed from DRAM, B=16:

| GEMM (B=16) | Variant MR/KT/SIMD groups, split | Stock, ms (GB/s) | Split-K, ms | Coop, ms (GB/s) |
|---|---|---|---|---|
| gate / up 19968 × K6656 | 32/256/4, 1 | 0.442 (155) | stock | 0.313 (219) |
| down 6656 × K19968 | 32/256/2, 2 | 0.669 (103) | 0.424 | 0.333 (206) |
| o_proj 6656 × K4096 | 32/128/4, 1 | 0.098 (143) | stock | 0.067 (211) |
| q / gate 4096 × K6656 | 32/64/4, 4 | 0.108 (130) | 0.097 | 0.068 (207) |
| k / v 256 × K6656 (also the draft's small projections) | 16/256/4, 4 | 0.086 (10) | 0.016 | 0.016 (57) |
| LM head GPU rows 169280 × K6656 | 16/256/4, 1 | 3.28 (177) | stock | 2.58 (225) |

Down with split 4 or 8 is faster (0.304–0.308 ms), but split 4 flips a near-tie in the
reference coding prompt: at generated token 74 the top two logits differ by 0.009 (15.1155 against
15.1069), and every single shape class moved to the new kernel flips it on its own, except
the LM head. Split 8 keeps token 74 but flips token 81. With split 2, greedy output stays identical
to the stock path. The split sets the FP32 summation order; the variant does not (16/256/4 and
32/256/2 at split 2 give bit-identical logits). `FRANKENSTEIN_MUSE_B16_COOP_PLAN=
"gu:0:1,down:6:2,o:2:1,qg:3:4,kv:1:4,lm:1:1"` overrides the plan (variant index into `b16CoopVar`,
-1 falls back to the split-K / stock kernels).

Level-2 profile, greedy coding prompt, 256 tokens (same text before and after), ms per step:

| Phase | Split-K | Coop |
|---|---|---|
| Draft (GPU) | 17.9 | 15.3 |
| &nbsp;&nbsp;attention, 5 layers | 4.1 | 3.8 |
| &nbsp;&nbsp;FFN, 5 layers | 9.3 | 7.5 |
| &nbsp;&nbsp;LM head | 4.2 | 3.7 |
| Verify (GPU) | 110.7 | 90.1 |
| &nbsp;&nbsp;q/k/v/gate projections | 15.3 | 12.7 |
| &nbsp;&nbsp;attention core | 4.7 | 4.4 |
| &nbsp;&nbsp;o_proj | 6.9 | 5.9 |
| &nbsp;&nbsp;FFN gate + up (+ SwiGLU, norm) | 52.0 | 40.6 |
| &nbsp;&nbsp;FFN down | 26.5 | 21.9 |
| &nbsp;&nbsp;LM head | 3.9 | 3.4 |
| Inject (GPU) | 1.2 | 1.0 |
| Step (wall) | 131.4 | 108.0 |

Verify now streams its 13.6 GB of weights at about 150 GB/s, including the non-GEMM work
(about 170 GB/s over the gate+up and down sections).

| Greedy decode, 256 tokens (two runs each) | Split-K (`MUSE_B16_COOP=0`) | Coop |
|---|---|---|
| CLI, coding prompt | 28.6 / 28.3 tok/s (126 / 127 ms/step) | 34.6 / 34.7 tok/s (105.6 / 105.4 ms/step) |
| CLI, copy prompt (1,092 tokens) | 87.6 / 88.7 tok/s (139 / 137 ms/step) | 105.6 / 106.0 tok/s (115 / 115 ms/step) |
| Daemon, coding prompt (two runs) | 27.2 / 29.5 tok/s (134–145 ms/step, 3.92 tok/step) | 36.8 / 35.8 tok/s (109–112 ms/step, 3.98 tok/step) |
| Daemon, `dbench.py` decode request | 30.5 / 30.8 tok/s (132–133 ms/step, 4.05 tok/step) | 31.5 / 29.8 tok/s (108–115 ms/step, 3.40 tok/step) |
| Daemon, copy prompt | 54.1 / 57.3 tok/s (144–153 ms/step, 8.2 tok/step) | 69.3 / 70.5 tok/s (121–123 ms/step, 8.5 tok/step) |
| Greedy output, CLI (coding and copy prompts) | | identical (256/256 tokens) |
| `PARITY_LM_TOP5` (m5-pro / forced m3-max) | | unchanged |

The step is 17–20% shorter everywhere. Daemon tokens per second also move with acceptance, because
the daemon prefills with the two-step B=1024 path and lands on the other side of the same
near-ties: with coop on, its coding-prompt text leaves the CLI's at token 74 (with it off, at 126),
and the `dbench.py` request changes at token 81, which costs that request 16% of its accepted
tokens. The daemon's copy-prompt text is the same with coop on and off (it differs from the CLI's
from token 27 either way, which is why the daemon accepts fewer drafts on it).

### Acceptance

With greedy decoding on the coding prompt, 2.6 of 15 drafts are accepted per step (17%), for
3.6 tokens per step. About a third of the steps accept no draft at all. The step costs the same
whatever is accepted, so decode speed is proportional to tokens per step. The README's 90 tok/s at
temperature 0 is quoted with "up to 11.43 tok/step greedy". A copy-heavy prompt (1,092 tokens:
"copy this C++ code exactly") reproduces it on the M5 Pro with the same build and settings:

| Greedy, 256 tokens, CLI | Accepted drafts / step | Tokens / step | Step | Decode |
|---|---|---|---|---|
| Coding prompt ("write a Python function…", 186 tokens) | 2.6 / 15 (17%) | 3.6 | 130 ms | 27.8–28.1 tok/s |
| Copy prompt (1,092 tokens) | 11.7 / 15 (78%); 14 of 21 steps accept all 15 | 12.2 | 135 ms | 90.2 tok/s |

So the gap to the README is the prompt (how predictable the continuation is), not the hardware or
the settings.

The daemon decodes more slowly than the CLI for two reasons, both visible in
`FRANKENSTEIN_DECODE_PROFILE=1` (before split-K, greedy, 256 tokens):

| | Prompt | Tokens / step | Step | Decode |
|---|---|---|---|---|
| CLI | coding prompt | 3.66 | 139.6 ms | 26.1 tok/s |
| Daemon | same prompt | 3.70 | 145.2 ms | 25.5 tok/s |
| Daemon, `bench/dbench.py` request | coding prompt with token 2 replaced | 3.27 | 146.9 ms | 22.3 tok/s |

`dbench.py` changes token 2 of every prompt so that the prefix cache cannot be reused. That changes
the decoded text (it differs from the CLI's after about 75 tokens) and lowers acceptance by 11%.
The rest is a step about 4% slower in the daemon (verify 122–124 ms against 118 ms), with the same
CPU overhead (about 1 ms) and GPU busy 99% of the time. Compare daemon and CLI decode speeds only
on the same prompt.

### Muse decode (B=1)

The Nemotron decode kernels lost 15–25% of the bandwidth because each load instruction covered only
32–64 contiguous bytes of a weight row ("Nemotron decode" below). This section checks every
weight-streaming kernel Muse runs during decode for the same problem: the B=1 GEMVs (Mono route
in the daemon, `--no-dflash` in the CLI), the DFlash-2 drafter (B=16) and the B=16 verify pass.
During decode the ANE only computes the LM head's last 32,768 rows, in parallel with the GPU's
169,280; the ANE and AMX FFN slices engage only for prefill chunks of 320 tokens or more. So the
weight streams below are all GPU work.

**B=1 GEMVs: already at the bound.** `k_muse_fq4_gemv_b1` gives each weight row a whole SIMD
group: 32 lanes × 4 bytes = one full 128-byte line per row per load instruction, plus a broadcast
2-byte scale and offset per 256-weight group. A microbenchmark with weights streamed from a pool
much larger than the SLC:

| Matrix (B=1) | ms | GB/s |
|---|---|---|
| gate / up 19968 × K6656 | 0.238 | 288 |
| down 6656 × K19968 | 0.246 | 279 |
| o_proj 6656 × K4096 | 0.050 | 279 |
| q / gate 4096 × K6656 | 0.054 | 262 |
| k / v 256 × K6656 | 0.0097 | 90 (256 rows: too few to fill the GPU) |
| LM head GPU rows 169280 × K6656 | 1.984 | 293 |

In the engine (`FRANKENSTEIN_DECODE_PROFILE=2`, CLI `--no-dflash`, coding prompt, 127 B=1 passes;
section GB/s include the norms, SwiGLU and dispatch gaps in the section):

| Section, per B=1 pass | ms | Weights | GB/s |
|---|---|---|---|
| q/k/v/gate projections | 7.61 | 1,553 MB | 204 |
| attention core | 1.95 | | |
| o_proj | 4.07 | 731 MB | 180 |
| FFN gate + up | 26.70 | 7,127 MB | 267 |
| FFN down | 14.75 | 3,564 MB | 242 |
| LM head (GPU rows; ANE tail in parallel) | 2.78 | 581 MB | 209 |
| GPU, whole pass | 59.1 | 13.6 GB | 230 |

The GEMVs themselves run at 262–293 GB/s; what the sections lose on top is the small kernels
between them (norms, activations, LM-head bookkeeping) and the small k/v GEMVs. The
line-coalescing fix has nothing to add here.

**B=16 coop GEMMs: not limited by their load pattern.** In `fq4_gemm_b16_coop` the cooperative
tensor layout gives each weight row 4 lanes, so one load instruction covers 64 of a row's 128
bytes at KT 256 (4 lanes × 16 bytes at a 32-byte stride), 64 contiguous bytes at KT 128 and 32 at
KT 64. Three
variants of the same kernel, same grid, separate the load pattern from the rest
(microbenchmark, B=16, ms and GB/s):

| GEMM, plan variant | Stock coop | Same loads, no dequantisation or matmul | Full kernel with line-coalesced addresses |
|---|---|---|---|
| gate / up, 32/256/4 | 0.295 (232) | 0.243 (282) | 0.304 (226) |
| down, 32/256/2 split 2 | 0.319 (215) | 0.246 (279) | 0.331 (207) |
| LM head, 16/256/4 | 2.52 (230) | 2.01 (289) | 2.54 (228) |
| o_proj, 32/128/4 | 0.069 (204) | 0.091 (154) | 0.069 (205) |
| q / gate, 32/64/4 split 4 | 0.071 (198) | 0.063 (224) | 0.071 (199) |

The coop kernels' own loads stream at 279–289 GB/s on the large shapes, and making every load
instruction cover a whole line (the third column: wrong data, right timing) does not make the full
kernel any faster. Their remaining gap to the bound is the dequantisation and cooperative-tensor
fill plus the matmuls themselves (`matmul2d` with two cooperative inputs only allows K = 16 or
32, so there is no deeper matmul to amortise it). Skipping only the dequantisation gives 249 GB/s
on gate/up. The small o_proj and q shapes do no better with whole-line loads either.
The verify pass streams its 13.6 GB at about 170 GB/s including the non-GEMM work:

| Section, per verify (B=16, 52 layers) | ms | GB/s |
|---|---|---|
| q/k/v/gate projections | 10.96 | 142 |
| o_proj | 5.03 | 145 |
| FFN gate + up | 36.26 | 197 |
| FFN down | 19.34 | 184 |
| LM head | 3.34 | 174 |

**The drafter: badly coalesced bf16 projections.** Each of the 5 DFlash-2 layers runs two bf16
"conv kernel" projections (1664 × K6656, 22 MB each) and the candidate selector one more
(256 × K6656) through `k_bf16_gemm`, a prefill-style tiled GEMM: each lane loads single bf16
values (4 lanes × 2 bytes of a row per load instruction), and at B=16 its grid is only M/32
threadgroups walking K with threadgroup barriers on every 32-column tile. It streams at 69 GB/s (12 GB/s for
the selector) and took 3.5 of the drafter's 14 ms.

`k_bf16_gemm_b16_wide` (`MUSE_WIDE_BF16`) gives each 8-row × 8-token output block its own SIMD
group (the two token halves of a row group are separate SIMD groups, so there are twice as many
independent accumulation chains). It loads 128 contiguous bytes of each of 2 rows per load
instruction (16 lanes × 8 bytes, prefetching the next 64-column step; the bf16 tensors are only
8-byte aligned, at 120 mod 128), converts them as `k_bf16_gemm` does (bf16 → f32 → half), stages
them and its 8 X rows in its own threadgroup slice without threadgroup barriers, and runs the
same chain of `simdgroup_multiply_accumulate` per 8×8 output block as `k_bf16_gemm` (X as the left
operand, Wᵀ as the right, 8-column k blocks in increasing order from zero), so its output is
bitwise identical. Microbenchmark, B=16, weights at the checkpoint's alignment:

| Matrix (B=16) | `k_bf16_gemm` | `k_bf16_gemm_b16_wide` |
|---|---|---|
| draft conv projection 1664 × K6656 | 0.322 ms (69 GB/s) | 0.097 ms (228 GB/s) |
| candidate selector 256 × K6656 | 0.292 ms (12 GB/s) | 0.041 ms (83 GB/s) |

With the weights 4 KB-aligned the same kernel reaches 268–272 GB/s (0.082 ms); at the
checkpoint's 120-mod-128 offset every 128-byte window straddles two lines. Shifting the loads onto
line boundaries with a column ring buffer helps only at B ≤ 8; at B=16 it gives 0.093 ms
(238 GB/s), not enough for the extra complexity, so the kernel keeps the simple unaligned windows.

At load the engine runs the new kernel and `k_bf16_gemm` on the real projections (first and last
layer's conv projections and the selector, B = 16, 9 and 5: 15 cases) and requires every output bit
to match; any mismatch keeps the stock kernel. The check takes about 0.2 s.

```
[Muse HW] line-coalesced bf16 draft projections: 15 shape x B cases bit-identical to stock -> ENABLED (198 ms)
[Muse HW] decode plan: B=1 GEMVs stock k_muse_fq4_gemv_b1 (already one 128-byte line per row per load) | B<=16 FQ4 GEMMs GEMV-style tensor-op (coop) | DFlash-2 bf16 draft projections line-coalesced (B<=16)
```

Level-2 profile of the drafter, CLI, coding prompt, 256 tokens (same tokens both ways), ms per
step (GB/s):

| Draft section | `MUSE_WIDE_BF16=0` | `MUSE_WIDE_BF16=1` |
|---|---|---|
| attention, 5 layers | 3.39 (84) | 2.29 (125) |
| FFN, 5 layers | 6.78 (168) | 5.58 (204) |
| LM head + selector | 3.59 (163) | 3.28 (178) |
| Draft (GPU) | 13.96 | 11.36 |
| Step (wall) | 96.6 | 94.5 |

End to end on the same build, `MUSE_WIDE_BF16` off against on (greedy, identical tokens in every
run):

| M5 Pro | Off | On |
|---|---|---|
| CLI decode, coding prompt, 256 tokens (2 runs each) | 36.8, 36.8 tok/s (draft 14.1–14.2 ms/step) | 37.8, 37.8 tok/s (draft 11.6–11.7 ms/step) |
| `bench.py` daemon decode, 256 tokens (2 daemons each) | 46.4, 47.1 tok/s | 49.8, 49.4 tok/s |
| `bench.py` prefill 2K / 6K, medians (2 daemons each) | 444–480 / 428–479 tok/s | 475–482 / 470–485 tok/s |
| `--test-parity` 2K top-5 | 328, 1043, 200023, 200022, 43 | identical, same logits |

The daemon gains more than the CLI (+6% against +2.7%) because its steps on this prompt accept
more drafts (4.6 tokens per step against 3.5), so the drafter is a larger share of each emitted
token. The prefill spread is run-to-run noise (the first daemon of the session was the slow one);
the new kernel never runs in prefill. Greedy token IDs are identical to the unmodified upstream
build with the knob on and off, with the profiler off and at level 2, and in `--no-dflash`;
`--hw-profile m3-max` gives the same token IDs and `--test-parity` top-5 as the upstream build.
In the daemon at level 2 the drafter drops from 14.4 to 11.5 ms per step.

**Summary.** Muse decode on the M5 Pro is not held back by load coalescing: the B=1 GEMVs already
read whole lines and run at 262–293 GB/s, and the B=16 coop GEMMs are limited by dequantisation
and matmul issue rate, not by their 64-byte load windows. The one badly coalesced weight stream was
the drafter's bf16 projections, now 3.3× faster, which takes 2.6 ms (19%) off the drafter and
2–3% off a CLI step. What remains in a step is the B=16 verify (80 ms of 94), at 170–200 GB/s per
section.

## Muse concurrency

The Muse daemon serves up to 4 requests at once (slots). This section is about decoding while 2–4
of them are generating.

### How the daemon scheduled before

Each loop iteration first runs at most one prefill chunk, then one decode round:

- **One decoding slot:** a full DFlash-2 step. The drafter proposes a 16-token block (or the
  prompt-suffix copy drafter proposes a run), one B = 16 target pass verifies it, and the accepted
  rows are injected into the drafter's context. On the M5 Pro this takes about 93 ms (draft 11.4,
  verify 80, inject 1) and emits 4–5 tokens on the coding prompt.
- **Two or more decoding slots:** speculation was dropped. One plain pass took one row per slot,
  so B = N, and each slot got one token per pass. That pass costs 59 ms at B = 1 and about 70 ms at
  B = 2.

So a second request cut aggregate throughput from 48 to 27 tok/s. Each request ran at 14 tok/s,
less than a third of its solo speed. Four requests only got back to 53 tok/s aggregate.

### Fused multi-slot speculation (`MUSE_FUSED_SPEC`)

A B ≤ 16 verify pass costs almost the same whatever B is: the coop GEMMs read every weight once
per pass. The 16 rows can therefore be shared between slots instead of being spent on one slot's
16-token block. With 2–4 decoding slots, one fused step does the following:

1. **Choose a route per slot.** Each slot gets a block of 16 / N rows (2 × 8, 3 × 5, 4 × 4). It
   uses copy drafting (the same rule and `AdaptiveK` estimate as the solo step) or DFlash-2 drafts.
   A slot with no drafts left (its last token) takes one row.
2. **One drafter pass for all DFlash-2 slots.** `dflash2ProposeBlocks` runs the 5 drafter layers
   over N blocks of anchor + masks, each attending to its own slot's drafter KV. The lattice walk
   then runs per block on AMX.
3. **One target pass for all slots.** The rows are contiguous per-slot segments. GEMMs, norms, RoPE
   and the KV writes run once over all rows. Attention runs once per segment, at that slot's positions and
   split count, with the kernel a pass of that many rows would use (tiled from 8 rows).
4. **Accept and commit per slot.** The same `verifyDFlashBlock` / copy-verify code runs on each
   segment's logits (greedy, or exact rejection sampling for temp > 0). Then one drafter-context
   injection covers all rows. Rejected rows sit past each slot's new head and are overwritten
   before they are read.

A fused step takes 95–99 ms for about 15.5 rows. It emits 7–9 tokens on the coding prompt (2–4
requests), against 4–5 for a solo step. While a prefill is pending, the daemon runs 4 fused steps
between prefill chunks (the dense path ran 6 passes). A single decoding slot still takes the solo
step, and more than 4 would fall back to dense passes; the default slot count is 4. Memory doesn't
change: the drafter KV and per-slot state were already allocated for every slot.

Measured on M5 Pro (64 GB, `m5-pro` profile): N simultaneous greedy daemon requests, each a
256-token answer to a variant of the `bench.py` coding prompt. The variants differ in one system
token, so there are no prefix-cache hits. Aggregate tok/s is counted while all N decode. Two
interleaved runs per build, upstream `6e0edb8` against this change:

| Requests | Upstream aggregate (per request) | Fused aggregate (per request) |
|---|---|---|
| 1 | 48.3, 48.4 | 48.0, 48.0 |
| 2 | 27.3, 27.1 (14.0–14.3) | **80.2, 80.1** (38.5–41.1) |
| 3 | 40.5, 39.3 (12.7–13.8) | **90.0, 90.4** (28.2–33.3) |
| 4 | 53.0, 52.3 (12.3–13.5) | **104.8, 105.6** (24.1–29.7) |
| Footprint | 15.9 GB | 15.9 GB |

Re-measured after the review fixes (upstream attention-kernel threshold, prefix-cache margin), two
rounds: 48.2–50.2 / 68.6–80.3 / 87.4–94.4 / 105.9–112.7 tok/s at 1 / 2 / 3 / 4 requests.
Single-request `bench.py` gave 40.3 upstream against 40.4, with prefill unchanged.

On a low-acceptance prompt (a 191-token request for a surreal short story, 10% of solo drafts
accepted), two runs each:

| Requests | Upstream | Fused |
|---|---|---|
| 1 | 25.5, 24.2 | 25.5, 24.6 |
| 2 | 27.3, 26.4 | **54.9, 54.7** |
| 3 | 40.0, 39.2 | **71.5, 71.3** |
| 4 | 52.5, 51.8 | **76.1, 75.7** |

Fused steps beat dense passes on both prompts at every N from 2 to 4. A fused step that accepts
nothing still emits one token per slot, just like a dense pass, so there is no prompt where dense
wins and no gating rule.

Other designs that were measured and not kept (coding prompt):

| Variant | 2 requests | 3 requests | 4 requests |
|---|---|---|---|
| Fused, 16 / N rows per slot (kept) | 80.1–80.3 | 90.0–90.5 | 104.8–106.0 |
| Fused, 6 rows per slot (12-row pass) | 70.6, 70.6 | | |
| Fused, 4 rows per slot | 60.8 | 82.9, 83.1 | (= kept) |
| Round-robin: one solo DFlash-2 step per slot in turn | 38.4 | 40.2 | 38.4 |

Fewer rows don't make the pass meaningfully cheaper, so they only cost accepted tokens.
Round-robin keeps each slot's full 16-token block but pays for a whole 93 ms step per slot.

Single request and prefill (`bench.py --decode-tokens 256`, 2 prompts × 2 reps per daemon,
interleaved upstream / fused / upstream / fused): decode 48.3, 49.4 against 49.5, 48.2 tok/s.
Prefill 2K medians 449, 468 against 469, 458; 6K 440, 461 against 463, 449. These differences are
run-to-run spread, since neither path changed.

### Output under concurrency

Attention keeps upstream's kernel choice: the tiled GQA-16 kernels from 8 rows, the per-token
kernels below. So a single request decodes exactly as on upstream. On the four coding-prompt
variants, the solo token streams are identical to the upstream build.

A slot's rows are verified in a 16-row pass when it decodes alone, but in a 4–8-row segment when
fused. That can change the attention kernel, and with it the last bits of the logits, so a greedy
stream can fork from its solo run at a near-tie. Upstream's dense multi-slot decode already
behaves like this (it runs every slot as one row of a batched pass). Fresh daemon per phase, same
four prompt variants, 256 tokens, first token that differs from the solo run:

| Requests | Upstream | This change |
|---|---|---|
| 2 | 121, — | —, — |
| 4 | 121, —, 127, — | 241, —, 127, — |

An earlier version forced the tiled kernels for every pass of 2 or more rows, solo included, and
matched solo output on short prompts. It was dropped:
- It changed single-request output on `m5-pro`.
- Past 8K tokens it sent short solo copy-draft passes through Quest sparse attention instead of
  exact split-KV.
- It could not hold the guarantee past about 2K tokens anyway. A tiled row's result depends on
  its pair partner and on the split boundaries, and both move with the step's anchor. On a
  4,000-token prompt, A alone and A beside another request first differed at token 48.
  `FRANKENSTEIN_MUSE_TILED_MIN_B=2` reproduces it.

Past 8K tokens, Muse isn't fully run-to-run reproducible. Two upstream runs of a 9,000-token prompt
first differed at tokens 124–238, on all four variants. There were two causes:
- `k_muse_global_block_select` filled the last of its 92 block slots from the blocks tied at the score
  cutoff in the order GPU threads arrived. It now takes the lowest-numbered ones.
- The adaptive controller picks the copy-draft length from measured step times. This remains. In a
  traced pair of runs after the fix, two of the four streams were identical, and in the first that
  was not, the draft length changed (15 against 13 tokens) before any token did.

Checked with the daemon protocol:
- A cancel after 40 tokens while two others continue.
- Staggered arrival: a request every 30 tokens, the last a 2K-token prompt that prefills while
  three slots decode.
- An early finish: a 32-token request beside two 256-token ones.
- Temp 0.8 with 3 requests: coherent, distinct streams.

All of these finished correctly.

The prefix-cache "live head" check also keeps a block-size margin now. A speculative step writes up
to 16 rows past the head, rejected drafts included, and those overwrite the sliding-window ring
entries just behind the reusable window. Solo steps always did this to the target ring. Fused
steps now also write every row into the drafter's ring.

### Knobs and debug switches

| Variable | Effect |
|---|---|
| `FRANKENSTEIN_MUSE_FUSED_SPEC=0/1` | profile knob: dense passes (upstream) or fused speculation with 2–4 decoding slots |
| `FRANKENSTEIN_MUSE_FUSED_BLOCK=n` | debug: cap the rows per slot in a fused step at n (default 16 / N) |
| `FRANKENSTEIN_MUSE_TILED_MIN_B=n` | debug: smallest pass or segment that uses the tiled attention kernels (default 8, as upstream) |
| `FRANKENSTEIN_MUSE_ROUTE_TRACE=1` | debug: one stderr line per decode step and slot (route, K, accepted, rows) |

With `FRANKENSTEIN_DECODE_PROFILE=1` the daemon logs `[Muse Fused] N steps: rows, tok emitted,
ms per step` every 64 fused steps.

`m5-pro` turns the knob on. `m3-max` keeps the dense passes: its B = 16 verify uses different
GEMM kernels and was not measured here. To try it there, set `FRANKENSTEIN_MUSE_FUSED_SPEC=1` and
compare aggregate throughput with 2–4 concurrent requests.

## Shared system prompts across requests

Agents of one client usually send the same system prompt (instructions and tool definitions) with
different tasks. The daemons keep the state at the end of that prompt and start other requests from it.

- **Qwen4** could only reuse the whole saved state of an idle slot, so a second agent prefilled the
  system prompt again. It now keeps up to two system-prompt snapshots of 512 to 32,768 tokens
  (recurrent state plus a copy of the KV rows and QSA index), and can also copy a snapshot of a slot
  that is still busy. `FRANKENSTEIN_QWEN_SHARED_PREFIX=0` turns the reuse off.
- **Muse and Nemotron** already had one snapshot each, of up to 16,384 tokens.
- **All three:** agents started together were admitted before the first of them had captured the
  snapshot, and each prefilled everything. Queued requests now pick it up as soon as it exists.

Time to first token on M5 Pro, one run each, upstream `e2dac70` against this change. System prompt
plus a one-line task, fresh daemon:

| Case | Engine | Prompt | Before | After |
|---|---|---|---|---|
| Second agent, after the first finished | Qwen4 | 8,014 | 10.03 s | **0.17 s** |
| | Qwen4 | 20,342 | 26.26 s | **0.16 s** |
| Three more at once, slowest | Qwen4 | 8,014 | 30.93 s | **0.70 s** |
| | Qwen4 | 20,342 | 79.51 s | **0.71 s** |
| Four at once with nothing cached, slowest | Qwen4 | 8,014 | 41.55 s | **11.02 s** |
| | Muse | 7,990 | 78.31 s | **18.77 s** |
| | Nemotron | 7,987 | 45.57 s | **12.05 s** |

The first agent still pays the full prefill. The Qwen4 footprint goes from 26.5 to 26.6 GB with an 8K
system prompt and to 26.7 GB with a 20K one.

`tests/test_shared_prefix.py` compares requests that start from copied state with cold runs. Qwen4 is
identical token by token (Q4 and FP16 KV, draft length pinned), including after a cancel during the
shared prefill and after eviction. On Nemotron a request restored from the snapshot can leave the cold
stream at a near-tie; upstream's restore does the same at the same token. On Muse the draft length
depends on measured step times. For those two, the test checks that attaching while queued gives the
same tokens as restoring at admission.

## Nemotron decode: where a speculative step goes

Nemotron Cascade-3 (52 layers: 23 Mamba-2, 23 MoE with 128 experts and top-6, 6 attention) decodes
with EAGLE-3 and n-gram drafts. One speculative step drafts K tokens and verifies them in one B = K + 1
forward pass, usually B = 2–5 and at most B = 8. The weights are oQ4e: 8-bit affine for the dense
matrices (Mamba in/out projections, shared expert, attention, LM head), 4-bit affine for the routed
experts, bf16 scale and bias per 64 weights.

### Profiling a decode step

`FRANKENSTEIN_DECODE_PROFILE=1` (CLI or daemon) prints a breakdown to stderr when a CLI decode or a
daemon request finishes. It is off by default; when off, each hook is one branch and the command
buffers are unchanged.

- Level 1: GPU time of every command buffer, bucketed as B=1 decode passes, draft passes and verify
  passes by B (2..8), plus CPU encode time, commit-to-GPU-start and GPU-end-to-wake latency, and step
  wall time.
- Level 2: adds GPU timestamps at compute-encoder boundaries. Each decode-shaped pass is split into
  one encoder per section (Mamba in_proj / conv / scan / gated norm / out_proj, MoE router + shared
  expert, routed experts, attention q/k/v / core / o_proj, LM head). Weight bytes per section give
  GB/s; for the routed experts the pass records each layer's expert IDs and counts the distinct
  experts actually read.

`FRANKENSTEIN_NEM_FORCE_SPEC=1` (CLI only) is a test hook: it takes the speculative step whenever the
draft head can run, instead of letting measured step times choose between B=1 and speculative steps.
With it, and `--sync-ane` so prefill does not depend on how many ANE models finished loading, greedy
output is the same from run to run, which is what kernel A/B checks need. Without it the CLI output
can change between runs of the same build.

### Breakdown on M5 Pro, stock kernels

Level 2, ms per forward pass (GB/s of weight streaming). B=1: 300-token greedy story prompt without
drafting. B=3 and B=8: the 1,567-token refactoring prompt, greedy, forced speculation, 130 and 10
passes. Same token stream in both columns of every later comparison.

| Section | B=1 | B=3 | B=8 |
|---|---|---|---|
| GPU, whole pass | 15.2 | 21.1 | 33.0 |
| Mamba in_proj (23 layers, 677 MB) | 3.23 (210) | 3.44 (197) | 4.29 (158) |
| Mamba conv + scan + gated norm | 0.43 | 0.53 | 0.84 |
| Mamba out_proj (269 MB) | 1.41 (191) | 1.58 (171) | 1.62 (166) |
| MoE router + shared expert (519 MB) | 2.65 (196) | 2.85 (182) | 3.57 (146) |
| MoE routed experts (distinct experts read) | 3.77 (775 MB, 205) | 8.88 (1,850 MB, 208) | 18.08 (3,919 MB, 217) |
| Attention q/k/v + o_proj (149 MB) | 0.79 (188) | 0.87 (172) | 1.02 (146) |
| Attention KV write + core | 0.19 | 0.53 | 0.99 |
| LM head (374 MB) | 1.57 (238) | 1.69 (221) | 1.91 (196) |
| Norms, embedding, argmax | 0.35 | 0.36 | 0.37 |

The draft pass (EAGLE-3 head, 4-bit) takes 1.6–1.7 ms of GPU time. CPU encode is 0.6–0.7 ms per
pass, submit and wake-up about 0.1 ms each, and the ANE is not used in decode (only in prefill).

What the verify pass costs over a B=1 pass is almost all routed-expert bytes: at B=3 the dedup
kernels read 2.4 times as many distinct experts (1,850 against 775 MB), which is 5.1 of the extra
5.8 ms, at the same ~205–215 GB/s. The dense matrices cost the same at B ≤ 4 as at B=1 and only slow
down at B = 6–8 (in_proj +1.1 ms at B=8). So the verify step is bandwidth-bound, and the lever is
how fast weights stream, not arithmetic: every weight-streaming section ran at 150–240 GB/s.

### Why the kernels stream at ~200 GB/s

The stock GEMVs give each weight row 8 lanes, and each lane loads 4–8 bytes per group, so one SIMD
group load instruction touches 32–64 contiguous bytes of a row. A microbenchmark (weights streamed
from a pool much larger than the SLC; B=1, Mamba in_proj shape 10304 × 2688, 8-bit) shows that what
matters is how many contiguous bytes of one row a load instruction covers, not how wide each lane's
load is:

| Lanes per row × bytes per lane | Contiguous bytes per row per load | GB/s |
|---|---|---|
| stock `gemv_4row` | 32–64 | 200–216 |
| 4 × 16, 8 × 8, 16 × 4 | 64 | 217–225 |
| 8 × 16, 16 × 8, 32 × 4 | 128 | 270–274 |
| 16 × 16, 32 × 8 | 256 | 284–285 |
| 32 × 16 | 512 | 291 |

The same holds for the other shapes (q_proj 196 → 252 GB/s, LM head 229 → 281 GB/s). Simply giving
a row 16 or 32 lanes, however, changes the per-lane partial sums and the reduction tree, which
changes the FP32 rounding of most outputs (by up to a few ulp) and would flip near-tie tokens.

### Line-coalesced kernels (`NEM_WIDE_GEMV`, `NEM_WIDE_MOE`)

These kernels in `nemotron_kernels.metal` load whole 128-byte lines and then move the words across
lanes, so that every lane still computes exactly what stock lane L computes: the same per-group
terms, added in the same order, reduced by the same `sub8_sum` tree. Their outputs are bitwise
equal to the stock kernels, so greedy output does not change.

- `k_nem_w8_seg16_b{1..3}` (8-bit dense, B = 1–3): 16 lanes per row. Lanes 0–7 load group g and lanes
  8–15 group g+1 (8 bytes each, one 128-byte line); one `simd_shuffle_down(8)` gives lanes 0–7 the
  g+1 words.
- `k_nem_w8_quad_b{1..8}` (8-bit dense, B = 4–8): 4 rows per SIMD group and every lane does
  arithmetic. Each lane loads 16 bytes of its row's 128-byte line, and two index shuffles hand each
  lane its stock-lane words for groups g and g+1.
- `k_nem_moe_{fc1,fc2}_{decode,verify}_w4q` (4-bit routed experts; drop-ins for
  `fc1_decode_fast` / `fc2_decode_split` at B=1 and the dedup `fc1_verify` / `fc2_verify` at B = 2–8,
  same grids, 128 threads): a SIMD group owns 4 rows. Lane (q, L) loads row i's word of group 4s+q,
  so each load instruction covers 128 bytes of one row, and a 4 × 4 transpose across the lane
  quarters (three `simd_shuffle_xor`) gives lane (q, L) row q's words of groups 4s..4s+3.

Two cases keep the stock kernel. For M ≥ 8192 (Mamba in_proj, LM head) at B ≥ 6, the stock NR=2
kernels `gemv2_b6..8` round differently from every other GEMV path (up to a few ulp, on a third of
the outputs of in_proj at B=6), so seg16 and quad cannot reproduce them bit for bit; the opt-in
`NEM_WIDE_LARGE_B` kernels below do. Weights must be 4-byte aligned for the 8-bit kernels
(all of this checkpoint's are) and 2-byte aligned for the routed experts, which some shards place at
2 mod 4: 4-byte loads at such addresses return wrong data on the GPU, so the expert kernels load
pairs of `ushort`.

At startup, after the weights and the EAGLE-3 head are loaded, the engine runs every planned dense
kernel and B (1–8) against the stock kernel on real weights of each shape (Mamba, shared expert,
attention, LM head, the EAGLE-3 head's 8-bit matrices; 58–66 cases) and the routed-expert kernels on
layer 1's experts (B=1 decode, B = 2–8 verify with tile counts 1 to B; 16 cases), and requires bitwise
equality. A mismatch disables that kernel family for the whole run. The check takes 0.45–0.7 s.

```
[Nemotron HW] wide GEMV self-test: 66 shape x B cases bit-identical to stock
[Nemotron HW] wide MoE self-test: 16 kernel x B cases bit-identical to stock
[Nemotron HW] wide-kernel self-test took 457 ms
[Nemotron HW] decode plan: 8-bit dense GEMV line-coalesced (seg16 B=1-3, quad B=4-8; M>=8192 stock at B>=6) | 4-bit routed experts line-coalesced (decode B=1, verify B=2-8) | tensor ops: none used (hw has them)
```

Microbenchmark, weights streamed from DRAM, ms (GB/s):

| Matrix | B | Stock | Line-coalesced |
|---|---|---|---|
| Mamba in_proj 10304 × 2688 | 1 / 3 / 5 | 0.137 (215) / 0.145 (204) / 0.148 (199) | 0.109 (271) / 0.114 (258) / 0.124 (238) |
| Mamba out_proj 2688 × 4096 | 1 / 3 / 5 / 8 | 0.063 (187) / 0.063 (185) / 0.064 (184) / 0.065 (181) | 0.048 (245) / 0.054 (219) / 0.056 (208) / 0.064 (184) |
| Shared expert up 3712 × 2688 | 1 | 0.051 (206) | 0.043 (248) |
| attention k/v 512 × 2688 | 1 / 3 | 0.0150 (49) / 0.0155 (47) | 0.0089 (82) / 0.0132 (55) |
| LM head 131072 × 2688 | 1 / 3 / 5 | 1.632 (229) / 1.642 (228) / 1.670 (224) | 1.330 (281) / 1.365 (274) / 1.388 (270) |
| 4-bit expert rows, 16 × (1856 × 2688) | 1 / 3 | 0.196 (229) / 0.212 (212) | 0.158 (283) / 0.173 (259) |

The last row is 16 experts' fc1 rows laid out back to back, the shape of the B=1 routed-expert
dispatch. At B=8 (each expert seeing several tokens) the 4-bit kernels are compute-bound and both
reach only 100–134 GB/s. For M ≥ 8192 at B = 6–8 the quad kernel would be much faster than the
stock NR=2 kernel (LM head at B=7: 2.48 → 1.53 ms; in_proj at B=7: 0.27 → 0.14 ms), but its sums
differ from it in the last bit on many rows, so it is not used there. See "Large matrices at B = 6–8"
below for rounding-compatible kernels.

### Result: the same token stream, before and after

Level 2, same prompts and runs as the breakdown above (knobs off against on, identical output), ms
per pass (GB/s):

| Section | B=1 off → on | B=3 off → on | B=8 off → on |
|---|---|---|---|
| GPU, whole pass | 15.22 → 13.24 | 21.06 → 17.93 | 32.97 → 29.52 |
| Mamba in_proj | 3.23 → 2.68 (253) | 3.44 → 2.76 (245) | 4.29 → 4.29 (stock) |
| Mamba out_proj | 1.41 → 1.21 (223) | 1.58 → 1.30 (207) | 1.62 → 1.57 |
| MoE router + shared expert | 2.65 → 2.34 (222) | 2.85 → 2.68 | 3.57 → 3.50 |
| MoE routed experts | 3.77 → 3.09 (251) | 8.88 → 7.25 (255) | 18.08 → 14.80 (265) |
| Attention q/k/v + o_proj | 0.79 → 0.70 | 0.87 → 0.74 | 1.02 → 0.97 |
| LM head | 1.57 → 1.39 (270) | 1.69 → 1.42 (263) | 1.91 → 1.91 (stock) |
| Step wall time (B=1 / speculative) | 16.0 → 14.1 | 24.5 → 21.3 | |

B=1 passes are 13% shorter and B=3 verify passes 15% shorter. The verify pass is still mostly
routed-expert bytes (7.2 of 17.9 ms at B=3), now at 255 GB/s of the ~290 GB/s the machine sustains.

### Metal 4 tensor ops: not used for Nemotron

Muse's GEMV-style tensor-op kernel (`fq4_gemm_b16_coop`, `matmul2d` on cooperative tensors) is the
fastest tensor-op design found on this machine. Run on Nemotron-like shapes at B = 2–16 (4-bit FQ4
weights), it reaches:

| Shape | Tensor-op coop, B = 2–16, GB/s | Line-coalesced SIMT, B = 1–5, GB/s |
|---|---|---|
| in_proj-like (10304 rows) | 193–209 | 238–271 |
| LM head-like (131072 rows) | 211–263 | 270–281 |
| out_proj-like (2688 rows) | 103–191 | 208–245 |

It does not beat the exact SIMT kernels at any B up to 5. Nemotron's verify passes are B = 2–5 almost
always, the routed experts (the largest section) see 1–3 tokens per expert even at B=8, and
everything is bandwidth-bound, so tensor ops have nothing to gain where it matters. They would also
change numerics: `matmul2d` needs half operands, and the dequantised 8-bit affine weights (an 8-bit
code times a bf16 scale plus a bf16 bias, exact in FP32) would be rounded to 11 significant bits, so
near-tie tokens would flip. The one place they could have helped is in_proj and the LM head at
B = 6–8 (stock 150–200 GB/s), at the cost of bit-identical output; `NEM_WIDE_LARGE_B` now covers
those cases exactly. So
there is no Nemotron tensor-op metallib, and the READY packet keeps `"tensor_ops":false`, which is
now what the engine does.

### End-to-end

M5 Pro 64 GB, `m5-pro` profile, upstream build (ec2bc61) against this one, same prompts, idle GPU,
runs serialised under one lock. tok/s, mean of 2 runs.

CLI (`run.sh nemotron`, default adaptive drafting; temp 0 unless noted):

| Run | Before | After | Verify ms/step before → after |
|---|---|---|---|
| B=1 decode, no drafting (story, 300 tokens) | 67.6 | 79.6 (+18%) | |
| Refactor prompt, temp 0 (400 tokens) | 97.9 | 98.1 * | 21.9 → 18.7 |
| Refactor prompt, temp 1 | 66.6 | 82.2 * | 19.3 → 17.1 |
| Math, temp 0 | 94.1 | 106.0 (+13%) | 21.4 → 18.8 |
| Story, temp 0 | 68.6 | 78.6 (+15%) | 18.7 → 16.1 |
| 5K-token context, decode | 64.8 | 75.2 (+16%) | 19.9 → 16.8 |
| 16K-token context, decode (64 tokens) | 65.6 | 76.6 (+17%) | 21.5 → 18.3 |

\* Without `FRANKENSTEIN_NEM_FORCE_SPEC`, the CLI picks B=1 or speculative steps from measured step
times, and prefill output depends on how many ANE models finished loading in the background, so a
run's token stream (and draft acceptance) can differ between builds and between runs. The refactor
runs above accepted 2.02 instead of 2.32 tokens per step after the change for that reason. With
forced speculation and `--sync-ane`, which fix the token stream, the refactor prompt goes from 85.7
to 99.1 tok/s (temp 0) and 78.5 to 90.7 (temp 1), math from 94.3 to 105.6, story from 67.0 to 76.5
and the 5K context from 60.7 to 70.2, about +15% each.

Daemon (`scripts/bench.py --model nemotron --long 16k --decode-tokens 256`, 2 runs each):

| | Before | After |
|---|---|---|
| Prefill, 2K tokens | 775 | 776 |
| Prefill, 16K tokens | 713 | 713 |
| Decode (256 tokens, greedy) | 86.9 | 98.5 (+13%) |

Prefill does not use these kernels and is unchanged. The startup self-test adds 0.45–0.7 s to model
load.

### Correctness

The kernels are bit-identical to the stock ones, so the greedy token stream is the same, which was
checked on the generated token IDs:

- Every CLI suite prompt (refactor temp 0 and temp 1, math, story, 5K context) with forced
  speculation and `--sync-ane`: knobs off and on give identical IDs. Off against off is also
  identical, so the comparison is meaningful. The same holds at `--eagle-k 7` (B=8 verify passes),
  and with the profiler on.
- B=1 decode (no drafting): identical to the upstream build.
- `--hw-profile m3-max` (knobs off): byte-identical token IDs to the upstream build for B=1 and the
  refactor prompt, and its decode plan line reads stock kernels.

### Large matrices at B = 6–8 (`NEM_WIDE_LARGE_B`)

Profile knob, on for `m5-pro` and off for `m3-max` and derived profiles (env
`FRANKENSTEIN_NEM_WIDE_LARGE_B=0|1`), forced off when `NEM_WIDE_GEMV` is off. It moves Mamba in_proj (10304 rows) and the LM head (131072 rows) at
B = 6–8 from the stock NR=2 kernels to `k_nem_w8_quadx_b{6,7,8}`.

**Why the stock kernels round differently.** Emulating the stock outputs on the CPU shows that every
8-bit GEMV path computes the same per-lane terms, two dots per 64-weight group, `d0 = dot(w[0..3],
x[0..3])` and `d1 = dot(w[4..7], x[4..7])`, each an fma chain over x, y, z, w; they differ only in how
the two dots go into the accumulator. All other paths add `(acc + d0) + d1`. In `gemv2_b6..8` the
compiler, under fast math and with 12–16 accumulators per lane, adds `acc + (d0 + d1)` for some tokens:
tokens 0 and 3 at B=6, every token at B=7, tokens 0 and 4 at B=8. The rest is identical, including the
`sub8_sum` reduction. (The same register pressure makes those kernels slow, 110–160 GB/s.)

**quadx** keeps the quad layout (whole 128-byte lines per load) and writes the dots and that per-token
order out explicitly, with `#pragma clang fp reassociate(off)` on those statements, so its outputs are
bitwise equal to `gemv2_b6..8`. Without the pragma the compiler rewrites `acc + (d0 + d1)` to
`(acc + d0) + d1` and the outputs match quad instead. It also reads each token's 8 halves of a group
with one 16-byte load instead of two 8-byte loads; at B = 6–8 these kernels are issue-bound, and that
is 5–12% faster.

Microbenchmark, weights streamed from DRAM, ms (bit-identical to stock in every case):

| Matrix | B=6 stock → quadx | B=7 | B=8 |
|---|---|---|---|
| Mamba in_proj 10304 × 2688 | 0.186 → 0.117 | 0.264 → 0.124 | 0.187 → 0.131 |
| LM head 131072 × 2688 | 1.86 → 1.35 | 2.47 → 1.46 | 1.95 → 1.61 |

At load the engine compares quadx with the stock kernels on real weights (in_proj, LM head; B = 6–8;
FP32 outputs). Bit-identical results are logged as such. Because the order reproduced here is
what this Metal compiler chose for the stock kernels, a different toolchain may differ; then every
output must be within a relative error of 1e-4 (|quadx − stock| / max(|stock|, RMS of that token's
outputs); reordering gives ~1e-6, a broken kernel ~1) or the knob is turned off, and the plan line
says "NOT bit-identical" with the measured error:

```
[Nemotron HW] NEM_WIDE_LARGE_B self-test: 6 shape x B cases bit-identical to stock (16 ms)
[Nemotron HW] decode plan: 8-bit dense GEMV line-coalesced (seg16 B=1-3, quad B=4-8; M>=8192 at B>=6 quadx, bit-identical) | ...
```

**Per pass.** Level 2, refactor prompt, forced speculation, `--eagle-k 7` (164 B=8 passes), ms:
in_proj 4.28 → 3.30, LM head 1.89 → 1.56, whole B=8 pass 28.56 → 27.22. Over the suite below the
saving is 1.2–1.4 ms per B=8 pass, 1.1–1.7 ms per B=6 pass and 3.7–3.9 ms per B=7 pass (the slowest
stock kernel).

**End to end.** M5 Pro, `m5-pro` profile, knob off against on, temp 0, 400 tokens, `--sync-ane`,
forced speculation (`FRANKENSTEIN_NEM_FORCE_SPEC=1`, so both arms produce the same token stream), mean
of 2 runs, tok/s:

| Prompt | `--eagle-k 7` (B=8 almost every step) | default K: B ≥ 6 passes / steps | default K |
|---|---|---|---|
| refactor (1,567 tokens) | 71.0 → 74.1 (+4.2%) | 14 / 199 | 99.7 → 100.3 (+0.7%) |
| math | 85.3 → 88.9 (+4.2%) | 18 / 184 | 105.4 → 106.2 (+0.8%) |
| story | 45.2 → 47.1 (+4.1%) | 1 / 293 | 76.9 → 77.0 |
| 2K context | 45.6 → 47.5 (+4.3%) | 3 / 277 | 78.4 → 78.2 |
| 5K context | 43.0 → 44.7 (+4.0%) | 7 / 298 | 72.1 → 72.0 |
| 16K context | 41.1 → 42.8 (+4.3%) | 9 / 288 | 72.7 → 72.8 |

Token IDs were identical with the knob off and on in all 24 runs.

How often B = 6–8 happens in normal use (CLI, adaptive drafting, no forced speculation, 4 runs per
prompt): only n-gram drafts reach K = 5–7, since EAGLE-3's adaptive K stays at 1–3. B ≥ 6 was 7.6% of
verify passes on the refactor prompt, 8.9% on math, 1.2–1.3% on the 2K and 5K contexts, 6.1% on the
16K context (1.6% of all passes, most of its steps are B=1) and 0 on the story. Decode speed in that
mode: refactor 98.7 → 99.3, math 105.7 → 106.4, 16K context 72.3 → 73.6 tok/s, the others within
±0.5% (run-to-run noise in this mode is larger than that).

**What a non-exact kernel would have done.** To see how much the bit-exactness matters, the same suite
was run with plain quad in place of quadx (a local build, not committed; its self-test reports `NOT
bit-identical: max rel err 1.4e-06`, 44.5% of the large-matrix outputs differ by a few ulp), compared
with stock, greedy, with `FRANKENSTEIN_NEM_TRACE_TOP2` giving the stock run's top-2 logits at the point
where the outputs part:

| Prompt | K | First differing token | Same of first 400 | Stock top-2 gap there (logits) | Stock vs B=1 decode, first difference |
|---|---|---|---|---|---|
| refactor | 7 | 30 | 35 | 0.004 | 30 |
| refactor | default | none | 400 | | none |
| math | 7 | 90 | 103 | 0.013 | 199 |
| math | default | none | 400 | | 90 |
| story | 7 | 128 | 132 | 0.050 | 109 |
| story | default | 128 | 130 | 0.084 | 109 |
| 2K context | 7 | 15 | 43 | 0.093 | 15 |
| 2K context | default | 283 | 283 | 0.230 | 229 |
| 5K context | 7 | 45 | 48 | 0.012 | 45 |
| 5K context | default | 41 | 42 | 0.129 | 41 |
| 16K context | 7 | 305 | 306 | 0.351 | 14 |
| 16K context | default | 197 | 197 | 0.196 | 14 |

- Every flip was at a near-tie: a stock top-2 gap of 0.004–0.35 logits, where the median gap over all
  tokens is 3.4–13.8 and only 1–7 of the 400 tokens per run have a gap under 0.05. After the first
  different token the texts continue independently (the "same of first 400" column counts positional
  matches, so it collapses after a divergence), but both read fine: different word choices ("tempfile"
  imported or not, "($D$): 405 km" against ": $D = 405$ km", "of ships that passed" against "in a steady,
  disciplined hand"), same structure, no garbage.
- Rounding changes in B = 6–8 passes also shift the Mamba state and KV the pass writes, so a later
  B = 2–3 pass can flip (the default-K story, 2K, 5K and 16K rows).
- Greedy verification accepts a draft only if it equals the target's argmax for that row, and every
  emitted token is a target argmax (accepted draft or bonus). A different rounding therefore cannot
  make the engine accept a "wrong" draft: it can only change which of two near-tied tokens is the
  argmax, and acceptance follows from that. Output changes are near-tie flips, not acceptance errors.
- The stock engine already has this property: its greedy output depends on the drafting
  configuration, because the same position computed at B=1 and at B = 6–8 rounds differently (last
  column: stock at `--eagle-k 7` or default K against stock B=1 decode parts within 14–229 tokens on
  most prompts).

**`m5-pro`: on.** On this toolchain quadx is bit-identical to the stock kernels, so
it changes nothing but speed, which is the same standard `NEM_WIDE_GEMV` was enabled under, and the
startup check keeps that honest (on a toolchain where it stops being exact the knob still only runs
within 1e-4 and the plan line says so; set the knob off if exact output across builds matters more
than ~1 ms per B = 6–8 pass). The gain is small in normal use (+0.5–1.7% on the copy-heavy, math and
long-context prompts, nothing on prose) and +4% when every step verifies 8 tokens.

Not changed: at B = 8 the routed-expert kernels run at 262–265 GB/s inside a real verify pass (each
distinct expert sees 1–2 tokens on average), close to the ~290 GB/s the machine sustains, so there is
little left there. The 100–134 GB/s figure above is a microbenchmark with several tokens per expert.
The mid-sized dense matrices at B = 6–8 (shared expert, out_proj, attention; about 6 ms of a B=8 pass)
are issue-bound in quad as well; the 16-byte x load changed quad by −4% to +7% on the shared-expert shape and
was not carried over.

## Qwen4 decode: where a speculative step goes

Qwen4 decodes with its MTP head: the CLI drafts a fixed K = 3 tokens (`QWEN_MTP_K`) and verifies
them in one B = 4 forward pass; the daemon's adaptive controller picks the route and K from measured
step times, which in practice is also mostly B = 4. The dense matrices (DeltaNet and QSA projections,
PLE) are MXFP4, the hyper-connection mixers are re-quantized to Q8 at load, the LM head to Q4
(`--fast-q4`), and the routed experts are MXFP4.

### Profiling a decode step

`FRANKENSTEIN_DECODE_PROFILE=1|2` works as for Nemotron (CLI and daemon; one branch per hook when
off). Level 1 times every MTP draft pass and every forward pass by B, with CPU encode, submit and
wake-up. Level 2 splits each decode-shaped forward pass into one encoder per section (HC norm / down
/ up, PLE, DeltaNet projections / recurrent step / out_proj, QSA projections / attention / o_proj,
router, MoE gate+up, MoE down, LM head) and prints MB and GB/s per section; the MoE sections count the
distinct experts each layer actually read. Level 2 adds encoder breaks, so its totals run about 2 ms
slow.

`FRANKENSTEIN_QWEN_FORCE_K=k` (daemon) makes the adaptive controller always draft k tokens, so a
before/after comparison runs the same verify batch sizes.

### Breakdown on M5 Pro, stock kernels

Level 2, 60-token prompt, 256 greedy tokens, 86 B = 4 verify passes (21.2 distinct experts per
layer). ms per pass (GB/s of weight streaming):

| Section | Stock | `QWEN_ALU_GEMV` |
|---|---|---|
| GPU, whole pass (level 2) | 21.3 | 19.1 |
| GPU, whole pass (level 1, no section breaks) | 18.7 | 16.6 |
| HC norm (81×) | 0.47 | 0.48 |
| HC down + inject, Q8 (186 MB) | 1.08 (171) | 1.08 (172) |
| HC up + mix, Q8 (181 MB) | 1.08 (166) | 1.09 (166) |
| DeltaNet qkv/z/a/b, MXFP4 (405 MB) | 3.19 (127) | 2.18 (186) |
| DeltaNet recurrent step | 1.04 | 1.01 |
| DeltaNet out_proj + HC inject (134 MB) | 1.22 (110) | 1.16 (115) |
| QSA q/k/v/idx (107 MB) | 0.85 (126) | 0.50 (216) |
| QSA attention | 0.31 | 0.31 |
| QSA o_proj + HC inject (45 MB) | 0.40 (111) | 0.41 (110) |
| MoE router + dedup (42 MB) | 0.62 (68) | 0.63 (67) |
| MoE gate+up (943 MB) | 4.54 (208) | 4.55 (208) |
| MoE down (472 MB) | 2.54 (186) | 2.56 (185) |
| LM head, Q4 (286 MB) | 1.70 (168) | 0.97 (295) |

The MTP draft pass takes 2.4 ms (bf16 MTP layer plus a 49K-row Q4 shortlist head); encode, submit
and wake-up add about 0.5 ms to a 21.6 ms step. So the step is GPU-bound, and every weight-streaming section ran well under the
~290 GB/s the M5 Pro reaches.

### Why the dense GEMVs streamed at 110–170 GB/s

Not because of coalescing: the stock `k_mxfp4_gemv_b` gives each row a SIMD group whose 32 lanes
load consecutive 16-byte blocks, so one load instruction already covers 512 contiguous bytes. What
limits it is the dequantization: every weight byte goes through the 256-entry RG16F lookup texture
(16 texture reads per 32 weights), and each row re-reads its 256 bytes of activations per block. A
microbenchmark with weights streamed from a 1.2 GB pool, outputs bit-compared to the stock kernel
(the ALU kernels run at the same speed with the weights mmapped from the safetensors file; the stock
one is 5% slower there):

| Shape (rows × K) | Stock | 4 rows/SG, texture decode | 4 rows/SG, ALU decode, B=4 | same, B=1 kernel |
|---|---|---|---|---|
| 8192 × 2048 (DeltaNet qkv, QSA q) | 133 | 126 | 236 | 252 |
| 4096 × 2048 (DeltaNet z) | 127 | | 189 | 210 |
| 2048 × 4096 (out_proj, o_proj) | 125 | | 171 | 191 |
| 640 × 2048 (QSA idx) | 94 | | 85 | 94 |
| 248,320 × 2048 Q4 (LM head) | 151 | | 282–290 | 297 |

More rows per SIMD group with the texture decode do not help (126), so the texture units are the
limit; decoding the nibbles with ALU ops does. Eight rows per SIMD group (204–223), a sign/exponent
bit-trick decode (185) and a threadgroup-memory table (231) were no better than 4 rows with a
16-entry constant table.

### ALU-dequant kernels (`QWEN_ALU_GEMV`)

`k_mxfp4_gemv_b_r4_b{1,2,4}`, `k_mxfp4_gemv_hc_inject_b_r4_*`, `k_mxfp4_gemv_conv_silu_b_r4_*` and
`k_q4_gemv_b_r4_*` in `qwen4_kernels.metal` replace the stock B ≤ 4 kernels at every dispatch site
(decode, MTP verify and draft refresh, multi-slot decode, the `--profile` microbenchmark). Each SIMD
group computes 4 rows, so one load of a 32-weight activation block serves 4 weight rows; nibbles are
decoded to the same half values the texture holds; the B = 1 and B = 2 variants carry only the half /
half2 lanes they need (B = 3 uses the B = 4 kernel). Each lane still visits the same blocks of a row in
the same order, with the same half fma chain, float accumulation and `simd_sum`, so the outputs are
bitwise identical to the stock kernels.

At load the engine runs every kernel × B = 1..4 on this model's real weights (DeltaNet and QSA
projections, PLE, conv state with and without per-token state writes, HC inject, both LM heads)
against the stock kernel and compares the outputs bit for bit; any difference disables the family
for the run. This takes about 40 ms. The log shows the result and the plan:

    [Qwen4 HW] ALU GEMV self-test: 56 kernel x B cases bit-identical to stock (36 ms)
    [Qwen4 HW] decode plan: 4-bit dense GEMVs + LM head ALU-dequant 4-row (B=1..4) | MoE experts, HC mixers, router: stock

B = 5..8 (`forwardBatchSpec8`, the daemon's copy route) keeps the stock `*_b16` kernels; it ran for
1–2 steps per 256-token daemon request.

Not changed, after trying:

- MoE gate+up and down (`k_moe_*_dedup`, realistic expert overlap): the stock kernels stream at
  210–290 GB/s in isolation (185–210 GB/s in the pass). ALU decode (float bit-trick for single-token
  experts, constant table for multi-token ones) and 2 or 4 rows per SIMD group were all slower
  (107–250 GB/s).
- HC down / up (Q8, 2.2 MB per call, 81 calls each): ~200 GB/s in isolation already; 2–8 rows per
  threadgroup or 2–8 columns per SIMD group sharing the activation loads gave no gain (each call is
  about 11 µs, mostly launch and tail).
- out_proj / o_proj (2048 × 4096 + HC inject) gain 37–53 % in isolation but almost nothing in the pass
  (1.22 → 1.16 ms for 30 calls). Weight placement is not the cause (mmapped and Metal-allocated weights
  stream alike), so this is left open.

### End-to-end

M5 Pro 64 GB, `m5-pro` profile, upstream f5148d5 against this build, runs serialized under one lock.

| Run | Before | `QWEN_ALU_GEMV=0` | After |
|---|---|---|---|
| CLI, 60-token prompt, 256 tokens, MTP K=3: tok/s | 135.7 | 133.5 | 146.3 (+8–10%) |
| CLI, same: verify ms per step | 18.68 | 18.71 | 16.52 |
| CLI, 2,055-token prompt, 256 tokens: tok/s (same token stream) | 107.6 | 107.6–107.8 | 117.4–120.3 (+9–12%) |
| CLI, same: verify ms per step | 20.74 | 20.73–20.75 | 18.61–18.65 |
| Daemon (`bench.py --long 6144 --decode-tokens 256`), decode, forced K=3 | | 139.3 | 155.1 (+11%) |
| Daemon, decode, adaptive K | 136.2 | 136.3–136.7 | 137.6–141.0 |
| Daemon, prefill 2K / 6K tokens | 888 / 810 | 887–896 / 809–811 | 896 / 810–811 |
| Multi-slot S = 2 fused decode (`--test-multislot`), aggregate tok/s | | 122.8 | 148.9 |

With adaptive K the daemon gains less than its per-step time suggests (19.4 against 21.7 ms wall per
step in the profiled run) because the chosen K and with it the accepted tokens per step change
between runs (2.74 against 2.97 in that pair). Prefill does not use these kernels.

### Correctness

- 60-token prompt, 256 tokens (CLI, deterministic run to run): identical token IDs for upstream,
  knob off, knob on, profiler levels 1 and 2, and `--hw-profile m3-max` on both builds (whose plan
  line reads stock kernels).
- `--test-multislot`: every parity line EXACT, knob on and off.
- 2,055-token prompt: the CLI output was not deterministic run to run, already on the upstream build:
  3 of 4 upstream runs gave one stream, one diverged at token 57; knob off gave that stream in 2 of 2
  runs and knob on in 3 of 4 (the fourth also diverged at token 57). With `FRANKENSTEIN_QWEN_ANE=0` two
  upstream runs already differed from each other. The cause was the QSA Top-512 selection, fixed since
  (next section).

### Determinism past 2,048 tokens

Up to 2,048 tokens every QSA layer and the MTP head attend densely. Past that (more than 512 complete
4-token groups) each query attends to 512 groups chosen by the indexer: score every group, build a
2,048-bin histogram of the scores' top 12 bits, find the threshold bin, then collect the groups above
it plus as many threshold-bin groups as fit. The collect kernels took their output slots from
`atomic_fetch_add`, so

- the slot order depended on GPU scheduling, and `k_qsa_attend_sparse_*` accumulates in slot order, so
  the attention output was rounded differently each run;
- when the threshold bin held more groups than free slots (common: a bin spans 12.5% of the score),
  which tied groups got in depended on scheduling too.

This was scheduling-order nondeterminism, not a race: no kernel read data before its producer had
finished, and every run attended to a valid Top-512 by the indexer's own criterion, just not always
the same one. In the CLI (2,055-token prompt, K = 3, 256 tokens, upstream 6980030) the last prefill
logits hashed differently in each of 6 runs, the top-2 gaps of the first verify step varied by up to
0.15, and the streams split where the margin was small: an MTP draft flip at step 16 changes the verify
batch alignment from there on (the logits of a position move by ~0.002 with its slot in the B = 4
batch), and the target flipped at token 57 on a top-2 gap of 0.08. 6 runs gave 3 token streams and
2 acceptance counts; on a 5,565-token prompt, 6 runs gave 5 streams.

Deterministic kernels now replace the collect at every dispatch site (decode, verify, MTP draft,
chunked prefill, multi-slot daemon paths, the benchmarks). The selection is now the groups above the
threshold bin plus the lowest-index threshold-bin groups, in ascending group order. Each 256-group
block finds its output slots from the strict / tie counts of the blocks before it plus a threadgroup
scan of its own groups. Up to 32 blocks (8,192 groups, ~32K tokens), `k_qsa_idx_top512_select{,_sb}`
does this in the same single dispatch the collect used, with each block recounting the scores before
it. Past that, `k_qsa_idx_top512_count` first stores the per-block counts in the histogram region
(dead once the threshold is known), and `k_qsa_idx_top512_scatter{,_sb}` follows after a barrier. With
the two-pass path forced at 2K and 5.5K, the token streams and acceptance were the same; on a
33,645-token prompt (two-pass for real) two runs were identical.

| Run (CLI, greedy, MTP K = 3, 256 tokens) | Before | After |
|---|---|---|
| 2,055-token prompt, 6 runs: token streams / acceptance counts / prefill logit hashes | 3 / 2 / 6 | 1 / 1 / 1 |
| same, without the logit trace: runs / token streams | 20 / 6 | 12 / 1 |
| same with `FRANKENSTEIN_QWEN_ANE=0`: runs / token streams | 2 / 2 | 4 / 1 |
| 5,565-token prompt: runs / token streams | 6 / 5 | 9 / 1 |
| 1,700-token prompt (dense only) | 1 stream | same stream, same logit hashes per step |

Cost, measured on runs interleaved with upstream under one lock (the GPU was shared with another
agent's runs, so single figures move by about ±0.5%):

| Measure | Upstream | Deterministic |
|---|---|---|
| CLI verify ms per step, 2,055-token prompt (6 + 6 runs) | 18.58 (18.46–18.61) | 18.69 (18.66–18.72), +0.6% |
| CLI verify ms per step, 5,565-token prompt (3 + 3 runs) | 18.63 | 18.54, −0.5% |
| CLI MTP draft ms per step, both prompts | 2.81–2.86 | 2.82–2.83 |
| CLI prefill, 2,055 / 5,565 tokens, tok/s | 602–603 / 573 | 603 / 574 |
| `bench.py` prefill 2K / 6K, tok/s (9 reps each) | 889 / 809 | 892 / 810 |

A first version always ran the count pass, which meant one more dispatch and barrier per selection:
+0.18 ms per verify step at 2K (+1.0%). That is why there is a single-pass variant up to 32K tokens.
`bench.py`'s decode figure uses a 60-token prompt and never reaches the sparse path (154.4 vs 155.5
tok/s, noise).

The daemon had a second source, in chunked prefill with the ANE on. In a 1,024-token chunk, the first
128 tokens of each of the 16 busiest experts run on the ANE and the rest on the GPU, which round
differently. `k_moe_gather_buckets_chunk` filled each expert's bucket in `atomic_fetch_add` order, so
which tokens went where changed per run. Buckets now hold their tokens in token order. Daemon, fresh
process per run, `FRANKENSTEIN_QWEN_FORCE_K=3`, up to 256 tokens:

| Prompt | Before, 3 runs | After, 3 runs |
|---|---|---|
| 2,001 tokens | 3 streams | 1 stream |
| 8,007–8,014 tokens | 3 streams (1 prompt) | 1 stream (each of 2 prompts) |

`bench.py` prefill 2K / 6K, two interleaved rounds: 855, 890 / 775, 811 tok/s before and 880, 897 /
798, 811 after.

Still not bit-reproducible run to run:

- The daemon's adaptive controller picks the route and K from measured step times. The token stream
  depends on the draft acceptance pattern (above), so a different choice can change greedy output.
- `--rt-indexer` past 8,192 tokens: `k_qsa_rt_trace_cands` and `k_qsa_rt_top512_collect` still hand out
  slots atomically.
- `FRANKENSTEIN_QWEN_ANE=0` and `--no-draft-shortlist` are each reproducible, but give a different
  stream from the default (different shared-expert numerics; different drafts, so different batch
  alignment).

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

### Automatic: `./run.sh --calibrate`

The calibrator automates the manual tuning above. It needs the built binaries, the model weights
and the Python virtualenv from `./setup.sh` (for the tokenizer):

```bash
./run.sh --calibrate --quick                 # Muse, about 10-15 minutes
./run.sh --calibrate                         # Muse, full sweep (about an hour)
./run.sh --calibrate --model qwen4 --quick   # Qwen4 knobs (needs ~59 GB of RAM free)
./run.sh --calibrate --model all             # both, one after the other
./run.sh --calibrate -- --show               # print the saved profile and what the engines resolve
./run.sh --calibrate-reset                   # delete the saved profile
```

Options after `--` go to `scripts/calibrate.py` (`--help` lists them): `--out FILE`, `--no-save`,
`--weights`, `--min-gain`, `--decode-guard`, `--reps`, `--long`, `--lock`, `--log-dir`.

**What it measures.** Every configuration is a set of `FRANKENSTEIN_*` overrides, so nothing is
rebuilt. For each one, `scripts/bench.py` starts a fresh Muse (or Qwen4) daemon, the same process
the HUD and the OpenAI server use (Muse with `--no-disk-cache --wait-ane`, so the ANE models are
loaded before timing starts), and sends it requests over stdin:

- prefill speed = prompt tokens / time to first token, on a ~2K-token prompt and a long prompt
  (~6K in quick mode, ~16K in full mode). The daemon's own `DONE` prefill figure only covers the
  last chunk, so it is not used;
- decode speed, greedy, from the timestamps of the streamed tokens (128 tokens quick, 256 full).

Each request uses a different variant of its prompt, so no prefix or KV cache can hit. The prompt
token files are generated from this repository's own source text with the model's tokenizer
bridge, and cached under `build/bench/<model>/`.

**How it searches.** Coordinate descent from the profile the engine would pick without
calibration (built-in or derived), one knob group at a time, coarse first:

| Stage | Quick | Full |
|---|---|---|
| Muse tensor-op GEMMs (only on chips that have them) | toggle | toggle |
| Muse tensor-op prefill attention (only on chips that have tensor ops) | toggle | toggle |
| Muse decode B ≤ 16 GEMMs (when tensor-op GEMMs are on) | – | GEMV-style + split-K, split-K only, stock tensor-op |
| Muse line-coalesced bf16 draft projections (`MUSE_WIDE_BF16`) | – | toggle |
| Muse AMX split (FFN / o_proj / two-step FFN channels) | off, or 3072/2560/3072 if the baseline has AMX off | off, 2S-only 3072, 3072/2560/3072, 4608/2560/6144 |
| AMX worker threads (when AMX is on) | – | first CPU cluster, all big cores, profile value |
| Muse two-step B=1024 daemon prefill | toggle | toggle |
| Muse ANE tiles | ±2, then ±1 around a better one | 2, 4, 6, 8, then ±1 around the best |
| Qwen4 ANE fleet, AMX PLE offload | toggle each | toggle each |
| Qwen4 MTP draft depth | ±1 | ±1, ±2 |

Then the best configurations (two in quick mode, three in full) and the baseline are measured
again in fresh daemons, in interleaved order, and the decision is made again on all the samples.

**How it scores.** For each configuration, using medians over all repetitions:

```
score = 0.35 * prefill_short / baseline + 0.45 * prefill_long / baseline + 0.20 * decode / baseline
```

Prefill dominates and decode acts as a tie-break. Change the weights with
`--weights pf_short=0.2,pf_long=0.6,decode=0.2` (normalised to sum to 1). A configuration whose
decode is more than 8% below the baseline is rejected whatever its prefill (`--decode-guard`).

**Noise.** Run-to-run variation on the M5 Pro is about ±5–10%. A configuration must beat the
current choice by `--min-gain` (5% of the baseline score) to replace it. Among all configurations
within that margin of the best, the calibrator keeps the one with the fewest changes from the
baseline, then the one without AMX, and only then the highest score. A configuration that is not
clearly better therefore never replaces a simpler one.

**Correctness.** For Muse, the winner and the baseline each run the CLI
`--prompt-file <2K prompt> --test-parity` prefill. The winner must give the same top-1 token and
the same set of top-5 tokens (`PARITY_LM_TOP5`); `--parity top1` relaxes this to the top-1 token.
The check is strict on purpose: on the M5 Pro, 7 ANE tiles instead of 5 keeps the top 4 tokens of
the 2K parity prompt but swaps the 5th (logits within 0.4 of each other), so the calibrator would
reject 7 tiles even if it were faster. Tensor ops off and the `m3-max` split both keep the same
top-5 set. Qwen4 has no top-5 dump; since its MTP decode is lossless greedy, the first 16 greedy
decode tokens of the benchmark's decode request must equal the baseline's. A configuration that
changes the output is rejected and the next-best one is checked. The report also shows, for
information only, how many greedy decode tokens and how many first tokens of the prefill-only
requests match the baseline: any change of numerics, such as moving work between the GPU and the
ANE, can flip a near-tie.

**The profile file.** The result goes to `~/.config/frankenstein-engine/hw_profile.conf`
(`$XDG_CONFIG_HOME` is honoured; `FRANKENSTEIN_HW_PROFILE_FILE=<path>` or `--out` moves it). It is a
flat `key = value` file; `#` starts a comment:

```
format = 1
name = calibrated-m5-pro
chip = Apple M5 Pro
gpu_cores = 20
cpu = 6S+12P
mem_gb = 64
date = 2026-12-20T14:03:11
engine_git = 558d036
base_profile = m5-pro
models = muse

muse_tensor_ops = 1
muse_amx_ffn_dim = 0
...
muse_ane_ffn_tiles = 5
measured.muse.baseline.pf_long = 351.4
measured.muse.chosen.pf_long = 352.0
measured.muse.parity = baseline (unchanged)
```

The knob keys are the `FRANKENSTEIN_*` names in lower case. The engines read only `chip`,
`gpu_cores`, `name`, `date` and the knob keys, and skip everything else, including the
`measured.*` results, so the file can be edited by hand. Calibrating one model keeps the other
model's keys from an earlier calibration of the same chip.

Precedence, highest first: `--hw-profile <built-in name>` / `FRANKENSTEIN_HW_PROFILE` > the
calibrated file (when chip and GPU core count match) > the built-in profile for the chip > the
derived fallback; single `FRANKENSTEIN_<KNOB>` variables apply on top of all of them. To ignore the
file for one run use `--hw-profile builtin` or `FRANKENSTEIN_HW_PROFILE_FILE=none`.

**Sharing the machine.** Set `FRANKENSTEIN_BENCH_LOCK=<path>` (or `--lock`) and every engine run
of the benchmark or the calibrator takes an exclusive `flock` on that file for one configuration at
a time (a few minutes at most), then releases it. It is compatible with `/usr/bin/lockf -k <path>`,
so other jobs can wait their turn on the same file.

**Busy GPU.** Another app that renders continuously (a Unity-based 3D editor, a game, another
local LLM server) can halve the measured numbers without any sign in the engine logs. Before each
engine launch, the benchmark and the calibrator sample the GPU's utilization from the IORegistry.
Above 20% they name the busiest GPU clients and wait up to 120 s for the GPU to go idle, then
measure anyway with a warning, which is also recorded in the result (`gpu_busy_pct`).
`FRANKENSTEIN_BENCH_GPU_MAX` (0 disables) and `FRANKENSTEIN_BENCH_GPU_WAIT`, or `--gpu-max` and
`--gpu-wait` on `scripts/bench.py`, change this.

**Benchmarks on their own.** `scripts/bench.py` runs the same measurement for any configuration:

```bash
scripts/bench.py --model muse                                      # the profile the engine picks
scripts/bench.py --model muse --set MUSE_ANE_FFN_TILES=6 --reps 3 --long 16k
scripts/bench.py --model muse --configs '[{}, {"MUSE_TWO_STEP": 0}]' --clean-env --hw-profile-file none
scripts/bench.py --model muse --parity --set MUSE_TENSOR_OPS=0      # plus the --test-parity top-5
scripts/bench.py --model nemotron --long 16k                       # Nemotron (no profile knobs)
```

It prints one JSON line per configuration and a summary table.

**Result on the M5 Pro.** A quick Muse calibration on the 64 GB M5 Pro (8 engine launches, 13.5
minutes including about 3 minutes waiting for the machine lock) chose exactly the hand-tuned `m5-pro`
settings. Medians in tok/s, 2,056- and 6,311-token prompts, 128-token greedy decode; the baseline and
the runner-up were each measured in two separate launches:

| Configuration | Prefill 2K | Prefill 6K | Decode | Score | |
|---|---|---|---|---|---|
| `m5-pro` (baseline) | 406 | 373 | 26.6 | 1.000 | chosen |
| two-step off | 389 | 372 | 26.3 | 0.983 | within noise |
| ANE 7 tiles | 345 | 364 | 26.8 | 0.938 | |
| ANE 3 tiles | 368 | 330 | 26.5 | 0.915 | |
| AMX 3072 / o_proj 2560 / two-step 3072 | 331 | 328 | 25.5 | 0.872 | |
| tensor ops off | 186 | 165 | 21.0 | 0.518 | rejected by the decode guard |

This agrees with the manual sweeps above: AMX slices only slow the M5 down, two-step on and off are
about the same, and 5 ANE tiles is at least as good as its neighbours. A second quick run an hour
later, with the machine busier (other jobs between launches), measured everything about 10% lower
(baseline 362 / 331 / 25.8) and again chose the `m5-pro` settings; two-step off (1.008) and 7 ANE
tiles (0.986) were again within noise of the baseline.

A quick Qwen4 calibration (7 launches; about 36 s each, plus waiting for the lock) also kept the
`m5-pro` settings:

| Configuration | Prefill 2K | Prefill 6K | Decode | Score | |
|---|---|---|---|---|---|
| `m5-pro` (ANE on, AMX on, MTP K=3) | 801 | 683 | 112 | 1.000 | chosen |
| AMX off | 831 | 707 | 113 | 1.029 | within the 5% margin, so the simpler baseline is kept |
| MTP K=4 | 786 | 672 | 108 | 0.979 | |
| MTP K=2 | 769 | 692 | 110 | 0.988 | rejected: greedy output differs from token 7 |
| ANE off | 674 | 576 | 103 | 0.858 | |

**Limits.** The calibrator tunes the daemon path (HUD and OpenAI server). The CLI's one-step
B=512 prefill uses the same ANE tile count and tensor-op setting, but its AMX split
(`MUSE_AMX_FFN_DIM`, `MUSE_AMX_OPROJ_DIM`) is only probed through the daemon's sub-1024 chunks.
`MUSE_FABRIC_MIN_B` and the telemetry peaks are not swept. The first launch with a new ANE tile count
compiles that tile's ANE models (cached afterwards), which only makes that launch's load slower.

### By hand

1. Run with a forced base profile and override knobs one at a time, for example
   `FRANKENSTEIN_MUSE_ANE_FFN_TILES=5 FRANKENSTEIN_MUSE_AMX_FFN_DIM=0 ./run.sh --headless --model muse -- --prompt-file p.tok --max-tokens 1 --chunk-size 512 --test-parity`.
   Compare the steady `[Prof] chunk ... B=512` lines, and check that `PARITY_LM_TOP5` stays close.
   `scripts/bench.py --set KNOB=VALUE` does the daemon-mode equivalent.
2. To ship it, add a block to `builtinProfiles()` in `engines/common/hw_profile.h`. Its `name` must
   be the chip slug (lower-case, spaces to `-`, without "Apple", e.g. `m4-max`), and `gpuCoresHint`
   must be the GPU core count. The knob values of a calibrated profile file can be copied
   straight across.
3. Changing the number of ANE tiles makes the first run compile new ANE models; they are cached after
   that.
