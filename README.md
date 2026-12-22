# Frankenstein Engine

**A zero-framework, multi-fabric Apple Silicon LLM & VLM inference engine + always-on-top cyberpunk telemetry HUD.**

Frankenstein Engine bypasses standard ML runtimes to drive **every compute fabric on an Apple Silicon SoC simultaneously** — Metal GPU `simdgroup_matrix`, Apple Neural Engine (ANE), undocumented raw `AMX_FMA16` CPU matrix coprocessor instructions, Texture Mapping Unit (TMU) hardware lookup tables, hardware Ray-Tracing BVH cores, SWAR-32 `bitop` soft-FPGA bit-slicing, and asynchronous NVMe SSD weight streaming — behind a single multi-agent OpenAI-compatible HTTP server (`http://127.0.0.1:8420/v1`).

---

## Supported Models

| Model | Engine | Hugging Face Weights | Footprint (RAM / Disk) | Key Capabilities |
| :--- | :--- | :--- | :--- | :--- |
| **Nemotron-Labs Cascade-3-30B-A3B (`oQ4e` Hybrid)** | `nemotron_engine` | `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e` + `chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context` | ~17.6 GB weights + ~122 MB INT4 EAGLE-3 + ~7.1 GB KV/SSM (4×256K) / ~19.5 GB disk | 52L `nemotron_h` hybrid (**23 Mamba-2 SSM + 23 MoE 128E top-6 + 6 Global NoPE Attn**), **Adaptive EAGLE-3 + O(1) Full-256K 5-Gram Speculative Decoding** (`B=2..8` weight-reusing GEMV + deduplicated MoE verify + No-Clobber Mamba-2 deferred-tape rollback + Split-K EAGLE-3 attn), **Hardware 8×8 MMA FlashAttention + MMA Split-K FlashDecoding**, **46-model SRAM-resident static INT8 ANE fleet** (`23 SharedExperts + 23 MambaGates`), lossless FP16 KV (1M ctx), parallel bitonic Soft-FPGA `bitop10` >8K sparse attention, Mamba-2 checkpoint ring + NVMe DiskKV |
| **Muse Glimmer 1.5 (30B Dense INT4)** | `muse_engine` | `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-assistant` | ~21 GB RAM / ~18.5 GB disk | 52L Dense INT4 (`gs=256`), native **50L ViT-G/14 Vision**, **5L DFlash-2** speculative decoding (exact rejection sampling), Quest + Soft-FPGA block-sparse long-context attention (zero token pruning), multimodal prefix caching |
| **Qwen4-35B-A3B (MXFP4×FP8 MoE)** | `qwen4_engine` | `RedHatAI/Qwen4-35B-A3B-MXFP4xFP8` | ~25–31 GB RAM / ~61 GB disk | Native **27L ViT Vision** + interleaved 3D M-RoPE + multimodal prefix caching, **40.96 GB PLE N-gram table 100% NVMe SSD-offloaded** (`0 B` GPU RAM), 44-model ANE fleet, **MTP-K2/K3** speculative decoding, M3 hardware RT-Core 4-tree BVH 1M sparse QSA |

All three models can be **hot-swapped live** from the HUD pill bar or automatically on incoming OpenAI requests (strictly one resident engine in unified memory at a time).

---

## The Six Silicon Fabrics

Frankenstein dispatches heterogeneous matrix slices across six distinct hardware units concurrently within each transformer layer:

1. **Metal GPU (`simdgroup_matrix`)** — Primary INT4 / MXFP4 / affine `oQ4e` GEMM (`packed_uchar4` alignment-safe + `simdgroup_load` transpose), fused register-resident FP32 Mamba-2 SSM recurrence scan, GPU CSR MoE bucketing + indirect tiled MoE GEMM, Split-K FlashDecoding, `BQ=8` Lazy-Rescale `log2` FlashAttention, 50-layer ViT-G/14 vision encoder, and DFlash-2 / MTP verification.
2. **16-Core Apple Neural Engine (ANE)** — Direct private `AppleNeuralEngine.framework` (`_ANEInMemoryModel` / `IOSurface` zero-copy) execution:
   - *Nemotron Cascade-3:* 46-model SRAM-resident static INT8 fleet (`23 SharedExperts [2688→3712 relu²→2688]` + `23 MambaGates [2688→4096]`, `S = 512`), overlapped concurrently against GPU routed MoE and Mamba-2 SSM (`0.8s` warm reload).
   - *Muse:* 4-tile SRAM-resident static INT8 FFN offload (`D = 6,144` = 4 × 1,536 channels) + dynamic Gate/LM-Head paths.
   - *Qwen4:* 44-model ANE fleet running asynchronously with GPU command buffers.
3. **CPU AMX Coprocessor (Raw `AMX_FMA16` + Accelerate)** —
   - *Muse:* Undocumented inline Apple Silicon `AMX_FMA16` (`op=15`, `BK=512 -> FP32`) fused `Gate + Up + SwiGLU + Down` (`D = 4,608` across 12 P-cores) plus Split `O_proj` (`GPU 4,096 + AMX 2,560`), overlapped directly with GPU + ANE during prefill.
   - *Qwen4:* Double-buffered Layer-1 PLE GEMM offload.
4. **Hardware Texture Mapping Unit (TMU LUT)** — L1-locked 1D `RG16F` 256-entry texture lookup table performing zero-ALU byte-to-`half2` dequantization for MXFP4, Q4, and ViT INT4 weights.
5. **Hardware Ray-Tracing Cores (RT-Core BVH) & Quest AABB** — Metal `MTLAccelerationStructure` bounding-volume hierarchies (Qwen4 4-tree orthogonal BVH for 1M sparse QSA) and exact NoPE min/max bounding-box page filtering (Muse long-context Global Attention above 8K tokens).
6. **SWAR-32 Soft-FPGA (`bitop10`)** — 32-way bit-sliced 1-bit boolean LUT evaluations on GPU integer ALUs for binary KV sign-hashing and XNOR popcount candidate scoring.
7. **Asynchronous NVMe SSD Streaming *(Qwen4)*** — Keeps Qwen4's 40.96 GB Per-Layer Embedding shard completely on disk, overlapping 16 parallel `pread()` calls behind Layer 0 compute.

---

## Measured Benchmarks (Apple M3 Max, 48 GB Unified Memory)

All figures below were measured directly on a 40-core GPU / 16-core CPU (12P + 4E) / 16-core ANE M3 Max with 48 GB unified memory:

### Nemotron-Labs Cascade-3-30B-A3B (`oQ4e` Hybrid: 23 Mamba-2 + 23 MoE + 6 NoPE Attn + 46-ANE + EAGLE-3)
| Benchmark | Measured Result | Notes |
| :--- | :--- | :--- |
| Hybrid EAGLE-3 + 4-Gram Decode (Code Refactor, `temp=0`) | **190.6–201.7 tok/s** | `75.1–76.1%` accept (`4.18–4.60 tok/step`), `100%` bit-exact parity (`240/240`), zero-TG-mem `B=2..8` verify (`361 GB/s` LM head, `336 GB/s` deduplicated MoE), No-Clobber Mamba-2 rollback hidden behind draft (`post=0.00 ms`) |
| Hybrid EAGLE-3 + 4-Gram Decode (Code Refactor, `temp=1.0`) | **145.6 tok/s** | `54.5%` accept (`2.99 tok/step`), 100% mathematically lossless Leviathan et al. rejection sampling |
| EAGLE-3 Speculative Decode (Math Reasoning, `temp=0`) | **135.7–149.0 tok/s** | `70.7%` accept (`2.41 tok/step`) with `chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context` (`[2, 26, 48]`), `200/200` bit-exact parity |
| Pure `B = 1` Decode Baseline (`--no-eagle`, `pos < 2K`) | **93.4–94.1 tok/s** | `10.63 ms/step`; zero-TG-mem 1-row/4-row affine GEMV + `MTLDispatchTypeConcurrent` waves + Split-K FlashDecoding (up from `83.1 tok/s`) |
| Warm `B = 512` Prefill Peak (GPU + 46-ANE) | **824.3 tok/s** | `621.1 ms` / 512-tok chunk (`+13.3%` over `727.6 tok/s` pure GPU; `0.8s` warm ANE reload) |
| 5K Long-Context Hybrid Decode (`temp=0`) | **89.4–105.8 tok/s** | Split-K EAGLE-3 attention (`12×` faster at 4K+ ctx: `0.789 ms → 0.066 ms`), `160/160` bit-exact parity |
| Multi-Turn Prefix-Cache Hit (`24,975` tok live HTTP) | **2.29 s TTFT** (`10,909` eff tok/s) | 4-tier Mamba-2 checkpointing (`preDec` + `turnEnd[2]` + `mid[4]` + `sysSnap`): `99.6–100%` hit (`64–213 ms` TTFT) across normal turns, abort+steer, and `/thinking` toggles |
| 15K–25K Long-Context Code Refactor (`temp=0`, live HTTP) | **178.7–241.1 tok/s** (`216.3` 1s live peak) | Hardware `simdgroup_matrix` 8×8 MMA FlashAttention + MMA Split-K FlashDecoding (`-7.5 ms/step`), O(1) full-256K 5-gram (`K=7`, up to 8 tok/step) + Long-Context 4K-SWA EAGLE-3 (`24,975` tok ctx, `1,200` toks in `6.71s`) |
| 23.8K–25K Long-Context `<think>` Reasoning (`temp=0` / `1.0`) | **92.4 tok/s** (`126.9` 1s peak) / **84.4 tok/s** (`111.8` 1s peak) | Cold `23,786`-tok prefill in `37.96s` (`627 tok/s`, `+49%` via 8×8 MMA FlashAttention + 46-ANE), `1,000–1,400` generated toks, exact Leviathan rejection sampling at `temp=1.0` |

### Muse Glimmer 1.5 (30B Dense INT4 + ViT-G/14 + DFlash-2)
| Benchmark | Measured Result | Notes |
| :--- | :--- | :--- |
| Simultaneous 3-Fabric FFN Compute | **27.52 TFLOP/s** | 14.84 ms wall time (GPU 14.80 ms / AMX 14.01 ms / ANE 14.25 ms) |
| Split `O_proj` (GPU 4,096 + AMX 2,560) | **1.78 ms** | Down from 4.05 ms pure GPU |
| 52-Layer Prefill Peak (`B = 512`) | **434.2 tok/s** | `1.89×` pure GPU baseline; Layer-51 prefill tail trimming (0-ULP exact, up to `+13.3%` at 3.6K) |
| 60K Long-Context Prefill (Quest + Soft-FPGA) | **315–346 tok/s** | **320.2 tok/s** cumulative 0→61.5K; exact needle recall 43,448 tokens back; zero token pruning |
| DFlash-2 Speculative Decode | **24.4 tok/s** (`temp=0.8`) / **90.2 tok/s** (`temp=0`) | Exact Leviathan et al. rejection sampling + `top_p = 0.95` (`2.82 tok/step` sampled, up to `11.43 tok/step` greedy) |
| Cross-Slot KV Prefix Blit + Multimodal Cache | **1.12–1.23 ms** | `max_diff = 0.0000000`; content-hashed image spans skip 50L ViT on cached turns (97–99%+ agent hit rate) |

### Qwen4-35B-A3B (MXFP4×FP8 MoE + MTP + SSD PLE)
| Benchmark | Measured Result | Notes |
| :--- | :--- | :--- |
| MTP-K3 Speculative Decode (512→160) | **180.5 tok/s** | `81.3%` accept (`3.38 tok/step`), `2.34 ms` draft (65K vocab shortlist + 33 special + 223 dynamic session IDs), deferred DeltaNet tape replay (`-180 MiB/step`), `AudioWorkInterval` P-core pinning, `EXACT` parity |
| Concurrent Agent Slots | **4 slots @ 256K** | Fused S=2 + MTP-K1 at `149.0 agg tok/s` (`EXACT`), auto-clamped to 2 slots at 512K–1M; dual-checkpoint prefix cache |

### Other chips: hardware profiles

The numbers above use the stock `m3-max` tuning. At startup the engines detect the chip and choose a
per-chip profile for the GPU/ANE/AMX split, AMX threads and M5 Metal 4 tensor ops. You can force one
with `--hw-profile <name>` or `FRANKENSTEIN_HW_PROFILE`, and override single knobs with
`FRANKENSTEIN_*` variables. On an M5 Pro (20-core GPU), the `m5-pro` profile runs Muse's GEMMs on the
GPU Neural Accelerators. On the same machine, that makes the server's prefill 1.7–2.1× faster than
the stock tuning (16K tokens: 318–352 vs 187–195 tok/s) and decode 1.2× faster. CLI prefill of 2K
tokens is 2.6× faster. See [docs/HW_PROFILES.md](docs/HW_PROFILES.md).

On a chip without a hand-tuned profile, `./run.sh --calibrate --quick` (about 10–15 minutes for
Muse) sweeps those knobs on your Mac, checks the winner's prefill output against the baseline (decode
kernels are guarded by their own startup self-test), and saves it as a
local calibrated profile (`~/.config/frankenstein-engine/hw_profile.conf`) that both engines then load
automatically. `./run.sh --calibrate-reset` removes it, and `--hw-profile builtin` ignores it.
`scripts/bench.py` is the daemon-mode benchmark the calibrator uses; you can run it on its own.

---

## Requirements

- **Hardware:** Apple Silicon Mac (`arm64`) — **M3 Max / M4 Max / Ultra with 48 GB+ unified memory strongly recommended** (M3/M4 Pro with 36 GB works at `--ctx 128k` for Muse).
- **OS & Toolchain:** macOS 14+ (Sonoma / Sequoia), Xcode (or Xcode Command Line Tools + Apple Metal Toolchain), Python 3.10+.
- **Disk Space:** ~19 GB free for Nemotron Cascade-3, ~22 GB free for Muse Glimmer 1.5, ~65 GB free for Qwen4-35B-A3B, or ~105 GB for all three.

---

## Quickstart

### 1. Setup (build everything + install Python bridge deps + download weights)

```bash
git clone <repo-url> frankenstein-engine
cd frankenstein-engine
./setup.sh --model nemotron
```

Options for `./setup.sh`:
- `--model nemotron` — Download Nemotron-Labs Cascade-3-30B-A3B `oQ4e` (~18.9 GB, fastest 30B-A3B hybrid reasoning & coding model)
- `--model muse` — Download Muse Glimmer 1.5 30B + DFlash-2 assistant (~18.5 GB, native vision)
- `--model qwen4` — Download Qwen4-35B-A3B MXFP4×FP8 (~61 GB)
- `--model all` — Download all three (~99 GB)
- `--model none` — Build binaries & virtualenv only (use if you already have weights elsewhere)
- `--models-dir /path/to/models` — Download into a custom directory

### 2. Launch HUD + OpenAI Server

```bash
./run.sh
```

This opens the always-on-top **Frankenstein HUD** and starts the OpenAI-compliant server at **`http://127.0.0.1:8420/v1`**.

Useful flags for `./run.sh`:
```bash
./run.sh --model nemotron --ctx 256k --port 8420
./run.sh --model muse --ctx 256k --port 8420
./run.sh --model qwen4 --ctx 128k
./run.sh --models-dir /Volumes/FastSSD/models
./run.sh --bg                                  # Run detached (logs to /tmp/frankenstein-hud.log)
./run.sh --headless --model muse -- --max-tokens 128 --temp 0.8
```

---

## Using the OpenAI API

### Text Chat Completion
```bash
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-frankenstein",
    "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory in 3 bullet points."}],
    "stream": true
  }'
```

### Vision Input (Muse Glimmer 1.5)
Pass standard OpenAI `image_url` content parts (base64 data URI or URL):
```bash
IMG_B64=$(base64 -i screenshot.png | tr -d '\n')
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"muse-glimmer-1.5-frankenstein\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"Describe what is in this image.\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}}
      ]
    }]
  }"
```

### Additional Endpoints
- `GET /v1/models` — Lists available models (`nemotron-cascade-3-frankenstein`, `muse-glimmer-1.5-frankenstein`, `muse-wonder-1.5-frankenstein`, `qwen4-35b-a3b-frankenstein`)
- `GET /health` — Server and active engine readiness status
- `POST /reset_stats` — Resets HUD telemetry counters and peak speedometers live (also wired to the HUD `↻RST` button)

### Codex CLI

Start the local Qwen4 server with `./run.sh --model qwen4 --ctx 16k`, then open Codex from your working directory.

```bash
codex -m qwen4-35b-a3b-frankenstein \
  -c 'model_provider="frankenstein"' \
  -c 'model_providers.frankenstein.name="Frankenstein"' \
  -c 'model_providers.frankenstein.base_url="http://127.0.0.1:8420/v1"' \
  -c 'model_providers.frankenstein.wire_api="responses"' \
  -c 'model_providers.frankenstein.supports_websockets=false' \
  -c 'model_providers.frankenstein.requires_openai_auth=false' \
  -c 'web_search="disabled"' \
  -c 'model_context_window=16384'
```

`POST /v1/responses` supports stateless text generation and top-level client-side function and custom tool calls over HTTP, with SSE streaming of text and of the model's thinking (as `reasoning` items with `reasoning_text` deltas; `usage.output_tokens_details.reasoning_tokens` counts them). Tool calls are validated before they are sent, then arrive whole. Without `max_output_tokens` a response may use the rest of the context window. Clients send the full conversation and tool results on each request with `store: false`. Hosted tools, tool namespaces, stored responses, and WebSocket transport are outside this endpoint's scope.

### Pi Coding Agent Integration
Merge [configs/pi-models.example.json](configs/pi-models.example.json) into `~/.pi/agent/models.json`, then switch models inside Pi with:
```text
/model nemotron-cascade-3-frankenstein
```
or:
```text
/model muse-glimmer-1.5-frankenstein
```
or:
```text
/model qwen4-35b-a3b-frankenstein
```
Multi-session agent parallelism works out of the box (up to 4 concurrent terminals/sub-agents sharing fused GPU batches and cross-slot KV prefix caching).

---

## Repository Layout

```text
frankenstein-engine/
├── setup.sh                         # One-command env, build, and model downloader
├── run.sh                           # Launcher for FrankensteinHUD.app or headless CLI
├── requirements.txt                 # Python deps for tokenizer/vision bridges & HF download
├── configs/
│   └── pi-models.example.json       # Copy-paste provider config for Pi agent
├── scripts/
│   ├── build.sh                     # Compiles Metal shaders, C++20 engines, and Swift HUD
│   └── download_models.sh           # Hugging Face snapshot downloader
├── engines/
│   ├── nemotron/
│   │   ├── nemotron_engine.mm       # Nemotron Cascade-3 C++20/ObjC++/Metal/46-ANE/Mamba-2/MoE engine
│   │   ├── nemotron_kernels.metal   # Metal kernels (oQ4e, Mamba-2 SSM, CSR MoE, Split-K, bitonic bitop10)
│   │   └── nemotron_tok_bridge.py   # Persistent Jinja chat, multi-turn guard & XML tool-call bridge
│   ├── muse/
│   │   ├── muse_engine.mm           # Muse Glimmer 1.5 C++20/ObjC++/Metal/ANE/AMX engine
│   │   ├── muse_kernels.metal       # Metal kernels (FQ4, ViT-G/14, Quest, Soft-FPGA, DFlash-2)
│   │   └── muse_tok_bridge.py       # Persistent Jinja chat, vision patcher & tool-call bridge
│   └── qwen4/
│       ├── qwen4_engine.mm          # Qwen4-35B-A3B C++20/ObjC++/Metal/ANE/SSD/RT-Core engine
│       ├── qwen4_kernels.metal      # Metal kernels (MXFP4, TMU LUT, DeltaNet, RT-QSA, MTP)
│       └── qwen4_tok_bridge.py      # Persistent tiktoken ChatML & XML tool-call bridge
└── hud/
    ├── Info.plist                   # macOS app bundle metadata
    └── Sources/
        ├── FrankensteinApp.swift    # Always-on-top borderless window & env wiring
        ├── CyberpunkHUDView.swift   # Real-time 6-fabric telemetry UI & model hot-swap
        ├── EngineBridge.swift       # Engine & tokenizer subprocess supervisor
        ├── OpenAIServer.swift       # Multi-slot OpenAI SSE HTTP server + tool-call parser
        ├── FastTokenizer.swift      # Lock-free O(1) native Swift UTF-8 token decoders
        └── TelemetryModel.swift     # Live metrics, sparklines, slot tracker & reset state
```

---

## Regression Tests

`./scripts/test.sh` runs the Responses API and launcher tests with Swift and Python, without loading model weights. Set `FRANKENSTEIN_TEST_BASH` to run the launcher tests against a second Bash binary as well.

- `./scripts/test.sh --qwen4-cli` checks CLI validation using a built Qwen4 engine without loading weights.
- `./scripts/test.sh --muse-restart` also checks token parity after restoring a Muse snapshot.
- `./scripts/test.sh --shared-prefix qwen4` also checks live prefix reuse. Pass `muse` or `nemotron` to test those engines.

The live tests require the corresponding built engine, model weights, and Python bridge dependencies. The runner respects `FRANKENSTEIN_BUILD_DIR`, `FRANKENSTEIN_MODELS_DIR`, and `FRANKENSTEIN_PYTHON`.

## Experimental / Low-Level Caveats

- **Private Apple APIs & Undocumented Instructions:** This engine intentionally uses private `AppleNeuralEngine.framework` selectors and undocumented Apple Silicon `AMX_FMA16` inline assembly (`0x00201000` opcode family) for research and maximum bare-metal utilization. Future macOS updates or different Apple Silicon generations may change AMX/ANE behavior — flags like `--no-ane`, `--no-static-ane`, `--no-amx`, and `--no-sparse-attn` are built into the engine binaries for safe fallback and benchmarking.
- **No Cloud Telemetry:** Everything binds strictly to `127.0.0.1` and runs 100% locally.

---

## License

MIT — see [LICENSE](LICENSE).
