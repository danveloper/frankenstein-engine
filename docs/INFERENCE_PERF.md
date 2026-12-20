# Inference performance on M5 Max

The measurements use the 40-core M5 Max with 128 GB, macOS 27.3 and the derived
`generic-m5-max` profile. The baseline is `cded6b8`, the merge of [PR #1](https://github.com/danveloper/frankenstein-engine/pull/1).
Both builds use the same model files. Each benchmark runs one engine at a time with a 16K context.
Latency is the median from writing a daemon `REQ` to receiving its first `TOK`, excluding tokenizer
and engine startup time.

## Reproducing the benchmarks

Build both engines with `scripts/build.sh all`. Install the tokenizer dependencies from
`requirements.txt` into a virtual environment and download the models with
`scripts/download_models.sh`. To compare to the merged baseline, build it in a separate worktree.

```bash
git worktree add --detach ../frankenstein-baseline cded6b8
(cd ../frankenstein-baseline && ./scripts/build.sh all)

.venv/bin/python scripts/bench_qwen4_prefix.py --build-dir ../frankenstein-baseline/build --rt-probe
.venv/bin/python scripts/bench_qwen4_prefix.py --expect-repeat-hit
.venv/bin/python scripts/bench_qwen4_prefix.py --expect-repeat-hit --rt-probe
FRANKENSTEIN_QWEN_PLE_CHUNK_REUSE=1 .venv/bin/python scripts/bench_qwen4_prefix.py --expect-repeat-hit

.venv/bin/python scripts/bench_muse_disk_kv.py --build-dir ../frankenstein-baseline/build
.venv/bin/python scripts/bench_muse_disk_kv.py
.venv/bin/python scripts/bench_qwen4_mtp.py
```

Use `--models-dir` if the models live outside the checkout. Each script defaults to three trials.
The prefix and disk benchmarks emit JSON Lines with request latency, cache hits and output token
IDs. The MTP benchmark reports decode wall time per output token through its tokens/s column and
the first differing token against direct target decode.

## Qwen4 prompt replay

On an exact greedy repeat, Qwen4 restores the existing pre-decode snapshot and emits the saved
greedy next token. It restores the recurrent state, PLE history and draft shortlist at the same
boundary. Sampling still requires a suffix forward pass to calculate new logits.

| 5,796-token prompt, 96-token generation budget | Merged baseline | With checkpoint | Cached tokens |
|---|---:|---:|---:|
| Cold | 3.813 s | 3.812 s | 0 |
| Exact repeat | 3.793 s | 0.60 ms | 0 → 5,796 |
| Seven-token extension | 31.7 ms | 28.3 ms | 5,796 on both |

Both builds ran with `--rt-qsa` for this comparison. Cold and replayed output token IDs matched in
all three checkpoint trials. The extension appends token IDs to exercise a known shared prefix.
The engine's `--test-multislot` snapshot and cancel/resume checks also reported exact matches.
Its fused two-slot check reported the same Slot 1 divergence in both builds.

Sparse Prefix Caching describes the general trade-off between the number of retained recurrent
checkpoints and suffix work. Here the engine reuses its existing single pre-decode checkpoint per
slot. [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219)

## Qwen4 ray-tracing telemetry

`--frankenstein` enables the inference RT indexer. The extra telemetry probe builds its own BVH and
waits for the measurement before the first token. Set `FRANKENSTEIN_QWEN_RT_PROBE=1` or pass `--rt-qsa` to
collect the `RT_BVH` sample after a real prefill. On the 5,796-token fixture the reported probe
time was 3.06 ms (median of three). Probe-on and probe-off runs returned the same 96 output tokens.
Total cold request time varied by more than the probe cost.

## Qwen4 PLE reads

Each 256-byte embedding row must be read in full. Short reads are continued at the next byte and
interrupted reads are retried. Initialization checks the N-gram table size and the byte range of
each shard. If an active read fails, the engine exits with the row offset before consuming an
incomplete embedding.

A prefill chunk can reuse rows already decoded by the same head. A 256-entry index per head
checks the full file offset on each hit. The entries refer to the current chunk buffer and expire
when the chunk finishes. `FRANKENSTEIN_QWEN_PLE_CHUNK_REUSE=1` enables the index.
The counter measures issued row reads. The OS can serve those reads from its file cache.

The 5,796-token fixture used 92,736 reads without reuse and 24,282 with reuse (74% fewer),
with identical output. Cold time to first token varied between runs, so row reuse remains opt-in.
The complete-read checks passed both a truncated table at startup and an EOF after the daemon
had opened a full-length temporary table.

MFlashKV studies storage overlap for model-trained sparse KV selection. The experiment here
measures reuse of identical PLE rows already available to the existing readers.
[MFlashKV](https://arxiv.org/abs/2612.09588)

## Muse disk KV

The daemon submits an ordered copy of KV state to a staging buffer, then writes the snapshot
from a background thread. The existing on-disk format is published via atomic rename. At most
one background snapshot is in flight. A request that arrives while a save is running skips
its disk save. Graceful shutdown waits for the writer and then persists the longest warm slot.
Snapshots over 512 MiB and staging allocation failures use the small-buffer synchronous path.

The restart benchmark preserves the completed snapshot, advances the live daemon with a seven-token
extension, and then runs that extension from the saved prefix in a new process. It checks token IDs
against the live continuation and also reports a cold reference run with the disk cache disabled.

| Muse daemon, 4,645-token prompt | Merged baseline | Background writes |
|---|---:|---:|
| Cold time to first token | 8.205 s | 8.310 s |
| First token after restart with a seven-token extension | 142 ms | 100 ms |
| Cached tokens after restart | 4,645 | 4,645 |
| Snapshot visible before the first token | 3/3 | 0/3 |
| Wait for publication after first token | <1 ms | 19 ms |

The 167 MiB snapshot restored exact output in all trials compared with both the live continuation
and the cold reference. A final instrumented run queued the background copy and writer in 0.19 ms. The total first-token time is dominated by prefill at this context length.
The restart comparison includes the seven-token forward pass and excludes loading the snapshot
during engine startup.

## Qwen4 speculative decoding

`--bench-mtp-k` uses direct target B=1 as the greedy reference (row `0`). Rows `1` through `6`
use fixed widths. Row `A` uses the daemon's acceptance-rate thresholds. Row `T` first samples
widths 1–3 and periodically revisits each width. It selects the width with the most emitted tokens
per millisecond of measured cycle time. The cycle includes draft, verification and state commit.

AdaTree motivated measuring the cost of a verification cycle alongside the number of tokens it
produces. [AdaTree](https://arxiv.org/abs/2611.38572)

Median decode tok/s over three trials, with the first differing token index in parentheses.
"Exact" means all output token IDs matched direct B=1.

| Width or policy | Coding, 192 tokens | Prose, 192 tokens |
|---|---:|---:|
| Direct B=1 | 113.4 (reference) | 113.0 (reference) |
| K=1 | 177.1 (63) | 156.8 (13) |
| K=2 | 203.4 (81) | 178.9 (13) |
| K=3 | 229.4 (81) | 168.1 (13) |
| K=4 | 162.0 (81) | 110.3 (13) |
| K=5 | 151.9 (23) | 114.5 (13) |
| K=6 | 159.6 (23) | 111.7 (32) |
| Acceptance-rate policy | 221.0 (exact) | 174.5 (13) |
| Timing-aware policy | 220.0 (120) | 167.2 (13) |

The timing-aware controller stays in the benchmark. It diverged from B=1 on both fixtures and
measured below the current controller on these trials.
