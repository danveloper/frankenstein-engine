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

On an exact text-only greedy repeat, Qwen4 restores the pre-decode snapshot and emits the saved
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
use fixed widths. Row `A` uses the earlier acceptance-rate thresholds. Row `T` first samples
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

The timing-aware experiment stays in the benchmark. It diverged from B=1 on both fixtures and
measured below the earlier acceptance-rate policy on these trials.

## Retest on upstream `0fff1ae`

Upstream added a pre-generation snapshot, 3D M-RoPE vision state, and a measured-cost draft
controller. Qwen4 now keeps the saved greedy token on the full pre-decode snapshot. Vision and
sampling requests continue through upstream's prefix lookup and compute the remaining suffix.
The daemon continues to use upstream's draft controller. The MTP rows in the bench are standalone
comparisons against direct target decode.

On the same 40-core M5 Max, three native-daemon trials gave these medians.

| Qwen4, 5,796-token fixture | Upstream `0fff1ae` | Updated PR |
|---|---:|---:|
| Cold first token | 3.875 s | 3.844 s |
| Exact repeat first token | 26.13 ms | 0.91 ms |
| Tokens reused on the repeat | 5,791 | 5,796 |
| Seven-token extension first token | 28.62 ms | 27.84 ms |
| Repeat matched all 96 cold token IDs | 2/3 | 3/3 |

With the telemetry probe enabled on the updated branch, the cold probe took 2.87 ms and the
exact repeat skipped it. Enabling PLE row reuse reduced cold prefill reads from 92,736 to 24,282.
It preserved the cold output token IDs across the three trials and measured 3.816 s to the first
token versus 3.844 s with reuse off. Row reuse remains opt-in.

| Muse, 4,645-token fixture | Upstream `0fff1ae` | Updated PR |
|---|---:|---:|
| Cold first token | 8.307 s | 8.154 s |
| Snapshot time on the request path | 54 ms | 0.17 ms |
| First token after restart with a seven-token extension | 135 ms | 95 ms |
| Cached tokens after restart | 4,645 | 4,645 |

The updated build queued its snapshot before the first token and published the 167 MiB file a
median 25 ms after the first token. All three runs matched the live continuation and the cold reference.

The standalone MTP rerun again found fixed-width differences from direct greedy decoding.
The experimental timing-based policy varied between trials and remained slower than the
earlier acceptance-rate policy on both fixtures.

| Standalone MTP mode | Coding median tok/s | Prose median tok/s |
|---|---:|---:|
| Direct B=1 | 102.5 | 105.1 |
| Earlier acceptance-rate policy | 199.0 (exact) | 160.1 (diff at 13) |
| Timing-based experiment | 192.9 (diff at 108–120) | 148.0 (diff at 13) |

### Native Responses launcher benchmark

Both variants used the updated native Responses HUD from PR #3 with a 16K context and
Muse disk caching disabled. Each launcher task was run once per model and engine build.

| Workload | Upstream engine | Updated PR engine |
|---|---:|---:|
| Qwen4 exact repeat, 5,814 prompt tokens | 20–23 ms | 3 ms |
| Qwen4 fixed 1,024-token generation | 7.34 s | 7.63 s |
| Qwen4 launcher task | 28.21 s | 35.41 s |
| Muse long prompt, one output token | 9.02 s | 8.58 s |
| Muse launcher task | 63.22 s | 61.81 s |

The Qwen4 launcher response grew from 4,339 to 5,572 generated tokens. The generated Qwen4
launchers passed 21/24 cases with upstream and 23/24 with the PR on both Bash 3.2 and 5.3.
Both Qwen4 launchers accepted an overflowing context length. The two Muse launchers
passed 24/24 on both Bash versions.

## Review retest on upstream `2d8b215`

The Qwen4 multislot check now covers a divergent prefill that overwrites the original
suffix and is cancelled before saving a replacement snapshot. The check failed before
invalidating the newer checkpoint on rewind. With invalidation, the retry rebuilt the
suffix from the earlier snapshot and matched the original first token. The existing
exact-repeat fixture still reused all 5,796 tokens and matched all 96 generated tokens.

Muse restored all 4,645 cached tokens on both builds. On this newer upstream, the
32-token continuation after restart differed from the live continuation at the fifth
token on both builds. The live and restored sequences were identical across builds,
and the synchronous upstream writer and background writer produced byte-identical
175,127,196-byte snapshots for the same prompt.

## Merge retest on upstream `6980030`

On M5 Max, the Qwen4 exact-repeat test reused all 5,796 prompt tokens and
matched all 96 generated tokens. The divergent-prefill cancellation check
passed with ALU GEMV enabled and disabled. The Q4 fused two-slot check reported
the same slot 1 divergence on clean upstream and the merged build with either
setting.

With the upstream Muse startup restore fix from PR #8, the background writer
saved a 175,127,196-byte snapshot. Restart reused all 4,645 cached prompt tokens
and matched all 32 continuation tokens from both the live daemon and a cold run.
