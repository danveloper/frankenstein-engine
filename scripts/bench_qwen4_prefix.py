#!/usr/bin/env python3
"""Measure cold, repeated, and extended prompts over the Qwen4 daemon protocol."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from bench_daemon import EngineDaemon


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "Qwen4-35B-A3B-MXFP4xFP8"


def encode(weights, request):
    result = subprocess.run([sys.executable, str(ROOT / "engines/qwen4/qwen4_tok_bridge.py")],
                            input=json.dumps(request) + "\n", text=True, capture_output=True,
                            check=True, timeout=30, env={**os.environ, "QWEN4_WEIGHTS": str(weights)})
    reply = json.loads(result.stdout.splitlines()[-1])
    if not reply["ok"]:
        raise RuntimeError(reply["error"])


def benchmark(command, path, warmup, prompt, extension, budget):
    with EngineDaemon(command, path) as daemon:
        daemon.request("warmup", 1, warmup)
        cold = daemon.request("cold", budget, prompt)
        repeat = daemon.request("repeat", budget, prompt)
        appended = daemon.request("append", budget, extension)
        if not all(row["finish"] in ("stop", "length") and row["prompt_tokens"] > 0
                   for row in (cold, repeat, appended)) or not cold["tokens"] or not repeat["tokens"]:
            raise RuntimeError(f"Unexpected Qwen4 completions: {cold!r}, {repeat!r}, {appended!r}")
        return {"hardware": daemon.hardware, "cold": cold, "repeat": repeat, "append": appended,
                "exact_repeat": cold["tokens"] == repeat["tokens"] and cold["finish"] == repeat["finish"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--records", type=int, default=160, help="number of deterministic input records")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--rt-probe", action="store_true", help="enable the ray-tracing telemetry probe")
    parser.add_argument("--expect-repeat-hit", action="store_true", help="assert cache reuse and exact greedy replay")
    args = parser.parse_args()
    if min(args.records, args.max_tokens, args.trials) < 1:
        parser.error("records, max-tokens, and trials must be positive")

    weights = args.models_dir.resolve() / WEIGHTS
    command = [str(args.build_dir.resolve() / "qwen4_engine"), "--weights", str(weights),
               "--metallib", str(args.build_dir.resolve() / "qwen4_kernels.metallib"),
               "--daemon", "--frankenstein", "--fast-q4", "--max-ctx", "16384", "--kv-quant", "q4",
               "--chunk-size", "1024", "--mtp-k", "3"]
    if args.rt_probe:
        command.append("--rt-qsa")

    with tempfile.TemporaryDirectory(prefix="bench-qwen-prefix-") as tmp:
        path = Path(tmp)
        prompt, warmup, extension = (path / name for name in ("prompt.bin", "warm.bin", "append.bin"))
        records = "\n".join(f"Record {i:03d}: project=workshop-{i:03d}; component=component-{i % 19:02d}; "
                            f"status=validated; label=Slate-{i:03d}-K." for i in range(args.records))
        encode(weights, {"op": "encode_chat", "out_file": str(warmup), "messages": [
            {"role": "user", "content": "Answer only with the number: 6 times 7."}]})
        encode(weights, {"op": "encode_chat", "out_file": str(prompt), "messages": [
            {"role": "user", "content": "Use this registry to list the labels for the first five projects.\n\n" + records}]})
        encode(weights, {"op": "encode_raw", "out_file": str(extension), "prompt": "The labels are:\n1."})
        # Append token IDs directly so the benchmark presents an exact shared prefix.
        extension.write_bytes(prompt.read_bytes() + extension.read_bytes())
        if extension.stat().st_size // 4 + 32 >= 16384:
            parser.error("input is too long for the benchmark's 16K context")

        trials = []
        for i in range(args.trials):
            row = benchmark(command, path / "daemon.log", warmup, prompt, extension, args.max_tokens)
            trials.append(row)
            print(json.dumps({"trial": i + 1, **row}), flush=True)

    summary = {name: statistics.median(t[name]["ttft_s"] for t in trials)
               for name in ("cold", "repeat", "append")}
    print(json.dumps({"median_ttft_s": summary,
                      "median_cold_prefill_ssd_reads": statistics.median(t["cold"]["prefill_ssd_reads"] for t in trials),
                      "median_cold_rt_probe_ms": statistics.median(t["cold"]["rt_probe_ms"] for t in trials)}), flush=True)
    if args.expect_repeat_hit and any(
        not t["exact_repeat"] or t["repeat"]["cached_tokens"] != t["cold"]["prompt_tokens"]
        or t["append"]["cached_tokens"] < t["cold"]["prompt_tokens"]
        for t in trials
    ):
        raise SystemExit("Qwen4 repeat parity or prefix reuse failed")


if __name__ == "__main__":
    main()
