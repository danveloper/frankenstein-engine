#!/usr/bin/env python3
"""Measure Muse snapshot latency and verify exact continuation after restart."""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

from bench_daemon import EngineDaemon


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Muse-Glimmer-1.5-30B-INT4"


def encode(model, token_path, content, raw=False):
    request = {"out_file": str(token_path)}
    if raw:
        request.update(op="encode_raw", prompt=content)
    else:
        request.update(op="encode_chat", messages=[{"role": "user", "content": content}], reasoning_effort="low")
    result = subprocess.run([sys.executable, str(ROOT / "engines/muse/muse_tok_bridge.py")],
                            input=json.dumps(request) + "\n", text=True, capture_output=True,
                            check=True, timeout=30, env={**os.environ, "MUSE_MODEL_DIR": str(model)})
    reply = json.loads(result.stdout.splitlines()[-1])
    if not reply["ok"]:
        raise RuntimeError(reply["error"])


def trial(command, path, warmup, prompt, extension, budget):
    cache = path / "cache"
    snapshot = cache / "muse_kv_v1.bin"
    restart_cache = path / "restart"
    restart_cache.mkdir()
    env = {**os.environ, "FRANKENSTEIN_CACHE_DIR": str(cache), "FRANKENSTEIN_NO_DISK_CACHE": "0"}
    with EngineDaemon(command, path / "save.log", env) as daemon:
        daemon.request("warmup", 1, warmup)
        cold = daemon.request("cold", 1, prompt)
        if not cold["tokens"] or cold["prompt_tokens"] < 2048 or cold["cached_tokens"] > 256:
            raise RuntimeError(f"Expected a cold cacheable request: {cold!r}")
        start = time.monotonic()
        published_before_wait = snapshot.exists()
        while not snapshot.exists() and time.monotonic() - start < 10:
            time.sleep(0.005)
        snapshot_bytes = snapshot.stat().st_size
        publish_wait_ms = (time.monotonic() - start) * 1000
        os.link(snapshot, restart_cache / snapshot.name)
        live = daemon.request("live", budget, extension)
    matcher = re.search(r"\[Muse DiskKV\] (Queued|Saved) \d+-tok prefix.*? in ([0-9.]+) ms",
                        (path / "save.log").read_text())
    if matcher is None:
        raise RuntimeError("Could not find snapshot timing in the Muse daemon log")
    env["FRANKENSTEIN_CACHE_DIR"] = str(restart_cache)
    with EngineDaemon(command, path / "restore.log", env) as daemon:
        restored = daemon.request("restored", budget, extension)
    env["FRANKENSTEIN_NO_DISK_CACHE"] = "1"
    with EngineDaemon(command, path / "reference.log", env) as daemon:
        reference = daemon.request("reference", budget, extension)
    expected = cold["prompt_tokens"]
    if not live["tokens"] or live["tokens"] != restored["tokens"] or live["finish"] != restored["finish"]:
        raise RuntimeError(f"Restart continuation differs: live={live!r} restored={restored!r}")
    if restored["cached_tokens"] < expected or reference["cached_tokens"] != 0:
        raise RuntimeError(f"Expected at least {expected} restored tokens: {restored!r}, control={reference!r}")
    return {"cold": cold, "live": live, "restored": restored, "reference": reference,
            "matches_cold": restored["tokens"] == reference["tokens"] and restored["finish"] == reference["finish"],
            "snapshot_bytes": snapshot_bytes, "published_before_wait": published_before_wait,
            "publish_wait_ms": publish_wait_ms, "save_path_ms": float(matcher[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--records", type=int, default=160)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if min(args.records, args.trials, args.max_tokens) < 1:
        parser.error("records, trials, and max-tokens must be positive")

    model = args.models_dir.resolve() / MODEL
    build = args.build_dir.resolve()
    command = [str(build / "muse_engine"), "--model-dir", str(model), "--draft-dir", str(model) + "-assistant",
               "--metallib", str(build / "muse_kernels.metallib"), "--daemon", "--frankenstein",
               "--max-ctx", "16384", "--chunk-size", "512"]
    with tempfile.TemporaryDirectory(prefix="bench-muse-disk-kv-") as tmp:
        path = Path(tmp)
        prompt, warmup, extension = (path / name for name in ("prompt.bin", "warm.bin", "append.bin"))
        records = "\n".join(f"Record {i:03d}: project=workshop-{i:03d}; component=component-{i % 19:02d}; "
                            f"status=validated; label=Slate-{i:03d}-K." for i in range(args.records))
        encode(model, warmup, "Answer only with the number: 6 times 7.")
        encode(model, prompt, "Use this registry to list the labels for the first five projects.\n\n" + records)
        encode(model, extension, "The labels are:\n1.", raw=True)
        extension.write_bytes(prompt.read_bytes() + extension.read_bytes())
        if extension.stat().st_size // 4 + args.max_tokens + 32 >= 16384:
            parser.error("input is too long for the benchmark's 16K context")

        trials = []
        for i in range(args.trials):
            run_path = path / str(i)
            run_path.mkdir()
            row = trial(command, run_path, warmup, prompt, extension, args.max_tokens)
            trials.append(row)
            print(json.dumps({"trial": i + 1, **row}), flush=True)
    print(json.dumps({"median_ttft_s": {name: statistics.median(t[name]["ttft_s"] for t in trials)
                                       for name in ("cold", "live", "restored", "reference")},
                      "median_publish_wait_ms": statistics.median(t["publish_wait_ms"] for t in trials),
                      "median_save_path_ms": statistics.median(t["save_path_ms"] for t in trials)}))


if __name__ == "__main__":
    main()
