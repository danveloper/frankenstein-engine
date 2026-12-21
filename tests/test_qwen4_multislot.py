"""Check live two-slot greedy Qwen4 decode with installed weights.

Run after building Qwen4, using the project's Python environment.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench import Bridge, Daemon

MODEL = "Qwen4-35B-A3B-MXFP4xFP8"
BUDGET = 96
PROMPTS = (
    "Write a Python function that counts occurrences of each word in a Unicode string, "
    "ignores punctuation and case, and returns counts sorted by descending frequency. Include an example and tests.",
    "Write a Bash 3.2-compatible script that accepts a token count with optional k or m suffixes, "
    "rejects overflow before arithmetic, and tests the boundary values. Include comments.",
    "Explain how rainbows form. Use a numbered list and include a paragraph on double rainbows. Write at least 300 words.",
    "Write a short story about a lighthouse keeper repairing an old radio during a winter storm. "
    "Include dialogue and at least 300 words.",
)


def requests(daemon, prompts, fused_state):
    tokens = {tag: [] for tag in prompts}
    timestamps = {tag: [] for tag in prompts}
    done = {}
    fused = False

    def collect(stamp, line):
        nonlocal fused
        if line.startswith("TELEM "):
            data = json.loads(line[6:])
            fused |= data["phase"] == "FUSED" and sum(
                slot["state"] == fused_state for slot in data["slots"]
            ) == 2
        elif line.startswith("TOK "):
            _, tag, token, _ = line.split()
            tokens[tag].append(int(token))
            timestamps[tag].append(stamp)
        elif line.startswith("DONE "):
            _, tag, reason, *_ = line.split()
            done[tag] = reason

    daemon.p.stdin.writelines(
        f"REQ {tag} {BUDGET} 0.0 20 1 bench {prompt}\n" for tag, prompt in prompts.items()
    )
    daemon.p.stdin.flush()
    daemon.wait_for(lambda _: len(done) == len(prompts), timeout=90, collect=collect)
    if any(done[tag] != "length" or len(tokens[tag]) != BUDGET for tag in prompts):
        raise AssertionError(f"Expected {BUDGET} tokens per request, got {done} and {[len(t) for t in tokens.values()]}")
    return tokens, timestamps, fused


def run_trial(command, env, path, prompts, fused_state):
    serial = {}
    single_rates = []
    daemon = Daemon("qwen4", env, path / "serial.log", ready_timeout=120, command=command)
    try:
        for tag, file in prompts.items():
            tokens, times, _ = requests(daemon, {tag: file}, fused_state)
            serial.update(tokens)
            single_rates.append((BUDGET - 1) / (times[tag][-1] - times[tag][0]))
    finally:
        daemon.close()

    paired_rates = []
    failures = {}
    daemon = Daemon("qwen4", env, path / "paired.log", ready_timeout=120, command=command)
    try:
        tags = tuple(prompts)
        for offset in range(0, len(tags), 2):
            pair = {tag: prompts[tag] for tag in tags[offset:offset + 2]}
            tokens, times, fused = requests(daemon, pair, fused_state)
            if not fused:
                raise AssertionError(f"Both decode slots must reach the fused path for {tuple(pair)}")
            # Count tokens strictly within the window when both requests were decoding.
            start = max(stamps[0] for stamps in times.values())
            end = min(stamps[-1] for stamps in times.values())
            emitted = sum(start < stamp < end for stamps in times.values() for stamp in stamps)
            if emitted < BUDGET:
                raise AssertionError(f"Insufficient overlapping decode for {tuple(pair)}")
            paired_rates.append(emitted / (end - start))
            for tag in pair:
                first_diff = next((i for i, (a, b) in enumerate(zip(serial[tag], tokens[tag]), 1) if a != b), None)
                if first_diff is not None:
                    failures[tag] = first_diff
    finally:
        daemon.close()

    return {"serial_tps": round(median(single_rates), 2), "paired_tps": round(median(paired_rates), 2),
            "matched": len(prompts) - len(failures), "requests": len(prompts), "first_differences": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path(os.environ.get("FRANKENSTEIN_BUILD_DIR") or ROOT / "build"))
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("FRANKENSTEIN_MODELS_DIR") or ROOT / "models"))
    parser.add_argument("--kv-quant", choices=("q4", "fp16"), default="q4")
    parser.add_argument("--mtp", action="store_true", help="Compare fixed K=1 single-slot and fused MTP")
    parser.add_argument("--benchmark", action="store_true", help="Report rates even when a build diverges")
    args = parser.parse_args()

    weights = args.models_dir.resolve() / MODEL
    build = args.build_dir.resolve()
    command = [str(build / "qwen4_engine"), "--daemon", "--weights", str(weights),
               "--metallib", str(build / "qwen4_kernels.metallib"), "--fast-q4",
               "--max-ctx", "8192", "--kv-quant", args.kv_quant]
    if args.mtp:
        command += ["--mtp", "--mtp-k", "1"]
    fused_state = "FUSED-K1" if args.mtp else "FUSED"
    # Pin solo MTP to K=1 when enabled and plain K=0 otherwise. This bypasses
    # adaptive route selection, including the prompt-copy drafter.
    env = {**os.environ, "QWEN4_WEIGHTS": str(weights), "FRANKENSTEIN_QWEN_FORCE_K": "1"}
    with TemporaryDirectory(prefix="qwen4-multislot-") as directory:
        path = Path(directory)
        prompts = {}
        bridge = Bridge("qwen4", sys.executable, env)
        try:
            for index, content in enumerate(PROMPTS):
                tag = f"prompt-{index + 1}"
                prompts[tag] = path / f"{tag}.bin"
                bridge.call({"op": "encode_chat", "out_file": str(prompts[tag]),
                             "messages": [{"role": "user", "content": content}]})
        finally:
            bridge.close()
        result = run_trial(command, env, path, prompts, fused_state)

    print(json.dumps(result), flush=True)
    if result["first_differences"] and not args.benchmark:
        raise SystemExit("Qwen4 serial and fused two-slot continuations differ")


if __name__ == "__main__":
    main()
