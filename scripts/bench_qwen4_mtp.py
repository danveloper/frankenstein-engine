#!/usr/bin/env python3
"""Compare Qwen4 greedy decode with fixed-width and adaptive MTP."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from bench_qwen4_prefix import ROOT, WEIGHTS, encode


PROMPTS = {
    "code": "Write a Python class for an LRU cache with get and put operations. Include type hints, "
            "explain the time complexity, and show an example. Use only the standard library.",
    "prose": "Write a detailed, friendly explanation of why a telescope can see galaxies from the distant "
             "past. Use four paragraphs and include an everyday analogy.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if min(args.max_tokens, args.trials) < 1:
        parser.error("trials and max-tokens must be positive")

    build = args.build_dir.resolve()
    weights = args.models_dir.resolve() / WEIGHTS
    command = [str(build / "qwen4_engine"), "--weights", str(weights),
               "--metallib", str(build / "qwen4_kernels.metallib"), "--fast-q4", "--frankenstein",
               "--bench-mtp-k", "--max-ctx", "16384", "--kv-quant", "q4", "--chunk-size", "1024",
               "--max-tokens", str(args.max_tokens)]
    with tempfile.TemporaryDirectory(prefix="bench-qwen-mtp-") as tmp:
        for name, prompt in PROMPTS.items():
            path = Path(tmp) / f"{name}.bin"
            encode(weights, {"op": "encode_chat", "messages": [{"role": "user", "content": prompt}],
                             "enable_thinking": False, "out_file": str(path)})
            for trial in range(1, args.trials + 1):
                print(f"{name} trial {trial}", flush=True)
                proc = subprocess.run([*command, "--tokens-file", str(path)], text=True, capture_output=True,
                                      check=False, timeout=120)
                if proc.returncode:
                    raise RuntimeError(proc.stdout[-3000:] + proc.stderr[-3000:])
                for line in proc.stderr.splitlines():
                    if line.startswith(("===", "  K |", "----+", *[f"  {k} |" for k in "0123456AT"])):
                        print(line, flush=True)


if __name__ == "__main__":
    main()
