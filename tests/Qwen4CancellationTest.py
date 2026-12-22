"""Run with .venv/bin/python3 tests/Qwen4CancellationTest.py after building qwen4.

Uses the Qwen4 model weights and a fresh daemon. Override the build directory
with FRANKENSTEIN_BUILD_DIR or the model directory with QWEN4_WEIGHTS.
"""

import json
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]


class LineProcess:
    def __init__(self, command, quit_line=None, env=None):
        self.command = command
        self.quit_line = quit_line
        self.env = env
        self.lines = Queue()

    def __enter__(self):
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self.env
        )
        self.reader = Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        return self

    def read_stdout(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def send(self, line):
        print(line, file=self.process.stdin, flush=True)

    def receive(self, deadline):
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise Empty
            line = self.lines.get(timeout=remaining)
        except Empty:
            raise TimeoutError(f"Timed out waiting for {self.command[0]}") from None
        if line is None:
            raise RuntimeError(f"{self.command[0]} closed stdout (status {self.process.poll()})")
        return line

    def __exit__(self, *exc):
        try:
            if self.quit_line and self.process.poll() is None:
                self.send(self.quit_line)
        except BrokenPipeError:
            pass
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join()
        self.process.stdout.close()


def tokenize(bridge, **request):
    bridge.send(json.dumps(request))
    result = json.loads(bridge.receive(monotonic() + 30))
    if result.get("ok") is not True:
        raise RuntimeError(f"Tokenizer rejected {request['op']}: {result}")
    return result


def completion(engine, request_id, prompt, limit, cancel=False):
    engine.send(f"REQ {request_id} {limit} 0 1 3 {request_id} {prompt}")
    tokens = []
    slot = None
    deadline = monotonic() + 60
    while True:
        try:
            line = engine.receive(deadline)
        except TimeoutError as error:
            raise TimeoutError(f"Timed out waiting for DONE {request_id}") from error
        event, _, payload = line.partition(" ")
        if event == "TELEM":
            for entry in json.loads(payload)["slots"]:
                if entry["client"] == request_id:
                    slot = entry["id"]
        elif event in ("TOK", "DONE"):
            event_id, *fields = payload.split()
            if event_id != request_id:
                continue
            if event == "DONE":
                reason, _, cached, *_ = fields
                return tokens, slot, reason, int(cached)
            tokens.append(int(fields[0]))
            if cancel and len(tokens) == 1:
                engine.send(f"CANCEL {request_id}")


def main():
    build = Path(os.getenv("FRANKENSTEIN_BUILD_DIR", ROOT / "build")).resolve()
    models = Path(os.getenv("FRANKENSTEIN_MODELS_DIR", ROOT / "models"))
    weights = Path(os.getenv("QWEN4_WEIGHTS", models / "Qwen4-35B-A3B-MXFP4xFP8")).resolve()
    engine_command = [
        str(build / "qwen4_engine"), "--weights", str(weights),
        "--metallib", str(build / "qwen4_kernels.metallib"),
        "--daemon", "--fast-q4", "--frankenstein", "--mtp-k", "3",
        "--max-ctx", "16384", "--kv-quant", "q4", "--chunk-size", "1024",
    ]
    bridge_command = [sys.executable, str(ROOT / "engines/qwen4/qwen4_tok_bridge.py")]
    stage = "SETUP FAILURE"
    try:
        with TemporaryDirectory() as directory, LineProcess(
            bridge_command, env={**os.environ, "QWEN4_WEIGHTS": str(weights)}
        ) as bridge:
            if not json.loads(bridge.receive(monotonic() + 30)).get("ready"):
                raise RuntimeError("Tokenizer did not report ready")
            first = Path(directory) / "first.bin"
            suffix = Path(directory) / "suffix.bin"
            prompt = tokenize(
                bridge, op="encode_chat", out_file=str(first), enable_thinking=False,
                messages=[{"role": "user", "content": (
                    "Print the numbers from 1 to 1000 in order, separated by commas. "
                    "Start immediately with the number 1 and continue through 1000."
                )}],
            )
            tokenize(
                bridge, op="encode_raw", out_file=str(suffix),
                prompt=("<|im_end|>\n<|im_start|>user\nWhat is 2 + 2? "
                        "Reply with only the digit.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
            )
            with LineProcess(engine_command, quit_line="QUIT") as engine:
                deadline = monotonic() + 120
                while monotonic() < deadline:
                    line = engine.receive(deadline)
                    if line.startswith(("BOOT ", "READY ")):
                        print(line, flush=True)
                    if line.startswith("READY "):
                        ready = json.loads(line.removeprefix("READY "))
                        if ready["max_slots"] < 2:
                            raise RuntimeError("Slot reuse test requires at least two daemon slots")
                        break
                else:
                    raise TimeoutError("Engine did not report READY")

                stage = "TEST FAILURE"
                tokens, slot, reason, _ = completion(engine, "first", first, 2048, cancel=True)
                print(f"first: {reason}, slot {slot}, {len(tokens)} streamed tokens", flush=True)
                if not tokens or slot is None or reason != "cancelled":
                    raise AssertionError(
                        "First request must stream output, report its slot, and finish as cancelled"
                    )

                # Keep the exact token prefix so the daemon prefers this warm slot to an empty one.
                second = Path(directory) / "second.bin"
                generated = struct.pack(f"<{len(tokens)}I", *tokens)
                second.write_bytes(first.read_bytes() + generated + suffix.read_bytes())
                tokens, reused_slot, reason, cached = completion(engine, "second", second, 16)
                reply = tokenize(bridge, op="decode", ids=tokens)["text"].strip()
                print(f"second: {reason}, slot {reused_slot}, {cached} cached tokens, {reply = }")
                if reason != "stop":
                    raise AssertionError(f"Second request ended with {reason!r}")
                if reused_slot != slot:
                    raise AssertionError(f"Second request used slot {reused_slot}, expected {slot}")
                if cached < prompt["n_tokens"]:
                    raise AssertionError(f"Second request reused only {cached} tokens")
                if reply != "4":
                    raise AssertionError(f"Second request returned {reply!r}, expected '4'")
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        print(f"{stage}: {error}", file=sys.stderr)
        return 1
    print("Qwen4 cancellation and slot reuse passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
