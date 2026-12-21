"""Verify Muse disk-prefix restart parity with ANE warm-up and installed model weights."""

import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Muse-Glimmer-1.5-30B-INT4"


def encode(model, out, **request):
    result = subprocess.run(
        [sys.executable, str(ROOT / "engines/muse/muse_tok_bridge.py")],
        input=json.dumps({"out_file": str(out), **request}) + "\n",
        env={**os.environ, "MUSE_MODEL_DIR": str(model)},
        capture_output=True, text=True, check=True, timeout=30,
    )
    reply = json.loads(result.stdout.splitlines()[-1])
    if not reply["ok"]:
        raise RuntimeError(reply)


class MuseDaemon:
    def __init__(self, command, cache, log):
        self.command = command
        self.cache = cache
        self.log = log
        self.lines = Queue()

    def __enter__(self):
        env = {**os.environ, "FRANKENSTEIN_CACHE_DIR": str(self.cache), "FRANKENSTEIN_NO_DISK_CACHE": "0"}
        with self.log.open("w") as log:
            self.process = subprocess.Popen(
                self.command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
            )
        self.reader = Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        warmed = False
        try:
            for line in self.read_until("READY "):
                warmed |= "WARMING_3WAY_GPU_ANE_AMX_SILICON" in line
            if not warmed:
                raise RuntimeError("This test requires the Muse daemon's ANE warm-up path")
        except Exception:
            print(self.log.read_text(), file=sys.stderr)
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                self.process.stdin.write("QUIT\n")
                self.process.stdin.flush()
                self.process.wait(timeout=20)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        finally:
            self.reader.join()
            self.process.stdin.close()
            self.process.stdout.close()

    def read_stdout(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def read_until(self, prefix):
        deadline = time.monotonic() + 120
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except Empty as error:
                raise TimeoutError(f"Muse timed out waiting for {prefix!r}") from error
            if line is None:
                raise RuntimeError(f"Muse exited waiting for {prefix!r}\n{self.log.read_text()}")
            yield line
            if line.startswith(prefix):
                break

    def request(self, tag, budget, prompt):
        self.process.stdin.write(f"REQ {tag} {budget} 0.0 20 3 BENCH {prompt}\n")
        self.process.stdin.flush()
        tokens = []
        for line in self.read_until(f"DONE {tag} "):
            if line.startswith(f"TOK {tag} "):
                tokens.append(int(line.split()[2]))
        fields = line.split()
        return tokens, int(fields[3]), int(fields[4]), fields[2]


def verify_restart(build, models):
    model = models / MODEL
    draft = models / (MODEL + "-assistant")
    command = [
        str(build / "muse_engine"), "--model-dir", str(model), "--draft-dir", str(draft),
        "--metallib", str(build / "muse_kernels.metallib"), "--daemon", "--frankenstein",
        "--max-ctx", "16384", "--chunk-size", "512",
    ]
    with TemporaryDirectory(prefix="muse-restart-test-") as directory:
        path = Path(directory)
        warm, prompt, extension = (path / name for name in ("warm.bin", "prompt.bin", "append.bin"))
        for out, content in [
            (warm, "Answer only with the number: 6 times 7."),
            (prompt, "Use this registry to list the labels for the first five projects.\n\n" + "\n".join(
                f"Record {i:03d}: project=workshop-{i:03d}; component=component-{i % 19:02d}; "
                f"status=validated; label=Slate-{i:03d}-K." for i in range(160)
            )),
        ]:
            encode(model, out, op="encode_chat", messages=[{"role": "user", "content": content}], reasoning_effort="low")
        encode(model, extension, op="encode_raw", prompt="The labels are:\n1.")
        extension.write_bytes(prompt.read_bytes() + extension.read_bytes())

        cache, restart = path / "cache", path / "restart"
        restart.mkdir()
        snapshot = cache / "muse_kv_v1.bin"
        with MuseDaemon(command, cache, path / "live.log") as daemon:
            daemon.request("warmup", 1, warm)
            _, prefix, _, _ = daemon.request("prefix", 1, prompt)
            deadline = time.monotonic() + 10
            while not snapshot.is_file() and time.monotonic() < deadline:
                time.sleep(0.005)
            # Preserve the original snapshot before the live continuation replaces it.
            os.link(snapshot, restart / snapshot.name)
            live = daemon.request("live", 32, extension)
        with MuseDaemon(command, restart, path / "restart.log") as daemon:
            restored = daemon.request("restored", 32, extension)

        if prefix < 2048 or live[2] != prefix or restored[2] != prefix or len(live[0]) != 32 or live != restored:
            raise AssertionError(f"Muse restart continuation differs for {prefix} cached tokens\nlive={live}\nrestored={restored}")
        print(f"Muse restart reused {prefix} cached tokens and matched all 32 live token IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path(os.environ.get("FRANKENSTEIN_BUILD_DIR") or ROOT / "build"))
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("FRANKENSTEIN_MODELS_DIR") or ROOT / "models"))
    args = parser.parse_args()
    verify_restart(args.build_dir.resolve(), args.models_dir.resolve())
