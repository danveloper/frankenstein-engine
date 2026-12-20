"""Shared native REQ protocol and wall-clock timing for engine benchmarks."""

import json
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import time


class EngineDaemon:
    def __init__(self, command, log_path, env=None):
        self.command = command
        self.log_path = log_path
        self.env = env
        self.lines = Queue()
        self.ssd_reads = 0
        self.rt_queries = 0

    def __enter__(self):
        self.log = self.log_path.open("w")
        try:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, env=self.env, text=True, bufsize=1)
        except BaseException:
            self.log.close()
            raise
        self.reader = Thread(target=self._read_stdout, daemon=True)
        self.reader.start()
        try:
            deadline = time.monotonic() + 120
            while True:
                _, line = self._wait_line(deadline)
                if line.startswith("READY "):
                    self.hardware = json.loads(line[6:])
                    return self
        except BaseException:
            self.close()
            print(self.log_path.read_text(errors="replace")[-5000:], file=sys.stderr)
            raise

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        if exc_type is not None:
            print(self.log_path.read_text(errors="replace")[-5000:], file=sys.stderr)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("QUIT\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise
            finally:
                self._close_pipes()
        else:
            self._close_pipes()

    def _close_pipes(self):
        self.reader.join()
        self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()

    def _read_stdout(self):
        for line in self.process.stdout:
            if line.strip():
                self.lines.put((time.monotonic(), line.rstrip()))
        self.lines.put((time.monotonic(), ""))

    def _wait_line(self, deadline):
        try:
            stamp, line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
        except Empty as exc:
            raise TimeoutError("Engine daemon timed out") from exc
        if not line:
            raise RuntimeError(f"Engine daemon closed stdout (exit {self.process.poll()})")
        return stamp, line

    def request(self, tag, limit, token_file, spec_k=3, client_tag="BENCH"):
        start = time.monotonic()
        self.process.stdin.write(f"REQ {tag} {limit} 0.0 20 {spec_k} {client_tag} {token_file}\n")
        self.process.stdin.flush()
        deadline = start + 120
        first = None
        tokens = []
        start_reads = self.ssd_reads
        rt_probe_ms = 0.0
        prefill_reads = 0
        while True:
            stamp, line = self._wait_line(deadline)
            if line.startswith("TELEM ") and "ssd_reads" in line:
                telem = json.loads(line[6:])
                self.ssd_reads = telem["ssd_reads"]
                self.rt_queries = telem["rt_queries"]
                if telem.get("phase") == "RT_BVH":
                    rt_probe_ms += telem["gpu_ms"]
            if line.startswith(f"TOK {tag} "):
                tokens.append(int(line.split()[2]))
                if first is None:
                    first = stamp
                    prefill_reads = self.ssd_reads - start_reads
            if line.startswith(f"DONE {tag} "):
                fields = line.split()
                return {"prompt_tokens": int(fields[3]), "cached_tokens": int(fields[4]),
                        "generation_tokens": int(fields[5]), "ttft_s": (first or stamp) - start,
                        "elapsed_s": stamp - start, "finish": fields[2], "tokens": tokens,
                        "prefill_ssd_reads": prefill_reads, "rt_queries": self.rt_queries,
                        "rt_probe_ms": rt_probe_ms}
