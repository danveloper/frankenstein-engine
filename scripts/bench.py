#!/usr/bin/env python3
"""Daemon-mode benchmark for the Frankenstein engines (Muse, Qwen4 and Nemotron).

Starts one engine daemon per configuration (through ./run.sh --headless ... -- --daemon) and
talks to it over the same stdin/stdout protocol the HUD uses. For each configuration it measures:

  * prefill speed  = prompt tokens / time to first token, on a short (~2K) and a long (~6K-16K)
                     prompt. The daemon's own DONE prefill figure covers only the last chunk, so it
                     is not used.
  * decode speed   = (generated tokens - 1) / (time of last token - time of first token), greedy.

Every request uses a different variant of its prompt (one token of the system message is
replaced, so requests share at most a 3-8 token prefix) and Muse and Nemotron run with
--no-disk-cache, so no prefix or KV cache can hit. Nemotron's hardware-profile knobs are
NEM_WIDE_GEMV, NEM_WIDE_MOE and NEM_WIDE_LARGE_B (decode / verify kernels). Muse also runs with --wait-ane, so the ANE
fleet is loaded (and compiled, the first time a tile count is used) before READY.

Prompt token files are generated on first use from this repository's own source text with the
model's tokenizer bridge (engines/<model>/*_tok_bridge.py, run with FRANKENSTEIN_PYTHON or
.venv/bin/python3), and cached under <build dir>/bench/<model>/.

Configurations are sets of FRANKENSTEIN_* environment overrides, so no rebuild is needed.

Shared machines: set FRANKENSTEIN_BENCH_LOCK=<path> (or --lock) and each configuration (one
daemon session) and each parity run is wrapped in an exclusive flock(2) on that file, compatible
with `/usr/bin/lockf -k <path> ...`. The lock is released between configurations.

Busy GPU: before each engine launch the GPU's utilization is sampled. If another app keeps it
above --gpu-max (default 20%), the busiest GPU clients are named and the launch waits up to
--gpu-wait seconds for it to go idle (FRANKENSTEIN_BENCH_GPU_MAX / _GPU_WAIT; 0 disables).

Examples:
  scripts/bench.py --model muse                                  # current profile, 2 reps
  scripts/bench.py --model muse --set MUSE_ANE_FFN_TILES=6 --set MUSE_TWO_STEP=0
  scripts/bench.py --model muse --configs '[{}, {"MUSE_ANE_FFN_TILES": 4}]' --reps 3 --long 16384
  scripts/bench.py --model muse --parity --set MUSE_TENSOR_OPS=0  # CLI --test-parity top-5
  scripts/bench.py --model qwen4 --reps 1 --long 6144

Output: one JSON object per configuration on stdout (or --json FILE), plus a summary table on
stderr. This module is also imported by scripts/calibrate.py.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import queue
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "muse": {
        "bridge": "engines/muse/muse_tok_bridge.py",
        "chat_extra": {"reasoning_effort": "low"},
        "daemon_args": ["--daemon", "--no-disk-cache", "--wait-ane"],
        "req_fields": "0.000 0 15",     # temp top_k spec_k (DFlash block)
        "variant_pos": 4,               # first token of the system message text: <bos> <|start|> system <|message|> [x]
        "tag": "Muse",
    },
    "qwen4": {
        "bridge": "engines/qwen4/qwen4_tok_bridge.py",
        "chat_extra": {},
        # as the HUD launches it, with a smaller context to keep memory down; MTP depth from the profile
        "daemon_args": ["--daemon", "--kv-quant", "q4", "--chunk-size", "1024", "--max-ctx", "65536"],
        "req_fields": "0.000 0 0",      # temp top_k mtp_k (0 = profile default)
        "variant_pos": 3,               # first token of the system message text: <|im_start|> system \n [x]
        "tag": "Qwen4",
    },
    "nemotron": {
        "bridge": "engines/nemotron/nemotron_tok_bridge.py",
        "chat_extra": {"enable_thinking": False},
        "daemon_args": ["--daemon", "--no-disk-cache"],
        "req_fields": "0.000 0 0",      # temp top_k spec_k (unused: EAGLE-3 / n-gram depth is adaptive)
        # the system message is empty: <|im_start|> system \n <|im_end|> \n <|im_start|> user \n [x]
        "variant_pos": 8,
        "tag": "Nemotron",
    },
}

# Knobs that can be set per configuration (FRANKENSTEIN_<name>); mirrors knobTable() in
# engines/common/hw_profile.h.
KNOBS = ["MUSE_ANE_FFN_TILES", "MUSE_AMX_FFN_DIM", "MUSE_AMX_FFN_DIM_2S", "MUSE_TWO_STEP",
         "MUSE_AMX_OPROJ_DIM", "MUSE_FABRIC_MIN_B", "AMX_WORKERS", "MUSE_TENSOR_OPS",
         "MUSE_B16_SPLITK", "MUSE_B16_COOP", "MUSE_TENSOR_ATTN", "MUSE_WIDE_BF16", "MUSE_FUSED_SPEC", "NEM_WIDE_GEMV", "NEM_WIDE_MOE",
         "NEM_WIDE_LARGE_B", "QWEN_MTP_K", "QWEN_ANE", "QWEN_AMX", "QWEN_ALU_GEMV", "GPU_PEAK_TFLOPS", "MEM_BW_GBS"]

DECODE_PROMPT = ("Write a Python function that parses an ISO-8601 duration string like 'P3DT4H12M' "
                 "into total seconds, with docstring and unit tests.")
SUMMARY_PREFIX = "Summarize what this code does:\n\n"
CORPUS_FILES = ["engines/qwen4/qwen4_engine.mm", "engines/muse/muse_engine.mm",
                "engines/qwen4/qwen4_kernels.metal", "engines/muse/muse_kernels.metal"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def default_build_dir():
    return Path(os.environ.get("FRANKENSTEIN_BUILD_DIR") or ROOT / "build")


def ensure_built(build_dir=None):
    """run.sh builds everything when the HUD binary is missing; do that here, before the machine
    lock is taken, rather than inside a timed, locked engine launch (builds need no lock)."""
    build_dir = Path(build_dir or default_build_dir())
    if not (build_dir / "FrankensteinHUD.app/Contents/MacOS/FrankensteinHUD").exists():
        log(f"[bench] binaries missing in {build_dir}; building")
        env = dict(os.environ, FRANKENSTEIN_BUILD_DIR=str(build_dir))
        subprocess.run([str(ROOT / "scripts/build.sh"), "all"], env=env, check=True, stdout=sys.stderr)


def default_python():
    for cand in (os.environ.get("FRANKENSTEIN_PYTHON"), str(ROOT / ".venv/bin/python3")):
        if cand and os.access(cand, os.X_OK):
            return cand
    return sys.executable


# ----------------------------------------------------------------------------------------------
# Machine-wide lock (flock, same as /usr/bin/lockf)
# ----------------------------------------------------------------------------------------------
@contextlib.contextmanager
def machine_lock(path, what=""):
    """Hold an exclusive flock on `path` for the duration. No-op when path is empty."""
    if not path:
        yield 0.0
        return
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    t0 = time.time()
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"[bench] waiting for machine lock {path}" + (f" ({what})" if what else ""))
            fcntl.flock(fd, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1:
            log(f"[bench] got machine lock after {waited:.0f}s")
        yield waited
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ----------------------------------------------------------------------------------------------
# GPU pre-flight: is something else keeping the GPU busy?
# ----------------------------------------------------------------------------------------------
# Another app that renders continuously (a game engine, a 3D editor, another local LLM) can halve
# measured throughput without any sign in the engine logs. Before each engine launch, with the
# machine lock held, sample the GPU's "Device Utilization %" (IORegistry, no root needed); if it is
# above GPU_MAX, name the busiest GPU clients and wait up to GPU_WAIT seconds for it to drop.
GPU_MAX = float(os.environ.get("FRANKENSTEIN_BENCH_GPU_MAX", "20"))    # percent; 0 disables the check
GPU_WAIT = float(os.environ.get("FRANKENSTEIN_BENCH_GPU_WAIT", "120"))  # seconds to wait for idle


def _ioreg(*args):
    try:
        return subprocess.run(["/usr/sbin/ioreg", *args], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_utilization(samples=5, interval=0.5):
    """Median GPU 'Device Utilization %' over a few samples, or None if it cannot be read."""
    vals = []
    for i in range(samples):
        m = re.findall(r'"Device Utilization %"=(\d+)', _ioreg("-r", "-c", "IOAccelerator", "-d", "1", "-w0"))
        if m:
            vals.append(max(int(x) for x in m))
        if i + 1 < samples:
            time.sleep(interval)
    return med(vals) if vals else None


def gpu_clients(window=3.0, top=3):
    """Processes using the most GPU time over `window` seconds: [(percent, pid, name)]."""
    def snap():
        out, t, who = {}, 0, None
        for line in _ioreg("-l", "-w0").splitlines() + ["+-o "]:
            if "+-o " in line:
                if t and who:
                    out[who] = out.get(who, 0) + t
                t, who = 0, None
                continue
            m = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"', line)
            if m:
                who = (int(m.group(1)), m.group(2))
            t += sum(int(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', line))
        return out
    a = snap()
    time.sleep(window)
    b = snap()
    busy = sorted(((v - a.get(k, 0)) / 1e9 / window * 100.0, k[0], k[1]) for k, v in b.items())
    return [(round(p, 1), pid, name) for p, pid, name in reversed(busy[-top:]) if p >= 1.0]


def gpu_preflight(tag=""):
    """Returns the GPU utilization measured just before launching (None if unknown or disabled)."""
    if GPU_MAX <= 0:
        return None
    util = gpu_utilization()
    if util is None or util <= GPU_MAX:
        return util
    who = ", ".join(f"{name} (pid {pid}, {pct}%)" for pct, pid, name in gpu_clients()) or "unknown"
    log(f"[bench] GPU is {util:.0f}% busy before {tag or 'launch'}; busiest clients: {who}")
    t0 = time.time()
    while time.time() - t0 < GPU_WAIT:
        time.sleep(5)
        util = gpu_utilization()
        if util is not None and util <= GPU_MAX:
            log(f"[bench] GPU idle ({util:.0f}%) after {time.time() - t0:.0f}s")
            return util
    log(f"[bench] WARNING: GPU still {util:.0f}% busy after {GPU_WAIT:.0f}s; results for {tag or 'this run'} "
        f"will be low. Close the apps above, or set FRANKENSTEIN_BENCH_GPU_MAX=0 to skip this check.")
    return util


# ----------------------------------------------------------------------------------------------
# Prompt token files
# ----------------------------------------------------------------------------------------------
class Bridge:
    """The model's tokenizer bridge, spoken to over its JSON-lines protocol."""

    def __init__(self, model, python, env):
        script = ROOT / MODELS[model]["bridge"]
        self.p = subprocess.Popen([python, "-u", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
        hello = self.p.stdout.readline()
        if not hello:
            err = self.p.stderr.read()
            raise RuntimeError(f"tokenizer bridge {script} failed to start (python {python}):\n{err[-2000:]}")

    def call(self, req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("tokenizer bridge exited: " + self.p.stderr.read()[-2000:])
        r = json.loads(line)
        if not r.get("ok", False):
            raise RuntimeError(f"tokenizer bridge error: {r}")
        return r

    def close(self):
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def read_tok(path):
    b = Path(path).read_bytes()
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def write_tok(toks, path):
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(toks)}I", *toks))


def ensure_prompts(model, sizes, build_dir=None, models_dir=None, python=None, regen=False):
    """Return {name: token file path} for 'decode' and each target size in `sizes` (tokens).

    Long prompts are "Summarize what this code does" over this repo's own source text, trimmed
    so the chat-formatted prompt lands within ~3% of the requested size."""
    build_dir = Path(build_dir or default_build_dir())
    out = build_dir / "bench" / model
    out.mkdir(parents=True, exist_ok=True)
    corpus = "".join((ROOT / f).read_text(errors="replace") for f in CORPUS_FILES)
    want = {"decode": None, **{f"p{n}": n for n in sorted(set(sizes))}}
    manifest_path = out / "prompts.json"
    manifest = {}
    if manifest_path.exists() and not regen:
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {}
    paths = {name: out / f"{name}.tok" for name in want}
    missing = [n for n in want if regen or not paths[n].exists() or n not in manifest]
    if missing:
        env = dict(os.environ)
        env["FRANKENSTEIN_ROOT"] = str(ROOT)
        if models_dir:
            env["FRANKENSTEIN_MODELS_DIR"] = str(models_dir)
        python = python or default_python()
        log(f"[bench] building {model} prompt token files {missing} with {python}")
        br = Bridge(model, python, env)
        try:
            def encode(text, path):
                req = {"op": "encode_chat", "messages": [{"role": "user", "content": text}], "out_file": str(path)}
                req.update(MODELS[model]["chat_extra"])
                return br.call(req)["n_tokens"]

            for name in missing:
                n = want[name]
                if n is None:
                    got = encode(DECODE_PROMPT, paths[name])
                else:
                    chars = int(n * 3.2)  # first guess, then rescale by the measured chars/token
                    for _ in range(6):
                        chars = max(256, min(chars, len(corpus)))
                        got = encode(SUMMARY_PREFIX + corpus[:chars], paths[name])
                        if abs(got - n) <= max(16, n * 0.03) or chars == len(corpus):
                            break
                        chars = int(chars * n / max(got, 1))
                manifest[name] = {"tokens": got, "target": n}
                log(f"[bench]   {name}: {got} tokens")
        finally:
            br.close()
        manifest_path.write_text(json.dumps(manifest, indent=1))
    return {name: str(p) for name, p in paths.items()}


def variant(toks, k, pos=4):
    """Replace one token of the system message text, so no two requests share a prefix longer
    than `pos` tokens (no prefix/KV cache hit) while the chat template itself stays intact."""
    t = list(toks)
    t[pos] = 1000 + k
    return t


# ----------------------------------------------------------------------------------------------
# Engine environment
# ----------------------------------------------------------------------------------------------
def engine_env(knobs=None, hw_profile=None, hw_profile_file=None, build_dir=None, models_dir=None, clean=False):
    """Environment for one engine run. clean=True drops any FRANKENSTEIN_<KNOB> / profile
    selection inherited from the caller, so `knobs` fully defines the configuration."""
    env = dict(os.environ)
    if clean:
        for k in KNOBS:
            env.pop("FRANKENSTEIN_" + k, None)
        env.pop("FRANKENSTEIN_HW_PROFILE", None)
        env.pop("MUSE_NO_TWO_STEP", None)
    if hw_profile:
        env["FRANKENSTEIN_HW_PROFILE"] = hw_profile
    if hw_profile_file is not None:
        env["FRANKENSTEIN_HW_PROFILE_FILE"] = str(hw_profile_file)
    if build_dir:
        env["FRANKENSTEIN_BUILD_DIR"] = str(build_dir)
    if models_dir:
        env["FRANKENSTEIN_MODELS_DIR"] = str(models_dir)
    for k, v in (knobs or {}).items():
        env["FRANKENSTEIN_" + k.upper()] = str(int(v) if isinstance(v, bool) else v)
    return env


def print_hw_profile(model="muse", env=None, build_dir=None, hw_profile=None):
    """Run `<engine> --print-hw-profile` (no weights loaded) and return its key = value pairs."""
    build_dir = Path(build_dir or default_build_dir())
    exe = build_dir / ("muse_engine" if model == "muse" else "qwen4_engine")
    args = [str(exe), "--print-hw-profile"] + (["--hw-profile", hw_profile] if hw_profile else [])
    r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {r.stderr}")
    out = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    out["_notes"] = [l for l in r.stderr.splitlines() if l.strip()]
    return out


# ----------------------------------------------------------------------------------------------
# Daemon session
# ----------------------------------------------------------------------------------------------
class Daemon:
    def __init__(self, model, env, log_path, extra_args=(), ready_timeout=1200, *, command=None):
        self.model = model
        self.err = open(log_path, "w")
        self.log_path = log_path
        self.t_start = time.time()
        if command is None:
            args = MODELS[model]["daemon_args"] + list(extra_args)
            command = [str(ROOT / "run.sh"), "--headless", "--model", model, "--"] + args
        self.p = subprocess.Popen(command, cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        try:
            line = self.wait_for(lambda l: l.startswith("READY "), ready_timeout)
        except BaseException:
            self.close()   # never leave a half-loaded engine running past the machine lock
            raise
        self.load_s = time.time() - self.t_start
        try:
            self.ready = json.loads(line[6:])
        except Exception:
            self.ready = {}

    def _pump(self):
        # Reader thread: timestamps every stdout line as it arrives.
        for line in self.p.stdout:
            self.q.put((time.time(), line.rstrip("\n")))
        self.q.put((time.time(), None))

    def wait_for(self, pred, timeout, collect=None):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                t, line = self.q.get(timeout=2)
            except queue.Empty:
                if self.p.poll() is not None:
                    raise RuntimeError(f"engine exited with code {self.p.returncode} (log: {self.log_path})")
                continue
            if line is None:
                raise RuntimeError(f"engine closed stdout (log: {self.log_path})")
            if collect is not None:
                collect(t, line)
            if pred(line):
                return line
        raise TimeoutError(f"no response within {timeout}s (log: {self.log_path})")

    def req(self, rid, toks, max_tokens, tmpdir, timeout=1800):
        path = os.path.join(tmpdir, f"{rid}.tok")
        write_tok(toks, path)
        toks_out, times = [], []

        def collect(t, line):
            if line.startswith(f"TOK {rid} "):
                f = line.split()
                toks_out.append(int(f[2]))
                times.append(t)

        t0 = time.time()
        self.p.stdin.write(f"REQ {rid} {max_tokens} {MODELS[self.model]['req_fields']} bench {path}\n")
        self.p.stdin.flush()
        line = self.wait_for(lambda l: l.startswith(f"DONE {rid} "), timeout, collect)
        t_done = time.time()
        f = line.split()
        # DONE id reason promptToks cached gen lastChunkTps decodeTps
        prompt, cached, gen = int(f[3]), int(f[4]), int(f[5])
        ttft = (times[0] if times else t_done) - t0
        r = {"prompt": prompt, "cached": cached, "gen": gen, "ttft": round(ttft, 3),
             "pf_tps": round((prompt - cached) / max(ttft, 1e-6), 1), "tokens": toks_out[:64],
             "engine_dec_tps": float(f[7]) if len(f) > 7 else None}
        if len(times) >= 8:
            r["dec_tps"] = round((len(times) - 1) / max(times[-1] - times[0], 1e-6), 2)
        return r

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=90)
        except Exception:
            pass
        if self.p.poll() is None:  # only ever our own child, by PID
            self.p.kill()
            self.p.wait(timeout=30)
        self.err.close()


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def run_config(model, knobs=None, *, prompts, short="p2048", long="p6144", reps=2, decode_tokens=128,
               decode_reps=1, hw_profile=None, hw_profile_file=None, clean_env=False, build_dir=None,
               models_dir=None, lock=None, log_dir=None, label="", extra_args=()):
    """Benchmark one configuration in a fresh daemon. Returns a result dict (never raises for
    engine failures; check result['error'])."""
    knobs = dict(knobs or {})
    env = engine_env(knobs, hw_profile, hw_profile_file, build_dir, models_dir, clean=clean_env)
    log_dir = Path(log_dir or tempfile.mkdtemp(prefix="frank-bench-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = label or ("default" if not knobs else ",".join(f"{k}={v}" for k, v in sorted(knobs.items())))
    safe = hashlib.sha1(tag.encode()).hexdigest()[:10]
    log_path = str(log_dir / f"{model}-{safe}-{int(time.time())}.log")
    out = {"model": model, "label": tag, "knobs": knobs, "log": log_path,
           "pf_short": [], "pf_long": [], "dec": [], "first_tokens": {}}
    P_S, P_L, DEC = read_tok(prompts[short]), read_tok(prompts[long]), read_tok(prompts["decode"])
    vp = MODELS[model]["variant_pos"]
    ensure_built(build_dir)
    with machine_lock(lock, tag) as waited:
        out["lock_wait_s"] = round(waited, 1)
        out["gpu_busy_pct"] = gpu_preflight(tag)
        if out["gpu_busy_pct"] is not None and out["gpu_busy_pct"] > GPU_MAX > 0:
            out.setdefault("warnings", []).append(f"GPU {out['gpu_busy_pct']:.0f}% busy before launch")
        t0 = time.time()
        d = None
        try:
            with tempfile.TemporaryDirectory(prefix="frank-bench-req-") as td:
                d = Daemon(model, env, log_path, extra_args)
                out["load_s"] = round(d.load_s, 1)
                out["ready"] = {k: d.ready.get(k) for k in ("hw_profile", "tensor_ops", "amx", "ane_models")}
                d.req("warm", variant(P_S, 0, vp), 1, td)
                for r in range(reps):
                    a = d.req(f"s{r}", variant(P_S, 10 + r, vp), 1, td)
                    b = d.req(f"l{r}", variant(P_L, 20 + r, vp), 1, td)
                    out["pf_short"].append(a["pf_tps"])
                    out["pf_long"].append(b["pf_tps"])
                    out["first_tokens"][f"s{r}"] = a["tokens"][:1]
                    out["first_tokens"][f"l{r}"] = b["tokens"][:1]
                    out.setdefault("prompt_tokens", {"short": a["prompt"], "long": b["prompt"]})
                    if a["cached"] > 16 or b["cached"] > 16:  # the first variant_pos tokens may be shared
                        out.setdefault("warnings", []).append(f"cache hit on rep {r}: {a['cached']}/{b['cached']}")
                for r in range(decode_reps if decode_tokens else 0):
                    c = d.req(f"d{r}", variant(DEC, 30, vp), decode_tokens, td)
                    out["dec"].append(c.get("dec_tps"))
                    out["decode_tokens"] = c["tokens"]
                    out["decode_gen"] = c["gen"]
        except Exception as e:
            out["error"] = repr(e)
        finally:
            if d is not None:
                d.close()
        out["wall_s"] = round(time.time() - t0, 1)
    out["pf_short_med"], out["pf_long_med"], out["dec_med"] = med(out["pf_short"]), med(out["pf_long"]), med(out["dec"])
    try:
        tagword = f"[{MODELS[model]['tag']} HW]"
        out["hw_log"] = [l.rstrip() for l in open(log_path) if tagword in l]
    except OSError:
        out["hw_log"] = []
    return out


def run_parity(model, knobs=None, *, prompts, short="p2048", hw_profile=None, hw_profile_file=None,
               clean_env=False, build_dir=None, models_dir=None, lock=None, log_dir=None, label=""):
    """Muse: CLI prefill of the short prompt with --test-parity; returns the PARITY_LM_TOP5 list
    [(token, logit), ...] and the CLI prefill speed. (Qwen4 has no top-5 dump; the calibrator
    compares its greedy daemon tokens instead.)"""
    if model != "muse":
        raise ValueError("run_parity supports muse only")
    knobs = dict(knobs or {})
    env = engine_env(knobs, hw_profile, hw_profile_file, build_dir, models_dir, clean=clean_env)
    log_dir = Path(log_dir or tempfile.mkdtemp(prefix="frank-bench-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = label or ("default" if not knobs else ",".join(f"{k}={v}" for k, v in sorted(knobs.items())))
    log_path = log_dir / f"parity-{hashlib.sha1(tag.encode()).hexdigest()[:10]}-{int(time.time())}.log"
    out = {"label": tag, "knobs": knobs, "log": str(log_path)}
    cmd = [str(ROOT / "run.sh"), "--headless", "--model", "muse", "--", "--prompt-file", prompts[short],
           "--max-tokens", "1", "--chunk-size", "512", "--test-parity"]
    ensure_built(build_dir)
    with machine_lock(lock, "parity " + tag) as waited:
        out["lock_wait_s"] = round(waited, 1)
        with open(log_path, "w") as errf:
            p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=errf, text=True)
            try:
                stdout, _ = p.communicate(timeout=1200)
            except subprocess.TimeoutExpired:
                p.kill()
                stdout, _ = p.communicate()
                out["error"] = "timeout"
    for line in stdout.splitlines():
        if line.startswith("PARITY_LM_TOP5"):
            out["top5"] = [(int(a), float(b)) for a, b in (x.split(":") for x in line.split()[1:])]
        elif line.startswith("PREFILL "):
            f = line.split()
            try:
                out["cli_prefill_tps"] = float(f[f.index("tok/s)") - 1].lstrip("("))
            except (ValueError, IndexError):
                pass
    if "top5" not in out and "error" not in out:
        out["error"] = f"no PARITY_LM_TOP5 in output (exit {p.returncode}, log {log_path})"
    return out


def compare_top5(ref, got, mode="top5"):
    """mode "top5": same top-1 token and the same set of top-5 tokens (order inside the top 5 may
    swap between near-equal logits). mode "top1": same top-1 token only.
    Returns (ok, max |logit diff| over shared tokens)."""
    if not ref or not got:
        return False, None
    rt, gt = [t for t, _ in ref], [t for t, _ in got]
    ok = rt[0] == gt[0] and (mode == "top1" or set(rt) == set(gt))
    rv = dict(ref)
    diffs = [abs(rv[t] - v) for t, v in got if t in rv]
    return ok, (round(max(diffs), 4) if diffs else None)


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def parse_size(s):
    s = str(s).lower()
    return int(float(s[:-1]) * 1024) if s.endswith("k") else int(s)


def main():
    global GPU_MAX, GPU_WAIT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), default="muse")
    ap.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE",
                    help="FRANKENSTEIN_<KNOB> override for a single configuration (repeatable)")
    ap.add_argument("--configs", help="JSON list of {KNOB: value} configurations (an optional '_label' key names one)")
    ap.add_argument("--hw-profile", help="force a profile (FRANKENSTEIN_HW_PROFILE), e.g. m3-max, builtin, local")
    ap.add_argument("--hw-profile-file", help="calibrated profile file to use (FRANKENSTEIN_HW_PROFILE_FILE; 'none' disables)")
    ap.add_argument("--clean-env", action="store_true", help="ignore FRANKENSTEIN_<KNOB> variables from the caller's environment")
    ap.add_argument("--reps", type=int, default=2, help="short+long prefill repetitions per configuration (default 2)")
    ap.add_argument("--short", default="2048", help="short prompt size in tokens (default 2048)")
    ap.add_argument("--long", default="6144", help="long prompt size in tokens, e.g. 6144 or 16k (default 6144)")
    ap.add_argument("--decode-tokens", type=int, default=128, help="greedy decode length, 0 to skip (default 128)")
    ap.add_argument("--parity", action="store_true", help="Muse: also run the CLI --test-parity check per configuration")
    ap.add_argument("--lock", default=os.environ.get("FRANKENSTEIN_BENCH_LOCK", ""),
                    help="flock file held per configuration (default $FRANKENSTEIN_BENCH_LOCK)")
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--models-dir", default=os.environ.get("FRANKENSTEIN_MODELS_DIR"))
    ap.add_argument("--log-dir", default=None, help="where engine stderr logs go (default: a temp dir)")
    ap.add_argument("--json", help="append result lines to this file as well")
    ap.add_argument("--regen-prompts", action="store_true")
    ap.add_argument("--gpu-max", type=float, default=GPU_MAX,
                    help="GPU utilization %% above which a launch waits for the GPU to go idle; 0 disables "
                         "(default $FRANKENSTEIN_BENCH_GPU_MAX or 20)")
    ap.add_argument("--gpu-wait", type=float, default=GPU_WAIT,
                    help="seconds to wait for an idle GPU before measuring anyway (default 120)")
    a = ap.parse_args()
    GPU_MAX, GPU_WAIT = a.gpu_max, a.gpu_wait

    if a.configs:
        cfgs = json.loads(a.configs)
    else:
        cfg = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            cfg[k.strip().upper().removeprefix("FRANKENSTEIN_")] = v.strip()
        cfgs = [cfg]
    short_n, long_n = parse_size(a.short), parse_size(a.long)
    prompts = ensure_prompts(a.model, [short_n, long_n], a.build_dir, a.models_dir, regen=a.regen_prompts)
    rows = []
    for cfg in cfgs:
        cfg = dict(cfg)
        label = cfg.pop("_label", "")
        r = run_config(a.model, cfg, prompts=prompts, short=f"p{short_n}", long=f"p{long_n}", reps=a.reps,
                       decode_tokens=a.decode_tokens, hw_profile=a.hw_profile, hw_profile_file=a.hw_profile_file,
                       clean_env=a.clean_env, build_dir=a.build_dir, models_dir=a.models_dir, lock=a.lock,
                       log_dir=a.log_dir, label=label)
        if a.parity and a.model == "muse":
            r["parity"] = run_parity(a.model, cfg, prompts=prompts, short=f"p{short_n}", hw_profile=a.hw_profile,
                                     hw_profile_file=a.hw_profile_file, clean_env=a.clean_env,
                                     build_dir=a.build_dir, models_dir=a.models_dir, lock=a.lock,
                                     log_dir=a.log_dir, label=label)
        line = json.dumps(r)
        print(line, flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(line + "\n")
        rows.append(r)
        log(f"[bench] {r['label']}: prefill short {r['pf_short']} long {r['pf_long']} decode {r['dec']}"
            + (f"  ERROR {r['error']}" if r.get("error") else ""))

    log("")
    log(f"{'config':<48} {'pf short':>9} {'pf long':>9} {'decode':>8}  (medians, tok/s)")
    for r in rows:
        log(f"{r['label'][:48]:<48} {r['pf_short_med'] or '-':>9} {r['pf_long_med'] or '-':>9} {r['dec_med'] or '-':>8}"
            + "".join("  " + l.split("-> profile ")[-1] for l in r.get("hw_log", []) if "-> profile " in l))
    return 1 if any(r.get("error") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
