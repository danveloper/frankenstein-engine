#!/usr/bin/env python3
"""Self-calibration: sweep the hardware-profile knobs on this Mac and save the fastest settings
as a local calibrated profile, which the engines then load automatically.

  ./run.sh --calibrate [--model muse|qwen4|all] [--quick] [-- calibrate.py options]
  scripts/calibrate.py --model muse --quick

How it works (see docs/HW_PROFILES.md, "Adding a profile for another chip"):

 1. Ask the engine which profile it would use without any calibration
    (`--print-hw-profile --hw-profile builtin`). That built-in or derived profile is the baseline.
 2. Benchmark the baseline and a structured set of variants in daemon mode with scripts/bench.py.
    Each variant is a set of FRANKENSTEIN_* overrides, so nothing is rebuilt. The sweep is
    coarse-to-fine coordinate descent, one knob group at a time:
      Muse:  tensor-op GEMMs -> AMX split (+ worker count, full mode) -> two-step daemon
             prefill -> ANE tiles (coarse +-2, then +-1 around the best)
      Qwen4: ANE fleet -> AMX PLE offload -> MTP draft depth
 3. Score each configuration against the baseline:
        score = w_short * pf_short/base + w_long * pf_long/base + w_decode * decode/base
    with medians over all repetitions (default weights 0.35 / 0.45 / 0.20: prefill-heavy, decode
    as a tie-break). A configuration whose decode drops more than --decode-guard (8%) below the
    baseline is rejected.
 4. Noise: run-to-run variation is about +-5-10%, so a change has to beat the current choice by
    --min-gain (default 5% of the baseline score) to be adopted, and among configurations within
    that margin of the best, the one with the fewest changes from the baseline wins (then the one
    without AMX, then the higher score). The finalists and the baseline are then measured again in
    fresh daemons (interleaved) and the decision is re-made on the pooled samples.
 5. Correctness: Muse runs the CLI `--test-parity` prefill for the baseline and the winner and
    requires the same top-1 token and the same top-5 token set (--parity top1: top-1 only);
    Qwen4 requires the same first 16 greedy decode tokens as the baseline. A configuration that
    changes the output is rejected and the next-best one is tried.
 6. Write the profile file (default ~/.config/frankenstein-engine/hw_profile.conf, or
    $FRANKENSTEIN_HW_PROFILE_FILE, or --out). Knobs of a model that was not calibrated in this
    run are kept from an existing file for the same chip.

Every engine run takes the machine lock given by --lock / FRANKENSTEIN_BENCH_LOCK (one config at
a time), so a long sweep shares the machine with other jobs.
"""
import argparse
import datetime
import json
import os
import subprocess
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ROOT = bench.ROOT

MUSE_KNOBS = ["MUSE_TENSOR_OPS", "MUSE_TENSOR_ATTN", "MUSE_B16_COOP", "MUSE_B16_SPLITK", "MUSE_WIDE_BF16",
              "MUSE_AMX_FFN_DIM", "MUSE_AMX_OPROJ_DIM", "MUSE_AMX_FFN_DIM_2S",
              "AMX_WORKERS", "MUSE_TWO_STEP", "MUSE_ANE_FFN_TILES"]
QWEN_KNOBS = ["QWEN_ANE", "QWEN_AMX", "QWEN_MTP_K"]
MODEL_KNOBS = {"muse": MUSE_KNOBS, "qwen4": QWEN_KNOBS}
MODEL_KEY_PREFIX = {"muse": ("muse_", "amx_workers"), "qwen4": ("qwen_",)}

# Muse AMX presets: (AMX_FFN_DIM, AMX_OPROJ_DIM, AMX_FFN_DIM_2S)
AMX_PRESETS = {
    "off":   (0, 0, 0),
    "2s":    (0, 0, 3072),        # AMX only in the two-step B=1024 daemon steps
    "light": (3072, 2560, 3072),
    "stock": (4608, 2560, 6144),  # the original M3 Max split
}

MODES = {
    #          reps  long   decode confirm finalists
    "quick": dict(reps=2, long=6144, decode=128, confirm=1, finalists=2),
    "full":  dict(reps=3, long=16384, decode=256, confirm=2, finalists=3),
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def default_profile_path():
    e = os.environ.get("FRANKENSTEIN_HW_PROFILE_FILE", "")
    if e and e.strip().lower() not in ("none", "off", "0", "false"):
        return Path(e)
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "frankenstein-engine" / "hw_profile.conf"


def read_profile_file(path):
    kv = []
    try:
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0]
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip():
                    kv.append((k.strip(), v.strip()))
    except OSError:
        pass
    return kv


def git_rev():
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return rev + ("-dirty" if dirty else "") if rev else "unknown"
    except Exception:
        return "unknown"


def parse_weights(s):
    w = {"pf_short": 0.35, "pf_long": 0.45, "decode": 0.20}
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip()
            if k not in w:
                raise SystemExit(f"unknown weight '{k}' (use pf_short, pf_long, decode)")
            w[k] = float(v)
    tot = sum(w.values())
    if tot <= 0:
        raise SystemExit("weights must sum to > 0")
    return {k: v / tot for k, v in w.items()}


class Calibrator:
    def __init__(self, model, args, base_profile, hwinfo):
        self.model = model
        self.a = args
        self.mode = MODES["quick" if args.quick else "full"].copy()
        if args.reps:
            self.mode["reps"] = args.reps
        if args.long:
            self.mode["long"] = bench.parse_size(args.long)
        self.knobs = MODEL_KNOBS[model]
        self.base = {k: int(float(base_profile[k.lower()])) for k in self.knobs}
        self.base_name = base_profile.get("profile", "?")
        self.hw = hwinfo
        self.weights = parse_weights(args.weights)
        self.results = {}   # key -> list of bench results
        self.order = []     # keys in measurement order
        self.parity = {}
        self.t0 = time.time()
        self.n_runs = 0

    # ---------------- configuration helpers ----------------
    def canon(self, cfg):
        c = dict(self.base)
        c.update(cfg)
        if self.model == "muse":
            if c["MUSE_AMX_FFN_DIM"] == 0 or c["MUSE_AMX_OPROJ_DIM"] == 0:   # engine couples these
                c["MUSE_AMX_FFN_DIM"] = c["MUSE_AMX_OPROJ_DIM"] = 0
            if c["MUSE_AMX_FFN_DIM"] == 0 and c["MUSE_AMX_FFN_DIM_2S"] == 0:  # no AMX: workers unused
                c["AMX_WORKERS"] = self.base["AMX_WORKERS"]
            if not self.hw.get("tensor_ops_supported"):
                c["MUSE_TENSOR_OPS"] = 0
                c["MUSE_TENSOR_ATTN"] = 0
            if not c["MUSE_TENSOR_OPS"]:                     # engine forces these off without tensor ops
                c["MUSE_B16_COOP"] = c["MUSE_B16_SPLITK"] = 0
        return c

    def key(self, cfg):
        c = self.canon(cfg)
        return tuple(c[k] for k in self.knobs)

    def cfg_of(self, key):
        return dict(zip(self.knobs, key))

    def diff(self, key):
        c = self.cfg_of(key)
        return {k: v for k, v in c.items() if v != self.base[k]}

    def label(self, key):
        d = self.diff(key)
        return "default" if not d else ",".join(f"{k}={v}" for k, v in d.items())

    def amx_on(self, key):
        c = self.cfg_of(key)
        if self.model == "muse":
            return bool(c["MUSE_AMX_FFN_DIM"] or c["MUSE_AMX_FFN_DIM_2S"])
        return bool(c["QWEN_AMX"])

    # ---------------- measurement ----------------
    def measure(self, cfg, why=""):
        key = self.key(cfg)
        lab = self.label(key)
        self.n_runs += 1
        log(f"[calibrate] {self.model} run {self.n_runs}: {lab}" + (f"  ({why})" if why else "")
            + f"  [{(time.time() - self.t0) / 60:.1f} min elapsed]")
        m = self.mode
        r = bench.run_config(self.model, self.cfg_of(key), prompts=self.prompts, short=f"p{self.a.short}",
                             long=f"p{m['long']}", reps=m["reps"], decode_tokens=m["decode"],
                             hw_profile="builtin", hw_profile_file="none", clean_env=True,
                             build_dir=self.a.build_dir, models_dir=self.a.models_dir, lock=self.a.lock,
                             log_dir=self.log_dir, label=lab)
        self.results.setdefault(key, []).append(r)
        if key not in self.order:
            self.order.append(key)
        with open(self.log_dir / "runs.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        if r.get("error"):
            log(f"[calibrate]   ERROR: {r['error']}")
        else:
            s = self.score(key)
            log(f"[calibrate]   prefill {r['prompt_tokens']['short']} tok: {r['pf_short']}  "
                f"{r['prompt_tokens']['long']} tok: {r['pf_long']}  decode: {r['dec']}  "
                f"(load {r.get('load_s')}s, wall {r.get('wall_s')}s, lock wait {r.get('lock_wait_s')}s)"
                + (f"  score {s:.3f}" if s is not None else ""))
        return key

    def ensure(self, cfg, why=""):
        key = self.key(cfg)
        if key in self.results:
            return key
        return self.measure(cfg, why)

    def stats(self, key):
        rs = [r for r in self.results.get(key, []) if not r.get("error")]
        if not rs:
            return None
        cat = lambda f: [x for r in rs for x in r[f] if x is not None]
        return {"pf_short": bench.med(cat("pf_short")), "pf_long": bench.med(cat("pf_long")),
                "decode": bench.med(cat("dec")), "n": len(cat("pf_long")), "launches": len(rs)}

    def score(self, key):
        s, b = self.stats(key), self.stats(self.key({}))
        if not s or not b:
            return None
        tot = 0.0
        for k, w in self.weights.items():
            if w == 0:
                continue
            if not s[k] or not b[k]:
                return None
            tot += w * s[k] / b[k]
        return tot

    def rejected(self, key):
        """Reason a configuration may not be picked, or None."""
        s, b = self.stats(key), self.stats(self.key({}))
        if not s:
            return "failed"
        if key in self.parity and not self.parity[key]["ok"]:
            return "changes output: " + self.parity[key]["why"]
        if b and b["decode"] and s["decode"] and s["decode"] < b["decode"] * (1 - self.a.decode_guard):
            return f"decode {s['decode']} < {1 - self.a.decode_guard:.2f} x baseline {b['decode']}"
        if self.model == "qwen4" and key != self.key({}):
            ok, why = self.same_tokens(key)
            if not ok:
                return "changes output: " + why
        return None

    def same_tokens(self, key, n=16):
        base = [r for r in self.results.get(self.key({}), []) if not r.get("error")]
        mine = [r for r in self.results.get(key, []) if not r.get("error")]
        if not base or not mine:
            return False, "no data"
        b, m = base[0], mine[0]
        bt, mt = b.get("decode_tokens", [])[:n], m.get("decode_tokens", [])[:n]
        if bt and mt and bt != mt:
            i = next((i for i, (x, y) in enumerate(zip(bt, mt)) if x != y), min(len(bt), len(mt)))
            return False, f"greedy decode differs at token {i}"
        return True, ""

    def greedy_match(self, key):
        base = [r for r in self.results.get(self.key({}), []) if not r.get("error")]
        mine = [r for r in self.results.get(key, []) if not r.get("error")]
        if not base or not mine:
            return None
        bt, mt = base[0].get("decode_tokens", []), mine[0].get("decode_tokens", [])
        n = 0
        for x, y in zip(bt, mt):
            if x != y:
                break
            n += 1
        return f"{n}/{min(len(bt), len(mt))}"

    def first_token_match(self, key):
        """Informational: how many prefill requests produced the baseline's first token."""
        base = [r for r in self.results.get(self.key({}), []) if not r.get("error")]
        mine = [r for r in self.results.get(key, []) if not r.get("error")]
        if not base or not mine:
            return None
        bf, mf = base[0]["first_tokens"], mine[0]["first_tokens"]
        same = sum(1 for rid in mf if rid in bf and bf[rid] == mf[rid])
        return f"{same}/{len([r for r in mf if r in bf])}"

    def pick(self, keys):
        """Best configuration among keys, with the noise margin and the simplicity preference."""
        cands = [(k, self.score(k)) for k in dict.fromkeys(keys)]
        cands = [(k, s) for k, s in cands if s is not None and not self.rejected(k)]
        if not cands:
            return self.key({})
        best = max(s for _, s in cands)
        near = [(k, s) for k, s in cands if s >= best - self.a.min_gain]
        return min(near, key=lambda ks: (len(self.diff(ks[0])), self.amx_on(ks[0]), -ks[1]))[0]

    def stage(self, name, inc, cfgs):
        log(f"[calibrate] --- {self.model}: {name} ---")
        keys = [inc] + [self.ensure(c, name) for c in cfgs if self.key(c) != inc]
        new = self.pick(keys)
        if new != inc:
            log(f"[calibrate] {name}: {self.label(inc)} -> {self.label(new)} (score {self.score(inc) or 0:.3f} -> {self.score(new):.3f})")
        else:
            log(f"[calibrate] {name}: keep {self.label(inc)}")
        return new

    # ---------------- search ----------------
    def search_muse(self):
        quick = self.a.quick
        inc = self.ensure({}, "baseline")
        if self.stats(inc) is None:
            raise SystemExit("baseline configuration failed; see " + self.results[inc][-1]["log"])
        cur = lambda: self.cfg_of(inc)

        if self.hw.get("tensor_ops_supported"):
            inc = self.stage("tensor-op GEMMs", inc, [{**cur(), "MUSE_TENSOR_OPS": 1 - cur()["MUSE_TENSOR_OPS"]}])
            inc = self.stage("tensor-op prefill attention", inc,
                             [{**cur(), "MUSE_TENSOR_ATTN": 1 - cur()["MUSE_TENSOR_ATTN"]}])
            if cur()["MUSE_TENSOR_OPS"] and not quick:
                # decode-shaped (B<=16) GEMM paths: GEMV-style, split-K, or the stock tensor-op kernel
                b16 = [(1, 1), (0, 1), (0, 0)]
                inc = self.stage("decode B<=16 GEMMs", inc,
                                 [{**cur(), "MUSE_B16_COOP": c, "MUSE_B16_SPLITK": k} for c, k in b16])

        if not quick:
            # DFlash-2 draft projections: line-coalesced bf16 kernel (bit-identical; decode only)
            inc = self.stage("draft bf16 projections", inc, [{**cur(), "MUSE_WIDE_BF16": 1 - cur()["MUSE_WIDE_BF16"]}])

        def preset(c):
            return {"MUSE_AMX_FFN_DIM": c[0], "MUSE_AMX_OPROJ_DIM": c[1], "MUSE_AMX_FFN_DIM_2S": c[2]}
        if quick:
            # one probe: AMX off if the baseline uses it, otherwise a light AMX slice
            probe = "off" if self.amx_on(inc) else "light"
            inc = self.stage("AMX split", inc, [{**cur(), **preset(AMX_PRESETS[probe])}])
        else:
            inc = self.stage("AMX split", inc, [{**cur(), **preset(p)} for p in AMX_PRESETS.values()])
            if self.amx_on(inc):
                m = re.match(r"\s*(\d+)", str(self.hw.get("cpu", "")))   # "6S+12P" -> 6
                first_level = int(m.group(1)) if m else 8
                workers = sorted({first_level, int(self.hw.get("big_cores", 8)), self.base["AMX_WORKERS"]})
                inc = self.stage("AMX workers", inc, [{**cur(), "AMX_WORKERS": w} for w in workers])

        inc = self.stage("two-step daemon prefill", inc, [{**cur(), "MUSE_TWO_STEP": 1 - cur()["MUSE_TWO_STEP"]}])

        t = cur()["MUSE_ANE_FFN_TILES"]
        coarse = [t - 2, t + 2] if quick else [2, 4, 6, 8]
        coarse = [x for x in coarse if 1 <= x <= 8 and x != t]
        inc = self.stage("ANE tiles (coarse)", inc, [{**cur(), "MUSE_ANE_FFN_TILES": x} for x in coarse])
        b = cur()["MUSE_ANE_FFN_TILES"]
        fine = [x for x in (b - 1, b + 1) if 1 <= x <= 8 and self.key({**cur(), "MUSE_ANE_FFN_TILES": x}) not in self.results]
        if fine and (b != t or not quick):
            inc = self.stage("ANE tiles (fine)", inc, [{**cur(), "MUSE_ANE_FFN_TILES": x} for x in fine])
        return inc

    def search_qwen(self):
        inc = self.ensure({}, "baseline")
        if self.stats(inc) is None:
            raise SystemExit("baseline configuration failed; see " + self.results[inc][-1]["log"])
        cur = lambda: self.cfg_of(inc)
        inc = self.stage("ANE fleet", inc, [{**cur(), "QWEN_ANE": 1 - cur()["QWEN_ANE"]}])
        inc = self.stage("AMX PLE offload", inc, [{**cur(), "QWEN_AMX": 1 - cur()["QWEN_AMX"]}])
        k = cur()["QWEN_MTP_K"]
        ks = [k - 1, k + 1] if self.a.quick else [k - 2, k - 1, k + 1, k + 2]
        inc = self.stage("MTP draft depth", inc, [{**cur(), "QWEN_MTP_K": x} for x in ks if 1 <= x <= 6])
        return inc

    def confirm(self, inc):
        base = self.key({})
        ranked = sorted((k for k in self.results if self.score(k) is not None and not self.rejected(k)),
                        key=lambda k: -self.score(k))
        finalists = list(dict.fromkeys([inc] + ranked[: self.mode["finalists"]] + [base]))
        if finalists == [base]:
            return inc
        log(f"[calibrate] --- {self.model}: confirmation round ({len(finalists)} finalists, "
            f"{self.mode['confirm']} more launch(es) each) ---")
        for rnd in range(self.mode["confirm"]):
            seq = finalists if rnd % 2 == 0 else finalists[::-1]
            for k in seq:
                self.measure(self.cfg_of(k), "confirm")
        return self.pick(finalists)

    def check_parity(self, key):
        """Muse: CLI --test-parity top-5 vs the baseline. Qwen4: greedy tokens (checked in rejected())."""
        base = self.key({})
        if self.model != "muse" or key == base:
            return True
        common = dict(prompts=self.prompts, short=f"p{self.a.short}", hw_profile="builtin", hw_profile_file="none",
                      clean_env=True, build_dir=self.a.build_dir, models_dir=self.a.models_dir, lock=self.a.lock,
                      log_dir=self.log_dir)
        if base not in self.parity:
            log("[calibrate] parity: baseline --test-parity")
            self.parity[base] = {"run": bench.run_parity("muse", self.cfg_of(base), label="parity default", **common), "ok": True, "why": ""}
            if "top5" not in self.parity[base]["run"]:
                log(f"[calibrate] parity: baseline run failed ({self.parity[base]['run'].get('error')}); cannot verify")
                self.parity[base]["ok"] = False
        log(f"[calibrate] parity: {self.label(key)} --test-parity")
        r = bench.run_parity("muse", self.cfg_of(key), label="parity " + self.label(key), **common)
        ok, dmax = bench.compare_top5(self.parity[base]["run"].get("top5"), r.get("top5"), self.a.parity)
        why = "" if ok else (r.get("error") or f"top-5 {[t for t, _ in r.get('top5', [])]} vs "
                                                f"{[t for t, _ in self.parity[base]['run'].get('top5', [])]}")
        self.parity[key] = {"run": r, "ok": ok and self.parity[base]["ok"], "why": why, "max_dlogit": dmax}
        log(f"[calibrate] parity: {'PASS' if ok else 'FAIL'} (top-5 {[t for t, _ in r.get('top5', [])]}, "
            f"max |dlogit| {dmax})" + (f" {why}" if why else ""))
        return self.parity[key]["ok"]

    def run(self):
        self.log_dir = Path(self.a.log_dir) / self.model
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.prompts = bench.ensure_prompts(self.model, [self.a.short, self.mode["long"]], self.a.build_dir,
                                            self.a.models_dir, regen=self.a.regen_prompts)
        log(f"[calibrate] {self.model}: baseline profile '{self.base_name}' {self.base}")
        log(f"[calibrate] mode {'quick' if self.a.quick else 'full'}: {self.mode}, weights {self.weights}, "
            f"min gain {self.a.min_gain}, decode guard {self.a.decode_guard}, lock {self.a.lock or '(none)'}")
        inc = self.search_muse() if self.model == "muse" else self.search_qwen()
        inc = self.confirm(inc)
        tried = set()
        while inc != self.key({}) and not self.check_parity(inc):
            tried.add(inc)
            log(f"[calibrate] rejecting {self.label(inc)}: it changes the output")
            inc = self.pick([k for k in self.results if k not in tried])
        self.chosen = inc
        self.summary()
        return inc

    def summary(self):
        base = self.key({})
        log("")
        log(f"[calibrate] {self.model} results (medians over all launches, tok/s; score vs baseline):")
        log(f"  {'configuration':<58} {'n':>2} {'pf short':>9} {'pf long':>9} {'decode':>7} {'score':>6}  note")
        for k in sorted(self.results, key=lambda k: -(self.score(k) or 0)):
            s = self.stats(k) or {}
            sc = self.score(k)
            note = []
            if k == self.chosen:
                note.append("CHOSEN")
            if k == base:
                note.append("baseline")
            rj = self.rejected(k)
            if rj:
                note.append("rejected: " + rj)
            if k != base:
                gm = self.greedy_match(k)
                if gm:
                    note.append(f"greedy match {gm}")
                fm = self.first_token_match(k)
                if fm:
                    note.append(f"prefill 1st tokens {fm}")
            log(f"  {self.label(k)[:58]:<58} {s.get('n', 0):>2} {s.get('pf_short') or '-':>9} "
                f"{s.get('pf_long') or '-':>9} {s.get('decode') or '-':>7} {f'{sc:.3f}' if sc else '-':>6}  {', '.join(note)}")
        log(f"[calibrate] {self.model}: {self.n_runs} engine launches in {(time.time() - self.t0) / 60:.1f} min")

    def profile_lines(self):
        k = self.chosen
        s, b = self.stats(k), self.stats(self.key({}))
        sz = next((r["prompt_tokens"] for r in self.results[k] if r.get("prompt_tokens")), {})
        m = self.model
        lines = [f"# {m}: {'quick' if self.a.quick else 'full'} sweep, {len(self.results)} configurations, "
                 f"{self.n_runs} launches, baseline '{self.base_name}'"]
        for kn in self.knobs:
            lines.append(f"{kn.lower()} = {self.cfg_of(k)[kn]}")
        lines += [
            f"measured.{m}.mode = {'quick' if self.a.quick else 'full'}",
            f"measured.{m}.baseline_profile = {self.base_name}",
            f"measured.{m}.weights = " + ",".join(f"{a}={v:.2f}" for a, v in self.weights.items()),
            f"measured.{m}.prompt_short_tokens = {sz.get('short', '')}",
            f"measured.{m}.prompt_long_tokens = {sz.get('long', '')}",
            f"measured.{m}.chosen = {self.label(k)}",
            f"measured.{m}.chosen.score = {self.score(k):.3f}",
        ]
        for name, st in (("baseline", b), ("chosen", s)):
            for f in ("pf_short", "pf_long", "decode", "n"):
                lines.append(f"measured.{m}.{name}.{f} = {st[f]}")
        if k in self.parity:
            p = self.parity[k]
            lines.append(f"measured.{m}.parity = {'pass' if p['ok'] else 'fail'} top5 "
                         + " ".join(str(t) for t, _ in p['run'].get('top5', [])) + f" max_dlogit {p.get('max_dlogit')}")
        elif m == "muse":
            lines.append(f"measured.{m}.parity = baseline (unchanged)")
        return lines


def write_profile(path, hw, base_name, cals, args):
    path = Path(path)
    old = read_profile_file(path)
    same_chip = dict(old).get("chip", "").lower() == hw["chip"].lower() and \
        str(dict(old).get("gpu_cores", "")) == str(hw["gpu_cores"])
    calibrated = {c.model for c in cals}
    keep = []
    if same_chip:
        for k, v in old:
            kl = k.lower()
            for m, prefixes in MODEL_KEY_PREFIX.items():
                if m in calibrated:
                    continue
                if kl.startswith(prefixes) or kl.startswith(f"measured.{m}."):
                    keep.append((k, v))
    models = sorted(calibrated | ({m for m in MODEL_KEY_PREFIX if any(k.lower().startswith(f"measured.{m}.") for k, _ in keep)}))
    now = datetime.datetime.now().replace(microsecond=0).isoformat()
    lines = [
        "# frankenstein-engine calibrated hardware profile, written by scripts/calibrate.py.",
        "# The engines load it when 'chip' and 'gpu_cores' match this Mac. Knobs not listed here come from",
        "# the built-in profile. Ignore it with --hw-profile builtin (or FRANKENSTEIN_HW_PROFILE_FILE=none),",
        "# delete it with ./run.sh --calibrate-reset. See docs/HW_PROFILES.md.",
        "format = 1",
        f"name = calibrated-{hw['chip'].lower().removeprefix('apple ').strip().replace(' ', '-')}",
        f"chip = {hw['chip']}",
        f"gpu_cores = {hw['gpu_cores']}",
        f"gpu_family = {hw.get('gpu_family', '')}",
        f"cpu = {hw.get('cpu', '')}",
        f"mem_gb = {hw.get('mem_gb', '')}",
        f"date = {now}",
        f"engine_git = {git_rev()}",
        f"base_profile = {base_name}",
        f"models = {','.join(models)}",
        "",
    ]
    for c in cals:
        lines += c.profile_lines() + [""]
    if keep:
        lines.append("# kept from the previous calibration of this chip")
        lines += [f"{k} = {v}" for k, v in keep] + [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["muse", "qwen4", "all"], default="muse")
    ap.add_argument("--quick", action="store_true", help="~10-15 min per model: 2 reps, 6K long prompt, fewer variants")
    ap.add_argument("--out", help="profile file to write (default $FRANKENSTEIN_HW_PROFILE_FILE or "
                                  "~/.config/frankenstein-engine/hw_profile.conf)")
    ap.add_argument("--no-save", action="store_true", help="measure and report, but do not write the profile")
    ap.add_argument("--reset", action="store_true", help="delete the calibrated profile file and exit")
    ap.add_argument("--show", action="store_true", help="print the calibrated profile file and what the engine resolves, then exit")
    ap.add_argument("--weights", default="", help="score weights, e.g. pf_short=0.35,pf_long=0.45,decode=0.2 (normalised)")
    ap.add_argument("--decode-guard", type=float, default=0.08, help="reject configs whose decode drops more than this fraction (0.08)")
    ap.add_argument("--min-gain", type=float, default=0.05, help="score margin needed to move away from the simpler config (0.05)")
    ap.add_argument("--parity", choices=["top5", "top1"], default="top5",
                    help="Muse output check vs the baseline: same top-1 and top-5 set (top5, default) or top-1 only")
    ap.add_argument("--reps", type=int, default=0, help="prefill repetitions per launch (quick 2, full 3)")
    ap.add_argument("--short", type=int, default=2048, help="short prompt size in tokens (2048)")
    ap.add_argument("--long", default="", help="long prompt size in tokens (quick 6144, full 16384)")
    ap.add_argument("--lock", default=os.environ.get("FRANKENSTEIN_BENCH_LOCK", ""),
                    help="flock file taken per engine run (default $FRANKENSTEIN_BENCH_LOCK)")
    ap.add_argument("--build-dir", default=os.environ.get("FRANKENSTEIN_BUILD_DIR") or str(ROOT / "build"))
    ap.add_argument("--models-dir", default=os.environ.get("FRANKENSTEIN_MODELS_DIR"))
    ap.add_argument("--log-dir", default="", help="engine logs + runs.jsonl + report.json (default build/calibrate/<time>)")
    ap.add_argument("--regen-prompts", action="store_true")
    a = ap.parse_args()

    out = Path(a.out) if a.out else default_profile_path()
    if a.reset:
        if not out.exists():
            print(f"No calibrated profile at {out}")
            return 0
        try:
            head = out.read_text(errors="replace")[:4096]
        except OSError as e:
            raise SystemExit(f"Cannot read {out}: {e}")
        if not out.is_file() or "frankenstein-engine calibrated hardware profile" not in head:
            raise SystemExit(f"Refusing to delete {out}: it is not a profile written by scripts/calibrate.py")
        out.unlink()
        print(f"Deleted calibrated profile {out}")
        return 0
    if a.show:
        print(f"# {out}" + ("" if out.exists() else " (does not exist)"))
        if out.exists():
            print(out.read_text())
        env = dict(os.environ, FRANKENSTEIN_HW_PROFILE_FILE=str(out))
        p = bench.print_hw_profile("muse", env=env, build_dir=a.build_dir)
        for n in p.pop("_notes"):
            print(n)
        print(f"# engine resolves: profile '{p.get('profile')}' ({p.get('how')})")
        return 0

    if not a.log_dir:
        a.log_dir = str(Path(a.build_dir) / "calibrate" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)

    env = bench.engine_env(hw_profile_file="none", clean=True)
    models = ["muse", "qwen4"] if a.model == "all" else [a.model]
    cals = []
    report = {"args": vars(a), "models": {}}
    for m in models:
        base = bench.print_hw_profile(m, env=env, build_dir=a.build_dir, hw_profile="builtin")
        hw = {"chip": base["chip"], "gpu_cores": int(base["gpu_cores"]), "gpu_family": base.get("gpu_family"),
              "cpu": base.get("cpu"), "big_cores": base.get("big_cores"), "mem_gb": base.get("mem_gb"),
              "tensor_ops_supported": base.get("tensor_ops_supported") == "1"}
        log(f"[calibrate] {hw['chip']}, {hw['gpu_cores']}-core GPU (Apple{hw['gpu_family']}), CPU {hw['cpu']}, "
            f"{hw['mem_gb']} GB; built-in choice '{base['profile']}' ({base['how']})")
        c = Calibrator(m, a, base, hw)
        c.run()
        cals.append(c)
        report["models"][m] = {
            "baseline": c.cfg_of(c.key({})), "chosen": c.cfg_of(c.chosen), "chosen_label": c.label(c.chosen),
            "configs": [{"label": c.label(k), "knobs": c.cfg_of(k), "stats": c.stats(k), "score": c.score(k),
                         "rejected": c.rejected(k)} for k in c.order],
            "parity": {c.label(k): {kk: vv for kk, vv in v.items() if kk != "run"} | {"top5": v["run"].get("top5")}
                       for k, v in c.parity.items()},
        }
        if not a.no_save:
            path = write_profile(out, hw, base["profile"], cals, a)
            log(f"[calibrate] wrote {path}")
    Path(a.log_dir, "report.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"[calibrate] report: {Path(a.log_dir, 'report.json')}")
    if not a.no_save:
        print(Path(out).read_text())
        log(f"[calibrate] the engines will now load {out} on this Mac. "
            f"Ignore it with --hw-profile builtin, delete it with ./run.sh --calibrate-reset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
