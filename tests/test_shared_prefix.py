#!/usr/bin/env python3
"""Shared-prefix reuse in the daemons: a request that starts from copied state must actually skip the shared
part, and its tokens must not change.

Qwen4 is held to the strict form (identical to a cold run). Muse and Nemotron pick drafts from measured step
times and drafter state that a restore does not carry, so a restored request can leave the cold stream at a
near-tie; there, attaching while queued is compared with restoring at admission, and cold is only reported.

Needs the model weights and a built engine; uses the GPU for several minutes per model.

  .venv/bin/python tests/test_shared_prefix.py --model qwen4 [--build-dir DIR] [--lock FILE] [--kv-quant fp16]
"""
import argparse, os, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench  # noqa: E402

TASKS = {"a": "Write a haiku about the reference code.",
         "b": "List three struct names that appear in the reference code and what each is for.",
         "c": "Which programming language is the reference code written in? Explain how you can tell."}


class Rig:
    def __init__(self, a):
        self.a, self.td, self.n = a, tempfile.mkdtemp(prefix="prefix-"), 0
        self.env = bench.engine_env({}, None, None, a.build_dir, None)
        # Pin Qwen4's draft length: the adaptive choice depends on step times and can change greedy output.
        self.env["FRANKENSTEIN_QWEN_FORCE_K"] = "3"
        br = bench.Bridge(a.model, bench.default_python(), dict(self.env, FRANKENSTEIN_ROOT=str(ROOT)))
        corpus = "".join((bench.ROOT / f).read_text(errors="replace") for f in bench.CORPUS_FILES)

        def enc(name, sysno, turns):
            chars = int(a.sys_tokens * 3.0)
            msgs = [{"role": "system", "content": f"You are agent type {sysno}. Reference code:\n" + corpus[sysno * 9000:][:chars]}]
            msgs += [{"role": "assistant" if i % 2 else "user", "content": t} for i, t in enumerate(turns)]
            path = f"{self.td}/{name}.tok"
            req = {"op": "encode_chat", "messages": msgs, "out_file": path}
            req.update(bench.MODELS[a.model]["chat_extra"])
            br.call(req)
            return bench.read_tok(path)

        self.P = {f"{t}{s}": enc(f"{t}{s}", s, [TASKS[t]]) for s in (1, 2, 3) for t in TASKS}
        self.P["fork"] = enc("fork", 1, [TASKS["b"], "I need the file first.", "Then only name the first struct and describe it."])
        br.close()

    def run(self, script, env=None):
        """script(send, cancel, wait) drives a fresh daemon; returns {id: (tokens, cached, reason)}."""
        extra = ["--kv-quant", self.a.kv_quant] if self.a.model == "qwen4" and self.a.kv_quant else []
        self.n += 1
        log = f"{self.td}/run{self.n}.log"
        d = bench.Daemon(self.a.model, dict(self.env, **(env or {})), log, extra_args=extra)
        toks, done = {}, {}

        def send(rid, key, n=160):
            path = f"{self.td}/{rid}.tok"
            bench.write_tok(self.P[key], path)
            toks[rid] = []
            d.p.stdin.write(f"REQ {rid} {n} {bench.MODELS[self.a.model]['req_fields']} test {path}\n")
            d.p.stdin.flush()

        def cancel(rid):
            d.p.stdin.write(f"CANCEL {rid}\n")
            d.p.stdin.flush()

        def collect(_, line):
            f = line.split()
            if f and f[0] == "TOK" and f[1] in toks:
                toks[f[1]].append(int(f[2]))
            elif f and f[0] == "DONE" and f[1] in toks:
                done[f[1]] = (int(f[4]), f[2])

        def wait(*rids, tokens=0):
            ok = (lambda r: len(toks[r]) >= tokens or r in done) if tokens else (lambda r: r in done)
            if not all(ok(r) for r in rids):
                d.wait_for(lambda _: all(ok(r) for r in rids), 1800, collect)

        try:
            script(send, cancel, wait)
        finally:
            d.close()
        return {r: (toks[r], *done[r]) for r in done}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen4", "muse", "nemotron"), required=True)
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--sys-tokens", type=int, default=3000)
    ap.add_argument("--kv-quant", default=None)
    ap.add_argument("--lock", default=None)
    a = ap.parse_args()
    a.build_dir = a.build_dir or str(bench.default_build_dir())
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
        if not ok:
            fails.append(name)

    def same(name, got, want, min_cached):
        d = next((i for i, (x, y) in enumerate(zip(got[0], want[0])) if x != y), None)
        ok = got[0] == want[0] and len(want[0]) > 0 and got[1] >= min_cached
        check(name, ok, f"{len(got[0])} tokens, first difference {d}, reused {got[1]}")

    with bench.machine_lock(a.lock, f"test_shared_prefix {a.model}"):
        rig = Rig(a)
        need = int(a.sys_tokens * 0.6)

        def one(key):
            def f(send, cancel, wait):
                send("x", key); wait("x")
            return rig.run(f)["x"]

        cold = {k: one(k) for k in ("b1", "c1")}
        same("a cold run repeats", one("b1"), cold["b1"], 0)

        def sequential(send, cancel, wait):
            send("p", "a1", 1); wait("p")
            send("x", "b1"); wait("x")
            send("y", "c1"); wait("y")
        r = rig.run(sequential)
        strict = a.model == "qwen4"

        def vs_cold(name, got, want, min_cached):
            if strict:
                return same(name + " == cold", got, want, min_cached)
            d = next((i for i, (x, y) in enumerate(zip(got[0], want[0])) if x != y), None)
            check(name + " reuses the prefix", got[1] >= min_cached and len(got[0]) > 0, f"reused {got[1]}, first difference from cold {d}")
        vs_cold("second agent", r["x"], cold["b1"], need)
        vs_cold("third agent", r["y"], cold["c1"], need)
        second = r["x"]

        def together(send, cancel, wait):
            send("p", "a1", 1); send("x", "b1"); wait("p", "x")
        same("agents started together == " + ("cold" if strict else "second agent"), rig.run(together)["x"],
             cold["b1"] if strict else second, need)

        def cancelled(send, cancel, wait):
            send("p", "a1", 1); send("x", "b1")
            time.sleep(1.0)
            cancel("p"); wait("p", "x")
            send("y", "c1"); wait("y")
        r = rig.run(cancelled)
        check("first agent was cancelled during prefill", r["p"][2] == "cancelled", r["p"][2])
        vs_cold("waiting agent after that cancel", r["x"], cold["b1"], 0)
        vs_cold("next agent after that cancel", r["y"], cold["c1"], need)

        if a.model == "qwen4":
            def evict(send, cancel, wait):
                for i, k in enumerate(("a1", "a2", "b2", "b1", "a3", "a2", "a3", "a2")):  # ends with sys 1 evicted
                    send(f"p{i}", k, 1); wait(f"p{i}")
                send("x", "c1"); wait("x")
                send("y", "b1"); wait("y")
            r = rig.run(evict)
            check("two system prompts stay cached", min(r["p2"][1], r["p3"][1]) >= need, f"{r['p2'][1]}, {r['p3'][1]}")
            same("agent after eviction and recapture == cold", r["y"], cold["b1"], need)

            def fork_idle(send, cancel, wait):
                send("p", "b1", 1); wait("p"); send("x", "fork"); wait("x")

            def fork_busy(send, cancel, wait):
                send("p", "b1", 400); wait("p", tokens=4)
                send("x", "fork"); wait("x", tokens=1); cancel("p"); wait("p", "x")
            idle, busy = rig.run(fork_idle)["x"], rig.run(fork_busy)["x"]
            check("fork reuses more than the system prompt", min(idle[1], busy[1]) > cold["b1"][1] + need, f"idle {idle[1]}, busy {busy[1]}")
            check("copy from a busy slot starts like a rewind of the idle slot", idle[0][:1] == busy[0][:1] and idle[1] == busy[1],
                  f"{idle[0][:4]} / {busy[0][:4]}")
    print("all passed" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
