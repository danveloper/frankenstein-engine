"""Exercise run.sh with stub engines, Metal libraries, the HUD and calibration."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HUD = "FrankensteinHUD.app/Contents/MacOS/FrankensteinHUD"
MODELS = {
    "muse": "Muse-Glimmer-1.5-30B-INT4",
    "qwen4": "Qwen4-35B-A3B-MXFP4xFP8",
    "nemotron": "Nemotron-Labs-Cascade-3-30B-A3B-oQ4e",
}
STUB = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
with open(os.environ["EVENT_LOG"], "a") as f:
    json.dump({{"program": name, "args": sys.argv[1:],
               "env": {{key: value for key, value in os.environ.items() if key.startswith("FRANKENSTEIN_")}}}}, f)
    f.write("\\n")
if name == "build.sh":
    if os.environ.get("FAIL_BUILD"):
        sys.exit(23)
    target, = sys.argv[1:]
    root = Path(os.environ["FIXTURE_BUILD"])
    def install(binary):
        path = root / binary
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(Path(sys.argv[0]).read_text())
        path.chmod(0o755)
    for engine in ("muse", "qwen4", "nemotron"):
        if target in ("all", engine):
            install(engine + "_engine")
            (root / (engine + "_kernels.metallib")).touch()
    if target in ("all", "hud"):
        install("{HUD}")
"""


class Fixture:
    def __init__(self, work, candidate, bash):
        self.root = work / "repo with spaces"
        self.root.mkdir()
        self.bash = bash
        self.build = self.root / "build"
        self.models = self.root / "models"
        self.log = work / "events.jsonl"
        self.env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work),
                    "EVENT_LOG": str(self.log), "FIXTURE_BUILD": str(self.build)}
        shutil.copyfile(candidate, self.root / "run.sh")
        self.install(self.root / "scripts/build.sh")

    def install(self, path, executable=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STUB)
        path.chmod(0o755 if executable else 0o644)

    def install_model(self, model, shader=True, executable=True):
        self.install(self.build / f"{model}_engine", executable)
        if shader:
            (self.build / f"{model}_kernels.metallib").touch()

    def install_hud(self):
        self.install(self.build / HUD)

    def run(self, *args):
        proc = subprocess.run([self.bash, str(self.root / "run.sh"), *args], cwd=self.root, env=self.env,
                              capture_output=True, text=True, timeout=10)
        events = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return proc, events

    def expect(self, args, programs, status=0):
        proc, events = self.run(*args)
        actual = [(event["program"], event["args"]) if event["program"] == "build.sh" else event["program"]
                  for event in events]
        assert proc.returncode == status and actual == programs, (
            f"status {proc.returncode}, events {actual}, expected status {status} and {programs}; "
            f"stderr={proc.stderr.strip()!r}")
        return events[-1] if events else {}

    def expected_engine_args(self, model):
        path = self.models / MODELS[model]
        initial = ["--model-dir", str(path), "--draft-dir", str(path) + "-assistant"] if model == "muse" else ["--weights", str(path)]
        flags = ["--fast-q4", "--frankenstein"] if model == "qwen4" else ["--frankenstein"]
        return initial + ["--metallib", str(self.build / f"{model}_kernels.metallib")] + flags


def installed_muse_without_hud(f):
    f.install_model("muse")
    result = f.expect(["--headless"], ["muse_engine"])
    assert result["args"] == f.expected_engine_args("muse"), result["args"]


def installed_qwen_with_special_arguments(f):
    f.install_model("qwen4")
    result = f.expect(["--headless", "--model", "qwen4-test", "--ctx", "16K", "--", "--tokens", "one two", ""], ["qwen4_engine"])
    assert result["args"] == f.expected_engine_args("qwen4") + ["--max-ctx", "16384", "--tokens", "one two", ""], result["args"]


def cold_muse(f):
    result = f.expect(["--headless", "--model", "muse", "--ctx", "1m"], [("build.sh", ["muse"]), "muse_engine"])
    assert result["args"] == f.expected_engine_args("muse") + ["--max-ctx", "1048576"], result["args"]


def qwen_missing_executable_with_hud(f):
    f.install_hud()
    f.build.mkdir(exist_ok=True)
    (f.build / "qwen4_kernels.metallib").touch()
    f.env["FRANKENSTEIN_MAX_CTX"] = "0004K"
    result = f.expect(["--headless", "--model", "qwen"], [("build.sh", ["qwen4"]), "qwen4_engine"])
    assert result["args"] == f.expected_engine_args("qwen4") + ["--max-ctx", "4096"], result["args"]


def qwen_missing_shader(f):
    f.install_model("qwen4", shader=False)
    result = f.expect(["--headless", "--model", "qwen4"], [("build.sh", ["qwen4"]), "qwen4_engine"])
    assert result["args"] == f.expected_engine_args("qwen4"), result["args"]


def non_executable_muse(f):
    f.install_model("muse", executable=False)
    f.expect(["--headless"], [("build.sh", ["muse"]), "muse_engine"])


def context_and_engine_override_order(f):
    f.install_model("muse")
    f.env["FRANKENSTEIN_MAX_CTX"] = "64k"
    result = f.expect(["--headless", "--ctx", "00016384", "--", "--max-ctx", "20000"], ["muse_engine"])
    assert result["args"] == f.expected_engine_args("muse") + ["--max-ctx", "16384", "--max-ctx", "20000"], result["args"]
    assert result["env"]["FRANKENSTEIN_MAX_CTX"] == "00016384", result["env"]


def empty_separator(f):
    f.install_model("muse")
    result = f.expect(["--headless", "--"], ["muse_engine"])
    assert result["args"] == f.expected_engine_args("muse"), result["args"]


def minimum_context(f):
    f.install_model("qwen4")
    result = f.expect(["--headless", "--model", "qwen4", "--ctx", "4096"], ["qwen4_engine"])
    assert result["args"] == f.expected_engine_args("qwen4") + ["--max-ctx", "4096"], result["args"]


def model_env_and_path_overrides(f):
    f.build = f.root / "custom build"
    f.env.update({"FRANKENSTEIN_BUILD_DIR": str(f.build), "FIXTURE_BUILD": str(f.build),
                  "FRANKENSTEIN_MODEL": "muse-alias", "MUSE_MODEL_DIR": str(f.root / "own weights"),
                  "MUSE_DRAFT_DIR": str(f.root / "own draft"), "FRANKENSTEIN_PORT": "9999"})
    (f.root / ".venv/bin").mkdir(parents=True)
    (f.root / ".venv/bin/python3").symlink_to(sys.executable)
    f.install_model("muse")
    result = f.expect(["--headless", "--models-dir", str(f.root / "custom models")], ["muse_engine"])
    assert result["args"] == ["--model-dir", f.env["MUSE_MODEL_DIR"], "--draft-dir", f.env["MUSE_DRAFT_DIR"],
                              "--metallib", str(f.build / "muse_kernels.metallib"), "--frankenstein"], result["args"]
    for name, expected in {"ROOT": str(f.root), "BUILD_DIR": str(f.build), "MODELS_DIR": str(f.root / "custom models"),
                           "MODEL": "muse-alias", "PORT": "9999", "PYTHON": str(f.root / ".venv/bin/python3")}.items():
        assert result["env"].get("FRANKENSTEIN_" + name) == expected, result["env"]


def qwen_weight_override(f):
    f.install_model("qwen4")
    f.env["QWEN4_WEIGHTS"] = str(f.root / "Qwen weights")
    result = f.expect(["--headless", "--model", "qwen4"], ["qwen4_engine"])
    assert result["args"] == ["--weights", f.env["QWEN4_WEIGHTS"]] + f.expected_engine_args("qwen4")[2:], result["args"]


def invalid_model_never_builds(f):
    result, events = f.run("--headless", "--model", "unknown")
    assert result.returncode != 0 and not events and "model" in result.stderr.lower(), (result.returncode, events, result.stderr)


def invalid_context(f, value, via_env=False):
    if via_env:
        f.env["FRANKENSTEIN_MAX_CTX"] = value
        arguments = ["--headless"]
    else:
        arguments = ["--headless", "--ctx", value]
    proc, events = f.run(*arguments)
    assert proc.returncode != 0 and not events and any(s in proc.stderr.lower() for s in ("ctx", "context")), (
        f"value={value!r}, status={proc.returncode}, events={events}, stderr={proc.stderr!r}")


def build_failure(f):
    f.env["FAIL_BUILD"] = "1"
    proc, events = f.run("--headless", "--model", "qwen4")
    assert proc.returncode != 0 and [(r["program"], r["args"]) for r in events] == [("build.sh", ["qwen4"])], (
        proc.returncode, events, proc.stderr)


def installed_hud(f):
    f.install_hud()
    result = f.expect(["--model", "qwen4", "--ctx", "128k", "--port", "9876"], ["FrankensteinHUD"])
    assert result["env"]["FRANKENSTEIN_MAX_CTX"] == "128k" and result["env"]["FRANKENSTEIN_PORT"] == "9876", result["env"]


def cold_hud(f):
    result = f.expect(["--model", "muse"], [("build.sh", ["all"]), "FrankensteinHUD"])
    assert result["env"]["FRANKENSTEIN_MODEL"] == "muse", result["env"]


def cold_cascade_alias(f):
    result = f.expect(["--headless", "--model", "cascade-3", "--ctx", "16k"],
                      [("build.sh", ["nemotron"]), "nemotron_engine"])
    assert result["args"] == f.expected_engine_args("nemotron") + ["--max-ctx", "16384"], result["args"]


def nemotron_weight_override(f):
    f.install_model("nemotron")
    f.env["NEMOTRON_WEIGHTS"] = str(f.root / "custom weights")
    result = f.expect(["--headless", "--model", "nemotron"], ["nemotron_engine"])
    assert result["args"] == ["--weights", f.env["NEMOTRON_WEIGHTS"]] + f.expected_engine_args("nemotron")[2:]


def calibration(f):
    f.install(f.root / "scripts/calibrate.py")
    f.env["FRANKENSTEIN_PYTHON"] = sys.executable
    result = f.expect(["--calibrate", "--model", "qwen4", "--quick", "--", "--name", "with spaces"],
                      [("build.sh", ["all"]), "calibrate.py"])
    assert result["args"] == ["--model", "qwen4", "--quick", "--name", "with spaces"], result["args"]


def calibration_reset(f):
    f.install_hud()
    f.install(f.root / "scripts/calibrate.py")
    f.env["FRANKENSTEIN_PYTHON"] = sys.executable
    result = f.expect(["--calibrate-reset", "--"], ["calibrate.py"])
    assert result["args"] == ["--reset"], result["args"]


def help_no_build(f):
    proc, events = f.run("--help")
    assert proc.returncode == 0 and not events and "--ctx" in proc.stdout and "--headless" in proc.stdout, (
        proc.returncode, events, proc.stdout)


CASES = {fn.__name__: fn for fn in (
    installed_muse_without_hud, installed_qwen_with_special_arguments, cold_muse, qwen_missing_executable_with_hud,
    qwen_missing_shader, non_executable_muse, context_and_engine_override_order, empty_separator, minimum_context,
    model_env_and_path_overrides, qwen_weight_override, invalid_model_never_builds, build_failure, installed_hud,
    cold_hud, cold_cascade_alias, nemotron_weight_override, calibration, calibration_reset, help_no_build)}
for label, value in (("below_minimum", "4095"), ("above_maximum", "1025k"), ("zero", "000"),
                     ("fractional", "1.5m"), ("unknown_suffix", "4096x"), ("negative", "-4096"),
                     ("overflow", "18446744073709555712"),
                     ("overflow_k", "18014398509481988k"), ("overflow_m", "17592186044417m")):
    CASES["invalid_" + label] = lambda f, value=value: invalid_context(f, value)
CASES["invalid_context_from_env"] = lambda f: invalid_context(f, "64kk", True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "run.sh")
    parser.add_argument("--bash", default="/bin/bash")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    syntax = subprocess.run([args.bash, "-n", str(args.candidate)], capture_output=True, text=True)
    results = {}
    if syntax.returncode == 0:
        for name, test in CASES.items():
            try:
                with tempfile.TemporaryDirectory(prefix="launcher-fixture-") as temp:
                    test(Fixture(Path(temp), args.candidate, args.bash))
            except (AssertionError, KeyError, subprocess.TimeoutExpired) as exc:
                results[name] = str(exc)
            else:
                results[name] = None
    else:
        results = {name: syntax.stderr.strip() for name in CASES}
    passed = sum(reason is None for reason in results.values())
    outcome = {"bash": args.bash, "candidate": str(args.candidate), "syntax_ok": syntax.returncode == 0,
               "passed": passed, "total": len(CASES), "results": results}
    if args.json:
        args.json.write_text(json.dumps(outcome, indent=2) + "\n")
    print(args.candidate.name, args.bash, f"{passed}/{len(CASES)} passed")
    for name, failure in results.items():
        if failure is not None:
            print("FAIL", name, failure)
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
