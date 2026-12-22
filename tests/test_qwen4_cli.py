"""Run with python3 tests/test_qwen4_cli.py after scripts/build.sh qwen4."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class MaxContextArgumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        build = Path(os.environ.get("FRANKENSTEIN_BUILD_DIR") or root / "build")
        cls.engine = build.resolve() / "qwen4_engine"
        if not cls.engine.is_file():
            raise FileNotFoundError(f"Build the Qwen4 engine first: {cls.engine}")

    def run_engine(self, *args):
        # Without a prompt, argument validation and usage both finish before model loading.
        return subprocess.run(
            [str(self.engine), *args], capture_output=True, text=True, timeout=10
        )

    def assert_invalid_context(self, *values):
        result = self.run_engine("--max-ctx", *values)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Invalid --max-ctx:", result.stderr)
        self.assertNotIn("Usage:", result.stderr)

    def test_reports_overflow_instead_of_aborting(self):
        self.assert_invalid_context("18446744073709555712")  # 2**64 + 4096

    def test_reports_overflow_instead_of_wrapping_to_4096(self):
        self.assert_invalid_context("4294971392")  # 2**32 + 4096

    def test_rejects_values_above_the_engine_limit(self):
        self.assert_invalid_context("1048577")

    def test_rejects_missing_and_malformed_values(self):
        for values in ((), ("-1",), ("4096x",)):
            with self.subTest(values=values):
                self.assert_invalid_context(*values)

    def test_accepts_auto_leading_zeroes_and_maximum(self):
        for value in ("0", "0004096", "1048576"):
            with self.subTest(value=value):
                result = self.run_engine("--max-ctx", value)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Usage: qwen4_engine", result.stderr)
                self.assertNotIn("Invalid --max-ctx:", result.stderr)


    def test_fabric_opt_outs_override_the_preset_in_either_order(self):
        opts = ("--no-ane", "--no-amx")
        with tempfile.TemporaryDirectory() as weights:
            for args in (("--frankenstein", *opts), (*opts, "--frankenstein")):
                with self.subTest(args=args):
                    result = self.run_engine("--weights", weights, "--tokens", "1", *args)
                    self.assertIn("fabrics: ANE=off AMX=off", result.stderr)

if __name__ == "__main__":
    unittest.main()
