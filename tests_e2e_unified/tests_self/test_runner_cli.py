"""Self-tests for run_e2e_suite.py CLI runner."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace

RUNNER_PATH = Path(__file__).resolve().parents[1] / "run_e2e_suite.py"


class TestRunnerCLI(unittest.TestCase):
    def test_empty_root_emits_graceful_json_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(RUNNER_PATH), "--root", tmp, "--tier", "1,2,3,4", "--json", "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn("Traceback", proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertIn("summary", payload)
            self.assertIn("results", payload)
            self.assertEqual(payload["summary"]["passed"], 0)
            self.assertGreater(payload["summary"]["missing_targets"], 0)
            for item in payload["results"]:
                self.assertEqual(item["status"], "FAIL")
                self.assertIn("missing target", item["summary"])

    def test_clean_workspace_all_tiers_exit_zero_including_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            for extra in ([], ["--strict"]):
                proc = subprocess.run(
                    [sys.executable, str(RUNNER_PATH), "--root", tmp, "--tier", "1,2,3,4", "--json", *extra],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["summary"]["failed"], 0)
                self.assertEqual(payload["summary"]["total"], 13)

    def test_invalid_tier_returns_exit_two(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(RUNNER_PATH), "--tier", "9"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
