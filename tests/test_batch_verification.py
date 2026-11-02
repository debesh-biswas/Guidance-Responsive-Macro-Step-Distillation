"""Tiny static test suites exercise batch result accounting; no model imports."""

from __future__ import annotations
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path


class BatchVerificationTests(unittest.TestCase):
    def test_success_and_failure_are_accounted_and_persisted(self) -> None:
        m = importlib.import_module("scripts.active.verify_project_relocation")

        class Fixture(unittest.TestCase):
            def check_pass(self) -> None:
                self.assertTrue(True)

            def check_fail(self) -> None:
                self.fail("injected fixture failure")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for names, expected in [
                (["check_pass"], "passed"),
                (["check_pass", "check_fail"], "failed"),
            ]:
                path = root / (expected + ".json")
                suite = unittest.TestSuite(Fixture(name) for name in names)
                result = m.run_suite(
                    suite, path, dict(job_id="fixture"), stream=io.StringIO()
                )
                saved = json.loads(path.read_text())
                self.assertEqual(result["status"], expected)
                self.assertEqual(saved["completed"], len(names))
                self.assertTrue(saved["all_tests_accounted_for"])
                self.assertIn("end", saved)
                self.assertEqual(len(saved["failures"]), int(expected == "failed"))

    def test_empty_suite_cannot_claim_success(self) -> None:
        m = importlib.import_module("scripts.active.verify_project_relocation")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                m.run_suite(
                    unittest.TestSuite(),
                    Path(tmp) / "report.json",
                    {},
                    stream=io.StringIO(),
                )

    def test_class_setup_error_is_in_terminal_report(self) -> None:
        m = importlib.import_module("scripts.active.verify_project_relocation")

        class Fixture(unittest.TestCase):
            @classmethod
            def setUpClass(cls) -> None:
                raise RuntimeError("injected class setup error")

            def check(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            result = m.run_suite(
                unittest.TestSuite([Fixture("check")]),
                Path(tmp) / "report.json",
                {},
                stream=io.StringIO(),
            )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["errors"]), 1)
            self.assertIn(
                "injected class setup error", result["errors"][0]["traceback"]
            )

    def test_failed_postcheck_cannot_leave_passed_report(self) -> None:
        m = importlib.import_module("scripts.active.verify_project_relocation")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            report = dict(status="passed")
            with self.assertRaises(ValueError):
                m.enforce_affinity(report, path, [0, 1])
            saved = json.loads(path.read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["final_cpu_affinity"], [0, 1])
