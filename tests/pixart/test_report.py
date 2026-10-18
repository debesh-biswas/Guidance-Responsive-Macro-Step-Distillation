"""Unit/variance checks for the committed-record M2 summary; no runtime artifacts."""

from __future__ import annotations

import importlib
import json
import math
import unittest
from pathlib import Path

summarize = importlib.import_module(
    "experiments.M2-pixart-gad-setup.summarize"
).summarize


class ReportTests(unittest.TestCase):
    def test_units_sample_std_and_incomplete_record_rejection(self) -> None:
        path = (
            Path(__file__).resolve().parents[2]
            / "experiments/M2-pixart-gad-setup/jobs/8157531.json"
        )
        record = json.loads(path.read_text())
        record["scheduler_accounting"]["wallclock_seconds"] = 3600
        record["sampling"]["latency"]["teacher"] = list(range(1, 9))
        markdown, planning = summarize(record)
        self.assertEqual(planning["gpu_hours"], 1)
        self.assertEqual(planning["latency"]["teacher"]["mean_seconds"], 4.5)
        self.assertAlmostEqual(
            planning["latency"]["teacher"]["sample_std_seconds"], math.sqrt(6)
        )
        self.assertIn("17 applied student updates", markdown)
        record["sampling"]["latency"]["teacher"][0] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            summarize(record)
        record["status"] = "failed"
        with self.assertRaisesRegex(ValueError, "completed"):
            summarize(record)
