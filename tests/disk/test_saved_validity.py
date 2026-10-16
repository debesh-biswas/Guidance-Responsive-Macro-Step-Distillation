import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from guidance_benchmark.disk.saved_validity import (
    analyze,
    cohort_summary,
    digest,
    failure_flags,
)


class SavedValidityTests(unittest.TestCase):
    def test_flags_overlap_and_empty_cohort_is_defined(self):
        flags = failure_flags(
            {"radius": 7, "main_component_fraction": 0.8, "disk_iou": 0.6}
        )
        self.assertEqual(sum(flags.values()), 3)
        summary = cohort_summary([], np.empty((0, 32, 32)))
        self.assertEqual(summary["count"], 0)
        self.assertIsNone(summary["raw_out_of_range_fraction"])
        json.dumps(summary, allow_nan=False)

    def test_invalid_artifact_and_report_reproduction_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [{"seed": seed} for seed in (83, 89, 97)]
            report = root / "report.json"
            report.write_text(json.dumps({"status": "passed", "runs": runs}))
            unit = root / "confirmation-seed-83.npz"
            unit.write_bytes(b"bad artifact")
            unit.with_suffix(".json").write_text(
                json.dumps({"artifact_sha256": "wrong", "run": runs[0]})
            )
            with self.assertRaisesRegex(ValueError, "integrity/report"):
                analyze(report, root)

    def test_failure_rates_and_dominance_use_full_cohort(self):
        records = [
            {"radius": 4, "main_component_fraction": 1, "disk_iou": iou}
            for iou in (0.7, 0.8, 0.9)
        ]
        summary = cohort_summary(records, np.zeros((3, 32, 32)))
        self.assertEqual(summary["dominant"], ["disk_iou"])
        self.assertAlmostEqual(summary["failure_rates"]["disk_iou"], 2 / 3)

    def test_saved_flags_must_reproduce_report_validity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [
                {"seed": seed, "methods": {"unguided": {"valid_image_rate": 1.0}}}
                for seed in (83, 89, 97)
            ]
            report = root / "report.json"
            report.write_text(json.dumps({"status": "passed", "runs": runs}))
            unit = root / "confirmation-seed-83.npz"
            np.savez_compressed(
                unit,
                sample_ids=np.array([f"e5-confirmation-{i:06d}" for i in range(1000)]),
                unguided_valid=np.zeros(1000, dtype=bool),
            )
            unit.with_suffix(".json").write_text(
                json.dumps({"artifact_sha256": digest(unit), "run": runs[0]})
            )
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                analyze(report, root)
