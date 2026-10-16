import csv
import json
import tempfile
import unittest
from pathlib import Path

from guidance_benchmark.disk.analysis import invalidity_flags
from guidance_benchmark.cli import main
from guidance_benchmark.disk.data import save_benchmark
from guidance_benchmark.disk.evaluation import DiskInspection


class InvalidityFlagTests(unittest.TestCase):
    def test_each_evaluator_failure_is_exposed(self):
        cases = {
            "empty_foreground": DiskInspection(False, None, None, None, 0.0, 0.0),
            "fragmented": DiskInspection(False, 0.5, 0.5, 4.0, 0.80, 0.90),
            "radius_too_small": DiskInspection(False, 0.5, 0.5, 2.0, 1.0, 0.90),
            "radius_too_large": DiskInspection(False, 0.5, 0.5, 6.0, 1.0, 0.90),
            "low_disk_iou": DiskInspection(False, 0.5, 0.5, 4.0, 1.0, 0.70),
        }
        for expected, inspection in cases.items():
            with self.subTest(expected=expected):
                self.assertTrue(invalidity_flags(inspection)[expected])

    def test_nonempty_flags_can_overlap(self):
        flags = invalidity_flags(DiskInspection(False, 0.5, 0.5, 2.0, 0.8, 0.7))
        self.assertFalse(flags["empty_foreground"])
        self.assertTrue(flags["fragmented"])
        self.assertTrue(flags["radius_too_small"])
        self.assertTrue(flags["low_disk_iou"])


class AnalysisCommandTests(unittest.TestCase):
    def test_tiny_replay_writes_deterministic_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            teacher = root / "teacher.pt"
            response = root / "response.pt"
            save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
            main(
                [
                    "train-teacher",
                    "--data",
                    str(data),
                    "--checkpoint",
                    str(teacher),
                    "--report",
                    str(root / "teacher.json"),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--base-channels",
                    "8",
                    "--limit",
                    "4",
                    "--device",
                    "cpu",
                ]
            )
            main(
                [
                    "train-response",
                    "--data",
                    str(data),
                    "--teacher-checkpoint",
                    str(teacher),
                    "--checkpoint",
                    str(response),
                    "--report",
                    str(root / "response.json"),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--base-channels",
                    "8",
                    "--train-limit",
                    "4",
                    "--development-count",
                    "2",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            reference = root / "reference.json"
            main(
                [
                    "compare-responses",
                    "--checkpoint",
                    str(teacher),
                    "--response-checkpoint",
                    str(response),
                    "--targets",
                    str(data / "validation_targets.npz"),
                    "--report",
                    str(reference),
                    "--preview",
                    str(root / "reference.png"),
                    "--calibration-count",
                    "2",
                    "--target-offset",
                    "2",
                    "--count",
                    "2",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--seeds",
                    "10",
                    "--device",
                    "cpu",
                ]
            )
            report = root / "analysis.json"
            diagnostics = root / "per-sample.csv"
            runtime_summary = root / "runtime-summary.md"
            main(
                [
                    "analyze-e1-validity",
                    "--teacher-checkpoint",
                    str(teacher),
                    "--response-checkpoint",
                    str(response),
                    "--targets",
                    str(data / "validation_targets.npz"),
                    "--reference-report",
                    str(reference),
                    "--csv",
                    str(diagnostics),
                    "--report",
                    str(report),
                    "--figure",
                    str(root / "analysis.png"),
                    "--summary",
                    str(runtime_summary),
                    "--target-offset",
                    "2",
                    "--count",
                    "2",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--seeds",
                    "10",
                    "--device",
                    "cpu",
                ]
            )

            payload = json.loads(report.read_text())
            self.assertTrue(payload["reference_reproduction"]["passed"])
            self.assertEqual(payload["seeds"], [10])
            with diagnostics.open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 6)
            self.assertEqual(
                [(row["seed"], row["sample_id"], row["method"]) for row in rows],
                sorted(
                    [(row["seed"], row["sample_id"], row["method"]) for row in rows],
                    key=lambda item: (
                        item[0],
                        item[1],
                        {"scalar": 0, "learned": 1, "oracle": 2}[item[2]],
                    ),
                ),
            )
            committed_summary = root / "summary.md"
            main(
                [
                    "summarize-a1-validity",
                    "--report",
                    str(report),
                    "--output",
                    str(committed_summary),
                ]
            )
            self.assertEqual(runtime_summary.read_text(), committed_summary.read_text())
            self.assertTrue((root / "analysis.png").exists())


if __name__ == "__main__":
    unittest.main()
