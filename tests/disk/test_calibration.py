import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from guidance_benchmark.core.io import file_sha256
from guidance_benchmark.disk.calibration import (
    render_summary_markdown,
    run_calibration,
    select_setting,
)
from guidance_benchmark.cli import main
from guidance_benchmark.disk.data import save_benchmark
from guidance_benchmark.disk.teacher import (
    teacher_intervention_endpoint,
    teacher_intervention_responses,
    train_teacher,
)


def _candidate(
    setting_id: str,
    strength: float,
    intervention_time: float,
    csr: float,
    validity: float,
    error: float,
) -> dict[str, object]:
    return {
        "setting_id": setting_id,
        "strength": strength,
        "intervention_time": intervention_time,
        "metrics": {
            "constraint_satisfaction_rate": {"mean": csr, "std": 0.0},
            "valid_image_rate": {"mean": validity, "std": 0.0},
            "position_error_valid_mean": {"mean": error, "std": 0.0},
        },
    }


class SelectionTests(unittest.TestCase):
    def test_exact_thresholds_are_eligible_and_ties_are_deterministic(self):
        reference = _candidate("reference", 200, 0.5, 0.04, 0.92, 0.2)
        candidates = [
            _candidate("later", 100, 0.7, 0.05, 0.90, 0.18),
            _candidate("earlier", 100, 0.3, 0.05, 0.90, 0.18),
            _candidate("below", 50, 0.3, 0.049, 0.95, 0.1),
        ]
        selected, annotated = select_setting(candidates, reference)
        self.assertEqual(selected["setting_id"], "earlier")
        eligibility = {item["setting_id"]: item["eligibility"] for item in annotated}
        self.assertTrue(eligibility["earlier"]["eligible"])
        self.assertFalse(eligibility["below"]["csr_gain"])

    def test_nonfinite_selection_metric_is_ineligible(self):
        reference = _candidate("reference", 200, 0.5, 0.04, 0.92, 0.2)
        candidate = _candidate("bad", 400, 0.5, 0.08, 0.95, float("nan"))
        selected, annotated = select_setting([candidate], reference)
        self.assertIsNone(selected)
        self.assertFalse(annotated[0]["eligibility"]["finite_tie_break_metric"])


class CalibrationRunTests(unittest.TestCase):
    def _fixture(self, root: Path) -> dict[str, Path]:
        data = root / "data"
        save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
        checkpoint = root / "teacher.pt"
        train_teacher(
            data,
            checkpoint,
            epochs=1,
            batch_size=4,
            base_channels=8,
            limit=4,
            device_name="cpu",
        )
        teacher_report = root / "teacher.json"
        teacher_report.write_text(
            json.dumps({"checkpoint_sha256": file_sha256(checkpoint)}) + "\n"
        )
        spec = root / "spec.md"
        spec.write_text("registered test protocol\n")
        return {
            "data": data,
            "checkpoint": checkpoint,
            "teacher_report": teacher_report,
            "spec": spec,
        }

    def _arguments(self, root: Path, fixture: dict[str, Path]) -> dict[str, object]:
        return {
            "teacher_checkpoint": fixture["checkpoint"],
            "teacher_report": fixture["teacher_report"],
            "development_targets": fixture["data"] / "validation_targets.npz",
            "confirmation_targets": root / "confirmation.npz",
            "results_dir": root / "results",
            "report_path": root / "report.json",
            "figure_path": root / "figure.png",
            "summary_path": root / "summary.md",
            "spec_path": fixture["spec"],
            "run_context": {"git_commit": "test", "git_dirty": False},
            "device": torch.device("cpu"),
            "strengths": (0.0, 1.0),
            "intervention_times": (0.5,),
            "development_count": 2,
            "development_seeds": (3,),
            "confirmation_count": 2,
            "confirmation_target_seed": 7707,
            "confirmation_seeds": (5,),
            "steps": 2,
            "batch_size": 2,
            "reference_strength": 0.0,
            "reference_time": 0.5,
        }

    def test_no_eligible_setting_stops_before_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._fixture(root)
            arguments = self._arguments(root, fixture) | {"strengths": (0.0,)}

            def reject_confirmation(*args, **kwargs):
                raise AssertionError("confirmation must remain untouched")

            with patch(
                "guidance_benchmark.disk.calibration.teacher_intervention_endpoint",
                side_effect=RuntimeError("simulated unit failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated unit failure"):
                    run_calibration(**arguments, target_generator=reject_confirmation)
            recovery = json.loads((root / "results" / "recovery.json").read_text())
            self.assertEqual(recovery["completed"], {})
            self.assertEqual(recovery["failures"][0]["error_type"], "RuntimeError")

            report = run_calibration(**arguments, target_generator=reject_confirmation)
            self.assertEqual(
                report["status"], "development_complete_no_eligible_setting"
            )
            self.assertFalse((root / "confirmation.npz").exists())
            self.assertTrue((root / "figure.png").exists())
            self.assertIn(
                "Confirmation targets were not created",
                (root / "summary.md").read_text(),
            )

    def test_tiny_confirmation_is_resumable_and_hash_guarded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._fixture(root)
            arguments = self._arguments(root, fixture)

            def force_first(candidates, reference, **unused):
                annotated = []
                for candidate in candidates:
                    item = dict(candidate)
                    item["eligibility"] = {"eligible": True}
                    annotated.append(item)
                return annotated[0], annotated

            with patch(
                "guidance_benchmark.disk.calibration.select_setting",
                side_effect=force_first,
            ):
                report = run_calibration(**arguments)
                resumed = run_calibration(**arguments)
            self.assertEqual(report["status"], "confirmation_failed")
            self.assertEqual(resumed["decision_rule"], report["decision_rule"])
            self.assertTrue((root / "confirmation.npz").exists())
            self.assertEqual(
                (root / "summary.md").read_text(), render_summary_markdown(resumed)
            )
            unit_paths = sorted((root / "results" / "units").glob("development__*.npz"))
            self.assertTrue(unit_paths)
            with np.load(unit_paths[0], allow_pickle=False) as unit:
                self.assertIn("raw_endpoint", unit.files)
                self.assertIn("position_error", unit.files)
                self.assertIn("sample_ids", unit.files)

            unit_paths[0].write_bytes(unit_paths[0].read_bytes() + b"corrupt")
            with patch(
                "guidance_benchmark.disk.calibration.select_setting",
                side_effect=force_first,
            ):
                with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                    run_calibration(**arguments)

    def test_development_partition_and_endpoint_pairing_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._fixture(root)
            arguments = self._arguments(root, fixture)
            with self.assertRaisesRegex(ValueError, "development partition"):
                run_calibration(**(arguments | {"development_count": 5}))

            from guidance_benchmark.disk.teacher import load_teacher

            model, _ = load_teacher(fixture["checkpoint"], torch.device("cpu"))
            targets = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
            first = teacher_intervention_endpoint(
                model,
                targets=targets,
                steps=2,
                intervention_time=0.5,
                guidance_strength=0,
                device=torch.device("cpu"),
                seed=9,
            )
            second = teacher_intervention_endpoint(
                model,
                targets=targets,
                steps=2,
                intervention_time=0.5,
                guidance_strength=0,
                device=torch.device("cpu"),
                seed=9,
            )
            torch.testing.assert_close(first["endpoint"], second["endpoint"])
            guided = teacher_intervention_endpoint(
                model,
                targets=targets,
                steps=2,
                intervention_time=0.5,
                guidance_strength=1,
                device=torch.device("cpu"),
                seed=9,
            )
            legacy = teacher_intervention_responses(
                model,
                targets=targets,
                steps=2,
                intervention_time=0.5,
                guidance_strength=1,
                device=torch.device("cpu"),
                seed=9,
            )
            torch.testing.assert_close(guided["endpoint"], legacy["guided"])
            torch.testing.assert_close(guided["delta"], legacy["delta"])

    def test_cli_writes_report_figure_and_generated_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = self._fixture(root)
            report = root / "report.json"
            runtime_summary = root / "runtime-summary.md"
            main(
                [
                    "calibrate-teacher-guidance",
                    "--teacher-checkpoint",
                    str(fixture["checkpoint"]),
                    "--teacher-report",
                    str(fixture["teacher_report"]),
                    "--development-targets",
                    str(fixture["data"] / "validation_targets.npz"),
                    "--confirmation-targets",
                    str(root / "confirmation.npz"),
                    "--results-dir",
                    str(root / "results"),
                    "--report",
                    str(report),
                    "--figure",
                    str(root / "figure.png"),
                    "--summary",
                    str(runtime_summary),
                    "--spec",
                    str(fixture["spec"]),
                    "--strengths",
                    "0",
                    "--intervention-times",
                    "0.5",
                    "--development-count",
                    "2",
                    "--development-seeds",
                    "3",
                    "--confirmation-count",
                    "2",
                    "--confirmation-seeds",
                    "5",
                    "--steps",
                    "2",
                    "--batch-size",
                    "2",
                    "--reference-strength",
                    "0",
                    "--reference-time",
                    "0.5",
                    "--device",
                    "cpu",
                ]
            )
            generated = root / "generated-summary.md"
            main(
                [
                    "summarize-e3",
                    "--report",
                    str(report),
                    "--output",
                    str(generated),
                ]
            )
            self.assertEqual(runtime_summary.read_text(), generated.read_text())
            self.assertTrue((root / "figure.png").exists())


if __name__ == "__main__":
    unittest.main()
