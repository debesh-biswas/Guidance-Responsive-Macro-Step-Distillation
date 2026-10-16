import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from guidance_benchmark.cli import main
from guidance_benchmark.disk.data import save_benchmark, save_target_archive
from guidance_benchmark.disk.response import (
    soft_dice_endpoint_loss,
    train_structure_aware_response,
)
from guidance_benchmark.disk.teacher import train_teacher


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConfirmationTargetTests(unittest.TestCase):
    def test_standalone_targets_are_deterministic_and_stably_named(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.npz"
            second = root / "second.npz"
            save_target_archive(first, count=3, seed=6606, prefix="confirmation")
            save_target_archive(second, count=3, seed=6606, prefix="confirmation")
            with np.load(first) as left, np.load(second) as right:
                np.testing.assert_array_equal(left["targets"], right["targets"])
                np.testing.assert_array_equal(
                    left["sample_ids"],
                    [
                        "confirmation-000000",
                        "confirmation-000001",
                        "confirmation-000002",
                    ],
                )
                self.assertEqual(int(left["seed"]), 6606)
                self.assertEqual(str(left["split"]), "confirmation")


class StructureLossTests(unittest.TestCase):
    def test_soft_dice_is_zero_for_identical_nonempty_endpoints(self):
        endpoint = torch.zeros(2, 1, 4, 4)
        endpoint[:, :, 1:3, 1:3] = 1
        self.assertAlmostEqual(float(soft_dice_endpoint_loss(endpoint, endpoint)), 0.0)
        shifted = torch.roll(endpoint, shifts=1, dims=-1)
        self.assertGreater(float(soft_dice_endpoint_loss(shifted, endpoint)), 0.0)

    def test_no_eligible_checkpoint_is_reported_without_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
            teacher = root / "teacher.pt"
            train_teacher(
                data,
                teacher,
                epochs=1,
                batch_size=4,
                base_channels=8,
                limit=4,
                device_name="cpu",
            )
            metadata = train_structure_aware_response(
                data,
                teacher,
                root / "structured.pt",
                loss_weights=(0.0, 0.01),
                epochs=1,
                batch_size=4,
                base_channels=8,
                train_limit=4,
                development_count=2,
                steps=2,
                intervention_time=0.5,
                guidance_strength=0,
                device_name="cpu",
            )
            self.assertIsNone(metadata["selected"])
            self.assertEqual(len(metadata["candidate_histories"]), 2)
            self.assertFalse((root / "structured.pt").exists())

    def test_interrupted_training_resumes_exactly_and_rejects_config_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
            teacher = root / "teacher.pt"
            train_teacher(
                data,
                teacher,
                epochs=1,
                batch_size=4,
                base_channels=8,
                limit=4,
                device_name="cpu",
            )
            recovery = root / "recovery.pt"
            from guidance_benchmark.disk import response as response_module

            original_save = response_module._atomic_torch_save
            interrupted = False

            def save_then_interrupt(payload, path):
                nonlocal interrupted
                original_save(payload, path)
                if (
                    path == recovery
                    and payload.get("next_epoch") == 2
                    and not interrupted
                ):
                    interrupted = True
                    raise RuntimeError("simulated scheduler termination")

            common = {
                "loss_weights": (0.0,),
                "epochs": 2,
                "batch_size": 4,
                "base_channels": 8,
                "train_limit": 4,
                "development_count": 2,
                "steps": 2,
                "intervention_time": 0.5,
                "guidance_strength": 0,
                "device_name": "cpu",
            }
            with patch.object(
                response_module, "_atomic_torch_save", side_effect=save_then_interrupt
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "simulated scheduler termination"
                ):
                    train_structure_aware_response(
                        data,
                        teacher,
                        root / "resumed.pt",
                        recovery_checkpoint_path=recovery,
                        **common,
                    )

            resumed = train_structure_aware_response(
                data,
                teacher,
                root / "resumed.pt",
                recovery_checkpoint_path=recovery,
                **common,
            )
            uninterrupted = train_structure_aware_response(
                data,
                teacher,
                root / "uninterrupted.pt",
                **common,
            )
            self.assertTrue(resumed["resumed_from_recovery"])
            self.assertEqual(
                resumed["candidate_histories"], uninterrupted["candidate_histories"]
            )
            saved = torch.load(recovery, map_location="cpu", weights_only=True)
            self.assertEqual(saved["candidate_index"], 1)
            with self.assertRaisesRegex(ValueError, "configuration does not match"):
                train_structure_aware_response(
                    data,
                    teacher,
                    root / "changed.pt",
                    recovery_checkpoint_path=recovery,
                    **(common | {"batch_size": 2}),
                )


class E2ConfirmationCommandTests(unittest.TestCase):
    def test_tiny_confirmation_reports_all_registered_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
            teacher = root / "teacher.pt"
            response = root / "response.pt"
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
            selected = {"loss_weight": 0.01, "epoch": 1}
            structured = root / "structured.pt"
            structured_checkpoint = torch.load(
                response, map_location="cpu", weights_only=True
            )
            structured_checkpoint["selected"] = selected
            torch.save(structured_checkpoint, structured)
            targets = data / "confirmation.npz"
            main(
                [
                    "generate-e2-confirmation",
                    "--output",
                    str(targets),
                    "--count",
                    "2",
                    "--seed",
                    "6606",
                ]
            )
            training_report = root / "structured-training.json"
            training_report.write_text(
                json.dumps(
                    {
                        "selected": selected,
                        "teacher_checkpoint_sha256": _sha256(teacher),
                        "response_checkpoint_sha256": _sha256(structured),
                    }
                )
            )
            report = root / "confirmation.json"
            main(
                [
                    "confirm-e2",
                    "--teacher-checkpoint",
                    str(teacher),
                    "--e1-checkpoint",
                    str(response),
                    "--structured-checkpoint",
                    str(structured),
                    "--e1-report",
                    str(root / "response.json"),
                    "--training-report",
                    str(training_report),
                    "--targets",
                    str(targets),
                    "--report",
                    str(report),
                    "--preview",
                    str(root / "preview.png"),
                    "--count",
                    "2",
                    "--target-seed",
                    "6606",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--seeds",
                    "43",
                    "--device",
                    "cpu",
                ]
            )
            payload = json.loads(report.read_text())
            self.assertEqual(
                set(payload["aggregate"]),
                {
                    "unguided",
                    "identity",
                    "scalar",
                    "e1_learned",
                    "structured",
                    "oracle",
                },
            )
            self.assertFalse(payload["decision_rule"]["passed"])
            analysis_report = root / "a3.json"
            analysis_csv = root / "a3.csv"
            runtime_summary = root / "a3-runtime-summary.md"
            main(
                [
                    "analyze-e2-validity",
                    "--teacher-checkpoint",
                    str(teacher),
                    "--response-checkpoint",
                    str(structured),
                    "--training-report",
                    str(training_report),
                    "--targets",
                    str(targets),
                    "--reference-report",
                    str(report),
                    "--csv",
                    str(analysis_csv),
                    "--report",
                    str(analysis_report),
                    "--figure",
                    str(root / "a3.png"),
                    "--summary",
                    str(runtime_summary),
                    "--count",
                    "2",
                    "--target-seed",
                    "6606",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--seeds",
                    "43",
                    "--device",
                    "cpu",
                ]
            )
            analysis_payload = json.loads(analysis_report.read_text())
            self.assertTrue(analysis_payload["reference_reproduction"]["passed"])
            self.assertEqual(analysis_payload["candidate_method"], "structured")
            with analysis_csv.open(newline="") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 6)
            committed_a3_summary = root / "a3-summary.md"
            main(
                [
                    "summarize-a3-validity",
                    "--report",
                    str(analysis_report),
                    "--output",
                    str(committed_a3_summary),
                ]
            )
            self.assertEqual(
                runtime_summary.read_text(), committed_a3_summary.read_text()
            )
            self.assertTrue((root / "a3.png").exists())
            summary = root / "summary.md"
            main(["summarize-e2", "--report", str(report), "--output", str(summary)])
            self.assertIn("E2 pass: False", summary.read_text())
            self.assertTrue((root / "preview.png").exists())


if __name__ == "__main__":
    unittest.main()
