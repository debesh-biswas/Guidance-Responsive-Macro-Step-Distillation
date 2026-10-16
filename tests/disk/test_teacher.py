import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from guidance_benchmark.disk.data import render_disk, save_benchmark
from guidance_benchmark.core.models import VelocityUNet
from guidance_benchmark.disk.teacher import (
    flow_matching_batch,
    fit_scalar_response,
    load_teacher,
    sample_flow,
    teacher_intervention_responses,
    train_teacher,
)
from guidance_benchmark.core.devices import select_device
from guidance_benchmark.disk.evaluation import summarize_samples


class TeacherModelTests(unittest.TestCase):
    def test_velocity_model_preserves_image_shape(self):
        model = VelocityUNet(base_channels=8)
        output = model(torch.randn(3, 1, 32, 32), torch.tensor([0.1, 0.5, 0.9]))
        self.assertEqual(output.shape, (3, 1, 32, 32))
        self.assertTrue(torch.isfinite(output).all())

    def test_velocity_model_accepts_configurable_input_channels(self):
        model = VelocityUNet(base_channels=8, input_channels=2)
        output = model(torch.randn(3, 2, 32, 32), torch.tensor([0.1, 0.5, 0.9]))
        self.assertEqual(output.shape, (3, 1, 32, 32))

    def test_flow_matching_batch_uses_linear_path(self):
        clean = torch.ones(2, 1, 32, 32)
        noisy, times, velocity = flow_matching_batch(clean, seed=7)
        reconstructed = noisy + (1 - times[:, None, None, None]) * velocity
        torch.testing.assert_close(reconstructed, clean)

    def test_sampling_is_deterministic_for_a_fixed_seed(self):
        model = VelocityUNet(base_channels=8)
        first = sample_flow(model, count=2, steps=2, device=torch.device("cpu"), seed=9)
        second = sample_flow(
            model, count=2, steps=2, device=torch.device("cpu"), seed=9
        )
        torch.testing.assert_close(first, second)
        self.assertEqual(first.shape, (2, 32, 32))

    def test_zero_strength_intervention_matches_unguided_sampling(self):
        model = VelocityUNet(base_channels=8)
        targets = torch.tensor([[0.3, 0.4], [0.7, 0.6]])
        result = teacher_intervention_responses(
            model,
            targets=targets,
            steps=4,
            intervention_time=0.5,
            guidance_strength=0.0,
            device=torch.device("cpu"),
            seed=9,
        )
        torch.testing.assert_close(result["unguided"], result["guided"])

    def test_intervention_time_must_align_with_a_sampling_boundary(self):
        model = VelocityUNet(base_channels=8)
        with self.assertRaisesRegex(ValueError, "sampling boundary"):
            teacher_intervention_responses(
                model,
                targets=torch.tensor([[0.5, 0.5]]),
                steps=4,
                intervention_time=0.4,
                guidance_strength=1.0,
                device=torch.device("cpu"),
                seed=9,
            )

    def test_scalar_response_fit_recovers_known_multiplier(self):
        delta = torch.tensor([[[[1.0, -2.0]]]])
        self.assertAlmostEqual(fit_scalar_response(delta, 3 * delta), 3.0)

    def test_intervention_response_exposes_endpoint_delta(self):
        model = VelocityUNet(base_channels=8)
        result = teacher_intervention_responses(
            model,
            targets=torch.tensor([[0.5, 0.5]]),
            steps=2,
            intervention_time=0.5,
            guidance_strength=0.0,
            device=torch.device("cpu"),
            seed=9,
        )
        torch.testing.assert_close(
            result["guided"] - result["unguided"], result["response"]
        )
        self.assertEqual(result["delta"].shape, (1, 32, 32))
        self.assertEqual(result["state"].shape, (1, 32, 32))

    def test_explicit_cpu_device_is_supported(self):
        self.assertEqual(select_device("cpu").type, "cpu")

    def test_sample_summary_counts_invalid_images(self):
        images = np.stack(
            [
                np.zeros((32, 32), dtype=np.float32),
                render_disk(0.5, 0.5, 4.0),
            ]
        )
        summary = summarize_samples(images)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["valid_count"], 1)
        self.assertEqual(summary["valid_image_rate"], 0.5)


class TeacherTrainingTests(unittest.TestCase):
    def test_tiny_training_run_saves_a_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_benchmark(
                root / "data", sizes={"train": 8, "validation": 4, "test": 4}
            )
            checkpoint = root / "teacher.pt"
            history = train_teacher(
                root / "data",
                checkpoint,
                epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                device_name="cpu",
                base_channels=8,
                limit=8,
                seed=11,
            )
            self.assertTrue(checkpoint.exists())
            self.assertEqual(len(history), 1)
            model, metadata = load_teacher(checkpoint, torch.device("cpu"))
            self.assertIsInstance(model, VelocityUNet)
            self.assertEqual(metadata["base_channels"], 8)
            self.assertTrue(np.isfinite(history[0]["train_loss"]))

    def test_teacher_commands_train_and_sample(self):
        from guidance_benchmark.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_benchmark(
                root / "data", sizes={"train": 8, "validation": 4, "test": 4}
            )
            main(
                [
                    "train-teacher",
                    "--data",
                    str(root / "data"),
                    "--checkpoint",
                    str(root / "teacher.pt"),
                    "--report",
                    str(root / "teacher-training.json"),
                    "--epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--base-channels",
                    "8",
                    "--limit",
                    "8",
                    "--device",
                    "cpu",
                ]
            )
            main(
                [
                    "sample-teacher",
                    "--checkpoint",
                    str(root / "teacher.pt"),
                    "--output",
                    str(root / "samples.npz"),
                    "--report",
                    str(root / "samples.json"),
                    "--preview",
                    str(root / "samples.png"),
                    "--count",
                    "3",
                    "--steps",
                    "2",
                    "--device",
                    "cpu",
                ]
            )
            with np.load(root / "samples.npz") as samples:
                self.assertEqual(samples["images"].shape, (3, 32, 32))
            self.assertTrue((root / "samples.json").exists())
            self.assertTrue((root / "samples.png").exists())
            main(
                [
                    "guide-teacher",
                    "--checkpoint",
                    str(root / "teacher.pt"),
                    "--targets",
                    str(root / "data" / "validation_targets.npz"),
                    "--output",
                    str(root / "guided.npz"),
                    "--report",
                    str(root / "guided.json"),
                    "--preview",
                    str(root / "guided.png"),
                    "--count",
                    "3",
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
            guidance_report = __import__("json").loads(
                (root / "guided.json").read_text()
            )
            self.assertIn("constraint_satisfaction_change", guidance_report)
            self.assertTrue((root / "guided.png").exists())
            main(
                [
                    "compare-responses",
                    "--checkpoint",
                    str(root / "teacher.pt"),
                    "--targets",
                    str(root / "data" / "validation_targets.npz"),
                    "--report",
                    str(root / "baselines.json"),
                    "--preview",
                    str(root / "baselines.png"),
                    "--calibration-count",
                    "2",
                    "--count",
                    "2",
                    "--target-offset",
                    "2",
                    "--steps",
                    "2",
                    "--intervention-time",
                    "0.5",
                    "--guidance-strength",
                    "0",
                    "--seeds",
                    "10",
                    "11",
                    "--device",
                    "cpu",
                ]
            )
            baseline_report = __import__("json").loads(
                (root / "baselines.json").read_text()
            )
            self.assertEqual(baseline_report["fitted_scalar"], 0.0)
            self.assertEqual(len(baseline_report["runs"]), 2)
            main(
                [
                    "train-response",
                    "--data",
                    str(root / "data"),
                    "--teacher-checkpoint",
                    str(root / "teacher.pt"),
                    "--checkpoint",
                    str(root / "response.pt"),
                    "--report",
                    str(root / "response-training.json"),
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
            main(
                [
                    "compare-responses",
                    "--checkpoint",
                    str(root / "teacher.pt"),
                    "--response-checkpoint",
                    str(root / "response.pt"),
                    "--targets",
                    str(root / "data" / "validation_targets.npz"),
                    "--report",
                    str(root / "learned.json"),
                    "--preview",
                    str(root / "learned.png"),
                    "--calibration-count",
                    "2",
                    "--count",
                    "2",
                    "--target-offset",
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
            learned_report = __import__("json").loads(
                (root / "learned.json").read_text()
            )
            self.assertIn("learned", learned_report["aggregate"])
            self.assertTrue((root / "response-training.json").exists())
            self.assertTrue((root / "baselines.png").exists())
