import json
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from guidance_benchmark.disk.data import generate_split, render_disk, save_benchmark
from guidance_benchmark.disk.evaluation import evaluate_predictions, inspect_disk


class DataTests(unittest.TestCase):
    def test_render_is_deterministic_and_bounded(self):
        first = render_disk(0.4, 0.6, 4.0)
        second = render_disk(0.4, 0.6, 4.0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (32, 32))
        self.assertEqual(first.dtype, np.float32)
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)

    def test_splits_are_reproducible_and_ids_are_disjoint(self):
        train = generate_split("train", 8, 1101)
        repeated = generate_split("train", 8, 1101)
        validation = generate_split("validation", 8, 2202)
        np.testing.assert_array_equal(train["images"], repeated["images"])
        self.assertTrue(set(train["sample_ids"]).isdisjoint(validation["sample_ids"]))

    def test_save_benchmark_writes_expected_splits_and_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            save_benchmark(
                Path(directory), sizes={"train": 4, "validation": 3, "test": 2}
            )
            self.assertTrue((Path(directory) / "train.npz").exists())
            self.assertTrue((Path(directory) / "validation_targets.npz").exists())
            with np.load(Path(directory) / "test.npz") as test:
                self.assertEqual(test["images"].shape, (2, 32, 32))


class EvaluationTests(unittest.TestCase):
    def test_inspector_recovers_rendered_disk_geometry(self):
        image = render_disk(0.4, 0.6, 4.0)
        result = inspect_disk(image)
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.center_x, 0.4, delta=0.02)
        self.assertAlmostEqual(result.center_y, 0.6, delta=0.02)
        self.assertAlmostEqual(result.radius, 4.0, delta=0.6)

    def test_position_threshold_is_inclusive_and_invalid_images_fail(self):
        first = render_disk(0.50, 0.50, 4.0)
        second = render_disk(0.56, 0.50, 4.0)
        first_center = inspect_disk(first)
        second_center = inspect_disk(second)
        images = np.stack([first, second, np.zeros((32, 32), dtype=np.float32)])
        targets = np.array(
            [
                [first_center.center_x + 0.049, first_center.center_y],
                [second_center.center_x + 0.051, second_center.center_y],
                [0.50, 0.50],
            ],
            dtype=np.float32,
        )
        report = evaluate_predictions(images, targets, np.array(["a", "b", "c"]))
        self.assertEqual(report["count"], 3)
        self.assertEqual(report["success_count"], 1)
        self.assertAlmostEqual(report["constraint_satisfaction_rate"], 1 / 3)
        self.assertAlmostEqual(report["valid_image_rate"], 2 / 3)

    def test_pathological_images_are_invalid(self):
        blank = np.zeros((32, 32), dtype=np.float32)
        full = np.ones((32, 32), dtype=np.float32)
        fragmented = np.zeros((32, 32), dtype=np.float32)
        fragmented[2:5, 2:5] = 1
        fragmented[25:28, 25:28] = 1
        nonfinite = render_disk(0.5, 0.5, 4.0)
        nonfinite[0, 0] = np.nan
        for image in (blank, full, fragmented, nonfinite):
            self.assertFalse(inspect_disk(image).valid)

    def test_report_can_be_serialized_as_json(self):
        image = render_disk(0.5, 0.5, 4.0)[None]
        report = evaluate_predictions(image, np.array([[0.5, 0.5]]), np.array(["one"]))
        json.dumps(report, allow_nan=False)
        self.assertTrue(math.isfinite(report["position_error_valid_mean"]))

    def test_nonfinite_targets_are_rejected(self):
        image = render_disk(0.5, 0.5, 4.0)[None]
        with self.assertRaisesRegex(ValueError, "targets must be finite"):
            evaluate_predictions(image, np.array([[np.nan, 0.5]]), np.array(["one"]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class GuidanceTests(unittest.TestCase):
    def test_loss_is_finite_for_blank_images_and_gradient_moves_centroid(self):
        import torch

        from guidance_benchmark.disk.guidance import position_loss

        blank = torch.zeros((1, 1, 32, 32), requires_grad=True)
        self.assertTrue(
            torch.isfinite(position_loss(blank, torch.tensor([[0.5, 0.5]])))
        )

        image = torch.tensor(
            render_disk(0.35, 0.5, 4.0)[None, None], requires_grad=True
        )
        target = torch.tensor([[0.65, 0.5]])
        before = position_loss(image, target)
        (gradient,) = torch.autograd.grad(before, image)
        after = position_loss((image - 0.05 * gradient).clamp(0, 1), target)
        self.assertLess(float(after.detach()), float(before.detach()))


class CommandTests(unittest.TestCase):
    def test_generate_and_evaluate_commands_work_end_to_end(self):
        from guidance_benchmark.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            main(["generate", "--output", str(root / "benchmark"), "--small"])
            with np.load(root / "benchmark" / "validation.npz") as data:
                images = data["images"][:3]
                sample_ids = data["sample_ids"][:3]
            targets = np.array(
                [
                    [inspect_disk(image).center_x, inspect_disk(image).center_y]
                    for image in images
                ],
                dtype=np.float32,
            )
            np.savez_compressed(
                root / "predictions.npz", images=images, sample_ids=sample_ids
            )
            np.savez_compressed(
                root / "targets.npz", targets=targets, sample_ids=sample_ids
            )
            main(
                [
                    "evaluate",
                    str(root / "predictions.npz"),
                    "--targets",
                    str(root / "targets.npz"),
                    "--output",
                    str(root / "report.json"),
                ]
            )
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["count"], 3)
            self.assertEqual(report["success_count"], 3)
