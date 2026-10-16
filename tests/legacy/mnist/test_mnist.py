import gzip
import inspect
import json
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from torch import nn

from guidance_benchmark.legacy.mnist.mnist import (
    MnistConfig,
    aggregate,
    alpha_schedule,
    balanced_targets,
    confidence_threshold,
    fit_model,
    gate,
    generate,
    image_tensor,
    manifold_membership,
    measure,
    neighbor_radii,
    normalized_change,
    pixel_features,
    run_mnist,
    select_setting,
)
from guidance_benchmark.legacy.mnist.mnist_data import (
    fetch_train_file,
    file_hash,
    parse_idx,
    split_indices,
)


class DataTests(unittest.TestCase):
    def test_idx_magic_count_dimensions_payload_and_labels(self):
        image = gzip.compress(
            struct.pack(">IIII", 2051, 2, 28, 28) + bytes(2 * 28 * 28)
        )
        self.assertEqual(parse_idx(image, images=True, count=2).shape, (2, 28, 28))
        labels = gzip.compress(struct.pack(">II", 2049, 2) + bytes([0, 9]))
        np.testing.assert_array_equal(parse_idx(labels, images=False, count=2), [0, 9])
        for bad in (
            gzip.compress(struct.pack(">II", 2049, 2) + bytes([0, 10])),
            gzip.compress(struct.pack(">II", 1234, 2) + bytes([0, 1])),
            gzip.compress(struct.pack(">II", 2049, 2) + bytes([0, 1, 2])),
        ):
            with self.assertRaises(ValueError):
                parse_idx(bad, images=False, count=2)

    def test_only_training_resources_can_be_downloaded_and_retry_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            opener = MagicMock(side_effect=OSError("offline"))
            with self.assertRaisesRegex(ValueError, "only official"):
                fetch_train_file(
                    "t10k-images-idx3-ubyte.gz", root / "test", opener=opener
                )
            opener.assert_not_called()
            sleeper = MagicMock()
            with self.assertRaises(OSError):
                fetch_train_file(
                    "train-images-idx3-ubyte.gz",
                    root / "train",
                    opener=opener,
                    sleeper=sleeper,
                )
            self.assertEqual(opener.call_count, 3)
            self.assertEqual(sleeper.call_count, 2)
            self.assertTrue(
                all("t10k" not in str(call) for call in opener.call_args_list)
            )

    def test_download_checksum_content_type_and_oversize_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            response = MagicMock()
            response.__enter__.return_value = response
            response.headers = {"Content-Type": "text/html"}
            with self.assertRaisesRegex(ValueError, "content type"):
                fetch_train_file(
                    "train-labels-idx1-ubyte.gz",
                    Path(directory) / "labels",
                    opener=lambda *a, **kw: response,
                )
            response.headers = {"Content-Type": "application/octet-stream"}
            response.read.return_value = b"corrupted"
            with self.assertRaisesRegex(ValueError, "corrupt"):
                fetch_train_file(
                    "train-labels-idx1-ubyte.gz",
                    Path(directory) / "labels",
                    opener=lambda *a, **kw: response,
                )
            response.headers["Content-Length"] = str(20 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "oversized"):
                fetch_train_file(
                    "train-labels-idx1-ubyte.gz",
                    Path(directory) / "labels",
                    opener=lambda *a, **kw: response,
                )

    def test_splits_and_pixel_scaling_preserve_black_padding(self):
        splits = split_indices()
        all_ids = np.concatenate(list(splits.values()))
        np.testing.assert_array_equal(np.sort(all_ids), np.arange(60000))
        np.testing.assert_array_equal(splits["train"], split_indices()["train"])
        classifier = image_tensor(
            np.full((2, 28, 28), 255, np.uint8), torch.device("cpu"), False
        )
        teacher = image_tensor(
            np.full((2, 28, 28), 255, np.uint8), torch.device("cpu"), True
        )
        self.assertEqual(tuple(classifier.shape), (2, 1, 32, 32))
        self.assertEqual(float(classifier[0, 0, 0, 0]), 0)
        self.assertEqual(float(teacher[0, 0, 0, 0]), -1)
        self.assertEqual(float(teacher[0, 0, 2, 2]), 1)


class ZeroVelocity(nn.Module):
    def forward(self, states, times):
        return torch.zeros_like(states)


class BrightnessClassifier(nn.Module):
    def forward(self, images):
        value = images.mean(dim=(1, 2, 3))
        return torch.stack([value * (index + 1) for index in range(10)], dim=1)


def small_config():
    return MnistConfig(
        classifier_epochs=1,
        teacher_epochs=1,
        batch_size=10,
        base_channels=8,
        guidance_width=8,
        evaluator_width=16,
        steps=2,
        diffusion_steps=10,
        reference_per_class=1,
        development_count=10,
        confirmation_count=10,
        development_seeds=(131,),
        confirmation_seeds=(149,),
        guidance_times=(0.5,),
        strengths=(0.005,),
        minimum_accuracy=0,
        minimum_quality=0,
        minimum_class_fraction=0,
        csr_gain=0,
        quality_margin=1,
    )


class SamplerAndMetricTests(unittest.TestCase):
    def test_flow_and_ddim_equations_and_zero_guidance_equivalence(self):
        config = small_config()
        model = ZeroVelocity()
        targets = balanced_targets(10, 1201)
        noise = torch.randn(
            (10, 1, 32, 32), generator=torch.Generator().manual_seed(131)
        )[:, 0]
        for family in ("flow", "diffusion"):
            output = generate(
                model,
                BrightnessClassifier(),
                family=family,
                targets=targets,
                seed=131,
                config=config,
                device=torch.device("cpu"),
            )
            still = generate(
                model,
                BrightnessClassifier(),
                family=family,
                targets=targets,
                seed=131,
                config=config,
                device=torch.device("cpu"),
                tau=0.5,
                strength=0,
            )
            torch.testing.assert_close(output, still, rtol=0, atol=0)
            expected = (
                noise
                if family == "flow"
                else noise / alpha_schedule(10, torch.device("cpu"))[-1].sqrt()
            )
            torch.testing.assert_close(output, expected)
        self.assertNotIn("evaluator", inspect.signature(generate).parameters)

    def test_normalized_gradient_has_fixed_rms_and_zero_stays_zero(self):
        gradient = torch.randn(3, 1, 32, 32)
        change = normalized_change(gradient, 0.02)
        torch.testing.assert_close(
            change.square().mean((1, 2, 3)).sqrt(), torch.full((3,), 0.02)
        )
        self.assertEqual(
            float(normalized_change(torch.zeros_like(gradient), 0.1).abs().sum()), 0
        )

    def test_pixel_neighbors_exclude_self_and_membership_is_inclusive(self):
        reference = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
        radii = neighbor_radii(reference)
        torch.testing.assert_close(radii, torch.tensor([3.0, 2.0, 2.0, 2.0, 3.0]))
        membership = manifold_membership(
            torch.tensor([[7.0], [7.01]]), reference, radii
        )
        self.assertEqual(membership.tolist(), [True, False])
        with self.assertRaisesRegex(ValueError, "more than k"):
            neighbor_radii(reference[:3])

    def test_threshold_uses_correct_real_predictions_only(self):
        logits = torch.tensor([[4.0, 0.0], [0.0, 2.0], [0.0, 100.0]])
        threshold = confidence_threshold(logits, np.array([0, 1, 0]))
        expected = np.quantile(logits.softmax(1).max(1).values.numpy()[:2], 0.05)
        self.assertAlmostEqual(threshold, expected)
        with self.assertRaisesRegex(ValueError, "without correct"):
            confidence_threshold(logits, np.array([1, 0, 0]))

    def test_quality_and_class_success_are_separate_and_nonfinite_stays_invalid(self):
        raw = torch.zeros(10, 32, 32)
        raw[0, 0, 0] = torch.nan
        features = pixel_features(torch.zeros(10, 32, 32))
        metrics, arrays = measure(
            raw,
            balanced_targets(10, 1201),
            evaluator=BrightnessClassifier(),
            guidance=BrightnessClassifier(),
            threshold=0,
            reference=features,
            reference_radii=torch.full((10,), 100.0),
            real_bank=features,
            device=torch.device("cpu"),
            batch_size=10,
        )
        self.assertFalse(arrays["quality_proxy"][0])
        self.assertFalse(arrays["success_proxy"][0])
        self.assertAlmostEqual(metrics["quality_proxy_rate"], 0.9, places=6)
        self.assertLessEqual(metrics["CSR_proxy"], metrics["quality_proxy_rate"])
        json.dumps(metrics, allow_nan=False)

    def test_gate_inclusive_selection_ties_and_population_std(self):
        config = MnistConfig()
        metric = {
            "CSR_proxy": {"mean": 0.1},
            "quality_proxy_rate": {"mean": 0.9},
            "class_fractions": {"mean": [0.1] * 10},
        }
        passing = metric | {
            "CSR_proxy": {"mean": 0.2},
            "quality_proxy_rate": {"mean": 0.88},
        }
        self.assertTrue(gate(passing, metric, config)["passed"])
        low = passing | {"quality_proxy_rate": {"mean": 0.879}}
        self.assertFalse(gate(low, metric, config)["passed"])
        choices = [
            {"tau": tau, "strength": strength, "aggregate": passing}
            for tau, strength in ((0.7, 0.05), (0.5, 0.02), (0.3, 0.02))
        ]
        self.assertEqual(select_setting(choices, metric, config)["tau"], 0.3)
        self.assertIsNone(select_setting([], metric, config))
        result = aggregate(
            [
                {"x": 1.0, "class_fractions": [0.1] * 10},
                {"x": 3.0, "class_fractions": [0.1] * 10},
            ]
        )
        self.assertEqual(result["x"], {"mean": 2.0, "std": 1.0})


def fixture(root):
    data = root / "data"
    data.mkdir()
    labels = np.arange(100, dtype=np.uint8) % 10
    images = np.random.default_rng(5).integers(0, 256, (100, 28, 28), dtype=np.uint8)
    archive = data / "training-source.npz"
    np.savez_compressed(archive, images=images, labels=labels)
    indices = {
        "train": list(range(60)),
        "development": list(range(60, 80)),
        "confirmation": list(range(80, 100)),
    }
    split_hashes = {}
    for name, ids in indices.items():
        path = data / f"{name}.npz"
        np.savez_compressed(
            path, images=images[ids], labels=labels[ids], original_indices=np.array(ids)
        )
        split_hashes[name] = file_hash(path)
    manifest = {
        "archive_sha256": file_hash(archive),
        "official_test_downloaded": False,
        "count": 100,
        "indices": indices,
        "split_sha256": split_hashes,
    }
    (data / "manifest.json").write_text(json.dumps(manifest))
    spec = root / "spec.md"
    spec.write_text("synthetic registered test spec")
    return dict(
        data_root=data,
        results_root=root / "results",
        report_path=root / "report.json",
        summary_path=root / "summary.md",
        spec_path=spec,
        device_name="cpu",
        config=small_config(),
    )


class RecoveryAndRunnerTests(unittest.TestCase):
    def test_exact_epoch_resume_and_configuration_rejection(self):
        import guidance_benchmark.legacy.mnist.mnist as module

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = np.random.default_rng(4).integers(
                0, 256, (10, 28, 28), dtype=np.uint8
            )
            labels = np.arange(10, dtype=np.uint8)
            config = replace(small_config(), classifier_epochs=2)
            common = dict(
                config=config, provenance={"fixed": True}, device=torch.device("cpu")
            )
            original = module._atomic_torch_save

            def interrupt(payload, path):
                original(payload, path)
                if path.name == "guidance-recovery.pt" and payload["next_epoch"] == 2:
                    raise RuntimeError("interrupted")

            with patch.object(module, "_atomic_torch_save", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    fit_model(
                        "guidance",
                        raw,
                        labels,
                        raw,
                        labels,
                        root=root / "resumed",
                        **common,
                    )
            resumed, metadata = fit_model(
                "guidance", raw, labels, raw, labels, root=root / "resumed", **common
            )
            baseline, baseline_metadata = fit_model(
                "guidance", raw, labels, raw, labels, root=root / "baseline", **common
            )
            self.assertEqual(metadata["history"], baseline_metadata["history"])
            for name, value in baseline.state_dict().items():
                torch.testing.assert_close(
                    resumed.state_dict()[name], value, rtol=0, atol=0
                )
            with self.assertRaisesRegex(ValueError, "provenance"):
                fit_model(
                    "guidance",
                    raw,
                    labels,
                    raw,
                    labels,
                    root=root / "resumed",
                    **(common | {"provenance": {"fixed": False}}),
                )

    def test_complete_synthetic_pipeline_and_resume_without_model_work(self):
        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            with patch(
                "guidance_benchmark.legacy.mnist.mnist.select_setting",
                side_effect=lambda candidates, *a: candidates[0],
            ):
                report = run_mnist(**args)
                self.assertIn(
                    report["status"], ("confirmation_passed", "failed_confirmation")
                )
                self.assertEqual(
                    set(report["models"]),
                    {"guidance", "evaluator", "flow", "diffusion"},
                )
                self.assertTrue(
                    (args["results_root"] / "confirmation-targets.npz").exists()
                )
                with patch(
                    "guidance_benchmark.legacy.mnist.mnist.generate",
                    side_effect=AssertionError("sampler reran"),
                ):
                    resumed = run_mnist(**args)
                self.assertEqual(resumed["confirmation"], report["confirmation"])
            unit_path = next((args["results_root"] / "units").glob("*.npz"))
            unit_path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                run_mnist(**args)
            args["spec_path"].write_text("changed")
            with self.assertRaisesRegex(ValueError, "recovery source/input"):
                run_mnist(**args)

    def test_classifier_failure_stops_before_teacher_training(self):
        import guidance_benchmark.legacy.mnist.mnist as module

        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            original = module.fit_model

            def weak_classifier(role, *a, **kw):
                if role in ("flow", "diffusion"):
                    raise AssertionError("teacher trained after classifier failure")
                model, metadata = original(role, *a, **kw)
                metadata["selected_metrics"]["validation_accuracy"] = 0.0
                return model, metadata

            with patch.object(module, "fit_model", side_effect=weak_classifier):
                report = run_mnist(
                    **(
                        args
                        | {"config": replace(small_config(), minimum_accuracy=0.98)}
                    )
                )
            self.assertEqual(report["status"], "classifiers_failed_accuracy_gate")
            self.assertFalse(
                (args["results_root"] / "confirmation-targets.npz").exists()
            )

    def test_diffusion_ema_and_noise_rng_resume_exactly(self):
        import guidance_benchmark.legacy.mnist.mnist as module

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = np.random.default_rng(4).integers(
                0, 256, (10, 28, 28), dtype=np.uint8
            )
            labels = np.arange(10, dtype=np.uint8)
            config = replace(small_config(), teacher_epochs=2)
            common = dict(
                config=config, provenance={"fixed": True}, device=torch.device("cpu")
            )
            original = module._atomic_torch_save

            def interrupt(payload, path):
                original(payload, path)
                if path.name == "diffusion-recovery.pt" and payload["next_epoch"] == 2:
                    raise RuntimeError("interrupted")

            with patch.object(module, "_atomic_torch_save", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    fit_model(
                        "diffusion",
                        raw,
                        labels,
                        raw,
                        labels,
                        root=root / "resumed",
                        **common,
                    )
            resumed, metadata = fit_model(
                "diffusion", raw, labels, raw, labels, root=root / "resumed", **common
            )
            baseline, baseline_metadata = fit_model(
                "diffusion", raw, labels, raw, labels, root=root / "baseline", **common
            )
            self.assertEqual(metadata["history"], baseline_metadata["history"])
            for name, value in baseline.state_dict().items():
                torch.testing.assert_close(
                    resumed.state_dict()[name], value, rtol=0, atol=0
                )

    def test_no_eligible_setting_never_reads_confirmation_bank(self):
        import guidance_benchmark.legacy.mnist.mnist as module

        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            original = np.load

            def guarded(path, *a, **kw):
                if Path(path).name == "confirmation.npz":
                    raise AssertionError("confirmation archive accessed")
                return original(path, *a, **kw)

            with (
                patch.object(module, "select_setting", return_value=None),
                patch.object(module.np, "load", side_effect=guarded),
            ):
                report = run_mnist(**args)
            self.assertEqual(
                report["status"], "development_no_eligible_teacher_guidance"
            )
            self.assertFalse(
                (args["results_root"] / "confirmation-targets.npz").exists()
            )

    def test_splits_and_dataset_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            archive = args["data_root"] / "train.npz"
            archive.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "source integrity"):
                run_mnist(**args)


if __name__ == "__main__":
    unittest.main()
