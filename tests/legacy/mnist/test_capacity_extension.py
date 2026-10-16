"""Synthetic-only E9 continuation checks; no real MNIST archive is opened."""

from __future__ import annotations

from guidance_benchmark.core.historical import verify_historical_pins

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

import guidance_benchmark.legacy.mnist.capacity_extension as extension
import guidance_benchmark.legacy.mnist.capacity_training as training_module
from guidance_benchmark.legacy.mnist.capacity_experiment import (
    run_capacity,
    source_hashes,
    verify_legacy_paths,
)
from guidance_benchmark.legacy.mnist.capacity_extension import (
    ExtensionTrainingConfig,
    prepare_extension,
    run_extension,
)
from guidance_benchmark.legacy.mnist.capacity_training import (
    TrainingConfig,
    train_teacher,
)
from guidance_benchmark.core.runtime import _run_context
from guidance_benchmark.legacy.mnist.mnist_data import file_hash
from tests.legacy.mnist.test_capacity_teacher import (
    SMALL_MODEL,
    tiny_inputs,
    tiny_training,
)


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.base = Path(cls.directory.name)
        cls.inputs = tiny_inputs()
        cls.inputs.metrics = replace(cls.inputs.metrics, minimum_quality=1.0)
        cls.spec = cls.base / "parent-spec.md"
        cls.spec.write_text("synthetic parent E8 fixture")
        cls.grid = {"flow": (2, 4), "diffusion": (2, 4)}
        cls.parent_root = cls.base / "parent"
        cls.parent_report = cls.base / "parent.json"
        context = _run_context(torch.device("cpu")) | {"git_dirty": False}
        with patch(
            "guidance_benchmark.legacy.mnist.capacity_experiment._run_context",
            return_value=context,
        ):
            cls.report = run_capacity(
                cls.inputs,
                root=cls.parent_root,
                report_path=cls.parent_report,
                spec=cls.spec,
                architecture=SMALL_MODEL,
                training=tiny_training(2),
                sampler_grid=cls.grid,
            )
        assert cls.report["status"] == "development_no_eligible_teacher_guidance"
        cls.manifest = cls.base / "parent-manifest.json"
        artifacts = [cls.parent_report, *cls.parent_root.joinpath("models").iterdir()]
        cls.manifest.write_text(
            json.dumps(
                {
                    "source_sha256": source_hashes(),
                    "executed_commit": "synthetic-fixture",
                    "artifact_sha256": {
                        str(path): file_hash(path) for path in artifacts
                    },
                }
            )
        )
        cls.parent_hashes = {str(path): file_hash(path) for path in artifacts}
        cls.config = ExtensionTrainingConfig(
            **(asdict(tiny_training(3)) | {"milestones": (2, 3)})
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()

    def args(self, root: Path) -> dict[str, Any]:
        spec = root / "extension.md"
        spec.write_text("synthetic E9 fixture; two to three epochs")
        return dict(
            parent_root=self.parent_root,
            parent_report=self.parent_report,
            parent_manifest=self.manifest,
            root=root / "child",
            spec=spec,
            architecture=SMALL_MODEL,
            training=self.config,
            sampler_grid=self.grid,
            device=torch.device("cpu"),
        )

    def test_bounds_and_all_e1_e8_paths_unchanged(self) -> None:
        ExtensionTrainingConfig().validate()
        with self.assertRaises(ValueError):
            TrainingConfig(epochs=150, milestones=(100, 150)).validate()
        for config in (
            ExtensionTrainingConfig(epochs=151, milestones=(100, 151)),
            ExtensionTrainingConfig(milestones=(150,)),
            ExtensionTrainingConfig(warmup_steps=0),
        ):
            with self.assertRaises(ValueError):
                config.validate()
        manifest = Path("experiments/E9-mnist-150-epochs/frozen_paths.json")
        verify_historical_pins(manifest)
        with self.assertRaisesRegex(ValueError, "git checkout exp/E[89]-final"):
            verify_legacy_paths(manifest)

    def test_exact_continuation_both_families_and_idempotent_import(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(Path(directory))
            child_inputs = prepare_extension(self.inputs, **args)
            raw = self.inputs.train["images"]
            dev = self.inputs.development["images"]
            for family in ("flow", "diffusion"):
                path = args["root"] / "models" / f"{family}-recovery.pt"
                imported = torch.load(path, weights_only=True)
                parent = torch.load(
                    self.parent_root / "models" / path.name, weights_only=True
                )
                self.assertEqual(imported["history"], parent["history"])
                self.assertEqual(imported["next_epoch"], 3)
                self.assertEqual(imported["global_step"], 2)
                self.assertEqual(set(imported["snapshots"]), {"2"})
                self.assertEqual(
                    imported["fingerprint"]["provenance"]["inputs"],
                    child_inputs.provenance,
                )
                for name in (
                    "model",
                    "ema",
                    "optimizer",
                    "torch_rng",
                    "noise_rng",
                    "loader_rng",
                ):
                    self.assert_nested_equal(imported[name], parent[name])
                train_teacher(
                    family,
                    raw,
                    dev,
                    root=path.parent,
                    architecture=SMALL_MODEL,
                    config=self.config,
                    provenance=imported["fingerprint"]["provenance"],
                    device=torch.device("cpu"),
                )
                baseline_root = Path(directory) / "baseline"
                baseline_config = TrainingConfig(**asdict(self.config))
                baseline = train_teacher(
                    family,
                    raw,
                    dev,
                    root=baseline_root,
                    architecture=SMALL_MODEL,
                    config=baseline_config,
                    provenance={"synthetic": True},
                    device=torch.device("cpu"),
                )
                saved = torch.load(path, weights_only=True)
                expected = torch.load(baseline_root / path.name, weights_only=True)
                for name in (
                    "model",
                    "ema",
                    "optimizer",
                    "torch_rng",
                    "noise_rng",
                    "loader_rng",
                ):
                    self.assert_nested_equal(saved[name], expected[name])
                for row, reference in zip(saved["history"], baseline["history"]):
                    self.assertEqual(
                        {k: v for k, v in row.items() if k != "training_seconds"},
                        {k: v for k, v in reference.items() if k != "training_seconds"},
                    )
                before = file_hash(path)
                prepare_extension(self.inputs, **args)
                self.assertEqual(file_hash(path), before)
            self.assertEqual(
                {path: file_hash(Path(path)) for path in self.parent_hashes},
                self.parent_hashes,
            )

    def assert_nested_equal(self, actual: Any, expected: Any) -> None:
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for name in actual:
                self.assert_nested_equal(actual[name], expected[name])
        elif isinstance(actual, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for value, reference in zip(actual, expected):
                self.assert_nested_equal(value, reference)
        else:
            self.assertEqual(actual, expected)

    def test_end_to_end_interrupted_child_resume_and_cached_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(Path(directory))
            report_path = Path(directory) / "e9.json"
            original = training_module._atomic_torch_save

            def interrupt(payload: dict[str, Any], path: Path) -> None:
                original(payload, path)
                if path.name == "flow-recovery.pt" and payload["next_epoch"] == 4:
                    raise RuntimeError("synthetic interrupt")

            with patch.object(
                training_module, "_atomic_torch_save", side_effect=interrupt
            ):
                with self.assertRaisesRegex(RuntimeError, "synthetic interrupt"):
                    run_extension(self.inputs, report_path=report_path, **args)
            report = run_extension(self.inputs, report_path=report_path, **args)
            self.assertEqual(report["experiment"], "E9")
            for family, changes in report["paired_changes"].items():
                for change in changes:
                    arms = report["development"][family]["unguided"]
                    a = next(
                        v
                        for v in arms
                        if v["epoch"] == 3 and v["steps"] == change["steps"]
                    )
                    b = next(
                        v
                        for v in arms
                        if v["epoch"] == 2 and v["steps"] == change["steps"]
                    )
                    self.assertAlmostEqual(
                        change["metrics"]["quality_proxy_rate"]["mean"],
                        a["per_seed"][0]["quality_proxy_rate"]
                        - b["per_seed"][0]["quality_proxy_rate"],
                    )
            self.assertEqual(report["extension"]["start_epoch"], 2)
            self.assertEqual(
                report["status"], "development_no_eligible_teacher_guidance"
            )
            for family, history in report["training"].items():
                self.assertEqual(len(history["history"]), 3)
                self.assertEqual(set(history["snapshots"]), {"2", "3"})
                self.assertEqual(
                    history["history"][:2], self.report["training"][family]["history"]
                )
            self.inputs.confirmation_reader.assert_not_called()
            with patch(
                "guidance_benchmark.legacy.mnist.capacity_experiment.generate_capacity",
                side_effect=AssertionError("cache miss"),
            ):
                replay = run_extension(self.inputs, report_path=report_path, **args)
            self.assertEqual(replay["development"], report["development"])
            self.inputs.confirmation_reader.assert_not_called()
            self.assertEqual(
                {path: file_hash(Path(path)) for path in self.parent_hashes},
                self.parent_hashes,
            )

    def test_mismatches_corruption_and_import_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(Path(directory))
            for change in (
                {"training": replace(self.config, learning_rate=1e-4)},
                {"architecture": replace(SMALL_MODEL, dropout=0.2)},
                {"sampler_grid": {"flow": (2,), "diffusion": (2,)}},
                {"root": self.parent_root / "child"},
            ):
                with self.assertRaises(ValueError):
                    prepare_extension(self.inputs, **(args | change))
            altered = self.inputs.train["images"].copy()
            altered[0, 0, 0] ^= 1
            bad_inputs = replace(
                self.inputs, train=self.inputs.train | {"images": altered}
            )
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                prepare_extension(bad_inputs, **args)
            with patch.object(extension, "source_hashes", return_value={}):
                with self.assertRaisesRegex(ValueError, "source"):
                    prepare_extension(self.inputs, **args)
            original = extension._atomic_torch_save
            with patch.object(
                extension,
                "_atomic_torch_save",
                side_effect=RuntimeError("import interrupted"),
            ):
                with self.assertRaisesRegex(RuntimeError, "import interrupted"):
                    prepare_extension(self.inputs, **args)
            self.assertFalse((args["root"] / "models/flow-recovery.pt").exists())
            prepare_extension(self.inputs, **args)
            args["spec"].write_text("changed spec")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                prepare_extension(self.inputs, **args)
            args["spec"].write_text("synthetic E9 fixture; two to three epochs")
            path = args["root"] / "models/flow-recovery.pt"
            saved = torch.load(path, weights_only=True)
            saved["fingerprint"]["training"]["epochs"] = 99
            original(saved, path)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                prepare_extension(self.inputs, **args)
            bad_manifest = Path(directory) / "bad-manifest.json"
            manifest = json.loads(self.manifest.read_text())
            manifest["artifact_sha256"][str(self.parent_report)] = "bad"
            bad_manifest.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "artifact integrity"):
                prepare_extension(
                    self.inputs, **(args | {"parent_manifest": bad_manifest})
                )

    def test_cuda_rng_count_and_confirmation_flag_refusal(self) -> None:
        with patch("torch.cuda.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "CUDA RNG device-count"):
                extension.validate_cuda_rng(
                    {"cuda_rng": [None, None]}, torch.device("cuda")
                )
        with patch("sys.argv", ["capacity_extension", "--allow-confirmation"]):
            with self.assertRaises(SystemExit):
                extension.main()
        with patch("sys.argv", ["capacity_extension", "--device", "cpu"]):
            with self.assertRaisesRegex(ValueError, "approved SCC GPU batch"):
                extension.main()
