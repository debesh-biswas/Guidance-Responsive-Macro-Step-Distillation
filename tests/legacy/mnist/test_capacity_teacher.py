from guidance_benchmark.core.historical import verify_historical_pins
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import guidance_benchmark.legacy.mnist.capacity_experiment as experiment
import guidance_benchmark.legacy.mnist.capacity_training as training_module
from guidance_benchmark.legacy.mnist.capacity_experiment import (
    FrozenInputs,
    generate_capacity,
    run_capacity,
    select_teacher,
    verify_legacy_paths,
)
from guidance_benchmark.legacy.mnist.capacity_training import (
    TrainingConfig,
    train_teacher,
)
from guidance_benchmark.legacy.mnist.capacity_unet import (
    CapacityUNet,
    UNetConfig,
    parameter_count,
)
from guidance_benchmark.legacy.mnist.mnist import (
    MnistConfig,
    alpha_schedule,
    balanced_targets,
    make_model,
)


SMALL_MODEL = UNetConfig(base_channels=8, multipliers=(1, 2), blocks_per_level=1)


def tiny_inputs():
    config = MnistConfig(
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
        confirmation_seeds=(163, 167, 173),
        guidance_times=(0.5,),
        strengths=(0.005,),
        minimum_accuracy=0,
        minimum_quality=0,
        minimum_class_fraction=0,
        csr_gain=0,
        quality_margin=1,
    )
    rng = np.random.default_rng(2026)

    def partition(count, offset):
        return {
            "images": rng.integers(0, 256, (count, 28, 28), dtype=np.uint8),
            "labels": np.arange(count) % 10,
            "original_indices": np.arange(offset, offset + count),
        }

    train, development, confirmation = (
        partition(10, 0),
        partition(10, 10),
        partition(10, 20),
    )
    torch.manual_seed(1007)
    guidance = make_model("guidance", config, torch.device("cpu"))
    evaluator = make_model("evaluator", config, torch.device("cpu"))
    provenance = {
        "synthetic": True,
        "seed": 2026,
        "classifier_seed": 1007,
        "train_hash": hashlib.sha256(train["images"].tobytes()).hexdigest(),
    }
    return FrozenInputs(
        train,
        development,
        guidance,
        evaluator,
        0.0,
        config,
        np.arange(10),
        provenance,
        Mock(return_value=confirmation),
    )


def tiny_training(epochs=1):
    return TrainingConfig(
        epochs=epochs,
        milestones=tuple(range(1, epochs + 1)),
        batch_size=10,
        warmup_steps=3,
        diffusion_steps=10,
    )


def run_args(root):
    spec = root / "spec.md"
    spec.write_text("synthetic E8 spec, not a formal experiment")
    return dict(
        root=root / "run",
        report_path=root / "report.json",
        spec=spec,
        architecture=SMALL_MODEL,
        training=tiny_training(),
        sampler_grid={"flow": (2, 4), "diffusion": (2, 4)},
    )


class ModelTests(unittest.TestCase):
    def test_default_parameter_count_shapes_and_eval_determinism(self):
        torch.manual_seed(301)
        model = CapacityUNet()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 6469889)
        self.assertEqual(parameter_count(), 6469889)
        model.eval()
        raw, times = torch.zeros(2, 1, 32, 32), torch.tensor([0.0, 0.5])
        with torch.no_grad():
            first, second = model(raw, times), model(raw, times)
        self.assertEqual(first.shape, raw.shape)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        small = CapacityUNet(SMALL_MODEL).train()
        torch.manual_seed(10)
        first = small(raw, times)
        torch.manual_seed(10)
        second = small(raw, times)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        for config in (
            UNetConfig(base_channels=10),
            UNetConfig(dropout=1),
            UNetConfig(multipliers=(1, 0)),
            UNetConfig(attention_heads=3),
        ):
            with self.assertRaises(ValueError):
                CapacityUNet(config)
        with self.assertRaisesRegex(ValueError, "expected aligned"):
            model(torch.zeros(1, 2, 32, 32), torch.zeros(1))

    def test_euler_ddim_and_zero_guidance(self):
        class Zero(torch.nn.Module):
            def forward(self, images, times):
                return torch.zeros_like(images)

        inputs = tiny_inputs()
        targets = balanced_targets(10, 1201)
        model = CapacityUNet(SMALL_MODEL).eval()
        common = dict(
            targets=targets,
            seed=131,
            steps=4,
            config=inputs.metrics,
            device=torch.device("cpu"),
        )
        for family in ("flow", "diffusion"):
            baseline = generate_capacity(
                model, inputs.guidance, family=family, **common
            )
            zero = generate_capacity(
                model, inputs.guidance, family=family, tau=0.5, strength=0.0, **common
            )
            torch.testing.assert_close(baseline, zero, rtol=0, atol=0)
            actual = generate_capacity(Zero(), inputs.guidance, family=family, **common)
            noise = torch.randn(
                (10, 1, 32, 32), generator=torch.Generator().manual_seed(131)
            )[:, 0]
            expected = (
                noise
                if family == "flow"
                else noise / alpha_schedule(10, torch.device("cpu"))[-1].sqrt()
            )
            torch.testing.assert_close(actual, expected)

        class TimeVelocity(torch.nn.Module):
            def forward(self, images, times):
                return times[:, None, None, None].expand_as(images)

        raw = generate_capacity(
            TimeVelocity(), inputs.guidance, family="flow", **common
        )
        noise = torch.randn(
            (10, 1, 32, 32), generator=torch.Generator().manual_seed(131)
        )[:, 0]
        torch.testing.assert_close(raw, noise + 0.375)

    def test_frozen_e1_e7_paths(self):
        manifest = Path("experiments/E8-mnist-capacity-teacher/frozen_paths.json")
        verify_historical_pins(manifest)
        with self.assertRaisesRegex(ValueError, "git checkout exp/E[89]-final"):
            verify_legacy_paths(manifest)

    def test_formal_entrypoint_requires_gpu_batch_and_no_default_confirmation(self):
        import os

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sys.argv", ["capacity_experiment", "--device", "cpu"]),
        ):
            with self.assertRaisesRegex(ValueError, "approved SCC GPU batch"):
                experiment.main()
        for config in (
            TrainingConfig(epochs=101, milestones=(101,)),
            TrainingConfig(warmup_steps=0),
            TrainingConfig(grad_clip=0),
        ):
            with self.assertRaises(ValueError):
                config.validate()


class TrainingTests(unittest.TestCase):
    def test_both_families_exact_dropout_optimizer_ema_resume(self):
        raw = tiny_inputs().train["images"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = dict(
                architecture=SMALL_MODEL,
                config=tiny_training(2),
                provenance={"source": "fixed"},
                device=torch.device("cpu"),
            )
            for family in ("flow", "diffusion"):
                original = training_module._atomic_torch_save

                def interrupt(payload, path):
                    original(payload, path)
                    if (
                        path.name == f"{family}-recovery.pt"
                        and payload["next_epoch"] == 2
                    ):
                        raise RuntimeError("interrupt after atomic epoch")

                with patch.object(
                    training_module, "_atomic_torch_save", side_effect=interrupt
                ):
                    with self.assertRaisesRegex(RuntimeError, "interrupt"):
                        train_teacher(
                            family, raw, raw, root=root / family / "resume", **common
                        )
                with self.assertRaisesRegex(ValueError, "configuration/input/source"):
                    train_teacher(
                        family,
                        raw,
                        raw,
                        root=root / family / "resume",
                        **(
                            common
                            | {"config": replace(common["config"], warmup_steps=4)}
                        ),
                    )
                actual = train_teacher(
                    family, raw, raw, root=root / family / "resume", **common
                )
                expected = train_teacher(
                    family, raw, raw, root=root / family / "baseline", **common
                )
                for current, baseline in zip(actual["history"], expected["history"]):
                    self.assertEqual(
                        {k: v for k, v in current.items() if k != "training_seconds"},
                        {k: v for k, v in baseline.items() if k != "training_seconds"},
                    )
                saved = torch.load(
                    root / family / "resume" / f"{family}-recovery.pt",
                    weights_only=True,
                )
                baseline = torch.load(
                    root / family / "baseline" / f"{family}-recovery.pt",
                    weights_only=True,
                )
                for section in ("model", "ema"):
                    for name, value in saved[section].items():
                        torch.testing.assert_close(
                            value, baseline[section][name], rtol=0, atol=0
                        )
                self.assertEqual(saved["global_step"], 2)
                self.assertEqual(
                    saved["optimizer"]["param_groups"],
                    baseline["optimizer"]["param_groups"],
                )
                for index, state in saved["optimizer"]["state"].items():
                    for name, value in state.items():
                        torch.testing.assert_close(
                            value,
                            baseline["optimizer"]["state"][index][name],
                            rtol=0,
                            atol=0,
                        )
                for name in ("torch_rng", "loader_rng", "noise_rng"):
                    torch.testing.assert_close(
                        saved[name], baseline[name], rtol=0, atol=0
                    )
                altered = raw.copy()
                altered[0, 0, 0] ^= 1
                with self.assertRaisesRegex(ValueError, "configuration/input/source"):
                    train_teacher(
                        family, altered, raw, root=root / family / "resume", **common
                    )
                snapshot = root / family / "resume" / f"{family}-epoch-1.pt"
                snapshot.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "snapshot integrity"):
                    train_teacher(
                        family, raw, raw, root=root / family / "resume", **common
                    )


class RunnerTests(unittest.TestCase):
    def test_teacher_gate_and_ties(self):
        config = MnistConfig()

        def candidate(epoch, steps, quality=0.9, coverage=0.1):
            return {
                "epoch": epoch,
                "steps": steps,
                "aggregate": {
                    "quality_proxy_rate": {"mean": quality},
                    "class_fractions": {"mean": [coverage] * 10},
                },
            }

        self.assertEqual(
            select_teacher(
                [candidate(100, 50), candidate(20, 100), candidate(20, 50)], config
            )["steps"],
            50,
        )
        self.assertIsNone(
            select_teacher(
                [candidate(20, 50, 0.79), candidate(50, 100, 0.9, 0)], config
            )
        )

    def test_end_to_end_approval_isolation_cached_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            args = run_args(Path(directory))
            inputs = tiny_inputs()
            report = run_capacity(inputs, **args)
            self.assertEqual(report["status"], "awaiting_confirmation_approval")
            inputs.confirmation_reader.assert_not_called()
            self.assertTrue((args["root"] / "selection.json").exists())
            with patch.object(
                experiment, "generate_capacity", side_effect=AssertionError("resampled")
            ):
                resumed = run_capacity(inputs, **args)
            self.assertEqual(report["development"], resumed["development"])
            original_reader = inputs.confirmation_reader

            def approved_reader():
                self.assertTrue((args["root"] / "selection.json").exists())
                return original_reader()

            inputs.confirmation_reader = approved_reader
            confirmed = run_capacity(inputs, **args, allow_confirmation=True)
            self.assertIn(
                confirmed["status"], ("confirmation_passed", "failed_confirmation")
            )
            for family in confirmed["confirmation"].values():
                for arm in family.values():
                    self.assertEqual(arm["seeds"], [163, 167, 173])
            original_reader.assert_called_once()
            target_path = args["root"] / "confirmation-targets.npz"
            with np.load(target_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(
                    saved["targets"], balanced_targets(10, 1302)
                )
            path = next((args["root"] / "units").glob("development-*.npz"))
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                run_capacity(inputs, **args)
            args["spec"].write_text("changed spec")
            with self.assertRaisesRegex(ValueError, "source/config/input"):
                run_capacity(inputs, **args)

    def test_no_eligible_development_never_reads_confirmation_even_with_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            args = run_args(Path(directory))
            inputs = tiny_inputs()
            inputs.metrics = replace(
                inputs.metrics,
                minimum_quality=1.0,
                minimum_class_fraction=0.1,
                csr_gain=1.0,
            )
            report = run_capacity(inputs, **args, allow_confirmation=True)
            self.assertEqual(
                report["status"], "development_no_eligible_teacher_guidance"
            )
            self.assertEqual(report["development"]["flow"]["guided"], [])
            inputs.confirmation_reader.assert_not_called()
            self.assertFalse((args["root"] / "confirmation-targets.npz").exists())

    def test_immutable_selection_and_frozen_config_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            args = run_args(Path(directory))
            inputs = tiny_inputs()
            run_capacity(inputs, **args)
            path = args["root"] / "selection.json"
            selection = json.loads(path.read_text())
            selection["selections"]["flow"]["steps"] = 100
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, "immutable development selection"):
                run_capacity(inputs, **args)
            inputs.threshold = 0.5
            with self.assertRaisesRegex(ValueError, "source/config/input"):
                run_capacity(inputs, **args)
