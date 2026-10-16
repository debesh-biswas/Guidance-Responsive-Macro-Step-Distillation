import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import guidance_benchmark.legacy.mnist.mnist_duration as duration
from guidance_benchmark.legacy.mnist.mnist import MnistConfig, fit_model, run_mnist
from tests.legacy.mnist.test_mnist import fixture, small_config


class DurationTrainingTests(unittest.TestCase):
    def test_both_families_match_e6_prefix_and_resume_exactly(self):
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
            for family in ("flow", "diffusion"):
                old_root = root / family / "e6"
                fit_model(family, raw, labels, raw, labels, root=old_root, **common)
                baseline_root = root / family / "baseline"
                expected = duration.train_snapshots(
                    family, raw, raw, root=baseline_root, milestones=(1, 2), **common
                )
                old = torch.load(old_root / f"{family}-recovery.pt", weights_only=True)
                snapshot = torch.load(
                    baseline_root / f"{family}-epoch-2.pt", weights_only=True
                )
                for name, value in old["ema"].items():
                    torch.testing.assert_close(
                        snapshot["model_state"][name], value, rtol=0, atol=0
                    )
                for current, previous in zip(expected["history"], old["history"]):
                    self.assertEqual(current, {key: previous[key] for key in current})
                resume_root = root / family / "resumed"
                original = duration._atomic_torch_save

                def interrupt(payload, path):
                    original(payload, path)
                    if (
                        path.name == f"{family}-recovery.pt"
                        and payload["next_epoch"] == 2
                    ):
                        raise RuntimeError("interrupted")

                with patch.object(
                    duration, "_atomic_torch_save", side_effect=interrupt
                ):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        duration.train_snapshots(
                            family,
                            raw,
                            raw,
                            root=resume_root,
                            milestones=(1, 2),
                            **common,
                        )
                actual = duration.train_snapshots(
                    family, raw, raw, root=resume_root, milestones=(1, 2), **common
                )
                self.assertEqual(actual["history"], expected["history"])
                for epoch in (1, 2):
                    saved = torch.load(
                        resume_root / f"{family}-epoch-{epoch}.pt", weights_only=True
                    )
                    baseline = torch.load(
                        baseline_root / f"{family}-epoch-{epoch}.pt", weights_only=True
                    )
                    for name, value in saved["model_state"].items():
                        torch.testing.assert_close(
                            value, baseline["model_state"][name], rtol=0, atol=0
                        )
                with self.assertRaisesRegex(ValueError, "provenance"):
                    duration.train_snapshots(
                        family,
                        raw,
                        raw,
                        root=resume_root,
                        milestones=(1, 2),
                        **(common | {"provenance": {"fixed": False}}),
                    )
                (resume_root / f"{family}-epoch-1.pt").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    duration.train_snapshots(
                        family, raw, raw, root=resume_root, milestones=(1, 2), **common
                    )

    def test_gate_duration_gain_and_deterministic_ties(self):
        config = MnistConfig()
        control = {
            "CSR_proxy": {"mean": 0.1},
            "quality_proxy_rate": {"mean": 0.8},
            "class_fractions": {"mean": [0.1] * 10},
        }
        unguided = control | {"quality_proxy_rate": {"mean": 0.9}}
        guided = unguided | {
            "CSR_proxy": {"mean": 0.2},
            "quality_proxy_rate": {"mean": 0.88},
        }
        self.assertTrue(
            duration.duration_rule(guided, unguided, control, config)["passed"]
        )
        self.assertFalse(
            duration.duration_rule(guided, unguided, unguided, config)["passed"]
        )
        self.assertFalse(
            duration.teacher_eligible(
                control | {"class_fractions": {"mean": [0] * 10}}, config
            )
        )
        candidates = [
            {
                "epoch": epoch,
                "strength": strength,
                "tau": tau,
                "aggregate": guided,
                "unguided_aggregate": unguided,
            }
            for epoch, strength, tau in (
                (20, 0.005, 0.3),
                (100, 0.005, 0.3),
                (50, 0.02, 0.3),
                (50, 0.005, 0.5),
                (50, 0.005, 0.3),
            )
        ]
        choice = duration.select_duration(candidates, control, config)
        self.assertEqual(
            (choice["epoch"], choice["strength"], choice["tau"]), (50, 0.005, 0.3)
        )
        self.assertIsNone(duration.select_duration(candidates, unguided, config))
        for bad in ((0, 2), (2, 1), (1, 1), (1,)):
            with self.assertRaises(ValueError):
                duration.validate_milestones(bad)


def duration_fixture(root):
    args = fixture(root)
    with patch(
        "guidance_benchmark.legacy.mnist.mnist.select_setting", return_value=None
    ):
        run_mnist(**args)
    return dict(
        data_root=args["data_root"],
        e6_path=args["report_path"],
        e6_root=args["results_root"],
        root=root / "e7",
        report_path=root / "e7.json",
        summary_path=root / "e7.md",
        spec=args["spec_path"],
        device_name="cpu",
        milestones=(1, 2),
    )


class DurationRunnerTests(unittest.TestCase):
    def test_failed_development_never_opens_confirmation_and_reuses_units(self):
        with tempfile.TemporaryDirectory() as directory:
            args = duration_fixture(Path(directory))
            original = np.load

            def guarded(path, *a, **kw):
                if Path(path).name == "confirmation.npz":
                    raise AssertionError("confirmation read before eligible selection")
                return original(path, *a, **kw)

            with (
                patch.object(duration.np, "load", side_effect=guarded),
                patch.object(duration, "select_duration", return_value=None),
            ):
                report = duration.run_duration(**args)
                self.assertEqual(
                    report["status"], "development_no_eligible_duration_guidance"
                )
                with patch.object(
                    duration, "generate", side_effect=AssertionError("sampling reran")
                ):
                    resumed = duration.run_duration(**args)
                self.assertEqual(resumed["development"], report["development"])
            self.assertFalse((args["root"] / "confirmation-targets.npz").exists())
            frozen = json.loads(args["e6_path"].read_text())
            self.assertEqual(
                report["provenance"]["confidence_threshold"],
                frozen["confidence_threshold"],
            )
            self.assertEqual(
                report["provenance"]["classifier_sha256"],
                {
                    role: frozen["model_hashes"][role]
                    for role in ("guidance", "evaluator")
                },
            )
            unit = next((args["root"] / "units").glob("*.npz"))
            unit.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                duration.run_duration(**args)
            args["spec"].write_text("modified")
            with self.assertRaisesRegex(ValueError, "source/config/input"):
                duration.run_duration(**args)

    def test_confirmation_uses_frozen_selection_and_fresh_paired_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            args = duration_fixture(Path(directory))
            original = np.load
            original_generate = duration.generate
            calls = []

            def guarded(path, *a, **kw):
                if Path(path).name == "confirmation.npz":
                    self.assertTrue((args["root"] / "selection.json").exists())
                return original(path, *a, **kw)

            def tracked(*a, **kw):
                calls.append((kw["family"], kw["seed"], kw["targets"].copy()))
                return original_generate(*a, **kw)

            def choose(candidates, *a):
                return next(item for item in candidates if item["epoch"] == 2)

            with (
                patch.object(duration, "teacher_eligible", return_value=True),
                patch.object(duration, "select_duration", side_effect=choose),
                patch.object(duration.np, "load", side_effect=guarded),
                patch.object(duration, "generate", side_effect=tracked),
            ):
                report = duration.run_duration(**args)
                self.assertIn(
                    report["status"], ("failed_confirmation", "confirmation_passed")
                )
                with patch.object(
                    duration, "generate", side_effect=AssertionError("sampling reran")
                ):
                    resumed = duration.run_duration(**args)
                self.assertEqual(report["confirmation"], resumed["confirmation"])
            confirmation_calls = [call for call in calls if call[1] in (163, 167, 173)]
            self.assertEqual(len(confirmation_calls), 18)
            for _, _, targets in confirmation_calls:
                np.testing.assert_array_equal(targets, confirmation_calls[0][2])
            for family in report["confirmation"].values():
                for arms in family.values():
                    for arm in arms.values():
                        self.assertEqual(arm["seeds"], [163, 167, 173])
            selection = args["root"] / "selection.json"
            data = json.loads(selection.read_text())
            data["selections"]["flow"]["epoch"] = 1
            selection.write_text(json.dumps(data))
            with (
                patch.object(duration, "teacher_eligible", return_value=True),
                patch.object(duration, "select_duration", side_effect=choose),
            ):
                with self.assertRaisesRegex(ValueError, "frozen selection"):
                    duration.run_duration(**args)

    def test_frozen_classifier_and_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args = duration_fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "frozen E6 configuration"):
                duration.run_duration(
                    **args,
                    config=replace(
                        small_config(), teacher_epochs=2, minimum_quality=0.1
                    ),
                )
            original_hash = duration.file_hash
            with patch.object(
                duration,
                "file_hash",
                side_effect=lambda path: "changed"
                if path.name == "mnist.py"
                else original_hash(path),
            ):
                with self.assertRaisesRegex(ValueError, "helper changed"):
                    duration.run_duration(**args)
            archive = args["data_root"] / "train.npz"
            saved_bytes = archive.read_bytes()
            archive.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "partition integrity"):
                duration.run_duration(**args)
            archive.write_bytes(saved_bytes)
            (args["e6_root"] / "models" / "guidance.pt").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "classifier checkpoint"):
                duration.run_duration(**args)


if __name__ == "__main__":
    unittest.main()
