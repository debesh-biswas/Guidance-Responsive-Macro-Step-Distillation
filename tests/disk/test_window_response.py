import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from guidance_benchmark.core.io import file_sha256
from guidance_benchmark.disk.control import controlled_endpoint, window_boundaries
from guidance_benchmark.disk.data import save_benchmark
from guidance_benchmark.core.io import _atomic_torch_save
from guidance_benchmark.disk.response import train_structure_aware_response
from guidance_benchmark.core.models import VelocityUNet
from guidance_benchmark.disk.teacher import teacher_intervention_responses
from guidance_benchmark.disk.window_response import (
    METHODS,
    METRICS,
    PairCache,
    WindowConfig,
    aggregate_runs,
    confirmation_targets,
    decision_rule,
    evaluate_seed,
    render_summary,
    run_window_response,
    window_pairs,
)


class LinearVelocity(nn.Module):
    def forward(self, state, times):
        return 0.02 * state + 0.1


class ZeroResponse(nn.Module):
    def forward(self, inputs, times):
        return torch.zeros_like(inputs[:, :1])


class PairTests(unittest.TestCase):
    def setUp(self):
        self.targets = torch.tensor([[0.4, 0.6], [0.6, 0.4], [0.3, 0.7]])
        self.common = dict(
            targets=self.targets,
            steps=50,
            intervention_time=0.16,
            guidance_strength=15.0,
            device=torch.device("cpu"),
            seed=101,
            batch_size=2,
        )
        self.model = LinearVelocity()

    def test_first_state_impulse_and_full_target_match_registered_helpers(self):
        pairs = window_pairs(self.model, **self.common)
        single = teacher_intervention_responses(
            self.model, **(self.common | {"guidance_strength": 1.0})
        )
        oracle = controlled_endpoint(
            self.model,
            targets=self.targets,
            steps=50,
            device=torch.device("cpu"),
            seed=101,
            batch_size=2,
            guidance_steps=window_boundaries("long", 50),
            strength_per_step=1.0,
        )
        for name in ("state", "delta", "unguided"):
            torch.testing.assert_close(pairs[name], single[name], rtol=0, atol=0)
        torch.testing.assert_close(pairs["guided"], oracle["endpoint"], rtol=0, atol=0)
        torch.testing.assert_close(
            pairs["response"], pairs["guided"] - pairs["unguided"], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(pairs["delta"], oracle["delta"]))

    def test_cache_reuses_batches_and_matches_uncached_global_noise_order(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = PairCache(
                Path(directory), {"spec": "fixed"}, {101: np.array(["a", "b", "c"])}
            )
            cached = cache(self.model, **self.common)
            expected = window_pairs(self.model, **self.common)
            for name in expected:
                torch.testing.assert_close(cached[name], expected[name], rtol=0, atol=0)
            with patch(
                "guidance_benchmark.disk.window_response._pairs_from_noise",
                side_effect=AssertionError("model was called"),
            ):
                reused = cache(self.model, **self.common)
            for name in expected:
                torch.testing.assert_close(reused[name], expected[name], rtol=0, atol=0)

    def test_batch_interruption_resumes_and_rejects_changed_inputs_and_corruption(self):
        import guidance_benchmark.disk.window_response as module

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = PairCache(root, {"spec": "fixed"}, {101: np.array(["a", "b", "c"])})
            original = module._pairs_from_noise
            calls = 0

            def interrupt(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("scheduler interruption")
                return original(*args, **kwargs)

            with patch.object(module, "_pairs_from_noise", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    cache(self.model, **self.common)
            manifest = json.loads((root / "seed-101/manifest.json").read_text())
            self.assertEqual(set(manifest["completed"]), {"0"})
            resumed = cache(self.model, **self.common)
            expected = window_pairs(self.model, **self.common)
            for name in expected:
                torch.testing.assert_close(
                    resumed[name], expected[name], rtol=0, atol=0
                )
            with self.assertRaisesRegex(ValueError, "configuration/input"):
                cache(self.model, **(self.common | {"targets": self.targets + 0.01}))
            (root / "seed-101/batch-000000.npz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                cache(self.model, **self.common)


class ConfirmationTests(unittest.TestCase):
    def test_fresh_targets_check_coordinates_ids_seed_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.npz"
            targets, ids = confirmation_targets(path, 3, 9909)
            np.testing.assert_array_equal(
                targets,
                np.random.default_rng(9909)
                .uniform(0.25, 0.75, (3, 2))
                .astype(np.float32),
            )
            self.assertEqual(ids[0], "e5-confirmation-000000")
            confirmation_targets(path, 3, 9909)
            with np.load(path) as saved:
                arrays = {name: saved[name].copy() for name in saved.files}
            arrays["targets"][0, 0] += 0.01
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "deterministic protocol"):
                confirmation_targets(path, 3, 9909)

    def test_raw_mse_denominators_and_per_sample_outputs(self):
        pairs = {
            "state": torch.zeros(2, 32, 32),
            "delta": torch.full((2, 32, 32), 2.0),
            "response": torch.ones(2, 32, 32),
            "unguided": torch.zeros(2, 32, 32),
        }
        targets = np.array([[0.4, 0.6], [0.6, 0.4]], dtype=np.float32)
        run, arrays = evaluate_seed(
            pairs,
            ZeroResponse(),
            0.5,
            targets,
            np.array(["a", "b"]),
            torch.device("cpu"),
            2,
        )
        self.assertEqual(set(run["methods"]), set(METHODS))
        self.assertEqual(run["methods"]["identity"]["response_mse_to_oracle"], 1.0)
        self.assertEqual(run["methods"]["scalar"]["response_mse_to_oracle"], 0.0)
        self.assertEqual(sum(run["paired_validity"].values()), 2)
        self.assertEqual(len(arrays["learned_per_sample_json"]), 2)
        self.assertEqual(float(arrays["identity"].max()), 2.0)

    def test_seed_aggregation_population_std_and_inclusive_validity(self):
        runs = [
            {
                "methods": {
                    method: {metric: value for metric in METRICS} for method in METHODS
                }
            }
            for value in (0.2, 0.4, 0.6)
        ]
        aggregate = aggregate_runs(runs)
        self.assertAlmostEqual(aggregate["scalar"][METRICS[0]]["mean"], 0.4)
        self.assertAlmostEqual(
            aggregate["scalar"][METRICS[0]]["std"], np.std([0.2, 0.4, 0.6])
        )
        for metric, left, right in zip(METRICS[:3], (0.1, 0.3, 0.88), (0.2, 0.2, 0.9)):
            aggregate["learned"][metric]["mean"] = left
            aggregate["scalar"][metric]["mean"] = right
        self.assertTrue(decision_rule(aggregate)["passed"])
        aggregate["learned"][METRICS[0]]["mean"] = 0.2
        self.assertFalse(decision_rule(aggregate)["passed"])
        aggregate["learned"][METRICS[0]]["mean"] = None
        with self.assertRaisesRegex(ValueError, "must be finite"):
            decision_rule(aggregate)


def fixture(root):
    data = root / "data"
    save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
    checkpoint = root / "teacher.pt"
    torch.manual_seed(17)
    model = VelocityUNet(8)
    torch.save(
        {"format_version": 1, "base_channels": 8, "model_state": model.state_dict()},
        checkpoint,
    )
    report = root / "teacher.json"
    report.write_text(json.dumps({"checkpoint_sha256": file_sha256(checkpoint)}))
    spec = root / "spec.md"
    spec.write_text("test fixture specification")
    config = WindowConfig(
        epochs=1,
        batch_size=2,
        base_channels=8,
        loss_weights=(0.0,),
        train_limit=2,
        development_count=2,
        confirmation_count=2,
        confirmation_seeds=(83,),
        total_strength=1.0,
    )
    return dict(
        data_dir=data,
        teacher_checkpoint=checkpoint,
        teacher_report=report,
        results_dir=root / "results",
        checkpoint=root / "response.pt",
        recovery_checkpoint=root / "recovery.pt",
        targets_path=root / "confirmation.npz",
        report_path=root / "report.json",
        figure_path=root / "figure.png",
        summary_path=root / "summary.md",
        spec_path=spec,
        device_name="cpu",
        config=config,
    )


class RunnerTests(unittest.TestCase):
    def test_real_training_no_eligible_stops_before_confirmation_and_resumes(self):
        import guidance_benchmark.disk.response as response_module

        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            evaluate = response_module.evaluate_predictions

            def no_success(*a, **kw):
                return evaluate(*a, **kw) | {"constraint_satisfaction_rate": 0.0}

            with patch.object(
                response_module, "evaluate_predictions", side_effect=no_success
            ):
                with patch(
                    "guidance_benchmark.disk.window_response.confirmation_targets",
                    side_effect=AssertionError("confirmation accessed"),
                ):
                    report = run_window_response(**args)
            self.assertEqual(report["status"], "development_no_eligible_checkpoint")
            self.assertEqual(len(report["training"]["candidate_histories"]), 1)
            self.assertTrue(args["recovery_checkpoint"].exists())
            self.assertFalse(args["targets_path"].exists())
            self.assertEqual(args["summary_path"].read_text(), render_summary(report))
            with patch(
                "guidance_benchmark.disk.window_response.train_structure_aware_response",
                side_effect=AssertionError("retrained"),
            ):
                resumed = run_window_response(**args)
            self.assertEqual(resumed["status"], report["status"])
            self.assertEqual(len(resumed["attempts"]), 2)

    def test_confirmation_path_freezes_selection_reuses_units_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            selected = {"loss_weight": 0.0, "epoch": 1}

            def selected_training(data, teacher, checkpoint, **kw):
                model = VelocityUNet(8, input_channels=2)
                metadata = {
                    "format_version": 2,
                    "base_channels": 8,
                    "input_channels": 2,
                    "selected": selected,
                    "fitted_scalar": 1.0,
                    "intervention_time": 0.16,
                    "guidance_strength": 1.0,
                    "candidate_histories": [{"loss_weight": 0.0, "history": []}],
                }
                _atomic_torch_save(
                    metadata | {"model_state": model.state_dict()}, checkpoint
                )
                return metadata

            with patch(
                "guidance_benchmark.disk.window_response.train_structure_aware_response",
                side_effect=selected_training,
            ):
                report = run_window_response(**args)
            self.assertIn(report["status"], ("passed", "failed_confirmation"))
            self.assertEqual(set(report["aggregate"]), set(METHODS))
            self.assertTrue((args["results_dir"] / "selection.json").exists())
            self.assertTrue(args["figure_path"].exists())
            self.assertEqual(args["summary_path"].read_text(), render_summary(report))
            with patch(
                "guidance_benchmark.disk.window_response.evaluate_seed",
                side_effect=AssertionError("reevaluated"),
            ):
                resumed = run_window_response(**args)
            self.assertEqual(resumed["aggregate"], report["aggregate"])
            (args["results_dir"] / "confirmation-seed-83.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "unit integrity"):
                run_window_response(**args)
            args["spec_path"].write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs from recovery"):
                run_window_response(**args)

    def test_partition_and_teacher_hash_fail_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            args["teacher_report"].write_text('{"checkpoint_sha256": "wrong"}')
            with self.assertRaisesRegex(ValueError, "teacher checkpoint hash"):
                run_window_response(**args)
            args["teacher_report"].write_text(
                json.dumps(
                    {"checkpoint_sha256": file_sha256(args["teacher_checkpoint"])}
                )
            )
            with self.assertRaisesRegex(ValueError, "confined to validation"):
                run_window_response(
                    **(args | {"config": WindowConfig(development_count=201)})
                )

    def test_provider_epoch_recovery_preserves_history_and_provenance(self):
        import guidance_benchmark.disk.response as module

        with tempfile.TemporaryDirectory() as directory:
            args = fixture(Path(directory))
            common = dict(
                loss_weights=(0.0,),
                epochs=2,
                batch_size=2,
                base_channels=8,
                train_limit=2,
                development_count=2,
                steps=50,
                intervention_time=0.16,
                guidance_strength=1.0,
                device_name="cpu",
                pair_provider=window_pairs,
                recovery_provenance={"policy": "registered"},
            )
            saved = module._atomic_torch_save

            def interrupt(payload, path):
                saved(payload, path)
                if path == args["recovery_checkpoint"] and payload["next_epoch"] == 2:
                    raise RuntimeError("termination")

            with patch.object(module, "_atomic_torch_save", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "termination"):
                    train_structure_aware_response(
                        args["data_dir"],
                        args["teacher_checkpoint"],
                        args["checkpoint"],
                        recovery_checkpoint_path=args["recovery_checkpoint"],
                        **common,
                    )
            resumed = train_structure_aware_response(
                args["data_dir"],
                args["teacher_checkpoint"],
                args["checkpoint"],
                recovery_checkpoint_path=args["recovery_checkpoint"],
                **common,
            )
            baseline = train_structure_aware_response(
                args["data_dir"],
                args["teacher_checkpoint"],
                Path(directory) / "baseline.pt",
                **common,
            )
            self.assertEqual(
                resumed["candidate_histories"], baseline["candidate_histories"]
            )
            with self.assertRaisesRegex(ValueError, "configuration does not match"):
                train_structure_aware_response(
                    args["data_dir"],
                    args["teacher_checkpoint"],
                    args["checkpoint"],
                    recovery_checkpoint_path=args["recovery_checkpoint"],
                    **(common | {"recovery_provenance": {"policy": "changed"}}),
                )


if __name__ == "__main__":
    unittest.main()
