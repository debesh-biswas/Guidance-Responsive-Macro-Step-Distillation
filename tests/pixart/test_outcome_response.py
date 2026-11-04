"""E16 residual/tail/loss/recovery invariants on tiny frozen CPU fixtures."""

from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Schedule:
    alphas_cumprod = torch.linspace(0.99, 0.2, 1000)

    def add_noise(
        self, clean: torch.Tensor, eps: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor:
        a = self.alphas_cumprod[times].sqrt().view(-1, 1, 1, 1)
        return a * clean + (1 - a * a).sqrt() * eps


class ToyBackend:
    def __init__(self) -> None:
        self.base = nn.Conv2d(4, 4, 1, bias=False).eval().requires_grad_(False)
        with torch.no_grad():
            self.base.weight.copy_(torch.eye(4).view(4, 4, 1, 1))
        self.original = self.base.weight.detach().clone()

    def tail(self, pair: dict, corr: torch.Tensor, row: dict) -> torch.Tensor:
        return torch.tanh(self.base(pair["student449"] + corr))

    def oracle(self, pair: dict, row: dict) -> torch.Tensor:
        return self.tail(pair, pair["response"], row).detach()

    def placement(
        self, final: torch.Tensor, row: dict, probe_seed: int
    ) -> torch.Tensor:
        return final[:, :, :, :2].square().mean()

    def validate_frozen(self) -> None:
        if (
            not torch.equal(self.base.weight, self.original)
            or self.base.weight.grad is not None
        ):
            raise ValueError("frozen base changed")


def fixture() -> tuple:
    cfg = dict(
        channels=8,
        blocks=1,
        adapter_seed=23,
        warm_epochs=2,
        warm_batch=2,
        fine_accumulation=2,
        lr=0.001,
        weight_decay=0.01,
        clip=1.0,
        scaler_initial_scale=128.0,
        probe_seed=41,
        calibration_rows=2,
        gradient_norm_floor=1e-12,
        weight_ratio_min=1e-8,
        weight_ratio_max=1e8,
        alpha=2.0,
    )
    rng = np.random.default_rng(9)
    items = []
    for i in range(4):
        z = torch.from_numpy(rng.normal(0, 0.1, (1, 4, 4, 4)).astype(np.float32))
        delta = 0.1 * z
        pair = dict(state=z, delta=delta, response=3 * delta, student449=0.5 * z)
        items.append(dict(pair=pair, row={"image_id": i}))
    return cfg, items, ToyBackend()


class OutcomeResponseTests(unittest.TestCase):
    def test_zero_residual_exact_scalar_and_unchanged_parameter_count(self) -> None:
        from guidance_benchmark.pixart.outcome_response.core import ResidualAdapter

        model = ResidualAdapter(2.5)
        x = torch.randn(1, 8, 4, 4)
        torch.testing.assert_close(model(x), 2.5 * x[:, 4:], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 115236)

    def test_differentiable_tail_matches_existing_values_and_passes_input_gradient(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.core import differentiable_tail
        from guidance_benchmark.pixart.student_response.core import student_path

        x = torch.randn(1, 4, 4, 4, requires_grad=True)
        scheduler = Schedule()

        def predict(z: torch.Tensor, t: int) -> torch.Tensor:
            return 0.1 * z

        want = student_path(x.detach(), scheduler, predict, (449, 224))
        actual = differentiable_tail(x, scheduler, predict)
        torch.testing.assert_close(actual, want, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()), 0)

    def test_calibration_rejects_zero_or_detached_proxy_gradient(self) -> None:
        from guidance_benchmark.pixart.outcome_response.core import (
            ResidualAdapter,
            calibrate,
        )

        cfg, items, backend = fixture()
        model = ResidualAdapter(cfg["alpha"], 8, 1)
        weights = calibrate(model, items, backend, cfg)
        self.assertGreater(weights["box"], 0)
        self.assertGreater(weights["final"], 0)
        backend.placement = lambda final, row, seed: final.sum() * 0
        with self.assertRaisesRegex(ValueError, "gradient"):
            calibrate(model, items, backend, cfg)

    def test_joint_updates_only_adapter_and_preserves_saved_inputs(self) -> None:
        from guidance_benchmark.pixart.outcome_response.core import (
            ResidualAdapter,
            warm,
            finetune,
            calibrate,
        )
        from guidance_benchmark.pixart.response.storage import Artifacts

        cfg, items, backend = fixture()
        before = copy.deepcopy(items)
        with tempfile.TemporaryDirectory() as tmp:
            store = Artifacts(Path(tmp), {"fixture": "joint"})
            initial = warm(ResidualAdapter(2.0, 8, 1), items, cfg, store)
            model = ResidualAdapter(2.0, 8, 1)
            model.load_state_dict(initial["model"])
            weights = calibrate(model, items, backend, cfg)
            trained = finetune(initial, items, backend, cfg, store, "joint", weights)
            backend.validate_frozen()
            self.assertTrue(
                any(
                    not torch.equal(initial["model"][k], trained["model"][k])
                    for k in initial["model"]
                )
            )
            self.assertEqual(trained["applied_updates"], 2)
            for a, b in zip(items, before):
                for k in a["pair"]:
                    torch.testing.assert_close(
                        a["pair"][k], b["pair"][k], rtol=0, atol=0
                    )

    def test_step_resume_matches_uninterrupted_and_rejects_config_change(self) -> None:
        from guidance_benchmark.pixart.outcome_response.core import (
            ResidualAdapter,
            warm,
            finetune,
            calibrate,
        )
        from guidance_benchmark.pixart.student_response.core import compare_state
        from guidance_benchmark.pixart.response.storage import Artifacts

        cfg, items, backend = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = warm(
                ResidualAdapter(2.0, 8, 1),
                items,
                cfg,
                Artifacts(root / "warm", {"fixture": "warm"}),
            )
            model = ResidualAdapter(2.0, 8, 1)
            model.load_state_dict(start["model"])
            weights = calibrate(model, items, backend, cfg)
            full = finetune(
                start,
                items,
                backend,
                cfg,
                Artifacts(root / "full", {"fixture": "full"}),
                "joint",
                weights,
            )
            resumed = Artifacts(root / "resume", {"fixture": "resume"})
            finetune(start, items, backend, cfg, resumed, "joint", weights, until=1)
            got = finetune(start, items, backend, cfg, resumed, "joint", weights)
            compare_state(full, got)
            with self.assertRaisesRegex(ValueError, "config"):
                finetune(
                    start, items, backend, dict(cfg, lr=0.2), resumed, "joint", weights
                )

    def test_control_and_joint_branch_do_not_mutate_shared_warm_optimizer(self) -> None:
        from guidance_benchmark.pixart.outcome_response.core import (
            ResidualAdapter,
            warm,
            finetune,
        )
        from guidance_benchmark.pixart.student_response.core import compare_state
        from guidance_benchmark.pixart.response.storage import Artifacts

        cfg, items, backend = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = warm(
                ResidualAdapter(2.0, 8, 1),
                items,
                cfg,
                Artifacts(root / "warm", {"fixture": "warm"}),
            )
            saved = copy.deepcopy(start)
            finetune(
                start,
                items,
                backend,
                cfg,
                Artifacts(root / "control", {"fixture": "control"}),
                "mse",
                {"box": 1.0, "final": 1.0},
            )
            compare_state(start, saved)

    def test_outcome_gate_can_pass_with_worse_response_mse_and_requires_control_gain(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.reporting import decide

        cfg = dict(
            clip_ratio_minimum=0.95,
            kid_allowance=0.01,
            iou_cutoffs=[0.5, 0.3, 0.2, 0.15],
        )
        reports = []
        for i in range(3):
            methods = {}
            for name, csr, mse in [
                ("tdm_scalar", 0.3, 0.05),
                ("tdm_residual_mse", 0.31, 0.04),
                ("tdm_residual_joint", 0.4, 0.08),
            ]:
                row = dict(
                    csr=csr,
                    clip=0.3,
                    kid_excess=0.001,
                    placement_iou_030=0.5,
                    placement_center=0.5,
                    mean_max_target_iou=0.4,
                    fid_teacher_reference=10.0,
                    generation_seconds_mean=0.2,
                    response_mse={"mean": mse},
                    iou_cutoffs={
                        f"iou_{c:.2f}": {"rate": csr} for c in cfg["iou_cutoffs"]
                    },
                )
                methods[name] = dict(complete=True, per_seed=[row])
            reports.append(
                dict(
                    replicate=i,
                    status="replicate_completed",
                    methods=methods,
                    teacher_clip=0.3,
                    training_updates=dict(mse=64, joint=64),
                )
            )
        self.assertEqual(decide(reports, cfg)["outcome"], "positive_exploratory_signal")
        reports[0]["methods"]["tdm_residual_mse"]["per_seed"][0]["csr"] = 0.9
        self.assertEqual(decide(reports, cfg)["outcome"], "negative")
        reports[0]["training_updates"]["joint"] = 63
        self.assertEqual(decide(reports, cfg)["outcome"], "incomplete")

    def test_dependency_checks_engineering_completion_not_positive_scientific_outcome(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.run import check_dependency
        from guidance_benchmark.core.io import _atomic_json, file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "replicate-0/replicate-report.json"
            _atomic_json(
                dict(status="replicate_completed", commit="a", outcome="negative"), p
            )
            _atomic_json({"sha256": file_sha256(p)}, p.with_suffix(".sha256.json"))
            check_dependency(root, 1, "a")
            with self.assertRaises(ValueError):
                check_dependency(root, 1, "b")
            _atomic_json(dict(status="failed", commit="a", outcome="positive"), p)
            _atomic_json({"sha256": file_sha256(p)}, p.with_suffix(".sha256.json"))
            with self.assertRaises(ValueError):
                check_dependency(root, 1, "a")

    def test_frozen_training_and_development_seed_namespaces_and_phase_boundary(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.inputs import (
            expected_seed,
            PairSource,
        )
        from guidance_benchmark.pixart.student_response.formal import train_noise_seed
        from guidance_benchmark.pixart.response.protocol import noise_seed

        row = dict(image_id=7, caption_id=70)
        self.assertEqual(expected_seed("train", 9101, row), train_noise_seed(9101, row))
        self.assertEqual(
            expected_seed("development", 9203, row),
            noise_seed("development", 9203, row),
        )
        with self.assertRaises(ValueError):
            expected_seed("confirmation", 9301, row)
        source = PairSource.__new__(PairSource)
        source.rows = {"train": [row], "development": []}
        with self.assertRaises(ValueError):
            source.pair("confirmation", row)
        with self.assertRaises(ValueError):
            source.pair("train", dict(row, image_id=8))

    def test_training_memory_peak_survives_renderer_peak_reset(self) -> None:
        from guidance_benchmark.pixart.outcome_response.planning import memory_peak

        gib = 1024**3
        self.assertEqual(memory_peak(10 * gib, 3 * gib, 16 * gib), 10 * gib)
        with self.assertRaises(ValueError):
            memory_peak(10 * gib, 3 * gib, 11 * gib)

    def test_admission_projects_actual_control_steps_and_respects_soft_stop(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.planning import project_budget

        cfg = dict(
            train_rows=512,
            development_rows=64,
            warm_epochs=30,
            warm_batch=32,
            fine_accumulation=8,
            walltime_seconds=2700,
            soft_stop_seconds=2160,
            finishing_reserve_seconds=60,
        )
        measured = dict(
            elapsed_seconds=100,
            warm_batch_seconds=0.01,
            joint_step_seconds=1.0,
            mse_step_seconds=1.0,
            oracle_seconds=0.001,
            calibration_seconds=1.0,
            render_score_seconds=0.1,
        )
        good = project_budget(measured, cfg)
        self.assertEqual(good["fine_optimizer_steps_per_arm"], 64)
        self.assertEqual(good["effective_window_seconds"], 2100)
        with self.assertRaises(ValueError):
            project_budget(dict(measured, mse_step_seconds=25.0), cfg)
        with self.assertRaises(ValueError):
            project_budget(dict(measured, joint_step_seconds=20.0), cfg)

    def test_paired_comparisons_preserve_discordant_cases_and_mean_iou(self) -> None:
        from guidance_benchmark.pixart.outcome_response.evaluation import paired

        a = [
            dict(max_target_iou=0.8, placement_center=True),
            dict(max_target_iou=0.2, placement_center=False),
        ]
        b = [
            dict(max_target_iou=0.3, placement_center=False),
            dict(max_target_iou=0.7, placement_center=True),
        ]
        result = paired(a, b, [0.5, 0.3, 0.2, 0.15])
        self.assertEqual(
            result["iou_0.50"],
            dict(a_only=1, b_only=1, both=0, neither=0, count=2, difference=0.0),
        )
        self.assertAlmostEqual(result["mean_iou_difference"], 0.0)

    def test_tiny_train_and_all_three_evaluation_arms_complete_with_paired_reports(
        self,
    ) -> None:
        from guidance_benchmark.pixart.outcome_response.core import (
            train_branches,
            ResidualAdapter,
        )
        from guidance_benchmark.pixart.outcome_response.evaluation import (
            evaluate_pipeline,
        )
        from guidance_benchmark.pixart.response.storage import Artifacts
        from guidance_benchmark.pixart.layout.storage import Store
        from guidance_benchmark.pixart.student.controls import collect_units
        from guidance_benchmark.pixart.response.protocol import noise_seed
        from tests.pixart.test_student_response_formal import (
            FakeBackend,
            rows,
            evaluate,
            secondary,
        )

        cfg, items, training_backend = fixture()
        cfg["iou_cutoffs"] = [0.5, 0.3, 0.2, 0.15]
        render_backend = FakeBackend()
        dev = rows(2, 100)
        base_seed = 9203
        pairs = {}
        for row in dev:
            seed_value = noise_seed("development", base_seed, row)
            arrays, record = render_backend.collect_student(row, seed_value)
            record["seed"] = seed_value
            pairs[str(row["image_id"])] = dict(arrays, record=record)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trained = train_branches(
                items,
                training_backend,
                cfg,
                Artifacts(root / "training", {"fixture": "pipeline"}),
            )
            self.assertEqual(trained["initial"]["position"], 2)
            self.assertEqual(
                {k: v["position"] for k, v in trained["states"].items()},
                {"mse": 2, "joint": 2},
            )
            models = {}
            for arm, state in trained["states"].items():
                model = ResidualAdapter(2.0, 8, 1).eval()
                model.load_state_dict(state["model"])
                models["tdm_residual_" + arm] = model

            def correct(
                method: str, state: np.ndarray, delta: np.ndarray, pair: dict
            ) -> np.ndarray:
                if method == "tdm_scalar":
                    return 2.0 * delta
                with torch.no_grad():
                    return models[method](
                        torch.from_numpy(
                            np.concatenate((state, delta), axis=0)
                        ).unsqueeze(0)
                    )[0].numpy()

            teacher = Store(root / "teacher", {"fixture": "teacher"})
            collect_units(
                teacher,
                dev,
                [base_seed],
                ("original", "reference"),
                render_backend.control,
                evaluate,
                secondary,
                lambda: False,
            )
            historical = []
            for row in dev:
                pixels, _, _ = render_backend.run_method(
                    row,
                    noise_seed("development", base_seed, row),
                    "tdm_scalar",
                    correct,
                    pairs[str(row["image_id"])],
                )
                historical.append(evaluate(pixels, row)[0])
            store = Store(root / "student", {"fixture": "student"})
            report = evaluate_pipeline(
                store,
                teacher,
                dev,
                base_seed,
                render_backend,
                correct,
                pairs,
                cfg,
                evaluate,
                secondary,
                historical,
            )
            self.assertTrue(all(v["complete"] for v in report["methods"].values()))
            self.assertEqual(set(report["paired"]), {"joint_vs_scalar", "joint_vs_mse"})
            self.assertEqual(report["scalar_replay_drift"]["mean_iou_difference"], 0.0)
            training_backend.validate_frozen()

    def test_training_requires_a_passed_same_commit_cpu_verification(self) -> None:
        from guidance_benchmark.pixart.outcome_response.run import check_verification
        from guidance_benchmark.core.io import _atomic_json, file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "tests.log"
            log.write_text("OK")
            path = root / "verification/a/verification.json"
            _atomic_json(
                dict(
                    status="passed",
                    tests=339,
                    exit_code=0,
                    commit="a",
                    log=str(log),
                    log_sha256=file_sha256(log),
                ),
                path,
            )
            check_verification(root, "a")
            log.write_text("changed")
            with self.assertRaises(ValueError):
                check_verification(root, "a")
            with self.assertRaises(ValueError):
                check_verification(root, "b")
