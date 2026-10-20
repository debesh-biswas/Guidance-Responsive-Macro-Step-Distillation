"""E11 arithmetic, state boundaries, recovery and guarded pipeline regressions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from guidance_benchmark.pixart.layout.guidance import sample_path
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response import engine
from guidance_benchmark.pixart.response.data import partitions, load
from guidance_benchmark.pixart.response.learning import train, restore
from guidance_benchmark.pixart.response.model import ResponseNet, parameter_count
from guidance_benchmark.pixart.response.protocol import (
    config,
    inputs,
    scalar_fit,
    select_epoch,
    decision,
    noise_seed,
    METHODS,
)
from guidance_benchmark.pixart.response.smoke import Stub, smoke
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import (
    advance,
    paired,
    SCHEDULE,
    WINDOW,
)


class Scheduler:
    alphas_cumprod = torch.linspace(0.999, 0.1, 1000)

    def add_noise(
        self, clean: torch.Tensor, eps: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor:
        alpha = self.alphas_cumprod[times].sqrt().to(clean.dtype)[:, None, None, None]
        sigma = (
            (1 - self.alphas_cumprod[times]).sqrt().to(clean.dtype)[:, None, None, None]
        )
        return alpha * clean + sigma * eps


def predict(x: torch.Tensor, t: int) -> torch.Tensor:
    return x * 0.1


def objective(x: torch.Tensor, t: int) -> torch.Tensor:
    return x.square().mean()


class ResponseTests(unittest.TestCase):
    def test_shapes_count_determinism(self) -> None:
        self.assertEqual(parameter_count(), 115236)
        torch.manual_seed(17)
        a = ResponseNet()
        torch.manual_seed(17)
        b = ResponseNet()
        x = torch.ones(2, 8, 8, 8)
        self.assertEqual(a(x).shape, (2, 4, 8, 8))
        self.assertTrue(torch.equal(a(x), torch.zeros(2, 4, 8, 8)))
        for pa, pb in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(pa, pb))
        with self.assertRaises(ValueError):
            a(torch.ones(1, 4, 8, 8))

    def test_no_future_leakage_and_scalar(self) -> None:
        p, _ = Stub().collect({}, 1)
        before = inputs(p)
        p["response"] = np.full_like(p["response"], 100)
        p["unguided"] = np.full_like(p["unguided"], -200)
        p["future_gradient"] = np.ones((4, 8, 8))
        np.testing.assert_array_equal(inputs(p), before)
        self.assertAlmostEqual(
            scalar_fit(
                [dict(delta=np.ones((4, 2, 2)), response=np.full((4, 2, 2), 3))]
            ),
            3,
        )
        self.assertEqual(
            scalar_fit([dict(delta=np.zeros((4, 2, 2)), response=np.ones((4, 2, 2)))]),
            0,
        )
        with self.assertRaises(ValueError):
            inputs(dict(state=np.zeros((1, 2, 2)), delta=np.zeros((1, 2, 2))))

    def test_true_noisy_boundary_and_zero_equivalence(self) -> None:
        noise = torch.linspace(-1, 1, 64).reshape(1, 4, 4, 4)
        sched = Scheduler()
        full, _ = advance(noise, sched, predict, SCHEDULE, objective)
        expected, _ = sample_path(
            noise,
            sched,
            lambda x, t, observe: (predict(x, t), None),
            lambda x, t: predict(x, t),
            objective,
            (),
            0,
        )
        self.assertTrue(torch.equal(full, expected))
        arrays, record = paired(noise, sched, predict, objective, eta=0)
        self.assertTrue(
            torch.equal(arrays["response"], torch.zeros_like(arrays["response"]))
        )
        start, _ = advance(noise, sched, predict, SCHEDULE[:5], objective)
        boundary, _ = advance(start, sched, predict, WINDOW, objective)
        self.assertTrue(torch.equal(arrays["unguided"], boundary[0]))
        continuation, _ = advance(boundary, sched, predict, SCHEDULE[10:], objective)
        self.assertTrue(torch.equal(full, continuation))
        self.assertEqual(record["backwards"], 0)
        self.assertTrue(torch.equal(arrays["delta"], torch.zeros_like(arrays["delta"])))
        with self.assertRaises(ValueError):
            advance(noise, sched, predict, (674, 584), objective)

    def test_five_nudges_and_first_applied_delta(self) -> None:
        noise = torch.ones(1, 4, 4, 4)
        values, info = paired(noise, Scheduler(), predict, objective)
        self.assertEqual(info["backwards"], 5)
        self.assertEqual(info["forwards"], 35)
        self.assertEqual([r["time"] for r in info["interventions"]], list(WINDOW))
        self.assertFalse(torch.equal(values["delta"], values["response"]))

    def test_fresh_partitions_and_confirmation_guard(self) -> None:
        rows = [dict(image_id=i) for i in range(1216)]
        groups = partitions(rows)
        self.assertEqual([len(v) for v in groups.values()], [512, 64, 128])
        ids = [set(r["image_id"] for r in v) for v in groups.values()]
        self.assertFalse(ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])
        self.assertFalse(set(range(512)) & set.union(*ids))
        with self.assertRaises(PermissionError):
            load(Path("/does/not/exist"), "confirmation")
        with self.assertRaises(ValueError):
            partitions(rows[:-1])

    def test_selection_gates_and_tie(self) -> None:
        history = [dict(epoch=1, dev_mse=1.0), dict(epoch=2, dev_mse=1.0)]
        self.assertEqual(select_epoch([history] * 3), 1)
        with self.assertRaises(ValueError):
            select_epoch([history, history[:1], history])
        rows = {
            m: dict(
                complete=True,
                csr=0.5,
                gain=0.1,
                clip_ratio=0.95,
                kid_excess=0.01,
                mse=1.0,
            )
            for m in METHODS
        }
        rows["learned"].update(csr=0.6, mse=0.9)
        thresholds = dict(gain=0.1, kid_allowance=0.01)
        self.assertEqual(decision(rows, thresholds), "development_response_passed")
        rows["learned"]["mse"] = 1.0
        self.assertEqual(decision(rows, thresholds), "development_response_failed")
        rows["oracle"]["csr"] = 0.29
        self.assertEqual(decision(rows, thresholds), "fresh_policy_headroom_failed")
        rows["oracle"]["complete"] = False
        self.assertEqual(decision(rows, thresholds), "incomplete")

    def test_artifact_integrity_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Artifacts(Path(tmp), dict(seed=1))
            store.write("pair", "npz", dict(x=np.ones(3)))
            np.testing.assert_array_equal(store.read("pair", "npz")["x"], np.ones(3))
            with self.assertRaises(ValueError):
                Artifacts(Path(tmp), dict(seed=2))
            store.path("pair", ".npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                store.read("pair", "npz")
            with self.assertRaises(ValueError):
                store.path("../bad", ".npz")

    def test_training_interruption_roundtrip_and_rejection(self) -> None:
        cfg = dict(config(), channels=8, blocks=1, epochs=2, batch=2)
        pairs = [Stub().collect({}, i)[0] for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            a = Artifacts(Path(tmp) / "a", dict(config=cfg))
            b = Artifacts(Path(tmp) / "b", dict(config=cfg))
            expected = train(a, 17, pairs, pairs, cfg, "cpu")
            original = b.write

            def interrupt(key: str, kind: str, value: object) -> None:
                original(key, kind, value)
                raise InterruptedError("fixture termination after committed epoch")

            with (
                patch.object(b, "write", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                train(b, 17, pairs, pairs, cfg, "cpu")
            recovered = train(b, 17, pairs, pairs, cfg, "cpu")
            self.assertEqual(expected, recovered)
            ma, mb = restore(a, 17, 2, cfg, "cpu"), restore(b, 17, 2, cfg, "cpu")
            for pa, pb in zip(ma.parameters(), mb.parameters()):
                self.assertTrue(torch.equal(pa, pb))
            with self.assertRaises(ValueError):
                restore(a, 17, 2, dict(cfg, lr=0.1), "cpu")
            b.path("training/17/epoch-002", ".pt").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                train(b, 17, pairs, pairs, cfg, "cpu")

    def test_approval_before_any_load(self) -> None:
        with self.assertRaises(PermissionError):
            engine.authorize(Path("/does/not/exist"), "", "")
        from argparse import Namespace
        from guidance_benchmark.pixart.response.run import formal

        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaises(PermissionError),
        ):
            formal(Namespace(action="run"))
        with (
            patch.dict("os.environ", {"JOB_ID": "fixture"}, clear=True),
            self.assertRaises(PermissionError),
        ):
            formal(
                Namespace(
                    action="confirm",
                    root=Path("/does/not/exist"),
                    approval_ref="",
                    selection_sha256="",
                )
            )

    def test_seed_and_immutable_selection(self) -> None:
        row = dict(image_id=1, caption_id=2)
        self.assertEqual(noise_seed("train", 9101, row), noise_seed("train", 9101, row))
        self.assertNotEqual(
            noise_seed("train", 9101, row), noise_seed("development", 9101, row)
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(fixture=True))
            store.freeze("candidate", dict(epoch=1))
            with self.assertRaises(ValueError):
                store.freeze("candidate", dict(epoch=2))

    def test_pair_failures_are_isolated_and_never_train_a_subset(self) -> None:
        from contextlib import contextmanager
        from typing import Iterator
        from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure

        calls = []

        class Failing(Stub):
            def collect(self, row: dict, seed: int) -> tuple[dict, dict]:
                calls.append(row["image_id"])
                if row["image_id"] == 0:
                    raise AlgorithmFailure("fixture nonfinite")
                return super().collect(row, seed)

        @contextmanager
        def factory(rows: list[dict]) -> Iterator[Failing]:
            yield Failing()

        rows = [dict(image_id=i, caption_id=i) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            store = Artifacts(Path(tmp) / "a", dict(fixture=True))
            ledger = Store(Path(tmp) / "i", store.fingerprint)
            with self.assertRaises(engine.Incomplete):
                engine.collect(store, ledger, "train", rows, (1,), factory)
            self.assertEqual(calls, [0, 1])
            self.assertIsNotNone(store.read("pairs/train/1/1", "npz"))
            self.assertIsNotNone(ledger.frozen("errors/pairs/train/1/0"))
            calls.clear()
            with self.assertRaises(engine.Incomplete):
                engine.collect(store, ledger, "train", rows, (1,), factory)
            self.assertEqual(calls, [])

    def test_failed_images_keep_the_denominator_and_cannot_pass(self) -> None:
        from guidance_benchmark.pixart.response.smoke import generator, evaluator

        cfg = dict(config(), channels=8, blocks=1, epochs=1, batch=2)
        rows = [dict(image_id=i, caption_id=i) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            store = Artifacts(Path(tmp) / "a", dict(config=cfg))
            ledger = Store(Path(tmp) / "i", store.fingerprint)
            pairs = engine.collect(
                store, ledger, "development", rows, (1, 2, 3), generator
            )
            chosen = engine.candidate(store, ledger, pairs, pairs, cfg, "cpu")
            ledger.generated(
                "development/1/0/learned", None, dict(valid=False, error="fixture")
            )
            report = engine.evaluate(
                store,
                ledger,
                "development",
                rows,
                (1, 2, 3),
                pairs,
                chosen,
                cfg,
                dict(gain=0.1, kid_allowance=0.01),
                generator,
                evaluator,
                "cpu",
            )
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(
                report["methods"]["learned"]["per_seed"][0]["failure_fraction"], 0.5
            )
            self.assertFalse(report["methods"]["learned"]["complete"])

    def test_evaluator_nonfinite_is_recorded_without_aborting_other_images(
        self,
    ) -> None:
        from contextlib import contextmanager
        from typing import Iterator
        from guidance_benchmark.pixart.response.smoke import generator

        class BadFeature(Stub):
            def evaluate(self, image: np.ndarray, row: dict) -> tuple[dict, np.ndarray]:
                score, feature = super().evaluate(image, row)
                return score, np.full_like(feature, np.nan) if row[
                    "image_id"
                ] == 0 else feature

        @contextmanager
        def evaluator() -> Iterator[BadFeature]:
            yield BadFeature()

        cfg = dict(config(), channels=8, blocks=1, epochs=1, batch=2)
        rows = [dict(image_id=i, caption_id=i) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            store = Artifacts(Path(tmp) / "a", dict(config=cfg))
            ledger = Store(Path(tmp) / "i", store.fingerprint)
            pairs = engine.collect(
                store, ledger, "development", rows, (1, 2, 3), generator
            )
            chosen = engine.candidate(store, ledger, pairs, pairs, cfg, "cpu")
            report = engine.evaluate(
                store,
                ledger,
                "development",
                rows,
                (1, 2, 3),
                pairs,
                chosen,
                cfg,
                dict(gain=0.1, kid_allowance=0.01),
                generator,
                evaluator,
                "cpu",
            )
            self.assertEqual(report["status"], "incomplete")
            self.assertTrue(ledger.load("development/3/1/oracle", "scored")["valid"])
            self.assertFalse(ledger.load("development/3/0/oracle", "scored")["valid"])

    def test_launcher_resource_mail_and_missing_arguments(self) -> None:
        import subprocess

        script = Path("scripts/active/run_e11_scc.sh")
        text = script.read_text()
        for required in (
            "h_rt=12:00:00",
            "gpu_memory=48G",
            "-pe omp 8",
            "-m bea",
            "-M dbeeby@bu.edu",
        ):
            self.assertIn(required, text)
        result = subprocess.run(
            ["bash", str(script)],
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("absolute repository path required", result.stderr)
        self.assertIn("-- run --root", text)
        self.assertNotIn("-- confirm", text)

    def test_foreign_run_root_is_rejected_before_writes(self) -> None:
        from guidance_benchmark.pixart.response.run import validate_root

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.json").write_text(json.dumps(dict(attempts=[])))
            with self.assertRaises(ValueError):
                validate_root(root)
            (root / "run.json").write_text(
                json.dumps(dict(protocol="E11", attempts=[]))
            )
            validate_root(root)
            (root / "fingerprint.json").write_text("{}")
            with self.assertRaises(ValueError):
                validate_root(root)

    def test_tiny_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = smoke(Path(tmp))
            self.assertTrue(result["resume_verified"])
            self.assertFalse(result["real_models_called"])
            self.assertTrue(result["confirmation_blocked"])
            report = json.loads((Path(tmp) / "report.json").read_text())
            self.assertEqual(
                report["methods"]["learned"]["statistics"]["csr"]["std"], 0
            )
