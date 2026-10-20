from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.engine import (
    Phase,
    confirmation,
    development,
    generate_phase,
    jobs,
    measure,
    score_phase,
)
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.protocol import arms
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.layout import stub


class RecoveryTests(unittest.TestCase):
    def test_fingerprint_and_committed_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root, dict(seed=1))
            store.path("a", ".png.tmp").parent.mkdir(parents=True)
            store.path("a", ".png.tmp").write_bytes(b"incomplete")
            self.assertIsNone(store.load("a", "generated"))
            store.generated("a", np.zeros((2, 2, 3), dtype=np.uint8), dict(valid=True))
            store.scored("a", dict(valid=True, csr=0, clip=0.5), np.zeros(2048))
            self.assertEqual(store.feature("a").shape, (2048,))
            with self.assertRaises(ValueError):
                Store(root, dict(seed=2))
            store.freeze("calibration", dict(x=1))
            with self.assertRaises(ValueError):
                store.freeze("calibration", dict(x=2))
            store.path("a", ".png").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                store.load("a", "scored")
            with self.assertRaises(ValueError):
                store.path("../bad", ".png")

    def test_interrupt_resume_skips_committed_units(self) -> None:
        _, phase = stub.phases()
        phase = Phase("selection", phase.rows, (1,), (arms()[0],))

        class Interrupted(stub.Stub):
            calls = 0

            def generate(self, *args: object) -> tuple[np.ndarray, dict]:
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError("interrupted")
                return super().generate(*args)

        backend = Interrupted()

        @contextmanager
        def factory(rows: list) -> object:
            yield backend

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), {})
            with self.assertRaises(RuntimeError):
                generate_phase(store, phase, factory)
            first = store.path(jobs(phase)[0][0], ".generated.commit.json")
            sha = digest(first)
            generate_phase(store, phase, factory)
            self.assertEqual(backend.calls, 5)
            self.assertEqual(digest(first), sha)
            score_phase(store, phase, stub.evaluator)
            generate_phase(store, phase, Mock(side_effect=AssertionError("cache miss")))
            score_phase(store, phase, Mock(side_effect=AssertionError("cache miss")))

    def test_algorithm_failure_keeps_denominator_and_quality_failure(self) -> None:
        _, phase = stub.phases()
        phase = Phase("selection", phase.rows, (1, 2, 3), (arms()[0], arms()[1]))

        class Fails(stub.Stub):
            def generate(self, row: dict, seed: int, arm: object) -> tuple:
                if row["image_id"] == 0 and arm.family == "single":
                    raise AlgorithmFailure("nonfinite")
                return super().generate(row, seed, arm)

        @contextmanager
        def factory(rows: list) -> object:
            yield Fails()

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), {})
            generate_phase(store, phase, factory)
            score_phase(store, phase, stub.evaluator)
            rows = measure(store, phase)
            self.assertEqual(rows[1]["csr"], 0.5)
            self.assertFalse(rows[1]["complete"])
            self.assertIsNone(rows[1]["kid_excess"])

    def test_invalid_tokens_force_guided_failure(self) -> None:
        _, phase = stub.phases()
        phase = Phase("selection", phase.rows, (1, 2, 3), (arms()[0], arms()[1]))

        class Invalid(stub.Stub):
            def generate(self, *args: object) -> tuple:
                image, meta = super().generate(*args)
                meta["token_invalid"] = True
                return image, meta

        @contextmanager
        def factory(rows: list) -> object:
            yield Invalid()

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), {})
            generate_phase(store, phase, factory)
            score_phase(store, phase, stub.evaluator)
            rows = measure(store, phase)
            self.assertEqual(rows[1]["csr"], 0)
            self.assertTrue(rows[1]["complete"])
            self.assertEqual(rows[1]["per_seed"][0]["token_invalid_fraction"], 1)

    def test_confirmation_guards_never_call_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), {})
            loader = Mock(side_effect=AssertionError("confirmation touched"))
            for approval, sha in (("", ""), ("approved", "badsha")):
                with self.assertRaises(PermissionError):
                    confirmation(
                        store, approval, sha, loader, stub.generator, stub.evaluator
                    )
            loader.assert_not_called()

    def test_end_to_end_and_frozen_decision_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = stub.smoke(root)
            self.assertEqual(result["arms"], 33)
            self.assertEqual(result["units"], 234)
            store = Store(
                root, dict(protocol="E10_STUB_ONLY", grid=[a.record() for a in arms()])
            )
            calibration, selection = stub.phases()
            with self.assertRaises(ValueError):
                confirmation(
                    store, "approved", "wrong", Mock(), stub.generator, stub.evaluator
                )
            selected = store.frozen("selection")["selected"]["name"]
            conf = Phase(
                "confirmation",
                selection.rows,
                (4, 5, 6),
                (arms()[0], next(a for a in arms() if a.name == selected)),
            )
            store.path(jobs(conf)[0][0], ".png").write_bytes(b"corrupt-confirmation")
            with self.assertRaises(ValueError):
                confirmation(
                    store,
                    "synthetic-fixture-only",
                    digest(root / "selection.json"),
                    lambda: conf,
                    stub.generator,
                    stub.evaluator,
                )
            store.path(jobs(selection)[0][0], ".png").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                development(
                    store, calibration, selection, stub.generator, stub.evaluator
                )
