from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student import (
    controls as c,
    evaluate as e,
    protocol as p,
    train,
)
from guidance_benchmark.pixart.student.runtime import GracefulStop

ROW = dict(
    prompt="A sandwich.",
    category="sandwich",
    image_id=1,
    caption_id=1,
    box_xyxy_512=[0, 0, 100, 100],
)


class ReviewTests(unittest.TestCase):
    def test_stop_between_generation_and_scoring_reuses_generation(self) -> None:
        calls = []

        def generate(*args: object) -> tuple:
            calls.append(1)
            return np.zeros((4, 4, 3), np.uint8), dict(
                valid=True, initial_noise_sha256="same"
            )

        def score(*args: object) -> tuple:
            return dict(csr=True, clip=0.3), np.ones(2, np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(test=True))
            checks = iter([False, True])
            with self.assertRaises(GracefulStop):
                c.collect_units(
                    store,
                    [ROW],
                    [9203],
                    ("original",),
                    generate,
                    score,
                    lambda *a: 0.3,
                    stop=lambda: next(checks),
                )
            self.assertIsNotNone(store.load("9203/1/original", "generated"))
            self.assertIsNone(store.load("9203/1/original", "scored"))
            c.collect_units(
                store,
                [ROW],
                [9203],
                ("original",),
                generate,
                score,
                lambda *a: 0.3,
                stop=lambda: False,
            )
            self.assertEqual(calls, [1])
            self.assertIsNotNone(store.load("9203/1/original", "scored"))

    def test_readonly_validation_rejects_fingerprint_trace_and_score_corruption(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root, dict(test=True))
            name = "9203/1/original"
            store.generated(
                name,
                np.zeros((4, 4, 3), np.uint8),
                dict(valid=True, initial_noise_sha256="same"),
            )
            store.scored(
                name,
                dict(valid=True, csr=True, clip=0.3, conditioning_clip=0.3),
                np.ones(2, np.float32),
            )
            c.validate_store(root, dict(test=True), [ROW], [9203], ("original",))
            with self.assertRaises(ValueError):
                c.validate_store(root, dict(test=False), [ROW], [9203], ("original",))
            store.path(name, ".scored.json").write_text("{}")
            with self.assertRaises(ValueError):
                c.validate_store(root, dict(test=True), [ROW], [9203], ("original",))
            with self.assertRaises(ValueError):
                c.validate_store(
                    root / "absent", dict(test=True), [ROW], [9203], ("original",)
                )
            self.assertFalse((root / "absent").exists())

    def test_fingerprints_include_transitive_sources_and_calibration(self) -> None:
        sources = p.sources()
        for path in (
            "src/guidance_benchmark/pixart/response/backend.py",
            "src/guidance_benchmark/pixart/response/trajectory.py",
            "src/guidance_benchmark/pixart/response/protocol.py",
            "experiments/E10-pixart-layout-headroom/confirmation-summary.json",
        ):
            self.assertIn(path, sources)

    def test_integer_resume_comparison_is_exact(self) -> None:
        with self.assertRaises(AssertionError):
            train.compare_states(torch.tensor([100000000]), torch.tensor([100000001]))

    def test_missing_seeds_are_explicit_incomplete(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(e, "rows", return_value=[ROW]),
            patch.object(e, "calibration", return_value=dict(kid_allowance=0.1)),
        ):
            report = e.aggregate(Path(tmp), dict(fingerprint=dict(test=True)))
            for arm in ("tdm", "gad"):
                self.assertFalse(report["methods"][arm]["eligible_baseline"])
                self.assertEqual(len(report["methods"][arm]["per_seed"]), 3)
                self.assertTrue(
                    all(
                        r["status"] == "incomplete"
                        for r in report["methods"][arm]["per_seed"]
                    )
                )

    def test_scoring_timer_uses_injected_clock_and_paired_differences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(test=True))
            ticks = iter(range(100))
            c.collect_units(
                store,
                [ROW, dict(ROW, image_id=2, caption_id=2)],
                [9203],
                c.TEACHER_METHODS,
                lambda *a: (
                    np.zeros((4, 4, 3), np.uint8),
                    dict(
                        valid=True,
                        initial_noise_sha256="same",
                        end_to_end_seconds=3,
                        retrieval_seconds=1,
                        denoise_seconds=1,
                        decode_seconds=1,
                        trace_overhead_seconds=0,
                    ),
                ),
                lambda *a: (dict(csr=True, clip=0.3), np.ones(2, np.float32)),
                lambda *a: 0.3,
                clock=lambda: next(ticks),
            )
            report = c.report_units(
                store,
                [ROW, dict(ROW, image_id=2, caption_id=2)],
                [9203],
                c.TEACHER_METHODS,
                store,
            )
            self.assertEqual(
                store.load("9203/1/original", "scored")["evaluation_seconds"], 1
            )
            self.assertEqual(
                report["methods"]["original"]["per_seed"][0]["timing"][
                    "decode_seconds"
                ]["cold_first"],
                1,
            )
            self.assertEqual(
                report["paired_csr_differences"]["spatial_guided_minus_spatial"][
                    "statistics"
                ]["mean"],
                0,
            )

    def test_missing_final_checkpoint_and_trace_fail_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(OSError):
                e.final_checkpoint(root, dict(fingerprint=dict(test=True)), "tdm", 9601)
            store = Store(root / "images", dict(test=True))
            name = "9203/1/original_guided"
            store.generated(
                name,
                np.zeros((4, 4, 3), np.uint8),
                dict(
                    valid=True,
                    initial_noise_sha256="same",
                    trace=dict(path=str(root / "missing.npz"), sha256="bad"),
                ),
            )
            store.scored(
                name,
                dict(valid=True, csr=True, clip=0.3, conditioning_clip=0.3),
                np.ones(2, np.float32),
            )
            with self.assertRaises(ValueError):
                c.validate_store(
                    root / "images",
                    dict(test=True),
                    [ROW],
                    [9203],
                    ("original_guided",),
                )
