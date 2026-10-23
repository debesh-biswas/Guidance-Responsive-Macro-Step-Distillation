"""Registered E12 placement and finite-sample distribution metrics, no model calls."""

from __future__ import annotations

import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np


class MetricTests(unittest.TestCase):
    def test_uncomputed_placement_is_null_not_failed_zero(self) -> None:
        from guidance_benchmark.pixart.layout.storage import Store

        c = importlib.import_module("guidance_benchmark.pixart.student.controls")
        rows = [dict(image_id=i) for i in (1, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(test=True))
            for row in rows:
                store.generated(
                    c.key(9203, row, "original"),
                    np.zeros((4, 4, 3), np.uint8),
                    dict(valid=True),
                )
            report = c.report_units(store, rows, [9203], ("original",), store)
            item = report["methods"]["original"]["per_seed"][0]
            self.assertIsNone(item["placement_iou_030"])
            self.assertIsNone(item["placement_center"])
            self.assertIsNone(item["mean_max_target_iou"])

    def test_relaxed_iou_and_center_are_separate_from_frozen_score(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.metrics")
        result = m.placement_metrics(
            [[0, 0, 100, 40]], [0.30], [7], 7, [0, 0, 100, 100]
        )
        self.assertTrue(result["placement_iou_030"])
        self.assertTrue(result["placement_center"])
        self.assertFalse(result["placement_iou_050"])
        self.assertAlmostEqual(result["max_target_iou"], 0.4)
        tiny = m.placement_metrics([[40, 40, 60, 60]], [0.9], [7], 7, [0, 0, 100, 100])
        self.assertFalse(tiny["placement_iou_030"])
        self.assertTrue(tiny["placement_center"])

    def test_category_confidence_and_invalid_boxes_cannot_fake_placement(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.metrics")
        out = m.placement_metrics(
            [[0, 0, 100, 100], [0, 0, 100, 100]],
            [0.2999, 0.99],
            [7, 8],
            7,
            [0, 0, 100, 100],
        )
        self.assertFalse(out["placement_iou_030"])
        self.assertFalse(out["placement_center"])
        self.assertEqual(out["max_target_iou"], 0.0)
        empty = m.placement_metrics([], [], [], 7, [0, 0, 100, 100])
        self.assertEqual(empty["max_target_iou"], 0.0)
        with self.assertRaises(ValueError):
            m.placement_metrics(
                [[0, 0, float("nan"), 100]], [0.9], [7], 7, [0, 0, 100, 100]
            )
        with self.assertRaises(ValueError):
            m.placement_metrics([[0, 0, 100, 100]], [], [7], 7, [0, 0, 100, 100])

    def test_frechet_known_gaussians_symmetry_and_singular_features(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.metrics")
        x = np.array([[-1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(m.frechet_distance(x, x), 0.0, places=12)
        self.assertAlmostEqual(m.frechet_distance(x, x + [2.0, 0.0]), 4.0, places=12)
        self.assertAlmostEqual(m.frechet_distance(x, 2 * x), 2.0, places=12)
        y = np.array([[0.0, 1.0], [3.0, 4.0], [2.0, -1.0]])
        self.assertAlmostEqual(
            m.frechet_distance(x, y), m.frechet_distance(y, x), places=12
        )
        a = np.zeros((3, 2048))
        a[:, 0] = [0, 1, 2]
        self.assertAlmostEqual(m.frechet_distance(a, a[::-1]), 0.0, places=10)
        for bad in (np.ones((1, 2)), np.array([[np.nan, 0.0], [1.0, 0.0]])):
            with self.assertRaises(ValueError):
                m.frechet_distance(bad, x)

    def test_recorder_reuses_frozen_evaluation_and_saves_actual_boxes(self) -> None:
        import torch

        m = importlib.import_module("guidance_benchmark.pixart.student.metrics")
        calls = []

        class Processor:
            def __call__(self, **kwargs: object) -> dict:
                calls.append("processor")
                return {}

            def post_process_object_detection(
                self, *args: object, **kwargs: object
            ) -> list[dict]:
                calls.append("postprocess")
                return [
                    dict(
                        boxes=torch.tensor([[0.0, 0.0, 100.0, 40.0]]),
                        scores=torch.tensor([0.8]),
                        labels=torch.tensor([7]),
                    )
                ]

        evaluator = object.__new__(m.PlacementEvaluator)
        evaluator.detector_processor = m.DetectionRecorder(Processor())
        evaluator.mapping = {1: 7}

        def frozen(instance: object, image: np.ndarray, row: dict) -> tuple:
            instance.detector_processor(images=image, return_tensors="pt")
            instance.detector_processor.post_process_object_detection(None)
            return dict(csr=0, clip=0.3), np.ones(2)

        with patch.object(m.ExternalEvaluator, "evaluate", frozen):
            score, feature = evaluator.evaluate(
                np.zeros((512, 512, 3), np.uint8),
                dict(category_id=1, box_xyxy_512=[0, 0, 100, 100]),
            )
        self.assertEqual(calls, ["processor", "postprocess"])
        self.assertEqual(score["detector_boxes_xyxy_512"], [[0.0, 0.0, 100.0, 40.0]])
        self.assertEqual(score["target_detector_label"], 7)
        self.assertFalse(score["csr"])
        self.assertIsInstance(score["csr"], bool)
        self.assertTrue(score["placement_iou_030"])
        np.testing.assert_array_equal(feature, np.ones(2))

    def test_reports_keep_failures_in_placement_and_suppress_incomplete_fid(
        self,
    ) -> None:
        from guidance_benchmark.pixart.layout.storage import Store

        c = importlib.import_module("guidance_benchmark.pixart.student.controls")
        rows = [
            dict(
                image_id=i,
                prompt="A sandwich.",
                category="sandwich",
                box_xyxy_512=[0, 0, 100, 100],
            )
            for i in (1, 2)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), dict(test=True))
            for method in ("original", "reference", "spatial"):
                for row in rows:
                    good = not (method == "spatial" and row["image_id"] == 2)
                    name = c.key(9203, row, method)
                    store.generated(
                        name, np.zeros((4, 4, 3), np.uint8), dict(valid=good)
                    )
                    score = (
                        dict(
                            valid=good,
                            csr=False,
                            clip=0.3,
                            conditioning_clip=0.3,
                            placement_iou_030=True,
                            placement_center=True,
                            max_target_iou=0.4,
                        )
                        if good
                        else dict(valid=False, csr=False)
                    )
                    store.scored(
                        name,
                        score,
                        np.array([row["image_id"], 1.0], np.float32) if good else None,
                    )
            report = c.report_units(store, rows, [9203], ("original", "spatial"), store)
            original = report["methods"]["original"]["per_seed"][0]
            self.assertEqual(original["csr"], 0.0)
            self.assertEqual(original["placement_iou_030"], 1.0)
            self.assertAlmostEqual(original["fid_teacher_reference"], 0.0, places=10)
            self.assertIsNotNone(original["kid_teacher_reference"])
            failed = report["methods"]["spatial"]["per_seed"][0]
            self.assertEqual(failed["placement_iou_030"], 0.5)
            self.assertEqual(failed["placement_center"], 0.5)
            self.assertAlmostEqual(failed["mean_max_target_iou"], 0.2)
            self.assertIsNone(failed["fid_teacher_reference"])
            self.assertEqual(
                report["metric_protocol"]["reference"], "independent-noise teacher"
            )
