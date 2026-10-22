from __future__ import annotations
import unittest
import importlib


class ProtocolTests(unittest.TestCase):
    def test_spatial_prompt_preserves_caption_category_and_box(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        row = dict(
            prompt="A sandwich on a plate.",
            category="sandwich",
            box_xyxy_512=[0.0, 0.0, 128.0, 128.0],
        )
        out = p.spatial_row(row)
        self.assertEqual(
            out["prompt"],
            "A sandwich on a plate. Place the sandwich in the top left region of the image.",
        )
        self.assertEqual(row["prompt"], "A sandwich on a plate.")
        self.assertEqual(out["box_xyxy_512"], row["box_xyxy_512"])
        self.assertEqual(p.step_seed(9601, 0), p.step_seed(9601, 0))
        self.assertNotEqual(p.step_seed(9601, 0), p.step_seed(9601, 1))

    def test_dependency_failure_never_means_resume_ready(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        self.assertEqual(
            p.dependency_ready(dict(status="completed"), True), "completed"
        )
        self.assertEqual(
            p.dependency_ready(dict(status="resume_ready"), True), "resume"
        )
        for outcome, verified in [
            (dict(status="failed"), True),
            (dict(status="completed"), False),
            (None, True),
        ]:
            with self.assertRaises(ValueError):
                p.dependency_ready(outcome, verified)

    def test_fixed_config_and_sampling_order(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        cfg = p.config()
        self.assertEqual(cfg["parameter_count"], 610856096)
        rows = [dict(prompt=str(i), image_id=i) for i in range(20)]
        a = p.ordered_rows(rows, 8, 23)
        self.assertEqual(a, p.ordered_rows(rows, 8, 23))
        self.assertEqual(len({r["image_id"] for r in a}), 8)
        with self.assertRaises(ValueError):
            p.ordered_rows(rows, 21, 23)
