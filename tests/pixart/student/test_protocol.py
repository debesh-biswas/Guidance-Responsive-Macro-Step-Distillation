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

    def test_scheduler_dependency_checks_actual_outcomes(self) -> None:
        import tempfile
        import json
        from pathlib import Path

        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "jobs").mkdir()
            (root / "jobs/1.json").write_text(
                json.dumps(dict(job_id="1", status="failed"))
            )
            with self.assertRaises(ValueError):
                p.check_predecessors(root, "1", False)
            (root / "jobs/1.json").write_text(
                json.dumps(dict(job_id="1", status="resume_ready"))
            )
            p.check_predecessors(root, "1", True)
            with self.assertRaises(ValueError):
                p.check_predecessors(root, "1", False)
            with self.assertRaises(ValueError):
                p.check_predecessors(root, "../private", True)

    def test_fixed_ad_demo_keeps_prompted_guided_inputs_equal(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        row = dict(
            prompt="Old caption",
            category="sandwich",
            category_id=54,
            image_id=1,
            caption_id=2,
            box_xyxy_512=[0.0, 0.0, 100.0, 100.0],
        )
        demo = p.demo_rows([row])[0]
        self.assertEqual(demo["prompt"], "A photo of a sandwich.")
        self.assertEqual(
            demo["spatial_prompt"], "A sandwich on the left, leaving room for text."
        )
        self.assertEqual(demo["box_xyxy_512"], [16.0, 128.0, 240.0, 432.0])
        self.assertEqual(p.spatial_row(demo)["prompt"], demo["spatial_prompt"])
