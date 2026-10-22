from __future__ import annotations
import importlib
import unittest


class QueueTests(unittest.TestCase):
    def test_finite_two_lane_graph_has_every_seed_arm_and_dependencies(self) -> None:
        q = importlib.import_module("guidance_benchmark.pixart.student.queue")
        jobs = q.plan_jobs()
        by = {j.role: j for j in jobs}
        formal = [j for j in jobs if j.action == "train" and not j.continuation]
        self.assertEqual(
            {(j.seed, j.arm) for j in formal},
            {(s, a) for s in (9601, 9613, 9623) for a in ("tdm", "gad")},
        )
        self.assertEqual(len([j for j in jobs if j.action == "train"]), 12)
        seen = set()
        for j in jobs:
            self.assertTrue(set(j.dependencies) <= seen)
            self.assertEqual(j.cores, 2)
            seen.add(j.role)
        self.assertEqual(
            by["train-9601-tdm"].dependencies, ("prepare-continue", "controls-continue")
        )
        self.assertEqual(
            by["train-9613-tdm"].dependencies, ("train-9601-tdm-continue",)
        )
        self.assertFalse(by["presentation-teacher"].gpu)
        self.assertFalse(by["report"].gpu)
        self.assertEqual(len(by["report"].dependencies), 2)
        # Every GPU task lies on the common prefix or one of two serialized lanes.
        gpu_roles = {j.role for j in jobs if j.gpu}
        prefix = {"prepare", "prepare-continue", "controls", "controls-continue"}
        self.assertEqual(
            gpu_roles - prefix, {j.role for j in jobs if j.action == "train"}
        )
