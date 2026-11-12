"""E27: k-nudge schedule, two-point routing and the reading rule (CPU)."""

from __future__ import annotations
import unittest
from typing import Any
import torch
from guidance_benchmark.pixart.response_unet import headroom
from tests.pixart.test_wall import report


def cfg27() -> dict[str, Any]:
    cfg = headroom.config()
    cfg["bootstrap_resamples"] = 200
    return cfg


class ScheduleTests(unittest.TestCase):
    def test_k_nudges_per_window0_step(self) -> None:
        b = object.__new__(headroom.HeadroomBackend)
        b.extra_cache, calls = {}, []
        b.noise = lambda seed: torch.zeros((1, 1, 2, 2), dtype=torch.float16)
        b.functions = lambda row: (None, lambda v, t: (calls.append(t), v.float().sum())[1], None, None)
        b._step = lambda predict, x, t: (x, x)
        b.u674 = lambda row, seed: torch.zeros((1, 1, 2, 2), dtype=torch.float16)
        orig = headroom.nudge
        headroom.nudge = lambda x, f, eta: (f(x), (x + 1, {}))[1]
        try:
            d = b.d_k(dict(image_id=1), 5, 3)
        finally:
            headroom.nudge = orig
        self.assertEqual(calls, [t for t in headroom.WINDOW0 for _ in range(3)])  # 15 nudges, all before 674
        self.assertTrue((d == 15).all())
        b.d_k(dict(image_id=1), 5, 3)
        self.assertEqual(len(calls), 15)  # cached


class RoutingTests(unittest.TestCase):
    def backend(self) -> Any:
        b = object.__new__(headroom.HeadroomBackend)
        M = torch.zeros((1, 1, 16, 16))
        M[..., :8, :] = 1
        b.region = lambda row, seed: dict(Mt=M, xs674=torch.zeros((1, 2, 16, 16), dtype=torch.float16))
        b.d_k = lambda row, seed, k: torch.full((1, 2, 16, 16), float(k))
        b.d2_seen = []
        b.d2_from = lambda row, seed, state, tag: (b.d2_seen.append((tag, float(state.float().max()))), torch.full((1, 2, 16, 16), 10.0))[1]
        b.student_step = lambda row, x, t, model, count: x
        b.student = "TDM"
        b.seen = []
        b.finish = lambda row, x, times, count: (b.seen.append((x.float().clone(), times)), x)[1]
        return b

    def test_part1_and_part2(self) -> None:
        b = self.backend()
        meta: dict[str, Any] = {}
        b.run27({}, 0, "mask_k3", {}, meta)
        x, times = b.seen[-1]
        self.assertEqual(times, (674, 449, 224))
        self.assertTrue((x[..., :8, :] == 3).all() and (x[..., 8:, :] == 0).all())
        self.assertAlmostEqual(meta["k3"]["rms_ratio"], 3.0, places=5)
        b.run27({}, 0, "unmask_k2", {}, {})
        self.assertTrue((b.seen[-1][0] == 2).all())
        meta = {}
        b.run27({}, 0, "mask2", {}, meta)
        x, times = b.seen[-1]
        self.assertEqual(times, (449, 224))
        self.assertEqual(b.d2_seen[-1], ("corrected", 1.0))     # d2 from the corrected 674 state
        self.assertTrue((x[..., :8, :] == 11).all() and (x[..., 8:, :] == 0).all())
        self.assertAlmostEqual(meta["d2_rms_ratio"], 10.0, places=5)
        b.run27({}, 0, "unmask2", {}, {})
        self.assertTrue((b.seen[-1][0][..., 8:, :] == 10).all())
        b.run27({}, 0, "mask2_only", {}, {})
        self.assertEqual(b.d2_seen[-1], ("uncorrected", 0.0))
        self.assertTrue((b.seen[-1][0][..., :8, :] == 10).all())


class DecisionTests(unittest.TestCase):
    def reports(self, rates: dict[str, float], clip: dict[str, float] | None = None) -> list[dict[str, Any]]:
        out = []
        for _ in range(3):
            r = report(headroom.METHODS, rates, clip)
            for m in headroom.METHODS:
                r["methods"][m]["per_seed"][0].update(masked_kid_excess=0.005, scene_S=0.7)
            r["samples"] = [dict(k2=dict(rms_ratio=2.0, cosine=0.9, frac_outside=0.3), k3=dict(rms_ratio=3.0, cosine=0.8, frac_outside=0.3),
                                 k1_frac_outside=0.3, d2_rms_ratio=1.0, d2_frac_outside=0.4)]
            r["colour_shift"] = {m: [dict(inside=[1, 0, 0], outside=[0, 0, 0])] for m in ("mask_k2", "mask2", "b_mask")}
            out.append(r)
        return out

    def test_routing(self) -> None:
        cfg = cfg27()
        base = {headroom.M1: 0.5, "b_mask": 0.55, headroom.CTL: 0.3, "mask2": 0.55}
        d = headroom.decide(self.reports({**base, "mask_k2": 0.95, "mask_k3": 0.6}), cfg)
        self.assertEqual((d["outcome"]["part1"]["candidate"], d["outcome"]["part1"]["label"]), ("mask_k2", "headroom"))
        self.assertEqual(d["outcome"]["route"], "one_point_target")
        d = headroom.decide(self.reports({**base, "mask_k2": 0.95}, clip={"mask_k2": 0.8}), cfg)
        self.assertEqual(d["outcome"]["part1"]["label"], "quality_limited")
        self.assertFalse(d["outcome"]["part1"]["quality"]["checks"]["clip"])
        d = headroom.decide(self.reports({**base, "mask2": 0.95, "mask_k2": 0.5, "mask_k3": 0.5}), cfg)
        self.assertEqual(d["outcome"]["route"], "two_correction_network")
        d = headroom.decide(self.reports({**base, "mask_k2": 0.2, "mask_k3": 0.2, "mask2": 0.2}), cfg)
        self.assertEqual(d["outcome"]["route"], "ceiling_about_b_mask_no_training")
        self.assertEqual(headroom.decide(self.reports(base)[:2], cfg)["outcome"], "incomplete")


if __name__ == "__main__":
    unittest.main()
