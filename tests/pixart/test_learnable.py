"""E26: oracle arithmetic, other-noise selection, diagnostics and the reading rule (CPU)."""

from __future__ import annotations
import unittest
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import learnable
from tests.pixart.test_wall import report


def cfg26() -> dict[str, Any]:
    cfg = learnable.config()
    cfg["bootstrap_resamples"] = 200
    return cfg


class PureTests(unittest.TestCase):
    def test_parse(self) -> None:
        for m in learnable.METHODS:
            learnable.parse(m)
        self.assertEqual(learnable.parse("mask_s075"), dict(family="scale", scale=0.75))
        self.assertEqual(learnable.parse("mask_blur2"), dict(family="blur", sigma=2.0))
        with self.assertRaises(ValueError):
            learnable.parse("mask_other")

    def test_other_seeds_exclude_own_and_are_stable(self) -> None:
        row = dict(image_id=7, caption_id=3)
        a = learnable.other_seeds(row, 9209, [9203, 9209, 9221])
        self.assertEqual(len(a), 4)
        self.assertEqual(len(set(a)), 4)
        from guidance_benchmark.pixart.response.protocol import noise_seed
        self.assertNotIn(noise_seed("development", 9209, row), a)
        self.assertEqual(a[0], noise_seed("development", 9221, row))  # next replicate first
        self.assertEqual(a, learnable.other_seeds(row, 9209, [9203, 9209, 9221]))

    def test_diagnostics(self) -> None:
        d = torch.ones((1, 4, 8, 8))
        M = torch.zeros((1, 1, 8, 8))
        M[..., :4, :] = 1
        box = torch.zeros((8, 8))
        box[:2, :2] = 1
        out = learnable.diagnostics(d, [d.clone(), d.clone()], M, box)
        self.assertEqual(out["offset_box"], [1.0] * 4)
        for c in out["cosine_other"]:
            self.assertAlmostEqual(c, 1.0, places=5)
        self.assertAlmostEqual(out["explained_by_mean"], 1.0)
        self.assertAlmostEqual(out["spectrum"]["s1"], 1.0, places=4)  # constant field keeps all energy

    def test_colour_shift(self) -> None:
        plain = np.zeros((16, 16, 3), np.uint8)
        img = plain.copy()
        img[..., 0] = 10
        out = learnable.colour_shift(img, plain, [0, 0, 8, 8])
        self.assertEqual(out["inside"], [10.0, 0.0, 0.0])
        self.assertEqual(out["outside"], [10.0, 0.0, 0.0])


class RoutingTests(unittest.TestCase):
    def test_oracle_deltas(self) -> None:
        b = object.__new__(learnable.LearnBackend)
        M = torch.zeros((1, 1, 16, 16))
        M[..., :2, :] = 1
        b.region = lambda row, seed: dict(Mt=M, box64=torch.ones((16, 16)), xs674=torch.zeros((1, 2, 16, 16), dtype=torch.float16))
        b.own_base, b.dev_bases = 1, [1, 2, 3]
        values = {}
        b.d_for = lambda row, seed: torch.full((1, 2, 16, 16), float(values.setdefault(seed, len(values) + 1)))
        seen = []
        b.finish = lambda row, x, times, count: (seen.append(x.float()), x)[1]
        row = dict(image_id=1, caption_id=1)
        b.run26(row, 99, "mask_s050", {}, {})
        self.assertTrue((seen[-1][..., :2, :] == 0.5).all() and (seen[-1][..., 2:, :] == 0).all())
        b.run26(row, 99, "mask_xnoise", {}, {})
        self.assertTrue((seen[-1][..., :2, :] == 2).all())  # first other noise, not own (own = 1)
        meta: dict[str, Any] = {}
        b.run26(row, 99, "mask_avg4", {}, meta)
        self.assertTrue((seen[-1][..., :2, :] == (2 + 3 + 4 + 5) / 4).all())
        self.assertIn("cosine_other", meta)


class DecisionTests(unittest.TestCase):
    def reports(self, rates: dict[str, float]) -> list[dict[str, Any]]:
        out = []
        for _ in range(3):
            r = report(learnable.METHODS, rates)
            for m in learnable.METHODS:
                r["methods"][m]["per_seed"][0].update(masked_kid_excess=0.005, scene_S=0.7)
            r["samples"] = [dict(offset_box=[0.1, -0.1, 0, 0], offset_M=[0.1, 0, 0, 0], cosine_other=[0.5, 0.4, 0.3, 0.2], explained_by_mean=0.3, spectrum=dict(s1=0.9, s2=0.7))]
            r["colour_shift"] = [dict(inside=[1, 0, 0], outside=[2, 0, 0])]
            out.append(r)
        return out

    def test_flags(self) -> None:
        cfg = cfg26()
        base = {learnable.M1: 0.6, learnable.CTL: 0.3, "b_mask": 0.7, "mask_xnoise": 0.3, "mask_avg4": 0.3}
        d = learnable.decide(self.reports({**base, "mask_s075": 0.65, "mask_blur1": 0.65, "mask_s050": 0.3, "mask_blur2": 0.3}), cfg)
        self.assertTrue(d["outcome"]["regression_learnable"])
        self.assertTrue(d["outcome"]["state_dependent"])
        self.assertFalse(d["outcome"]["too_sharp_for_regression"])
        d = learnable.decide(self.reports({**base, **{m: 0.05 for m in ("mask_s050", "mask_s075", "mask_blur1", "mask_blur2")}}), cfg)
        self.assertTrue(d["outcome"]["too_sharp_for_regression"])
        self.assertFalse(d["outcome"]["regression_learnable"])
        d = learnable.decide(self.reports({**base, "mask_avg4": 0.7}), cfg)
        self.assertTrue(d["outcome"]["noise_independent"])
        self.assertEqual(learnable.decide(self.reports(base)[:2], cfg)["outcome"], "incomplete")


if __name__ == "__main__":
    unittest.main()
