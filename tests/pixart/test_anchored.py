"""E25: edit region, scene score, oracle routing and the registered pass rule (CPU)."""

from __future__ import annotations
import unittest
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import anchored
from tests.pixart.test_wall import report


def cfg25() -> dict[str, Any]:
    cfg = anchored.config()
    cfg["bootstrap_resamples"] = 200
    return cfg


class PureTests(unittest.TestCase):
    def test_methods_and_parse(self) -> None:
        cfg = cfg25()
        names = anchored.methods(cfg, True)
        self.assertEqual(len(names), 4 + 3 + 3 + 12 + 1 + 1)
        self.assertNotIn("b_safe", anchored.methods(cfg, False))
        for m in names:
            anchored.parse(m)
        self.assertEqual(anchored.parse("anch_l200_t030_b449"), dict(family="anch", lam=2.0, tau=0.3, kind="b449"))
        self.assertEqual(anchored.parse("b_mask_meanrm"), dict(family="b", mask=True, meanrm=True))
        with self.assertRaises(ValueError):
            anchored.parse("b_other")

    def test_edit_region(self) -> None:
        att = np.zeros((64, 64), np.float32)
        att[40, 40] = 1.0
        box = np.zeros((64, 64), np.float32)
        box[5:10, 5:10] = 1
        M = anchored.edit_region(att, box)
        self.assertTrue((M[5:10, 5:10] == 1).all())
        self.assertGreater(M[40, 44], 0.5)        # dilated attention peak
        self.assertLess(M[25, 25], 0.05)           # far away
        self.assertTrue(((M >= 0) & (M <= 1)).all())

    def test_tokens_and_boxes(self) -> None:
        self.assertEqual(anchored.other_tokens((2, 3), [0, 1, 2, 3, 4, 5]), (0, 1, 4))
        boxes = anchored.contrast_boxes([0, 0, 100, 50])
        self.assertEqual(boxes[0], [412, 0, 512, 50])
        self.assertEqual(boxes[3], [206, 231, 306, 281])

    def test_scene_score(self) -> None:
        rng = np.random.default_rng(0)
        textured = rng.integers(0, 255, (512, 512, 3)).astype(np.uint8)
        region = np.zeros((64, 64), np.float32)
        box = [0, 0, 64, 64]
        same = anchored.scene_score(textured, textured, region, box)
        self.assertAlmostEqual(same["fidelity"], 1.0)
        self.assertLess(same["flat"], 0.05)
        white = np.full_like(textured, 255)
        bad = anchored.scene_score(white, textured, region, box)
        self.assertGreater(bad["flat"], 0.95)
        self.assertLess(bad["S"], same["S"])
        self.assertEqual(anchored.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(anchored.auc([1], [1]), 0.5)


class RoutingTests(unittest.TestCase):
    def backend(self) -> Any:
        b = object.__new__(anchored.AnchoredBackend)
        M = np.zeros((4, 4), np.float32)
        M[:2] = 1
        box = torch.zeros((4, 4))
        box[0, 0] = 1
        b.region = lambda row, seed: dict(M=M, Mt=torch.from_numpy(M)[None, None], box64=box, xs674=torch.zeros((1, 2, 4, 4), dtype=torch.float16))
        b.displacement = lambda row, seed, z, box=None: torch.ones((1, 2, 4, 4)) * (2.0 if box is None else 0.5)
        b.finish = lambda row, x, times, count: (b.seen.append((x.float().clone(), times)), x)[1]
        b.seen = []
        return b

    def test_b_variants(self) -> None:
        b = self.backend()
        count, meta = dict(student_forwards=0), {}
        z = torch.zeros((1, 2, 4, 4))
        b.run(dict(box_xyxy_512=[0, 0, 8, 8]), 0, "b_mask", z, count, meta)
        x, times = b.seen[-1]
        self.assertEqual(times, (674, 449, 224))
        self.assertTrue((x[0, :, :2] == 2).all() and (x[0, :, 2:] == 0).all())  # masked to M
        self.assertAlmostEqual(meta["d_energy_outside_M"], 0.5)
        b.run(dict(box_xyxy_512=[0, 0, 8, 8]), 0, "b_meanrm", z, count, {})
        self.assertTrue((b.seen[-1][0] == 0).all())                              # constant d minus its outside-box mean
        b.run(dict(box_xyxy_512=[0, 0, 8, 8]), 0, "b_contrast", z, count, meta)
        self.assertTrue((b.seen[-1][0] == 1.5).all())
        self.assertAlmostEqual(meta["outside_explained"], 1 - 1.5**2 / 2**2)

    def test_control_masks_the_student_gradient(self) -> None:
        b = self.backend()
        b.grad = lambda row, x, t, model: (None, torch.ones_like(x).float())
        b.student = "TDM"
        z = torch.ones((1, 2, 4, 4), dtype=torch.float16)
        b.run(dict(box_xyxy_512=[0, 0, 8, 8]), 0, "ctl_mask_e060", z, dict(student_forwards=0, student_backwards=0), {})
        x, times = b.seen[-1]
        self.assertEqual(times, (899, 674, 449, 224))
        self.assertTrue((x[0, :, 2:] == 1).all())     # outside M untouched
        self.assertTrue((x[0, :, :2] < 1).all())      # inside M moved


class DecisionTests(unittest.TestCase):
    def reports(self, rates: dict[str, float], mk: dict[str, float] | None = None) -> list[dict[str, Any]]:
        cfg = cfg25()
        names = anchored.methods(cfg, True)
        out = []
        for _ in range(3):
            r = report(names, rates)
            r["stage0_valid"] = True
            r["teacher"]["original_guided"] = dict(per_seed=[dict(iou_cutoffs={"iou_0.50": dict(rate=0.66)})])
            r["extra"] = {m: dict(masked_kid_excess=(mk or {}).get(m, 0.005), scene_S=0.8) for m in (*names, "original_guided")}
            r["diagnostics"] = {}
            out.append(r)
        return out

    def test_routing(self) -> None:
        cfg = cfg25()
        base = {"ctl_mask_e060": 0.5, "ctl_mask_e090": 0.55, "ctl_mask_e120": 0.5}
        d = anchored.decide(self.reports({**base, "b_mask": 0.95}), cfg)
        self.assertEqual((d["outcome"], d["control"]), ("1a_target", "ctl_mask_e090"))
        d = anchored.decide(self.reports({**base, "b_mask": 0.95, "anch_l050_t030_b674": 0.95}, mk={"b_mask": 0.02}), cfg)
        self.assertEqual(d["outcome"], "1b_target")
        self.assertIn("b_mask", d["quality_only_1a"])
        d = anchored.decide(self.reports({**base, "b_mask": 0.95, "ctl_mask_e090": 0.97}), cfg)
        self.assertEqual(d["outcome"], "stop_negative")  # does not beat the control
        self.assertEqual(anchored.decide(self.reports(base)[:2], cfg)["outcome"], "incomplete")


if __name__ == "__main__":
    unittest.main()
