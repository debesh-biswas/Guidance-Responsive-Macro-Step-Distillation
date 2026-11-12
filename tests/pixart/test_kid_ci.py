"""A13: the full-sample point estimate equals the official KID; bootstrap drops duplicate pairs."""

from __future__ import annotations
import unittest
import numpy as np
from guidance_benchmark.pixart import kid_ci
from guidance_benchmark.pixart.layout.metrics import kid


class KidCiTests(unittest.TestCase):
    def feats(self, shift: float, seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        return [rng.normal(shift, 1.0, (20, 8)) for _ in range(3)]

    def test_point_matches_official_and_intervals_are_ordered(self) -> None:
        f = dict(reference=self.feats(0, 1), original=self.feats(0, 2), a=self.feats(0, 3), b=self.feats(0.8, 4))
        res = kid_ci.excess_draws(f, ("a", "b"), 200, 0)
        for m in ("a", "b"):
            official = np.mean([kid(f[m][r], f["reference"][r]) - kid(f["original"][r], f["reference"][r]) for r in range(3)])
            self.assertAlmostEqual(res["point"][m], official, places=8)
        s = kid_ci.summarize(res, ("a", "b"), 0.01, "a")
        self.assertLess(s["a"]["lower95"], s["a"]["upper95"])
        self.assertGreater(s["b"]["point"], s["a"]["point"])
        self.assertGreater(s["b"]["vs_m1"]["lower95"], 0)
        self.assertEqual(s["a"]["vs_m1"]["difference"], 0.0)

    def test_duplicate_pairs_excluded(self) -> None:
        k = np.ones((3, 3)) * 2
        np.fill_diagonal(k, 100.0)
        idx = np.array([0, 0, 1])
        # only pairs (0,1),(0,1),(1,0),(1,0) are valid within-set -> mean 2
        self.assertAlmostEqual(kid_ci.mmd_resampled(k, k, np.zeros((3, 3)), idx), 4.0)

    def test_position(self) -> None:
        self.assertEqual(kid_ci.position(0.008, 0.01, 0.0068), "entirely_above_limit")
        self.assertEqual(kid_ci.position(0.001, 0.005, 0.0068), "entirely_below_limit")
        self.assertEqual(kid_ci.position(0.005, 0.009, 0.0068), "across_limit")


if __name__ == "__main__":
    unittest.main()
