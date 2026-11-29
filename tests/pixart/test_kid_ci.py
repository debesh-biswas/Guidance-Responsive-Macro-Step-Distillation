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


class FreshRowsTests(unittest.TestCase):
    """A14: rows come from stored generated.json rows and must agree across stores."""

    def make(self, root, boxes):
        import json
        from pathlib import Path
        roots = {}
        for m, box in boxes.items():
            r = Path(root) / m
            (r / "7").mkdir(parents=True)
            (r / "7" / f"{m}.generated.json").write_text(json.dumps(dict(row=dict(box_xyxy_512=box))))
            roots[m] = r
        return roots

    def test_rows_and_mismatch(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            roots = self.make(d, {kid_ci.E34_SELECTED: [1, 2, 3, 4], kid_ci.M1: [1, 2, 3, 4]})
            self.assertEqual(kid_ci.fresh_rows(roots), [dict(image_id=7, box_xyxy_512=[1, 2, 3, 4])])
        with tempfile.TemporaryDirectory() as d:
            roots = self.make(d, {kid_ci.E34_SELECTED: [1, 2, 3, 4], kid_ci.M1: [1, 2, 3, 5]})
            with self.assertRaises(ValueError):
                kid_ci.fresh_rows(roots)

    def test_confirm_layout(self) -> None:
        """A15/E36: student and teacher roots come from the unit's confirm-replicate stores."""
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            orig = dict(kid_ci.CONFIRM)
            kid_ci.CONFIRM["a15"] = Path(d)
            try:
                for scope, names in (("student", ("tdm_plain", kid_ci.M1, kid_ci.E35_SELECTED)), ("teacher", ("original_guided", "reference", "original"))):
                    for m in names:
                        u = Path(d) / f"confirm-replicate-1/{scope}/units/9209/5"
                        u.mkdir(parents=True, exist_ok=True)
                        (u / f"{m}.generated.json").write_text(json.dumps(dict(row=dict(box_xyxy_512=[0, 0, 9, 9]))))
                rows, roots, student = kid_ci.layout("a15", 1, 9209)
                self.assertEqual(rows, [dict(image_id=5, box_xyxy_512=[0, 0, 9, 9])])
                self.assertEqual(student[-1], kid_ci.E35_SELECTED)
                self.assertEqual(roots["reference"], Path(d) / "confirm-replicate-1/teacher/units/9209")
            finally:
                kid_ci.CONFIRM.update(orig)


if __name__ == "__main__":
    unittest.main()
