"""A19: paired background measures on synthetic images."""
from __future__ import annotations
import unittest
import numpy as np
from guidance_benchmark.pixart import bg_paired as bp


class BgPairedTests(unittest.TestCase):
    def test_mask_and_flat(self) -> None:
        m = bp.background_mask([100, 100, 200, 200])
        self.assertFalse(m[150, 150])
        self.assertFalse(m[90, 90])  # inside the 16 px margin
        self.assertTrue(m[10, 10])
        flat = np.full((512, 512), 80.0)
        noisy = np.random.default_rng(0).uniform(0, 255, (512, 512))
        self.assertEqual(bp.flat_share(flat, m), 1.0)
        self.assertEqual(bp.flat_share(noisy, m), 0.0)
        self.assertGreater(bp.detail(noisy, m), bp.detail(flat, m))
        self.assertAlmostEqual(bp.ssim_bg(noisy, noisy, m), 1.0, places=6)

    def test_extra_requires_matching_rows(self) -> None:
        import tempfile
        from pathlib import Path
        u = dict(image_id=1, rep=0, box=[0, 0, 10, 10], paths=dict(tdm_plain="/x/confirm-replicate-0/shard-0/student/units/9/1/tdm_plain.png", original="/none.png"))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError) as e:
                bp.extra(Path(d), "teacher_fenced", [u])
            self.assertIn(str(Path(d) / "confirm-replicate-0" / "shard-0" / "student" / "units" / "9" / "1" / "teacher_fenced.png"), str(e.exception))

    def test_tuning_sets_map_to_confirm_stores(self) -> None:
        self.assertEqual(sorted(bp.TUNING), ["B", "C", "D"])
        self.assertIn("combo_full_n2_e030_p075_rboth", bp.TUNING_METHODS)
        self.assertIn(bp.OURS, bp.TUNING_METHODS)

    def test_cluster_ci(self) -> None:
        v = np.array([1.0, 1.0, 3.0, 3.0])
        c = np.array([1, 1, 2, 2])
        r = bp.cluster_ci(v, c, resamples=200)
        self.assertAlmostEqual(r["mean"], 2.0)
        self.assertLessEqual(r["lower95"], 2.0)
        self.assertGreaterEqual(r["upper95"], 2.0)


if __name__ == "__main__":
    unittest.main()
