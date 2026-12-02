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

    def test_cluster_ci(self) -> None:
        v = np.array([1.0, 1.0, 3.0, 3.0])
        c = np.array([1, 1, 2, 2])
        r = bp.cluster_ci(v, c, resamples=200)
        self.assertAlmostEqual(r["mean"], 2.0)
        self.assertLessEqual(r["lower95"], 2.0)
        self.assertGreaterEqual(r["upper95"], 2.0)


if __name__ == "__main__":
    unittest.main()
