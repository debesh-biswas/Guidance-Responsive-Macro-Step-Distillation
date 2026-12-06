"""A25: seam measures on synthetic images."""
from __future__ import annotations
import unittest
import numpy as np
from guidance_benchmark.pixart import seams


class SeamTests(unittest.TestCase):
    def test_bands_and_seam(self) -> None:
        m = np.zeros((64, 64), np.float32)
        m[16:48, 16:48] = 1.0
        inner, outer = seams.bands(m)
        self.assertTrue(inner.any() and outer.any())
        self.assertFalse((inner & outer).any())
        rng = np.random.default_rng(0)
        plain = rng.integers(100, 110, (512, 512, 3)).astype(np.uint8)
        patched = plain.copy()
        patched[128:384, 128:384] = 30  # a dark patch: strong edge and colour jump at the border
        r = seams.seam(patched, plain, inner, outer)
        self.assertGreater(r["edge_ratio"], 2.0)
        self.assertGreater(r["colour_step"], 50.0)
        same = seams.seam(plain, plain, inner, outer)
        self.assertAlmostEqual(same["edge_ratio"], 1.0)
        self.assertAlmostEqual(same["colour_step"], 0.0)

    def test_full_region_is_skipped(self) -> None:
        inner, outer = seams.bands(np.ones((64, 64), np.float32))
        self.assertIsNone(seams.seam(np.zeros((512, 512, 3), np.uint8), np.zeros((512, 512, 3), np.uint8), inner, outer))


class A29SeamTests(unittest.TestCase):
    def test_region_keys(self) -> None:
        from guidance_benchmark.pixart.response_unet import regions
        for m in seams.A29_METHODS:
            self.assertIn(seams.REGION_OF.get(m, m), regions.A29_METHODS)


class SphereSeamTests(unittest.TestCase):
    def test_region_keys_exist(self) -> None:
        from guidance_benchmark.pixart.response_unet import regions
        for m, (store, key) in seams.SPHERE_SEAMS.items():
            self.assertIn(key, regions.A29_METHODS)
            self.assertTrue(m.startswith(("sphb_", "spha_")))
