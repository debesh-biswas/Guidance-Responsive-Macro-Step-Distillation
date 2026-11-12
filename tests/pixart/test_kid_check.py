"""A12 mask: target box plus confident target-category detections only."""

from __future__ import annotations
import unittest
import numpy as np
from guidance_benchmark.pixart.kid_check import mask_image


class MaskTests(unittest.TestCase):
    def test_masks_box_and_confident_target_detections_only(self) -> None:
        img = np.zeros((512, 512, 3), np.uint8)
        out, frac = mask_image(img, [0, 0, 100, 100], [[200, 200, 300, 300], [400, 400, 500, 500], [0, 400, 50, 450]], [5, 5, 7], [0.9, 0.2, 0.9], 5)
        self.assertTrue((out[50, 50] == 127).all())      # given box
        self.assertTrue((out[250, 250] == 127).all())    # confident target detection
        self.assertTrue((out[450, 450] == 0).all())      # low-confidence detection kept
        self.assertTrue((out[425, 25] == 0).all())       # other category kept
        self.assertAlmostEqual(frac, 2 * 100 * 100 / 512**2, places=6)
        self.assertTrue((img == 0).all())                # input untouched


if __name__ == "__main__":
    unittest.main()
