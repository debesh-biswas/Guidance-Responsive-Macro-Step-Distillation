import unittest

import torch

from guidance_benchmark.data import render_disk
from guidance_benchmark.guidance import position_loss, soft_centroid


class SoftCentroidTests(unittest.TestCase):
    def test_rendered_disk_centroid_matches_center(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        torch.testing.assert_close(
            soft_centroid(image), torch.tensor([[0.3, 0.6]]), atol=0.01, rtol=0
        )

    def test_position_loss_is_squared_centroid_distance(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        target = torch.tensor([[0.5, 0.5]])
        expected = ((soft_centroid(image) - target) ** 2).sum()
        torch.testing.assert_close(position_loss(image, target), expected)
