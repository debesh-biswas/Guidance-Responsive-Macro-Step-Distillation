"""A24: store mapping for the pooled realism gap."""
from __future__ import annotations
import unittest
from pathlib import Path
from guidance_benchmark.pixart import kid_pooled as kp


class KidPooledTests(unittest.TestCase):
    def test_paths(self) -> None:
        p = kp.feature_path("runa_push_p075", 1, 2, 123)
        self.assertEqual(p, Path("results/E46-run-a-evaluation/confirm-replicate-1/shard-2/student/units/9209/123/runa_push_p075.features.npz"))
        p = kp.feature_path("reference", 0, 3, 7)
        self.assertEqual(p, Path("results/E38-clean-background-large-confirmation/confirm-replicate-0/shard-3/teacher/units/9203/7/reference.features.npz"))
        self.assertTrue(str(kp.feature_path("tdm_plain", 2, 0, 1)).startswith("results/E38-"))
        self.assertEqual(len(kp.A24_METHODS), 11)  # the A24 default is unchanged by E54 and E55
        self.assertEqual(len(kp.STORES), 137)  # + 12 E60 rows + 68 E61 rows (4 windows x 17) + E50 push only


if __name__ == "__main__":
    unittest.main()
