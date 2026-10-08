import json
import unittest
from dataclasses import asdict

import numpy as np

from guidance_benchmark.headroom import (
    Arm,
    boundary_index,
    centroid_bias,
    classify_outcome,
    distance_closed,
    finite_or_none,
    select_arm,
    work_per_sample,
)


def candidate(arm: Arm, csr: float, validity: float, backward: int = 0, forward: int = 51):
    return {
        "arm_id": arm.arm_id,
        "arm": asdict(arm),
        "group": arm.group,
        "work_per_sample": {"forward": forward, "backward": backward},
        "metrics": {
            "constraint_satisfaction_rate": {"mean": csr, "std": 0.0},
            "valid_image_rate": {"mean": validity, "std": 0.0},
        },
    }


class ArmTests(unittest.TestCase):
    def test_ids_groups_and_work(self):
        guidance = Arm("guidance", window="short", total_strength=100.0)
        slide = Arm("slide", slide_time=0.3, slide_fraction=0.75)
        self.assertEqual(guidance.arm_id, "guidance-short-s100")
        self.assertEqual(slide.arm_id, "slide-t0p3-f0p75")
        self.assertEqual((guidance.group, slide.group), ("short", "slide"))
        self.assertEqual(work_per_sample(guidance, 50, 4), {"forward": 55, "backward": 5})
        self.assertEqual(work_per_sample(slide, 50, 4), {"forward": 51, "backward": 0})
        self.assertEqual(work_per_sample(Arm("unguided"), 50, 4), {"forward": 54, "backward": 0})

    def test_boundary_index_requires_interior_alignment(self):
        self.assertEqual(boundary_index(0.3, 50), 15)
        for bad in (0.31, 0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "interior sampling boundary"):
                boundary_index(bad, 50)


class SelectionTests(unittest.TestCase):
    def test_validity_floor_is_inclusive_and_ties_prefer_less_work(self):
        cheap = Arm("guidance", window="single", total_strength=200.0)
        costly = Arm("guidance", window="single", total_strength=100.0)
        below = Arm("guidance", window="single", total_strength=400.0)
        selected, annotated = select_arm([
            candidate(costly, 0.6, 0.90, backward=5),
            candidate(cheap, 0.6, 0.90, backward=1),
            candidate(below, 0.9, 0.8999),
        ])
        self.assertEqual(selected["arm_id"], cheap.arm_id)
        self.assertFalse(next(a for a in annotated if a["arm_id"] == below.arm_id)["eligible"])

    def test_strength_then_time_break_remaining_ties(self):
        late = Arm("slide", slide_time=0.5, slide_fraction=0.5)
        early = Arm("slide", slide_time=0.1, slide_fraction=0.5)
        selected, _ = select_arm([candidate(late, 0.3, 0.95), candidate(early, 0.3, 0.95)])
        self.assertEqual(selected["arm_id"], early.arm_id)

    def test_nonfinite_or_empty_selects_nothing(self):
        arm = Arm("slide", slide_time=0.3, slide_fraction=1.0)
        self.assertIsNone(select_arm([candidate(arm, float("nan"), 0.95)])[0])
        self.assertIsNone(select_arm([])[0])


class DiagnosticTests(unittest.TestCase):
    def test_distance_closed_uses_jointly_valid_pairs(self):
        ids = np.array(["a", "b", "c"])
        unguided = {"sample_ids": ids, "valid": np.array([1, 1, 0], bool), "position_error": np.array([0.2, 0.4, np.nan])}
        arm = {"sample_ids": ids, "valid": np.array([1, 1, 1], bool), "position_error": np.array([0.1, 0.1, 0.0])}
        result = distance_closed([arm], [unguided])
        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["fraction"], 1 - 0.2 / 0.6)
        with self.assertRaisesRegex(ValueError, "different sample IDs"):
            distance_closed([arm | {"sample_ids": np.array(["x", "b", "c"])}], [unguided])

    def test_centroid_bias_recovers_shrinkage_slope(self):
        final = np.array([[0.3, 0.7], [0.6, 0.4], [0.7, 0.6], [0.4, 0.3]])
        probe = 0.5 + 0.5 * (final - 0.5)
        unit = {"valid": np.ones(4, bool), "center": final, "probe_centroids": probe[:, None, :]}
        (row,) = centroid_bias([unit], (0.3,))
        self.assertAlmostEqual(row["slope"], 0.5)
        self.assertEqual(row["count"], 4)

    def test_nonfinite_summary_values_become_null(self):
        cleaned = finite_or_none({"a": float("inf"), "b": [1.0, float("nan")], "c": "x", "d": 2})
        self.assertEqual(cleaned, {"a": None, "b": [1.0, None], "c": "x", "d": 2})
        json.dumps(cleaned, allow_nan=False)


class OutcomeTests(unittest.TestCase):
    def _arms(self, *items):
        return {c["arm_id"]: c for c in items}

    def test_exact_bar_passes_and_slide_counts_as_hidden(self):
        slide = Arm("slide", slide_time=0.2, slide_fraction=1.0)
        result = classify_outcome(self._arms(candidate(slide, 0.50, 0.90)))
        self.assertEqual(result["outcome"], "hidden_intervention_viable")
        self.assertTrue(result["slide_viable"])

    def test_smallest_hidden_window_and_full_only(self):
        single = Arm("guidance", window="single", total_strength=100.0)
        long = Arm("guidance", window="long", total_strength=800.0)
        full = Arm("guidance", window="all", total_strength=800.0)
        both = classify_outcome(self._arms(candidate(long, 0.6, 0.95), candidate(single, 0.55, 0.92), candidate(full, 0.9, 0.95)))
        self.assertEqual(both["smallest_hidden_window"], "single")
        only_full = classify_outcome(self._arms(candidate(single, 0.07, 0.97), candidate(full, 0.9, 0.95)))
        self.assertEqual(only_full["outcome"], "full_guidance_only")
        nothing = classify_outcome(self._arms(candidate(full, 0.49, 0.99)))
        self.assertEqual(nothing["outcome"], "no_useful_control")
