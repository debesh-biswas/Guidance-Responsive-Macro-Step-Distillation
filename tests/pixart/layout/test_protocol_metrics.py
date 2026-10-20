from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from guidance_benchmark.pixart.layout import metrics as m
from guidance_benchmark.pixart.layout import protocol as p
from guidance_benchmark.pixart.layout.planning import budget


class ProtocolTests(unittest.TestCase):
    def test_grid_and_budget(self) -> None:
        grid = p.arms()
        resolved = p.resolved_config()
        self.assertEqual(resolved, json.loads(json.dumps(resolved)))
        self.assertEqual(resolved["gates"]["csr_floor"], 0.30)
        self.assertEqual(resolved["grid"], [a.record() for a in grid])
        self.assertEqual(len(grid), 33)
        self.assertEqual(len({a.name for a in grid}), 33)
        self.assertEqual({a.strength for a in grid[1:]}, {0.01, 0.03, 0.10, 0.30})
        self.assertEqual(tuple(a.times[0] for a in grid[1:17:4]), (809, 584, 359, 134))
        for arm in grid[17:]:
            self.assertEqual(len(arm.times), 5)
            self.assertAlmostEqual(arm.local_strength * 5, arm.strength)
        b = budget()
        self.assertEqual(b["max_teacher_images"], 7872)
        self.assertEqual(b["max_guidance_backward_calls"], 20352)
        self.assertEqual(
            b,
            json.loads(
                Path("experiments/E10-pixart-layout-headroom/budget.json").read_text()
            ),
        )
        with self.assertRaises(ValueError):
            p.arm_named("post-hoc")

    def test_seed_is_stable_and_independent(self) -> None:
        row = dict(image_id=1, caption_id=2)
        seed = p.noise_seed("selection", 5161, row)
        self.assertEqual(seed, p.noise_seed("selection", 5161, row))
        self.assertGreaterEqual(seed, 0)
        self.assertLess(seed, 2**63)
        self.assertNotEqual(seed, p.noise_seed("selection", 1005161, row))
        self.assertNotEqual(seed, p.noise_seed("confirmation", 5161, row))

    def test_tokens_whole_phrase_first_subwords_and_specials(self) -> None:
        self.assertEqual(p.token_indices("", "", [(0, 0)], [1], True, False), ())
        self.assertEqual(
            p.token_indices(
                "stop sign", "stop sign", [(0, 4), (7, 9)], [0, 0], True, False
            ),
            (),
        )
        text = "A stop sign and stop sign."
        offsets = [
            (0, 0),
            (0, 1),
            (2, 4),
            (4, 6),
            (7, 11),
            (12, 15),
            (16, 20),
            (21, 25),
            (0, 0),
        ]
        self.assertEqual(
            p.token_indices(
                text, "stop sign", offsets, [1, 0, 0, 0, 0, 0, 0, 0, 1], True, False
            ),
            (2, 3, 4),
        )
        self.assertEqual(
            p.token_indices("catfish", "cat", [(0, 7)], [0], True, False), ()
        )
        for equal, truncated in ((False, False), (True, True)):
            self.assertEqual(
                p.token_indices(text, "stop sign", offsets, [0] * 9, equal, truncated),
                (),
            )
        self.assertEqual(
            p.token_indices(text, "stop sign", [(2, 6)], [0], True, False), ()
        )

    def test_confirmation_fence_before_filesystem(self) -> None:
        with patch.object(
            Path, "read_text", side_effect=AssertionError("file touched")
        ):
            with self.assertRaises(PermissionError):
                p.load_rows(Path("/never-read"), "confirmation")

    def test_manifest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(
                json.dumps(dict(output_sha256={"selection.jsonl": "wrong"}))
            )
            with self.assertRaisesRegex(ValueError, "frozen selection"):
                p.load_rows(root, "selection")


class MetricsTests(unittest.TestCase):
    def test_iou_and_detector_inclusive_any_detection(self) -> None:
        self.assertEqual(m.iou([0, 0, float("inf"), 512], [0, 0, 512, 512]), 0)
        self.assertEqual(m.iou([0, 0, 0, 1], [0, 0, 1, 1]), 0)
        self.assertEqual(m.iou([float("nan"), 0, 1, 1], [0, 0, 1, 1]), 0)
        self.assertEqual(m.iou([-3, 0, 512, 512], [0, 0, 512, 512]), 1)
        self.assertEqual(
            m.detection_csr(
                [[0, 0, 1, 1], [0, 0, 256, 512]],
                [0.9, 0.30],
                [2, 2],
                2,
                [0, 0, 512, 512],
            ),
            (1, 2),
        )
        self.assertEqual(
            m.detection_csr([[0, 0, 512, 512]], [0.299], [2], 2, [0, 0, 512, 512]),
            (0, 0),
        )
        with self.assertRaises(ValueError):
            m.detection_csr([], [], [1], 1, [0, 0, 1, 1])

    def test_unbiased_kid_explicit_and_negative(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 0.0]])
        y = np.array([[0.0, 1.0], [1.0, 1.0]])
        expected = (
            m.kernel(x, x)[0, 1] + m.kernel(y, y)[0, 1] - 2 * m.kernel(x, y).mean()
        )
        self.assertAlmostEqual(m.kid(x, y), expected)
        self.assertLess(m.kid(x, x), 0)
        with self.assertRaises(ValueError):
            m.kid(x[:1], y)
        with self.assertRaises(ValueError):
            m.kid(x, np.zeros((2, 3)))
        self.assertEqual(m.mean_std([1.0, 2.0, 3.0]), dict(mean=2.0, std=1.0))
        self.assertIsNone(m.mean_std([1.0])["std"])

    def test_calibration_exact_rng_reproducible_ddof(self) -> None:
        groups = [
            [dict(valid=True, clip=0.5, csr=0, mirror_csr=0, jpeg_csr=0)] * 2
            for _ in range(3)
        ]
        features = [np.arange(8.0).reshape(4, 2) / 20 for _ in range(3)]
        result = m.calibrate(groups, features)
        self.assertEqual(result, m.calibrate(groups, features))
        self.assertEqual(len(result["null_deltas"]), 1000)
        self.assertEqual(result["gain"], 0.10)
        self.assertAlmostEqual(
            result["kid_allowance"], 3 * np.std(result["null_deltas"], ddof=1)
        )
        # First replicate explicitly, without relying on the optimized Gram lookup.
        rng = np.random.default_rng(6211)
        d = []
        for f in features:
            a, b, r = rng.integers(0, 4, size=(3, 64))
            d.append(m.kid(f[b], f[r]) - m.kid(f[a], f[r]))
        self.assertAlmostEqual(result["null_deltas"][0], np.mean(d))
        groups[0][0] = dict(valid=True, clip=0.5, csr=0, mirror_csr=1, jpeg_csr=0)
        self.assertEqual(m.calibrate(groups, features)["status"], "evaluator_unstable")
        groups[0][0]["valid"] = False
        with self.assertRaises(ValueError):
            m.calibrate(groups, features)

    def test_gates_boundaries(self) -> None:
        calibration = dict(status="completed", gain=0.10, kid_allowance=0.02)
        row = dict(complete=True, csr=0.30, gain=0.10, clip_ratio=0.95, kid_excess=0.02)
        self.assertTrue(m.passes(row, calibration))
        for k, value in (
            ("csr", 0.299),
            ("gain", 0.099),
            ("clip_ratio", 0.949),
            ("kid_excess", 0.021),
            ("kid_excess", float("nan")),
            ("complete", False),
        ):
            bad = dict(row)
            bad[k] = value
            self.assertFalse(m.passes(bad, calibration))

    def test_selection_order_and_outcomes(self) -> None:
        calibration = dict(status="completed", gain=0.10, kid_allowance=0.02)
        row = dict(
            name="single",
            family="single",
            complete=True,
            csr=0.3,
            gain=0.1,
            clip_ratio=0.95,
            kid_excess=0.02,
            backwards=1,
            latency=1,
            strength=0.01,
            interval=0,
        )
        window = dict(row, name="window", family="window", csr=0.9)
        self.assertEqual(m.select([window, row], calibration)["name"], "single")
        for field, change in (
            ("csr", 0.1),
            ("clip_ratio", 0.01),
            ("kid_excess", -0.01),
            ("backwards", -0.1),
            ("latency", -0.1),
            ("strength", -0.001),
            ("interval", -1),
        ):
            better = copy.deepcopy(row)
            better.update(name="better")
            better[field] += change
            self.assertEqual(
                m.select([row, better], calibration)["name"], "better", field
            )
        self.assertIsNone(m.select([], calibration))
        self.assertEqual(m.outcome(None, False), "no_useful_control")
        self.assertEqual(m.outcome(row, False), "awaiting_confirmation_approval")
        self.assertEqual(m.outcome(row, True, True), "hidden_intervention_viable")
        self.assertEqual(m.outcome(window, True, True), "full_guidance_only")
        self.assertEqual(m.outcome(row, True, False), "no_useful_control")
