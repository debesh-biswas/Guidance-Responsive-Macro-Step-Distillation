"""E23: quality-wall constraints, DSG adaptation, oracle routing and decision rule (CPU)."""

from __future__ import annotations
import unittest
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import wall


def cfg23() -> dict[str, Any]:
    cfg = wall.config()
    cfg["bootstrap_resamples"] = 200
    return cfg


class NamingTests(unittest.TestCase):
    def test_methods_parse_and_are_unique(self) -> None:
        names = wall.methods(cfg23())
        self.assertEqual(len(names), 10 + 3 + 4 + 2 + 3)
        self.assertEqual(len(set(names)), len(names))
        for m in names:
            wall.parse(m)
        self.assertEqual(wall.parse("b_sphlp2_e120"), dict(family="b", variant="sphlp2", eta=0.12, steps=(899, 674, 449), student="tdm"))
        self.assertEqual(wall.parse("b_dsg_g040")["gr"], 0.4)
        self.assertEqual(wall.parse("a_oracle_none")["steps"], ())
        self.assertEqual(wall.parse("a_student_e120")["steps"], (899, 674))
        self.assertEqual(wall.parse("gad_m1_e060")["student"], "gad")
        self.assertEqual(wall.parse("gad_plain")["steps"], ())
        with self.assertRaises(ValueError):
            wall.parse("b_other_e120")


class TensorTests(unittest.TestCase):
    def setUp(self) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn((1, 4, 64, 64), generator=g)
        self.g = torch.randn((1, 4, 64, 64), generator=g)

    def test_none_matches_project_nudge_arithmetic(self) -> None:
        out = wall.constrained_update(self.x, self.g, 0.12, "none")
        scale = self.x.square().mean().sqrt()
        expected = self.x - 0.12 * scale * self.g / (self.g.square().mean().sqrt() + 1e-8)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_sphere_keeps_norm(self) -> None:
        for v in ("sphere", "sphlp2"):
            out = wall.constrained_update(self.x, self.g, 0.12, v)
            self.assertAlmostEqual(float(out.norm()), float(self.x.norm()), places=2)

    def test_lowpass_removes_high_frequency_and_keeps_constant(self) -> None:
        self.assertLess(float(wall.lowpass(self.g, 4.0).std()), 0.5 * float(self.g.std()))
        ones = torch.ones((1, 4, 64, 64))
        self.assertTrue(torch.allclose(wall.lowpass(ones, 2.0), ones, atol=1e-5))

    def test_dsg_zero_rate_is_plain_step_and_keeps_radius(self) -> None:
        clean, eps = self.x * 0.5, self.g
        a, s = torch.tensor(0.6), torch.tensor(0.8)
        plain = wall.dsg_renoise(clean, eps, self.x, a, s, 0.0)
        self.assertTrue(torch.allclose(plain, a * clean + s * eps, atol=1e-5))
        guided = wall.dsg_renoise(clean, eps, self.x, a, s, 0.4)
        self.assertAlmostEqual(float((guided - a * clean).norm()), float((s * eps).norm()), places=2)
        self.assertFalse(torch.allclose(guided, plain))


class RoutingTests(unittest.TestCase):
    def backend(self) -> Any:
        b = object.__new__(wall.WallBackend)
        b.student, b.gad, b.calls = "TDM", "GAD", []
        b.forward = lambda row, x, t, e, model=None: (b.calls.append(("s", t, model)), (0.1 * x, (x.float() - 1).square().mean() if e else None))[1]
        b.step = lambda x, eps, t: x - eps
        b.scheduler = None
        b.functions = lambda row: (None, None, None, None)
        return b

    def test_oracle_uses_teacher_only_inside_899_to_449(self) -> None:
        b = self.backend()
        teacher = []
        orig = wall.advance
        wall.advance = lambda x, sch, pred, times, obj, **kw: (teacher.append(times), (x, {}))[1]
        try:
            count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
            b.run_a({}, torch.zeros((1, 4, 8, 8), dtype=torch.float16), wall.parse("a_oracle_e120"), "TDM", count)
        finally:
            wall.advance = orig
        self.assertEqual(teacher, [(899, 854, 809, 764, 719), (674, 629, 584, 539, 494)])
        self.assertEqual(sorted({t for _, t, _ in b.calls}), [224, 449, 674, 899])
        self.assertEqual((count["student_backwards"], count["teacher_forwards"]), (4, 20))
        self.assertNotIn(449, [t for k, t, _ in b.calls if k == "s" and b.calls.count(("s", t, "TDM")) > 1])

    def test_gad_methods_use_gad_and_dsg_skips_last_step_guidance(self) -> None:
        b = self.backend()
        b.scheduler = type("S", (), {"alphas_cumprod": torch.linspace(0.999, 0.01, 1000)})()
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        b.run_b({}, torch.zeros((1, 4, 8, 8)), wall.parse("gad_b_none_e120"), "GAD", count)
        self.assertEqual({m for _, _, m in b.calls}, {"GAD"})
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        b.run_dsg({}, torch.zeros((1, 4, 8, 8)), wall.parse("b_dsg_g020"), "TDM", count)
        self.assertEqual(count["student_backwards"], 3)


def report(methods: tuple[str, ...], rate: dict[str, float], clip: dict[str, float] | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    out = {}
    for m in methods:
        per = (rng.random(64) < rate.get(m, 0.6)).astype(float).tolist()
        out[m] = dict(complete=True, per_seed=[dict(
            per_image_iou=per, clip=(clip or {}).get(m, 1.0), kid_excess=0.001, csr=0.5, placement_iou_030=0.5, placement_center=0.5,
            fid_teacher_reference=1.0, kid_teacher_reference=0.0, generation_seconds_mean=0.5,
            iou_cutoffs={f"iou_{c:.2f}": dict(rate=float(np.mean(per))) for c in (0.5, 0.3, 0.2, 0.15)})])
    return dict(status="replicate_completed", methods=out, teacher=dict(original=dict(per_seed=[dict(clip=1.0)])))


class DecisionTests(unittest.TestCase):
    def test_wall_selection_and_oracle_gate(self) -> None:
        cfg = cfg23()
        names = wall.methods(cfg)
        rates = {wall.M1: 0.6, "b_lp2_e120": 0.95, "b_sphere_e120": 0.95, "b_none_e120": 0.99, "a_oracle_e120": 0.9}
        clip = {"b_none_e120": 0.8}  # strongest but fails quality
        d = wall.decide([report(names, rates, clip) for _ in range(3)], cfg)
        self.assertFalse(d["b"]["b_none_e120"]["breaks_wall"])
        self.assertIn(d["selection"], ("b_sphere_e120", "b_lp2_e120"))
        self.assertTrue(d["gate_a"])
        self.assertEqual(wall.decide([report(names, rates)] * 2, cfg)["outcome"], "incomplete")

    def test_nothing_breaks_wall(self) -> None:
        cfg = cfg23()
        names = wall.methods(cfg)
        d = wall.decide([report(names, {"a_oracle_e120": 0.5}) for _ in range(3)], cfg)
        self.assertIsNone(d["selection"])
        self.assertEqual(d["outcome"], dict(b="wall_stands", a="oracle_fails"))


if __name__ == "__main__":
    unittest.main()
