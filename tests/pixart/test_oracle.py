"""E24 Stages 0–1: naming, band swap, oracle routing/caching, diagnostics and gates (CPU)."""

from __future__ import annotations
import unittest
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import oracle
from tests.pixart.test_wall import report


def cfg24() -> dict[str, Any]:
    cfg = oracle.config()
    cfg["bootstrap_resamples"] = 200
    return cfg


class NamingTests(unittest.TestCase):
    def test_methods(self) -> None:
        names = oracle.methods(cfg24())
        self.assertEqual(len(names), 3 + 12 + 2 + 2)
        self.assertEqual(len(set(names)), len(names))
        for m in names:
            oracle.parse(m)
        self.assertEqual(oracle.parse("s0_teacher_n10")["times"], (899, 854, 809, 764, 719, 674, 629, 584, 539, 494))
        self.assertEqual(oracle.parse("a_swap449_e300_s8"), dict(family="a", at=449, eta=0.3, sigma=8.0))
        self.assertEqual(oracle.parse("b_add674_e060"), dict(family="b", eta=0.06))
        with self.assertRaises(ValueError):
            oracle.parse("s0_teacher_n07")


class TensorTests(unittest.TestCase):
    def test_band_swap(self) -> None:
        g = torch.Generator().manual_seed(1)
        s, t = torch.randn((1, 4, 64, 64), generator=g), torch.randn((1, 4, 64, 64), generator=g)
        self.assertTrue(torch.allclose(oracle.band_swap(s, s, 4.0), s, atol=1e-5))
        out = oracle.band_swap(s, t, 4.0)
        low = lambda v: oracle.lowpass(v, 4.0)
        self.assertLess(float((low(out) - low(t)).norm()), float((low(out) - low(s)).norm()))  # coarse content is the teacher's
        high = lambda v: v - oracle.lowpass(v, 4.0)
        self.assertLess(float((high(out) - high(s)).norm()), float((high(out) - high(t)).norm()))  # fine detail is the student's
        self.assertAlmostEqual(oracle.cosine(s, 2 * s), 1.0, places=5)
        self.assertAlmostEqual(oracle.rel_rms(s, s), 0.0, places=6)


class RoutingTests(unittest.TestCase):
    def backend(self) -> Any:
        b = object.__new__(oracle.OracleBackend)
        b.teacher_cache, b.student, b.calls, b.teacher_runs = {}, "TDM", [], 0
        b.scheduler = type("S", (), {"alphas_cumprod": torch.linspace(0.999, 0.01, 1000)})()
        b.forward = lambda row, x, t, e, model=None: (b.calls.append(t), (torch.zeros_like(x), (x.float() ** 2).mean() if e else None))[1]
        b.step = lambda x, eps, t: x

        def teacher(row: Any, seed: int, z: torch.Tensor, eta: Any) -> Any:
            k = (row["image_id"], seed, eta)
            if k not in b.teacher_cache:
                b.teacher_runs += 1
                b.teacher_cache[k] = dict(x674=torch.full_like(z, 2.0 if eta else 1.0), c674=torch.full_like(z, 3.0).float(), c449=torch.full_like(z, 5.0).float())
            return b.teacher_cache[k]

        b.teacher = teacher
        b.functions = lambda row: (None, lambda v, t: (v.float() ** 2).mean(), None, None)
        return b

    def test_swap449_uses_both_teacher_estimates_and_finishes_from_449(self) -> None:
        b = self.backend()
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        z = torch.ones((1, 4, 16, 16), dtype=torch.float16)
        b.run_a(dict(image_id=1), z, oracle.parse("a_swap449_e060_s2"), 0, count)
        self.assertEqual(b.calls, [899, 674, 449, 224])
        b.calls.clear()
        b.run_a(dict(image_id=1), z, oracle.parse("a_swap674_e060_s4"), 0, count)
        self.assertEqual(b.calls, [899, 674, 449, 224])
        self.assertEqual(b.teacher_runs, 1)  # cached across methods for the same row and η

    def test_b_adds_teacher_displacement_and_records_diagnostics(self) -> None:
        b = self.backend()
        seen = []
        b.finish = lambda row, x, times, count: (seen.append(x.float().mean().item()), x)[1]
        b.student_step = lambda row, x, t, model, count: x
        b.grad = lambda row, x, t, model: (None, 2 * x)
        diag: dict[str, float] = {}
        z = torch.ones((1, 4, 8, 8), dtype=torch.float16)
        b.run_bo(dict(image_id=2), z, oracle.parse("b_add674_e300"), 0, dict(student_forwards=0), diag)
        self.assertAlmostEqual(seen[0], 1.0 + 2.0 - 1.0, places=3)
        self.assertEqual(set(diag), set(oracle.DIAGNOSTICS))
        self.assertAlmostEqual(diag["grad_cosine"], 1.0, places=4)


class DecisionTests(unittest.TestCase):
    def reports(self, rates: dict[str, float], clip: dict[str, float] | None = None) -> list[dict[str, Any]]:
        names = oracle.methods(cfg24())
        out = []
        for _ in range(3):
            r = report(names, rates, clip)
            r["teacher"]["original_guided"] = dict(per_seed=[dict(iou_cutoffs={"iou_0.50": dict(rate=0.67)})])
            r["diagnostics"] = {m: {d: dict(mean=0.5, std=0.1, n=64) for d in oracle.DIAGNOSTICS} for m in names if m.startswith("b_")}
            out.append(r)
        return out

    def test_gates(self) -> None:
        cfg = cfg24()
        d = oracle.decide(self.reports({oracle.M1: 0.7, "a_swap674_e300_s4": 0.9, "b_add674_e300": 0.9}, clip={"b_add674_e300": 0.8}), cfg)
        self.assertEqual(d["gates"], dict(a=True, b=False))
        self.assertEqual(d["outcome"], "oracle_passed")
        d = oracle.decide(self.reports({oracle.M1: 0.9}), cfg)
        self.assertEqual((d["gates"], d["outcome"]), (dict(a=False, b=False), "stop_negative"))
        self.assertEqual(oracle.decide(self.reports({})[:2], cfg)["outcome"], "incomplete")


if __name__ == "__main__":
    unittest.main()
