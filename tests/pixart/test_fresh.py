"""E22: fresh-prompt confirmation and frozen-student optimization baselines (CPU)."""

from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import fresh
from tests.pixart.test_response_unet import Fake, e14_sources, rows, small_config
from tests.pixart.test_student_response_formal import evaluate, noise, secondary

REPO = Path(__file__).resolve().parents[2]


def cfg22() -> dict[str, Any]:
    cfg = json.loads((REPO / fresh.UNIT / "config.json").read_text())
    cfg["bootstrap_resamples"] = 200
    return cfg


class FakeFresh(Fake):
    def generate_e22(self, row: dict[str, Any], seed: int, method: str, correct: Any, predictor: Any, rms: float, kmax: Any, ks: Any) -> Any:
        self.calls += 1
        z = noise(seed)
        shift = (sum(map(ord, method)) % 7) / 10
        final = 0.8 * z + shift
        return self.image(final), self.meta(z, final)


class NamingTests(unittest.TestCase):
    def test_round_trip_and_lists(self) -> None:
        cfg = cfg22()
        tune = fresh.tuning_methods(cfg)
        self.assertEqual(len(tune), 3 + 18 + 3 + 6)
        self.assertEqual(len(set(tune)), len(tune))
        for m in tune:
            self.assertFalse(m.endswith("guided"))
            fresh.parse(m)
        self.assertEqual(fresh.parse(fresh.m1_name([899, 674], 2, 0.12)), dict(family="m1", student="tdm", steps=[899, 674], n=2, eta=0.12))
        self.assertEqual(fresh.parse(fresh.m3_name("zero", 0.25, 5)), dict(family="m3", start="zero", step=0.25, k=5))
        with self.assertRaises(ValueError):
            fresh.parse("tdm_unknown")
        self.assertEqual(fresh.parse(fresh.m1_name([899, 674], 2, 0.06, "gad")), dict(family="m1", student="gad", steps=[899, 674], n=2, eta=0.06))
        self.assertEqual(fresh.parse(fresh.best_name(4)), dict(family="best", n=4))
        self.assertEqual(fresh.parse("gad_plain"), dict(family="reference"))
        self.assertEqual(fresh.best_seed(123, 0), 123)
        self.assertEqual(len({fresh.best_seed(123, j) for j in range(4)}), 4)
        kmax, ks = fresh.k_plan((fresh.m2_name(0.01, 2), fresh.m2_name(0.01, 10), fresh.m3_name("net", 0.1, 5)))
        self.assertEqual(kmax, {"tdm_m2_lr010": 10, "tdm_m3_net_s010": 5})
        self.assertEqual(ks, [2, 5, 10])

    def test_fresh_rows_must_be_unseen(self) -> None:
        seen = rows(4, 0)
        fresh.check_fresh_rows(rows(4, 100), seen)
        with self.assertRaises(ValueError):
            fresh.check_fresh_rows(rows(4, 2), seen)


def report_for(methods: tuple[str, ...], iou: dict[str, float], clip_ratio: float = 1.0, kid: float = 0.0) -> dict[str, Any]:
    return {m: dict(per_seed=[dict(clip_ratio=clip_ratio, kid_excess=kid, generation_seconds_mean=1.0, iou_cutoffs={"iou_0.50": dict(rate=iou.get(m, 0.1))})]) for m in methods}


class SelectionTests(unittest.TestCase):
    def test_best_quality_passing_config_per_family(self) -> None:
        cfg = cfg22()
        methods = fresh.tuning_methods(cfg)
        good, bad = fresh.m1_name([899], 2, 0.12), fresh.m1_name([899, 674, 449], 2, 0.18)
        report = report_for(methods, {good: 0.4, bad: 0.6})
        report[bad]["per_seed"][0]["kid_excess"] = 1.0  # best IoU but fails quality
        chosen = fresh.select(report, cfg)
        self.assertEqual(chosen["m1"]["method"], good)
        self.assertEqual((chosen["m1"]["steps"], chosen["m1"]["n"], chosen["m1"]["eta"]), ([899], 2, 0.12))
        self.assertEqual(set(chosen), {"m1", "m2", "m3_net", "m3_zero"})
        selected = fresh.fresh_methods(cfg, chosen)
        self.assertEqual(len(selected), 3 + 1 + 4 + 8 + 3)
        self.assertIn("tdm_best4", selected)
        self.assertIn(fresh.m1_name([899], 2, 0.12, "gad"), selected)  # same frozen TDM configuration
        self.assertIn("gad_plain", selected)

    def test_no_passing_config_is_flagged(self) -> None:
        cfg = cfg22()
        chosen = fresh.select(report_for(fresh.tuning_methods(cfg), {}, clip_ratio=0.5), cfg)
        self.assertFalse(chosen["m2"]["passes_quality"])


class OptimizeTests(unittest.TestCase):
    """M2/M3 loop logic with a tiny differentiable CPU stand-in for the student."""

    def backend(self) -> fresh.FreshBackend:
        b = object.__new__(fresh.FreshBackend)
        b.teacher_calls = 0
        b.noise = lambda seed: torch.ones((1, 4, 64, 64), dtype=torch.float16) * 0.5
        b.forward = lambda row, x, t, e: (0.1 * x, (x.float() - 1.0).square().mean() if e else None)
        b.step = lambda x, eps, t: x - eps
        b.decode = lambda x: np.full((2, 2, 3), float(x.float().mean()))

        def teacher(*a: Any) -> Any:
            b.teacher_calls += 1
            return torch.zeros((1, 4, 64, 64), dtype=torch.float16) if len(a) == 2 and isinstance(a[1], torch.Tensor) and a[0] == {} else np.zeros((64, 64), np.float32)

        b.first_nudge = lambda row, s: (teacher(), torch.zeros_like(s))[1]
        b.attention_map = lambda row, s: (teacher(), np.zeros((64, 64), np.float32))[1]
        return b

    def test_m2_snapshots_and_norm_projection(self) -> None:
        b = self.backend()
        out = b.optimize({}, 0, dict(family="m2", lr=0.05, k=10), 10, [1, 2, 5, 10], 0.0, None, 1.0)
        self.assertEqual(sorted(out), [1, 2, 5, 10])
        self.assertEqual(out[10][1]["student_backwards"], 10)
        self.assertEqual(out[1][1]["student_backwards"], 1)
        self.assertLessEqual(out[1][1]["end_to_end_seconds"], out[10][1]["end_to_end_seconds"])

    def test_m3_zero_start_never_calls_teacher_and_moves(self) -> None:
        b = self.backend()
        out = b.optimize({}, 0, dict(family="m3", start="zero", step=0.25, k=5), 5, [1, 5], 0.0, lambda *a: np.ones((4, 64, 64)), 1.0)
        self.assertEqual(b.teacher_calls, 0)
        self.assertEqual(out[5][1]["teacher_forwards"], 0)
        self.assertNotEqual(out[1][0].mean(), out[5][0].mean())

    def test_m3_net_start_uses_predictor(self) -> None:
        b = self.backend()
        seen = []
        out = b.optimize({}, 0, dict(family="m3", start="net", step=0.1, k=1), 1, [1], 0.0, lambda *a: seen.append(1) or np.ones((4, 64, 64), np.float32), 1.0)
        self.assertEqual((seen, b.teacher_calls, out[1][1]["teacher_forwards"]), ([1], 2, 2))


class AmendmentBTests(unittest.TestCase):
    def test_best_of_keeps_lowest_energy_sample(self) -> None:
        b = object.__new__(fresh.FreshBackend)
        energy_of = {fresh.best_seed(7, j): e for j, e in enumerate((0.9, 0.2, 0.5, 0.2))}
        b.noise = lambda seed: torch.tensor([[energy_of[seed]]])
        b.forward = lambda row, x, t, e, model=None: (torch.zeros_like(x), x.sum() if e else None)
        b.step = lambda x, eps, t: x
        final, meta = b.best_of({}, 7, 4)
        self.assertEqual(meta["chosen"], 1)  # ties keep the earlier sample
        self.assertAlmostEqual(float(final), 0.2, places=6)
        self.assertEqual((meta["student_forwards"], meta["student_backwards"]), (16, 0))

    def test_gad_m1_uses_gad_model(self) -> None:
        b = object.__new__(fresh.FreshBackend)
        b.student, b.gad, used = "TDM", "GAD", set()
        b.forward = lambda row, x, t, e, model=None: (used.add(model), (torch.zeros_like(x), None))[1]
        b.step = lambda x, eps, t: x
        b.m1({}, torch.zeros(1), dict(family="m1", student="gad", steps=[], n=0, eta=0.06))
        self.assertEqual(used, {"GAD"})


class CacheTests(unittest.TestCase):
    def test_each_run_optimized_once_per_row_across_k(self) -> None:
        b = object.__new__(fresh.FreshBackend)
        b.snapshots, runs = {}, []
        b.text = {("p", "dog"): dict(tokens=[1])}
        b.noise = lambda seed: torch.zeros(1)
        b.validate_frozen = lambda: None
        b.optimize = lambda row, seed, p, kmax, ks, start, pred, rms: runs.append((row["image_id"], p["lr"])) or {k: (np.zeros(1), dict(k=k)) for k in ks}
        rows_ = [dict(image_id=i, prompt="p", category="dog") for i in range(3)]
        kmax, ks = fresh.k_plan(tuple(fresh.m2_name(0.01, k) for k in (1, 2, 5)))
        for k in (1, 2, 5):  # methods outer, rows inner, as in generate_all
            for r in rows_:
                _, meta = b.generate_e22(r, 0, fresh.m2_name(0.01, k), None, None, 1.0, kmax, ks)
                self.assertEqual(meta["k"], k)
        self.assertEqual(len(runs), 3)
        b.generate_e22(rows_[0], 0, fresh.m2_name(0.02, 1), None, None, 1.0, {"tdm_m2_lr020": 1}, [1])
        self.assertEqual(len(b.snapshots), 1)


class EndToEndTests(unittest.TestCase):
    def test_tuning_run_resume_and_decide(self) -> None:
        cfg, cfg19 = cfg22(), small_config()
        methods = (*fresh.REFERENCE, fresh.m1_name([899], 1, 0.06), fresh.m2_name(0.01, 1), fresh.m3_name("net", 0.1, 1), fresh.m3_name("zero", 0.1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _, teacher = e14_sources(base, 0, cfg19)
            dev = [dict(r) for r in json.loads(json.dumps(rows(3, 100)))]
            seed = cfg19["replicates"][0]["development_noise_seed"]
            args = (cfg, 0, dev, methods, dict(unit="E22-test"))
            result = fresh.execute(base / "e22", *args, FakeFresh(), evaluate, secondary, lambda: False, seed, teacher, 2.9, None, {"response": 1.0}, "cpu")
            self.assertEqual(result["status"], "replicate_completed")
            for m in methods:
                self.assertTrue(result["methods"][m]["complete"], m)
            again = FakeFresh()
            self.assertEqual(json.dumps(result, sort_keys=True, default=str), json.dumps(fresh.execute(base / "e22", *args, again, evaluate, secondary, lambda: False, seed, teacher, 2.9, None, {"response": 1.0}, "cpu"), sort_keys=True, default=str))
            self.assertEqual(again.calls, 0)
            reports = [copy.deepcopy(result) for _ in range(3)]
            self.assertEqual(fresh.decide(reports[:2], cfg, methods)["outcome"], "incomplete")
            for r in reports:
                r["methods"]["tdm_unet"]["per_seed"][0]["per_image_iou"] = [1.0] * 3
                r["methods"]["tdm_scalar"]["per_seed"][0]["per_image_iou"] = [0.0] * 3
            decision = fresh.decide(reports, cfg, methods)
            self.assertTrue(decision["gates"]["above_scalar"])
            self.assertEqual(set(decision["warm_start"]), {"k1"})


class RunnerTests(unittest.TestCase):
    def test_run_flags_are_never_reassigned(self) -> None:
        """A `run()` flag shadowed by a local crashed E20 job 8547553."""
        import ast
        import inspect
        from guidance_benchmark.pixart.response_unet import run as runner

        fn = ast.parse(inspect.getsource(runner.run)).body[0]
        params = {a.arg for a in fn.args.args}
        assigned = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        self.assertEqual(params & assigned, set())


if __name__ == "__main__":
    unittest.main()
