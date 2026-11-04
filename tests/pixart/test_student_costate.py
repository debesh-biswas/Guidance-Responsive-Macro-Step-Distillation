"""E18 orchestration on CPU fakes: no pretrained models, GPUs or downloads."""

from __future__ import annotations
import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np

from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.student.controls import collect_units
from guidance_benchmark.pixart.student_costate import core, run as e18_run
from guidance_benchmark.pixart.student_response import formal
from tests.pixart.test_student_response_formal import FakeBackend as E14Fake, evaluate, noise, rows, secondary

REPO = Path(__file__).resolve().parents[2]


def small_config() -> dict[str, Any]:
    cfg = json.loads((REPO / core.UNIT / "config.json").read_text())
    cfg.update(epochs=2, channels=8, blocks=1, batch=2, bootstrap_resamples=200)
    return cfg


class Fake(E14Fake):
    """E14 fake plus a deterministic costate direction and push methods."""

    def __init__(self, fail: tuple[str, int] | None = None) -> None:
        super().__init__(fail)
        self.targets = 0

    def costate_target(self, row: dict[str, Any], state: np.ndarray) -> Any:
        self.targets += 1
        return -np.sign(state) * np.abs(state) ** 0.5, dict(seconds=0.0)

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any], eta: float = 0.3) -> Any:
        if method not in core.PUSH_METHODS:
            return super().run_method(row, seed, method, correct, pair)
        self.calls += 1
        if self.fail == (method, row["image_id"]):
            raise AlgorithmFailure("injected")
        z = noise(seed)
        state = 0.5 * z
        delta = 0.1 * np.tanh(z)
        live = dict(state=state, delta=delta)
        if method == "tdm_costate":
            direction = self.costate_target(row, state)[0]
        else:
            direction = correct(method, state, delta, pair)
        final = state + core.push(state, direction, eta)
        return self.image(final), self.meta(z, final), live


def data() -> dict[str, list[dict[str, Any]]]:
    return dict(train=rows(6, 0), development=rows(4, 100))


def e14_sources(base: Path, index: int, cfg: dict[str, Any]) -> tuple[Artifacts, Store]:
    """Build an E14-like frozen pair cache and teacher store for one replicate."""
    rep = cfg["replicates"][index]
    fake = E14Fake()
    pairs = Artifacts(base / "e14" / "pairs", dict(unit="E14-test"))
    formal.collect_pairs(pairs, fake, data(), rep, lambda: False)
    teacher = Store(base / "e14" / "teacher", dict(unit="E14-test", scope="teacher"))
    collect_units(teacher, data()["development"], [rep["development_noise_seed"]], tuple(cfg["teacher_methods"]), fake.control, evaluate, secondary, lambda: False)
    return pairs, teacher


def run_replicate(base: Path, index: int, backend: Fake, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or small_config()
    pairs, teacher = e14_sources(base, index, cfg)
    return core.execute_replicate(
        base / "e18", cfg, index, data(), dict(unit="E18-test", replicate=index), backend, evaluate, secondary, "cpu", lambda: False, pairs, teacher, 2.9
    )


class CostateTests(unittest.TestCase):
    def test_config_methods_and_seeds_match_e14(self) -> None:
        old = Path.cwd()
        try:
            os.chdir(REPO)
            cfg = core.config()
            e14 = formal.config()
        finally:
            os.chdir(old)
        self.assertEqual(cfg["replicates"], e14["replicates"])
        self.assertTrue(set(core.PUSH_METHODS) <= set(cfg["student_methods"]))
        self.assertAlmostEqual(cfg["push_eta"], 5 * e14["eta"])

    def test_push_rule_matches_teacher_size_rule(self) -> None:
        state = np.full((4, 2, 2), 2.0, dtype=np.float32)
        p = core.push(state, np.arange(16, dtype=np.float32).reshape(4, 2, 2) - 7.5, 0.3)
        self.assertAlmostEqual(float(np.sqrt(np.mean(p**2))), 0.6, places=5)
        self.assertFalse(core.push(state, np.zeros_like(state), 0.3).any())
        with self.assertRaises(AlgorithmFailure):
            core.unit_direction(np.full((2,), np.nan))

    def test_end_to_end_and_resume_without_recomputation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = run_replicate(Path(tmp), 0, Fake())
            self.assertEqual(first["status"], "replicate_completed")
            for m in small_config()["student_methods"]:
                self.assertTrue(first["methods"][m]["complete"], m)
                self.assertEqual(len(first["methods"][m]["per_seed"][0]["per_image_iou"]), 4)
            again = Fake()
            second = run_replicate(Path(tmp), 0, again)
            self.assertEqual(again.targets, 0)
            self.assertEqual(again.calls, 0)
            self.assertEqual(json.dumps(first, sort_keys=True, default=str), json.dumps(second, sort_keys=True, default=str))

    def test_missing_e14_pair_is_an_error_not_recollected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = small_config()
            pairs, teacher = e14_sources(Path(tmp), 0, cfg)
            extra = data()
            extra["train"] = extra["train"] + rows(1, 50)
            with self.assertRaisesRegex(ValueError, "E14 pair cache"):
                core.execute_replicate(Path(tmp) / "e18", cfg, 0, extra, dict(unit="t"), Fake(), evaluate, secondary, "cpu", lambda: False, pairs, teacher, 2.9)

    def test_one_failed_image_is_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_replicate(Path(tmp), 0, Fake(fail=("tdm_costate", 101)))
            self.assertFalse(report["methods"]["tdm_costate"]["complete"])
            self.assertTrue(report["methods"]["tdm_costate_learned"]["complete"])
            self.assertEqual(report["methods"]["tdm_costate"]["per_seed"][0]["per_image_iou"][1], 0.0)

    def test_bootstrap_and_decision_rule(self) -> None:
        a = np.ones((3, 20))
        b = np.zeros((3, 20))
        self.assertGreater(core.paired_bootstrap(a, b, 200, 18)["lower95"], 0)
        same = core.paired_bootstrap(a, a, 200, 18)
        self.assertEqual((same["difference"], same["lower95"], same["upper95"]), (0.0, 0.0, 0.0))
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            reports = [run_replicate(Path(tmp) / str(i), i, Fake(), cfg) for i in range(3)]
        result = core.decide(reports, cfg)
        self.assertIn(result["outcome"], ("positive_exploratory_signal", "negative"))
        self.assertEqual(set(result["comparisons"]), {"learned_vs_scalar", "learned_vs_gad", "exact_vs_scalar", "exact_vs_local"})
        self.assertEqual(core.decide(reports[:2], cfg)["outcome"], "incomplete")
        forced = copy.deepcopy(reports)
        for r in forced:
            r["methods"]["tdm_costate_learned"]["per_seed"][0]["per_image_iou"] = [1.0] * 4
            r["methods"]["tdm_scalar"]["per_seed"][0]["per_image_iou"] = [0.0] * 4
        self.assertTrue(core.decide(forced, cfg)["gates"]["above_scalar"])

    def test_approval_required(self) -> None:
        old = Path.cwd()
        try:
            os.chdir(REPO)
            cfg = core.config()
            if not (REPO / core.UNIT / "approval.json").exists():
                with self.assertRaises(PermissionError):
                    e18_run.check_approval(0, cfg)
        finally:
            os.chdir(old)

    def test_launcher_requires_registered_environment(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("E18_") and k != "GRMD_REPO"}
        out = subprocess.run(["bash", str(REPO / "scripts/active/run_e18_scc.sh")], env=env, capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("GRMD_REPO", out.stderr)
        text = (REPO / "scripts/active/run_e18_scc.sh").read_text()
        for needle in ("-m bea", "h_rt=02:00:00", "gpus=1", 'HF_HOME="$E18_HF_HOME"', "student_costate.run"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
