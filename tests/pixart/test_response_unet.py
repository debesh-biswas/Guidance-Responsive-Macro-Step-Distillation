"""E19 on CPU fakes: model, features, training/resume, orchestration, decision."""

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
import torch

from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.protocol import noise_seed as development_noise_seed
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response_unet import core, extension, run as e19_run
from guidance_benchmark.pixart.response_unet.model import LayoutUNet
from guidance_benchmark.pixart.student.controls import collect_units
from guidance_benchmark.pixart.student_response import formal
from tests.pixart.test_student_response_formal import FakeBackend as E14Fake, evaluate, noise, secondary

REPO = Path(__file__).resolve().parents[2]


def small_config() -> dict[str, Any]:
    cfg = json.loads((REPO / core.UNIT / "config.json").read_text())
    cfg.update(width=8, epochs=3, batch=4, noise_per_train_row=2, validation_every=3, bootstrap_resamples=200)
    return cfg


def rows(n: int, offset: int) -> list[dict[str, Any]]:
    return [
        dict(image_id=offset + i, caption_id=10 * (offset + i), prompt=f"p{i}", category="dog", box_xyxy_512=[64.0 * (i % 4), 0.0, 64.0 * (i % 4) + 200.0, 256.0])
        for i in range(n)
    ]


def big(z: np.ndarray) -> np.ndarray:
    """Fake 4×64×64 latent from the small fake noise."""
    return np.tile(z, (1, 16, 16)).astype(np.float32)


class Fake(E14Fake):
    """64×64 latents so the U-Net and box masks see real shapes."""

    def collect_pair(self, row: dict[str, Any], seed: int) -> Any:
        values, record = self.collect_student(row, seed)
        out = {k: big(values[k]) for k in ("state", "delta", "response")}
        out["attention"] = np.abs(big(noise(seed + 7))[0])
        return out, record

    shift_gad_noise = False

    def collect_gad_pair(self, row: dict[str, Any], seed: int) -> Any:
        values, record = self.collect_pair(row, seed)
        if self.shift_gad_noise:
            record["initial_noise_sha256"] = "different"
        return values, record

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        self.calls += 1
        z = noise(seed)
        state, delta = big(0.5 * z), big(0.1 * np.tanh(z))
        live = dict(state=state, delta=delta)
        if method in ("gad_box_nudge", "tdm_box_nudge"):
            final = state + delta
        else:
            extra = dict(row=row, attention=np.abs(big(noise(seed + 7))[0])) if method in core.UNET_METHODS else {}
            live["correction"] = correct(method, state, delta, pair, **extra)
            final = 0.8 * state + live["correction"]
        return self.image(final[:, :4, :4]), self.meta(z, final), live


def data() -> dict[str, list[dict[str, Any]]]:
    return dict(train=rows(6, 0), development=rows(3, 100))


def e14_sources(base: Path, index: int, cfg: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], Store]:
    rep = cfg["replicates"][index]
    fake = Fake()
    dev = {}
    for row in data()["development"]:
        seed = development_noise_seed("development", rep["development_noise_seed"], row)
        values, record = fake.collect_pair(row, seed)
        dev[str(row["image_id"])] = dict(state=values["state"], response=values["response"], record=record)
    teacher = Store(base / "e14" / "teacher", dict(unit="E14-test", scope="teacher"))
    collect_units(teacher, data()["development"], [rep["development_noise_seed"]], tuple(cfg["teacher_methods"]), fake.control, evaluate, secondary, lambda: False)
    return dev, teacher


def run_replicate(base: Path, index: int, backend: Fake, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or small_config()
    dev, teacher = e14_sources(base, index, cfg)
    return core.execute_replicate(base / "e19", cfg, index, data(), dict(unit="E19-test", replicate=index), backend, evaluate, secondary, "cpu", lambda: False, dev, teacher, 2.9)


class ModelTests(unittest.TestCase):
    def test_shape_zero_init_and_whole_latent_receptive_field(self) -> None:
        torch.manual_seed(0)
        model = LayoutUNet(8)
        x = torch.randn(1, 10, 64, 64, requires_grad=True)
        self.assertEqual(model(x).shape, (1, 4, 64, 64))
        self.assertEqual(float(model(x).abs().max()), 0.0)
        torch.nn.init.normal_(model.out[-1].weight)
        model(x)[0, :, 0, 0].sum().backward()
        self.assertGreater(float(x.grad[0, :, 63, 63].abs().sum()), 0.0)

    def test_deterministic_backward_layers_only(self) -> None:
        names = {type(m).__name__ for m in LayoutUNet(8).modules()}
        self.assertNotIn("Upsample", names)
        self.assertIn("PixelShuffle", names)


def run_extension(base: Path, backend: Fake) -> dict[str, Any]:
    cfg = small_config()
    _, teacher = e14_sources(base, 0, cfg)
    e19_fp = dict(unit="E19-test", replicate=0)
    return extension.execute_extension(
        base / "ext", cfg, 0, data(), dict(unit="E19-extension-test"), backend, evaluate, secondary, "cpu", lambda: False, base / "e19", e19_fp, teacher
    )


class ExtensionTests(unittest.TestCase):
    def test_grid_end_to_end_resume_and_aggregate(self) -> None:
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            main = run_replicate(Path(tmp), 0, Fake())
            ext = run_extension(Path(tmp), Fake())
            self.assertEqual(ext["status"], "extension_completed")
            for m in extension.METHODS:
                self.assertTrue(ext["methods"][m]["complete"], m)
            again = Fake()
            self.assertEqual(json.dumps(ext, sort_keys=True, default=str), json.dumps(run_extension(Path(tmp), again), sort_keys=True, default=str))
            self.assertEqual(again.calls, 0)
            grid = extension.aggregate_grid([main], [ext], cfg)
        self.assertEqual(set(grid["summary"]), set(cfg["student_methods"]) | set(extension.METHODS))
        self.assertEqual(len(grid["contrasts"]), len(extension.CONTRASTS))

    def test_requires_frozen_primary_and_matching_gad_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "frozen E19"):
                run_extension(Path(tmp), Fake())
            run_replicate(Path(tmp), 0, Fake())
            bad = Fake()
            bad.shift_gad_noise = True
            with self.assertRaisesRegex(ValueError, "share initial noise"):
                run_extension(Path(tmp), bad)

    def test_gad_unet_uses_the_tdm_trained_model(self) -> None:
        self.assertEqual(core.MODEL_OF["gad_unet"], "tdm_unet")
        self.assertNotIn("gad_unet", core.TRAINED)


class CoreTests(unittest.TestCase):
    def test_config_seeds_match_e14_and_methods(self) -> None:
        old = Path.cwd()
        try:
            os.chdir(REPO)
            cfg, e14 = core.config(), formal.config()
        finally:
            os.chdir(old)
        self.assertEqual(cfg["replicates"], e14["replicates"])
        self.assertEqual(cfg["noise_per_train_row"] * cfg["train_rows"], 4096)

    def test_plan_split_is_by_row_and_deterministic(self) -> None:
        cfg = small_config()
        items = core.plan(data(), cfg["replicates"][0], cfg)
        val = {r["image_id"] for s, r, _, _ in items if s == "validation"}
        train = {r["image_id"] for s, r, _, _ in items if s == "train"}
        self.assertEqual(val, {0, 3})
        self.assertFalse(val & train)
        self.assertEqual(len({seed for _, _, _, seed in items}), len(items))
        self.assertEqual(items, core.plan(data(), cfg["replicates"][0], cfg))

    def test_features_box_attention_and_ablation(self) -> None:
        stats = dict(state=2.0, delta=0.5, response=1.0, attention=0.1)
        s, d, a = np.ones((4, 64, 64), np.float32), np.ones((4, 64, 64), np.float32), np.full((64, 64), 0.2, np.float32)
        row = rows(1, 0)[0]
        x = core.features(s, d, a, row, stats, True)
        self.assertEqual(x.shape, (10, 64, 64))
        self.assertAlmostEqual(float(x[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(x[4, 0, 0]), 2.0)
        self.assertAlmostEqual(float(x[8].sum()), 200 * 256 / 64, places=3)
        self.assertAlmostEqual(float(x[9, 0, 0]), 2.0, places=5)
        y = core.features(s, d, a, row, stats, False)
        self.assertFalse(y[8:].any())
        np.testing.assert_array_equal(x[:8], y[:8])

    def test_fit_metrics(self) -> None:
        t = np.ones((4, 2, 2))
        m = core.fit_metrics([t, 0.5 * t, np.zeros_like(t)], [t, t, t])
        self.assertAlmostEqual(m["relative_mse"], (0 + 0.25 + 1) / 3)
        self.assertAlmostEqual(m["norm_ratio"], 0.5)

    def test_training_resume_matches_uninterrupted_and_picks_best(self) -> None:
        cfg = small_config()
        tcfg = core.train_config(cfg, 0, True)
        g = torch.Generator().manual_seed(1)
        x, y = torch.randn(8, 10, 16, 16, generator=g), torch.randn(8, 4, 16, 16, generator=g)
        with tempfile.TemporaryDirectory() as tmp:
            full = core.train(Artifacts(Path(tmp) / "a", dict(u=1)), tcfg, x, y, x[:4], y[:4], "cpu", lambda: False)
            calls = iter([False, True])
            with self.assertRaises(InterruptedError):
                core.train(Artifacts(Path(tmp) / "b", dict(u=1)), tcfg, x, y, x[:4], y[:4], "cpu", lambda: next(calls, True))
            resumed = core.train(Artifacts(Path(tmp) / "b", dict(u=1)), tcfg, x, y, x[:4], y[:4], "cpu", lambda: False)
        self.assertEqual(full["history"], resumed["history"])
        self.assertEqual(full["epoch"], min(full["history"], key=lambda h: h["validation_mse"])["epoch"])
        for k in full["model"]:
            torch.testing.assert_close(full["model"][k], resumed["model"][k])

    def test_end_to_end_resume_and_fit_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = run_replicate(Path(tmp), 0, Fake())
            self.assertEqual(first["status"], "replicate_completed")
            for m in small_config()["student_methods"]:
                self.assertTrue(first["methods"][m]["complete"], m)
            self.assertEqual(set(first["fit"]["development"]), {"scalar", "identity", "tdm_unet", "tdm_unet_no_layout"})
            self.assertEqual(first["pair_counts"], dict(train=8, validation=4, development=3))
            again = Fake()
            second = run_replicate(Path(tmp), 0, again)
            self.assertEqual(again.calls, 0)
            self.assertEqual(json.dumps(first, sort_keys=True, default=str), json.dumps(second, sort_keys=True, default=str))

    def test_development_must_reproduce_e14(self) -> None:
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            dev, teacher = e14_sources(Path(tmp), 0, cfg)
            key = next(iter(dev))
            dev[key] = dict(dev[key], response=dev[key]["response"] + 1.0)
            with self.assertRaisesRegex(ValueError, "differs from E14"):
                core.execute_replicate(Path(tmp) / "e19", cfg, 0, data(), dict(unit="t"), Fake(), evaluate, secondary, "cpu", lambda: False, dev, teacher, 2.9)

    def test_decision_rule(self) -> None:
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            reports = [run_replicate(Path(tmp) / str(i), i, Fake(), cfg) for i in range(3)]
        self.assertEqual(core.decide(reports[:2], cfg)["outcome"], "incomplete")
        result = core.decide(reports, cfg)
        self.assertEqual(set(result["comparisons"]), {"unet_vs_scalar", "unet_vs_gad", "unet_vs_no_layout"})
        forced = copy.deepcopy(reports)
        for r in forced:
            r["methods"]["tdm_unet"]["per_seed"][0]["per_image_iou"] = [1.0] * 3
            r["methods"]["tdm_scalar"]["per_seed"][0]["per_image_iou"] = [0.0] * 3
        self.assertTrue(core.decide(forced, cfg)["gates"]["above_scalar"])

    def test_approval_and_launcher(self) -> None:
        old = Path.cwd()
        try:
            os.chdir(REPO)
            if not (REPO / core.UNIT / "approval.json").exists():
                with self.assertRaises(PermissionError):
                    e19_run.check_approval(0, core.config())
        finally:
            os.chdir(old)
        env = {k: v for k, v in os.environ.items() if not k.startswith("E19_") and k != "GRMD_REPO"}
        out = subprocess.run(["bash", str(REPO / "scripts/active/run_e19_scc.sh")], env=env, capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        text = (REPO / "scripts/active/run_e19_scc.sh").read_text()
        for needle in ("-m bea", "h_rt=03:00:00", "gpus=1", 'HF_HOME="$E19_HF_HOME"', "response_unet.run"):
            self.assertIn(needle, text)
        ext = (REPO / "scripts/active/run_e19_extension_scc.sh").read_text()
        for needle in ("-m bea", "h_rt=01:00:00", "-- extend --replicate"):
            self.assertIn(needle, ext)


if __name__ == "__main__":
    unittest.main()
