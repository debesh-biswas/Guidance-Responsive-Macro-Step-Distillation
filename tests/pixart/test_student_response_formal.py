"""E14 orchestration on CPU fakes: no pretrained models, GPUs or downloads."""

from __future__ import annotations
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np

from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.student_response import formal, formal_run

REPO = Path(__file__).resolve().parents[2]


def small_config() -> dict[str, Any]:
    cfg = json.loads((REPO / formal.UNIT / "config.json").read_text())
    cfg.update(epochs=2, channels=8, blocks=1, batch=2)
    return cfg


def rows(n: int, offset: int) -> list[dict[str, Any]]:
    return [
        dict(image_id=offset + i, caption_id=10 * (offset + i), prompt=f"p{i}", category="dog", box=[0, 0, 10, 10])
        for i in range(n)
    ]


def noise(seed: int) -> np.ndarray:
    return np.random.default_rng(seed % 2**32).standard_normal((4, 4, 4)).astype(np.float32)


class FakeBackend:
    """Deterministic in the seed, like the real backend's fixed-noise forwards."""

    def __init__(self, fail: tuple[str, int] | None = None) -> None:
        self.fail = fail
        self.calls = 0

    def collect_student(self, row: dict[str, Any], seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        z = noise(seed)
        state = 0.5 * z
        delta = 0.1 * np.tanh(z)
        response = 0.3 * delta + 0.01 * z
        values = dict(
            state=state,
            delta=delta,
            unguided=state * 0.9,
            guided=state * 0.9 + response,
            response=response,
            student449=state * 0.8,
            student_clean=state * 0.7,
        )
        return values, dict(initial_noise_sha256=hashlib.sha256(z.tobytes()).hexdigest())

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        self.calls += 1
        if self.fail == (method, row["image_id"]):
            raise AlgorithmFailure("injected")
        z = noise(seed)
        state = 0.5 * z
        delta = 0.1 * np.tanh(z)
        live = dict(state=state, delta=delta)
        if method == "gad_box_nudge":
            final = state + delta
        else:
            live["correction"] = correct(method, state, delta, pair)
            final = state * 0.8 + live["correction"]
        return self.image(final), self.meta(z, final), live

    def control(self, row: dict[str, Any], seed: int, guided: bool, trace: bool) -> Any:
        z = noise(seed)
        meta = self.meta(z, z)
        if trace:
            meta["_trace"] = dict(delta_674=z)
        return self.image(z + (0.2 if guided else 0.0)), meta

    @staticmethod
    def image(x: np.ndarray) -> np.ndarray:
        level = np.clip((x[:3] + 2) * 60, 0, 255).astype(np.uint8)
        return np.repeat(np.repeat(level.transpose(1, 2, 0), 2, 0), 2, 1)

    @staticmethod
    def meta(z: np.ndarray, final: np.ndarray) -> dict[str, Any]:
        return dict(
            valid=True,
            initial_noise_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
            end_to_end_seconds=0.01,
            retrieval_seconds=0.0,
            denoise_seconds=0.01,
            decode_seconds=0.0,
            trace_overhead_seconds=0.0,
            _latent=final.astype(np.float32),
        )

    def validate_frozen(self) -> None:
        pass


def evaluate(image: np.ndarray, row: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    m = float(image.mean()) / 255
    iou = min(1.0, m)
    score = dict(
        csr=bool(iou >= 0.5),
        clip=0.2 + 0.1 * m,
        max_target_iou=iou,
        placement_iou_030=bool(iou >= 0.3),
        placement_center=bool(iou >= 0.25),
    )
    return score, np.asarray([m, m**2, np.sin(m), 1 - m], dtype=np.float32) + row["image_id"] * 1e-3


def secondary(image: np.ndarray, row: dict[str, Any]) -> float:
    return 0.25


def run_replicate(root: Path, backend: FakeBackend, stop: Any = lambda: False) -> dict[str, Any]:
    cfg = small_config()
    data = dict(train=rows(6, 0), development=rows(4, 100))
    return formal.execute_replicate(root, cfg, 0, data, dict(unit="E14-test"), backend, evaluate, secondary, "cpu", stop)


class FormalTests(unittest.TestCase):
    def test_config_names_and_response_methods(self) -> None:
        old = Path.cwd()
        try:
            os.chdir(REPO)
            cfg = formal.config()
        finally:
            os.chdir(old)
        self.assertEqual(len(cfg["student_methods"]), 6)
        self.assertFalse(any(m.endswith("guided") for m in cfg["student_methods"]))
        self.assertEqual(cfg["response_methods"], cfg["student_methods"][:5])
        self.assertEqual([r["student_seed"] for r in cfg["replicates"]], [9601, 9613, 9623])

    def test_replicate_completes_with_all_reported_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_replicate(Path(tmp), FakeBackend())
            self.assertEqual(report["status"], "replicate_completed")
            self.assertEqual(report["pair_counts"], dict(train=6, development=4))
            self.assertEqual(len(report["training_history"]), 2)
            for method in small_config()["student_methods"]:
                record = report["methods"][method]["per_seed"][0]
                self.assertTrue(report["methods"][method]["complete"])
                self.assertEqual(set(record["iou_cutoffs"]), {"iou_0.50", "iou_0.30", "iou_0.20", "iou_0.15"})
                for field in ("csr", "placement_center", "clip", "fid_teacher_reference", "kid_teacher_reference", "generation_seconds_mean"):
                    self.assertIsNotNone(record[field], field)
                if method in small_config()["response_methods"]:
                    self.assertEqual(record["response_mse"]["count"], 4)
            oracle = report["methods"]["tdm_transport_oracle"]["per_seed"][0]["response_mse"]["mean"]
            self.assertEqual(oracle, 0.0)
            self.assertIn("original", report["teacher"])

    def test_interrupted_replicate_resumes_to_identical_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            full = run_replicate(Path(tmp) / "full", FakeBackend())
            backend = FakeBackend()
            budget = dict(calls=0)

            def stop() -> bool:
                budget["calls"] += 1
                return budget["calls"] > 40

            with self.assertRaises(BaseException) as raised:
                run_replicate(Path(tmp) / "resumed", backend, stop)
            self.assertIn(type(raised.exception).__name__, ("InterruptedError", "GracefulStop"))
            resumed = run_replicate(Path(tmp) / "resumed", FakeBackend())

            def strip(r: dict[str, Any]) -> dict[str, Any]:
                r = copy.deepcopy(r)
                for m in r["methods"].values():
                    for s in m["per_seed"]:
                        s.pop("timing", None)
                        s.pop("generation_seconds_mean", None)
                    m["statistics"].pop("generation_seconds_mean", None)
                for m in r["teacher"].values():
                    for s in m["per_seed"]:
                        s.pop("timing", None)
                return r

            self.assertEqual(strip(full)["methods"].keys(), strip(resumed)["methods"].keys())
            for name in full["methods"]:
                a = strip(full)["methods"][name]["per_seed"][0]
                b = strip(resumed)["methods"][name]["per_seed"][0]
                self.assertEqual(a["csr"], b["csr"], name)
                self.assertEqual(a.get("response_mse"), b.get("response_mse"), name)
            self.assertEqual(full["training_history"], resumed["training_history"])

    def test_single_image_failure_is_isolated_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_replicate(Path(tmp), FakeBackend(fail=("tdm_learned", 101)))
            learned = report["methods"]["tdm_learned"]
            self.assertFalse(learned["complete"])
            self.assertEqual(learned["per_seed"][0]["failures"], 1)
            self.assertEqual(learned["per_seed"][0]["requested"], 4)
            self.assertTrue(report["methods"]["tdm_scalar"]["complete"])
            cfg = small_config()
            self.assertEqual(formal.decide([report] * 3, cfg)["outcome"], "incomplete")

    def test_decision_rule(self) -> None:
        cfg = small_config()

        def report(csr: dict[str, float], mse: dict[str, float], clip: float = 0.3, kid: float = 0.0) -> dict[str, Any]:
            methods = {}
            for m in cfg["student_methods"]:
                record = dict(
                    csr=csr.get(m, 0.2),
                    placement_iou_030=0.5,
                    placement_center=0.5,
                    clip=clip,
                    kid_excess=kid,
                    fid_teacher_reference=1.0,
                    kid_teacher_reference=0.01,
                    generation_seconds_mean=0.2,
                    iou_cutoffs={f"iou_{c:.2f}": dict(rate=0.4) for c in cfg["iou_cutoffs"]},
                )
                if m in cfg["response_methods"]:
                    record["response_mse"] = dict(mean=mse.get(m, 0.1))
                methods[m] = dict(complete=True, per_seed=[record])
            return dict(
                status="replicate_completed",
                methods=methods,
                teacher=dict(original=dict(per_seed=[dict(clip=0.3)])),
            )

        good = report(dict(tdm_learned=0.5, tdm_scalar=0.3, tdm_transport_oracle=0.6, tdm_plain=0.2), dict(tdm_learned=0.05, tdm_scalar=0.07))
        self.assertEqual(formal.decide([good] * 3, cfg)["outcome"], "positive_exploratory_signal")
        worse = report(dict(tdm_learned=0.2, tdm_scalar=0.3, tdm_transport_oracle=0.6, tdm_plain=0.2), dict(tdm_learned=0.14, tdm_scalar=0.07))
        decided = formal.decide([worse] * 3, cfg)
        self.assertEqual(decided["outcome"], "negative")
        self.assertFalse(decided["gates"]["mse_below_scalar"])
        flat = report(dict(tdm_learned=0.2, tdm_scalar=0.3, tdm_transport_oracle=0.2, tdm_plain=0.2), {})
        self.assertEqual(formal.decide([flat] * 3, cfg)["outcome"], "negative_no_demonstrated_headroom")
        low_clip = report(dict(tdm_learned=0.5, tdm_scalar=0.3), dict(tdm_learned=0.05, tdm_scalar=0.07), clip=0.2)
        low_clip["teacher"]["original"]["per_seed"][0]["clip"] = 0.3
        self.assertFalse(formal.decide([low_clip] * 3, cfg)["gates"]["clip_quality"])
        high_kid = report(dict(tdm_learned=0.5, tdm_scalar=0.3), dict(tdm_learned=0.05, tdm_scalar=0.07), kid=0.01)
        self.assertFalse(formal.decide([high_kid] * 3, cfg)["gates"]["kid_quality"])
        self.assertEqual(formal.decide([good] * 2, cfg)["outcome"], "incomplete")

    def test_admission_and_approval(self) -> None:
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                root = Path("results/E14-student-response-training/replicate-0")
                root.mkdir(parents=True)
                first = formal_run.admit(root, "111", "abc")
                self.assertEqual(formal_run.admit(root, "111", "abc"), first)
                with self.assertRaises(PermissionError):
                    formal_run.admit(root, "222", "abc")
                with self.assertRaises(PermissionError):
                    formal_run.admit(root, "111", "changed")
                unit = Path(formal.UNIT)
                unit.mkdir(parents=True)
                cfg = small_config()
                with self.assertRaises(PermissionError):
                    formal_run.check_approval(0, cfg)
                approval = dict(status="approved_formal_e14", replicates=[0, 1, 2], walltime_seconds=5400, maximum_jobs=3)
                (unit / "approval.json").write_text(json.dumps(approval))
                self.assertEqual(formal_run.check_approval(2, cfg)["status"], "approved_formal_e14")
                for bad in (dict(status="pending"), dict(replicates=[0]), dict(walltime_seconds=7200), dict(maximum_jobs=4)):
                    (unit / "approval.json").write_text(json.dumps(dict(approval, **bad)))
                    with self.assertRaises(PermissionError):
                        formal_run.check_approval(1, cfg)
            finally:
                os.chdir(old)

    def test_budget_is_generated_from_measurements(self) -> None:
        sys.path.insert(0, str(REPO / "scripts" / "active"))
        try:
            import e14_budget
        finally:
            sys.path.pop(0)
        pilot = dict(
            timing=dict(collection_seconds=12.0, uninterrupted_training_seconds=1.6, render_seconds=4.0, model_setup_seconds=60.0),
            pair_count=12,
            train_count=8,
            images=[None] * 20,
            peak_allocated=1,
        )
        stat = dict(statistics=dict(generation_seconds_mean=dict(mean=1.0)))
        teacher = dict(methods=dict(original=dict(stat, per_seed=[dict(timing=dict(evaluation_seconds=dict(remaining_mean=0.1)))]), original_guided=stat, reference=stat))
        cfg = small_config()
        value = e14_budget.budget(pilot, teacher, cfg)
        phases = value["per_replicate_expected_seconds"]
        self.assertAlmostEqual(phases["pairs"], (cfg["train_rows"] + cfg["development_rows"]) * 1.0)
        self.assertAlmostEqual(phases["teacher_references"], cfg["development_rows"] * 3.0)
        self.assertAlmostEqual(value["ceiling_gpu_hours"], 3 * cfg["walltime_seconds"] / 3600)
        self.assertEqual(value["status"], "generated_budget_requires_user_approval")

    def test_launcher_restores_job_local_cache(self) -> None:
        script = REPO / "scripts/active/run_e14_scc.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / ".venv-t2i/bin/python"
            binary.parent.mkdir(parents=True)
            binary.write_text(
                f'#!{sys.executable}\nimport os,json,sys\nfrom pathlib import Path\nPath("captured.json").write_text(json.dumps(dict(env={{k:os.environ.get(k) for k in ("HF_HOME","HF_HUB_CACHE")}},argv=sys.argv[1:])))\n'
            )
            binary.chmod(0o755)
            expected = str(root / "new-cache")
            env = dict(
                os.environ,
                GRMD_REPO=str(root),
                HF_HOME="/old/profile/cache",
                HF_HUB_CACHE="/old/profile/cache",
                E14_HF_HOME=expected,
                E14_COMMIT="fixture",
                E14_REPLICATE="1",
                E14_PROJECT="cs599bg",
                E14_APPROVED="1",
            )
            subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
            value = json.loads((root / "captured.json").read_text())
            self.assertEqual(value["env"]["HF_HOME"], expected)
            self.assertEqual(value["env"]["HF_HUB_CACHE"], expected + "/hub")
            self.assertIn("--replicate", value["argv"])
            self.assertEqual(value["argv"][value["argv"].index("--replicate") + 1], "1")


if __name__ == "__main__":
    unittest.main()
