"""E20: GAD-trained response U-Net, end to end on CPU fakes."""

from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np
from guidance_benchmark.pixart.response_unet import gad_trained
from tests.pixart.test_response_unet import Fake, data, e14_sources, run_extension, run_replicate, small_config


def run_e20(base: Path, backend: Fake) -> dict[str, Any]:
    cfg = small_config()
    _, teacher = e14_sources(base, 0, cfg)
    return gad_trained.execute(
        base / "e20", cfg, 0, data(), dict(unit="E20-test", replicate=0), backend, *_eval(), "cpu", lambda: False,
        base / "e19", dict(unit="E19-test", replicate=0), base / "ext", dict(unit="E19-extension-test"), teacher,
    )


def _eval() -> tuple[Any, Any]:
    from tests.pixart.test_student_response_formal import evaluate, secondary

    return evaluate, secondary


class GadPairsBackend(Fake):
    """Records which collector was used."""

    gad_calls = 0

    def collect_gad_pair(self, row: dict[str, Any], seed: int) -> Any:
        self.gad_calls += 1
        return super().collect_gad_pair(row, seed)

    def collect_pair(self, row: dict[str, Any], seed: int) -> Any:
        if self.gad_calls == 0 and getattr(self, "e20", False):
            raise AssertionError("E20 must collect GAD pairs")
        return super().collect_pair(row, seed)


class E20Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        run_replicate(self.base, 0, Fake())
        run_extension(self.base, Fake())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_end_to_end_resume_and_gad_pairs(self) -> None:
        backend = GadPairsBackend()
        backend.e20 = True
        result = run_e20(self.base, backend)
        self.assertEqual(result["status"], "replicate_completed")
        for m in gad_trained.METHODS:
            self.assertTrue(result["methods"][m]["complete"], m)
        self.assertGreater(backend.gad_calls, 0)
        self.assertEqual(result["development_pairs_checked"], len(data()["development"]))
        self.assertTrue(np.isfinite(result["gad_alpha"]))
        again = Fake()
        self.assertEqual(json.dumps(result, sort_keys=True, default=str), json.dumps(run_e20(self.base, again), sort_keys=True, default=str))
        self.assertEqual(again.calls, 0)

    def test_dev_pairs_must_match_e19_extension(self) -> None:
        from guidance_benchmark.pixart.response.storage import Artifacts

        store = Artifacts(self.base / "ext" / "gad_pairs", dict(unit="E19-extension-test"))
        row = data()["development"][0]
        value = dict(store.read(f"development/{row['image_id']}", "npz"))
        value["state"] = value["state"] + 1.0
        store.write(f"development/{row['image_id']}", "npz", value)
        with self.assertRaises(Exception):
            run_e20(self.base, Fake())

    def test_decide_gates_and_incomplete(self) -> None:
        cfg = small_config()
        report = run_e20(self.base, Fake())
        reports = [copy.deepcopy(report) for _ in cfg["replicates"]]
        self.assertEqual(gad_trained.decide(reports[:2], cfg)["outcome"], "incomplete")
        result = gad_trained.decide(reports, cfg)
        self.assertEqual(set(result["gates"]), {"complete", "above_gad_nudge", "clip_quality", "kid_quality"})
        self.assertEqual(set(result["secondary"]), {f"{a}-{b}" for a, b in gad_trained.CONTRASTS})
        forced = copy.deepcopy(reports)
        n = len(data()["development"])
        for r in forced:
            r["methods"]["gad_unet_own"]["per_seed"][0]["per_image_iou"] = [1.0] * n
            r["methods"]["gad_box_nudge"]["per_seed"][0]["per_image_iou"] = [0.0] * n
        self.assertTrue(gad_trained.decide(forced, cfg)["gates"]["above_gad_nudge"])

    def test_corrector_routes_each_unet_to_its_own_statistics(self) -> None:
        calls = []
        from guidance_benchmark.pixart.response_unet import core

        original = core.predict
        core.predict = lambda model, *a: calls.append((model, a[4])) or np.zeros((4, 64, 64), np.float32)
        try:
            correct = gad_trained.make_corrector(2.0, "own", {"s": 1}, "transfer", {"s": 2}, "cpu")
            z = np.ones((4, 64, 64), np.float32)
            correct("gad_unet_own", z, z, {}, row={}, attention=z[0])
            correct("gad_unet_transfer", z, z, {}, row={}, attention=z[0])
            self.assertEqual(calls, [("own", {"s": 1}), ("transfer", {"s": 2})])
            self.assertTrue(np.allclose(correct("gad_scalar_own", z, z, {}), 2.0))
            self.assertFalse(correct("gad_plain", z, z, {}).any())
            with self.assertRaises(ValueError):
                correct("tdm_unet", z, z, {}, row={}, attention=z[0])
        finally:
            core.predict = original



class RunnerTests(unittest.TestCase):
    def test_run_flags_are_never_reassigned(self) -> None:
        """Regression: E20 job 8547553 failed because `run`'s flag was shadowed by a local."""
        import ast
        import inspect
        from guidance_benchmark.pixart.response_unet import run as runner

        fn = ast.parse(inspect.getsource(runner.run)).body[0]
        params = {a.arg for a in fn.args.args}
        assigned = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
        self.assertEqual(params & assigned, set())


if __name__ == "__main__":
    unittest.main()
