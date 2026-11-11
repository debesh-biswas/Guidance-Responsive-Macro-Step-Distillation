"""E21: teacher-free response inputs, end to end on CPU fakes."""

from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import teacher_free
from guidance_benchmark.pixart.response_unet.backend import LayoutBackend
from tests.pixart.test_response_unet import Fake, big, data, e14_sources, run_replicate, small_config
from tests.pixart.test_student_response_formal import evaluate, noise, secondary


class FreeFake(Fake):
    inputs = 0

    def student_inputs(self, row: dict[str, Any], state: np.ndarray) -> dict[str, np.ndarray]:
        self.inputs += 1
        z = noise(int(row["image_id"]) + 3)
        return dict(attention=np.abs(big(z)[0]), delta=big(0.05 * z))

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        return super().run_method(row, seed, "tdm_box_nudge" if method == "tdm_student_box_nudge" else method, correct, pair)


def run_e21(base: Path, backend: Fake) -> dict[str, Any]:
    cfg = small_config()
    _, teacher = e14_sources(base, 0, cfg)
    return teacher_free.execute(
        base / "e21", cfg, 0, data(), dict(unit="E21-test", replicate=0), backend, evaluate, secondary, "cpu", lambda: False,
        base / "e19", dict(unit="E19-test", replicate=0), teacher,
    )


class E21Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        run_replicate(self.base, 0, Fake())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_end_to_end_resume_and_e19_methods_read_only(self) -> None:
        backend = FreeFake()
        result = run_e21(self.base, backend)
        self.assertEqual(result["status"], "replicate_completed")
        for m in (*teacher_free.LIVE, *teacher_free.E19_METHODS):
            self.assertTrue(result["methods"][m]["complete"], m)
        self.assertEqual(backend.inputs, sum(result["pair_counts"].values()))
        again = FreeFake()
        self.assertEqual(json.dumps(result, sort_keys=True, default=str), json.dumps(run_e21(self.base, again), sort_keys=True, default=str))
        self.assertEqual((again.inputs, again.calls), (0, 0))

    def test_variant_inputs(self) -> None:
        p = dict(delta=np.ones(3), student_delta=2 * np.ones(3), attention="teacher", student_attention="student")
        got = {m: teacher_free.variant_pairs([p], m)[0] for m in teacher_free.VARIANTS}
        self.assertTrue(all(q["attention"] == "student" for q in got.values()))
        self.assertEqual(got["tdm_unet_student_attn"]["delta"][0], 1)
        self.assertEqual(got["tdm_unet_student_nudge"]["delta"][0], 2)
        self.assertFalse(got["tdm_unet_no_nudge"]["delta"].any())

    def test_decide_two_primaries(self) -> None:
        cfg = small_config()
        reports = [copy.deepcopy(run_e21(self.base, FreeFake())) for _ in cfg["replicates"]]
        self.assertEqual(teacher_free.decide(reports[:2], cfg)["outcome"], "incomplete")
        n = len(data()["development"])
        for r in reports:
            r["methods"]["tdm_unet_student_nudge"]["per_seed"][0]["per_image_iou"] = [1.0] * n
            r["methods"]["tdm_scalar"]["per_seed"][0]["per_image_iou"] = [0.0] * n
        result = teacher_free.decide(reports, cfg)
        self.assertEqual(set(result["outcomes"]), set(teacher_free.PRIMARY))
        self.assertTrue(result["outcomes"]["tdm_unet_student_nudge"]["gates"]["above_scalar"])
        self.assertFalse(result["outcomes"]["tdm_unet_no_nudge"]["gates"]["above_scalar"])


class RoutingTests(unittest.TestCase):
    """The student replaces the teacher only for the methods that ask for it."""

    def backend(self) -> teacher_free.StudentInputs:
        b = object.__new__(teacher_free.StudentInputs)
        b.model, b.student = "teacher", "student"
        return b

    def test_attention_and_nudge_sources(self) -> None:
        b = self.backend()
        with mock.patch.object(LayoutBackend, "attention_map", lambda self, row, s: self.model), \
             mock.patch.object(LayoutBackend, "first_nudge", lambda self, row, s: "teacher_nudge"), \
             mock.patch.object(teacher_free.StudentInputs, "student_nudge", lambda self, row, s: "student_nudge"):
            seen = {}

            def parent(self: Any, row: Any, seed: Any, method: str, correct: Any, pair: Any) -> Any:
                seen[method] = (self.attention_map(row, None), self.first_nudge(row, torch.zeros(2)))

            with mock.patch.object(LayoutBackend, "run_method", parent):
                for m in teacher_free.LIVE:
                    b.run_method({}, 0, m, None, {})
        self.assertEqual(seen["tdm_unet_student_attn"], ("student", "teacher_nudge"))
        self.assertEqual(seen["tdm_unet_student_nudge"], ("student", "student_nudge"))
        self.assertFalse(seen["tdm_unet_no_nudge"][1].any())
        self.assertEqual(seen["tdm_box_nudge"], ("student", "student_nudge"))  # tdm_student_box_nudge
        self.assertEqual((b.model, b.sources), ("teacher", ("teacher", "teacher")))


if __name__ == "__main__":
    unittest.main()
