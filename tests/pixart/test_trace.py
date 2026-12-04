"""A16: frame sequences recorded for each student method (fake backend, no GPU)."""

from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response_unet import pushnet, trace


def fake_backend() -> Any:
    from types import SimpleNamespace

    ab = torch.linspace(0.9999, 0.0001, 1000).flip(0).clamp(1e-4, 0.9999)
    M = torch.zeros((1, 1, 64, 64))
    M[..., :16, :16] = 1.0
    b = SimpleNamespace(replicate=0, student="S", text={("p", "c"): {}})
    b.noise = lambda seed: torch.ones((1, 4, 64, 64), dtype=torch.float16)
    b.coefficients = lambda device: (ab.sqrt(), (1 - ab).sqrt())
    b.forward = lambda row, x, t, e, model=None: (torch.zeros_like(x), None)
    b.grad = lambda row, x, t, model: (None, torch.ones_like(x, dtype=torch.float32))
    b.student_step = lambda row, x, t, model, count: x
    b.inputs674 = lambda row, z: dict(x674=z.float(), M=M)
    b.push_model = lambda root, name, kind: ("NET", {})
    b.decode = lambda latent: np.zeros((8, 8, 3), np.uint8)
    return b


class TraceTests(unittest.TestCase):
    def frames(self, mode: str) -> list[dict[str, Any]]:
        orig = pushnet.predict
        pushnet.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 64, 64), 0.5) * inp["M"]
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = trace.Recorder(Path(d), lambda x: np.zeros((8, 8, 3), np.uint8))
                trace.student_trace(fake_backend(), dict(prompt="p", category="c"), 0, rec, mode)
                self.assertEqual(len(list(Path(d).glob("*.png"))), len(rec.frames))
                return rec.frames
        finally:
            pushnet.predict = orig

    def test_unguided_and_self(self) -> None:
        self.assertEqual([f["kind"] for f in self.frames("unguided")], ["before"] * 4 + ["final"])
        kinds = [f["kind"] for f in self.frames("self")]
        self.assertEqual(kinds.count("full"), 6)  # 2 full-strength nudges at 899, 674, 449
        self.assertEqual(kinds[-2:], ["before", "final"])  # no nudge before the last step

    def test_ours_sequence_and_fence(self) -> None:
        fr = self.frames("ours")
        self.assertEqual([f["kind"] for f in fr], ["before", "half", "half", "step", "region", "push",
                                                  "half_fenced", "step", "half_fenced", "step", "final"])
        push = next(f for f in fr if f["kind"] == "push")
        ch = np.array(push["change"])
        self.assertGreater(ch[:8, :8].min(), 0)  # changed inside the region
        self.assertEqual(float(ch[16:, 16:].max()), 0.0)  # untouched outside it
        fenced = [np.array(f["change"]) for f in fr if f["kind"] == "half_fenced"]
        self.assertTrue(all(float(c[16:, 16:].max()) == 0.0 for c in fenced))
        half = [np.array(f["change"]) for f in fr if f["kind"] == "half"]
        self.assertTrue(all(float(c[16:, 16:].min()) > 0 for c in half))  # first nudges touch the whole image

    def test_matched_teacher_sequence_and_fence(self) -> None:
        from types import SimpleNamespace
        from guidance_benchmark.pixart.layout import guidance
        from guidance_benchmark.pixart.response_unet import anchored

        ab = torch.linspace(0.9999, 0.0001, 1000).flip(0).clamp(1e-4, 0.9999)
        sched = SimpleNamespace(alphas_cumprod=ab, add_noise=lambda c, e, t: c)
        be = SimpleNamespace(scheduler=sched, noise=lambda seed: torch.ones((1, 4, 64, 64), dtype=torch.float16),
                             functions=lambda row: (lambda x, t: torch.zeros_like(x), None, None, None),
                             attention_map=lambda row, x: np.zeros((64, 64)))
        region = np.zeros((64, 64), np.float32)
        region[:16, :16] = 1.0
        saved = guidance.nudge, guidance.box_mask, anchored.edit_region
        guidance.nudge = lambda x, f, eta: (x + 1, {"backwards": 1})
        guidance.box_mask = lambda box, grid: torch.zeros(grid * grid)
        anchored.edit_region = lambda att, box: region
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = trace.Recorder(Path(d), lambda x: np.zeros((8, 8, 3), np.uint8))
                trace.matched_teacher_trace(be, dict(box_xyxy_512=[0, 0, 1, 1]), 0, rec)
        finally:
            guidance.nudge, guidance.box_mask, anchored.edit_region = saved
        kinds = [f["kind"] for f in rec.frames]
        self.assertEqual(kinds[:4], ["before", "half", "half", "nudge"])  # 2 half nudges then window-0 nudge at 899
        self.assertEqual(kinds.count("nudge"), 5)
        self.assertEqual(kinds.count("region"), 1)
        self.assertEqual(kinds.count("half_fenced"), 4)  # 2 at 674, 2 at 449
        self.assertEqual(kinds.count("step"), 20)
        fenced = [np.array(f["change"]) for f in rec.frames if f["kind"] == "half_fenced"]
        self.assertTrue(all(float(c[16:, 16:].max()) == 0.0 and c[:8, :8].min() > 0 for c in fenced))
        whole = [np.array(f["change"]) for f in rec.frames if f["kind"] in ("half", "nudge")]
        self.assertTrue(all(float(c.min()) > 0 for c in whole))  # unfenced nudges touch the whole image

    def test_fenced_teacher_sequence_and_fence(self) -> None:
        from types import SimpleNamespace
        from guidance_benchmark.pixart.layout import guidance
        from guidance_benchmark.pixart.response_unet import anchored

        ab = torch.linspace(0.9999, 0.0001, 1000).flip(0).clamp(1e-4, 0.9999)
        sched = SimpleNamespace(alphas_cumprod=ab, add_noise=lambda c, e, t: c)
        be = SimpleNamespace(scheduler=sched, noise=lambda seed: torch.ones((1, 4, 64, 64), dtype=torch.float16),
                             functions=lambda row: (lambda x, t: torch.zeros_like(x), None, None, None),
                             attention_map=lambda row, x: np.zeros((64, 64)))
        region = np.zeros((64, 64), np.float32)
        region[:16, :16] = 1.0
        saved = guidance.nudge, guidance.box_mask, anchored.edit_region
        guidance.nudge = lambda x, f, eta: (x + 1, {"backwards": 1})
        guidance.box_mask = lambda box, grid: torch.zeros(grid * grid)
        anchored.edit_region = lambda att, box: region
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = trace.Recorder(Path(d), lambda x: np.zeros((8, 8, 3), np.uint8))
                trace.matched_teacher_trace(be, dict(box_xyxy_512=[0, 0, 1, 1]), 0, rec, fence_all=True)
        finally:
            guidance.nudge, guidance.box_mask, anchored.edit_region = saved
        kinds = [f["kind"] for f in rec.frames]
        self.assertEqual(kinds[:5], ["before", "half", "half", "region", "nudge_fenced"])  # region drawn at 899, before window 0
        self.assertEqual(kinds.count("nudge_fenced"), 5)
        self.assertEqual(kinds.count("nudge"), 0)
        self.assertEqual(kinds.count("region"), 1)
        self.assertEqual(kinds.count("half_fenced"), 4)
        self.assertEqual(kinds.count("step"), 20)
        fenced = [np.array(f["change"]) for f in rec.frames if f["kind"] in ("nudge_fenced", "half_fenced")]
        self.assertTrue(all(float(c[16:, 16:].max()) == 0.0 and c[:8, :8].min() > 0 for c in fenced))

    def test_guided_teacher_uses_table_setting(self) -> None:
        from guidance_benchmark.pixart.layout.protocol import arm_named

        arm = arm_named(trace.TABLE_ARM)
        self.assertEqual(arm.times, (674, 629, 584, 539, 494))
        self.assertAlmostEqual(arm.local_strength, 0.06)

    def test_hooked_trace_records_generator_frames(self) -> None:
        from guidance_benchmark.pixart.response_unet import pusheval
        b = object.__new__(pusheval.PushEvalBackend)
        M = torch.zeros((1, 1, 64, 64))
        M[..., :32, :] = 1.0
        b.replicate, b.student, b.models = 0, "S", {}
        b.text = {("p", "c"): {}}
        b.noise = lambda seed: torch.zeros((1, 4, 64, 64), dtype=torch.float16)
        b.student_step = lambda row, x, t, model, count: x + 10
        b.inputs449 = lambda row, x: dict(x449=x.float(), M=M)
        b.runa_network = lambda: ("NET", {})
        b.nudge_n = lambda row, x, t, n, eta, count: x + 1
        b.coefficients = lambda device: (torch.ones(1000), torch.zeros(1000))
        def fwd(row: Any, x: torch.Tensor, t: int, e: bool, model: Any = None) -> tuple[torch.Tensor, None]:
            self.assertEqual(x.dtype, torch.float16)  # the model runs in half precision
            return torch.zeros_like(x), None
        b.forward = fwd
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 64, 64), 2.0)
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = trace.Recorder(Path(d), lambda x: np.zeros((8, 8, 3), np.uint8))
                trace.hooked_trace(b, dict(prompt="p", category="c"), 0, "runa_push_p075_anchor", rec)
        finally:
            pusheval.predict = orig
        self.assertIsNone(getattr(b, "frame_hook", None))  # hook removed afterwards
        self.assertEqual([f["kind"] for f in rec.frames], ["before", "step", "step", "region", "push", "half_fenced", "step", "anchor", "final"])
        self.assertIsNotNone(rec.frames[4]["region"])

    def test_push_only_records_no_nudge_frames(self) -> None:
        from guidance_benchmark.pixart.response_unet import pusheval
        from tests.pixart.test_push import E35Tests
        b = E35Tests().region_backend()
        b.coefficients = lambda device: (torch.ones(1000), torch.zeros(1000))
        b.forward = lambda row, x, t, e, model=None: (torch.zeros_like(x), None)
        orig = pusheval.predict
        pusheval.predict = lambda m, sc, kind, variant, inp, text: torch.full((1, 4, 2, 2), 10.0)
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = trace.Recorder(Path(d), lambda x: np.zeros((8, 8, 3), np.uint8))
                trace.hooked_trace(b, dict(prompt="p", category="c"), 0, pusheval.RUNB_PUSH_ONLY, rec)
        finally:
            pusheval.predict = orig
        self.assertEqual([f["kind"] for f in rec.frames], ["before", "step", "region", "push", "step", "step", "final"])

    def test_change_map_shape(self) -> None:
        a = torch.zeros((1, 4, 64, 64))
        self.assertEqual(np.array(trace.change_map(a, a + 1)).shape, (32, 32))


if __name__ == "__main__":
    unittest.main()


class A27Test(unittest.TestCase):
    def test_a27_part_and_methods(self) -> None:
        from guidance_benchmark.pixart.response_unet import pusheval, trace
        from guidance_benchmark.pixart.response_unet.run import push_parts

        self.assertEqual(push_parts("a27-trace"), ("a27", "trace", -1))
        self.assertEqual(trace.A27_ROWS, (558436,))
        self.assertIn(pusheval.RUNB_PUSH_ONLY, trace.A27_METHODS)
        self.assertIn(pusheval.RUNB_ANCHOR, trace.A27_METHODS)
        self.assertEqual(len(set(trace.A27_METHODS)), 8)


class A28Test(unittest.TestCase):
    def test_a28_part_and_methods(self) -> None:
        from guidance_benchmark.pixart.layout.protocol import arm_named
        from guidance_benchmark.pixart.response_unet import trace
        from guidance_benchmark.pixart.response_unet.oracle import WINDOW0
        from guidance_benchmark.pixart.response_unet.run import push_parts

        self.assertEqual(push_parts("a28-trace"), ("a28", "trace", -1))
        arm = arm_named(trace.RUNB_ARM)
        self.assertEqual(tuple(arm.times), tuple(WINDOW0))  # same nudges as pusheval.run_teacher_runb_box
        self.assertAlmostEqual(arm.local_strength, 0.06)
        self.assertFalse(set(trace.A28_TRACE) & set(trace.A28_HOOKED))
