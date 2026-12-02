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
                                                  "half_fenced", "half_fenced", "step", "half_fenced", "half_fenced", "step", "final"])
        push = next(f for f in fr if f["kind"] == "push")
        ch = np.array(push["change"])
        self.assertGreater(ch[:8, :8].min(), 0)  # changed inside the region
        self.assertEqual(float(ch[16:, 16:].max()), 0.0)  # untouched outside it
        fenced = [np.array(f["change"]) for f in fr if f["kind"] == "half_fenced"]
        self.assertTrue(all(float(c[16:, 16:].max()) == 0.0 for c in fenced))
        half = [np.array(f["change"]) for f in fr if f["kind"] == "half"]
        self.assertTrue(all(float(c[16:, 16:].min()) > 0 for c in half))  # first nudges touch the whole image

    def test_change_map_shape(self) -> None:
        a = torch.zeros((1, 4, 64, 64))
        self.assertEqual(np.array(trace.change_map(a, a + 1)).shape, (32, 32))


if __name__ == "__main__":
    unittest.main()
