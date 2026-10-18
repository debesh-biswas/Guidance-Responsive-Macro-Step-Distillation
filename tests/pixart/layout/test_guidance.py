from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from guidance_benchmark.pixart.layout.guidance import (
    AlgorithmFailure,
    Capture,
    box_mask,
    energy,
    nudge,
    sample_path,
)


class Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.heads = 1
        self.to_q = torch.nn.Linear(2, 2, bias=False)
        self.to_k = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.to_q.weight.copy_(torch.eye(2))
            self.to_k.weight.copy_(torch.eye(2))
        self.requires_grad_(False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        q = self.to_q(q)
        k = self.to_k(k)
        return (q @ k.transpose(-2, -1) / 2**0.5).softmax(-1)


class GuidanceTests(unittest.TestCase):
    def test_fractional_mask(self) -> None:
        mask = box_mask([8, 8, 24, 24])
        self.assertEqual(mask.shape, (1024,))
        self.assertEqual(float(mask.sum()), 1.0)
        for i in (0, 1, 32, 33):
            self.assertEqual(float(mask[i]), 0.25)
        for box in (
            [0, 0, 0, 1],
            [-1, 0, 1, 1],
            [0, 0, 513, 512],
            [0, 0, float("nan"), 1],
        ):
            with self.assertRaises(ValueError):
                box_mask(box)

    def test_normalized_update_direction_zero_and_nonfinite(self) -> None:
        x = torch.ones((1, 4))
        updated, record = nudge(x, lambda v: v.square().sum(), 0.1)
        torch.testing.assert_close(updated, torch.full_like(x, 0.9))
        self.assertAlmostEqual(record["update_rms"], 0.1, places=6)
        noop, info = nudge(x, lambda v: (v * 0).sum(), 0.1)
        self.assertTrue(torch.equal(noop, x))
        self.assertTrue(info["zero_gradient"])
        same, info = nudge(x, lambda _: self.fail("zero strength called objective"), 0)
        self.assertIs(same, x)
        self.assertEqual(info["backwards"], 0)
        with self.assertRaises(AlgorithmFailure):
            nudge(x, lambda v: (v * float("nan")).sum(), 0.1)
        with self.assertRaises(AlgorithmFailure):
            nudge(torch.zeros(1), lambda v: v.sqrt().sum(), 0.1)

    def test_attention_capture_mask_energy_gradient_and_cleanup(self) -> None:
        layer = Attention()
        model = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn2=layer)])
        q = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]], requires_grad=True
        )
        text = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])

        def objective(value: torch.Tensor) -> torch.Tensor:
            with Capture(model, (0,), mask, blocks=1, heads=1, grid=2) as capture:
                layer(value, text)
                mass = capture.mass()
                expected = (value @ text[:, :2].transpose(-2, -1) / 2**0.5).softmax(-1)[
                    :, :, 0
                ]
                torch.testing.assert_close(mass, expected)
                return energy(mass, torch.tensor([1.0, 0.0, 0.0, 0.0]))

        before = objective(q)
        updated, _ = nudge(q, objective, 0.01)
        self.assertLess(float(objective(updated).detach()), float(before.detach()))
        self.assertEqual(len(layer.to_q._forward_hooks), 0)
        self.assertEqual(len(layer.to_k._forward_hooks), 0)
        with self.assertRaises(RuntimeError):
            with Capture(model, (0,), mask, blocks=1, heads=1, grid=2):
                raise RuntimeError("interrupted")
        self.assertEqual(len(layer.to_q._forward_hooks), 0)
        with self.assertRaises(ValueError):
            Capture(model, (0,), mask)

    def test_sampler_zero_equivalence_and_recomputed_predictions(self) -> None:
        class Scheduler:
            alphas_cumprod = torch.linspace(0.99, 0.001, 1000)

            def add_noise(
                self, x: torch.Tensor, eps: torch.Tensor, t: torch.Tensor
            ) -> torch.Tensor:
                a = self.alphas_cumprod[t].sqrt().reshape(-1, 1)
                return a * x + (1 - a.square()).sqrt() * eps

        scheduler = Scheduler()
        noise = torch.ones((1, 4))
        seen = []

        def cond(
            x: torch.Tensor, t: int, observe: bool
        ) -> tuple[torch.Tensor, float | None]:
            if observe:
                seen.append(x.clone())
            return x * 0.1, None

        def uncond(x: torch.Tensor, t: int) -> torch.Tensor:
            return x * 0.05

        def objective(x: torch.Tensor, t: int) -> torch.Tensor:
            return x.square().sum()

        a, stats = sample_path(noise, scheduler, cond, uncond, objective, (), 0)
        b, zero = sample_path(
            noise,
            scheduler,
            cond,
            uncond,
            lambda *_: self.fail("zero calls objective"),
            (809,),
            0,
        )
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(stats["forwards"], 40)
        self.assertEqual(zero["backwards"], 0)
        guided, counts = sample_path(
            noise, scheduler, cond, uncond, objective, (899,), 0.03
        )
        self.assertFalse(torch.equal(a, guided))
        self.assertEqual(counts["forwards"], 41)
        self.assertEqual(counts["backwards"], 1)
        torch.testing.assert_close(seen[0], noise * 0.97)
