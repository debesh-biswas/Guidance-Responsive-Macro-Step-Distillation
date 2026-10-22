from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path
import torch


class RuntimeTests(unittest.TestCase):
    def test_same_parity_checkpoints_alternate_and_reject_mismatch(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.runtime")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fp = dict(unit="test")
            store = m.StudentCheckpoint(root, fp)

            def state(step: int) -> dict:
                return dict(
                    step=step,
                    models=dict(
                        unet={"x": torch.tensor(step)},
                        unet_fake={"x": torch.tensor(step)},
                    ),
                    optimizers=dict(optimizer={}, optimizer_d={}),
                    scheduler={},
                    scaler=None,
                    rng=dict(
                        torch=torch.get_rng_state(), cuda=[], numpy=None, python=None
                    ),
                    timings=[1.0] * step,
                    optimizer_step_skipped=[
                        dict(optimizer=False, optimizer_d=False) for _ in range(step)
                    ],
                )

            store.save(state(2))
            store.save(state(4))
            self.assertEqual(store.latest()["step"], 4)
            with self.assertRaises(ValueError):
                m.StudentCheckpoint(root, dict(unit="bad")).latest()
            self.assertEqual(len(list(root.glob("checkpoint-slot-*.pt"))), 2)
            import json

            pointer = json.loads((root / "latest.json").read_text())
            (root / pointer["file"]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                store.latest()

    def test_interrupted_training_matches_continuous_two_optimizers(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.runtime")

        class Accelerator:
            device = torch.device("cpu")
            scaler = None

            @staticmethod
            def unwrap_model(value: torch.nn.Module) -> torch.nn.Module:
                return value

        def context() -> dict:
            torch.manual_seed(19)
            models = {name: torch.nn.Linear(2, 1) for name in ("unet", "unet_fake")}
            opts = {
                name: torch.optim.AdamW(models[key].parameters(), lr=0.001)
                for name, key in [("optimizer", "unet"), ("optimizer_d", "unet_fake")]
            }
            return (
                models
                | opts
                | dict(
                    accelerator=Accelerator(),
                    lr_scheduler=torch.optim.lr_scheduler.ConstantLR(
                        opts["optimizer"], factor=1.0, total_iters=4
                    ),
                )
            )

        def train(ctx: dict, run: object) -> None:
            for step, _ in run.batches(range(4)):
                losses = []
                for model, opt in [("unet", "optimizer"), ("unet_fake", "optimizer_d")]:
                    loss = ctx[model](torch.randn(3, 2)).square().mean()
                    loss.backward()
                    ctx[opt].step()
                    ctx[opt].zero_grad()
                    losses.append(loss)
                ctx["lr_scheduler"].step()
                run.completed(
                    step + 1,
                    dict(
                        loss_score=losses[1],
                        loss_instruct=losses[0],
                        loss_nsp=torch.tensor(0.0),
                    ),
                )

        with tempfile.TemporaryDirectory() as tmp:
            fp = dict(
                seed=9601, iterations=4, checkpoint_interval=2, soft_stop_seconds=1000
            )
            continuous = context()
            full = m.StudentRuntime(continuous, Path(tmp) / "full", fp)
            train(continuous, full)
            partial = context()
            first = m.StudentRuntime(partial, Path(tmp) / "split", fp)
            first.stop_step = 2
            with self.assertRaises(m.GracefulStop):
                train(partial, first)
            resumed = context()
            last = m.StudentRuntime(resumed, Path(tmp) / "split", fp)
            train(resumed, last)
            for name in ("unet", "unet_fake"):
                for key, value in continuous[name].state_dict().items():
                    torch.testing.assert_close(
                        value, resumed[name].state_dict()[key], atol=0, rtol=0
                    )
            self.assertEqual(full.losses, last.losses)
            self.assertEqual(last.checkpoint.latest()["step"], 4)
            for name in ("optimizer", "optimizer_d"):
                self.assertTrue(resumed[name].state)

    def test_recovery_rejects_missing_optimizer_step_history(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.runtime")
        state = dict(
            step=2,
            models=dict(unet={}, unet_fake={}),
            optimizers=dict(optimizer={}, optimizer_d={}),
            scheduler={},
            scaler=None,
            rng=dict(torch=torch.get_rng_state(), cuda=[], numpy=None, python=None),
            timings=[1.0, 1.0],
            optimizer_step_skipped=[],
        )
        with self.assertRaises(ValueError):
            m.StudentCheckpoint.validate(state)
