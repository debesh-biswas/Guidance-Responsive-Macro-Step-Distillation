"""Full-state E12 recovery independent of step parity and scheduler success."""

from __future__ import annotations
import json
import signal
import random
import time
from pathlib import Path
from typing import Any, Iterator
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json, _atomic_torch_save
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.runtime import Checkpoint, Runtime, rng_state
from guidance_benchmark.pixart.student.protocol import step_seed


_STOP_REQUESTED = False


def stopping() -> bool:
    return _STOP_REQUESTED


def install_signals() -> None:
    def request_stop(signum: int, frame: Any) -> None:
        global _STOP_REQUESTED
        _STOP_REQUESTED = True

    for signum in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(signum, request_stop)


class GracefulStop(Exception):
    """Only raised after an atomic complete-state checkpoint was published."""


class StudentCheckpoint(Checkpoint):
    def save(self, state: dict[str, Any]) -> None:
        state = dict(state, **getattr(self, "extra_state", {}))
        self.validate(state)
        pointer = self.root / "latest.json"
        old = json.loads(pointer.read_text()) if pointer.exists() else None
        if old and old["fingerprint"] != self.fingerprint:
            raise ValueError("resume fingerprint mismatch")
        filename = (
            "checkpoint-slot-1.pt"
            if old and old["file"] == "checkpoint-slot-0.pt"
            else "checkpoint-slot-0.pt"
        )
        path = self.root / filename
        _atomic_torch_save(state, path)
        _atomic_json(
            dict(file=filename, sha256=digest(path), fingerprint=self.fingerprint),
            pointer,
        )

    @staticmethod
    def validate(state: dict[str, Any]) -> None:
        required = {
            "step",
            "models",
            "optimizers",
            "scheduler",
            "scaler",
            "rng",
            "timings",
            "optimizer_step_skipped",
        }
        if (
            not required <= state.keys()
            or state["step"] < 0
            or set(state["models"]) != {"unet", "unet_fake"}
            or set(state["optimizers"]) != {"optimizer", "optimizer_d"}
        ):
            raise ValueError("incomplete recovery state")
        if len(state["optimizer_step_skipped"]) != state["step"] or set(
            state["rng"]
        ) != {"torch", "cuda", "numpy", "python"}:
            raise ValueError("recovery RNG/optimizer history mismatch")
        if len(state["timings"]) != state["step"]:
            raise ValueError("recovery cursor/history mismatch")

    def latest(self, *, metadata_only: bool = False) -> dict[str, Any] | None:
        if metadata_only:
            # Streaming SHA stays exact; mmap avoids materializing model storages
            # when a saved-only report checks scalar checkpoint metadata.
            pointer = self.root / "latest.json"
            if not pointer.exists():
                return None
            meta = json.loads(pointer.read_text())
            if (
                meta["fingerprint"] != self.fingerprint
                or Path(meta["file"]).name != meta["file"]
            ):
                raise ValueError("resume fingerprint/path mismatch")
            path = self.root / meta["file"]
            if digest(path) != meta["sha256"]:
                raise ValueError("checkpoint integrity mismatch")
            value = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        else:
            value = super().latest()
        if value is not None:
            self.validate(value)
        return value


class StudentRuntime(Runtime):
    def __init__(
        self,
        context: dict[str, Any],
        root: Path,
        fingerprint: dict[str, Any],
        clock: Any = time.monotonic,
    ) -> None:
        checkpoint = StudentCheckpoint(root, fingerprint)
        saved = checkpoint.latest()
        super().__init__(context, root, fingerprint, True)
        self.checkpoint = checkpoint
        self.clock = clock
        self.started_job = clock()
        self.seed = fingerprint["seed"]
        self.deadline = fingerprint.get("soft_stop_seconds", 168300)
        self.stop_step = fingerprint.get("stop_step", fingerprint["iterations"])
        self.losses = saved.get("losses", []) if saved else []
        self.checkpoint.extra_state = dict(losses=self.losses)

    def batches(self, loader: Any) -> Iterator[tuple[int, Any]]:
        for step, batch in super().batches(loader):
            seed = step_seed(self.seed, step)
            torch.manual_seed(seed)
            np.random.seed(seed % (2**32))
            random.seed(seed)
            if self.cuda:
                torch.cuda.manual_seed_all(seed)
            yield step, batch

    def state(self, step: int) -> dict[str, Any]:
        return dict(
            step=step,
            models={k: v.state_dict() for k, v in self.models.items()},
            optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict() if self.scaler is not None else None,
            rng=rng_state(self.cuda),
            timings=self.timings,
            optimizer_step_skipped=self.skipped,
            peak_allocated=self.peak_allocated,
            peak_reserved=self.peak_reserved,
            losses=self.losses,
        )

    def completed(self, step: int, context: dict[str, Any]) -> None:
        # M2 updates timing/skipped-step counters and validates finite losses;
        # its checkpoint delegate is now pointer-alternated E12 recovery.
        self.losses.append(
            {
                k: float(context[k].detach())
                for k in ("loss_score", "loss_instruct", "loss_nsp")
            }
        )
        super().completed(step, context)
        checkpoint_due = (
            step % self.checkpoint.fingerprint["checkpoint_interval"] == 0
            or step == self.checkpoint.fingerprint["iterations"]
        )
        if step < self.checkpoint.fingerprint["iterations"] and (
            step >= self.stop_step
            or stopping()
            or self.clock() - self.started_job >= self.deadline
        ):
            if not checkpoint_due:
                self.checkpoint.save(self.state(step))
            raise GracefulStop("validated bounded training checkpoint ready")
