"""Frozen PixArt components with a new differentiable tail and attention proxy."""

from __future__ import annotations
from functools import partial
import hashlib
from typing import Any
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from guidance_benchmark.pixart.student_response.backend import (
    PilotBackend,
    FormalBackend,
)
from guidance_benchmark.pixart.outcome_response.core import differentiable_tail
from guidance_benchmark.pixart.response.storage import Artifacts


def tensors(values: dict[str, Any], device: str) -> dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(values[k])
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        for k in ("state", "delta", "response", "student449")
    }


class OutcomeBackend(PilotBackend):
    predict_with = FormalBackend.predict_with
    first_nudge = FormalBackend.first_nudge
    run_method = FormalBackend.run_method

    def __init__(
        self,
        teacher: str,
        rows: list[dict[str, Any]],
        student: dict[str, Any],
        targets: Artifacts,
    ) -> None:
        super().__init__(teacher, rows, student)
        self.targets = targets
        self.student.enable_gradient_checkpointing(
            gradient_checkpointing_func=partial(checkpoint, use_reentrant=False)
        )
        self.validate_frozen()

    def tail(
        self,
        pair: dict[str, torch.Tensor],
        correction: torch.Tensor,
        row: dict[str, Any],
    ) -> torch.Tensor:
        x = pair["student449"].half() + correction.half()
        return differentiable_tail(
            x, self.scheduler, lambda z, t: self.predict_student(row, z, t)
        )

    def oracle(
        self, pair: dict[str, torch.Tensor], row: dict[str, Any]
    ) -> torch.Tensor:
        key = f'targets/{row["image_id"]}'
        value = self.targets.read(key, "npz")
        if value is None:
            with torch.no_grad():
                final = self.tail(pair, pair["response"], row)
            value = dict(final=final[0].float().cpu().numpy())
            self.targets.write(key, "npz", value)
        return (
            torch.from_numpy(value["final"])
            .unsqueeze(0)
            .to(pair["state"].device)
            .detach()
        )

    def placement(
        self, final: torch.Tensor, row: dict[str, Any], probe_seed: int
    ) -> torch.Tensor:
        raw = f'E16|probe224|{probe_seed}|{row["image_id"]}|{row["caption_id"]}'
        seed = int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big") % 2**63
        eps = torch.randn(
            final.shape,
            device=final.device,
            dtype=torch.float16,
            generator=torch.Generator(device=final.device).manual_seed(seed),
        )
        noisy = self.scheduler.add_noise(
            final.half(),
            eps,
            torch.full((1,), 224, device=final.device, dtype=torch.long),
        )
        _, objective, _, _ = self.functions(row)
        return objective(noisy, 224)

    def corrector(self, alpha: float, models: dict[str, Any]) -> Any:
        def correct(
            method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any]
        ) -> np.ndarray:
            if method == "tdm_scalar":
                return alpha * delta
            model = models[method]
            x = (
                torch.from_numpy(np.concatenate((state, delta), axis=0))
                .unsqueeze(0)
                .cuda()
            )
            with torch.no_grad():
                return model(x)[0].float().cpu().numpy()

        return correct
