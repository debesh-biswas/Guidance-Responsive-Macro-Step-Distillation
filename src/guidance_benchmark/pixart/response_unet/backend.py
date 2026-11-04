"""E19 GPU backend: E14's frozen teacher/TDM/GAD plus the object attention map."""

from __future__ import annotations
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture
from guidance_benchmark.pixart.response_unet.core import UNET_METHODS
from guidance_benchmark.pixart.student_response.backend import FormalBackend


class LayoutBackend(FormalBackend):
    def attention_map(self, row: dict[str, Any], state: torch.Tensor) -> np.ndarray:
        """Teacher cross-attention mass of the object token at s674, 64×64 by repetition."""
        text = self.text[row["prompt"], row["category"]]
        if not text["tokens"]:
            raise AlgorithmFailure("token_invalid")
        mask = text["mask"].cuda()
        with torch.no_grad(), Capture(self.model, text["tokens"], mask) as captured:
            self.model(
                state,
                timestep=torch.full((1,), 674, device=state.device, dtype=torch.long),
                encoder_hidden_states=text["embeddings"].cuda(),
                encoder_attention_mask=mask,
                added_cond_kwargs={"resolution": None, "aspect_ratio": None},
                return_dict=False,
            )
            mass = captured.mass()
        if mass.shape != (1, 1024) or not torch.isfinite(mass).all():
            raise AlgorithmFailure("invalid_attention_map")
        grid = mass[0].float().reshape(32, 32).cpu().numpy()
        return np.repeat(np.repeat(grid, 2, axis=0), 2, axis=1).astype(np.float32)

    def collect_pair(self, row: dict[str, Any], seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        values, record = self.collect_student(row, seed)
        state = torch.from_numpy(values["state"]).unsqueeze(0).cuda().half()
        values["attention"] = self.attention_map(row, state)
        return values, record

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        if method not in UNET_METHODS:
            return super().run_method(row, seed, method, correct, pair)

        def with_layout(m: str, state: np.ndarray, delta: np.ndarray, p: dict[str, Any]) -> np.ndarray:
            # Timed by the parent as adapter cost: includes this teacher forward.
            attention = self.attention_map(row, torch.from_numpy(state).unsqueeze(0).cuda().half())
            return correct(m, state, delta, p, row=row, attention=attention)

        return super().run_method(row, seed, method, with_layout, pair)
