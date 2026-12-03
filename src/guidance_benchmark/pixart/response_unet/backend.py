"""E19 GPU backend: E14's frozen teacher/TDM/GAD plus the object attention map."""

from __future__ import annotations
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, Capture
from guidance_benchmark.pixart.response_unet.core import UNET_METHODS
from guidance_benchmark.pixart.student_costate.backend import CostateBackend
from guidance_benchmark.pixart.student_costate.core import unit_direction
from guidance_benchmark.pixart.student_response.core import student_path, teacher_pair


class LayoutBackend(CostateBackend):
    def attention_map(self, row: dict[str, Any], state: torch.Tensor, t: int = 674) -> np.ndarray:
        """Teacher cross-attention mass of the object token at noise level t (default 674), 64×64 by repetition."""
        text = self.text[row["prompt"], row["category"]]
        if not text["tokens"]:
            raise AlgorithmFailure("token_invalid")
        mask = text["mask"].cuda()
        with torch.no_grad(), Capture(self.model, text["tokens"], mask) as captured:
            self.model(
                state,
                timestep=torch.full((1,), t, device=state.device, dtype=torch.long),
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

    def collect_gad_pair(self, row: dict[str, Any], seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Teacher r* from the GAD student's own s674 (for the GAD oracle and checks)."""
        import hashlib

        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        noise = torch.randn((1, 4, 64, 64), device="cuda", dtype=torch.float16, generator=torch.Generator(device="cuda").manual_seed(seed))
        state = student_path(noise, self.scheduler, lambda x, t: self.predict_with(self.gad, row, x, t), (899,))
        predict, objective, conditional, unconditional = self.functions(row)
        values, record = teacher_pair(state, self.scheduler, predict, objective, conditional=conditional, unconditional=unconditional)
        values["attention"] = self.attention_map(row, state)
        self.validate_frozen()
        record.update(seed=seed, initial_noise_sha256=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest())
        return values, record

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        if method == "tdm_box_nudge":
            # 1× teacher nudge at 674 on TDM: E18's push path with η = 0.06 is exactly δ674's size rule.
            return super().run_method(row, seed, "tdm_local_push", lambda m, s, d, p: unit_direction(d), pair, 0.06)
        if method not in UNET_METHODS:
            return super().run_method(row, seed, method, correct, pair)

        def with_layout(m: str, state: np.ndarray, delta: np.ndarray, p: dict[str, Any]) -> np.ndarray:
            # Timed by the parent as adapter cost: includes this teacher forward.
            attention = self.attention_map(row, torch.from_numpy(state).unsqueeze(0).cuda().half())
            return correct(m, state, delta, p, row=row, attention=attention)

        return super().run_method(row, seed, method, with_layout, pair)
