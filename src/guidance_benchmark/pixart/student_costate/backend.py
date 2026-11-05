"""E18 GPU backend: E14's frozen teacher/TDM/GAD plus the costate push."""

from __future__ import annotations
import hashlib
import time
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.student_costate.core import PUSH_METHODS, push, unit_direction
from guidance_benchmark.pixart.student_response.backend import FormalBackend
from guidance_benchmark.pixart.student_response.core import student_path


class CostateBackend(FormalBackend):
    def student_step(self, row: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
        """Differentiable 674→449 TDM step; same arithmetic as `student_path`."""
        alpha = self.scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
        sigma = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
        eps = self.predict_with(self.student, row, x, 674)
        clean = (x - sigma[674] * eps) / alpha[674]
        return self.scheduler.add_noise(
            clean, eps, torch.full((len(x),), 449, device=x.device, dtype=torch.long)
        ).to(x.dtype)

    def costate_gradient(
        self, row: dict[str, Any], state: torch.Tensor, check: bool = False
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """∇_s E_teacher(StudentStep(s), 449): the box energy where the student lands.

        With `check`, the graph-enabled step is compared with the no-grad
        `student_path` step. Kernels may differ under autograd, so the check
        fails only on a gross mismatch (relative RMS > 1e-2) and records the rest.
        """
        _, objective, _, _ = self.functions(row)
        with torch.enable_grad():
            s = state.detach().requires_grad_(True)
            landed = self.student_step(row, s)
            loss = objective(landed, 449)
            if not torch.isfinite(loss):
                raise AlgorithmFailure("nonfinite_costate_energy")
            g = torch.autograd.grad(loss, s)[0].float()
        if not torch.isfinite(g).all():
            raise AlgorithmFailure("nonfinite_costate_gradient")
        record: dict[str, Any] = dict(
            energy_at_449=float(loss.detach()),
            gradient_rms=float(g.square().mean().sqrt()),
        )
        if check:
            reference = student_path(
                state, self.scheduler, lambda v, t: self.predict_with(self.student, row, v, t), (674,)
            ).float()
            error = landed.detach().float() - reference
            relative = float(error.square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-6))
            record["step_check"] = dict(max_abs_error=float(error.abs().max()), relative_rms=relative)
            if not relative <= 1e-2:
                raise ValueError("differentiable student step differs from student_path")
        return (-g)[0].cpu().numpy(), record

    def costate_target(self, row: dict[str, Any], state: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        torch.cuda.synchronize()
        started = time.perf_counter()
        direction, record = self.costate_gradient(row, torch.from_numpy(state).unsqueeze(0).cuda().half(), check=True)
        torch.cuda.synchronize()
        self.validate_frozen()
        record.update(seconds=time.perf_counter() - started)
        return direction, record

    def run_method(
        self,
        row: dict[str, Any],
        seed: int,
        method: str,
        correct: Any,
        pair: dict[str, Any],
        eta: float = 0.3,
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        if method not in PUSH_METHODS:
            return super().run_method(row, seed, method, correct, pair)
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        noise = torch.randn(
            (1, 4, 64, 64),
            device="cuda",
            dtype=torch.float16,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )

        def sp(x: torch.Tensor, t: int) -> torch.Tensor:
            return self.predict_with(self.student, row, x, t)

        state = student_path(noise, self.scheduler, sp, (899,))
        live: dict[str, np.ndarray] = dict(state=state[0].float().cpu().numpy())
        nudge_seconds = costate_seconds = adapter_seconds = 0.0
        backwards = 0
        at = time.perf_counter()
        if method == "tdm_costate":
            direction, _ = self.costate_gradient(row, state)
            torch.cuda.synchronize()
            costate_seconds = time.perf_counter() - at
            backwards += 1
        else:
            delta = self.first_nudge(row, state)
            torch.cuda.synchronize()
            nudge_seconds = time.perf_counter() - at
            backwards += 1
            live["delta"] = delta[0].float().cpu().numpy()
            at = time.perf_counter()
            direction = correct(method, live["state"], live["delta"], pair)
            torch.cuda.synchronize()
            adapter_seconds = time.perf_counter() - at
        moved_push = push(live["state"], unit_direction(direction), eta)
        live["push"] = moved_push
        moved = state + torch.from_numpy(moved_push).unsqueeze(0).cuda().half()
        final = student_path(moved, self.scheduler, sp, (674, 449, 224))
        torch.cuda.synchronize()
        denoise = time.perf_counter() - started
        decode_start = time.perf_counter()
        with torch.no_grad():
            image = self.vae.decode(final / self.vae.config.scaling_factor, return_dict=False)[0]
            if not torch.isfinite(image).all():
                raise AlgorithmFailure("nonfinite_decoded_student")
            pixels = ((image[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        torch.cuda.synchronize()
        self.validate_frozen()
        meta = dict(
            valid=True,
            initial_noise_sha256=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest(),
            end_to_end_seconds=time.perf_counter() - started,
            retrieval_seconds=0.0,
            denoise_seconds=denoise,
            teacher_nudge_seconds=nudge_seconds,
            costate_seconds=costate_seconds,
            adapter_seconds=adapter_seconds,
            decode_seconds=time.perf_counter() - decode_start,
            trace_overhead_seconds=0.0,
            student_forwards=4 + (1 if method == "tdm_costate" else 0),
            teacher_backwards=backwards,
            push_rms=float(np.sqrt(np.mean(moved_push.astype(np.float64) ** 2))),
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            _latent=final[0].float().cpu().numpy(),
        )
        return pixels, meta, live
