"""Lazy real-device adapter; frozen teacher and independently frozen fresh TDM."""

from __future__ import annotations
import hashlib
import time
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.response.backend import WindowGenerator
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.layout.backends import reference_sampler
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.student_response.core import student_path, teacher_pair


class PilotBackend(WindowGenerator):
    def __init__(
        self, teacher: str, rows: list[dict[str, Any]], student_state: dict[str, Any]
    ) -> None:
        super().__init__(teacher, rows)
        from diffusers import Transformer2DModel

        self.student = Transformer2DModel.from_config(self.model.config).to(
            dtype=torch.float16
        )
        self.student.load_state_dict(student_state, strict=True)
        self.student = self.student.eval().requires_grad_(False).cuda()
        if sum(p.numel() for p in self.student.parameters()) != 610856096:
            raise ValueError("E12 student architecture count mismatch")
        self.versions = self.frozen_versions()

    def frozen_versions(self) -> list[tuple[int, bool, bool]]:
        return [
            (p._version, p.requires_grad, p.grad is None)
            for model in (self.model, self.student, self.vae)
            for p in model.parameters()
        ]

    def validate_frozen(self) -> None:
        if self.versions != self.frozen_versions() or any(
            required or not no_grad for _, required, no_grad in self.versions
        ):
            raise ValueError(
                "frozen base/teacher parameters changed or gained gradients"
            )

    def predict_student(
        self, row: dict[str, Any], x: torch.Tensor, t: int
    ) -> torch.Tensor:
        text = self.text[row["prompt"], row["category"]]
        return self.student(
            x,
            timestep=torch.full((len(x),), t, device=x.device, dtype=torch.long),
            encoder_hidden_states=text["embeddings"].cuda(),
            encoder_attention_mask=text["mask"].cuda(),
            added_cond_kwargs=dict(resolution=None, aspect_ratio=None),
            return_dict=False,
        )[0].chunk(2, dim=1)[0]

    def collect_student(
        self, row: dict[str, Any], seed: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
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
            return self.predict_student(row, x, t)

        state = student_path(noise, self.scheduler, sp, (899,))
        endpoint = student_path(state, self.scheduler, sp, (674,))
        final = student_path(endpoint, self.scheduler, sp, (449, 224))
        text = self.text[row["prompt"], row["category"]]
        with torch.no_grad():
            upstream = reference_sampler()(
                self.student,
                self.scheduler,
                noise,
                noise,
                text["embeddings"].cuda(),
                text["mask"].cuda(),
                steps=4,
                total_steps=900,
            )
        equivalence = assert_same(
            final, upstream, "E13_student_zero_correction_upstream"
        )
        predict, objective, conditional, unconditional = self.functions(row)
        values, record = teacher_pair(
            state,
            self.scheduler,
            predict,
            objective,
            conditional=conditional,
            unconditional=unconditional,
        )
        roundtrip = assert_same(
            torch.from_numpy(values["unguided"] + values["response"]).cuda().half(),
            torch.from_numpy(values["guided"]).cuda().half(),
            "E13_teacher_response_roundtrip",
        )
        values.update(
            student449=endpoint[0].float().cpu().numpy(),
            student_clean=final[0].float().cpu().numpy(),
        )
        torch.cuda.synchronize()
        self.validate_frozen()
        record.update(
            seconds=time.perf_counter() - started,
            zero_correction=equivalence,
            response_roundtrip=roundtrip,
            initial_noise_sha256=hashlib.sha256(
                noise.cpu().numpy().tobytes()
            ).hexdigest(),
            seed=seed,
            teacher_forwards=record["forwards"],
            student_forwards=4,
            validation_extra_student_forwards=4,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
        return values, record

    def render(
        self, row: dict[str, Any], endpoint: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        torch.cuda.synchronize()
        started = time.perf_counter()
        state = torch.from_numpy(endpoint).unsqueeze(0).cuda().half()
        final = student_path(
            state,
            self.scheduler,
            lambda x, t: self.predict_student(row, x, t),
            (449, 224),
        )
        with torch.no_grad():
            image = self.vae.decode(
                final / self.vae.config.scaling_factor, return_dict=False
            )[0]
            if not torch.isfinite(image).all():
                raise AlgorithmFailure("nonfinite_decoded_student")
            pixels = (
                ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        torch.cuda.synchronize()
        self.validate_frozen()
        return pixels, dict(
            continuation_decode_seconds=time.perf_counter() - started,
            continuation_forwards=2,
            latent=final[0].float().cpu().numpy(),
        )
