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


class FormalBackend(PilotBackend):
    """E14: frozen teacher + frozen TDM and GAD students; methods run live from noise."""

    def __init__(
        self,
        teacher: str,
        rows: list[dict[str, Any]],
        tdm_state: dict[str, Any],
        gad_state: dict[str, Any],
    ) -> None:
        super().__init__(teacher, rows, tdm_state)
        from diffusers import Transformer2DModel
        from guidance_benchmark.pixart.student.controls import TeacherGenerator

        self.gad = Transformer2DModel.from_config(self.model.config).to(
            dtype=torch.float16
        )
        self.gad.load_state_dict(gad_state, strict=True)
        self.gad = self.gad.eval().requires_grad_(False).cuda()
        if sum(p.numel() for p in self.gad.parameters()) != 610856096:
            raise ValueError("E12 GAD student architecture count mismatch")
        self.versions = self.frozen_versions()
        # Teacher references use E12's exact control path on this same instance.
        self.control = TeacherGenerator.control.__get__(self)

    def frozen_versions(self) -> list[tuple[int, bool, bool]]:
        models = [self.model, self.student, self.vae]
        if getattr(self, "gad", None) is not None:
            models.append(self.gad)
        return [
            (p._version, p.requires_grad, p.grad is None)
            for model in models
            for p in model.parameters()
        ]

    def predict_with(
        self, network: Any, row: dict[str, Any], x: torch.Tensor, t: int
    ) -> torch.Tensor:
        text = self.text[row["prompt"], row["category"]]
        return network(
            x,
            timestep=torch.full((len(x),), t, device=x.device, dtype=torch.long),
            encoder_hidden_states=text["embeddings"].cuda(),
            encoder_attention_mask=text["mask"].cuda(),
            added_cond_kwargs=dict(resolution=None, aspect_ratio=None),
            return_dict=False,
        )[0].chunk(2, dim=1)[0]

    def first_nudge(self, row: dict[str, Any], state: torch.Tensor) -> torch.Tensor:
        """Teacher box nudge at the retained t=674 state (same rule as teacher_pair)."""
        from guidance_benchmark.pixart.response.trajectory import advance

        predict, objective, conditional, unconditional = self.functions(row)
        first: list[torch.Tensor] = []

        def observe(value: torch.Tensor, t: int) -> None:
            if t == 674:
                first.append(value.detach().clone())

        advance(
            state,
            self.scheduler,
            predict,
            (674,),
            objective,
            (674,),
            0.06,
            observer=observe,
            conditional=conditional,
            unconditional=unconditional,
        )
        if len(first) != 1:
            raise ValueError("one first-nudge input required")
        return (first[0].float() - state.float()).half()

    def run_method(
        self,
        row: dict[str, Any],
        seed: int,
        method: str,
        correct: Any,
        pair: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        network = self.gad if method.startswith("gad_") else self.student
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        noise = torch.randn(
            (1, 4, 64, 64),
            device="cuda",
            dtype=torch.float16,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        torch.cuda.synchronize()
        retrieval = time.perf_counter() - started
        denoise_start = time.perf_counter()

        def sp(x: torch.Tensor, t: int) -> torch.Tensor:
            return self.predict_with(network, row, x, t)

        live: dict[str, np.ndarray] = {}
        state = student_path(noise, self.scheduler, sp, (899,))
        live["state"] = state[0].float().cpu().numpy()
        forwards, backwards, nudge_seconds, adapter_seconds = 1, 0, 0.0, 0.0
        delta = None
        if not method.endswith("_plain"):
            at = time.perf_counter()
            delta = self.first_nudge(row, state)
            torch.cuda.synchronize()
            nudge_seconds = time.perf_counter() - at
            backwards += 1
            live["delta"] = delta[0].float().cpu().numpy()
        if method == "gad_box_nudge":
            final = student_path(state + delta, self.scheduler, sp, (674, 449, 224))
            forwards += 3
        else:
            endpoint = student_path(state, self.scheduler, sp, (674,))
            at = time.perf_counter()
            correction = correct(
                method,
                live["state"],
                live.get("delta", np.zeros_like(live["state"])),
                pair,
            )
            torch.cuda.synchronize()
            adapter_seconds = time.perf_counter() - at
            live["correction"] = correction
            moved = endpoint + torch.from_numpy(correction).unsqueeze(0).cuda().half()
            final = student_path(moved, self.scheduler, sp, (449, 224))
            forwards += 3
        torch.cuda.synchronize()
        denoise = time.perf_counter() - denoise_start
        decode_start = time.perf_counter()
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
        meta = dict(
            valid=True,
            initial_noise_sha256=hashlib.sha256(
                noise.cpu().numpy().tobytes()
            ).hexdigest(),
            end_to_end_seconds=time.perf_counter() - started,
            retrieval_seconds=retrieval,
            denoise_seconds=denoise,
            teacher_nudge_seconds=nudge_seconds,
            adapter_seconds=adapter_seconds,
            decode_seconds=time.perf_counter() - decode_start,
            trace_overhead_seconds=0.0,
            student_forwards=forwards,
            teacher_backwards=backwards,
            oracle_uses_cached_teacher_rollouts=method == "tdm_transport_oracle",
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            _latent=final[0].float().cpu().numpy(),
        )
        return pixels, meta, live
