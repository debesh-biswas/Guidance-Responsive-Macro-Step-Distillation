"""New interval adapter reusing frozen local E10 teacher components."""

from __future__ import annotations

import gc
import hashlib
import time
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch

from guidance_benchmark.pixart.layout.backends import PixArtGenerator
from guidance_benchmark.pixart.layout.guidance import Capture, box_mask, energy
from guidance_benchmark.pixart.layout.protocol import arms, arm_named
from guidance_benchmark.pixart.response.trajectory import SCHEDULE, advance, paired


class WindowGenerator(PixArtGenerator):
    def functions(self, row: dict[str, Any]) -> tuple[Any, Any]:
        text = self.text[row["prompt"], row["category"]]
        empty = self.text["", ""]
        target = box_mask(row["box_xyxy_512"], device="cuda")
        if not text["tokens"]:
            raise ValueError("token_invalid")
        embed, mask = text["embeddings"].cuda(), text["mask"].cuda()
        ue, um = empty["embeddings"].cuda(), empty["mask"].cuda()

        def predict_one(x: torch.Tensor, t: int, emb: Any, am: Any) -> torch.Tensor:
            return self.model(
                x,
                timestep=torch.full((1,), t, device=x.device, dtype=torch.long),
                encoder_hidden_states=emb,
                encoder_attention_mask=am,
                added_cond_kwargs={"resolution": None, "aspect_ratio": None},
                return_dict=False,
            )[0].chunk(2, dim=1)[0]

        def predict(x: torch.Tensor, t: int) -> torch.Tensor:
            c, u = predict_one(x, t, embed, mask), predict_one(x, t, ue, um)
            return u + 4.5 * (c - u)

        def objective(x: torch.Tensor, t: int) -> torch.Tensor:
            with Capture(self.model, text["tokens"], mask) as captured:
                predict_one(x, t, embed, mask)
                return energy(captured.mass(), target)

        return predict, objective

    def collect(
        self, row: dict[str, Any], seed: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        predict, objective = self.functions(row)
        noise = torch.randn(
            (1, 4, 64, 64),
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device="cuda",
            dtype=torch.float16,
        )
        if not getattr(self, "interval_checked", False):
            _, original = self.generate(row, seed, arms()[0])
            full, _ = advance(noise, self.scheduler, predict, SCHEDULE, objective)
            if not np.allclose(
                full[0].float().cpu().numpy(), original["_latent"], atol=1e-4, rtol=1e-3
            ):
                raise ValueError("new interval path differs from E10/upstream")
            self.interval_checked = True
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        values, metadata = paired(noise, self.scheduler, predict, objective)
        torch.cuda.synchronize()
        metadata["pair_seconds"] = time.perf_counter() - start
        metadata["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        metadata["initial_noise_sha256"] = hashlib.sha256(
            noise.cpu().numpy().tobytes()
        ).hexdigest()
        if not getattr(self, "policy_checked", False):
            _, original = self.generate(row, seed, arm_named("window-1-0.30"))
            guided = (
                (values["unguided"] + values["response"]).unsqueeze(0).to(noise.dtype)
            )
            endpoint, _ = advance(
                guided, self.scheduler, predict, SCHEDULE[10:], objective
            )
            maximum = float(
                np.max(np.abs(endpoint[0].float().cpu().numpy() - original["_latent"]))
            )
            if not np.allclose(
                endpoint[0].float().cpu().numpy(),
                original["_latent"],
                atol=1e-4,
                rtol=1e-3,
            ):
                raise ValueError("window endpoint differs from frozen E10 policy")
            metadata["e10_policy_check"] = dict(
                max_abs_error=maximum, atol=1e-4, rtol=1e-3
            )
            self.policy_checked = True
        return {k: v.cpu().numpy() for k, v in values.items()}, metadata

    def finish(
        self, row: dict[str, Any], endpoint: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        predict, objective = self.functions(row)
        state = (
            torch.from_numpy(endpoint)
            .unsqueeze(0)
            .to(device="cuda", dtype=torch.float16)
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        latent, info = advance(state, self.scheduler, predict, SCHEDULE[10:], objective)
        with torch.no_grad():
            image = self.vae.decode(
                latent / self.vae.config.scaling_factor, return_dict=False
            )[0]
            if not torch.isfinite(image).all():
                raise ValueError("nonfinite decoded response image")
            pixels = (
                ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        torch.cuda.synchronize()
        info.update(
            continuation_decode_seconds=time.perf_counter() - start,
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            _latent=latent[0].float().cpu().numpy(),
        )
        return pixels, info


@contextmanager
def generator(
    checked: dict[str, Any], rows: list[dict[str, Any]]
) -> Iterator[WindowGenerator]:
    backend = None
    try:
        backend = WindowGenerator(checked["models"]["teacher"], rows)
        yield backend
    finally:
        if backend is not None:
            del backend.model, backend.vae, backend.text
        gc.collect()
        torch.cuda.empty_cache()
