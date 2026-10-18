"""Local attention-energy gradients; original attention processors stay untouched."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Callable

import torch


class AlgorithmFailure(RuntimeError):
    """A recorded sample failure, distinct from infrastructure/configuration errors."""


def box_mask(
    box: list[float], grid: int = 32, size: int = 512, device: Any = "cpu"
) -> torch.Tensor:
    b = torch.tensor(box, dtype=torch.float32, device=device)
    if (
        b.shape != (4,)
        or not torch.isfinite(b).all()
        or (b[:2] < 0).any()
        or (b[2:] > size).any()
        or (b[2:] <= b[:2]).any()
    ):
        raise ValueError("positive finite contained xyxy box required")
    if grid < 1 or size < 1:
        raise ValueError("positive grid/image dimensions required")
    starts = torch.arange(grid, device=device, dtype=torch.float32) * size / grid
    ends = starts + size / grid
    x = (torch.minimum(ends, b[2]) - torch.maximum(starts, b[0])).clamp_min(0) / (
        size / grid
    )
    y = (torch.minimum(ends, b[3]) - torch.maximum(starts, b[1])).clamp_min(0) / (
        size / grid
    )
    return (y[:, None] * x[None, :]).flatten()


def energy(mass: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mass.ndim != 2 or mask.numel() != mass.shape[-1]:
        raise ValueError("mass must be batch by spatial queries")
    return (1 - (mass.float() * mask).sum(-1) / (mass.float().sum(-1) + 1e-8)).mean()


def nudge(
    x: torch.Tensor, objective: Callable[[torch.Tensor], torch.Tensor], eta: float
) -> tuple[torch.Tensor, dict[str, Any]]:
    if eta < 0:
        raise ValueError("negative strength")
    if eta == 0:
        return x, dict(
            gradient_rms=0.0, update_rms=0.0, zero_gradient=True, backwards=0
        )
    with torch.enable_grad():
        state = x.detach().requires_grad_(True)
        loss = objective(state)
        if not torch.isfinite(loss):
            raise AlgorithmFailure("nonfinite_attention_energy")
        g = torch.autograd.grad(loss, state)[0].float()
    rms = g.square().mean().sqrt()
    if not torch.isfinite(g).all():
        raise AlgorithmFailure("nonfinite_guidance_gradient")
    scale = x.float().square().mean().sqrt().clamp_min(1e-3).detach()
    delta = torch.zeros_like(g) if rms <= 1e-12 else -eta * scale * g / (rms + 1e-8)
    updated = (x.float() + delta).to(x.dtype).detach()
    if not torch.isfinite(updated).all():
        raise AlgorithmFailure("nonfinite_updated_latent")
    return updated, dict(
        energy_before=float(loss.detach()),
        attention_before=1 - float(loss.detach()),
        gradient_rms=float(rms),
        update_rms=float(delta.square().mean().sqrt()),
        zero_gradient=bool(rms <= 1e-12),
        backwards=1,
    )


class Capture(AbstractContextManager):
    """Observe original to_q/to_k outputs; never replace the SDPA output path.

    The pinned PixArt cross-attention has no extra q/k/cross/group/spatial norm.
    Reject other architectures rather than measure a different attention map.
    """

    def __init__(
        self,
        model: Any,
        tokens: tuple[int, ...],
        attention_mask: torch.Tensor,
        blocks: int = 28,
        heads: int = 16,
        grid: int = 32,
    ) -> None:
        self.layers = list(model.transformer_blocks)
        if len(self.layers) != blocks or not tokens:
            raise ValueError(
                "registered attention blocks and nonempty target tokens required"
            )
        self.tokens, self.mask, self.heads, self.grid = (
            tokens,
            attention_mask.bool(),
            heads,
            grid,
        )
        self.values: dict[tuple[int, str], torch.Tensor] = {}
        self.handles: list[Any] = []

    def __enter__(self) -> Capture:
        try:
            for i, block in enumerate(self.layers):
                attn = block.attn2
                if attn.heads != self.heads or any(
                    getattr(attn, n, None) not in (None, False)
                    for n in (
                        "norm_q",
                        "norm_k",
                        "norm_cross",
                        "group_norm",
                        "spatial_norm",
                    )
                ):
                    raise ValueError("unsupported attention normalization/head count")
                for name in ("q", "k"):

                    def save(
                        module: Any,
                        inputs: Any,
                        output: torch.Tensor,
                        index: int = i,
                        kind: str = name,
                    ) -> None:
                        self.values[index, kind] = output

                    self.handles.append(
                        getattr(attn, "to_" + name).register_forward_hook(save)
                    )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def mass(self) -> torch.Tensor:
        result = []
        for i in range(len(self.layers)):
            q, k = self.values[i, "q"], self.values[i, "k"]
            b, n, c = q.shape
            if (
                n != self.grid**2
                or self.mask.shape != (b, k.shape[1])
                or max(self.tokens) >= k.shape[1]
            ):
                raise ValueError(
                    "attention query grid or text mask differs from registered shape"
                )
            q = q.view(b, n, self.heads, c // self.heads).transpose(1, 2).float()
            k = k.view(b, -1, self.heads, c // self.heads).transpose(1, 2).float()
            logits = q @ k.transpose(-2, -1) / (c // self.heads) ** 0.5
            logits = logits.masked_fill(~self.mask[:, None, None, :], float("-inf"))
            result.append(
                logits.softmax(-1)[:, :, :, list(self.tokens)].sum(-1).mean(1)
            )
        return torch.stack(result).mean(0)

    def __exit__(self, *args: Any) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.values.clear()


def sample_path(
    noise: torch.Tensor,
    scheduler: Any,
    conditional: Callable[[torch.Tensor, int, bool], tuple[torch.Tensor, float | None]],
    unconditional: Callable[[torch.Tensor, int], torch.Tensor],
    objective: Callable[[torch.Tensor, int], torch.Tensor],
    times: tuple[int, ...],
    eta: float,
    schedule: tuple[int, ...] = tuple(range(899, -1, -45)),
    cfg: float = 4.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Continue the same predicted-clean/epsilon re-noising path as M2."""
    x = noise.clone()
    diagnostics = []
    forward = 0
    backward = 0
    alpha = scheduler.alphas_cumprod.sqrt().to(noise.device).to(noise.dtype)
    sigma = (1 - scheduler.alphas_cumprod).sqrt().to(noise.device).to(noise.dtype)
    for t in schedule:
        active = t in times and eta > 0
        if active:
            x, info = nudge(x, lambda value: objective(value, t), eta)
            backward += info["backwards"]
            forward += 1
            info["time"] = t
        with torch.no_grad():
            cond, after = conditional(x, t, active)
            uncond = unconditional(x, t)
            eps = uncond + cfg * (cond - uncond)
            clean = (x - sigma[t] * eps) / alpha[t]
            previous = t - 45
            if previous >= 0:
                x = scheduler.add_noise(
                    clean,
                    eps,
                    torch.full((len(x),), previous, device=x.device, dtype=torch.long),
                ).to(noise.dtype)
        forward += 2
        if active:
            info["attention_after"] = after
            diagnostics.append(info)
        if not torch.isfinite(clean).all():
            raise AlgorithmFailure("nonfinite_sample")
    return clean, dict(
        forwards=forward,
        backwards=backward,
        interventions=diagnostics,
        endpoint_rms=float(clean.float().square().mean().sqrt()),
    )
