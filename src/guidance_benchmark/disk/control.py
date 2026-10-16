"""Teacher sampling with windowed centroid guidance or one internal state slide (E4)."""

from __future__ import annotations

import torch
from torch import nn

from guidance_benchmark.disk.guidance import position_loss, soft_centroid


def _times(start: float, end: float, spacing: float = 0.02) -> tuple[float, ...]:
    return tuple(
        round(start + index * spacing, 10)
        for index in range(round((end - start) / spacing) + 1)
    )


# Registered boundary times (spec table); never resized to fit a different step count.
WINDOWS: dict[str, tuple[float, ...]] = {
    "single": (0.30,),
    "short": _times(0.26, 0.34),
    "long": _times(0.16, 0.44),
    "all": _times(0.02, 0.98),
}


def window_boundaries(window: str, steps: int) -> tuple[int, ...]:
    """Return the 1-based step index of every registered boundary time in the window."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}")
    indices = []
    for time in WINDOWS[window]:
        index = round(time * steps)
        if not 0 < index < steps or abs(index / steps - time) > 1e-9:
            raise ValueError(
                f"window {window!r} has no sampling boundary at time {time:g} for {steps} steps"
            )
        indices.append(index)
    return tuple(indices)


def slide_shift_pixels(
    centroids: torch.Tensor, targets: torch.Tensor, fraction: float, size: int = 32
) -> torch.Tensor:
    """Integer (dy, dx) rolls moving each (x, y) centroid `fraction` of the way to its target.

    `torch.round` rounds halves to even; the rule is deterministic and at most 0.5 px off.
    """
    shift = torch.round((targets - centroids) * (size - 1) * fraction).to(torch.long)
    return shift.flip(1)


def roll_each(states: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Circularly translate each state; a permutation, so noise statistics are preserved."""
    return torch.stack(
        [
            torch.roll(state, shifts=(int(dy), int(dx)), dims=(-2, -1))
            for state, (dy, dx) in zip(states, shifts.tolist())
        ]
    )


def _clean_estimate(
    model: nn.Module, states: torch.Tensor, time: float
) -> torch.Tensor:
    tau = torch.full((len(states),), time, device=states.device)
    return states + (1 - time) * model(states, tau)


def controlled_endpoint(
    model: nn.Module,
    *,
    targets: torch.Tensor,
    steps: int,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
    guidance_steps: tuple[int, ...] = (),
    strength_per_step: float = 0.0,
    slide_step: int | None = None,
    slide_fraction: float = 0.0,
    probe_steps: tuple[int, ...] = (),
) -> dict[str, torch.Tensor]:
    """Integrate one trajectory per target with optional guidance window, slide, or probes.

    Step indices are 1-based: index k acts after sampling step k, at time k / steps.
    Probes record the clean-estimate centroid before any intervention at that boundary.
    """
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must have shape (N, 2)")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    interior = range(1, steps)
    for name, indices in (
        ("guidance_steps", guidance_steps),
        ("probe_steps", probe_steps),
    ):
        if len(set(indices)) != len(indices) or any(
            index not in interior for index in indices
        ):
            raise ValueError(f"{name} must be distinct interior step indices")
    if slide_step is not None and slide_step not in interior:
        raise ValueError("slide_step must be an interior step index")
    if guidance_steps and slide_step is not None:
        raise ValueError("guidance and slide cannot be combined in one trajectory")

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((len(targets), 1, 32, 32), generator=generator)
    step_size = 1.0 / steps
    guided = set(guidance_steps)
    model.eval()
    endpoints: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    probes: list[torch.Tensor] = []
    for start in range(0, len(targets), batch_size):
        samples = noise[start : start + batch_size].to(device)
        batch_targets = targets[start : start + batch_size].to(
            device=device, dtype=samples.dtype
        )
        delta = torch.zeros_like(samples)
        probe = torch.zeros(
            (len(samples), len(probe_steps), 2), device=device, dtype=samples.dtype
        )
        for index in range(steps):
            times = torch.full(
                (len(samples),), (index + 0.5) * step_size, device=device
            )
            with torch.no_grad():
                samples = samples + step_size * model(samples, times)
            boundary = index + 1
            time = boundary / steps
            if boundary in probe_steps:
                with torch.no_grad():
                    probe[:, probe_steps.index(boundary)] = soft_centroid(
                        _clean_estimate(model, samples, time)
                    )
            if boundary in guided and strength_per_step:
                state = samples.detach().requires_grad_(True)
                loss = position_loss(
                    _clean_estimate(model, state, time), batch_targets
                ) * len(state)
                (gradient,) = torch.autograd.grad(loss, state)
                change = -strength_per_step * gradient
                samples = (state + change).detach()
                delta = delta + change.detach()
            if boundary == slide_step:
                with torch.no_grad():
                    centroids = soft_centroid(_clean_estimate(model, samples, time))
                    moved = roll_each(
                        samples,
                        slide_shift_pixels(centroids, batch_targets, slide_fraction),
                    )
                delta = delta + (moved - samples)
                samples = moved
        endpoints.append(samples[:, 0].detach().cpu())
        deltas.append(delta[:, 0].cpu())
        probes.append(probe.cpu())
    return {
        "endpoint": torch.cat(endpoints),
        "delta": torch.cat(deltas),
        "probe_centroids": torch.cat(probes),
    }
