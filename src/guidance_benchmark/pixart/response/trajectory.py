"""Explicit noisy-state interval endpoints, separate from E10's clean endpoint API."""

from __future__ import annotations

from typing import Any, Callable

import torch

from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, nudge

Predict = Callable[[torch.Tensor, int], torch.Tensor]
Objective = Callable[[torch.Tensor, int], torch.Tensor]
SCHEDULE = tuple(range(899, -1, -45))
WINDOW = (674, 629, 584, 539, 494)


def advance(
    x: torch.Tensor,
    scheduler: Any,
    predict: Predict,
    times: tuple[int, ...],
    objective: Objective,
    active: tuple[int, ...] = (),
    eta: float = 0.06,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if any(t not in SCHEDULE for t in times) or any(
        b != a - 45 for a, b in zip(times, times[1:])
    ):
        raise ValueError("registered contiguous schedule required")
    alpha = scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
    sigma = (1 - scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
    interventions = []
    for t in times:
        if t in active and eta > 0:
            x, info = nudge(x, lambda value: objective(value, t), eta)
            interventions.append(dict(time=t, **info))
        with torch.no_grad():
            eps = predict(x, t)
            clean = (x - sigma[t] * eps) / alpha[t]
            previous = t - 45
            x = (
                scheduler.add_noise(
                    clean,
                    eps,
                    torch.full((len(x),), previous, device=x.device, dtype=torch.long),
                ).to(x.dtype)
                if previous >= 0
                else clean
            )
        if not torch.isfinite(x).all():
            raise AlgorithmFailure("nonfinite_response_trajectory")
    return x.detach(), dict(
        forwards=2 * len(times) + len(interventions),
        backwards=len(interventions),
        interventions=interventions,
    )


def paired(
    noise: torch.Tensor,
    scheduler: Any,
    predict: Predict,
    objective: Objective,
    eta: float = 0.06,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    state, prefix = advance(noise, scheduler, predict, SCHEDULE[:5], objective)
    changed, first = nudge(state, lambda x: objective(x, 674), eta)
    unguided, u = advance(state, scheduler, predict, WINDOW, objective)
    guided, g = advance(changed, scheduler, predict, WINDOW, objective, WINDOW[1:], eta)
    # Applied FP16 delta, not the unrounded FP32 proposed update.
    delta = changed.float() - state.float()
    return dict(
        state=state[0].float(),
        delta=delta[0],
        unguided=unguided[0].float(),
        response=(guided.float() - unguided.float())[0],
    ), dict(
        forwards=prefix["forwards"]
        + u["forwards"]
        + g["forwards"]
        + first["backwards"],
        backwards=g["backwards"] + first["backwards"],
        interventions=[dict(time=674, **first), *g["interventions"]],
    )
