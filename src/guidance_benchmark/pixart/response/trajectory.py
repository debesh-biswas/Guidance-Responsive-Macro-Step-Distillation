"""Capture E11 intervals from the frozen E10 sampler, without replaying gradients."""

from __future__ import annotations

from typing import Any, Callable

import torch

from guidance_benchmark.pixart.layout.guidance import sample_path

Predict = Callable[[torch.Tensor, int], torch.Tensor]
Objective = Callable[[torch.Tensor, int], torch.Tensor]
Conditional = Callable[[torch.Tensor, int, bool], tuple[torch.Tensor, float | None]]
Observer = Callable[[torch.Tensor, int], None]
SCHEDULE = tuple(range(899, -1, -45))
WINDOW = (674, 629, 584, 539, 494)


class ConsistencyError(ValueError):
    """A fail-closed numerical mismatch with JSON-safe diagnostic evidence."""

    def __init__(self, diagnostics: dict[str, Any]) -> None:
        self.diagnostics = diagnostics
        super().__init__("E11 sampler consistency failure: " + diagnostics["stage"])


def assert_same(
    actual: torch.Tensor, expected: torch.Tensor, stage: str
) -> dict[str, Any]:
    """Keep the original E11 tolerances; reject nonfinite or mismatched shapes."""
    info: dict[str, Any] = dict(
        stage=stage,
        atol=1e-4,
        rtol=1e-3,
        actual_shape=list(actual.shape),
        expected_shape=list(expected.shape),
        actual_dtype=str(actual.dtype),
        expected_dtype=str(expected.dtype),
    )
    if actual.shape != expected.shape:
        raise ConsistencyError(dict(info, reason="shape_mismatch"))
    a, b = actual.detach().float(), expected.detach().float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ConsistencyError(dict(info, reason="nonfinite"))
    error = (a - b).abs()
    info.update(
        max_abs_error=float(error.max()),
        rms_error=float(error.square().mean().sqrt()),
        failed_elements=int((error > 1e-4 + 1e-3 * b.abs()).sum()),
        elements=a.numel(),
    )
    if not torch.allclose(a, b, atol=1e-4, rtol=1e-3):
        raise ConsistencyError(dict(info, reason="tolerance_exceeded"))
    return dict(info, passed=True)


class _Boundary(Exception):
    def __init__(self, state: torch.Tensor) -> None:
        self.state = state.detach().clone()


def advance(
    x: torch.Tensor,
    scheduler: Any,
    predict: Predict,
    times: tuple[int, ...],
    objective: Objective,
    active: tuple[int, ...] = (),
    eta: float = 0.06,
    *,
    conditional: Conditional | None = None,
    unconditional: Predict | None = None,
    observer: Observer | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Use E10's loop; intercept the next conditional input for noisy endpoints.

    No model call is made at the sentinel boundary. Observers and gradient hooks
    record detached diagnostics only; they never change predictions or gradients.
    Full continuations return E10's clean endpoint directly.
    """
    if (
        not times
        or any(t not in SCHEDULE for t in times)
        or any(b != a - 45 for a, b in zip(times, times[1:]))
        or any(t not in times for t in active)
    ):
        raise ValueError("registered nonempty contiguous schedule required")
    cond = conditional or (lambda value, t, observe: (predict(value, t), None))
    uncond = unconditional or predict
    stop = times[-1] - 45
    counters = dict(forwards=0, backwards=0)
    records: list[dict[str, Any]] = []
    pending: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}

    def objective_record(value: torch.Tensor, t: int) -> torch.Tensor:
        loss = objective(value, t)
        before = value.detach().clone()
        item = dict(
            time=t,
            energy_before=float(loss.detach()),
            attention_before=1 - float(loss.detach()),
        )
        pending[t] = before, item
        counters["forwards"] += 1

        def gradient_record(g: torch.Tensor) -> None:
            gradient = g.detach().float()
            rms = gradient.square().mean().sqrt()
            scale = before.float().square().mean().sqrt().clamp_min(1e-3)
            delta = (
                torch.zeros_like(gradient)
                if rms <= 1e-12
                else -eta * scale * gradient / (rms + 1e-8)
            )
            item.update(
                gradient_rms=float(rms),
                zero_gradient=bool(rms <= 1e-12),
                update_rms=float(delta.square().mean().sqrt()),
                backwards=1,
            )
            counters["backwards"] += 1

        value.register_hook(gradient_record)
        return loss

    def conditional_record(
        value: torch.Tensor, t: int, observe: bool
    ) -> tuple[torch.Tensor, float | None]:
        if t == stop:
            raise _Boundary(value)
        if observer is not None:
            observer(value, t)
        output, fraction = cond(value, t, observe)
        counters["forwards"] += 1
        if observe:
            before, item = pending.pop(t)
            item.update(
                attention_after=fraction,
                applied_update_rms=float(
                    (value.float() - before.float()).square().mean().sqrt()
                ),
            )
            records.append(item)
        return output, fraction

    def unconditional_record(value: torch.Tensor, t: int) -> torch.Tensor:
        counters["forwards"] += 1
        return uncond(value, t)

    schedule = times + (stop,) if stop >= 0 else times
    try:
        endpoint, _ = sample_path(
            x,
            scheduler,
            conditional_record,
            unconditional_record,
            objective_record,
            active,
            eta,
            schedule=schedule,
        )
    except _Boundary as reached:
        endpoint = reached.state
    if pending:
        raise ValueError("unfinished guidance observation")
    return endpoint.detach(), dict(**counters, interventions=records)


def paired(
    noise: torch.Tensor,
    scheduler: Any,
    predict: Predict,
    objective: Objective,
    eta: float = 0.06,
    *,
    conditional: Conditional | None = None,
    unconditional: Predict | None = None,
    verify: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    options = dict(conditional=conditional, unconditional=unconditional)
    state, prefix = advance(
        noise, scheduler, predict, SCHEDULE[:5], objective, **options
    )
    unguided, u = advance(state, scheduler, predict, WINDOW, objective, **options)
    captured: dict[str, torch.Tensor] = {}

    def observe(value: torch.Tensor, t: int) -> None:
        if t in (674, 449):
            captured[str(t)] = value.detach().clone()

    # Only this pass computes the five guidance gradients. With verify=True it
    # continues to clean so the reference shares exactly those realized nudges.
    guided_endpoint, g = advance(
        state,
        scheduler,
        predict,
        SCHEDULE[5:] if verify else WINDOW,
        objective,
        WINDOW,
        eta,
        observer=observe,
        **options,
    )
    guided = captured["449"] if verify else guided_endpoint
    delta = captured["674"].float() - state.float()
    values = dict(
        state=state[0].float(),
        delta=delta[0],
        unguided=unguided[0].float(),
        response=(guided.float() - unguided.float())[0],
    )
    metadata: dict[str, Any] = dict(
        forwards=prefix["forwards"] + u["forwards"] + g["forwards"],
        backwards=g["backwards"],
        interventions=g["interventions"],
    )
    if verify:
        reconstructed = (
            (values["unguided"] + values["response"]).unsqueeze(0).to(noise.dtype)
        )
        roundtrip = assert_same(reconstructed, guided, "saved_window_reconstruction")
        continuation, work = advance(
            reconstructed, scheduler, predict, SCHEDULE[10:], objective, **options
        )
        checked = assert_same(
            continuation, guided_endpoint, "same_realization_continuation"
        )
        metadata.update(
            forwards=metadata["forwards"] + work["forwards"],
            consistency_checks=dict(
                reference="same_guidance_realization",
                reconstruction=roundtrip,
                continuation=checked,
                validation_extra_forwards=40,
            ),
        )
    return values, metadata
