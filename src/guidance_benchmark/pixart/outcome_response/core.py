"""Differentiable frozen-tail supervision and source-bound residual recovery."""

from __future__ import annotations
import copy
import math
import random
from typing import Any, Callable
import numpy as np
import torch
from torch import nn
from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.student_response.core import rng, set_rng


class ResidualAdapter(nn.Module):
    def __init__(self, alpha: float, channels: int = 32, blocks: int = 6) -> None:
        super().__init__()
        if not math.isfinite(alpha):
            raise ValueError("finite frozen scalar required")
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.network = ResponseNet(channels, blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * x[:, 4:] + self.network(x)


def differentiable_tail(
    x: torch.Tensor, scheduler: Any, predict: Callable[..., torch.Tensor]
) -> torch.Tensor:
    """Same449/224 algebra as student_path; deliberately no detach/no_grad."""
    alpha = scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
    sigma = (1 - scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
    for t in (449, 224):
        eps = predict(x, t)
        clean = (x - sigma[t] * eps) / alpha[t]
        x = (
            scheduler.add_noise(
                clean,
                eps,
                torch.full((len(x),), t - 225, device=x.device, dtype=torch.long),
            ).to(x.dtype)
            if t >= 225
            else clean
        )
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite differentiable continuation")
    return x


def inputs(pair: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat((pair["state"].float(), pair["delta"].half().float()), dim=1)


def components(
    correction: torch.Tensor, item: dict[str, Any], backend: Any, cfg: dict[str, Any]
) -> dict[str, torch.Tensor]:
    pair, row = item["pair"], item["row"]
    final = backend.tail(pair, correction, row)
    target = backend.oracle(pair, row).detach()
    result = dict(
        response=(correction - pair["response"]).square().mean(),
        final=(final.float() - target.float()).square().mean(),
        box=backend.placement(final, row, cfg["probe_seed"]),
    )
    if any(not torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite outcome loss")
    return result


def calibrate(
    model: nn.Module, items: list[dict[str, Any]], backend: Any, cfg: dict[str, Any]
) -> dict[str, float]:
    norms = {k: [] for k in ("response", "final", "box")}
    model.eval()
    for item in items[: cfg["calibration_rows"]]:
        with torch.no_grad():
            correction = model(inputs(item["pair"]))
        correction = correction.detach().requires_grad_(True)
        losses = components(correction, item, backend, cfg)
        for j, (name, loss) in enumerate(losses.items()):
            if not loss.requires_grad:
                raise ValueError("missing proxy gradient")
            # Scale across the frozen FP16 path,then unscale before normalization.
            scale = (
                cfg["scaler_initial_scale"] if correction.device.type == "cuda" else 1.0
            )
            g = (
                torch.autograd.grad(loss * scale, correction, retain_graph=j < 2)[
                    0
                ].float()
                / scale
            )
            value = float(g.float().square().mean().sqrt())
            if not math.isfinite(value):
                raise ValueError("nonfinite calibration gradient")
            norms[name].append(value)
        backend.validate_frozen()
    if not norms["response"]:
        raise ValueError("no train calibration rows")
    medians = {k: float(np.median(v)) for k, v in norms.items()}
    if any(v <= cfg["gradient_norm_floor"] for v in medians.values()):
        raise ValueError("zero calibration gradient")
    weights = {k: medians["response"] / medians[k] for k in ("final", "box")}
    if any(
        not cfg["weight_ratio_min"] <= v <= cfg["weight_ratio_max"]
        for v in weights.values()
    ):
        raise ValueError("calibrated gradient weights outside registered range")
    return dict(weights, gradient_rms=medians)


def _key(phase: str, position: int) -> str:
    return f"{phase}/" + ("epoch" if phase == "warm" else "step") + f"-{position:03d}"


def latest(
    store: Artifacts,
    phase: str,
    count: int,
    cfg: dict[str, Any],
    weights: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    found = None
    gap = False
    for position in range(1, count + 1):
        value = store.read(_key(phase, position), "pt")
        if value is None:
            gap = True
            continue
        if gap:
            raise ValueError("checkpoint sequence contains a gap")
        if (
            value["config"] != cfg
            or value["phase"] != phase
            or value["position"] != position
            or value.get("weights") != weights
        ):
            raise ValueError("checkpoint config/phase/calibration mismatch")
        if len(value["history"]) != position:
            raise ValueError("checkpoint history mismatch")
        found = value
    return found


def snapshot(
    model: nn.Module,
    opt: Any,
    scaler: Any,
    phase: str,
    position: int,
    cfg: dict[str, Any],
    history: list[dict[str, Any]],
    weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    device = next(model.parameters()).device.type
    return dict(
        model=copy.deepcopy(model.state_dict()),
        optimizer=copy.deepcopy(opt.state_dict()),
        scaler=scaler.state_dict() if scaler is not None else None,
        rng=rng(device),
        phase=phase,
        position=position,
        config=cfg,
        weights=weights,
        history=copy.deepcopy(history),
        applied_updates=sum(h.get("applied", 0) for h in history),
    )


def _optimizer(model: nn.Module, cfg: dict[str, Any]) -> Any:
    return torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )


def warm(
    model: nn.Module,
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    store: Artifacts,
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    if not items:
        raise ValueError("nonempty train pairs required")
    device = next(model.parameters()).device
    opt = _optimizer(model, cfg)
    saved = latest(store, "warm", cfg["warm_epochs"], cfg)
    history = []
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(copy.deepcopy(saved["optimizer"]))
        set_rng(saved["rng"], device.type)
        history = copy.deepcopy(saved["history"])
    x = torch.cat([inputs(item["pair"]) for item in items])
    y = torch.cat([item["pair"]["response"] for item in items]).float()
    for epoch in range(len(history) + 1, cfg["warm_epochs"] + 1):
        if stop():
            raise InterruptedError("warm epoch checkpoint ready")
        order = torch.randperm(
            len(items),
            generator=torch.Generator().manual_seed(cfg["adapter_seed"] * 1000 + epoch),
        )
        total = 0.0
        applied = 0
        model.train()
        for indices in order.split(cfg["warm_batch"]):
            indices = indices.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (model(x[indices]) - y[indices]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite warm loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(indices)
            applied += 1
        history.append(
            dict(epoch=epoch, online_response_mse=total / len(items), applied=applied)
        )
        saved = snapshot(model, opt, None, "warm", epoch, cfg, history)
        store.write(_key("warm", epoch), "pt", saved)
    if saved is None:
        raise ValueError("no warm checkpoint")
    return saved


def finetune(
    start: dict[str, Any],
    items: list[dict[str, Any]],
    backend: Any,
    cfg: dict[str, Any],
    store: Artifacts,
    phase: str,
    weights: dict[str, Any],
    *,
    until: int | None = None,
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    if phase not in ("mse", "joint") or not items:
        raise ValueError("registered fine phase and train pairs required")
    device = items[0]["pair"]["state"].device
    model = ResidualAdapter(cfg["alpha"], cfg["channels"], cfg["blocks"]).to(device)
    model.load_state_dict(copy.deepcopy(start["model"]), strict=True)
    opt = _optimizer(model, cfg)
    opt.load_state_dict(copy.deepcopy(start["optimizer"]))
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda", init_scale=cfg["scaler_initial_scale"]
    )
    set_rng(start["rng"], device.type)
    steps = math.ceil(len(items) / cfg["fine_accumulation"])
    limit = steps if until is None else until
    if not 1 <= limit <= steps:
        raise ValueError("invalid bounded fine limit")
    saved = latest(store, phase, steps, cfg, weights)
    history = []
    if saved:
        if saved["position"] > limit:
            raise ValueError("resume exceeds requested step")
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(copy.deepcopy(saved["optimizer"]))
        scaler.load_state_dict(saved["scaler"])
        set_rng(saved["rng"], device.type)
        history = copy.deepcopy(saved["history"])
    order = torch.randperm(
        len(items),
        generator=torch.Generator().manual_seed(
            cfg["adapter_seed"] * 1000 + cfg["warm_epochs"] + 1
        ),
    ).tolist()
    for step in range(len(history), limit):
        if stop():
            raise InterruptedError("fine optimizer checkpoint ready")
        batch = order[
            step * cfg["fine_accumulation"] : (step + 1) * cfg["fine_accumulation"]
        ]
        opt.zero_grad(set_to_none=True)
        model.train()
        totals = {}
        for index in batch:
            item = items[index]
            correction = model(inputs(item["pair"]))
            losses = (
                components(correction, item, backend, cfg)
                if phase == "joint"
                else dict(
                    response=(correction - item["pair"]["response"]).square().mean()
                )
            )
            loss = (
                losses["response"]
                + sum(weights[k] * losses[k] for k in ("final", "box"))
                if phase == "joint"
                else losses["response"]
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite fine loss")
            scaler.scale(loss / len(batch)).backward()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) / len(batch)
        scaler.unscale_(opt)
        finite = all(
            p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
        )
        if finite:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
        if not finite and not scaler.is_enabled():
            raise ValueError("nonfinite CPU gradient")
        scaler.step(opt)
        scaler.update()
        backend.validate_frozen()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite adapter parameter")
        history.append(
            dict(
                step=step + 1,
                applied=int(finite),
                scale=scaler.get_scale(),
                losses=totals,
            )
        )
        saved = snapshot(model, opt, scaler, phase, step + 1, cfg, history, weights)
        store.write(_key(phase, step + 1), "pt", saved)
    if saved is None:
        raise ValueError("no fine checkpoint")
    return saved


def seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def train_branches(
    items: list[dict[str, Any]],
    backend: Any,
    cfg: dict[str, Any],
    store: Artifacts,
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    seed(cfg["adapter_seed"])
    model = ResidualAdapter(cfg["alpha"], cfg["channels"], cfg["blocks"]).to(
        items[0]["pair"]["state"].device
    )
    initial = warm(model, items, cfg, store, stop)
    model.load_state_dict(initial["model"])
    weights = store.read("calibration", "pt")
    if weights is None:
        weights = calibrate(model, items, backend, cfg)
        store.write("calibration", "pt", weights)
    states = {
        arm: finetune(initial, items, backend, cfg, store, arm, weights, stop=stop)
        for arm in ("mse", "joint")
    }
    return dict(initial=initial, weights=weights, states=states)
