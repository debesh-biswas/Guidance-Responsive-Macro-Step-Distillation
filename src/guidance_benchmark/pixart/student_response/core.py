"""Pure student intervals and bounded, hash-bound response-adapter recovery."""

from __future__ import annotations
import hashlib
import random
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response.learning import tensors
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import advance, WINDOW


def validate_gpu_capacity(total_memory_bytes: int) -> dict[str, Any]:
    """SCC's48G GPU resource denotes nominal device class, not visible GiB.

    The observed valid L40S reports44.4203GiB after driver/ECC reservations.
    A44GiB visible floor accepts that class and excludes40GB-class cards;
    scheduler gpu_memory=48G remains the nominal-class requirement.
    """
    floor = 44 * 1024**3
    if total_memory_bytes < floor:
        raise ValueError(
            "48GB nominal GPU class required; visible memory must be at least44GiB after reservations"
        )
    return dict(
        nominal_class_min_gb=48,
        minimum_visible_gib=44,
        visible_memory_bytes=total_memory_bytes,
        visible_memory_gib=total_memory_bytes / 1024**3,
    )


def partition(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    if len(rows) < 1280 or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("need1280 distinct ordered eligible rows")
    return dict(train=rows[512:1024], development=rows[1216:1280])


def noise_seed(phase: str, seed: int, row: dict[str, Any]) -> int:
    value = f"E13|{phase}|{seed}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def student_path(
    x: torch.Tensor,
    scheduler: Any,
    predict: Callable[..., torch.Tensor],
    times: tuple[int, ...],
) -> torch.Tensor:
    if (
        not times
        or any(t not in (899, 674, 449, 224) for t in times)
        or any(a - b != 225 for a, b in zip(times, times[1:]))
    ):
        raise ValueError("contiguous registered student times required")
    alpha = scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
    sigma = (1 - scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
    with torch.no_grad():
        for t in times:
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
                raise ValueError("nonfinite student interval")
    return x.detach()


def teacher_pair(
    state: torch.Tensor,
    scheduler: Any,
    predict: Callable[..., torch.Tensor],
    objective: Callable[..., torch.Tensor],
    *,
    conditional: Any = None,
    unconditional: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    options = dict(conditional=conditional, unconditional=unconditional)
    unguided, u = advance(state, scheduler, predict, WINDOW, objective, **options)
    first: list[torch.Tensor] = []

    def observe(value: torch.Tensor, t: int) -> None:
        if t == 674:
            first.append(value.detach().clone())

    guided, g = advance(
        state,
        scheduler,
        predict,
        WINDOW,
        objective,
        WINDOW,
        0.06,
        observer=observe,
        **options,
    )
    if len(first) != 1:
        raise ValueError("one first-nudge input required")
    response = guided.float() - unguided.float()
    values = dict(
        state=state[0].float(),
        delta=(first[0].float() - state.float())[0],
        unguided=unguided[0].float(),
        guided=guided[0].float(),
        response=response[0],
    )
    if any(not torch.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite teacher pair")
    return {k: v.cpu().numpy() for k, v in values.items()}, dict(
        first_nudge_time=674,
        forwards=u["forwards"] + g["forwards"],
        backwards=g["backwards"],
        interventions=g["interventions"],
    )


def rng(device: str) -> dict[str, Any]:
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if device == "cuda" else [],
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def set_rng(value: dict[str, Any], device: str) -> None:
    torch.set_rng_state(value["torch"])
    np.random.set_state(value["numpy"])
    random.setstate(value["python"])
    if device == "cuda":
        torch.cuda.set_rng_state_all(value["cuda"])


def fit(
    store: Artifacts,
    cfg: dict[str, Any],
    pairs: list[dict[str, np.ndarray]],
    development: list[dict[str, np.ndarray]],
    device: str,
    *,
    until: int | None = None,
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    limit = cfg["epochs"] if until is None else until
    if not 1 <= limit <= cfg["epochs"]:
        raise ValueError("invalid bounded epoch limit")
    seed = cfg["adapter_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ResponseNet(cfg["channels"], cfg["blocks"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    history = []
    saved = None
    for epoch in range(1, cfg["epochs"] + 1):
        current = store.read(f"training/epoch-{epoch:03d}", "pt")
        if current is None:
            break
        if (
            current["config"] != cfg
            or current["epoch"] != epoch
            or current["history"][:-1] != history
        ):
            raise ValueError("resume epoch/config/history mismatch")
        saved = current
        history = current["history"]
        model.load_state_dict(current["model"], strict=True)
        opt.load_state_dict(current["optimizer"])
        set_rng(current["rng"], device)
    x, y = tensors(pairs, device)
    dx, dy = tensors(development, device)
    if saved is not None and saved["epoch"] > limit:
        raise ValueError("recovery exceeds requested boundary")
    for epoch in range(len(history) + 1, limit + 1):
        if stop():
            raise InterruptedError("checkpoint ready before next epoch")
        order = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(seed * 1000 + epoch)
        )
        total = 0.0
        model.train()
        for indices in order.split(cfg["batch"]):
            indices = indices.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (model(x[indices]) - y[indices]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(indices)
        model.eval()
        with torch.no_grad():
            dev = float((model(dx) - dy).square().mean())
        if not np.isfinite(dev):
            raise ValueError("nonfinite adapter dev loss")
        history.append(dict(epoch=epoch, train_mse=total / len(x), dev_mse=dev))
        saved = dict(
            epoch=epoch,
            config=cfg,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=rng(device),
            history=history,
        )
        store.write(f"training/epoch-{epoch:03d}", "pt", saved)
    if saved is None:
        raise ValueError("no completed adapter epoch")
    return saved


def compare_state(a: Any, b: Any, path: str = "root") -> None:
    """Compare complete recovery including optimizer leaves and all RNG domains."""
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("recovery shape/dtype " + path)
        if a.is_floating_point():
            if not torch.allclose(a.cpu(), b.cpu(), atol=1e-4, rtol=1e-3):
                raise ValueError("recovery float mismatch " + path)
        elif not torch.equal(a.cpu(), b.cpu()):
            raise ValueError("recovery exact mismatch " + path)
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b):
            raise ValueError("recovery array mismatch " + path)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("recovery keys " + path)
        for k in a:
            compare_state(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise ValueError("recovery sequence " + path)
        for i, (x, y) in enumerate(zip(a, b)):
            compare_state(x, y, path + "/" + str(i))
    elif isinstance(a, float):
        if not np.isclose(a, b, atol=1e-4, rtol=1e-3):
            raise ValueError("recovery scalar " + path)
    elif a != b:
        raise ValueError("recovery exact " + path)
