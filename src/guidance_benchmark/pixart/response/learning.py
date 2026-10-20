"""Deterministic epoch-boundary response training and validated recovery."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response.protocol import inputs
from guidance_benchmark.pixart.response.storage import Artifacts


def tensors(
    pairs: list[dict[str, np.ndarray]], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if not pairs:
        raise ValueError("nonempty pairs required")
    x = torch.from_numpy(np.stack([inputs(p) for p in pairs])).to(device)
    y = torch.from_numpy(np.stack([p["response"] for p in pairs])).float().to(device)
    if y.shape != (len(x), 4, *x.shape[2:]) or not torch.isfinite(y).all():
        raise ValueError("invalid response targets")
    return x, y


def train(
    store: Artifacts,
    seed: int,
    pairs: list[dict[str, np.ndarray]],
    development: list[dict[str, np.ndarray]],
    cfg: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ResponseNet(cfg["channels"], cfg["blocks"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    history: list[dict[str, Any]] = []
    # Validate every completed epoch before recovery; an orphan partial save is ignored.
    for epoch in range(1, cfg["epochs"] + 1):
        saved = store.read(f"training/{seed}/epoch-{epoch:03d}", "pt")
        if saved is None:
            break
        if (
            saved["seed"] != seed
            or saved["epoch"] != epoch
            or saved["config"] != cfg
            or saved["history"][:-1] != history
        ):
            raise ValueError("checkpoint seed/epoch/config/history mismatch")
        history = saved["history"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    x, y = tensors(pairs, device)
    dx, dy = tensors(development, device)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        order = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(seed * 1000 + epoch)
        )
        total = 0.0
        model.train()
        for index in order.split(cfg["batch"]):
            index = index.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x[index]) - y[index]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) * len(index)
        model.eval()
        with torch.no_grad():
            dev = (
                sum(
                    float(
                        (model(dx[i : i + cfg["batch"]]) - dy[i : i + cfg["batch"]])
                        .square()
                        .sum()
                    )
                    for i in range(0, len(dx), cfg["batch"])
                )
                / dy.numel()
            )
        if not np.isfinite(dev):
            raise ValueError("nonfinite development MSE")
        history.append(dict(epoch=epoch, train_mse=total / len(x), dev_mse=dev))
        store.write(
            f"training/{seed}/epoch-{epoch:03d}",
            "pt",
            dict(
                seed=seed,
                epoch=epoch,
                config=cfg,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                history=history,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            ),
        )
    return history


def restore(
    store: Artifacts, seed: int, epoch: int, cfg: dict[str, Any], device: str
) -> ResponseNet:
    saved = store.read(f"training/{seed}/epoch-{epoch:03d}", "pt")
    if (
        saved is None
        or saved["seed"] != seed
        or saved["epoch"] != epoch
        or saved["config"] != cfg
    ):
        raise ValueError("selected checkpoint mismatch")
    model = ResponseNet(cfg["channels"], cfg["blocks"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()
