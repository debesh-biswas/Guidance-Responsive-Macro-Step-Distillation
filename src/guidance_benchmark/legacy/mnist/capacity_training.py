"""E8 AdamW/warmup training and exact atomic recovery, independent of E1-E7."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.legacy.mnist.capacity_unet import CapacityUNet, UNetConfig
from guidance_benchmark.legacy.mnist.mnist import (
    alpha_schedule,
    image_tensor,
    log,
    noisy_batch,
)
from guidance_benchmark.legacy.mnist.mnist_data import file_hash
from guidance_benchmark.core.io import _atomic_torch_save


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    milestones: tuple[int, ...] = (20, 50, 100)
    batch_size: int = 128
    learning_rate: float = 2e-4
    warmup_steps: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    diffusion_steps: int = 1000

    def validate(self) -> None:
        if (
            self.epochs < 1
            or self.epochs > 100
            or self.batch_size < 1
            or self.warmup_steps < 1
            or not self.milestones
            or self.milestones != tuple(sorted(set(self.milestones)))
            or self.milestones[0] < 1
            or self.milestones[-1] != self.epochs
            or self.diffusion_steps < 2
            or self.learning_rate <= 0
            or self.weight_decay < 0
            or self.grad_clip <= 0
            or not 0 <= self.ema_decay < 1
        ):
            raise ValueError("invalid E8 training configuration")
        if not all(
            math.isfinite(v)
            for v in (
                self.learning_rate,
                self.weight_decay,
                self.grad_clip,
                self.ema_decay,
            )
        ):
            raise ValueError("nonfinite E8 configuration")


def normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def array_hash(value: np.ndarray) -> str:
    if (
        value.ndim != 3
        or value.shape[1:] != (28, 28)
        or value.dtype != np.uint8
        or not len(value)
    ):
        raise ValueError("expected nonempty uint8 N,28,28 images")
    return hashlib.sha256(value.tobytes()).hexdigest()


def train_teacher(
    family: str,
    train_raw: np.ndarray,
    dev_raw: np.ndarray,
    *,
    root: Path,
    architecture: UNetConfig,
    config: TrainingConfig,
    provenance: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    config.validate()
    architecture.validate()
    if family not in ("flow", "diffusion"):
        raise ValueError("unknown E8 family")
    fingerprint = normalized(
        {
            "family": family,
            "architecture": asdict(architecture),
            "training": asdict(config),
            "provenance": provenance,
            "train_sha256": array_hash(train_raw),
            "dev_sha256": array_hash(dev_raw),
        }
    )
    metadata_path = root / f"{family}-training.json"
    recovery_path = root / f"{family}-recovery.pt"

    def verify(records: dict[str, Any]) -> None:
        for epoch, record in records.items():
            path = root / f"{family}-epoch-{epoch}.pt"
            if not path.exists() or file_hash(path) != record["sha256"]:
                raise ValueError("E8 snapshot integrity mismatch")

    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["fingerprint"] != fingerprint:
            raise ValueError(
                "E8 completed training configuration/input/source mismatch"
            )
        if len(metadata["history"]) != config.epochs or set(metadata["snapshots"]) != {
            str(e) for e in config.milestones
        }:
            raise ValueError("E8 completed history/snapshots mismatch")
        verify(metadata["snapshots"])
        return metadata
    torch.manual_seed(301)
    model = CapacityUNet(architecture).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    noise = torch.Generator().manual_seed(307 if family == "flow" else 311)
    shuffle = torch.Generator().manual_seed(313)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_raw.copy())),
        batch_size=config.batch_size,
        shuffle=True,
        generator=shuffle,
    )
    alpha = alpha_schedule(config.diffusion_steps, device)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    history: list[dict[str, Any]] = []
    snapshots: dict[str, Any] = {}
    first_epoch, global_step = 1, 0
    started = datetime.now(timezone.utc).isoformat()
    if recovery_path.exists():
        saved = torch.load(recovery_path, map_location=device, weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("E8 recovery configuration/input/source mismatch")
        verify(saved["snapshots"])
        first_epoch, global_step = saved["next_epoch"], saved["global_step"]
        history, snapshots = saved["history"], saved["snapshots"]
        if (
            len(history) != first_epoch - 1
            or not 1 <= first_epoch <= config.epochs + 1
            or global_step != (first_epoch - 1) * len(loader)
        ):
            raise ValueError("E8 recovery epoch/optimizer-step mismatch")
        if set(snapshots) != {str(e) for e in config.milestones if e < first_epoch}:
            raise ValueError("E8 recovery missing milestone")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema = saved["ema"]
        noise.set_state(saved["noise_rng"].cpu())
        shuffle.set_state(saved["loader_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        started = saved["started_at"]
    for epoch in range(first_epoch, config.epochs + 1):
        model.train()
        loss_sum, train_seconds, samples, max_grad = 0.0, 0.0, 0, 0.0
        for (raw,) in loader:
            begin = time.perf_counter()
            learning_rate = config.learning_rate * min(
                1.0, (global_step + 1) / config.warmup_steps
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            clean = image_tensor(raw, device, teacher=True)
            noisy, times, target = noisy_batch(clean, family, noise, alpha)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(noisy, times), target)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite E8 training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    ema[name].mul_(config.ema_decay).add_(
                        value, alpha=1 - config.ema_decay
                    )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds += time.perf_counter() - begin
            loss_sum += float(loss.detach()) * len(raw)
            max_grad = max(max_grad, float(norm))
            samples += len(raw)
            global_step += 1
        current = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        model.load_state_dict(ema)
        model.eval()
        validation_noise = torch.Generator().manual_seed(401)
        validation_loss = 0.0
        with torch.no_grad():
            for index in range(0, len(dev_raw), config.batch_size):
                clean = image_tensor(
                    dev_raw[index : index + config.batch_size], device, teacher=True
                )
                noisy, times, target = noisy_batch(
                    clean, family, validation_noise, alpha
                )
                validation_loss += float(F.mse_loss(model(noisy, times), target)) * len(
                    clean
                )
        validation_loss /= len(dev_raw)
        if not math.isfinite(validation_loss):
            raise ValueError("nonfinite E8 validation loss")
        model.load_state_dict(current)
        history.append(
            {
                "epoch": epoch,
                "training_loss": loss_sum / samples,
                "validation_loss": validation_loss,
                "global_step": global_step,
                "learning_rate": learning_rate,
                "max_unclipped_grad_norm": max_grad,
                "training_seconds": train_seconds,
                "training_samples": samples,
            }
        )
        if epoch in config.milestones:
            path = root / f"{family}-epoch-{epoch}.pt"
            _atomic_torch_save(
                {
                    "fingerprint": fingerprint,
                    "epoch": epoch,
                    "model_state": {
                        name: value.detach().cpu().clone()
                        for name, value in ema.items()
                    },
                },
                path,
            )
            snapshots[str(epoch)] = {"sha256": file_hash(path), "metrics": history[-1]}
        _atomic_torch_save(
            {
                "fingerprint": fingerprint,
                "next_epoch": epoch + 1,
                "global_step": global_step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema,
                "history": history,
                "snapshots": snapshots,
                "started_at": started,
                "noise_rng": noise.get_state(),
                "loader_rng": shuffle.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
            },
            recovery_path,
        )
        log("e8_epoch_checkpoint", family=family, **history[-1])
    verify(snapshots)
    metadata = {
        "fingerprint": fingerprint,
        "history": history,
        "snapshots": snapshots,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "started_at": started,
        "ended_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(metadata, metadata_path)
    return metadata
