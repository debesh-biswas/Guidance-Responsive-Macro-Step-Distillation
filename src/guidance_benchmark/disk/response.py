"""Oracle-state endpoint-response training."""

from __future__ import annotations

from guidance_benchmark.core.io import _atomic_torch_save

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from guidance_benchmark.disk.evaluation import evaluate_predictions
from guidance_benchmark.core.models import VelocityUNet
from guidance_benchmark.disk.teacher import (
    fit_scalar_response,
    load_teacher,
    teacher_intervention_responses,
)
from guidance_benchmark.core.devices import select_device


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def predict_response(
    model: nn.Module,
    state: torch.Tensor,
    delta: torch.Tensor,
    intervention_time: float,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    """Predict endpoint responses in bounded batches."""
    model.eval()
    outputs: list[torch.Tensor] = []
    for start in range(0, len(state), batch_size):
        inputs = torch.stack(
            (state[start : start + batch_size], delta[start : start + batch_size]),
            dim=1,
        ).to(device)
        times = torch.full((len(inputs),), intervention_time, device=device)
        outputs.append(model(inputs, times)[:, 0].cpu())
    return torch.cat(outputs)


def soft_dice_endpoint_loss(
    predicted: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Measure differentiable endpoint overlap after evaluation-range clamping."""
    predicted = predicted.clamp(0, 1).flatten(1)
    target = target.clamp(0, 1).flatten(1)
    numerator = 2 * torch.sum(predicted * target, dim=1) + 1e-6
    denominator = torch.sum(predicted**2, dim=1) + torch.sum(target**2, dim=1) + 1e-6
    return torch.mean(1 - numerator / denominator)


def train_structure_aware_response(
    data_dir: Path,
    teacher_checkpoint: Path,
    checkpoint_path: Path,
    *,
    loss_weights: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1),
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    base_channels: int = 32,
    train_limit: int | None = None,
    development_count: int = 200,
    steps: int = 50,
    intervention_time: float = 0.5,
    guidance_strength: float = 200.0,
    train_seed: int = 101,
    development_seed: int = 103,
    seed: int = 41,
    device_name: str = "auto",
    progress: bool = False,
    recovery_checkpoint_path: Path | None = None,
    pair_provider: Callable[..., dict[str, torch.Tensor]] | None = None,
    recovery_provenance: dict[str, object] | None = None,
    epoch_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Train fixed candidates, resuming an exact per-epoch recovery checkpoint.

    An injected pair provider may implement another registered intervention;
    its immutable provenance becomes part of recovery validation. The default
    preserves E2's single-impulse protocol and checkpoint format.
    """
    if epochs < 1 or batch_size < 1 or development_count < 1:
        raise ValueError("epochs, batch_size, and development_count must be positive")
    if not loss_weights or any(weight < 0 for weight in loss_weights):
        raise ValueError("loss_weights must contain nonnegative values")
    with np.load(data_dir / "train.npz") as split:
        train_targets = torch.from_numpy(split["centers"][:train_limit])
    with np.load(data_dir / "validation_targets.npz") as split:
        if development_count > len(split["targets"]):
            raise ValueError("development_count exceeds available validation targets")
        development_targets_np = split["targets"][:development_count]
        development_ids = split["sample_ids"][:development_count]
    development_targets = torch.from_numpy(development_targets_np)

    device = select_device(device_name)
    recovery_config: dict[str, object] = {
        "train_sha256": _file_sha256(data_dir / "train.npz"),
        "validation_sha256": _file_sha256(data_dir / "validation_targets.npz"),
        "teacher_checkpoint_sha256": _file_sha256(teacher_checkpoint),
        "loss_weights": [float(weight) for weight in loss_weights],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "base_channels": base_channels,
        "train_limit": train_limit,
        "development_count": development_count,
        "steps": steps,
        "intervention_time": intervention_time,
        "guidance_strength": guidance_strength,
        "train_seed": train_seed,
        "development_seed": development_seed,
        "seed": seed,
        "device_name": device_name,
    }
    recovery: dict[str, object] | None = None
    if recovery_provenance is not None:
        recovery_config["pair_provider_provenance"] = recovery_provenance
    provider = (
        pair_provider if pair_provider is not None else teacher_intervention_responses
    )
    if recovery_checkpoint_path is not None and recovery_checkpoint_path.exists():
        recovery = torch.load(
            recovery_checkpoint_path, map_location=device, weights_only=True
        )
        if recovery.get("format_version") != 1:
            raise ValueError("unsupported structure-aware recovery checkpoint format")
        if recovery.get("config") != recovery_config:
            raise ValueError(
                "recovery checkpoint configuration does not match this run"
            )
        candidate_index = int(recovery["candidate_index"])
        if not 0 <= candidate_index <= len(loss_weights):
            raise ValueError("recovery checkpoint candidate index is out of range")
        if progress:
            print(
                f"resuming recovery checkpoint at candidate {candidate_index + 1} "
                f"epoch {int(recovery['next_epoch'])}",
                flush=True,
            )

    teacher, _ = load_teacher(teacher_checkpoint, device)
    training = provider(
        teacher,
        targets=train_targets,
        steps=steps,
        intervention_time=intervention_time,
        guidance_strength=guidance_strength,
        device=device,
        seed=train_seed,
        batch_size=batch_size,
    )
    development = provider(
        teacher,
        targets=development_targets,
        steps=steps,
        intervention_time=intervention_time,
        guidance_strength=guidance_strength,
        device=device,
        seed=development_seed,
        batch_size=batch_size,
    )

    scalar = fit_scalar_response(training["delta"], training["response"])
    scalar_response = scalar * development["delta"]
    scalar_evaluation = evaluate_predictions(
        (development["unguided"] + scalar_response).clamp(0, 1).numpy(),
        development_targets_np,
        development_ids,
    )
    scalar_development = {
        "response_mse": float(F.mse_loss(scalar_response, development["response"])),
        "constraint_satisfaction_rate": scalar_evaluation[
            "constraint_satisfaction_rate"
        ],
        "valid_image_rate": scalar_evaluation["valid_image_rate"],
    }

    inputs = torch.stack((training["state"], training["delta"]), dim=1)
    response_targets = training["response"][:, None]
    unguided_endpoints = training["unguided"][:, None]
    guided_endpoints = training["guided"][:, None]
    dataset = TensorDataset(
        inputs, response_targets, unguided_endpoints, guided_endpoints
    )
    candidate_histories: list[dict[str, object]] = (
        list(recovery["candidate_histories"]) if recovery is not None else []
    )
    best_key = (
        tuple(recovery["best_key"])
        if recovery is not None and recovery["best_key"] is not None
        else None
    )
    best_state: dict[str, torch.Tensor] | None = (
        recovery["best_state"] if recovery is not None else None
    )
    selected: dict[str, object] | None = (
        recovery["selected"] if recovery is not None else None
    )
    resume_candidate_index = (
        int(recovery["candidate_index"]) if recovery is not None else 0
    )

    for candidate_index, loss_weight in enumerate(loss_weights):
        if candidate_index < resume_candidate_index:
            continue
        torch.manual_seed(seed)
        loader_generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=loader_generator,
        )
        model = VelocityUNet(base_channels, input_channels=2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        history: list[dict[str, object]] = []
        next_epoch = 1
        if recovery is not None and candidate_index == resume_candidate_index:
            next_epoch = int(recovery["next_epoch"])
            history = list(recovery["current_history"])
            if next_epoch > 1:
                model.load_state_dict(recovery["model_state"])
                optimizer.load_state_dict(recovery["optimizer_state"])
                loader_generator.set_state(recovery["loader_generator_state"].cpu())
                torch.set_rng_state(recovery["torch_rng_state"].cpu())
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in recovery["cuda_rng_states"]]
                    )
        for epoch in range(next_epoch, epochs + 1):
            model.train()
            total_loss = 0.0
            total_mse = 0.0
            total_dice = 0.0
            count = 0
            for batch_inputs, batch_response, batch_unguided, batch_guided in loader:
                batch_inputs = batch_inputs.to(device)
                batch_response = batch_response.to(device)
                batch_unguided = batch_unguided.to(device)
                batch_guided = batch_guided.to(device)
                times = torch.full(
                    (len(batch_inputs),), intervention_time, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                predicted = model(batch_inputs, times)
                mse = F.mse_loss(predicted, batch_response)
                dice = soft_dice_endpoint_loss(batch_unguided + predicted, batch_guided)
                loss = mse + loss_weight * dice
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch_inputs)
                total_mse += float(mse.detach()) * len(batch_inputs)
                total_dice += float(dice.detach()) * len(batch_inputs)
                count += len(batch_inputs)

            predicted_development = predict_response(
                model,
                development["state"],
                development["delta"],
                intervention_time,
                device,
                batch_size,
            )
            development_mse = float(
                F.mse_loss(predicted_development, development["response"])
            )
            evaluated = evaluate_predictions(
                (development["unguided"] + predicted_development).clamp(0, 1).numpy(),
                development_targets_np,
                development_ids,
            )
            eligible = (
                development_mse < scalar_development["response_mse"]
                and evaluated["constraint_satisfaction_rate"]
                > scalar_development["constraint_satisfaction_rate"]
                and evaluated["valid_image_rate"]
                >= scalar_development["valid_image_rate"] - 0.02
            )
            metrics: dict[str, object] = {
                "epoch": epoch,
                "train_loss": total_loss / count,
                "train_response_mse": total_mse / count,
                "train_soft_dice_loss": total_dice / count,
                "development_response_mse": development_mse,
                "development_constraint_satisfaction_rate": evaluated[
                    "constraint_satisfaction_rate"
                ],
                "development_valid_image_rate": evaluated["valid_image_rate"],
                "eligible": eligible,
            }
            history.append(metrics)
            if eligible:
                key = (
                    -float(evaluated["valid_image_rate"]),
                    development_mse,
                    float(loss_weight),
                    epoch,
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    }
                    selected = {
                        "loss_weight": float(loss_weight),
                        "epoch": epoch,
                        "development_response_mse": development_mse,
                        "development_constraint_satisfaction_rate": evaluated[
                            "constraint_satisfaction_rate"
                        ],
                        "development_valid_image_rate": evaluated["valid_image_rate"],
                    }
            if progress:
                print(
                    f"lambda={loss_weight:.2f} epoch {epoch:03d}/{epochs:03d} "
                    f"mse={development_mse:.6f} "
                    f"csr={evaluated['constraint_satisfaction_rate']:.3f} "
                    f"valid={evaluated['valid_image_rate']:.3f} eligible={eligible}",
                    flush=True,
                )
            if recovery_checkpoint_path is not None:
                _atomic_torch_save(
                    {
                        "format_version": 1,
                        "config": recovery_config,
                        "candidate_index": candidate_index,
                        "next_epoch": epoch + 1,
                        "candidate_histories": candidate_histories,
                        "current_history": history,
                        "best_key": list(best_key) if best_key is not None else None,
                        "best_state": best_state,
                        "selected": selected,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "loader_generator_state": loader_generator.get_state(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_states": torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else [],
                    },
                    recovery_checkpoint_path,
                )
            if epoch_callback is not None:
                epoch_callback({"loss_weight": float(loss_weight), **metrics})
        candidate_histories.append(
            {"loss_weight": float(loss_weight), "history": history}
        )
        if recovery_checkpoint_path is not None:
            _atomic_torch_save(
                {
                    "format_version": 1,
                    "config": recovery_config,
                    "candidate_index": candidate_index + 1,
                    "next_epoch": 1,
                    "candidate_histories": candidate_histories,
                    "current_history": [],
                    "best_key": list(best_key) if best_key is not None else None,
                    "best_state": best_state,
                    "selected": selected,
                    "model_state": None,
                    "optimizer_state": None,
                    "loader_generator_state": None,
                    "torch_rng_state": None,
                    "cuda_rng_states": [],
                },
                recovery_checkpoint_path,
            )

    metadata: dict[str, object] = {
        "format_version": 2,
        "base_channels": base_channels,
        "input_channels": 2,
        "intervention_time": intervention_time,
        "guidance_strength": guidance_strength,
        "seed": seed,
        "fitted_scalar": scalar,
        "loss_weights": [float(weight) for weight in loss_weights],
        "scalar_development": scalar_development,
        "candidate_histories": candidate_histories,
        "selected": selected,
        "resumed_from_recovery": recovery is not None,
    }
    if selected is not None and best_state is not None:
        checkpoint = metadata | {"model_state": best_state}
        _atomic_torch_save(checkpoint, checkpoint_path)
    return metadata


def train_response(
    data_dir: Path,
    teacher_checkpoint: Path,
    checkpoint_path: Path,
    *,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    base_channels: int = 32,
    train_limit: int | None = None,
    development_count: int = 200,
    steps: int = 50,
    intervention_time: float = 0.5,
    guidance_strength: float = 200.0,
    train_seed: int = 101,
    development_seed: int = 103,
    seed: int = 41,
    device_name: str = "auto",
    progress: bool = False,
) -> list[dict[str, float]]:
    """Train a response U-Net and save the best development checkpoint."""
    if epochs < 1 or batch_size < 1 or development_count < 1:
        raise ValueError("epochs, batch_size, and development_count must be positive")
    with np.load(data_dir / "train.npz") as split:
        train_targets = torch.from_numpy(split["centers"][:train_limit])
    with np.load(data_dir / "validation_targets.npz") as split:
        if development_count > len(split["targets"]):
            raise ValueError("development_count exceeds available validation targets")
        development_targets = torch.from_numpy(split["targets"][:development_count])

    torch.manual_seed(seed)
    device = select_device(device_name)
    teacher, _ = load_teacher(teacher_checkpoint, device)
    training = teacher_intervention_responses(
        teacher,
        targets=train_targets,
        steps=steps,
        intervention_time=intervention_time,
        guidance_strength=guidance_strength,
        device=device,
        seed=train_seed,
        batch_size=batch_size,
    )
    development = teacher_intervention_responses(
        teacher,
        targets=development_targets,
        steps=steps,
        intervention_time=intervention_time,
        guidance_strength=guidance_strength,
        device=device,
        seed=development_seed,
        batch_size=batch_size,
    )

    inputs = torch.stack((training["state"], training["delta"]), dim=1)
    targets = training["response"][:, None]
    loader = DataLoader(
        TensorDataset(inputs, targets),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = VelocityUNet(base_channels, input_channels=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            times = torch.full((len(batch_inputs),), intervention_time, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch_inputs, times), batch_targets)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch_inputs)
            count += len(batch_inputs)
        predicted = predict_response(
            model,
            development["state"],
            development["delta"],
            intervention_time,
            device,
            batch_size,
        )
        development_loss = float(F.mse_loss(predicted, development["response"]))
        metrics = {
            "epoch": float(epoch),
            "train_loss": total / count,
            "development_loss": development_loss,
        }
        history.append(metrics)
        if development_loss < best_loss:
            best_loss = development_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        if progress:
            print(
                f"epoch {epoch:03d}/{epochs:03d} train={metrics['train_loss']:.6f} development={development_loss:.6f}"
            )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "base_channels": base_channels,
        "input_channels": 2,
        "intervention_time": intervention_time,
        "guidance_strength": guidance_strength,
        "seed": seed,
        "best_epoch": best_epoch,
        "fitted_scalar": fit_scalar_response(training["delta"], training["response"]),
        "history": history,
        "model_state": best_state,
    }
    scalar = checkpoint["fitted_scalar"]
    checkpoint["training_response_mse"] = {
        "identity": float(F.mse_loss(training["delta"], training["response"])),
        "scalar": float(F.mse_loss(scalar * training["delta"], training["response"])),
    }
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    return history


def load_response(
    checkpoint_path: Path, device: torch.device
) -> tuple[VelocityUNet, dict[str, object]]:
    """Load a response checkpoint without enabling arbitrary pickle objects."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = VelocityUNet(int(checkpoint["base_channels"]), input_channels=2).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        key: value for key, value in checkpoint.items() if key != "model_state"
    }
