"""Oracle-state endpoint-response training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .teacher import VelocityUNet, fit_scalar_response, load_teacher, select_device, teacher_intervention_responses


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
        inputs = torch.stack((state[start : start + batch_size], delta[start : start + batch_size]), dim=1).to(device)
        times = torch.full((len(inputs),), intervention_time, device=device)
        outputs.append(model(inputs, times)[:, 0].cpu())
    return torch.cat(outputs)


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
        metrics = {"epoch": float(epoch), "train_loss": total / count, "development_loss": development_loss}
        history.append(metrics)
        if development_loss < best_loss:
            best_loss = development_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if progress:
            print(f"epoch {epoch:03d}/{epochs:03d} train={metrics['train_loss']:.6f} development={development_loss:.6f}")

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


def load_response(checkpoint_path: Path, device: torch.device) -> tuple[VelocityUNet, dict[str, object]]:
    """Load a response checkpoint without enabling arbitrary pickle objects."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = VelocityUNet(int(checkpoint["base_channels"]), input_channels=2).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {key: value for key, value in checkpoint.items() if key != "model_state"}
