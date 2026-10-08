"""Small rectified-flow teacher used by the positioned-disk experiment."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .guidance import position_loss


def select_device(name: str = "auto") -> torch.device:
    """Select CUDA, then Apple MPS, then CPU, unless explicitly requested."""
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10_000) * torch.arange(half, device=times.device, dtype=times.dtype) / (half - 1)
        )
        angles = times[:, None] * frequencies[None] * 2 * math.pi
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, time_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_channels, output_channels)
        self.norm2 = nn.GroupNorm(8, output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(self, inputs: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(inputs)


class VelocityUNet(nn.Module):
    """Compact time-conditioned U-Net for 32×32 single-channel velocity fields."""

    def __init__(self, base_channels: int = 32, input_channels: int = 1) -> None:
        super().__init__()
        if base_channels % 8:
            raise ValueError("base_channels must be divisible by 8")
        time_channels = base_channels * 4
        self.time_embedding = nn.Sequential(
            TimeEmbedding(base_channels),
            nn.Linear(base_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.input = nn.Conv2d(input_channels, base_channels, 3, padding=1)
        self.encoder = ResidualBlock(base_channels, base_channels, time_channels)
        self.down = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.middle1 = ResidualBlock(base_channels * 2, base_channels * 2, time_channels)
        self.middle2 = ResidualBlock(base_channels * 2, base_channels * 2, time_channels)
        self.up = nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        self.decoder = ResidualBlock(base_channels * 2, base_channels, time_channels)
        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv2d(base_channels, 1, 3, padding=1)

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        time_embedding = self.time_embedding(times)
        skip = self.encoder(self.input(images), time_embedding)
        hidden = self.middle1(self.down(skip), time_embedding)
        hidden = self.middle2(hidden, time_embedding)
        hidden = F.interpolate(hidden, scale_factor=2, mode="nearest")
        hidden = self.up(hidden)
        hidden = self.decoder(torch.cat((hidden, skip), dim=1), time_embedding)
        return self.output(F.silu(self.output_norm(hidden)))


def flow_matching_batch(
    clean: torch.Tensor,
    *,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample the linear rectified-flow path from Gaussian noise to clean data."""
    if seed is None:
        noise = torch.randn_like(clean)
        times = torch.rand(clean.shape[0], device=clean.device, dtype=clean.dtype)
    else:
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype).to(clean.device)
        times = torch.rand(clean.shape[0], generator=generator, dtype=clean.dtype).to(clean.device)
    expanded_times = times[:, None, None, None]
    noisy = (1 - expanded_times) * noise + expanded_times * clean
    return noisy, times, clean - noise


def _loss(model: nn.Module, clean: torch.Tensor, seed: int | None = None) -> torch.Tensor:
    noisy, times, velocity = flow_matching_batch(clean, seed=seed)
    return F.mse_loss(model(noisy, times), velocity)


@torch.no_grad()
def sample_flow(
    model: nn.Module,
    *,
    count: int,
    steps: int,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
) -> torch.Tensor:
    """Integrate the learned velocity with midpoint Euler steps."""
    if count < 1 or steps < 1:
        raise ValueError("count and steps must be positive")
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((count, 1, 32, 32), generator=generator)
    model.eval()
    step_size = 1.0 / steps
    batches: list[torch.Tensor] = []
    for start in range(0, count, batch_size):
        samples = noise[start : start + batch_size].to(device)
        for index in range(steps):
            times = torch.full((len(samples),), (index + 0.5) * step_size, device=device)
            samples = samples + step_size * model(samples, times)
        batches.append(samples[:, 0].clamp(0, 1).cpu())
    return torch.cat(batches)


def teacher_intervention_endpoint(
    model: nn.Module,
    *,
    targets: torch.Tensor,
    steps: int,
    intervention_time: float,
    guidance_strength: float,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Integrate one guided trajectory without also replaying an unguided path."""
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must have shape (N, 2)")
    if steps < 1 or not 0 < intervention_time < 1:
        raise ValueError("steps must be positive and intervention_time must be inside (0, 1)")
    intervention_step = round(intervention_time * steps)
    if not math.isclose(intervention_step / steps, intervention_time, abs_tol=1e-9):
        raise ValueError("intervention_time must align with a sampling boundary")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((len(targets), 1, 32, 32), generator=generator)
    step_size = 1.0 / steps
    model.eval()
    endpoint_batches: list[torch.Tensor] = []
    delta_batches: list[torch.Tensor] = []
    state_batches: list[torch.Tensor] = []
    for start in range(0, len(targets), batch_size):
        samples = noise[start : start + batch_size].to(device)
        batch_targets = targets[start : start + batch_size].to(
            device=device, dtype=samples.dtype
        )
        delta = torch.zeros_like(samples)
        state = torch.zeros_like(samples)
        for index in range(steps):
            times = torch.full(
                (len(samples),), (index + 0.5) * step_size, device=device
            )
            with torch.no_grad():
                samples = samples + step_size * model(samples, times)
            if index + 1 == intervention_step:
                state = samples.detach()
                if guidance_strength:
                    samples = state.requires_grad_(True)
                    tau = torch.full(
                        (len(samples),), intervention_time, device=device
                    )
                    clean_estimate = samples + (1 - intervention_time) * model(
                        samples, tau
                    )
                    loss = position_loss(clean_estimate, batch_targets) * len(samples)
                    gradient, = torch.autograd.grad(loss, samples)
                    delta = -guidance_strength * gradient
                    samples = (samples + delta).detach()
        endpoint_batches.append(samples[:, 0].detach().cpu())
        delta_batches.append(delta[:, 0].detach().cpu())
        state_batches.append(state[:, 0].detach().cpu())
    return {
        "endpoint": torch.cat(endpoint_batches),
        "delta": torch.cat(delta_batches),
        "state": torch.cat(state_batches),
    }


def teacher_intervention_responses(
    model: nn.Module,
    *,
    targets: torch.Tensor,
    steps: int,
    intervention_time: float,
    guidance_strength: float,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Return raw endpoints, internal perturbations, and propagated responses."""
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must have shape (N, 2)")
    if steps < 1 or not 0 < intervention_time < 1:
        raise ValueError("steps must be positive and intervention_time must be inside (0, 1)")
    intervention_step = round(intervention_time * steps)
    if not math.isclose(intervention_step / steps, intervention_time, abs_tol=1e-9):
        raise ValueError("intervention_time must align with a sampling boundary")

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((len(targets), 1, 32, 32), generator=generator)
    step_size = 1.0 / steps
    model.eval()
    unguided_batches: list[torch.Tensor] = []
    guided_batches: list[torch.Tensor] = []
    delta_batches: list[torch.Tensor] = []
    state_batches: list[torch.Tensor] = []

    for start in range(0, len(targets), batch_size):
        initial = noise[start : start + batch_size].to(device)
        batch_targets = targets[start : start + batch_size].to(device=device, dtype=initial.dtype)
        unguided = initial.clone()
        guided = initial.clone()
        delta = torch.zeros_like(initial)
        for index in range(steps):
            times = torch.full((len(initial),), (index + 0.5) * step_size, device=device)
            with torch.no_grad():
                unguided = unguided + step_size * model(unguided, times)
                guided = guided + step_size * model(guided, times)
            if index + 1 == intervention_step:
                state = guided.detach()
                if not guidance_strength:
                    continue
                guided = state.requires_grad_(True)
                tau = torch.full((len(initial),), intervention_time, device=device)
                clean_estimate = guided + (1 - intervention_time) * model(guided, tau)
                loss = position_loss(clean_estimate, batch_targets) * len(initial)
                gradient, = torch.autograd.grad(loss, guided)
                delta = -guidance_strength * gradient
                guided = (guided + delta).detach()
        unguided_batches.append(unguided[:, 0].cpu())
        guided_batches.append(guided[:, 0].cpu())
        delta_batches.append(delta[:, 0].cpu())
        state_batches.append(state[:, 0].cpu())
    unguided_result = torch.cat(unguided_batches)
    guided_result = torch.cat(guided_batches)
    return {
        "unguided": unguided_result,
        "guided": guided_result,
        "delta": torch.cat(delta_batches),
        "state": torch.cat(state_batches),
        "response": guided_result - unguided_result,
    }


def fit_scalar_response(delta: torch.Tensor, response: torch.Tensor) -> float:
    """Fit the least-squares scalar mapping an internal perturbation to endpoint response."""
    denominator = torch.sum(delta.double() ** 2)
    if float(denominator) == 0:
        return 0.0
    return float(torch.sum(delta.double() * response.double()) / denominator)


def _dataset(path: Path, limit: int | None) -> torch.Tensor:
    with np.load(path) as split:
        images = split["images"][:limit]
    return torch.from_numpy(images[:, None])


def _validation_loss(model: nn.Module, images: torch.Tensor, device: torch.device, batch_size: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for index, (clean,) in enumerate(DataLoader(TensorDataset(images), batch_size=batch_size)):
            clean = clean.to(device)
            loss = _loss(model, clean, seed=90_000 + index)
            total += float(loss) * len(clean)
            count += len(clean)
    return total / count


def train_teacher(
    data_dir: Path,
    checkpoint_path: Path,
    *,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    device_name: str = "auto",
    base_channels: int = 32,
    limit: int | None = None,
    seed: int = 17,
    progress: bool = False,
) -> list[dict[str, float]]:
    """Train the toy rectified-flow teacher and save a self-describing checkpoint."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(seed)
    device = select_device(device_name)
    train_images = _dataset(data_dir / "train.npz", limit)
    validation_images = _dataset(data_dir / "validation.npz", limit)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_images),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = VelocityUNet(base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for (clean,) in loader:
            clean = clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, clean)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(clean)
            count += len(clean)
        metrics = {
            "epoch": float(epoch),
            "train_loss": total / count,
            "validation_loss": _validation_loss(model, validation_images, device, batch_size),
        }
        history.append(metrics)
        if progress:
            print(
                f"epoch {epoch:03d}/{epochs:03d} "
                f"train={metrics['train_loss']:.6f} validation={metrics['validation_loss']:.6f}"
            )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "base_channels": base_channels,
        "image_size": 32,
        "seed": seed,
        "history": history,
        "model_state": model.state_dict(),
    }
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    return history


def load_teacher(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[VelocityUNet, dict[str, object]]:
    """Load a teacher checkpoint without enabling arbitrary pickle objects."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = VelocityUNet(int(checkpoint["base_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    metadata = {key: value for key, value in checkpoint.items() if key != "model_state"}
    return model, metadata
