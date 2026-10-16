"""E6 MNIST teachers, independent classifiers, sampling and quality proxies."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

from guidance_benchmark.core.source_paths import source_path

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from guidance_benchmark.core.io import _atomic_json, _atomic_npz, _atomic_text
from guidance_benchmark.core.statistics import _wilson_interval
from guidance_benchmark.legacy.mnist.mnist_data import file_hash, split_indices
from guidance_benchmark.core.io import _atomic_torch_save
from guidance_benchmark.core.models import VelocityUNet
from guidance_benchmark.core.devices import select_device

LOGGER = logging.getLogger(__name__)


def log(status: str, **details: object) -> None:
    LOGGER.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": status,
                **details,
            },
            allow_nan=False,
        )
    )


@dataclass(frozen=True)
class MnistConfig:
    classifier_epochs: int = 10
    teacher_epochs: int = 20
    batch_size: int = 128
    base_channels: int = 32
    guidance_width: int = 32
    evaluator_width: int = 48
    learning_rate: float = 0.001
    ema_decay: float = 0.999
    steps: int = 50
    diffusion_steps: int = 1000
    reference_per_class: int = 200
    development_count: int = 500
    confirmation_count: int = 1000
    development_seeds: tuple[int, ...] = (131, 137, 139)
    confirmation_seeds: tuple[int, ...] = (149, 151, 157)
    guidance_times: tuple[float, ...] = (0.3, 0.5, 0.7)
    strengths: tuple[float, ...] = (0.005, 0.02, 0.05, 0.1)
    minimum_accuracy: float = 0.98
    minimum_quality: float = 0.80
    minimum_class_fraction: float = 0.01
    csr_gain: float = 0.10
    quality_margin: float = 0.02

    def validate(self) -> None:
        if (
            min(
                self.classifier_epochs,
                self.teacher_epochs,
                self.batch_size,
                self.base_channels,
                self.guidance_width,
                self.evaluator_width,
                self.reference_per_class,
            )
            < 1
        ):
            raise ValueError("model dimensions, epochs and counts must be positive")
        if self.base_channels % 8 or not 2 <= self.steps <= self.diffusion_steps:
            raise ValueError("teacher channels or sampler steps invalid")
        if min(self.development_count, self.confirmation_count) < 4:
            raise ValueError("generation counts must permit k=3 neighbors")
        if self.development_count % 10 or self.confirmation_count % 10:
            raise ValueError("balanced generation counts must be multiples of ten")
        if (
            not self.guidance_times
            or not self.strengths
            or not self.development_seeds
            or not self.confirmation_seeds
        ):
            raise ValueError("guidance and seed grids must be nonempty")
        for tau in self.guidance_times:
            index = round(tau * self.steps)
            if not 0 < index < self.steps or abs(index / self.steps - tau) > 1e-9:
                raise ValueError(
                    "guidance times must align with interior sampling boundaries"
                )
        if any(not np.isfinite(s) or s <= 0 for s in self.strengths):
            raise ValueError("strengths must be finite and positive")
        if not 0 <= self.ema_decay < 1 or self.learning_rate <= 0:
            raise ValueError("EMA or learning rate invalid")
        for value in (
            self.minimum_accuracy,
            self.minimum_quality,
            self.minimum_class_fraction,
            self.csr_gain,
            self.quality_margin,
        ):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("gate values must be finite rates")
        if len(set(self.development_seeds)) != len(self.development_seeds) or len(
            set(self.confirmation_seeds)
        ) != len(self.confirmation_seeds):
            raise ValueError("seed lists must be distinct")


class DigitCNN(nn.Module):
    """Separate max/average-pooling classifier architectures for guidance/evaluation."""

    def __init__(self, width: int, average_pool: bool = False) -> None:
        super().__init__()
        pooling = nn.AvgPool2d if average_pool else nn.MaxPool2d
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.ReLU(),
            pooling(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            pooling(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * width * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))


def image_tensor(
    raw: np.ndarray | torch.Tensor, device: torch.device, teacher: bool
) -> torch.Tensor:
    images = torch.as_tensor(raw, device=device, dtype=torch.float32)[:, None] / 255
    images = F.pad(images, (2, 2, 2, 2))
    return 2 * images - 1 if teacher else images


def alpha_schedule(count: int, device: torch.device) -> torch.Tensor:
    return torch.cumprod(1 - torch.linspace(0.0001, 0.02, count, device=device), dim=0)


def make_model(role: str, config: MnistConfig, device: torch.device) -> nn.Module:
    if role in ("guidance", "evaluator"):
        width = config.guidance_width if role == "guidance" else config.evaluator_width
        return DigitCNN(width, average_pool=role == "evaluator").to(device)
    if role not in ("flow", "diffusion"):
        raise ValueError("unknown E6 model role")
    return VelocityUNet(config.base_channels).to(device)


def noisy_batch(
    clean: torch.Tensor, family: str, generator: torch.Generator, alpha: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = torch.randn(clean.shape, generator=generator).to(clean.device)
    if family == "flow":
        times = torch.rand(len(clean), generator=generator).to(clean.device)
        expanded = times[:, None, None, None]
        return (1 - expanded) * noise + expanded * clean, times, clean - noise
    indices = torch.randint(len(alpha), (len(clean),), generator=generator).to(
        clean.device
    )
    a = alpha[indices][:, None, None, None]
    return (
        a.sqrt() * clean + (1 - a).sqrt() * noise,
        indices.float() / (len(alpha) - 1),
        noise,
    )


@torch.no_grad()
def classifier_predictions(
    model: nn.Module, images: torch.Tensor, device: torch.device, batch_size: int
) -> torch.Tensor:
    model.eval()
    return torch.cat(
        [
            model(images[start : start + batch_size].to(device)).cpu()
            for start in range(0, len(images), batch_size)
        ]
    )


def fit_model(
    role: str,
    train_raw: np.ndarray,
    train_labels: np.ndarray,
    development_raw: np.ndarray,
    development_labels: np.ndarray,
    *,
    root: Path,
    config: MnistConfig,
    provenance: dict[str, object],
    device: torch.device,
) -> tuple[nn.Module, dict[str, object]]:
    """Exact per-epoch recovery; final model state is selected only on development."""
    checkpoint = root / f"{role}.pt"
    recovery_path = root / f"{role}-recovery.pt"
    metadata_path = root / f"{role}.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata["provenance"] != provenance
            or file_hash(checkpoint) != metadata["checkpoint_sha256"]
        ):
            raise ValueError("completed model integrity/provenance mismatch")
        model = make_model(role, config, device)
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)[
                "model_state"
            ]
        )
        model.eval()
        return model, metadata
    is_classifier = role in ("guidance", "evaluator")
    seed = {"guidance": 211, "evaluator": 223, "flow": 307, "diffusion": 311}[role]
    torch.manual_seed(seed if is_classifier else 301)
    model = make_model(role, config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    noise_generator = torch.Generator().manual_seed(seed)
    loader_generator = torch.Generator().manual_seed(seed if is_classifier else 313)
    dataset = TensorDataset(
        torch.from_numpy(train_raw.copy()),
        torch.from_numpy(train_labels.astype(np.int64)),
    )
    loader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True, generator=loader_generator
    )
    alpha = alpha_schedule(config.diffusion_steps, device)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    history = []
    best_key, best_state, selected_epoch = None, None, None
    first_epoch = 1
    if recovery_path.exists():
        saved = torch.load(recovery_path, map_location=device, weights_only=True)
        if saved["provenance"] != provenance or saved["role"] != role:
            raise ValueError("model recovery source/input/config mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema, history = saved["ema"], saved["history"]
        best_key, best_state, selected_epoch = (
            saved["best_key"],
            saved["best_state"],
            saved["selected_epoch"],
        )
        first_epoch = saved["next_epoch"]
        loader_generator.set_state(saved["loader_rng"].cpu())
        noise_generator.set_state(saved["noise_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
    epochs = config.classifier_epochs if is_classifier else config.teacher_epochs
    dev_images = image_tensor(
        development_raw, torch.device("cpu"), teacher=not is_classifier
    )
    dev_labels = torch.from_numpy(development_labels.astype(np.int64))
    start_time = datetime.now(timezone.utc).isoformat()
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        for raw, labels in loader:
            clean = image_tensor(raw, device, teacher=not is_classifier)
            optimizer.zero_grad(set_to_none=True)
            if is_classifier:
                loss = F.cross_entropy(model(clean), labels.to(device))
            else:
                noisy, times, target = noisy_batch(clean, role, noise_generator, alpha)
                loss = F.mse_loss(model(noisy, times), target)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(raw)
            if not is_classifier:
                with torch.no_grad():
                    for name, value in model.state_dict().items():
                        ema[name].mul_(config.ema_decay).add_(
                            value, alpha=1 - config.ema_decay
                        )
        model.eval()
        if is_classifier:
            logits = classifier_predictions(
                model, dev_images, device, config.batch_size
            )
            accuracy = float((logits.argmax(1) == dev_labels).float().mean())
            validation_loss = float(F.cross_entropy(logits, dev_labels))
            key = [-accuracy, validation_loss, epoch]
        else:
            current_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            model.load_state_dict(ema)
            validation_generator = torch.Generator().manual_seed(401)
            total = 0.0
            with torch.no_grad():
                for start in range(0, len(dev_images), config.batch_size):
                    clean = dev_images[start : start + config.batch_size].to(device)
                    noisy, times, target = noisy_batch(
                        clean, role, validation_generator, alpha
                    )
                    total += float(F.mse_loss(model(noisy, times), target)) * len(clean)
            validation_loss, accuracy = total / len(dev_images), None
            key = [validation_loss, epoch]
            model.load_state_dict(current_state)
        if best_key is None or key < best_key:
            best_key, selected_epoch = key, epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in (
                    model.state_dict() if is_classifier else ema
                ).items()
            }
        history.append(
            {
                "epoch": epoch,
                "training_loss": total_loss / len(dataset),
                "validation_loss": validation_loss,
                "validation_accuracy": accuracy,
            }
        )
        _atomic_torch_save(
            {
                "role": role,
                "provenance": provenance,
                "next_epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema,
                "history": history,
                "best_key": best_key,
                "best_state": best_state,
                "selected_epoch": selected_epoch,
                "loader_rng": loader_generator.get_state(),
                "noise_rng": noise_generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
            },
            recovery_path,
        )
        log("model_epoch_checkpoint", role=role, **history[-1])
    model.load_state_dict(best_state)
    model.eval()
    _atomic_torch_save(
        {
            "role": role,
            "model_state": best_state,
            "config": asdict(config),
            "selected_epoch": selected_epoch,
        },
        checkpoint,
    )
    metadata = {
        "role": role,
        "provenance": provenance,
        "started_at": start_time,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "history": history,
        "selected_epoch": selected_epoch,
        "selected_metrics": history[selected_epoch - 1],
        "checkpoint_sha256": file_hash(checkpoint),
        "train_count": len(train_raw),
        "seed": seed,
    }
    _atomic_json(metadata, metadata_path)
    return model, metadata


def clean_estimate(
    model: nn.Module,
    states: torch.Tensor,
    family: str,
    progress: float,
    noise_index: int,
    alpha: torch.Tensor,
) -> torch.Tensor:
    if family == "flow":
        times = torch.full((len(states),), progress, device=states.device)
        return states + (1 - progress) * model(states, times)
    times = torch.full(
        (len(states),), noise_index / (len(alpha) - 1), device=states.device
    )
    epsilon = model(states, times)
    return (states - (1 - alpha[noise_index]).sqrt() * epsilon) / alpha[
        noise_index
    ].sqrt()


def normalized_change(gradient: torch.Tensor, strength: float) -> torch.Tensor:
    rms = gradient.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
    return -strength * gradient / rms.clamp_min(1e-8)


def generate(
    model: nn.Module,
    guidance: nn.Module,
    *,
    family: str,
    targets: np.ndarray,
    seed: int,
    config: MnistConfig,
    device: torch.device,
    tau: float | None = None,
    strength: float = 0.0,
) -> torch.Tensor:
    """Raw [-1,1]-space endpoints; evaluator is absent from the sampling interface."""
    if family not in ("flow", "diffusion"):
        raise ValueError("unknown teacher family")
    if tau is not None and (
        not 0 < round(tau * config.steps) < config.steps
        or abs(round(tau * config.steps) / config.steps - tau) > 1e-9
    ):
        raise ValueError("guidance time must be an interior boundary")
    model.eval()
    guidance.eval()
    noise = torch.randn(
        (len(targets), 1, 32, 32), generator=torch.Generator().manual_seed(seed)
    )
    alpha = alpha_schedule(config.diffusion_steps, device)
    indices = np.rint(np.linspace(config.diffusion_steps - 1, 0, config.steps)).astype(
        int
    )
    outputs = []
    for start in range(0, len(targets), config.batch_size):
        states = noise[start : start + config.batch_size].to(device)
        labels = (
            torch.from_numpy(targets[start : start + config.batch_size])
            .long()
            .to(device)
        )
        for step in range(config.steps):
            with torch.no_grad():
                if family == "flow":
                    times = torch.full(
                        (len(states),), (step + 0.5) / config.steps, device=device
                    )
                    states = states + model(states, times) / config.steps
                else:
                    current = int(indices[step])
                    times = torch.full(
                        (len(states),),
                        current / (config.diffusion_steps - 1),
                        device=device,
                    )
                    epsilon = model(states, times)
                    x0 = (states - (1 - alpha[current]).sqrt() * epsilon) / alpha[
                        current
                    ].sqrt()
                    next_alpha = (
                        alpha[int(indices[step + 1])]
                        if step + 1 < config.steps
                        else torch.tensor(1.0, device=device)
                    )
                    states = next_alpha.sqrt() * x0 + (1 - next_alpha).sqrt() * epsilon
            boundary = step + 1
            if tau is not None and strength and boundary == round(tau * config.steps):
                states = states.detach().requires_grad_(True)
                next_index = int(indices[boundary]) if boundary < config.steps else 0
                estimate = clean_estimate(
                    model, states, family, boundary / config.steps, next_index, alpha
                )
                logits = guidance((estimate.clamp(-1, 1) + 1) / 2)
                loss = F.cross_entropy(logits, labels, reduction="sum")
                (gradient,) = torch.autograd.grad(loss, states)
                states = (states + normalized_change(gradient, strength)).detach()
        outputs.append(states[:, 0].detach().cpu())
    return torch.cat(outputs)


def pixel_features(images: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(images[:, None].clamp(0, 1), 2).flatten(1)


def neighbor_radii(
    features: torch.Tensor, k: int = 3, chunk: int = 128
) -> torch.Tensor:
    if len(features) <= k:
        raise ValueError("reference bank must have more than k points")
    values = []
    for start in range(0, len(features), chunk):
        distances = torch.cdist(features[start : start + chunk], features)
        distances[
            torch.arange(len(distances), device=features.device),
            torch.arange(start, start + len(distances), device=features.device),
        ] = torch.inf
        values.append(distances.topk(k, largest=False).values[:, -1])
    return torch.cat(values)


def manifold_membership(
    query: torch.Tensor, reference: torch.Tensor, radii: torch.Tensor, chunk: int = 128
) -> torch.Tensor:
    if len(reference) != len(radii) or len(reference) == 0:
        raise ValueError("reference/radii mismatch or empty reference")
    return torch.cat(
        [
            (
                torch.cdist(query[start : start + chunk], reference)
                <= radii[None] + 1e-6
            ).any(1)
            for start in range(0, len(query), chunk)
        ]
    )


def bank_indices(indices: np.ndarray, labels: np.ndarray, per_class: int) -> np.ndarray:
    pieces = [indices[labels[indices] == digit][:per_class] for digit in range(10)]
    if any(len(piece) != per_class for piece in pieces):
        raise ValueError("real split lacks required balanced reference bank")
    return np.concatenate(pieces)


def confidence_threshold(logits: torch.Tensor, labels: np.ndarray) -> float:
    predicted = logits.argmax(1).numpy()
    correct = predicted == labels
    if not correct.any():
        raise ValueError("cannot calibrate confidence without correct real examples")
    return float(np.quantile(logits.softmax(1).max(1).values.numpy()[correct], 0.05))


def balanced_targets(count: int, seed: int) -> np.ndarray:
    return (np.arange(count, dtype=np.int64) % 10)[
        np.random.default_rng(seed).permutation(count)
    ]


def measure(
    raw: torch.Tensor,
    targets: np.ndarray,
    *,
    evaluator: nn.Module,
    guidance: nn.Module,
    threshold: float,
    reference: torch.Tensor,
    reference_radii: torch.Tensor,
    real_bank: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    images = ((raw + 1) / 2).clamp(0, 1)
    finite = torch.isfinite(raw).flatten(1).all(1)
    safe_images = torch.nan_to_num(images)
    logits = classifier_predictions(evaluator, safe_images[:, None], device, batch_size)
    guidance_logits = classifier_predictions(
        guidance, safe_images[:, None], device, batch_size
    )
    classes = logits.argmax(1)
    confident = logits.softmax(1).max(1).values >= threshold
    features = pixel_features(safe_images).to(device)
    in_manifold = (
        manifold_membership(features, reference, reference_radii).cpu() & finite
    )
    quality = confident & in_manifold & finite
    correct = (classes == torch.from_numpy(targets)) & finite
    success = quality & correct
    finite_features = features[finite.to(device)]
    if len(finite_features) > 3:
        recall = float(
            manifold_membership(
                real_bank, finite_features, neighbor_radii(finite_features)
            )
            .float()
            .mean()
        )
    else:
        recall = 0.0
    histogram = torch.bincount(classes[finite], minlength=10).numpy()
    within = [
        float(
            safe_images[torch.from_numpy(targets == digit)]
            .var(dim=0, unbiased=False)
            .mean()
        )
        for digit in np.unique(targets)
    ]
    metrics = {
        "count": len(raw),
        "CSR_proxy": float(success.float().mean()),
        "CSR_proxy_wilson_95": _wilson_interval(int(success.sum()), len(raw)),
        "target_class_rate": float(correct.float().mean()),
        "quality_proxy_rate": float(quality.float().mean()),
        "pixel_precision_proxy": float(in_manifold.float().mean()),
        "pixel_recall_proxy": recall,
        "classifier_disagreement": float(
            (classes != guidance_logits.argmax(1)).float().mean()
        ),
        "class_fractions": (histogram / len(raw)).tolist(),
        "within_target_pixel_variance": float(np.mean(within)),
        "raw_out_of_range_fraction": float(((raw < -1) | (raw > 1)).float().mean()),
        "nonfinite_fraction": float((~finite).float().mean()),
    }
    arrays = {
        "raw_images": raw.numpy(),
        "targets": targets,
        "evaluator_class": classes.numpy(),
        "quality_proxy": quality.numpy(),
        "success_proxy": success.numpy(),
        "confidence": logits.softmax(1).max(1).values.numpy(),
        "in_pixel_manifold": in_manifold.numpy(),
    }
    return metrics, arrays


def aggregate(units: list[dict[str, object]]) -> dict[str, object]:
    names = [
        name for name, value in units[0].items() if isinstance(value, (float, int))
    ]
    result = {
        name: {
            "mean": float(np.mean([unit[name] for unit in units])),
            "std": float(np.std([unit[name] for unit in units])),
        }
        for name in names
    }
    result["class_fractions"] = {
        "mean": np.mean([unit["class_fractions"] for unit in units], axis=0).tolist(),
        "std": np.std([unit["class_fractions"] for unit in units], axis=0).tolist(),
    }
    return result


def gate(
    candidate: dict[str, object], unguided: dict[str, object], config: MnistConfig
) -> dict[str, bool]:
    quality = candidate["quality_proxy_rate"]["mean"]
    reference_quality = unguided["quality_proxy_rate"]["mean"]
    result = {
        "unguided_quality": reference_quality >= config.minimum_quality,
        "unguided_coverage": min(unguided["class_fractions"]["mean"])
        >= config.minimum_class_fraction,
        "csr_gain": candidate["CSR_proxy"]["mean"]
        >= unguided["CSR_proxy"]["mean"] + config.csr_gain,
        "quality_floor": quality >= config.minimum_quality,
        "quality_margin": quality >= reference_quality - config.quality_margin,
    }
    return result | {"passed": all(result.values())}


def select_setting(
    candidates: list[dict[str, object]],
    unguided: dict[str, object],
    config: MnistConfig,
) -> dict[str, object] | None:
    eligible = [
        candidate
        for candidate in candidates
        if gate(candidate["aggregate"], unguided, config)["passed"]
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda item: (
            -item["aggregate"]["CSR_proxy"]["mean"],
            -item["aggregate"]["quality_proxy_rate"]["mean"],
            item["strength"],
            item["tau"],
        ),
    )


def render_summary(report: dict[str, object]) -> str:
    lines = [
        "# E6: MNIST Teacher Calibration",
        "",
        f"Status: **{report['status']}**.",
        "",
        "Quality and CSR are proxies, not ground-truth image validity.",
        "",
    ]
    for phase in ("development", "confirmation"):
        if phase not in report:
            continue
        lines += [
            f"## {phase}",
            "",
            "| Family/arm | CSR proxy | Quality proxy | Pixel precision | Pixel recall |",
            "|---|---|---|---|---|",
        ]
        for family, arms in report[phase].items():
            for name, arm in arms.items():
                metrics = arm["aggregate"]
                cells = [
                    f"{metrics[key]['mean']:.4f} ± {metrics[key]['std']:.4f}"
                    for key in (
                        "CSR_proxy",
                        "quality_proxy_rate",
                        "pixel_precision_proxy",
                        "pixel_recall_proxy",
                    )
                ]
                lines.append(f"| {family}/{name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Selections: `{report.get('selections')}`.",
        f"Decision: `{report.get('decision')}`.",
        "No response model trained. Official test files are untouched.",
        "",
    ]
    return "\n".join(lines)


def run_mnist(
    *,
    data_root: Path,
    results_root: Path,
    report_path: Path,
    summary_path: Path,
    spec_path: Path,
    device_name: str = "cuda",
    config: MnistConfig = MnistConfig(),
    require_clean: bool = False,
) -> dict[str, object]:
    if require_clean:
        reject_closed_run("exp/E6-final")
    from guidance_benchmark.core.runtime import _run_context
    from guidance_benchmark.core.plotting import _save_grid

    config.validate()
    device = select_device(device_name)
    context = json.loads(json.dumps(_run_context(device)))
    context["loaded_modules"] = os.environ.get("LOADEDMODULES", "")
    context["resources"] = {
        "gpu_count": 1,
        "cores": 8,
        "host_memory_gb": 32,
        "walltime_seconds": 14400,
    }
    context["determinism"] = {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "remaining": "cross-device/library floating-point differences",
    }
    if require_clean and context["git_dirty"] is not False:
        raise ValueError("formal E6 requires a clean Git worktree")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest = json.loads((data_root / "manifest.json").read_text())
    if (
        "split_sha256" not in manifest
        or manifest["official_test_downloaded"] is not False
    ):
        raise ValueError("MNIST source integrity or train-only provenance mismatch")
    if require_clean:
        expected_splits = split_indices()
        if (
            config != MnistConfig()
            or manifest["count"] != 60000
            or manifest.get("split_seed") != 2026
        ):
            raise ValueError("formal E6 data/configuration differs from registration")
        if any(
            not np.array_equal(manifest["indices"][name], expected)
            for name, expected in expected_splits.items()
        ):
            raise ValueError("formal E6 split ordering differs from registration")
    provenance = json.loads(
        json.dumps(
            {
                "config": asdict(config),
                "device_name": device_name,
                "manifest_sha256": file_hash(data_root / "manifest.json"),
                "archive_sha256": manifest["archive_sha256"],
                "split_sha256": manifest["split_sha256"],
                "spec_sha256": file_hash(spec_path),
                "sources": {
                    name: file_hash(source_path(name))
                    for name in (
                        "mnist",
                        "mnist_data",
                        "teacher",
                        "response",
                        "calibration",
                        "evaluation",
                        "cli",
                    )
                },
                "software": {
                    name: context[name]
                    for name in ("python_version", "torch_version", "numpy_version")
                },
            }
        )
    )
    run_path = results_root / "run.json"
    state = {"provenance": provenance, "attempts": [], "completed": {}}
    if run_path.exists():
        state = json.loads(run_path.read_text())
        if state["provenance"] != provenance:
            raise ValueError("E6 recovery source/input/configuration mismatch")
    state["attempts"].append(
        context | {"started_at": datetime.now(timezone.utc).isoformat()}
    )
    _atomic_json(state, run_path)
    indices = manifest["indices"]
    all_indices = np.concatenate(
        [np.asarray(indices[name]) for name in ("train", "development", "confirmation")]
    )
    if not np.array_equal(np.sort(all_indices), np.arange(manifest["count"])):
        raise ValueError("MNIST splits are malformed, overlapping or nonexhaustive")

    def load_split(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = data_root / f"{name}.npz"
        if file_hash(path) != manifest["split_sha256"][name]:
            raise ValueError("MNIST partition source integrity mismatch")
        with np.load(path, allow_pickle=False) as saved:
            images, labels, original = (
                saved["images"].copy(),
                saved["labels"].copy(),
                saved["original_indices"].copy(),
            )
        expected = np.asarray(indices[name], dtype=np.int64)
        if (
            images.shape != (len(expected), 28, 28)
            or images.dtype != np.uint8
            or labels.shape != (len(expected),)
            or np.any(labels > 9)
            or not np.array_equal(original, expected)
        ):
            raise ValueError("MNIST partition contents/IDs malformed")
        return images, labels, original

    train_raw, train_labels, training_ids = load_split("train")
    dev_raw, dev_labels, _ = load_split("development")
    training_indices = np.asarray(indices["train"], dtype=np.int64)
    _save_grid(
        image_tensor(train_raw[:12], torch.device("cpu"), teacher=False)[:, 0].numpy(),
        results_root / "grids" / "dataset-training-first12.png",
        [f"digit {int(label)}" for label in train_labels[:12]],
    )
    halves = len(training_indices) // 2
    models, records = {}, {}
    for role in ("guidance", "evaluator", "flow", "diffusion"):
        subset = (
            slice(None, halves)
            if role == "guidance"
            else slice(halves, None)
            if role == "evaluator"
            else slice(None)
        )
        try:
            models[role], records[role] = fit_model(
                role,
                train_raw[subset],
                train_labels[subset],
                dev_raw,
                dev_labels,
                root=results_root / "models",
                config=config,
                provenance=provenance,
                device=device,
            )
        except Exception as error:
            log("model_failed", role=role, error_type=type(error).__name__)
            raise
        if role == "evaluator" and any(
            records[name]["selected_metrics"]["validation_accuracy"]
            < config.minimum_accuracy
            for name in ("guidance", "evaluator")
        ):
            report = context | {
                "status": "classifiers_failed_accuracy_gate",
                "provenance": provenance,
                "models": records,
                "started_at": state["attempts"][-1]["started_at"],
                "ended_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_json(report, report_path)
            _atomic_text(render_summary(report), summary_path)
            return report
    for model in models.values():
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    dev_classifier_images = image_tensor(dev_raw, torch.device("cpu"), teacher=False)
    logits = classifier_predictions(
        models["evaluator"], dev_classifier_images, device, config.batch_size
    )
    threshold = confidence_threshold(logits, dev_labels)
    reference_indices = bank_indices(
        np.arange(len(train_raw)), train_labels, config.reference_per_class
    )
    reference_images = image_tensor(
        train_raw[reference_indices], device, teacher=False
    )[:, 0]
    reference = pixel_features(reference_images)
    radii = neighbor_radii(reference)
    model_hashes = {
        name: record["checkpoint_sha256"] for name, record in records.items()
    }
    report = context | {
        "provenance": provenance,
        "models": records,
        "confidence_threshold": threshold,
        "model_hashes": model_hashes,
        "reference_indices": training_ids[reference_indices].tolist(),
        "started_at": state["attempts"][-1]["started_at"],
        "development": {},
        "selections": {},
    }

    def evaluate_arm(
        phase: str,
        family: str,
        tau: float | None,
        strength: float,
        targets: np.ndarray,
        seeds: tuple[int, ...],
        real_bank: torch.Tensor,
    ) -> dict[str, object]:
        name = "unguided" if tau is None else f"t{tau:g}-s{strength:g}"
        units = []
        for seed in seeds:
            key = f"{phase}-{family}-{name}-{seed}"
            unit_path = results_root / "units" / (key + ".npz")
            record_path = unit_path.with_suffix(".json")
            unit_config = {
                "model_hashes": model_hashes,
                "threshold": threshold,
                "phase": phase,
                "family": family,
                "tau": tau,
                "strength": strength,
                "seed": seed,
                "count": len(targets),
                "target_seed": 1201 if phase == "development" else 1202,
            }
            if key in state["completed"]:
                if (
                    not record_path.exists()
                    or file_hash(record_path) != state["completed"][key]
                ):
                    raise ValueError("completed evaluation JSON integrity mismatch")
                unit = json.loads(record_path.read_text())
                if (
                    unit["config"] != unit_config
                    or not unit_path.exists()
                    or file_hash(unit_path) != unit["artifact_sha256"]
                ):
                    raise ValueError("completed evaluation config/artifact mismatch")
            else:
                log("sampling_started", unit=key)
                start = time.perf_counter()
                output = generate(
                    models[family],
                    models["guidance"],
                    family=family,
                    targets=targets,
                    seed=seed,
                    config=config,
                    device=device,
                    tau=tau,
                    strength=strength,
                )
                sampling_seconds = time.perf_counter() - start
                metrics, arrays = measure(
                    output,
                    targets,
                    evaluator=models["evaluator"],
                    guidance=models["guidance"],
                    threshold=threshold,
                    reference=reference,
                    reference_radii=radii,
                    real_bank=real_bank,
                    device=device,
                    batch_size=config.batch_size,
                )
                metrics["sampling_seconds"] = sampling_seconds
                metrics["teacher_forward_per_sample"] = config.steps + int(
                    tau is not None
                )
                metrics["teacher_backward_per_sample"] = int(tau is not None)
                arrays["sample_ids"] = np.array(
                    [f"e6-{phase}-{i:06d}" for i in range(len(targets))]
                )
                _atomic_npz(unit_path, **arrays)
                unit = {
                    "config": unit_config,
                    "metrics": metrics,
                    "artifact_sha256": file_hash(unit_path),
                }
                _atomic_json(unit, record_path)
                state["completed"][key] = file_hash(record_path)
                _atomic_json(state, run_path)
                log("sampling_completed", unit=key)
            units.append(unit["metrics"])
            if seed == seeds[0]:
                with np.load(unit_path, allow_pickle=False) as saved:
                    images = ((saved["raw_images"][:6] + 1) / 2).clip(0, 1)
                    qualities = saved["quality_proxy"][:6]
                _save_grid(
                    images,
                    results_root / "grids" / f"{phase}-{family}-{name}.png",
                    [
                        f"target {int(value)} | proxy {'pass' if good else 'reject'}"
                        for value, good in zip(targets[:6], qualities)
                    ],
                )
        return {
            "tau": tau,
            "strength": strength,
            "per_seed": units,
            "seeds": list(seeds),
            "aggregate": aggregate(units),
        }

    dev_bank_indices = bank_indices(
        np.arange(len(dev_raw)), dev_labels, config.reference_per_class
    )
    dev_bank = pixel_features(
        image_tensor(dev_raw[dev_bank_indices], device, teacher=False)[:, 0]
    )
    development_targets = balanced_targets(config.development_count, 1201)
    for family in ("flow", "diffusion"):
        arms = {
            "unguided": evaluate_arm(
                "development",
                family,
                None,
                0.0,
                development_targets,
                config.development_seeds,
                dev_bank,
            )
        }
        for tau in config.guidance_times:
            for strength in config.strengths:
                arms[f"t{tau:g}-s{strength:g}"] = evaluate_arm(
                    "development",
                    family,
                    tau,
                    strength,
                    development_targets,
                    config.development_seeds,
                    dev_bank,
                )
        report["development"][family] = arms
        selected = select_setting(
            [item for name, item in arms.items() if name != "unguided"],
            arms["unguided"]["aggregate"],
            config,
        )
        report["selections"][family] = (
            {"tau": selected["tau"], "strength": selected["strength"]}
            if selected
            else None
        )
    selection = {
        "provenance": provenance,
        "model_hashes": model_hashes,
        "confidence_threshold": threshold,
        "selections": report["selections"],
        "development": report["development"],
    }
    selection_path = results_root / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("frozen E6 selection differs from recovery")
    _atomic_json(selection, selection_path)
    if not any(report["selections"].values()):
        report["status"] = "development_no_eligible_teacher_guidance"
    else:
        confirm_raw, confirm_labels, _ = load_split("confirmation")
        confirm_bank_indices = bank_indices(
            np.arange(len(confirm_raw)), confirm_labels, config.reference_per_class
        )
        confirm_bank = pixel_features(
            image_tensor(confirm_raw[confirm_bank_indices], device, teacher=False)[:, 0]
        )
        targets = balanced_targets(config.confirmation_count, 1202)
        _atomic_npz(
            results_root / "confirmation-targets.npz",
            targets=targets,
            sample_ids=np.array(
                [f"e6-confirmation-{i:06d}" for i in range(len(targets))]
            ),
            seed=np.array(1202),
        )
        report["confirmation"], decisions = {}, {}
        for family, selected in report["selections"].items():
            if selected is None:
                continue
            unguided = evaluate_arm(
                "confirmation",
                family,
                None,
                0.0,
                targets,
                config.confirmation_seeds,
                confirm_bank,
            )
            guided = evaluate_arm(
                "confirmation",
                family,
                selected["tau"],
                selected["strength"],
                targets,
                config.confirmation_seeds,
                confirm_bank,
            )
            report["confirmation"][family] = {"unguided": unguided, "selected": guided}
            decisions[family] = gate(guided["aggregate"], unguided["aggregate"], config)
        passing = [
            family for family, decision in decisions.items() if decision["passed"]
        ]
        chosen = (
            min(
                passing,
                key=lambda name: (
                    -report["confirmation"][name]["selected"]["aggregate"]["CSR_proxy"][
                        "mean"
                    ],
                    -report["confirmation"][name]["selected"]["aggregate"][
                        "quality_proxy_rate"
                    ]["mean"],
                    report["confirmation"][name]["selected"]["aggregate"][
                        "sampling_seconds"
                    ]["mean"],
                    name,
                ),
            )
            if passing
            else None
        )
        report["status"] = "confirmation_passed" if passing else "failed_confirmation"
        report["decision"] = {"per_family": decisions, "chosen_family": chosen}
    report["ended_at"] = datetime.now(timezone.utc).isoformat()
    report["attempts"] = state["attempts"]
    report["selection_sha256"] = file_hash(selection_path)
    _atomic_json(report, report_path)
    _atomic_text(render_summary(report), summary_path)
    log("e6_completed", outcome=report["status"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    reject_closed_run("exp/E6-final")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_mnist(
            data_root=Path("data/mnist"),
            results_root=Path("results/E6-mnist-teacher-calibration"),
            report_path=Path("reports/e6-mnist-teacher-calibration.json"),
            summary_path=Path("reports/e6-mnist-teacher-calibration-summary.md"),
            spec_path=Path("experiments/E6-mnist-teacher-calibration/spec.md"),
            device_name=args.device,
            require_clean=True,
        )
    except Exception as error:
        log("e6_failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
