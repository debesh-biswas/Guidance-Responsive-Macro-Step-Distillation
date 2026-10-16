"""E8 teacher repair orchestration with frozen evaluation and explicit confirmation approval."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

from guidance_benchmark.core.source_paths import source_path

import argparse
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from guidance_benchmark.core.io import _atomic_json, _atomic_npz, _atomic_text
from guidance_benchmark.legacy.mnist.capacity_training import (
    TrainingConfig,
    normalized,
    train_teacher,
)
from guidance_benchmark.legacy.mnist.capacity_unet import CapacityUNet, UNetConfig
from guidance_benchmark.core.runtime import _run_context
from guidance_benchmark.core.plotting import _save_grid
from guidance_benchmark.legacy.mnist.mnist import (
    MnistConfig,
    aggregate,
    alpha_schedule,
    balanced_targets,
    bank_indices,
    clean_estimate,
    gate,
    image_tensor,
    log,
    make_model,
    measure,
    neighbor_radii,
    normalized_change,
    pixel_features,
    select_setting,
)
from guidance_benchmark.legacy.mnist.mnist_data import file_hash, split_indices
from guidance_benchmark.core.devices import select_device


@dataclass
class FrozenInputs:
    train: dict[str, np.ndarray]
    development: dict[str, np.ndarray]
    guidance: nn.Module
    evaluator: nn.Module
    threshold: float
    metrics: MnistConfig
    reference_indices: np.ndarray
    provenance: dict[str, Any]
    confirmation_reader: Callable[[], dict[str, np.ndarray]]


def verify_legacy_paths(manifest: Path) -> None:
    pins = json.loads(manifest.read_text())
    if any(not Path(relative).is_file() for relative in pins):
        tag = (
            "exp/E9-final" if manifest.parent.name.startswith("E9-") else "exp/E8-final"
        )
        reject_closed_run(tag)
    for relative, expected in pins.items():
        if file_hash(Path(relative)) != expected:
            raise ValueError(f"frozen pre-E8 path changed: {relative}")


def load_frozen(
    data_root: Path, e6_path: Path, e6_root: Path, device: torch.device
) -> FrozenInputs:
    reject_closed_run("exp/E8-final")
    e6 = json.loads(e6_path.read_text())
    manifest_path = data_root / "manifest.json"
    if file_hash(manifest_path) != e6["provenance"]["manifest_sha256"]:
        raise ValueError("frozen data manifest mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["official_test_downloaded"] is not False or manifest["count"] != 60000:
        raise ValueError("official training-only dataset required")
    for name, indices in split_indices().items():
        if not np.array_equal(manifest["indices"][name], indices):
            raise ValueError("frozen split IDs mismatch")
    for name in ("mnist", "mnist_data", "teacher"):
        if file_hash(source_path(name)) != e6["provenance"]["sources"][name]:
            raise ValueError("frozen E6 helper source changed")
    models, hashes = {}, {}
    for role in ("guidance", "evaluator"):
        path = e6_root / "models" / (role + ".pt")
        hashes[role] = file_hash(path)
        if hashes[role] != e6["model_hashes"][role]:
            raise ValueError("frozen classifier hash mismatch")
    config = MnistConfig(**e6["provenance"]["config"])
    config.validate()
    for role in hashes:
        model = make_model(role, config, device)
        model.load_state_dict(
            torch.load(
                e6_root / "models" / (role + ".pt"),
                map_location=device,
                weights_only=True,
            )["model_state"]
        )
        model.eval()
        model.requires_grad_(False)
        models[role] = model

    def read(name: str) -> dict[str, np.ndarray]:
        if name not in ("train", "development", "confirmation"):
            raise ValueError("unregistered partition")
        path = data_root / (name + ".npz")
        if (
            file_hash(path) != e6["provenance"]["split_sha256"][name]
            or file_hash(path) != manifest["split_sha256"][name]
        ):
            raise ValueError("frozen input partition hash mismatch")
        with np.load(path, allow_pickle=False) as saved:
            values = {
                key: saved[key].copy()
                for key in ("images", "labels", "original_indices")
            }
        if not np.array_equal(values["original_indices"], manifest["indices"][name]):
            raise ValueError("frozen partition IDs mismatch")
        return values

    training, development = read("train"), read("development")
    reference = np.array(e6["reference_indices"])
    actual = bank_indices(
        np.arange(len(training["labels"])),
        training["labels"],
        config.reference_per_class,
    )
    if not np.array_equal(training["original_indices"][actual], reference):
        raise ValueError("frozen reference bank mismatch")
    provenance = {
        "e6_report_sha256": file_hash(e6_path),
        "manifest_sha256": file_hash(manifest_path),
        "split_sha256": e6["provenance"]["split_sha256"],
        "classifiers_sha256": hashes,
        "reference_indices": reference.tolist(),
        "threshold": e6["confidence_threshold"],
        "metrics_config": asdict(config),
    }
    return FrozenInputs(
        training,
        development,
        models["guidance"],
        models["evaluator"],
        e6["confidence_threshold"],
        config,
        reference,
        normalized(provenance),
        lambda: read("confirmation"),
    )


def generate_capacity(
    model: nn.Module,
    guidance: nn.Module,
    *,
    family: str,
    targets: np.ndarray,
    seed: int,
    steps: int,
    config: MnistConfig,
    device: torch.device,
    tau: float | None = None,
    strength: float = 0.0,
) -> torch.Tensor:
    if family not in ("flow", "diffusion") or not 2 <= steps <= config.diffusion_steps:
        raise ValueError("invalid E8 sampler")
    if tau is not None and (
        not 0 < round(tau * steps) < steps
        or abs(round(tau * steps) / steps - tau) > 1e-9
    ):
        raise ValueError("guidance must align to an internal boundary")
    model.eval()
    guidance.eval()
    noise = torch.randn(
        (len(targets), 1, 32, 32), generator=torch.Generator().manual_seed(seed)
    )
    alpha = alpha_schedule(config.diffusion_steps, device)
    indices = np.rint(np.linspace(config.diffusion_steps - 1, 0, steps)).astype(int)
    outputs = []
    for start in range(0, len(targets), config.batch_size):
        states = noise[start : start + config.batch_size].to(device)
        labels = (
            torch.from_numpy(targets[start : start + config.batch_size])
            .long()
            .to(device)
        )
        for step in range(steps):
            with torch.no_grad():
                if family == "flow":
                    states = (
                        states
                        + model(
                            states,
                            torch.full((len(states),), step / steps, device=device),
                        )
                        / steps
                    )
                else:
                    current = int(indices[step])
                    epsilon = model(
                        states,
                        torch.full(
                            (len(states),),
                            current / (config.diffusion_steps - 1),
                            device=device,
                        ),
                    )
                    clean = (states - (1 - alpha[current]).sqrt() * epsilon) / alpha[
                        current
                    ].sqrt()
                    next_alpha = (
                        alpha[int(indices[step + 1])]
                        if step + 1 < steps
                        else torch.tensor(1.0, device=device)
                    )
                    states = (
                        next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * epsilon
                    )
            boundary = step + 1
            if tau is not None and strength and boundary == round(tau * steps):
                states = states.detach().requires_grad_(True)
                next_index = int(indices[boundary])
                estimate = clean_estimate(
                    model, states, family, boundary / steps, next_index, alpha
                )
                loss = F.cross_entropy(
                    guidance((estimate.clamp(-1, 1) + 1) / 2), labels, reduction="sum"
                )
                (gradient,) = torch.autograd.grad(loss, states)
                states = (states + normalized_change(gradient, strength)).detach()
        outputs.append(states[:, 0].detach().cpu())
    return torch.cat(outputs)


def teacher_eligible(metrics: dict[str, Any], config: MnistConfig) -> bool:
    return (
        metrics["quality_proxy_rate"]["mean"] >= config.minimum_quality
        and min(metrics["class_fractions"]["mean"]) >= config.minimum_class_fraction
    )


def select_teacher(
    candidates: list[dict[str, Any]], config: MnistConfig
) -> dict[str, Any] | None:
    eligible = [
        item for item in candidates if teacher_eligible(item["aggregate"], config)
    ]
    return (
        min(
            eligible,
            key=lambda item: (
                -item["aggregate"]["quality_proxy_rate"]["mean"],
                -min(item["aggregate"]["class_fractions"]["mean"]),
                item["epoch"],
                item["steps"],
            ),
        )
        if eligible
        else None
    )


def source_hashes() -> dict[str, str]:
    names = (
        "capacity_unet",
        "capacity_training",
        "capacity_experiment",
        "cpu_budget",
        "mnist",
        "mnist_data",
        "teacher",
        "calibration",
        "response",
        "cli",
        "evaluation",
    )
    return {name: file_hash(source_path(name)) for name in names}


def run_capacity(
    inputs: FrozenInputs,
    *,
    root: Path,
    report_path: Path,
    spec: Path,
    architecture: UNetConfig = UNetConfig(),
    training: TrainingConfig = TrainingConfig(),
    sampler_grid: dict[str, tuple[int, ...]] | None = None,
    device: torch.device = torch.device("cpu"),
    allow_confirmation: bool = False,
    require_clean: bool = False,
) -> dict[str, Any]:
    if require_clean:
        reject_closed_run("exp/E8-final")
    architecture.validate()
    training.validate()
    config = inputs.metrics
    config.validate()
    sampler_grid = sampler_grid or {"flow": (50, 100), "diffusion": (50, 100, 250)}
    if set(sampler_grid) != {"flow", "diffusion"} or any(
        not values
        or tuple(sorted(set(values))) != values
        or min(values) < 2
        or max(values) > config.diffusion_steps
        for values in sampler_grid.values()
    ):
        raise ValueError("invalid E8 sampler grid")
    for values in sampler_grid.values():
        for steps in values:
            if any(
                abs(round(t * steps) / steps - t) > 1e-9 for t in config.guidance_times
            ):
                raise ValueError("sampler grid does not align with guidance times")
    context = normalized(_run_context(device))
    if require_clean and context["git_dirty"] is not False:
        raise ValueError("formal E8 requires clean source")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    provenance = normalized(
        {
            "inputs": inputs.provenance,
            "architecture": asdict(architecture),
            "training": asdict(training),
            "sampler_grid": sampler_grid,
            "metrics_config": asdict(config),
            "threshold": inputs.threshold,
            "seeds": {
                "initialization": 301,
                "loader": 313,
                "flow_noise": 307,
                "diffusion_noise": 311,
                "validation_noise": 401,
                "development_targets": 1201,
                "development_noise": list(config.development_seeds),
                "confirmation_targets": 1302,
                "confirmation_noise": [163, 167, 173],
            },
            "spec_sha256": file_hash(spec),
            "sources": source_hashes(),
            "device": str(device),
            "software": {
                key: context[key]
                for key in ("python_version", "torch_version", "numpy_version")
            },
        }
    )
    state_path = root / "run.json"
    state = {"provenance": provenance, "attempts": [], "completed": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["provenance"] != provenance:
            raise ValueError("E8 recovery source/config/input mismatch")
    context["started_at"] = datetime.now(timezone.utc).isoformat()
    context["loaded_modules"] = os.environ.get("LOADEDMODULES", "")
    context["cpu_budget"] = {
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "blas_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    context["determinism"] = {
        "algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "remaining": "Exact cross-device/library equivalence is not guaranteed",
    }
    context["resources"] = {
        "gpus": 1 if device.type == "cuda" else 0,
        "cores": os.environ.get("NSLOTS"),
        "host_memory_gb": 32 if device.type == "cuda" else None,
        "walltime_seconds": 43200,
    }
    state["attempts"].append(context)
    _atomic_json(state, state_path)
    for model in (inputs.guidance, inputs.evaluator):
        model.to(device).eval().requires_grad_(False)
    histories = {
        family: train_teacher(
            family,
            inputs.train["images"],
            inputs.development["images"],
            root=root / "models",
            architecture=architecture,
            config=training,
            provenance=provenance,
            device=device,
        )
        for family in ("flow", "diffusion")
    }
    reference_ids = bank_indices(
        np.arange(len(inputs.train["images"])),
        inputs.train["labels"],
        config.reference_per_class,
    )
    if not np.array_equal(
        inputs.train["original_indices"][reference_ids], inputs.reference_indices
    ):
        raise ValueError("E8 reference IDs changed")
    reference = pixel_features(
        image_tensor(inputs.train["images"][reference_ids], device, teacher=False)[:, 0]
    )
    radii = neighbor_radii(reference)

    def recall_bank(partition: dict[str, np.ndarray]) -> torch.Tensor:
        ids = bank_indices(
            np.arange(len(partition["images"])),
            partition["labels"],
            config.reference_per_class,
        )
        return pixel_features(
            image_tensor(partition["images"][ids], device, teacher=False)[:, 0]
        )

    development_bank = recall_bank(inputs.development)
    report = context | {
        "provenance": provenance,
        "training": histories,
        "development": {},
        "selections": {},
        "parameter_count": histories["flow"]["parameter_count"],
        "skipped": [],
    }

    def evaluate(
        phase: str,
        family: str,
        epoch: int,
        steps: int,
        tau: float | None,
        strength: float,
        targets: np.ndarray,
        seeds: tuple[int, ...],
        real_bank: torch.Tensor,
    ) -> dict[str, Any]:
        path = root / "models" / f"{family}-epoch-{epoch}.pt"
        teacher_hash = histories[family]["snapshots"][str(epoch)]["sha256"]
        if file_hash(path) != teacher_hash:
            raise ValueError("E8 evaluation snapshot mismatch")
        teacher = CapacityUNet(architecture).to(device)
        teacher.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)["model_state"]
        )
        teacher.eval().requires_grad_(False)
        arm = "unguided" if tau is None else f"t{tau:g}-s{strength:g}"
        units = []
        for seed in seeds:
            key = f"{phase}-{family}-e{epoch}-n{steps}-{arm}-{seed}"
            path = root / "units" / (key + ".npz")
            metadata_path = path.with_suffix(".json")
            unit_config = {
                "phase": phase,
                "family": family,
                "epoch": epoch,
                "steps": steps,
                "tau": tau,
                "strength": strength,
                "seed": seed,
                "teacher_sha256": teacher_hash,
                "target_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
                "threshold": inputs.threshold,
            }
            if key in state["completed"]:
                if file_hash(metadata_path) != state["completed"][key]:
                    raise ValueError("E8 unit metadata integrity mismatch")
                unit = json.loads(metadata_path.read_text())
                if (
                    unit["config"] != unit_config
                    or file_hash(path) != unit["artifact_sha256"]
                ):
                    raise ValueError("E8 cached unit configuration/artifact mismatch")
            else:
                log("e8_sampling_started", unit=key)
                begin = time.perf_counter()
                raw = generate_capacity(
                    teacher,
                    inputs.guidance,
                    family=family,
                    targets=targets,
                    seed=seed,
                    steps=steps,
                    config=config,
                    device=device,
                    tau=tau,
                    strength=strength,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - begin
                metrics, arrays = measure(
                    raw,
                    targets,
                    evaluator=inputs.evaluator,
                    guidance=inputs.guidance,
                    threshold=inputs.threshold,
                    reference=reference,
                    reference_radii=radii,
                    real_bank=real_bank,
                    device=device,
                    batch_size=config.batch_size,
                )
                confident = arrays["confidence"] >= inputs.threshold
                member = arrays["in_pixel_manifold"]
                finite = np.isfinite(arrays["raw_images"]).all(axis=(1, 2))
                metrics.update(
                    {
                        "sampling_seconds": elapsed,
                        "teacher_forward_per_sample": steps + int(tau is not None),
                        "teacher_backward_per_sample": int(tau is not None),
                        "confidence_pass_rate": float((confident & finite).mean()),
                        "confidence_only_reject": float(
                            (finite & ~confident & member).mean()
                        ),
                        "membership_only_reject": float(
                            (finite & confident & ~member).mean()
                        ),
                        "both_reject": float((finite & ~confident & ~member).mean()),
                        "per_class": {
                            str(c): {
                                "count": int((arrays["evaluator_class"] == c).sum()),
                                "quality_count": int(
                                    (
                                        arrays["quality_proxy"]
                                        & (arrays["evaluator_class"] == c)
                                    ).sum()
                                ),
                            }
                            for c in range(10)
                        },
                    }
                )
                arrays["sample_ids"] = np.array(
                    [f"e8-{phase}-{i:06d}" for i in range(len(targets))]
                )
                _atomic_npz(path, **arrays)
                unit = {
                    "config": unit_config,
                    "metrics": metrics,
                    "artifact_sha256": file_hash(path),
                }
                _atomic_json(unit, metadata_path)
                state["completed"][key] = file_hash(metadata_path)
                _atomic_json(state, state_path)
                log("e8_sampling_completed", unit=key)
            units.append(unit["metrics"])
            if seed == seeds[0]:
                with np.load(path, allow_pickle=False) as saved:
                    _save_grid(
                        ((saved["raw_images"][:6] + 1) / 2).clip(0, 1),
                        root / "grids" / (key + ".png"),
                        [
                            f"target {t} | proxy {'pass' if q else 'reject'}"
                            for t, q in zip(targets[:6], saved["quality_proxy"][:6])
                        ],
                    )
        return {
            "epoch": epoch,
            "steps": steps,
            "tau": tau,
            "strength": strength,
            "seeds": list(seeds),
            "per_seed": units,
            "aggregate": aggregate(units),
        }

    targets = balanced_targets(config.development_count, 1201)
    for family in ("flow", "diffusion"):
        candidates = [
            evaluate(
                "development",
                family,
                epoch,
                steps,
                None,
                0.0,
                targets,
                tuple(config.development_seeds),
                development_bank,
            )
            for epoch in training.milestones
            for steps in sampler_grid[family]
        ]
        selected_teacher = select_teacher(candidates, config)
        guided = []
        if selected_teacher is not None:
            for tau in config.guidance_times:
                for strength in config.strengths:
                    guided.append(
                        evaluate(
                            "development",
                            family,
                            selected_teacher["epoch"],
                            selected_teacher["steps"],
                            tau,
                            strength,
                            targets,
                            tuple(config.development_seeds),
                            development_bank,
                        )
                    )
        else:
            report["skipped"].append(
                {"family": family, "reason": "no_eligible_unguided_teacher"}
            )
        selected_guidance = (
            select_setting(guided, selected_teacher["aggregate"], config)
            if selected_teacher
            else None
        )
        report["development"][family] = {
            "unguided": candidates,
            "guided": guided,
            "selected_teacher": {k: selected_teacher[k] for k in ("epoch", "steps")}
            if selected_teacher
            else None,
        }
        report["selections"][family] = (
            {k: selected_guidance[k] for k in ("epoch", "steps", "tau", "strength")}
            if selected_guidance
            else None
        )
    selection = {
        "provenance": provenance,
        "selections": report["selections"],
        "development": report["development"],
        "snapshots": {family: item["snapshots"] for family, item in histories.items()},
    }
    selection_path = root / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("E8 immutable development selection changed")
    _atomic_json(selection, selection_path)
    report["selection_sha256"] = file_hash(selection_path)
    if not any(report["selections"].values()):
        report["status"] = "development_no_eligible_teacher_guidance"
    elif not allow_confirmation:
        report["status"] = "awaiting_confirmation_approval"
    else:
        # This reader is deliberately called only after both frozen selection and explicit approval.
        confirmation = inputs.confirmation_reader()
        bank = recall_bank(confirmation)
        targets = balanced_targets(config.confirmation_count, 1302)
        ids = np.array([f"e8-confirmation-{i:06d}" for i in range(len(targets))])
        target_path = root / "confirmation-targets.npz"
        if target_path.exists():
            with np.load(target_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["targets"], targets) or not np.array_equal(
                    saved["sample_ids"], ids
                ):
                    raise ValueError("E8 confirmation targets changed")
        else:
            _atomic_npz(
                target_path, targets=targets, sample_ids=ids, target_seed=np.array(1302)
            )
        report["confirmation"], decisions = {}, {}
        for family, chosen in report["selections"].items():
            if chosen is None:
                continue
            unguided = evaluate(
                "confirmation",
                family,
                chosen["epoch"],
                chosen["steps"],
                None,
                0.0,
                targets,
                (163, 167, 173),
                bank,
            )
            guided = evaluate(
                "confirmation",
                family,
                chosen["epoch"],
                chosen["steps"],
                chosen["tau"],
                chosen["strength"],
                targets,
                (163, 167, 173),
                bank,
            )
            report["confirmation"][family] = {"unguided": unguided, "guided": guided}
            decisions[family] = gate(guided["aggregate"], unguided["aggregate"], config)
        passing = [name for name, decision in decisions.items() if decision["passed"]]

        def rank(name: str) -> tuple[float, float, float, str]:
            metrics = report["confirmation"][name]["guided"]["aggregate"]
            return (
                -metrics["CSR_proxy"]["mean"],
                -metrics["quality_proxy_rate"]["mean"],
                metrics["sampling_seconds"]["mean"],
                name,
            )

        report["decision"] = {
            "families": decisions,
            "chosen_family": min(passing, key=rank) if passing else None,
        }
        report["status"] = "confirmation_passed" if passing else "failed_confirmation"
    report["ended_at"] = datetime.now(timezone.utc).isoformat()
    report["attempts"] = state["attempts"]
    _atomic_json(report, report_path)
    _atomic_text(render(report), report_path.with_suffix(".md"))
    log("e8_completed", outcome=report["status"])
    return report


def render(report: dict[str, Any]) -> str:
    lines = [
        "# E8: capacity-scaled MNIST teacher",
        "",
        f"Status: **{report['status']}**.",
        f"Trainable parameters: {report['parameter_count']}.",
        "",
        "| Family/epoch/steps/arm | Quality | CSR | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for family, arms in report["development"].items():
        for arm in arms["unguided"] + arms["guided"]:
            values = [
                f"{arm['aggregate'][key]['mean']:.6f} ± {arm['aggregate'][key]['std']:.6f}"
                for key in (
                    "quality_proxy_rate",
                    "CSR_proxy",
                    "pixel_precision_proxy",
                    "pixel_recall_proxy",
                )
            ]
            lines.append(
                f"| {family}/{arm['epoch']}/{arm['steps']}/{arm['tau']},{arm['strength']} | "
                + " | ".join(values)
                + " |"
            )
    lines += [
        "",
        f"Selections: `{report['selections']}`.",
        "Generation-seed variance is not training replication.",
        "Confirmation is never opened without explicit approval. Official tests untouched.",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--allow-confirmation",
        action="store_true",
        help="use ONLY after separate user approval",
    )
    args = parser.parse_args()
    if args.device != "cuda" or not os.environ.get("JOB_ID"):
        raise ValueError(
            "formal E8 requires an approved SCC GPU batch job; use capacity_smoke for tiny CPU work"
        )
    reject_closed_run("exp/E8-final")
    device = select_device(args.device)
    base = Path("experiments/E8-mnist-capacity-teacher")
    verify_legacy_paths(base / "frozen_paths.json")
    if normalized(_run_context(device))["git_dirty"] is not False:
        raise ValueError("formal E8 requires a clean tree before reading inputs")
    inputs = load_frozen(
        Path("data/mnist"),
        Path("reports/e6-mnist-teacher-calibration.json"),
        Path("results/E6-mnist-teacher-calibration"),
        device,
    )
    run_capacity(
        inputs,
        root=Path("results/E8-mnist-capacity-teacher"),
        report_path=Path("reports/e8-mnist-capacity-teacher.json"),
        spec=base / "spec.md",
        device=device,
        allow_confirmation=args.allow_confirmation,
        require_clean=True,
    )


if __name__ == "__main__":
    main()
