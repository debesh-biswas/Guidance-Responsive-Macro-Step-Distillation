"""E7: fixed-prefix MNIST teacher duration study with frozen E6 evaluators."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

from guidance_benchmark.core.source_paths import source_path

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from guidance_benchmark.core.io import _atomic_json, _atomic_npz, _atomic_text
from guidance_benchmark.legacy.mnist.mnist import (
    MnistConfig,
    aggregate,
    alpha_schedule,
    balanced_targets,
    bank_indices,
    gate,
    generate,
    image_tensor,
    log,
    make_model,
    measure,
    neighbor_radii,
    noisy_batch,
    pixel_features,
)
from guidance_benchmark.legacy.mnist.mnist_data import file_hash, split_indices
from guidance_benchmark.core.io import _atomic_torch_save
from guidance_benchmark.core.devices import select_device


def validate_milestones(milestones: tuple[int, ...]) -> None:
    if (
        len(milestones) < 2
        or milestones != tuple(sorted(set(milestones)))
        or milestones[0] < 1
    ):
        raise ValueError(
            "milestones must be distinct, ordered positive epochs with a control"
        )


def train_snapshots(
    family: str,
    train_raw: np.ndarray,
    development_raw: np.ndarray,
    *,
    root: Path,
    config: MnistConfig,
    milestones: tuple[int, ...],
    provenance: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    """Train one uninterrupted prefix; export exact EMA states and atomically recover epochs."""
    validate_milestones(milestones)
    if family not in ("flow", "diffusion") or config.teacher_epochs != milestones[-1]:
        raise ValueError(
            "family or total epoch count differs from the fixed duration grid"
        )
    recovery_path = root / f"{family}-recovery.pt"
    metadata_path = root / f"{family}-training.json"

    def verify_snapshots(records: dict[str, object]) -> None:
        for epoch, record in records.items():
            path = root / f"{family}-epoch-{epoch}.pt"
            if not path.exists() or file_hash(path) != record["sha256"]:
                raise ValueError("duration snapshot integrity mismatch")

    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata["provenance"] != provenance
            or metadata["family"] != family
            or len(metadata["history"]) != milestones[-1]
            or set(metadata["snapshots"]) != {str(epoch) for epoch in milestones}
        ):
            raise ValueError("duration training provenance mismatch")
        verify_snapshots(metadata["snapshots"])
        return metadata
    torch.manual_seed(301)
    model = make_model(family, config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    noise_generator = torch.Generator().manual_seed(307 if family == "flow" else 311)
    loader_generator = torch.Generator().manual_seed(313)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_raw.copy())),
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    alpha = alpha_schedule(config.diffusion_steps, device)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    history, snapshots = [], {}
    first_epoch = 1
    if recovery_path.exists():
        saved = torch.load(recovery_path, map_location=device, weights_only=True)
        if (
            saved["provenance"] != provenance
            or saved["family"] != family
            or saved["milestones"] != list(milestones)
        ):
            raise ValueError("duration recovery configuration/source/input mismatch")
        verify_snapshots(saved["snapshots"])
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema, history, snapshots = saved["ema"], saved["history"], saved["snapshots"]
        first_epoch = saved["next_epoch"]
        if (
            not 1 <= first_epoch <= milestones[-1] + 1
            or len(history) != first_epoch - 1
        ):
            raise ValueError("duration recovery epoch/history mismatch")
        loader_generator.set_state(saved["loader_rng"].cpu())
        noise_generator.set_state(saved["noise_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
    development = image_tensor(development_raw, torch.device("cpu"), teacher=True)
    started = datetime.now(timezone.utc).isoformat()
    for epoch in range(first_epoch, milestones[-1] + 1):
        model.train()
        total = 0.0
        for (raw,) in loader:
            clean = image_tensor(raw, device, teacher=True)
            noisy, times, target = noisy_batch(clean, family, noise_generator, alpha)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(noisy, times), target)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite duration training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(raw)
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    ema[name].mul_(config.ema_decay).add_(
                        value, alpha=1 - config.ema_decay
                    )
        model.eval()
        current = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        model.load_state_dict(ema)
        generator = torch.Generator().manual_seed(401)
        validation = 0.0
        with torch.no_grad():
            for start in range(0, len(development), config.batch_size):
                clean = development[start : start + config.batch_size].to(device)
                noisy, times, target = noisy_batch(clean, family, generator, alpha)
                validation += float(F.mse_loss(model(noisy, times), target)) * len(
                    clean
                )
        validation /= len(development)
        if not np.isfinite(validation):
            raise ValueError("nonfinite duration validation loss")
        model.load_state_dict(current)
        history.append(
            {
                "epoch": epoch,
                "training_loss": total / len(train_raw),
                "validation_loss": validation,
            }
        )
        if epoch in milestones:
            path = root / f"{family}-epoch-{epoch}.pt"
            _atomic_torch_save(
                {
                    "family": family,
                    "epoch": epoch,
                    "provenance": provenance,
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
                "family": family,
                "provenance": provenance,
                "milestones": list(milestones),
                "next_epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema,
                "history": history,
                "snapshots": snapshots,
                "loader_rng": loader_generator.get_state(),
                "noise_rng": noise_generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
            },
            recovery_path,
        )
        log("duration_epoch_checkpoint", family=family, **history[-1])
    verify_snapshots(snapshots)
    metadata = {
        "family": family,
        "provenance": provenance,
        "started_at": started,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "history": history,
        "snapshots": snapshots,
        "train_count": len(train_raw),
    }
    _atomic_json(metadata, metadata_path)
    return metadata


def teacher_eligible(metrics: dict[str, object], config: MnistConfig) -> bool:
    return (
        metrics["quality_proxy_rate"]["mean"] >= config.minimum_quality
        and min(metrics["class_fractions"]["mean"]) >= config.minimum_class_fraction
    )


def duration_rule(
    guided: dict[str, object],
    unguided: dict[str, object],
    control: dict[str, object],
    config: MnistConfig,
) -> dict[str, bool]:
    result = {
        name: value
        for name, value in gate(guided, unguided, config).items()
        if name != "passed"
    }
    result["duration_quality_gain"] = (
        unguided["quality_proxy_rate"]["mean"] > control["quality_proxy_rate"]["mean"]
    )
    return result | {"passed": all(result.values())}


def select_duration(
    candidates: list[dict[str, object]],
    control: dict[str, object],
    config: MnistConfig,
    control_epoch: int = 20,
) -> dict[str, object] | None:
    eligible = [
        item
        for item in candidates
        if item["epoch"] > control_epoch
        and duration_rule(
            item["aggregate"], item["unguided_aggregate"], control, config
        )["passed"]
    ]
    return (
        min(
            eligible,
            key=lambda item: (
                -item["aggregate"]["CSR_proxy"]["mean"],
                -item["aggregate"]["quality_proxy_rate"]["mean"],
                item["epoch"],
                item["strength"],
                item["tau"],
            ),
        )
        if eligible
        else None
    )


def render_duration(report: dict[str, object]) -> str:
    lines = [
        "# E7: Longer MNIST Teacher Training",
        "",
        f"Status: **{report['status']}**.",
        "",
        "Exact EMA snapshots share a continuous training prefix. Evaluators/quality gates are frozen.",
        "",
    ]
    for phase in ("development", "confirmation"):
        if phase not in report:
            continue
        lines += [
            f"## {phase}",
            "",
            "| Family/epoch/arm | CSR proxy | Quality proxy | Pixel precision | Pixel recall |",
            "|---|---|---|---|---|",
        ]
        for family, epochs in report[phase].items():
            for epoch, arms in epochs.items():
                for name, arm in arms.items():
                    metrics = arm["aggregate"]
                    values = [
                        f"{metrics[key]['mean']:.4f} ± {metrics[key]['std']:.4f}"
                        for key in (
                            "CSR_proxy",
                            "quality_proxy_rate",
                            "pixel_precision_proxy",
                            "pixel_recall_proxy",
                        )
                    ]
                    lines.append(
                        f"| {family}/{epoch}/{name} | " + " | ".join(values) + " |"
                    )
    lines += [
        "",
        f"Skipped guidance grids: `{report.get('skipped_grids')}`.",
        f"Selections: `{report['selections']}`.",
        f"Decision: `{report.get('decision')}`.",
        "Variance is over generation seeds, not independent teacher-training seeds.",
        "No response model trained; official tests untouched.",
        "",
    ]
    return "\n".join(lines)


def run_duration(
    *,
    data_root: Path,
    e6_path: Path,
    e6_root: Path,
    root: Path,
    report_path: Path,
    summary_path: Path,
    spec: Path,
    device_name: str = "cuda",
    milestones: tuple[int, ...] = (20, 50, 100),
    config: MnistConfig | None = None,
    require_clean: bool = False,
) -> dict[str, object]:
    if require_clean:
        reject_closed_run("exp/E7-final")
    from guidance_benchmark.core.runtime import _run_context
    from guidance_benchmark.core.plotting import _save_grid

    validate_milestones(milestones)
    e6 = json.loads(e6_path.read_text())
    frozen = MnistConfig(**e6["provenance"]["config"])
    expected = replace(
        frozen, teacher_epochs=milestones[-1], confirmation_seeds=(163, 167, 173)
    )
    config = expected if config is None else config
    config.validate()
    if json.loads(json.dumps(asdict(config))) != json.loads(
        json.dumps(asdict(expected))
    ):
        raise ValueError(
            "E7 changes a frozen E6 configuration beyond registered duration/confirmation seeds"
        )
    device = select_device(device_name)
    context = json.loads(json.dumps(_run_context(device)))
    context["loaded_modules"] = os.environ.get("LOADEDMODULES", "")
    context["resources"] = {
        "gpu_count": 1,
        "cores": 8,
        "host_memory_gb": 32,
        "walltime_seconds": 14400,
    }
    if require_clean and (
        context["git_dirty"] is not False or milestones != (20, 50, 100)
    ):
        raise ValueError("formal E7 requires a clean tree and registered milestones")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    context["determinism"] = {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "remaining": "CUDA kernels may differ across hardware/library versions",
    }
    for name in ("mnist", "mnist_data", "teacher"):
        if file_hash(source_path(name)) != e6["provenance"]["sources"][name]:
            raise ValueError("frozen E6 sampling/model/data helper changed")
    manifest_path = data_root / "manifest.json"
    if file_hash(manifest_path) != e6["provenance"]["manifest_sha256"]:
        raise ValueError("dataset manifest differs from frozen E6")
    manifest = json.loads(manifest_path.read_text())
    if manifest["official_test_downloaded"] is not False:
        raise ValueError("official test provenance differs from registration")
    if require_clean:
        if manifest["count"] != 60000 or any(
            not np.array_equal(manifest["indices"][name], ids)
            for name, ids in split_indices().items()
        ):
            raise ValueError("formal E7 split differs from registration")
    classifier_hashes = {}
    for role in ("guidance", "evaluator"):
        path = e6_root / "models" / f"{role}.pt"
        classifier_hashes[role] = file_hash(path)
        if classifier_hashes[role] != e6["model_hashes"][role]:
            raise ValueError("frozen classifier checkpoint integrity mismatch")
    provenance = json.loads(
        json.dumps(
            {
                "config": asdict(config),
                "milestones": milestones,
                "e6_report_sha256": file_hash(e6_path),
                "data_manifest_sha256": file_hash(manifest_path),
                "split_sha256": e6["provenance"]["split_sha256"],
                "classifier_sha256": classifier_hashes,
                "confidence_threshold": e6["confidence_threshold"],
                "spec_sha256": file_hash(spec),
                "device": str(device),
                "sources": {
                    name: file_hash(source_path(name))
                    for name in (
                        "mnist_duration",
                        "mnist",
                        "mnist_data",
                        "teacher",
                        "response",
                        "calibration",
                        "cli",
                        "evaluation",
                    )
                },
                "software": {
                    name: context[name]
                    for name in ("python_version", "torch_version", "numpy_version")
                },
            }
        )
    )
    state_path = root / "run.json"
    state = {"provenance": provenance, "attempts": [], "completed": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["provenance"] != provenance:
            raise ValueError("E7 recovery source/config/input mismatch")
    started = datetime.now(timezone.utc).isoformat()
    state["attempts"].append(context | {"started_at": started})
    _atomic_json(state, state_path)

    def read_split(name: str) -> dict[str, np.ndarray]:
        path = data_root / f"{name}.npz"
        if file_hash(path) != provenance["split_sha256"][name]:
            raise ValueError("E7 input partition integrity mismatch")
        with np.load(path, allow_pickle=False) as saved:
            arrays = {
                key: saved[key].copy()
                for key in ("images", "labels", "original_indices")
            }
        if not np.array_equal(arrays["original_indices"], manifest["indices"][name]):
            raise ValueError("E7 original split IDs mismatch")
        return arrays

    training, development = read_split("train"), read_split("development")
    models = {}
    for role in ("guidance", "evaluator"):
        model = make_model(role, config, device)
        model.load_state_dict(
            torch.load(
                e6_root / "models" / f"{role}.pt",
                map_location=device,
                weights_only=True,
            )["model_state"]
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        models[role] = model
    threshold = e6["confidence_threshold"]
    reference_ids = bank_indices(
        np.arange(len(training["images"])),
        training["labels"],
        config.reference_per_class,
    )
    if not np.array_equal(
        training["original_indices"][reference_ids], e6["reference_indices"]
    ):
        raise ValueError("frozen pixel reference IDs mismatch")
    reference = pixel_features(
        image_tensor(training["images"][reference_ids], device, teacher=False)[:, 0]
    )
    radii = neighbor_radii(reference)
    dev_ids = bank_indices(
        np.arange(len(development["images"])),
        development["labels"],
        config.reference_per_class,
    )
    dev_bank = pixel_features(
        image_tensor(development["images"][dev_ids], device, teacher=False)[:, 0]
    )
    histories = {
        family: train_snapshots(
            family,
            training["images"],
            development["images"],
            root=root / "models",
            config=config,
            milestones=milestones,
            provenance=provenance,
            device=device,
        )
        for family in ("flow", "diffusion")
    }
    report = context | {
        "started_at": started,
        "provenance": provenance,
        "training": histories,
        "development": {},
        "selections": {},
        "skipped_grids": [],
    }

    def evaluate(
        phase: str,
        family: str,
        epoch: int,
        tau: float | None,
        strength: float,
        targets: np.ndarray,
        seeds: tuple[int, ...],
        real_bank: torch.Tensor,
    ) -> dict[str, object]:
        model_path = root / "models" / f"{family}-epoch-{epoch}.pt"
        snapshot_hash = histories[family]["snapshots"][str(epoch)]["sha256"]
        if file_hash(model_path) != snapshot_hash:
            raise ValueError("evaluation snapshot integrity mismatch")
        teacher = make_model(family, config, device)
        teacher.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)[
                "model_state"
            ]
        )
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        name = "unguided" if tau is None else f"t{tau:g}-s{strength:g}"
        units = []
        for seed in seeds:
            key = f"{phase}-{family}-e{epoch}-{name}-{seed}"
            path = root / "units" / (key + ".npz")
            metadata_path = path.with_suffix(".json")
            unit_config = {
                "phase": phase,
                "family": family,
                "epoch": epoch,
                "tau": tau,
                "strength": strength,
                "seed": seed,
                "count": len(targets),
                "target_seed": 1201 if phase == "development" else 1302,
                "teacher_sha256": snapshot_hash,
                "classifier_sha256": classifier_hashes,
                "threshold": threshold,
            }
            if key in state["completed"]:
                if file_hash(metadata_path) != state["completed"][key]:
                    raise ValueError("E7 unit JSON integrity mismatch")
                unit = json.loads(metadata_path.read_text())
                if (
                    unit["config"] != unit_config
                    or file_hash(path) != unit["artifact_sha256"]
                ):
                    raise ValueError("E7 unit configuration/artifact mismatch")
            else:
                log("duration_sampling_started", unit=key)
                start = time.perf_counter()
                outputs = generate(
                    teacher,
                    models["guidance"],
                    family=family,
                    targets=targets,
                    seed=seed,
                    config=config,
                    device=device,
                    tau=tau,
                    strength=strength,
                )
                elapsed = time.perf_counter() - start
                metrics, arrays = measure(
                    outputs,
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
                metrics["sampling_seconds"] = elapsed
                metrics["teacher_forward_per_sample"] = config.steps + int(
                    tau is not None
                )
                metrics["teacher_backward_per_sample"] = int(tau is not None)
                arrays["sample_ids"] = np.array(
                    [f"e7-{phase}-{i:06d}" for i in range(len(targets))]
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
                log("duration_sampling_completed", unit=key)
            units.append(unit["metrics"])
            if seed == seeds[0]:
                with np.load(path, allow_pickle=False) as saved:
                    images = ((saved["raw_images"][:6] + 1) / 2).clip(0, 1)
                    qualities = saved["quality_proxy"][:6]
                _save_grid(
                    images,
                    root / "grids" / f"{phase}-{family}-e{epoch}-{name}.png",
                    [
                        f"target {int(label)} | proxy {'pass' if good else 'reject'}"
                        for label, good in zip(targets[:6], qualities)
                    ],
                )
        return {
            "epoch": epoch,
            "tau": tau,
            "strength": strength,
            "seeds": list(seeds),
            "per_seed": units,
            "aggregate": aggregate(units),
        }

    targets = balanced_targets(config.development_count, 1201)
    for family in ("flow", "diffusion"):
        epoch_reports, candidates = {}, []
        for epoch in milestones:
            unguided = evaluate(
                "development",
                family,
                epoch,
                None,
                0.0,
                targets,
                config.development_seeds,
                dev_bank,
            )
            arms = {"unguided": unguided}
            if teacher_eligible(unguided["aggregate"], config):
                for tau in config.guidance_times:
                    for strength in config.strengths:
                        guided = evaluate(
                            "development",
                            family,
                            epoch,
                            tau,
                            strength,
                            targets,
                            config.development_seeds,
                            dev_bank,
                        )
                        arms[f"t{tau:g}-s{strength:g}"] = guided
                        candidates.append(
                            guided | {"unguided_aggregate": unguided["aggregate"]}
                        )
            else:
                report["skipped_grids"].append(
                    {
                        "family": family,
                        "epoch": epoch,
                        "reason": "unguided_quality_or_coverage",
                    }
                )
            epoch_reports[str(epoch)] = arms
        control = epoch_reports[str(milestones[0])]["unguided"]
        for epoch in milestones[1:]:
            values = [
                current["quality_proxy_rate"] - baseline["quality_proxy_rate"]
                for current, baseline in zip(
                    epoch_reports[str(epoch)]["unguided"]["per_seed"],
                    control["per_seed"],
                )
            ]
            epoch_reports[str(epoch)]["unguided"][
                "paired_quality_gain_over_control"
            ] = {
                "per_seed": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        report["development"][family] = epoch_reports
        chosen = select_duration(
            candidates, control["aggregate"], config, milestones[0]
        )
        report["selections"][family] = (
            {key: chosen[key] for key in ("epoch", "tau", "strength")}
            if chosen
            else None
        )
    frozen_selection = {
        "provenance": provenance,
        "reference_indices": e6["reference_indices"],
        "snapshots": {name: item["snapshots"] for name, item in histories.items()},
        "selections": report["selections"],
        "development": report["development"],
    }
    selection_path = root / "selection.json"
    if (
        selection_path.exists()
        and json.loads(selection_path.read_text()) != frozen_selection
    ):
        raise ValueError("E7 frozen selection changed on recovery")
    _atomic_json(frozen_selection, selection_path)
    if not any(report["selections"].values()):
        report["status"] = "development_no_eligible_duration_guidance"
    else:
        confirmation = read_split("confirmation")
        ids = bank_indices(
            np.arange(len(confirmation["images"])),
            confirmation["labels"],
            config.reference_per_class,
        )
        real_bank = pixel_features(
            image_tensor(confirmation["images"][ids], device, teacher=False)[:, 0]
        )
        targets = balanced_targets(config.confirmation_count, 1302)
        target_path = root / "confirmation-targets.npz"
        expected_ids = np.array(
            [f"e7-confirmation-{i:06d}" for i in range(len(targets))]
        )
        if target_path.exists():
            with np.load(target_path, allow_pickle=False) as saved:
                if (
                    not np.array_equal(saved["targets"], targets)
                    or not np.array_equal(saved["sample_ids"], expected_ids)
                    or int(saved["seed"]) != 1302
                ):
                    raise ValueError("E7 confirmation target integrity mismatch")
        else:
            _atomic_npz(
                target_path,
                targets=targets,
                sample_ids=expected_ids,
                seed=np.array(1302),
            )
        report["confirmation"], decisions = {}, {}
        for family, selected in report["selections"].items():
            if selected is None:
                continue
            epoch = selected["epoch"]
            control = evaluate(
                "confirmation",
                family,
                milestones[0],
                None,
                0.0,
                targets,
                config.confirmation_seeds,
                real_bank,
            )
            unguided = evaluate(
                "confirmation",
                family,
                epoch,
                None,
                0.0,
                targets,
                config.confirmation_seeds,
                real_bank,
            )
            guided = evaluate(
                "confirmation",
                family,
                epoch,
                selected["tau"],
                selected["strength"],
                targets,
                config.confirmation_seeds,
                real_bank,
            )
            report["confirmation"][family] = {
                str(milestones[0]): {"unguided": control},
                str(epoch): {"unguided": unguided, "selected": guided},
            }
            decisions[family] = duration_rule(
                guided["aggregate"], unguided["aggregate"], control["aggregate"], config
            )
        passing = [name for name, result in decisions.items() if result["passed"]]

        def rank(name: str) -> tuple[float, float, float, str]:
            metrics = report["confirmation"][name][
                str(report["selections"][name]["epoch"])
            ]["selected"]["aggregate"]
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
        report["confirmation_targets_sha256"] = file_hash(target_path)
    report["selection_sha256"] = file_hash(selection_path)
    report["ended_at"] = datetime.now(timezone.utc).isoformat()
    report["attempts"] = state["attempts"]
    _atomic_json(report, report_path)
    _atomic_text(render_duration(report), summary_path)
    log("e7_completed", outcome=report["status"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    reject_closed_run("exp/E7-final")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_duration(
            data_root=Path("data/mnist"),
            e6_path=Path("reports/e6-mnist-teacher-calibration.json"),
            e6_root=Path("results/E6-mnist-teacher-calibration"),
            root=Path("results/E7-mnist-longer-training"),
            report_path=Path("reports/e7-mnist-longer-training.json"),
            summary_path=Path("reports/e7-mnist-longer-training.md"),
            spec=Path("experiments/E7-mnist-longer-training/spec.md"),
            device_name=args.device,
            require_clean=True,
        )
    except Exception as error:
        log("e7_failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
