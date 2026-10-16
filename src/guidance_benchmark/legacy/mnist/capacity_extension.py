"""E9: validated, isolated continuation of E8 without changing its engine."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

import argparse
import json
import logging
import math
import os
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from guidance_benchmark.core.io import _atomic_json, _atomic_text
from guidance_benchmark.legacy.mnist.capacity_experiment import (
    FrozenInputs,
    load_frozen,
    render,
    run_capacity,
    source_hashes,
    verify_legacy_paths,
)
from guidance_benchmark.legacy.mnist.capacity_training import (
    TrainingConfig,
    array_hash,
    normalized,
)
from guidance_benchmark.legacy.mnist.capacity_unet import UNetConfig
from guidance_benchmark.core.runtime import _run_context
from guidance_benchmark.legacy.mnist.mnist_data import file_hash
from guidance_benchmark.core.io import _atomic_torch_save
from guidance_benchmark.core.devices import select_device


BASE = Path("experiments/E9-mnist-150-epochs")
PARENT = Path("results/E8-mnist-capacity-teacher")
GRID = {"flow": (50, 100), "diffusion": (50, 100, 250)}


@dataclass(frozen=True)
class ExtensionTrainingConfig(TrainingConfig):
    """Separate E9 bound; the frozen E8 validator still rejects epochs >100."""

    epochs: int = 150
    milestones: tuple[int, ...] = (100, 150)

    def validate(self) -> None:
        values = asdict(self) | {"epochs": 1, "milestones": (1,)}
        TrainingConfig(**values).validate()
        if (
            not 1 < self.epochs <= 150
            or len(self.milestones) != 2
            or self.milestones != tuple(sorted(set(self.milestones)))
            or self.milestones[0] < 1
            or self.milestones[-1] != self.epochs
        ):
            raise ValueError("invalid E9 extension epochs/milestones")


def checked_artifact(path: Path, manifest: dict[str, Any]) -> str:
    """Hash only explicitly required parent artifacts, never traverse datasets."""
    expected = manifest["artifact_sha256"].get(str(path))
    if expected is None or not path.is_file() or file_hash(path) != expected:
        raise ValueError(f"E9 parent artifact integrity mismatch: {path}")
    return expected


def validate_cuda_rng(saved: dict[str, Any], device: torch.device) -> None:
    if device.type == "cuda" and len(saved["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("E9 CUDA RNG device-count mismatch; refusing RNG reset")


def prepare_extension(
    inputs: FrozenInputs,
    *,
    parent_root: Path,
    parent_report: Path,
    parent_manifest: Path,
    root: Path,
    spec: Path,
    architecture: UNetConfig,
    training: ExtensionTrainingConfig,
    sampler_grid: dict[str, tuple[int, ...]],
    device: torch.device,
) -> FrozenInputs:
    """Import full state once, preserving parent bytes and advanced child recovery.

    Only provenance and retained milestone records change in the isolated child
    recovery. Model/optimizer/EMA/RNG/history/global step remain verbatim. Intent
    is persisted before payload so interruption between writes is recoverable.
    """
    training.validate()
    architecture.validate()
    if (
        root.resolve() == parent_root.resolve()
        or parent_root.resolve() in root.resolve().parents
    ):
        raise ValueError("E9 child root must be separate from E8 parent")
    manifest = json.loads(parent_manifest.read_text())
    checked_artifact(parent_report, manifest)
    parent = json.loads(parent_report.read_text())
    original = parent["provenance"]
    context = normalized(_run_context(device))
    expected = {
        "inputs": inputs.provenance,
        "architecture": normalized(asdict(architecture)),
        "sampler_grid": normalized(sampler_grid),
        "metrics_config": normalized(asdict(inputs.metrics)),
        "threshold": inputs.threshold,
        "sources": source_hashes(),
        "device": str(device),
        "software": {
            k: context[k] for k in ("python_version", "torch_version", "numpy_version")
        },
        "seeds": {
            "initialization": 301,
            "loader": 313,
            "flow_noise": 307,
            "diffusion_noise": 311,
            "validation_noise": 401,
            "development_targets": 1201,
            "development_noise": list(inputs.metrics.development_seeds),
            "confirmation_targets": 1302,
            "confirmation_noise": [163, 167, 173],
        },
    }
    if any(original.get(key) != value for key, value in expected.items()):
        raise ValueError("E9 parent source/software/config/input mismatch")
    if (
        manifest["source_sha256"] != source_hashes()
        or parent.get("git_dirty") is not False
    ):
        raise ValueError("E9 parent source/clean-run mismatch")
    if parent["status"] != "development_no_eligible_teacher_guidance":
        raise ValueError("E9 requires completed negative E8 parent")
    start = original["training"]["epochs"]
    if training.milestones[0] != start or training.epochs <= start:
        raise ValueError("E9 must continue from parent's final epoch")
    knobs = normalized(asdict(training))
    if {k: v for k, v in knobs.items() if k not in ("epochs", "milestones")} != {
        k: v
        for k, v in original["training"].items()
        if k not in ("epochs", "milestones")
    }:
        raise ValueError("E9 cannot change parent optimizer/training settings")
    lineage: dict[str, Any] = {
        "experiment": "E9",
        "parent_executed_commit": manifest["executed_commit"],
        "parent_manifest_sha256": file_hash(parent_manifest),
        "parent_report_sha256": file_hash(parent_report),
        "extension_source_sha256": file_hash(Path(__file__)),
        "start_epoch": start,
        "end_epoch": training.epochs,
        "families": {},
    }
    for family in ("flow", "diffusion"):
        paths = [
            parent_root / "models" / f"{family}-{suffix}"
            for suffix in ("training.json", "recovery.pt", f"epoch-{start}.pt")
        ]
        lineage["families"][family] = {
            path.name: checked_artifact(path, manifest) for path in paths
        }
    child_inputs = replace(
        inputs, provenance=normalized(inputs.provenance | {"extension": lineage})
    )
    provenance = original | {
        "inputs": child_inputs.provenance,
        "training": knobs,
        "spec_sha256": file_hash(spec),
    }
    for family in ("flow", "diffusion"):
        parent_models = parent_root / "models"
        metadata = json.loads((parent_models / f"{family}-training.json").read_text())
        saved = torch.load(
            parent_models / f"{family}-recovery.pt",
            map_location="cpu",
            weights_only=True,
        )
        original_fingerprint = normalized(
            {
                "family": family,
                "architecture": asdict(architecture),
                "training": original["training"],
                "provenance": original,
                "train_sha256": array_hash(inputs.train["images"]),
                "dev_sha256": array_hash(inputs.development["images"]),
            }
        )
        steps = math.ceil(len(inputs.train["images"]) / training.batch_size)
        if (
            saved["fingerprint"] != original_fingerprint
            or metadata["fingerprint"] != original_fingerprint
            or parent["training"][family] != metadata
            or saved["next_epoch"] != start + 1
            or saved["global_step"] != start * steps
            or len(saved["history"]) != start
            or saved["history"] != metadata["history"]
            or [row["epoch"] for row in saved["history"]] != list(range(1, start + 1))
            or saved["snapshots"] != metadata["snapshots"]
            or set(saved["snapshots"])
            != {str(e) for e in original["training"]["milestones"]}
        ):
            raise ValueError("E9 parent recovery fingerprint/history/step mismatch")
        for epoch, record in saved["snapshots"].items():
            snapshot = parent_models / f"{family}-epoch-{epoch}.pt"
            if checked_artifact(snapshot, manifest) != record["sha256"]:
                raise ValueError("E9 parent snapshot record mismatch")
        validate_cuda_rng(saved, device)
        fingerprint = normalized(
            original_fingerprint | {"training": knobs, "provenance": provenance}
        )
        model_root = root / "models"
        intent_path = model_root / f"{family}-import.json"
        recovery = model_root / f"{family}-recovery.pt"
        snapshot_path = model_root / f"{family}-epoch-{start}.pt"
        intent = {"fingerprint": fingerprint, "lineage": lineage, "family": family}
        if intent_path.exists():
            if json.loads(intent_path.read_text()) != intent:
                raise ValueError("E9 imported source/config/input/parent mismatch")
        elif recovery.exists() or snapshot_path.exists():
            raise ValueError("E9 child state has no import intent")
        else:
            _atomic_json(intent, intent_path)
        source_snapshot = parent_models / snapshot_path.name
        if snapshot_path.exists():
            if file_hash(snapshot_path) != file_hash(source_snapshot):
                raise ValueError("E9 imported epoch control integrity mismatch")
        else:
            # _atomic_text cannot preserve binary data; exclusive temp + atomic rename.
            temporary = snapshot_path.with_suffix(".pt.import.tmp")
            with source_snapshot.open("rb") as source, temporary.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            temporary.replace(snapshot_path)
        if recovery.exists():
            child = torch.load(recovery, map_location="cpu", weights_only=True)
            if (
                child["fingerprint"] != fingerprint
                or not start + 1 <= child["next_epoch"] <= training.epochs + 1
            ):
                raise ValueError("E9 child recovery fingerprint/epoch mismatch")
            validate_cuda_rng(child, device)
        else:
            saved["fingerprint"] = fingerprint
            saved["snapshots"] = {str(start): saved["snapshots"][str(start)]}
            _atomic_torch_save(saved, recovery)
    return child_inputs


def paired_changes(report: dict[str, Any]) -> dict[str, Any]:
    """Generate matched generation-seed deltas; never compare independent seeds."""
    start = report["provenance"]["training"]["milestones"][0]
    end = report["provenance"]["training"]["epochs"]
    changes: dict[str, Any] = {}
    for family, arms in report["development"].items():
        controls = {
            arm["steps"]: arm for arm in arms["unguided"] if arm["epoch"] == start
        }
        changes[family] = []
        for arm in arms["unguided"]:
            if arm["epoch"] != end:
                continue
            control = controls[arm["steps"]]
            if arm["seeds"] != control["seeds"] or len(arm["per_seed"]) != len(
                control["per_seed"]
            ):
                raise ValueError("E9 paired generation-seed mismatch")
            metrics: dict[str, Any] = {}
            for metric in (
                "quality_proxy_rate",
                "CSR_proxy",
                "pixel_precision_proxy",
                "pixel_recall_proxy",
                "minimum_class_fraction",
            ):
                values = [
                    min(a["class_fractions"]) - min(b["class_fractions"])
                    if metric == "minimum_class_fraction"
                    else a[metric] - b[metric]
                    for a, b in zip(arm["per_seed"], control["per_seed"])
                ]
                metrics[metric] = {
                    "per_seed": values,
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                }
            changes[family].append(
                {
                    "steps": arm["steps"],
                    "from_epoch": start,
                    "to_epoch": end,
                    "seeds": arm["seeds"],
                    "metrics": metrics,
                }
            )
    return changes


def run_extension(
    inputs: FrozenInputs,
    *,
    parent_root: Path,
    parent_report: Path,
    parent_manifest: Path,
    root: Path,
    report_path: Path,
    spec: Path,
    architecture: UNetConfig = UNetConfig(),
    training: ExtensionTrainingConfig = ExtensionTrainingConfig(),
    sampler_grid: dict[str, tuple[int, ...]] | None = None,
    device: torch.device = torch.device("cpu"),
    require_clean: bool = False,
) -> dict[str, Any]:
    if require_clean:
        reject_closed_run("exp/E9-final")
    if require_clean and normalized(_run_context(device))["git_dirty"] is not False:
        raise ValueError("formal E9 requires a clean tree before importing state")
    grid = sampler_grid or GRID
    child_inputs = prepare_extension(
        inputs,
        parent_root=parent_root,
        parent_report=parent_report,
        parent_manifest=parent_manifest,
        root=root,
        spec=spec,
        architecture=architecture,
        training=training,
        sampler_grid=grid,
        device=device,
    )
    report = run_capacity(
        child_inputs,
        root=root,
        report_path=report_path,
        spec=spec,
        architecture=architecture,
        training=training,
        sampler_grid=grid,
        device=device,
        allow_confirmation=False,
        require_clean=require_clean,
    )
    report["experiment"] = "E9"
    report["paired_changes"] = paired_changes(report)
    report["extension"] = child_inputs.provenance["extension"]
    _atomic_json(report, report_path)
    text = render(report).replace(
        "# E8: capacity-scaled MNIST teacher",
        "# E9: MNIST teacher continuation to 150 epochs",
        1,
    )
    text += "\n| Family/steps | Paired quality change (150 minus 100) |\n|---|---|\n"
    for family, changes in report["paired_changes"].items():
        for change in changes:
            value = change["metrics"]["quality_proxy_rate"]
            text += f"| {family}/{change['steps']} | {value['mean']:+.6f} ± {value['std']:.6f} |\n"
    text += "\nEpoch100 controls are byte-identical E8 EMA snapshots. Paired sample IDs retain the inherited E8 prefix; all E9 artifacts use a separate root.\n"
    _atomic_text(text, report_path.with_suffix(".md"))
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device != "cuda" or not os.environ.get("JOB_ID"):
        raise ValueError("formal E9 requires an approved SCC GPU batch job")
    reject_closed_run("exp/E9-final")
    device = select_device(args.device)
    verify_legacy_paths(BASE / "frozen_paths.json")
    if normalized(_run_context(device))["git_dirty"] is not False:
        raise ValueError("formal E9 requires a clean tree before reading inputs")
    inputs = load_frozen(
        Path("data/mnist"),
        Path("reports/e6-mnist-teacher-calibration.json"),
        Path("results/E6-mnist-teacher-calibration"),
        device,
    )
    run_extension(
        inputs,
        parent_root=PARENT,
        parent_report=Path("reports/e8-mnist-capacity-teacher.json"),
        parent_manifest=Path(
            "experiments/E8-mnist-capacity-teacher/result-manifest.json"
        ),
        root=Path("results/E9-mnist-150-epochs"),
        report_path=Path("reports/e9-mnist-150-epochs.json"),
        spec=BASE / "spec.md",
        device=device,
        require_clean=True,
    )


if __name__ == "__main__":
    main()
