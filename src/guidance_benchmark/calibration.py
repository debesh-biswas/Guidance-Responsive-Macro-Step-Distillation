"""Resumable teacher-guidance calibration for the registered E3 protocol."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import save_target_archive
from .evaluation import POSITION_TOLERANCE, evaluate_predictions
from .teacher import load_teacher, teacher_intervention_endpoint

LOGGER = logging.getLogger(__name__)

PRIMARY_METRICS = (
    "constraint_satisfaction_rate",
    "valid_image_rate",
    "position_error_valid_mean",
    "disk_iou_valid_mean",
    "radius_valid_mean",
    "main_component_fraction_mean",
    "perturbation_rms_mean",
    "response_rms_mean",
    "raw_out_of_range_pixel_fraction",
)


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **arrays)
    temporary.replace(path)


def _setting_id(strength: float, intervention_time: float) -> str:
    strength_text = f"{strength:g}".replace("-", "m").replace(".", "p")
    time_text = f"{intervention_time:g}".replace("-", "m").replace(".", "p")
    return f"strength-{strength_text}__time-{time_text}"


def _finite(value: object) -> bool:
    return value is not None and math.isfinite(float(value))


def select_setting(
    candidates: list[dict[str, object]],
    reference: dict[str, object],
    *,
    csr_gain: float = 0.01,
    validity_margin: float = 0.02,
    minimum_validity: float = 0.90,
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    """Apply the registered eligibility rule and deterministic tie breakers."""
    reference_csr = reference["metrics"]["constraint_satisfaction_rate"]["mean"]
    reference_validity = reference["metrics"]["valid_image_rate"]["mean"]
    if not _finite(reference_csr) or not _finite(reference_validity):
        raise ValueError("reference selection metrics must be finite")
    annotated: list[dict[str, object]] = []
    for candidate in candidates:
        metrics = candidate["metrics"]
        csr = metrics["constraint_satisfaction_rate"]["mean"]
        validity = metrics["valid_image_rate"]["mean"]
        position_error = metrics["position_error_valid_mean"]["mean"]
        conditions = {
            "csr_gain": _finite(csr) and float(csr) >= float(reference_csr) + csr_gain,
            "validity_within_reference_margin": (
                _finite(validity)
                and float(validity) >= float(reference_validity) - validity_margin
            ),
            "minimum_validity": _finite(validity) and float(validity) >= minimum_validity,
            "finite_tie_break_metric": _finite(position_error),
        }
        item = dict(candidate)
        item["eligibility"] = conditions | {"eligible": all(conditions.values())}
        annotated.append(item)
    eligible = [item for item in annotated if item["eligibility"]["eligible"]]
    if not eligible:
        return None, annotated
    selected = min(
        eligible,
        key=lambda item: (
            -float(item["metrics"]["constraint_satisfaction_rate"]["mean"]),
            -float(item["metrics"]["valid_image_rate"]["mean"]),
            float(item["metrics"]["position_error_valid_mean"]["mean"]),
            float(item["strength"]),
            float(item["intervention_time"]),
        ),
    )
    return selected, annotated


def _unit_summary(
    raw_endpoint: np.ndarray,
    unguided_raw: np.ndarray,
    delta: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    evaluated = evaluate_predictions(
        np.clip(raw_endpoint, 0.0, 1.0), targets, sample_ids
    )
    samples = evaluated.pop("samples")
    main_fractions = np.asarray(
        [sample["main_component_fraction"] for sample in samples], dtype=np.float64
    )
    response = raw_endpoint - unguided_raw
    perturbation_rms = np.sqrt(np.mean(delta.astype(np.float64) ** 2, axis=(1, 2)))
    response_rms = np.sqrt(np.mean(response.astype(np.float64) ** 2, axis=(1, 2)))
    raw_oob = np.mean(
        (raw_endpoint < 0.0) | (raw_endpoint > 1.0), axis=(1, 2)
    )
    valid = np.asarray([sample["valid"] for sample in samples], dtype=np.bool_)
    centers = np.asarray(
        [
            [
                np.nan if sample["center_x"] is None else sample["center_x"],
                np.nan if sample["center_y"] is None else sample["center_y"],
            ]
            for sample in samples
        ],
        dtype=np.float64,
    )
    position_error = np.hypot(centers[:, 0] - targets[:, 0], centers[:, 1] - targets[:, 1])
    success = valid & np.isfinite(position_error) & (position_error <= POSITION_TOLERANCE)
    evaluated["main_component_fraction_mean"] = float(np.mean(main_fractions))
    evaluated["perturbation_rms_mean"] = float(np.mean(perturbation_rms))
    evaluated["response_rms_mean"] = float(np.mean(response_rms))
    evaluated["raw_out_of_range_pixel_fraction"] = float(np.mean(raw_oob))
    per_sample = {
        "valid": valid,
        "success": success,
        "center": centers,
        "position_error": position_error,
        "radius": np.asarray(
            [np.nan if sample["radius"] is None else sample["radius"] for sample in samples],
            dtype=np.float64,
        ),
        "disk_iou": np.asarray([sample["disk_iou"] for sample in samples], dtype=np.float64),
        "main_component_fraction": main_fractions,
        "perturbation_rms": perturbation_rms,
        "response_rms": response_rms,
        "raw_out_of_range_pixel_fraction": raw_oob,
    }
    return evaluated, per_sample


def _write_unit(
    path: Path,
    *,
    phase: str,
    method: str,
    strength: float,
    intervention_time: float,
    seed: int,
    raw_endpoint: np.ndarray,
    unguided_raw: np.ndarray,
    delta: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    teacher_forward_evaluations_per_sample: int,
    teacher_backward_evaluations_per_sample: int,
) -> dict[str, object]:
    summary, per_sample = _unit_summary(
        raw_endpoint, unguided_raw, delta, targets, sample_ids
    )
    metadata = {
        "format_version": 1,
        "phase": phase,
        "method": method,
        "strength": strength,
        "intervention_time": intervention_time,
        "seed": seed,
        "teacher_forward_evaluations_per_sample": teacher_forward_evaluations_per_sample,
        "teacher_backward_evaluations_per_sample": teacher_backward_evaluations_per_sample,
        "summary": summary,
    }
    _atomic_npz(
        path,
        metadata_json=np.array(json.dumps(metadata, allow_nan=False)),
        raw_endpoint=raw_endpoint.astype(np.float32),
        unguided_raw=unguided_raw.astype(np.float32),
        delta=delta.astype(np.float32),
        response=(raw_endpoint - unguided_raw).astype(np.float32),
        targets=targets.astype(np.float32),
        sample_ids=sample_ids,
        **per_sample,
    )
    return metadata


def _read_unit(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        arrays = {name: archive[name].copy() for name in archive.files if name != "metadata_json"}
    return metadata, arrays


def _aggregate(
    unit_ids: list[str], completed: dict[str, object], results_dir: Path
) -> dict[str, object]:
    summaries = []
    for unit_id in unit_ids:
        metadata, _ = _read_unit(results_dir / completed[unit_id]["path"])
        summaries.append({"seed": metadata["seed"], **metadata["summary"]})
    metrics: dict[str, dict[str, float | None]] = {}
    for metric in PRIMARY_METRICS:
        values = [summary[metric] for summary in summaries]
        finite = [float(value) for value in values if _finite(value)]
        metrics[metric] = {
            "mean": float(np.mean(finite)) if finite else None,
            "std": float(np.std(finite)) if finite else None,
        }
    return {"metrics": metrics, "per_seed": summaries}


def _paired_transitions(
    candidate_units: list[str],
    reference_units: list[str],
    completed: dict[str, object],
    results_dir: Path,
) -> dict[str, int]:
    counts = {
        "both_success": 0,
        "reference_only_success": 0,
        "candidate_only_success": 0,
        "neither_success": 0,
        "both_valid": 0,
        "reference_only_valid": 0,
        "candidate_only_valid": 0,
        "neither_valid": 0,
    }
    for candidate_id, reference_id in zip(candidate_units, reference_units):
        _, candidate = _read_unit(results_dir / completed[candidate_id]["path"])
        _, reference = _read_unit(results_dir / completed[reference_id]["path"])
        if not np.array_equal(candidate["sample_ids"], reference["sample_ids"]):
            raise ValueError("paired units have different sample IDs")
        for name in ("success", "valid"):
            left = reference[name].astype(bool)
            right = candidate[name].astype(bool)
            counts[f"both_{name}"] += int(np.sum(left & right))
            counts[f"reference_only_{name}"] += int(np.sum(left & ~right))
            counts[f"candidate_only_{name}"] += int(np.sum(~left & right))
            counts[f"neither_{name}"] += int(np.sum(~left & ~right))
    return counts


def _work_counts(
    unit_ids: list[str], completed: dict[str, object], results_dir: Path
) -> dict[str, int]:
    forward = 0
    backward = 0
    trajectories = 0
    for unit_id in unit_ids:
        metadata, _ = _read_unit(results_dir / completed[unit_id]["path"])
        count = int(metadata["summary"]["count"])
        trajectories += count
        forward += count * int(metadata["teacher_forward_evaluations_per_sample"])
        backward += count * int(metadata["teacher_backward_evaluations_per_sample"])
    return {
        "trajectory_count": trajectories,
        "teacher_forward_evaluations": forward,
        "teacher_backward_evaluations": backward,
    }


def _validate_target_archive(
    path: Path, *, count: int, seed: int, prefix: str
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        targets = archive["targets"].copy()
        sample_ids = archive["sample_ids"].copy()
        observed_seed = int(archive["seed"])
        observed_split = str(archive["split"])
    expected_ids = np.asarray([f"{prefix}-{index:06d}" for index in range(count)])
    if (
        targets.shape != (count, 2)
        or observed_seed != seed
        or observed_split != prefix
        or not np.array_equal(sample_ids, expected_ids)
    ):
        raise ValueError("target archive does not match the registered protocol")
    return targets, sample_ids


def _manifest(
    path: Path, config: dict[str, object], expected_units: set[str]
) -> dict[str, object]:
    if not path.exists():
        return {
            "format_version": 1,
            "config": config,
            "completed": {},
            "failures": [],
        }
    payload = json.loads(path.read_text())
    if payload.get("format_version") != 1 or payload.get("config") != config:
        raise ValueError("recovery manifest configuration does not match this run")
    completed = payload.get("completed", {})
    if not set(completed).issubset(expected_units):
        raise ValueError("recovery manifest contains an unexpected or duplicate unit")
    for unit_id, record in completed.items():
        unit_path = path.parent / record["path"]
        if not unit_path.exists() or file_sha256(unit_path) != record["sha256"]:
            raise ValueError(f"recovery artifact hash mismatch for {unit_id}")
    return payload


def _complete_unit(
    manifest: dict[str, object], manifest_path: Path, unit_id: str, unit_path: Path
) -> None:
    if unit_id in manifest["completed"]:
        raise ValueError(f"duplicate completed unit {unit_id}")
    manifest["completed"][unit_id] = {
        "path": str(unit_path.relative_to(manifest_path.parent)),
        "sha256": file_sha256(unit_path),
    }
    _atomic_json(manifest, manifest_path)


def _run_unit(
    *,
    model: torch.nn.Module,
    device: torch.device,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    steps: int,
    batch_size: int,
    phase: str,
    method: str,
    strength: float,
    intervention_time: float,
    seed: int,
    unguided_raw: np.ndarray | None,
    output: Path,
) -> np.ndarray:
    result = teacher_intervention_endpoint(
        model,
        targets=torch.from_numpy(targets),
        steps=steps,
        intervention_time=intervention_time,
        guidance_strength=strength,
        device=device,
        seed=seed,
        batch_size=batch_size,
    )
    raw = result["endpoint"].numpy()
    if method == "unguided":
        unguided_raw = raw
    if unguided_raw is None:
        raise ValueError("guided units require their paired unguided endpoint")
    _write_unit(
        output,
        phase=phase,
        method=method,
        strength=strength,
        intervention_time=intervention_time,
        seed=seed,
        raw_endpoint=raw,
        unguided_raw=unguided_raw,
        delta=result["delta"].numpy(),
        targets=targets,
        sample_ids=sample_ids,
        teacher_forward_evaluations_per_sample=steps + (1 if strength else 0),
        teacher_backward_evaluations_per_sample=1 if strength else 0,
    )
    return raw


def _save_figure(report: dict[str, object], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_confirmation = report.get("confirmation") is not None
    figure, axes = plt.subplots(
        1, 2 if has_confirmation else 1, figsize=(12 if has_confirmation else 7, 5)
    )
    axes_array = np.atleast_1d(axes)
    development = axes_array[0]
    selected_id = report.get("selected", {}).get("setting_id") if report.get("selected") else None
    for candidate in report["development"]["candidates"]:
        metrics = candidate["metrics"]
        setting_id = candidate["setting_id"]
        color = "tab:red" if setting_id == report["reference_setting_id"] else "tab:blue"
        marker = "*" if setting_id == selected_id else "o"
        development.scatter(
            metrics["valid_image_rate"]["mean"],
            metrics["constraint_satisfaction_rate"]["mean"],
            color=color,
            marker=marker,
            s=130 if marker == "*" else 45,
        )
        development.annotate(
            f"{candidate['strength']:g}@{candidate['intervention_time']:g}",
            (
                metrics["valid_image_rate"]["mean"],
                metrics["constraint_satisfaction_rate"]["mean"],
            ),
            fontsize=7,
        )
    unguided = report["development"]["unguided"]["metrics"]
    development.scatter(
        unguided["valid_image_rate"]["mean"],
        unguided["constraint_satisfaction_rate"]["mean"],
        color="black",
        marker="x",
        label="unguided",
    )
    development.set_xlabel("Valid-image rate")
    development.set_ylabel("Constraint satisfaction rate")
    development.set_title("Development sweep")
    development.grid(alpha=0.25)
    if has_confirmation:
        confirmation = axes_array[1]
        labels = ("unguided", "reference", "selected")
        x = np.arange(len(labels))
        csr = [report["confirmation"][name]["metrics"]["constraint_satisfaction_rate"] for name in labels]
        validity = [report["confirmation"][name]["metrics"]["valid_image_rate"] for name in labels]
        confirmation.errorbar(
            x - 0.08,
            [value["mean"] for value in csr],
            yerr=[value["std"] for value in csr],
            marker="o",
            linestyle="none",
            label="CSR",
        )
        confirmation.errorbar(
            x + 0.08,
            [value["mean"] for value in validity],
            yerr=[value["std"] for value in validity],
            marker="s",
            linestyle="none",
            label="validity",
        )
        confirmation.set_xticks(x, labels)
        confirmation.set_ylim(0, 1)
        confirmation.set_title("Fresh confirmation")
        confirmation.legend()
        confirmation.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.patch.set_facecolor("white")
    figure.tight_layout()
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def render_summary_markdown(report: dict[str, object]) -> str:
    """Render the committed E3 result summary from a generated report."""
    lines = [
        "# E3: Teacher Guidance Calibration",
        "",
        f"Status: **{report['status']}**.",
        "",
        "## Development Selection",
        "",
    ]
    if report.get("selected") is None:
        lines.extend(
            [
                "No setting met all registered development eligibility criteria.",
                "Confirmation targets were not created or loaded.",
            ]
        )
    else:
        selected = report["selected"]
        lines.append(
            f"Selected strength `{selected['strength']:g}` at time "
            f"`{selected['intervention_time']:g}`."
        )
        lines.extend(["", "## Confirmation", ""])
        decision = report["decision_rule"]
        lines.append(f"E3 pass: **{decision['passed']}**.")
        for name, passed in decision.items():
            if name != "passed":
                lines.append(f"- {name.replace('_', ' ')}: {passed}")
    lines.extend(
        [
            "",
            "E3 calibrates the frozen teacher only. It does not reopen E2 or unlock approximate-state work.",
            "",
        ]
    )
    return "\n".join(lines)


def run_calibration(
    *,
    teacher_checkpoint: Path,
    teacher_report: Path,
    development_targets: Path,
    confirmation_targets: Path,
    results_dir: Path,
    report_path: Path,
    figure_path: Path,
    summary_path: Path,
    spec_path: Path,
    run_context: dict[str, object],
    device: torch.device,
    strengths: tuple[float, ...] = (50.0, 100.0, 200.0, 400.0, 800.0),
    intervention_times: tuple[float, ...] = (0.3, 0.5, 0.7),
    development_count: int = 200,
    development_seeds: tuple[int, ...] = (103, 107, 109),
    confirmation_count: int = 1000,
    confirmation_target_seed: int = 7707,
    confirmation_seeds: tuple[int, ...] = (59, 61, 67),
    steps: int = 50,
    batch_size: int = 128,
    reference_strength: float = 200.0,
    reference_time: float = 0.5,
    csr_gain: float = 0.01,
    validity_margin: float = 0.02,
    minimum_validity: float = 0.90,
    target_generator: Callable[..., None] = save_target_archive,
) -> dict[str, object]:
    """Run or resume the registered development sweep and gated confirmation."""
    started = datetime.now(timezone.utc)
    if development_count < 1 or confirmation_count < 1 or batch_size < 1:
        raise ValueError("counts and batch size must be positive")
    if not strengths or not intervention_times or not development_seeds or not confirmation_seeds:
        raise ValueError("grids and seed lists must be nonempty")
    settings = [(float(s), float(t)) for s in strengths for t in intervention_times]
    if len(set(settings)) != len(settings):
        raise ValueError("guidance grid contains duplicate settings")
    if (reference_strength, reference_time) not in settings:
        raise ValueError("reference setting must be present in the development grid")
    if any(round(time * steps) / steps != time for _, time in settings):
        raise ValueError("every intervention time must align with a sampling boundary")

    teacher_record = json.loads(teacher_report.read_text())
    teacher_hash = file_sha256(teacher_checkpoint)
    if teacher_hash != teacher_record.get("checkpoint_sha256"):
        raise ValueError("teacher checkpoint hash does not match its training report")
    with np.load(development_targets, allow_pickle=False) as archive:
        all_targets = archive["targets"]
        all_ids = archive["sample_ids"]
        split = str(archive["split"])
    if split != "validation" or development_count > len(all_targets):
        raise ValueError("development partition must be validation rows 0 through count-1")
    targets = all_targets[:development_count].copy()
    sample_ids = all_ids[:development_count].copy()

    source_path = Path(__file__)
    config = {
        "format_version": 1,
        "git_commit": run_context.get("git_commit"),
        "git_dirty": run_context.get("git_dirty"),
        "spec_sha256": file_sha256(spec_path),
        "implementation_sha256": {
            "calibration": file_sha256(source_path),
            "teacher": file_sha256(source_path.with_name("teacher.py")),
            "cli": file_sha256(source_path.with_name("cli.py")),
        },
        "teacher_checkpoint_sha256": teacher_hash,
        "teacher_report_sha256": file_sha256(teacher_report),
        "development_targets_sha256": file_sha256(development_targets),
        "development_slice": [0, development_count],
        "strengths": list(strengths),
        "intervention_times": list(intervention_times),
        "development_seeds": list(development_seeds),
        "confirmation_count": confirmation_count,
        "confirmation_target_seed": confirmation_target_seed,
        "confirmation_seeds": list(confirmation_seeds),
        "steps": steps,
        "batch_size": batch_size,
        "reference_strength": reference_strength,
        "reference_time": reference_time,
        "csr_gain": csr_gain,
        "validity_margin": validity_margin,
        "minimum_validity": minimum_validity,
    }
    development_unit_ids = {
        f"development__unguided__seed-{seed}" for seed in development_seeds
    } | {
        f"development__{_setting_id(strength, time)}__seed-{seed}"
        for strength, time in settings
        for seed in development_seeds
    }
    confirmation_unit_ids = {
        f"confirmation__unguided__seed-{seed}" for seed in confirmation_seeds
    } | {
        f"confirmation__{_setting_id(strength, time)}__seed-{seed}"
        for strength, time in settings
        for seed in confirmation_seeds
    }
    manifest_path = results_dir / "recovery.json"
    manifest = _manifest(
        manifest_path, config, development_unit_ids | confirmation_unit_ids
    )
    _atomic_json(manifest, manifest_path)
    model, _ = load_teacher(teacher_checkpoint, device)

    def execute(
        unit_id: str,
        *,
        phase: str,
        method: str,
        strength: float,
        time: float,
        seed: int,
        phase_targets: np.ndarray,
        phase_ids: np.ndarray,
        unguided_raw: np.ndarray | None,
    ) -> np.ndarray:
        unit_path = results_dir / "units" / f"{unit_id}.npz"
        if unit_id in manifest["completed"]:
            saved_path = results_dir / manifest["completed"][unit_id]["path"]
            _, arrays = _read_unit(saved_path)
            LOGGER.info(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "unit_id": unit_id,
                        "status": "reused",
                    }
                )
            )
            return arrays["raw_endpoint"]
        LOGGER.info(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "unit_id": unit_id,
                    "status": "started",
                }
            )
        )
        try:
            raw = _run_unit(
                model=model,
                device=device,
                targets=phase_targets,
                sample_ids=phase_ids,
                steps=steps,
                batch_size=batch_size,
                phase=phase,
                method=method,
                strength=strength,
                intervention_time=time,
                seed=seed,
                unguided_raw=unguided_raw,
                output=unit_path,
            )
        except Exception as error:
            manifest["failures"].append(
                {
                    "unit_id": unit_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            )
            _atomic_json(manifest, manifest_path)
            LOGGER.exception(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "unit_id": unit_id,
                        "status": "failed",
                        "error_type": type(error).__name__,
                    }
                )
            )
            raise
        _complete_unit(manifest, manifest_path, unit_id, unit_path)
        LOGGER.info(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "unit_id": unit_id,
                    "status": "completed",
                    "sha256": manifest["completed"][unit_id]["sha256"],
                }
            )
        )
        return raw

    for seed in development_seeds:
        unguided_id = f"development__unguided__seed-{seed}"
        unguided = execute(
            unguided_id,
            phase="development",
            method="unguided",
            strength=0.0,
            time=reference_time,
            seed=seed,
            phase_targets=targets,
            phase_ids=sample_ids,
            unguided_raw=None,
        )
        for strength, time in settings:
            execute(
                f"development__{_setting_id(strength, time)}__seed-{seed}",
                phase="development",
                method="guided",
                strength=strength,
                time=time,
                seed=seed,
                phase_targets=targets,
                phase_ids=sample_ids,
                unguided_raw=unguided,
            )

    completed = manifest["completed"]
    unguided_dev_ids = [
        f"development__unguided__seed-{seed}" for seed in development_seeds
    ]
    candidates: list[dict[str, object]] = []
    candidate_units: dict[str, list[str]] = {}
    for strength, time in settings:
        setting_id = _setting_id(strength, time)
        unit_ids = [
            f"development__{setting_id}__seed-{seed}" for seed in development_seeds
        ]
        candidate_units[setting_id] = unit_ids
        candidates.append(
            {
                "setting_id": setting_id,
                "strength": strength,
                "intervention_time": time,
                **_aggregate(unit_ids, completed, results_dir),
            }
        )
    reference_id = _setting_id(reference_strength, reference_time)
    reference = next(item for item in candidates if item["setting_id"] == reference_id)
    reference_units = candidate_units[reference_id]
    for candidate in candidates:
        candidate["paired_transitions_against_reference"] = _paired_transitions(
            candidate_units[candidate["setting_id"]],
            reference_units,
            completed,
            results_dir,
        )
    selected, annotated = select_setting(
        candidates,
        reference,
        csr_gain=csr_gain,
        validity_margin=validity_margin,
        minimum_validity=minimum_validity,
    )
    development = {
        "unguided": _aggregate(unguided_dev_ids, completed, results_dir),
        "candidates": annotated,
    }
    report: dict[str, object] = run_context | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": (
            datetime.now(timezone.utc) - started
        ).total_seconds(),
        "status": "development_complete_no_eligible_setting" if selected is None else "selected",
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_sha256": teacher_hash,
        "teacher_report_sha256": file_sha256(teacher_report),
        "development_targets": str(development_targets),
        "development_targets_sha256": file_sha256(development_targets),
        "confirmation_targets": None,
        "confirmation_targets_sha256": None,
        "resolved_config": config,
        "reference_setting_id": reference_id,
        "development": development,
        "selected": selected,
        "confirmation": None,
        "paired_transitions": None,
        "decision_rule": {"passed": False},
        "work_counts": _work_counts(
            sorted(development_unit_ids), completed, results_dir
        ),
        "recovery_manifest": str(manifest_path),
        "recovery_manifest_sha256": file_sha256(manifest_path),
    }
    if selected is None:
        _atomic_json(report, report_path)
        _save_figure(report, figure_path)
        _atomic_text(render_summary_markdown(report), summary_path)
        return report

    selection_record = {
        "format_version": 1,
        "selected": {
            "setting_id": selected["setting_id"],
            "strength": selected["strength"],
            "intervention_time": selected["intervention_time"],
        },
        "development": development,
        "teacher_checkpoint_sha256": teacher_hash,
        "resolved_config": config,
        "git_commit": run_context.get("git_commit"),
        "git_dirty": run_context.get("git_dirty"),
    }
    selection_path = results_dir / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection_record:
            raise ValueError("frozen development selection does not match this run")
    else:
        _atomic_json(selection_record, selection_path)

    if not confirmation_targets.exists():
        target_generator(
            confirmation_targets,
            count=confirmation_count,
            seed=confirmation_target_seed,
            prefix="e3-confirmation",
        )
    confirmation_target_values, confirmation_ids = _validate_target_archive(
        confirmation_targets,
        count=confirmation_count,
        seed=confirmation_target_seed,
        prefix="e3-confirmation",
    )
    confirmation_hash = file_sha256(confirmation_targets)
    saved_confirmation_hash = manifest.get("confirmation_targets_sha256")
    if saved_confirmation_hash is not None and saved_confirmation_hash != confirmation_hash:
        raise ValueError("confirmation target hash does not match the recovery manifest")
    if saved_confirmation_hash is None:
        manifest["confirmation_targets_sha256"] = confirmation_hash
        _atomic_json(manifest, manifest_path)
    selected_strength = float(selected["strength"])
    selected_time = float(selected["intervention_time"])
    confirmation_settings = [
        (reference_strength, reference_time),
        (selected_strength, selected_time),
    ]
    confirmation_units: dict[str, list[str]] = {
        "unguided": [],
        "reference": [],
        "selected": [],
    }
    for seed in confirmation_seeds:
        unguided_id = f"confirmation__unguided__seed-{seed}"
        unguided = execute(
            unguided_id,
            phase="confirmation",
            method="unguided",
            strength=0.0,
            time=reference_time,
            seed=seed,
            phase_targets=confirmation_target_values,
            phase_ids=confirmation_ids,
            unguided_raw=None,
        )
        confirmation_units["unguided"].append(unguided_id)
        for name, (strength, time) in zip(("reference", "selected"), confirmation_settings):
            unit_id = f"confirmation__{_setting_id(strength, time)}__seed-{seed}"
            execute(
                unit_id,
                phase="confirmation",
                method=name,
                strength=strength,
                time=time,
                seed=seed,
                phase_targets=confirmation_target_values,
                phase_ids=confirmation_ids,
                unguided_raw=unguided,
            )
            confirmation_units[name].append(unit_id)
    completed = manifest["completed"]
    confirmation = {
        name: _aggregate(unit_ids, completed, results_dir)
        for name, unit_ids in confirmation_units.items()
    }
    candidate_metrics = confirmation["selected"]["metrics"]
    reference_metrics = confirmation["reference"]["metrics"]
    decision = {
        "csr_gain": (
            candidate_metrics["constraint_satisfaction_rate"]["mean"]
            >= reference_metrics["constraint_satisfaction_rate"]["mean"] + csr_gain
        ),
        "validity_within_reference_margin": (
            candidate_metrics["valid_image_rate"]["mean"]
            >= reference_metrics["valid_image_rate"]["mean"] - validity_margin
        ),
        "minimum_validity": (
            candidate_metrics["valid_image_rate"]["mean"] >= minimum_validity
        ),
    }
    decision["passed"] = all(decision.values())
    report.update(
        {
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": (
                datetime.now(timezone.utc) - started
            ).total_seconds(),
            "status": "confirmation_passed" if decision["passed"] else "confirmation_failed",
            "confirmation_targets": str(confirmation_targets),
            "confirmation_targets_sha256": confirmation_hash,
            "selection_record": str(selection_path),
            "selection_record_sha256": file_sha256(selection_path),
            "confirmation": confirmation,
            "paired_transitions": _paired_transitions(
                confirmation_units["selected"],
                confirmation_units["reference"],
                completed,
                results_dir,
            ),
            "decision_rule": decision,
            "work_counts": _work_counts(
                sorted(manifest["completed"]), manifest["completed"], results_dir
            ),
            "recovery_manifest_sha256": file_sha256(manifest_path),
        }
    )
    _atomic_json(report, report_path)
    _save_figure(report, figure_path)
    _atomic_text(render_summary_markdown(report), summary_path)
    return report
