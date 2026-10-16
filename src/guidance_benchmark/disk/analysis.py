"""Deterministic diagnostics for response-model validity failures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from guidance_benchmark.disk.evaluation import (
    POSITION_TOLERANCE,
    DiskInspection,
    inspect_disk,
)

FAILURE_FLAGS = (
    "empty_foreground",
    "fragmented",
    "radius_too_small",
    "radius_too_large",
    "low_disk_iou",
)

CSV_FIELDS = (
    "seed",
    "sample_id",
    "method",
    "target_x",
    "target_y",
    "target_edge_distance",
    "valid",
    "success",
    "center_x",
    "center_y",
    "position_error",
    "radius",
    "main_component_fraction",
    "disk_iou",
    "response_mse",
    "response_rms",
    "perturbation_rms",
    "raw_min",
    "raw_max",
    "below_zero_fraction",
    "above_one_fraction",
    "clipped_pixel_fraction",
    *FAILURE_FLAGS,
)


def invalidity_flags(inspection: DiskInspection) -> dict[str, bool]:
    """Return independent evaluator-threshold failures for one image."""
    empty = inspection.radius is None
    return {
        "empty_foreground": empty,
        "fragmented": not empty and inspection.main_component_fraction < 0.95,
        "radius_too_small": not empty and inspection.radius < 2.5,
        "radius_too_large": not empty and inspection.radius > 5.5,
        "low_disk_iou": not empty and inspection.disk_iou < 0.85,
    }


def diagnose_method(
    raw_images: np.ndarray,
    corrections: np.ndarray,
    oracle_responses: np.ndarray,
    perturbations: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    *,
    seed: int,
    method: str,
) -> list[dict[str, object]]:
    """Create deterministic per-sample diagnostics for one response method."""
    arrays = (raw_images, corrections, oracle_responses, perturbations)
    if any(np.asarray(value).shape != (len(targets), 32, 32) for value in arrays):
        raise ValueError("image diagnostics require matching (N, 32, 32) arrays")
    if sample_ids.shape != (len(targets),) or targets.shape != (len(sample_ids), 2):
        raise ValueError("targets and sample_ids must align")

    raw_images = np.asarray(raw_images)
    corrections = np.asarray(corrections)
    oracle_responses = np.asarray(oracle_responses)
    perturbations = np.asarray(perturbations)
    clamped = np.clip(raw_images, 0.0, 1.0)
    rows: list[dict[str, object]] = []
    for index, (image, target, sample_id) in enumerate(
        zip(clamped, targets, sample_ids)
    ):
        inspection = inspect_disk(image)
        position_error = (
            float(
                np.hypot(
                    inspection.center_x - target[0], inspection.center_y - target[1]
                )
            )
            if inspection.center_x is not None and inspection.center_y is not None
            else None
        )
        raw = raw_images[index]
        correction = corrections[index]
        perturbation = perturbations[index]
        rows.append(
            {
                "seed": int(seed),
                "sample_id": str(sample_id),
                "method": method,
                "target_x": float(target[0]),
                "target_y": float(target[1]),
                "target_edge_distance": float(
                    min(target[0], target[1], 1.0 - target[0], 1.0 - target[1])
                ),
                "valid": inspection.valid,
                "success": bool(
                    inspection.valid
                    and position_error is not None
                    and position_error <= POSITION_TOLERANCE
                ),
                "center_x": inspection.center_x,
                "center_y": inspection.center_y,
                "position_error": position_error,
                "radius": inspection.radius,
                "main_component_fraction": inspection.main_component_fraction,
                "disk_iou": inspection.disk_iou,
                "response_mse": float(
                    np.mean((correction - oracle_responses[index]) ** 2)
                ),
                "response_rms": float(np.sqrt(np.mean(correction**2))),
                "perturbation_rms": float(np.sqrt(np.mean(perturbation**2))),
                "raw_min": float(raw.min()),
                "raw_max": float(raw.max()),
                "below_zero_fraction": float(np.mean(raw < 0.0)),
                "above_one_fraction": float(np.mean(raw > 1.0)),
                "clipped_pixel_fraction": float(np.mean((raw < 0.0) | (raw > 1.0))),
                **invalidity_flags(inspection),
            }
        )
    return rows


def write_diagnostics_csv(rows: Iterable[dict[str, object]], path: Path) -> None:
    """Write stable-column per-sample diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _metric_summary(rows: list[dict[str, object]]) -> dict[str, float | int | None]:
    valid = [row for row in rows if row["valid"]]
    return {
        "count": len(rows),
        "valid_count": len(valid),
        "valid_image_rate": len(valid) / len(rows) if rows else 0.0,
        "success_count": sum(bool(row["success"]) for row in rows),
        "constraint_satisfaction_rate": (
            sum(bool(row["success"]) for row in rows) / len(rows) if rows else 0.0
        ),
        "position_error_valid_mean": (
            float(np.mean([float(row["position_error"]) for row in valid]))
            if valid
            else None
        ),
        "response_mse_to_oracle": (
            float(np.mean([float(row["response_mse"]) for row in rows]))
            if rows
            else None
        ),
    }


def _stratify(
    candidate_rows: list[dict[str, object]],
    cohort_keys: set[tuple[int, str]],
    metric: str,
    candidate_method: str,
) -> dict[str, object]:
    values = np.array([float(row[metric]) for row in candidate_rows], dtype=np.float64)
    edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    bins: list[dict[str, object]] = []
    assignments = np.searchsorted(edges[1:-1], values, side="right")
    for index in range(4):
        selected = [
            row
            for row, assigned in zip(candidate_rows, assignments)
            if assigned == index
        ]
        failures = sum(
            (int(row["seed"]), str(row["sample_id"])) in cohort_keys for row in selected
        )
        bins.append(
            {
                "index": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": len(selected),
                f"scalar_valid_{candidate_method}_invalid_count": failures,
                f"scalar_valid_{candidate_method}_invalid_rate": (
                    failures / len(selected) if selected else 0.0
                ),
            }
        )
    return {"edges": edges.tolist(), "bins": bins}


def summarize_diagnostics(
    rows: list[dict[str, object]], *, candidate_method: str = "learned"
) -> dict[str, object]:
    """Summarize method metrics and paired validity failure mechanisms."""
    if not rows:
        raise ValueError("analysis requires at least one diagnostic row")
    methods = sorted({str(row["method"]) for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    if not {"scalar", candidate_method, "oracle"}.issubset(methods):
        raise ValueError(
            f"analysis requires scalar, {candidate_method}, and oracle rows"
        )

    per_seed: dict[str, dict[str, object]] = {}
    for seed in seeds:
        per_seed[str(seed)] = {
            method: _metric_summary(
                [row for row in rows if row["seed"] == seed and row["method"] == method]
            )
            for method in methods
        }

    aggregate: dict[str, dict[str, dict[str, float | None]]] = {}
    metrics = (
        "valid_image_rate",
        "constraint_satisfaction_rate",
        "position_error_valid_mean",
        "response_mse_to_oracle",
    )
    for method in methods:
        aggregate[method] = {}
        for metric in metrics:
            values = [per_seed[str(seed)][method][metric] for seed in seeds]
            finite = [float(value) for value in values if value is not None]
            aggregate[method][metric] = {
                "mean": float(np.mean(finite)) if finite else None,
                "std": float(np.std(finite)) if finite else None,
            }

    index = {
        (int(row["seed"]), str(row["sample_id"]), str(row["method"])): row
        for row in rows
    }
    candidate_rows = [row for row in rows if row["method"] == candidate_method]
    scalar_valid_candidate_invalid = f"scalar_valid_{candidate_method}_invalid"
    scalar_invalid_candidate_valid = f"scalar_invalid_{candidate_method}_valid"
    transition_counts = {
        "both_valid": 0,
        scalar_valid_candidate_invalid: 0,
        scalar_invalid_candidate_valid: 0,
        "both_invalid": 0,
    }
    cohort: list[dict[str, object]] = []
    cohort_by_seed: dict[str, int] = {str(seed): 0 for seed in seeds}
    for candidate in candidate_rows:
        key = (int(candidate["seed"]), str(candidate["sample_id"]))
        scalar = index[key + ("scalar",)]
        scalar_valid = bool(scalar["valid"])
        candidate_valid = bool(candidate["valid"])
        if scalar_valid and candidate_valid:
            transition_counts["both_valid"] += 1
        elif scalar_valid:
            transition_counts[scalar_valid_candidate_invalid] += 1
            cohort.append(candidate)
            cohort_by_seed[str(candidate["seed"])] += 1
        elif candidate_valid:
            transition_counts[scalar_invalid_candidate_valid] += 1
        else:
            transition_counts["both_invalid"] += 1

    flag_counts = {
        flag: sum(bool(row[flag]) for row in cohort) for flag in FAILURE_FLAGS
    }
    flag_rates = {
        flag: count / len(cohort) if cohort else 0.0
        for flag, count in flag_counts.items()
    }
    flags_by_seed: dict[str, dict[str, object]] = {}
    for seed in seeds:
        seed_rows = [row for row in cohort if row["seed"] == seed]
        counts = {
            flag: sum(bool(row[flag]) for row in seed_rows) for flag in FAILURE_FLAGS
        }
        flags_by_seed[str(seed)] = {
            "cohort_count": len(seed_rows),
            "failure_flag_counts": counts,
            "failure_flag_rates": {
                flag: count / len(seed_rows) if seed_rows else 0.0
                for flag, count in counts.items()
            },
        }
    dominant = [flag for flag in FAILURE_FLAGS if flag_rates[flag] >= 0.5]
    cohort_keys = {(int(row["seed"]), str(row["sample_id"])) for row in cohort}
    stratifications = {
        metric: _stratify(candidate_rows, cohort_keys, metric, candidate_method)
        for metric in (
            "target_edge_distance",
            "perturbation_rms",
            "response_rms",
            "clipped_pixel_fraction",
        )
    }
    overall_rate = len(cohort) / len(candidate_rows) if candidate_rows else 0.0

    def concentrated(metric: str, bin_index: int) -> bool:
        rate = stratifications[metric]["bins"][bin_index][
            f"scalar_valid_{candidate_method}_invalid_rate"
        ]
        return overall_rate > 0.0 and float(rate) >= 1.5 * overall_rate

    if "fragmented" in dominant or "low_disk_iou" in dominant:
        recommendation = (
            "stronger structure/shape preservation"
            if candidate_method == "structured"
            else "structure-aware response objective"
        )
    elif "radius_too_small" in dominant or "radius_too_large" in dominant:
        recommendation = "mass or radius preservation"
    elif concentrated("response_rms", 3) or concentrated("clipped_pixel_fraction", 3):
        recommendation = "response magnitude control"
    elif concentrated("target_edge_distance", 0):
        recommendation = "spatially conditioned correction"
    else:
        recommendation = "response-parameterization review"

    return {
        "seeds": seeds,
        "methods": methods,
        "candidate_method": candidate_method,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "paired_validity_transitions": transition_counts,
        "primary_cohort": {
            "definition": f"scalar valid and {candidate_method} invalid",
            "count": len(cohort),
            "count_by_seed": cohort_by_seed,
            "rate_among_all_pairs": overall_rate,
            "failure_flag_counts": flag_counts,
            "failure_flag_rates": flag_rates,
            "failure_flags_by_seed": flags_by_seed,
        },
        "dominant_mechanisms": dominant,
        "stratifications": stratifications,
        "recommended_follow_up": recommendation,
    }


def select_representative_keys(
    rows: list[dict[str, object]], limit: int = 4, *, candidate_method: str = "learned"
) -> list[tuple[int, str]]:
    """Select stable, mechanism-diverse scalar-valid/candidate-invalid examples."""
    index = {
        (int(row["seed"]), str(row["sample_id"]), str(row["method"])): row
        for row in rows
    }
    cohort = [
        row
        for row in rows
        if row["method"] == candidate_method
        and not row["valid"]
        and index[(int(row["seed"]), str(row["sample_id"]), "scalar")]["valid"]
    ]

    def order(row: dict[str, object]) -> tuple[float, int, str]:
        return (float(row["disk_iou"]), int(row["seed"]), str(row["sample_id"]))

    selected: list[tuple[int, str]] = []
    for flag in FAILURE_FLAGS:
        candidates = sorted((row for row in cohort if row[flag]), key=order)
        for row in candidates:
            key = (int(row["seed"]), str(row["sample_id"]))
            if key not in selected:
                selected.append(key)
                break
        if len(selected) == limit:
            return selected
    for row in sorted(cohort, key=order):
        key = (int(row["seed"]), str(row["sample_id"]))
        if key not in selected:
            selected.append(key)
        if len(selected) == limit:
            break
    return selected


def render_summary_markdown(report: dict[str, object]) -> str:
    """Render the small committed A1 summary from its JSON report."""
    aggregate = report["aggregate"]
    cohort = report["primary_cohort"]
    lines = [
        "# A1: E1 Validity-Failure Analysis",
        "",
        "This summary is generated from `reports/a1-e1-validity.json`.",
        "",
        "## Aggregate E1 Replay",
        "",
        "| Method | Valid rate | CSR | Response MSE |",
        "|---|---:|---:|---:|",
    ]
    for method in ("scalar", "learned", "oracle"):
        metrics = aggregate[method]
        lines.append(
            f"| {method} | {metrics['valid_image_rate']['mean']:.5f} | "
            f"{metrics['constraint_satisfaction_rate']['mean']:.5f} | "
            f"{metrics['response_mse_to_oracle']['mean']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Failure Diagnosis",
            "",
            f"Scalar-valid/learned-invalid pairs: **{cohort['count']}** "
            f"({cohort['rate_among_all_pairs']:.2%} of registered pairs).",
            "",
            "| Failure flag | Count | Cohort rate |",
            "|---|---:|---:|",
        ]
    )
    for flag in FAILURE_FLAGS:
        lines.append(
            f"| {flag.replace('_', ' ')} | {cohort['failure_flag_counts'][flag]} | "
            f"{cohort['failure_flag_rates'][flag]:.2%} |"
        )
    dominant = report["dominant_mechanisms"]
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "Dominant mechanism(s): "
            + (", ".join(dominant) if dominant else "mixed failure")
            + ".",
            f"Recommended follow-up direction: **{report['recommended_follow_up']}**.",
            "",
            "A1 is descriptive and does not reopen E1 or authorize approximate-state work.",
            "",
        ]
    )
    return "\n".join(lines)


def render_e2_summary_markdown(report: dict[str, object]) -> str:
    """Render the committed E2 confirmation summary from its JSON report."""
    aggregate = report["aggregate"]
    decision = report["decision_rule"]
    lines = [
        "# E2: Structure-Aware Oracle-State Response",
        "",
        "This summary is generated from `reports/e2-structure-aware-confirmation.json`.",
        "",
        f"Selected structure weight: `{report['selected']['loss_weight']}` at epoch "
        f"`{report['selected']['epoch']}`.",
        "",
        "| Method | Valid rate | CSR | Response MSE |",
        "|---|---:|---:|---:|",
    ]
    for method in ("scalar", "e1_learned", "structured", "oracle"):
        metrics = aggregate[method]
        lines.append(
            f"| {method} | {metrics['valid_image_rate']['mean']:.5f} | "
            f"{metrics['constraint_satisfaction_rate']['mean']:.5f} | "
            f"{metrics['response_mse_to_oracle']['mean']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Registered Decision Rule",
            "",
            f"- Response MSE below scalar: **{decision['response_mse_below_scalar']}**",
            f"- CSR above scalar: **{decision['csr_above_scalar']}**",
            f"- Validity within 0.02 of scalar: **{decision['validity_within_scalar_margin']}**",
            f"- Validity above frozen E1 model: **{decision['validity_above_e1_learned']}**",
            f"- **E2 pass: {decision['passed']}**",
            "",
            "Approximate-state E3 remains blocked unless every condition passes.",
            "",
        ]
    )
    return "\n".join(lines)


def render_a3_summary_markdown(report: dict[str, object]) -> str:
    """Render the committed A3 residual-validity summary from its JSON report."""
    aggregate = report["aggregate"]
    cohort = report["primary_cohort"]
    lines = [
        "# A3: E2 Residual Validity Analysis",
        "",
        "This summary is generated from `reports/a3-e2-validity.json`.",
        "",
        "## Aggregate E2 Replay",
        "",
        "| Method | Valid rate | CSR | Response MSE |",
        "|---|---:|---:|---:|",
    ]
    for method in ("scalar", "structured", "oracle"):
        metrics = aggregate[method]
        lines.append(
            f"| {method} | {metrics['valid_image_rate']['mean']:.5f} | "
            f"{metrics['constraint_satisfaction_rate']['mean']:.5f} | "
            f"{metrics['response_mse_to_oracle']['mean']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Failure Diagnosis",
            "",
            f"Scalar-valid/structured-invalid pairs: **{cohort['count']}** "
            f"({cohort['rate_among_all_pairs']:.2%} of registered pairs).",
            "",
            "| Failure flag | Count | Cohort rate |",
            "|---|---:|---:|",
        ]
    )
    for flag in FAILURE_FLAGS:
        lines.append(
            f"| {flag.replace('_', ' ')} | {cohort['failure_flag_counts'][flag]} | "
            f"{cohort['failure_flag_rates'][flag]:.2%} |"
        )
    dominant = report["dominant_mechanisms"]
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "Dominant mechanism(s): "
            + (", ".join(dominant) if dominant else "mixed failure")
            + ".",
            f"Recommended follow-up direction: **{report['recommended_follow_up']}**.",
            "",
            "A3 is descriptive and does not reopen E2 or authorize approximate-state work.",
            "",
        ]
    )
    return "\n".join(lines)


def write_json(report: dict[str, object], path: Path) -> None:
    """Write strict, formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
