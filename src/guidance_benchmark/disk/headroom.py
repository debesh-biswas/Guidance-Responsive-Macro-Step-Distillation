"""Resumable E4 teacher control-headroom protocol: guidance windows versus state slide."""

from __future__ import annotations

from guidance_benchmark.core.source_paths import source_path

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from guidance_benchmark.disk.calibration import (
    _aggregate,
    _complete_unit,
    _finite,
    _manifest,
    _paired_transitions,
    _read_unit,
    _unit_summary,
    _validate_target_archive,
    _work_counts,
)
from guidance_benchmark.core.io import (
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    file_sha256,
)
from guidance_benchmark.disk.control import (
    WINDOWS,
    controlled_endpoint,
    window_boundaries,
)
from guidance_benchmark.disk.data import save_target_archive
from guidance_benchmark.disk.teacher import load_teacher

LOGGER = logging.getLogger(__name__)

USEFUL_CSR = 0.50
MINIMUM_VALIDITY = 0.90
HIDDEN_WINDOWS = ("single", "short", "long")
CONFIRMATION_PREFIX = "e4-confirmation"


@dataclass(frozen=True)
class Arm:
    """One registered teacher intervention: `guidance`, `slide`, or `unguided`."""

    family: str
    window: str | None = None
    total_strength: float = 0.0
    slide_time: float | None = None
    slide_fraction: float = 0.0

    @property
    def arm_id(self) -> str:
        if self.family == "unguided":
            return "unguided"
        if self.family == "guidance":
            text = f"guidance-{self.window}-s{self.total_strength:g}"
        else:
            text = f"slide-t{self.slide_time:g}-f{self.slide_fraction:g}"
        return text.replace(".", "p")

    @property
    def group(self) -> str:
        return str(self.window) if self.family == "guidance" else self.family


def boundary_index(time: float, steps: int) -> int:
    """Map a registered time to its 1-based interior sampling boundary."""
    index = round(time * steps)
    if not 0 < index < steps or not math.isclose(index / steps, time, abs_tol=1e-9):
        raise ValueError(f"time {time} must align with an interior sampling boundary")
    return index


def work_per_sample(arm: Arm, steps: int, probe_count: int) -> dict[str, int]:
    if arm.family == "guidance":
        count = len(window_boundaries(str(arm.window), steps))
        return {"forward": steps + count, "backward": count}
    if arm.family == "slide":
        return {"forward": steps + 1, "backward": 0}
    return {"forward": steps + probe_count, "backward": 0}


def finite_or_none(value: object) -> object:
    """Recursively replace nonfinite floats with None so reports stay strict JSON."""
    if isinstance(value, dict):
        return {key: finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_or_none(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mean(item: dict[str, object], metric: str) -> object:
    return item["metrics"][metric]["mean"]


def select_arm(
    candidates: list[dict[str, object]], *, minimum_validity: float = MINIMUM_VALIDITY
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    """Pick the highest-CSR candidate at or above the validity floor (spec tie-break order)."""
    annotated = []
    for item in candidates:
        csr = _mean(item, "constraint_satisfaction_rate")
        validity = _mean(item, "valid_image_rate")
        eligible = (
            _finite(csr) and _finite(validity) and float(validity) >= minimum_validity
        )
        annotated.append(dict(item) | {"eligible": eligible})
    eligible = [item for item in annotated if item["eligible"]]
    if not eligible:
        return None, annotated

    def key(item: dict[str, object]) -> tuple[float, ...]:
        arm = item["arm"]
        size = (
            arm["total_strength"]
            if arm["family"] == "guidance"
            else arm["slide_fraction"]
        )
        return (
            -float(_mean(item, "constraint_satisfaction_rate")),
            -float(_mean(item, "valid_image_rate")),
            float(item["work_per_sample"]["backward"]),
            float(item["work_per_sample"]["forward"]),
            float(size),
            float(arm["slide_time"] or 0.0),
        )

    return min(eligible, key=key), annotated


def distance_closed(
    arm_units: list[dict[str, np.ndarray]], unguided_units: list[dict[str, np.ndarray]]
) -> dict[str, float | int | None]:
    """Aggregate fraction of unguided position error removed, over jointly valid pairs."""
    arm_total = unguided_total = 0.0
    pairs = 0
    for arm, unguided in zip(arm_units, unguided_units, strict=True):
        if not np.array_equal(arm["sample_ids"], unguided["sample_ids"]):
            raise ValueError("paired units have different sample IDs")
        mask = (
            arm["valid"].astype(bool)
            & unguided["valid"].astype(bool)
            & np.isfinite(arm["position_error"])
            & np.isfinite(unguided["position_error"])
        )
        arm_total += float(arm["position_error"][mask].sum())
        unguided_total += float(unguided["position_error"][mask].sum())
        pairs += int(mask.sum())
    if pairs == 0 or unguided_total == 0:
        return {"fraction": None, "pairs": pairs}
    return {"fraction": 1 - arm_total / unguided_total, "pairs": pairs}


def centroid_bias(
    unguided_units: list[dict[str, np.ndarray]], probe_times: tuple[float, ...]
) -> list[dict[str, object]]:
    """Per probe time: mean distance to the final disk center and pooled-axis slope (H-C)."""
    rows = []
    for index, time in enumerate(probe_times):
        estimates = np.concatenate(
            [
                unit["probe_centroids"][unit["valid"].astype(bool), index, :]
                for unit in unguided_units
            ]
        )
        finals = np.concatenate(
            [unit["center"][unit["valid"].astype(bool)] for unit in unguided_units]
        )
        row: dict[str, object] = {
            "time": time,
            "count": int(len(finals)),
            "mean_distance": None,
            "slope": None,
        }
        if len(finals) >= 2:
            centered_estimates = estimates - estimates.mean(axis=0)
            centered_finals = finals - finals.mean(axis=0)
            denominator = float(np.sum(centered_finals**2))
            row["mean_distance"] = float(np.mean(np.hypot(*(estimates - finals).T)))
            if denominator > 0:
                row["slope"] = float(
                    np.sum(centered_estimates * centered_finals) / denominator
                )
        rows.append(row)
    return rows


def classify_outcome(arms: dict[str, dict[str, object]]) -> dict[str, object]:
    """Apply the registered useful-control bar and fixed outcome rule to confirmed arms."""
    passed = {}
    for arm_id, item in arms.items():
        csr = _mean(item, "constraint_satisfaction_rate")
        validity = _mean(item, "valid_image_rate")
        passed[arm_id] = (
            _finite(csr)
            and _finite(validity)
            and float(csr) >= USEFUL_CSR
            and float(validity) >= MINIMUM_VALIDITY
        )
    passing = [arms[arm_id]["arm"] for arm_id, ok in passed.items() if ok]
    slide = any(arm["family"] == "slide" for arm in passing)
    hidden = [
        window
        for window in HIDDEN_WINDOWS
        if any(
            arm["family"] == "guidance" and arm["window"] == window for arm in passing
        )
    ]
    full = any(
        arm["family"] == "guidance" and arm["window"] == "all" for arm in passing
    )
    if slide or hidden:
        outcome = "hidden_intervention_viable"
    elif full:
        outcome = "full_guidance_only"
    else:
        outcome = "no_useful_control"
    return {
        "useful_csr": USEFUL_CSR,
        "minimum_validity": MINIMUM_VALIDITY,
        "arm_passed": passed,
        "slide_viable": slide,
        "passing_hidden_windows": hidden,
        "smallest_hidden_window": hidden[0] if hidden else None,
        "full_guidance_viable": full,
        "outcome": outcome,
    }


def _log(unit_id: str, status: str, **extra: object) -> None:
    LOGGER.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "unit_id": unit_id,
                "status": status,
            }
            | extra
        )
    )


def _run_arm(
    model: torch.nn.Module,
    device: torch.device,
    arm: Arm,
    *,
    targets: np.ndarray,
    steps: int,
    batch_size: int,
    seed: int,
    probe_steps: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    controls: dict[str, object]
    if arm.family == "guidance":
        boundaries = window_boundaries(str(arm.window), steps)
        controls = {
            "guidance_steps": boundaries,
            "strength_per_step": arm.total_strength / len(boundaries),
        }
    elif arm.family == "slide":
        controls = {
            "slide_step": boundary_index(float(arm.slide_time), steps),
            "slide_fraction": arm.slide_fraction,
        }
    else:
        controls = {"probe_steps": probe_steps}
    return controlled_endpoint(
        model,
        targets=torch.from_numpy(targets),
        steps=steps,
        device=device,
        seed=seed,
        batch_size=batch_size,
        **controls,
    )


def _write_arm_unit(
    path: Path,
    *,
    phase: str,
    arm: Arm,
    seed: int,
    result: dict[str, torch.Tensor],
    unguided_raw: np.ndarray | None,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    work: dict[str, int],
) -> np.ndarray:
    raw = result["endpoint"].numpy()
    paired = raw if unguided_raw is None else unguided_raw
    delta = result["delta"].numpy()
    summary, per_sample = _unit_summary(raw, paired, delta, targets, sample_ids)
    metadata = {
        "format_version": 1,
        "phase": phase,
        "arm": asdict(arm),
        "arm_id": arm.arm_id,
        "seed": seed,
        "teacher_forward_evaluations_per_sample": work["forward"],
        "teacher_backward_evaluations_per_sample": work["backward"],
        "summary": finite_or_none(summary),
    }
    _atomic_npz(
        path,
        metadata_json=np.array(json.dumps(metadata, allow_nan=False)),
        raw_endpoint=raw.astype(np.float32),
        unguided_raw=paired.astype(np.float32),
        delta=delta.astype(np.float32),
        targets=targets.astype(np.float32),
        sample_ids=sample_ids,
        probe_centroids=result["probe_centroids"].numpy().astype(np.float64),
        **per_sample,
    )
    return raw


def run_headroom(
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
    windows: tuple[str, ...] = ("single", "short", "long", "all"),
    total_strengths: tuple[float, ...] = (100.0, 200.0, 400.0, 800.0, 1600.0),
    slide_times: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5),
    slide_fractions: tuple[float, ...] = (0.5, 0.75, 1.0),
    development_count: int = 200,
    development_seeds: tuple[int, ...] = (103, 107, 109),
    confirmation_count: int = 1000,
    confirmation_target_seed: int = 8808,
    confirmation_seeds: tuple[int, ...] = (71, 73, 79),
    steps: int = 50,
    batch_size: int = 128,
    reference_strength: float = 100.0,
    minimum_validity: float = MINIMUM_VALIDITY,
    target_generator: Callable[..., None] = save_target_archive,
) -> dict[str, object]:
    """Run or resume the registered E4 development sweep, group selection, and confirmation."""
    started = datetime.now(timezone.utc)
    if development_count < 1 or confirmation_count < 1 or batch_size < 1:
        raise ValueError("counts and batch size must be positive")
    if not all(
        (
            windows,
            total_strengths,
            slide_times,
            slide_fractions,
            development_seeds,
            confirmation_seeds,
        )
    ):
        raise ValueError("grids and seed lists must be nonempty")
    for window in windows:
        window_boundaries(window, steps)
    probe_steps = tuple(boundary_index(time, steps) for time in slide_times)
    arms = [
        Arm("guidance", window=w, total_strength=float(s))
        for w in windows
        for s in total_strengths
    ]
    arms += [
        Arm("slide", slide_time=float(t), slide_fraction=float(f))
        for t in slide_times
        for f in slide_fractions
    ]
    reference = Arm(
        "guidance", window="single", total_strength=float(reference_strength)
    )
    if reference not in arms:
        raise ValueError(
            "the E3 reference (single window, reference strength) must be in the grid"
        )
    if len({arm.arm_id for arm in arms}) != len(arms):
        raise ValueError("arm grid contains duplicate settings")

    teacher_record = json.loads(teacher_report.read_text())
    teacher_hash = file_sha256(teacher_checkpoint)
    if teacher_hash != teacher_record.get("checkpoint_sha256"):
        raise ValueError("teacher checkpoint hash does not match its training report")
    with np.load(development_targets, allow_pickle=False) as archive:
        all_targets = archive["targets"]
        all_ids = archive["sample_ids"]
        split = str(archive["split"])
    if split != "validation" or development_count > len(all_targets):
        raise ValueError(
            "development partition must be validation rows 0 through count-1"
        )
    targets = all_targets[:development_count].copy()
    sample_ids = all_ids[:development_count].copy()

    config = {
        "format_version": 1,
        "git_commit": run_context.get("git_commit"),
        "git_dirty": run_context.get("git_dirty"),
        "spec_sha256": file_sha256(spec_path),
        "implementation_sha256": {
            name: file_sha256(source_path(name))
            for name in (
                "headroom",
                "control",
                "guidance",
                "calibration",
                "teacher",
                "cli",
            )
        },
        "teacher_checkpoint_sha256": teacher_hash,
        "teacher_report_sha256": file_sha256(teacher_report),
        "development_targets_sha256": file_sha256(development_targets),
        "development_slice": [0, development_count],
        "windows": {window: list(WINDOWS[window]) for window in windows},
        "window_boundary_indices": {
            window: list(window_boundaries(window, steps)) for window in windows
        },
        "total_strengths": list(total_strengths),
        "slide_times": list(slide_times),
        "slide_fractions": list(slide_fractions),
        "development_seeds": list(development_seeds),
        "confirmation_count": confirmation_count,
        "confirmation_target_seed": confirmation_target_seed,
        "confirmation_seeds": list(confirmation_seeds),
        "steps": steps,
        "batch_size": batch_size,
        "reference_arm_id": reference.arm_id,
        "minimum_validity": minimum_validity,
        "useful_csr": USEFUL_CSR,
    }
    unguided = Arm("unguided")
    expected_units = {
        f"{phase}__{arm.arm_id}__seed-{seed}"
        for phase, seeds in (
            ("development", development_seeds),
            ("confirmation", confirmation_seeds),
        )
        for arm in [unguided, *arms]
        for seed in seeds
    }
    manifest_path = results_dir / "recovery.json"
    manifest = _manifest(manifest_path, config, expected_units)
    _atomic_json(manifest, manifest_path)
    model, _ = load_teacher(teacher_checkpoint, device)

    def execute(
        phase: str,
        arm: Arm,
        seed: int,
        phase_targets: np.ndarray,
        phase_ids: np.ndarray,
        unguided_raw: np.ndarray | None,
    ) -> np.ndarray:
        unit_id = f"{phase}__{arm.arm_id}__seed-{seed}"
        if unit_id in manifest["completed"]:
            _log(unit_id, "reused")
            _, arrays = _read_unit(results_dir / manifest["completed"][unit_id]["path"])
            return arrays["raw_endpoint"]
        _log(unit_id, "started")
        unit_path = results_dir / "units" / f"{unit_id}.npz"
        try:
            result = _run_arm(
                model,
                device,
                arm,
                targets=phase_targets,
                steps=steps,
                batch_size=batch_size,
                seed=seed,
                probe_steps=probe_steps,
            )
            raw = _write_arm_unit(
                unit_path,
                phase=phase,
                arm=arm,
                seed=seed,
                result=result,
                unguided_raw=unguided_raw,
                targets=phase_targets,
                sample_ids=phase_ids,
                work=work_per_sample(arm, steps, len(probe_steps)),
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
            _log(unit_id, "failed", error_type=type(error).__name__)
            raise
        _complete_unit(manifest, manifest_path, unit_id, unit_path)
        _log(unit_id, "completed", sha256=manifest["completed"][unit_id]["sha256"])
        return raw

    def units(phase: str, arm: Arm, seeds: tuple[int, ...]) -> list[str]:
        return [f"{phase}__{arm.arm_id}__seed-{seed}" for seed in seeds]

    def loaded(unit_ids: list[str]) -> list[dict[str, np.ndarray]]:
        return [
            _read_unit(results_dir / manifest["completed"][unit_id]["path"])[1]
            for unit_id in unit_ids
        ]

    def summarize(phase: str, arm: Arm, seeds: tuple[int, ...]) -> dict[str, object]:
        unit_ids = units(phase, arm, seeds)
        return {
            "arm_id": arm.arm_id,
            "arm": asdict(arm),
            "group": arm.group,
            "work_per_sample": work_per_sample(arm, steps, len(probe_steps)),
            **_aggregate(unit_ids, manifest["completed"], results_dir),
            "distance_closed": distance_closed(
                loaded(unit_ids), loaded(units(phase, unguided, seeds))
            ),
        }

    for seed in development_seeds:
        base = execute("development", unguided, seed, targets, sample_ids, None)
        for arm in arms:
            execute("development", arm, seed, targets, sample_ids, base)

    candidates = [summarize("development", arm, development_seeds) for arm in arms]
    selections: dict[str, str | None] = {}
    annotated: list[dict[str, object]] = []
    for group in [*windows, "slide"]:
        chosen, marked = select_arm(
            [item for item in candidates if item["group"] == group],
            minimum_validity=minimum_validity,
        )
        selections[group] = None if chosen is None else chosen["arm_id"]
        annotated.extend(marked)
    development = {
        "unguided": _aggregate(
            units("development", unguided, development_seeds),
            manifest["completed"],
            results_dir,
        ),
        "candidates": annotated,
        "selections": selections,
    }
    bias = {
        "development": centroid_bias(
            loaded(units("development", unguided, development_seeds)),
            tuple(slide_times),
        )
    }
    report: dict[str, object] = run_context | {
        "started_at": started.isoformat(),
        "status": "development_no_eligible_arm",
        "outcome": None,
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_sha256": teacher_hash,
        "development_targets": str(development_targets),
        "development_targets_sha256": config["development_targets_sha256"],
        "confirmation_targets": None,
        "confirmation_targets_sha256": None,
        "resolved_config": config,
        "reference_arm_id": reference.arm_id,
        "development": development,
        "centroid_bias": bias,
        "confirmation": None,
        "decision_rule": None,
        "recovery_manifest": str(manifest_path),
    }

    def finish() -> dict[str, object]:
        ended = datetime.now(timezone.utc)
        report.update(
            {
                "ended_at": ended.isoformat(),
                "runtime_seconds": (ended - started).total_seconds(),
                "work_counts": _work_counts(
                    sorted(manifest["completed"]), manifest["completed"], results_dir
                ),
                "recovery_manifest_sha256": file_sha256(manifest_path),
            }
        )
        cleaned = finite_or_none(report)
        _atomic_json(cleaned, report_path)
        _save_e4_figure(cleaned, figure_path)
        _atomic_text(render_e4_summary_markdown(cleaned), summary_path)
        return cleaned

    if all(value is None for value in selections.values()):
        return finish()

    selection_record = finite_or_none(
        {
            "format_version": 1,
            "selections": selections,
            "development": development,
            "teacher_checkpoint_sha256": teacher_hash,
            "resolved_config": config,
            "git_commit": run_context.get("git_commit"),
            "git_dirty": run_context.get("git_dirty"),
        }
    )
    selection_path = results_dir / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection_record:
            raise ValueError("frozen development selection does not match this run")
    else:
        _atomic_json(selection_record, selection_path)

    fresh = confirmation_targets.with_name(confirmation_targets.name + ".fresh.npz")
    target_generator(
        fresh,
        count=confirmation_count,
        seed=confirmation_target_seed,
        prefix=CONFIRMATION_PREFIX,
    )
    try:
        if confirmation_targets.exists():
            protocol = {
                "count": confirmation_count,
                "seed": confirmation_target_seed,
                "prefix": CONFIRMATION_PREFIX,
            }
            expected = _validate_target_archive(fresh, **protocol)
            observed = _validate_target_archive(confirmation_targets, **protocol)
            if not all(
                np.array_equal(left, right) for left, right in zip(expected, observed)
            ):
                raise ValueError(
                    "existing confirmation targets do not match a fresh regeneration"
                )
        else:
            fresh.replace(confirmation_targets)
    finally:
        fresh.unlink(missing_ok=True)
    confirmation_values, confirmation_ids = _validate_target_archive(
        confirmation_targets,
        count=confirmation_count,
        seed=confirmation_target_seed,
        prefix=CONFIRMATION_PREFIX,
    )
    confirmation_hash = file_sha256(confirmation_targets)
    saved_hash = manifest.get("confirmation_targets_sha256")
    if saved_hash is not None and saved_hash != confirmation_hash:
        raise ValueError(
            "confirmation target hash does not match the recovery manifest"
        )
    if saved_hash is None:
        manifest["confirmation_targets_sha256"] = confirmation_hash
        _atomic_json(manifest, manifest_path)

    by_id = {arm.arm_id: arm for arm in arms}
    confirmed = list(
        dict.fromkeys(
            [
                reference.arm_id,
                *[arm_id for arm_id in selections.values() if arm_id is not None],
            ]
        )
    )
    for seed in confirmation_seeds:
        base = execute(
            "confirmation", unguided, seed, confirmation_values, confirmation_ids, None
        )
        for arm_id in confirmed:
            execute(
                "confirmation",
                by_id[arm_id],
                seed,
                confirmation_values,
                confirmation_ids,
                base,
            )

    confirmation_arms = {
        arm_id: summarize("confirmation", by_id[arm_id], confirmation_seeds)
        for arm_id in confirmed
    }
    for arm_id, item in confirmation_arms.items():
        item["paired_transitions_against_reference"] = _paired_transitions(
            units("confirmation", by_id[arm_id], confirmation_seeds),
            units("confirmation", reference, confirmation_seeds),
            manifest["completed"],
            results_dir,
        )
    decision = classify_outcome(confirmation_arms)
    bias["confirmation"] = centroid_bias(
        loaded(units("confirmation", unguided, confirmation_seeds)), tuple(slide_times)
    )
    report.update(
        {
            "status": decision["outcome"],
            "outcome": decision["outcome"],
            "confirmation_targets": str(confirmation_targets),
            "confirmation_targets_sha256": confirmation_hash,
            "selection_record": str(selection_path),
            "selection_record_sha256": file_sha256(selection_path),
            "confirmation": {
                "unguided": _aggregate(
                    units("confirmation", unguided, confirmation_seeds),
                    manifest["completed"],
                    results_dir,
                ),
                "arms": confirmation_arms,
            },
            "decision_rule": decision,
        }
    )
    return finish()


def _save_e4_figure(report: dict[str, object], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_confirmation = report.get("confirmation") is not None
    figure, axes = plt.subplots(
        1, 2 if has_confirmation else 1, figsize=(13 if has_confirmation else 7, 5)
    )
    axes_array = np.atleast_1d(axes)
    development = axes_array[0]
    colors = {
        "single": "tab:blue",
        "short": "tab:orange",
        "long": "tab:green",
        "all": "tab:red",
        "slide": "tab:purple",
    }
    selected = {
        value for value in report["development"]["selections"].values() if value
    }
    for group, color in colors.items():
        items = [
            item
            for item in report["development"]["candidates"]
            if item["group"] == group
        ]
        if not items:
            continue
        development.scatter(
            [item["metrics"]["valid_image_rate"]["mean"] or 0.0 for item in items],
            [
                item["metrics"]["constraint_satisfaction_rate"]["mean"] or 0.0
                for item in items
            ],
            color=color,
            label=group,
            s=[130 if item["arm_id"] in selected else 40 for item in items],
        )
    base = report["development"]["unguided"]["metrics"]
    development.scatter(
        base["valid_image_rate"]["mean"] or 0.0,
        base["constraint_satisfaction_rate"]["mean"] or 0.0,
        color="black",
        marker="x",
        label="unguided",
    )
    development.axvline(MINIMUM_VALIDITY, color="gray", linestyle=":", linewidth=1)
    development.axhline(USEFUL_CSR, color="gray", linestyle=":", linewidth=1)
    development.set(
        xlabel="Valid-image rate",
        ylabel="Constraint satisfaction rate",
        title="Development (large = selected)",
    )
    development.legend(fontsize=8)
    development.grid(alpha=0.25)
    if has_confirmation:
        panel = axes_array[1]
        names = ["unguided", *report["confirmation"]["arms"]]
        rows = [
            report["confirmation"]["unguided"],
            *report["confirmation"]["arms"].values(),
        ]
        x = np.arange(len(names))
        for offset, metric, marker in (
            (-0.1, "constraint_satisfaction_rate", "o"),
            (0.1, "valid_image_rate", "s"),
        ):
            panel.errorbar(
                x + offset,
                [row["metrics"][metric]["mean"] or 0.0 for row in rows],
                yerr=[row["metrics"][metric]["std"] or 0.0 for row in rows],
                marker=marker,
                linestyle="none",
                label=metric.replace("_", " "),
            )
        panel.axhline(USEFUL_CSR, color="gray", linestyle=":", linewidth=1)
        panel.set_xticks(x, names, rotation=30, ha="right", fontsize=7)
        panel.set(ylim=(0, 1), title="Fresh confirmation (mean ± std over seeds)")
        panel.legend(fontsize=8)
        panel.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.patch.set_facecolor("white")
    figure.tight_layout()
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def render_e4_summary_markdown(report: dict[str, object]) -> str:
    """Render the committed E4 result summary from a generated report."""
    lines = [
        "# E4: Teacher Control Headroom",
        "",
        f"Status: **{report['status']}**.",
        "",
        "## Development Selection",
        "",
    ]
    for group, arm_id in report["development"]["selections"].items():
        lines.append(
            f"- `{group}`: {'no eligible setting' if arm_id is None else f'`{arm_id}`'}"
        )
    lines.extend(
        [
            "",
            "## Centroid Estimate Bias (H-C, development unguided)",
            "",
            "| Time | Valid n | Mean distance | Slope |",
            "|---|---|---|---|",
        ]
    )
    for row in report["centroid_bias"]["development"]:
        lines.append(
            f"| {row['time']:g} | {row['count']} | {_format(row['mean_distance'])} | {_format(row['slope'])} |"
        )
    if report.get("confirmation") is None:
        lines.extend(
            [
                "",
                "No group had an eligible setting. Confirmation targets were not created or loaded.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Confirmation",
                "",
                "| Arm | CSR | Validity | Distance closed | Backward/sample |",
                "|---|---|---|---|---|",
            ]
        )
        unguided = report["confirmation"]["unguided"]["metrics"]
        lines.append(
            f"| unguided | {_format(unguided['constraint_satisfaction_rate']['mean'])} | "
            f"{_format(unguided['valid_image_rate']['mean'])} | — | 0 |"
        )
        for arm_id, item in report["confirmation"]["arms"].items():
            metrics = item["metrics"]
            lines.append(
                f"| `{arm_id}` | {_format(metrics['constraint_satisfaction_rate']['mean'])} ± "
                f"{_format(metrics['constraint_satisfaction_rate']['std'])} | "
                f"{_format(metrics['valid_image_rate']['mean'])} ± "
                f"{_format(metrics['valid_image_rate']['std'])} | "
                f"{_format(item['distance_closed']['fraction'])} | {item['work_per_sample']['backward']} |"
            )
        decision = report["decision_rule"]
        lines.extend(
            [
                "",
                f"Outcome: **{decision['outcome']}** (useful control: CSR >= "
                f"{decision['useful_csr']:g} and validity >= {decision['minimum_validity']:g}).",
                f"Smallest passing hidden window: {decision['smallest_hidden_window'] or 'none'}; "
                f"slide viable: {decision['slide_viable']}; "
                f"full guidance viable: {decision['full_guidance_viable']}.",
            ]
        )
    lines.extend(
        [
            "",
            "E4 measures teacher control only. It does not reopen E1/E2 or unlock approximate-state work.",
            "",
        ]
    )
    return "\n".join(lines)
