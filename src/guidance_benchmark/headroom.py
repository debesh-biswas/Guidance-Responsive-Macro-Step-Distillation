"""Resumable E4 teacher control-headroom protocol: guidance windows versus state slide."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .calibration import _finite
from .control import window_boundaries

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
        eligible = _finite(csr) and _finite(validity) and float(validity) >= minimum_validity
        annotated.append(dict(item) | {"eligible": eligible})
    eligible = [item for item in annotated if item["eligible"]]
    if not eligible:
        return None, annotated

    def key(item: dict[str, object]) -> tuple[float, ...]:
        arm = item["arm"]
        size = arm["total_strength"] if arm["family"] == "guidance" else arm["slide_fraction"]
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
            [unit["probe_centroids"][unit["valid"].astype(bool), index, :] for unit in unguided_units]
        )
        finals = np.concatenate([unit["center"][unit["valid"].astype(bool)] for unit in unguided_units])
        row: dict[str, object] = {"time": time, "count": int(len(finals)), "mean_distance": None, "slope": None}
        if len(finals) >= 2:
            centered_estimates = estimates - estimates.mean(axis=0)
            centered_finals = finals - finals.mean(axis=0)
            denominator = float(np.sum(centered_finals**2))
            row["mean_distance"] = float(np.mean(np.hypot(*(estimates - finals).T)))
            if denominator > 0:
                row["slope"] = float(np.sum(centered_estimates * centered_finals) / denominator)
        rows.append(row)
    return rows


def classify_outcome(arms: dict[str, dict[str, object]]) -> dict[str, object]:
    """Apply the registered useful-control bar and fixed outcome rule to confirmed arms."""
    passed = {}
    for arm_id, item in arms.items():
        csr = _mean(item, "constraint_satisfaction_rate")
        validity = _mean(item, "valid_image_rate")
        passed[arm_id] = (
            _finite(csr) and _finite(validity)
            and float(csr) >= USEFUL_CSR and float(validity) >= MINIMUM_VALIDITY
        )
    passing = [arms[arm_id]["arm"] for arm_id, ok in passed.items() if ok]
    slide = any(arm["family"] == "slide" for arm in passing)
    hidden = [
        window for window in HIDDEN_WINDOWS
        if any(arm["family"] == "guidance" and arm["window"] == window for arm in passing)
    ]
    full = any(arm["family"] == "guidance" and arm["window"] == "all" for arm in passing)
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
