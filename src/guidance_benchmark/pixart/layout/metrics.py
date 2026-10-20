"""Independent E10 metrics, calibration and immutable selection arithmetic."""

from __future__ import annotations

import math
from functools import cmp_to_key
from typing import Any

import numpy as np


def iou(a: list[float], b: list[float], size: float = 512.0) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != (4,) or y.shape != (4,) or not np.isfinite([x, y]).all():
        return 0.0
    x, y = np.clip(x, 0, size), np.clip(y, 0, size)
    if x[2] <= x[0] or x[3] <= x[1] or y[2] <= y[0] or y[3] <= y[1]:
        return 0.0
    inter = np.maximum(0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2])).prod()
    union = (x[2:] - x[:2]).prod() + (y[2:] - y[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def detection_csr(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int],
    target_label: int,
    target: list[float],
) -> tuple[int, int]:
    if not len(boxes) == len(scores) == len(labels):
        raise ValueError("detection lengths differ")
    eligible = [
        box
        for box, score, label in zip(boxes, scores, labels)
        if label == target_label and math.isfinite(score) and score >= 0.30
    ]
    return int(any(iou(box, target) >= 0.50 for box in eligible)), len(eligible)


def kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or x.shape[1] < 1
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("finite matching feature matrices required")
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def mmd(xx: np.ndarray, yy: np.ndarray, xy: np.ndarray) -> float:
    n, m = len(xx), len(yy)
    if min(n, m) < 2:
        raise ValueError("KID needs at least two observations per set")
    value = (
        (xx.sum() - np.trace(xx)) / (n * (n - 1))
        + (yy.sum() - np.trace(yy)) / (m * (m - 1))
        - 2 * xy.mean()
    )
    if not np.isfinite(value):
        raise ValueError("nonfinite KID")
    return float(value)


def kid(x: np.ndarray, y: np.ndarray) -> float:
    return mmd(kernel(x, x), kernel(y, y), kernel(x, y))


def mean_std(values: list[float]) -> dict[str, float | None]:
    a = np.asarray(values, dtype=np.float64)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("finite nonempty statistics required")
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else None)


def wilson(successes: int, count: int) -> list[float]:
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid success denominator")
    z = 1.959963984540054
    p = successes / count
    d = 1 + z * z / count
    mid = (p + z * z / (2 * count)) / d
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / d
    return [mid - half, mid + half]


def calibrate(
    groups: list[list[dict[str, Any]]], features: list[np.ndarray]
) -> dict[str, Any]:
    if len(groups) != 3 or len(features) != 3 or any(not g for g in groups):
        raise ValueError("complete three-seed calibration required")
    rows = [r for g in groups for r in g]
    if any(not r["valid"] for r in rows):
        raise ValueError("calibration image invalid")
    means = [float(np.mean([r["clip"] for r in g])) for g in groups]
    if not np.isfinite(means).all() or np.mean(means) <= 0:
        raise ValueError("positive finite calibration CLIP required")
    e = max(
        float(np.mean([abs(r[k] - r["csr"]) for r in rows]))
        for k in ("mirror_csr", "jpeg_csr")
    )
    if e > 0.10:
        return dict(status="evaluator_unstable", instability=e)
    grams = [kernel(f, f) for f in features]
    rng = np.random.default_rng(6211)
    deltas = []
    for _ in range(1000):
        per_seed = []
        for gram in grams:
            u0, u1, ref = rng.integers(0, len(gram), size=(3, 64))
            rr = gram[np.ix_(ref, ref)]

            def value(u: np.ndarray) -> float:
                return mmd(gram[np.ix_(u, u)], rr, gram[np.ix_(u, ref)])

            per_seed.append(value(u1) - value(u0))
        deltas.append(float(np.mean(per_seed)))
    sigma = float(np.std(deltas, ddof=1))
    return dict(
        status="completed",
        instability=e,
        gain=max(0.10, 2 * e),
        kid_allowance=3 * sigma,
        null_sample_std=sigma,
        null_deltas=deltas,
    )


def passes(row: dict[str, Any], calibration: dict[str, Any]) -> bool:
    values = [row.get(k) for k in ("csr", "gain", "clip_ratio", "kid_excess")]
    if not row.get("complete") or any(
        v is None or not math.isfinite(v) for v in values
    ):
        return False
    return (
        row["csr"] >= 0.30
        and row["gain"] >= calibration["gain"]
        and row["clip_ratio"] >= 0.95
        and row["kid_excess"] <= calibration["kid_allowance"]
    )


def select(
    rows: list[dict[str, Any]], calibration: dict[str, Any]
) -> dict[str, Any] | None:
    if calibration.get("status") != "completed":
        raise ValueError("calibration must complete before selection")

    def compare(a: dict[str, Any], b: dict[str, Any]) -> int:
        for key, direction in (
            ("csr", -1),
            ("clip_ratio", -1),
            ("kid_excess", 1),
            ("backwards", 1),
            ("latency", 1),
            ("strength", 1),
            ("interval", 1),
        ):
            delta = a[key] - b[key]
            if abs(delta) > 1e-12:
                return direction * (1 if delta > 0 else -1)
        return 0

    for family in ("single", "window"):
        valid = [r for r in rows if r["family"] == family and passes(r, calibration)]
        if valid:
            return sorted(valid, key=cmp_to_key(compare))[0]
    return None


def outcome(
    selected: dict[str, Any] | None, confirmed: bool, confirmed_pass: bool = False
) -> str:
    if selected is None or (confirmed and not confirmed_pass):
        return "no_useful_control"
    if not confirmed:
        return "awaiting_confirmation_approval"
    return (
        "hidden_intervention_viable"
        if selected["family"] == "single"
        else "full_guidance_only"
    )
