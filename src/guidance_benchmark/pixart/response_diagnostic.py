"""E15 pure correction geometry and fixed frozen-adapter input ablations."""

from __future__ import annotations
from typing import Any, Callable
import numpy as np

CONDITIONS = ("normal", "zero_delta", "shuffled_delta")


def fractional_mask(box: list[float], side: int) -> np.ndarray:
    b = np.asarray(box, dtype=np.float64)
    if (
        b.shape != (4,)
        or not np.isfinite(b).all()
        or side < 1
        or not (0 <= b[0] < b[2] <= 512 and 0 <= b[1] < b[3] <= 512)
    ):
        raise ValueError("finite positive saved512px box required")
    edges = np.arange(side + 1) * 512 / side
    x = np.maximum(0, np.minimum(edges[1:], b[2]) - np.maximum(edges[:-1], b[0])) / (
        512 / side
    )
    y = np.maximum(0, np.minimum(edges[1:], b[3]) - np.maximum(edges[:-1], b[1])) / (
        512 / side
    )
    return y[:, None] * x[None, :]


def measure(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, float | None]:
    p, t, m = (
        np.asarray(prediction, dtype=np.float64),
        np.asarray(target, dtype=np.float64),
        np.asarray(mask, dtype=np.float64),
    )
    if (
        p.shape != t.shape
        or p.ndim != 3
        or p.shape[0] != 4
        or m.shape != p.shape[1:]
        or not all(np.isfinite(v).all() for v in (p, t, m))
        or np.any(m < 0)
        or np.any(m > 1)
    ):
        raise ValueError(
            "matching finite four-channel arrays and fractional mask required"
        )
    pn, tn = float(np.linalg.norm(p)), float(np.linalg.norm(t))
    dot = float((p * t).sum())
    error = (p - t) ** 2
    result: dict[str, float | None] = dict(
        mse=float(error.mean()),
        norm=pn,
        target_norm=tn,
        norm_ratio=pn / tn if tn else None,
        cosine=float(np.clip(dot / (pn * tn), -1, 1)) if pn and tn else None,
        projection_gain=dot / (tn * tn) if tn else None,
        relative_residual=float(np.linalg.norm(p - t)) / tn if tn else None,
    )
    for name, weight in (("box", m), ("background", 1 - m)):
        den = float(weight.sum()) * 4
        mse = float((error * weight).sum() / den) if den else None
        energy = float((t * t * weight).sum() / den) if den else None
        result[name + "_mse"] = mse
        result[name + "_relative_mse"] = (
            mse / energy if mse is not None and energy else None
        )
    return result


def evaluate_case(
    pair: dict[str, np.ndarray],
    other_delta: np.ndarray,
    alpha: float,
    box: list[float],
    predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    saved_mse: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    state = np.asarray(pair["state"], np.float32)
    target = np.asarray(pair["response"], np.float32)
    delta = np.asarray(pair["delta"], np.float16).astype(np.float32)
    other = np.asarray(other_delta, np.float16).astype(np.float32)
    if (
        not np.isfinite(alpha)
        or not np.isfinite(saved_mse)
        or saved_mse < 0
        or state.shape != target.shape
        or other.shape != delta.shape
        or delta.shape != state.shape
        or any(not np.isfinite(v).all() for v in (state, target, delta, other))
    ):
        raise ValueError("finite matching pair/nudge/scalar/replay fields required")
    dn, on = float(np.linalg.norm(delta.astype(np.float64))), float(
        np.linalg.norm(other.astype(np.float64))
    )
    shuffled = (
        (other * (dn / on)).astype(np.float32) if on and dn else np.zeros_like(delta)
    )
    arrays = {
        name: np.asarray(predict(state, d), np.float32)
        for name, d in zip(CONDITIONS, (delta, np.zeros_like(delta), shuffled))
    }
    mask = fractional_mask(box, state.shape[-1])
    methods = {name: measure(p, target, mask) for name, p in arrays.items()}
    methods.update(
        identity=measure(delta, target, mask),
        scalar=measure(alpha * delta, target, mask),
        oracle=measure(target, target, mask),
        unguided=measure(np.zeros_like(target), target, mask),
    )
    actual = methods["normal"]["mse"]
    difference = abs(actual - saved_mse)
    if not np.isclose(actual, saved_mse, atol=1e-5, rtol=1e-3):
        raise ValueError(f"normal replay MSE mismatch: {actual} vs {saved_mse}")
    normal_norm = methods["normal"]["norm"]
    ablations = {
        name: dict(
            mse_penalty=methods[name]["mse"] - actual,
            output_change_ratio=(
                float(
                    np.linalg.norm((arrays[name] - arrays["normal"]).astype(np.float64))
                )
                / normal_norm
                if normal_norm
                else None
            ),
        )
        for name in CONDITIONS[1:]
    }
    offset = np.asarray(pair["student449"], np.float32) - np.asarray(
        pair["unguided"], np.float32
    )
    offset_metrics = measure(offset, target, mask)
    return (
        dict(
            methods=methods,
            ablations=ablations,
            shuffle_degenerate=not bool(dn and on),
            replay=dict(
                passed=True,
                saved_mse=saved_mse,
                actual_mse=actual,
                abs_difference=difference,
            ),
            base_offset=dict(
                norm=offset_metrics["norm"],
                rms=float(np.sqrt(np.mean(offset.astype(np.float64) ** 2))),
                norm_ratio=offset_metrics["norm_ratio"],
                cosine_to_response=offset_metrics["cosine"],
            ),
        ),
        arrays,
    )
