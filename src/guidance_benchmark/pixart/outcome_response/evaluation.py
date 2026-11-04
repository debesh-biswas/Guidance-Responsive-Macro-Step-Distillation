"""Identical frozen evaluation, paired outcomes and historical scalar replay drift."""

from __future__ import annotations
from typing import Any, Callable
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student.controls import (
    collect_units,
    report_units,
    validate_store,
    key,
)
from guidance_benchmark.pixart.student_response.formal import (
    method_generator,
    cutoff_rates,
    response_summary,
)
from guidance_benchmark.pixart.outcome_response.reporting import METHODS


def paired(
    a: list[dict[str, Any] | None], b: list[dict[str, Any] | None], cutoffs: list[float]
) -> dict[str, Any]:
    if len(a) != len(b) or not a:
        raise ValueError("nonempty paired score lists required")
    n = len(a)
    result = {}
    for name, test in [
        (
            f"iou_{c:.2f}",
            lambda v, c=c: bool(
                v and v.get("valid", True) and v.get("max_target_iou", 0) >= c
            ),
        )
        for c in cutoffs
    ] + [
        (
            "center",
            lambda v: bool(
                v and v.get("valid", True) and v.get("placement_center", False)
            ),
        )
    ]:
        aa = [test(v) for v in a]
        bb = [test(v) for v in b]
        result[name] = dict(
            a_only=sum(x and not y for x, y in zip(aa, bb)),
            b_only=sum(y and not x for x, y in zip(aa, bb)),
            both=sum(x and y for x, y in zip(aa, bb)),
            neither=sum(not x and not y for x, y in zip(aa, bb)),
            count=n,
            difference=(sum(aa) - sum(bb)) / n,
        )
    result["mean_iou_difference"] = (
        sum(
            (x.get("max_target_iou", 0) if x else 0)
            - (y.get("max_target_iou", 0) if y else 0)
            for x, y in zip(a, b)
        )
        / n
    )
    return result


def evaluate_pipeline(
    store: Store,
    teacher: Store,
    rows: list[dict[str, Any]],
    noise: int,
    backend: Any,
    correct: Callable[..., Any],
    pairs: dict[str, Any],
    cfg: dict[str, Any],
    evaluate: Callable[..., Any],
    secondary: Callable[..., float],
    historical_scalar: list[dict[str, Any]],
    stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    for method in METHODS:
        collect_units(
            store,
            rows,
            [noise],
            (method,),
            method_generator(method, backend, pairs, correct, METHODS),
            evaluate,
            secondary,
            stop,
        )
    validate_store(store.root, store.fingerprint, rows, [noise], METHODS)
    report = report_units(store, rows, [noise], METHODS, teacher)
    scores = {
        m: [store.load(key(noise, r, m), "scored") for r in rows] for m in METHODS
    }
    for method in METHODS:
        record = report["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = cutoff_rates(
            store, rows, noise, method, cfg["iou_cutoffs"]
        )
        record["response_mse"] = response_summary(store, rows, noise, method)
    report["paired"] = dict(
        joint_vs_scalar=paired(
            scores["tdm_residual_joint"], scores["tdm_scalar"], cfg["iou_cutoffs"]
        ),
        joint_vs_mse=paired(
            scores["tdm_residual_joint"], scores["tdm_residual_mse"], cfg["iou_cutoffs"]
        ),
    )
    report["scalar_replay_drift"] = paired(
        scores["tdm_scalar"], historical_scalar, cfg["iou_cutoffs"]
    )
    return report
