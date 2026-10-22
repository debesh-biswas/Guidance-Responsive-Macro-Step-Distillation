"""Bounded collect/train/select/evaluate stages with immutable result gates."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import kid, mean_std, wilson
from guidance_benchmark.pixart.layout.protocol import arms
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.learning import restore, train
from guidance_benchmark.pixart.response.protocol import (
    METHODS,
    MODEL_SEEDS,
    inputs,
    noise_seed,
    scalar_fit,
    select_epoch,
    decision,
)
from guidance_benchmark.pixart.response.storage import Artifacts


class Incomplete(RuntimeError):
    """Per-row algorithm failures were recorded; a complete decision is unavailable."""


def validate_sampling(
    ledger: Store,
    training: list[dict[str, Any]],
    development: list[dict[str, Any]],
    train_seed: int,
    dev_seed: int,
    factory: Callable[..., Any],
) -> dict[str, Any]:
    """Validate both formerly separated startup cases before bulk generation."""
    cached = ledger.frozen("sampler-validation")
    if cached is not None:
        return cached
    if not training or not development:
        raise ValueError("nonempty train/development preflight required")
    cases = [
        ("train", train_seed, training[0]),
        ("development", dev_seed, development[0]),
    ]
    validation = []
    with factory([training[0], development[0]]) as backend:
        for phase, seed, row in cases:
            validation.append(
                dict(
                    phase=phase,
                    base_seed=seed,
                    image_id=row["image_id"],
                    checks=backend.validate(row, noise_seed(phase, seed, row)),
                )
            )
    report = dict(status="passed", cases=validation)
    ledger.freeze("sampler-validation", report)
    return report


def collect(
    store: Artifacts,
    ledger: Store,
    phase: str,
    rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
    factory: Callable[..., Any],
) -> list[dict[str, np.ndarray]]:
    values = []
    errors = []
    with factory(rows) as backend:
        for seed in seeds:
            for row in rows:
                key = f"pairs/{phase}/{seed}/{row['image_id']}"
                if ledger.frozen("errors/" + key) is not None:
                    errors.append(key)
                    continue
                pair = store.read(key, "npz")
                if pair is None:
                    pair_start = time.perf_counter()
                    try:
                        pair, metadata = backend.collect(
                            row, noise_seed(phase, seed, row)
                        )
                    except (AlgorithmFailure, ValueError) as exc:
                        # Configuration/architecture errors must not be silently made sample failures.
                        if not isinstance(exc, AlgorithmFailure) and str(exc) not in (
                            "token_invalid",
                        ):
                            raise
                        ledger.freeze(
                            "errors/" + key,
                            dict(
                                error_type=type(exc).__name__,
                                error=str(exc),
                                pair_collection_seconds=time.perf_counter()
                                - pair_start,
                                recoverable=False,
                            ),
                        )
                        errors.append(key)
                        continue
                    metadata.update(
                        base_seed=seed, noise_seed=noise_seed(phase, seed, row), row=row
                    )
                    pair["metadata"] = np.frombuffer(
                        json.dumps(metadata, sort_keys=True).encode(), dtype=np.uint8
                    )
                    store.write(key, "npz", pair)
                inputs(pair)
                values.append(pair)
    if errors:
        raise Incomplete(
            f"{len(errors)} recorded {phase} pair failures; no replacement or training on a subset"
        )
    return values


def candidate(
    store: Artifacts,
    ledger: Store,
    train_pairs: list[dict[str, np.ndarray]],
    dev_pairs: list[dict[str, np.ndarray]],
    cfg: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    histories = [
        train(store, seed, train_pairs, dev_pairs, cfg, device) for seed in MODEL_SEEDS
    ]
    epoch = select_epoch(histories)
    chosen = dict(
        epoch=epoch,
        alpha=scalar_fit(train_pairs),
        checkpoints={
            str(seed): digest(store.path(f"training/{seed}/epoch-{epoch:03d}", ".pt"))
            for seed in MODEL_SEEDS
        },
    )
    ledger.freeze("candidate", chosen)
    return chosen


def verify_candidate(store: Artifacts, chosen: dict[str, Any]) -> None:
    for seed in MODEL_SEEDS:
        key = f"training/{seed}/epoch-{chosen['epoch']:03d}"
        if (
            store.read(key, "pt") is None
            or digest(store.path(key, ".pt")) != chosen["checkpoints"][str(seed)]
        ):
            raise ValueError("frozen selected checkpoint changed")


def evaluate(
    store: Artifacts,
    ledger: Store,
    phase: str,
    rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
    pairs: list[dict[str, np.ndarray]],
    chosen: dict[str, Any],
    cfg: dict[str, Any],
    thresholds: dict[str, Any],
    gen: Callable[..., Any],
    ev: Callable[..., Any],
    device: str,
) -> dict[str, Any]:
    verify_candidate(store, chosen)
    if len(pairs) != len(rows) * len(seeds) or len(seeds) != 3:
        raise ValueError("complete paired evaluation required")
    with gen(rows) as backend:
        for i, seed in enumerate(seeds):
            model = restore(store, MODEL_SEEDS[i], chosen["epoch"], cfg, device)
            for j, row in enumerate(rows):
                pair = pairs[i * len(rows) + j]
                for method in (*METHODS, "reference"):
                    key = f"{phase}/{seed}/{row['image_id']}/{method}"
                    if ledger.load(key, "generated") is not None:
                        continue
                    start = time.perf_counter()
                    try:
                        if method == "reference":
                            image, info = backend.generate(
                                row, noise_seed(phase, seed + 1000000, row), arms()[0]
                            )
                            mse, response_seconds = None, 0.0
                        else:
                            response_start = time.perf_counter()
                            if method == "learned":
                                with torch.no_grad():
                                    correction = (
                                        model(
                                            torch.from_numpy(inputs(pair))
                                            .unsqueeze(0)
                                            .to(device)
                                        )[0]
                                        .cpu()
                                        .numpy()
                                    )
                            else:
                                correction = {
                                    "unguided": np.zeros_like(pair["delta"]),
                                    "identity": pair["delta"],
                                    "scalar": chosen["alpha"] * pair["delta"],
                                    "oracle": pair["response"],
                                }[method]
                            response_seconds = time.perf_counter() - response_start
                            if not np.isfinite(correction).all():
                                raise AlgorithmFailure("nonfinite_response_prediction")
                            mse = float(
                                np.mean(
                                    (correction.astype(np.float64) - pair["response"])
                                    ** 2
                                )
                            )
                            image, info = backend.finish(
                                row, pair["unguided"] + correction
                            )
                        pair_info = json.loads(pair["metadata"].tobytes())
                        info.update(
                            valid=True,
                            mse=mse,
                            model_seed=MODEL_SEEDS[i],
                            base_seed=seed,
                            response_seconds=response_seconds,
                            render_seconds=time.perf_counter() - start,
                            pair_collection=pair_info,
                        )
                        ledger.generated(key, image, info)
                    except (AlgorithmFailure, ValueError) as exc:
                        if not isinstance(exc, AlgorithmFailure) and not str(
                            exc
                        ).startswith("nonfinite"):
                            raise
                        ledger.generated(
                            key,
                            None,
                            dict(
                                valid=False,
                                csr=0,
                                clip=0.0,
                                error=str(exc),
                                render_seconds=time.perf_counter() - start,
                                recoverable=False,
                            ),
                        )
            del model
    # Teacher/T5 have been released before loading independent evaluators.
    with ev() as evaluator:
        for seed in seeds:
            for row in rows:
                for method in (*METHODS, "reference"):
                    key = f"{phase}/{seed}/{row['image_id']}/{method}"
                    if ledger.load(key, "scored") is not None:
                        continue
                    generated = ledger.load(key, "generated")
                    if not generated["valid"]:
                        score, feature = dict(valid=False, csr=0, clip=0.0), None
                    else:
                        try:
                            with Image.open(ledger.path(key, ".png")) as image:
                                score, feature = evaluator.evaluate(
                                    np.asarray(image.convert("RGB")), row
                                )
                            if score["csr"] not in (0, 1):
                                raise ValueError("invalid detector CSR result")
                            if (
                                not np.isfinite(score["clip"])
                                or not np.isfinite(feature).all()
                            ):
                                raise AlgorithmFailure("nonfinite_evaluator_output")
                            score["valid"] = True
                        except AlgorithmFailure as exc:
                            score, feature = (
                                dict(valid=False, csr=0, clip=0.0, error=str(exc)),
                                None,
                            )
                    ledger.scored(key, score, feature)
    return summarize(ledger, phase, rows, seeds, thresholds)


def summarize(
    ledger: Store,
    phase: str,
    rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    reports: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        per_seed = []
        complete = True
        for i, seed in enumerate(seeds):

            def group(name: str) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
                values, features = [], []
                for row in rows:
                    key = f"{phase}/{seed}/{row['image_id']}/{name}"
                    score = ledger.load(key, "scored")
                    if score is None:
                        raise ValueError("missing scored image")
                    values.append(
                        dict(**score, generated=ledger.load(key, "generated"))
                    )
                    if score["valid"]:
                        features.append(ledger.feature(key))
                return values, features

            output, features = group(method)
            un, uf = group("unguided")
            ref, rf = group("reference")
            good = all(v["valid"] for v in output + un + ref)
            complete &= good
            csr = float(np.mean([v["csr"] for v in output]))
            cosine, base_cosine = (
                float(np.mean([v["clip"] for v in output])),
                float(np.mean([v["clip"] for v in un])),
            )
            good = good and base_cosine > 0
            complete &= good
            mse = (
                float(np.mean([v["generated"]["mse"] for v in output]))
                if good
                else None
            )
            excess = (
                kid(np.stack(features), np.stack(rf)) - kid(np.stack(uf), np.stack(rf))
                if good
                else None
            )

            def mean_generated(field: str) -> float:
                return float(np.mean([v["generated"].get(field, 0.0) for v in output]))

            def pair_metric(field: str) -> float:
                return float(
                    np.mean(
                        [
                            v["generated"].get("pair_collection", {}).get(field, 0.0)
                            for v in output
                        ]
                    )
                )

            def intervention_metric(field: str) -> float:
                measurements = [
                    step[field]
                    for v in output
                    for step in v["generated"]
                    .get("pair_collection", {})
                    .get("interventions", [])
                    if field in step
                ]
                return float(np.mean(measurements)) if measurements else 0.0

            per_seed.append(
                dict(
                    seed=seed,
                    model_seed=MODEL_SEEDS[i],
                    csr=csr,
                    target_detection_confidence=float(
                        np.mean(
                            [v.get("target_detection_confidence", 0.0) for v in output]
                        )
                    ),
                    target_detection_count=float(
                        np.mean([v.get("target_detection_count", 0) for v in output])
                    ),
                    response_seconds=mean_generated("response_seconds"),
                    continuation_decode_seconds=mean_generated(
                        "continuation_decode_seconds"
                    ),
                    forwards=mean_generated("forwards"),
                    backwards=mean_generated("backwards"),
                    peak_memory_bytes=mean_generated("peak_memory_bytes"),
                    pair_collection_seconds=pair_metric("pair_seconds"),
                    pair_forwards=pair_metric("forwards"),
                    pair_backwards=pair_metric("backwards"),
                    gradient_rms=intervention_metric("gradient_rms"),
                    update_rms=intervention_metric("update_rms"),
                    unguided_csr=float(np.mean([v["csr"] for v in un])),
                    clip=cosine,
                    unguided_clip=base_cosine,
                    mse=mse,
                    kid=kid(np.stack(features), np.stack(rf)) if good else None,
                    kid_excess=excess,
                    gain=csr - float(np.mean([v["csr"] for v in un])),
                    clip_ratio=cosine / base_cosine if base_cosine > 0 else None,
                    csr_wilson95=wilson(sum(v["csr"] for v in output), len(rows)),
                    failure_fraction=float(np.mean([not v["valid"] for v in output])),
                    paired_transitions={
                        a + b: sum(
                            str(u["csr"]) == a and str(v["csr"]) == b
                            for u, v in zip(un, output)
                        )
                        for a in ("0", "1")
                        for b in ("0", "1")
                    },
                    render_seconds=float(
                        np.mean(
                            [v["generated"].get("render_seconds", 0) for v in output]
                        )
                    ),
                )
            )

        def metric(key: str) -> dict[str, float | None]:
            return mean_std([r[key] for r in per_seed])

        reports[method] = dict(
            complete=complete,
            per_seed=per_seed,
            csr=metric("csr")["mean"],
            gain=metric("csr")["mean"] - metric("unguided_csr")["mean"],
            clip_ratio=metric("clip")["mean"] / metric("unguided_clip")["mean"]
            if metric("unguided_clip")["mean"] > 0
            else None,
            mse=metric("mse")["mean"] if complete else None,
            kid_excess=metric("kid_excess")["mean"] if complete else None,
            statistics={
                k: metric(k)
                for k in ("csr", "clip", "render_seconds", "failure_fraction")
            },
        )
        if complete:
            reports[method]["statistics"].update(
                {
                    k: metric(k)
                    for k in (
                        "mse",
                        "kid",
                        "kid_excess",
                        "gain",
                        "clip_ratio",
                        "target_detection_confidence",
                        "target_detection_count",
                        "response_seconds",
                        "continuation_decode_seconds",
                        "forwards",
                        "backwards",
                        "peak_memory_bytes",
                        "pair_collection_seconds",
                        "pair_forwards",
                        "pair_backwards",
                        "gradient_rms",
                        "update_rms",
                    )
                }
            )
    return dict(
        status=decision(reports, thresholds),
        phase=phase,
        methods=reports,
        calibration=thresholds,
        limitation="Oracle-state feasibility; no speedup or perceptual validity claim. Full per-image work/latency/gradient diagnostics in image commits and pair metadata.",
    )


def authorize(root: Path, approval: str, selection_sha: str) -> dict[str, Any]:
    """Fail before any confirmation data or model access."""
    if not approval or not selection_sha:
        raise PermissionError(
            "explicit fresh confirmation approval and reviewed selection SHA required"
        )
    if (
        not (root / "images/selection.json").is_file()
        or digest(root / "images/selection.json") != selection_sha
    ):
        raise PermissionError("reviewed selection missing or changed")
    value = json.loads((root / "images/selection.json").read_text())
    if value["status"] != "development_response_passed":
        raise PermissionError("development did not pass")
    return value


def write_report(root: Path, report: dict[str, Any]) -> None:
    _atomic_json(report, root / "report.json")
    from guidance_benchmark.core.io import _atomic_text

    lines = [
        "# E11 fixed-window response",
        "",
        "Status: " + report["status"],
        "",
        "Oracle-state teacher feasibility; no acceleration claim.",
        "",
        "| Method | Response MSE | CSR | CLIP ratio | KID excess |",
        "|---|---|---|---|---|",
    ]
    for name, row in report.get("methods", {}).items():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                str(row.get(k)) for k in ("mse", "csr", "clip_ratio", "kid_excess")
            )
            + " |"
        )
    _atomic_text("\n".join(lines) + "\n", root / "report.md")
