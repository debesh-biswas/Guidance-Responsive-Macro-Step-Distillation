"""Provider-neutral, resumable E10 phases; confirmation is closed by default."""

from __future__ import annotations

import hashlib
import io
import json

from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

import numpy as np
from PIL import Image, ImageOps

from guidance_benchmark.pixart.layout import metrics
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.protocol import Arm, arms, noise_seed
from guidance_benchmark.pixart.layout.storage import Store


class Generator(Protocol):
    def generate(
        self, row: dict[str, Any], seed: int, arm: Arm
    ) -> tuple[np.ndarray, dict[str, Any]]: ...


class Evaluator(Protocol):
    def evaluate(
        self, image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]: ...


@dataclass(frozen=True)
class Phase:
    name: str
    rows: list[dict[str, Any]]
    seeds: tuple[int, ...]
    candidates: tuple[Arm, ...]


def key(phase: str, arm: str, seed: int, index: int) -> str:
    return f"{phase}/{arm}/{seed}/{index:04d}"


def jobs(phase: Phase) -> list[tuple[str, dict[str, Any], int, Arm, bool]]:
    result = []
    unguided = arms()[0]
    for seed in phase.seeds:
        for i, row in enumerate(phase.rows):
            for arm in phase.candidates:
                result.append(
                    (
                        key(phase.name, arm.name, seed, i),
                        row,
                        noise_seed(phase.name, seed, row),
                        arm,
                        False,
                    )
                )
            result.append(
                (
                    key(phase.name, "reference", seed, i),
                    row,
                    noise_seed(phase.name, seed + 1000000, row),
                    unguided,
                    True,
                )
            )
    return result


def generate_phase(
    store: Store,
    phase: Phase,
    factory: Callable[[list[dict[str, Any]]], AbstractContextManager[Generator]],
) -> None:
    todo = [item for item in jobs(phase) if store.load(item[0], "generated") is None]
    if not todo:
        return
    with factory(phase.rows) as backend:
        for unit, row, seed, arm, reference in todo:
            started = datetime.now(timezone.utc).isoformat()
            try:
                image, record = backend.generate(row, seed, arm)
                record.update(
                    valid=True,
                    row=row,
                    seed=seed,
                    arm=arm.record(),
                    reference=reference,
                )
            except AlgorithmFailure as exc:
                image = None
                record = dict(
                    valid=False,
                    error=str(exc),
                    row=row,
                    seed=seed,
                    arm=arm.record(),
                    reference=reference,
                )
            record.update(
                start_utc=started,
                end_utc=datetime.now(timezone.utc).isoformat(),
                fingerprint_sha256=hashlib.sha256(
                    json.dumps(store.fingerprint, sort_keys=True).encode()
                ).hexdigest(),
            )
            store.generated(unit, image, record)


def score_phase(
    store: Store, phase: Phase, factory: Callable[[], AbstractContextManager[Evaluator]]
) -> None:
    todo = []
    for item in jobs(phase):
        if store.load(item[0], "generated") is None:
            raise ValueError("incomplete generation; cannot score/select")
        if store.load(item[0], "scored") is None:
            todo.append(item)
    if not todo:
        return
    with factory() as evaluator:
        for unit, row, seed, arm, reference in todo:
            generation = store.load(unit, "generated")
            if not generation["valid"]:
                store.scored(
                    unit,
                    dict(valid=False, csr=0, clip=0.0, error=generation["error"]),
                    None,
                )
                continue
            with Image.open(store.path(unit, ".png")) as image:
                image = np.array(image.convert("RGB"))
            score, feature = evaluator.evaluate(image, row)
            if (
                feature.shape != (2048,)
                or not np.isfinite(feature).all()
                or not np.isfinite(score["clip"])
                or score["csr"] not in (0, 1)
            ):
                raise ValueError("evaluator returned invalid features/scores")
            score.update(
                valid=True, token_invalid=bool(generation.get("token_invalid", False))
            )
            if arm.family != "unguided" and score["token_invalid"]:
                score["csr"] = 0
            if phase.name == "calibration" and not reference:
                reflected = dict(
                    row,
                    box_xyxy_512=[
                        512 - row["box_xyxy_512"][2],
                        row["box_xyxy_512"][1],
                        512 - row["box_xyxy_512"][0],
                        row["box_xyxy_512"][3],
                    ],
                )
                score["mirror_csr"] = evaluator.evaluate(
                    np.array(ImageOps.mirror(Image.fromarray(image))), reflected
                )[0]["csr"]
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, format="JPEG", quality=95)
                buffer.seek(0)
                with Image.open(buffer) as jpeg:
                    score["jpeg_csr"] = evaluator.evaluate(
                        np.array(jpeg.convert("RGB")), row
                    )[0]["csr"]
            store.scored(unit, score, feature)


def read_scores(
    store: Store, phase: Phase, arm: str, seed: int
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    scores = []
    features = []
    for i in range(len(phase.rows)):
        unit = key(phase.name, arm, seed, i)
        score = store.load(unit, "scored")
        if score is None:
            raise ValueError("incomplete scores; selection prohibited")
        scores.append(score)
        if score["valid"]:
            features.append(store.feature(unit))
    return scores, np.stack(features) if len(features) == len(scores) else None


def calibration_record(store: Store, phase: Phase) -> dict[str, Any]:
    old = store.frozen("calibration")
    if old is not None:
        return old
    groups = []
    features = []
    for seed in phase.seeds:
        main, x = read_scores(store, phase, "unguided", seed)
        _, y = read_scores(store, phase, "reference", seed)
        if x is None or y is None:
            raise ValueError("calibration image failure")
        groups.append(main)
        features.append(np.concatenate((x, y)))
    result = metrics.calibrate(groups, features)
    store.freeze("calibration", result)
    return result


def measure(store: Store, phase: Phase) -> list[dict[str, Any]]:
    results = []
    for arm in phase.candidates:
        per_seed = []
        complete = True
        latencies = []
        backwards = []
        for seed in phase.seeds:
            current, x = read_scores(store, phase, arm.name, seed)
            baseline, u = read_scores(store, phase, "unguided", seed)
            _, reference = read_scores(store, phase, "reference", seed)
            csr = float(np.mean([r["csr"] for r in current]))
            base_csr = float(np.mean([r["csr"] for r in baseline]))
            clip = float(np.mean([r["clip"] for r in current]))
            base_clip = float(np.mean([r["clip"] for r in baseline]))
            valid = (
                x is not None
                and u is not None
                and reference is not None
                and base_clip > 0
            )
            complete &= valid
            current_kid = metrics.kid(x, reference) if valid else None
            base_kid = metrics.kid(u, reference) if valid else None
            difference = current_kid - base_kid if valid else None
            per_seed.append(
                dict(
                    seed=seed,
                    csr=csr,
                    unguided_csr=base_csr,
                    gain=csr - base_csr,
                    clip=clip,
                    unguided_clip=base_clip,
                    clip_ratio=clip / base_clip if base_clip > 0 else None,
                    kid=current_kid,
                    unguided_kid=base_kid,
                    kid_excess=difference,
                    csr_wilson95=metrics.wilson(
                        sum(r["csr"] for r in current), len(current)
                    ),
                    token_invalid_fraction=float(
                        np.mean([r.get("token_invalid", False) for r in current])
                    ),
                    paired_transitions={
                        f"{a}{b}": sum(
                            r["csr"] == int(a) and s["csr"] == int(b)
                            for r, s in zip(baseline, current)
                        )
                        for a, b in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1"))
                    },
                )
            )
            for i in range(len(phase.rows)):
                record = store.load(key(phase.name, arm.name, seed, i), "generated")
                latencies.append(record.get("end_to_end_seconds", float("inf")))
                backwards.append(record.get("backwards", len(arm.times)))
            per_seed[-1]["algorithm_failure_fraction"] = float(
                np.mean([not r["valid"] for r in current])
            )
            diagnostic_fields = (
                "target_detection_confidence",
                "target_detection_count",
            )
            for field in diagnostic_fields:
                per_seed[-1][field] = float(
                    np.mean([r.get(field, 0.0) for r in current])
                )
            changes = []
            generation_stats = []
            for i in range(len(phase.rows)):
                unit = key(phase.name, arm.name, seed, i)
                baseline_unit = key(phase.name, "unguided", seed, i)
                gen = store.load(unit, "generated")
                generation_stats.append(gen)
                if (
                    gen["valid"]
                    and store.path(unit, ".latent.npz").exists()
                    and store.path(baseline_unit, ".latent.npz").exists()
                ):
                    with (
                        np.load(
                            store.path(unit, ".latent.npz"), allow_pickle=False
                        ) as a,
                        np.load(
                            store.path(baseline_unit, ".latent.npz"), allow_pickle=False
                        ) as b,
                    ):
                        changes.append(
                            float(
                                np.sqrt(
                                    np.mean(
                                        (a["latent"].astype(np.float64) - b["latent"])
                                        ** 2
                                    )
                                )
                            )
                        )
            per_seed[-1]["endpoint_change_rms"] = (
                float(np.mean(changes)) if len(changes) == len(phase.rows) else None
            )
            for field in (
                "end_to_end_seconds",
                "denoise_seconds",
                "forwards",
                "backwards",
                "peak_memory_bytes",
                "cumulative_update_rms",
            ):
                values = [g.get(field) for g in generation_stats]
                per_seed[-1][field] = (
                    float(np.mean(values))
                    if all(v is not None for v in values)
                    else None
                )
            steps = [v for g in generation_stats for v in g.get("interventions", [])]
            per_seed[-1]["zero_gradient_fraction"] = (
                float(np.mean([v["zero_gradient"] for v in steps])) if steps else None
            )
            for field in ("attention_before", "attention_after", "update_rms"):
                values = [v.get(field) for v in steps]
                per_seed[-1][field] = (
                    float(np.mean(values))
                    if values and all(v is not None for v in values)
                    else None
                )
            per_seed[-1]["token_invalid_by_class"] = {
                str(category): float(
                    np.mean(
                        [
                            r.get("token_invalid", False)
                            for r, p in zip(current, phase.rows)
                            if p["category_id"] == category
                        ]
                    )
                )
                for category in sorted({p["category_id"] for p in phase.rows})
            }
        row = dict(
            name=arm.name,
            family=arm.family,
            interval=arm.interval,
            strength=arm.strength,
            complete=bool(complete),
            per_seed=per_seed,
        )
        for field in ("csr", "gain", "clip", "unguided_clip"):
            row[field] = float(np.mean([r[field] for r in per_seed]))
        row["clip_ratio"] = (
            row["clip"] / row["unguided_clip"] if row["unguided_clip"] > 0 else None
        )
        row["kid_excess"] = (
            float(np.mean([r["kid_excess"] for r in per_seed])) if complete else None
        )
        row["backwards"] = float(np.mean(backwards))
        row["latency"] = (
            float(np.mean(latencies)) if all(np.isfinite(latencies)) else None
        )
        row["statistics"] = {
            field: metrics.mean_std([r[field] for r in per_seed])
            if all(r[field] is not None for r in per_seed)
            else None
            for field in (
                "csr",
                "gain",
                "clip",
                "clip_ratio",
                "kid",
                "unguided_kid",
                "kid_excess",
                "token_invalid_fraction",
                "algorithm_failure_fraction",
                "target_detection_confidence",
                "target_detection_count",
                "endpoint_change_rms",
                "end_to_end_seconds",
                "denoise_seconds",
                "forwards",
                "backwards",
                "peak_memory_bytes",
                "cumulative_update_rms",
                "zero_gradient_fraction",
                "attention_before",
                "attention_after",
                "update_rms",
            )
        }
        results.append(row)
    return results


def development(
    store: Store,
    calibration: Phase,
    selection: Phase,
    generator: Callable,
    evaluator: Callable,
) -> dict[str, Any]:
    old = store.frozen("selection")
    if old is not None:
        for phase in (calibration, selection):
            audit(store, phase)
        return old
    generate_phase(store, calibration, generator)
    score_phase(store, calibration, evaluator)
    calibrated = calibration_record(store, calibration)
    if calibrated["status"] != "completed":
        return dict(status=calibrated["status"], selected=None)
    generate_phase(store, selection, generator)
    score_phase(store, selection, evaluator)
    rows = measure(store, selection)
    chosen = metrics.select(rows, calibrated)
    result = dict(
        status=metrics.outcome(chosen, False),
        selected=chosen,
        grid=rows,
        calibration_sha=hashlib.sha256(
            json.dumps(calibrated, sort_keys=True).encode()
        ).hexdigest(),
        fingerprint=store.fingerprint,
        calibration=calibrated,
    )
    store.freeze("selection", result)
    return result


def confirmation(
    store: Store,
    approval_ref: str,
    selection_sha: str,
    loader: Callable[[], Phase],
    generator: Callable,
    evaluator: Callable,
) -> dict[str, Any]:
    from guidance_benchmark.pixart.annotations import digest

    if not approval_ref.strip() or not selection_sha:
        raise PermissionError(
            "explicit confirmation approval and reviewed selection SHA required"
        )
    selected = store.frozen("selection")
    calibrated = store.frozen("calibration")
    if (
        not selected
        or selected["status"] != "awaiting_confirmation_approval"
        or selected["selected"] is None
        or calibrated is None
    ):
        raise PermissionError(
            "no passing frozen selection; confirmation remains closed"
        )
    if digest(store.root / "selection.json") != selection_sha:
        raise ValueError("reviewed selection SHA mismatch")
    old = store.frozen("confirmation")
    store.freeze(
        "confirmation-authorization",
        dict(approval_ref=approval_ref, selection_sha256=selection_sha),
    )
    phase = loader()  # Only now may the confirmation file be opened.
    expected = {"unguided", selected["selected"]["name"]}
    if phase.name != "confirmation" or {a.name for a in phase.candidates} != expected:
        raise ValueError("confirmation phase differs from frozen selection")
    if old is not None:
        audit(store, phase)
        return old
    generate_phase(store, phase, generator)
    score_phase(store, phase, evaluator)
    rows = measure(store, phase)
    row = next(r for r in rows if r["name"] == selected["selected"]["name"])
    passed = metrics.passes(row, calibrated)
    result = dict(
        status=metrics.outcome(row, True, passed),
        selected=row,
        confirmation_pass=passed,
        reason=None if passed else "confirmation_failed",
        grid=rows,
        approval_ref=approval_ref,
    )
    store.freeze("confirmation", result)
    return result


def audit(store: Store, phase: Phase) -> None:
    """Validate every committed dependency even when reusing a frozen decision."""
    for unit, *_ in jobs(phase):
        if store.load(unit, "scored") is None:
            raise ValueError("frozen decision has incomplete dependencies")
