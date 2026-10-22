"""Preregistered E11 constants and leakage-free array boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from guidance_benchmark.pixart.layout.metrics import mean_std, passes

UNIT = Path("experiments/E11-pixart-window-response")
TRAIN_SEEDS = (9101, 9109, 9127)
DEV_SEEDS = (9203, 9209, 9221)
CONF_SEEDS = (9301, 9311, 9319)
MODEL_SEEDS = (9403, 9413, 9419)
METHODS = ("unguided", "identity", "scalar", "learned", "oracle")


def config() -> dict[str, Any]:
    return dict(
        unit="E11",
        channels=32,
        blocks=6,
        epochs=30,
        batch=32,
        lr=2e-4,
        weight_decay=0.01,
        clip=1.0,
        train_seeds=list(TRAIN_SEEDS),
        dev_seeds=list(DEV_SEEDS),
        confirmation_seeds=list(CONF_SEEDS),
        model_seeds=list(MODEL_SEEDS),
        window=[674, 629, 584, 539, 494],
        endpoint=449,
        eta=0.06,
        counts=dict(train=512, development=64, confirmation=128),
        exclude=512,
        ddof=1,
    )


def noise_seed(phase: str, seed: int, row: dict[str, Any]) -> int:
    value = f"E11|{phase}|{seed}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def calibration() -> dict[str, Any]:
    return json.loads(
        Path(
            "experiments/E10-pixart-layout-headroom/confirmation-summary.json"
        ).read_text()
    )["calibration"]


def inputs(pair: dict[str, np.ndarray]) -> np.ndarray:
    """Only two pre-window quantities can reach the response model."""
    state, delta = pair["state"], pair["delta"]
    if state.ndim != 3 or state.shape[0] != 4 or delta.shape != state.shape:
        raise ValueError("matching four-channel state/delta required")
    if not np.isfinite([state, delta]).all():
        raise ValueError("nonfinite response input")
    return np.concatenate((state, delta), axis=0).astype(np.float32)


def scalar_fit(pairs: list[dict[str, np.ndarray]]) -> float:
    if not pairs:
        raise ValueError("empty training pairs")
    numerator = denominator = 0.0
    for pair in pairs:
        d, r = pair["delta"].astype(np.float64), pair["response"].astype(np.float64)
        if d.shape != r.shape or not np.isfinite([d, r]).all():
            raise ValueError("invalid scalar training pair")
        numerator += float((d * r).sum())
        denominator += float((d * d).sum())
    return numerator / denominator if denominator else 0.0


def select_epoch(histories: list[list[dict[str, Any]]]) -> int:
    if len(histories) != 3 or not histories[0]:
        raise ValueError("three complete histories required")
    epochs = [r["epoch"] for r in histories[0]]
    if any([r["epoch"] for r in h] != epochs for h in histories):
        raise ValueError("mismatched epoch histories")
    scores = [
        mean_std([h[i]["dev_mse"] for h in histories])["mean"]
        for i in range(len(epochs))
    ]
    return epochs[min(range(len(epochs)), key=lambda i: (scores[i], epochs[i]))]


def decision(rows: dict[str, dict[str, Any]], thresholds: dict[str, Any]) -> str:
    if set(rows) != set(METHODS) or any(not r["complete"] for r in rows.values()):
        return "incomplete"
    if not passes(rows["oracle"], thresholds):
        return "fresh_policy_headroom_failed"
    learned, scalar = rows["learned"], rows["scalar"]
    good = (
        passes(learned, thresholds)
        and learned["mse"] < scalar["mse"]
        and learned["csr"] > scalar["csr"]
    )
    return "development_response_passed" if good else "development_response_failed"
