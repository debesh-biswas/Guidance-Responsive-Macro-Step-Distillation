"""Frozen E12 boundaries; no heavyweight model constructors."""

from __future__ import annotations
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any
from guidance_benchmark.pixart.annotations import digest

UNIT = Path("experiments/E12-pixart-student-baselines")
ROOT = Path("results/E12-pixart-student-baselines")


def config() -> dict[str, Any]:
    value = json.loads((UNIT / "config.json").read_text())
    fixed = dict(
        unit="E12",
        iterations=2000,
        batch=64,
        seeds=[9601, 9613, 9623],
        arms=["tdm", "gad"],
        training_rows=128000,
        checkpoint_interval=125,
        parameter_count=610856096,
    )
    if any(value.get(k) != v for k, v in fixed.items()):
        raise ValueError("registered E12 configuration changed")
    return value


def ordered_rows(
    rows: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    if not 0 < count <= len(rows):
        raise ValueError("insufficient train-only rows")
    return random.Random(seed).sample(rows, count)


def spatial_row(row: dict[str, Any]) -> dict[str, Any]:
    box = row["box_xyxy_512"]
    if (
        len(box) != 4
        or not all(math.isfinite(v) and 0 <= v <= 512 for v in box)
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError("invalid target box")
    h = min(2, int(3 * (box[0] + box[2]) / 1024))
    v = min(2, int(3 * (box[1] + box[3]) / 1024))
    category = row["category"]
    if not category or category.casefold() not in row["prompt"].casefold():
        raise ValueError("category absent from original caption")
    return dict(
        row,
        prompt=row["prompt"]
        + f" Place the {category} in the {('top', 'middle', 'bottom')[v]} {('left', 'center', 'right')[h]} region of the image.",
    )


def step_seed(seed: int, step: int) -> int:
    return (
        int.from_bytes(
            hashlib.sha256(f"E12|{seed}|{step}".encode()).digest()[:8], "big"
        )
        % 2**63
    )


def dependency_ready(outcome: dict[str, Any] | None, verified: bool) -> str:
    if not outcome or not verified:
        raise ValueError("predecessor artifact missing or unverified")
    if outcome.get("status") == "completed":
        return "completed"
    if outcome.get("status") == "resume_ready":
        return "resume"
    raise ValueError("predecessor did not complete or checkpoint gracefully")


def sources() -> dict[str, str]:
    paths = [
        *Path(__file__).parent.glob("*.py"),
        UNIT / "spec.md",
        UNIT / "config.json",
        Path("scripts/active/run_e12_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
        Path("src/guidance_benchmark/core/cpu_budget.py"),
        Path("src/guidance_benchmark/core/io.py"),
        *Path("src/guidance_benchmark/pixart/layout").glob("*.py"),
        *Path("src/guidance_benchmark/pixart").glob("*.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths) if p.exists()}
