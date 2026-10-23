"""Frozen E12 boundaries; no heavyweight model constructors."""

from __future__ import annotations
import hashlib
import json
import math
import random
from collections.abc import Mapping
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
        student_lr=4e-6,
        fake_lr=2e-5,
        betas=[0.9, 0.999],
        cfg=4.5,
        h=0.01,
        gradient_clip=1.0,
        total_steps=900,
        teacher_steps=20,
        student_steps=4,
        precompute_batch=4,
        cache_shape=[120, 4096],
        cache_dtype="float16",
        free_space_gib=500,
        soft_stop_seconds=168300,
        order_seed=20261021,
        development_seeds=[9203, 9209, 9221],
        development_count=64,
        preflight_steps=5,
        placement_metrics=dict(
            confidence=0.30,
            iou_primary=0.30,
            iou_comparison=0.50,
            object_center="inclusive clipped box center in target",
        ),
        distribution_metrics=dict(
            fid="teacher-reference torchvision-Inception avgpool FP64 empirical Frechet; low-rank SVD",
            kid="frozen polynomial MMD; raw and calibrated excess",
            reference="registered independent-noise teacher",
            scope="descriptive; not real-image realism or canonical published FID",
        ),
    )
    if any(value.get(k) != v for k, v in fixed.items()):
        raise ValueError("registered E12 configuration changed")
    if set(value["input_sha256"]) != {
        "data/coco2017-prompts/train_prompt.jsonl",
        "data/e11-pixart-prompts/development.jsonl",
    }:
        raise ValueError("unregistered data boundary")
    return value


def allocation_resources(action: str) -> dict[str, Any]:
    """Keep allocated RAM separate from the two-core numerical worker budget."""
    if action not in ("prepare", "controls", "train", "aggregate", "presentation"):
        raise ValueError("unregistered E12 allocation action")
    gpu = action in ("prepare", "controls", "train")
    return dict(
        cores=8 if gpu else 2,
        gpus=1 if gpu else 0,
        gpu_memory="48G" if gpu else None,
        mem_per_core="8G",
        host_memory_gib=64 if gpu else 16,
        walltime_hours=48 if gpu else 1,
        worker_cores=2,
    )


def validate_allocation(action: str, environment: Mapping[str, str]) -> dict[str, Any]:
    resources = allocation_resources(action)
    if not environment.get("JOB_ID") or environment.get("NSLOTS") != str(
        resources["cores"]
    ):
        raise PermissionError(
            f"E12 {action} requires approved SCC allocation with exactly{resources['cores']}cores"
        )
    return resources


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
    if row.get("scope") == "E12-qualitative-demo":
        expected = f"A {category} on the left, leaving room for text."
        if row.get("spatial_prompt") != expected:
            raise ValueError("fixed demo prompt changed")
        return dict(row, prompt=expected)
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
        Path("scripts/active/run_e12_report_scc.sh"),
        Path("scripts/active/run_e12_presentation_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
        Path("src/guidance_benchmark/core/cpu_budget.py"),
        Path("src/guidance_benchmark/core/io.py"),
        *Path("src/guidance_benchmark/pixart/layout").glob("*.py"),
        *Path("src/guidance_benchmark/pixart/response").glob("*.py"),
        Path("experiments/E10-pixart-layout-headroom/confirmation-summary.json"),
        Path("experiments/E10-pixart-layout-headroom/detector-label-map.json"),
        *Path("src/guidance_benchmark/pixart").glob("*.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths) if p.exists()}


def check_predecessors(root: Path, identifiers: str | None, continuation: bool) -> None:
    """SGE hold_jid orders jobs but does not propagate predecessor exit status."""
    if not identifiers:
        return
    for job in identifiers.split(":"):
        if not job.isdecimal():
            raise ValueError("invalid predecessor job identifier")
        path = root / "jobs" / (job + ".json")
        if not path.exists():
            raise ValueError("predecessor has no committed application outcome")
        record = json.loads(path.read_text())
        if record.get("job_id") != job or record.get("status") not in (
            ("completed", "resume_ready") if continuation else ("completed",)
        ):
            raise ValueError("predecessor failed or requires additional recovery")


def demo_rows(development: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(
            row,
            scope="E12-qualitative-demo",
            prompt=f"A photo of a {row['category']}.",
            spatial_prompt=f"A {row['category']} on the left, leaving room for text.",
            box_xyxy_512=[16.0, 128.0, 240.0, 432.0],
        )
        for row in development[:3]
    ]
