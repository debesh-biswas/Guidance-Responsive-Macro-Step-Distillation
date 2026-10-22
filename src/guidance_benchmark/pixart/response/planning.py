"""Fixed-count E11 budget from saved E10 timings, with explicit assumptions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from guidance_benchmark.pixart.annotations import digest


def budget() -> dict[str, Any]:
    source = Path("experiments/E10-pixart-layout-headroom/confirmation-summary.json")
    saved = json.loads(source.read_text())["confirmation"]["selected"]
    guided = saved["statistics"]["end_to_end_seconds"]["mean"]
    # Conservative planning bound: unguided <= guided is an assumption, not measurement.
    train_pairs, dev_pairs, confirm_pairs = 512 * 3, 64 * 3, 128 * 3
    collection = 2 * (train_pairs + dev_pairs) * guided / 3600
    evaluation = dev_pairs * 6 * guided / 3600
    confirmation = (2 * confirm_pairs + 6 * confirm_pairs) * guided / 3600
    return dict(
        source=str(source),
        source_sha256=digest(source),
        measured_guided_seconds=guided,
        unguided_cost_assumption="bound by saved guided full trajectory time",
        train_pairs=train_pairs,
        development_pairs=dev_pairs,
        confirmation_pairs=confirm_pairs,
        development_images=dev_pairs * 6,
        confirmation_images=confirm_pairs * 6,
        training_epochs=30,
        training_seeds=3,
        training_gpu_hours_allowance_assumed=1.5,
        development_collection_gpu_hours_assumed=collection,
        development_render_gpu_hours_assumed=evaluation,
        overhead_factor_assumed=2,
        development_gpu_hours_assumed=2 * (collection + evaluation + 1.5),
        confirmation_gpu_hours_assumed=2 * confirmation,
        gpu="L40S timing reference; other >=48GB cards unmeasured",
        walltime_hours_requested=12,
        not_measured=[
            "E11 training throughput",
            "T5 startup and checkpoint I/O",
            "CUDA fit/restart",
        ],
        note="No formal run executed. CPU synthetic smoke is not a GPU benchmark.",
    )
