"""Regenerate the registered count/throughput budget without model execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.protocol import arms


def budget() -> dict[str, Any]:
    source = Path("experiments/M2-pixart-gad-setup/planning.json")
    planning = json.loads(source.read_text())
    # Use M2's generated timing key, never a retyped measured constant.
    seconds = planning["latency"]["teacher"]["mean_seconds"]
    candidates = arms()
    singles = sum(a.family == "single" for a in candidates)
    windows = sum(a.family == "window" for a in candidates)
    calibration = 32 * 3 * 2
    selection = 64 * 3 * len(candidates)
    reference = 64 * 3
    confirmation = 128 * 3 * 3
    images = calibration + selection + reference + confirmation
    backwards = 64 * 3 * sum(len(a.times) for a in candidates) + 128 * 3 * 5
    base = images * seconds / 3600
    extra = backwards * 3 * (seconds / 40) / 3600
    return dict(
        status="REGISTERED_USER_APPROVED",
        m2_source_sha256=digest(source),
        teacher_seconds_per_image=seconds,
        seeds_per_phase=3,
        calibration_prompts=32,
        selection_prompts=64,
        confirmation_prompts=128,
        single_settings=singles,
        window_settings=windows,
        window_steps=5,
        calibration_images=calibration,
        selection_images=selection,
        selection_reference_images=reference,
        max_confirmation_images=confirmation,
        max_teacher_images=images,
        max_guidance_backward_calls=backwards,
        base_teacher_gpu_hours=base,
        extra_forward_equivalent_per_guidance_call_assumption=3,
        guidance_extra_gpu_hours_assumed=extra,
        overhead_safety_factor_assumption=2,
        with_factor_two_gpu_hours_assumed=2 * (base + extra),
    )


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    _atomic_json(budget(), Path("experiments/E10-pixart-layout-headroom/budget.json"))


if __name__ == "__main__":
    main()
