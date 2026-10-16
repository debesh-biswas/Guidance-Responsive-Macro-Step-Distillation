"""Estimate E9 from saved E8 timings only; no dataset/model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def estimate() -> dict[str, Any]:
    source = Path("reports/e8-mnist-capacity-teacher.json")
    report = json.loads(source.read_text())
    manifest = json.loads(
        Path("experiments/E8-mnist-capacity-teacher/result-manifest.json").read_text()
    )
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != manifest["artifact_sha256"][str(source)]
    ):
        raise ValueError("parent report hash mismatch")
    train_total = sum(
        row["training_seconds"]
        for history in report["training"].values()
        for row in history["history"]
    )
    extension = {
        family: sum(row["training_seconds"] for row in history["history"][-20:])
        / 20
        * 50
        for family, history in report["training"].items()
    }
    sampling = sum(
        arm["aggregate"]["sampling_seconds"]["mean"] * len(arm["seeds"])
        for family in report["development"].values()
        for arm in family["unguided"]
    )
    # Includes validation/checkpoint I/O/evaluation and setup; deliberately conservative.
    overhead = max(0, manifest["scheduler_seconds"] - train_total)
    unit_count = sum(
        len(arm["seeds"])
        for family in report["development"].values()
        for arm in family["unguided"]
    )
    overhead_per_unit = max(0, overhead - sampling) / unit_count
    guidance = sum(
        12
        * len(family["unguided"][-1]["seeds"])
        * (
            max(
                arm["aggregate"]["sampling_seconds"]["mean"]
                for arm in family["unguided"]
            )
            + overhead_per_unit
        )
        for family in report["development"].values()
    )
    return {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "parent_gpu": manifest["gpu"],
        "parent_job": manifest["job_id"],
        "additional_training_seconds": extension,
        "unguided_planning_gpu_hours": (sum(extension.values()) + overhead * 2 / 3)
        * 1.25
        / 3600,
        "conditional_guidance_planning_gpu_hours": (
            sum(extension.values()) + overhead * 2 / 3 + guidance * 1.5
        )
        * 1.25
        / 3600,
        "requested_hours": 12,
        "limitations": "V100 reference; margins heuristic, not bounds. Guidance cost unmeasured. Queue delay excluded. No confirmation.",
    }


def main() -> None:
    from guidance_benchmark.core.historical import reject_closed_run

    argparse.ArgumentParser(description=__doc__).parse_args()
    reject_closed_run("exp/E9-final")
    target = Path("experiments/E9-mnist-150-epochs/compute-estimate.json")
    target.write_text(json.dumps(estimate(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
