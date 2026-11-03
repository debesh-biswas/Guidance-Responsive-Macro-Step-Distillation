"""Generate the E14 GPU budget from measured E13 pilot and E12 teacher timings."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PILOT = Path("results/E13-student-response-pilot/attempt-3/report.json")
TEACHER = Path("experiments/E12-pixart-student-baselines/final-report/teacher-report.json")
CONFIG = Path("experiments/E14-student-response-training/config.json")
SAFETY = 1.5  # covers GAD/evaluator loading and live first-nudge overhead


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budget(pilot: dict[str, Any], teacher: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    t = pilot["timing"]
    pairs = cfg["train_rows"] + cfg["development_rows"]
    per_pair = t["collection_seconds"] / pilot["pair_count"]
    # Pilot: 2 epochs over 8 train pairs; per sample-epoch cost is an upper bound.
    per_sample_epoch = t["uninterrupted_training_seconds"] / (2 * pilot["train_count"])
    per_image = t["render_seconds"] / len(pilot["images"])
    teacher_image = sum(
        teacher["methods"][m]["statistics"]["generation_seconds_mean"]["mean"]
        for m in cfg["teacher_methods"]
    )
    evaluation = max(
        r["timing"]["evaluation_seconds"]["remaining_mean"]
        for r in teacher["methods"]["original"]["per_seed"]
    )
    dev = cfg["development_rows"]
    images = dev * (len(cfg["student_methods"]) + len(cfg["teacher_methods"]))
    phases = dict(
        setup=t["model_setup_seconds"],
        teacher_references=dev * teacher_image,
        pairs=pairs * per_pair,
        training=cfg["train_rows"] * cfg["epochs"] * per_sample_epoch,
        methods=dev * len(cfg["student_methods"]) * per_image,
        evaluation=images * evaluation,
    )
    expected = sum(phases.values())
    jobs = len(cfg["replicates"])
    return dict(
        status="generated_budget_requires_user_approval",
        basis=dict(
            per_pair_seconds=per_pair,
            per_sample_epoch_seconds=per_sample_epoch,
            per_student_image_seconds=per_image,
            teacher_seconds_per_row=teacher_image,
            evaluation_seconds_per_image=evaluation,
            pilot_peak_allocated_bytes=pilot["peak_allocated"],
        ),
        per_replicate_expected_seconds=phases,
        per_replicate_expected_minutes=expected / 60,
        per_replicate_with_safety_minutes=expected * SAFETY / 60,
        expected_total_gpu_hours=jobs * expected / 3600,
        request=dict(
            jobs=jobs,
            gpus_per_job=1,
            nominal_gpu_memory_gb=48,
            gpu_type="A40|A100|L40S|H200",
            cpu_slots=8,
            worker_cores=4,
            host_memory_gib=64,
            walltime_seconds=cfg["walltime_seconds"],
        ),
        ceiling_gpu_hours=jobs * cfg["walltime_seconds"] / 3600,
        safety_factor=SAFETY,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/E14-student-response-training/budget.json"))
    args = parser.parse_args()
    value = budget(json.loads(PILOT.read_text()), json.loads(TEACHER.read_text()), json.loads(CONFIG.read_text()))
    value["sources"] = {str(p): sha(p) for p in (PILOT, TEACHER, CONFIG)}
    args.output.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({k: value[k] for k in ("per_replicate_expected_minutes", "per_replicate_with_safety_minutes", "expected_total_gpu_hours", "ceiling_gpu_hours")}))


if __name__ == "__main__":
    main()
