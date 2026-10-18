"""Regenerate M2's schedule account from pinned code/config, without model calls."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from guidance_benchmark.pixart.adapter import schedule
from guidance_benchmark.pixart.annotations import digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/M2-pixart-gad-setup/timesteps.json"),
    )
    args = parser.parse_args()
    from diffusers import DPMSolverMultistepScheduler

    cfg = Path("configs/pixart/teacher-scheduler-reference.json")
    scheduler = DPMSolverMultistepScheduler.from_config(json.loads(cfg.read_text()))
    record = schedule()
    for count in (20, 4):
        scheduler.set_timesteps(count)
        record[f"model_card_dpm{count}"] = scheduler.timesteps.tolist()
    record["sources"] = dict(
        upstream_sha256=digest(Path("third_party/GAD/train_gad_distillation.py")),
        scheduler_config_sha256=digest(cfg),
        diffusers_dpm_scheduler_sha256=digest(
            Path(inspect.getfile(DPMSolverMultistepScheduler))
        ),
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
