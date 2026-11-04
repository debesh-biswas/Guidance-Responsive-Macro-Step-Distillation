"""Measured engineering admission against the effective execution window."""

from __future__ import annotations
import math
from typing import Any


def memory_peak(training: int, render: int, visible: int) -> int:
    peak = max(training, render)
    if peak + 2 * 1024**3 > visible:
        raise ValueError("insufficient measured GPU headroom")
    return peak


def project_budget(measured: dict[str, float], cfg: dict[str, Any]) -> dict[str, Any]:
    if any(not math.isfinite(v) or v < 0 for v in measured.values()):
        raise ValueError("finite measured phase times required")
    n = cfg["train_rows"]
    steps = math.ceil(n / cfg["fine_accumulation"])
    phases = dict(
        warm=cfg["warm_epochs"]
        * math.ceil(n / cfg["warm_batch"])
        * measured["warm_batch_seconds"],
        joint=steps * measured["joint_step_seconds"],
        mse_control=steps * measured["mse_step_seconds"],
        oracle_targets=n * measured["oracle_seconds"],
        calibration=measured["calibration_seconds"],
        render_score=3 * cfg["development_rows"] * measured["render_score_seconds"],
        report_reserve=60.0,
    )
    projected = math.ceil(measured["elapsed_seconds"] + 1.5 * sum(phases.values()))
    window = (
        min(cfg["walltime_seconds"], cfg["soft_stop_seconds"])
        - cfg["finishing_reserve_seconds"]
    )
    if projected > window:
        raise ValueError(
            f"measured budget {projected}s exceeds effective soft-stop window {window}s"
        )
    return dict(
        projected_wallclock_seconds=projected,
        effective_window_seconds=window,
        fine_optimizer_steps_per_arm=steps,
        phases_seconds=phases,
        safety_multiplier=1.5,
    )
