"""Resolve relocated source files for fresh synthetic runs; historical pins are never substituted."""

from __future__ import annotations

from pathlib import Path


MODULE_PATHS = {
    "teacher": "disk/teacher.py",
    "mnist": "legacy/mnist/mnist.py",
    "response": "disk/response.py",
    "cli": "disk/cli.py",
    "cpu_budget": "core/cpu_budget.py",
    "analysis": "disk/analysis.py",
    "capacity_experiment": "legacy/mnist/capacity_experiment.py",
    "data": "disk/data.py",
    "mnist_saved_diagnosis": "legacy/mnist/mnist_saved_diagnosis.py",
    "capacity_extension": "legacy/mnist/capacity_extension.py",
    "guidance": "disk/guidance.py",
    "control": "disk/control.py",
    "guidance_saved_diagnosis": "legacy/mnist/guidance_saved_diagnosis.py",
    "mnist_data": "legacy/mnist/mnist_data.py",
    "window_response": "disk/window_response.py",
    "saved_validity": "disk/saved_validity.py",
    "capacity_smoke": "legacy/mnist/capacity_smoke.py",
    "headroom": "disk/headroom.py",
    "mnist_audit": "legacy/mnist/mnist_audit.py",
    "calibration": "disk/calibration.py",
    "capacity_unet": "legacy/mnist/capacity_unet.py",
    "capacity_training": "legacy/mnist/capacity_training.py",
    "evaluation": "disk/evaluation.py",
    "mnist_duration": "legacy/mnist/mnist_duration.py",
}


def source_path(name: str) -> Path:
    return Path(__file__).resolve().parents[1] / MODULE_PATHS[name]
