"""Shared runtime primitives, moved without numerical changes."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import numpy as np


def _run_context(device: object) -> dict[str, object]:
    import torch

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", None
    hardware = platform.machine()
    if str(device).startswith("cuda"):
        hardware = torch.cuda.get_device_name(device)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "hardware": hardware,
        "scheduler_job_id": os.environ.get("JOB_ID"),
        "hostname": socket.gethostname(),
        "scheduler_slots": os.environ.get("NSLOTS"),
        "scheduler_queue": os.environ.get("QUEUE"),
    }
