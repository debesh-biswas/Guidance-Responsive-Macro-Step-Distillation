"""Validate explicitly authorized desktop caps without relaxing batch defaults."""

from __future__ import annotations
from typing import Any


def validate_execution_budget(
    desktop: bool,
    slots: int,
    affinity: list[int],
    threads: int,
    interop: int,
    phase: str,
) -> dict[str, Any]:
    if phase not in ("verification", "analysis"):
        raise ValueError("unknown execution phase")
    limit = (2 if phase == "verification" else 4) if desktop else 1
    cores = len(affinity)
    if (
        (desktop and not 4 <= slots <= 8)
        or (not desktop and slots != 2)
        or not 1 <= cores <= min(limit, slots)
        or len(set(affinity)) != cores
        or threads != cores
        or interop != 1
    ):
        raise ValueError("allocation, affinity or numerical thread budget mismatch")
    return dict(
        execution_type="desktop" if desktop else "batch",
        allocated_cores=slots,
        worker_cores=cores,
        max_worker_cores=limit,
        host_memory=None if desktop else "16GiB",
        gpus=0,
    )
