"""Bound CPU thread pools and Linux affinity without importing numerical libraries."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
)


def configure_cpu_budget(cores: int) -> dict[str, Any]:
    """Hard cap to at most eight cores; apply affinity to already-existing threads too."""
    if not isinstance(cores, int) or isinstance(cores, bool) or not 1 <= cores <= 8:
        raise ValueError("CPU budget must be an integer from 1 to 8")
    slots = os.environ.get("NSLOTS")
    if slots and (not slots.isdigit() or int(slots) < cores):
        raise ValueError("CPU budget exceeds scheduler allocation")
    affinity = None
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        affinity = sorted(os.sched_getaffinity(0))[:cores]
        if not affinity:
            raise ValueError("no allocated CPUs available")
        cores = len(affinity)
        task_root = Path("/proc/self/task")
        tids = (
            [int(path.name) for path in task_root.iterdir()]
            if task_root.exists()
            else [0]
        )
        for tid in tids:
            try:
                os.sched_setaffinity(tid, affinity)
            except ProcessLookupError:
                pass  # A thread may have finished since enumerating /proc.
    for name in THREAD_VARIABLES:
        os.environ[name] = str(cores)
    os.environ.update(
        OMP_MAX_ACTIVE_LEVELS="1",
        OMP_NESTED="FALSE",
        OMP_DYNAMIC="FALSE",
        MKL_DYNAMIC="FALSE",
    )
    return {
        "cores": cores,
        "affinity": affinity,
        "thread_environment": {key: os.environ[key] for key in THREAD_VARIABLES},
    }
