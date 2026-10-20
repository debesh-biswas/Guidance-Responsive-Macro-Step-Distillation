"""E10 SCC-only development grid, guarded confirmation, or synthetic CPU smoke."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.assets import cache_path, preflight
from guidance_benchmark.pixart.layout.engine import Phase, confirmation, development
from guidance_benchmark.pixart.layout.protocol import (
    CONF_SEEDS,
    DEV_SEEDS,
    arm_named,
    arms,
    load_rows,
)
from guidance_benchmark.pixart.layout.storage import Store


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def event(**fields: Any) -> None:
    logging.getLogger("e10").info(
        json.dumps(dict(timestamp=now(), **fields), sort_keys=True)
    )


def _formal(args: argparse.Namespace) -> None:
    if not os.environ.get("JOB_ID"):
        raise PermissionError(
            "formal E10 generation/evaluation requires a separately approved SCC batch job"
        )
    # Fail confirmation authorization before preflight or any model loading.
    if args.action == "confirm" and (
        not args.approval_ref or not args.selection_sha256
    ):
        raise PermissionError(
            "confirmation needs explicit approval and reviewed selection SHA"
        )
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("clean committed source required for formal E10")
    import torch
    from guidance_benchmark.pixart.layout.backends import generator, evaluator

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).total_memory < 44 * 1024**3
    ):
        raise ValueError(
            "one allocated >=48GB-class GPU required; no automatic fallback"
        )
    torch.manual_seed(5161)
    torch.cuda.manual_seed_all(5161)
    random.seed(5161)
    np.random.seed(5161)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checked = preflight(cache_path(), args.data)
    store = Store(args.root, checked)
    calibration = Phase(
        "calibration", load_rows(args.data, "calibration"), DEV_SEEDS, (arms()[0],)
    )
    selection = Phase("selection", load_rows(args.data, "selection"), DEV_SEEDS, arms())
    gen = partial(generator, checked)
    ev = partial(evaluator, checked)
    run_path = args.root / "run.json"
    history = (
        json.loads(run_path.read_text()).get("attempts", [])
        if run_path.exists()
        else []
    )
    record = dict(
        job_id=os.environ["JOB_ID"],
        start_utc=now(),
        end_utc=None,
        status="running",
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        git_dirty=False,
        host=platform.node(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        driver_inventory=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        resources=dict(
            cpus=int(os.environ.get("NSLOTS", "8")),
            gpus=1,
            memory_gib=64,
            walltime_hours=12,
        ),
        loaded_modules=os.environ.get("LOADEDMODULES", ""),
        action=args.action,
        nondeterminism="FP16/CUDA kernels may be nondeterministic; warn_only=True; explicit per-image noise seeds",
    )
    history.append(record)
    _atomic_json(dict(attempts=history), run_path)
    event(job_id=record["job_id"], status="running", action=args.action)
    try:
        if args.action == "run":
            result = development(store, calibration, selection, gen, ev)
        else:

            def approved_loader() -> Phase:
                chosen = store.frozen("selection")["selected"]["name"]
                rows = load_rows(
                    args.data, "confirmation", confirmation_authorized=True
                )
                if store.frozen("confirmation-opened") is None:
                    store.freeze(
                        "confirmation-opened",
                        dict(
                            opened_utc=now(),
                            file_sha256=digest(args.data / "confirmation.jsonl"),
                            approval_ref=args.approval_ref,
                            selection_sha256=args.selection_sha256,
                        ),
                    )
                return Phase(
                    "confirmation",
                    rows,
                    CONF_SEEDS,
                    (arms()[0], arm_named(chosen)),
                )

            result = confirmation(
                store,
                args.approval_ref,
                args.selection_sha256,
                approved_loader,
                gen,
                ev,
            )
        record["status"] = result["status"]
        _atomic_json(result, args.root / "report.json")
        report_markdown(result, args.root / "report.md")
    except BaseException as exc:
        record.update(
            status="calibration_incomplete"
            if not (args.root / "calibration.sha256.json").exists()
            else "incomplete",
            error_type=type(exc).__name__,
            error=str(exc),
            recoverable=not isinstance(exc, (ValueError, PermissionError)),
        )
        raise
    finally:
        record["end_utc"] = now()
        _atomic_json(dict(attempts=history), run_path)
        event(job_id=record["job_id"], status=record["status"])


def formal(args: argparse.Namespace) -> None:
    """Hold a process-lifetime lease so two jobs cannot write the same run root."""
    if not os.environ.get("JOB_ID"):
        raise PermissionError("formal E10 requires a separately approved SCC job")
    if args.action == "confirm" and (
        not args.approval_ref or not args.selection_sha256
    ):
        raise PermissionError(
            "confirmation needs explicit approval and reviewed selection SHA"
        )
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "runner.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another process owns this E10 run root") from exc
        _formal(args)


def report_markdown(result: dict[str, Any], path: Path) -> None:
    text = [
        "# E10 layout headroom",
        "",
        "Status: " + result["status"],
        "",
        "Full guidance means five teacher times in one interval, not all twenty.",
        "CSR uses an independent pretrained detector proxy; it is not human validity.",
        "All seeds, gates and supporting diagnostics are in report.json. Mean ± sample std (ddof=1).",
        "",
        "| Arm | CSR | Gain | CLIP ratio | KID excess |",
        "|---|---|---|---|---|",
    ]

    def cell(row: dict[str, Any], field: str) -> str:
        value = row["statistics"].get(field)
        return (
            "unavailable"
            if value is None
            else f"{value['mean']:.6g} ± {value['std']:.6g}"
        )

    for row in result.get("grid", []):
        text.append(
            "| "
            + row["name"]
            + " | "
            + " | ".join(
                cell(row, k) for k in ("csr", "gain", "clip_ratio", "kid_excess")
            )
            + " |"
        )
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(text) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "confirm", "smoke"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/coco2017-prompts"))
    parser.add_argument("--approval-ref", default="")
    parser.add_argument("--selection-sha256", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.action == "smoke":
        from guidance_benchmark.pixart.layout.stub import smoke

        event(**smoke(args.root))
    else:
        formal(args)


if __name__ == "__main__":
    main()
