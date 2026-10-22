"""Finite SCC E12 stages; explicit prerequisites, full provenance and no test phase."""

from __future__ import annotations
import argparse
import fcntl
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.smoke import now, validate_gpu_memory
from guidance_benchmark.pixart.student.conditioning import ConditioningStore
from guidance_benchmark.pixart.student.protocol import (
    config,
    ROOT,
    dependency_ready,
    check_predecessors,
)
from guidance_benchmark.pixart.student import prepare, evaluate, train
from guidance_benchmark.pixart.student.runtime import (
    GracefulStop,
    StudentCheckpoint,
    install_signals,
)


def event(**fields: Any) -> None:
    logging.getLogger("e12").info(
        json.dumps(dict(timestamp=now(), **fields), sort_keys=True)
    )


def verified_training(root: Path, seed: int, arm: str) -> bool:
    directory = root / "training" / str(seed) / arm
    base = json.loads((root / "prepared.json").read_text())["fingerprint"]
    cfg = config()
    found = False
    for path, iterations in [
        (directory, cfg["iterations"]),
        *[
            (directory / "preflight" / name, cfg["preflight_steps"])
            for name in ("full", "split")
        ],
    ]:
        if not (path / "resolved.json").exists():
            continue
        expected = dict(
            base,
            seed=seed,
            arm=arm,
            iterations=iterations,
            checkpoint_interval=cfg["checkpoint_interval"],
            soft_stop_seconds=cfg["soft_stop_seconds"],
        )
        if json.loads((path / "resolved.json").read_text()) != expected:
            raise ValueError("predecessor training fingerprint mismatch")
        if StudentCheckpoint(path, expected).latest() is not None:
            found = True
    return found


def execute(args: argparse.Namespace) -> None:
    started = time.monotonic()
    os.environ["E12_JOB_MONOTONIC"] = str(started)
    if not os.environ.get("JOB_ID") or os.environ.get("NSLOTS") != "2":
        raise PermissionError("E12 requires approved SCC allocation with exactly2cores")
    if args.action != "aggregate":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise PermissionError("one allocated GPU required")
        validate_gpu_memory(torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True, warn_only=True)
    args.root.mkdir(parents=True, exist_ok=True)
    if args.action != "aggregate":
        check_predecessors(
            args.root, os.environ.get("E12_PREDECESSOR"), args.continuation
        )
    prepared = prepare.common(args.root)
    if args.action == "train" and (
        args.seed not in config()["seeds"] or args.arm not in config()["arms"]
    ):
        raise ValueError("registered seed/arm required")
    task = f"train-{args.seed}-{args.arm}" if args.action == "train" else args.action
    canonical = args.root / (task + "-outcome.json")
    with (args.root / (task + ".lock")).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads(canonical.read_text()) if canonical.exists() else None
        if args.continuation:
            if args.action == "prepare":
                with ConditioningStore(
                    args.root / "conditioning.sqlite", prepared["cache_fingerprint"]
                ) as store:
                    verified = store.root_hash()[0] > 0
                    if prior and prior["status"] == "completed":
                        store.require_complete()
            elif args.action == "train":
                verified = verified_training(args.root, args.seed, args.arm)
            else:
                verified = (args.root / "teacher/fingerprint.json").exists()
            dependency_ready(prior, verified)
        elif prior is not None:
            raise ValueError("task exists; use explicit validated continuation")
        if args.action == "train":
            prep_outcome = args.root / "prepare-outcome.json"
            if (
                not prep_outcome.exists()
                or json.loads(prep_outcome.read_text())["status"] != "completed"
            ):
                raise ValueError("conditioning predecessor is not complete")
            with ConditioningStore(
                args.root / "conditioning.sqlite",
                prepared["cache_fingerprint"],
                readonly=True,
            ) as store:
                store.require_complete()
        if args.action == "train":
            control_outcome = args.root / "controls-outcome.json"
            if (
                not control_outcome.exists()
                or json.loads(control_outcome.read_text())["status"] != "completed"
            ):
                raise ValueError("teacher-control prerequisite failed or missing")
        record = dict(
            status="running",
            action=args.action,
            seed=args.seed,
            arm=args.arm,
            job_id=os.environ["JOB_ID"],
            start_utc=now(),
            git_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            git_dirty=bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], text=True
                ).strip()
            ),
            execution_sources=prepared["fingerprint"]["sources"],
            hostname=os.uname().nodename,
            gpu=torch.cuda.get_device_name() if args.action != "aggregate" else None,
            cuda_runtime=torch.version.cuda,
            library_versions=prepared["fingerprint"]["versions"],
            allocated_cores=2,
            allocated_gpus=0 if args.action == "aggregate" else 1,
            walltime_seconds=3600 if args.action == "aggregate" else 43200,
            loaded_modules=os.environ.get("LOADEDMODULES", ""),
            expected_previous_job=os.environ.get("E12_PREDECESSOR"),
            previous_outcome=prior,
        )
        _atomic_json(record, canonical)
        try:
            if args.action == "prepare":
                record["conditioning"] = prepare.embeddings(
                    args.root, prepared, started
                )
            elif args.action == "controls":
                record["report"] = evaluate.teacher(args.root, prepared)
            elif args.action == "train":
                train.preflight(args.root, args.arm, args.seed)
                directory = args.root / "training" / str(args.seed) / args.arm
                continuation = (directory / "outcome.json").exists()
                train.launch(
                    args.root,
                    directory,
                    args.arm,
                    args.seed,
                    config()["iterations"],
                    continuation=continuation,
                )
                outcome = json.loads((directory / "outcome.json").read_text())
                if outcome["status"] == "resume_ready":
                    raise GracefulStop("formal student checkpoint ready")
                if outcome["status"] != "completed":
                    raise ValueError("formal student failed")
                record["report"] = evaluate.student(
                    args.root, prepared, args.arm, args.seed
                )
            else:
                record["report"] = evaluate.aggregate(args.root, prepared)
            record["status"] = "completed"
        except GracefulStop as exc:
            record.update(status="resume_ready", reason=str(exc))
        except BaseException as exc:
            record.update(
                status="failed", error_type=type(exc).__name__, error=str(exc)[:1000]
            )
            raise
        finally:
            record.update(end_utc=now(), elapsed_seconds=time.monotonic() - started)
            _atomic_json(record, canonical)
            _atomic_json(record, args.root / "jobs" / (os.environ["JOB_ID"] + ".json"))
            event(task=task, status=record["status"], job_id=record["job_id"])


def main() -> None:
    install_signals()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "controls", "train", "aggregate", "data", "smoke")
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=("tdm", "gad"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    if args.action == "data":
        prepare.data(args.root)
    elif args.action == "smoke":
        from guidance_benchmark.pixart.student.smoke import smoke

        smoke(args.root)
    else:
        try:
            execute(args)
        except BaseException as exc:
            event(
                status="failed",
                action=args.action,
                error_type=type(exc).__name__,
                error=str(exc)[:1000],
            )
            if os.environ.get("JOB_ID"):
                path = args.root / "jobs" / (os.environ["JOB_ID"] + ".json")
                if not path.exists():
                    _atomic_json(
                        dict(
                            status="failed",
                            action=args.action,
                            job_id=os.environ["JOB_ID"],
                            error_type=type(exc).__name__,
                            error=str(exc)[:1000],
                            end_utc=now(),
                        ),
                        path,
                    )
            raise


if __name__ == "__main__":
    main()
