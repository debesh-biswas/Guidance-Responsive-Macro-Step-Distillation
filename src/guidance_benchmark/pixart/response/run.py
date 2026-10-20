"""E11 annotation preparation, CPU stub or SCC-only development/confirmation."""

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
import torch

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.assets import cache_path, preflight
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response import data, engine
from guidance_benchmark.pixart.response.protocol import (
    UNIT,
    TRAIN_SEEDS,
    DEV_SEEDS,
    CONF_SEEDS,
    config,
    calibration,
)
from guidance_benchmark.pixart.response.storage import Artifacts


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def event(**fields: Any) -> None:
    logging.getLogger("e11").info(
        json.dumps(dict(timestamp=now(), **fields), sort_keys=True)
    )


def sources() -> dict[str, str]:
    files = [
        *Path(__file__).parent.glob("*.py"),
        UNIT / "spec.md",
        UNIT / "prompt-manifest.json",
        UNIT / "budget.json",
        Path("scripts/active/run_e11_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
    ]
    return {str(path): digest(path) for path in sorted(files)}


def validate_root(root: Path) -> None:
    """Refuse another experiment's outputs before any writes or model access."""
    record = root / "run.json"
    if (root / "fingerprint.json").exists():
        raise ValueError("foreign experiment run root")
    if record.exists():
        if json.loads(record.read_text()).get("protocol") != "E11":
            raise ValueError("foreign experiment run record")
    elif (root / "report.json").exists():
        raise ValueError("unidentified existing report; use a fresh E11 root")


def formal(args: argparse.Namespace) -> None:
    if not os.environ.get("JOB_ID"):
        raise PermissionError("formal E11 requires an approved SCC batch job")
    selection = (
        engine.authorize(args.root, args.approval_ref, args.selection_sha256)
        if args.action == "confirm"
        else None
    )
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("clean committed source required")
    validate_root(args.root)
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).total_memory < 44 * 1024**3
    ):
        raise ValueError("one allocated >=48GB-class GPU required")
    if int(os.environ.get("NSLOTS", "0")) not in range(1, 9):
        raise ValueError("allocated cores must be1..8")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "runner.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, selection)


def execute(args: argparse.Namespace, selection: dict[str, Any] | None) -> None:
    from guidance_benchmark.pixart.response.backend import generator
    from guidance_benchmark.pixart.layout.backends import evaluator

    torch.manual_seed(9403)
    torch.cuda.manual_seed_all(9403)
    random.seed(9403)
    np.random.seed(9403)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checked = preflight(cache_path(), Path("data/coco2017-prompts"))
    frozen_manifest = json.loads((UNIT / "prompt-manifest.json").read_text())
    if json.loads((args.data / "manifest.json").read_text()) != frozen_manifest:
        raise ValueError("registered fresh manifest changed")
    fingerprint = dict(
        protocol="E11",
        config=config(),
        sources=sources(),
        assets=checked,
        manifest=frozen_manifest,
        calibration=calibration(),
    )
    store = Artifacts(args.root / "artifacts", fingerprint)
    ledger = Store(args.root / "images", fingerprint)
    gen, ev = partial(generator, checked), partial(evaluator, checked)
    attempt = dict(
        start_utc=now(),
        end_utc=None,
        status="running",
        job_id=os.environ["JOB_ID"],
        action=args.action,
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        git_dirty=False,
        host=platform.node(),
        gpu=torch.cuda.get_device_name(),
        resources=dict(
            cpus=int(os.environ["NSLOTS"]), gpus=1, memory_gib=64, walltime_hours=12
        ),
        modules=os.environ.get("LOADEDMODULES", ""),
        versions=checked["versions"],
        nondeterminism="Warn-only deterministic algorithms; FP16/CUDA kernels may remain nondeterministic",
    )
    path = args.root / "run.json"
    history = json.loads(path.read_text())["attempts"] if path.exists() else []
    history.append(attempt)
    _atomic_json(dict(protocol="E11", attempts=history), path)
    event(status="running", action=args.action, job_id=os.environ["JOB_ID"])
    try:
        if args.action == "run":
            if ledger.frozen("development") is not None:
                report = ledger.frozen("development")
            else:
                training = data.load(args.data, "train")
                development = data.load(args.data, "development")
                if {r["image_id"] for r in training} & {
                    r["image_id"] for r in development
                }:
                    raise ValueError("train/development leakage")
                validation = engine.validate_sampling(
                    ledger, training, development, TRAIN_SEEDS[0], DEV_SEEDS[0], gen
                )
                event(
                    status="sampler_validation_passed", cases=len(validation["cases"])
                )
                pairs = engine.collect(
                    store, ledger, "train", training, TRAIN_SEEDS, gen
                )
                dev_pairs = engine.collect(
                    store, ledger, "development", development, DEV_SEEDS, gen
                )
                chosen = engine.candidate(
                    store, ledger, pairs, dev_pairs, config(), "cuda"
                )
                report = engine.evaluate(
                    store,
                    ledger,
                    "development",
                    development,
                    DEV_SEEDS,
                    dev_pairs,
                    chosen,
                    config(),
                    calibration(),
                    gen,
                    ev,
                    "cuda",
                )
                report["candidate"] = chosen
                ledger.freeze("development", report)
                if report["status"] == "development_response_passed":
                    ledger.freeze(
                        "selection",
                        dict(
                            status=report["status"],
                            candidate=chosen,
                            fingerprint=fingerprint,
                        ),
                    )
        else:
            assert selection is not None
            if (
                selection["fingerprint"] != fingerprint
                or ledger.frozen("selection") != selection
            ):
                raise ValueError("confirmation selection fingerprint mismatch")
            engine.verify_candidate(store, selection["candidate"])
            ledger.freeze(
                "confirmation-authorization",
                dict(
                    approval_ref=args.approval_ref,
                    selection_sha256=args.selection_sha256,
                ),
            )
            if ledger.frozen("confirmation") is not None:
                report = ledger.frozen("confirmation")
            else:
                ledger.freeze(
                    "confirmation-opening",
                    dict(
                        opened_utc=now(),
                        approval_ref=args.approval_ref,
                        file_sha256=digest(args.data / "confirmation.jsonl"),
                    ),
                )
                rows = data.load(args.data, "confirmation", approved=True)
                pairs = engine.collect(
                    store, ledger, "confirmation", rows, CONF_SEEDS, gen
                )
                report = engine.evaluate(
                    store,
                    ledger,
                    "confirmation",
                    rows,
                    CONF_SEEDS,
                    pairs,
                    selection["candidate"],
                    config(),
                    calibration(),
                    gen,
                    ev,
                    "cuda",
                )
                report["status"] = (
                    "confirmed_window_response_feasible"
                    if report["status"] == "development_response_passed"
                    else "incomplete"
                    if report["status"] == "incomplete"
                    else "confirmation_response_failed"
                )
                ledger.freeze("confirmation", report)
        engine.write_report(args.root, report)
        attempt["status"] = report["status"]
    except BaseException as exc:
        attempt.update(
            status="incomplete",
            error_type=type(exc).__name__,
            error=str(exc),
            recoverable=not isinstance(
                exc, (ValueError, PermissionError, engine.Incomplete)
            ),
        )
        if hasattr(exc, "diagnostics"):
            attempt["consistency_diagnostics"] = exc.diagnostics
            event(status="sampler_consistency_failed", diagnostics=exc.diagnostics)
        raise
    finally:
        attempt["end_utc"] = now()
        _atomic_json(dict(protocol="E11", attempts=history), path)
        event(status=attempt["status"], job_id=os.environ["JOB_ID"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "budget", "smoke", "run", "confirm")
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/E11-pixart-window-response-policy-fix"),
    )
    parser.add_argument("--data", type=Path, default=Path("data/e11-pixart-prompts"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/coco2017-annotations")
    )
    parser.add_argument("--approval-ref", default="")
    parser.add_argument("--selection-sha256", default="")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.action == "prepare":
        value = data.prepare(args.annotations, args.data)
        _atomic_json(value, UNIT / "prompt-manifest.json")
        event(status="prepared", counts=value["counts"])
    elif args.action == "budget":
        from guidance_benchmark.pixart.response.planning import budget

        _atomic_json(budget(), UNIT / "budget.json")
        event(**budget())
    elif args.action == "smoke":
        from guidance_benchmark.pixart.response.smoke import smoke

        event(**smoke(args.root))
    else:
        formal(args)


if __name__ == "__main__":
    main()
