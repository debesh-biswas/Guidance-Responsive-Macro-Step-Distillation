"""E14 SCC entrypoint (`run --replicate i`) and CPU-only aggregation (`aggregate`)."""

from __future__ import annotations
import argparse
import fcntl
import json
import logging
import os
import platform
import random
import signal
import subprocess
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student_response import formal
from guidance_benchmark.pixart.student_response.formal import UNIT, load

BASE = Path("results/E14-student-response-training")
_STOP = False


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def replicate_root(index: int) -> Path:
    return BASE / f"replicate-{index}"


def check_approval(index: int, cfg: dict[str, Any]) -> dict[str, Any]:
    path = UNIT / "approval.json"
    if not path.exists():
        raise PermissionError("explicit user approval of the exact E14 resources required")
    plan = load(path)
    if (
        plan.get("status") != "approved_formal_e14"
        or index not in plan.get("replicates", [])
        or plan.get("walltime_seconds") != cfg["walltime_seconds"]
        or plan.get("maximum_jobs") != len(cfg["replicates"])
    ):
        raise PermissionError("E14 approval does not cover this replicate/resources")
    return plan


def admit(root: Path, job_id: str, commit: str) -> dict[str, Any]:
    """One scheduler job per replicate root; the same job may resume after requeue."""
    path = root / "allocation.json"
    if path.exists():
        value = load(path)
        if value["job_id"] != job_id or value["commit"] != commit:
            raise PermissionError(
                "replicate already admitted to another job/source; preserve it and seek approval"
            )
        return value
    value = dict(job_id=job_id, commit=commit, admitted_at=now())
    _atomic_json(value, path)
    return value


def prepare_inputs(root: Path) -> dict[str, list[dict[str, Any]]]:
    """E13's frozen, hash-checked partition; full 512/64 rows."""
    from guidance_benchmark.pixart.student_response.inputs import prepare_rows

    prepare_rows(root / "data")
    rows = {
        name: [json.loads(line) for line in (root / "data" / f"{name}.jsonl").read_text().splitlines()]
        for name in ("train", "development")
    }
    if len(rows["train"]) != 512 or len(rows["development"]) != 64:
        raise ValueError("E14 requires exactly 512 train and 64 development rows")
    return rows


def student_state(e12: Path, arm: str, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticated E12 final checkpoint (same anchors as the E13 pilot)."""
    from guidance_benchmark.core.relocation import RootMapping, resolve_reference
    from guidance_benchmark.pixart.student.evaluate import final_checkpoint

    public = load(Path("experiments/E12-pixart-student-baselines/final-report/manifest.json"))
    mapping = [RootMapping(Path(public["full_runtime_manifest"]).parents[1], e12.resolve())]
    manifest = load(resolve_reference(public["full_runtime_manifest"], mapping), public["full_runtime_manifest_sha256"])
    anchors = manifest["input_hashes"]
    prepared = load(e12 / "prepared.json", anchors["prepared.json"])
    for suffix in ("resolved.json", "latest.json", "outcome.json"):
        name = f"training/{seed}/{arm}/{suffix}"
        load(e12 / name, anchors[name])
    state, pointer = final_checkpoint(e12, prepared, arm, seed, metadata_only=True)
    return state, dict(
        prepared=prepared,
        pointer_sha256=pointer,
        checkpoint_sha256=load(e12 / f"training/{seed}/{arm}/latest.json")["sha256"],
    )


def source_hashes() -> dict[str, str]:
    from guidance_benchmark.pixart.annotations import digest

    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        *Path("src/guidance_benchmark/core").glob("*.py"),
        UNIT / "spec.md",
        UNIT / "config.json",
        Path("experiments/E13-student-response-pilot/prompt-manifest.json"),
        Path("scripts/active/run_e14_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths)}


def run(index: int, expected_commit: str) -> None:
    import numpy as np
    import torch
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.student.evaluate import clip_condition
    from guidance_benchmark.pixart.student.metrics import PlacementEvaluator
    from guidance_benchmark.pixart.student_response.core import validate_gpu_capacity
    from guidance_benchmark.pixart.student_response.run import metadata_environment

    cfg = formal.config()
    check_approval(index, cfg)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if (
        commit != expected_commit
        or dirty
        or not os.environ.get("JOB_ID")
        or os.environ.get("E14_APPROVED") != "1"
        or os.environ.get("E14_PROJECT") != "cs599bg"
    ):
        raise ValueError("approved immutable SCC E14 job required")
    env = metadata_environment()
    if (
        int(os.environ.get("NSLOTS", "0")) != 8
        or not 1 <= len(env["affinity"]) <= 4
        or env["torch_threads"] != len(env["affinity"])
        or env["interop_threads"] != 1
    ):
        raise ValueError("E14 allocated/worker CPU budget mismatch")
    root = replicate_root(index)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (root / "writer.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        allocation = admit(root, os.environ["JOB_ID"], commit)
        meta: dict[str, Any] = dict(
            status="running",
            replicate=index,
            allocation=allocation,
            start=now(),
            job_id=os.environ["JOB_ID"],
            commit=commit,
            host=platform.node(),
            environment=env,
            walltime_seconds_requested=cfg["walltime_seconds"],
        )
        _atomic_json(meta, root / "run.json")

        def request_stop(signum: int, frame: Any) -> None:
            global _STOP
            _STOP = True

        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(sig, request_stop)

        def stop() -> bool:
            return _STOP or time.monotonic() - started >= cfg["soft_stop_seconds"]

        try:
            if not torch.cuda.is_available():
                raise ValueError("E14 requires the approved SCC GPU allocation")
            meta["gpu"] = torch.cuda.get_device_name()
            meta["gpu_capacity_check"] = validate_gpu_capacity(torch.cuda.get_device_properties(0).total_memory)
            rep = cfg["replicates"][index]
            random.seed(rep["adapter_seed"])
            np.random.seed(rep["adapter_seed"])
            torch.manual_seed(rep["adapter_seed"])
            torch.use_deterministic_algorithms(True, warn_only=False)
            rows = prepare_inputs(root)
            expected_cache = os.environ.get("E14_HF_HOME", "")
            if not Path(expected_cache).is_absolute() or cache_path().resolve() != Path(expected_cache).resolve():
                raise ValueError("job-local E14_HF_HOME must match resolved HF_HOME before asset access")
            checked = preflight(cache_path(), Path("data/coco2017-prompts"))
            e12 = Path("results/E12-pixart-student-baselines")
            tdm, tdm_info = student_state(e12, "tdm", rep["student_seed"])
            gad, gad_info = student_state(e12, "gad", rep["student_seed"])
            if checked["model_sha256"] != tdm_info["prepared"]["fingerprint"]["model_sha256"]:
                raise ValueError("relocated teacher/evaluator cache differs from frozen E12 assets")
            fingerprint = dict(
                unit="E14",
                replicate=index,
                config=cfg,
                data=load(root / "data" / "manifest.json"),
                sources=source_hashes(),
                tdm_checkpoint_sha256=tdm_info["checkpoint_sha256"],
                gad_checkpoint_sha256=gad_info["checkpoint_sha256"],
                model_sha256=checked["model_sha256"],
                versions=checked["versions"],
            )
            _atomic_json(dict(fingerprint=fingerprint, models=checked["models"]), root / "resolved.json")
            from guidance_benchmark.pixart.student_response.backend import FormalBackend

            setup = time.perf_counter()
            backend = FormalBackend(
                checked["models"]["teacher"],
                rows["train"] + rows["development"],
                tdm["models"]["unet"],
                gad["models"]["unet"],
            )
            del tdm, gad
            evaluator = PlacementEvaluator(checked)
            torch.cuda.synchronize()
            meta["setup_seconds"] = time.perf_counter() - setup
            result = formal.execute_replicate(
                root,
                cfg,
                index,
                rows,
                fingerprint,
                backend,
                evaluator.evaluate,
                partial(clip_condition, evaluator),
                "cuda",
                stop,
            )
            meta.update(status=result["status"], peak_allocated=torch.cuda.max_memory_allocated())
        except InterruptedError as exc:
            meta.update(status="resume_ready", error=str(exc))
            raise SystemExit(75) from exc
        except BaseException as exc:
            from guidance_benchmark.pixart.student.runtime import GracefulStop

            if isinstance(exc, GracefulStop):
                meta.update(status="resume_ready", error=str(exc))
                raise SystemExit(75) from exc
            meta.update(status="failed", error=dict(type=type(exc).__name__, message=str(exc)[:3000]))
            raise
        finally:
            meta.update(end=now(), runtime_seconds=time.monotonic() - started)
            _atomic_json(meta, root / "run.json")
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("E14").info(json.dumps(dict(status=meta["status"], job_id=meta["job_id"], runtime_seconds=meta["runtime_seconds"])))


def aggregate(output: Path) -> dict[str, Any]:
    """CPU-only: read the three frozen replicate reports and apply the registered rule."""
    cfg = formal.config()
    reports = []
    missing = []
    for rep in cfg["replicates"]:
        root = replicate_root(rep["index"])
        try:
            fingerprint = load(root / "resolved.json")["fingerprint"]
            value = Store(root, fingerprint).frozen("replicate-report")
            if value is None:
                raise ValueError("no frozen report")
            reports.append(value)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=rep["index"], error=str(exc)))
    result = formal.decide(reports, cfg)
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    r.add_argument("--expected-commit", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--output", type=Path, default=BASE / "report.json")
    args = parser.parse_args()
    if args.command == "run":
        run(args.replicate, args.expected_commit)
    else:
        aggregate(args.output)


if __name__ == "__main__":
    main()
