"""E18 SCC entrypoint (`run --replicate i`) and CPU-only aggregation (`aggregate`)."""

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
from functools import partial
from pathlib import Path
from typing import Any
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.student_costate import core
from guidance_benchmark.pixart.student_response.formal import load
from guidance_benchmark.pixart.student_response.formal_run import admit, now, student_state

BASE = Path("results/E18-learned-costate-push")
E14 = Path("results/E14-student-response-training")
_STOP = False


def check_approval(index: int, cfg: dict[str, Any]) -> dict[str, Any]:
    path = core.UNIT / "approval.json"
    if not path.exists():
        raise PermissionError("explicit user approval of the exact E18 resources required")
    plan = load(path)
    if (
        plan.get("status") != "approved_e18"
        or index not in plan.get("replicates", [])
        or plan.get("walltime_seconds") != cfg["walltime_seconds"]
    ):
        raise PermissionError("E18 approval does not cover this replicate/resources")
    return plan


def e14_inputs(index: int) -> dict[str, Any]:
    """Hash-checked, read-only E14 replicate: rows, pairs, teacher store, scalar α."""
    root = E14 / f"replicate-{index}"
    fingerprint = load(root / "resolved.json")["fingerprint"]
    report = Store(root, fingerprint).frozen("replicate-report")
    if report is None or report.get("status") != "replicate_completed":
        raise ValueError("completed frozen E14 replicate report required")
    manifest = load(root / "data" / "manifest.json")
    if manifest != fingerprint["data"]:
        raise ValueError("E14 data manifest differs from its fingerprint")
    rows = {}
    for name in ("train", "development"):
        path = root / "data" / f"{name}.jsonl"
        if digest(path) != manifest["output_sha256"][name]:
            raise ValueError("E14 data file hash mismatch: " + name)
        rows[name] = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows["train"]) != 512 or len(rows["development"]) != 64:
        raise ValueError("E18 requires E14's 512 train and 64 development rows")
    return dict(
        root=root,
        fingerprint=fingerprint,
        rows=rows,
        alpha=float(report["scalar_alpha"]),
        report_sha256=digest(root / "replicate-report.json"),
        pairs=Artifacts(root / "pairs", fingerprint),
        teacher=Store(root / "teacher", dict(fingerprint, scope="teacher")),
    )


def source_hashes() -> dict[str, str]:
    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        *Path("src/guidance_benchmark/core").glob("*.py"),
        core.UNIT / "spec.md",
        core.UNIT / "config.json",
        Path("scripts/active/run_e18_scc.sh"),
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

    cfg = core.config()
    check_approval(index, cfg)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if commit != expected_commit or dirty or not os.environ.get("JOB_ID") or os.environ.get("E18_APPROVED") != "1":
        raise ValueError("approved immutable SCC E18 job required")
    env = metadata_environment()
    if int(os.environ.get("NSLOTS", "0")) != 8 or not 1 <= len(env["affinity"]) <= 4:
        raise ValueError("E18 allocated/worker CPU budget mismatch")
    root = BASE / f"replicate-{index}"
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
                raise ValueError("E18 requires the approved SCC GPU allocation")
            meta["gpu"] = torch.cuda.get_device_name()
            meta["gpu_capacity_check"] = validate_gpu_capacity(torch.cuda.get_device_properties(0).total_memory)
            rep = cfg["replicates"][index]
            random.seed(rep["adapter_seed"])
            np.random.seed(rep["adapter_seed"])
            torch.manual_seed(rep["adapter_seed"])
            torch.use_deterministic_algorithms(True, warn_only=False)
            source = e14_inputs(index)
            if source["fingerprint"]["config"]["replicates"][index] != rep:
                raise ValueError("E18 replicate seeds differ from E14")
            expected_cache = os.environ.get("E18_HF_HOME", "")
            if not Path(expected_cache).is_absolute() or cache_path().resolve() != Path(expected_cache).resolve():
                raise ValueError("job-local E18_HF_HOME must match resolved HF_HOME before asset access")
            checked = preflight(cache_path(), Path("data/coco2017-prompts"))
            e12 = Path("results/E12-pixart-student-baselines")
            tdm, tdm_info = student_state(e12, "tdm", rep["student_seed"])
            gad, gad_info = student_state(e12, "gad", rep["student_seed"])
            if (
                tdm_info["checkpoint_sha256"] != source["fingerprint"]["tdm_checkpoint_sha256"]
                or gad_info["checkpoint_sha256"] != source["fingerprint"]["gad_checkpoint_sha256"]
                or checked["model_sha256"] != source["fingerprint"]["model_sha256"]
            ):
                raise ValueError("frozen students/teacher differ from the E14 replicate")
            fingerprint = dict(
                unit="E18",
                replicate=index,
                config=cfg,
                e14_replicate_report_sha256=source["report_sha256"],
                e14_data=source["fingerprint"]["data"],
                sources=source_hashes(),
                tdm_checkpoint_sha256=tdm_info["checkpoint_sha256"],
                gad_checkpoint_sha256=gad_info["checkpoint_sha256"],
                model_sha256=checked["model_sha256"],
                versions=checked["versions"],
            )
            _atomic_json(dict(fingerprint=fingerprint), root / "resolved.json")
            from guidance_benchmark.pixart.student_costate.backend import CostateBackend

            setup = time.perf_counter()
            rows = source["rows"]
            backend = CostateBackend(
                checked["models"]["teacher"], rows["train"] + rows["development"], tdm["models"]["unet"], gad["models"]["unet"]
            )
            del tdm, gad
            evaluator = PlacementEvaluator(checked)
            torch.cuda.synchronize()
            meta["setup_seconds"] = time.perf_counter() - setup
            result = core.execute_replicate(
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
                source["pairs"],
                source["teacher"],
                source["alpha"],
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
        logging.getLogger("E18").info(json.dumps(dict(status=meta["status"], job_id=meta["job_id"], runtime_seconds=meta["runtime_seconds"])))


def aggregate(output: Path) -> dict[str, Any]:
    """CPU-only: read the frozen replicate reports and apply the registered rule."""
    cfg = core.config()
    reports, missing = [], []
    for rep in cfg["replicates"]:
        root = BASE / f"replicate-{rep['index']}"
        try:
            value = Store(root, load(root / "resolved.json")["fingerprint"]).frozen("replicate-report")
            if value is None:
                raise ValueError("no frozen report")
            reports.append(value)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=rep["index"], error=str(exc)))
    result = core.decide(reports, cfg)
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
