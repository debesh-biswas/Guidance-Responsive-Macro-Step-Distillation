"""Single-allocation E13 engineering pilot; never releases bulk training."""

from __future__ import annotations
import argparse
import fcntl
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import random
import signal
import subprocess
import time
from datetime import datetime, timezone
from typing import Any
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.assets import cache_path, preflight
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.response.model import ResponseNet, parameter_count
from guidance_benchmark.pixart.response.protocol import inputs, scalar_fit
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.student_response.core import (
    validate_gpu_capacity,
    fit,
    compare_state,
    noise_seed,
)
from guidance_benchmark.pixart.student_response.inputs import (
    UNIT,
    load,
    prepare_rows,
    checkpoint,
    source_hashes,
)

_STOP = False


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def metadata_environment() -> dict[str, Any]:
    return dict(
        python=platform.python_version(),
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "diffusers", "transformers")
        },
        affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        modules=os.environ.get("LOADEDMODULES", ""),
        cpu_slots=os.environ.get("NSLOTS"),
        cache_environment={
            k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_CACHE", "E13_HF_HOME")
        },
    )


def execution_policy(root: Path) -> dict[str, Any]:
    """Only the explicitly approved replacement may use a second attempt root."""
    base = Path("results/E13-student-response-pilot").resolve()
    if root.resolve() == base:
        return dict(attempt=1, walltime_seconds=3600)
    if root.resolve() == base / "attempt-3":
        return third_attempt_policy(root, base)
    if root.resolve() != base / "attempt-2":
        raise ValueError("registered separate pilot output root required")
    plan = load(UNIT / "replacement-proposal.json")
    if (
        plan.get("status") != "approved_replacement_only"
        or plan.get("additional_allocations_proposed") != 1
    ):
        raise PermissionError("explicit bounded replacement approval required")
    account = load(UNIT / "accounting-8406162.json")
    original = load(base / "run.json", account["application_record_sha256"])
    seconds = plan["replacement_walltime_seconds"]
    if (
        plan["original_job_id"] != "8406162"
        or account["job_id"] != "8406162"
        or original.get("job_id") != "8406162"
        or original.get("status") != "failed"
        or account["exit_status"] != 1
        or plan["original_approved_total_gpu_seconds"] != 3600
        or seconds != 3540
        or account["allocated_seconds"] != plan["original_allocated_seconds"]
        or account["allocated_seconds"] + seconds
        > plan["original_approved_total_gpu_seconds"]
        or Path(plan["required_separate_attempt_root"]).resolve() != root.resolve()
    ):
        raise ValueError("replacement prerequisite or combined GPU budget mismatch")
    return dict(
        attempt=2,
        walltime_seconds=seconds,
        replaces_job_id="8406162",
        prior_allocated_seconds=account["allocated_seconds"],
    )


def third_attempt_policy(root: Path, base: Path) -> dict[str, Any]:
    """Third attempt is admitted only by its own approval and both failed ledgers."""
    path = UNIT / "attempt3-proposal.json"
    if not path.exists():
        raise PermissionError("explicit bounded third-attempt approval required")
    plan = load(path)
    if (
        plan.get("status") != "approved_third_attempt_only"
        or plan.get("additional_allocations_proposed") != 1
        or plan.get("bulk_training_authorized") is not False
    ):
        raise PermissionError("explicit bounded third-attempt approval required")
    prior = 0.0
    ledgers = (
        ("8406162", base / "run.json"),
        ("8412526", base / "attempt-2" / "run.json"),
    )
    for job, record in ledgers:
        account = load(UNIT / f"accounting-{job}.json")
        run_record = load(record, account["application_record_sha256"])
        if (
            account["job_id"] != job
            or account["exit_status"] != 1
            or run_record.get("job_id") != job
            or run_record.get("status") != "failed"
        ):
            raise ValueError("prior failed attempt ledger mismatch")
        prior += float(account["allocated_seconds"])
    seconds = plan["attempt_walltime_seconds"]
    if (
        plan["prior_job_ids"] != ["8406162", "8412526"]
        or prior != plan["prior_allocated_seconds"]
        or plan["original_approved_total_gpu_seconds"] != 3600
        or seconds != 3540
        or prior + seconds > plan["original_approved_total_gpu_seconds"]
        or Path(plan["required_separate_attempt_root"]).resolve() != root.resolve()
    ):
        raise ValueError("third-attempt prerequisite or combined GPU budget mismatch")
    return dict(
        attempt=3,
        walltime_seconds=seconds,
        replaces_job_id="8412526",
        prior_allocated_seconds=prior,
    )


def admit_allocation(
    root: Path, job_id: str, commit: str, *, maximum_seconds: int = 3600
) -> dict[str, Any]:
    """Called under the writer lease; one approved allocation cannot be replayed."""
    if maximum_seconds not in (3540, 3600):
        raise ValueError("registered per-attempt wall budget required")
    path = root / "allocation.json"
    if path.exists():
        value = load(path)
        if (
            value.get("job_id") != job_id
            or value.get("commit") != commit
            or value.get("maximum_allocations") != 1
            or value.get("maximum_gpu_hours") != maximum_seconds / 3600
            or value.get("maximum_seconds", 3600) != maximum_seconds
        ):
            raise PermissionError(
                "one-allocation authorization exhausted or source changed; preserve previous run and seek a new budget"
            )
    else:
        value = dict(
            job_id=job_id,
            commit=commit,
            admitted_at=now(),
            maximum_allocations=1,
            maximum_gpu_hours=maximum_seconds / 3600,
            maximum_seconds=maximum_seconds,
        )
        _atomic_json(value, path)
    previous = root / "run.json"
    if previous.exists():
        record = load(previous)
        if record.get("job_id") != job_id:
            raise PermissionError("previous allocation record differs")
        _atomic_json(record, root / "attempts" / (digest(previous) + ".json"))
    return value


def execute(root: Path, cfg: dict[str, Any], started: float) -> dict[str, Any]:
    def stop() -> bool:
        return _STOP or time.monotonic() - started >= cfg["soft_stop_seconds"]

    def boundary() -> None:
        if stop():
            raise InterruptedError(
                "bounded E13 artifacts preserved; budget review required before another allocation"
            )

    boundary()
    rows = prepare_rows(root / "data")
    boundary()
    expected_cache = os.environ.get("E13_HF_HOME", "")
    if (
        not Path(expected_cache).is_absolute()
        or cache_path().resolve() != Path(expected_cache).resolve()
    ):
        raise ValueError(
            "job-local E13_HF_HOME must match resolved HF_HOME before asset access"
        )
    checked = preflight(cache_path(), Path("data/coco2017-prompts"))
    state, base = checkpoint(Path("results/E12-pixart-student-baselines"))
    if checked["model_sha256"] != base["prepared"]["fingerprint"]["model_sha256"]:
        raise ValueError(
            "relocated teacher/evaluator cache differs from frozen E12 assets"
        )
    fp = dict(
        unit="E13",
        config=cfg,
        data=rows["manifest"],
        sources=source_hashes(),
        student_checkpoint_sha256=base["checkpoint_sha256"],
        student_pointer_sha256=base["pointer_sha256"],
        source_manifest_sha256=base["source_manifest_sha256"],
        model_sha256=checked["model_sha256"],
        versions=checked["versions"],
    )
    pair_store = Artifacts(root / "pairs", fp)
    _atomic_json(
        dict(
            fingerprint=fp,
            models=checked["models"],
            inception=checked["inception"],
            student_seed=9601,
        ),
        root / "resolved.json",
    )
    boundary()
    from guidance_benchmark.pixart.student_response.backend import PilotBackend

    setup = time.perf_counter()
    backend = PilotBackend(
        checked["models"]["teacher"],
        rows["train"] + rows["development"],
        state["models"]["unet"],
    )
    del state
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - setup
    setup_peak_allocated = torch.cuda.max_memory_allocated()
    setup_peak_reserved = torch.cuda.max_memory_reserved()
    records = []
    groups = {}
    errors = []
    for phase in ("train", "development"):
        groups[phase] = []
        for row in rows[phase]:
            boundary()
            key = f"{phase}/{row['image_id']}"
            try:
                value = pair_store.read(key, "npz")
                if value is None:
                    base_seed = (
                        cfg["train_noise_seed"]
                        if phase == "train"
                        else cfg["development_noise_seed"]
                    )
                    value, record = backend.collect_student(
                        row, noise_seed(phase, base_seed, row)
                    )
                    record.update(row=row, phase=phase)
                    value["_metadata"] = np.frombuffer(
                        json.dumps(record, sort_keys=True).encode(), dtype=np.uint8
                    )
                    pair_store.write(key, "npz", value)
                record = json.loads(value["_metadata"].tobytes())
                if record["row"] != row or record["phase"] != phase:
                    raise ValueError("pair row/phase mismatch")
                records.append(record)
                groups[phase].append(value)
            except AlgorithmFailure as exc:
                errors.append(
                    dict(phase=phase, image_id=row["image_id"], error=str(exc))
                )
            _atomic_json(
                dict(
                    stage="pairs", completed=len(records), requested=12, errors=errors
                ),
                root / "progress.json",
            )
    if errors:
        raise ValueError(
            "pilot pair failures retained; no denominator shrinking: "
            + json.dumps(errors)
        )
    boundary()
    training = time.perf_counter()
    full_store = Artifacts(root / "uninterrupted", fp)
    resume_store = Artifacts(root / "recovery", fp)
    full = fit(
        full_store, cfg, groups["train"], groups["development"], "cuda", stop=stop
    )
    torch.cuda.synchronize()
    uninterrupted_training_seconds = time.perf_counter() - training
    recovery_started = time.perf_counter()
    epoch2 = resume_store.read("training/epoch-002", "pt")
    if epoch2 is None:
        fit(
            resume_store,
            cfg,
            groups["train"],
            groups["development"],
            "cuda",
            until=1,
            stop=stop,
        )
        # Reconstruct model/optimizer/RNG through the persisted epoch boundary.
        recovered = fit(
            resume_store, cfg, groups["train"], groups["development"], "cuda", stop=stop
        )
    else:
        recovered = fit(
            resume_store, cfg, groups["train"], groups["development"], "cuda", stop=stop
        )
    compare_state(full, recovered)
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - training
    recovery_seconds = time.perf_counter() - recovery_started
    model = ResponseNet(cfg["channels"], cfg["blocks"]).cuda()
    model.load_state_dict(full["model"])
    model.eval().requires_grad_(False)
    alpha = scalar_fit(groups["train"])
    images = Store(root / "images", fp)
    image_records = []
    mse = {name: [] for name in cfg["methods"]}
    render_started = time.perf_counter()
    for row, pair in zip(rows["development"], groups["development"]):
        boundary()
        with torch.no_grad():
            pred = (
                model(torch.from_numpy(inputs(pair)).unsqueeze(0).cuda())[0]
                .float()
                .cpu()
                .numpy()
            )
        corrections = dict(
            unguided=np.zeros_like(pair["response"]),
            identity=pair["delta"],
            scalar=alpha * pair["delta"],
            learned=pred,
            transport_oracle=pair["response"],
        )
        for method, correction in corrections.items():
            boundary()
            key = f"development/{row['image_id']}/{method}"
            item = images.load(key, "generated")
            error = float(np.mean((correction - pair["response"]) ** 2))
            mse[method].append(error)
            if item is None:
                image, timing = backend.render(row, pair["student449"] + correction)
                if method == "unguided":
                    from guidance_benchmark.pixart.response.trajectory import (
                        assert_same,
                    )

                    assert_same(
                        torch.from_numpy(timing["latent"]),
                        torch.from_numpy(pair["student_clean"]),
                        "E13_unguided_continuation",
                    )
                latent = timing.pop("latent")
                item = dict(
                    row=row,
                    method=method,
                    valid=True,
                    seed=noise_seed("development", cfg["development_noise_seed"], row),
                    initial_noise_sha256=json.loads(pair["_metadata"].tobytes())[
                        "initial_noise_sha256"
                    ],
                    response_mse=error,
                    diagnostic_only=True,
                    not_placement_or_quality_scored=True,
                    **timing,
                )
                images.generated(key, image, dict(item, _latent=latent))
            if item["row"] != row or item["method"] != method:
                raise ValueError("cached image identity mismatch")
            image_records.append(
                dict(
                    key=key,
                    path=str(images.path(key, ".png")),
                    sha256=digest(images.path(key, ".png")),
                    metadata=item,
                )
            )
            _atomic_json(
                dict(stage="render", completed=len(image_records), requested=20),
                root / "progress.json",
            )
    torch.cuda.synchronize()
    backend.validate_frozen()
    return dict(
        status="pilot_completed",
        scope="single-seed engineering feasibility only; bulk training remains blocked",
        configuration=cfg,
        parameter_count=parameter_count(),
        student_parameters=610856096,
        train_count=8,
        development_count=4,
        pair_count=len(records),
        images=image_records,
        response_mse={name: float(np.mean(values)) for name, values in mse.items()},
        scalar_train_only=alpha,
        training_history=full["history"],
        recovery=dict(
            passed=True,
            atol=1e-4,
            rtol=1e-3,
            all_model_optimizer_rng_leaves_checked=True,
        ),
        frozen_base_parameters_checked=True,
        zero_correction_checks=[r["zero_correction"] for r in records],
        pair_records=records,
        timing=dict(
            model_setup_seconds=setup_seconds,
            collection_seconds=sum(r["seconds"] for r in records),
            training_and_recovery_seconds=training_seconds,
            uninterrupted_training_seconds=uninterrupted_training_seconds,
            recovery_seconds=recovery_seconds,
            render_seconds=time.perf_counter() - render_started,
            limitation="shared cached prefixes/nudges; not an end-to-end inference benchmark",
        ),
        peak_allocated=max(
            setup_peak_allocated,
            torch.cuda.max_memory_allocated(),
            *(r["peak_allocated"] for r in records),
        ),
        peak_reserved=max(
            setup_peak_reserved,
            torch.cuda.max_memory_reserved(),
            *(r["peak_reserved"] for r in records),
        ),
        next_stage_automatically_authorized=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/E13-student-response-pilot")
    )
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    policy = execution_policy(args.root)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if (
        commit != args.expected_commit
        or dirty
        or not os.environ.get("JOB_ID")
        or os.environ.get("E13_PILOT_APPROVED") != "1"
        or os.environ.get("E13_PROJECT") != "cs599bg"
    ):
        raise ValueError("approved immutable SCC pilot required")
    env = metadata_environment()
    if (
        int(os.environ.get("NSLOTS", "0")) != 8
        or not 1 <= len(env["affinity"]) <= 4
        or env["torch_threads"] != len(env["affinity"])
        or env["interop_threads"] != 1
    ):
        raise ValueError("E13 allocated/worker CPU budget mismatch")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "writer.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        allocation = admit_allocation(
            args.root,
            os.environ["JOB_ID"],
            commit,
            maximum_seconds=policy["walltime_seconds"],
        )
        admitted = datetime.fromisoformat(allocation["admitted_at"])
        elapsed = max(0.0, (datetime.now(timezone.utc) - admitted).total_seconds())
        started = time.monotonic() - elapsed
        meta = dict(
            status="running",
            allocation=allocation,
            start=now(),
            job_id=os.environ["JOB_ID"],
            project=os.environ.get("E13_PROJECT"),
            commit=commit,
            tracked_dirty=False,
            host=platform.node(),
            environment=env,
            gpus=1,
            host_memory_gib_requested=64,
            walltime_seconds_requested=policy["walltime_seconds"],
            execution_policy=policy,
        )
        _atomic_json(meta, args.root / "run.json")

        def request_stop(signum: int, frame: Any) -> None:
            global _STOP
            _STOP = True

        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(sig, request_stop)
        try:
            if not torch.cuda.is_available():
                raise ValueError("real pilot requires the approved SCC GPU allocation")
            meta["gpu"] = torch.cuda.get_device_name()
            meta["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
            meta["gpu_capacity_check"] = validate_gpu_capacity(meta["gpu_memory_bytes"])
            cfg = dict(load(UNIT / "config.json"))
            if policy["attempt"] >= 2:
                cfg.update(
                    walltime_seconds=policy["walltime_seconds"],
                    maximum_gpu_hours=policy["walltime_seconds"] / 3600,
                    attempt=policy["attempt"],
                )
            seed = cfg["adapter_seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.use_deterministic_algorithms(True, warn_only=False)
            meta["determinism"] = (
                "strict deterministic algorithms; CUDA/FP16 cross-device equality not assumed"
            )
            result = execute(args.root, cfg, started)
            if metadata_environment() != env:
                raise ValueError("worker environment or CPU budget changed")
            _atomic_json(result, args.root / "report.json")
            meta["status"] = result["status"]
        except InterruptedError as exc:
            meta.update(status="resume_ready", error=str(exc))
            raise SystemExit(75) from exc
        except BaseException as exc:
            meta.update(
                status="failed",
                error=dict(type=type(exc).__name__, message=str(exc)[:3000]),
            )
            raise
        finally:
            meta.update(
                end=now(),
                runtime_seconds=time.monotonic() - started,
                final_environment=metadata_environment(),
            )
            _atomic_json(meta, args.root / "run.json")
        _atomic_json(
            dict(
                report_sha256=digest(args.root / "report.json"),
                run=meta,
                bulk_training_authorized=False,
            ),
            args.root / "manifest.json",
        )
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("E13").info(
            json.dumps(
                dict(
                    status=meta["status"],
                    job_id=meta["job_id"],
                    runtime_seconds=meta["runtime_seconds"],
                )
            )
        )


if __name__ == "__main__":
    main()
