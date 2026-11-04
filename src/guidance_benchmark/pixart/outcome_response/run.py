"""E16 SCC orchestration: matched frozen-backbone residual loss experiment."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
from functools import partial
import json
import logging
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
from typing import Any
from guidance_benchmark.core.io import _atomic_json, _atomic_text, file_sha256
from guidance_benchmark.pixart.outcome_response import core
from guidance_benchmark.pixart.outcome_response.inputs import PairSource
from guidance_benchmark.pixart.outcome_response.reporting import decide, render

UNIT = Path("experiments/E16-outcome-trained-residual")
BASE = Path("results/E16-outcome-trained-residual")
LOG = logging.getLogger("E16")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def config() -> dict[str, Any]:
    return json.loads((UNIT / "config.json").read_text())


def check_dependency(root: Path, index: int, commit: str) -> None:
    if index == 0:
        return
    path = root / "replicate-0/replicate-report.json"
    pointer = path.with_suffix(".sha256.json")
    if not path.is_file() or not pointer.is_file():
        raise ValueError("replicate0 engineering completion required")
    if json.loads(pointer.read_text())["sha256"] != file_sha256(path):
        raise ValueError("replicate0 report integrity mismatch")
    value = json.loads(path.read_text())
    if value["status"] != "replicate_completed" or value["commit"] != commit:
        raise ValueError("same-source engineering-complete replicate0 required")


def check_verification(root: Path, commit: str) -> None:
    path = root / "verification" / commit / "verification.json"
    if not path.is_file():
        raise ValueError("same-commit CPU verification required")
    value = json.loads(path.read_text())
    if (
        value["status"] != "passed"
        or value.get("tests", 0) < 339
        or value["exit_code"] != 0
        or value["commit"] != commit
        or file_sha256(Path(value["log"])) != value["log_sha256"]
    ):
        raise ValueError("passed authenticated same-commit verification required")


def source_hashes() -> dict[str, str]:
    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        Path("scripts/active/run_e16_scc.sh"),
        UNIT / "spec.md",
        UNIT / "config.json",
        UNIT / "input-manifest.json",
    ]
    return {str(p): file_sha256(p) for p in sorted(paths)}


def source_manifest(source: Path) -> dict[str, Any]:
    replicas = []
    for i in range(3):
        s = PairSource(source, i)
        s.verify()
        replicas.append(
            dict(index=i, hashes=s.hashes, alpha=s.alpha, fingerprint=s.fingerprint)
        )
    return dict(unit="E16", source=str(source.resolve()), replicates=replicas)


def synchronized() -> None:
    import torch

    torch.cuda.synchronize()


def pilot(
    backend: Any,
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    store: Any,
    started: float,
    evaluator: Any,
    raw_train: dict[str, Any],
) -> dict[str, Any]:
    import torch
    from guidance_benchmark.pixart.response.storage import Artifacts
    from guidance_benchmark.pixart.student_response.core import (
        student_path,
        compare_state,
    )

    saved = store.read("engineering-pilot", "pt")
    if saved is not None:
        return saved
    pcfg = dict(cfg, adapter_seed=cfg["adapter_seed"] + 100000)
    core.seed(pcfg["adapter_seed"])
    model = core.ResidualAdapter(cfg["alpha"]).cuda()
    item = items[0]
    pair, row = item["pair"], item["row"]
    with torch.no_grad():
        initial = model(core.inputs(pair))
        scalar = cfg["alpha"] * pair["delta"].half().float()
        if not torch.equal(initial, scalar):
            raise ValueError("zero residual scalar mismatch")
        x = pair["student449"].half() + initial.half()
        original = student_path(
            x,
            backend.scheduler,
            lambda z, t: backend.predict_student(row, z, t),
            (449, 224),
        )
        actual = core.differentiable_tail(
            x, backend.scheduler, lambda z, t: backend.predict_student(row, z, t)
        )
        if not torch.allclose(original, actual, atol=1e-4, rtol=1e-3):
            raise ValueError("differentiable tail value mismatch")
    # Check the checkpointed grad-enabled forward too,not only no-grad algebra.
    active = backend.tail(pair, initial.detach().requires_grad_(True), row)
    if not torch.allclose(active.detach(), original, atol=1e-4, rtol=1e-3):
        raise ValueError("grad-enabled frozen tail value mismatch")
    del active
    synchronized()
    calib_started = time.perf_counter()
    weights = core.calibrate(model, items[:8], backend, pcfg)
    synchronized()
    calibration_seconds = time.perf_counter() - calib_started
    synchronized()
    at = time.perf_counter()
    with torch.no_grad():
        backend.tail(pair, pair["response"], row)
    synchronized()
    oracle_seconds = time.perf_counter() - at
    # One representative differentiable microbatch,not promoted to formal weights.
    model.zero_grad(set_to_none=True)
    synchronized()
    at = time.perf_counter()
    values = core.components(model(core.inputs(pair)), item, backend, pcfg)
    loss = (
        values["response"]
        + weights["final"] * values["final"]
        + weights["box"] * values["box"]
    )
    loss.backward()
    synchronized()
    micro_seconds = time.perf_counter() - at
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if (
        not grads
        or any(not torch.isfinite(g).all() for g in grads)
        or not any(g.abs().sum() > 0 for g in grads)
    ):
        raise ValueError("missing/nonfinite real adapter gradient")
    backend.validate_frozen()
    del loss, values, grads
    model.zero_grad(set_to_none=True)
    warm_cfg = dict(pcfg, warm_epochs=1, warm_batch=32)
    warm_store = Artifacts(
        store.root / "pilot-warm", dict(store.fingerprint, pilot="warm")
    )
    synchronized()
    at = time.perf_counter()
    core.warm(
        core.ResidualAdapter(cfg["alpha"]).cuda(), items[:16] * 2, warm_cfg, warm_store
    )
    synchronized()
    warm_batch_seconds = time.perf_counter() - at
    start = core.snapshot(
        model, core._optimizer(model, pcfg), None, "warm", 0, pcfg, []
    )
    # Fresh benchmark namespace prevents a resumed checkpoint being timed as work.
    timing_tag = str(time.time_ns())
    step_times = {}
    for arm in ("mse", "joint"):
        timing_store = Artifacts(
            store.root / "pilot-timing" / timing_tag / arm,
            dict(store.fingerprint, pilot="timing-" + arm),
        )
        synchronized()
        at = time.perf_counter()
        core.finetune(start, items[:8], backend, pcfg, timing_store, arm, weights)
        synchronized()
        step_times[arm] = time.perf_counter() - at
    full_store = Artifacts(
        store.root / "pilot-full", dict(store.fingerprint, pilot="full")
    )
    resume_store = Artifacts(
        store.root / "pilot-resume", dict(store.fingerprint, pilot="resume")
    )
    full = core.finetune(start, items[:16], backend, pcfg, full_store, "joint", weights)
    core.finetune(
        start, items[:16], backend, pcfg, resume_store, "joint", weights, until=1
    )
    recovered = core.finetune(
        start, items[:16], backend, pcfg, resume_store, "joint", weights
    )
    compare_state(full, recovered)
    if full["applied_updates"] != 2:
        raise ValueError("pilot optimizer update skipped")
    training_peak = torch.cuda.max_memory_allocated()
    # Time one complete live scalar image/evaluation on a TRAIN row only.
    synchronized()
    at = time.perf_counter()
    pixels, meta, live = backend.run_method(
        row,
        raw_train["record"]["seed"],
        "tdm_scalar",
        backend.corrector(cfg["alpha"], {}),
        raw_train,
    )
    from guidance_benchmark.pixart.response.trajectory import assert_same

    assert_same(
        torch.from_numpy(live["state"]),
        pair["state"][0].float().cpu(),
        "E16_live_train_state674",
    )
    if meta["initial_noise_sha256"] != raw_train["record"]["initial_noise_sha256"]:
        raise ValueError("pilot live cached noise mismatch")
    evaluator.evaluate(pixels, row)
    from guidance_benchmark.pixart.student.evaluate import clip_condition

    clip_condition(evaluator, pixels, row)
    synchronized()
    render_seconds = time.perf_counter() - at
    from guidance_benchmark.pixart.outcome_response.planning import (
        project_budget,
        memory_peak,
    )

    measured = dict(
        elapsed_seconds=time.monotonic() - started,
        warm_batch_seconds=warm_batch_seconds,
        joint_step_seconds=step_times["joint"],
        mse_step_seconds=step_times["mse"],
        oracle_seconds=oracle_seconds,
        calibration_seconds=calibration_seconds,
        render_score_seconds=render_seconds,
    )
    budget = project_budget(measured, cfg)
    projected = budget["projected_wallclock_seconds"]
    visible = torch.cuda.get_device_properties(0).total_memory
    render_peak = torch.cuda.max_memory_allocated()
    peak = memory_peak(training_peak, render_peak, visible)
    result = dict(
        status="pilot_passed",
        zero_scalar=True,
        tail_parity=True,
        finite_nonzero_adapter_gradients=True,
        frozen_unchanged=True,
        recovery=True,
        micro_seconds=micro_seconds,
        oracle_seconds=oracle_seconds,
        warm_batch_seconds=warm_batch_seconds,
        render_score_seconds=render_seconds,
        projected_wallclock_seconds=projected,
        measured_budget=budget,
        measured_times=measured,
        training_peak_allocated=training_peak,
        render_peak_allocated=render_peak,
        peak_allocated=peak,
        visible_memory=visible,
        weights_temporary=weights,
    )
    store.write("engineering-pilot", "pt", result)
    _atomic_json(result, store.root / "engineering-pilot.json")
    return result


def run(index: int, expected_commit: str, source: Path) -> None:
    import fcntl
    import torch
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.layout.storage import Store
    from guidance_benchmark.pixart.response.storage import Artifacts
    from guidance_benchmark.pixart.student_response.formal_run import student_state
    from guidance_benchmark.pixart.student.evaluate import clip_condition
    from guidance_benchmark.pixart.student.metrics import PlacementEvaluator
    from guidance_benchmark.pixart.student_response.core import validate_gpu_capacity
    from guidance_benchmark.pixart.outcome_response.backend import (
        OutcomeBackend,
        tensors,
    )

    cfg = config()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        commit != expected_commit
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        or not os.environ.get("JOB_ID")
        or os.environ.get("E16_PROJECT") != "cs599bg"
    ):
        raise ValueError("approved clean immutable E16 allocation required")
    if (
        int(os.environ.get("NSLOTS", "0")) != 8
        or torch.get_num_threads() != 2
        or torch.get_num_interop_threads() != 1
    ):
        raise ValueError("E16 allocated/worker CPU mismatch")
    root = BASE / f"replicate-{index}"
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stop_flag = [False]

    def stop() -> bool:
        return stop_flag[0] or time.monotonic() - started > cfg["soft_stop_seconds"]

    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(sig, lambda *_: stop_flag.__setitem__(0, True))
    meta = dict(
        status="running",
        commit=commit,
        replicate=index,
        job_id=os.environ["JOB_ID"],
        start=now(),
        host=platform.node(),
        config=cfg,
        worker_environment=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            python=platform.python_version(),
            torch=torch.__version__,
            modules=os.environ.get("LOADEDMODULES", ""),
        ),
    )
    allocation = root / "allocation.json"
    if allocation.exists() and json.loads(allocation.read_text()) != dict(
        commit=commit, job_id=os.environ["JOB_ID"]
    ):
        raise ValueError(
            "preserve previous allocation; validated remaining-budget resume required"
        )
    _atomic_json(dict(commit=commit, job_id=os.environ["JOB_ID"]), allocation)
    with (root / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _atomic_json(meta, root / "run.json")
        try:
            check_verification(BASE, commit)
            check_dependency(BASE, index, commit)
            if not torch.cuda.is_available():
                raise ValueError("SCC GPU required")
            meta["gpu"] = torch.cuda.get_device_name()
            meta["capacity"] = validate_gpu_capacity(
                torch.cuda.get_device_properties(0).total_memory
            )
            torch.use_deterministic_algorithms(True, warn_only=False)
            source_data = PairSource(source, index)
            manifest = json.loads((UNIT / "input-manifest.json").read_text())
            if source_data.hashes != manifest["replicates"][index]["hashes"]:
                raise ValueError("registered input manifest mismatch")
            rep = cfg["replicates"][index]
            rcfg = dict(
                cfg,
                adapter_seed=rep["adapter_seed"],
                probe_seed=rep["probe_seed"],
                alpha=source_data.alpha,
                replicate=index,
            )
            core.seed(rep["adapter_seed"])
            if cache_path().resolve() != Path(os.environ["E16_HF_HOME"]).resolve():
                raise ValueError("private relocated cache mismatch")
            checked = preflight(cache_path(), Path("data/coco2017-prompts"))
            tdm, info = student_state(
                source / "results/E12-pixart-student-baselines",
                "tdm",
                rep["student_seed"],
            )
            if (
                info["checkpoint_sha256"]
                != source_data.fingerprint["tdm_checkpoint_sha256"]
                or checked["model_sha256"] != source_data.fingerprint["model_sha256"]
            ):
                raise ValueError("frozen base/cache weights changed")
            fp = dict(
                unit="E16",
                config=rcfg,
                sources=source_hashes(),
                input_manifest_sha256=file_sha256(UNIT / "input-manifest.json"),
                base_checkpoint=info["checkpoint_sha256"],
                versions=checked["versions"],
                gpu=meta["gpu"],
            )
            training = Artifacts(root / "training", fp)
            _atomic_json(fp, root / "resolved.json")
            raw = {
                phase: {
                    str(row["image_id"]): source_data.pair(phase, row) for row in rows
                }
                for phase, rows in source_data.rows.items()
            }
            train_rows = source_data.rows["train"]
            dev_rows = source_data.rows["development"]
            backend = OutcomeBackend(
                checked["models"]["teacher"],
                train_rows + dev_rows,
                tdm["models"]["unet"],
                training,
            )
            del tdm
            evaluator = PlacementEvaluator(checked)
            items = [
                dict(pair=tensors(raw["train"][str(row["image_id"])], "cuda"), row=row)
                for row in train_rows
            ]
            meta["setup_seconds"] = time.monotonic() - started
            if index == 0:
                meta["pilot"] = pilot(
                    backend,
                    items,
                    rcfg,
                    training,
                    started,
                    evaluator,
                    raw["train"][str(train_rows[0]["image_id"])],
                )
            trained = core.train_branches(items, backend, rcfg, training, stop)
            initial, weights, states = (
                trained["initial"],
                trained["weights"],
                trained["states"],
            )
            models = {}
            for arm, value in states.items():
                m = core.ResidualAdapter(rcfg["alpha"]).cuda().eval()
                m.load_state_dict(value["model"])
                models["tdm_residual_" + arm] = m
            store = Store(root / "student", dict(fp, scope="student"))
            correct = backend.corrector(rcfg["alpha"], models)
            noise = source_data.seeds["development_noise_seed"]

            # Existing Store methods are used read-only; prevent accidental source writes.
            class ReadOnlyStore(Store):
                def __init__(self, path: Path, fingerprint: dict[str, Any]) -> None:
                    self.root = path
                    self.fingerprint = fingerprint
                    if (
                        json.loads((path / "fingerprint.json").read_text())
                        != fingerprint
                    ):
                        raise ValueError("teacher reference fingerprint mismatch")

                def generated(self, *args: Any, **kwargs: Any) -> None:
                    raise ValueError("original teacher is read-only")

                def scored(self, *args: Any, **kwargs: Any) -> None:
                    raise ValueError("original teacher is read-only")

                def freeze(self, *args: Any, **kwargs: Any) -> None:
                    raise ValueError("original teacher is read-only")

            teacher = ReadOnlyStore(
                source_data.base / "teacher",
                dict(source_data.fingerprint, scope="teacher"),
            )
            from guidance_benchmark.pixart.outcome_response.evaluation import (
                evaluate_pipeline,
            )

            report = evaluate_pipeline(
                store,
                teacher,
                dev_rows,
                noise,
                backend,
                correct,
                raw["development"],
                cfg,
                evaluator.evaluate,
                partial(clip_condition, evaluator),
                [source_data.original_scalar(r) for r in dev_rows],
                stop,
            )
            teacher_report = json.loads(
                (source_data.base / "replicate-report.json").read_text()
            )
            source_data.verify()
            backend.validate_frozen()
            result = dict(
                status="replicate_completed",
                unit="E16",
                replicate=index,
                commit=commit,
                seeds=dict(rep, development_noise_seed=noise),
                methods=report["methods"],
                paired=report["paired"],
                scalar_replay_drift=report["scalar_replay_drift"],
                teacher_clip=teacher_report["teacher"]["original"]["per_seed"][0][
                    "clip"
                ],
                training_updates={k: v["applied_updates"] for k, v in states.items()},
                warm_history=initial["history"],
                fine_history={k: v["history"] for k, v in states.items()},
                weights=weights,
                original_inputs_unchanged=True,
                frozen_base_unchanged=True,
            )
            path = root / "replicate-report.json"
            _atomic_json(result, path)
            _atomic_json(
                {"sha256": file_sha256(path)}, path.with_suffix(".sha256.json")
            )
            meta["status"] = "replicate_completed"
            meta["peak_allocated"] = torch.cuda.max_memory_allocated()
        except BaseException as exc:
            meta.update(
                status=(
                    "resume_ready" if isinstance(exc, InterruptedError) else "failed"
                ),
                error=dict(type=type(exc).__name__, message=str(exc)[:3000]),
            )
            raise
        finally:
            meta.update(end=now(), runtime_seconds=time.monotonic() - started)
            _atomic_json(meta, root / "run.json")


def aggregate(output: Path) -> dict[str, Any]:
    reports = []
    missing = []
    for index in range(3):
        path = BASE / f"replicate-{index}/replicate-report.json"
        try:
            if (
                file_sha256(path)
                != json.loads(path.with_suffix(".sha256.json").read_text())["sha256"]
            ):
                raise ValueError("report integrity mismatch")
            reports.append(json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            missing.append(dict(replicate=index, error=str(exc)))
    result = decide(reports, config())
    result["missing"] = missing
    _atomic_json(result, output / "report.json")
    _atomic_text(render(result), output / "report.md")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight", "run", "aggregate"))
    p.add_argument("--source", type=Path, default=Path.cwd())
    p.add_argument("--replicate", type=int, choices=range(3))
    p.add_argument("--expected-commit")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.action == "preflight":
        _atomic_json(
            source_manifest(a.source), a.output or UNIT / "input-manifest.json"
        )
    elif a.action == "run":
        if a.replicate is None:
            raise ValueError("replicate required")
        run(a.replicate, a.expected_commit, a.source.resolve())
    else:
        aggregate(a.output or BASE / "aggregate")


if __name__ == "__main__":
    main()
