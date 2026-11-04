"""E17 read-only source authentication and bounded SCC diagnostic orchestration."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import gc
import json
import logging
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json, _atomic_text, file_sha256
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.outcome_response.inputs import expected_seed
from guidance_benchmark.pixart.response_geometry import (
    geometry,
    gradient_conflict,
    summarize,
    render,
)

UNIT = Path("experiments/E17-student-response-geometry")
BASE = Path("results/E17-student-response-geometry")
LOG = logging.getLogger("E17")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReadOnlyArtifacts(Artifacts):
    def __init__(self, root: Path) -> None:
        if not (root / "fingerprint.json").is_file():
            raise ValueError("existing source artifact store required")
        self.root = root
        self.fingerprint = json.loads((root / "fingerprint.json").read_text())

    def write(self, key: str, kind: str, value: Any) -> None:
        raise ValueError("source artifacts are read only")


def saved_score(
    root: Path, noise: int, row: dict[str, Any], method: str
) -> dict[str, Any]:
    prefix = root / "units" / str(noise) / str(row["image_id"]) / method

    def path(suffix: str) -> Path:
        return Path(str(prefix) + suffix)

    gp = path(".generated.commit.json")
    sp = path(".scored.commit.json")
    generated = json.loads(gp.read_text())
    scored = json.loads(sp.read_text())
    for suffix, pointer in [
        (".generated.json", generated),
        (".scored.json", scored),
        (".generated.commit.json", scored),
    ]:
        if file_sha256(path(suffix)) != pointer[suffix]:
            raise ValueError("saved score chain mismatch")
    meta = json.loads(path(".generated.json").read_text())
    score = json.loads(path(".scored.json").read_text())
    if (
        meta["row"] != row
        or meta["conditioning_row"] != row
        or meta["method"] != method
        or meta["noise_seed"] != expected_seed("development", noise, row)
    ):
        raise ValueError("saved score row/method/noise mismatch")
    return dict(score=score, generation=meta)


def admission(
    startup: float, geom: float, conflict: float, cfg: dict[str, Any]
) -> dict[str, Any]:
    values = (startup, geom, conflict)
    if any(not math.isfinite(x) or x < 0 for x in values) or geom == 0 or conflict == 0:
        raise ValueError("finite positive pilot throughput required")
    n = len(cfg["replicates"])
    g = n * cfg["development_rows"]
    c = n * 2 * cfg["training_conflict_rows"]
    total = (
        startup
        + cfg["safety_multiplier"] * (g * geom + c * conflict)
        + cfg["finish_reserve_seconds"]
    )
    if total > cfg["admission_seconds"]:
        raise ValueError("measured E17 budget exceeds admitted soft-stop window")
    return dict(
        projected_seconds=total,
        geometry_cases=g,
        conflict_cases=c,
        geometry_case_seconds=geom,
        conflict_case_seconds=conflict,
        projected_setup_seconds=startup,
    )


def fatal_gpu_error(exc: Exception) -> bool:
    markers = (
        "cuda",
        "cublas",
        "cudnn",
        "device-side assert",
        "illegal memory access",
        "out of memory",
    )
    return isinstance(exc, RuntimeError) and any(
        marker in str(exc).lower() for marker in markers
    )


def case_record(
    store: Artifacts,
    key: str,
    identity: dict[str, Any],
    compute: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    try:
        old = store.read(key, "pt")
        if old is None and store.path(key, ".pt").exists():
            raise ValueError("uncommitted case payload preserved")
    except Exception as exc:
        return dict(
            identity,
            status="failed",
            error=dict(
                type=type(exc).__name__,
                message=str(exc)[:700],
                preserved_checkpoint=key,
            ),
        )
    if old is not None:
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("case identity changed")
        return old
    at = time.perf_counter()
    try:
        result = dict(identity, status="complete", **compute())
    except Exception as exc:
        result = dict(
            identity,
            status="failed",
            error=dict(type=type(exc).__name__, message=str(exc)[:700]),
        )
        result["seconds"] = time.perf_counter() - at
        store.write(key, "pt", result)
        if fatal_gpu_error(exc):
            raise
        return result
    result["seconds"] = time.perf_counter() - at
    store.write(key, "pt", result)
    return result


def qa_gate(base: Path, commit: str, minimum: int) -> None:
    p = base / "verification" / commit / "verification.json"
    d = json.loads(p.read_text())
    if (
        d["status"] != "passed"
        or d["exit_code"] != 0
        or d["commit"] != commit
        or d.get("tests", 0) < minimum
        or file_sha256(Path(d["log"])) != d["log_sha256"]
    ):
        raise ValueError("authenticated same-commit complete CPU QA required")


def replicate_seed(config: dict[str, Any], index: int) -> int:
    if (
        config.get("replicate") != index
        or index < 0
        or index >= len(config["replicates"])
    ):
        raise ValueError("frozen replicate identity mismatch")
    value = config["replicates"][index]
    if value["index"] != index:
        raise ValueError("frozen replicate ordering mismatch")
    return int(value["student_seed"])


def pin_sources(source: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    source = source.resolve()
    files = {}

    def pin(p: Path) -> None:
        if not p.resolve().is_relative_to(source):
            raise ValueError("source path escape")
        files[str(p)] = file_sha256(p)

    for p in [
        source / "experiments/E16-outcome-trained-residual/input-manifest.json",
        source / "experiments/E16-outcome-trained-residual/config.json",
        source / "experiments/E16-outcome-trained-residual/final-report/manifest.json",
    ]:
        pin(p)
    for i in cfg["replicates"]:
        r = source / "results/E16-outcome-trained-residual" / f"replicate-{i}"
        for name in [
            "resolved.json",
            "run.json",
            "replicate-report.json",
            "replicate-report.sha256.json",
            "training/fingerprint.json",
            "student/fingerprint.json",
        ]:
            pin(r / name)
        report = json.loads((r / "replicate-report.json").read_text())
        if (
            report["status"] != "replicate_completed"
            or file_sha256(r / "replicate-report.json")
            != json.loads((r / "replicate-report.sha256.json").read_text())["sha256"]
        ):
            raise ValueError("incomplete E16 source")
        for phase, pos, stem in [
            ("warm", 30, "epoch"),
            ("mse", 64, "step"),
            ("joint", 64, "step"),
        ]:
            p = r / "training" / phase / f"{stem}-{pos:03d}"
            ptr = Path(str(p) + ".commit.json")
            pin(ptr)
            data = json.loads(ptr.read_text())
            pt = Path(str(p) + ".pt")
            pin(pt)
            if files[str(pt)] != data["sha256"]:
                raise ValueError("E16 checkpoint hash mismatch")
        rowsroot = (
            source / "results/E14-student-response-training" / f"replicate-{i}" / "data"
        )
        for phase in ["train", "development"]:
            p = rowsroot / (phase + ".jsonl")
            pin(p)
            rows = [json.loads(x) for x in p.read_text().splitlines() if x]
            if phase == "train":
                for row in rows[: cfg["training_conflict_rows"]]:
                    prefix = r / "training/targets" / str(row["image_id"])
                    for suffix in [".npz", ".commit.json"]:
                        pin(Path(str(prefix) + suffix))
            else:
                noise = report["seeds"]["development_noise_seed"]
                for row in rows:
                    for method in cfg["methods"]:
                        saved_score(r / "student", noise, row, method)
                        prefix = (
                            r
                            / "student/units"
                            / str(noise)
                            / str(row["image_id"])
                            / method
                        )
                        for suffix in [
                            ".generated.json",
                            ".generated.commit.json",
                            ".scored.json",
                            ".scored.commit.json",
                        ]:
                            pin(Path(str(prefix) + suffix))
    return dict(unit="E17", source=str(source), files=files)


def verify_sources(manifest: dict[str, Any]) -> None:
    for name, sha in manifest["files"].items():
        if file_sha256(Path(name)) != sha:
            raise ValueError("registered E17 source changed: " + name)


def records_from(store: Artifacts) -> list[dict[str, Any]]:
    keys = {
        str(p.relative_to(store.root))[:-3]
        for p in (store.root / "cases").rglob("*.pt")
    }
    keys.update(
        str(p.relative_to(store.root))[:-12]
        for p in (store.root / "cases").rglob("*.commit.json")
    )
    result = []
    for key in sorted(keys):
        try:
            value = store.read(key, "pt")
            if value is None:
                raise ValueError("uncommitted case payload preserved")
            result.append(value)
        except Exception as exc:
            parts = key.split("/")
            identity = dict(
                phase=parts[1], replicate=int(parts[2]), image_id=int(parts[-1])
            )
            if identity["phase"] == "conflict":
                identity["snapshot"] = parts[3]
            result.append(
                dict(
                    identity,
                    status="failed",
                    error=dict(
                        type=type(exc).__name__,
                        message=str(exc)[:700],
                        preserved_checkpoint=key,
                    ),
                )
            )
    return result


def aggregate(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    store = ReadOnlyArtifacts(root)
    report = summarize(records_from(store), cfg)
    _atomic_json(report, root / "report.json")
    _atomic_text(render(report), root / "report.md")
    return report


def run(source: Path, commit: str) -> None:
    cfg = json.loads((UNIT / "config.json").read_text())
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        actual != commit
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        or not os.environ.get("JOB_ID")
        or os.environ.get("E17_PROJECT") != cfg["project"]
        or int(os.environ.get("NSLOTS", "0")) != 8
    ):
        raise ValueError("clean approved immutable eight-slot allocation required")
    if torch.get_num_threads() != 2 or torch.get_num_interop_threads() != 1:
        raise ValueError("two-worker/one-interop guard required")
    qa_gate(BASE, commit, cfg["minimum_tests"])
    if not torch.cuda.is_available():
        raise ValueError("SCC GPU required")
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.outcome_response.backend import (
        OutcomeBackend,
        tensors,
    )
    from guidance_benchmark.pixart.outcome_response import core
    from guidance_benchmark.pixart.outcome_response.inputs import PairSource
    from guidance_benchmark.pixart.student_response.formal_run import student_state
    from guidance_benchmark.pixart.student_response.core import validate_gpu_capacity

    source = source.resolve()
    manifest = json.loads((UNIT / "input-manifest.json").read_text())
    verify_sources(manifest)
    if (
        str(source) != manifest["source"]
        or cache_path().resolve() != Path(os.environ["E17_HF_HOME"]).resolve()
    ):
        raise ValueError("source/cache relocation mismatch")
    gpu = torch.cuda.get_device_name()
    visible = torch.cuda.get_device_properties(0).total_memory
    validate_gpu_capacity(visible)
    torch.use_deterministic_algorithms(True, warn_only=False)
    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        UNIT / "spec.md",
        UNIT / "config.json",
        UNIT / "input-manifest.json",
        Path("scripts/active/run_e17_scc.sh"),
    ]
    fp = dict(
        unit="E17",
        commit=commit,
        job_id=os.environ["JOB_ID"],
        config=cfg,
        sources={str(p): file_sha256(p) for p in paths},
        gpu=gpu,
        torch=torch.__version__,
    )
    BASE.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stop = [False]
    for sig in [signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2]:
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))

    def boundary() -> None:
        if stop[0] or time.monotonic() - started > cfg["soft_stop_seconds"]:
            raise InterruptedError(
                (
                    "atomic diagnostic case ready; "
                    "validate remaining budget before a new allocation"
                )
            )

    meta = dict(
        status="running",
        start=now(),
        job_id=os.environ["JOB_ID"],
        commit=commit,
        host=platform.node(),
        gpu=gpu,
        config=cfg,
        torch_threads=2,
        interop_threads=1,
        affinity=sorted(os.sched_getaffinity(0)),
        modules=os.environ.get("LOADEDMODULES", ""),
    )
    with (BASE / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Artifacts(BASE, fp)
        _atomic_json(meta, BASE / "run.json")
        try:
            checked = preflight(cache_path(), Path("data/coco2017-prompts"))
            meta["versions"] = checked["versions"]
            e16_manifest = json.loads(
                (
                    source
                    / "experiments/E16-outcome-trained-residual/input-manifest.json"
                ).read_text()
            )
            for i in cfg["replicates"]:
                boundary()
                setup_at = time.monotonic()
                src = PairSource(source, i)
                if src.hashes != e16_manifest["replicates"][i]["hashes"]:
                    raise ValueError("frozen E14 input identities changed")
                e16 = source / "results/E16-outcome-trained-residual" / f"replicate-{i}"
                resolved = json.loads((e16 / "resolved.json").read_text())
                rcfg = resolved["config"]
                oldreport = json.loads((e16 / "replicate-report.json").read_text())
                training = ReadOnlyArtifacts(e16 / "training")
                if training.fingerprint != resolved:
                    raise ValueError("E16 training source mismatch")
                tdm, info = student_state(
                    source / "results/E12-pixart-student-baselines",
                    "tdm",
                    replicate_seed(rcfg, i),
                )
                if (
                    info["checkpoint_sha256"]
                    != src.fingerprint["tdm_checkpoint_sha256"]
                    or checked["model_sha256"] != src.fingerprint["model_sha256"]
                ):
                    raise ValueError("frozen model hash changed")
                train = src.rows["train"][: cfg["training_conflict_rows"]]
                dev = src.rows["development"]
                backend = OutcomeBackend(
                    checked["models"]["teacher"],
                    train + dev,
                    tdm["models"]["unet"],
                    training,
                )
                del tdm
                models = {}
                for phase, pos, stem in [
                    ("warm", 30, "epoch"),
                    ("mse", 64, "step"),
                    ("joint", 64, "step"),
                ]:
                    state = training.read(f"{phase}/{stem}-{pos:03d}", "pt")
                    if (
                        state is None
                        or state["config"] != rcfg
                        or state["phase"] != phase
                        or state["position"] != pos
                    ):
                        raise ValueError("invalid frozen E16 snapshot")
                    model = (
                        core.ResidualAdapter(src.alpha)
                        .cuda()
                        .eval()
                        .requires_grad_(False)
                    )
                    model.load_state_dict(state["model"], strict=True)
                    models[phase] = model
                core.seed(rcfg["adapter_seed"])
                weights = oldreport["weights"]
                geo_times = []
                conf_times = []
                setup_elapsed = time.monotonic() - setup_at

                def do_geometry(row: dict[str, Any]) -> dict[str, Any]:
                    pair = tensors(src.pair("development", row), "cuda")
                    x = core.inputs(pair)
                    with torch.no_grad():
                        corrections = {
                            "tdm_scalar": src.alpha * x[:, 4:],
                            "tdm_residual_mse": models["mse"](x),
                            "tdm_residual_joint": models["joint"](x),
                        }
                    measured = geometry(
                        corrections,
                        pair["response"],
                        lambda r: backend.tail(pair, r, row),
                        row["box_xyxy_512"],
                        tuple(cfg["fd_steps"]),
                    )
                    for method, value in measured.items():
                        saved = saved_score(
                            e16 / "student",
                            src.seeds["development_noise_seed"],
                            row,
                            method,
                        )
                        if not math.isclose(
                            value["endpoint_mse"],
                            saved["generation"]["response_mse"],
                            abs_tol=1e-6,
                            rel_tol=1e-4,
                        ):
                            raise ValueError(
                                "correction replay differs from original E16 result"
                            )
                        value.update(
                            saved_iou=float(saved["score"]["max_target_iou"]),
                            saved_detection_count=saved["score"][
                                "target_detection_count"
                            ],
                            saved_clip=saved["score"]["clip"],
                        )
                    backend.validate_frozen()
                    return dict(methods=measured)

                def do_conflict(row: dict[str, Any], snapshot: str) -> dict[str, Any]:
                    pair = tensors(src.pair("train", row), "cuda")
                    with torch.no_grad():
                        r = models[snapshot](core.inputs(pair))
                    r = r.detach().requires_grad_(True)
                    loss = core.components(r, dict(pair=pair, row=row), backend, rcfg)
                    value = gradient_conflict(loss, r, weights, cfg["gradient_scale"])
                    backend.validate_frozen()
                    return dict(metrics=value)

                for n, row in enumerate(dev):
                    boundary()
                    identity = dict(
                        phase="geometry", replicate=i, image_id=row["image_id"]
                    )
                    rec = case_record(
                        store,
                        f"cases/geometry/{i}/{row['image_id']}",
                        identity,
                        lambda row=row: do_geometry(row),
                    )
                    geo_times.append(rec["seconds"])
                    if i == 0 and n == 1:
                        for row2 in train[:2]:
                            boundary()
                            ident = dict(
                                phase="conflict",
                                replicate=i,
                                image_id=row2["image_id"],
                                snapshot="warm",
                            )
                            c = case_record(
                                store,
                                f"cases/conflict/{i}/warm/{row2['image_id']}",
                                ident,
                                lambda row2=row2: do_conflict(row2, "warm"),
                            )
                            conf_times.append(c["seconds"])
                            if c["status"] != "complete":
                                raise ValueError("pilot conflict case failed; no bulk")
                        if rec["status"] != "complete" or any(
                            r["status"] != "complete" for r in records_from(store)
                        ):
                            raise ValueError("pilot geometry case failed; no bulk")
                        meta["admission"] = admission(
                            (time.monotonic() - started) * len(cfg["replicates"]),
                            float(np.mean(geo_times)),
                            float(np.mean(conf_times)),
                            cfg,
                        )
                        if torch.cuda.max_memory_allocated() + 2 * 1024**3 > visible:
                            raise ValueError(
                                "insufficient measured GPU memory headroom"
                            )
                        _atomic_json(meta, BASE / "run.json")
                for snapshot in ["warm", "joint"]:
                    for row in train:
                        boundary()
                        identity = dict(
                            phase="conflict",
                            replicate=i,
                            image_id=row["image_id"],
                            snapshot=snapshot,
                        )
                        case_record(
                            store,
                            f"cases/conflict/{i}/{snapshot}/{row['image_id']}",
                            identity,
                            lambda row=row, snapshot=snapshot: do_conflict(
                                row, snapshot
                            ),
                        )
                src.verify()
                backend.validate_frozen()
                models.clear()
                backend = None
                training = None
                gc.collect()
                torch.cuda.empty_cache()
                LOG.info("replicate_finished %s setup_seconds %.3f", i, setup_elapsed)
            verify_sources(manifest)
            report = aggregate(BASE, cfg)
            meta["status"] = "completed" if report["complete"] else "incomplete"
        except BaseException as exc:
            meta.update(
                status=(
                    "resume_ready" if isinstance(exc, InterruptedError) else "failed"
                ),
                error=dict(type=type(exc).__name__, message=str(exc)[:1000]),
            )
            aggregate(BASE, cfg)
            raise
        finally:
            meta.update(
                end=now(),
                runtime_seconds=time.monotonic() - started,
                peak_memory_bytes=torch.cuda.max_memory_allocated(),
            )
            _atomic_json(meta, BASE / "run.json")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["preflight", "run", "aggregate"])
    p.add_argument("--source", type=Path, default=Path.cwd())
    p.add_argument("--expected-commit")
    a = p.parse_args()
    cfg = json.loads((UNIT / "config.json").read_text())
    if a.action == "preflight":
        _atomic_json(pin_sources(a.source, cfg), UNIT / "input-manifest.json")
    elif a.action == "run":
        run(a.source, a.expected_commit)
    else:
        aggregate(BASE, cfg)


if __name__ == "__main__":
    main()
