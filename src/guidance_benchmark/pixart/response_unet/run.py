"""E19 SCC entrypoint (`run --replicate i`) and CPU-only aggregation (`aggregate`)."""

from __future__ import annotations
import argparse
import fcntl
import hashlib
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
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.student_costate.core import read_e14_pairs
from guidance_benchmark.pixart.student_costate.run import e14_inputs
from guidance_benchmark.pixart.student_response.formal import load
from guidance_benchmark.pixart.student_response.formal_run import admit, now, student_state

BASE = Path("results/E19-layout-aware-response-adapter")
BASE20 = Path("results/E20-gad-trained-response-adapter")
BASE21 = Path("results/E21-teacher-free-response-inputs")
BASE22 = Path("results/E22-fresh-prompts-and-student-optimization")
BASE23 = Path("results/E23-quality-wall-and-repair-oracle")
BASE24 = Path("results/E24-first-interval-response-oracles")
BASE25 = Path("results/E25-scene-anchored-response-oracles")
BASE26 = Path("results/E26-masked-b-learnability-checks")
BASE27 = Path("results/E27-stronger-masked-target-headroom")
PUSH_UNITS = {"m3": Path("experiments/M3-first-push-training-data"), "e28": Path("experiments/E28-first-push-network"),
              "e29": Path("experiments/E29-second-push-network"), "e30": Path("experiments/E30-learned-push-fresh-confirmation"),
              "e31": Path("experiments/E31-larger-push-network"), "e32": Path("experiments/E32-network-plus-m1"),
              "e33": Path("experiments/E33-outcome-trained-push"), "e34": Path("experiments/E34-softened-combination"),
              "e35": Path("experiments/E35-background-protected-combination"),
              "e36": Path("experiments/E36-m1-relative-confirmation"),
              "e37": Path("experiments/E37-closed-set-confirmation"),
              "e38": Path("experiments/E38-clean-background-large-confirmation"),
              "e39": Path("experiments/E39-completeness-checks"),
              "e40": Path("experiments/E40-matched-latency-quality"),
              "e41": Path("experiments/E41-matched-teacher"),
              "a16": Path("experiments/A16-generation-traces"),
              "e42": Path("experiments/E42-fenced-teacher"),
              "a17": Path("experiments/A17-matched-teacher-trace"),
              "a18": Path("experiments/A18-table-teacher-trace"),
              "a21": Path("experiments/A21-fenced-teacher-trace"),
              "a23": Path("experiments/A23-animation-traces"),
              "e49": Path("experiments/E49-run-b-background-kept-nudges"),
              "e50": Path("experiments/E50-run-b-push-only"),
              "a26": Path("experiments/A26-push-only-traces"),
              "a27": Path("experiments/A27-run-a-failure-trace"),
              "a28": Path("experiments/A28-hydrant-full-trace"),
              "a31": Path("experiments/A31-generation-strips"),
              "a32": Path("experiments/A32-hydrant-strips"),
              "a25": Path("experiments/A25-edit-region-seams"),
              "a29": Path("experiments/A29-all-seams"),
              "e51": Path("experiments/E51-sphere-guided-teacher"),
              "e52": Path("experiments/E52-sphere-runb-push"),
              "e53": Path("experiments/E53-sphere-runa-push"),
              "a30": Path("experiments/A30-sphere-animation-traces"),
              "e44": Path("experiments/E44-early-nudges-push-only"),
              "e45": Path("experiments/E45-run-a-push"),
              "e43": Path("experiments/E43-anchored-teacher"),
              "e46": Path("experiments/E46-run-a-evaluation"),
              "e47": Path("experiments/E47-run-a-student-variants"),
              "e48": Path("experiments/E48-run-b-completion"), "e54": Path("experiments/E54-background-kept-teachers"),
              "e55": Path("experiments/E55-copy-schedule-check"), "e56": Path("experiments/E56-ladder-run-b"),
              "e57": Path("experiments/E57-ladder-run-a"), "e58": Path("experiments/E58-whole-image-push"),
              "e59": Path("experiments/E59-shifted-teacher-windows"),
              "e60": Path("experiments/E60-shifted-window-students"), "e61": Path("experiments/E61-window-ladders"),
              "e61r": Path("experiments/E61-window-ladders/regions-fix")}
E38_TUNE_SETS = {"B": "e35", "C": "e36", "D": "e37"}  # used row set -> unit whose confirm stores hold its teacher, M1 and full_p075


def push_parts(push: str) -> tuple[str, str, int]:
    """'m3-pilot' | 'm3-shard-K' | 'e28' | 'e29-data-shard-K' | 'e29' | 'e30' -> (unit, approval mode, shard or -1)."""
    unit = push.split("-")[0]
    if push == "m3-pilot":
        return unit, "pilot", -1
    if push.startswith("m3-shard-"):
        return unit, "full", int(push.rsplit("-", 1)[1])
    if push.startswith(("e29-data-shard-", "e31-data-shard-", "e45-data-shard-", "e52-data-shard-", "e53-data-shard-", "e60-data-shard-")):
        return unit, "data", int(push.rsplit("-", 1)[1])
    if push in ("e34-fresh", "e35"):
        return unit, "fresh", -1
    if push.startswith(("e60-", "e61-", "e61r-")) and len(push.split("-")) == 3 and push.split("-")[1] in ("B", "C", "D", "E") and push[-1] in "0123":
        return unit, "matched", int(push[-1])  # e60-<window>-<shard>, e61-<window>-<shard>
    if push in ("e51-tune-B", "e59-tune-B"):
        return unit, "tune", 0
    if push.startswith("e38-tune-") and push[-1] in E38_TUNE_SETS:
        return unit, "tune", "BCD".index(push[-1])
    if push.startswith("e38-confirm-") and push.rsplit("-", 1)[1] in ("0", "1", "2", "3"):
        return unit, "confirm38", int(push.rsplit("-", 1)[1])
    if push in ("a16-trace", "a17-trace", "a18-trace", "a21-trace", "a23-trace", "a26-trace", "a27-trace", "a28-trace", "a30-trace", "a31-trace", "a32-trace"):
        return unit, "trace", -1
    if push.startswith(("e41-", "e42-", "e43-", "e44-", "e46-", "e47-", "e48-", "e49-", "e50-", "a25-", "a29-", "e51-", "e52-", "e53-", "e54-", "e55-", "e56-", "e57-", "e58-")) and push.rsplit("-", 1)[1] in ("0", "1", "2", "3"):
        return unit, "matched", int(push.rsplit("-", 1)[1])
    if push.startswith("e40-") and push.rsplit("-", 1)[1] in ("0", "1", "2"):
        return unit, "ladder", int(push.rsplit("-", 1)[1])
    if push.startswith(("e39-a-", "e39-b-")):
        part, k = push.split("-")[1], int(push.rsplit("-", 1)[1])
        if k not in (range(4) if part == "a" else range(2)):
            raise ValueError("unregistered push command: " + push)
        return unit, f"part_{part}", k
    if push in ("e35-confirm", "e36", "e37"):
        return unit, "confirm", -1
    if push == "e33-pilot":
        return unit, "pilot", -1
    if push == "e33-train":
        return unit, "train", -1
    if push in ("e28", "e29", "e30", "e31", "e32", "e33", "e34"):
        return unit, "eval", -1
    raise ValueError("unregistered push command: " + push)


def push_root(push: str, index: int) -> Path:
    from guidance_benchmark.pixart.response_unet import pushdata

    unit, mode, shard = push_parts(push)
    if unit == "m3":
        return pushdata.OUT / ("pilot" if mode == "pilot" else f"shard-{shard}")
    if mode == "data":
        if unit == "e45":
            return pushdata.OUT45 / f"shard-{shard}"
        if unit == "e60":
            return pushdata.OUT60 / f"shard-{shard}"
        if unit in ("e52", "e53"):
            return (pushdata.OUT52 if unit == "e52" else pushdata.OUT53) / f"shard-{shard}"
        return pushdata.OUT / f"ext-shard-{shard}" if unit == "e31" else pushdata.OUT2 / f"shard-{shard}"
    if mode == "fresh":
        return Path("results") / PUSH_UNITS[unit].name / f"fresh-replicate-{index}"
    if mode == "confirm":
        return Path("results") / PUSH_UNITS[unit].name / f"confirm-replicate-{index}"
    if mode == "tune":
        return Path("results") / PUSH_UNITS[unit].name / f"tune-{'BCD'[shard]}-replicate-{index}"
    if mode == "trace":
        return Path("results") / PUSH_UNITS[unit].name
    if mode == "matched" and unit == "e61r":  # regions-only rebuild for finished E61 slices, written to its own folder
        return Path("results") / PUSH_UNITS["e61"].name / "regions-fix" / push.split("-")[1] / f"confirm-replicate-{index}" / f"shard-{shard}"
    if mode == "matched" and unit in ("e60", "e61"):
        return Path("results") / PUSH_UNITS[unit].name / push.split("-")[1] / f"confirm-replicate-{index}" / f"shard-{shard}"
    if mode == "matched":
        return Path("results") / PUSH_UNITS[unit].name / f"confirm-replicate-{index}" / f"shard-{shard}"
    if mode == "ladder":
        return Path("results") / PUSH_UNITS[unit].name / f"confirm-replicate-{index}" / f"shard-{shard}"
    if mode in ("part_a", "part_b"):
        return Path("results") / PUSH_UNITS[unit].name / mode.replace("_", "-") / f"confirm-replicate-{index}" / f"shard-{shard}"
    if mode == "confirm38":
        return Path("results") / PUSH_UNITS[unit].name / f"confirm-replicate-{index}" / f"shard-{shard}"
    if unit == "e33" and mode in ("pilot", "train"):
        return Path("results") / PUSH_UNITS[unit].name / (f"pilot-replicate-{index}" if mode == "pilot" else f"train-replicate-{index}")
    return Path("results") / PUSH_UNITS[unit].name / f"replicate-{index}"
_STOP = False
EXTENSION_WALLTIME = 3600


def soft_stop_for(push: str | None, cfg: dict[str, Any], extension: bool = False) -> float:
    """Graceful-stop time. E33 training and the E60 shared data build run under h_rt 24h with their unit's own (resumable) stop."""
    if extension:
        return EXTENSION_WALLTIME - 300
    if push and push_parts(push)[0] == "e33" and push_parts(push)[1] in ("pilot", "train"):
        return load(PUSH_UNITS["e33"] / "config.json")["soft_stop_seconds"]
    if push and push_parts(push)[:2] == ("e60", "data"):
        return load(PUSH_UNITS["e60"] / "config.json")["soft_stop_seconds"]
    return cfg["soft_stop_seconds"]


def check_approval(index: int, cfg: dict[str, Any], unit: str = "e19") -> dict[str, Any]:
    path = ({"e20": Path("experiments/E20-gad-trained-response-adapter"), "e21": Path("experiments/E21-teacher-free-response-inputs"), "e22": Path("experiments/E22-fresh-prompts-and-student-optimization"), "e23": Path("experiments/E23-quality-wall-and-repair-oracle"), "e24": Path("experiments/E24-first-interval-response-oracles"), "e25": Path("experiments/E25-scene-anchored-response-oracles"), "e26": Path("experiments/E26-masked-b-learnability-checks"), "e27": Path("experiments/E27-stronger-masked-target-headroom"), **PUSH_UNITS}.get(unit, core.UNIT)) / "approval.json"
    if not path.exists():
        raise PermissionError(f"explicit user approval of the exact {unit.upper()} resources required")
    plan = load(path)
    if (
        plan.get("status") != f"approved_{unit}"
        or index not in plan.get("replicates", [])
        or plan.get("walltime_seconds") != cfg["walltime_seconds"]
    ):
        raise PermissionError("E19 approval does not cover this replicate/resources")
    return plan


def source_hashes() -> dict[str, str]:
    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        *Path("src/guidance_benchmark/core").glob("*.py"),
        core.UNIT / "spec.md",
        core.UNIT / "config.json",
        Path("scripts/active/run_e19_scc.sh"),
        Path("scripts/active/run_e19_extension_scc.sh"),
        core.UNIT / "addendum-gad-grid.md",
        Path("experiments/E20-gad-trained-response-adapter/spec.md"),
        Path("scripts/active/run_e20_scc.sh"),
        Path("experiments/E21-teacher-free-response-inputs/spec.md"),
        Path("scripts/active/run_e21_scc.sh"),
        Path("experiments/E22-fresh-prompts-and-student-optimization/spec.md"),
        Path("experiments/E22-fresh-prompts-and-student-optimization/config.json"),
        Path("scripts/active/run_e22_scc.sh"),
        Path("experiments/E23-quality-wall-and-repair-oracle/spec.md"),
        Path("experiments/E23-quality-wall-and-repair-oracle/config.json"),
        Path("scripts/active/run_e23_scc.sh"),
        Path("experiments/E24-first-interval-response-oracles/spec.md"),
        Path("experiments/E24-first-interval-response-oracles/config.json"),
        Path("scripts/active/run_e24_scc.sh"),
        Path("experiments/E25-scene-anchored-response-oracles/spec.md"),
        Path("experiments/E25-scene-anchored-response-oracles/config.json"),
        Path("scripts/active/run_e25_scc.sh"),
        Path("experiments/E26-masked-b-learnability-checks/spec.md"),
        Path("experiments/E26-masked-b-learnability-checks/config.json"),
        Path("scripts/active/run_e26_scc.sh"),
        Path("experiments/E27-stronger-masked-target-headroom/spec.md"),
        Path("experiments/E27-stronger-masked-target-headroom/config.json"),
        Path("scripts/active/run_e27_scc.sh"),
        *[u / n for u in PUSH_UNITS.values() for n in ("spec.md", "config.json") if (u / n).exists()],  # E32 jobs 8992440-2 failed on a not-yet-written config
        Path("scripts/active/run_push_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths)}


def run(index: int, expected_commit: str, extension: bool = False, e20: bool = False, free: bool = False, e22: str = "", e23: bool = False, e24: bool = False, e25: str = "", e26: bool = False, e27: bool = False, push: str = "") -> None:
    """Primary E19 replicate, (extension=True) the TDM/GAD grid addendum, (e20=True) E20, (free=True) E21, E22 (e22="tune"/"fresh"), (e23=True) E23, (e24=True) E24, E25 (e25="stage0"/"oracles"), (e26=True) E26, or (e27=True) E27."""
    import numpy as np
    import torch
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.student.evaluate import clip_condition
    from guidance_benchmark.pixart.student.metrics import PlacementEvaluator
    from guidance_benchmark.pixart.student_response.core import validate_gpu_capacity
    from guidance_benchmark.pixart.student_response.run import metadata_environment
    from guidance_benchmark.pixart.response_unet import anchored, headroom, learnable, oracle, wall

    cfg = core.config()
    plan = check_approval(index, cfg, "e20" if e20 else "e21" if free else "e22" if e22 else "e23" if e23 else "e24" if e24 else "e25" if e25 else "e26" if e26 else "e27" if e27 else push_parts(push)[0] if push else "e19")
    if push and push_parts(push)[1] not in plan.get("modes", []):
        raise PermissionError(f"approval does not cover {push!r}")
    if e22 and e22 not in plan.get("modes", []):
        raise PermissionError(f"E22 approval does not cover mode {e22!r}")
    if extension and plan.get("extension", {}).get("walltime_seconds") != EXTENSION_WALLTIME or extension and index not in plan["extension"].get("replicates", []):
        raise PermissionError("E19 extension approval does not cover this replicate/resources")
    soft_stop = soft_stop_for(push, cfg, extension)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if commit != expected_commit or dirty or not os.environ.get("JOB_ID") or os.environ.get("E19_APPROVED") != "1":
        raise ValueError("approved immutable SCC E19 job required")
    env = metadata_environment()
    if int(os.environ.get("NSLOTS", "0")) != 8 or not 1 <= len(env["affinity"]) <= 4:
        raise ValueError("E19 allocated/worker CPU budget mismatch")
    if push:
        root = push_root(push, index)
    elif e27:
        root = BASE27 / f"replicate-{index}"
    elif e26:
        root = BASE26 / f"replicate-{index}"
    elif e25:
        if e25 == "stage0" and index != 0:
            raise ValueError("E25 Stage 0 runs on replicate 0 only")
        root = BASE25 / ("stage0" if e25 == "stage0" else f"replicate-{index}")
    elif e24:
        root = BASE24 / f"replicate-{index}"
    elif e23:
        root = BASE23 / f"replicate-{index}"
    elif e22:
        root = BASE22 / ("tuning" if e22 == "tune" else f"replicate-{index}")
    else:
        root = BASE20 / f"replicate-{index}" if e20 else BASE21 / f"replicate-{index}" if free else BASE / (f"extension-{index}" if extension else f"replicate-{index}")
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
            walltime_seconds_requested=EXTENSION_WALLTIME if extension else cfg["walltime_seconds"],
            mode="e20" if e20 else "e21" if free else f"e22-{e22}" if e22 else "e23" if e23 else "e24" if e24 else f"e25-{e25}" if e25 else "e26" if e26 else "e27" if e27 else push if push else "extension" if extension else "primary",
        )
        _atomic_json(meta, root / "run.json")

        def request_stop(signum: int, frame: Any) -> None:
            global _STOP
            _STOP = True

        for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(sig, request_stop)

        def stop() -> bool:
            return _STOP or time.monotonic() - started >= soft_stop

        try:
            if not torch.cuda.is_available():
                raise ValueError("E19 requires the approved SCC GPU allocation")
            meta["gpu"] = torch.cuda.get_device_name()
            meta["gpu_capacity_check"] = validate_gpu_capacity(torch.cuda.get_device_properties(0).total_memory)
            if extension or e20 or free or e22 or e23 or e24 or e25 or e26 or e27 or push:
                # Paired contrasts with the primary run need identical FP16 kernels.
                primary_gpu = load(BASE / f"replicate-{index}" / "run.json").get("gpu")
                if meta["gpu"] != primary_gpu:
                    raise ValueError(f"{meta['mode']} GPU {meta['gpu']!r} differs from primary run GPU {primary_gpu!r}")
            rep = cfg["replicates"][index]
            random.seed(rep["adapter_seed"])
            np.random.seed(rep["adapter_seed"])
            torch.manual_seed(rep["adapter_seed"])
            torch.use_deterministic_algorithms(True, warn_only=False)
            source = e14_inputs(index)
            _, e14_development = read_e14_pairs(source["pairs"], source["rows"], rep, lambda: False)
            if source["fingerprint"]["config"]["replicates"][index] != rep:
                raise ValueError("E19 replicate seeds differ from E14")
            expected_cache = os.environ.get("E19_HF_HOME", "")
            if not Path(expected_cache).is_absolute() or cache_path().resolve() != Path(expected_cache).resolve():
                raise ValueError("job-local E19_HF_HOME must match resolved HF_HOME before asset access")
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
            e19_root = BASE / f"replicate-{index}"
            e19_fingerprint = load(e19_root / "resolved.json")["fingerprint"] if extension or e20 or free or e22 else None
            push_rows: list[dict[str, Any]] = []
            if push:
                from guidance_benchmark.pixart.response_unet import pushdata

                unit_p, mode_p, shard_p = push_parts(push)
                if unit_p == "m3" or mode_p == "data":
                    n_pool = load(PUSH_UNITS["e31"] / "config.json")["n_pool"] if unit_p in ("e31", "e45", "e52", "e53", "e60") else load(PUSH_UNITS["m3"] / "config.json")["n_prompts"]
                    pool = pushdata.train_pool(n_pool)
                    if unit_p == "e31":
                        if [r["image_id"] for r in pool[:4096]] != [r["image_id"] for r in pushdata.train_pool(4096)]:
                            raise ValueError("E31 pool prefix differs from M3")
                        if index != pushdata.ext_shard_replicate(shard_p):
                            raise ValueError("extension shard K must run with the replicate (K mod 6) mod 3 student")
                        push_indices = pushdata.ext_shard_indices(shard_p)
                    elif unit_p in ("e45", "e52", "e53", "e60"):
                        if index != pushdata.ext_shard_replicate(shard_p):
                            raise ValueError("E45 data shard K must run with the replicate (K mod 6) mod 3 student")
                        push_indices = pushdata.e45_shard_indices(n_pool, shard_p)
                    elif mode_p == "pilot":
                        if index != 0:
                            raise ValueError("M3 pilot runs on replicate 0")
                        push_indices = list(range(load(PUSH_UNITS["m3"] / "config.json")["pilot_prompts"]))
                    else:
                        if index != shard_p % 3:
                            raise ValueError("shard k must run with the replicate k mod 3 student")
                        push_indices = pushdata.shard_indices(len(pool), shard_p)
                    push_rows = [pool[i] for i in push_indices]
                elif unit_p == "e30" or mode_p == "fresh":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh30
                    from guidance_benchmark.studies.box_conditioned.data import check_confirmation, eligible, study_rows

                    push_rows = study_rows(eligible())[: fresh30.config()["fresh_rows"]]
                    fresh30.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                    check_confirmation(push_rows)
                elif mode_p == "tune":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh38
                    from guidance_benchmark.studies.box_conditioned.data import check_confirmation, eligible, study_rows

                    push_rows = e38_tune_rows("BCD"[shard_p], study_rows(eligible()))
                    fresh38.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                elif mode_p == "trace":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh16, trace as trace16

                    pool16 = {r["image_id"]: r for r in pushdata.train_pool(13312)[12288:]}
                    ids16 = (trace16.a31_rows(pool16) if unit_p == "a31" else trace16.A32_ROWS if unit_p == "a32" else trace16.A30_ROWS if unit_p == "a30"
                             else trace16.A27_ROWS if unit_p in ("a27", "a28") else trace16.ROWS)
                    push_rows = [pool16[i] for i in ids16]
                    fresh16.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                elif mode_p == "matched":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh41

                    push_rows = e38_confirm_rows(pushdata.train_pool, dict(trained_pool=12288, confirm_rows=1024, confirm_shards=4), shard_p)
                    fresh41.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                elif mode_p == "ladder":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh40

                    cfg40 = load(PUSH_UNITS["e40"] / "config.json")
                    push_rows = e38_confirm_rows(pushdata.train_pool, dict(trained_pool=cfg40["pool_start"], confirm_rows=cfg40["rows"], confirm_shards=cfg40["shards"]), shard_p)
                    fresh40.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                elif mode_p in ("part_a", "part_b"):
                    from guidance_benchmark.pixart.response_unet import fresh as fresh39
                    from guidance_benchmark.studies.box_conditioned.data import eligible, study_rows

                    cfg39 = load(PUSH_UNITS["e39"] / "config.json")
                    if mode_p == "part_a":
                        push_rows = e38_confirm_rows(pushdata.train_pool, dict(trained_pool=cfg39["a_pool_start"], confirm_rows=cfg39["a_rows"], confirm_shards=cfg39["a_shards"]), shard_p)
                    else:
                        push_rows = e39_val_rows(cfg39, study_rows(eligible()), source["rows"]["development"], shard_p)
                    fresh39.check_fresh_rows(push_rows, source["rows"]["development"])
                elif mode_p == "confirm38":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh38

                    push_rows = e38_confirm_rows(pushdata.train_pool, load(PUSH_UNITS["e38"] / "config.json"), shard_p)
                    fresh38.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                elif mode_p == "confirm":
                    from guidance_benchmark.pixart.response_unet import fresh as fresh35
                    from guidance_benchmark.studies.box_conditioned.data import check_confirmation, eligible, study_rows

                    cfg_c = load(PUSH_UNITS[unit_p] / "config.json")
                    if cfg_c.get("rows_source") == "closed_confirmation":
                        closed = Path("data/coco2017-prompts/confirmation.jsonl")
                        if hashlib.sha256(closed.read_bytes()).hexdigest() != cfg_c["confirmation_file_sha256"]:
                            raise ValueError("closed confirmation file differs from the registered hash")
                        push_rows = closed_rows(closed, study_rows(eligible()), cfg_c["confirm_rows"])
                        fresh35.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                    else:
                        push_rows = confirm_rows(study_rows(eligible()), cfg_c.get("rows_start", fresh35.config()["fresh_rows"]), cfg_c["confirm_rows"])
                        fresh35.check_fresh_rows(push_rows, source["rows"]["train"] + source["rows"]["development"])
                        check_confirmation(push_rows)
            if e22:
                from guidance_benchmark.pixart.response_unet import fresh
                from guidance_benchmark.studies.box_conditioned.data import check_confirmation, eligible, study_rows

                cfg22 = fresh.config()
                fresh_rows = study_rows(eligible())[: cfg22["fresh_rows"]]
                fresh.check_fresh_rows(fresh_rows, source["rows"]["train"] + source["rows"]["development"])
                check_confirmation(fresh_rows)
                if e22 == "fresh":
                    selection = load(fresh.UNIT / "tuning-selection.json")
                    methods22 = fresh.fresh_methods(cfg22, selection)
                else:
                    if index != 0:
                        raise ValueError("E22 tuning runs on replicate 0 only")
                    methods22 = fresh.tuning_methods(cfg22)
            fingerprint = dict(
                unit="E20" if e20 else "E21" if free else f"E22-{e22}" if e22 else "E23" if e23 else "E24" if e24 else f"E25-{e25}" if e25 else "E26" if e26 else "E27" if e27 else push if push else "E19-extension" if extension else "E19",
                e22_config=cfg22 if e22 else None,
                e22_methods=list(methods22) if e22 else None,
                e23_config=wall.config() if e23 else None,
                e24_config=oracle.config() if e24 else None,
                e25_config=anchored.config() if e25 else None,
                e26_config=learnable.config() if e26 else None,
                e27_config=headroom.config() if e27 else None,
                push_config=load(PUSH_UNITS[push_parts(push)[0]] / "config.json") if push else None,
                push_rows_sha256=hashlib.sha256(json.dumps([r["image_id"] for r in push_rows]).encode()).hexdigest() if push else None,
                e25_stage0_sha256=digest(BASE25 / "stage0" / "stage0.json") if e25 == "oracles" else None,
                e19_fingerprint=e19_fingerprint,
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
            from guidance_benchmark.pixart.response_unet.backend import LayoutBackend
            from guidance_benchmark.pixart.response_unet.fresh import FreshBackend
            from guidance_benchmark.pixart.response_unet.wall import WallBackend
            from guidance_benchmark.pixart.response_unet.oracle import OracleBackend
            from guidance_benchmark.pixart.response_unet.anchored import AnchoredBackend
            from guidance_benchmark.pixart.response_unet.learnable import LearnBackend
            from guidance_benchmark.pixart.response_unet.headroom import HeadroomBackend
            from guidance_benchmark.pixart.response_unet.teacher_free import StudentInputs

            setup = time.perf_counter()
            rows = source["rows"]
            from guidance_benchmark.pixart.response_unet.pushdata import PushDataBackend
            from guidance_benchmark.pixart.response_unet.pusheval import PushEvalBackend

            backend = ((PushDataBackend if push.startswith("m3") or "-data-" in push else PushEvalBackend) if push else HeadroomBackend if e27 else LearnBackend if e26 else AnchoredBackend if e25 else OracleBackend if e24 else WallBackend if e23 else FreshBackend if e22 else StudentInputs if free else LayoutBackend)(
                checked["models"]["teacher"], rows["train"] + rows["development"] + (fresh_rows if e22 else []) + push_rows, tdm["models"]["unet"], gad["models"]["unet"]
            )
            del tdm, gad
            evaluator = PlacementEvaluator(checked)
            torch.cuda.synchronize()
            meta["setup_seconds"] = time.perf_counter() - setup
            if e25 or e26 or e27 or push:
                from PIL import Image

                def featurize(image: Any) -> Any:
                    with torch.no_grad():
                        evaluator.inception(evaluator.transforms(Image.fromarray(image)).unsqueeze(0).to("cuda"))
                    return evaluator.feature.flatten().cpu().numpy().astype(np.float32)

            if push:
                from guidance_benchmark.pixart.response_unet import pushdata, pusheval, pushnet

                unit_p, mode_p, shard_p = push_parts(push)
                dev_bases = [r["development_noise_seed"] for r in cfg["replicates"]]
                if unit_p == "m3":
                    result = pushdata.build(root, push_indices, pool, backend, stop)
                    if mode_p == "pilot":
                        result["pilot"] = pushdata.pilot_report(root)
                        _atomic_json(result["pilot"], root / "pilot-report.json")
                elif mode_p == "data" and unit_p == "e31":
                    result = pushdata.build(root, push_indices, pool, backend, stop)
                elif mode_p == "data" and unit_p in ("e52", "e53"):
                    # spherical-constraint teacher targets (E51 settings); one noise, as E45
                    backend.sphere_gr = 0.05 if unit_p == "e52" else 0.10
                    if unit_p == "e52":
                        result = pushdata.build(root, push_indices, pool, backend, stop, noises=(0,))
                    else:
                        result = pushdata.build(root, push_indices, pool, backend, stop, second=pushdata.no_first_push, noises=(0,))
                elif mode_p == "data" and unit_p == "e60":
                    # all four shifted-window targets from one shared unguided teacher path; inputs after 2 plain student steps; one noise
                    result = pushdata.build(root, push_indices, pool, backend, stop, noises=(0,), make=backend.example60)
                elif mode_p == "data" and unit_p == "e45":
                    # run-A targets from the plain student's step-1 state: no first push, one noise
                    result = pushdata.build(root, push_indices, pool, backend, stop, second=pushdata.no_first_push, noises=(0,))
                elif mode_p == "data":
                    m1_net, scales1, _ = pushnet.load_model(pusheval.E28_MODELS / pusheval.frozen_first(), pushnet.FIRST)
                    first = lambda row, inp: pushnet.predict(m1_net, scales1, pushnet.FIRST, "both", inp, backend.text[row["prompt"], row["category"]])
                    result = pushdata.build(root, push_indices, pool, backend, stop, second=first, noises=(0,))
                elif unit_p == "e33" and mode_p in ("pilot", "train"):
                    from guidance_benchmark.pixart.response_unet import outcome

                    if mode_p == "pilot" and index != 0:
                        raise ValueError("E33 pilot runs on replicate 0")
                    out = root / "model" if mode_p == "pilot" else outcome.MODELS / f"outcome_s{index}"
                    result = outcome.train(backend.student, backend.scheduler, index, load(PUSH_UNITS["e33"] / "config.json"), out, stop, pilot=mode_p == "pilot")
                elif unit_p == "e34" and mode_p == "fresh":
                    selected = load(PUSH_UNITS["e34"] / "selection.json")["selected"]
                    if not selected:
                        raise ValueError("E34 selected no configuration; Stage 2 does not run")
                    e22_root = BASE22 / f"replicate-{index}"
                    e22_teacher = Store(e22_root / "teacher", dict(load(e22_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS["e34"] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, e22_teacher, featurize,
                        (selected,), scene=False,
                    )
                elif unit_p == "e35" and mode_p == "fresh":
                    e22_root = BASE22 / f"replicate-{index}"
                    e22_teacher = Store(e22_root / "teacher", dict(load(e22_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS["e35"] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, e22_teacher, featurize,
                        pusheval.E35_GRID, scene=False,
                    )
                elif unit_p == "e38" and mode_p == "tune":
                    t_root = Path("results") / PUSH_UNITS[E38_TUNE_SETS["BCD"[shard_p]]].name / f"confirm-replicate-{index}"
                    t_store = Store(t_root / "teacher", dict(load(t_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS["e38"] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, t_store, featurize,
                        pusheval.E38_NEW, scene=False,
                    )
                elif unit_p in ("e51", "e59") and mode_p == "tune":
                    t_root = Path("results") / PUSH_UNITS["e35"].name / f"confirm-replicate-{index}"
                    t_store = Store(t_root / "teacher", dict(load(t_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS[unit_p] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, t_store, featurize,
                        pusheval.E51_METHODS if unit_p == "e51" else pusheval.E59_METHODS, scene=False,
                    )
                elif unit_p in ("a16", "a17", "a18", "a21", "a23", "a26", "a27", "a28", "a30", "a31", "a32"):
                    from guidance_benchmark.pixart.response_unet import trace as trace16

                    if index != 0:
                        raise ValueError("A16/A17 traces use replicate 0 noise")
                    backend.replicate, backend.models = index, {}
                    if unit_p == "a31":
                        result = trace16.run31(root, backend, push_rows, rep["development_noise_seed"])
                    elif unit_p == "a32":
                        result = trace16.run31(root, backend, push_rows, rep["development_noise_seed"], trace16.a32_ladder())
                    elif unit_p == "a30":
                        result = trace16.run23(root, backend, push_rows, rep["development_noise_seed"], trace16.A30_METHODS)
                    elif unit_p == "a28":
                        result = trace16.run28(root, backend, push_rows, rep["development_noise_seed"])
                    elif unit_p == "a27":
                        result = trace16.run23(root, backend, push_rows, rep["development_noise_seed"], trace16.A27_METHODS)
                    elif unit_p == "a26":
                        result = trace16.run23(root, backend, push_rows, rep["development_noise_seed"], (pusheval.RUNB_PUSH_ONLY,))
                    else:
                        result = (trace16.run23 if unit_p == "a23" else trace16.run)(root, backend, push_rows, rep["development_noise_seed"])
                elif unit_p == "e61r":  # rebuild an E61 slice's edit regions from its stored generations (no new images)
                    from guidance_benchmark.pixart.response_unet import regions

                    backend.replicate, backend.models = index, {}
                    w = push.split("-")[1]
                    result = regions.run29(root, backend, push_rows, index, shard_p,
                                           {m: Path("results") / PUSH_UNITS["e61"].name / w for m in pusheval.E61_METHODS[w]}, "regions61.npz")
                elif unit_p in ("a25", "a29"):
                    from guidance_benchmark.pixart.response_unet import regions

                    backend.replicate, backend.models = index, {}
                    result = (regions.run29 if unit_p == "a29" else regions.run)(root, backend, push_rows, index, shard_p)
                elif unit_p in ("e41", "e42", "e43", "e44", "e46", "e47", "e48", "e49", "e50", "e51", "e52", "e53", "e54", "e55", "e56", "e57", "e58", "e60", "e61"):
                    e38_root = Path("results") / PUSH_UNITS["e38"].name / f"confirm-replicate-{index}" / f"shard-{shard_p}"
                    t_store = Store(e38_root / "teacher", dict(load(e38_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS[unit_p] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, t_store, featurize,
                        ({"e41": (pusheval.TEACHER_MATCHED,), "e42": (pusheval.TEACHER_FENCED,), "e43": (pusheval.TEACHER_ANCHORED,), "e44": (pusheval.E44_VARIANT,), "e46": pusheval.E46_METHODS, "e47": pusheval.E47_METHODS, "e48": pusheval.E48_METHODS, "e49": pusheval.E49_METHODS, "e50": (pusheval.RUNB_PUSH_ONLY,), "e51": pusheval.E51_TEST, "e52": pusheval.E52_METHODS, "e53": pusheval.E53_METHODS, "e54": pusheval.E54_METHODS, "e55": pusheval.E55_METHODS, "e56": pusheval.E56_METHODS, "e57": pusheval.E57_METHODS,
                          "e58": pusheval.E58_METHODS, "e60": pusheval.E60_METHODS.get(push.split("-")[1], ()),
                          "e61": pusheval.E61_METHODS.get(push.split("-")[1], ())}[unit_p]), scene=False,
                    )
                    if unit_p in ("e56", "e57") and result.get("status") == "replicate_completed":  # each row's own region, for the seams
                        from guidance_benchmark.pixart.response_unet import regions

                        ms = pusheval.E56_METHODS if unit_p == "e56" else pusheval.E57_METHODS
                        result["regions"] = regions.run29(root, backend, push_rows, index, shard_p, {m: Path("results") / PUSH_UNITS[unit_p].name for m in ms}, f"regions{unit_p[1:]}.npz")
                    if unit_p == "e61" and result.get("status") == "replicate_completed":  # each row's own region (window store), for the seams
                        from guidance_benchmark.pixart.response_unet import regions

                        w = push.split("-")[1]
                        result["regions"] = regions.run29(root, backend, push_rows, index, shard_p, {m: Path("results") / PUSH_UNITS["e61"].name / w for m in pusheval.E61_METHODS[w]}, "regions61.npz")
                    if unit_p == "e54" and result.get("status") == "replicate_completed":  # regions for the border-seam measure
                        from guidance_benchmark.pixart.response_unet import regions

                        result["regions"] = regions.run29(root, backend, push_rows, index, shard_p, {m: Path("results") / PUSH_UNITS["e54"].name for m in pusheval.E54_METHODS}, "regions54.npz")
                elif unit_p == "e40":
                    cfg40 = load(PUSH_UNITS["e40"] / "config.json")
                    seed40, teacher_methods = rep["development_noise_seed"], tuple(cfg40["teacher_methods"])
                    teacher40 = Store(root / "teacher", dict(fingerprint, scope="teacher"))
                    pusheval.collect_units(teacher40, push_rows, [seed40], teacher_methods, backend.control, evaluator.evaluate,
                                           partial(clip_condition, evaluator), stop)
                    pusheval.validate_store(root / "teacher", teacher40.fingerprint, push_rows, [seed40], teacher_methods)
                    result = pusheval.execute(
                        root, cfg40, index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, seed40, dev_bases, teacher40, featurize, pusheval.E40_METHODS, scene=False,
                    )
                elif unit_p == "e39":
                    cfg39 = load(PUSH_UNITS["e39"] / "config.json")
                    seed39, teacher_methods = rep["development_noise_seed"], tuple(cfg39["teacher_methods"])
                    teacher39 = Store(root / "teacher", dict(fingerprint, scope="teacher"))
                    pusheval.collect_units(teacher39, push_rows, [seed39], teacher_methods, backend.control, evaluator.evaluate,
                                           partial(clip_condition, evaluator), stop)
                    pusheval.validate_store(root / "teacher", teacher39.fingerprint, push_rows, [seed39], teacher_methods)
                    result = pusheval.execute(
                        root, cfg39, index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, seed39, dev_bases, teacher39, featurize,
                        pusheval.E39A_METHODS if mode_p == "part_a" else pusheval.E39B_METHODS, scene=False,
                    )
                elif unit_p == "e38" and mode_p == "confirm38":
                    cfg38 = load(PUSH_UNITS["e38"] / "config.json")
                    selected = load(PUSH_UNITS["e38"] / "selection.json")["selected"]
                    if not selected:
                        raise ValueError("E38 selected no configuration; Stage 2 does not run")
                    seed38, teacher_methods = rep["development_noise_seed"], tuple(cfg38["teacher_methods"])
                    teacher38 = Store(root / "teacher", dict(fingerprint, scope="teacher"))
                    pusheval.collect_units(teacher38, push_rows, [seed38], teacher_methods, backend.control, evaluator.evaluate,
                                           partial(clip_condition, evaluator), stop)
                    pusheval.validate_store(root / "teacher", teacher38.fingerprint, push_rows, [seed38], teacher_methods)
                    result = pusheval.execute(
                        root, cfg38, index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, seed38, dev_bases, teacher38, featurize,
                        ("tdm_plain", pusheval.M1, selected), scene=False,
                    )
                elif unit_p in ("e35", "e36", "e37") and mode_p == "confirm":
                    cfg35 = load(PUSH_UNITS[unit_p] / "config.json")
                    selected = load(PUSH_UNITS["e35"] / "selection.json")["selected"] if unit_p == "e35" else cfg35["method"]
                    if not selected:
                        raise ValueError("E35 selected no configuration; Stage 2 does not run")
                    seed35, teacher_methods = rep["development_noise_seed"], tuple(cfg35["teacher_methods"])
                    teacher35 = Store(root / "teacher", dict(fingerprint, scope="teacher"))
                    pusheval.collect_units(teacher35, push_rows, [seed35], teacher_methods, backend.control, evaluator.evaluate,
                                           partial(clip_condition, evaluator), stop)
                    pusheval.validate_store(root / "teacher", teacher35.fingerprint, push_rows, [seed35], teacher_methods)
                    result = pusheval.execute(
                        root, cfg35, index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, seed35, dev_bases, teacher35, featurize,
                        ("tdm_plain", pusheval.M1, selected),
                    )
                elif unit_p in ("e28", "e29", "e31", "e32", "e33", "e34"):
                    result = pusheval.execute(
                        root, load(PUSH_UNITS[unit_p] / "config.json"), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, source["teacher"], featurize,
                        {"e28": pusheval.E28_METHODS, "e29": pusheval.E29_METHODS, "e31": pusheval.E31_METHODS, "e32": pusheval.E32_METHODS, "e33": pusheval.E33_METHODS, "e34": pusheval.E34_METHODS}[unit_p],
                    )
                else:
                    selected = load(Path("results") / PUSH_UNITS["e29"].name / "report.json")["selected"]
                    if not selected:
                        raise ValueError("E29 selected no method; E30 does not run")
                    e22_root = BASE22 / f"replicate-{index}"
                    e22_teacher = Store(e22_root / "teacher", dict(load(e22_root / "resolved.json")["fingerprint"], scope="teacher"))
                    result = pusheval.execute(
                        root, load(PUSH_UNITS["e30"] / "config.json"), index, push_rows, fingerprint, backend, evaluator.evaluate,
                        partial(clip_condition, evaluator), stop, rep["development_noise_seed"], dev_bases, e22_teacher, featurize,
                        (selected,), scene=False,
                    )
            elif e25 == "stage0":
                result = anchored.stage0(
                    root, backend, rows["development"], rep["development_noise_seed"],
                    BASE24 / "replicate-0" / "student" / "units" / str(rep["development_noise_seed"]),
                    source["root"] / "teacher" / "units" / str(rep["development_noise_seed"]),
                )
            elif e27:
                result = headroom.execute(
                    root, headroom.config(), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                    partial(clip_condition, evaluator), stop, rep["development_noise_seed"],
                    [r["development_noise_seed"] for r in cfg["replicates"]], source["teacher"], featurize,
                )
            elif e26:
                result = learnable.execute(
                    root, learnable.config(), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                    partial(clip_condition, evaluator), stop, rep["development_noise_seed"],
                    [r["development_noise_seed"] for r in cfg["replicates"]], source["teacher"], featurize,
                )
            elif e25:
                result = anchored.execute(
                    root, anchored.config(), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                    partial(clip_condition, evaluator), stop, rep["development_noise_seed"], source["teacher"],
                    load(BASE25 / "stage0" / "stage0.json"), featurize,
                )
            elif e24:
                result = oracle.execute(
                    root, oracle.config(), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                    partial(clip_condition, evaluator), stop, rep["development_noise_seed"], source["teacher"],
                )
            elif e23:
                result = wall.execute(
                    root, wall.config(), index, rows["development"], fingerprint, backend, evaluator.evaluate,
                    partial(clip_condition, evaluator), stop, rep["development_noise_seed"], source["teacher"],
                )
            elif e22:
                from guidance_benchmark.pixart.response_unet.extension import frozen_e19

                e19_report, model = frozen_e19(e19_root, e19_fingerprint, "cuda")
                result = fresh.execute(
                    root, cfg22, index, fresh_rows if e22 == "fresh" else rows["development"], methods22, fingerprint, backend,
                    evaluator.evaluate, partial(clip_condition, evaluator), stop, rep["development_noise_seed"],
                    None if e22 == "fresh" else source["teacher"], source["alpha"], model, e19_report["statistics"], "cuda",
                )
            elif e20:
                from guidance_benchmark.pixart.response_unet import gad_trained

                e19x_root = BASE / f"extension-{index}"
                result = gad_trained.execute(
                    root, cfg, index, rows, fingerprint, backend, evaluator.evaluate, partial(clip_condition, evaluator),
                    "cuda", stop, e19_root, e19_fingerprint, e19x_root, load(e19x_root / "resolved.json")["fingerprint"],
                    source["teacher"],
                )
            elif free:
                from guidance_benchmark.pixart.response_unet import teacher_free

                result = teacher_free.execute(
                    root, cfg, index, rows, fingerprint, backend, evaluator.evaluate, partial(clip_condition, evaluator),
                    "cuda", stop, e19_root, e19_fingerprint, source["teacher"],
                )
            elif extension:
                from guidance_benchmark.pixart.response_unet.extension import execute_extension

                result = execute_extension(
                    root, cfg, index, rows, fingerprint, backend, evaluator.evaluate, partial(clip_condition, evaluator),
                    "cuda", stop, e19_root, e19_fingerprint, source["teacher"],
                )
            else:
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
                    e14_development,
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
        logging.getLogger("E19").info(json.dumps(dict(status=meta["status"], job_id=meta["job_id"], runtime_seconds=meta["runtime_seconds"])))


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


def aggregate20(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E20 rule to the frozen E20 replicate reports."""
    from guidance_benchmark.pixart.response_unet import gad_trained

    cfg = core.config()
    reports, missing = [], []
    for rep in cfg["replicates"]:
        root = BASE20 / f"replicate-{rep['index']}"
        try:
            value = Store(root, load(root / "resolved.json")["fingerprint"]).frozen("replicate-report")
            if value is None:
                raise ValueError("no frozen report")
            reports.append(value)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=rep["index"], error=str(exc)))
    result = gad_trained.decide(reports, cfg)
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def aggregate21(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E21 rule to the frozen E21 replicate reports."""
    from guidance_benchmark.pixart.response_unet import teacher_free

    cfg = core.config()
    reports, missing = [], []
    for rep in cfg["replicates"]:
        root = BASE21 / f"replicate-{rep['index']}"
        try:
            value = Store(root, load(root / "resolved.json")["fingerprint"]).frozen("replicate-report")
            if value is None:
                raise ValueError("no frozen report")
            reports.append(value)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=rep["index"], error=str(exc)))
    result = teacher_free.decide(reports, cfg)
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def frozen_report(root: Path) -> dict[str, Any]:
    value = Store(root, load(root / "resolved.json")["fingerprint"]).frozen("replicate-report")
    if value is None:
        raise ValueError(f"no frozen report in {root}")
    return value


def aggregate23(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E23 rules to the three dev-prompt reports."""
    from guidance_benchmark.pixart.response_unet import wall

    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE23 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    result = wall.decide(reports, wall.config())
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def aggregate24(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E24 Stage 0–1 rules to the three dev-prompt reports."""
    from guidance_benchmark.pixart.response_unet import oracle

    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE24 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    result = oracle.decide(reports, oracle.config())
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def aggregate25(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E25 rules to the three dev-prompt reports."""
    from guidance_benchmark.pixart.response_unet import anchored

    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE25 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    result = anchored.decide(reports, anchored.config())
    result.update(missing=missing, replicates_reported=len(reports), stage0=load(BASE25 / "stage0" / "stage0.json"))
    _atomic_json(result, output)
    return result


def aggregate26(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E26 reading rule to the three dev-prompt reports."""
    from guidance_benchmark.pixart.response_unet import learnable

    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE26 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    result = learnable.decide(reports, learnable.config())
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def aggregate27(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E27 reading rule to the three dev-prompt reports."""
    from guidance_benchmark.pixart.response_unet import headroom

    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE27 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    result = headroom.decide(reports, headroom.config())
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def aggregate_push(unit: str, output: Path | None = None) -> dict[str, Any]:
    """CPU-only: M3 pilot report, or the registered E28/E29/E30 decisions."""
    from guidance_benchmark.pixart.response_unet import pushdata, pusheval

    if unit == "m3":
        result = pushdata.pilot_report(pushdata.OUT / "pilot")
        _atomic_json(result, output or pushdata.OUT / "pilot" / "pilot-report.json")
        return result
    reports, missing = [], []
    if unit == "e38":
        result = pusheval.select38(e38_sets(), load(PUSH_UNITS["e38"] / "config.json"))
        if output is None and result.get("outcome") != "incomplete":
            _atomic_json(dict(selected=result["selected"], outcome=result["outcome"], via=result["via"]), PUSH_UNITS["e38"] / "selection.json")
        _atomic_json(result, output or Path("results") / PUSH_UNITS["e38"].name / "selection-report.json")
        return result
    if unit == "e38-final":
        cfg38 = load(PUSH_UNITS["e38"] / "config.json")
        base = Path("results") / PUSH_UNITS["e38"].name
        shards = [[frozen_report(base / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(cfg38["confirm_shards"])]
        result = pusheval.decide38(shards, load(base / "kid-ci" / "report.json"), load(PUSH_UNITS["e38"] / "selection.json")["selected"], cfg38)
        _atomic_json(result, output or base / "decision.json")
        return result
    if unit in ("e42", "e43", "e44"):
        base42, base38 = Path("results") / PUSH_UNITS[unit].name, Path("results") / PUSH_UNITS["e38"].name
        fenced = [[frozen_report(base42 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        method = [[frozen_report(base38 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        tm = {"e42": pusheval.TEACHER_FENCED, "e43": pusheval.TEACHER_ANCHORED, "e44": pusheval.E44_VARIANT}[unit]
        result = pusheval.decide41(fenced, method, load(PUSH_UNITS[unit] / "config.json"), tm=tm)
        _atomic_json(result, output or base42 / "decision.json")
        return result
    if unit == "e54":
        base54, base38 = Path("results") / PUSH_UNITS["e54"].name, Path("results") / PUSH_UNITS["e38"].name
        rows54 = [[frozen_report(base54 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        method = [[frozen_report(base38 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        cfg54 = load(PUSH_UNITS["e54"] / "config.json")
        result = {m: pusheval.decide41(rows54, method, cfg54, tm=m) for m in pusheval.E54_METHODS}
        _atomic_json(result, output or base54 / "summary" / "decision.json")
        return result
    if unit in ("e56", "e57", "e58"):
        base_u, base38 = Path("results") / PUSH_UNITS[unit].name, Path("results") / PUSH_UNITS["e38"].name
        rows_u = [[frozen_report(base_u / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        method = [[frozen_report(base38 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        ms = {"e56": pusheval.E56_METHODS, "e57": pusheval.E57_METHODS, "e58": pusheval.E58_METHODS}[unit]
        result = {m: pusheval.decide41(rows_u, method, load(PUSH_UNITS[unit] / "config.json"), tm=m) for m in ms}
        _atomic_json(result, output or base_u / "summary" / "decision.json")
        return result
    if unit == "e55":
        base55, base38 = Path("results") / PUSH_UNITS["e55"].name, Path("results") / PUSH_UNITS["e38"].name
        rows55 = [[frozen_report(base55 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        method = [[frozen_report(base38 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        result = {m: pusheval.decide41(rows55, method, load(PUSH_UNITS["e55"] / "config.json"), tm=m) for m in pusheval.E55_METHODS}
        _atomic_json(result, output or base55 / "summary" / "decision.json")
        return result
    if unit == "e41":
        base41, base38 = Path("results") / PUSH_UNITS["e41"].name, Path("results") / PUSH_UNITS["e38"].name
        matched = [[frozen_report(base41 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        method = [[frozen_report(base38 / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(4)]
        result = pusheval.decide41(matched, method, load(PUSH_UNITS["e41"] / "config.json"))
        _atomic_json(result, output or base41 / "decision.json")
        return result
    if unit == "e40-final":
        cfg40 = load(PUSH_UNITS["e40"] / "config.json")
        base = Path("results") / PUSH_UNITS["e40"].name
        shards = [[frozen_report(base / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(cfg40["shards"])]
        result = pusheval.decide40(shards, load(base / "kid-ci" / "report.json"), cfg40)
        _atomic_json(result, output or base / "decision.json")
        return result
    if unit in ("e39a-final", "e39b-final"):
        cfg39 = load(PUSH_UNITS["e39"] / "config.json")
        part = unit[3]
        base = Path("results") / PUSH_UNITS["e39"].name / f"part-{part}"
        n = cfg39[f"{part}_shards"]
        shards = [[frozen_report(base / f"confirm-replicate-{i}" / f"shard-{k}") for i in (0, 1, 2)] for k in range(n)]
        ci = load(base / "kid-ci" / "report.json")
        if part == "a":
            result = pusheval.decide39a(shards, ci, cfg39)
        else:
            result = pusheval.decide38(shards, ci, pusheval.E39_METHOD, dict(cfg39, confirm_shards=n))
        _atomic_json(result, output or base / "decision.json")
        return result
    if unit in ("e36-final", "e37-final"):
        u = unit.split("-")[0]
        confirm = load(Path("results") / PUSH_UNITS[u].name / "confirm-report.json")
        ci = load(Path("results") / PUSH_UNITS[u].name / "kid-ci" / "report.json")
        result = pusheval.decide36(confirm, ci, load(PUSH_UNITS[u] / "config.json"))
        _atomic_json(result, output or Path("results") / PUSH_UNITS[u].name / "decision.json")
        return result
    prefix = {"e34-fresh": "fresh-replicate", "e35": "fresh-replicate", "e35-confirm": "confirm-replicate", "e36": "confirm-replicate", "e37": "confirm-replicate"}.get(unit, "replicate")
    unit_dir = PUSH_UNITS[unit.split("-")[0]]
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(Path("results") / unit_dir.name / f"{prefix}-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    cfg = load(unit_dir / "config.json")
    models = {"e28": pusheval.E28_MODELS, "e29": pusheval.E29_MODELS, "e31": pusheval.E31_MODELS}.get(unit, pusheval.E29_MODELS)
    fits = {p.name: json.loads((p / "train.json").read_text()) for p in sorted(models.glob("*")) if (p / "train.json").exists()} if unit != "e30" else {}
    if unit == "e28":
        result = pusheval.decide28(reports, cfg, fits)
    elif unit == "e29":
        result = pusheval.decide29(reports, cfg, fits)
    elif unit == "e31":
        result = pusheval.decide31(reports, cfg, fits)
    elif unit == "e32":
        result = pusheval.decide32(reports, cfg)
    elif unit == "e34":
        result = pusheval.select34(reports, cfg)
        if output is None and result.get("outcome") != "incomplete":
            _atomic_json(dict(selected=result["selected"], outcome=result["outcome"]), PUSH_UNITS["e34"] / "selection.json")
    elif unit == "e35":
        result = pusheval.select35(reports, [frozen_report(BASE22 / f"replicate-{i}") for i in (0, 1, 2)], cfg)
        if output is None and result.get("outcome") != "incomplete":
            _atomic_json(dict(selected=result["selected"], outcome=result["outcome"]), PUSH_UNITS["e35"] / "selection.json")
    elif unit == "e35-confirm":
        result = pusheval.decide35(reports, load(PUSH_UNITS["e35"] / "selection.json")["selected"], cfg)
    elif unit in ("e36", "e37"):
        result = pusheval.decide35(reports, cfg["method"], cfg)
        result["outcome"] = "awaiting_masked_kid_intervals"  # the E36 decision needs kid_ci; see push-aggregate --unit e36-final
    elif unit == "e34-fresh":
        selected = load(PUSH_UNITS["e34"] / "selection.json")["selected"]
        result = pusheval.decide30(reports, [frozen_report(BASE22 / f"replicate-{i}") for i in (0, 1, 2)], selected, cfg)
        result["selected"] = selected
    elif unit == "e33":
        trains = {p.parent.name: json.loads(p.read_text()) for p in sorted(Path("results/E33-outcome-trained-push/models").glob("*/train-report.json"))}
        result = pusheval.decide33(reports, cfg, trains)
    else:
        selected = load(Path("results") / PUSH_UNITS["e29"].name / "report.json")["selected"]
        result = pusheval.decide30(reports, [frozen_report(BASE22 / f"replicate-{i}") for i in (0, 1, 2)], selected, cfg)
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output or Path("results") / unit_dir.name / {"e34-fresh": "fresh-report.json", "e35": "selection-report.json", "e35-confirm": "confirm-report.json", "e36": "confirm-report.json", "e37": "confirm-report.json"}.get(unit, "report.json"))
    return result


def confirm_rows(study: list[dict[str, Any]], used: int, count: int) -> list[dict[str, Any]]:
    """E35 Stage 2 rows: the next `count` STUDY1 rows after the `used` E22 fresh rows; asserted disjoint from them."""
    rows = study[used: used + count]
    if len(rows) != count or {r["image_id"] for r in rows} & {r["image_id"] for r in study[:used]}:
        raise ValueError("E35 confirmation rows must be new and disjoint from the E22 fresh rows")
    return rows


def closed_rows(path: Path, study: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """E37 rows: the project's closed confirmation file, in file order; asserted disjoint from every STUDY1 row."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != count or len({r["image_id"] for r in rows}) != count:
        raise ValueError("closed confirmation file must hold the registered number of distinct rows")
    if {r["image_id"] for r in rows} & {r["image_id"] for r in study}:
        raise ValueError("closed confirmation rows overlap STUDY1 rows")
    return rows


def e38_tune_rows(name: str, study: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """E38 Stage 1 rows of used set B/C/D, built exactly as E35 Stage 2 / E36 / E37 built them."""
    if name == "B":
        return confirm_rows(study, 256, 256)
    if name == "C":
        return confirm_rows(study, 512, 256)
    closed = Path("data/coco2017-prompts/confirmation.jsonl")
    if hashlib.sha256(closed.read_bytes()).hexdigest() != load(PUSH_UNITS["e37"] / "config.json")["confirmation_file_sha256"]:
        raise ValueError("closed confirmation file differs from the registered hash")
    return closed_rows(closed, study, 256)


def e38_confirm_rows(pool_fn: Any, cfg: dict[str, Any], shard: int) -> list[dict[str, Any]]:
    """E38 Stage 2 rows: train2017 pool rows [trained, trained + n) in shards; prefix stability and disjointness asserted."""
    trained, n, k = cfg["trained_pool"], cfg["confirm_rows"], cfg["confirm_shards"]
    pool = pool_fn(trained + n)
    prefix = pool_fn(trained)
    if [r["image_id"] for r in prefix] != [r["image_id"] for r in pool[:trained]]:
        raise ValueError("train2017 pool order is not prefix-stable")
    new = pool[trained:]
    if len(new) != n or {r["image_id"] for r in new} & {r["image_id"] for r in prefix}:
        raise ValueError("E38 confirmation rows must be new train2017 images")
    size = n // k
    return new[shard * size:(shard + 1) * size]


def e39_val_rows(cfg: dict[str, Any], study: list[dict[str, Any]], development: list[dict[str, Any]], shard: int) -> list[dict[str, Any]]:
    """E39 Part B rows: the 512 E14 'train' rows (val2017), md5-checked, disjoint from E14 dev, STUDY1 and the closed set."""
    path = Path(cfg["b_rows_file"])
    if hashlib.md5(path.read_bytes()).hexdigest() != cfg["b_rows_md5"]:
        raise ValueError("E14 train rows differ from the registered file")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    closed = {json.loads(line)["image_id"] for line in Path("data/coco2017-prompts/confirmation.jsonl").read_text().splitlines() if line.strip()}
    ids = {r["image_id"] for r in rows}
    if len(rows) != cfg["b_rows"] or len(ids) != len(rows) or ids & ({r["image_id"] for r in study} | {r["image_id"] for r in development} | closed):
        raise ValueError("E39 val2017 rows must be the registered, disjoint E14 train rows")
    size = len(rows) // cfg["b_shards"]
    return rows[shard * size:(shard + 1) * size]


def e38_sets() -> list[dict[str, Any]]:
    """The four used row sets for E38 selection, assembled from frozen reports (read only)."""
    import numpy as np
    from guidance_benchmark.pixart.response_unet import pusheval

    res = lambda u: Path("results") / PUSH_UNITS[u].name
    a14 = load(Path("results/A14-fresh-masked-kid/report.json"))
    e35_fresh = [frozen_report(res("e35") / f"fresh-replicate-{i}") for i in (0, 1, 2)]
    sets = [dict(name="A", reports={m: e35_fresh for m in pusheval.E38_CANDIDATES},
                 m1_reports=[frozen_report(BASE22 / f"replicate-{i}") for i in (0, 1, 2)], m1_masked=a14["masked_kid"][pusheval.M1]["point"])]
    for name, unit in E38_TUNE_SETS.items():
        old = [frozen_report(res(unit) / f"confirm-replicate-{i}") for i in (0, 1, 2)]
        new = [frozen_report(res("e38") / f"tune-{name}-replicate-{i}") for i in (0, 1, 2)]
        reports = {m: (old if m == pusheval.E38_CANDIDATES[0] else new) for m in pusheval.E38_CANDIDATES}
        m1_masked = float(np.mean([r["methods"][pusheval.M1]["per_seed"][0]["masked_kid_excess"] for r in old]))
        sets.append(dict(name=name, reports=reports, m1_reports=old, m1_masked=m1_masked))
    return sets


def select22() -> dict[str, Any]:
    """CPU-only: apply the registered tuning rule; writes the committed selection file."""
    from guidance_benchmark.pixart.response_unet import fresh

    report = frozen_report(BASE22 / "tuning")
    result = fresh.select(report["methods"], fresh.config())
    _atomic_json(result, fresh.UNIT / "tuning-selection.json")
    return result


def aggregate22(output: Path) -> dict[str, Any]:
    """CPU-only: apply the registered E22 rule to the three fresh-prompt reports."""
    from guidance_benchmark.pixart.response_unet import fresh

    cfg = fresh.config()
    reports, missing = [], []
    for i in (0, 1, 2):
        try:
            reports.append(frozen_report(BASE22 / f"replicate-{i}"))
        except (OSError, ValueError, KeyError) as exc:
            missing.append(dict(replicate=i, error=str(exc)))
    methods = tuple(reports[0]["method_list"]) if reports else ()
    result = fresh.decide(reports, cfg, methods)
    result.update(missing=missing, replicates_reported=len(reports))
    _atomic_json(result, output)
    return result


def grid(output: Path) -> dict[str, Any]:
    """CPU-only: merge frozen primary and extension reports into the addendum grid."""
    from guidance_benchmark.pixart.response_unet.extension import aggregate_grid

    cfg = core.config()
    main_reports, extension_reports = [], []
    for rep in cfg["replicates"]:
        for name, kind, bucket in (("replicate", "replicate-report", main_reports), ("extension", "extension-report", extension_reports)):
            root = BASE / f"{name}-{rep['index']}"
            value = Store(root, load(root / "resolved.json")["fingerprint"]).frozen(kind)
            if value is None:
                raise ValueError(f"missing frozen {kind} for replicate {rep['index']}")
            bucket.append(value)
    result = aggregate_grid(main_reports, extension_reports, cfg)
    _atomic_json(result, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    r.add_argument("--expected-commit", required=True)
    e = sub.add_parser("e20")
    e.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    e.add_argument("--expected-commit", required=True)
    d = sub.add_parser("e20-aggregate")
    d.add_argument("--output", type=Path, default=BASE20 / "report.json")
    f = sub.add_parser("e21")
    f.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    f.add_argument("--expected-commit", required=True)
    h = sub.add_parser("e21-aggregate")
    h.add_argument("--output", type=Path, default=BASE21 / "report.json")
    t22 = sub.add_parser("e22-tune")
    t22.add_argument("--replicate", type=int, default=0, choices=(0,))
    t22.add_argument("--expected-commit", required=True)
    f22 = sub.add_parser("e22")
    f22.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    f22.add_argument("--expected-commit", required=True)
    sub.add_parser("e22-select")
    e23p = sub.add_parser("e23")
    e23p.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    e23p.add_argument("--expected-commit", required=True)
    a23 = sub.add_parser("e23-aggregate")
    e24p = sub.add_parser("e24")
    e24p.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    e24p.add_argument("--expected-commit", required=True)
    a24 = sub.add_parser("e24-aggregate")
    for name in ("e25-stage0", "e25"):
        e25p = sub.add_parser(name)
        e25p.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
        e25p.add_argument("--expected-commit", required=True)
    a25 = sub.add_parser("e25-aggregate")
    e26p = sub.add_parser("e26")
    e26p.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    e26p.add_argument("--expected-commit", required=True)
    a26 = sub.add_parser("e26-aggregate")
    e27p = sub.add_parser("e27")
    e27p.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    e27p.add_argument("--expected-commit", required=True)
    a27 = sub.add_parser("e27-aggregate")
    pp = sub.add_parser("push")
    pp.add_argument("--part", required=True, help="m3-pilot | m3-shard-K | e28 | e29-data-shard-K | e29 | e30")
    pp.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    pp.add_argument("--expected-commit", required=True)
    pa = sub.add_parser("push-aggregate")
    pa.add_argument("--unit", required=True, choices=("m3", "e28", "e29", "e30", "e31", "e32", "e33", "e34", "e34-fresh", "e35", "e35-confirm", "e36", "e36-final", "e37", "e37-final", "e38", "e38-final", "e39a-final", "e39b-final", "e40-final", "e41", "e42", "e43", "e44", "e54", "e55", "e56", "e57", "e58"))
    a27.add_argument("--output", type=Path, default=BASE27 / "report.json")
    a26.add_argument("--output", type=Path, default=BASE26 / "report.json")
    a25.add_argument("--output", type=Path, default=BASE25 / "report.json")
    a24.add_argument("--output", type=Path, default=BASE24 / "report.json")
    a23.add_argument("--output", type=Path, default=BASE23 / "report.json")
    a22 = sub.add_parser("e22-aggregate")
    a22.add_argument("--output", type=Path, default=BASE22 / "report.json")
    x = sub.add_parser("extend")
    x.add_argument("--replicate", type=int, required=True, choices=(0, 1, 2))
    x.add_argument("--expected-commit", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--output", type=Path, default=BASE / "grid-report.json")
    a = sub.add_parser("aggregate")
    a.add_argument("--output", type=Path, default=BASE / "report.json")
    args = parser.parse_args()
    if args.command == "run":
        run(args.replicate, args.expected_commit)
    elif args.command == "e20":
        run(args.replicate, args.expected_commit, e20=True)
    elif args.command == "e20-aggregate":
        aggregate20(args.output)
    elif args.command == "e21":
        run(args.replicate, args.expected_commit, free=True)
    elif args.command == "e21-aggregate":
        aggregate21(args.output)
    elif args.command == "e22-tune":
        run(0, args.expected_commit, e22="tune")
    elif args.command == "e22":
        run(args.replicate, args.expected_commit, e22="fresh")
    elif args.command == "push":
        run(args.replicate, args.expected_commit, push=args.part)
    elif args.command == "push-aggregate":
        aggregate_push(args.unit)
    elif args.command == "e27":
        run(args.replicate, args.expected_commit, e27=True)
    elif args.command == "e27-aggregate":
        aggregate27(args.output)
    elif args.command == "e26":
        run(args.replicate, args.expected_commit, e26=True)
    elif args.command == "e26-aggregate":
        aggregate26(args.output)
    elif args.command == "e25-stage0":
        run(args.replicate, args.expected_commit, e25="stage0")
    elif args.command == "e25":
        run(args.replicate, args.expected_commit, e25="oracles")
    elif args.command == "e25-aggregate":
        aggregate25(args.output)
    elif args.command == "e24":
        run(args.replicate, args.expected_commit, e24=True)
    elif args.command == "e24-aggregate":
        aggregate24(args.output)
    elif args.command == "e23":
        run(args.replicate, args.expected_commit, e23=True)
    elif args.command == "e23-aggregate":
        aggregate23(args.output)
    elif args.command == "e22-select":
        select22()
    elif args.command == "e22-aggregate":
        aggregate22(args.output)
    elif args.command == "extend":
        run(args.replicate, args.expected_commit, extension=True)
    elif args.command == "grid":
        grid(args.output)
    else:
        aggregate(args.output)


if __name__ == "__main__":
    main()
