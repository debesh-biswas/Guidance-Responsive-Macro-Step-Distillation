"""SCC-only formal full-parameter TDM/GAD training through pinned upstream hooks."""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.smoke import namespace, now, validate_gpu_memory
from guidance_benchmark.pixart.student.conditioning import (
    ConditioningStore,
    DiskEncoder,
)
from guidance_benchmark.pixart.student.protocol import config, dependency_ready
from guidance_benchmark.pixart.student.runtime import (
    StudentCheckpoint,
    StudentRuntime,
    GracefulStop,
    install_signals,
)


class StudentHooks:
    def __init__(
        self,
        root: Path,
        fp: dict[str, Any],
        cache: Path,
        cache_fp: dict[str, Any],
        stop_step: int | None,
    ) -> None:
        self.root, self.fp, self.cache, self.cache_fp = root, fp, cache, cache_fp
        self.stop_step = stop_step

    def load_encoder(self, factory: Any, model: str, **kwargs: Any) -> DiskEncoder:
        self.store = ConditioningStore(self.cache, self.cache_fp, readonly=True)
        self.store.require_complete()
        return DiskEncoder(self.store)

    def start(self, context: dict[str, Any]) -> StudentRuntime:
        for name in ("unet", "unet_fake"):
            if (
                sum(p.numel() for p in context[name].parameters())
                != config()["parameter_count"]
            ):
                raise ValueError("fresh student architecture/count mismatch")
        self.runtime = StudentRuntime(context, self.root, self.fp)
        if self.stop_step is not None:
            self.runtime.stop_step = self.stop_step
        self.runtime.started_job = float(
            os.environ.get("E12_JOB_MONOTONIC", time.monotonic())
        )
        return self.runtime


def command(
    cfg: dict[str, Any],
    teacher: str,
    vae: str,
    prompts: Path,
    root: Path,
    seed: int,
    arm: str,
    iterations: int,
) -> list[str]:
    return [
        "train_gad_distillation.py",
        "--pretrained_model_name_or_path",
        teacher,
        "--vae_model_name_or_path",
        vae,
        "--train_prompt_file",
        str(prompts),
        "--output_dir",
        str(root / "upstream"),
        "--seed",
        str(seed),
        "--max_train_steps",
        str(iterations),
        "--train_batch_size",
        str(cfg["batch"]),
        "--learning_rate",
        str(cfg["fake_lr"]),
        "--adam_beta1",
        str(cfg["betas"][0]),
        "--adam_beta2",
        str(cfg["betas"][1]),
        "--lr_scheduler",
        "constant",
        "--lr_warmup_steps",
        "0",
        "--total_steps",
        "900",
        "--cfg",
        "4.5",
        "--lambda_nsp",
        "1.0" if arm == "gad" else "0.0",
        "--nsp_epsilon",
        "0.01",
        "--max_grad_norm",
        "1.0",
        "--use_huber",
        "--use_separate",
        "--dataloader_num_workers",
        "0",
        "--mixed_precision",
        "fp16",
        "--report_to",
        "none",
        "--checkpointing_steps",
        "999999",
        "--validation_epochs",
        "999999",
        "--use_8bit_adam",
        "--gradient_checkpointing",
    ]


def worker(args: argparse.Namespace) -> None:
    if not os.environ.get("JOB_ID") or not torch.cuda.is_available():
        raise PermissionError("allocated SCC GPU required")
    validate_gpu_memory(torch.cuda.get_device_properties(0).total_memory)
    cfg = config()
    common = json.loads((args.root / "prepared.json").read_text())
    fp = dict(
        common["fingerprint"],
        seed=args.seed,
        arm=args.arm,
        iterations=args.iterations,
        checkpoint_interval=cfg["checkpoint_interval"],
        soft_stop_seconds=cfg["soft_stop_seconds"],
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "resolved.json"
    if resolved.exists() and json.loads(resolved.read_text()) != fp:
        raise ValueError("formal worker fingerprint changed")
    checkpoint = StudentCheckpoint(out, fp)
    saved = checkpoint.latest()
    outcome = out / "outcome.json"
    if args.continuation:
        state = dependency_ready(
            json.loads(outcome.read_text()) if outcome.exists() else None,
            saved is not None,
        )
        if state == "completed":
            if saved["step"] != args.iterations:
                raise ValueError("false completed checkpoint")
            return
    elif saved is not None:
        raise ValueError("existing training needs explicit validated continuation")
    _atomic_json(fp, resolved)
    if saved is not None and saved["step"] == args.iterations:
        raise ValueError(
            "missing/inconsistent completion outcome; manual audit required"
        )
    del saved
    record = dict(
        status="running",
        job_id=os.environ["JOB_ID"],
        start_utc=now(),
        seed=args.seed,
        arm=args.arm,
        iterations=args.iterations,
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        gpu=torch.cuda.get_device_name(),
        host=os.uname().nodename,
        cores=int(os.environ["NSLOTS"]),
        fingerprint_sha256=digest(resolved),
    )
    _atomic_json(record, outcome)
    hooks = StudentHooks(
        out,
        fp,
        args.root / "conditioning.sqlite",
        common["cache_fingerprint"],
        args.stop_step,
    )
    values = namespace(hooks)
    sys.argv = command(
        cfg,
        common["models"]["teacher"],
        common["models"]["vae"],
        args.root / "train-prompts.jsonl",
        out,
        args.seed,
        args.arm,
        args.iterations,
    )
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        values["main"]()
        state = checkpoint.latest()
        if state is None or state["step"] != args.iterations:
            raise ValueError("training ended without final committed checkpoint")
        record.update(
            status="completed",
            attempted_iterations=state["step"],
            student_applied_updates=state["step"]
            - sum(r["optimizer"] for r in state["optimizer_step_skipped"]),
            fake_applied_updates=state["step"]
            - sum(r["optimizer_d"] for r in state["optimizer_step_skipped"]),
            latest_sha256=digest(out / "latest.json"),
        )
    except GracefulStop:
        state = checkpoint.latest()
        if state is None:
            raise ValueError("graceful stop without recovery state")
        record.update(
            status="resume_ready",
            attempted_iterations=state["step"],
            latest_sha256=digest(out / "latest.json"),
        )
    except BaseException as exc:
        record.update(
            status="failed", error_type=type(exc).__name__, error=str(exc)[:1000]
        )
        raise
    finally:
        record["end_utc"] = now()
        _atomic_json(record, outcome)
        if hasattr(hooks, "store"):
            hooks.store.db.close()


def compare_states(left: Any, right: Any, path: str = "state") -> None:
    """Actual CUDA preflight compares all recovered model/optimizer/scaler/RNG leaves."""
    import numpy as np

    if isinstance(left, torch.Tensor):
        if (
            not isinstance(right, torch.Tensor)
            or left.shape != right.shape
            or left.dtype != right.dtype
        ):
            raise ValueError("resume tensor mismatch " + path)
        torch.testing.assert_close(
            left,
            right,
            atol=1e-4 if left.is_floating_point() else 0,
            rtol=1e-3 if left.is_floating_point() else 0,
            equal_nan=False,
        )
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError("resume keys mismatch " + path)
        for key in left:
            compare_states(left[key], right[key], path + "." + str(key))
    elif isinstance(left, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            raise ValueError("resume sequence mismatch " + path)
        for i, (a, b) in enumerate(zip(left, right)):
            compare_states(a, b, path + f"[{i}]")
    elif left != right:
        raise ValueError("resume scalar mismatch " + path)


def launch(
    root: Path,
    output: Path,
    arm: str,
    seed: int,
    iterations: int,
    continuation: bool = False,
    stop_step: int | None = None,
) -> None:
    cmd = [
        sys.executable,
        "scripts/e8_cpu_guard.py",
        "--cores",
        os.environ["NSLOTS"],
        "--module",
        "guidance_benchmark.pixart.student.train",
        "--",
        "--root",
        str(root),
        "--output",
        str(output),
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--iterations",
        str(iterations),
    ]
    if continuation:
        cmd.append("--continuation")
    if stop_step is not None:
        cmd += ["--stop-step", str(stop_step)]
    subprocess.run(cmd, check=True)


def preflight(root: Path, arm: str, seed: int) -> None:
    cfg = config()
    base = root / "training" / str(seed) / arm / "preflight"
    marker = base / "passed.json"
    common = json.loads((root / "prepared.json").read_text())
    fp = dict(
        common["fingerprint"],
        seed=seed,
        arm=arm,
        iterations=cfg["preflight_steps"],
        checkpoint_interval=cfg["checkpoint_interval"],
        soft_stop_seconds=cfg["soft_stop_seconds"],
    )
    if marker.exists():
        record = json.loads(marker.read_text())
        if record["fingerprint"] != fp:
            raise ValueError("preflight fingerprint changed")
        for name in ("full", "split"):
            state = StudentCheckpoint(base / name, fp).latest()
            if (
                state is None
                or state["step"] != cfg["preflight_steps"]
                or digest(base / name / "latest.json") != record["pointers"][name]
            ):
                raise ValueError("preflight integrity mismatch")
        return
    for name, stop in [("full", None), ("split", 2)]:
        target = base / name
        existing = target / "outcome.json"
        if not existing.exists():
            launch(root, target, arm, seed, cfg["preflight_steps"], stop_step=stop)
        outcome = json.loads(existing.read_text())
        if outcome["status"] == "resume_ready":
            launch(root, target, arm, seed, cfg["preflight_steps"], continuation=True)
        status = json.loads(existing.read_text())["status"]
        if status == "resume_ready":
            raise GracefulStop("preflight checkpoint ready for next allocation")
        if status != "completed":
            raise ValueError("actual-device preflight failed")
    left = StudentCheckpoint(base / "full", fp).latest()
    right = StudentCheckpoint(base / "split", fp).latest()
    for key in (
        "step",
        "models",
        "optimizers",
        "scheduler",
        "scaler",
        "rng",
        "optimizer_step_skipped",
    ):
        compare_states(left[key], right[key], key)
    _atomic_json(
        dict(
            status="passed",
            fingerprint=fp,
            gpu=torch.cuda.get_device_name(),
            atol=1e-4,
            rtol=1e-3,
            pointers={
                name: digest(base / name / "latest.json") for name in ("full", "split")
            },
        ),
        marker,
    )


def main() -> None:
    install_signals()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("tdm", "gad"), required=True)
    parser.add_argument("--seed", type=int, choices=config()["seeds"], required=True)
    parser.add_argument("--iterations", type=int, choices=(5, 2000), required=True)
    parser.add_argument("--stop-step", type=int)
    parser.add_argument("--continuation", action="store_true")
    worker(parser.parse_args())


if __name__ == "__main__":
    main()
