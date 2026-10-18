"""Prepare/check the SCC-only M2 timing smoke; never submits scheduler jobs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from guidance_benchmark.pixart.adapter import instrument
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.assets import config, preflight


def atomic(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_hashes() -> dict[str, str]:
    paths = [
        *Path("src/guidance_benchmark/pixart").glob("*.py"),
        Path("src/guidance_benchmark/core/io.py"),
        Path("src/guidance_benchmark/core/cpu_budget.py"),
        Path("scripts/e8_cpu_guard.py"),
        Path("experiments/M2-pixart-gad-setup/spec.md"),
        Path("configs/pixart/requirements-t2i.txt"),
        *Path("scripts/active").glob("*.py"),
        *Path("scripts/active").glob("*.sh"),
    ]
    return {str(path): digest(path) for path in sorted(paths)}


def variant(index: int) -> dict[str, Any]:
    if not 0 <= index <= 4:
        raise ValueError("unknown OOM fallback")
    return dict(
        precomputed=index >= 1,
        adam8=index >= 2,
        checkpointing=index >= 3,
        batch=32 if index == 4 else 64,
    )


def select_smoke_prompts(data: Path, root: Path, cfg: dict[str, Any]) -> Path:
    rows = [
        json.loads(line)
        for line in (data / "train_prompt.jsonl").read_text().splitlines()
    ]
    count = cfg["batch"] * cfg["iterations"]
    if len(rows) < count:
        raise ValueError("insufficient training captions for the fixed smoke subset")
    chosen = random.Random(cfg["seed"]).sample(rows, count)
    content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in chosen)
    path = root / "smoke-train.jsonl"
    if path.exists() and path.read_text() != content:
        raise ValueError("saved smoke prompt order differs")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return path


def namespace(hooks: Any = None) -> dict[str, Any]:
    source = Path("third_party/GAD/train_gad_distillation.py").read_text()
    values = dict(
        __name__="grmd_external_gad",
        __file__=str(Path("third_party/GAD/train_gad_distillation.py").resolve()),
        _grmd=hooks,
    )
    exec(compile(instrument(source), values["__file__"], "exec"), values)
    return values


def fingerprint(
    cfg: dict[str, Any], checked: dict[str, Any], prompts: Path, index: int, arm: str
) -> dict[str, Any]:
    return dict(
        config=cfg,
        sources=source_hashes(),
        models=checked["model_sha256"],
        inputs=checked["inputs"],
        manifest_sha256=checked["manifest_sha256"],
        prompt_file=str(prompts.resolve()),
        prompt_sha256=digest(prompts),
        variant=variant(index),
        arm=arm,
        checkpoint_interval=cfg["checkpoint_interval"],
        iterations=cfg["iterations"],
        software={
            item.metadata["Name"]: item.version
            for item in importlib.metadata.distributions()
            if item.metadata.get("Name")
        },
    )


def validate_gpu_memory(total_bytes: int) -> None:
    """Allow reserved memory on scheduler-selected >=48GB-class GPUs.

    Job8153591's nominal48GB A40 reports46068MiB with ECC/driver reservations.
    A44GiB usable floor accepts that allocation while rejecting40GiB cards;
    the scheduler's gpu_memory=48G request still enforces the device class.
    """
    if total_bytes < 44 * 1024**3:
        raise ValueError(
            "M2 requires a scheduler-allocated >=48GB-class GPU "
            "with at least44GiB reported usable memory"
        )


def train_arm(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    import torch
    from guidance_benchmark.pixart.runtime import Hooks

    if (
        not os.environ.get("JOB_ID")
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("M2 training requires one allocated SCC GPU")
    validate_gpu_memory(torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checked = json.loads((args.root / "preflight.json").read_text())
    prompts = args.root / "smoke-train.jsonl"
    options = variant(args.variant)
    armroot = args.root / f"attempt-{args.variant}" / args.arm
    armroot.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg, checked, prompts, args.variant, args.arm)
    if (armroot / "resolved.json").exists() and json.loads(
        (armroot / "resolved.json").read_text()
    ) != fp:
        raise ValueError(
            "existing arm fingerprint differs; do not overwrite provenance"
        )
    atomic(fp, armroot / "resolved.json")
    model = checked["models"]
    hooks = Hooks(armroot, fp, options["precomputed"])
    values = namespace(hooks)
    command = [
        "train_gad_distillation.py",
        "--pretrained_model_name_or_path",
        model["teacher"],
        "--vae_model_name_or_path",
        model["vae"],
        "--train_prompt_file",
        str(prompts),
        "--output_dir",
        str(armroot / "upstream"),
        "--seed",
        str(cfg["seed"]),
        "--max_train_steps",
        str(cfg["iterations"]),
        "--train_batch_size",
        str(options["batch"]),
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
        str(cfg["total_steps"]),
        "--cfg",
        str(cfg["cfg"]),
        "--lambda_nsp",
        "1.0" if args.arm == "gad" else "0.0",
        "--nsp_epsilon",
        str(cfg["h"]),
        "--max_grad_norm",
        str(cfg["gradient_clip"]),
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
    ]
    if options["adam8"]:
        command.append("--use_8bit_adam")
    if options["checkpointing"]:
        command.append("--gradient_checkpointing")
    sys.argv = command
    started = now()
    torch.cuda.reset_peak_memory_stats()
    try:
        values["main"]()
    except torch.cuda.OutOfMemoryError:
        atomic(
            dict(
                status="cuda_oom", started_at=started, ended_at=now(), variant=options
            ),
            armroot / "outcome.json",
        )
        raise SystemExit(75)
    timing = json.loads((armroot / "timing.json").read_text())
    if (
        timing["step"] != cfg["iterations"]
        or abs(timing["effective_student_lr"] - cfg["student_lr"]) > 1e-12
    ):
        raise ValueError("smoke did not finish the declared updates/effective LR")
    atomic(
        dict(
            status="completed",
            started_at=started,
            ended_at=now(),
            variant=options,
            timing=timing,
        ),
        armroot / "outcome.json",
    )


def run(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    if not os.environ.get("JOB_ID"):
        raise ValueError("SCC batch smoke only; use offline unit tests locally")
    cache = Path(os.environ.get("HF_HOME", ""))
    if not cache.is_absolute():
        raise ValueError("absolute HF_HOME required")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise ValueError("commit all source changes before the SCC smoke")
    current_sources = source_hashes()
    source_record = args.root / "run-source.json"
    if (
        source_record.exists()
        and json.loads(source_record.read_text()) != current_sources
    ):
        raise ValueError("resume execution source mismatch")
    checked = preflight(cfg, args.data, cache)
    select_smoke_prompts(args.data, args.root, cfg)
    # Hash actual local weights/config/tokenizer files once before any model call.
    checked["model_sha256"] = {
        role: {
            str(path.relative_to(base)): digest(path)
            for path in Path(base).rglob("*")
            if path.is_file()
            and path.suffix in (".json", ".safetensors", ".model", ".txt")
        }
        for role, base in checked["models"].items()
    }
    if (args.root / "preflight.json").exists() and json.loads(
        (args.root / "preflight.json").read_text()
    ) != checked:
        raise ValueError("resume model/data provenance changed")
    atomic(checked, args.root / "preflight.json")
    atomic(current_sources, source_record)
    previous = args.root / "run.json"
    history = []
    if previous.exists():
        old = json.loads(previous.read_text())
        history = old.get("job_history", []) + [
            {
                key: old.get(key)
                for key in (
                    "job_id",
                    "started_at",
                    "ended_at",
                    "status",
                    "git_commit",
                    "hostname",
                    "gpu_inventory",
                )
            }
        ]
    record = dict(
        unit="M2",
        started_at=now(),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        git_dirty=False,
        job_id=os.environ["JOB_ID"],
        job_history=history,
        deterministic_algorithms="warn_only; cuDNN deterministic, benchmark disabled; remaining kernel nondeterminism possible",
        resources=dict(
            gpus=1,
            cores=int(os.environ.get("NSLOTS", "8")),
            gpu_memory_gb=48,
            walltime_seconds=43200,
        ),
        hostname=platform.node(),
        gpu_inventory=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        python=platform.python_version(),
        loaded_modules=os.environ.get("LOADEDMODULES", ""),
        config=cfg,
        sources=source_hashes(),
        inputs=checked,
        attempts=[],
    )
    record["status"] = "running"
    atomic(record, args.root / "run.json")
    ledger = args.root / "attempts.json"
    attempts = json.loads(ledger.read_text()) if ledger.exists() else []
    for index in range(5):
        complete = True
        for arm in ("gad", "tdm"):
            command = [
                sys.executable,
                "scripts/e8_cpu_guard.py",
                "--cores",
                os.environ.get("NSLOTS", "8"),
                "--module",
                "guidance_benchmark.pixart.smoke",
                "--",
                "train-arm",
                "--root",
                str(args.root),
                "--config",
                str(args.config),
                "--variant",
                str(index),
                "--arm",
                arm,
            ]
            attempt = dict(
                variant=variant(index),
                arm=arm,
                started_at=now(),
                command=command,
                job_id=os.environ["JOB_ID"],
            )
            attempts.append(attempt)
            atomic(attempts, ledger)
            result = subprocess.run(command, check=False)
            attempt.update(ended_at=now(), exit_code=result.returncode)
            atomic(attempts, ledger)
            if result.returncode == 75:
                complete = False
                break
            if result.returncode:
                record.update(status="failed", ended_at=now(), attempts=attempts)
                atomic(record, args.root / "run.json")
                raise RuntimeError(
                    "smoke failed for a non-OOM reason; no automatic fallback"
                )
        if complete:
            record["selected_variant"] = index
            break
    else:
        record.update(status="all_variants_oom", ended_at=now(), attempts=attempts)
        atomic(record, args.root / "run.json")
        raise RuntimeError("all registered OOM fallbacks exhausted")
    command = [
        sys.executable,
        "scripts/e8_cpu_guard.py",
        "--cores",
        os.environ.get("NSLOTS", "8"),
        "--module",
        "guidance_benchmark.pixart.sampling",
        "--",
        "--root",
        str(args.root),
        "--data",
        str(args.data),
        "--variant",
        str(index),
        "--config",
        str(args.config),
    ]
    result = subprocess.run(command, check=False)
    record.update(
        status="completed" if result.returncode == 0 else "sampling_failed",
        ended_at=now(),
        attempts=attempts,
    )
    atomic(record, args.root / "run.json")
    if result.returncode:
        raise RuntimeError(
            "sampling pipeline failed; retained all training checkpoints"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "train-arm"))
    parser.add_argument("--config", type=Path, default=Path("configs/pixart/m2.json"))
    parser.add_argument("--data", type=Path, default=Path("data/coco2017-prompts"))
    parser.add_argument(
        "--root", type=Path, default=Path("results/M2-pixart-gad-setup")
    )
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--arm", choices=("gad", "tdm"), default="gad")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.action == "run":
        run(args, cfg)
    else:
        train_arm(args, cfg)


if __name__ == "__main__":
    main()
