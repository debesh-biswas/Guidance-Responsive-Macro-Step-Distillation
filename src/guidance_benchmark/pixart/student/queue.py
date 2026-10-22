"""Finite provider-neutral job plan and explicit SGE adapter; dry-run by default."""

from __future__ import annotations
import argparse
import json
import logging
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.student.protocol import config, UNIT


@dataclass(frozen=True)
class Job:
    role: str
    action: str
    dependencies: tuple[str, ...] = ()
    continuation: bool = False
    seed: int | None = None
    arm: str | None = None
    cores: int = 2
    gpu: bool = True


def plan_jobs() -> list[Job]:
    jobs = [
        Job("prepare", "prepare"),
        Job("prepare-continue", "prepare", ("prepare",), True),
        Job("controls", "controls"),
        Job("controls-continue", "controls", ("controls",), True),
        Job("presentation-teacher", "presentation", ("controls-continue",), gpu=False),
    ]
    previous = {arm: "controls-continue" for arm in ("tdm", "gad")}
    for seed in config()["seeds"]:
        for arm in ("tdm", "gad"):
            role = f"train-{seed}-{arm}"
            jobs += [
                Job(
                    role,
                    "train",
                    (
                        ("prepare-continue", "controls-continue")
                        if previous[arm] == "controls-continue"
                        else (previous[arm],)
                    ),
                    seed=seed,
                    arm=arm,
                ),
                Job(role + "-continue", "train", (role,), True, seed, arm),
            ]
            previous[arm] = role + "-continue"
    jobs += [
        Job("report", "aggregate", tuple(previous.values()), gpu=False),
        Job("presentation-final", "presentation", ("report",), gpu=False),
    ]
    return jobs


class Scheduler(Protocol):
    def submit(
        self,
        job: Job,
        script: Path,
        environment: dict[str, str],
        dependencies: list[str],
    ) -> str: ...


class SGE:
    def submit(
        self,
        job: Job,
        script: Path,
        environment: dict[str, str],
        dependencies: list[str],
    ) -> str:
        if any("," in value or "\n" in value for value in environment.values()):
            raise ValueError("unsafe SGE environment encoding")
        command = [
            "qsub",
            "-h",
            "-terse",
            "-P",
            "cs505am",
            "-N",
            "grmd-e12-" + job.role,
        ]
        if dependencies:
            command += ["-hold_jid", ",".join(dependencies)]
        command += [
            "-v",
            ",".join(k + "=" + v for k, v in sorted(environment.items())),
            str(script),
        ]
        result = subprocess.run(command, check=True, text=True, capture_output=True)
        identifier = result.stdout.strip()
        if not re.fullmatch(r"[0-9]+", identifier):
            raise ValueError("unrecognized qsub result: " + identifier[:200])
        return identifier


def enqueue(
    execution: Path, presentation: Path, cache: Path, root: Path, scheduler: Scheduler
) -> dict[str, Any]:
    if not all(p.is_absolute() for p in (execution, presentation, cache, root)):
        raise ValueError("absolute existing shared SCC paths required")
    source_commit = subprocess.check_output(
        ["git", "-C", str(execution), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(
        ["git", "-C", str(execution), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("immutable execution checkout is dirty")
    path = UNIT / "queue.json"
    old = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            execution_commit=source_commit,
            execution_repo=str(execution),
            output_root=str(root),
            jobs={},
        )
    )
    if (
        old["execution_commit"] != source_commit
        or old["execution_repo"] != str(execution)
        or old["output_root"] != str(root)
    ):
        raise ValueError("submission plan differs from existing queue registry")
    for job in plan_jobs():
        if job.role in old["jobs"]:
            continue
        deps = [old["jobs"][name]["job_id"] for name in job.dependencies]
        basename = (
            "run_e12_presentation_scc.sh"
            if job.action == "presentation"
            else "run_e12_report_scc.sh"
            if job.action == "aggregate"
            else "run_e12_scc.sh"
        )
        script = execution / "scripts/active" / basename
        environment = dict(
            GRMD_REPO=str(execution),
            HF_HOME=str(cache),
            E12_RUN_ROOT=str(root),
            E12_ACTION=job.action,
            E12_PRESENTATION_REPO=str(presentation),
        )
        if deps:
            environment["E12_PREDECESSOR"] = ":".join(deps)
        if job.continuation:
            environment["E12_CONTINUATION"] = "1"
        if job.seed is not None:
            environment["E12_SEED"] = str(job.seed)
        if job.arm is not None:
            environment["E12_ARM"] = job.arm
        started = datetime.now(timezone.utc)
        identifier = scheduler.submit(job, script, environment, deps)
        record = dict(
            job_id=identifier,
            unit="E12-pixart-student-baselines",
            role=job.role,
            action=job.action,
            seed=job.seed,
            arm=job.arm,
            continuation=job.continuation,
            dependencies=deps,
            status="submitted_registration_hold",
            submitted_utc=started.isoformat(),
            submitted_local=started.astimezone(
                ZoneInfo("America/New_York")
            ).isoformat(),
            execution_commit=source_commit,
            git_dirty=False,
            execution_repo=str(execution),
            script=str(script),
            script_sha256=digest(script),
            environment=environment,
            resources=dict(
                cores=2,
                gpus=1 if job.gpu else 0,
                gpu_memory="48G" if job.gpu else None,
                host_memory_gib=64 if job.gpu else 16,
                walltime_hours=12 if job.gpu else 1,
            ),
            notification=dict(
                address="dbeeby@bu.edu", events=["begin", "end", "abort"]
            ),
            output_root=str(root),
            start_utc=None,
            end_utc=None,
            gpu=None,
            actual_runtime_seconds=None,
            recovery="finite dependency slot; actual predecessor outcomes plus config/source/hash-validated checkpoints; no automatic scientific fallback",
        )
        old["jobs"][job.role] = record
        _atomic_json(record, UNIT / "jobs" / (identifier + ".json"))
        _atomic_json(old, path)
    return old


def update_log(queue: dict[str, Any]) -> None:
    path = Path("JOB_LOG.md")
    old = path.read_text()
    heading = "## E12 finite GPU and presentation queue"
    if heading in old:
        raise ValueError(
            "E12 queue log already exists; update existing records rather than duplicate"
        )
    lines = [
        heading,
        "",
        "Fresh original-PixArt TDM/GAD students; independent baselines after negative E11. "
        "Two GPU lanes,2cores/job,12h ceiling; starts/ends/actual GPU/runtime pending. "
        "Second slots resume only validated graceful checkpoints or verify completed no-op. "
        "Measured compute floor51.73GPU-h before IO; conservative total budget in E12/budget.json. "
        "Begin/end/abort email dbeeby@bu.edu; no background log monitoring.",
        "",
        "| Job | Brief description | Submitted UTC | Cores / GPU | Start / end UTC | Actual GPU / runtime |",
        "|---|---|---|---|---|---|",
    ]
    for role, record in queue["jobs"].items():
        lines.append(
            f"|{record['job_id']}|{role}|{record['submitted_utc']}|2 / {record['resources']['gpus']}|pending / pending|pending / pending|"
        )
    lines += [
        "",
        f"Execution commit `{queue['execution_commit']}` in immutable `{queue['execution_repo']}`. "
        "Outputs: `results/E12-pixart-student-baselines/`; exact dependencies/scripts/resources/submit times "
        "are in `experiments/E12-pixart-student-baselines/jobs/`. All jobs initially held for registration "
        "and presentation commit,then released together; no additional approval required.",
        "",
    ]
    position = old.index("## ")
    path.write_text(old[:position] + "\n".join(lines) + "\n" + old[position:])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--execution-repo", type=Path)
    parser.add_argument("--presentation-repo", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if not args.submit:
        for job in plan_jobs():
            logging.getLogger("e12.queue").info(
                json.dumps(job.__dict__, sort_keys=True)
            )
        return
    if any(
        p is None
        for p in (args.execution_repo, args.presentation_repo, args.cache, args.root)
    ):
        parser.error("submission requires all shared paths")
    queue = enqueue(
        args.execution_repo, args.presentation_repo, args.cache, args.root, SGE()
    )
    update_log(queue)
    logging.getLogger("e12.queue").info(
        json.dumps(
            dict(
                jobs={role: record["job_id"] for role, record in queue["jobs"].items()},
                registration_hold=True,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
