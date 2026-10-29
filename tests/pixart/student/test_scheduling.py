"""Offline regressions for E12 eligibility, allocation caps and replacement safety."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class SchedulingTests(unittest.TestCase):
    def test_resource_contract_and_shell_match(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        self.assertEqual(
            p.allocation_resources("train"),
            dict(
                cores=8,
                gpus=1,
                gpu_memory="48G",
                mem_per_core="8G",
                host_memory_gib=64,
                walltime_hours=48,
                worker_cores=2,
            ),
        )
        self.assertEqual(p.allocation_resources("aggregate")["cores"], 2)
        self.assertEqual(p.allocation_resources("presentation")["gpus"], 0)
        self.assertEqual(p.config()["soft_stop_seconds"], 168300)
        shell = Path("scripts/active/run_e12_scc.sh").read_text()
        for line in ("#$ -pe omp 8", "#$ -l mem_per_core=8G", "#$ -l h_rt=48:00:00"):
            self.assertIn(line, shell)
        self.assertNotIn("mem_per_core=32G", shell)

    def test_allocation_validation_rejects_wrong_slots_before_gpu_calls(self) -> None:
        p = importlib.import_module("guidance_benchmark.pixart.student.protocol")
        for action, count in [
            ("prepare", "8"),
            ("controls", "8"),
            ("train", "8"),
            ("aggregate", "2"),
        ]:
            self.assertEqual(
                p.validate_allocation(action, {"JOB_ID": "1", "NSLOTS": count})[
                    "cores"
                ],
                int(count),
            )
        for env in (
            {},
            {"JOB_ID": "1", "NSLOTS": "2"},
            {"JOB_ID": "1", "NSLOTS": "16"},
        ):
            with self.assertRaises(PermissionError):
                p.validate_allocation("train", env)
        with self.assertRaises(ValueError):
            p.allocation_resources("unknown")

    def test_worker_remains_two_core_under_eight_slot_allocation(self) -> None:
        t = importlib.import_module("guidance_benchmark.pixart.student.train")
        with (
            patch.dict(t.os.environ, {"NSLOTS": "8"}),
            patch.object(t.subprocess, "run") as run,
        ):
            t.launch(Path("/tmp/root"), Path("/tmp/output"), "tdm", 9601, 2000)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--cores") + 1], "2")

    def test_cancelled_replacement_is_explicit_archived_and_retry_idempotent(
        self,
    ) -> None:
        q = importlib.import_module("guidance_benchmark.pixart.student.queue")

        class Scheduler:
            def __init__(self) -> None:
                self.calls: list[tuple[object, dict[str, str], list[str]]] = []
                self.active: set[str] = set()

            def active_ids(self, identifiers: list[str]) -> set[str]:
                return set(identifiers) & self.active

            def submit(
                self,
                job: object,
                script: Path,
                environment: dict[str, str],
                dependencies: list[str],
            ) -> str:
                self.calls.append((job, environment, dependencies))
                return str(1000 + len(self.calls))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            unit = base / "unit"
            unit.mkdir()
            execution = base / "execution"
            (execution / "scripts/active").mkdir(parents=True)
            for name in (
                "run_e12_scc.sh",
                "run_e12_report_scc.sh",
                "run_e12_presentation_scc.sh",
            ):
                (execution / "scripts/active" / name).write_text("#!/bin/bash\n")
            old = dict(
                status="cancelled_before_start",
                execution_commit="old",
                execution_repo="/old",
                output_root=str(base / "outputs"),
                jobs={"old": dict(job_id="99", status="cancelled_before_start")},
            )
            (unit / "queue.json").write_text(json.dumps(old))
            scheduler = Scheduler()

            def git(args: list[str], **kwargs: object) -> str:
                return "new\n" if "rev-parse" in args else ""

            with (
                patch.object(q, "UNIT", unit),
                patch.object(q.subprocess, "check_output", side_effect=git),
            ):
                with self.assertRaises(ValueError):
                    q.enqueue(execution, base, base, base / "outputs", scheduler)
                scheduler.active = {"99"}
                with self.assertRaises(ValueError):
                    q.enqueue(
                        execution,
                        base,
                        base,
                        base / "outputs",
                        scheduler,
                        new_attempt=True,
                    )
                self.assertFalse((unit / "attempts/queue-1.json").exists())
                scheduler.active = set()
                out = q.enqueue(
                    execution, base, base, base / "outputs", scheduler, new_attempt=True
                )
                self.assertEqual(
                    json.loads((unit / "attempts/queue-1.json").read_text()), old
                )
                self.assertEqual(out["attempt"], 2)
                self.assertEqual(len(scheduler.calls), 19)
                # Every slot waits on its immediate predecessor,including CPU jobs.
                for index, (_, env, deps) in enumerate(scheduler.calls):
                    if index:
                        self.assertIn(str(1000 + index), deps)
                    if index == 5:
                        self.assertNotIn("1005", env.get("E12_PREDECESSOR", ""))
                # A retry with the same immutable checkout submits nothing else.
                q.enqueue(execution, base, base, base / "outputs", scheduler)
                self.assertEqual(len(scheduler.calls), 19)
                self.assertEqual(
                    out["jobs"]["prepare"]["resources"]["host_memory_gib"], 64
                )
                self.assertEqual(
                    out["jobs"]["prepare"]["resources"]["walltime_hours"], 48
                )
                self.assertEqual(
                    out["jobs"]["presentation-teacher"]["resources"]["cores"], 2
                )
