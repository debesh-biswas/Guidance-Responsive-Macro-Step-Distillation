"""Failure-injected queue registration and historical release provenance."""

from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from guidance_benchmark.pixart.student import queue as q


class SubmissionRecoveryTests(unittest.TestCase):
    def test_partial_submission_resumes_existing_ids_and_archives_release(self) -> None:
        class Scheduler:
            def __init__(self) -> None:
                self.project = "cs599bg"
                self.successes: list[str] = []
                self.failed = False

            def active_ids(self, identifiers: list[str]) -> set[str]:
                return set()

            def submit(
                self,
                job: q.Job,
                script: Path,
                env: dict[str, str],
                dependencies: list[str],
            ) -> str:
                if len(self.successes) == 5 and not self.failed:
                    self.failed = True
                    raise RuntimeError(
                        "fixture scheduler rejects sixth job before acceptance"
                    )
                identifier = str(1000 + len(self.successes) + 1)
                self.successes.append(identifier)
                return identifier

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            unit = base / "unit"
            unit.mkdir()
            execution = base / "exec"
            (execution / "scripts/active").mkdir(parents=True)
            for script in (
                "run_e12_scc.sh",
                "run_e12_report_scc.sh",
                "run_e12_presentation_scc.sh",
            ):
                (execution / "scripts/active" / script).write_text("#!/bin/bash\n")
            old = dict(
                status="cancelled_before_start",
                jobs={"old": dict(job_id="99", status="cancelled_before_start")},
            )
            release = dict(job_ids=["99"], status="historical release")
            (unit / "queue.json").write_text(json.dumps(old))
            (unit / "release.json").write_text(json.dumps(release))
            scheduler = Scheduler()

            def git(args: list[str], **kwargs: object) -> str:
                return "commit\n" if "rev-parse" in args else ""

            with (
                patch.object(q, "UNIT", unit),
                patch.object(q.subprocess, "check_output", side_effect=git),
            ):
                with self.assertRaisesRegex(RuntimeError, "sixth"):
                    q.enqueue(
                        execution, base, base, base / "out", scheduler, new_attempt=True
                    )
                partial = json.loads((unit / "queue.json").read_text())
                self.assertEqual(len(partial["jobs"]), 5)
                self.assertEqual(partial["scheduler_project"], "cs599bg")
                self.assertTrue(
                    all(
                        rec["scheduler_project"] == "cs599bg"
                        for rec in partial["jobs"].values()
                    )
                )
                self.assertEqual(
                    json.loads((unit / "attempts/release-1.json").read_text()), release
                )
                restored = q.enqueue(execution, base, base, base / "out", scheduler)
            self.assertEqual(len(scheduler.successes), 19)
            self.assertEqual(len(set(scheduler.successes)), 19)
            for role, record in partial["jobs"].items():
                self.assertEqual(restored["jobs"][role], record)
            first = restored["jobs"]["train-9601-tdm"]
            self.assertEqual(first["ordering_dependencies"], ["1005"])
            self.assertEqual(first["dependencies"], ["1002", "1004"])
            self.assertEqual(first["environment"]["E12_PREDECESSOR"], "1002:1004")

    def test_conflicting_release_archive_stops_before_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            unit = base / "unit"
            (unit / "attempts").mkdir(parents=True)
            old = dict(
                status="cancelled_before_start",
                jobs={"old": dict(job_id="99", status="cancelled_before_start")},
            )
            (unit / "queue.json").write_text(json.dumps(old))
            (unit / "release.json").write_text(json.dumps(dict(ids=["99"])))
            (unit / "attempts/release-1.json").write_text(
                json.dumps(dict(ids=["different"]))
            )

            class Scheduler:
                def active_ids(self, identifiers: list[str]) -> set[str]:
                    return set()

                def submit(self, *args: object) -> str:
                    raise AssertionError("must not submit")

            def git(args: list[str], **kwargs: object) -> str:
                return "commit\n" if "rev-parse" in args else ""

            with (
                patch.object(q, "UNIT", unit),
                patch.object(q.subprocess, "check_output", side_effect=git),
            ):
                with self.assertRaisesRegex(ValueError, "release archive differs"):
                    q.enqueue(
                        base, base, base, base / "out", Scheduler(), new_attempt=True
                    )
            self.assertEqual(json.loads((unit / "queue.json").read_text()), old)
            self.assertEqual(
                json.loads((unit / "attempts/release-1.json").read_text()),
                dict(ids=["different"]),
            )
