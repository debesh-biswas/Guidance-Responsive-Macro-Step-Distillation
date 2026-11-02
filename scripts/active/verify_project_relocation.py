"""CPU batch verification with atomic per-test progress and complete accounting."""

from __future__ import annotations
import argparse
import json
import os
import platform
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from guidance_benchmark.core.relocation import atomic_bytes, sha256
from guidance_benchmark.core.execution_budget import validate_execution_budget


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_suite(
    suite: unittest.TestSuite, path: Path, metadata: dict[str, Any], *, stream: TextIO
) -> dict[str, Any]:
    planned = suite.countTestCases()
    if planned == 0:
        raise ValueError("empty verification suite cannot pass")
    state = dict(
        metadata,
        status="running",
        start=now(),
        planned=planned,
        completed=0,
        failures=[],
        errors=[],
        skipped=[],
    )

    def save() -> None:
        state["updated_at"] = now()
        atomic_bytes(path, (json.dumps(state, indent=2) + "\n").encode())

    result: unittest.TextTestResult | None = None

    def capture(current: unittest.TextTestResult) -> None:
        state.update(
            completed=current.testsRun,
            failures=[
                dict(test=t.id(), traceback=text) for t, text in current.failures
            ],
            errors=[dict(test=t.id(), traceback=text) for t, text in current.errors],
            skipped=[dict(test=t.id(), reason=reason) for t, reason in current.skipped],
        )

    class Result(unittest.TextTestResult):
        def __init__(self, output: Any, descriptions: bool, verbosity: int) -> None:
            nonlocal result
            super().__init__(output, descriptions, verbosity)
            result = self

        def stopTest(self, test: unittest.TestCase) -> None:
            super().stopTest(test)
            state["last_test"] = test.id()
            capture(self)
            save()

    save()
    try:
        result = unittest.TextTestRunner(
            stream=stream, verbosity=2, resultclass=Result
        ).run(suite)
        state["all_tests_accounted_for"] = result.testsRun == planned
        state["status"] = (
            "passed"
            if result.wasSuccessful() and result.testsRun == planned
            else "failed"
        )
    except BaseException as exc:
        state.update(
            status="failed",
            runner_error=dict(type=type(exc).__name__, message=str(exc)),
        )
        raise
    finally:
        if result is not None:
            capture(result)
            state["all_tests_accounted_for"] = result.testsRun == planned
        state["end"] = now()
        save()
    return state


def enforce_affinity(
    report: dict[str, Any],
    path: Path,
    affinity: list[int],
    expected: list[int] | None = None,
) -> None:
    report["final_cpu_affinity"] = affinity
    valid = affinity == expected if expected is not None else len(affinity) == 1
    if not valid:
        report.update(status="failed", policy_error="CPU affinity changed during tests")
    atomic_bytes(path, (json.dumps(report, indent=2) + "\n").encode())
    if not valid:
        raise ValueError("CPU affinity changed during tests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("JOB_ID"):
        raise ValueError("requires approved two-slot CPU batch allocation")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if actual != args.expected_commit or dirty:
        raise ValueError("verification checkout commit/cleanliness mismatch")
    import torch

    initial_affinity = sorted(os.sched_getaffinity(0))
    resources = validate_execution_budget(
        args.desktop,
        int(os.environ.get("NSLOTS", "0")),
        initial_affinity,
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
        "verification",
    )
    metadata = dict(
        job_id=os.environ["JOB_ID"],
        project=os.environ["VERIFY_PROJECT"],
        commit=actual,
        tracked_dirty=False,
        host=platform.node(),
        python=sys.version.split()[0],
        torch=torch.__version__,
        gpu="none (CPU-only job)",
        execution_type=resources["execution_type"],
        resources=resources,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        sources={
            str(p): sha256(p) for p in (Path(__file__), Path("scripts/e8_cpu_guard.py"))
        },
        scope="Default static/synthetic unit suite only; no formal experiments, pretrained downloads or GPU execution",
    )
    suite = unittest.defaultTestLoader.discover("tests")
    report = run_suite(suite, args.output / "report.json", metadata, stream=sys.stderr)
    enforce_affinity(
        report,
        args.output / "report.json",
        sorted(os.sched_getaffinity(0)),
        initial_affinity,
    )
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
