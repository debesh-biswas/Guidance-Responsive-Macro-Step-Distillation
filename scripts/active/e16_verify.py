"""Run the complete offline suite in a two-core SCC verification allocation."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected-commit", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        commit != a.expected_commit
        or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
    ):
        raise ValueError("clean immutable verification checkout required")
    if not os.environ.get("JOB_ID") or int(os.environ.get("NSLOTS", "0")) != 2:
        raise ValueError("two-slot CPU batch allocation required")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = datetime.now(timezone.utc).isoformat()
        at = time.monotonic()
        log = a.output / "full-suite.log"
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, "scripts/e8_cpu_guard.py", "--cores", "2", "--tests"],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        match = re.search(r"Ran (\d+) tests in ([0-9.]+)s", log.read_text())
        passed = (
            result.returncode == 0 and match is not None and int(match.group(1)) >= 339
        )
        record = dict(
            status="passed" if passed else "failed",
            exit_code=result.returncode if passed or result.returncode else 1,
            commit=commit,
            job_id=os.environ["JOB_ID"],
            started_utc=started,
            ended_utc=datetime.now(timezone.utc).isoformat(),
            runtime_seconds=time.monotonic() - at,
            tests=int(match.group(1)) if match else None,
            cores=2,
            interop_threads=1,
            log=str(log.resolve()),
            log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        )
        temp = a.output / "verification.json.tmp"
        temp.write_text(json.dumps(record, indent=2) + "\n")
        temp.replace(a.output / "verification.json")
        raise SystemExit(record["exit_code"])


if __name__ == "__main__":
    main()
