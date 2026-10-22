"""Record source-bound offline evidence; no pretrained models or runtime archives."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(root: Path) -> dict[str, Any]:
    suite = root / "full-suite.log"
    matched = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK\b", suite.read_text())
    if matched is None:
        raise ValueError("full suite did not pass")
    smoke_path = root / "smoke.log"
    smoke = json.loads(smoke_path.read_text().splitlines()[-1])
    if smoke["status"] != "stub_smoke_passed" or not smoke["confirmation_blocked"]:
        raise ValueError("synthetic smoke or gate check failed")
    from guidance_benchmark.pixart.response.model import parameter_count
    from guidance_benchmark.pixart.response.protocol import UNIT

    files = [
        *Path("src/guidance_benchmark/pixart/response").glob("*.py"),
        *Path("tests/pixart/response").glob("*.py"),
        UNIT / "spec.md",
        UNIT / "budget.json",
        UNIT / "prompt-manifest.json",
        UNIT / "record_verification.py",
        UNIT / "policy-repair.md",
        Path("scripts/active/run_e11_scc.sh"),
    ]
    # Hash-compare every pre-existing executable source/test/script to merged main.
    tracked = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "-r",
            "--name-only",
            "main",
            "src",
            "tests",
            "scripts",
            "configs",
        ],
        text=True,
    ).splitlines()
    changed = []
    for name in tracked:
        expected = subprocess.check_output(
            ["git", "rev-parse", "main:" + name], text=True
        ).strip()
        actual = subprocess.check_output(
            ["git", "hash-object", name], text=True
        ).strip()
        if actual != expected:
            changed.append(name)
    if changed:
        raise ValueError("earlier execution paths changed: " + repr(changed))
    return dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        protocol_commit="044464d",
        parent_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        branch=subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip(),
        parameter_count=parameter_count(),
        full_suite=dict(
            tests=int(matched[1]), seconds=float(matched[2]), status="passed"
        ),
        smoke=smoke,
        cpu=dict(cores=2, interop_threads=1, processes="sequential"),
        log_sha256={str(p): sha(p) for p in (suite, smoke_path)},
        source_sha256={str(p): sha(p) for p in sorted(files)},
        earlier_execution_files_checked=len(tracked),
        earlier_execution_changes=changed,
        static_checks=dict(
            ruff="passed",
            ruff_format="passed",
            ruff_annotations="passed excluding ANN401",
            shell_syntax="passed",
            compileall="passed",
            full_type_checker="unavailable; no dependency installed",
        ),
        benchmark_environment={
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "matplotlib")
        },
        not_executed=[
            "pretrained model calls",
            "formal training/sampling/evaluation",
            "SCC submission",
            "old confirmation prompt/raw-image or official-test reads",
            "new confirmation evaluation",
            "dependency installation",
        ],
        unverified=[
            "real CUDA fit",
            "real CUDA unguided/window equivalence",
            "interrupted CUDA resume",
            "E11 GPU throughput",
            "scientific response and quality gates",
            "full static type checking",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/E11-verification"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E11-pixart-window-response/verification.json"),
    )
    args = parser.parse_args()
    path = args.output
    path.write_text(json.dumps(record(args.root), indent=2) + "\n")


if __name__ == "__main__":
    main()
