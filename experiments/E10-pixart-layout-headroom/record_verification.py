"""Build a small source-bound verification record from saved offline logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(full: Path, smoke: Path, compatibility: Path) -> dict[str, Any]:
    log = full.read_text()
    matched = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK\b", log)
    if matched is None:
        raise ValueError("full suite did not pass")
    stub = json.loads(smoke.read_text().splitlines()[-1])
    compat = json.loads(compatibility.read_text())
    if stub["status"] != "stub_smoke_passed" or compat["status"] != "passed":
        raise ValueError("offline checks did not pass")
    budget = json.loads(
        Path("experiments/E10-pixart-layout-headroom/budget.json").read_text()
    )
    images = (
        budget["calibration_images"]
        + budget["selection_images"]
        + budget["selection_reference_images"]
    )
    backwards = (
        budget["max_guidance_backward_calls"]
        - budget["confirmation_prompts"]
        * budget["seeds_per_phase"]
        * budget["window_steps"]
    )
    dev_hours = 2 * (
        images * budget["teacher_seconds_per_image"] / 3600
        + backwards * 3 * budget["teacher_seconds_per_image"] / 40 / 3600
    )
    files = [
        *Path("src/guidance_benchmark/pixart/layout").glob("*.py"),
        *Path("tests/pixart/layout").glob("*.py"),
        Path("scripts/active/run_e10_scc.sh"),
        Path("experiments/E10-pixart-layout-headroom/spec.md"),
        Path("experiments/E10-pixart-layout-headroom/budget.json"),
        Path("experiments/E10-pixart-layout-headroom/record_verification.py"),
    ]
    return dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        branch=subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip(),
        protocol_commit="2b18a52",
        parent_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        git_dirty_at_verification=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        runtime_estimate=dict(
            development_a100_hours=dev_hours,
            development_plus_max_confirmation_a100_hours=budget[
                "with_factor_two_gpu_hours_assumed"
            ],
            actual_e10_throughput_measured=False,
        ),
        full_suite=dict(
            tests=int(matched[1]), seconds=float(matched[2]), status="passed"
        ),
        stub=stub,
        compatibility=compat,
        log_sha256={str(p): sha(p) for p in (full, smoke, compatibility)},
        source_sha256={str(p): sha(p) for p in sorted(files)},
        static_checks=dict(
            ruff="passed",
            ruff_format="passed",
            ruff_annotations="passed; ANN excluding ANN401",
            shell_syntax="passed",
            full_type_checker="unavailable; no dependency installed",
        ),
        cpu=dict(cores=2, torch_interop=1, processes="sequential"),
        prior_failure="First full pass:164 tests,1 failure: budget generator --help. Fixed by argparse before writing; unchanged public-entrypoint regression passes in final suite.",
        not_executed=[
            "pretrained teacher/evaluator model calls",
            "SCC submission",
            "formal E10 sampling or evaluation",
            "confirmation or official-test access",
            "evaluator weight download",
            "dependency installation",
        ],
        unverified=[
            "CUDA zero-guidance equivalence and recovery",
            "real pretrained evaluators and complete asset SHA manifest",
            ">=48GB fit",
            "guidance/evaluator throughput",
            "full static type checking",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-log", type=Path, required=True)
    parser.add_argument("--smoke-log", type=Path, required=True)
    parser.add_argument("--compatibility", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E10-pixart-layout-headroom/verification.json"),
    )
    args = parser.parse_args()
    result = record(args.full_log, args.smoke_log, args.compatibility)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
