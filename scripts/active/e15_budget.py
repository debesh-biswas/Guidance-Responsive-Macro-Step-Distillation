"""Generate the registered E15 CPU budget from the one-case replay smoke."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path, required=True)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E15-response-mechanism-diagnostic/budget.json"),
    )
    a = p.parse_args()
    report = json.loads((a.smoke / "report.json").read_text())
    manifest_path = Path(
        "experiments/E15-response-mechanism-diagnostic/input-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    key = manifest["replicates"][0]["items"][0]["key"]
    case = json.loads((a.smoke / "cases" / f"{key}.json").read_text())
    if (
        report["status"] != "complete"
        or report["mode"] != "smoke"
        or report["completed"] != 1
        or not case["replay"]["passed"]
        or report["hardware"]["torch_threads"] > 2
        or report["hardware"]["interop_threads"] != 1
        or report["hardware"]["gpu"] is not None
    ):
        raise ValueError("complete guarded one-case CPU smoke required")
    overhead = max(0.0, report["seconds"] - case["seconds"])
    expected = math.ceil(4 * (192 * case["seconds"] + overhead) + 120)
    if expected > 1800:
        raise ValueError("measured safety estimate exceeds registered30min ceiling")

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    budget = dict(
        unit="E15",
        status="registered_user_authorized",
        scope="frozen adapter inference only; no training or new images",
        smoke_report=str((a.smoke / "report.json").resolve()),
        smoke_sha256=sha(a.smoke / "report.json"),
        smoke_commit=report["git_commit"],
        input_manifest_sha256=sha(manifest_path),
        measured_case_seconds=case["seconds"],
        measured_setup_verify_seconds=overhead,
        requested_cases=192,
        adapter_forwards=576,
        safety_multiplier=4,
        startup_allowance_seconds=120,
        expected_wallclock_seconds=expected,
        walltime_ceiling_seconds=1800,
        slots=2,
        worker_cores=2,
        mem_per_core_gib=8,
        total_memory_gib=16,
        gpu_hours=0,
        cpu_core_hours_ceiling=1.0,
        expected_cpu_core_hours=2 * expected / 3600,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(budget, indent=2) + "\n")
    print(
        json.dumps(
            dict(expected_wallclock_seconds=expected, worker_cores=2, gpu_hours=0)
        )
    )


if __name__ == "__main__":
    main()
