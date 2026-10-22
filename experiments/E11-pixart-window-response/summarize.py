"""Close E11 using saved development JSON only; no model or protected data calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.metrics import mean_std, passes
from guidance_benchmark.pixart.response.protocol import decision

UNIT = Path("experiments/E11-pixart-window-response")
ROOT = Path("results/E11-pixart-window-response-policy-fix")


def summary(report: dict[str, Any]) -> dict[str, Any]:
    rows, calibration = report["methods"], report["calibration"]
    if decision(rows, calibration) != report["status"]:
        raise ValueError("saved decision disagrees with frozen E11 gates")
    learned, scalar = rows["learned"], rows["scalar"]
    gates = dict(
        complete=all(row["complete"] for row in rows.values()),
        oracle_headroom=passes(rows["oracle"], calibration),
        mse_below_scalar=learned["mse"] < scalar["mse"],
        csr_above_scalar=learned["csr"] > scalar["csr"],
        absolute_csr=learned["csr"] >= 0.30,
        csr_gain=learned["gain"] >= calibration["gain"],
        clip_quality=learned["clip_ratio"] >= 0.95,
        kid_quality=learned["kid_excess"] <= calibration["kid_allowance"],
    )
    return dict(
        status=report["status"],
        gates=gates,
        selected_epoch=report["candidate"]["epoch"],
        confirmation_eligible=report["status"] == "development_response_passed",
        methods={
            name: {
                key: mean_std([r[key] for r in row["per_seed"]])
                for key in ("mse", "csr")
            }
            for name, row in rows.items()
        },
        limitation="Development only; no confirmed response, student transfer or speedup.",
    )


def main() -> None:
    report_path = ROOT / "report.json"
    report = json.loads(report_path.read_text())
    value = summary(report)
    run = json.loads((ROOT / "run.json").read_text())["attempts"][-1]
    value.update(
        source_sha256={
            str(p): digest(p)
            for p in (
                report_path,
                ROOT / "run.json",
                ROOT / "images/development.json",
                ROOT / "images/candidate.json",
            )
        },
        run=run,
        scheduler_accounting=json.loads((UNIT / "jobs/8213632.json").read_text())[
            "scheduler_accounting"
        ],
    )
    lines = [
        "# E11 completed development result",
        "",
        f"Status: **{value['status']}**.",
        "",
        "| Method | Response MSE, mean ± sample std | CSR, mean ± sample std |",
        "|---|---:|---:|",
    ]
    for name, row in value["methods"].items():
        a, b = row["mse"], row["csr"]
        lines.append(
            f"|{name}|{a['mean']:.6f} ± {a['std']:.6f}|{b['mean']:.6f} ± {b['std']:.6f}|"
        )
    lines += [
        "",
        f"Shared MSE-selected epoch: {value['selected_epoch']}. No alternate-epoch image selection.",
        "",
        "| Registered condition | Passed |",
        "|---|---|",
    ]
    lines += [f"|{key}|{passed}|" for key, passed in value["gates"].items()]
    lines += [
        "",
        "Learned response lowers MSE but loses CSR to scalar and misses the absolute CSR floor. "
        "This shows endpoint MSE improvement is insufficient for the registered control gate. "
        "It does not establish a capacity, training-duration or sampler cause. "
        "No confirmation was opened; approximate-state response transfer remains blocked.",
        "",
        "Scheduler exit0 means software completed, not scientific success. "
        "Sources, seeds, variance and actual runtime are in summary.json. "
        "Official tests and confirmation stay unopened. Independent student baselines may be "
        "registered under decision0003; they are not evidence of a passing response method.",
        "",
    ]
    (UNIT / "summary.json").write_text(json.dumps(value, indent=2) + "\n")
    (UNIT / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
