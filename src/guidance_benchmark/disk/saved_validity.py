"""A4: deterministic diagnosis of saved E5 evaluator records, without model calls."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ("unguided", "identity", "scalar", "learned", "oracle")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def failure_flags(record: dict[str, object]) -> dict[str, bool]:
    radius = record["radius"]
    return {
        "empty_or_nonfinite": radius is None,
        "fragmentation": float(record["main_component_fraction"]) < 0.95,
        "radius": radius is None or not 2.5 <= float(radius) <= 5.5,
        "disk_iou": float(record["disk_iou"]) < 0.85,
    }


def cohort_summary(
    records: list[dict[str, object]], outputs: np.ndarray
) -> dict[str, object]:
    counts = {
        name: 0
        for name in failure_flags(
            {"radius": None, "main_component_fraction": 0, "disk_iou": 0}
        )
    }
    for record in records:
        for name, present in failure_flags(record).items():
            counts[name] += int(present)
    count = len(records)
    rates = {name: value / count if count else None for name, value in counts.items()}
    return {
        "count": count,
        "failure_counts": counts,
        "failure_rates": rates,
        "dominant": [
            name for name, value in rates.items() if value is not None and value > 0.5
        ],
        "raw_out_of_range_fraction": float(((outputs < 0) | (outputs > 1)).mean())
        if count
        else None,
    }


def analyze(report_path: Path, units_dir: Path) -> dict[str, object]:
    report = json.loads(report_path.read_text())
    if report["status"] != "passed" or [r["seed"] for r in report["runs"]] != [
        83,
        89,
        97,
    ]:
        raise ValueError("not the completed registered E5 run")
    pooled = {
        name: {"records": [], "outputs": [], "per_seed_count": {}}
        for name in (
            "learned_invalid",
            "oracle_valid_learned_invalid",
            "scalar_valid_learned_invalid",
        )
    }
    validity = {method: [] for method in METHODS}
    sources = {str(report_path): digest(report_path)}
    for run in report["runs"]:
        seed = run["seed"]
        unit = units_dir / f"confirmation-seed-{seed}.npz"
        metadata_path = unit.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        if digest(unit) != metadata["artifact_sha256"] or metadata["run"] != run:
            raise ValueError("saved unit integrity/report mismatch")
        sources[str(unit)] = digest(unit)
        sources[str(metadata_path)] = digest(metadata_path)
        with np.load(unit, allow_pickle=False) as archive:
            ids = archive["sample_ids"]
            expected = np.array([f"e5-confirmation-{i:06d}" for i in range(1000)])
            if not np.array_equal(ids, expected):
                raise ValueError("unexpected E5 confirmation IDs")
            flags = {}
            for method in METHODS:
                flags[method] = archive[method + "_valid"]
                if flags[method].shape != (1000,) or flags[method].dtype != np.bool_:
                    raise ValueError("malformed saved validity flags")
                rate = float(flags[method].mean())
                if abs(rate - run["methods"][method]["valid_image_rate"]) > 1e-12:
                    raise ValueError("saved validity does not reproduce report")
                validity[method].append(rate)
            learned_records = [
                json.loads(str(value)) for value in archive["learned_per_sample_json"]
            ]
            if len(learned_records) != 1000 or any(
                r["sample_id"] != str(i) or bool(r["valid"]) != bool(v)
                for r, i, v in zip(learned_records, ids, flags["learned"])
            ):
                raise ValueError("saved evaluator records disagree with IDs/flags")
            masks = {
                "learned_invalid": ~flags["learned"],
                "oracle_valid_learned_invalid": flags["oracle"] & ~flags["learned"],
                "scalar_valid_learned_invalid": flags["scalar"] & ~flags["learned"],
            }
            for name, mask in masks.items():
                pooled[name]["records"].extend(
                    [r for r, keep in zip(learned_records, mask) if keep]
                )
                pooled[name]["outputs"].append(archive["learned"][mask])
                pooled[name]["per_seed_count"][str(seed)] = int(mask.sum())
    aggregates = {
        method: {
            "per_seed": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
        for method, values in validity.items()
    }
    for method, values in aggregates.items():
        if (
            abs(
                values["mean"] - report["aggregate"][method]["valid_image_rate"]["mean"]
            )
            > 1e-12
        ):
            raise ValueError("aggregate validity mismatch")
    cohorts = {
        name: cohort_summary(item["records"], np.concatenate(item["outputs"]))
        | {"per_seed_count": item["per_seed_count"]}
        for name, item in pooled.items()
    }
    return {
        "source_job": 7999572,
        "source_commit": report["git_commit"],
        "source_sha256": sources,
        "validity": aggregates,
        "cohorts": cohorts,
        "e5_gate_unchanged": report["decision_rule"],
    }


def render(report: dict[str, object]) -> str:
    lines = [
        "# A4: E5 Saved Validity Diagnosis",
        "",
        "No model calls or evaluator reruns. All three saved confirmation seeds verified.",
        "",
        "| Method | Validity mean ± std |",
        "|---|---|",
    ]
    for name, item in report["validity"].items():
        lines.append(f"| {name} | {item['mean']:.6f} ± {item['std']:.6f} |")
    for name, item in report["cohorts"].items():
        lines += [
            "",
            f"## {name}",
            "",
            f"Count: {item['count']}; per seed: `{item['per_seed_count']}`.",
            "",
            "| Failure flag (overlapping) | Count | Rate |",
            "|---|---|---|",
        ]
        for flag, count in item["failure_counts"].items():
            value = item["failure_rates"][flag]
            lines.append(
                f"| {flag} | {count} | {value:.6f} |"
                if value is not None
                else f"| {flag} | {count} | — |"
            )
        lines += [
            "",
            f"Dominant (>50%): `{item['dominant']}`.",
            f"Raw clipping fraction: `{item['raw_out_of_range_fraction']}`.",
        ]
    lines += [
        "",
        "Flags describe saved geometry failures, not their cause. E5 remains passed.",
        "Transition to MNIST separately; use independent class and distribution-quality checks.",
        "Do not treat classification confidence as validity or tune on these confirmation outputs.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/e5-window-response.json")
    )
    parser.add_argument(
        "--units", type=Path, default=Path("results/E5-window-response")
    )
    args = parser.parse_args()
    reject_closed_run("analysis/A4-final")
    report = analyze(args.report, args.units)
    output = Path("reports/a4-e5-saved-validity.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    Path("analysis/A4-e5-saved-validity/summary.md").write_text(render(report))


if __name__ == "__main__":
    main()
