"""A6: diagnose saved E7 arrays without importing models or opening datasets."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def component_flags(
    arrays: dict[str, np.ndarray], threshold: float
) -> dict[str, np.ndarray]:
    raw = arrays["raw_images"]
    count = len(raw)
    if raw.shape != (count, 32, 32) or count == 0:
        raise ValueError("invalid output image shape/count")
    for key in (
        "confidence",
        "in_pixel_manifold",
        "evaluator_class",
        "quality_proxy",
        "success_proxy",
        "targets",
        "sample_ids",
    ):
        if arrays[key].shape != (count,):
            raise ValueError("unaligned saved arrays")
    classes = arrays["evaluator_class"]
    if np.any((classes < 0) | (classes > 9)):
        raise ValueError("invalid evaluator class")
    finite = np.isfinite(raw).all(axis=(1, 2)) & np.isfinite(arrays["confidence"])
    confident = arrays["confidence"] >= threshold
    member = arrays["in_pixel_manifold"].astype(bool)
    quality = finite & confident & member
    if not np.array_equal(quality, arrays["quality_proxy"]) or not np.array_equal(
        quality & (classes == arrays["targets"]), arrays["success_proxy"]
    ):
        raise ValueError("saved quality/CSR flags disagree")
    return {
        "confidence_pass": confident & finite,
        "membership_pass": member & finite,
        "quality": quality,
        "confidence_only_reject": finite & ~confident & member,
        "membership_only_reject": finite & confident & ~member,
        "both_reject": finite & ~confident & ~member,
        "nonfinite": ~finite,
    }


def by_class(labels: np.ndarray, quality: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for digit in range(10):
        selected = labels == digit
        count = int(selected.sum())
        passed = int(quality[selected].sum())
        rows.append(
            {
                "class": digit,
                "count": count,
                "quality_pass_count": passed,
                "quality_rate": passed / count if count else None,
            }
        )
    return rows


def inspect(
    report: dict[str, Any], root: Path
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    state_path = root / "run.json"
    state = json.loads(state_path.read_text())
    if state["provenance"] != report["provenance"]:
        raise ValueError("E7 report/state provenance mismatch")
    threshold = report["provenance"]["confidence_threshold"]
    result: dict[str, Any] = {}
    hashes = {str(state_path): digest(state_path)}
    examples: dict[str, Any] = {}
    expected_keys = set()
    for family in ("flow", "diffusion"):
        result[family] = {}
        for epoch in (20, 50, 100):
            arm = report["development"][family][str(epoch)]["unguided"]
            if arm["seeds"] != [131, 137, 139]:
                raise ValueError("unexpected E7 seed grid")
            rows, all_classes, all_targets, all_quality = [], [], [], []
            passes: list[dict[str, Any]] = []
            failures: list[dict[str, Any]] = []
            for index, seed in enumerate(arm["seeds"]):
                key = f"development-{family}-e{epoch}-unguided-{seed}"
                expected_keys.add(key)
                path = root / "units" / (key + ".npz")
                record_path = path.with_suffix(".json")
                if digest(record_path) != state["completed"][key]:
                    raise ValueError("saved unit JSON integrity mismatch")
                unit = json.loads(record_path.read_text())
                if (
                    digest(path) != unit["artifact_sha256"]
                    or unit["metrics"] != arm["per_seed"][index]
                ):
                    raise ValueError("saved output/report integrity mismatch")
                config = unit["config"]
                expected = {
                    "phase": "development",
                    "family": family,
                    "epoch": epoch,
                    "tau": None,
                    "strength": 0.0,
                    "seed": seed,
                    "target_seed": 1201,
                    "threshold": threshold,
                    "classifier_sha256": report["provenance"]["classifier_sha256"],
                    "teacher_sha256": report["training"][family]["snapshots"][
                        str(epoch)
                    ]["sha256"],
                }
                if any(config[name] != value for name, value in expected.items()):
                    raise ValueError("saved unit configuration mismatch")
                hashes[str(path)], hashes[str(record_path)] = (
                    digest(path),
                    digest(record_path),
                )
                with np.load(path, allow_pickle=False) as saved:
                    arrays = {name: saved[name].copy() for name in saved.files}
                count = config["count"]
                if len(arrays["raw_images"]) != count or not np.array_equal(
                    arrays["sample_ids"],
                    np.array([f"e7-development-{i:06d}" for i in range(count)]),
                ):
                    raise ValueError("saved count/IDs mismatch")
                targets = np.arange(count) % 10
                np.random.default_rng(1201).shuffle(targets)
                if not np.array_equal(targets, arrays["targets"]):
                    raise ValueError("saved target permutation mismatch")
                flags = component_flags(arrays, threshold)
                metrics = unit["metrics"]
                if (
                    abs(float(flags["quality"].mean()) - metrics["quality_proxy_rate"])
                    > 1e-6
                    or abs(
                        float(flags["membership_pass"].mean())
                        - metrics["pixel_precision_proxy"]
                    )
                    > 1e-6
                ):
                    raise ValueError("saved metric mismatch")
                class_rows = by_class(arrays["evaluator_class"], flags["quality"])
                fractions = np.array([row["count"] / count for row in class_rows])
                if not np.allclose(
                    fractions, metrics["class_fractions"], rtol=0, atol=1e-8
                ):
                    raise ValueError("saved class histogram mismatch")
                rows.append(
                    {
                        "seed": seed,
                        "count": count,
                        **{name: float(value.mean()) for name, value in flags.items()},
                        "counts": {
                            name: int(value.sum()) for name, value in flags.items()
                        },
                        "precision": metrics["pixel_precision_proxy"],
                        "recall": metrics["pixel_recall_proxy"],
                        "predicted_class": class_rows,
                        "target_class": by_class(arrays["targets"], flags["quality"]),
                    }
                )
                for good, destination in ((True, passes), (False, failures)):
                    for row in np.flatnonzero(flags["quality"] == good)[
                        : max(0, 4 - len(destination))
                    ]:
                        rejected = [
                            name
                            for name in (
                                "confidence_only_reject",
                                "membership_only_reject",
                                "both_reject",
                                "nonfinite",
                            )
                            if flags[name][row]
                        ]
                        destination.append(
                            {
                                "seed": seed,
                                "row": int(row),
                                "id": str(arrays["sample_ids"][row]),
                                "predicted_class": int(arrays["evaluator_class"][row]),
                                "status": "pass" if good else "+".join(rejected),
                                "image": arrays["raw_images"][row],
                            }
                        )
                all_classes.append(arrays["evaluator_class"])
                all_targets.append(arrays["targets"])
                all_quality.append(flags["quality"])
            names = [
                name for name, value in rows[0].items() if isinstance(value, float)
            ]
            pooled_quality = np.concatenate(all_quality)
            result[family][str(epoch)] = {
                "per_seed": rows,
                "aggregate": {
                    name: {
                        "mean": float(np.mean([r[name] for r in rows])),
                        "std": float(np.std([r[name] for r in rows])),
                    }
                    for name in names
                },
                "pooled_counts": {
                    name: sum(r["counts"][name] for r in rows)
                    for name in rows[0]["counts"]
                },
                "predicted_class": by_class(
                    np.concatenate(all_classes), pooled_quality
                ),
                "target_class": by_class(np.concatenate(all_targets), pooled_quality),
            }
            examples[f"{family}-e{epoch}"] = {"pass": passes, "fail": failures}
    if set(state["completed"]) != expected_keys:
        raise ValueError("unexpected/missing saved E7 development units")
    return result, hashes, examples


def render(result: dict[str, Any]) -> str:
    lines = [
        "# A6: saved E7 quality diagnosis",
        "",
        "All 18 saved development units; mean ± population std over generation seeds.",
        "No model calls, training, sampling, evaluator reruns or data/confirmation/test archive reads.",
        "",
        "| Family/epoch | Confidence pass | Membership/precision | Joint quality | Recall |",
        "|---|---|---|---|---|",
    ]
    for family, epochs in result.items():
        for epoch, item in epochs.items():
            values = [
                f"{item['aggregate'][key]['mean']:.6f} ± {item['aggregate'][key]['std']:.6f}"
                for key in ("confidence_pass", "precision", "quality", "recall")
            ]
            lines.append(f"| {family}/{epoch} | " + " | ".join(values) + " |")
    for family, epochs in result.items():
        for epoch, item in epochs.items():
            lines += [
                "",
                f"## {family}, epoch {epoch}",
                "",
                f"Pooled component counts: `{item['pooled_counts']}`.",
                "",
                "Predicted-class conditioning (these are evaluator labels, not human annotations).",
                "",
                "| Class | Count | Quality pass | Conditional quality |",
                "|---|---|---|---|",
            ]
            for row in item["predicted_class"]:
                rate = (
                    "not observed"
                    if row["quality_rate"] is None
                    else f"{row['quality_rate']:.6f}"
                )
                lines.append(
                    f"| {row['class']} | {row['count']} | {row['quality_pass_count']} | {rate} |"
                )
            lines += [
                "",
                f"![First passing/failing saved samples]({family}-e{epoch}-pass-fail.png)",
            ]
    lines += [
        "",
        "## Interpretation",
        "",
        "Both confidence and pixel-membership rejection must be examined together; a conjunction cannot be repaired by interpreting recognition alone as validity.",
        "Every predicted class is represented in each pooled snapshot, yet conditional quality remains poor across classes; this is not complete predicted-class collapse. Deterministic example strata include distorted strokes and some recognizable digits rejected by the proxy. Visual examples do not redefine the frozen gate or constitute human-label evaluation.",
        "Changes across epochs support a training-duration effect in this fixed setting. Predicted-class coverage and conditional quality describe imbalance without supplying ground-truth generated labels.",
        "High saved recall with lower precision is compatible with broad but off-manifold generation; pixel-space recall is not proof of perceptual diversity.",
        "These outputs are compatible with limited capacity or incomplete optimization, but cannot distinguish either from sampler discretization. E7 contains only one sampler resolution per family, so it cannot identify a sampler cause.",
        "A larger teacher with changed optimizer and a preregistered sampler grid is a joint repair test, not a causal capacity ablation. Preserve E6/E7 gates and report a negative result if it fails.",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def diagnose(report_path: Path, root: Path, output: Path, spec: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text())
    result, hashes, examples = inspect(report, root)
    output.mkdir(parents=True, exist_ok=True)
    grids = {}
    for name, strata in examples.items():
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), facecolor="white")
        grids[name] = {}
        for row, label in enumerate(("pass", "fail")):
            grids[name][label] = []
            for column in range(4):
                ax = axes[row, column]
                ax.axis("off")
                if column >= len(strata[label]):
                    ax.set_title(f"{label}: no saved sample")
                    continue
                sample = strata[label][column]
                ax.imshow(
                    np.nan_to_num((sample["image"] + 1) / 2).clip(0, 1),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                )
                ax.set_title(
                    f"s{sample['seed']} row {sample['row']} class {sample['predicted_class']}\n{sample['status']}",
                    fontsize=9,
                )
                grids[name][label].append(
                    {k: v for k, v in sample.items() if k != "image"}
                )
        fig.suptitle(
            name + ": first four per diagnostic stratum (not representative sampling)"
        )
        fig.tight_layout()
        fig.savefig(output / f"{name}-pass-fail.png", dpi=300, facecolor="white")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor="white")
    for family, epochs in result.items():
        for ax, names in zip(
            axes,
            (
                ("confidence_pass", "membership_pass", "quality"),
                ("precision", "recall"),
            ),
        ):
            for metric in names:
                values = [
                    epochs[str(epoch)]["aggregate"][metric] for epoch in (20, 50, 100)
                ]
                ax.errorbar(
                    [20, 50, 100],
                    [v["mean"] for v in values],
                    yerr=[v["std"] for v in values],
                    marker="o",
                    capsize=3,
                    label=f"{family} {metric}",
                )
            ax.set(xlabel="Epoch", ylabel="Rate", ylim=(0, 1.05))
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "trends.png", dpi=300, facecolor="white")
    plt.close(fig)
    payload = {
        "source_report": str(report_path),
        "source_job": report["scheduler_job_id"],
        "source_commit": report["git_commit"],
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "spec_sha256": digest(spec),
        "source_sha256": digest(Path(__file__)),
        "input_sha256": hashes | {str(report_path): digest(report_path)},
        "results": result,
        "grid_rows": grids,
    }
    (output / "report.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (output / "summary.md").write_text(render(result))
    outputs = {
        str(path): digest(path)
        for path in sorted(output.iterdir())
        if path.suffix in (".png", ".json", ".md") and path.name != "manifest.json"
    }
    (output / "manifest.json").write_text(
        json.dumps({"inputs": payload["input_sha256"], "outputs": outputs}, indent=2)
        + "\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    reject_closed_run("analysis/A6-final")
    diagnose(
        Path("reports/e7-mnist-longer-training.json"),
        Path("results/E7-mnist-longer-training"),
        Path("analysis/A6-e7-quality-diagnosis"),
        Path("analysis/A6-e7-quality-diagnosis/spec.md"),
    )


if __name__ == "__main__":
    main()
