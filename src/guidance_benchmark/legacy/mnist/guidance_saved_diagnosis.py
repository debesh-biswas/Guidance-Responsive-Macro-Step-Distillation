"""A7: file-only paired diagnosis of E9 RF guidance, with no model imports."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

import argparse
import json
import os
import platform
from datetime import datetime, timezone
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from guidance_benchmark.legacy.mnist.mnist_saved_diagnosis import (
    by_class,
    component_flags,
    digest,
)


BASE = Path("analysis/A7-e9-guidance-diagnosis")
COMPONENTS = (
    "confidence_only_reject",
    "membership_only_reject",
    "both_reject",
    "nonfinite",
)


def summarize(rows: list[dict[str, float]]) -> dict[str, Any]:
    return {
        key: {
            "mean": float(np.mean([r[key] for r in rows])),
            "std": float(np.std([r[key] for r in rows], ddof=1))
            if len(rows) > 1
            else 0.0,
        }
        for key in rows[0]
    }


def paired(
    control: dict[str, np.ndarray], guided: dict[str, np.ndarray], threshold: float
) -> dict[str, float]:
    """Rows must identify the same initial-noise seed, targets and sample IDs."""
    if any(
        not np.array_equal(control[key], guided[key])
        for key in ("targets", "sample_ids")
    ):
        raise ValueError("paired target/sample-ID mismatch")
    a, b = component_flags(control, threshold), component_flags(guided, threshold)
    match_a = (control["evaluator_class"] == control["targets"]) & ~a["nonfinite"]
    match_b = (guided["evaluator_class"] == guided["targets"]) & ~b["nonfinite"]
    success_a, success_b = control["success_proxy"], guided["success_proxy"]
    flags = {
        "quality_lost": a["quality"] & ~b["quality"],
        "quality_gained": ~a["quality"] & b["quality"],
        "target_match_lost": match_a & ~match_b,
        "target_match_gained": ~match_a & match_b,
        "CSR_lost": success_a & ~success_b,
        "CSR_gained": ~success_a & success_b,
        **{f"quality_lost_to_{name}": a["quality"] & b[name] for name in COMPONENTS},
    }
    result = {name: float(value.mean()) for name, value in flags.items()}
    for name in ("quality_proxy", "success_proxy"):
        result[f"delta_{name}"] = float(guided[name].mean() - control[name].mean())
    delta = guided["raw_images"].astype(np.float64) - control["raw_images"]
    if np.isfinite(delta).all():
        result["endpoint_pixel_RMS"] = float(
            np.sqrt(np.mean(delta**2, axis=(1, 2))).mean()
        )
    else:
        result["endpoint_pixel_RMS"] = (
            0.0  # Explicit finite-only rate below identifies unavailable cases.
        )
    result["endpoint_RMS_available_fraction"] = float(
        np.isfinite(delta).all(axis=(1, 2)).mean()
    )
    return result


def frozen_gate(
    arm: dict[str, Any], control: dict[str, Any], config: dict[str, Any]
) -> dict[str, bool]:
    quality, reference = (
        arm["quality_proxy_rate"]["mean"],
        control["quality_proxy_rate"]["mean"],
    )
    result = {
        "unguided_quality": reference >= config["minimum_quality"],
        "unguided_coverage": min(control["class_fractions"]["mean"])
        >= config["minimum_class_fraction"],
        "csr_gain": arm["CSR_proxy"]["mean"]
        >= control["CSR_proxy"]["mean"] + config["csr_gain"],
        "quality_floor": quality >= config["minimum_quality"],
        "quality_margin": quality >= reference - config["quality_margin"],
    }
    return result | {"passed": all(result.values())}


def read_unit(
    path: Path,
    *,
    expected_config: dict[str, Any],
    metrics: dict[str, Any],
    state: dict[str, Any],
    pins: dict[str, str],
) -> dict[str, np.ndarray]:
    meta_path = path.with_suffix(".json")
    if (
        digest(meta_path) != state["completed"][path.stem]
        or digest(meta_path) != pins[str(meta_path)]
    ):
        raise ValueError("unit metadata integrity mismatch")
    record = json.loads(meta_path.read_text())
    if record["config"] != expected_config or record["metrics"] != metrics:
        raise ValueError("unit config/report mismatch")
    if digest(path) != record["artifact_sha256"] or digest(path) != pins[str(path)]:
        raise ValueError("unit array integrity mismatch")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    count = metrics["count"]
    targets = (np.arange(count, dtype=np.int64) % 10)[
        np.random.default_rng(1201).permutation(count)
    ]
    ids = np.array([f"e8-development-{i:06d}" for i in range(count)])
    if not np.array_equal(arrays["targets"], targets) or not np.array_equal(
        arrays["sample_ids"], ids
    ):
        raise ValueError("saved target/ID sequence mismatch")
    if digest_bytes(arrays["targets"]) != expected_config["target_sha256"]:
        raise ValueError("target digest mismatch")
    flags = component_flags(arrays, expected_config["threshold"])
    reconstructed = {
        "quality_proxy_rate": float(flags["quality"].mean()),
        "CSR_proxy": float(arrays["success_proxy"].mean()),
        "pixel_precision_proxy": float(flags["membership_pass"].mean()),
        "target_class_rate": float(
            ((arrays["evaluator_class"] == targets) & ~flags["nonfinite"]).mean()
        ),
        "confidence_pass_rate": float(flags["confidence_pass"].mean()),
        **{
            name: float(flags[name].mean())
            for name in COMPONENTS
            if name != "nonfinite"
        },
    }
    if any(abs(metrics[k] - v) > 1e-6 for k, v in reconstructed.items()):
        raise ValueError("reconstructed saved metrics disagree")
    counts = np.bincount(arrays["evaluator_class"][~flags["nonfinite"]], minlength=10)
    if not np.allclose(counts / count, metrics["class_fractions"], atol=1e-8, rtol=0):
        raise ValueError("saved class histogram mismatch")
    return arrays


def digest_bytes(value: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(value.tobytes()).hexdigest()


def inspect(
    report_path: Path, root: Path, manifest_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    pins = json.loads(manifest_path.read_text())["artifact_sha256"]
    for path in (report_path, root / "run.json"):
        if digest(path) != pins[str(path)]:
            raise ValueError("pinned report/state integrity mismatch")
    report = json.loads(report_path.read_text())
    state = json.loads((root / "run.json").read_text())
    if report["provenance"] != state["provenance"] or report["experiment"] != "E9":
        raise ValueError("E9 report/state provenance mismatch")
    selected = report["development"]["flow"]["selected_teacher"]
    if selected != {"epoch": 150, "steps": 100}:
        raise ValueError("unexpected E9 RF control")
    arms = report["development"]["flow"]
    control = next(
        a for a in arms["unguided"] if a["epoch"] == 150 and a["steps"] == 100
    )
    guided = arms["guided"]
    config = report["provenance"]["metrics_config"]
    expected_grid = {
        (t, s) for t in config["guidance_times"] for s in config["strengths"]
    }
    if (
        len(guided) != 12
        or {(a["tau"], a["strength"]) for a in guided} != expected_grid
    ):
        raise ValueError("missing/duplicate guidance setting")
    threshold = report["provenance"]["threshold"]
    hashes = {
        str(path): digest(path)
        for path in (report_path, root / "run.json", manifest_path)
    }
    loaded: dict[tuple[float | None, float], list[dict[str, np.ndarray]]] = {}
    results = []
    for arm in [control, *guided]:
        if (
            arm["seeds"] != [131, 137, 139]
            or arm["epoch"] != 150
            or arm["steps"] != 100
        ):
            raise ValueError("unexpected E9 paired teacher/seed grid")
        name = (
            "unguided"
            if arm["tau"] is None
            else f"t{arm['tau']:g}-s{arm['strength']:g}"
        )
        arrays_by_seed, rows, transitions = [], [], []
        for index, seed in enumerate(arm["seeds"]):
            key = f"development-flow-e150-n100-{name}-{seed}"
            path = root / "units" / f"{key}.npz"
            unit = json.loads(path.with_suffix(".json").read_text())
            expected = {
                "phase": "development",
                "family": "flow",
                "epoch": 150,
                "steps": 100,
                "tau": arm["tau"],
                "strength": arm["strength"],
                "seed": seed,
                "teacher_sha256": report["training"]["flow"]["snapshots"]["150"][
                    "sha256"
                ],
                "target_sha256": unit["config"]["target_sha256"],
                "threshold": threshold,
            }
            arrays = read_unit(
                path,
                expected_config=expected,
                metrics=arm["per_seed"][index],
                state=state,
                pins=pins,
            )
            flags = component_flags(arrays, threshold)
            metric = arm["per_seed"][index]
            rows.append(
                {
                    **{k: float(v.mean()) for k, v in flags.items()},
                    "CSR": float(arrays["success_proxy"].mean()),
                    "target_match": metric["target_class_rate"],
                    "recall": metric["pixel_recall_proxy"],
                }
            )
            if arm["tau"] is not None:
                transitions.append(
                    paired(loaded[(None, 0.0)][index], arrays, threshold)
                )
            arrays_by_seed.append(arrays)
            hashes[str(path)], hashes[str(path.with_suffix(".json"))] = (
                digest(path),
                digest(path.with_suffix(".json")),
            )
        loaded[(arm["tau"], arm["strength"])] = arrays_by_seed
        quality = np.concatenate([a["quality_proxy"] for a in arrays_by_seed])
        success = np.concatenate([a["success_proxy"] for a in arrays_by_seed])
        targets = np.concatenate([a["targets"] for a in arrays_by_seed])
        classes = np.concatenate([a["evaluator_class"] for a in arrays_by_seed])
        target_rows = by_class(targets, quality)
        for digit, row in enumerate(target_rows):
            row["CSR_count"] = int(success[targets == digit].sum())
            row["CSR"] = row["CSR_count"] / row["count"]
        results.append(
            {
                "name": name,
                "tau": arm["tau"],
                "strength": arm["strength"],
                "seeds": arm["seeds"],
                "per_seed": rows,
                "aggregate": summarize(rows),
                "paired_per_seed": transitions,
                "paired": summarize(transitions) if transitions else {},
                "predicted_classes": by_class(classes, quality),
                "target_classes": target_rows,
                "stored_quality_mean": arm["aggregate"]["quality_proxy_rate"]["mean"],
                "stored_CSR_mean": arm["aggregate"]["CSR_proxy"]["mean"],
                "frozen_gate": frozen_gate(
                    arm["aggregate"], control["aggregate"], config
                ),
            }
        )
    payload = {
        "source_job": report["scheduler_job_id"],
        "source_commit": report["git_commit"],
        "threshold": threshold,
        "resolved_gates": {
            k: config[k]
            for k in (
                "minimum_quality",
                "minimum_class_fraction",
                "csr_gain",
                "quality_margin",
            )
        },
        "input_sha256": hashes,
        "results": results,
        "DDPM_unguided_report_only": report["development"]["diffusion"]["unguided"],
        "std_convention": "sample (ddof=1); original E9 engine uses population std, means and gates unchanged",
    }
    return payload, loaded


def render(payload: dict[str, Any]) -> str:
    results = payload["results"]
    lines = [
        "# A7: saved E9 RF guidance diagnosis",
        "",
        "## Findings",
        "",
        "The RF unguided teacher passes; none of the saved guidance settings passes the combined guidance gates.",
        "All figures and numbers use saved development outputs only; no model, evaluator or dataset reads.",
        "Mean ± sample std over generation seeds131/137/139; not independent training replications.",
        "Original E9 aggregation uses population std despite its spec saying sample std. A7 explicitly uses sample std; no frozen gate/mean changes.",
        "",
        "| Setting (time/strength) | Quality | Confidence pass | Membership/precision | Recall | CSR | Target match | Failed frozen gates |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        values = [
            f"{item['aggregate'][k]['mean']:.6f} ± {item['aggregate'][k]['std']:.6f}"
            for k in (
                "quality",
                "confidence_pass",
                "membership_pass",
                "recall",
                "CSR",
                "target_match",
            )
        ]
        failed = ", ".join(
            k for k, v in item["frozen_gate"].items() if not v and k != "passed"
        )
        lines.append(
            f"| {item['name']} | "
            + " | ".join(values)
            + f" | {('n/a: unguided control' if item['tau'] is None else failed or 'none')} |"
        )
    baseline = results[0]["aggregate"]
    most_control = max(results[1:], key=lambda item: item["aggregate"]["CSR"]["mean"])
    highest_quality = max(
        results[1:], key=lambda item: item["aggregate"]["quality"]["mean"]
    )
    current = most_control["aggregate"]
    lines += [
        "",
        "Descriptive extremes across the complete grid (not new selections):",
        f"- Largest CSR: {most_control['name']}, {current['CSR']['mean']:.6f} versus unguided {baseline['CSR']['mean']:.6f}; quality {current['quality']['mean']:.6f} versus {baseline['quality']['mean']:.6f}.",
        f"- At that setting, confidence-pass change {current['confidence_pass']['mean'] - baseline['confidence_pass']['mean']:+.6f}; pixel-membership change {current['membership_pass']['mean'] - baseline['membership_pass']['mean']:+.6f}.",
        f"- Highest guided quality: {highest_quality['name']}, {highest_quality['aggregate']['quality']['mean']:.9f}; CSR gain {highest_quality['aggregate']['CSR']['mean'] - baseline['CSR']['mean']:+.6f}. Gate decisions above use unrounded stored means.",
    ]
    lines += [
        "",
        "## Paired changes and losses",
        "",
        "Rates use all500 aligned rows per seed. Lost and gained rows can cancel in the net change.",
        "",
        "| Setting | Quality lost | Quality gained | CSR gained | CSR lost | Lost quality: confidence only | membership only | both | Endpoint pixel RMS |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in results[1:]:
        values = [
            f"{item['paired'][k]['mean']:.6f} ± {item['paired'][k]['std']:.6f}"
            for k in (
                "quality_lost",
                "quality_gained",
                "CSR_gained",
                "CSR_lost",
                "quality_lost_to_confidence_only_reject",
                "quality_lost_to_membership_only_reject",
                "quality_lost_to_both_reject",
                "endpoint_pixel_RMS",
            )
        ]
        lines.append(f"| {item['name']} | " + " | ".join(values) + " |")
    for item in results[1:]:
        floor = payload["resolved_gates"]["minimum_quality"]
        if abs(item["stored_quality_mean"] - floor) < 1e-6:
            gain = item["stored_CSR_mean"] - results[0]["stored_CSR_mean"]
            lines += [
                "",
                f"Numerical boundary: {item['name']} reconstructs quality {item['aggregate']['quality']['mean']:.9f} from Boolean flags; original float32 aggregation stores {item['stored_quality_mean']:.12f}, tested without rounding against {floor}. Its stored CSR gain is {gain:.9f}, so a failed CSR gate remains independent of this quality-rounding edge. Frozen decisions are preserved.",
            ]
    losses = {
        name: sum(
            item["paired"][f"quality_lost_to_{name}"]["mean"] for item in results[1:]
        )
        for name in COMPONENTS
    }
    lines += [
        "",
        f"Across the equally weighted twelve settings, the largest lost-quality stratum is **{max(losses, key=losses.get)}**. This descriptive setting average reuses the same baseline rows and is not an independent-sample estimate.",
        "",
        "![Full timing/strength trends](guidance-trends.png)",
        "",
        "![Paired transitions](paired-transitions.png)",
        "",
        "## Per-class quality and histograms",
        "",
        "Predicted labels are evaluator outputs, not human annotations. Target-class quality includes wrong-class outputs; CSR additionally requires a target match.",
    ]
    for item in results:
        lines += [
            "",
            f"### {item['name']}",
            "",
            "| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |",
            "|---|---|---|---|---|---|",
        ]
        for pred, target in zip(item["predicted_classes"], item["target_classes"]):
            rate = (
                "unobserved"
                if pred["quality_rate"] is None
                else f"{pred['quality_rate']:.6f}"
            )
            lines.append(
                f"| {pred['class']} | {pred['count']} | {rate} | {target['count']} | {target['quality_rate']:.6f} | {target['CSR']:.6f} |"
            )
        if item["tau"] is not None:
            lines += [
                "",
                f"![First six paired rows, seed131]({item['name']}-first-six.png)",
            ]
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "The saved paired endpoints establish a control/quality tradeoff for this fixed intervention grid. Confidence-only and membership-only losses are distinct from losing both; inspect the paired decomposition before attributing rejection to one component.",
        "Target-match rate counts recognized targets without requiring image quality; CSR requires both. A target-rate gain alone does not establish a usable guided teacher.",
        "Endpoint pixel RMS measures how far saved outputs move, not the internal guidance gradient norm. Figures clip to the same fixed [-1,1] range; raw arrays remain unchanged.",
        "First-six grids use fixed row indices, not selected best/worst examples, and do not constitute a human validity study. Pixel precision/recall and confidence are proxies.",
        "DDPM received no guidance evaluation because every saved unguided candidate failed the teacher floor; its original metrics are retained in report.json.",
        "These saved outputs cannot identify an implementation bug, a bad gradient direction, internal-state accuracy, or whether more epochs or another sampler/objective would fix the tradeoff. No new guidance setting is selected or authorized here. The next decision should register a targeted guidance-method comparison before any new run; more training is not established as the remedy.",
        "",
    ]
    return "\n".join(lines)


def diagnose(
    report_path: Path, root: Path, manifest_path: Path, output: Path, spec: Path
) -> dict[str, Any]:
    context = {
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty_before_outputs": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "thread_limits": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    payload, loaded = inspect(report_path, root, manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    results = payload["results"]
    for paired_plot in (False, True):
        metrics = (
            ("quality_lost", "quality_gained", "CSR_gained")
            if paired_plot
            else (
                "quality",
                "CSR",
                "both_reject",
                "confidence_only_reject",
                "membership_only_reject",
            )
        )
        fig, axes = plt.subplots(
            1, len(metrics), figsize=(4 * len(metrics), 3.7), facecolor="white"
        )
        for ax, metric in zip(axes, metrics):
            for tau in sorted({item["tau"] for item in results[1:]}):
                items = [item for item in results[1:] if item["tau"] == tau]
                values = [
                    item["paired" if paired_plot else "aggregate"][metric]
                    for item in items
                ]
                ax.errorbar(
                    [item["strength"] for item in items],
                    [v["mean"] for v in values],
                    yerr=[v["std"] for v in values],
                    marker="o",
                    capsize=3,
                    label=f"time {tau:g}",
                )
            if not paired_plot:
                ax.axhline(
                    results[0]["aggregate"][metric]["mean"],
                    color="black",
                    ls="--",
                    label="unguided",
                )
            ax.set(
                xlabel="Guidance strength",
                ylabel=metric.replace("_", " "),
                xscale="log",
            )
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(
            output
            / ("paired-transitions.png" if paired_plot else "guidance-trends.png"),
            dpi=300,
            facecolor="white",
        )
        plt.close(fig)
    grid_rows = {}
    for item in results[1:]:
        baseline, guided = (
            loaded[(None, 0.0)][0],
            loaded[(item["tau"], item["strength"])][0],
        )
        fig, axes = plt.subplots(2, 6, figsize=(13, 6.2), facecolor="white")
        for row, arrays in enumerate((baseline, guided)):
            flags = component_flags(arrays, payload["threshold"])
            for index in range(6):
                ax = axes[row, index]
                ax.imshow(
                    np.nan_to_num((arrays["raw_images"][index] + 1) / 2).clip(0, 1),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                )
                status = (
                    "quality pass"
                    if flags["quality"][index]
                    else next(k for k in COMPONENTS if flags[k][index])
                )
                ax.set_title(
                    f"row{index} target{arrays['targets'][index]} pred{arrays['evaluator_class'][index]}\n{status}",
                    fontsize=8,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if index == 0:
                    ax.set_ylabel("unguided" if row == 0 else "guided")
        fig.suptitle(f"{item['name']}: paired first six rows, seed131")
        fig.tight_layout(h_pad=3)
        fig.savefig(
            output / f"{item['name']}-first-six.png", dpi=300, facecolor="white"
        )
        plt.close(fig)
        grid_rows[item["name"]] = [
            {"seed": 131, "row": i, "sample_id": str(guided["sample_ids"][i])}
            for i in range(6)
        ]
    payload |= context | {
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty_after_figures": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "source_sha256": {
            str(Path(__file__)): digest(Path(__file__)),
            str(Path(__file__).with_name("mnist_saved_diagnosis.py")): digest(
                Path(__file__).with_name("mnist_saved_diagnosis.py")
            ),
        },
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "spec_sha256": digest(spec),
        "grid_rows": grid_rows,
    }
    (output / "report.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (output / "summary.md").write_text(render(payload))
    outputs = {
        str(p): digest(p)
        for p in sorted(output.iterdir())
        if p.suffix in (".png", ".json", ".md") and p.name != "manifest.json"
    }
    (output / "manifest.json").write_text(
        json.dumps({"inputs": payload["input_sha256"], "outputs": outputs}, indent=2)
        + "\n"
    )
    return payload


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    reject_closed_run("analysis/A7-final")
    diagnose(
        Path("reports/e9-mnist-150-epochs.json"),
        Path("results/E9-mnist-150-epochs"),
        Path("experiments/E9-mnist-150-epochs/result-manifest.json"),
        BASE,
        BASE / "spec.md",
    )


if __name__ == "__main__":
    main()
