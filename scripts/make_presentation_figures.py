"""Build slide-ready figures from artifacts that already exist on disk.

This script performs no sampling, training, or evaluation: it only reads the
committed-run outputs under ``reports/`` and the generated benchmark arrays
under ``data/benchmark/``. The test archives are never opened.

Outputs land in ``analysis/presentation-assets/`` together with
``manifest.json``, which records the source file and SHA-256 of every input so
that each figure traces back to the run that produced it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

FIGURE_DPI = 300
#: Methods shown in the metric figure, in the order they appear on the x axis.
E1_METHODS = ("identity", "scalar", "learned", "oracle")
#: Aggregate keys to panel titles and y-axis labels.
E1_PANELS = (
    ("response_mse_to_oracle", "Response MSE to oracle", "MSE (lower is better)"),
    ("constraint_satisfaction_rate", "Constraint satisfaction rate", "rate (higher is better)"),
    ("valid_image_rate", "Valid-image rate", "rate (higher is better)"),
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(run("git", "status", "--porcelain")),
    }


def style_axes(ax: "plt.Axes") -> None:
    """Apply the shared slide styling: no top/right spines, light y grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="0.85", linewidth=0.8)
    ax.set_axisbelow(True)


def figure_e1_metrics(result: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Grouped bar panels of the registered E1 aggregates, mean +/- std over seeds."""
    aggregate = result["aggregate"]
    methods = [m for m in E1_METHODS if m in aggregate]
    seeds = result["evaluation_seeds"]

    fig, axes = plt.subplots(1, len(E1_PANELS), figsize=(13.5, 4.6), facecolor="white")
    colors = ["#9aa7b1", "#6b8fb3", "#c1543f", "#3f7d4e"][: len(methods)]

    for ax, (key, title, ylabel) in zip(axes, E1_PANELS):
        means = [aggregate[m][key]["mean"] for m in methods]
        stds = [aggregate[m][key]["std"] for m in methods]
        bars = ax.bar(
            methods, means, yerr=stds, capsize=5, color=colors,
            edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.2},
        )
        for bar, mean, std in zip(bars, means, stds):
            ax.annotate(
                f"{mean:.4g}\n±{std:.2g}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height() + std),
                textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=10,
            )
        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(labelsize=11)
        ax.margins(y=0.22)
        style_axes(ax)

    fig.suptitle(
        f"E1 oracle-state response — mean ± std over seeds {'/'.join(str(s) for s in seeds)}"
        f" ({result['evaluation_count_per_seed']} targets per seed)",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig)
    return {"methods": methods, "seeds": seeds, "panels": [p[0] for p in E1_PANELS]}


def figure_dataset_samples(train_path: Path, out_path: Path) -> dict[str, Any]:
    """2x6 grid of the first 12 training disks, by stored index."""
    with np.load(train_path) as archive:
        images = archive["images"][:12]
        centers = archive["centers"][:12]
        radii = archive["radii"][:12]
        sample_ids = archive["sample_ids"][:12]

    # Equal-aspect imshow axes shrink to the image, so tight_layout needs an
    # explicit pad or the lower row's two-line titles slide under the upper row.
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 6.6), facecolor="white")
    for ax, image, center, radius, sample_id in zip(
        axes.ravel(), images, centers, radii, sample_ids
    ):
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_title(
            f"{sample_id}\ncenter ({center[0]:.2f}, {center[1]:.2f})  r={radius:.2f}px",
            fontsize=9,
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "M1 benchmark — first 12 training disks (32x32, 4x supersampled)", fontsize=15
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3.0)
    fig.savefig(out_path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig)
    return {"count": int(len(images)), "selection": "first 12 rows by stored index"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    repo: Path = args.repo
    out_dir = repo / "analysis" / "presentation-assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    e1_json = repo / "reports" / "e1-oracle-response.json"
    e1_png = repo / "reports" / "e1-oracle-response.png"
    train_npz = repo / "data" / "benchmark" / "train.npz"

    figures: list[dict[str, Any]] = []

    result = json.loads(e1_json.read_text())
    detail = figure_e1_metrics(result, out_dir / "e1_metrics.png")
    figures.append({
        "figure": "e1_metrics.png",
        "sources": [{"path": str(e1_json.relative_to(repo)), "sha256": sha256_of(e1_json)}],
        "produced_by": "scripts/make_presentation_figures.py",
        "run_provenance": {
            "scheduler_job_id": result["scheduler_job_id"],
            "git_commit": result["git_commit"],
            "hardware": result["hardware"],
        },
        **detail,
    })

    detail = figure_dataset_samples(train_npz, out_dir / "dataset_samples.png")
    figures.append({
        "figure": "dataset_samples.png",
        "sources": [{"path": str(train_npz.relative_to(repo)), "sha256": sha256_of(train_npz)}],
        "produced_by": "scripts/make_presentation_figures.py",
        **detail,
    })

    copied = out_dir / "e1_output_examples.png"
    copied.write_bytes(e1_png.read_bytes())
    figures.append({
        "figure": "e1_output_examples.png",
        "sources": [{"path": str(e1_png.relative_to(repo)), "sha256": sha256_of(e1_png)}],
        "produced_by": "verbatim copy of the E1 run figure",
        "legend": "U unguided, I identity, S scalar, O oracle, L learned; red x marks the target",
        "run_provenance": {
            "scheduler_job_id": result["scheduler_job_id"],
            "git_commit": result["git_commit"],
        },
    })

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "work_unit": "A2-presentation-figures",
        **git_commit(repo),
        "figure_dpi": FIGURE_DPI,
        "model_runs_performed": False,
        "test_archives_read": False,
        "figures": figures,
        "skipped": [
            {
                "figure": "e1_examples.png",
                "reason": (
                    "E1 persisted only aggregate metrics; no per-sample output images or "
                    "arrays were saved, so regenerating a per-row grid would require "
                    "re-running the teacher and response models. The existing run figure "
                    "is shipped verbatim as e1_output_examples.png instead."
                ),
            },
            {
                "figure": "teacher_samples.png",
                "reason": "No teacher sample grid was ever written to disk; producing one requires sampling.",
            },
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out_dir": str(out_dir), "figures": [f["figure"] for f in figures]}, indent=2))


if __name__ == "__main__":
    main()
