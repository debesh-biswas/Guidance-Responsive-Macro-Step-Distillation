"""Collect existing results and plot report JSONs; never import models or load data archives."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "analysis/presentation-assets"
DOCS = ROOT / "docs/presentation"
LEGACY_REF = "A2-presentation-figures"
LEGACY_COMMIT = "9c5ae97e26bdaa938bc89bfcf0c39a0e26d26314"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}
    figures: list[dict[str, object]] = []

    def report(name: str) -> dict:
        relative = "reports/" + name + ".json"
        path = ROOT / relative
        sources[relative] = sha(path)
        return json.loads(path.read_text())

    legacy_commit = LEGACY_COMMIT
    for filename in ("dataset_samples.png", "e1_metrics.png", "e1_output_examples.png", "manifest.json"):
        data = subprocess.check_output(["git", "show", f"{legacy_commit}:analysis/presentation-assets/{filename}"], cwd=ROOT)
        destination = "legacy_a2_manifest.json" if filename == "manifest.json" else filename
        (ASSETS / destination).write_bytes(data)
        if filename.endswith(".png"):
            figures.append({"figure": destination, "source_branch": LEGACY_REF, "source_commit": legacy_commit,
                            "method": "verbatim historical asset; provenance retained in legacy_a2_manifest.json"})
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    e5 = report("e5-window-response")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    methods = ("unguided", "identity", "scalar", "learned", "oracle")
    for ax, key, title in zip(axes, ("response_mse_to_oracle", "constraint_satisfaction_rate", "valid_image_rate"),
                              ("Response MSE", "Constraint satisfaction", "Disk validity")):
        ax.bar(methods, [e5["aggregate"][method][key]["mean"] for method in methods],
               yerr=[e5["aggregate"][method][key]["std"] for method in methods], capsize=4,
               color=["#999999", "#8db4d8", "#e5a458", "#397b4c", "#9a74b5"])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        if key != "response_mse_to_oracle":
            ax.set_ylim(0, 1.05)
    fig.suptitle("E5: fixed-policy oracle-state response (generation-seed mean ± std)")
    fig.savefig(ASSETS / "e5_metrics.png", dpi=300, facecolor="white")
    plt.close(fig)
    figures.append({"figure": "e5_metrics.png", "sources": ["reports/e5-window-response.json"],
                    "run_commit": e5["git_commit"], "job_id": e5["scheduler_job_id"], "dpi": 300})
    e7 = report("e7-mnist-longer-training")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for family, label in (("flow", "Rectified flow"), ("diffusion", "DDPM / DDIM")):
        epochs = [20, 50, 100]
        metrics = [e7["development"][family][str(epoch)]["unguided"]["aggregate"]["quality_proxy_rate"] for epoch in epochs]
        ax.errorbar(epochs, [100 * item["mean"] for item in metrics],
                    yerr=[100 * item["std"] for item in metrics], label=label, marker="o", capsize=5, linewidth=2)
    ax.axhline(100 * e7["provenance"]["config"]["minimum_quality"], color="#ba3737", linestyle="--", label="Frozen quality floor")
    ax.set(xlabel="Training epoch (exact EMA snapshot)", ylabel="Unguided quality proxy (%)",
           title="E7: more epochs help, but the teacher gate still fails", ylim=(0, 100), xticks=[20, 50, 100])
    ax.legend(loc="upper left")
    fig.savefig(ASSETS / "e7_quality.png", dpi=300, facecolor="white")
    plt.close(fig)
    figures.append({"figure": "e7_quality.png", "sources": ["reports/e7-mnist-longer-training.json"],
                    "run_commit": e7["git_commit"], "job_id": e7["scheduler_job_id"], "dpi": 300})
    for source, destination in (("reports/e5-window-response.png", "e5_saved_examples.png"),
                                ("reports/a5-mnist-quality-proxy-audit.png", "a5_quality_audit.png")):
        path = ROOT / source
        sources[source] = sha(path)
        shutil.copyfile(path, ASSETS / destination)
        figures.append({"figure": destination, "sources": [source], "method": "verbatim saved run figure"})
    for family in ("flow", "diffusion"):
        for epoch in (20, 50, 100):
            source = f"results/E7-mnist-longer-training/grids/development-{family}-e{epoch}-unguided.png"
            destination = f"e7_{family}_epoch_{epoch}_examples.png"
            sources[source] = sha(ROOT / source)
            shutil.copyfile(ROOT / source, ASSETS / destination)
            figures.append({"figure": destination, "sources": [source], "method": "verbatim first-six saved grid",
                            "run_commit": e7["git_commit"], "job_id": e7["scheduler_job_id"]})

    e1 = report("e1-oracle-response")
    lines = ["# Generated presentation results through E7", "",
             "Generated by `scripts/build_presentation_snapshot.py` using only existing JSON/Markdown outputs.",
             "Rates are fractions unless marked otherwise; ± values are generation-seed standard deviations.",
             "Original source summaries retain their own precision and interval conventions.",
             "Historical experiments use distinct cohorts/policies; do not treat this appendix as a shared leaderboard.",
             "", "## E1: original oracle response", "",
             f"Job `{e1['scheduler_job_id']}`; executed commit `{e1['git_commit']}`.", "",
             "| Method | Response MSE | CSR | Validity |", "|---|---|---|---|"]
    for method in methods:
        metrics = e1["aggregate"][method]
        values = [f"{metrics[key]['mean']:.6f} ± {metrics[key]['std']:.6f}" for key in
                  ("response_mse_to_oracle", "constraint_satisfaction_rate", "valid_image_rate")]
        lines.append(f"| {method} | " + " | ".join(values) + " |")
    lines += ["", "Outcome: failed validity retention; source `reports/e1-oracle-response.json`.", ""]
    summaries = ["analysis/A1-e1-validity-analysis/summary.md", "experiments/E2-structure-aware-response/summary.md",
                 "analysis/A3-e2-validity-analysis/summary.md", "experiments/E3-teacher-guidance-calibration/summary.md",
                 "experiments/E4-teacher-control-headroom/summary.md", "experiments/E5-window-response/summary.md",
                 "analysis/A4-e5-saved-validity/summary.md", "experiments/E6-mnist-teacher-calibration/summary.md",
                 "analysis/A5-mnist-quality-proxy-audit/summary.md", "experiments/E7-mnist-longer-training/summary.md"]
    for relative in summaries:
        path = ROOT / relative
        sources[relative] = sha(path)
        lines += ["---", "", f"Source: [{relative}](../../{relative}).", "",
                  "\n".join("#" + line if line.startswith("#") else line for line in path.read_text().splitlines()), ""]
    (DOCS / "RESULTS.md").write_text("\n".join(lines).rstrip() + "\n")
    manifest = {"snapshot_base_commit": git("rev-parse", "HEAD"), "git_dirty_at_build": bool(git("status", "--porcelain")),
                "generator": "scripts/build_presentation_snapshot.py", "generator_sha256": sha(Path(__file__)),
                "model_calls": False, "jobs_submitted": False, "data_archives_opened": False,
                "figures": figures, "sources_sha256": sources,
                "outputs_sha256": {"analysis/presentation-assets/" + item["figure"]: sha(ASSETS / item["figure"]) for item in figures},
                "results_sha256": sha(DOCS / "RESULTS.md"),
                "skipped": ["No new teacher/model samples; saved figures only.",
                            "No CIFAR results or approximate-state/latency claims; those experiments do not exist."]}
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
