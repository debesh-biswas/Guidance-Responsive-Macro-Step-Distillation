"""STUDY1 report (CPU only): per-run metrics and the registered paired comparisons."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

CONTRASTS = (
    ("fast", "slow"), ("slow_at_4", "slow"), ("fast_box_all", "fast"), ("fast", "fast_box_off"), ("slow", "slow_box_off"),
    # Addendum A: box read only in a window
    ("slow_mid", "slow"), ("slow_late", "slow"), ("slow_pixart_window", "slow"), ("fast_mid", "fast_box_all"), ("fast_late", "fast_box_all"),
    # FLUX pair (InstanceAssemble)
    ("schnell", "dev"), ("dev_at_4", "dev"), ("schnell_box_all", "schnell"), ("schnell", "schnell_box_off"),
)
FIELDS = ("placement_iou_050", "placement_iou_030", "placement_center")


def load_run(run_dir: Path) -> dict[int, dict[str, Any]]:
    out = {}
    for path in sorted(run_dir.glob("*.json")):
        record = json.loads(path.read_text())
        feature = np.load(path.with_suffix(".npy"))
        out[int(record["row"]["image_id"])] = dict(record, feature=feature)
    return out


def success(record: dict[str, Any], field: str) -> float:
    """Invalid images count as failures, never dropped."""
    score = record["score"]
    return float(bool(score.get("valid", True)) and bool(score.get(field, False)))


def bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 1) -> dict[str, float]:
    diff = a - b
    draws = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    stats = diff[draws].mean(axis=1)
    return dict(difference=float(diff.mean()), lower95=float(np.quantile(stats, 0.025)), upper95=float(np.quantile(stats, 0.975)))


def summarize(root: Path) -> dict[str, Any]:
    from guidance_benchmark.pixart.layout.metrics import kid
    from guidance_benchmark.pixart.student.metrics import frechet_distance

    runs = {d.name: load_run(d) for d in sorted(root.iterdir()) if d.is_dir()}
    ids = sorted(set.intersection(*(set(r) for r in runs.values()))) if runs else []
    reference = runs.get("reference")
    ref_feat = np.stack([reference[i]["feature"] for i in ids]) if reference else None
    table: dict[str, Any] = {}
    for name, run in runs.items():
        recs = [run[i] for i in ids]
        row: dict[str, Any] = {f: float(np.mean([success(r, f) for r in recs])) for f in FIELDS}
        row.update(
            images=len(recs),
            invalid=sum(not r["score"].get("valid", True) for r in recs),
            hits_iou_050=int(sum(success(r, "placement_iou_050") for r in recs)),
            clip=float(np.nanmean([r["score"].get("clip", np.nan) for r in recs])),
            seconds=float(np.mean([r["meta"]["seconds"] for r in recs])),
        )
        if ref_feat is not None and name != "reference":
            feat = np.stack([r["feature"] for r in recs])
            keep = np.isfinite(feat).all(axis=1)
            row.update(fid_vs_reference=frechet_distance(feat[keep], ref_feat), kid_vs_reference=kid(feat[keep], ref_feat))
        table[name] = row
    contrasts = {}
    for a, b in CONTRASTS:
        if a in runs and b in runs:
            xa = np.array([success(runs[a][i], "placement_iou_050") for i in ids])
            xb = np.array([success(runs[b][i], "placement_iou_050") for i in ids])
            contrasts[f"{a}-vs-{b}"] = bootstrap(xa, xb)
    return dict(prompts=len(ids), runs=table, contrasts=contrasts, scope="descriptive study; inference only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/STUDY1-box-conditioned-distilled-pairs/gligen"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: {f: round(v[f], 3) for f in FIELDS} for k, v in result["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
