"""A25 stage 2: seam measures at the edit-region border, each method against the plain student (same noise)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from guidance_benchmark.pixart.bg_paired import cluster_ci

R = Path("results")
E38 = R / "E38-clean-background-large-confirmation"
A25 = R / "A25-edit-region-seams"
METHODS = {  # method -> (store, region key)
    "combo_full_n2_e030_p075_rmask": (E38, "MB"), "combo_full_n2_e030_p075_rboth_a224": (R / "E48-run-b-completion", "MB"),
    "runa_push_p075": (R / "E46-run-a-evaluation", "MA"), "runa_push_p075_anchor": (R / "E47-run-a-student-variants", "MA"),
}
WIDTH = 8


def bands(m64: np.ndarray, width: int = WIDTH) -> tuple[np.ndarray, np.ndarray]:
    """Inner and outer bands (512 x 512) along the border of M >= 0.5 (M upsampled bilinearly)."""
    hard = ndimage.zoom(m64.astype(np.float32), 512 / m64.shape[0], order=1) >= 0.5
    inner = hard & ~ndimage.binary_erosion(hard, iterations=width)
    outer = ndimage.binary_dilation(hard, iterations=width) & ~hard
    return inner, outer


def edges(rgb: np.ndarray) -> np.ndarray:
    g = rgb.astype(np.float64).mean(2)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def seam(img: np.ndarray, plain: np.ndarray, inner: np.ndarray, outer: np.ndarray) -> dict[str, float] | None:
    if not outer.any() or not inner.any():
        return None
    band = inner | outer
    step = lambda a: float(np.linalg.norm(a[inner].astype(np.float64).mean(0) - a[outer].astype(np.float64).mean(0)))
    return dict(edge_ratio=float(edges(img)[band].mean() / max(edges(plain)[band].mean(), 1e-6)), colour_step=step(img) - step(plain))


def png(store: Path, rep: int, shard: int, image_id: int, method: str) -> np.ndarray:
    hits = list((store / f"confirm-replicate-{rep}/shard-{shard}/student/units").glob(f"*/{image_id}/{method}.png"))
    return np.asarray(Image.open(hits[0]).convert("RGB"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=A25 / "seams.json")
    a = ap.parse_args()
    records, skipped = [], {m: 0 for m in METHODS}
    for rep in range(3):
        for shard in range(4):
            z = np.load(A25 / f"confirm-replicate-{rep}/shard-{shard}/regions.npz")
            for n, image_id in enumerate(z["ids"]):
                plain = png(E38, rep, shard, int(image_id), "tdm_plain")
                rec: dict[str, Any] = dict(image_id=int(image_id), rep=rep)
                for m, (store, key) in METHODS.items():
                    inner, outer = bands(z[key][n])
                    r = seam(png(store, rep, shard, int(image_id), m), plain, inner, outer)
                    if r is None:
                        skipped[m] += 1
                        continue
                    rec.update({f"{k}/{m}": v for k, v in r.items()})
                records.append(rec)
    ids = np.array([r["image_id"] for r in records])
    keys = sorted({k for r in records for k in r if "/" in k})
    summary = {k: cluster_ci(np.array([r.get(k, np.nan) for r in records], float), ids) for k in keys}
    a.out.write_text(json.dumps(dict(images=len(records), skipped=skipped, band_px=WIDTH, summary=summary), indent=1))
    print(json.dumps({k: round(v["mean"], 3) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
