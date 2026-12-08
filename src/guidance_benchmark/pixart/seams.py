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
A29 = R / "A29-all-seams"
A29_METHODS = {  # method -> store; region = the method's own (A29 regions29.npz, key = method name)
    "combo_full_n2_e030_p075_rmask": E38, "combo_full_n2_e030_p075_rboth_a224": R / "E48-run-b-completion",
    "combo_early_n2_e030_p075": R / "E44-early-nudges-push-only", "combo_late_n2_e030_p075_rmask": R / "E48-run-b-completion",
    "teacher_fenced": R / "E42-fenced-teacher", "teacher_anchored": R / "E43-anchored-teacher",
    "runa_push_p075": R / "E46-run-a-evaluation", "runa_push_p075_anchor": R / "E47-run-a-student-variants",
    "runa_push_p075_nolate": R / "E47-run-a-student-variants",
    "teacher_runa_fenced": R / "E46-run-a-evaluation", "teacher_runa_anchored": R / "E46-run-a-evaluation",
}
REGION_OF = {"combo_full_n2_e030_p075_rboth_a224": "combo_full_n2_e030_p075_rmask", "runa_push_p075_anchor": "runa_push_p075"}  # same pipeline up to the region
# E52/E53 students mark their edit region before the push network is used, so the region equals the box-guidance
# student's with the same recipe (2 half nudges at 899 or none, then student attention at 674; run A: plain steps, 449).
SPHERE_SEAMS = {
    **{"sphb_" + m: (R / "E52-sphere-runb-push", r) for m, r in (
        ("combo_full_n2_e030_p075_rmask", "combo_full_n2_e030_p075_rmask"), ("combo_full_n2_e030_p075_rboth_a224", "combo_full_n2_e030_p075_rmask"),
        ("combo_early_n2_e030_p075", "combo_full_n2_e030_p075_rmask"), ("combo_late_n2_e030_p075_rmask", "combo_late_n2_e030_p075_rmask"),
        ("combo_full_n0_e030_p075", "combo_late_n2_e030_p075_rmask"))},
    **{"spha_" + m: (R / "E53-sphere-runa-push", "runa_push_p075") for m in ("runa_push_p075", "runa_push_p075_anchor", "runa_push_p075_nolate")},
}
E54 = R / "E54-background-kept-teachers"
E54_METHODS = ("teacher_runa_box_anchor", "teacher_runb_box_anchor", "teacher_dsg_w1_g010_anchor", "teacher_dsg_w0_g005_anchor",
               "teacher_runa_matched")  # each with its own region (E54 regions54.npz), compared with the unguided teacher
E55 = R / "E55-copy-schedule-check"
E55_METHODS = ("combo_full_n2_e030_p075_rboth", "combo_full_n2_e030_p075_rboth_c449")  # region marked before any copy = the method's (A25 MB)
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


def plain_teacher(rep: int, shard: int, image_id: int) -> np.ndarray:
    """A29: teachers are compared with the unguided teacher from the same noise (students with the plain student)."""
    hits = list((E38 / f"confirm-replicate-{rep}/shard-{shard}/teacher/units").glob(f"*/{image_id}/original.png"))
    return np.asarray(Image.open(hits[0]).convert("RGB"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=A25 / "seams.json")
    ap.add_argument("--a29", action="store_true", help="A29: every region method, each with its own region")
    ap.add_argument("--only", nargs="*", help="restrict to these methods")
    ap.add_argument("--e54", action="store_true", help="E54: the background-kept and matched run-A teachers")
    ap.add_argument("--store", type=Path, help="E56/E57: results folder whose rows have their own regions file (--regions)")
    ap.add_argument("--regions", help="E56/E57: regions file name inside --store, e.g. regions56.npz (keys = method names)")
    ap.add_argument("--e55", action="store_true", help="E55: run-B background-copy schedules, with the method's A29 region")
    a = ap.parse_args()
    methods = {m: (st, REGION_OF.get(m, m)) for m, st in A29_METHODS.items()} if a.a29 else METHODS
    if a.a29:
        methods.update(SPHERE_SEAMS)
    if a.e54:
        methods = {m: (E54, m) for m in E54_METHODS}
    if a.e55:
        methods = {m: (E55, "MB") for m in E55_METHODS}  # A25 regions.npz: MB = the run-B method region
    if a.store:
        methods = {m: (a.store, m) for m in (a.only or [])}
    if a.only and not a.store:
        methods = {m: v for m, v in methods.items() if m in a.only}
    base, name = (a.store, a.regions) if a.store else (E54, "regions54.npz") if a.e54 else (A29, "regions29.npz") if a.a29 else (A25, "regions.npz")
    records, skipped = [], {m: 0 for m in methods}
    for rep in range(3):
        for shard in range(4):
            z = np.load(base / f"confirm-replicate-{rep}/shard-{shard}/{name}")
            for n, image_id in enumerate(z["ids"]):
                plain = png(E38, rep, shard, int(image_id), "tdm_plain")
                teacher_plain = plain_teacher(rep, shard, int(image_id))
                rec: dict[str, Any] = dict(image_id=int(image_id), rep=rep)
                for m, (store, key) in methods.items():
                    inner, outer = bands(z[key][n])
                    r = seam(png(store, rep, shard, int(image_id), m), teacher_plain if m.startswith("teacher") else plain, inner, outer)
                    if r is None:
                        skipped[m] += 1
                        continue
                    rec.update({f"{k}/{m}": v for k, v in r.items()})
                records.append(rec)
    ids = np.array([r["image_id"] for r in records])
    keys = sorted({k for r in records for k in r if "/" in k})
    summary = {k: cluster_ci(np.array([r.get(k, np.nan) for r in records], float), ids) for k in keys}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(images=len(records), skipped=skipped, band_px=WIDTH, summary=summary), indent=1))
    print(json.dumps({k: round(v["mean"], 3) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
