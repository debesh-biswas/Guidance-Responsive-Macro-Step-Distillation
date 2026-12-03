"""A19: paired background check on stored E38 images (CPU only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

E38 = Path("results/E38-clean-background-large-confirmation")
OURS, SELF = "combo_full_n2_e030_p075_rmask", "tdm_m1_s899-674-449_n2_e060"
METHODS = ("original", "original_guided", "tdm_plain", SELF, OURS)
OWN = {"original_guided": "original", SELF: "tdm_plain", OURS: "tdm_plain"}  # each guided method's unguided starting point
NAMES = {"original": "Teacher, no guidance", "original_guided": "Teacher, guided (table)", "tdm_plain": "Plain student",
         SELF: "Student self-guidance", OURS: "Ours"}
DILATE, PATCH, FLAT_STD = 16, 16, 4.0


def background_mask(box: list[float], size: int = 512, dilate: int = DILATE) -> np.ndarray:
    """True outside the requested box grown by `dilate` pixels."""
    m = np.ones((size, size), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[max(0, y0 - dilate):min(size, y1 + dilate), max(0, x0 - dilate):min(size, x1 + dilate)] = False
    return m


def gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((512, 512)), np.float64)


def ssim_bg(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    _, full = structural_similarity(a, b, data_range=255.0, full=True)
    return float(full[mask].mean())


def detail(a: np.ndarray, mask: np.ndarray) -> float:
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap[mask[1:-1, 1:-1]].mean())


def flat_share(a: np.ndarray, mask: np.ndarray, patch: int = PATCH, thr: float = FLAT_STD) -> float:
    n = a.shape[0] // patch
    tiles = a[: n * patch, : n * patch].reshape(n, patch, n, patch).transpose(0, 2, 1, 3)
    inside = mask[: n * patch, : n * patch].reshape(n, patch, n, patch).transpose(0, 2, 1, 3).all(axis=(2, 3))
    if not inside.any():
        return float("nan")
    return float((tiles.std(axis=(2, 3))[inside] < thr).mean())


def units(base: Path = E38) -> list[dict[str, Any]]:
    """One entry per (replicate, image): paths of the 5 methods' images and the row box."""
    out = []
    for rep in (0, 1, 2):
        for shard in sorted((base / f"confirm-replicate-{rep}").glob("shard-*")):
            for d in sorted((shard / "student" / "units").glob("*/*")):
                t = shard / "teacher" / "units" / d.parent.name / d.name
                paths = {m: (t if m.startswith("original") else d) / f"{m}.png" for m in METHODS}
                if not all(p.exists() for p in paths.values()):
                    continue
                row = json.loads((d / "tdm_plain.generated.json").read_text())["row"]
                out.append(dict(rep=rep, image_id=int(row["image_id"]), box=row["box_xyxy_512"], prompt=row["prompt"],
                                category=row["category"], paths={m: str(p) for m, p in paths.items()}))
    return out


def measure(u: dict[str, Any]) -> dict[str, Any]:
    mask = background_mask(u["box"])
    g = {m: gray(Path(p)) for m, p in u["paths"].items()}
    r: dict[str, Any] = dict(image_id=u["image_id"], rep=u["rep"])
    for m in METHODS:
        r[f"detail/{m}"] = detail(g[m], mask)
        r[f"flat/{m}"] = flat_share(g[m], mask)
        if m != "original":
            r[f"ssim_teacher/{m}"] = ssim_bg(g[m], g["original"], mask)
        if m in OWN:
            r[f"ssim_own/{m}"] = ssim_bg(g[m], g[OWN[m]], mask)
            r[f"detail_ratio/{m}"] = r[f"detail/{m}"] / max(detail(g[OWN[m]], mask), 1e-6)
    return r


def cluster_ci(values: np.ndarray, clusters: np.ndarray, resamples: int = 2000, seed: int = 19) -> dict[str, float]:
    """Mean with a 95% interval, resampling prompts (clusters) with replacement."""
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    ids = np.unique(clusters)
    sums = np.array([values[clusters == c].sum() for c in ids])
    counts = np.array([(clusters == c).sum() for c in ids])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        k = rng.integers(0, len(ids), len(ids))
        draws.append(sums[k].sum() / counts[k].sum())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(mean=float(values.mean()), lower95=float(lo), upper95=float(hi), n=int(len(values)))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    clusters = np.array([r["image_id"] for r in records])
    keys = sorted({k for r in records for k in r if "/" in k})
    return {k: cluster_ci(np.array([r.get(k, np.nan) for r in records], float), clusters) for k in keys}


def grid(sample: list[dict[str, Any]], out: Path, per_sheet: int = 10, size: int = 200) -> list[str]:
    files = []
    for s in range(0, len(sample), per_sheet):
        rows = sample[s:s + per_sheet]
        sheet = Image.new("RGB", (size * len(METHODS), size * len(rows) + 28), "white")
        d = ImageDraw.Draw(sheet)
        for i, m in enumerate(METHODS):
            d.text((i * size + 6, 8), NAMES[m], fill=(0, 0, 0))
        for j, u in enumerate(rows):
            for i, m in enumerate(METHODS):
                im = Image.open(u["paths"][m]).convert("RGB").resize((size, size))
                b = [v * size / 512 for v in u["box"]]
                ImageDraw.Draw(im).rectangle(b, outline=(230, 57, 70), width=2)
                sheet.paste(im, (i * size, 28 + j * size))
        f = out / f"grid-{s // per_sheet + 1}.jpg"
        sheet.save(f, quality=88)
        files.append(str(f))
    return files


def extra(store: Path, method: str, reference: list[dict[str, Any]], own: str = "original") -> list[dict[str, Any]]:
    """A20/E44: the same measures for a method stored in another unit with the E38 rows, compared with `own` (same noise)."""
    out = []
    for u in reference:
        rep_dir = Path(u["paths"]["tdm_plain"]).parents[4]  # .../confirm-replicate-r/shard-k
        p = store / rep_dir.parent.name / rep_dir.name / "student" / "units" / Path(u["paths"]["tdm_plain"]).parent.parent.name / str(u["image_id"]) / f"{method}.png"
        if not p.exists():
            raise FileNotFoundError(f"{p}: rows must match A19")
        mask = background_mask(u["box"])
        g, ref = gray(p), gray(Path(u["paths"][own]))
        ref_detail = detail(ref, mask)
        out.append({"image_id": u["image_id"], "rep": u["rep"], f"ssim_own/{method}": ssim_bg(g, ref, mask),
                    f"detail_ratio/{method}": detail(g, mask) / max(ref_detail, 1e-6), f"flat/{method}": flat_share(g, mask)})
    return out


TUNING = {"B": Path("results/E35-background-protected-combination"), "C": Path("results/E36-m1-relative-confirmation"),
          "D": Path("results/E37-closed-set-confirmation")}  # E38 tuning set -> confirm store holding tdm_plain and self-guidance
TUNING_METHODS = (OURS, "combo_full_n2_e030_p075_rboth", SELF)


def tuning(base: Path = E38) -> list[dict[str, Any]]:
    """A22: background measures on the E38 tuning rows against the plain student with the same noise."""
    out = []
    for name, ref_root in TUNING.items():
        for rep in (0, 1, 2):
            for d in sorted((base / f"tune-{name}-replicate-{rep}" / "student" / "units").glob("*/*")):
                ref = ref_root / f"confirm-replicate-{rep}" / "student" / "units" / d.parent.name / d.name
                paths = {OURS: d / f"{OURS}.png", "combo_full_n2_e030_p075_rboth": d / "combo_full_n2_e030_p075_rboth.png",
                         SELF: ref / f"{SELF}.png", "tdm_plain": ref / "tdm_plain.png"}
                if not all(p.exists() for p in paths.values()):
                    raise FileNotFoundError(f"{d}: tuning row without all images")
                a = json.loads((d / "combo_full_n2_e030_p075_rboth.generated.json").read_text())
                b = json.loads((ref / "tdm_plain.generated.json").read_text())
                if a["initial_noise_sha256"] != b["initial_noise_sha256"]:
                    raise ValueError(f"{d}: noise differs from the plain-student reference")
                row = b["row"]
                mask = background_mask(row["box_xyxy_512"])
                g = {m: gray(p) for m, p in paths.items()}
                r: dict[str, Any] = dict(image_id=int(row["image_id"]), rep=rep, set=name)
                ref_detail = detail(g["tdm_plain"], mask)
                for m in TUNING_METHODS:
                    r[f"ssim_own/{m}"] = ssim_bg(g[m], g["tdm_plain"], mask)
                    r[f"detail_ratio/{m}"] = detail(g[m], mask) / max(ref_detail, 1e-6)
                    r[f"flat/{m}"] = flat_share(g[m], mask)
                r["flat/tdm_plain"] = flat_share(g["tdm_plain"], mask)
                out.append(r)
    return out


def main() -> None:
    pa = argparse.ArgumentParser()
    pa.add_argument("--out", default="results/A19-paired-background-check")
    pa.add_argument("--extra-store", help="A20: unit results directory holding a teacher method on the E38 rows")
    pa.add_argument("--extra-method")
    pa.add_argument("--extra-own", default="original", choices=METHODS)
    pa.add_argument("--tuning", action="store_true", help="A22: E38 tuning rows (anchored student variant)")
    a = pa.parse_args()
    if a.tuning:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        records = tuning()
        (out / "report.json").write_text(json.dumps(dict(images=len(records), summary=summarize(records)), indent=1))
        return
    if a.extra_store:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        records = extra(Path(a.extra_store), a.extra_method, units(), a.extra_own)
        (out / "report.json").write_text(json.dumps(dict(images=len(records), summary=summarize(records)), indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    us = units()
    records = [measure(u) for u in us]
    (out / "per-image.json").write_text(json.dumps(records))
    rng = np.random.default_rng(2026)
    rep0 = [u for u in us if u["rep"] == 0]
    sample = [rep0[i] for i in sorted(rng.choice(len(rep0), 30, replace=False))]
    report = dict(images=len(records), summary=summarize(records), grids=grid(sample, out),
                  grid_rows=[dict(image_id=u["image_id"], prompt=u["prompt"], category=u["category"]) for u in sample],
                  settings=dict(dilate=DILATE, patch=PATCH, flat_std=FLAT_STD, resamples=2000, bootstrap_seed=19, grid_seed=2026))
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
