"""A13: paired prompt-cluster bootstrap intervals for KID excess and masked KID.

Unmasked features are the stored evaluator features; masked features are
recomputed (A12 masking) on GPU. No generation. Report only.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any
import numpy as np
from guidance_benchmark.pixart.kid_check import load_scored, mask_image

UNIT = Path("experiments/A13-kid-uncertainty")
OUT = Path("results/A13-kid-uncertainty")
E14 = Path("results/E14-student-response-training")
E27 = Path("results/E27-stronger-masked-target-headroom")
SEEDS = (9203, 9209, 9221)
M1 = "tdm_m1_s899-674-449_n2_e060"
STUDENT = ("tdm_plain", M1, "b_mask", "mask2", "mask_k2_s075")
TEACHER = ("original_guided",)
REFS = ("reference", "original")
LIMITS = dict(kid=0.006848151475780859, masked_kid=0.0073)
OUT14 = Path("results/A14-fresh-masked-kid")
E22 = Path("results/E22-fresh-prompts-and-student-optimization")
E34 = Path("results/E34-softened-combination")
E34_SELECTED = "combo_late_n2_e030_p100"
E34_MASKED_KID = 0.009022051196053779
STUDENT14 = ("tdm_plain", M1, E34_SELECTED)
E35_SELECTED = "combo_full_n2_e030_p075"
CONFIRM = {"a15": Path("results/E35-background-protected-combination"), "e36": Path("results/E36-m1-relative-confirmation"),
           "e37": Path("results/E37-closed-set-confirmation")}
E38 = Path("results/E38-clean-background-large-confirmation")
E38_SELECTION = Path("experiments/E38-clean-background-large-confirmation/selection.json")
E38_SHARDS = 4
CONFIRM_OUT = {"a15": Path("results/A15-confirm-masked-kid"), "e36": Path("results/E36-m1-relative-confirmation/kid-ci"),
               "e37": Path("results/E37-closed-set-confirmation/kid-ci")}


def layout(unit: str, rep: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Path], tuple[str, ...]]:
    """Rows and the unit-root directory for every listed method of one replicate."""
    if unit == "a13":
        rows = [json.loads(l) for l in (E14 / f"replicate-{rep}/data/development.jsonl").read_text().splitlines()]
        roots = {m: E27 / f"replicate-{rep}/student/units/{seed}" for m in STUDENT}
        roots.update({m: E14 / f"replicate-{rep}/teacher/units/{seed}" for m in (*TEACHER, *REFS)})
        return rows, roots, STUDENT
    if unit in CONFIRM:
        base = CONFIRM[unit] / f"confirm-replicate-{rep}"
        roots = {m: base / f"student/units/{seed}" for m in ("tdm_plain", M1, E35_SELECTED)}
        roots.update({m: base / f"teacher/units/{seed}" for m in (*TEACHER, *REFS)})
        return fresh_rows(roots, E35_SELECTED), roots, ("tdm_plain", M1, E35_SELECTED)
    roots = {m: E22 / f"replicate-{rep}/student/units/{seed}" for m in ("tdm_plain", M1)}
    roots[E34_SELECTED] = E34 / f"fresh-replicate-{rep}/student/units/{seed}"
    roots.update({m: E22 / f"replicate-{rep}/teacher/units/{seed}" for m in (*TEACHER, *REFS)})
    return fresh_rows(roots), roots, STUDENT14


def e38_selected() -> str:
    return json.loads(E38_SELECTION.read_text())["selected"]


E39 = Path("results/E39-completeness-checks")
E39_METHOD = "combo_full_n2_e030_p075_rmask"
E39_LADDER = (M1, "tdm_m1_s899-674-449_n3_e060", "tdm_m1_s899-674-449_n4_e060")


E40 = Path("results/E40-matched-latency-quality")
E40_LADDER = (M1, "tdm_m1_s899-674-449_n3_e040", "tdm_m1_s899-674-449_n3_e060",
              "tdm_m1_s899-674-449_n4_e030", "tdm_m1_s899-674-449_n4_e045", "tdm_m1_s899-674-449_n4_e060")


def sharded(unit: str) -> tuple[Path, int, tuple[str, ...]]:
    """(results base, shard count, student methods) of a sharded unit."""
    if unit == "e38":
        return E38, E38_SHARDS, ("tdm_plain", M1, e38_selected())
    if unit == "e39a":
        return E39 / "part-a", 4, ("tdm_plain", *E39_LADDER, E39_METHOD)
    if unit == "e39b":
        return E39 / "part-b", 2, ("tdm_plain", M1, E39_METHOD)
    if unit == "e40":
        return E40, 3, ("tdm_plain", *E40_LADDER, E39_METHOD)
    raise ValueError("not a sharded unit: " + unit)


def segments(unit: str, rep: int, seed: int) -> tuple[list[tuple[list[dict[str, Any]], dict[str, Path], Path | None]], tuple[str, ...]]:
    """(rows, roots, shard report dir) segments of one replicate; E38 pools its 4 shards, other units have one segment."""
    if unit not in ("e38", "e39a", "e39b", "e40"):
        rows, roots, student = layout(unit, rep, seed)
        return [(rows, roots, None)], student
    root, shards, student = sharded(unit)
    sel = student[-1]
    out = []
    for k in range(shards):
        base = root / f"confirm-replicate-{rep}" / f"shard-{k}"
        roots = {m: base / f"student/units/{seed}" for m in student}
        roots.update({m: base / f"teacher/units/{seed}" for m in (*TEACHER, *REFS)})
        out.append((fresh_rows(roots, sel), roots, base))
    return out, student


def fresh_rows(roots: dict[str, Path], anchor: str = E34_SELECTED) -> list[dict[str, Any]]:
    """Rows from each unit's stored generated.json; ids and boxes must agree across every store."""
    ids = sorted(int(p.name) for p in roots[anchor].iterdir() if p.is_dir())
    rows = []
    for i in ids:
        boxes = {m: json.loads((root / str(i) / f"{m}.generated.json").read_text())["row"]["box_xyxy_512"] for m, root in roots.items()}
        first = next(iter(boxes.values()))
        if any(b != first for b in boxes.values()):
            raise ValueError(f"row {i}: boxes differ across stores")
        rows.append(dict(image_id=i, box_xyxy_512=first))
    return rows


def poly_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from guidance_benchmark.pixart.layout.metrics import kernel

    return kernel(x, y)


def mmd_resampled(kxx: np.ndarray, kyy: np.ndarray, kxy: np.ndarray, idx: np.ndarray) -> float:
    """Unbiased MMD² on rows `idx` (same indices for both sets); within-set pairs from the same original row are dropped."""
    same = idx[:, None] == idx[None, :]
    xx, yy = kxx[np.ix_(idx, idx)], kyy[np.ix_(idx, idx)]
    return float(xx[~same].mean() + yy[~same].mean() - 2 * kxy[np.ix_(idx, idx)].mean())


def excess_draws(feats: dict[str, list[np.ndarray]], methods: tuple[str, ...], resamples: int, seed: int) -> dict[str, Any]:
    """feats[name][replicate] = (n, d). Returns point estimates and bootstrap draws of KID excess per method."""
    reps = len(feats["reference"])
    n = len(feats["reference"][0])
    K = []
    for r in range(reps):
        ref, orig = feats["reference"][r], feats["original"][r]
        kr = poly_kernel(ref, ref)
        k = dict(base=(poly_kernel(orig, orig), kr, poly_kernel(orig, ref)))
        for m in methods:
            x = feats[m][r]
            k[m] = (poly_kernel(x, x), kr, poly_kernel(x, ref))
        K.append(k)
    full = np.arange(n)
    point = {m: float(np.mean([mmd_resampled(*K[r][m], full) - mmd_resampled(*K[r]["base"], full) for r in range(reps)])) for m in methods}
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(resamples) for m in methods}
    for b in range(resamples):
        idx = rng.integers(0, n, n)
        base = [mmd_resampled(*K[r]["base"], idx) for r in range(reps)]
        for m in methods:
            draws[m][b] = np.mean([mmd_resampled(*K[r][m], idx) - base[r] for r in range(reps)])
    return dict(point=point, draws=draws)


def interval(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def position(lo: float, hi: float, limit: float) -> str:
    return "entirely_above_limit" if lo > limit else "entirely_below_limit" if hi < limit else "across_limit"


def summarize(result: dict[str, Any], methods: tuple[str, ...], limit: float, reference: str) -> dict[str, Any]:
    out = {}
    for m in methods:
        lo, hi = interval(result["draws"][m])
        dlo, dhi = interval(result["draws"][m] - result["draws"][reference])
        out[m] = dict(point=result["point"][m], lower95=lo, upper95=hi, position=position(lo, hi, limit),
                      vs_m1=dict(difference=result["point"][m] - result["point"][reference], lower95=dlo, upper95=dhi))
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--unit", choices=("a13", "a14", "a15", "e36", "e37", "e38", "e39a", "e39b", "e40"), default="a13")
    args = ap.parse_args()
    import torch
    from PIL import Image
    from torchvision.models import Inception_V3_Weights, inception_v3
    from guidance_benchmark.core.io import _atomic_json
    from guidance_benchmark.pixart.layout.assets import INCEPTION_FILE, cache_path

    torch.set_num_threads(4)
    net = inception_v3(weights=None, aux_logits=True, transform_input=True, init_weights=False)
    net.load_state_dict(torch.load(cache_path() / "e10" / INCEPTION_FILE, map_location="cpu", weights_only=True))
    net = net.float().cuda().eval()
    transforms = Inception_V3_Weights.IMAGENET1K_V1.transforms()
    grabbed: dict[str, Any] = {}
    net.avgpool.register_forward_hook(lambda m, i, o: grabbed.__setitem__("f", o.detach()))

    def feature(image: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            net(transforms(Image.fromarray(image)).unsqueeze(0).cuda())
        return grabbed["f"].flatten().cpu().numpy().astype(np.float32)

    student = STUDENT if args.unit == "a13" else STUDENT14 if args.unit == "a14" else sharded(args.unit)[2] if args.unit in ("e38", "e39a", "e39b", "e40") else ("tdm_plain", M1, E35_SELECTED)
    names = (*student, *TEACHER, *REFS)
    plain: dict[str, list[np.ndarray]] = {m: [] for m in names}
    masked: dict[str, list[np.ndarray]] = {m: [] for m in names}
    max_dev, n_rows = 0.0, []
    shard_gap = 0.0
    for rep, seed in enumerate(SEEDS):
        segs, _ = segments(args.unit, rep, seed)
        n_rows.append(sum(len(rows) for rows, _, _ in segs))
        seg_plain: dict[str, list[np.ndarray]] = {m: [] for m in names}
        seg_masked: dict[str, list[np.ndarray]] = {m: [] for m in names}
        for rows, roots, shard_dir in segs:
            for m in names:
                p, q = [], []
                for r in rows:
                    unit = roots[m] / str(r["image_id"])
                    image = np.asarray(Image.open(unit / f"{m}.png").convert("RGB"))
                    stored = np.load(unit / f"{m}.features.npz")["feature"]
                    fresh = feature(image)
                    max_dev = max(max_dev, float(1 - fresh @ stored / (np.linalg.norm(fresh) * np.linalg.norm(stored))))
                    s = load_scored(unit / f"{m}.scored.json")
                    q.append(feature(mask_image(image, r["box_xyxy_512"], s["detector_boxes_xyxy_512"], s["detector_labels"], s["detector_scores"], s["target_detector_label"])[0]))
                    p.append(stored)
                seg_plain[m].append(np.stack(p))
                seg_masked[m].append(np.stack(q))
            if shard_dir is not None:  # E38: each shard's masked KID must reproduce its job report
                from guidance_benchmark.pixart.layout.metrics import kid as official_kid

                sel = student[-1]
                got = official_kid(seg_masked[sel][-1], seg_masked["reference"][-1]) - official_kid(seg_masked["original"][-1], seg_masked["reference"][-1])
                want = json.loads((shard_dir / "replicate-report.json").read_text())["methods"][sel]["per_seed"][0]["masked_kid_excess"]
                shard_gap = max(shard_gap, abs(got - want))
        for m in names:
            plain[m].append(np.concatenate(seg_plain[m]))
            masked[m].append(np.concatenate(seg_masked[m]))
    methods = (*student, *TEACHER)
    masked_draws = excess_draws(masked, methods, args.resamples, 19)
    out = dict(
        unit=args.unit, rows_per_replicate=n_rows,
        kid=summarize(excess_draws(plain, methods, args.resamples, 19), methods, LIMITS["kid"], M1),
        masked_kid=summarize(masked_draws, methods, LIMITS["masked_kid"], M1),
        limits=LIMITS, resamples=args.resamples, pipeline_max_cosine_gap=max_dev, pipeline_valid=max_dev <= 0.001,
        job_id=os.environ.get("JOB_ID"), gpu=torch.cuda.get_device_name(),
    )
    if args.unit == "a14":
        gap = abs(out["masked_kid"][E34_SELECTED]["point"] - E34_MASKED_KID)
        out.update(e34_masked_kid_reproduction_gap=gap, pipeline_valid=out["pipeline_valid"] and gap <= 1e-6)
    if args.unit in ("e39a", "e40"):  # matched-latency comparisons against the M1 variants
        ladder = E39_LADDER if args.unit == "e39a" else E40_LADDER
        out["masked_kid_vs"] = {v: summarize(masked_draws, methods, LIMITS["masked_kid"], v)[E39_METHOD]["vs_m1"] for v in ladder}
    if args.unit in ("e38", "e39a", "e39b", "e40"):
        out.update(shard_masked_kid_reproduction_gap=shard_gap, pipeline_valid=out["pipeline_valid"] and shard_gap <= 1e-6)
    if args.unit in CONFIRM:
        stored = json.loads((CONFIRM[args.unit] / "confirm-report.json").read_text())["summary"][E35_SELECTED]["masked_kid_excess"]
        gap = abs(out["masked_kid"][E35_SELECTED]["point"] - stored)
        out.update(stored_masked_kid=stored, masked_kid_reproduction_gap=gap, pipeline_valid=out["pipeline_valid"] and gap <= 1e-6)
    dest = OUT if args.unit == "a13" else OUT14 if args.unit == "a14" else E38 / "kid-ci" if args.unit == "e38" else sharded(args.unit)[0] / "kid-ci" if args.unit in ("e39a", "e39b", "e40") else CONFIRM_OUT[args.unit]
    dest.mkdir(parents=True, exist_ok=True)
    _atomic_json(out, dest / "report.json")


if __name__ == "__main__":
    main()
