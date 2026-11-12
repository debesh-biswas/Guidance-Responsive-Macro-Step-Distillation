"""A12: object-masked KID on saved E24 images (GPU Inception; no generation)."""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any
import numpy as np

UNIT = Path("experiments/A12-kid-layout-check")
OUT = Path("results/A12-kid-layout-check")
E14 = Path("results/E14-student-response-training")
E24 = Path("results/E24-first-interval-response-oracles")
SEEDS = (9203, 9209, 9221)
ALLOWANCE = 0.006848151475780859
STUDENT = ("tdm_plain", "tdm_m1_s899-674-449_n2_e060", "b_add674_e060", "a_swap449_e060_s2", "s0_teacher_n05", "s0_teacher_n10", "s0_teacher_n15")
TEACHER = ("original_guided",)


def mask_image(image: np.ndarray, box: list[float], detections: list[list[float]], labels: list[int], scores: list[float], target: int) -> tuple[np.ndarray, float]:
    """Grey out the target box and every confident target-category detection."""
    out = image.copy()
    h, w = out.shape[:2]
    keep = np.zeros((h, w), bool)
    regions = [box] + [d for d, l, s in zip(detections, labels, scores) if l == target and s >= 0.3]
    for x0, y0, x1, y1 in regions:
        sx, sy = w / 512, h / 512
        a, b = max(0, int(np.floor(x0 * sx))), max(0, int(np.floor(y0 * sy)))
        c, d = min(w, int(np.ceil(x1 * sx))), min(h, int(np.ceil(y1 * sy)))
        keep[b:d, a:c] = True
    out[keep] = 127
    return out, float(keep.mean())


def load_scored(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text())
    return d.get("value", d)


def main() -> None:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    import torch
    from PIL import Image
    from torchvision.models import Inception_V3_Weights, inception_v3
    from guidance_benchmark.core.io import _atomic_json
    from guidance_benchmark.pixart.layout.assets import INCEPTION_FILE, cache_path
    from guidance_benchmark.pixart.layout.metrics import kid

    torch.set_num_threads(4)
    weights = cache_path() / "e10" / INCEPTION_FILE
    net = inception_v3(weights=None, aux_logits=True, transform_input=True, init_weights=False)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net = net.float().cuda().eval()
    transforms = Inception_V3_Weights.IMAGENET1K_V1.transforms()
    grabbed: dict[str, Any] = {}
    net.avgpool.register_forward_hook(lambda m, i, o: grabbed.__setitem__("f", o.detach()))

    def feature(image: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            net(transforms(Image.fromarray(image)).unsqueeze(0).cuda())
        return grabbed["f"].flatten().cpu().numpy().astype(np.float32)

    official = json.loads((Path("experiments/E24-first-interval-response-oracles/final-report/aggregate-report.json")).read_text())["summary"]
    result: dict[str, Any] = dict(per_replicate={}, pipeline_min_cosine=1.0)
    for rep, seed in enumerate(SEEDS):
        rows = [json.loads(l) for l in (E14 / f"replicate-{rep}/data/development.jsonl").read_text().splitlines()]
        feats: dict[str, list[np.ndarray]] = {}
        area: dict[str, list[float]] = {}
        sources = [(m, E24 / f"replicate-{rep}/student/units/{seed}") for m in STUDENT] + [(m, E14 / f"replicate-{rep}/teacher/units/{seed}") for m in (*TEACHER, "original", "reference")]
        for m, root in sources:
            feats[m], area[m] = [], []
            for r in rows:
                unit = root / str(r["image_id"])
                image = np.asarray(Image.open(unit / f"{m}.png").convert("RGB"))
                stored = np.load(unit / f"{m}.features.npz")["feature"]
                fresh = feature(image)
                cos = float(fresh @ stored / (np.linalg.norm(fresh) * np.linalg.norm(stored)))
                result["pipeline_min_cosine"] = min(result["pipeline_min_cosine"], cos)
                s = load_scored(unit / f"{m}.scored.json")
                masked, frac = mask_image(image, r["box_xyxy_512"], s["detector_boxes_xyxy_512"], s["detector_labels"], s["detector_scores"], s["target_detector_label"])
                feats[m].append(feature(masked))
                area[m].append(frac)
        ref, orig = np.stack(feats["reference"]), np.stack(feats["original"])
        base = kid(orig, ref)
        result["per_replicate"][rep] = {m: dict(masked_kid_excess=kid(np.stack(feats[m]), ref) - base, mask_area=float(np.mean(area[m]))) for m in (*STUDENT, *TEACHER)}
    methods = (*STUDENT, *TEACHER)
    summary = {}
    for m in methods:
        vals = [result["per_replicate"][r][m]["masked_kid_excess"] for r in range(3)]
        off = official.get(m)
        official_kid = off["kid_excess"]["mean"] if off else None
        mean = float(np.mean(vals))
        summary[m] = dict(
            masked_kid_excess=mean, per_replicate=vals, mask_area=float(np.mean([result["per_replicate"][r][m]["mask_area"] for r in range(3)])),
            official_kid_excess=official_kid,
            verdict=None if official_kid is None or official_kid <= ALLOWANCE else ("layout-attributable" if mean <= ALLOWANCE else "damage outside the object region"),
        )
    control_ok = all(summary[m]["masked_kid_excess"] <= ALLOWANCE for m in ("tdm_plain", "tdm_m1_s899-674-449_n2_e060"))
    result.update(
        summary=summary, control_valid=control_ok, pipeline_valid=result["pipeline_min_cosine"] >= 0.999, allowance=ALLOWANCE,
        job_id=os.environ.get("JOB_ID"), gpu=torch.cuda.get_device_name(),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    _atomic_json(result, OUT / "report.json")


if __name__ == "__main__":
    main()
