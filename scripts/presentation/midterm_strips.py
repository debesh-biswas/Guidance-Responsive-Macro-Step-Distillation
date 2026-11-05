"""Midterm image strips from saved images (CPU only; no generation).

For every development prompt of one replicate: a clean presentation strip
(target box only) and labelled contact sheets grouped by outcome, for
hand-picking. Columns are added automatically when GAD extension images exist.

Usage: python scripts/presentation/midterm_strips.py [--replicate 0] [--out results/presentation/midterm]
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("results")
SEEDS = {0: 9203, 1: 9209, 2: 9221}
# (label, store, method); store: teacher = E14 teacher, main = E19 primary, ext = E19 extension
COLUMNS = [
    ("Teacher (20 steps)", "teacher", "original"),
    ("Teacher + box guidance", "teacher", "original_guided"),
    ("Student (4 steps)", "main", "tdm_plain"),
    ("Student + response network", "main", "tdm_unet"),
    ("GAD student", "ext", "gad_plain"),
    ("GAD + box nudge", "main", "gad_box_nudge"),
    ("GAD + response network", "ext", "gad_unet"),
]
GROUPS = {
    "A_ours_fixes_it": "guided teacher OK, plain student misses, ours OK",
    "B_all_ok": "plain student and ours both OK",
    "C_ours_misses": "guided teacher OK, ours misses",
    "D_teacher_misses": "even the guided teacher misses",
}
TILE, PAD, HEAD = 256, 6, 34
SIMPLE = [
    ("Teacher", "teacher", "original"),
    ("Teacher + box guidance", "teacher", "original_guided"),
    ("Student", "main", "tdm_plain"),
    ("Student + response network", "main", "tdm_unet"),
]


def font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def unit(store: str, rep: int, image_id: int, method: str) -> Path:
    base = {
        "teacher": ROOT / "E14-student-response-training" / f"replicate-{rep}" / "teacher",
        "main": ROOT / "E19-layout-aware-response-adapter" / f"replicate-{rep}" / "student",
        "ext": ROOT / "E19-layout-aware-response-adapter" / f"extension-{rep}" / "student",
    }[store]
    return base / "units" / str(SEEDS[rep]) / str(image_id) / method


def tile(path: Path, box: list[float], detected: list[float] | None) -> Image.Image:
    im = Image.open(path.with_suffix(".png")).convert("RGB")
    d = ImageDraw.Draw(im)
    if detected is not None:
        d.rectangle(detected, outline=(255, 210, 0), width=3)
    d.rectangle(box, outline=(0, 230, 70), width=5)
    return im.resize((TILE, TILE), Image.LANCZOS)


def iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def best_detection(score: dict, target: list[float]) -> list[float] | None:
    """Detected box of the target class with the highest IoU to the target (picking sheets only)."""
    boxes = [b for b, l in zip(score.get("detector_boxes_xyxy_512", []), score.get("detector_labels", [])) if l == score.get("target_detector_label")]
    return max(boxes, key=lambda b: iou(b, target)) if boxes else None


def strip(row: dict, rep: int, columns: list, labelled: bool) -> Image.Image:
    w = len(columns) * (TILE + PAD) + PAD
    h = TILE + 2 * PAD + HEAD + (26 if labelled else 0)
    out = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(out)
    title = f'"{row["prompt"]}"  —  box: {row["category"]}'
    d.text((PAD, 4), title + (f'   [id {row["image_id"]}]' if labelled else ""), fill="black", font=font(18))
    for i, (label, store, method) in enumerate(columns):
        u = unit(store, rep, row["image_id"], method)
        score = json.loads(u.with_suffix(".scored.json").read_text())
        x = PAD + i * (TILE + PAD)
        out.paste(tile(u, row["box_xyxy_512"], best_detection(score, row["box_xyxy_512"]) if labelled else None), (x, HEAD))
        if labelled:
            iou = float(score.get("max_target_iou", 0.0))
            d.text((x, HEAD + TILE + 4), f"{label[:26]}  IoU {iou:.2f}", fill=(0, 120, 0) if iou >= 0.5 else (180, 0, 0), font=font(13))
    return out


def header(columns: list) -> Image.Image:
    w = len(columns) * (TILE + PAD) + PAD
    out = Image.new("RGB", (w, 30), "white")
    d = ImageDraw.Draw(out)
    for i, (label, _, _) in enumerate(columns):
        d.text((PAD + i * (TILE + PAD), 6), label, fill="black", font=font(16))
    return out


def simple_sheet(rows: list[dict], rep: int, start: int) -> Image.Image:
    """Picking/presentation sheet: column titles once, a row number, the prompt, 4 images, green box only."""
    size, gap, left, top = 300, 12, 60, 70
    title = font(21)
    w = left + len(SIMPLE) * (size + gap)
    h = top + len(rows) * (size + 46)
    out = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(out)
    for i, (label, _, _) in enumerate(SIMPLE):
        x = left + i * (size + gap)
        d.text((x + size // 2, 30), label, fill="black", font=title, anchor="mm")
    for r, row in enumerate(rows):
        y = top + r * (size + 46)
        d.text((left // 2, y + 18 + size // 2), str(start + r), fill="black", font=font(30), anchor="mm")
        d.text((left, y + 2), row["prompt"], fill=(70, 70, 70), font=font(17))
        for i, (_, store, method) in enumerate(SIMPLE):
            im = Image.open(unit(store, rep, row["image_id"], method).with_suffix(".png")).convert("RGB")
            ImageDraw.Draw(im).rectangle(row["box_xyxy_512"], outline=(0, 220, 60), width=8)
            out.paste(im.resize((size, size), Image.LANCZOS), (left + i * (size + gap), y + 26))
    return out


def ok(rep: int, row: dict, store: str, method: str) -> bool:
    s = json.loads(unit(store, rep, row["image_id"], method).with_suffix(".scored.json").read_text())
    return bool(s.get("valid")) and float(s.get("max_target_iou", 0.0)) >= 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--out", type=Path, default=ROOT / "presentation" / "midterm")
    parser.add_argument("--per-sheet", type=int, default=8)
    args = parser.parse_args()
    rep = args.replicate
    rows = [json.loads(l) for l in (ROOT / "E14-student-response-training" / f"replicate-{rep}" / "data" / "development.jsonl").read_text().splitlines()]
    first = rows[0]["image_id"]
    columns = [c for c in COLUMNS if unit(c[1], rep, first, c[2]).with_suffix(".png").exists()]
    out = args.out / f"seed-{rep}"
    (out / "strips").mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for row in rows:
        teacher_ok, plain_ok, ours_ok = ok(rep, row, "teacher", "original_guided"), ok(rep, row, "main", "tdm_plain"), ok(rep, row, "main", "tdm_unet")
        g = "D_teacher_misses" if not teacher_ok and not ours_ok else "A_ours_fixes_it" if ours_ok and not plain_ok else "B_all_ok" if ours_ok else "C_ours_misses"
        groups[g].append(row)
        strip(row, rep, columns, labelled=False).save(out / "strips" / f'{row["image_id"]}.png')
    index = {}
    for g, members in groups.items():
        index[g] = dict(description=GROUPS[g], image_ids=[r["image_id"] for r in members])
        for n in range(0, len(members), args.per_sheet):
            part = [header(columns)] + [strip(r, rep, columns, labelled=True) for r in members[n:n + args.per_sheet]]
            sheet = Image.new("RGB", (part[0].width, sum(p.height for p in part)), "white")
            y = 0
            for p in part:
                sheet.paste(p, (0, y))
                y += p.height
            sheet.save(out / f"sheet-{g}-{n // args.per_sheet + 1}.png")
    simple = out / "simple"
    simple.mkdir(exist_ok=True)
    numbered = {}
    order = groups["A_ours_fixes_it"] + groups["B_all_ok"] + groups["C_ours_misses"]
    for n in range(0, len(order), 5):
        simple_sheet(order[n:n + 5], rep, n + 1).save(simple / f"options-{n // 5 + 1:02d}.png")
    for k, row in enumerate(order, 1):
        numbered[k] = dict(image_id=row["image_id"], prompt=row["prompt"], group=next(g for g, m in groups.items() if row in m))
        simple_sheet([row], rep, k).save(simple / f"single-{k:02d}.png")
    (simple / "numbers.json").write_text(json.dumps(numbered, indent=2))
    (out / "index.json").write_text(json.dumps(dict(replicate=rep, columns=[c[0] for c in columns], groups=index), indent=2))
    print(json.dumps({g: len(v["image_ids"]) for g, v in index.items()}), "columns:", [c[0] for c in columns])


if __name__ == "__main__":
    main()
