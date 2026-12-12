"""Qualitative examples by fixed rules (window D, test set, replicate 0): works / partly works / fails /
background copy helps / background copy hurts. Two examples per category, distinct object categories; the fire
hydrant and polar bear (used in the strip figures) are excluded.

Inputs: notes/ablation-figures/qual_scores_D.json (per-image IoU, background kept and seam, made by
notes/ablation-figures/qual_scores.py with the tables' own measures).
    python paper/iccv2027/scripts/qual_figure.py      -> figures/qual_cases.pdf, figures/qual_cases.json"""
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
SCORES = REPO / "notes" / "ablation-figures" / "qual_scores_D.json"
OUT = HERE / "figures"
P, S, O, C = "tdm_plain", "tdm_m1_s899-674-449_n2_e060", "winD_ladA_6", "winD_ladA_7_6"
T = "teacher_box_s4_8"
COLS = [(T, "Teacher, box\nguidance (window D)"), (P, "Student,\nno guidance"), (S, "Student\nself-guidance"), (O, "Ours"), (C, "Ours + background\ncopied back")]
EXCLUDE = {558436, 541911}
SEED = 7
BOX = "#e5343b"


def teacher_png(r: dict) -> str:
    """The window-D guided teacher's test image for this prompt (E60 store, replicate-0 noise, same shard)."""
    base = REPO / f"results/E60-shifted-window-students/D/confirm-replicate-0/shard-{r['shard']}/student/units"
    return str(next(base.glob(f"*/{r['image_id']}/{T}.png")).relative_to(REPO))


def area(r: dict) -> float:
    x0, y0, x1, y1 = r["box"]
    return (x1 - x0) * (y1 - y0) / 512 ** 2


def pick(cands: list[dict], k: int = 2) -> list[dict]:
    """The first k candidates (in the given order) with distinct object categories."""
    out, seen = [], set()
    for r in cands:
        if r["category"] not in seen:
            out.append(r); seen.add(r["category"])
        if len(out) == k:
            break
    return out


def select(R: list[dict]) -> list[tuple[str, list[dict]]]:
    R = [r for r in R if r["image_id"] not in EXCLUDE]
    iou = lambda r, m: r[f"iou/{m}"]
    rnd = random.Random(SEED)
    works = sorted([r for r in R if iou(r, C) >= 0.5 and iou(r, S) < 0.5 and iou(r, P) < 0.5 and area(r) <= 0.25],
                   key=lambda r: -r[f"bg/{C}"])
    partial = [r for r in R if 0.3 <= iou(r, C) < 0.5]
    fail = [r for r in R if iou(r, C) < 0.3]
    rnd.shuffle(partial); rnd.shuffle(fail)
    seamed = [r for r in R if iou(r, O) >= 0.5 and iou(r, C) >= 0.5 and r.get(f"seam/{C}") is not None]
    helps = sorted([r for r in seamed if abs(r[f"seam/{C}"]) < 2], key=lambda r: -(r[f"bg/{C}"] - r[f"bg/{O}"]))
    hurts = sorted([r for r in seamed if r.get(f"seam/{O}") is not None],  # seam the copy adds (distance from 0)
                   key=lambda r: -(abs(r[f"seam/{C}"]) - abs(r[f"seam/{O}"])))
    return [("Works", pick(works)), ("Partly works", pick(partial)), ("Fails", pick(fail)),
            ("Background copy\nhelps", pick(helps)), ("Background copy\nleaves a seam", pick(hurts))]


def main() -> None:
    groups = select(json.load(open(SCORES)))
    for _, ex in groups:
        for r in ex:
            r[f"png/{T}"] = teacher_png(r)
    cell, label_w, head, gap, cap = 0.66, 0.85, 0.34, 0.16, 0.2
    n_rows, n_cols = len(groups), 2 * len(COLS)
    W = label_w + n_cols * cell + gap
    H = head + n_rows * (cell + cap)
    fig = plt.figure(figsize=(W, H))
    record = []
    for i, (name, ex) in enumerate(groups):
        y = 1 - (head + i * (cell + cap) + cell) / H
        fig.text((label_w - 0.06) / W, y + cell / 2 / H, name, ha="right", va="center", fontsize=7, weight="bold", linespacing=1.05)
        for e, r in enumerate(ex):
            x_base = label_w + e * (len(COLS) * cell + gap)
            for j, (m, title) in enumerate(COLS):
                ax = fig.add_axes([(x_base + j * cell) / W, y, (cell - 0.03) / W, (cell - 0.03) / H])
                ax.imshow(Image.open(REPO / r[f"png/{m}"]).convert("RGB"))
                x0, y0, x1, y1 = r["box"]
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=0.7))
                ax.axis("off")
                if i == 0:
                    ax.set_title(title, fontsize=6.3, pad=2, linespacing=1.0)
            text = r["prompt"] if len(r["prompt"]) < 70 else r["prompt"][:67] + "…"
            fig.text((x_base + 0.02) / W, y - 0.03 / H, f"“{text}” · box: {r['category']}", fontsize=5.3, va="top", style="italic")
            record.append(dict(group=name.replace("\n", " "), image_id=r["image_id"], category=r["category"], prompt=r["prompt"],
                               **{k: r[k] for k in r if k.split("/")[0] in ("iou", "bg", "seam")}))
    fig.savefig(OUT / "qual_cases.pdf")
    plt.close(fig)
    (OUT / "qual_cases.json").write_text(json.dumps(record, indent=1))
    print("ok", [(g["group"], g["image_id"], g["category"]) for g in record])


if __name__ == "__main__":
    main()
