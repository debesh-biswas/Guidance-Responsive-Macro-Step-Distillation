"""Paper figures in the ablation-deck style, as vector PDFs (run from the repository root).

- figures/teacher_windows_results.pdf : teacher guidance windows A-F drawn to scale + tuning-set results (deck slide 2)
- figures/recipe_main.pdf             : references and the full method, window A vs windows B-F (main paper)
- figures/flows_levels_1_2.pdf, flows_levels_3_4.pdf, flows_levels_5_7.pdf : every ablation level (deck slides 3-5, appendix)
Numbers come from the stored tuning-set report; nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import deckstyle as R  # noqa: E402  (the deck's flow renderer)

OUT = Path("paper/iccv2027/figures")
WH, ORG, GREY = (1, 1, 1), (0.914, 0.635, 0.231), (0.45, 0.5, 0.56)
LIGHT = (0.902, 0.918, 0.941)


def box(ax, x, y, w, lab, fill, tc=R.INK, fs=9, h=0.42):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=fill, lw=0))
    ax.text(x + w / 2, y, lab, ha="center", va="center", fontsize=fs, color=tc)
    return x + w


def arrow(ax, x, y, g=0.1):
    ax.annotate("", xy=(x + g * 0.92, y), xytext=(x + g * 0.08, y), arrowprops=dict(arrowstyle="-|>", color=(0.36, 0.42, 0.48), lw=1, mutation_scale=7))
    return x + g


def teacher_windows_results(name="teacher_windows_results"):
    rep = json.load(open("results/E59-shifted-teacher-windows/tune-B-replicate-0/replicate-report.json"))

    def stat(m):
        sec = rep["methods"] if m in rep["methods"] else rep["teacher"]
        ps = sec[m]["per_seed"][0]
        return 100 * np.mean(np.array(ps["per_image_iou"]) >= 0.5), ps["clip_ratio"], ps["kid_excess"] * 1e3

    meth = {"No guidance": "original", "Window A": "teacher_runb_box", "Window F": "original_guided",
            **{f"Window {w}": f"teacher_box_s{a}_{a + 4}" for w, a in (("B", 2), ("C", 3), ("D", 4), ("E", 5))}}
    W, SW = 13.3, 0.29
    fig = plt.figure(figsize=(W, 4.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(4.75, 0); ax.axis("off")
    ax.text(0.1, 0.22, "Teacher, 20 steps · orange = 1 full nudge (whole image) before each of these 5 steps", fontsize=12, weight="bold", color=R.INK, va="center")
    cx = [9.9, 11.05, 12.3]
    for x, h in zip(cx, ("Objects\nin box ↑", "Prompt\nmatch ↑", "Realism gap\n(×10⁻³) ↓")):
        ax.text(x, 0.5, h, ha="center", va="center", fontsize=10.5, weight="bold", color=R.INK, linespacing=0.95, fontfamily=["Carlito", "DejaVu Sans"])
    rows = [("No guidance", 0)] + [(f"Window {w}", a) for w, a in zip("ABCDEF", range(1, 7))]
    for r, (nm, a) in enumerate(rows):
        y = 0.95 + r * 0.55
        if r % 2 == 0:
            ax.add_patch(plt.Rectangle((9.3, y - 0.26), 3.75, 0.52, fc=(0.96, 0.97, 0.98), ec="none"))
        ax.text(0.1, y, nm, fontsize=12, weight="bold", color=R.INK, va="center")
        x = 1.2
        x = box(ax, x, y, 0.6, "Noise", LIGHT); x = arrow(ax, x, y)
        segs = [(1, 20, False)] if a == 0 else [s for s in ((1, a - 1, False), (a, a + 4, True), (a + 5, 20, False)) if s[1] >= s[0]]
        for lo, hi, g in segs:
            x = box(ax, x, y, SW * (hi - lo + 1), f"{lo}" if lo == hi else f"Steps {lo}–{hi}", ORG if g else R.NAVY, tc=R.INK if g else WH)
            x += 0.03
        x = arrow(ax, x, y)
        box(ax, x, y, 0.6, "Image", LIGHT)
        ib, c, k = stat(meth[nm])
        vals = (f"{ib:.1f}%", "1 (ref.)" if a == 0 else f"{c:.3f}", "0 (ref.)" if a == 0 else f"{k:.1f}")
        for cxx, v in zip(cx, vals):
            ax.text(cxx, y, v, ha="center", va="center", fontsize=11, color=(0.55, 0.58, 0.62) if "ref" in v else R.INK,
                    weight="bold" if cxx == cx[0] else "normal")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=110)
    plt.close(fig)


R.pill = lambda ax, x, y, s: None
R.HEADS = ("Window A: push after step 1", "Windows B–F: push after step 2")
P = "N S1 S2 S3 S4 I"
FLOWS = {
    "recipe_main": [("Unguided student (reference)", (P, ""), (P, "")),
                    ("Direct student guidance (reference)", (R.SELF, ""), (R.SELF, "")),
                    ("Ours: full method (before + at + after G)", ("N Hw S1 M P Hr S2 Hr S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr S4 I", ""))],
    "flows_levels_1_2": [("1 · Unguided student (reference)", (P, ""), (P, "")),
                         ("1 · Direct student guidance (reference)", (R.SELF, ""), (R.SELF, "")),
                         ("2-i · Learned push only", ("N S1 M P S2 S3 S4 I", ""), ("N S1 S2 M P S3 S4 I", "")),
                         ("2-ii · 2 full nudges only (no push)", ("N S1 F S2 S3 S4 I", ""), ("N S1 S2 F S3 S4 I", "")),
                         ("2-iii · Learned push, whole image", ("N S1 Pw S2 S3 S4 I", ""), ("N S1 S2 Pw S3 S4 I", ""))],
    "flows_levels_3_4": [("3-i · Push + 2 half nudges, region", ("N S1 M P Hr S2 S3 S4 I", ""), ("N S1 S2 M P Hr S3 S4 I", "")),
                         ("3-ii · Push + 2 half nudges, whole image", ("N S1 M P Hw S2 S3 S4 I", ""), ("N S1 S2 M P Hw S3 S4 I", "")),
                         ("3-iii · Push + 2 full nudges, region", ("N S1 M P Fr S2 S3 S4 I", ""), ("N S1 S2 M P Fr S3 S4 I", "")),
                         ("4-i · 3-i + same nudges after next step", ("N S1 M P Hr S2 Hr S3 S4 I", ""), ("N S1 S2 M P Hr S3 Hr S4 I", "")),
                         ("4-ii · 3-ii + same nudges after next step", ("N S1 M P Hw S2 Hw S3 S4 I", ""), ("N S1 S2 M P Hw S3 Hw S4 I", "")),
                         ("4-iii · 3-iii + same nudges after next step", ("N S1 M P Fr S2 Fr S3 S4 I", ""), ("N S1 S2 M P Fr S3 Fr S4 I", ""))],
    "flows_levels_5_7": [("5-i · 2 half nudges before G + 3-i", ("N Hw S1 M P Hr S2 S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 S4 I", "")),
                         ("5-ii · 2 half nudges before G + 3-ii", ("N Hw S1 M P Hw S2 S3 S4 I", ""), ("N S1 Hw S2 M P Hw S3 S4 I", "")),
                         ("5-iii · 2 full nudges before G + 3-iii", ("N F S1 M P Fr S2 S3 S4 I", ""), ("N S1 F S2 M P Fr S3 S4 I", "")),
                         ("6 · Before + at + after G (full method)", ("N Hw S1 M P Hr S2 Hr S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr S4 I", "")),
                         ("7 · Background kept, e.g. on level 6", ("N Hw S1 M P Hr S2 Hr C S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr C S4 I", ""))],
}


def flows():
    for name, rows in FLOWS.items():
        R.LEVELS[name] = ("pairs", rows)
        R.render(name, OUT / f"{name}.pdf")
        R.render(name, OUT / f"{name}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    teacher_windows_results()
    flows()
    print("ok")
