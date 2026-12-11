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
                    ("Ours: full method (nudges before, at and after the guidance point)", ("N Hw S1 M P Hr S2 Hr S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr S4 I", ""))],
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
    "flows_levels_5_7": [("5-i · 2 half nudges before the guidance point + 3-i", ("N Hw S1 M P Hr S2 S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 S4 I", "")),
                         ("5-ii · 2 half nudges before the guidance point + 3-ii", ("N Hw S1 M P Hw S2 S3 S4 I", ""), ("N S1 Hw S2 M P Hw S3 S4 I", "")),
                         ("5-iii · 2 full nudges before the guidance point + 3-iii", ("N F S1 M P Fr S2 S3 S4 I", ""), ("N S1 F S2 M P Fr S3 S4 I", "")),
                         ("6 · Nudges before, at and after the guidance point (full method)", ("N Hw S1 M P Hr S2 Hr S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr S4 I", "")),
                         ("7 · Background kept, e.g. on level 6", ("N Hw S1 M P Hr S2 Hr C S3 S4 I", ""), ("N S1 Hw S2 M P Hr S3 Hr C S4 I", ""))],
}


def _b(ax, x, y, w, h, text, fill, edge=None, dashed=False, tc=R.INK, bold=True, fs=12):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=edge or fill,
                                lw=2.0 if edge else 0, ls=(0, (4, 3)) if dashed else "-"))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal", linespacing=1.0)
    return x + w


def _a(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=(0.36, 0.42, 0.48), lw=1.6, mutation_scale=14))


NAVY, PINK, TEALC, RED = R.NAVY, (0.839, 0.2, 0.424), (0.165, 0.616, 0.561), (0.85, 0.2, 0.2)


def nudge_figure(name="box_guidance_nudge"):
    """Deck slide 9: one box-guidance nudge."""
    fig = plt.figure(figsize=(13.3, 3.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.3); ax.set_ylim(3.6, 0); ax.axis("off")
    y, h = 1.65, 0.85
    xs = [(0.1, 1.35, "Noisy\nlatent", LIGHT, (0.75, 0.78, 0.82), R.INK, "current state"),
          (1.8, 1.75, "Model pass\nwith the prompt", NAVY, None, WH, ""),
          (4.0, 1.9, "Attention map of\nthe object word", WH, NAVY, R.INK, "where the object is drawn"),
          (6.35, 1.5, "Box energy", WH, NAVY, R.INK, "1 − share of attention\ninside the box"),
          (8.3, 1.35, "Gradient", WH, NAVY, R.INK, "direction that lowers\nthe energy"),
          (10.1, 1.55, "Nudge the\nlatent", ORG, None, R.INK, ""),
          (12.1, 1.15, "Model\nstep", NAVY, None, WH, "")]
    for i, (x, w, t, f, e, tc, sub) in enumerate(xs):
        _b(ax, x, y, w, h, t, f, e, False, tc)
        if sub:
            ax.text(x + w / 2, y + h / 2 + 0.28, sub, ha="center", va="center", fontsize=10.5, color=GREY, linespacing=1.05)
        if i < len(xs) - 1:
            _a(ax, x + w + 0.03, y, xs[i + 1][0] - 0.03, y)
    _b(ax, 6.55, 0.35, 1.1, 0.5, "Box", WH, RED, False, RED)
    ax.text(7.8, 0.35, "given only to the guidance, never to the model", fontsize=10.5, color=RED, style="italic", va="center")
    _a(ax, 7.1, 0.62, 7.1, y - h / 2 - 0.02)
    _b(ax, 9.75, 3.05, 2.6, 0.6, "Region only: keep the change\ninside the edit region", WH, PINK, True, R.INK, True, 11)
    ax.plot([10.875, 10.875], [y + h / 2 + 0.02, 2.73], color=PINK, lw=1.6, ls=(0, (3, 3)))
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", facecolor="white", bbox_inches="tight", pad_inches=0.03, dpi=110)
    plt.close(fig)


def region_push_figure(name="edit_region_push"):
    """Deck slide 10: edit region, learned-push training and generation."""
    fig = plt.figure(figsize=(13.3, 5.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.3); ax.set_ylim(5.3, 0); ax.axis("off")
    ax.text(0.1, 0.25, "Edit region", fontsize=15, weight="bold", color=PINK, va="center")
    y = 0.95
    row = [(0.1, 2.3, "Attention map of\nthe object word", WH, NAVY, False), (2.85, 2.9, "Keep ≥ half of the\nmaximum, add the box", WH, NAVY, False),
           (6.2, 2.7, "Grow by 4 latent pixels,\nsoften the edge", WH, NAVY, False), (9.35, 1.85, "Edit region", WH, PINK, True)]
    for i, (x, w, t, f, e, d) in enumerate(row):
        _b(ax, x, y, w, 0.85, t, f, e, d)
        if i < len(row) - 1:
            _a(ax, x + w + 0.03, y, row[i + 1][0] - 0.03, y)
    ax.text(9.35 + 0.925, y + 0.65, "used by the push and every\nregion-only nudge", ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(0.1, 2.05, "Learned push: training", fontsize=15, weight="bold", color=TEALC, va="center")
    _b(ax, 0.1, 2.95, 2.4, 1.0, "Same noise,\nprompt and box", LIGHT, (0.75, 0.78, 0.82), False)
    _b(ax, 3.1, 2.6, 2.9, 0.55, "Teacher steps, guided", (0.86, 0.93, 0.95), (0.2, 0.47, 0.55), False, R.INK, True, 11.5)
    _b(ax, 3.1, 3.3, 2.9, 0.55, "Teacher steps, unguided", (0.86, 0.93, 0.95), (0.2, 0.47, 0.55), False, R.INK, True, 11.5)
    _a(ax, 2.53, 2.8, 3.07, 2.62); _a(ax, 2.53, 3.1, 3.07, 3.28)
    _b(ax, 6.7, 2.95, 2.6, 0.75, "Difference = target push", TEALC, None, False, WH)
    _a(ax, 6.03, 2.62, 6.67, 2.85); _a(ax, 6.03, 3.28, 6.67, 3.05)
    ax.text(9.5, 2.95, "loss: direction (cosine)\n+ size error", fontsize=11, color=GREY, va="center")
    ax.text(0.1, 4.05, "Learned push: generation", fontsize=15, weight="bold", color=TEALC, va="center")
    y = 4.8
    row = [(0.1, 3.4, "Student latent + attention,\nbox, edit region, prompt", LIGHT, (0.75, 0.78, 0.82), R.INK),
           (4.0, 2.1, "Push network\n(49M)", NAVY, None, WH), (6.6, 2.2, "Direction × size", TEALC, None, WH),
           (9.3, 2.8, "Added at 0.75×,\nthen the next step", WH, NAVY, R.INK)]
    for i, (x, w, t, f, e, tc) in enumerate(row):
        _b(ax, x, y, w, 0.8, t, f, e, False, tc)
        if i < len(row) - 1:
            _a(ax, x + w + 0.03, y, row[i + 1][0] - 0.03, y)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", facecolor="white", bbox_inches="tight", pad_inches=0.03, dpi=110)
    plt.close(fig)


def flows():
    for name, rows in FLOWS.items():
        R.LEVELS[name] = ("pairs", rows)
        R.render(name, OUT / f"{name}.pdf")
        R.render(name, OUT / f"{name}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    teacher_windows_results()
    nudge_figure()
    region_push_figure()
    flows()
    print("ok")
