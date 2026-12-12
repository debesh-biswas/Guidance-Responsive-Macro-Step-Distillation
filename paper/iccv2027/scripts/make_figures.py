"""Paper figures (run from the repository root): qualitative grid, method schematics and the appendix recipe flows.

Writes paper/iccv2027/figures/*.pdf (+ .png previews). Schematics follow the ablation-deck style, redrawn in the paper font.
Qualitative examples are drawn at random from the test prompts with a fixed seed (no hand-picking); the seed is in the caption.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

for f in glob.glob("/usr/share/fonts/urw-base35/NimbusRoman-*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Nimbus Roman", "DejaVu Serif"], "font.size": 8, "axes.unicode_minus": False, "mathtext.fontset": "stix"})

OUT = Path("paper/iccv2027/figures")
R = Path("results")
INK, GREY, NAVY, ORG, TEAL, PINK, PURPLE = "#1b2a3a", "#6b7480", "#1f3a5f", "#e9a23b", "#2a9d8f", "#d6336c", "#735bb3"
LIGHT, LORG, LPUR = "#e6eaf0", "#fff4e0", "#e1d9f5"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ drawing helpers
def box(ax, x, y, w, h, text, fill, edge=None, dashed=False, tc=INK, bold=False, fs=7):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fill, ec=edge or fill,
                                lw=1.0 if edge else 0, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal", linespacing=0.9)
    return x + w


def arrow(ax, x, y, g=0.1):
    ax.annotate("", xy=(x + g * 0.95, y), xytext=(x + g * 0.05, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7, mutation_scale=5))
    return x + g


TOK = {  # token -> (label, fill, edge, dashed, text colour, bold, width)
    "N": ("Noise", LIGHT, None, False, INK, False, 0.42), "I": ("Image", LIGHT, None, False, INK, False, 0.42),
    "Hw": ("2 half nudges\nwhole image", ORG, None, False, INK, False, 0.78), "F": ("2 full nudges\nwhole image", ORG, None, False, INK, False, 0.78),
    "Hr": ("2 half nudges\nregion", LORG, ORG, True, INK, False, 0.72), "Fr": ("2 full nudges\nregion", LORG, ORG, True, INK, False, 0.72),
    "M": ("Edit\nregion", "white", PINK, True, INK, False, 0.5), "P": ("Learned\npush", TEAL, None, False, "white", True, 0.55),
    "Pw": ("Push\nwhole image", TEAL, ORG, True, "white", True, 0.7), "C": ("Copy\nbackground", LPUR, PURPLE, False, INK, False, 0.66),
}
for k in range(1, 5):
    TOK[f"S{k}"] = (f"Step {k}", NAVY, None, False, "white", False, 0.42)


def flow(ax, x, y, tokens, h=0.32, scale=1.0, fs=6.5):
    toks = tokens.split()
    for i, t in enumerate(toks):
        lab, fill, edge, dashed, tc, bold, w = TOK[t]
        x = box(ax, x, y, w * scale, h, lab, fill, edge, dashed, tc, bold, fs)
        if i < len(toks) - 1:
            x = arrow(ax, x, y, 0.07 * scale)
    return x


def width(tokens, scale=1.0):
    toks = tokens.split()
    return sum(TOK[t][6] for t in toks) * scale + 0.07 * scale * (len(toks) - 1)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ 1. qualitative grid
COLS = [  # (title, unit, store, method)
    ("4-step student", "E38-clean-background-large-confirmation", "student", "tdm_plain"),
    ("Student self-guidance", "E38-clean-background-large-confirmation", "student", "tdm_m1_s899-674-449_n2_e060"),
    ("Ours, window A", "E38-clean-background-large-confirmation", "student", "combo_full_n2_e030_p075_rmask"),
    ("Ours, window D", "E61-window-ladders/D", "student", "winD_ladA_6"),
    ("20-step teacher, window D", "E60-shifted-window-students/D", "student", "teacher_box_s4_8"),
]


def image_path(unit, store, rep, shard, image_id, m):
    hits = glob.glob(str(R / unit / f"confirm-replicate-{rep}/shard-{shard}/{store}/units/*/{image_id}/{m}.png"))
    return hits[0] if hits else None


def qualitative(n=4, seed=7, name="qual_grid"):
    rows = json.load(open(R / "E38-clean-background-large-confirmation/confirm-replicate-0/shard-0/replicate-report.json"))["row_ids"]
    rng = np.random.default_rng(seed)
    picks = []
    for i in rng.permutation(rows):
        ps = [image_path(u, s, 0, 0, i, m) for _, u, s, m in COLS]
        if all(ps):
            picks.append((i, ps))
        if len(picks) == n:
            break
    W = 6.9; cw = W / len(COLS); ch = cw
    fig, ax = canvas(W, 0.22 + n * (ch + 0.2))
    for j, (t, *_rest) in enumerate(COLS):
        ax.text(j * cw + cw / 2, 0.12, t, ha="center", va="center", fontsize=8, weight="bold", color=INK)
    for r, (i, ps) in enumerate(picks):
        g = json.load(open(ps[0].replace(".png", ".generated.json")))["row"]
        y0 = 0.22 + r * (ch + 0.2)
        for j, p in enumerate(ps):
            im = np.asarray(Image.open(p).convert("RGB"))
            ax.imshow(im, extent=(j * cw + 0.02, (j + 1) * cw - 0.02, y0 + ch - 0.04, y0))
            x0, y_0, x1, y1 = g["box_xyxy_512"]
            s = (cw - 0.04) / 512
            ax.add_patch(Rectangle((j * cw + 0.02 + x0 * s, y0 + y_0 * s), (x1 - x0) * s, (y1 - y_0) * s, fill=False, ec="#ffd400", lw=1.0, ls=(0, (3, 2))))
        ax.text(0.02, y0 + ch + 0.06, f"“{g['prompt'].strip()}”  (box: {g['category']})", ha="left", va="center", fontsize=7, style="italic", color=GREY)
    save(fig, name)
    return picks


# ------------------------------------------------------------------ 2. teacher windows (schematic, no numbers)
def teacher_windows(name="teacher_windows", with_student=True):
    W = 6.9 if with_student else 3.3
    fig, ax = canvas(3.35, 1.95)
    sw = 0.115  # per teacher step
    x0 = 0.55
    ax.text(0.0, 0.08, "Teacher guidance windows (20 steps)", fontsize=7.5, weight="bold", color=INK, va="center")
    for r, (w, a) in enumerate(zip("ABCDEF", range(1, 7))):
        y = 0.32 + r * 0.24
        ax.text(0.0, y, f"Window {w}", fontsize=7, color=INK, va="center")
        for k in range(1, 21):
            g = a <= k <= a + 4
            ax.add_patch(Rectangle((x0 + (k - 1) * sw, y - 0.085), sw - 0.012, 0.17, fc=ORG if g else NAVY, ec="none", alpha=1 if g or k <= 10 else 0.35))
    # student step boundaries
    yb = 0.32 + 6 * 0.24 - 0.05
    for s in range(4):
        xs = x0 + s * 5 * sw
        ax.plot([xs, xs], [0.2, yb], color=GREY, lw=0.5, ls=(0, (2, 2)))
        ax.text(xs + 2.5 * sw, yb + 0.07, f"student step {s + 1}", ha="center", va="center", fontsize=6.3, color=GREY)
    ax.plot([x0 + 20 * sw] * 2, [0.2, yb], color=GREY, lw=0.5, ls=(0, (2, 2)))
    save(fig, name)


# ------------------------------------------------------------------ 3. method overview (target + inference)
def method_overview(name="method_overview"):
    fig, ax = canvas(6.9, 2.05)
    ax.text(0.0, 0.1, "(a) Training target, from the frozen 20-step teacher", fontsize=7.5, weight="bold", color=INK)
    sw = 0.105; x0 = 0.75
    for r, (lab, guided) in enumerate((("unguided", False), ("guided, window D", True))):
        y = 0.38 + r * 0.26
        ax.text(0.0, y, lab, fontsize=7, color=INK, va="center")
        for k in range(1, 11):
            g = guided and 4 <= k <= 8
            ax.add_patch(Rectangle((x0 + (k - 1) * sw, y - 0.08), sw - 0.012, 0.16, fc=ORG if g else NAVY, ec="none"))
    xe = x0 + 10 * sw
    ax.annotate("", xy=(xe + 0.35, 0.51), xytext=(xe + 0.03, 0.38), arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    ax.annotate("", xy=(xe + 0.35, 0.51), xytext=(xe + 0.03, 0.64), arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    box(ax, xe + 0.35, 0.51, 1.3, 0.3, "target $d = z^{guided}_G - z^{unguided}_G$", "#e8f5f3", TEAL, True, INK, False, 7)
    ax.text(x0 + 5 * sw, 0.83, "teacher steps 1–10 (student steps 1–2); orange = one nudge before each step", ha="center", fontsize=6.3, color=GREY)
    xr = 3.55
    ax.text(xr, 0.1, "(b) Push network", fontsize=7.5, weight="bold", color=INK)
    box(ax, xr, 0.51, 1.15, 0.5, "student state, clean\nestimate, own gradient,\nattention, box, region,\nprompt (T5)", LIGHT, None, False, INK, False, 6.3)
    arrow(ax, xr + 1.15, 0.51, 0.18)
    box(ax, xr + 1.35, 0.51, 0.85, 0.5, "U-Net\n(49M)", TEAL, None, False, "white", True, 7)
    arrow(ax, xr + 2.2, 0.51, 0.18)
    box(ax, xr + 2.4, 0.51, 0.85, 0.5, "push $\\hat d$\n(direction × size,\ninside region)", "#e8f5f3", TEAL, True, INK, False, 6.3)
    ax.text(0.0, 1.13, "(c) Inference: 4-step student, window D (guidance point $G$ after step 2), push and all nudges", fontsize=7.5, weight="bold", color=INK)
    toks = "N S1 Hw S2 M P Hr S3 Hr S4 I"
    flow(ax, 0.0, 1.45, toks, h=0.34, scale=1.0, fs=6.3)
    ax.text(0.0, 1.85, "Optional: copy the unguided student's background back outside the region once, one step after $G$.", fontsize=6.3, color=GREY)
    save(fig, name)


# ------------------------------------------------------------------ 4. appendix recipe flows (all levels, A vs B-F)
P = "N S1 S2 S3 S4 I"
SELF = "N F S1 F S2 F S3 S4 I"
LEVELS = {
    "flows_1_2": [("Unguided student", P, P), ("Student self-guidance", SELF, SELF),
                  ("Push only", "N S1 M P S2 S3 S4 I", "N S1 S2 M P S3 S4 I"),
                  ("No push (2 full nudges at $G$)", "N S1 F S2 S3 S4 I", "N S1 S2 F S3 S4 I")],
    "flows_3_4": [("+ half nudges at $G$", "N S1 M P Hr S2 S3 S4 I", "N S1 S2 M P Hr S3 S4 I"),
                  ("+ half nudges at $G$, whole image", "N S1 M P Hw S2 S3 S4 I", "N S1 S2 M P Hw S3 S4 I"),
                  ("+ full nudges at $G$", "N S1 M P Fr S2 S3 S4 I", "N S1 S2 M P Fr S3 S4 I"),
                  ("+ half at $G$ + half after", "N S1 M P Hr S2 Hr S3 S4 I", "N S1 S2 M P Hr S3 Hr S4 I"),
                  ("+ full at $G$ + full after", "N S1 M P Fr S2 Fr S3 S4 I", "N S1 S2 M P Fr S3 Fr S4 I")],
    "flows_5_7": [("+ half before $G$ + half at $G$", "N Hw S1 M P Hr S2 S3 S4 I", "N S1 Hw S2 M P Hr S3 S4 I"),
                  ("+ full before $G$ + full at $G$", "N F S1 M P Fr S2 S3 S4 I", "N S1 F S2 M P Fr S3 S4 I"),
                  ("All nudges (before + at + after)", "N Hw S1 M P Hr S2 Hr S3 S4 I", "N S1 Hw S2 M P Hr S3 Hr S4 I"),
                  ("All nudges + background copy (ours)", "N Hw S1 M P Hr S2 Hr C S3 S4 I", "N S1 Hw S2 M P Hr S3 Hr C S4 I")],
}


def recipe_flows(name, rows):
    W = 6.9
    longest = max(width(f) for _, a, b in rows for f in (a, b))
    sc = min(1.0, (W - 0.55) / longest)
    rh = 0.98
    fig, ax = canvas(W, 0.05 + len(rows) * rh)
    for r, (lab, a, b) in enumerate(rows):
        y = 0.05 + r * rh
        ax.text(0.0, y + 0.1, lab, fontsize=7.5, weight="bold", color=INK, va="center")
        for c, (tag, f) in enumerate((("A", a), ("B–F", b))):
            yy = y + 0.37 + c * 0.38
            ax.text(0.0, yy, tag, fontsize=7, color=NAVY, weight="bold", va="center")
            flow(ax, 0.45, yy, f, h=0.3, scale=sc, fs=6.2)
        if r < len(rows) - 1:
            ax.plot([0, W], [y + rh - 0.04] * 2, color="#e3e6ea", lw=0.5)
    save(fig, name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    picks = qualitative()
    json.dump([int(i) for i, _ in picks], open(OUT / "qual_grid_ids.json", "w"))
    teacher_windows()
    method_overview()
    for k, v in LEVELS.items():
        recipe_flows(k, v)
    print("ok", [int(i) for i, _ in picks])
