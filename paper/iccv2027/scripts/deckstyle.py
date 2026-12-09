"""Render one flow-diagram image per ablation level, in the main deck's box style."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for f in ("Carlito-Regular.ttf", "Carlito-Bold.ttf"):
    font_manager.fontManager.addfont(f"/usr/share/fonts/google-crosextra-carlito/{f}")
plt.rcParams["font.family"] = "Carlito"

INK = (0.106, 0.165, 0.227)
NAVY = (0.122, 0.227, 0.373)
STYLE = {  # token -> (label, fill, edge, dashed, text colour, bold, width)
    "N": ("Noise", (0.902, 0.918, 0.941), None, False, INK, False, 1.0),
    "I": ("Image", (0.902, 0.918, 0.941), None, False, INK, False, 1.0),
    "F": ("2 full nudges,\nwhole image", (0.914, 0.635, 0.231), None, False, INK, False, 1.9),
    "Hw": ("2 half nudges,\nwhole image", (0.914, 0.635, 0.231), None, False, INK, False, 1.9),
    "Hr": ("2 half nudges,\nregion only", (1, 0.957, 0.878), (0.914, 0.635, 0.231), True, INK, False, 1.9),
    "Fr": ("2 full nudges,\nregion only", (1, 0.957, 0.878), (0.914, 0.635, 0.231), True, INK, False, 1.9),
    "M": ("Mark edit\nregion", (1, 1, 1), (0.839, 0.2, 0.424), True, INK, False, 1.45),
    "P": ("Learned\npush", (0.165, 0.616, 0.561), None, False, (1, 1, 1), True, 1.45),
    "Pw": ("Learned push,\nwhole image", (0.165, 0.616, 0.561), (0.914, 0.635, 0.231), True, (1, 1, 1), True, 1.9),
    "C": ("Copy\nbackground", (0.88, 0.85, 0.96), (0.45, 0.36, 0.7), False, INK, False, 1.6),
}
for k in range(1, 5):
    STYLE[f"S{k}"] = (f"Step {k}", NAVY, None, False, (1, 1, 1), False, 1.0)
GREEN, ORANGE = ((0.86, 0.95, 0.89), (0.10, 0.45, 0.25)), ((1, 0.86, 0.72), (0.70, 0.30, 0.0))

PLAIN = "N S1 S2 S3 S4 I"
SELF = "N F S1 F S2 F S3 S4 I"
LEVELS = {
    "level1": ("shared", [("Plain student, no guidance", PLAIN, "✓"), ("Standard self-guidance", SELF, "✓ 63%")]),
    "level2": ("pairs", [
        ("2a · Learned push only, at G", ("N S1 M P S2 S3 S4 I", "✓ 58.6%"), ("N S1 S2 M P S3 S4 I", "✓ 39.4%")),
        ("2b · 2 full nudges only, at G (no push)", ("N S1 F S2 S3 S4 I", "NEW"), ("N S1 S2 F S3 S4 I", "NEW")),
        ("2c · Learned push on the whole image (no region)", ("N S1 Pw S2 S3 S4 I", "NEW"), ("N S1 S2 Pw S3 S4 I", "NEW"))]),
    "level3": ("pairs", [
        ("3a · Push + 2 half nudges, region only", ("N S1 M P Hr S2 S3 S4 I", "NEW"), ("N S1 S2 M P Hr S3 S4 I", "✓ 55.3%")),
        ("3b · Push + 2 half nudges, whole image", ("N S1 M P Hw S2 S3 S4 I", "NEW"), ("N S1 S2 M P Hw S3 S4 I", "NEW")),
        ("3c · Push + 2 full nudges, region only", ("N S1 M P Fr S2 S3 S4 I", "NEW"), ("N S1 S2 M P Fr S3 S4 I", "NEW"))]),
    "level4": ("pairs", [
        ("4a · 3a + 2 half nudges after the next step, region only", ("N S1 M P Hr S2 Hr S3 S4 I", "✓ 73.0%"), ("N S1 S2 M P Hr S3 Hr S4 I", "NEW")),
        ("4b · 3b + 2 half nudges after the next step, whole image", ("N S1 M P Hw S2 Hw S3 S4 I", "NEW"), ("N S1 S2 M P Hw S3 Hw S4 I", "NEW")),
        ("4c · 3c + 2 full nudges after the next step, region only", ("N S1 M P Fr S2 Fr S3 S4 I", "NEW"), ("N S1 S2 M P Fr S3 Fr S4 I", "NEW"))]),
    "level5": ("pairs", [
        ("5a · 2 half nudges just before G (whole image) + 3a", ("N Hw S1 M P Hr S2 S3 S4 I", "NEW"), ("N S1 Hw S2 M P Hr S3 S4 I", "NEW")),
        ("5b · 2 half nudges just before G (whole image) + 3b", ("N Hw S1 M P Hw S2 S3 S4 I", "NEW"), ("N S1 Hw S2 M P Hw S3 S4 I", "NEW")),
        ("5c · 2 full nudges just before G (whole image) + 3c", ("N F S1 M P Fr S2 S3 S4 I", "NEW"), ("N S1 F S2 M P Fr S3 S4 I", "NEW"))]),
    "level6": ("stacked", [
        ("Run B · before + at + after G (levels 4 and 5 together)", "N Hw S1 M P Hr S2 Hr S3 S4 I", "✓ 77% (current method)"),
        ("Run A · before + at + after G (levels 4 and 5 together)", "N S1 Hw S2 M P Hr S3 Hr S4 I", "NEW"),
        ("Reference · standard self-guidance (full nudges before steps 1–3, no push)", SELF, "✓ 63%")]),
    "level7": ("stacked", [
        ("Run B · level 6 + background kept", "N Hw S1 M P Hr C S2 Hr C S3 C S4 I", "✓ 75.3%"),
        ("Run A · background kept (on level 3a)", "N S1 S2 M P Hr S3 C S4 I", "✓ 55.0%")]),
}
HEADS = ("Run B: push after step 1", "Run A: push after step 2")
U, GAP, H = 0.62, 0.16, 0.46  # unit box width, gap, box height (inches)


def flow_width(tokens):
    return sum(STYLE[t][6] * U for t in tokens) + GAP * (len(tokens) - 1)


def draw_flow(ax, x0, y, tokens, scale, fs):
    x = x0
    for i, t in enumerate(tokens):
        lab, fill, edge, dashed, tc, bold, w = STYLE[t]
        w *= U * scale
        ax.add_patch(FancyBboxPatch((x, y - H / 2), w, H, boxstyle="round,pad=0,rounding_size=0.06", fc=fill,
                                    ec=edge or fill, lw=1.6 if edge else 0, ls=(0, (3, 2)) if dashed else "-"))
        ax.text(x + w / 2, y, lab, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal",
                linespacing=0.95)
        x += w
        if i < len(tokens) - 1:
            g = GAP * scale
            ax.annotate("", xy=(x + g * 0.92, y), xytext=(x + g * 0.08, y),
                        arrowprops=dict(arrowstyle="-|>", color=(0.36, 0.42, 0.48), lw=1, mutation_scale=7))
            x += g


def pill(ax, x, y, s):
    bg, fg = GREEN if s.startswith("✓") else ORANGE
    ax.text(x, y, s, ha="left", va="center", fontsize=10.5, color=fg, weight="bold", fontfamily=["Carlito", "DejaVu Sans"],
            bbox=dict(boxstyle="round,pad=0.25", fc=bg, ec="none"))


def render(name, out):
    kind, rows = LEVELS[name]
    W = 13.3
    row_h = 1.0
    if kind == "pairs":
        n = len(rows)
        fig_h = 0.55 + n * row_h
    else:
        n = len(rows)
        fig_h = 0.15 + n * row_h
    fig = plt.figure(figsize=(W, fig_h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")
    if kind == "pairs":
        half = W / 2
        ax.text(0.1, 0.25, HEADS[0], fontsize=14, weight="bold", color=NAVY, va="center")
        ax.text(half + 0.1, 0.25, HEADS[1], fontsize=14, weight="bold", color=NAVY, va="center")
        ax.plot([half, half], [0.05, fig_h - 0.05], color=(0.8, 0.82, 0.86), lw=1)
        longest = max(flow_width(f.split()) for _, b, a in rows for f in (b[0], a[0]))
        scale = min(1.0, (half - 0.3) / longest)
        for r, (label, b, a) in enumerate(rows):
            y0 = 0.55 + r * row_h
            for c, (flow, status) in enumerate((b, a)):
                x0 = 0.1 + c * half
                t = ax.text(x0, y0 + 0.12, label, fontsize=11.5, weight="bold", color=INK, va="center")
                pill(ax, x0 + 0.105 * len(label) * 0.62 + 0.25, y0 + 0.12, status)
                draw_flow(ax, x0, y0 + 0.58, flow.split(), scale, 9 * max(scale, 0.8))
    else:
        longest = max(flow_width(f.split()) for _, f, _ in rows)
        scale = min(1.0, (W - 0.3) / longest)
        for r, (label, flow, status) in enumerate(rows):
            y0 = 0.15 + r * row_h
            ax.text(0.1, y0 + 0.12, label, fontsize=11.5, weight="bold", color=INK, va="center")
            pill(ax, 0.1 + 0.105 * len(label) * 0.62 + 0.25, y0 + 0.12, status)
            draw_flow(ax, 0.1, y0 + 0.58, flow.split(), scale, 9.5)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in LEVELS:
        render(name, out / f"{name}.png")
        print(name)
