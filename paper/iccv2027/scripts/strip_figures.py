"""Generation-strip figures (PDF) from the A31/A32 traces: rows = methods, columns = moments from noise to the final image.

    python paper/iccv2027/scripts/strip_figures.py
Writes figures/strip_main.pdf (hydrant, window D), figures/strip_windows.pdf (hydrant, windows A-F) and
figures/strip_ablations_a.pdf / _b.pdf (polar bear, every window-D ablation row). Every traced final image equals
the image scored in the test tables (A31/A32 fidelity checks)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE.parents[1] / "results" / "A32-hydrant-strips"
OUT = HERE / "figures"
BOX = "#e5343b"
HYDRANT, BEAR = 558436, 541911
# shared moments: teacher step k is at t = 899 - 45 (k - 1); student steps are at 899, 674, 449, 224
MOMENTS = [(899, "First guess"), (674, "After step 1\n(teacher 6)"), (449, "After step 2\n(teacher 11)"),
           (224, "After step 3\n(teacher 16)"), (None, "Final")]
MAIN = [("teacher_unguided", "Teacher (20 steps),\nno guidance"), ("teacher_window_D", "Teacher, box\nguidance (window D)"),
        ("student_unguided", "Student (4 steps),\nno guidance"), ("student_self_guidance", "Student\nself-guidance"),
        ("winD_runa_push_p075_nolate", "Student + learned\npush only"), ("winD_ladA_6", "Ours"),
        ("winD_ladA_7_6", "Ours + background\ncopied back")]
WINDOWS = [("teacher_window_D", "Teacher, window D")] + [
    (m, f"Ours, window {w}\n(teacher steps {s})") for w, s, m in (
        ("A", "1–5", "combo_full_n2_e030_p075_rboth_c449"), ("B", "2–6", "winB_ladA_7_6"), ("C", "3–7", "winC_ladA_7_6"),
        ("D", "4–8", "winD_ladA_7_6"), ("E", "5–9", "winE_ladA_7_6"), ("F", "6–10", "ladA_7_6"))]
LADDER_A = [("ladA_2b", "2-ii  nudges only,\nno push"), ("winD_runa_push_p075_nolate", "2-i  learned push\nonly"),
            ("winD_runa_push_p075", "3-i  + 2 half nudges,\nregion"), ("winD_ladA_3b", "3-ii  + 2 half nudges,\nwhole image"),
            ("winD_ladA_3c", "3-iii  + 2 full\nnudges, region"), ("winD_ladA_4a", "4-i  3-i + nudges\nafter next step"),
            ("winD_ladA_4b", "4-ii  3-ii + nudges\nafter next step"), ("winD_ladA_4c", "4-iii  3-iii + nudges\nafter next step"),
            ("winD_ladA_5a", "5-i  half nudges\nbefore + 3-i"), ("winD_ladA_5b", "5-ii  half nudges\nbefore + 3-ii"),
            ("winD_ladA_5c", "5-iii  full nudges\nbefore + 3-iii"), ("winD_ladA_6", "6  before + at + after\n(full method)")]
LADDER_B = [("winD_ladA_7_2a", "7 on 2-i"), ("winD_ladA_7_3a", "7 on 3-i"), ("winD_ladA_7_3c", "7 on 3-iii"),
            ("winD_ladA_7_4a", "7 on 4-i"), ("winD_ladA_7_4c", "7 on 4-iii"), ("winD_ladA_7_5a", "7 on 5-i"),
            ("winD_ladA_7_5c", "7 on 5-iii"), ("winD_ladA_7_6", "7 on 6 (ours +\nbackground copied back)")]


def frame_for(frames: list[dict], t: int | None) -> dict:
    """The last recorded frame at moment t (after any nudge, push or copy there); t None = the final frame."""
    return frames[-1] if t is None else [f for f in frames if f["step"] == t][-1]


def strip(row: dict, rows: list, name: str, cell: float = 0.9, label_w: float = 1.15) -> None:
    n, m = len(rows), len(MOMENTS)
    head = 0.32
    W, H = label_w + m * cell, head + n * cell
    fig = plt.figure(figsize=(W, H))
    for i, (method, label) in enumerate(rows):
        frames = row["methods"][method]
        for j, (t, title) in enumerate(MOMENTS):
            ax = fig.add_axes([(label_w + j * cell) / W, 1 - (head + (i + 1) * cell) / H, (cell - 0.03) / W, (cell - 0.03) / H])
            ax.imshow(Image.open(RESULTS / str(row["image_id"]) / method / frame_for(frames, t)["file"]).convert("RGB"))
            x0, y0, x1, y1 = row["box"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=0.7))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=6.5, pad=2, linespacing=1.0)
        fig.text((label_w - 0.06) / W, 1 - (head + (i + 0.5) * cell) / H, label, ha="right", va="center", fontsize=6.5, linespacing=1.05)
    fig.savefig(OUT / name)
    plt.close(fig)


TEASER = [("teacher_unguided", "Teacher, 20 steps,\nno guidance"), ("teacher_window_D", "Teacher, box guidance\n(window D)"),
          ("student_unguided", "Student, 4 steps,\nno guidance"), ("student_self_guidance", "Student\nself-guidance"),
          ("winD_runa_push_p075_nolate", "Student + learned\npush only"), ("winD_ladA_7_6", "Ours (learned push + nudges,\nbackground copied back)")]


def teaser(row: dict, name: str, cell: float = 1.1, rows: list = None) -> None:
    """One row of final images (page 1; also the compact window comparison)."""
    rows = TEASER if rows is None else rows
    W, H = len(rows) * cell, cell + 0.36
    fig = plt.figure(figsize=(W, H))
    for j, (method, label) in enumerate(rows):
        ax = fig.add_axes([j * cell / W, 0.02 / H, (cell - 0.04) / W, (cell - 0.04) / H])
        ax.imshow(Image.open(RESULTS / str(row["image_id"]) / method / row["methods"][method][-1]["file"]).convert("RGB"))
        x0, y0, x1, y1 = row["box"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=0.8))
        ax.axis("off")
        ax.set_title(label, fontsize=6.8, pad=2, linespacing=1.0)
    fig.savefig(OUT / name)
    plt.close(fig)


def main() -> None:
    trace = {r["image_id"]: r for r in json.load(open(RESULTS / "trace.json"))["rows"]}
    if not json.load(open(RESULTS / "trace.json"))["all_match"]:
        raise SystemExit("A32 fidelity check failed")
    teaser(trace[HYDRANT], "teaser.pdf")
    teaser(trace[HYDRANT], "windows_row.pdf", cell=0.98, rows=WINDOWS)
    strip(trace[HYDRANT], MAIN, "strip_main.pdf")
    strip(trace[HYDRANT], WINDOWS, "strip_windows.pdf")
    strip(trace[BEAR], LADDER_A, "strip_ablations_a.pdf", cell=0.68, label_w=1.15)
    strip(trace[BEAR], LADDER_B, "strip_ablations_b.pdf", cell=0.68, label_w=1.15)
    print("ok", trace[HYDRANT]["prompt"], "|", trace[BEAR]["prompt"])


if __name__ == "__main__":
    main()
