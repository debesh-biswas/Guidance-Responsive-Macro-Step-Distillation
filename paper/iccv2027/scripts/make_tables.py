"""Generate every number in the paper's tables and figures from the stored results (run from the repository root).

Writes paper/iccv2027/tables/*.tex and paper/iccv2027/figures/*.pdf. Numbers in the paper are never typed by hand.
Intervals are 95%: objects in box by bootstrap over prompts (a prompt's three seeds kept together); prompt match from the
12 shard x seed runs; realism (pooled KID excess) and background kept from their stored bootstrap reports.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

R = Path("results")
OUT = Path("paper/iccv2027")
E38 = "E38-clean-background-large-confirmation"


def _reports(unit: str):
    return sorted(glob.glob(str(R / unit / "confirm-replicate-*/shard-*/replicate-report.json")))


def _section(r: dict, m: str) -> dict:
    return (r["methods"] if m in r["methods"] else r["teacher"])[m]["per_seed"][0]


def inbox(unit: str, m: str, n: int = 2000) -> tuple[float, float] | None:
    per: dict[int, list[bool]] = {}
    for f in _reports(unit):
        r = json.load(open(f))
        if m not in r["methods"] and m not in r.get("teacher", {}):
            return None
        for i, v in zip(r["row_ids"], _section(r, m)["per_image_iou"]):
            per.setdefault(i, []).append(v >= 0.5)
    if not per:
        return None
    hits = np.array([sum(v) for v in per.values()])
    cnt = np.array([len(v) for v in per.values()])
    idx = np.random.default_rng(0).integers(0, len(hits), (n, len(hits)))
    boot = hits[idx].sum(1) / cnt[idx].sum(1)
    return 100 * hits.sum() / cnt.sum(), 100 * (np.percentile(boot, 97.5) - np.percentile(boot, 2.5)) / 2


def clip(unit: str, m: str) -> tuple[float, float] | None:
    v = [_section(json.load(open(f)), m)["clip_ratio"] for f in _reports(unit)]
    if not v:
        return None
    v = np.array(v)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def seconds(unit: str, m: str) -> float | None:
    v = [_section(json.load(open(f)), m).get("generation_seconds_mean") for f in _reports(unit)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def kid(src: str | None, m: str) -> tuple[float, float] | None:
    if not src or not (R / src).exists():
        return None
    d = json.load(open(R / src))
    d = d.get("kid", d)
    if m not in d:
        return None
    d = d[m]
    return d["point"] * 1e3, (d["upper95"] - d["lower95"]) * 1e3 / 2


def bg(src: str | None, m: str) -> tuple[float, float] | None:
    if not src or not (R / src).exists():
        return None
    d = json.load(open(R / src))["summary"].get(f"ssim_own/{m}")
    return None if d is None else (d["mean"], (d["upper95"] - d["lower95"]) / 2)


def seam(src: str | None, m: str) -> float | None:
    if not src or not (R / src).exists():
        return None
    d = json.load(open(R / src))["summary"].get(f"colour_step/{m}")
    return None if d is None else d["mean"]


def pm(v, fmt: str, ref: str | None = None) -> str:
    if ref:
        return ref
    if v is None:
        return "--"
    if isinstance(v, tuple):
        return f"{v[0]:{fmt}}\\pmsmall{{{v[1]:{fmt}}}}"
    return f"{v:{fmt}}"


# ------------------------------------------------------------------ sources
A24 = "A24-pooled-realism/report.json"
A19 = "A19-paired-background-check/report.json"
KID38 = E38 + "/kid-ci/report.json"


def src_e(unit: str, w: str | None = None) -> tuple[str, str, str]:
    """(pooled realism, background dir prefix, seams) for the summarised ladder/window units."""
    s = f"{unit}/summary" + (f"/{w}" if w else "")
    return f"{s}/pooled-realism.json", s, f"{s}/seams.json"


def row(unit: str, m: str, kid_src: str | None, bg_src: str | None, seam_src: str | None = None) -> dict:
    return dict(inbox=inbox(unit, m), clip=clip(unit, m), kid=kid(kid_src, m), bg=bg(bg_src, m), seam=seam(seam_src, m),
                sec=seconds(unit, m))


def bgdir(prefix: str, m: str) -> str:
    return f"{prefix}/background-kept-{m}/report.json"


# ------------------------------------------------------------------ main table
def lrow(w: str, k: str) -> dict:
    """A window's ladder row with every measure (window A's full method takes its background from A19)."""
    unit, m, ks, bs, xs = ladder_methods(w)[k]
    bp = A19 if (not bs and unit == E38) else None
    if bs:
        bp = bs + "/report.json" if (R / bs / "report.json").exists() else bgdir(bs, m)
    return row(unit, m, ks, bp, xs)


def hits_per_prompt(unit: str, m: str) -> dict[int, list[bool]]:
    per: dict[int, list[bool]] = {}
    for f in _reports(unit):
        r = json.load(open(f))
        for i, v in zip(r["row_ids"], _section(r, m)["per_image_iou"]):
            per.setdefault(i, []).append(v >= 0.5)
    return per


def paired_gain(a: tuple[str, str], b: tuple[str, str], n: int = 10000) -> tuple[float, float, float]:
    """Objects-in-box difference a - b (points) on the same prompts and noise, with a 95% bootstrap interval over
    prompts (the 3 seeds of a prompt stay together)."""
    pa, pb = hits_per_prompt(*a), hits_per_prompt(*b)
    ids = sorted(set(pa) & set(pb))
    if not all(len(pa[i]) == len(pb[i]) for i in ids):
        raise ValueError("unpaired seeds")
    d = np.array([np.mean(pa[i]) - np.mean(pb[i]) for i in ids])
    boot = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)


def main_table() -> dict:
    e60k, e60s, _ = src_e("E60-shifted-window-students")
    e56k, e56s, e56x = src_e("E56-ladder-run-b")
    e57k, e57s, e57x = src_e("E57-ladder-run-a")
    e61k, e61s, e61x = src_e("E61-window-ladders", "D")
    rows = {
        "t_none": row(E38, "original", None, None),
        "t_A": row("E48-run-b-completion", "teacher_runb_box", A24, "E48-run-b-completion/paired-background-teacher_runb_box/report.json"),
        "t_D": row("E60-shifted-window-students/D", "teacher_box_s4_8", e60k, bgdir(e60s, "teacher_box_s4_8")),
        "t_F": row(E38, "original_guided", KID38, A19),
        "s_plain": row(E38, "tdm_plain", KID38, None),
        "s_self": row(E38, "tdm_m1_s899-674-449_n2_e060", KID38, A19),
        "s_selfcopy": row("E56-ladder-run-b", "ladB_7_self", e56k, bgdir(e56s, "ladB_7_self"), e56x),
        **{f"{w}_{k}": lrow(w, k) for w in "ADF" for k in ("6", "76")},
    }
    label = {
        "t_none": "No guidance", "t_A": "Box guidance, window A", "t_D": "Box guidance, window D", "t_F": "Box guidance, window F",
        "s_plain": "No guidance", "s_self": "Student self-guidance",
        "s_selfcopy": "Student self-guidance + background copied back",
        **{f"{w}_6": f"Window {w}" for w in "ADF"}, **{f"{w}_76": f"Window {w} + background copied back" for w in "ADF"},
    }
    groups = {"t_none": "\\textit{Teacher, 20 steps}", "s_plain": "\\textit{Student, 4 steps, training-free}",
              "A_6": "\\textit{Student, 4 steps, learned push + nudges (ours)}"}
    student = ["s_self", "s_selfcopy"] + [f"{w}_{k}" for w in "ADF" for k in ("6", "76")]
    # bold best / underline second among guided students, per column
    cols = {"inbox": 1, "clip": 1, "kid": -1, "bg": 1, "seam": -1}
    marks = {}
    for c, d in cols.items():
        if c == "seam":  # closest to 0 is best
            vals = [(-abs(round(rows[k]["seam"], 1)), k) for k in student if rows[k].get("seam") is not None]
        else:
            vals = [(round(rows[k][c][0], 3 if c == "clip" else 1 if c in ("inbox", "kid") else 2) * d, k) for k in student if rows[k][c]]
        ranks = sorted({v for v, _ in vals}, reverse=True)
        for v, k in vals:  # ties at the shown precision share the mark
            if v == ranks[0]:
                marks[(k, c)] = "\\textbf"
            elif len(ranks) > 1 and v == ranks[1]:
                marks[(k, c)] = "\\underline"

    def cell(k, c, fmt, ref=None):
        if c == "seam":
            v = rows[k].get("seam")
            t = "--" if v is None else f"{v + 0.0:.1f}"
            w = marks.get((k, c))
            return f"{w}{{{t}}}" if w and v is not None else t
        v = rows[k][c]
        s = pm(v if c == "inbox" or v is None else v[0], fmt, ref)
        w = marks.get((k, c))
        if w and "\\pmsmall" in s:
            main, rest = s.split("\\pmsmall", 1)
            return f"{w}{{{main}}}\\pmsmall{rest}"
        return f"{w}{{{s}}}" if w else s

    lines = []
    for k in rows:
        if k in groups:
            lines.append(f"\\multicolumn{{8}}{{l}}{{{groups[k]}}} \\\\")
        steps = "20" if k.startswith("t_") else "4"
        ref = k == "t_none"
        lines.append(" & ".join([
            "\\quad " + label[k], steps, cell(k, "inbox", ".1f"),
            cell(k, "clip", ".3f", "1 (ref.)" if ref else None),
            cell(k, "kid", ".1f", "0 (ref.)" if ref else None),
            cell(k, "bg", ".2f", "1 (ref.)" if ref or k == "s_plain" else None),
            cell(k, "seam", ".1f"),
            pm(rows[k]["sec"], ".2f"),
        ]) + " \\\\")
        if k in ("t_F", "s_selfcopy"):
            lines.append("\\midrule")
    body = "\n".join(lines)
    tex = f"""\\begin{{table*}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\\toprule
Method & Steps & In box (\\%) $\\uparrow$ & Prompt match $\\uparrow$ & Realism gap ($\\times10^{{-3}}$) $\\downarrow$ & Background kept $\\uparrow$ & Seam $\\downarrow$ & Sec./image \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Main results}} on 1{{,}}024 COCO val2017 prompts $\\times$ 3 seeds. $\\pm$: half-width of the 95\\% interval.
$\\pm$ on objects in box only; intervals of our method on the other measures are in the appendix tables. Bold / underline: best / second best among guided students (ties share the mark; seam: closest to 0). Seam: colour jump across the edit-region border relative to the unguided student (--: no edit region). Background copied back: once, one student step after the guidance point (after the nudges there); for student self-guidance, one step after student step 1. Windows A, D and F guide teacher steps 1--5, 4--8 and 6--10.}}
\\label{{tab:main}}
\\end{{table*}}
"""
    (OUT / "tables/main.tex").write_text(tex)
    return rows


# ------------------------------------------------------------------ ladder tables
CHK = "\\checkmark"
# (label, push, at G, before G, after, copy, method-key)
LADDER = [
    ("No push (nudges only)", "", "full$^w$", "", "", "", "2b"),
    ("Push only", CHK, "", "", "", "", "2a"),
    ("+ half nudges at guidance point", CHK, "half", "", "", "", "3a"),
    ("+ half nudges at g.p., whole image", CHK, "half$^w$", "", "", "", "3b"),
    ("+ full nudges at guidance point", CHK, "full", "", "", "", "3c"),
    ("+ half at g.p. + half after", CHK, "half", "", "half", "", "4a"),
    ("+ half at g.p. + half after, whole image", CHK, "half$^w$", "", "half$^w$", "", "4b"),
    ("+ full at g.p. + full after", CHK, "full", "", "full", "", "4c"),
    ("+ half before + half at g.p.", CHK, "half", "half", "", "", "5a"),
    ("+ half before + half at g.p., whole image", CHK, "half$^w$", "half", "", "", "5b"),
    ("+ full before + full at g.p.", CHK, "full", "full", "", "", "5c"),
    ("All nudges (before + at + after)", CHK, "half", "half", "half", "", "6"),
    ("All nudges + background copy (ours)", CHK, "half", "half", "half", CHK, "76"),
]


def ladder_methods(window: str) -> dict[str, tuple]:
    """method key -> (unit, method, kid src, bg dir prefix, seams src)."""
    if window == "D":
        e61k, e61s, e61x = src_e("E61-window-ladders", "D")
        e60k, e60s, _ = src_e("E60-shifted-window-students")
        e57k, e57s, e57x = src_e("E57-ladder-run-a")
        m = {k: ("E61-window-ladders/D", f"winD_ladA_{k}", e61k, e61s, e61x) for k in ("3b", "3c", "4a", "4b", "4c", "5a", "5b", "5c", "6")}
        m["76"] = ("E61-window-ladders/D", "winD_ladA_7_6", e61k, e61s, e61x)
        m["2a"] = ("E60-shifted-window-students/D", "winD_runa_push_p075_nolate", e60k, e60s, "E60-shifted-window-students/summary/seams-D.json")
        m["3a"] = ("E60-shifted-window-students/D", "winD_runa_push_p075", e60k, e60s, "E60-shifted-window-students/summary/seams-D.json")
        m["2b"] = ("E57-ladder-run-a", "ladA_2b", e57k, e57s, e57x)  # no push: identical for every window with G after step 2
        return m
    if window == "F":
        e57k, e57s, e57x = src_e("E57-ladder-run-a")
        m = {k: ("E57-ladder-run-a", f"ladA_{k}", e57k, e57s, e57x) for k in ("2b", "3b", "3c", "4a", "4b", "4c", "5a", "5b", "5c", "6")}
        m["76"] = ("E57-ladder-run-a", "ladA_7_6", e57k, e57s, e57x)
        m["2a"] = ("E47-run-a-student-variants", "runa_push_p075_nolate", A24, "E47-run-a-student-variants/paired-background-runa_push_p075_nolate", "A29-all-seams/seams.json")
        m["3a"] = ("E46-run-a-evaluation", "runa_push_p075", A24, "E46-run-a-evaluation/paired-background-runa_push_p075", "A29-all-seams/seams.json")
        return m
    if window == "A":
        e56k, e56s, e56x = src_e("E56-ladder-run-b")
        m = {k: ("E56-ladder-run-b", f"ladB_{k}", e56k, e56s, e56x) for k in ("2b", "3a", "3b", "3c", "4b", "4c", "5a", "5b", "5c")}
        m["2a"] = ("E50-run-b-push-only", "combo_full_n0_e030_p075", "E50-run-b-push-only/summary/pooled-realism.json", "E50-run-b-push-only/summary/background-kept-combo_full_n0_e030_p075", "E50-run-b-push-only/summary/seams.json")
        m["4a"] = ("E48-run-b-completion", "combo_late_n2_e030_p075_rmask", A24, "E48-run-b-completion/paired-background-combo_late_n2_e030_p075_rmask", "A29-all-seams/seams.json")
        m["6"] = (E38, "combo_full_n2_e030_p075_rmask", KID38, None, "A29-all-seams/seams.json")
        m["76"] = ("E55-copy-schedule-check", "combo_full_n2_e030_p075_rboth_c449", "E55-copy-schedule-check/summary/pooled-realism.json",
                   "E55-copy-schedule-check/summary", "E55-copy-schedule-check/summary/seams.json")
        return m
    e61k, e61s, e61x = src_e("E61-window-ladders", window)
    e60k, e60s, _ = src_e("E60-shifted-window-students")
    e57k, e57s, e57x = src_e("E57-ladder-run-a")
    m = {k: (f"E61-window-ladders/{window}", f"win{window}_ladA_{k}", e61k, e61s, e61x) for k in ("3b", "3c", "4a", "4b", "4c", "5a", "5b", "5c", "6")}
    m["76"] = (f"E61-window-ladders/{window}", f"win{window}_ladA_7_6", e61k, e61s, e61x)
    m["2a"] = (f"E60-shifted-window-students/{window}", f"win{window}_runa_push_p075_nolate", e60k, e60s, f"E60-shifted-window-students/summary/seams-{window}.json")
    m["3a"] = (f"E60-shifted-window-students/{window}", f"win{window}_runa_push_p075", e60k, e60s, f"E60-shifted-window-students/summary/seams-{window}.json")
    m["2b"] = ("E57-ladder-run-a", "ladA_2b", e57k, e57s, e57x)
    return m


LEVEL = {"2b": "2-ii", "2a": "2-i", "3a": "3-i", "3b": "3-ii", "3c": "3-iii", "4a": "4-i", "4b": "4-ii", "4c": "4-iii",
         "5a": "5-i", "5b": "5-ii", "5c": "5-iii", "6": "6", "76": "7"}  # level names of the appendix flow diagrams


def lev(key: str) -> str:
    return f"\\makebox[2.5em][l]{{{LEVEL[key]}}}"


def ladder_table(window: str, steps: str, name: str, caption: str, star: bool) -> None:
    src = ladder_methods(window)
    lines = []
    for lab, push, atg, before, after, copy, key in LADDER:
        unit, m, ks, bs, xs = src[key]
        ok = bool(_reports(unit)) and inbox(unit, m) is not None
        bpath = (bs + "/report.json" if (R / bs / "report.json").exists() else bgdir(bs, m)) if bs else (A19 if unit == E38 else None)
        r = row(unit, m, ks, bpath, xs) if ok else dict(inbox=None, clip=None, kid=None, bg=None, seam=None)
        lab2 = lev(key) + lab + ("$^\\dagger$" if key == "2b" and window != "A" else "")
        lines.append(" & ".join([lab2, push, atg, before, after, copy, pm(r["inbox"], ".1f"), pm(r["clip"], ".3f"),
                                 pm(r["kid"], ".1f"), pm(r["bg"], ".2f"), pm(None if r["seam"] is None else r["seam"] + 0.0, ".1f")]) + " \\\\")
        if key in ("2a", "3c", "4c", "5c"):
            lines.append("\\midrule")
    env = "table*" if star else "table"
    tex = f"""\\begin{{{env}}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{tabular}}{{@{{}}lccccccccccc@{{}}}}
\\toprule
 & \\multicolumn{{5}}{{c}}{{Components}} & \\multicolumn{{5}}{{c}}{{Window {window} (teacher steps {steps})}} \\\\
\\cmidrule(lr){{2-6}} \\cmidrule(l){{7-11}}
Level and row & Push & At g.p. & Before g.p. & After & Copy & In box $\\uparrow$ & Prompt $\\uparrow$ & Realism $\\downarrow$ & Backgr. $\\uparrow$ & Seam $\\downarrow$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{{caption}}}
\\label{{tab:{name}}}
\\end{{{env}}}
"""
    (OUT / f"tables/{name}.tex").write_text(tex)


# ------------------------------------------------------------------ window sweep figure
def window_sweep() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = {"A": ("E48-run-b-completion", "teacher_runb_box"), "F": (E38, "original_guided")}
    S3 = {"A": ("E56-ladder-run-b", "ladB_3a"), "F": ("E46-run-a-evaluation", "runa_push_p075")}
    S2 = {"A": ("E50-run-b-push-only", "combo_full_n0_e030_p075"), "F": ("E47-run-a-student-variants", "runa_push_p075_nolate")}
    for w, a in (("B", 2), ("C", 3), ("D", 4), ("E", 5)):
        T[w] = (f"E60-shifted-window-students/{w}", f"teacher_box_s{a}_{a + 4}")
        S3[w] = (f"E60-shifted-window-students/{w}", f"win{w}_runa_push_p075")
        S2[w] = (f"E60-shifted-window-students/{w}", f"win{w}_runa_push_p075_nolate")
    OURS = {w: tuple(ladder_methods(w)["76"][:2]) for w in "ABCDEF"}  # our method: push + all nudges + background copied back
    W = list("ABCDEF")
    series = {}
    for name, src in (("t", T), ("s3", S3), ("s2", S2), ("ours", OURS)):
        series[name] = [inbox(*src[w]) for w in W]
        series[name + "_clip"] = [clip(*src[w]) for w in W]
    json.dump({k: v for k, v in series.items()}, open(OUT / "figures/window_sweep.json", "w"), indent=1, default=float)
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.2), gridspec_kw=dict(wspace=0.32))
    x = np.arange(6)
    cols = {"t": "#257de0", "s3": "#f47230", "s2": "#00b894", "ours": "#8e44ad"}
    labs = {"t": "Teacher (20 steps)", "s3": "Student: push + nudges right after", "s2": "Student: learned push only",
            "ours": "Ours (+ background copied back)"}
    marks = {"t": "o", "s3": "s", "s2": "^", "ours": "D"}
    for k in ("t", "ours", "s3", "s2"):
        y = np.array([v[0] for v in series[k]]); e = np.array([v[1] for v in series[k]])
        axs[0].fill_between(x, y - e, y + e, color=cols[k], alpha=0.15, lw=0)
        axs[0].plot(x, y, color=cols[k], marker=marks[k], ms=4, lw=1.5, label=labs[k])
    for k in ("t", "ours", "s3", "s2"):
        y = np.array([v[0] for v in series[k + "_clip"]])
        axs[1].plot(x, y, color=cols[k], marker=marks[k], ms=4, lw=1.5, label=labs[k])
    axs[1].axhline(0.95, color="#666666", lw=0.8, ls="--")
    axs[1].text(0.05, 0.952, "quality limit", color="#666666", fontsize=7)
    axs[0].set_ylabel("Objects in box (%)")
    axs[1].set_ylabel("Prompt match")
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{w}\n{a}–{a + 4}" for w, a in zip(W, range(1, 7))])
        ax.set_xlabel("Guidance window (teacher steps)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee", lw=0.6)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(OUT / "figures/window_sweep.pdf", bbox_inches="tight")
    plt.close(fig)
    gap = lambda k: [series[k][i][0] - series["t"][i][0] for i in range(1, 6)]  # windows B-F, student minus its teacher
    return "\n".join([f"\\newcommand{{\\NgapRightMin}}{{{-max(gap('s3')):.0f}}}", f"\\newcommand{{\\NgapRightMax}}{{{-min(gap('s3')):.0f}}}",
                      f"\\newcommand{{\\NgapOursMin}}{{{-max(gap('ours')):.0f}}}", f"\\newcommand{{\\NgapOursMax}}{{{-min(gap('ours')):.0f}}}",
                      f"\\newcommand{{\\NgapOursA}}{{{series['ours'][0][0] - series['t'][0][0]:.1f}}}"])


def ablation_adf() -> None:
    """Main-paper ablation: one component added per row, windows A, D and F side by side (in box, prompt, realism)."""
    C = CHK
    L = [("No push (nudges only)", "", C, "", "", "", "2b"), ("Push only", C, "", "", "", "", "2a"),
         ("+ nudges at the guidance point", C, C, "", "", "", "3a"), ("+ nudges after the next step", C, C, C, "", "", "4a"),
         ("+ nudges before (full method)", C, C, C, C, "", "6"), ("+ background copy", C, C, C, C, C, "76")]
    srcs = {w: ladder_methods(w) for w in "ADF"}
    lines, vals = [], {}
    for lab, p_, g, a_, b_, c_, k in L:
        cells = [lab, p_, g, a_, b_, c_]
        for w in "ADF":
            unit, m, ks, bs, xs = srcs[w][k]
            r = dict(inbox=inbox(unit, m), clip=clip(unit, m), kid=kid(ks, m))
            vals[(w, k)] = r["inbox"][0] if r["inbox"] else None
            cells += [pm(r["inbox"], ".1f"), pm(r["clip"][0] if r["clip"] else None, ".3f"), pm(r["kid"][0] if r["kid"] else None, ".1f")]
        lines.append(" & ".join(cells) + " \\\\")
    tex = f"""\\begin{{table*}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lccccc|ccc|ccc|ccc@{{}}}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{Nudges}} & & \\multicolumn{{3}}{{c}}{{Window A (steps 1--5)}} & \\multicolumn{{3}}{{c}}{{Window D (steps 4--8)}} & \\multicolumn{{3}}{{c}}{{Window F (steps 6--10)}} \\\\
\\cmidrule(lr){{3-5}} \\cmidrule(lr){{7-9}} \\cmidrule(lr){{10-12}} \\cmidrule(l){{13-15}}
Row & Push & at & after & before & Copy & In box & Prompt & Realism & In box & Prompt & Realism & In box & Prompt & Realism \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{What each part adds}}, one component per row (first row: no push, as a control). ``at'' / ``after'' / ``before'': two half nudges at the guidance point (inside the edit region), after the next student step (inside the region) and just before the guidance point (whole image); the no-push row uses two full nudges. In box: objects in box (\\%, 95\\% interval); Prompt: prompt match; Realism: realism gap ($\\times10^{{-3}}$). Every row and every window, with background kept and seams, is in the appendix.}}
\\label{{tab:ablation}}
\\end{{table*}}
"""
    (OUT / "tables/ablation_adf.tex").write_text(tex)
    name = {"2b": "NoPush", "2a": "PushOnly", "3a": "AtGP", "4a": "After", "6": "Full", "76": "Copy"}
    return "\n".join(f"\\newcommand{{\\Nab{w}{name[k]}}}{{{v:.1f}}}" for (w, k), v in vals.items() if v is not None)


def ablation_all() -> None:
    """Main-paper ablation, every window: one part added per row; two windows per block (A-B, C-D, E-F); in box, prompt
    match, realism, background kept and seam. Bold / underline: best / second per column; shaded: rows good on every
    measure (pass both limits, in box within 2 points of the window's best, not beaten on every measure by another)."""
    C = CHK
    L = [("Nudges only, no learned push$^\\ast$", "", "", C, "", "", "2b"), ("Learned push only", C, "", "", "", "", "2a"),
         ("+ nudges right after the push", C, "", C, "", "", "3a"), ("+ nudges one step later", C, "", C, C, "", "4a"),
         ("+ nudges before the push", C, C, C, C, "", "6"), ("+ background copied back", C, C, C, C, C, "76")]
    up = (True, True, False, True, False)

    def vals(r):
        return (round(r["inbox"][0], 1), round(r["clip"][0], 3), None if r["kid"] is None else round(r["kid"][0], 1),
                None if r["bg"] is None else round(r["bg"][0], 2), None if r.get("seam") is None else round(r["seam"], 1) + 0.0)

    def balanced(data):
        best = max(d[0] for d in data.values())
        ok = {i: d for i, d in data.items() if i > 0 and d[1] >= 0.95 and d[2] is not None and d[2] <= 6.848 and d[0] >= best - 2.0}

        def beats(a, b):
            pr = [(abs(x), abs(y), u) if j == 4 else (x, y, u) for j, (x, y, u) in enumerate(zip(a, b, up)) if x is not None and y is not None]
            return all((x >= y) if u else (x <= y) for x, y, u in pr) and any(x != y for x, y, _ in pr)
        return {i for i, d in ok.items() if not any(beats(e, d) for q, e in ok.items() if q != i)}

    blocks = []
    for ws in ("AB", "CD", "EF"):
        data = {w: {i: vals(lrow(w, k)) for i, (*_, k) in enumerate(L)} for w in ws}
        intervals = {w: {i: inbox(*ladder_methods(w)[k][:2])[1] for i, (*_, k) in enumerate(L)} for w in ws}
        marks = {}
        for w in ws:
            for j in range(5):
                col = [(None if d[j] is None else (abs(d[j]) if j == 4 else d[j]), i) for i, d in data[w].items()]
                order = sorted({v for v, _ in col if v is not None}, reverse=up[j] if j != 4 else False)
                for v, i in col:
                    if v is not None and v == order[0]:
                        marks[(w, i, j)] = "\\textbf"
                    elif v is not None and len(order) > 1 and v == order[1]:
                        marks[(w, i, j)] = "\\underline"
        shade = {w: balanced(data[w]) for w in ws}
        rows = []
        for i, (lab, *ticks, k) in enumerate(L):
            cells = [lev(k) + lab, *ticks]
            for w in ws:
                d = data[w][i]
                txt = [f"{d[0]:.1f}", f"{d[1]:.3f}", "--" if d[2] is None else f"{d[2]:.1f}", "--" if d[3] is None else f"{d[3]:.2f}",
                       "--" if d[4] is None else f"{d[4]:.1f}"]
                for j in range(5):
                    t = txt[j]
                    if (w, i, j) in marks:
                        t = f"{marks[(w, i, j)]}{{{t}}}"
                    if j == 0:
                        t += f"\\pmsmall{{{intervals[w][i]:.1f}}}"
                    if i in shade[w]:
                        t = "\\cellcolor{shadeblue}" + t
                    cells.append(t)
            rows.append(" & ".join(cells) + " \\\\")
        st = {"A": "1--5", "B": "2--6", "C": "3--7", "D": "4--8", "E": "5--9", "F": "6--10"}
        head = (" & & \\multicolumn{3}{c}{Student nudges} & & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{Window {w} (teacher steps {st[w]})}}" for w in ws)
                + " \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){7-11} \\cmidrule(l){12-16}\n"
                + "Level and row & Learned push & before push & right after & one step later & Copy & "
                + " & ".join(["In box & Prompt & Realism & Backgr. & Seam"] * 2) + " \\\\")
        blocks.append("\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule")
    tex = ("\\begin{table*}[t]\n\\centering\n\\resizebox{\\linewidth}{!}{%\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{@{}lccccc|ccccc|ccccc@{}}\n" + "\n\\addlinespace[4pt]\n".join(blocks) + "\n\\end{tabular}}\n"
           "\\caption{\\textbf{What each part adds, every window.} After the two single-part rows, one part is added per row; levels as in the appendix flow diagrams (\\cref{fig:flows12,fig:flows34,fig:flows57}). Nudges: two of the student's own box-attention steps (before the push: whole image; right after the push and one step later: edit region; $^\\ast$: the no-push control uses two full whole-image nudges at the guidance point). Copy: background copied back one student step after the guidance point. In box (\\%, $\\pm$ 95\\% interval), Prompt match, Realism gap ($\\times10^{-3}$), Backgr.: background kept, Seam: colour jump at the edit-region border. Bold / underline: best / second best per column. Shaded: rows within both quality limits and 2 points of the window's best placement, not beaten on every measure by another such row.}\n"
           "\\label{tab:ablation}\n\\end{table*}\n")
    (OUT / "tables/ablation_all.tex").write_text(tex)


def extra_evidence() -> str:
    """Appendix evidence for the review, generated from committed reports (no new runs):
    E39 Part A and E40 (window A, unused train2017 prompts), E28 (dev oracle), push-network held-out fit (train.json).
    Writes tables/extra_evidence.tex; returns macros."""
    X = Path("experiments")
    e39 = json.load(open(X / "E39-completeness-checks/final-report/part-a-decision.json"))
    e40 = json.load(open(X / "E40-matched-latency-quality/final-report/decision.json"))
    e28 = json.load(open(X / "E28-first-push-network/final-report/aggregate-report.json"))["summary"]
    pm39 = e39["per_method"]
    rows39 = [("Our method (window A)", "combo_full_n2_e030_p075_rmask"),
              ("Nudges only, no learned push (same schedule and edit region)", "combo_full_n2_e030_p000_rmask"),
              ("Learned push only", "combo_full_n0_e030_p075"),
              ("Our method without the edit region", "combo_full_n2_e030_p075"),
              ("Student self-guidance", "tdm_m1_s899-674-449_n2_e060"),
              ("Student self-guidance, 3 nudges per step", "tdm_m1_s899-674-449_n3_e060"),
              ("Student self-guidance, 4 nudges per step", "tdm_m1_s899-674-449_n4_e060"),
              ("GAD student, no guidance", "gad_plain"),
              ("GAD student, student self-guidance", "gad_m1_e060"),
              ("GAD student, our method (push network trained on TDM)", "combo_full_n2_e030_p075_rmask_sgad")]
    l39 = [f"{lab} & {100 * pm39[m]['pooled_iou_050']:.1f} & {pm39[m]['pooled_clip_ratio']:.3f} & {1e3 * pm39[m]['kid_excess']:.1f} & {pm39[m]['seconds']:.2f} \\\\"
           for lab, m in rows39]
    v40 = e40["variants"]
    l40 = [f"Our method (window A) & {e40['method']['seconds']:.2f} & {100 * e40['method']['pooled_iou_050']:.1f} & {e40['method']['clip']:.3f} & {1e3 * e40['method']['kid']:.1f} & {1e3 * e40['method']['masked_kid']:.1f} & yes \\\\"]
    for m, v in sorted(v40.items(), key=lambda kv: (kv[1]["seconds"], kv[0])):
        n, eta = m.split("_n")[1].split("_e")
        l40.append(f"Student self-guidance, {n} nudges, $\\eta={int(eta) / 1000:.3g}$ & {v['seconds']:.2f} & {100 * v['pooled_iou_050']:.1f} & {v['clip']:.3f} & {1e3 * v['kid']:.1f} & {1e3 * v['masked_kid']:.1f} & {'yes' if v['passes_quality'] else 'no'} \\\\")
    rows28 = [("Teacher's push, masked by the edit region", "b_mask"), ("Teacher's push through the network's output form", "oracle_ds"),
              ("First learned push network", "net_full"), ("Student self-guidance", "tdm_m1_s899-674-449_n2_e060"), ("No guidance", "tdm_plain")]
    l28 = [f"{lab} & {100 * e28[m]['pooled_iou_050']:.1f} \\\\" for lab, m in rows28]
    fitdir = {"A": "E31-larger-push-network/models", "F": "E45-run-a-push/models", **{w: f"E60-shifted-window-students/models/{w}" for w in "BCDE"}}
    fit = {}
    for w, d in fitdir.items():
        fs = [json.load(open(R / d / f"big_all_s{k}" / "train.json"))["fit"] for k in range(3)]
        fit[w] = {q: float(np.mean([f[q]["mean"] for f in fs])) for q in ("net_cosine", "net_explained", "net_size_ratio", "scalar_nudge_cosine")}
    lfit = [f"{w} & {fit[w]['net_cosine']:.2f} & {fit[w]['net_explained']:.2f} & {fit[w]['net_size_ratio']:.2f} & {fit[w]['scalar_nudge_cosine']:.2f} \\\\" for w in "ABCDEF"]
    nl = chr(10)
    tex = f"""\\begin{{table}}[!htb]
\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\\toprule
Method & In box & Prompt & Realism & Sec./image \\\\
\\midrule
{nl.join(l39)}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Further checks, window A}}, on 1{{,}}024 unused COCO train2017 prompts $\\times$ 3 seeds (not the test set). Realism: realism gap ($\\times10^{{-3}}$). Our method here is the version without the background copy.}}
\\label{{tab:extra_a}}
\\end{{table}}
\\begin{{table}}[!htb]
\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
Method & Sec./image & In box & Prompt & Realism & Masked realism & Passes limits \\\\
\\midrule
{nl.join(l40)}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Stronger student self-guidance at matched sampling time}}, window A, on 768 unused COCO train2017 prompts $\\times$ 3 seeds (not the test set). Masked realism: the realism gap with the box masked out ($\\\\times10^{{-3}}$), which tests the background; in this study a variant passes only if prompt match $\\\\ge 0.95$, realism gap $\\\\le 6.85$ and masked realism gap $\\\\le 7.3$. More or stronger nudges per step reach our method's placement only by breaking the quality limits; the gentler variants keep prompt match and realism but fail on the background.}}
\\label{{tab:extra_latency}}
\\end{{table}}
\\begin{{table}}[!htb]
\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lc@{{}}lccccc@{{}}}}
\\toprule
Push at the guidance point & In box & \\hspace{{1em}} & Window & Cosine & Explained & Size ratio & Nudge cosine \\\\
\\midrule
{nl.join(a + " & & " + b.replace(chr(92) * 2, "").strip() + " " + chr(92) * 2 if i < len(lfit) else a for i, (a, b) in enumerate(zip([x.replace(chr(92) * 2, "").strip() for x in l28] + [" & "] * (len(lfit) - len(l28)), lfit)))}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{How well the push is predicted.}} Left: window A, development set (64 prompts $\\times$ 3 seeds), the push alone (no nudges): the teacher's actual push against the first learned push network, with student self-guidance and no guidance for reference. Right: held-out fit of the push networks for each window (mean of 3 seeds): cosine between predicted and target direction inside the edit region, explained energy, predicted-to-target size ratio, and the cosine reached by a fitted multiple of the student's own nudge gradient.}}
\\label{{tab:extra_fit}}
\\end{{table}}
"""
    (OUT / "tables/extra_evidence.tex").write_text(tex)
    d39 = e39["item2"]["combo_full_n2_e030_p000_rmask"]["vs_method"]
    dg = e39["item3"]["gad"]["vs_gad_m1"]
    mac = {"NevMethodA": 100 * pm39["combo_full_n2_e030_p075_rmask"]["pooled_iou_050"],
           "NevNoPushA": 100 * pm39["combo_full_n2_e030_p000_rmask"]["pooled_iou_050"],
           "NevNoPushGain": 100 * d39["difference"], "NevNoPushGainlo": 100 * d39["lower95"], "NevNoPushGainhi": 100 * d39["upper95"],
           "NevGadOurs": 100 * pm39["combo_full_n2_e030_p075_rmask_sgad"]["pooled_iou_050"], "NevGadSelf": 100 * pm39["gad_m1_e060"]["pooled_iou_050"],
           "NevGadGain": 100 * dg["difference"], "NevGadGainlo": 100 * dg["lower95"], "NevGadGainhi": 100 * dg["upper95"],
           "NevOracle": 100 * e28["b_mask"]["pooled_iou_050"], "NevOracleForm": 100 * e28["oracle_ds"]["pooled_iou_050"],
           "NevNetDev": 100 * e28["net_full"]["pooled_iou_050"], "NevSelfDev": 100 * e28["tdm_m1_s899-674-449_n2_e060"]["pooled_iou_050"]}
    out = [f"\\newcommand{{\\{k}}}{{{v:.1f}}}" for k, v in mac.items()]
    cos = {w: fit[w]["net_cosine"] for w in "ABCDEF"}
    out += [f"\\newcommand{{\\NfitCosA}}{{{cos['A']:.2f}}}", f"\\newcommand{{\\NfitCosMin}}{{{min(cos[w] for w in 'BCDEF'):.2f}}}",
            f"\\newcommand{{\\NfitCosMax}}{{{max(cos[w] for w in 'BCDEF'):.2f}}}"]
    return chr(10).join(out)


def copy_schedule_table() -> None:
    e55 = "E55-copy-schedule-check"
    rows = [("No copy", E38, "combo_full_n2_e030_p075_rmask", KID38, A19),
            ("Before step 3 (used)", e55, "combo_full_n2_e030_p075_rboth_c449", f"{e55}/summary/pooled-realism.json", f"{e55}/summary/background-kept-combo_full_n2_e030_p075_rboth_c449/report.json"),
            ("Before steps 2 and 3", e55, "combo_full_n2_e030_p075_rboth", f"{e55}/summary/pooled-realism.json", f"{e55}/summary/background-kept-combo_full_n2_e030_p075_rboth/report.json"),
            ("Before steps 2, 3 and 4", "E48-run-b-completion", "combo_full_n2_e030_p075_rboth_a224", A24, "E48-run-b-completion/paired-background-combo_full_n2_e030_p075_rboth_a224/report.json")]
    lines, rs = [], []
    for lab, unit, m, ks, bs in rows:
        r = row(unit, m, ks, bs, f"{e55}/summary/seams.json")
        rs.append(r)
        lines.append(" & ".join([lab, pm(r["inbox"], ".1f"), pm(r["clip"], ".3f"), pm(r["kid"], ".1f"), pm(r["bg"], ".2f"), pm(None if r["seam"] is None else r["seam"] + 0.0, ".1f")]) + " \\\\")
    tex = f"""\\begin{{table}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\\toprule
Background copy & In box & Prompt & Realism & Backgr. & Seam \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Copy schedule}} for window A, with the push and all nudges. Copying more often keeps more background ({rs[1]['bg'][0]:.2f} to {rs[3]['bg'][0]:.2f}) but does not shrink the seam (border colour jump {min(r['seam'] for r in rs[1:]):.1f}--{max(r['seam'] for r in rs[1:]):.1f} for every schedule, against {rs[0]['seam']:.1f} without copying) and leaves placement unchanged within the intervals; the seam comes from copying at all.}}
\\label{{tab:copy}}
\\end{{table}}
"""
    (OUT / "tables/copy_schedule.tex").write_text(tex)


def tuning_windows_table() -> None:
    f = R / "E59-shifted-teacher-windows/tune-B-replicate-0/replicate-report.json"
    r = json.load(open(f))
    def stat(m):
        ps = _section(r, m)
        return 100 * np.mean(np.array(ps["per_image_iou"]) >= 0.5), ps["clip_ratio"], ps["kid_excess"] * 1e3
    rows = [("A", "1--5", "teacher_runb_box")] + [(w, f"{a}--{a + 4}", f"teacher_box_s{a}_{a + 4}") for w, a in (("B", 2), ("C", 3), ("D", 4), ("E", 5))] + [("F", "6--10", "original_guided")]
    lines = []
    for w, st, m in rows:
        ib, c, k = stat(m)
        ok = "yes" if c >= 0.95 and k <= 6.848151475780859 else "no"
        lines.append(f"{w} & {st} & {ib:.1f} & {c:.3f} & {k:.1f} & {ok} \\\\")
    ib, c, k = stat("original")
    lines.append(f"none & -- & {ib:.1f} & 1 (ref.) & 0 (ref.) & -- \\\\")
    tex = f"""\\begin{{table}}[t]
\\centering
\\small
\\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\\toprule
Window & Steps & In box & Prompt & Realism & Passes limits \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Window selection on the tuning prompts}} (256 prompts, one seed; teacher only). The rule, fixed before the run: at least 3 points more objects in box than window F while passing both quality limits. Only D qualifies.}}
\\label{{tab:tuning}}
\\end{{table}}
"""
    (OUT / "tables/tuning_windows.tex").write_text(tex)


if __name__ == "__main__":
    os.makedirs(OUT / "tables", exist_ok=True)
    os.makedirs(OUT / "figures", exist_ok=True)
    rows = main_table()
    mac = []
    for k, r in rows.items():
        kk = {f"{w}_76": f"{w}Copy" for w in "ADF"}.get(k, k.replace("_", "").replace("3", "Push").replace("6", "Full"))
        for c, fmt in (("inbox", ".1f"), ("clip", ".3f"), ("kid", ".1f"), ("bg", ".2f")):
            if r[c]:
                mac.append(f"\\newcommand{{\\N{kk}{c}}}{{{r[c][0]:{fmt}}}}")
    mac.append(f"\\newcommand{{\\Nsselfcopyseam}}{{{rows['s_selfcopy']['seam'] + 0.0:.1f}}}")
    for w in "ADF":
        for k, nm in (("6", "Full"), ("76", "Copy")):
            if rows[f"{w}_{k}"].get("seam") is not None:
                mac.append(f"\\newcommand{{\\N{w}{nm}seam}}{{{rows[f'{w}_{k}']['seam'] + 0.0:.1f}}}")
    for w in "ADF":
        unit, m = ladder_methods(w)["76"][:2]
        g, lo, hi = paired_gain((unit, m), (E38, "tdm_m1_s899-674-449_n2_e060"))
        mac += [f"\\newcommand{{\\Ngain{w}}}{{{g:.1f}}}", f"\\newcommand{{\\Ngain{w}lo}}{{{lo:.1f}}}", f"\\newcommand{{\\Ngain{w}hi}}{{{hi:.1f}}}"]
    d = {k: row(*v[:2], v[2], bgdir(v[3], v[1]) if v[3] else None, v[4]) for k, v in ladder_methods("D").items() if k in ("5c", "76")}
    mac.append(f"\\newcommand{{\\NDbestinbox}}{{{d['5c']['inbox'][0]:.1f}}}")
    mac.append(f"\\newcommand{{\\NDcopyinbox}}{{{d['76']['inbox'][0]:.1f}}}")
    mac.append(f"\\newcommand{{\\NDcopyseam}}{{{d['76']['seam']:.1f}}}")
    mac.append(f"\\newcommand{{\\NDcopybg}}{{{d['76']['bg'][0]:.2f}}}")
    (OUT / "tables/numbers.tex").write_text("% generated by scripts/make_tables.py\n" + "\n".join(mac) + "\n")
    ladder_table("D", "4--8", "ladder_D", "\\textbf{Ablation for window D} (one change per row; g.p.: guidance point, the moment the push is added; levels as in \\cref{fig:flows12,fig:flows34,fig:flows57}). $^w$: nudges on the whole image "
                 "instead of the edit region. $^\\dagger$: no push, so identical for every window that guides after student step 2. "
                 "Prompt: prompt match; Realism: realism gap ($\\times10^{-3}$); Backgr.: background kept; Seam: border colour jump.", star=True)
    for w, st in (("A", "1--5"), ("B", "2--6"), ("C", "3--7"), ("E", "5--9"), ("F", "6--10")):
        ladder_table(w, st, f"ladder_{w}", f"Ablation for window {w}; same rows and columns as \\cref{{tab:ladder_D}}, levels as in \\cref{{fig:flows12,fig:flows34,fig:flows57}}.", star=True)
    sweep_macros = window_sweep()
    with open(OUT / "tables/numbers.tex", "a") as f:
        f.write(ablation_adf() + "\n" + sweep_macros + "\n" + extra_evidence() + "\n")
    ablation_all()
    copy_schedule_table()
    tuning_windows_table()
    print("ok")
