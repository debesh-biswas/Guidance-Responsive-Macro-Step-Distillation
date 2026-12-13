# Paper source: "Learning to Push"

The submitted PDF is [`../../Learning_to_Push.pdf`](../../Learning_to_Push.pdf). This folder is the LaTeX source in the ICCV author-kit format (`iccv.sty`, non-anonymous `[pagenumbers]` mode). The live editing copy is on Overleaf; this folder holds the generators and their outputs, so regenerated tables must be merged into Overleaf rather than uploaded over it.

| Output | Made by |
|---|---|
| `tables/*.tex`, `tables/numbers.tex` (every number in the text), `figures/window_sweep.pdf` | [`scripts/make_tables.py`](scripts/make_tables.py) |
| `figures/teaser.pdf`, `strip_main.pdf`, `windows_row.pdf`, `strip_windows.pdf`, `strip_ablations_{a,b}.pdf` | [`scripts/strip_figures.py`](scripts/strip_figures.py) (A31/A32 traces) |
| `figures/qual_cases.pdf` and `qual_cases.json` | [`scripts/qual_figure.py`](scripts/qual_figure.py) (rule-picked; per-image scores from `notes/ablation-figures/qual_scores.py`) |
| Method diagrams (`box_guidance_nudge`, `recipe_main`, `flows_levels_*`, `edit_region_push`, `teacher_windows_results`) | [`scripts/deck_figures.py`](scripts/deck_figures.py); the Overleaf versions were redrawn by a separate script kept in `notes/paper-writer/` |

Run every script from the repository root. Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (on SCC: `module load texlive/2023`).
