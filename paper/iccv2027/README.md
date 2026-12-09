# ICCV 2027 draft — "Learning to Push"

Built on the official ICCV 2025 author kit (`iccv.sty`, review mode); the 2027 call is not out yet, so re-check the kit and rules when it is.

## Files
- `main.tex` — paper (8 pages + references). Sections in `sec/`.
- `supplementary.tex` — full ablation ladders for windows A, B, C, E, F and detail sections.
- `tables/*.tex`, `tables/numbers.tex`, `figures/window_sweep.pdf` — **generated** by `scripts/make_tables.py`; never edit by hand.
- `main.bib` — every entry needs a final check of authors/venue/year (TDM entry has an incomplete author list).

## Regenerate numbers (on SCC, repo root)
```bash
.venv/bin/python paper/iccv2027/scripts/make_tables.py
```
Reads the stored results under `results/` (E38, E46–E48, E50, E55–E57, E60, E61, A19, A24). Ladders B, C, E fill in once their jobs finish.

## Overleaf
Upload this folder (or the zip). The SCC TeX Live is too old for the kit (missing `silence`, `cleveref`), so compile on Overleaf.

## Open items (search for `\TODO`)
- Teaser, method and qualitative figures (placeholders now).
- Training/implementation details, metric details, copy-schedule section (supplementary).
- Generated macros for the few numbers still typed in the ablation paragraph.
- AI-use statement (`sec/6_ai_use.tex`) per the ICCV 2027 policy.
