# Project Updates














## 2026-12-13 — DOC14: status "to be submitted"; Future work section

- **User:** the paper is not under review yet; status should say it is to be submitted to ICCV 2027; add Future work before the licence.
- README badge, banner, PDF link label, repository map, citation note; `CITATION.cff`; `LICENSE`: "to be submitted to ICCV 2027" / "manuscript" instead of "submission under review".
- README: new "Future work" section before "License", following the paper's Future Work paragraph (two students × two kinds of guidance; one push network for several windows and boxes; human evaluation).

## 2026-12-13 — DOC13: release polish

- User approved all release changes ("it should look like a good thing"); forks and viewing are fine.
- README: status, paper, licence and Python badges under the author line.
- Teaser: the last label ("Ours (learned push + nudges, background copied back)") was clipped at the right edge in both the README image and the paper's `figures/teaser.pdf`; now "Ours" (the caption explains it). README image rendered at 220 dpi. Paper-writer told to update the teaser on Overleaf.

## 2026-12-13 — DOC12: repository organised as a paper release

- **User:** organise the repository like a professional paper release, everything linked, nothing removed (move unused material aside), do not disturb the running E62 jobs; the paper is a submission, not a published paper; add a licence so nobody can reuse the work.
- **README.md** rewritten as the release page: title, author, status banner ("submission under review (ICCV 2027)", all rights reserved), PDF link, teaser image, summary, a **generated** results table (`scripts/release/build_release_docs.py` reads `paper/iccv2027/tables/numbers.tex`, the same macros as the paper), repository map, reproduction commands, project history, citation (with a do-not-cite-without-permission note) and licence.
- **LICENSE:** "All rights reserved", no licence granted; third-party components keep their own licences. **CITATION.cff** (preferred citation: unpublished, under review).
- **Index pages:** `experiments/README.md` (generated: every unit with its title, "paper" for units whose results the paper's scripts read), `docs/README.md`, `paper/iccv2027/README.md` (which script makes which output; Overleaf is the live copy).
- **Moved with `git mv` (history kept) to `archive/`:** `Writeup.md`, `STAGES.md`, `agent-prompt-housekeeping-and-pixart.md`, `docs/superpowers/` (nothing in code or tests reads them). Old README development notes moved unchanged to `docs/DEVELOPMENT.md`.
- **Not moved:** `src/`, `tests/`, `scripts/`, `experiments/`, `analysis/`, `studies/`, `paper/`, `configs/` (code reads these paths); nothing outside git touched; E62 jobs run from their frozen checkout and were not affected.
- **Verification:** full suite 552 OK (1 skipped) after the moves.

## 2026-12-13 — DOC11: final paper PDF in the repository root; README links it

- `Learning_to_Push.pdf` (22 pages, the user's compiled submission) added at the root; README linked it. Pushed `main` (`45fd0f4`); local `main` was 363 commits ahead, so all work since the last push was published. Checked first: repository public; no file over 5 MB; no tokens or secret-like files; the only email in the new changes (the user's BU address) was already public. (This entry was missing from the DOC11 commit itself.)

## 2026-12-13 — W16: escaping fix in the matched-latency caption

- The W15 caption text had doubled backslashes inside math (`$\\times10^{-3}$`, `$\\ge 0.95$`, `$\\le 6.85$`, `$\\le 7.3$`), which LaTeX reads as a line break (found by the Paper-writer session, fixed on Overleaf 8a1b951). Fixed in `make_tables.py`; no generated table contains a doubled backslash inside math any more.

## 2026-12-13 — W15: exact ablation caption; masked-realism column in the matched-latency table

- `ablation_all` caption replaced by the Paper-writer's Overleaf text (identical byte for byte).
- `tab:extra_latency`: the E40 pass rule also required the masked realism gap ≤ 7.3×10⁻³ (background), which is why the gentle variants (3 nudges η 0.04: 8.3; 4 nudges η 0.03: 9.8) fail although prompt match and realism pass. Added a "Masked realism" column and the rule to the caption.
- Verification: scratch build with the evidence tables compiles (texlive/2023), no undefined references.

## 2026-12-13 — W13: review evidence as generated tables and macros; hand edits mirrored

- **For the Paper-writer session (user-approved review fixes):**
  - `tables/main.tex`: new row "Student self-guidance + background copied back" (E56 `ladB_7_self`, test set, copy one step after student step 1): 61.1 / 0.989 / 3.6 / 0.57 / seam 7.9; macros `\Nsselfcopy{inbox,clip,kid,bg,seam}`.
  - `tables/extra_evidence.tex` (new; `make_tables.extra_evidence`, from committed reports only): window-A further checks (E39 Part A, unused train2017 prompts), matched-latency self-guidance (E40), push-prediction table (E28 dev oracle + held-out fit per window from each network's `train.json`). Labels `tab:extra_a`, `tab:extra_latency`, `tab:extra_fit`.
  - Macros: `\NevMethodA`, `\NevNoPushA`, `\NevNoPushGain{,lo,hi}`, `\NevGadOurs`, `\NevGadSelf`, `\NevGadGain{,lo,hi}`, `\NevOracle`, `\NevOracleForm`, `\NevNetDev`, `\NevSelfDev`, `\NfitCosA`, `\NfitCosMin`, `\NfitCosMax`.
- **Mirrored Overleaf hand edits:** "Passes limits" column; no "-0.0" seams; Table 1 caption interval sentence. The rewritten all-window ablation caption was not mirrored: its exact text is only on Overleaf (asked the Paper-writer for it).
- **Verification:** tables regenerate; a scratch build with the evidence tables in the appendix compiles (texlive/2023), no undefined references.
- **E62** remains open on its own branch (jobs queued).

## 2026-12-13 — W12: window A ladder shows background kept for the full method; review fact-check

- **Bug (found by the Paper-writer session):** `ladder_A.tex` level 6 printed "--" for background kept while Tables 1–2 show 0.35. `ladder_methods("A")["6"]` (E38 store) has no background directory; only `lrow` used the A19 report. `ladder_table` now falls back to A19 for E38 rows; the cell reads 0.35 ± 0.01. Nothing else changed.
- **Review fact-check (for an external 3/10 review, answered to the Paper-writer with sources):**
  - existing matched no-push control: E39 `combo_full_n2_e030_p000_rmask` (window A, no copy, 1,024 unused train2017 prompts × 3): 51.7 vs 77.3;
  - oracle push: E25/E28 dev (64 × 3, window A, push only): exact teacher difference 72.9, through the output form 72.4, first network 65.6;
  - held-out fit per window: in each network's `train.json` (`fit.*`);
  - stronger self-guidance: E40 matched-latency variants; E56 `ladB_7_self` (self-guidance + copy, test set) 61.1 in box, background 0.57, seam 7.9;
  - GAD transfer: E39, +14.7 [12.9, 16.6] over GAD self-guidance.
- **Not done:** no test-time alternative boxes; no window A with one noise; no attention or prompt input ablation; no Chen exact-update baseline.
- **Paper wording to fix (Overleaf):** each network is trained on data from all three students (shard k uses student (k mod 6) mod 3), so "the network of its own student" is wrong; eligibility = a category that occurs exactly once in the image and is named in the caption (others may be mentioned).

## 2026-12-12 — W11: ablation rows carry their level labels

- **User (via the Paper-writer session, Overleaf 250344b):** every ablation row starts with its level label (2-ii, 2-i, 3-i ... 6, 7), matching the flow diagrams.
- **`make_tables.py`:** `LEVEL` map and `lev()`; ladder and all-window rows prefixed with `\makebox[2.5em][l]{level}`; header "Level and row"; ladder D caption adds the flow-diagram reference; ladders A, B, C, E, F caption now "same rows and columns as \cref{tab:ladder_D}, levels as in ..." (the old caption wrongly said the window D table is in the main paper); all-window caption adds the levels sentence. Numbers unchanged.
- **Verification:** repo copy compiles (texlive/2023, no errors or undefined references).

## 2026-12-12 — W10: no "recipe" in generated tables and figure labels

- **User (relayed by the Paper-writer session):** the word "recipe" must not appear anywhere in the paper; Overleaf updated (5770bee).
- **Generators changed to match Overleaf:** `make_tables.py` ladder rows "All nudges (before + at + after)" and "All nudges + background copy (ours)"; copy-schedule caption "for window A, with the push and all nudges."; `make_figures.py` flow and schematic labels likewise. File names such as `recipe_main.pdf` are unchanged (never printed). Tables regenerated; no generated table contains "recipe"; numbers unchanged.
- **Note:** the Overleaf ladder tables use a compact appendix layout (table[H], footnotesize) that the generator does not produce yet; regenerated ladder files must be merged by hand on Overleaf, not uploaded whole.

## 2026-12-12 — W9: no-push row labelled as whole-image full nudges

- **Found by the Paper-writer session:** the no-push control (`ladA_2b`, `g=(2, 0.06, False)`) nudges the whole image with two full nudges at the guidance point, but the ladder tables printed its cell as plain "full" and the all-window table's caption said nudges right after the push act inside the edit region.
- **Fix (`make_tables.py`):** ladder tables print "full$^w$" for that row; `tables/ablation_all.tex` marks the row with $^\ast$ and the caption states the exception. All tables regenerated; numbers unchanged.
- **Overleaf is now the live paper** (Paper-writer session, user-approved); the repo copy of `main.tex`, `main.bib` and `sec/` is behind it and must not be uploaded over it. Regenerated table files have to be uploaded to Overleaf individually.
- **Paper-writer figure script:** copied from that session's scratch folder to `notes/paper-writer/paper_figures.py` (not committed) until the user decides whether it joins `paper/iccv2027/scripts/`.

## 2026-12-12 — W8: window plot shows our method; student-vs-teacher gap corrected

- **Found by the Paper-writer session:** `window_sweep.pdf` drew the "+ nudges right after the push" row (`winW_runa_push_p075` / `runa_push_p075`) labelled "push + nudges", and Section 4.4 said every window after A loses 5–12 points to its own teacher. That is true for that row only.
- **Fix:** the plot now also draws our method (full recipe + background copy, `ladder_methods(w)["76"]`) and labels every line; the text gives both gaps from generated macros: push + nudges right after, B–F: 5–12 points below the teacher; ours, B–F: 1–7 points below; window A: 9.7 points above.
- **Also checked:** the A31 "person" prompt (110490) is not a measured failure: the detector finds a person in the box (IoU 0.88 for ours); it only looks wrong. It is not in the paper.
- **Verification:** compiles (texlive/2023), main paper still 8 pages; references on page 9.

## 2026-12-12 — W6: paper finished (compiles, 8 pages + references and appendix)

- **Compiles** with the SCC `texlive/2023` module (pdflatex + bibtex, no errors, no undefined references or citations): 20 pages, main paper exactly 8 pages, references from page 9, appendix from page 10. (The default TeX Live 2018 cannot build the template; earlier "static checks only" notes are superseded.)
- **To fit 8 pages:** moved the teacher algorithm, the teacher-windows schematic, the edit-region figure and the step-by-step window strip to the appendix; the main paper shows a one-row window comparison (`figures/windows_row.pdf`); main strip at 0.74 width; experiment floats defined at the start of Section 4; looser float fractions in the preamble; `\clearpage` before the references so every main figure precedes them; Algorithm 1 pinned with `[H]`.
- **New:** page-1 teaser (`figures/teaser.pdf`, hydrant final images, 6 methods); outlook sentence; AI-use statement (drafted from how the assistant was actually used; the author should confirm it against the ICCV 2027 policy); compute figures from scheduler records (training data for windows B–E: 12 jobs, 34.5 L40S GPU-hours; 12 networks: 5.0 GPU-hours, 14–50 min each); the window explanation now cites the traces and states it was not isolated; TDM reference completed from arXiv (Luo, Hu, Sun, Cai, Tang); no TODOs remain.
- **Corrections:** the appendix said data jobs took "about two hours" each; scheduler records show about three (34.5 h / 12).
- **Overleaf:** `iccv2027_draft.zip` rebuilt at the repo root.
- **Not done (deferred by the user):** Chen et al.'s exact update as a baseline.

## 2026-12-12 — W6: paper updated to the background-copy method, seams, all-window ablation, new figures

- **Branch:** `W6-paper-update` (from main `4eff7ca`).
- **Main method:** the full recipe with the background copied back (user decision 2026-12-11), in every window. Method section and Algorithm 2 now include the copy (`z <- u + M (z - u)` after the nudges one student step after the guidance point; window A: before step 3, windows B–F: before step 4; checked against the A32 traces).
- **Table 1 (`tables/main.tex`):** seam column; ours for windows A, D, F with and without the copy; baseline named "Student self-guidance" (was "Direct box guidance on the student").
- **Table 2 (`tables/ablation_all.tex`, label `tab:ablation`):** every window, two per block (A–B, C–D, E–F), in box ± interval, prompt match, realism, background kept, seam; bold / underline per column; shaded rows good on every measure (`colortbl`, colour `shadeblue` in the preamble). The A/D/F table is no longer included.
- **Paired test (new, `make_tables.paired_gain`):** ours + copy minus student self-guidance, objects in box on the same prompts and noise, bootstrap over prompts with seeds together (10,000 resamples): A +14.0 (12.1 to 15.9), **D +3.3 (1.3 to 5.3)**, F −0.2 (−2.2 to 1.8). Macros `\Ngain{A,D,F}{,lo,hi}`.
- **Figures:** generation strips (hydrant main and windows; polar-bear ablations) and `qual_cases.pdf` (window D, 10 test examples picked by fixed rules from per-image scores, with the window-D guided teacher column). Per-image scores: `notes/ablation-figures/qual_scores.py` (same measures as the tables; replicate 0; averages match the tables within one-seed noise).
- **Text:** abstract, introduction, main results, qualitative cases, ablation and conclusion rewritten around window D and the copy; every number from `tables/numbers.tex`.
- **Names (user):** agreed method names only ("student self-guidance", not "direct guidance").
- **Verification:** static checks only (cluster TeX Live too old to compile): all 37 number macros defined, every reference has a label, braces balance, every figure file exists.
- **Open:** teaser figure (placeholder), outlook sentence, AI-use statement, Chen et al.'s exact update as a baseline (deferred), compile in Overleaf.

## 2026-12-11 — A31/A32 traces complete; hydrant chosen for the main figure; merged

- **A32:** job 9221701 (bu-mlb) completed in 448 s; all 78 traced finals equal untraced runs (mean pixel difference 0.0). 9221556 (cs599bg) cancelled while queued (user: submit to both projects, keep whichever starts first).
- **Hydrant (558436), window D:** the unguided teacher and student draw the hydrant to the right of the box; the window-D teacher fills the box but loses most of the scene; direct student guidance gives a stretched hydrant; **learned push only leaves two objects** (a small hydrant in the box plus the original big one as a grey pillar); ours, with or without the background copy, has one hydrant in the box plus a building and fence from the prompt. The hydrant moves into the box between student steps 1 and 2.
- **Decisions (user):** the hydrant is the main-paper example. Window comparison: hydrant. Appendix example with every window-D ablation row: polar bear (541911), so the paper shows a second prompt. Both were hand-picked from the earlier deck examples; captions must say so. The A31 random draw is kept as supporting material; its person prompt is a failure example.
- **Verification:** full suite 552 OK (1 skipped) at `218053d`.
- **Next:** W6 paper unit: figures from these traces (PDF, two-column), paper text and tables updated to the background-copy main method, seams in Table 1, all-window Table 2; refresh the qualitative slides.

## 2026-12-11 — A31 traces done; A32 submitted (busier hand-picked prompts)

- **A31 job 9220844:** completed in 867 s; all 176 traced final images equal untraced runs (mean pixel difference 0.0). Frames in `results/A31-generation-strips` (876 MB, bu-mlb). Strip renderer `notes/ablation-figures/strips.py` (rows = methods, columns = first guess, after student steps 1–3 = teacher steps 6/11/16, final; target box drawn).
- **What the 8 random prompts show (window D finals):** ours fills the box well on refrigerator and bus; couch gets an extra couch; toilet a dark smear; sink and giraffe are hard to tell apart from the baselines; stop sign gets an odd shape; **person is a clear failure** (ours and push-only turn the person into a monster-like figure; candidate for the failure section).
- **User:** the random prompts are too simple; wants busier scenes like the deck's fire hydrant.
- **A32 (same branch, own output folder):** 558436 fire hydrant and 541911 polar bear, **hand-picked** (the figures must say so), × 39 methods: the 22 A31 methods plus every window-D ablation row not already traced (`trace.a32_ladder`, 17). Spec `experiments/A32-hydrant-strips/spec.md`; code `218053d`; tests `A32Tests`; full suite 552 OK (1 skipped). Job 9221556 (bu-mlb, about 10 min).
- **Next:** render hydrant and polar-bear strips (main window-D rows, window comparison, appendix ablations) for the user to choose; then figures for the paper and slides.

## 2026-12-11 — A31 registered and submitted: generation strips (window D, window comparison)

- **Branch:** `A31-generation-strips` (from main `8a2239a`). Visualisation only, no quantitative claim. Spec `c631950`, code `21afd8c`.
- **What:** traces of every in-between image for 8 test prompts drawn with a fixed seed (`trace.a31_rows`, seed 31): 15839 refrigerator, 44039 sink, 110490 person, 140943 bus, 142806 couch, 242465 stop sign, 449256 giraffe, 551636 toilet. 22 methods each: teacher and student unguided, direct student guidance, the guided teacher in windows A–F, window D learned push only, and our method in windows A–F with and without the background copy.
- **Code:** `trace.run31`, `window_arm`, `a31_rows`, `a31_hooked`; `teacher_trace` accepts an explicit arm; `run.py` unit `a31` (`a31-trace`). Tests `A31Tests` (row draw fixed, teacher windows equal the registered steps at 0.06 per step, all traced methods are registered generators).
- **Verification:** `scripts/e8_cpu_guard.py --cores 2 --tests`: 551 tests OK (1 skipped).
- **Job:** 9220844 (bu-mlb, 1 L40S, h_rt 3 h, about 1 h expected). Output `results/A31-generation-strips` (stored on bu-mlb, linked back).
- **Decisions (user):** window D for the main strip; the user picks the main and appendix examples by eye from the 8 fixed prompts; columns are the moments shared by teacher and student (noise, after student steps 1–3 = teacher steps 6/11/16, final) plus the student's push and nudge moments.
- **Next:** when the job ends, check `all_match`, render one strip per prompt for the user to choose from, then register the appendix trace (every window-D ablation row on the chosen prompt).

## 2026-12-11 — W5 merged as a draft checkpoint (paper not finished)

- **Status:** checkpoint merge of `W5-iccv-draft` so the next unit starts from one main; the paper is not finished. Further paper work goes on a new W branch.
- **Contents:** `paper/iccv2027/` (ICCV 2027 draft, non-anonymous; appendix in the main PDF; generated tables and figures), seam sources for push-only and early ladder rows in `make_tables.py`, push-only line in the prompt-match panel, `kid_pooled` E50 push-only store.
- **Merge conflicts resolved:** `kid_pooled.A24_METHODS` excludes E60, E61 and E50 stores (default A24 rows unchanged, 11); `STORES` count 137 (+ 12 E60, + 68 E61, + E50).
- **Not yet in the paper:** the main method switched to the background-copy version (user decision 2026-12-11), the seam column in Table 1, all-window Table 2, generation-strip figures (A31), Chen et al.'s exact update as a baseline (deferred), the AI-use statement (placeholder). Paper LaTeX is not compiled here (cluster TeX Live too old); static checks only.
- **Verification:** `scripts/e8_cpu_guard.py --cores 2 --tests`: 548 tests OK (1 skipped).
- **Next:** A31 generation-strip traces (window D), then a W unit to update the paper.

## 2026-12-11 — E61 done: ladders for windows B, C, E summarised; missing seams filled; ready to merge

- **Status:** complete. All 36 B/C/E slices finished (job outcomes in `JOB_LOG.md`); summaries for every window are in `results/E61-window-ladders/summary/{B,C,D,E}/` (seams, pooled realism, background kept).
- **Interrupted summary:** window C's background checks stopped at `winC_ladA_5c` when the desktop session ended; the incomplete folder was removed and `5c` to `7_6` were rerun, then window E's seams were computed. Script: session-local `finish_ce.sh` (same commands as `sum61w.sh`).
- **Missing seams filled (CPU only, no new images):** rows whose edit region was never saved could not be seam-measured.
  - Check: rows without nudges before the push mark their region at the guidance point before the push and before any nudge there, so they share one region. Verified on window D: `winD_ladA_3b/3c/4a/4b/4c` and `7_2a`..`7_4c` are byte-identical in `regions61.npz`.
  - `scripts/e61_seam_regions.py` writes `regions60.npz` (E60 push-only and push + nudges right after, windows B–E, from `winW_ladA_4a`) and `regions50.npz` (E50 window A push-only, from the A29 region of `combo_late_n2_e030_p075_rmask`); `scripts/e61_seams_missing.sh` runs the seam measure. 60 region files written; each row 3,013 images measured, 59 skipped (same as the ladders).
  - Outputs: `results/E60-shifted-window-students/summary/seams-{B,C,D,E}.json`, `results/E50-run-b-push-only/summary/seams.json`. Window A rows 4a and 6 and window F rows 2a and 3a use the existing `A29-all-seams/seams.json`.
  - Colour jump (push only / + nudges right after): A 5.2 / 5.7, B 6.3 / 6.5, C 2.4 / 2.5, D 1.1 / 1.3, E 0.3 / 0.5.
- **Headline (test set, 1,024 prompts × 3 seeds; in box % / prompt match / realism ×10⁻³ / background kept / colour jump), full method → with background copied back:**
  - A: 77.1 / 0.979 / 3.6 / 0.35 / 4.5 → 76.8 / 0.982 / 4.1 / 0.54 / 14.1
  - B: 70.6 / 0.978 / 5.7 / 0.50 / 7.6 → 70.1 / 0.977 / 6.6 / 0.69 / 11.3
  - C: 70.2 / 0.983 / 5.0 / 0.50 / 3.9 → 69.7 / 0.981 / 5.9 / 0.70 / 6.3
  - D: 66.1 / 0.987 / 4.0 / 0.51 / 2.4 → 66.0 / 0.986 / 4.8 / 0.72 / 3.9
  - E: 63.8 / 0.991 / 3.7 / 0.52 / 1.3 → 62.8 / 0.989 / 4.4 / 0.73 / 1.8
  - F: 63.4 / 0.993 / 3.6 / 0.53 / 1.1 → 62.6 / 0.991 / 4.2 / 0.73 / 1.1
  - Every row passes both quality limits (prompt ≥ 0.95, realism ≤ 6.848); B with the copy (6.6) is closest.
- **Unexpected / negative:**
  - Copying the background back recovers about 0.2 background kept in every window but leaves a strong seam in A and B; the seam cost shrinks steadily from A to F.
  - Row 5-iii (full nudges before and at the guidance point) places more objects than the full method in windows B–F (e.g. D 69.0 vs 66.1) at some cost in prompt match and realism. The full method was fixed before these runs; switching would mean choosing on the test set, so 5-iii is reported as an ablation finding.
  - In window F the full method with the copy (62.6) does not beat direct student guidance (62.8) on objects in box; its advantage there is background (0.73 vs 0.29) and prompt match.
- **Decisions (user):** our method in the main table is the full method with the background copied back, in every window, because the target use keeps the user's background; the version without the copy is reported next to it with its seam. Window D is the main window (chosen on the tuning prompts before the test run).
- **Storage:** E56, E57 and E60 moved to bu-mlb (file counts verified, linked back); cs599bg at 914 / 1,000 GB.
- **Verification:** summaries complete for all rows (the table script reports no missing cells); no code under `src/` changed in this step, so the test suite was not rerun (last full run 548 OK).
- **Next:** merge E61 and W5 into main; then A31 generation-strip figures (window D; 8 fixed-seed test prompts traced first, user picks examples).

## 2026-12-09 — E61: window E region files rebuilt (regions-only jobs)

- **Ladders done:** B, C and E finished; all 36 slices are complete.
  - Node failures: two `scc-513` jobs and one `scc-504` job had no visible GPU (`torch.cuda.is_available()` false). Their folders were moved aside and the jobs resubmitted on other nodes.
- **Problem:** 4 window E slices (r0 s3, r1 s1, r1 s3, r2 s1) have an empty `regions61.npz`, written while cs599bg was over quota. Images and other measures are intact; only the border seams need the regions.
- **Fix:**
  - New push part `e61r-W-K` rebuilds a slice's edit regions from its stored generations (`regions.run29`, no new images) into `results/E61-window-ladders/regions-fix/...`.
  - The rebuilt files are then copied over the empty ones.
  - Approval: `experiments/E61-window-ladders/regions-fix/`.
  - Test `E61RegionsFixTests`; full suite 548 OK (1 skipped).
- **Storage:** E56, E57 and E60 results moved to bu-mlb (copied, verified, linked back).

## 2026-12-09 — Disk quota: results moved to bu-mlb storage; E61 E/C/B resubmitted

- **Failure:**
  - `/projectnb/cs599bg` reached 1,044 / 1,000 GB (this user 372 GB; another member 447 GB).
  - 34 of the 35 failed E/C/B ladder jobs hit "Disk quota exceeded"; the other could not open its log file. Only `e61-E-1 r0` completed.
- **Storage move** (nothing deleted):
  - `results/E61-window-ladders`, `results/E52-sphere-runb-push` and `results/E53-sphere-runa-push` were copied to `/projectnb/bu-mlb/dbeeby/grmd-results/`. File counts were verified equal before the originals were removed.
  - Each is replaced by a symlink, so the code paths are unchanged.
  - cs599bg is now at 992 GB. New E61 images are written to bu-mlb, which has about 600 GB free.
- **Resubmitted:** 35 jobs (24 bu-mlb, 11 cs599bg), same commit `e8ece4f`. Failed logs are in the worktree's `runs/failed-quota/`.
- **Risk:** cs599bg has only about 8 GB of headroom; another member's writes could fill it again.

## 2026-12-09 — E61 window D ladder: summaries

- **Summaries** (`results/E61-window-ladders/summary/D/`): seams (`regions61.npz`), pooled realism, background kept, `table.json`.
- **Per row** (in box / CLIP ratio / pooled KID ×10⁻³ / background kept / colour jump / edge ratio):
  - `winD_ladA_3b`: 62.6% / 0.990 / 4.6 / 0.62 / 1.2 / 0.92
  - `winD_ladA_3c`: 66.0% / 0.988 / 5.4 / 0.63 / 1.3 / 0.94
  - `winD_ladA_4a`: 63.9% / 0.989 / 4.8 / 0.64 / 1.3 / 0.92
  - `winD_ladA_4b`: 63.8% / 0.987 / 4.5 / 0.61 / 1.2 / 0.89
  - `winD_ladA_4c`: 67.3% / 0.982 / 6.4 / 0.62 / 1.4 / 0.92
  - `winD_ladA_5a`: 64.3% / 0.989 / 4.0 / 0.52 / 2.4 / 0.86
  - `winD_ladA_5b`: 64.4% / 0.989 / 3.8 / 0.51 / 2.3 / 0.84
  - `winD_ladA_5c`: 69.0% / 0.983 / 4.7 / 0.46 / 3.0 / 0.79
  - `winD_ladA_6`: 66.1% / 0.987 / 4.0 / 0.51 / 2.4 / 0.85
  - `winD_ladA_7_2a`: 42.4% / 0.991 / 4.5 / 0.74 / 2.1 / 0.95
  - `winD_ladA_7_3c`: 65.0% / 0.986 / 5.4 / 0.72 / 2.4 / 0.96
  - `winD_ladA_7_4a`: 64.3% / 0.987 / 4.8 / 0.73 / 2.3 / 0.95
  - `winD_ladA_7_4c`: 67.4% / 0.980 / 6.4 / 0.72 / 2.5 / 0.94
  - `winD_ladA_7_5a`: 64.4% / 0.987 / 4.7 / 0.72 / 3.8 / 0.91
  - `winD_ladA_7_5c`: 67.5% / 0.982 / 5.7 / 0.72 / 5.1 / 0.88
  - `winD_ladA_7_6`: 66.0% / 0.986 / 4.8 / 0.72 / 3.9 / 0.90
  - `winD_ladA_7_3a`: 61.0% / 0.989 / 4.8 / 0.73 / 2.2 / 0.96
- **Full method (6) with 95% intervals:** in box 66.1 [63.8, 68.4], CLIP 0.987 ± 0.004, KID 4.0 [3.7, 4.6], background 0.51 [0.50, 0.52] (`notes/ablation-figures/cis.py`).
- **Reading:**
  - D's best row is 5-iii (full nudges before G and at G): 69.0, above its full method.
  - Keeping the background costs D no placement (66.1 → 66.0) and leaves a small seam (colour jump 3.9).
- **Deck:** the paper-style main and ablation slides now include window D.

## 2026-12-08 — E61: window D ladder done; ladders for E, C, B submitted

- **Window D:** 9167873–9167884 all completed, no traceback. 6 jobs ran under cs599bg (csgpu and l40s nodes), 6 under bu-mlb (ece and l40s nodes), 65–79 min each. Summaries running.
- **First objects-in-box numbers for D:** 3-i 61.6, 3-iii 66.0, 4-iii 67.3, 5-iii 69.0 (best), 6 66.1, 7·6 66.0. D sits between A and F on every row.
- **`kid_pooled`:** E61 rows added (A24 default unchanged; test updated).
- **Extension:** windows E, C, B, 36 jobs, alternating projects. IDs in `JOB_LOG.md`.

## 2026-12-08 — Merges, whole-image push dropped, E61 registered (window D full ladder)

- **Merged into `main`:**
  - `a5f2d30` E56-ablation-ladder (window A/F ladders, results);
  - `9a9df4f` E60-shifted-window-students.
  - Conflicts in run.py, pushnet.py, kid_pooled.py and the logs were resolved by keeping both sides. Full suite: 546 OK, 1 skipped.
- **E58 (whole-image push) dropped** at the user's request: 18 held jobs (9134299–9134316) deleted unrun. No result.
- **E61 (branch `E61-window-ladders`):** full ladder for window D, 17 new rows.
  - Code: `pusheval.LAD_SHARED`, `LAD_EXTRA`, `E61_METHODS`; `run.py` `e61-W-K`, regions `regions61.npz`. Test `E61Tests`.
  - Jobs split between projects cs599bg and bu-mlb (the user is a member of both; a dry-run qsub verified both).
## 2026-12-09 — W5: method rewritten around backward guidance; slide figures; simplified tables

- **Method:**
  - States Chen et al.'s backward guidance (squared energy, step σ_t²η∇E).
  - States our adaptation: unsquared energy, whose gradient direction is identical after normalisation, and an RMS-normalised step.
  - Adds Algorithm 1 (teacher window guidance) and Algorithm 2 (student with the learned push).
  - "G" is written out as "guidance point" everywhere.
- **Figures (vector PDF, deck style, `scripts/deck_figures.py`):**
  - box-guidance nudge (main deck slide 9);
  - edit region and learned push (slide 10);
  - teacher windows with tuning results;
  - student recipes;
  - level flows (appendix).
- **Tables:**
  - Table 1 has 9 rows, ± on objects in box only, and ties share the mark.
  - New main ablation: windows A, D and F side by side, each with objects in box, prompt match and realism.
  - The window D full ladder moved to the appendix.
- **New summaries:**
  - E50 (window A push only): pooled realism 3.12 ×10⁻³ and background kept, in `results/E50-run-b-push-only/summary/`.
  - `kid_pooled` gains that row (A24 default unchanged; test updated).
- **Not done:** the user chose the adapted nudge for now; running Chen et al.'s exact update as a teacher baseline is deferred.

## 2026-12-09 — W5 registered: ICCV 2027 paper draft

- **Branch:** `W5-iccv-draft`, from `main`. User asked to start the paper (target ICCV 2027; the call is not out yet).
- **Format:** ICCV 2025 rules: 8 pages plus references, double-blind, official kit. The kit is in `paper/iccv2027/`.
- **Framing agreed with the user:**
  - Main paper: windows A, D and F, plus a "when to guide" A–F analysis.
  - Detailed ablation ladder for window D in the main paper; the other ladders in the supplementary.
  - AI-use statement left as a placeholder; figures are placeholders except the window sweep.
- **All numbers generated:** `paper/iccv2027/scripts/make_tables.py` writes the tables, `numbers.tex` and `window_sweep.pdf` from `results/`.
- **Verification:** no local compile (SCC TeX Live lacks `silence`/`cleveref`; downloading a standalone engine was not permitted). Static checks passed: all cites in the bib, all refs labelled, number macros defined, braces and environments balanced.
- **Next:** the user compiles on Overleaf and reviews the framing; fill the TODOs; regenerate when the B/C/E ladders finish.

## 2026-12-08 — E60 results: students for shifted windows B–E (test set)

- **Jobs:** 9141116–9141187 (commit `3b5bd4c`), all completed, no traceback:
  - data: 12 shards × 1,024 prompts, about 2 h each;
  - 12 networks (all pass the E45 continue rule; the evaluation refuses a failing one);
  - 48 test jobs.
- **Summaries** (`results/E60-shifted-window-students/summary/`):
  - `kid_pooled --methods` (E60 rows added to `STORES`; the A24 default is unchanged);
  - `bg_paired` (students vs `tdm_plain`, teachers vs `original`);
  - `table.json`.
- **Per row** (in box / CLIP ratio / pooled KID ×10⁻³ / background kept):
  - `winB_runa_push_p075`: 66.0% / 0.981 / 6.2 / 0.59
  - `winB_runa_push_p075_nolate`: 46.2% / 0.984 / 6.5 / 0.60
  - `teacher_box_s2_6`: 71.2% / 0.931 / 8.8 / 0.35
  - `winC_runa_push_p075`: 65.4% / 0.987 / 5.8 / 0.61
  - `winC_runa_push_p075_nolate`: 47.3% / 0.989 / 5.6 / 0.63
  - `teacher_box_s3_7`: 73.4% / 0.948 / 5.9 / 0.38
  - `winD_runa_push_p075`: 61.6% / 0.990 / 4.8 / 0.64
  - `winD_runa_push_p075_nolate`: 42.0% / 0.994 / 4.6 / 0.66
  - `teacher_box_s4_8`: 72.0% / 0.966 / 3.8 / 0.42
  - `winE_runa_push_p075`: 58.2% / 0.994 / 4.0 / 0.67
  - `winE_runa_push_p075_nolate`: 39.9% / 0.997 / 3.7 / 0.69
  - `teacher_box_s5_9`: 70.1% / 0.975 / 2.5 / 0.46
- **Reading** (descriptive, as registered):
  - Student push + nudges falls steadily from B to E (66.0, 65.4, 61.6, 58.2), between window A (70.9) and window F (55.3).
  - Every B–E student is below its own teacher by 5–12 points; window A's student is above its teacher.
  - Later windows keep prompt match, realism and background better.
  - D's teacher on the test set: 72.0% in box, CLIP 0.966, KID 3.8 ×10⁻³ (passes both limits), consistent with the E59 tuning pick.
- **Deck:** ablation deck "Students for each window" slide filled.

## 2026-12-08 — Housekeeping: old result folders deleted (user-approved)

- **Deleted** (git-ignored runtime artifacts; summaries and numbers stay in this log and the experiment folders):
  - `results/E39-completeness-checks`, `E40-matched-latency-quality`, `E22-fresh-prompts-and-student-optimization`;
  - `results/E33-outcome-trained-push`, `E32-network-plus-m1`, `E34-softened-combination`.
- **Disk:** free space on `/projectnb` went from 21 GB to 58 GB.
- **Kept on purpose:**
  - `E14` and `E19`: every push job reads them at start-up;
  - E12 student checkpoints, E38 references, E31/E45/E60 networks, ladder stores E56/E57/E60;
  - E52/E53 spherical data: for later work, at the user's request;
  - M3 and E45 training data: for the held whole-image push.
- **Regenerating:** rerun the deleted units' jobs from their recorded commits. The E22-, E33- and E34-only run modes will fail until then.

## 2026-12-07 — E60 fix: first submission failed at start-up; resubmitted

- **What failed:** all 72 E60 jobs (9137473–9137545) exited within 3 s (no GPU work):
  - data and test jobs: `check_approval` compares the approval walltime with the base config (10,800 s); E60's approval said 43,200;
  - training jobs: the job script had no way to pass `--window`.
- **Fix:**
  - approval `walltime_seconds` set to 10,800;
  - new `run.soft_stop_for` gives the E60 data build its own config soft stop (42,600 s) under h_rt 24h, as E33 training already did;
  - `run_push_scc.sh` passes `PUSH_WINDOW`.
- **Tests:** `E60SubmitTests` runs the real approval check against the base config. Full suite: 541 OK (1 skipped).
- **Resubmitted:** same order (data, then D, E, C, B), no hold needed (E57 finished). Job IDs in `JOB_LOG.md`.

## 2026-12-07 — E60 registered: learned-push students for shifted windows B, C, D, E

- **Branch:** `E60-shifted-window-students`, from `main` `028ac45`. E59 was merged there as `028ac45`. E60 allocated.
- **Approval:** user, 2026-12-07: queue the new windows after the remaining old run-A jobs; build the data once; train B, C, D, E; learned-push results; order D, E, C, B.
- **Naming (user):** A = steps 1–5 (old run B), B = 2–6, C = 3–7, D = 4–8, E = 5–9, F = 6–10 (old run A).
- **Code:**
  - `pushdata`: `WINDOWS60`, `TO449`, `OUT60`, `window_targets` (one shared unguided teacher path, one guided branch per window), `example60`, and `build(make=)`;
  - `pushnet`: `load_examples(target=)` and `--unit e60 --window W`;
  - `pusheval`: `E60_MODELS`, `E60_METHODS`, the `winW_` prefix, and `runa_network` for the window net;
  - `run.py`: `e60-data-shard-K`, `e60-W-K`, roots `results/E60-shifted-window-students/W/...`.
- **Tests:** `E60Tests`. Full suite: 540 tests, OK (1 skipped).
- **Compute:** about 55 GPU-h (12 data, 12 training, 48 evaluation jobs). Holds and order are in the spec.

## 2026-12-07 — E59 result: teacher window steps 4–8 passes the rule

- **Job:** 9137116 (commit `1aacd5d`, 2,101 s), completed. Report `results/E59-shifted-teacher-windows/tune-B-replicate-0/replicate-report.json`.
- **E38 tuning set B, 256 rows, replicate 0** (in box / CLIP ratio / KID excess ×10⁻³): steps 1–5 67.2 / 0.899 / 11.2; 2–6 70.3 / 0.930 / 8.7; 3–7 75.8 / 0.947 / 6.2; **4–8 74.6 / 0.960 / 4.0**; 5–9 71.5 / 0.973 / 3.2; stored run-A teacher (6–10) 69.5 / 0.975 / 2.5.
- **Registered rule:** steps 4–8 is the only window ≥ 3 points above the run-A teacher that passes both limits (+5.1). A student for it needs its own unit and approval.
- **Naming (user, 2026-12-07):** windows lettered by start step: A = 1–5 (old run B), B = 2–6, C = 3–7, D = 4–8, E = 5–9, F = 6–10 (old run A). Recorded in the user's notes; code and decks keep the old names for now.
- **Queue:** E58 jobs (whole-image push training and its 12 evaluations) put on user hold (`qhold`) at the user's request.

## 2026-12-07 — E59 registered: teacher on shifted guidance windows

- **Branch:** `E59-shifted-teacher-windows`, from `main` (`ed0a7d2`). E59 allocated. E56–E58 jobs keep running on their own branch.
- **Approval:** user, "Can we run them quickly? 2 to 6, 3 to 7, 4 to 8, and 5 to 9 … before the other jobs".
- **What:** box-guidance teacher, one 0.06 nudge before each step of windows 2–6, 3–7, 4–8, 5–9 (+ run-B teacher), on E38 tuning set B, replicate 0. Decision rule in the spec (≥ +3 points over the run-A teacher and both quality limits).
- **Code:** `pusheval.E59_METHODS`, `box_window`, `run_teacher_runb_box(times=)`; `run.py` `e59-tune-B`. Test `E59Tests`.
- **Next:** 1 job, queued ahead of the pending ladder jobs.
## 2026-12-07 — E57 results: window F (old run A) ablation ladder, 18 rows

- **Jobs:** 9134287, 9134288 and resubmitted 9137547–9137556, all completed (no traceback). Commit `cda1510`. E38 test rows, 1,024 × 3.
- **Summaries:** `results/E57-ladder-run-a/summary/`, same commands as E56 (`push-aggregate --unit e57`, `seams` with `regions57.npz`, `kid_pooled`, `bg_paired`).
- **Per row** (in box / CLIP ratio / pooled KID ×10⁻³ / background kept / colour jump / edge ratio):
  - `ladA_2b`: 21.4% / 1.001 / 2.4 / 0.73 / 0.1 / 1.02
  - `ladA_3b`: 55.7% / 0.995 / 3.7 / 0.67 / -0.1 / 0.96
  - `ladA_3c`: 58.6% / 0.992 / 4.5 / 0.67 / 0.2 / 0.98
  - `ladA_4a`: 56.8% / 0.993 / 4.0 / 0.68 / 0.1 / 0.96
  - `ladA_4b`: 56.7% / 0.993 / 3.6 / 0.65 / -0.0 / 0.93
  - `ladA_4c`: 60.3% / 0.987 / 5.4 / 0.66 / 0.3 / 0.96
  - `ladA_5a`: 61.7% / 0.995 / 3.5 / 0.53 / 1.0 / 0.90
  - `ladA_5b`: 62.0% / 0.995 / 3.3 / 0.52 / 1.0 / 0.89
  - `ladA_5c`: 66.0% / 0.989 / 4.1 / 0.47 / 1.7 / 0.84
  - `ladA_6`: 63.4% / 0.993 / 3.6 / 0.53 / 1.1 / 0.89
  - `ladA_7_2a`: 39.2% / 0.996 / 3.6 / 0.79 / -0.1 / 0.99
  - `ladA_7_2b`: 21.1% / 1.000 / 2.6 / 0.85 / -0.1 / 1.01
  - `ladA_7_3c`: 58.9% / 0.991 / 4.6 / 0.76 / 0.1 / 0.99
  - `ladA_7_4a`: 57.6% / 0.992 / 4.0 / 0.77 / 0.0 / 0.97
  - `ladA_7_4c`: 60.4% / 0.986 / 5.4 / 0.75 / 0.2 / 0.97
  - `ladA_7_5a`: 60.8% / 0.993 / 4.0 / 0.74 / 1.0 / 0.94
  - `ladA_7_5c`: 65.8% / 0.987 / 5.0 / 0.73 / 2.0 / 0.91
  - `ladA_7_6`: 62.6% / 0.991 / 4.2 / 0.73 / 1.1 / 0.93
- **Reading:**
  - The full method (6) reaches 63.4%, vs 55.3% for push + 2 half nudges (3-i) and 62.8% for standard self-guidance.
  - Nudges before G help most (5-iii 66.0%).
  - Keeping the background (level 7) leaves no visible seam (colour jump ≤ 2) and raises background kept to about 0.73–0.85.
- **Not run by design:** self-guidance with the background kept for window F (the level-7 self-guidance row uses window A's region only).

## 2026-12-07 — E56 results: window A (old run B) ablation ladder, 18 rows

- **Jobs:** 9134275–9134286, all completed (no traceback). Commit `cda1510`. Test set: E38 rows, 1,024 prompts × 3 replicates.
- **Summaries** (`results/E56-ladder-run-b/summary/`, CPU, 4 cores):
  - `push-aggregate --unit e56`: `decision.json`. Each row's own numbers are under `teacher_matched`; `method` is the fixed comparison row (the full method).
  - `seams --store … --regions regions56.npz`;
  - `kid_pooled --methods` (1,000 resamples);
  - `bg_paired --extra-own tdm_plain`, one per row.
- **Per row** (in box / CLIP ratio / pooled KID ×10⁻³ / background kept / colour jump / edge ratio):
  - `ladB_2b`: 34.6% / 1.001 / 2.3 / 0.49 / 1.3 / 0.95
  - `ladB_3a`: 70.9% / 0.986 / 3.4 / 0.42 / 5.7 / 0.78
  - `ladB_3b`: 71.5% / 0.985 / 3.5 / 0.40 / 5.0 / 0.73
  - `ladB_3c`: 72.7% / 0.980 / 4.1 / 0.41 / 6.3 / 0.73
  - `ladB_4b`: 74.8% / 0.981 / 3.2 / 0.39 / 4.9 / 0.70
  - `ladB_4c`: 74.4% / 0.972 / 4.6 / 0.40 / 6.3 / 0.71
  - `ladB_5a`: 74.5% / 0.983 / 3.5 / 0.35 / 4.5 / 0.60
  - `ladB_5b`: 75.5% / 0.978 / 3.8 / 0.33 / 3.8 / 0.55
  - `ladB_5c`: 75.3% / 0.964 / 5.0 / 0.31 / 4.1 / 0.44
  - `ladB_7_self`: 61.1% / 0.989 / 3.6 / 0.57 / 7.9 / 0.86
  - `ladB_7_2a`: 59.9% / 0.993 / 3.2 / 0.54 / 9.0 / 0.95
  - `ladB_7_2b`: 34.6% / 1.001 / 2.4 / 0.62 / 0.4 / 1.00
  - `ladB_7_3a`: 71.5% / 0.986 / 3.4 / 0.53 / 10.9 / 0.92
  - `ladB_7_3c`: 72.5% / 0.982 / 4.2 / 0.52 / 12.4 / 0.89
  - `ladB_7_4a`: 73.9% / 0.984 / 3.5 / 0.52 / 11.1 / 0.90
  - `ladB_7_4c`: 75.3% / 0.975 / 4.8 / 0.51 / 12.5 / 0.86
  - `ladB_7_5a`: 73.4% / 0.984 / 3.8 / 0.54 / 13.8 / 0.87
  - `ladB_7_5c`: 73.7% / 0.979 / 5.3 / 0.55 / 16.7 / 0.81
- **Naming:** the decks call these window A rows; old "3a" etc. are shown as 3-i etc.
- **Next:** E57 (window F) summaries when its jobs finish; E60 data build follows E57.

## 2026-12-07 — E56/E57/E58 registered: every missing ablation-ladder row

- **Branch:** `E56-ablation-ladder`, from `main` (`ed0a7d2`, after merging E54 and E55). E56, E57 and E58 allocated together (one request, one ladder).
- **Approval:** user, "Queue runs for everything that is missing."
- **Units:**
  - E56: 18 run-B rows (levels 2–5 and level 7, one background copy before step 3);
  - E57: 18 run-A rows (levels 2–6 and level 7, one copy before step 4);
  - E58: whole-image push networks (6 training jobs, region = whole image) and row 2c for both runs.
- **Code:** `pusheval.E56_ROWS/E57_ROWS/E58_METHODS`; `run_runa_student(pre, g, after, push_scale, copy_at)` (defaults reproduce E46/E47); `run_whole_push`; `pushnet.whole_image` and `--unit e58`; `run.py` e56/e57/e58 parts, in-job regions (`regions56/57.npz`) and `push-aggregate`; `seams --store/--regions`; `kid_pooled` stores.
- **Tests:** `E56E58LadderTests` (E46 recipe unchanged by the defaults; ladder options; one copy before step 4 with a rebuilt plain path; names, parts, dispatch; whole-image data). Full suite under the two-core guard: 540 tests OK (1 skipped).
- **Next:** submit 12 + 12 + 6 + 12 jobs; CPU summaries; refill the ablation results tables.

## 2026-12-06 — E55 result: fewer background copies do not remove the run-B seam

- **Jobs:** 9130882–9130895 (commit `9303e3a`), all `replicate_completed`. Summaries in `results/E55-copy-schedule-check/summary/` (decision, background kept, pooled realism, seams).
- **Seams note:** `seams --e55` first looked up the wrong key; fixed to the A25 run-B region (`regions.npz` key `MB`, the region these methods mark), which is what the reported seams used. `push-aggregate` now accepts `--unit e55`.
- **Test set, run-B full method, background copied from the plain student:**

| Copies before step | In box | CLIP | Realism gap ×10⁻³ | Background kept | Colour jump | Edge ratio |
|---|---|---|---|---|---|---|
| none (the method) | 77% | 0.978 | – | – | 4.5 | 0.59 |
| 2, 3, 4 (E48) | 75.3% | 0.979 | 3.95 | 0.68 | 15.4 | 0.91 |
| 2, 3 | 75.1% | 0.983 | 3.83 | 0.55 | 14.3 | 0.90 |
| 3 only | 76.8% | 0.982 | 4.12 | 0.54 | 14.1 | 0.86 |

- **Reading:** the seam comes from copying at all (≈14 with one copy vs 4.5 without), not from the missing blend step; dropping copies only lowers background kept. One copy is as good as two on every measure.
- **Decision (assistant's recommendation to the user):** level-7 rule = one copy, one step after G (run B before step 3, run A before step 4, self-guidance before step 3).

## 2026-12-06 — E55 registered: background-copy schedule check (run B)

- **Branch:** `E55-copy-schedule-check`, from `main` (`b40e055`). E55 allocated. E54 (background-kept teachers) stays on its own branch until its results are recorded.
- **Approval:** user, "Yes, run the copy schedule check, then we'll redraw level 7."
- **Why:** the run-B background-kept student copies the plain background back before steps 2, 3 and 4, and its border colour jump is 15.4 vs 4.5 without copies (A29). Copies before step 4 leave no step to blend.
- **Methods:** `combo_full_n2_e030_p075_rboth` (copies before steps 2 and 3) and `combo_full_n2_e030_p075_rboth_c449` (before step 3 only); compared with the stored E48 `…_rboth_a224` (before 2, 3, 4).
- **Code:** `pusheval.E55_COPY/E55_METHODS`, `_run_combo(copy_at=)`; `run.py` `e55-K` parts and `push-aggregate --unit e55`; `seams --e55` (A29 method region); `kid_pooled` stores (A24 default rows unchanged).
- **Tests:** `E55Tests`, updated A24 store-count test; test_push, test_kid_pooled, test_seams, test_trace: 81 passed; full suite under the two-core guard: 530 tests OK (1 skipped).
- **Next:** 12 jobs, then CPU summaries; the user picks the level-7 copy rule.
## 2026-12-06 — E54 result: background-kept plain teachers and the run-A matched teacher

- **Jobs:** 9122719–9122730 (commit `f731252`), all `replicate_completed`; regions saved (`regions54.npz`).
- **Summaries** (`results/E54-background-kept-teachers/summary/`): `aggregate_push("e54")` (decide41 per method), background kept vs the unguided teacher, `seams --e54`, pooled realism (`kid_pooled --methods`, 1,000 resamples).
- **Test set (1,024 × 3).** In box / CLIP / realism gap ×10⁻³ / background kept / colour jump / edge ratio / seconds:

| Teacher | In box | CLIP | Realism | Bg kept | Colour jump | Edge ratio | s |
|---|---|---|---|---|---|---|---|
| Box guidance, run A, background kept | 63.7% | 0.994 | 0.59 | 0.79 | 0.3 | 1.00 | 1.93 |
| Box guidance, run B, background kept | 68.0% | 0.980 | 2.25 | 0.69 | 12.1 | 0.92 | 1.92 |
| Spherical steps 6–10, background kept | 71.8% | 0.983 | 2.21 | 0.77 | 0.7 | 0.97 | 1.88 |
| Spherical steps 1–5, background kept | 65.1% | 0.988 | 1.21 | 0.71 | 9.2 | 0.95 | 1.88 |
| Run-A matched, whole-image nudges | 63.8% | 0.991 | 1.03 | 0.55 | 1.6 | 0.84 | 1.36 |

- **Reading:** keeping the background brings every plain-guided teacher inside both quality limits (the run-B box teacher goes from CLIP 0.904 / realism 12.3 to 0.980 / 2.25) at a small placement cost for run A (66.0 → 63.7) and a gain for run B (67.1 → 68.0). The run-B teachers keep a strong border seam (12.1, 9.2) even with 4 free blending steps, the same pattern as the run-B students.
- **Fix:** `push-aggregate` now accepts `--unit e54`.
- **Next:** merge.

## 2026-12-06 — E54 registered: background-kept plain teachers and the run-A matched teacher (whole image)

- **Branch:** `E54-background-kept-teachers`, from `main` (`b40e055`). E54 allocated.
- **Approval:** user, "yes go ahead, run them. also save these two tables somewhere in notes". The ablation grid (✓ / to be added / not recommended) is in the user's git-ignored `notes/ablation-grid.md`.
- **Rows added** (spec in `experiments/E54-background-kept-teachers/spec.md`):
  - background kept for the 4 plain-guided teachers: box guidance run A and run B, spherical steps 6–10 and steps 1–5;
  - the run-A matched teacher with its steps 6–10 nudges on the whole image.
- **Decision recorded:** the run-B region comes from an unguided look-ahead to step 6, and the copy applies from step 1 (E43 rule). This replaces the step-6-onward copy floated in discussion, so the new row differs from the existing matched, fenced, background-kept row only in the guidance.
- **Code:**
  - `pusheval`: `E54_ANCHOR`, `E54_METHODS`, `region_at`, `run_teacher_plain_anchor`; `run_teacher_runa(fence=False)`;
  - `run.py`: `e54-K` parts; the same job saves each method's region (`regions54.npz`, via `regions.run29(methods=, name=)`); `push-aggregate --unit e54`;
  - `kid_pooled --methods` (the A24 default rows are unchanged); `seams --e54`.
- **Tests:** `E54Tests` (with the copy off, output equals `sample_path` and `run_teacher_sphere` exactly; a full region changes nothing; an empty region gives the unguided teacher; region levels 674 and 449; dispatch). Full suite under the two-core guard: 533 tests, 1 skipped, all OK after updating the A24 store-count test.
- **Next:** 12 jobs (4 shards × 3 replicates), then CPU summaries, then table rows.

## 2026-12-06 — DOC10: graphify section in AGENTS.md; graphify-out ignored

- **Branch:** `DOC10-agents-graphify` (from `main`).
- **What:**
  - commits the user's own `AGENTS.md` addition (the "graphify" section: query the graph before searching code, `graphify update .` after code changes);
  - adds `graphify-out/` to `.gitignore` at the user's request, so the generated graph stays local.
- **Kept as its own branch at the user's request:** `M4-sd15-transfer-backend`.
- **Verification:** documentation and ignore rules only, so no code changed and no tests were needed.

## 2026-12-06 — Housekeeping: spherical-constraint work merged, worktrees cleaned

- **Merged into `main`:**
  - `ed2ce91` E51-sphere-guided-teacher (E51 tuning/test teacher, E52/E53 data, networks and students, seam additions);
  - `9e51ca0` A30-sphere-animation-traces.
  - Both merged without conflicts.
- **Full suite** (`scripts/e8_cpu_guard.py --cores 2 --tests`, `.venv`): 528 tests OK, 1 skipped.
- **Logs:** 68 job logs from the E51/E52/A30 execution worktrees were copied to `runs/scc-logs/`, with counts verified.
- **Worktrees:** 6 removed (4 execution, 2 branch-edit). The shared folders were checked intact afterwards.
- **Results index:** `scripts/results_index.py` gains E52/E53/A30 and names families as in the deck; `docs/RESULTS_INDEX.md` has 50 rows.
- **Deck v38 renames** (no new numbers):
  - box-guidance results and generation slides now say "training-free layout control" (Chen et al., 2024);
  - spherical slides say "spherical Gaussian constraint".
- **Still open (user):**
  - loose files in the project root;
  - branches `M4-sd15-transfer-backend` and `W4-m1-results-writeup`;
  - the main checkout itself is on `E50-run-b-push-only` with the user's uncommitted edits, so it was not switched.

## 2026-12-05 — A30 result: spherical-teacher animations in the deck

- **Job:** 9114253 (commit `4a1642e`, 208 s) completed.
  - `all_match`: all 20 traced finals equal untraced runs.
  - All 20 finals also equal the stored test-set images (E51/E52/E53; difference 0.0).
- **GIFs:** `results/A30-sphere-animation-traces/gifs-tiny-{541911,558436}/`. Teacher GIFs label steps 6–10 (run A) or 1–5 (run B) "Step k, guided".
- **Deck v38:**
  - new slide 16 "Generation example 1: spherical Gaussian constraint" (polar bear);
  - new slide 19 "Generation example 2: spherical Gaussian constraint" (fire hydrant);
  - layout: teachers row (run A and run B windows), run-A row (3 students), run-B row (5 students), each slide after its example's student slide.
  - GIFs were inserted via a temporarily link-shared Drive folder, which was trashed straight after.

## 2026-12-05 — A30 spherical-teacher animation traces (registered) and deck renames

- **Branch:** `A30-sphere-animation-traces` (from `E51-sphere-guided-teacher`).
- **What:** traces 10 methods (2 spherical teachers, 3 run-A-recipe and 5 run-B-recipe students) on the polar bear and the fire hydrant. Spec: `experiments/A30-sphere-animation-traces/spec.md`.
- **Code:** `run_teacher_sphere` emits frames (generation unchanged; tested); `trace.A30_ROWS`/`A30_METHODS`; part `a30-trace`. The GIF maker labels "sphere" frames "Step k, guided".
- **Deck v38:** slides 19/21 retitled "Main results: run A/run B, spherical Gaussian constraint"; the teacher rows read "Teacher with spherical Gaussian constraint guidance (run A/B, steps …)".

## 2026-12-05 — E52/E53 results: students trained on the spherical teachers

- **Jobs:** all 54 completed (commit `3d4f249`): 24 data, 6 training, 24 test-set student jobs.
- **Fit check:** all six networks pass the continue rule.
  - E52 held-out cosine 0.655–0.659 vs scalar 0.440;
  - E53 0.598–0.601 vs 0.154.
- **Test set:** 1,024 × 3. In box / CLIP / realism gap ×10⁻³ (pooled) / background kept / border colour jump / edge ratio / seconds:

| Student | In box | CLIP | Realism gap | Background kept | Colour jump | Edge ratio | Seconds |
|---|---|---|---|---|---|---|---|
| **Spherical steps 6–10 (run-A recipe, E53)** | | | | | | | |
| + nudges | 66.4% | 0.987 | 5.69 | 0.64 | 0.79 | 0.915 | 0.39 |
| background kept | 66.7% | 0.986 | 5.58 | 0.74 | 0.84 | 0.963 | 0.40 |
| push only | 50.3% | 0.992 | 5.08 | 0.66 | 0.71 | 0.920 | 0.26 |
| **Spherical steps 1–5 (run-B recipe, E52)** | | | | | | | |
| + nudges | 74.0% | 0.984 | 2.91 | 0.36 | 3.65 | 0.623 | 0.65 |
| background kept | 72.6% | 0.985 | 3.13 | 0.68 | 13.52 | 0.924 | 0.71 |
| no later nudges | 61.4% | 0.993 | 2.73 | 0.37 | 3.06 | 0.672 | 0.41 |
| no early nudges | 70.2% | 0.990 | 2.69 | 0.43 | 4.73 | 0.824 | 0.53 |
| push only | 54.6% | 0.998 | 2.44 | 0.46 | 3.72 | 0.894 | 0.29 |

- **Method notes:**
  - Pooled realism uses the A24 method; it reproduces the box run-B background-kept student at 3.95.
  - Seams use the box students' regions (identical, because the region is marked before the push); `seams.SPHERE_SEAMS`.
- **Files:** summaries in `results/E52-sphere-runb-push/summary/` and `results/E53-sphere-runa-push/summary/`.
- **Deck v38:** new slides 19 ("Main results: spherical teacher, steps 6–10") and 21 ("… steps 1–5"), each placed after the matching box-guidance table.
- **Reading:**
  - Steps 6–10: about +11 points in box over the box-guided run-A students, at a higher realism gap (5.1–5.7 vs 3.6–3.9).
  - Steps 1–5: 3–4 points below the box-guided run-B students, with a lower realism gap (2.4–3.1 vs 3.6–4.0).

## 2026-12-05 — E52/E53 registered: push networks on the two spherical teachers

- **Approval:** user, "do both, thats fine. queue all jobs, similar to what we did for the other method. no need to do animation jobs now".
- **Units:**
  - `experiments/E52-sphere-runb-push` (steps 1–5, gr 0.05; first-stage target at 674);
  - `experiments/E53-sphere-runa-push` (steps 6–10, gr 0.10; E45-style target at 449 from the plain student's step-1 state).
  - Both use the E45 data recipe (12,288 prompts × 1 noise × 2 boxes, 12 shards), `big` × 3 seeds, and the E45 continue rule.
- **Code:**
  - `PushDataBackend.sphere_advance`; `teacher_pair` uses it when `sphere_gr` is set;
  - `pusheval`: E52/E53 models, `sphere_network` (continue rule enforced), `sphb_`/`spha_` method prefixes that reuse the run-B/run-A student recipes with the new networks;
  - `run.py`: data and matched parts for e52/e53; `pushnet --unit e52/e53`.
- **Tests:** E52E53Tests added. Full suite (`.venv`): 526 tests OK, 1 skipped.
- **Next:** submit 2 × (12 data → 3 training → 12 evaluation) jobs, chained with holds.

## 2026-12-05 — E51 stage 1b result: spherical teachers on the test set

- **Jobs:** 9104827–9104838 (commit `a1a655c`), all completed.
- **Rows:** E38 test rows, 1,024 × 3 seeds.
- **CPU summaries** in `results/E51-sphere-guided-teacher/summary/`:
  - pooled realism (A24 method, 1,000 resamples; it reproduces the run-B box teacher at 12.27 vs the table's 12.3);
  - per-image background kept vs the unguided teacher (A19/A20 method).

| Teacher | In box | Prompt match | Realism gap (×10⁻³, 95% CI) | Background kept | Seconds |
|---|---|---|---|---|---|
| Box, run A (stored) | 66.0% | 0.983 | 1.8 | 0.51 | 1.27 |
| Spherical, steps 6–10, gr 0.10 | 73.6% | 0.947 | 5.89 (5.37–6.78) | 0.48 | 1.18 |
| Box, run B (stored) | 67.1% | 0.904 | 12.3 | 0.33 | 1.23 |
| Spherical, steps 1–5, gr 0.05 | 66.5% | 0.939 | 7.18 (6.74–7.98) | 0.36 | 1.17 |

- **Limits** (prompt match ≥ 0.95, realism gap ≤ 6.85):
  - spherical steps 6–10 misses prompt match only, by 0.003;
  - spherical steps 1–5 misses both, narrowly.
- **Next:** the user decides whether to build training data for either (stage 2, about 50–70 GPU-h for both, half for one).

## 2026-12-05 — E51 stage 1b registered (user override)

- **Decision:** the user chose to continue with a spherical teacher in each run's window, despite the no-go: steps 6–10 at gr 0.10 (`teacher_dsg_w1_g010`) and steps 1–5 at gr 0.05 (`teacher_dsg_w0_g005`). Both were picked from tuning rows only. Spec amendment added.
- **Code:** `pusheval.E51_TEST`; `run.py` adds the `e51-K` matched parts on the E38 test rows. Test `E51StageBTests` added.
- **Tests:** test_push, test_trace and test_seams OK.
- **Next:** 12 jobs, then CPU pooled realism and background kept, then the user decides on stage 2.

## 2026-12-05 — E51 stage 1a result: no-go by the registered rule (close call)

- **Job:** 9103601 (commit `d009af1`, 3,648 s) completed. Report: `results/E51-sphere-guided-teacher/tune-B-replicate-0/replicate-report.json`.
- **Rows:** E38 tuning set B, 256 rows, replicate 0.
- **Limits:** CLIP ratio ≥ 0.95 and KID excess ≤ 0.00685.

| Setting | In box | CLIP ratio | KID excess | Passes limits |
|---|---|---|---|---|
| Run-A box teacher (reference) | 69.5% | 0.976 | 0.0025 | yes |
| Run-B box teacher | 67.2% | 0.899 | 0.0112 | no |
| Steps 1–5, gr 0.05 | 66.8% | 0.940 | 0.0064 | no |
| Steps 1–5, gr 0.10 | 52.3% | 0.820 | 0.0253 | no |
| Steps 1–5, gr 0.20 | 11.3% | 0.680 | 0.0738 | no |
| Steps 6–10, gr 0.05 | 61.7% | 0.996 | 0.0009 | yes |
| Steps 6–10, gr 0.10 | 77.0% | 0.942 | 0.0061 | no (CLIP only) |
| Steps 6–10, gr 0.20 | 69.1% | 0.830 | 0.0321 | no |
| Steps 1–10, gr 0.05 | 82.0% | 0.912 | 0.0095 | no |
| Steps 1–10, gr 0.10 | 75.4% | 0.821 | 0.0214 | no |
| Steps 1–10, gr 0.20 | 33.6% | 0.710 | 0.0606 | no |

- **Selection rule:** picks steps 6–10, gr 0.05 (61.7%, the only passing setting). That is below run A (69.5%), so **no-go**: stage 1b is not run. Recorded as a negative result.
- **Close call:** steps 6–10 at gr 0.10 places 77.0% with KID within the limit, but CLIP 0.942 misses 0.95 by 0.008. With 256 rows the CLIP ratio has sampling noise.
- **Possible follow-up:** any intermediate strength (e.g. gr 0.07) would be a new setting. It needs a spec amendment first, still on tuning rows only, with the same rule. Not done; the user decides.

## 2026-12-05 — E51 spherical-constraint teacher (spec only)

- **Branch:** `E51-sphere-guided-teacher` (from `A29-all-seams`; stacked because the user deferred merging).
- **What:** the spec registers stage 1a: a 9-setting tuning grid on E38 tuning set B, with fixed selection and go/no-go rules. Stages 1b and 2 run only if the rules say go; stage 2 gets its own spec.
- **Approval:** the user approved the spec ("Go ahead").
- **Code:**
  - `PushEvalBackend.run_teacher_sphere`: 20-step classifier-free-guidance teacher; at the window steps the re-noise uses `wall.dsg_renoise`; gr = 0 is exactly unguided.
  - `pusheval.SPHERE_WINDOWS`, `sphere_params`, `E51_METHODS` (9 grid settings plus the run-B box teacher).
  - `run.py`: part `e51-tune-B` (E38 tuning set B; teacher store E35 confirm-replicate-0, whose `original_guided` is the run-A arm: nudges at 674…494, checked).
- **Tests:** E51Tests (zero rate is unguided; renoise stays on the sphere; names) plus test_push, test_trace and test_seams: OK.
## 2026-12-05 — Housekeeping: job logs archived, worktrees cleaned, results index

- **Job logs:** 192 SCC logs were copied from the worktrees to `runs/scc-logs/<worktree>/` (git-ignored), with counts verified.
- **Worktrees:** 26 finished worktrees were removed. Kept: `E51-branch`, `E51-execution-*` and `main-merge`.
- **Results index:** new `scripts/results_index.py` writes `docs/RESULTS_INDEX.md`, one row per `results/` folder with purpose, teacher guidance family, status and report.
- **Housekeeping record:** `docs/HOUSEKEEPING.md`.
- **Still open:** the user's loose files and the M4/W4 branches.

## 2026-12-05 — Housekeeping: main brought up to date; missing records filled

- **Merged into `main`** (worktree `.worktrees/main-merge`):
  - `66ae677` E45-run-a-push;
  - `bf7f821` A24-pooled-realism;
  - `dc7ca16` A29-all-seams, which contains A23, A25, A27, A28 and E46–E50.
  - Conflicts were resolved by keeping both sides: `PUSH_UNITS` (e43–e48 entries), `UPDATES.md` and `JOB_LOG.md`.
- **Full suite** (`scripts/e8_cpu_guard.py --cores 2 --tests`, `.venv`): 519 tests, OK (1 skipped).
  - The same run under `.venv-t2i` has 31 import errors (matplotlib/skimage missing in that environment), unrelated to the merge.
- **JOB_LOG:** 85 rows that still said "pending" were filled from their job logs: 82 matched "replicate_completed", and 3 E45 training jobs were confirmed by the saved models `big_all_s0–s2`.
- **Final test-set results not recorded before** (1,024 prompts × 3 seeds; per-shard means; pooled realism in A24/A29 reports):
  - **E46/E47, run A:**
    - student + nudges: 55.3% in box, CLIP 0.995;
    - background kept: 55.0%, 0.994;
    - learned push only: 39.4%, 0.998;
    - teacher matched fenced: 60.6%, 0.995;
    - teacher matched fenced background kept: 62.6%, 0.995.
  - **E48, run B:**
    - box teacher: 67.1%, 0.904;
    - student background kept: 75.3%, 0.979;
    - no early nudges: 73.0%, 0.984.
  - **E49, run B background kept:**
    - no674: 67.1%, realism gap 3.75, background kept 0.68;
    - no449: 72.8%, 3.93, 0.68;
    - nolate: 61.9%, 3.66, 0.68.
  - **E50, run B learned push only:** 58.6%, CLIP 0.994, realism gap 3.12, background kept 0.44.
- **Not merged:** `E51-sphere-guided-teacher` (in progress), `M4-sd15-transfer-backend` and `W4-m1-results-writeup` (user to decide).

## 2026-12-04 — A29 border seams for all edit-region rows (registered)

- **Branch:** `A29-all-seams`, which is A28 with `A25-edit-region-seams` merged in (conflicts in run.py, test_push.py and JOB_LOG resolved by keeping both sides).
- **What:**
  - `regions.region_of` captures each method's own region from its first "region" frame and stops generation there;
  - `regions.run29` covers 9 methods per row (2 of them reproduce A25 as a check);
  - `run.py` adds the `a29-K` parts.
- **Seam results so far (A25 stage 2, 3,072 images):**
  - run B student + nudges: colour step 4.50, edge ratio 0.588;
  - run B background kept: 15.38, 0.909;
  - run A student + nudges: 0.03, 0.973;
  - run A background kept: −0.09, 0.996.
  These are now in the deck tables.
- **Tests:** A29Tests and A25Tests OK; the merged suite (test_trace, test_push, test_seams) gave 65 OK.
- **Jobs:** pilot 9091982 plus 9092115–9092125 (commit `b65e811`, about 15.5 min each), all completed. The pilot reproduced the A25 MB and MA regions exactly (max difference 0).
- **Stage 2:** `results/A29-all-seams/seams.json` (students) and `seams-teachers.json`.
  - Teachers are compared with the unguided teacher (`seams.plain_teacher`). The first pass compared them with the plain student, which mixes in the teacher-vs-student detail difference, so that pass is not used for teachers.
- **Colour step / edge ratio (mean; 95% intervals in the json):**
  - **Run B:**
    - teacher fenced: 3.28 / 0.549;
    - teacher background kept: 6.90 / 0.938;
    - student no later nudges: 4.05 / 0.635;
    - student no early nudges: 5.79 / 0.768.
  - **Run A:**
    - teacher fenced: 0.53 / 1.026;
    - teacher background kept: −0.05 / 1.010;
    - student push only: −0.05 / 0.975.
  - The A25 rows are unchanged.
- **Deck tables:** border columns filled for every edit-region row; "n/a" for teacher box guidance and self-guidance; the unguided teacher and unguided student are the references.

## 2026-12-04 — A28 hydrant teacher and baseline traces (registered)

- **Branch:** `A28-hydrant-full-trace` (from A27).
- **What:** a trace-only unit, 1 job, about 15 min, requested by the user. It records the 9 teacher and baseline generations for the hydrant prompt, so the deck can show "Generation example 2" (teachers and students) like the polar bear.
- **Code:**
  - `trace.run` takes a method list and gains `teacher_runb_box` (arm window-0-0.30);
  - `trace.run28` merges A16- and A23-style traces;
  - `run.py` adds the `a28-trace` part.
- **Tests:** test_trace and test_push give 62 OK.
- **Job:** 9091922 (commit `26b9a8f`, 162 s) completed. `all_match`; all 9 finals equal the stored test-set images (difference 0.0).
- **Deck v38:**
  - slides 14–15 are "Generation example 1: Teachers/Students" (polar bear);
  - slides 16–17 are "Generation example 2: Teachers/Students" (fire hydrant, A27 + A28 GIFs).
  - The earlier single hydrant slide was removed.
  - GIFs were inserted via a temporarily link-shared Drive folder, which was trashed straight after.
- **Next:** housekeeping (record and merge the E45–E50/A23–A28 stack) when the user asks.

## 2026-12-04 — A27 run-A failure animation (registered, job pending)

- **Branch:** `A27-run-a-failure-trace` (from `E50-run-b-push-only`).
- **What:** a trace-only unit, 1 job, about 10 min, approved by the user ("yes"). It records generation frames for the fire-hydrant prompt (558436) for 3 run-A and 5 run-B students. Spec: `experiments/A27-run-a-failure-trace/spec.md`.
- **Code:** `trace.A27_ROWS`/`A27_METHODS`; `run.py` adds the `a27-trace` part and its row selection. Test `A27Test` added.
- **Verification:** `tests.pixart.test_trace` and `tests.pixart.test_push` give 61 OK (2 cores).
- **Also on this date:**
  - **A25:** jobs 9082499/500/502/503/505/506/508/509 failed at start because approval listed replicate 0 only. Fixed on the A25 branch (`c263eae`) and resubmitted as 9090036–9090043.
  - **E49/E50 CPU summaries** (not yet recorded in their branches), run B:
    - no674: 67.1% in box, realism gap 3.75, background kept 0.68;
    - no449: 72.8%, 3.93, 0.68;
    - nolate: 61.9%, 3.66, 0.68;
    - push only: 58.6%, 3.12, 0.44.
- **Job:** 9090290 (commit `9aaaaba`, 1 L40S, 157 s) completed.
  - The run's own check passed (`all_match`): all 8 traced finals equal untraced runs (mean pixel difference 0.0).
  - The final frames also equal the stored test-set images (difference 0.0).
- **GIFs:** `results/A27-run-a-failure-trace/gifs-tiny/`. Deck v38 has a new slide 16, "Generation: a prompt where run A fails".
  - Inserted via a temporarily link-shared Drive folder, which was trashed straight after.
- **Next:** merge with the E45–E50/A23–A26 stack when those are recorded.

## 2026-12-03 — A23 animation traces registered and submitted

- **Branch:** `A23-animation-traces`, from E47 with the E48 code merged in. The user asked for animations of every method in the run-A and run-B tables.
- **Design:** an optional `_frame` hook in `_run_combo`, `run_runa_student`, `run_teacher_matched` and `run_teacher_runa`; it does nothing unless set. `trace.run23` records through the real generator and checks the result against an untraced run.
- **Verification:** the hooked-trace test, plus the existing push and trace tests. Full suite 507 OK, 1 skipped.
- **Job:** 9078766 (commit af2ed73).
- **Deck:** slides 12–13 already show "animation pending" for these methods. The GIFs replace them once the job finishes.

## 2026-12-02 — E48 run-B completion registered and submitted

- **Branch:** `E48-run-b-completion`, from `main`.
- **Methods:**
  - `teacher_runb_box` (arm `window-0-0.30` on the test rows);
  - `combo_full_n2_e030_p075_rboth_a224` (background kept, anchored before the 674, 449 and 224 steps; replaces the A22 tuning-row ‡ entry);
  - `combo_late_n2_e030_p075_rmask` (no early nudges).
- **Code:** `run_teacher_runb_box`, `_run_combo(anchor224=)`, `E48_METHODS`; `run.py` `push --part e48-K`.
- **Verification:** `E48Tests`; push and trace tests 53 OK.
- **Jobs:** 9076262–9076273 (commit c61a139), about 5 GPU-h.
## 2026-12-02 — E47 run-A student variants registered and submitted

- **Branch:** `E47-run-a-student-variants`, stacked on `E46-run-a-evaluation` because it reuses E46's `run_runa_student`. Spec at 3499b38.
- **Methods:**
  - `runa_push_p075_anchor`: the plain path's state is copied outside M before the 449 and 224 steps;
  - `runa_push_p075_nolate`: no half nudges at 449.
- **"No early nudges (run A)"** is the E46 method itself: the run-A student has no nudges before step 3.
- **Verification:** `E46Tests.test_runa_variants` (step order and anchoring arithmetic); push and trace tests 55 OK.
- **Jobs:** 9076168–9076179 (commit 76edd54), about 3 GPU-h.
- **Merge order:** E45 → E46 → E47.

## 2026-12-02 — E46 run-A evaluation registered and submitted

- **Branch:** `E46-run-a-evaluation`; spec at 43dfa0a, amended at 2c32522 (one job set) before any run.
- **Methods:**
  - `runa_push_p075`: plain steps 1–2, the E45 run-A push ×0.75 at 449, 2 fenced half nudges, steps 3–4;
  - `teacher_runa_fenced`: steps 6–10 nudges at 0.045 inside M (from an unguided look-ahead to 449), plus 2 fenced half nudges at 449;
  - `teacher_runa_anchored`: as above, with the background anchored to an unguided teacher run.
- **Precondition:** the E45 fit check passes for s0 and s1 (net cosine 0.59 against scalar reference 0.17). `runa_network` refuses a network that fails it.
- **Code:**
  - `backend.attention_map(..., t)`;
  - `pusheval.run_runa_student`, `run_teacher_runa`, `runa_network`, `E46_METHODS`;
  - `run.py` `push --part e46-K`.
- **Verification:** `E46Tests` (teacher nudge schedule, look-ahead region, forward counts with and without anchoring; student step order and fence; network rule; parts and roots). Full suite 503 OK, 1 skipped.
- **Jobs:** 9075862–9075874 (12 jobs; commit 4edf56d), held on E45 training job 9072544. About 10 GPU-h.

## 2026-12-03 — A24 complete: pooled realism gap for every † row

- **Branch:** `A24-pooled-realism`. `kid_pooled` uses the `kid_ci` point and interval method on the stored features. CPU, 41 min. The report is at `experiments/A24-pooled-realism/final-report/report.json`.
- **Validation:** the E38 `kid-ci` points for plain student, self-guidance, run-B method and run-A box teacher were reproduced exactly (gaps ≤ 2e-15).
- **Pooled realism gap (×10⁻³):**
  - teacher_fenced 4.14; teacher_anchored 1.56; no later nudges (B) 3.33;
  - run-A fenced teacher 0.54; run-A anchored teacher 0.44;
  - run-A student 3.85; run-A anchored 3.88; run-A no later 3.57;
  - run-B box teacher 12.27; run-B anchored student 3.95; run-B no early 3.36.
- **Consequence:** the deck tables no longer need †. All realism values are now on one basis.

## 2026-12-02 — E45 run-A push registered; data and training submitted

- **Branch:** `E45-run-a-push`; spec at a5c7558. The user wants one consistent teacher: the student's push is learned from run A, the table's guided teacher (`window-1-0.30`, steps 6–10), instead of window 0.
- **Design:**
  - **Target:** teacher guided − unguided over steps 6–10, starting from the plain student's step-1 state (`example449` with `no_first_push`).
  - **Inputs:** `pushnet.SECOND`, after student step 2.
  - **Data:** 12,288 E31-pool prompts × 1 noise × 2 boxes.
  - **Models:** `big` width, 3 seeds.
- **Code:** `pushdata.OUT45`, `e45_shard_indices`, `no_first_push`; `run.py` `push --part e45-data-shard-K`; `pushnet --unit e45`.
- **Verification:** `E45Tests` (part parsing and roots, shard partition and student rule, teacher started from the unpushed step-1 state with `WINDOW1`, output fields cover `SECOND`). Full suite 500 OK, 1 skipped.
- **Jobs (commit 408db45):**
  - data: 9072530–9072541 (about 7 GPU-h);
  - training: 9072542–9072544, held until all data jobs finish (about 2 GPU-h).
- **Estimate correction:** in chat I first said about 5–7 GPU-h for data with 2 noises. Measured E31 cost is about 1 s per example, so 1 noise was chosen to stay in that budget.
- **Next:** the fit check against the continue rule, then a stage-4 spec for the test-set evaluation.
## 2026-12-02 — A22 complete: the background-anchored student keeps far more of its background (tuning rows)

- **Branch:** `A22-anchored-student-background`. CPU only (stored images). The report is at `experiments/A22-anchored-student-background/final-report/report.json`.
- **Rows:** 2,304 images per method: the E38 tuning sets B, C and D, 256 rows × 3 replicates each. Each is compared with the plain student from the same noise; the noise hash was checked.

  | | Background kept | Detail ratio | Flat share | Placement (E38 selection) |
  |---|---|---|---|---|
  | `…_rboth` (fence + plain background copied back before student steps 2 and 3) | 0.55 [0.54, 0.56] | 0.71 | 0.27 | 74.8% |
  | `…_rmask` (the method) | 0.35 [0.34, 0.36] | 0.52 | 0.43 | 76.5% |
  | self-guidance | 0.29 [0.28, 0.30] | 0.50 | 0.55 | 62.9% |

- **Reading:** anchoring raises per-image background kept from 0.35 to 0.55, at about 1.7 placement points on these rows. E38 rejected `rboth` only because its set-level masked-KID gain was not "clearly cleaner". These are tuning rows, not the test set.

## 2026-12-02 — E43 complete: the background-anchored teacher keeps its background and matches the student's placement

- **Jobs:** 12 `replicate_completed`: 9067972–9067977, plus 9071203–9071215, which resubmitted the 6 that had been cancelled while queued. Commit d33227a.
- **Reports** (`experiments/E43-anchored-teacher/final-report/`):
  - `decision.json` (`push-aggregate --unit e43`);
  - `paired-background.json` (`bg_paired --extra-own original`, the A19 measures).
- **Comparison** on the E38 rows (1,024 × 3):

  | | Objects in box | CLIP ratio | KID | Masked KID | Background kept | s/img |
  |---|---|---|---|---|---|---|
  | teacher_anchored | 76.7% | 0.982 | 0.0018 | 0.0030 | 0.75 [0.74, 0.76] | 2.47 |
  | method | 77.1% | 0.979 | 0.0040 | 0.0056 | 0.35 | 0.65 |

- **Registered reading:** placement `student_matches`; anchored − method = −0.4 [−2.1, +1.4]. **Background preserved:** all three quality limits pass.
- **Interpretation:** anchoring removes the fenced teacher's background damage (masked KID 0.0204 → 0.0030; background kept 0.39 → 0.75) but costs about 2.5 placement points (79.2 → 76.7). The 4-step student matches it at about 0.26× the time; its background change per image remains much larger.

## 2026-12-02 — E43 anchored teacher registered and submitted

- **Branch:** `E43-anchored-teacher`; spec at the first E43 commit. User: "can we preserve background?" then "yes try that".
- **Design:** the E42 fenced teacher plus an unguided teacher run from the same noise. After every step down to noise level 224, the state outside M is copied from the unguided run; the last 5 steps run free.
- **Code:**
  - `pusheval.run_teacher_matched(..., anchor)`, `TEACHER_ANCHORED`, `ANCHOR_LAST`;
  - `run.py` `push --part e43-K`, `push-aggregate --unit e43`.
- **Verification:** `E43Tests` (same nudges as E42; 15 extra unguided steps); push tests 44 OK.
- **Jobs:** 9067972–9067983 (commit d33227a), about 4 GPU-h.

## 2026-12-02 — A21 complete; deck v18 shows the fenced teacher in the animation slide

- **Branch:** `A21-fenced-teacher-trace`. The user noted that the animation slide showed the E41 unfenced teacher, while the table's upper reference is the E42 fenced teacher.
- **Code:** `trace.matched_teacher_trace(..., fence_all=True)` (pre-pass region at 899; fenced window-0 nudges, kind `nudge_fenced`), with a test.
- **Job 9070697:** all 21 traces match (difference 0).
- **Updated:**
  - deck v18 (v17 trashed): the GIF slide's top-right is now "Teacher given our guidance, fenced";
  - the page has 7 players;
  - GIFs are in `results/A21-fenced-teacher-trace/gifs*`.
- **Earlier deck edits, now in v18:**
  - v16: main-table row "Ours without the later nudges" (E44);
  - v17: realism gap definition now names its reference (unguided teacher, same prompts, different noise; the unguided teacher scores 0).

## 2026-12-02 — E44 complete: dropping the later fenced nudges loses 12 points of placement and barely changes the background

- **Jobs:** 12 completed (commit a8d75f4). Aggregated with `push-aggregate --unit e44`; the reports are at `experiments/E44-early-nudges-push-only/final-report/` (`decision.json`, `paired-background.json`).
- **Comparison:** `combo_early_n2_e030_p075` against the method, on the E38 rows (1,024 × 3).
  - **Placement:** 65.2% against 77.1%; difference −11.8 [−13.5, −10.2]. `decide41` labels this `student_exceeds`, meaning the method beats the variant.
  - **Quality (per-shard means):**

    | | CLIP ratio | KID | Masked KID | Background kept | Detail ratio | Flat share | s/img |
    |---|---|---|---|---|---|---|---|
    | variant | 0.988 | 0.0036 | 0.0049 | 0.36 [0.35, 0.37] | 0.55 | 0.39 | 0.42 |
    | method | 0.979 | 0.0040 | 0.0056 | 0.35 [0.34, 0.36] | 0.51 | 0.43 | 0.65 |

- **Reading:** the later fenced nudges cost almost nothing in background (0.35 against 0.36 kept), but they add 12 points of placement.
- **Remaining cause:** most of the per-image background change happens before them, either at the whole-image 899 nudges or in the push. This is a hypothesis.
- **Code:** `bg_paired.extra(..., own=)` with `--extra-own`. A variable-shadowing bug in the first edit was caught by a run-time error and fixed before any result was produced.

## 2026-12-02 — A20 complete; deck v15 adds per-image "background kept" to the main table

- **Branch:** `A20-fenced-teacher-paired-background`. `bg_paired.extra` plus the `--extra-store/--extra-method` options; a test checks the stored-path mapping. CPU, 6 min.
- **Result:** `teacher_fenced` keeps 0.39 [0.38, 0.40] of its background per image (SSIM to the unguided teacher), with detail ratio 0.40 and flat-patch share 0.65. The report is at `experiments/A20-fenced-teacher-paired-background/final-report/report.json`.
- **Deck v15 (Drive; v14 trashed):**
  - **Main table:** new column "Background kept (per image)", from the committed A19/A20 reports. Values: plain student 1 (reference), self-guidance 0.29, ours 0.35, one-stretch teacher 0.51, fenced teacher 0.39.
  - **Metrics slide:** defines the new column.
  - **Background card:** now states that the per-image measure favours the guided teacher.

## 2026-12-02 — A19 complete: per image, the guided teacher changes its background less than our method does

- **Branch:** `A19-paired-background-check`. CPU only (2 cores, about 18 min). The report is at `experiments/A19-paired-background-check/final-report/report.json`; random grids are in `results/A19-paired-background-check/grid-{1,2,3}.jpg`.
- **Rows:** 3,072 images per method (E38 rows, stored images). The background is everything outside the box plus a 16 px margin.

  | Method | SSIM to own unguided model | Detail kept | Flat-patch share |
  |---|---|---|---|
  | Teacher guided (table) vs unguided teacher | 0.51 [0.50, 0.52] | 0.67 [0.64, 0.70] | 0.52 (unguided 0.35) |
  | Ours vs plain student | 0.35 [0.34, 0.36] | 0.51 [0.49, 0.52] | 0.43 (plain 0.16) |
  | Self-guidance vs plain student | 0.29 [0.28, 0.30] | 0.50 [0.48, 0.52] | 0.55 |

- **Reading:**
  - **Against the user's observation:** the paired measures agree with what the user saw. The guided teacher keeps more of its own background than either student method does.
  - **Ours against self-guidance:** ours beats self-guidance on similarity and flat patches, and ties on detail.
  - **Against the set-level background gap:** it ranked the teacher worse. That gap compares sets against unguided-teacher images; the paired check compares each image with its own unguided version, and these are different questions.
- **Next:** decide whether a paired background measure should accompany the masked KID in reports.
## 2026-12-02 — E44 early nudges + push only registered and submitted

- **Branch:** `E44-early-nudges-push-only`; spec at b6a21da. User: "try that" (drop the later fenced nudges and let the student finish).
- **Design:** `combo_early_n2_e030_p075`, which is the method without its 674/449 nudges. It is compared with the method on the E38 rows (`decide41`).
- **Code:**
  - `parse_combo` accepts `early`;
  - `_run_combo` early branch;
  - `run.py` `push --part e44-K`, `push-aggregate --unit e44`.
- **Verification:** `E44Tests` (nudges only at 899; push unchanged); push and trace tests 49 OK.
- **Jobs:** 9068478, 9068480–9068490 (commit a8d75f4), about 2 GPU-h.

## 2026-12-02 — A18 complete: the animated "teacher with box guidance" is now the results-table teacher

- **Branch:** `A18-table-teacher-trace`. The user noticed that the animated guided teacher lost its background.
- **Cause:** A16/A17 traced the push-target teacher (window 0, 899–719), which is how the training data are made; this is not the table teacher.
- **Change:** `trace.TABLE_ARM = "window-1-0.30"` (steps 674–494, 0.06 each), also used by the fidelity reference. Test: `test_guided_teacher_uses_table_setting`.
- **Job 9068096:** all 18 traces match the generator (difference 0). The output is at `results/A18-table-teacher-trace`.
- **Updated from the A18 traces:**
  - the page (private artifact);
  - the GIFs (`results/A18-table-teacher-trace/gifs`, `gifs-small`);
  - deck v14 (Drive; v13 trashed).
- **Verification:** trace and push tests 48 OK. The A17 merge commit 8fe38a8 was made after one E39 test failed in a temporary worktree that had no `data/` link. The same tests pass in the main checkout, so the failure was environmental.

## 2026-12-02 — A17 matched-teacher trace complete; page, GIFs and deck v13

- **Branch:** `A17-matched-teacher-trace`. User: "in animation add the unfenced teacher run".
- **Code:** `trace.matched_teacher_trace` (frame-by-frame copy of `run_teacher_matched`, E41), `push --part a17-trace`, and a test of its nudge, region and fence sequence.
- **Job 9067897:** all 18 traces match the generator (difference 0). The output is at `results/A17-matched-teacher-trace`.
- **Visual only, not a result:**
  - the private animation page now has six players;
  - looping GIFs were made by `results/A16-generation-traces/page/make_gifs.py` (labels such as "Step 1", "Half nudge", "Learned push"; 0.5 s per frame);
  - deck v13 adds a GIF slide and the E42 fenced-teacher row in the main table, marked with † because it shows per-shard means rather than pooled values.
- **Known gap:** pooled Kernel Inception Distance intervals for the fenced and anchored teachers are not computed yet (they need a `kid_ci` unit and a GPU job).
## 2026-12-02 — E42 complete: the fenced teacher is the upper reference for placement, but still fails the background limit

- **Jobs:** 9062079–9062090, all `replicate_completed`, commit d3fe7f8. Aggregated with `push-aggregate --unit e42`; the report is at `experiments/E42-fenced-teacher/final-report/decision.json`.
- **Rows:** the E38 rows (1,024 × 3), scored against the E38 teacher stores. Quality values are per-shard means, computed identically for all three rows.

  | Method | Objects in box | CLIP ratio | KID excess | Masked KID | s/img |
  |---|---|---|---|---|---|
  | teacher_fenced (E42) | 79.2% | 0.960 | 0.0045 | 0.0204 | 1.77 |
  | teacher_matched, unfenced (E41) | 79.3% | 0.901 | 0.0118 | 0.0653 | 1.60 |
  | method (4-step student) | 77.1% | 0.979 | 0.0040 | 0.0056 | 0.65 |

- **Registered reading: `teacher_better`.** Placement fenced − method = +2.1 [+0.6, +3.7].
- **What the fence fixes:** CLIP ratio and unmasked KID now pass.
- **What it does not fix:** masked KID is still about 3× its 0.0073 limit. This is consistent with the teacher's 15 later steps redrawing the background around the changed object; the fence limits only each nudge's direct change.
- **Next:** E43 (background-anchored teacher); then the deck teacher row becomes the fenced teacher.

## 2026-12-02 — A16 generation traces complete; animation page published (private)

- **Branch:** `A16-generation-traces`; spec at 3c8523d. User request: an animation of how each method generates an image, with every nudge and push shown.
- **Code:**
  - `response_unet/trace.py` records a frame (decoded clean estimate) at every step, nudge, edit-region marking and learned push, for 5 methods on 3 E38 rows (replicate-0 noise), with change maps (32 × 32);
  - `run.py` `push --part a16-trace`;
  - `tests/pixart/test_trace.py`.
- **Fidelity check (registered):** each trace's final image must equal the project generator's image.
  - **First run (9062766):** failed for `ours` (mean pixel difference 6–19). The trace fenced each nudge separately, but `PushEvalBackend._run_combo` applies the two nudges in sequence and fences their combined change once per pair.
  - **Fix:** the trace now matches the code (23aa801). **Re-run (9062779):** all 15 traces match (difference 0).
- **Discrepancy recorded:** the E35 spec text ("each nudge's latent change is multiplied by M") reads as per-nudge fencing; the implementation used in E35–E40 fences each pair of nudges. All confirmed results used the implementation, which is now the documented behaviour.
- **Page:** built in the session scratchpad from `results/A16-generation-traces` and published as a private artifact for the user (not a result).

## 2026-12-01 — E42 fenced teacher registered and submitted

- **Branch:** `E42-fenced-teacher`; spec at eb9e150. User: "run teacher and add flow".
- **Design:** the E41 matched teacher with all guidance after the 899 nudges fenced to an edit region drawn from an unguided teacher pre-pass to 674. This matches the method, whose learned push is fenced by M.
- **Code:**
  - `pusheval.run_teacher_matched(..., fence_all)`, `TEACHER_FENCED`;
  - `decide41` takes the method name;
  - `run.py` `push --part e42-K`, `push-aggregate --unit e42`.
- **Verification:** `E42Tests` (same nudge schedule as E41, region drawn once, pre-pass cost); full suite 488 OK, 1 skipped.
- **Jobs:** 9062079–9062090 (commit d3fe7f8).

## 2026-12-01 — E41 complete: the teacher given the method's guidance places slightly more objects, but breaks every quality limit

- **Jobs:** 9051133–9051144, all `replicate_completed` (597–780 s), commit f222719. The report is at `experiments/E41-matched-teacher/final-report/decision.json`.
- **Rows:** the E38 rows (1,024 × 3), scored against the E38 teacher stores. Quality values are per-shard means, computed identically for both.

  | Method | Objects in box | CLIP ratio | KID excess | Masked KID | s/img |
  |---|---|---|---|---|---|
  | teacher_matched (20 steps, the method's guidance) | 79.3% | 0.901 | 0.0118 | 0.0653 | 1.60 |
  | method (4-step student) | 77.1% | 0.979 | 0.0040 | 0.0056 | 0.65 |

- **Registered reading: `teacher_better`.** Placement matched − method = +2.2 [+0.4, +4.1].
- **Context:** given the same guidance, the teacher fails every quality limit, by a wide margin on background realism. The 4-step method stays within all limits, at 0.4× the teacher's time.
- **Next:** update the deck's teacher discussion with this result; M4 stays paused at the user's request.

## 2026-12-01 — E41 matched teacher registered and submitted; deck v3; M4 paused

- **E41** (branch `E41-matched-teacher`; spec at a992c36): user "run the matched teacher and rename the row for now".
  - **Matched teacher:** the 20-step teacher (CFG 4.5) given the E38 method's guidance at the same trajectory points:
    - 899: 2× self-guidance nudges (η 0.03), then the window-0 nudge;
    - window 0 (899–719): one nudge per step at 0.045 (= 0.06 push target × 0.75 push scale);
    - 674 and 449: 2× nudges (η 0.03) limited to M from the teacher's own attention at 674.
  - **Rows:** the E38 rows, scored against the E38 teacher stores.
  - **Reading (registered):** teacher better / student matches / student exceeds, by paired bootstrap on placement.
  - **Code:** `pusheval.run_teacher_matched`, `decide41`; `run.py` `push --part e41-K`, `push-aggregate --unit e41`.
  - **Verification:** `E41Tests`, which check the nudge schedule (899×3, 854/809/764/719×1, 674×2, 449×2), that M is computed once, the counters and the readings. Full suite 487 OK, 1 skipped.
  - **Jobs:** 9051133–9051144 (commit f222719).
- **Talk deck** (user-requested): Google Slides v3, with the guided-teacher row renamed "Teacher, best one-stretch setting from earlier search" and a footnote.
  - Built by scratch scripts that read every number from the committed final reports (E38–E40).
  - Abbreviations replaced by full forms, at the user's request.
- **M4 paused** on its branch: the second smoke (9049237) failed with "missing or stale evaluation fingerprint"; the pilot never ran. The Stable Diffusion transfer study will take the next free E number (the E41 name in the M4 draft is superseded).

## 2026-12-01 — CHORE2 job-worktree cleanup (user: "yes do both")

- **Removed:** the 18 detached job worktrees (A14, A15, E31–E40 executions) with `git worktree remove --force`. Each was first verified to have no tracked changes, and its `results`/`data`/`hf_cache`/`third_party`/`.venv*` entries to be symlinks. Removal deletes only the links, not their targets.
- **Kept:** every job commit stays in git history. The job logs were copied to `runs/archived-worktree-logs/<worktree>/` (git-ignored, 56 KB).
- **`results/` untouched:** 127 GB. All result images (E34–E40) are kept at the user's choice.
- **Knowledge graph:** refreshed with `graphify update .` (graphify-out is untracked).
- **Next:** M4, the SD 1.5 backend for the E41 cross-model transfer study. The draft spec is ready.

## 2026-12-01 — E40 complete: CONFIRMED — no M1 variant at equal or greater latency passes quality; the method beats every equal-latency variant regardless

- **Jobs:** 9042336–9042344 (2592–2807 s) and `kid_ci` 9044915 (scc-511, 6698 s), all completed, commit e246912. Pipeline valid (cosine gap 1.2e-7; shard reproduction 1.3e-15).
- **Reports:** `experiments/E40-matched-latency-quality/final-report/`.
- **Rows:** 768 new train2017 rows × 3. `tdm_plain` IoU 15.5 at 0.13 s.

  | Variant | s/img | IoU≥0.5 | CLIP | KID | Masked KID | Passes quality | Method − variant |
  |---|---|---|---|---|---|---|---|
  | M1 n2 η.06 | 0.48 | 61.6 | 0.974 | 0.0033 | 0.0069 | yes | +15.1 [+12.8, +17.3] |
  | M1 n3 η.04 | 0.65 | 68.3 | 0.972 | 0.0035 | **0.0083** | no (masked) | +8.3 [+6.3, +10.5] |
  | M1 n3 η.06 | 0.64 | 72.2 | **0.932** | **0.0072** | **0.0228** | no | +4.4 [+2.5, +6.5] |
  | M1 n4 η.03 | 0.82 | 71.1 | 0.966 | 0.0036 | **0.0098** | no (masked) | +5.5 [+3.6, +7.5] |
  | M1 n4 η.045 | 0.82 | 75.5 | **0.931** | **0.0072** | **0.0257** | no | +1.2 [−0.8, +3.2] |
  | M1 n4 η.06 | 0.82 | 76.1 | **0.894** | **0.0120** | **0.0399** | no | +0.5 [−1.5, +2.6] |
  | **method** | **0.63** | **76.6** | 0.978 | 0.0035 | 0.0058 | yes | — |

- **Method quality (E36 rule):** passes. Masked KID vs M1 n2 is −0.00118 [−0.00206, −0.00039], i.e. cleaner.
- **Outcome: `confirmed`.** No M1 variant at ≥ the method's latency passes the quality limits, so the competitor set is empty, as registered.
- **Context beyond the rule:**
  - The method beats every equal-latency variant (n3) outright, by +4.4 and +8.3.
  - The only variants that tie it on placement (n4 η 0.045/0.06) are 30% slower and break every quality limit.
  - The gentler variants (η 0.03/0.04) keep CLIP and KID but still damage the background more than the masked-KID limit allows, and place 5–8 points worse.

## 2026-11-30 — E40 registered, implemented, submitted (quality-aware matched latency)

- **Branch:** `E40-matched-latency-quality`; spec at 6918fdd. User: "do 1".
- **What changes from E39:**
  - **Corrected rule:** the method must beat every M1 variant that is at least as slow **and** passes the quality limits.
  - **Ladder extended** with gentler variants: n3 η 0.04/0.06; n4 η 0.03/0.045/0.06.
- **Rows:** 768 new train2017 rows (14,336–15,103) × 3.
- **Code:** `pusheval.E40_LADDER`, `decide40`; `run.py` `push --part e40-K`, `push-aggregate --unit e40-final`; `kid_ci --unit e40`.
- **Verification:** `E40Tests`; full suite 485 OK, 1 skipped.
- **Jobs:** 9042336–9042344 (commit e246912).
- **Next:** `kid_ci` with `KID_UNIT=e40` (h_rt 5 h), then `push-aggregate --unit e40-final`.

## 2026-11-30 — E39 complete: val2017 CONFIRMED; ablations, baselines and GAD supported; matched-latency rule NOT met (slower M1 matches placement only by breaking every quality limit)

- **Jobs:** 18 generation jobs 9024806–9024823 (Part A 3713–4104 s; Part B 1512–1595 s), plus `kid_ci` 9028528 (Part A, 8633 s) and 9028529 (Part B, 1436 s). All completed, commit 733f42c. Pipeline checks are valid in both parts (cosine gap 1.2e-7; shard reproduction ≤ 9e-16).
- **Reports:** `experiments/E39-completeness-checks/final-report/`.
- **Part A** (1,024 new train2017 rows × 3):

  | Method | IoU≥0.5 | s/img | CLIP | KID | Masked KID |
  |---|---|---|---|---|---|
  | tdm_plain | 17.5 | 0.13 | 1.001 | 0.0024 | 0.0055 |
  | M1 n2 | 64.3 | 0.48 | 0.973 | 0.0036 | 0.0071 |
  | M1 n3 | 72.5 | 0.65 | **0.932** | **0.0077** | **0.0226** |
  | M1 n4 | 77.5 | 0.83 | **0.889** | **0.0124** | **0.0397** |
  | **method** | **77.3** | 0.64 | 0.975 | 0.0038 | 0.0061 |
  | push only | 61.3 | 0.29 | 0.991 | 0.0032 | 0.0049 |
  | masked nudges only | 51.7 | 0.64 | 0.996 | 0.0022 | 0.0044 |
  | no mask | 78.2 | 0.63 | 0.968 | 0.0039 | 0.0076 |
  | DSG g010 | 40.2 | 0.24 | 0.999 | 0.0020 | 0.0028 |
  | noise-opt k10 | 25.0 | 2.40 | 0.995 | 0.0018 | 0.0036 |
  | gad_plain | 16.9 | 0.13 | 1.003 | 0.0028 | 0.0065 |
  | gad M1 | 63.7 | 0.48 | 0.970 | 0.0045 | 0.0089 |
  | method on GAD | **78.4** | 0.64 | 0.976 | 0.0046 | 0.0065 |

- **Item 1, matched latency (registered): `not_confirmed`.**
  - The method takes 0.643 s; M1 n3 (0.65 s) and n4 (0.83 s) are at least as slow.
  - **vs n3:** **+4.8 [+3.0, +6.4]** ✓.
  - **vs n4:** −0.2 [−2.0, +1.6] ✗ (tie).
  - **Quality** (E36 rule) passes for the method. Masked KID vs M1 n2 is −0.00103 [−0.00179, −0.00033].
  - **Context:** the rule did not condition on the baselines' quality. M1 n3 and n4 fail every quality limit:
    - CLIP 0.932 and 0.889 (limit 0.95);
    - KID 0.0077 and 0.0124 (limit 0.0068);
    - masked KID 0.022 and 0.040 (limit 0.0073).
  - At equal or greater compute, M1 reaches the method's placement only with 4 nudges per step, and then breaks all quality limits. The method's masked KID is lower than n3/n4 by 0.017 and 0.033 (intervals far from 0).
- **Item 2, ablations.**
  - **Push only:** method +16.0 [+14.2] ✓.
  - **Masked nudges only:** method +25.6 [+23.3] ✓. Both components are needed.
  - **No mask:** method −0.9 [−1.9] ✗ (not supported on IoU, as expected). The mask's role is background quality (masked KID 0.0061 vs 0.0076), not placement.
- **Item 3, baselines.**
  - **DSG:** method +37.0 [+34.6] ✓.
  - **Initial-noise optimization (k10, 2.4 s):** method +52.2 [+49.9] ✓.
  - **GAD transfer:** method on GAD − GAD M1 = **+14.7 [+12.9, +16.6]** ✓. This is the TDM-trained push network used unchanged on GAD, with quality inside the limits.
- **Item 4, val2017 (Part B, 512 E14 train rows × 3): `confirmed`.**
  1. **placement** 77.8 vs M1 64.6 = **+13.2 [+10.6, +15.8]**;
  2. **CLIP** 0.979;
  3. **KID** 0.00354;
  4. **masked KID** vs M1 **−0.00124 [−0.00237, −0.00018]**: cleaner than M1.

## 2026-11-30 — E39 registered, implemented, submitted (completeness checks, items 1–4)

- **Branch:** `E39-completeness-checks`; spec at b8d9a8e. User: "do 1-4 please" (full plan approved, ~20 GPU-h; E14 train rows for val2017).
- **Part A** (train2017 rows 13,312–14,335, 4 shards): checks the matched-latency M1 ladder (n2/n3/n4), the ablations (push only / masked nudges only / no mask), DSG `b_dsg_g010`, initial-noise optimization `tdm_m2_lr020_k10`, and GAD (`gad_m1_e060` vs the method with the GAD student).
- **Part B:** the 512 E14 train rows (val2017, 2 shards), under the E36 rule.
- **Code:**
  - `pusheval`: `parse_combo` `_sgad`, a GAD student swap in `run_combo`, routing of the M1 ladder/M2/DSG/GAD baselines to the E22/E23 generators, and `decide39a`;
  - `run.py`: `push --part e39-a-K|e39-b-K`, `e39_val_rows`, `push-aggregate --unit e39a-final|e39b-final`;
  - `kid_ci`: `sharded()` for e38/e39a/e39b, matched-latency masked-KID comparisons, and a single bootstrap draw reused for all comparisons.
- **Verification:** `E39Tests`; full suite 483 OK, 1 skipped.
- **Jobs:** Part A 9024806–9024817, Part B 9024818–9024823 (commit 733f42c).
- **Next, after the jobs:**
  1. `kid_ci` with `KID_UNIT=e39a` (h_rt 4 h) and `KID_UNIT=e39b` (h_rt 2 h);
  2. `push-aggregate --unit e39a-final` and `--unit e39b-final`.

## 2026-11-29 — E38 complete: CONFIRMED on 1,024 new rows; background significantly cleaner than M1

- **Jobs:** 12 shard jobs 9019499–9019511 (1485–1788 s each) and `kid_ci` 9021000 (scc-510, 5269 s), all completed, commit c872313.
- **Reports:** `experiments/E38-clean-background-large-confirmation/final-report/{selection-report,decision,kid-ci-report}.json`.
- **Rows:** train2017 pool rows 12,288–13,311 (1,024 new images, disjoint from the push-network training pool) × 3 replicates.
- **Method:** `combo_full_n2_e030_p075_rmask`, selected in Stage 1 on 1,024 used rows. It is the E31 push network at 674 (× 0.75), plus 2 M1-style nudges (η 0.03) at 899, and 674/449 nudges restricted to the edit region M.

  | Method | Pooled IoU≥0.5 | CLIP | KID excess [95%] | Masked KID [95%] |
  |---|---|---|---|---|
  | tdm_plain | 15.4 | 1.001 | 0.00252 [0.00230, 0.00280] | 0.00532 [0.00495, 0.00576] |
  | M1 | 62.8 | 0.978 | 0.00327 [0.00306, 0.00374] | 0.00611 [0.00538, 0.00710] |
  | **method** | **77.1** | 0.979 | 0.00363 [0.00341, 0.00412] | **0.00539 [0.00496, 0.00610]** |
  | guided teacher | — | — | 0.00183 | 0.00639 |

- **Registered rule (E36 rule) — all four pass:**
  1. **placement** − M1 = **+14.3 [+12.4, +16.2]**;
  2. **CLIP** 0.979;
  3. **KID** 0.00363 ≤ 0.006848;
  4. **masked KID** − M1 = **−0.00073 [−0.00139, −0.00006]**, upper95 ≤ 0.002. The method's background is cleaner than M1's, with the whole interval below 0.
- **Pipeline:** valid. The cosine gap is 1.2e-7; the per-shard masked-KID reproduction gap is 1.3e-15.
- **Outcome: `confirmed`.**
- **Also reported:**
  - whole-image KID vs M1 is +0.00036 [+0.00008, +0.00065]: slightly worse than M1, statistically, though far below the absolute limit;
  - the method's background masked KID is below the guided teacher's (0.00639).
- **Disclosure:** these rows are train2017 captions (same source as the push-network training prompts, different images). The val2017 closed-set test (E37) of the earlier, unmasked configuration was not confirmed.

## 2026-11-29 — E38 Stage 1 complete: selected combo_full_n2_e030_p075_rmask (cleaner than M1 on all 4 sets)

- **Jobs:** 9018975–9018983, all `replicate_completed` (929–1012 s). The report is at `experiments/E38-clean-background-large-confirmation/final-report/selection-report.json`; `selection.json` is committed before Stage 2.
- **Pooled over 1,024 used rows × 3** (M1 IoU 63.0; Δmask is the mean over sets A–D):

  | Candidate | IoU | vs M1 [lower95] | CLIP | KID | Δmask | Per-set Δmask |
  |---|---|---|---|---|---|---|
  | full_p075 | 77.0 | +14.0 [+12.1] | 0.970 | 0.00369 | +0.00003 | 0 / −0.0006 / +0.00004 / +0.0007 |
  | **full_p075_rmask** | **76.5** | +13.5 [+11.6] | 0.976 | 0.00380 | **−0.00084** | −0.0005 / −0.0018 / −0.0008 / −0.0002 |
  | full_p075_rboth | 74.8 | +11.8 | 0.982 | 0.00386 | −0.00048 | |
  | late_p075 | 74.7 | +11.7 | 0.977 | 0.00336 | −0.00161 | |
  | late_p075_rmask | 72.6 | +9.6 | 0.982 | 0.00360 | −0.00170 | |

- **Selected (registered rule; via clearly-cleaner):** `combo_full_n2_e030_p075_rmask`. It has the highest IoU among the candidates with Δmask ≤ −0.0005, and it is cleaner than M1 on every set.
- **Status:** tuning numbers, not a result.
- **Next:** Stage 2, jobs 9019499–9019511 (12 jobs; commit c872313).

## 2026-11-29 — E38 registered, implemented, Stage 1 submitted

- **Branch:** `E38-clean-background-large-confirmation`; spec at cd0eccd. User: "ok do 3".
- **Stage 1:** select a configuration cleaner than M1 from 5 candidates over 1,024 used rows (sets A–D). The rule requires beating M1, CLIP ≥ 0.96, KID within a 10% margin, and a mean masked-KID difference vs M1 ≤ −0.0005, preferring the best IoU among those.
- **Stage 2:** run once on train2017 pool rows 12,288–13,311 in 4 shards, pooled by `kid_ci --unit e38`, under the E36 rule.
- **Code:**
  - `pusheval`: `E38_CANDIDATES`, `select38`, `decide38`;
  - `run.py`: `push --part e38-tune-{B,C,D}|e38-confirm-{0..3}`, `e38_tune_rows`, `e38_confirm_rows`, `e38_sets`, `push-aggregate --unit e38|e38-final`;
  - `kid_ci`: `segments`, with a per-shard reproduction check.
- **Verification:**
  - the tuning rows match the E35/E36/E37 report row ids exactly;
  - train-pool prefix stability was verified on real data;
  - full suite 479 OK, 1 skipped.
- **Jobs:** Stage 1 9018975–9018983 (commit dd4c047).
- **Next:** `push-aggregate --unit e38`; commit `selection.json`; submit `e38-confirm-{0..3}` × 3 replicates.

## 2026-11-29 — E37 complete: NOT CONFIRMED on the closed confirmation set (background margin missed by 0.00025)

- **Jobs:** 9011063, 9011064 and 9011065 (generation; 1807/2019/1723 s) and 9015290 (`kid_ci`, 456 s), all completed, commit be2df78.
- **Reports:** `experiments/E37-closed-set-confirmation/final-report/{confirm-report,kid-ci-report,decision}.json`.
- **Rows:** the 256 closed confirmation rows × 3 replicates. The reserved set is now used.

  | Method | Pooled IoU≥0.5 | CLIP | KID excess | Masked KID | s/img |
  |---|---|---|---|---|---|
  | tdm_plain | 17.3 | 1.002 | 0.00262 | 0.00548 | 0.14 |
  | M1 | 62.8 | 0.974 | 0.00359 | 0.00566 | 0.53 |
  | combo_full_n2_e030_p075 | **76.3** | 0.972 | 0.00402 | 0.00636 | 0.72 |
  | guided teacher | — | — | 0.00179 | 0.00709 | — |

- **Registered rule (E36 rule, unchanged):**
  1. **placement** − M1 = **+13.5 [+9.6, +17.6]** ✓;
  2. **CLIP** 0.972 ✓;
  3. **KID** 0.00402 ✓;
  4. **masked KID** − M1 = +0.00070 [−0.00067, **+0.00225**], with upper95 > 0.002 ✗.
- **Pipeline:** valid. The cosine gap is 1.2e-7, and masked KID is reproduced (gap 3e-16).
- **Outcome: `not_confirmed`.** The background non-inferiority margin was missed by 0.00025 at the upper bound. The point difference (+0.0007) is not significant: the interval includes 0. Whole-image KID vs M1 is +0.00044 [−0.00016, +0.00119]. All three methods pass the original absolute masked-KID limit on these rows (0.0073).
- **Across the confirmations of this method:**
  - **Placement** was clearly better than M1 every time: +15.8 (tuning rows), +13.5 (E35 rows), +13.2 (E36), +13.5 (E37).
  - **Masked KID vs M1** was −0.0006 (E35 rows), +0.00004 (E36) and +0.0007 (E37). None of these differences is significant, but E37's upper bound exceeds the registered 0.002 margin.
- **Next:** the user decides. No unseen val2017 rows of this size remain: 45 STUDY1 rows are left, and the closed set is used.

## 2026-11-28 — E37 registered, implemented, submitted (closed confirmation set)

- **Branch:** `E37-closed-set-confirmation`; spec at 8145754. User: "do full confirmation then", choosing the closed confirmation set over unused train2017 prompts.
- **Method and rule:** the frozen `combo_full_n2_e030_p075` with the E36 rule, unchanged (asserted in tests).
- **Rows:** all 256 rows of `data/coco2017-prompts/confirmation.jsonl`. The file hash is registered and checked; the rows are asserted disjoint from all 813 STUDY1 rows and from PixArt train/dev. They were previously opened only by E10, the teacher-only headroom study.
- **Code:** `run.py` `closed_rows`, `push --part e37`, `push-aggregate --unit e37|e37-final`; `kid_ci --unit e37`.
- **Verification:** `E37Tests`; full suite 476 OK, 1 skipped (675 s on a loaded node).
- **Jobs:** 9011063–9011065 (commit be2df78).
- **Next:**
  1. `push-aggregate --unit e37`;
  2. `kid_ci` with `KID_UNIT=e37`;
  3. `push-aggregate --unit e37-final`.

## 2026-11-28 — E36 complete: CONFIRMED (frozen E35 method beats M1 on new rows with M1-level realism)

- **Jobs:** 9010348, 9010349 and 9010350 (generation; 1600/1662/1550 s) and 9010844 (`kid_ci`, 350 s), all completed, commit 955e0d1.
- **Reports:** `experiments/E36-m1-relative-confirmation/final-report/{confirm-report,kid-ci-report,decision}.json`.
- **Rows:** STUDY1 rows 512–767 × 3 replicates, never used by any PixArt unit. The teacher stores, `tdm_plain`, M1 and the method were generated in the same jobs.

  | Method | Pooled IoU≥0.5 | CLIP | KID excess | Masked KID | s/img |
  |---|---|---|---|---|---|
  | tdm_plain | 14.6 | 1.004 | 0.00282 | 0.00560 | 0.13 |
  | M1 | 61.3 | 0.978 | 0.00346 | 0.00644 | 0.47 |
  | combo_full_n2_e030_p075 | **74.5** | 0.970 | 0.00338 | 0.00648 | 0.62 |
  | guided teacher | — | — | 0.00190 | 0.00721 | — |

- **Registered rule (fixed in the A15 spec, fae385d) — all four pass:**
  1. **placement** − M1 = **+13.2 [+9.2, +17.1]**;
  2. **CLIP** 0.970 ≥ 0.95;
  3. **KID** 0.00338 ≤ 0.006848;
  4. **masked KID** − M1 = +0.00004 [−0.00133, **+0.00147**], with upper95 ≤ 0.002.
- **Pipeline:** valid. The cosine gap is 1.2e-7, and masked KID is reproduced (gap 1.5e-16).
- **Outcome: `confirmed`.**
  - The method needs no teacher at generation: the frozen 4-step TDM student, the E31 push network, and student self-nudges. It uses 0.62 s per image, against 0.47 s for M1.
  - It places objects in the box +13 points more often than M1, with background and whole-image realism statistically equal to M1's.
  - It also passes the original absolute limits on these rows.
- **Full record of the attempts:** E34 failed on masked KID; E35 was not confirmed under the absolute limit (M1 also failed it); A14 and A15 are the interval analyses. E36 is the first confirmed result, under an M1-relative rule registered before its data existed.
- **Next:** the user decides.

## 2026-11-28 — E36 registered, implemented, submitted (M1-relative confirmation on STUDY1 rows 512–767)

- **Branch:** `E36-m1-relative-confirmation`. Spec at f6d6269; the rule was fixed in the A15 spec (fae385d) before A15 ran. The frozen method is `combo_full_n2_e030_p075`. User: "do".
- **Rule:** placement lower95 > 0 vs M1; CLIP ≥ 0.95; KID ≤ 0.006848; masked KID (method − M1) upper95 ≤ 0.002 by `kid_ci`.
- **Code:**
  - `run.py`: `push --part e36` (confirm mode; `rows_start` 512), `push-aggregate --unit e36` (writes `confirm-report.json`) and `--unit e36-final` (writes `decision.json`);
  - `pusheval.decide36`;
  - `kid_ci --unit e36` (results under `results/E36-.../kid-ci/`); job script `scripts/active/run_kid_ci_scc.sh` with `KID_UNIT=e36`.
- **Verification:** `E36Tests`; full suite 475 OK, 1 skipped.
- **Jobs:** 9010348–9010350 (commit 955e0d1).
- **Next, in order:**
  1. `push-aggregate --unit e36`;
  2. submit `kid_ci` with `KID_UNIT=e36` from the same worktree;
  3. `push-aggregate --unit e36-final`.

## 2026-11-28 — A15 complete: on the E35 confirmation rows the selected method is tied with M1 on background realism

- **Job:** 9010304, scc-513 L40S, 485 s, exit 0. The report is at `experiments/A15-confirm-masked-kid/final-report/report.json`.
- **Pipeline:** valid. The cosine gap is 1.2e-7, and the E35 masked KID is reproduced (gap 1.5e-16).
- **Results (point [95%]; vs M1 [95%]):**

  | Row | KID excess | vs M1 | Masked KID | vs M1 |
  |---|---|---|---|---|
  | tdm_plain | 0.00241 [0.00199, 0.00306] | −0.00095 [−0.00213, −0.00060] | 0.00511 [0.00437, 0.00615] | −0.00300 [−0.00563, −0.00130] |
  | M1 | 0.00337 [0.00312, 0.00462] | — | 0.00811 [0.00648, 0.01094] | — |
  | combo_full_n2_e030_p075 | 0.00377 [0.00353, 0.00508] | +0.00041 [−0.00016, +0.00104] | 0.00751 [0.00607, 0.01020] | **−0.00060 [−0.00219, +0.00101]** |
  | guided teacher | 0.00227 [0.00204, 0.00340] | −0.00109 [−0.00194, −0.00037] | **0.00926 [0.00752, 0.01219]** (entirely above 0.0073) | +0.00114 [−0.00092, +0.00317] |

- **Reading:** the selected method's background realism is statistically tied with M1's, with a point estimate slightly better. Its whole-image KID is also tied with M1's.
- **Context:** the guided teacher's masked KID lies entirely above the 0.0073 limit on these rows. The absolute masked limit is not met by the guidance target itself.
- **Report only:** the E35 decision stands.
- **E36 rule:** fixed in the A15 spec (fae385d) before this job ran.

## 2026-11-28 — E35 Stage 2 complete: NOT CONFIRMED (masked KID 0.00751 vs limit 0.0073; M1 itself 0.00811)

- **Jobs:** 8999885, 8999886 and 8999887, `replicate_completed` (1499/1537/1481 s), commit 372876b. The report is at `experiments/E35-background-protected-combination/final-report/confirm-report.json`.
- **New rows:** STUDY1 rows 256–511 × 3 replicates. The teacher stores, `tdm_plain`, M1 and the selected configuration were generated in the same jobs.

  | Method | Pooled IoU≥0.5 | CLIP | KID excess | Masked KID | S | s/img |
  |---|---|---|---|---|---|---|
  | tdm_plain | 17.2 | 1.004 | 0.00241 | 0.00511 | 0.863 | 0.12 |
  | M1 | 66.9 ± 0.5 | 0.971 | 0.00337 | **0.00811** | 0.554 | 0.46 |
  | combo_full_n2_e030_p075 | **80.5 ± 1.2** | 0.965 | 0.00377 | **0.00751** | 0.582 | 0.61 |

- **vs M1:** +13.5 [+9.9, +17.2] (paired prompt-cluster bootstrap, 10k resamples, seed 19).
- **Outcome under the registered rule: `not_confirmed`.** Placement, CLIP and KID pass. Masked KID misses the 0.0073 limit by 0.0002.
- **Context:**
  - **M1 also fails masked KID on these rows (0.00811).** The selected method's masked KID is lower than M1's; no interval was computed.
  - The selected method beats M1 on placement and is at least as clean as M1 on the background, but the absolute masked-KID limit is not met on this row set.
  - The 0.0073 limit was derived on dev. On two fresh row sets, the guided teacher (A14: 0.00735) and M1 (here: 0.00811) are at or above it.
- **Not done:** the spec's follow-up KID intervals vs M1 (a `kid_ci`-style A-unit) were not run.
- **Next:** the user decides.

## 2026-11-28 — E35 Stage 1 complete: selected combo_full_n2_e030_p075 (tuning on the E22 fresh rows)

- **Jobs:** 8999688, 8999689 and 8999690, `replicate_completed` (2525/2751/2552 s). The report is at `experiments/E35-background-protected-combination/final-report/selection-report.json`; `selection.json` is committed before Stage 2.
- **Reproduction:** `combo_late_n2_e030_p100` re-generated gives 76.3 IoU and masked KID 0.00902, identical to the E34 fresh result.
- **Grid** (256 × 3; pooled IoU≥0.5; masked KID; E22 M1 = 60.9):
  - **late_p100:**
    - none 76.3 / 0.0090;
    - mask 75.5 / 0.0082;
    - anchor 76.0 / **0.0069**;
    - both 74.6 / 0.0070.
    - Anchoring removes most of the background damage at a cost of 0.3 IoU, but stays above the 0.00657 selection margin.
  - **full_p075:** none **76.7 / 0.0064**; mask 75.5 / 0.0059; anchor 76.0 / 0.0064; both 74.3 / 0.0062. All are eligible.
  - **late_p075:** 75.0 / 0.0051; mask 71.4 / 0.0049; anchor 73.3 / 0.0051; both 72.9 / 0.0051. All are eligible.
- **Selected (registered rule):** `combo_full_n2_e030_p075`, the E34 dev tie, **without** protection. On the tuning rows: 76.7, +15.8 [+11.6, ...] vs M1; CLIP 0.973, KID 0.0036, masked KID 0.0064.
  - The background protections lower masked KID but cost some IoU. For the already-clean bases they do not win under the rule.
  - These are tuning numbers, the best of 12 configurations.
- **Next:** Stage 2 on STUDY1 rows 256–511: jobs 8999885–8999887 (commit 372876b).

## 2026-11-28 — E35 registered, implemented, Stage 1 submitted

- **Branch:** `E35-background-protected-combination`. Spec: `experiments/E35-background-protected-combination/spec.md` (34672f7, before code). User: "try it".
- **Idea:** the masked-KID loss is in the background (A12 masks out the object). Two protections are added to the E34 combination:
  - `mask`: the 674/449 nudge changes are multiplied by the edit region M;
  - `anchor`: the latent outside M is reset to the plain student path before the 674 and 449 steps.
  - `both` combines them.
- **Grid:** 3 bases × {none, mask, anchor, both}.
- **Tuning set:** the 256 E22 fresh rows, because A14 showed 64-row dev masked KID did not predict fresh rows. The selection requires 10% margins on the limits, CLIP ≥ 0.96, and beating E22 M1.
- **Stage 2:** STUDY1 rows 256–511, new and asserted disjoint, with the teacher stores, M1, `tdm_plain` and the selected configuration generated in the same jobs.
- **Code:**
  - `pusheval`: `parse_combo` region suffix, `run_combo` region options, `E35_GRID`, `select35`, `decide35`;
  - `run.py`: `push --part e35|e35-confirm`, `confirm_rows`, `push-aggregate --unit e35|e35-confirm`.
- **Verification:** `E35Tests` (names/stages/rows, region mechanics, selection margins, decision); full suite 472 OK, 1 skipped.
- **Jobs:** 8999647–8999649 failed at startup (short commit hash passed to the immutability check; nothing ran). Resubmitted as 8999688–8999690 (commit ccfca12, full hash).
- **Next:** `push-aggregate --unit e35` from the E35 worktree; commit `selection.json`; submit Stage 2.

## 2026-11-28 — A14 complete: E34's realism cost vs M1 is real but small; the guided teacher also misses the masked limit

- **Job:** 8998582, scc-503 L40S, 475 s, exit 0. The report is at `experiments/A14-fresh-masked-kid/final-report/report.json`.
- **Pipeline:** valid. The cosine gap is 1.2e-7, and the E34 masked KID is reproduced (gap 3e-16). 256 rows × 3 replicates.
- **Results (fresh rows; point [95%]; vs M1 [95%]):**

  | Row | KID excess (limit 0.006848) | vs M1 | Masked KID (limit 0.0073) | vs M1 |
  |---|---|---|---|---|
  | tdm_plain | 0.00266 [0.00215, 0.00345] | −0.00056 [−0.00179, −0.00021] | 0.00583 [0.00495, 0.00700] | −0.00060 [−0.00309, +0.00096] |
  | M1 | 0.00322 [0.00291, 0.00464] | — | 0.00643 [0.00507, 0.00906] | — |
  | E34 combo_late_n2_e030_p100 | 0.00500 [0.00458, 0.00686] | **+0.00177 [+0.00115, +0.00280]** | 0.00902 [0.00722, 0.01238] | **+0.00259 [+0.00069, +0.00487]** |
  | guided teacher | 0.00192 [0.00168, 0.00306] | −0.00130 [−0.00200, −0.00080] | 0.00735 [0.00583, 0.00994] | +0.00092 [−0.00085, +0.00262] |

- **Reading (registered):** E34 − M1 masked KID has lower95 > 0, so E34 really is worse than M1 at the edit area on fresh rows. It is also worse on unmasked KID, while still within that limit.
- **Context:**
  - The E34 masked-KID interval crosses its limit; it is not entirely above it.
  - The guided teacher itself, the target behaviour, has masked KID 0.00735, above the 0.0073 limit, with an interval that also crosses it. So the dev-derived masked limit is about at the teacher's own level on fresh rows.
  - This is a report only: the E34 `not_confirmed` decision stands.
- **Next:** the user decides.

## 2026-11-28 — A14 registered and submitted (fresh masked KID check)

- **Branch:** `A14-fresh-masked-kid`; E34 merged into `main` as 9ea7435. Spec: `experiments/A14-fresh-masked-kid/spec.md` (def7c05). User: "yes run the check".
- **Code:** `pixart/kid_ci.py` gains `--unit a14` (`layout`, `fresh_rows`): the A13 bootstrap on the E22 fresh rows, comparing E34 `combo_late_n2_e030_p100` with M1, `tdm_plain` and the guided teacher. A13 behaviour is unchanged. The pipeline check must reproduce the E34 masked KID 0.009022. Job script: `scripts/active/run_a14_scc.sh`.
- **Verification:** `tests.pixart.test_kid_ci` 5 OK; the real fresh-row layout loads 256 rows per replicate, with boxes consistent across stores.
- **Job:** 8998582 (commit a97760c).
- **Next:** read `results/A14-fresh-masked-kid/report.json` and record it.

## 2026-11-28 — E34 Stage 2 complete: NOT CONFIRMED (placement clearly beats M1; masked KID fails)

- **Jobs:** 8995948, 8995949 and 8995950, `replicate_completed` (347/322/386 s), commit 27665a5. The report is at `experiments/E34-softened-combination/final-report/fresh-report.json` (`push-aggregate --unit e34-fresh`).
- **Fresh rows (256 E22 rows × 3 replicates), combo_late_n2_e030_p100 vs E22 M1:**
  - pooled IoU≥0.5: **76.3** vs M1 60.9, a difference of **+15.4 [+11.2, +19.8]** (paired prompt-cluster bootstrap, 10k resamples, seed 19). Per-replicate 76.3 ± 4.1.
  - CLIP ratio 0.954 (passes ≥ 0.95, narrowly); KID excess 0.0050 ± 0.0010 (passes ≤ 0.006848).
  - **masked KID 0.0090 (fails ≤ 0.0073).**
  - Generation 0.52 s per image.
- **Outcome under the registered rule: `not_confirmed`.** The placement condition holds by a wide margin, but one of the three quality conditions fails. Per the spec, there is no further tuning on these rows.
- **Not reported:** the A13-style KID difference vs M1, which the spec lists, is not in the aggregate output. M1's own masked KID on the fresh rows was not computed, so whether M1 itself meets the dev-derived 0.0073 limit on fresh rows is unknown.
- **Next:** the user decides. Options: an analysis unit that computes M1's fresh masked KID with an interval, or a new configuration, which would need a new unseen prompt set.

## 2026-11-28 — E34 Stage 1 complete: selected combo_late_n2_e030_p100 (dev 77.6, passes quality)

- **Jobs:** 8995786, 8995787 and 8995788, `replicate_completed` (1085/886/1027 s). The Stage 1 report is committed at `experiments/E34-softened-combination/final-report/stage1-report.json`, and `selection.json` is committed **before Stage 2**.
- **Dev grid (pooled IoU≥0.5; M1 = 66.1):** 10 of 16 configurations pass quality.
  - The best passing configurations, both at 77.6 (+11.5 vs M1):
    - **combo_late_n2_e030_p100:** CLIP 0.971, KID **0.0068** (limit 0.006848), masked KID 0.0056, vs M1 [+5.7, +17.7];
    - **combo_full_n2_e030_p075:** CLIP 0.976, KID 0.0054, masked KID 0.0053, vs M1 [+6.2, +17.2].
  - Other passing configurations range from 69.8 to 76.0.
  - The highest-placing configurations (81.2 and 78.6) fail quality.
- **Selection (registered rule):** highest IoU among quality-passing configurations; ties go to fewer nudges, then `late`. This selects **combo_late_n2_e030_p100**.
  - **Caveat:** its dev KID sits just under the limit (0.00682 vs 0.00685). The tied `full_p075` is cleaner on KID, but the rule chooses `late`.
  - These are dev tuning numbers, the best of 16 configurations, so they are optimistic.
- **Next:** Stage 2, the selected configuration once on the 256 E22 fresh rows × 3 replicates, compared with E22 M1.

## 2026-11-28 — E34 implemented; Stage 1 submitted

- **Code:**
  - `pusheval`: `combo_name` and `parse_combo` (E32 names map to n = 2, η = 0.06, scale = 1.0); `nudge_n`; a generalised `run_combo` (n, η, push scale, late or full); `E34_GRID` (16 configurations) and `E34_METHODS`; `select34`, the registered selection rule.
  - `run.py`:
    - `push --part e34` (dev grid) and `e34-fresh` (the fresh stage, on the E22 rows and teacher stores);
    - `push-aggregate --unit e34`, which writes `experiments/E34-.../selection.json`, and `--unit e34-fresh`.
  - `source_hashes` now skips registered unit files that do not exist yet. This fixes the cause of the E32 startup failure.
- **Verification:** `E34Tests` (grid and names, combination factors, selection with a quality-failing best configuration and with none passing). `tests/pixart/test_push.py` 26 OK. Full suite 467 OK, 1 skipped.
- **Approval:** user: "try 1". It covers Stage 1 and the single Stage 2 confirmation.

## 2026-11-28 — E32/E33 merged; E34 softened combination registered

- **Merge:** `E32-combined-and-outcome-push` merged into `main` as 32773de.
- **E34** (branch `E34-softened-combination`; spec `experiments/E34-softened-combination/spec.md`). User: "try 1".
  - **Stage 1:** a 16-configuration dev grid (structure × nudges per step × η × push scale), selecting the best quality-passing configuration.
  - **Stage 2:** that configuration is run once on the 256 E22 fresh rows against E22's M1.
- **Next:** implement and test, then run Stage 1.

## 2026-11-28 — E33 complete: NEGATIVE at the training stage (no held-out improvement; 2 of 3 runs diverged)

- **Jobs:**
  - 8992836 (student 2) completed 12,000 examples.
  - 8992834 (s0) and 8992835 (s1) stopped with `nonfinite_outcome_loss` at about 10,500 and about 6,000 examples.
- **Training report:** `experiments/E33-outcome-trained-push/final-report/training-report.json`.
- **Held-out outcome loss** (300 held-out examples per student): for **all three students the best checkpoint is the initial one (seen = 0)**, i.e. identical to E31 big_all. The fine-tuning never lowered the held-out total.
  - **s2:** total 3.543 → 3.547 at the end; energy 1.88 → 2.20 (placement worse); scene 0.147 → 0.053; teacher term 0.38 → 1.63.
  - **s0 and s1:** the same direction before diverging.
- **Reading:**
  - Under the registered weights (λ_s = 10, λ_a = 0.5), training mainly shrank or reshaped the push to cut the scene change outside M. Meanwhile the student's box energy rose, and the network drifted from the teacher push.
  - The energy gradient through the 3 student passes did not improve placement on held-out examples.
  - Training was also numerically unstable (2/3 NaN).
- **Dev evaluation not run:** the selected checkpoints are the unchanged E31 networks, so `net_outcome` would equal `net_big_all` (66.7). The registered selection rule makes the outcome stop_negative.
- **Next:** user decision.

## 2026-11-27 — E32 complete (placement up strongly, quality fails); E33 pilot measured

- **E32** (jobs 8992486–8992488; aggregate committed at `experiments/E32-network-plus-m1/final-report/aggregate-report.json`).
  - IoU≥0.5 (dev 64 × 3), with CLIP / KID / masked KID / S / s per image:

| Method | IoU≥0.5 | CLIP | KID | Masked KID | S | s/img |
|---|---|---|---|---|---|---|
| combo_full | **81.2 ± 1.6** | 0.920 | 0.0118 | 0.0212 | 0.454 | 0.64 |
| combo_late | **75.5 ± 3.9** | 0.942 | 0.0091 | 0.0085 | 0.561 | 0.51 |
| net_big_all | 66.7 | 0.985 | 0.0080 | 0.0062 | 0.666 | 0.29 |
| M1 | 66.1 | 0.980 | 0.0057 | 0.0062 | 0.540 | 0.49 |
| tdm_plain | 16.7 | — | — | — | — | — |

  - **vs M1:** combo_full **+15.1 [+8.3, +22.4]**; combo_late **+9.4 [+3.1, +16.1]**.
  - **Rule:** neither "beats M1", because both fail every quality limit.
  - **Reading:** the learned push and M1's nudges are complementary for placement, but stacking them adds too much guidance and crosses the quality wall. This is the same pattern as stronger nudges in E23, and as the two-push oracle mask2 at 82.3 in E27.
- **E33 pilot** (job 8992451, student 0, 200 examples, 20 held-out):
  - 0.31 s/example including held-out evaluations; peak GPU 11.6 GB; setup 97 s.
  - Held-out outcome loss 3.710 → 3.768 after 200 examples: no change expected at this size. Components: energy about 2.07, scene about 0.14 (×10), teacher about 0.47 (×0.5).
  - **Extrapolation:** 12,000 examples plus 8 held-out evaluations of 300 examples is about 1.2 GPU-h per student, about **3.6 GPU-h for 3 students**. That is below the 15 GPU-h limit.
- **Next:** the user's go for the E33 full training (3 jobs), then the E33 dev evaluation.
- **Approval (2026-11-27):** user: "yes" (full training and dev evaluation).

## 2026-11-27 — E32 failed at startup; rerun from db5b48a

- **Jobs 8992440–8992442** failed after about 60 s with `FileNotFoundError` on `experiments/E33-outcome-trained-push/config.json`.
  - **Cause:** `run.source_hashes` fingerprints the spec and config of every registered push unit, and E33's config did not exist yet at commit 3d95ffd.
  - No GPU work was done.
- **Fix:** the failed folders were moved to `replicate-*-failed-startup`, and the jobs were resubmitted from db5b48a, which has the E33 config and unchanged E32 code.
- **Follow-up:** `source_hashes` should tolerate registered units whose config is not written yet.

## 2026-11-27 — E33 implemented; pilot submitted

- **Code:**
  - `response_unet/outcome.py`:
    - lazy per-file examples for student r; held-out 3,687–4,095;
    - `StudentPath` (differentiable frozen-student passes 674/449/224, with box energy from the student's cross-attention);
    - `outcome_loss` (energies + λ_s × scene term outside M + λ_a × the E28 teacher regression loss);
    - resumable `train`, which keeps the best held-out checkpoint.
  - `pusheval`: `net_outcome` and `decide33`.
  - `run.py`: `push --part e33-pilot | e33-train | e33`. E33 training uses its own soft stop (82,800 s) under h_rt 24 h.
- **Verification:** `E33Tests` (student file mapping, train/held-out split, scene term, gradient reaching the network through a stand-in path, part parsing). `tests/pixart/test_push.py` 23 OK.
- **Pilot:** student 0, 200 examples, 20 held-out. It measures s/example and memory. The full training (3 students) is confirmed with the user after the pilot.

## 2026-11-27 — E32 implemented and submitted

- **Code:**
  - `pusheval.run_combo`: `combo_late` and `combo_full`, built from the existing `nudged`, `student_step`, `inputs674` and `predict`.
  - `E32_METHODS` and `decide32`.
  - `run.py`: `push --part e32` and `push-aggregate --unit e32`.
  - `experiments/E32-network-plus-m1/config.json` and `approval.json`.
- **Verification:** `E32Tests`: the call order, the fact that the network sees the M1-nudged start in `combo_full`, and `decide32`.

## 2026-11-27 — E31 merged; E32 (network + M1) and E33 (outcome-trained push) registered

- **Merge:** `E31-larger-push-network` merged into `main` as 6894945.
- **User:** "no more fable"; "ok try a and b".
- **E32** (`experiments/E32-network-plus-m1/spec.md`): two combinations of the E31 push with M1 nudges, `combo_late` and `combo_full`. No training. The rule: beat M1 with quality.
- **E33** (`experiments/E33-outcome-trained-push/spec.md`):
  - fine-tune E31 big_all per student on the student's own outcome: box energy over its 3 passes, plus a scene-preservation term, plus an anchor to the teacher push;
  - pilot first;
  - the rule: beat M1 with quality.
- **Deviation:** two units on one branch, so that E32 can run while E33 is being built.

## 2026-11-27 — E31 complete: STOP (registered rule). More data improved fit, not placement

- **Jobs:** 8991849, 8991850 and 8991851, `replicate_completed` (493/491/415 s). Aggregate committed at `experiments/E31-larger-push-network/final-report/aggregate-report.json`.
- **IoU≥0.5 (dev, 64 × 3):**
  - b_mask 72.9; M1 66.1.
  - **net_big_all 66.7 ± 3.6:** CLIP 0.985, **KID 0.0080 (limit 0.0068)**, masked KID 0.0062, S 0.666, 0.29 s/img. vs M1 **+0.5 [−6.8, +7.8]**; vs net_e28 +1.0 [−3.6, +5.7].
  - net_e28 65.6 (KID 0.0074).
  - net_base_all 62.5 (KID 0.0072, masked KID 0.0043).
  - net_big_4k 61.5 (KID 0.0071).
  - ctl 46.9; plain 16.7.
- **Levers vs net_e28:** data (net_base_all) −3.1 [−7.8, +1.6]; capacity (net_big_4k) −4.2 [−9.9, +1.6]; both +1.0 [−3.6, +5.7]. None is significant.
- **Rule outcome:** net_big_all does not beat M1 (lower95 −6.8) and fails KID. **Outcome: stop_negative.** E29 and E30 are not run.
- **Observation:** the held-out fit improved clearly with 3× the prompts (loss 0.41 → 0.375, explained energy 0.11–0.17 → 0.18–0.22), but dev placement did not move, and every learned variant sits at KID 0.0071–0.0080. Better regression fit of the push does not turn into placement above M1 here.
- **Next:** user decision.

## 2026-11-27 — E31 training complete (5 models); dev evaluation submitted

- **Jobs:** 8768960–8768964, all exit 0, 1,438–2,533 s. Peak memory about 93 GB, so the 128 GB request (16 slots) was needed.
- **Held-out fit** (the same held-out prompts as E28, 3,687–4,095; E28 net_full_s0–s2 had loss 0.407–0.413, cosine 0.618–0.623, explained 0.112–0.171):

| Model | Held-out loss | Best epoch | Cosine | Explained | Size ratio |
|---|---|---|---|---|---|
| big_all_s0 | 0.3756 | 8 | 0.651 | 0.216 | 0.94 |
| big_all_s1 | 0.3761 | 6 | 0.652 | 0.185 | 0.99 |
| big_all_s2 | 0.3757 | 7 | 0.652 | 0.175 | 1.00 |
| base_all_s0 | 0.3746 | 6 | 0.653 | 0.202 | 0.96 |
| big_4k_s0 | 0.4097 | 25 | 0.621 | 0.138 | 0.96 |

- **Reading:**
  - Three times as many prompts improves held-out fit for both widths: loss −0.035, cosine +0.03, explained energy about +0.06.
  - Width alone does not (big_4k ≈ E28's net_full).
  - The big network on all data is no better than the base one on all data.
- **Next:** E31 dev evaluation (3 jobs), under the existing approval.

## 2026-11-19 — E31 training resubmitted: the memory request had made the jobs unschedulable

- **Problem:** jobs 8760589–8760594 sat in the queue for about 6.5 h.
  - On SCC, `-l mem_per_core=16G` selects nodes whose memory per core is at least 16 GB; it does not reserve memory.
  - L40S nodes have 251 GB over 32 cores, about 7.8 GB/core, so no node matched.
- **Fix:** cancelled, and resubmitted with `-pe omp 16` at the default 8 GB/core, which gives 128 GB. Same commit (7712fae), runs and 24 h walltime.
- **Lesson:** request memory on SCC through the slot count, not `mem_per_core`.

## 2026-11-19 — E31 extension data complete; training awaits approval

- **Jobs:** the 12 extension shards (8755641–8755652) are all `replicate_completed`, at 2,432–2,798 s each, about 8.6 GPU-h in total.
- **Output:** 4 × 682 + 8 × 683 = **8,192 new prompt files**. With M3 that makes **12,288 prompts**, 23 GB total under `results/M3-first-push-training-data`.
- **Next:** E31 training. 5 models, one per job, `h_rt=24:00:00`, with more memory requested because the data load is about 3× E28's. Needs user approval.
- **Approval (2026-11-19):** user: "yes" (training and the dev evaluation that follows).

## 2026-11-18 — Artifact cleanup (226 GB → 91 GB); E31 data build approved and submitted

- **Cleanup:** user-requested. Record and recreation guide: `docs/operations/artifact-cleanup-2026-11-18.md`.
  - **Deleted (60 git-ignored paths):** old results (MNIST phase, E10, E11, E13, E15–E18, E20, E21, E23–E27, A1–A13, STUDY1, M2, CHORE1, presentation); failed and cancelled run folders; the M3 pilot; E12 `conditioning.sqlite`, `student-images` and `demo`; all old execution worktrees.
  - **Kept:** E12 students, E14, E19, E22, E28, the M3 shards (reused by E31), `hf_cache`, and every committed report.
- **E31 approval (data only):** "And let's start this data set building thing." Jobs request `h_rt=24:00:00`, the SCC per-GPU-job limit, as the user instructed. `run.py` still soft-stops at 10,200 s and resumes. Training and evaluation need a separate approval.
- **Full test suite:** the run before the cleanup was killed by its own 25-minute timeout. The login node's load average was about 17 and tests are capped at 2 cores. `tests/pixart/test_push.py` 18/18 OK. The rerun with a longer timeout passed: OK, 1 skipped (STUDY1 GLIGEN cache, deleted earlier).

## 2026-11-18 — E31 implemented; awaiting compute approval

- **Code:**
  - `pushdata`: `ext_shard_indices` and `ext_shard_replicate` (12 extension shards over prompts 4,096–12,287, one student per job).
  - `pushnet`:
    - `WIDTHS` (base, and big = (128, 256, 512, 512) with 4 cross-attention blocks);
    - `split` with a fixed held-out range and a `train_max` (4k) scope;
    - `parse_runs` with optional width and data fields; the `--unit e31` training CLI;
    - `load_model` reads the width from the saved metadata.
  - `pusheval`: `E31_METHODS` (net_e28 re-evaluation, net_base_all, net_big_4k, net_big_all) and `decide31` (primary vs M1 plus quality; lever bootstraps vs net_e28).
  - `run.py`: `e31-data-shard-K` (verifies that the pool prefix equals M3's) and `e31` evaluation; `push-aggregate --unit e31`.
  - `run_push_scc.sh`: `PUSH_UNIT` passthrough.
  - `experiments/E31-.../config.json`: n_pool 12288; held-out 3687–4095; max_epochs 60; patience 8.
- **Verification:** `tests/pixart/test_push.py` 18 tests OK (adds extension shards, fixed held-out and 4k scope, big-width forward, `decide31`, the 6-field run list). The full suite is running.
- **Plan for runs:**
  - 12 data jobs (about 45 min each);
  - then 5 training jobs, one model each, with an 8 h walltime because the big model on 3× the data may exceed 3 h;
  - then 3 evaluation jobs.

## 2026-11-18 — E31 registered: more prompts (12,288) and a larger PushNet

- **Merge:** `M3-learned-push-pipeline` merged into `main` as 5508aaf.
- **E31** (branch `E31-larger-push-network`): spec `experiments/E31-larger-push-network/spec.md`.
  - **Data:** 8,192 new train2017 prompts. The pool prefix equals M3's (verified on CPU). Built in 12 extension shards.
  - **Models:** base vs big width, and 4k vs all data. The primary is `big_all` (3 seeds).
  - **Rule:** `net_big_all` must beat M1 (lower95 > 0) and pass quality. If it does, E29 continues with it; if not, stop and attribute the effect to data or capacity.
- **Estimate:** about 16–19 GPU-h (ceiling 25) and about 16 GB of disk.
- **Next:** implement, then ask for user approval of the compute.

## 2026-11-18 — Merging M3-learned-push-pipeline; next: E31 (more data and a bigger network)

- **Merge:** `M3-learned-push-pipeline` goes into `main`. M3 and E28 are complete. E29 and E30 are registered but not run: E28's rule stopped the line.
- **User decision:** "try 2", meaning improve how well the network copies the push, through more prompts and a larger network. This is registered as E31 on a new branch.

## 2026-11-18 — E28 complete: STOP (registered rule). net_full ties M1; fails KID by 0.0006

- **Jobs:** 8755028, 8755029 and 8755030, `replicate_completed` (697/588/591 s). Aggregate committed at `experiments/E28-first-push-network/final-report/aggregate-report.json`.
- **IoU≥0.5 (dev, 64 × 3), with CLIP / KID / masked KID and paired differences:**
  - b_mask 72.9; oracle_ds (the exact d through the output form) 72.4, vs b_mask −0.5 [−4.2, +2.6]. So the half-resolution direction plus size form costs nothing.
  - M1 66.1.
  - **net_full 65.6 ± 4.1:** CLIP 0.982, **KID 0.0074 (limit 0.0068)**, masked KID 0.0056, S 0.663, **0.28 s/img** (M1 0.48). vs M1 −0.5 [−8.3, +6.8]; vs ctl +18.8 [+11.5, +26.0]; vs oracle_ds −6.8 [−12.0, −2.1].
  - Ablations: abl_n674 65.1, abl_none 64.6 (KID 0.0077), abl_n899 63.0.
  - Curve: ¼ 57.8, ½ 63.5, full 65.6.
  - ctl_mask_e120 46.9; tdm_plain 16.7.
- **Rule outcome:** the continue rule fails on quality only: it beats the control (lower95 +11.5) and reaches 65.6 ≥ 62, but KID is 0.0074 > 0.0068. The flat-curve rule is false. **Outcome: stop_negative. E29 and E30 are not run.**
- **Observations:**
  - The learned push matches M1's placement at about 60% of M1's generation time, with a higher scene score and a lower masked KID, but it does not beat M1.
  - The nudge inputs make little difference at generation (abl_none 64.6 vs net_full 65.6), even though they mattered for held-out fit.
  - A13 showed that single-row KID intervals are wide (M1's own interval spans the limit). No limit is changed here.
- **Next:** user decision.

## 2026-11-18 — E28 dev evaluation: name-clash bug fixed; reruns submitted

- **Job 8754788 (replicate 0)** failed after 463 s with `AttributeError: 'PosixPath' object has no attribute 'shape'`.
  - **Cause:** `PushEvalBackend.model(...)`, the network loader, was shadowed by the instance attribute `model` (the frozen teacher transformer). So the teacher was called with a path.
  - **Fix:** renamed to `push_model`. Regression test `BackendNameTests`.
- **Jobs 8754789 and 8754790** were cancelled because they would hit the same bug.
- **Partial result folders** were moved aside (`replicate-*-failed/cancelled-*`) so the reruns start from a clean store.

## 2026-11-18 — E28 training complete (8 models); dev evaluation submitted

- **Held-out fit** (training-pool held-out prompts; cosine = M₃₂-weighted direction cosine; explained = 1 − ‖M(Δ−d)‖²/‖Md‖²; references: other-noise d cosine 0.514 / explained −0.029, scalar×nudge899 explained 0.099):

| Model | Held-out loss | Best epoch | Cosine | Explained | Size ratio |
|---|---|---|---|---|---|
| net_q_s0 (¼) | 0.463 | 9 | 0.570 | 0.051 | 0.95 |
| net_h_s0 (½) | 0.437 | 16 | 0.593 | 0.076 | 0.98 |
| net_full_s0 | 0.413 | 5 | 0.618 | 0.112 | 0.99 |
| net_full_s1 | 0.409 | 14 | 0.620 | 0.155 | 0.95 |
| net_full_s2 | 0.407 | 9 | 0.623 | 0.171 | 0.94 |
| abl_none_s0 | 0.478 | 12 | 0.553 | 0.003 | 0.97 |
| abl_n899_s0 | 0.412 | 5 | 0.620 | 0.108 | 1.00 |
| abl_n674_s0 | 0.473 | 18 | 0.558 | 0.038 | 0.94 |

- **Reading of the fit numbers:**
  - The fit improves with more data.
  - The 899 nudge carries most of the nudge information; the 674 nudge alone is close to no nudge.
- **Next:** E28 dev generation (`push --part e28`), one job per replicate.

## 2026-11-18 — E28 training: comma bug truncated run lists; fixed and resubmitted

- **Jobs:** 8752459, 8752460 and 8752461 exited 0 but each trained only its first model (net_q_s0, net_full_s1, abl_none_s0).
  - **Cause:** SGE `qsub -v` splits on commas, so the comma-separated `PUSH_RUNS` kept only its first entry.
  - **Fix:** `pushnet.parse_runs` uses '+' and rejects commas. Regression test `RunListTests`.
  - The three trained models are valid and kept; the CLI skips any model already saved.
- **Held-out fit so far:**
  - **net_full_s1:** held-out loss 0.409; cosine 0.620 vs 0.514 for the other-noise d; explained energy 0.155 vs 0.099 for scalar×nudge and −0.029 for other-noise; size ratio 0.95.
  - **net_q_s0:** cosine 0.570, explained 0.051.
  - **abl_none_s0:** cosine 0.553, explained 0.003.
- **Resubmitted:** net_h_s0, net_full_s0, net_full_s2, abl_n899_s0, abl_n674_s0.

## 2026-11-18 — M3 full build complete (Stage 1); E28 training submitted

- **M3 shards:** 8595940–8595945, all `replicate_completed`, exit 0. Each took 2,355–2,604 s (about 4.2 GPU-h in total, against the pilot's estimate of about 6.4).
- **Output:** 683 + 683 + 683 + 683 + 682 + 682 = **4,096 prompt files**, 7.8 GB (`results/M3-first-push-training-data/shard-*`). The nudges are stored in float32.
- **Next:** E28 training per the spec. Three jobs: curve (¼, ½, full; seed 0); full-size seeds 1–2; ablations none, n899 and n674 (seed 0). These were approved under "start runs".

## 2026-11-12 — M3 pilot complete; nudges now stored in float32; full build submitted

- **Pilot:** job 8595801, L40S, 495 s (150 s of setup), replicate_completed. Report committed at `experiments/M3-first-push-training-data/pilot-report.json`.
  - **Cost:** 64 prompts in about 345 s, so **5.4 s/prompt**. Disk is 1.73 MB/prompt.
  - **Extrapolation to 4,096 prompts:** about 6.1 GPU-h plus setup, so **about 6.4 GPU-h** (under the 12 GPU-h report-first limit) and about 7.1 GB.
  - **Alternative box present:** 96.9% of prompts.
  - **Teacher box-energy drop** (unguided − guided at 674):
    - real box: mean 0.258, median 0.256, 10–90% range 0.109–0.383; none ≤ 0 (n = 128);
    - alternative box: mean 0.257, median 0.264, range 0.113–0.378; none ≤ 0 (n = 124).
    - So the teacher moves attention toward the box in every pilot example, for both box types.
- **Fix before the full build:** the student nudges have magnitudes around 1e-4 and lose precision in fp16, so they are now stored as float32. This adds about 15% to disk. Test `test_nudges_keep_precision` covers it. The pilot directory kept its fp16 nudges; it is not used for training.
- **Next:** the 6 shard jobs (shard k uses the replicate k mod 3 student), about 65 min each.

## 2026-11-12 — Learned-push pipeline implemented (M3, E28, E29, E30); approved; runs start with the M3 pilot

- **Code:**
  - `response_unet/pushdata.py`:
    - train2017 pool through `annotations.records`, with val2017 disjointness asserted;
    - alternative-box rule; shards; held-out split;
    - `PushDataBackend`: `inputs674` and `inputs449`, which are the same student-input functions used at generation; `teacher_pair` (guided − unguided plus teacher box energies); `example`; `example449`;
    - resumable per-prompt `build`; `pilot_report`.
  - `response_unet/pushnet.py`:
    - targets (size and half-resolution direction) and reconstruction;
    - `PushNet` (conv U-Net, T5 cross-attention at the 8×8 bottleneck, object-token FiLM, direction and size heads);
    - data loading; nudge-variant masking; training with held-out selection; fit check against the zero, scalar×nudge and other-noise references;
    - save/load; generation-time `predict`; training CLI.
  - `response_unet/pusheval.py`:
    - `PushEvalBackend` (oracle_ds, network methods, net1_exact2, net12, plus references);
    - generic `execute` (scores, masked KID, S);
    - `decide28`, `decide29`, `decide30` (the registered rules); `frozen_first` (held-out loss only).
  - `run.py`: `push --part {m3-pilot, m3-shard-K, e28, e29-data-shard-K, e29, e30}` and `push-aggregate --unit`.
  - `scripts/active/run_push_scc.sh` (PUSH_MODE=generate|train).
  - Configs and approvals for all four units.
- **Real-data check (CPU):** `train_pool(4096)` returns 4,096 rows in 23 s. 3,972 (97%) have a valid alternative box. Pool id-list SHA-256 prefix 0765193d06dc. Disjointness from val2017 is asserted.
- **Verification:**
  - `tests/pixart/test_push.py`, 9 tests OK: pool and box rules, splits and shards, push-part parsing (which caught a real `m3` parsing bug), reconstruction size and mask, PushNet training/fit/save/load/predict on CPU, variant zeroing, and the E28/E29/E30 decisions plus `frozen_first`.
  - Full offline suite 452 OK, 1 skipped (the GLIGEN cache was removed in the cleanup).
- **Approval:** user: "yes yes build all stages theen start runs". Runs proceed stage by stage under each unit's registered rule. The M3 full build is reported to the user first if the pilot extrapolation exceeds 12 GPU-h.

## 2026-11-12 — M3/E28/E29/E30 registered (learned-push pipeline, Stages 1–4)

- **Branch** `M3-learned-push-pipeline`, from `main` fb9a7d1.
- **Specs, committed before any code:**
  - `experiments/M3-first-push-training-data/spec.md`: train2017 data for prompt variety; pilot, then 6 shards.
  - `experiments/E28-first-push-network/spec.md`: PushNet with text cross-attention and object-token FiLM, a direction field plus a size head; learning curve; nudge ablations; output-form oracle; continue and flat-curve rules.
  - `experiments/E29-second-push-network/spec.md`: second push trained on targets from the network-corrected state, with M recomputed at 449; `net1_exact2` separation row.
  - `experiments/E30-learned-push-fresh-confirmation/spec.md`: fresh rows, compared against E22 M1.
- **Deviation:** four units on one branch. The user asked for all stages to be built before running ("build all stages then start runs"). Runs still stop at each unit's registered rule.

## 2026-11-12 — A13 complete: mask2's KID failure is real; other rows' intervals straddle the limits

- **Job:** 8595587 (L40S, 122 s, exit 0). The pipeline check is valid: recomputed features match the stored ones (max cosine gap 1e-7). Report: `experiments/A13-kid-uncertainty/final-report/report.json`.
- **KID excess, point [95% CI]; limit 0.006848:**
  - tdm_plain 0.0025 [0.0010, 0.0044]: below the limit.
  - M1 0.0057 [0.0050, 0.0101]: across.
  - b_mask 0.0055 [0.0050, 0.0096]: across.
  - **mask2 0.0099 [0.0085, 0.0169]: entirely above.**
  - mask_k2_s075 0.0069 [0.0059, 0.0119]: across.
  - Guided teacher reference 0.0033 [0.0025, 0.0073]: across.
- **Masked KID; limit 0.0073:** every row is across the limit except **mask2 0.0117 [0.0088, 0.0208], entirely above.**
- **Paired vs M1:**
  - KID: mask2 **+0.0043 [+0.0020, +0.0086]**; b_mask −0.0001 [−0.0028, +0.0022]; mask_k2_s075 +0.0013 [−0.0010, +0.0039]; plain −0.0032 [−0.0078, −0.0021].
  - Masked KID: mask2 **+0.0055 [+0.0015, +0.0109]**; b_mask +0.0000 [−0.0035, +0.0031].
- **Caveat:** the single-row intervals are skewed upward. The point estimate sits near the lower bound for most rows, likely because resampling with duplicate-pair exclusion lowers the effective sample size. The paired differences vs M1 are less affected.
- **Note:** after the storage cleanup, the full suite reports 1 skipped test: STUDY1's GLIGEN scheduler test, whose model cache was deleted.
- **Next:** Stage 1 (training data) spec.

## 2026-11-12 — A13 implemented; awaiting approval

- **Code:**
  - `src/guidance_benchmark/pixart/kid_ci.py`:
    - masked features via the A12 masking;
    - a paired prompt-cluster bootstrap of KID excess (U-statistic, same-row within-set pairs dropped);
    - intervals, position relative to each limit, and paired differences vs M1.
  - `scripts/active/run_a13_scc.sh` (1 L40S, 1 h).
- **Verification:** `tests/pixart/test_kid_ci.py`, 3 tests OK.
  - The full-sample point estimate equals the official KID.
  - Duplicate pairs are excluded.
  - Position labels are correct.
  - The entrypoint `--help` test passes.
  - Full offline suite OK.
- **Approval (2026-11-12):** user: "approve".
- **Next:** user approval of the 1-job run.

## 2026-11-12 — E27 merged; staged plan approved; A13 KID uncertainty registered (Stage 0)

- **Merge:** `E27-stronger-masked-target-headroom` merged into `main` as 0070c4c (`--no-ff`). It had been verified on the branch at 440/440.
- **Staged plan** (approved by the user; reviewed by fable-driver, amendments adopted):
  - Stage 0: KID intervals.
  - Stage 1: train2017 training data built for prompt variety.
  - Stage 2: first-push network, learning curve and ablations.
  - Stage 3: second push as a correction.
  - Stage 4: fresh confirmation.
  - Each stage gets its own spec and compute approval, and stops and reports.
- **A13** (branch `A13-kid-uncertainty`): spec `experiments/A13-kid-uncertainty/spec.md`. Paired prompt-cluster bootstrap intervals for KID excess and masked KID on the E27 student rows, plus the guided teacher reference, with paired differences vs M1. One short GPU job recomputes the masked features.
- **Next:** implement and test, then ask for job approval.

## 2026-11-12 — E27 complete: route "ceiling_about_b_mask_no_training"; Part 2 quality-limited

- **Jobs:** 8591487, 8591488 and 8591489, all `replicate_completed` (1182/1170/957 s, L40S).
- **Committed copies:** `experiments/E27-.../final-report/aggregate-report.json` and grids `grid-rep0-rows{0-7,8-15}.png`.
- **Part 1 (candidate `mask_k2`, the higher of k2/k3): no_headroom.**
  - 74.0 ± 3.9; vs b_mask +1.0 [−5.7, +7.8]; vs M1 +7.8.
  - Fails quality: CLIP 0.950 (limit 0.95, −0.0002), KID 0.0137, masked KID 0.0133.
  - mask_k3 70.8 (CLIP 0.902). unmask_k2 69.3 (masked KID 0.0597).
  - mask_k2_s075 75.5: clearly above M1, +9.4 [+2.1, +17.2]; KID 0.0069 and masked KID 0.0075, both just over the limits.
  - mask_k2_blur1 71.4; mask_k2_avg4 76.0 (KID 0.0093).
- **Part 2 (`mask2`): quality_limited.**
  - **82.3 ± 0.9**; vs b_mask **+9.4 [+3.6, +15.1]**; vs M1 +16.1 [+8.9, +23.4].
  - CLIP 0.959 passes; **KID 0.0099 (limit 0.0068, over by 0.0031) and masked KID 0.0117 (limit 0.0073, over by 0.0044) fail.**
  - unmask2 82.3 (masked KID 0.0252). mask2_only 64.1, passes quality, vs b_mask −8.9.
- **References:** b_mask 72.9; M1 66.1; ctl_mask_e120 46.9; tdm_plain 16.7.
- **Diagnostics:**
  - RMS(M⊙d^(k)) / RMS(M⊙d^(1)): k2 1.52, k3 1.92. Cosine with M⊙d^(1): 0.77, 0.68.
  - Fraction of energy outside M: 0.37 (k1 0.36).
  - d2: RMS ratio 1.29; fraction outside M 0.46.
  - Colour shift vs plain (RGB, inside box / outside): mask_k2 [+18.2, +8.0, −2.3] / [+10.1, +15.7, +17.0]; mask2 [+16.6, +9.8, +3.6] / [+15.0, +25.3, +20.4].
- **Reading-rule result:** neither part has headroom. Route `ceiling_about_b_mask_no_training`, so no training is proposed. Two primaries were tested without a multiplicity correction.
- **Also this session:** storage cleanup recorded above.
- **Next:** user decision.

## 2026-11-12 — Storage cleanup (user-approved): 481 GB → 217 GB

- **Deleted** at the user's request ("delete all of these"). All of it is git-ignored runtime data that no current code loads.
  - **E12 preflight checkpoints**, `results/E12-pixart-student-baselines/training/*/*/preflight` (118 GB): trial checkpoints from before the formal student training.
  - **E12 `checkpoint-slot-0.pt`** × 6 (42 GB). All six `latest.json` pointers were verified to name `checkpoint-slot-1.pt` before deletion, and the slot-1 final students are kept.
  - **Hugging Face cache:** FLUX.1-dev and FLUX.1-schnell (64 GB); GLIGEN, LCM-LoRA and InstanceAssemble (STUDY1 only); released GAD-PixArt (forbidden by the E12 rules). All are re-downloadable.
  - **`results/M2-pixart-gad-setup-tracker-fix/attempt-3`** (28 GB).
  - **`.venv-ia`** (the STUDY1 InstanceAssemble environment).
  - **STUDY1 generated PNGs** (14,660 files, 5.9 GB). The STUDY1 score and metadata files under `results/` are kept, and its reports are committed under `studies/`.
- **Kept:**
  - the PixArt teacher, RT-DETR, CLIP and taesdxl caches;
  - the E12 slot-1 students and `conditioning.sqlite` (116 GB; needed only to retrain students);
  - all other results.
- **Checks:** preflight requires only the teacher, detector and CLIP pins. E27 replicates 0–1 completed during the cleanup; replicate 2 is still queued.
- **Consequences:** the old E12 and M2 training runs can no longer be resumed or audited from their intermediate checkpoints, and STUDY1 images would need regenerating.

## 2026-11-12 — E27 implemented; awaiting approval

- **Code:**
  - `response_unet/headroom.py`: `HeadroomBackend` on `LearnBackend`.
    - Window-0 teacher with k nudges per step (each nudge recomputes the gradient), then the CFG step; unguided 674 via `advance`.
    - d2 = window-1 guided − unguided from a given 674 state, for the corrected state and the uncorrected one.
    - Part 1/2 oracles; diagnostics; `execute`; `decide` (registered per-part outcome and routing).
  - `run.py`: `e27` and `e27-aggregate`.
  - `scripts/active/run_e27_scc.sh`; `experiments/E27-.../config.json`.
- **Verification:** `tests/pixart/test_headroom.py` 3 tests OK.
  - k = 3 gives 15 nudges, all before 674, and is cached.
  - The Part 1/2 deltas are checked, including that d2 comes from the corrected vs uncorrected state.
  - Routing covers headroom, quality_limited, the two-correction network and the ceiling.
  - Full offline suite 440/440 OK (`e8_cpu_guard.py --cores 2 --tests`, 201 s).
- **Approval (2026-11-12):** user: "apprive". Jobs 8591487, 8591488 and 8591489 were submitted from `.worktrees/E27-execution-de7ee6f`.
- **Next:** user approval of 3 jobs (about 2 GPU-h, ceiling 4).

## 2026-11-12 15:23 UTC — Research survey saved as a standalone draft

- **Request / scope:** user requested deep web research across teacher–student distillation, with citations and ranking for this project. Added root `survey.md`: 133 annotated catalog entries, a 20-item ranked reading list, taxonomy, theoretical synthesis, novelty boundaries, and source/search limitations. Some entries group multiple papers; adjacent non-distillation approaches are explicitly labeled.
- **Context:** research reviewed against proposal and current E26 report at `84900c0`; GAD is Geometry-Aware Distillation and includes intermediate noisy inputs. A masked oracle is an attainable reference, not a trained method or mathematical upper bound.
- **Verification:** primary-source searches plus a separate bibliography/math review; document checks cover catalog IDs, relative links, table structure, math delimiters and unsafe completion markers. No code changed, model calls, archive access, evaluations, training, or jobs; helper commands capped to one CPU core.
- **Git / concurrent work:** no branch operations, commit, merge, push, or code edits were performed for this survey. Verification observed another agent advancing the checkout to `E27-stronger-masked-target-headroom`; its code/config/scripts/tests are unrelated and preserved. `survey.md` remains an untracked research draft, not an experiment spec or authorization. The literature ranking uses the completed E26 evidence snapshot; it does not direct or supersede E27.
- **Next:** read the P0 list and use the survey to choose a research question; any implementation/training requires its own registered unit. The survey is broad representative coverage, not every published method or an equation-level audit of every paper.

## 2026-11-12 — E26 merged; E27 stronger masked-target headroom registered

- **Merge:** `E26-masked-b-learnability-checks` merged into `main` as 92da794 (`--no-ff`). It had been verified on the branch at 437/437.
- **E27 (branch `E27-stronger-masked-target-headroom`):** spec `experiments/E27-stronger-masked-target-headroom/spec.md`. The plan came from fable-driver and was corrected after the assistant found that E24's 10/15-nudge schedule adds no nudges before 674.
  - **Part 1:** k ∈ {2, 3} nudges per window-0 teacher step, masked at 674, plus robustness variants, avg4 and an unmasked reference.
  - **Part 2:** a second masked teacher displacement at 449, computed from the corrected 674 state, plus `unmask2` and `mask2_only`.
  - **Reading rule:** headroom, no_headroom or quality_limited per part, then routing. No training.
- **Next:** implement and test, then ask the user to approve 3 jobs (about 2 GPU-h, ceiling 4).

## 2026-11-12 — E26 complete: flags regression_learnable = true; state_dependent, noise_independent, too_sharp = false

- **Jobs:** 8587786, 8587787 and 8587788, all `replicate_completed` (632/645/597 s, L40S).
- **Committed copies:** `experiments/E26-.../final-report/aggregate-report.json` and grids `grid-rep0-rows{0-7,8-15}.png`.
- **IoU≥0.5 (dev × 3 seeds), with paired differences vs M1 and vs the control ctl_mask_e120:**
  - b_mask 72.9 ± 4.5: +6.8 [+0.5, +13.0] vs M1.
  - mask_blur1 71.4: +5.2 [−1.0, +11.5] vs M1; −1.6 [−4.2, +0.5] vs b_mask.
  - mask_s075 67.7: +1.6 [−4.7, +7.8] vs M1.
  - M1 66.1.
  - mask_blur2 66.1: +0.0 [−5.7, +5.2] vs M1.
  - mask_xnoise 64.6: −1.6 [−8.9, +5.7] vs M1; +17.7 [+11.5, +24.5] vs the control; −8.3 [−14.6, −2.6] vs b_mask.
  - mask_avg4 62.5: −3.6 [−9.9, +3.1] vs M1; +15.6 vs the control; −10.4 [−16.7, −4.2] vs b_mask.
  - mask_s050 56.8: −9.4 [−16.7, −2.1] vs M1.
  - ctl_mask_e120 46.9.
  - Every oracle passes quality (CLIP ≥ 0.984, KID ≤ 0.0060, masked KID ≤ 0.0063).
- **Diagnostics (192 samples):**
  - d's per-channel offset inside the box and inside M is small next to its spread (|mean| ≤ 0.07, std 0.10–0.17), with sign agreement 0.54–0.71.
  - Cosine of d between noises inside M: 0.52 ± 0.34. The noise-averaged d explains a mean of 0.38 (median 0.53) of M ⊙ d.
  - Energy kept by blur: σ1 0.87, σ2 0.77.
  - Decoded colour shift of b_mask − plain (RGB, 0–255): inside the box +20.6 / +8.4 / +5.2; outside +15.4 / +23.7 / +20.2.
- **Next:** user decision. Training is not part of this unit.

## 2026-11-12 — E26 implemented; awaiting approval

- **Code:**
  - `response_unet/learnable.py`:
    - `LearnBackend` on `AnchoredBackend`: d per noise via window-0 `advance`; scaled, blurred, cross-noise and noise-averaged masked oracles; per-sample diagnostics;
    - `colour_shift`; `execute`; `decide`, which applies the registered reading-rule flags.
  - `run.py`: `e26` and `e26-aggregate`. The E25/E26 dispatch is merged into one if/elif chain, unchanged for E25.
  - `scripts/active/run_e26_scc.sh`; `experiments/E26-.../config.json`.
- **Verification:** `tests/pixart/test_learnable.py` 7 tests OK (parse, other-noise selection excludes the own noise, diagnostics, colour shift, oracle deltas, reading-rule flags), plus E25 tests and the entrypoint test OK. Full offline suite 437/437 OK (`e8_cpu_guard.py --cores 2 --tests`, 170 s).
- **Approval (2026-11-12):** user: "Yes". Jobs 8587786, 8587787 and 8587788 were submitted from `.worktrees/E26-execution-396d69e`.
- **Next:** user approval of 3 jobs (about 1.5 GPU-h, ceiling 3).

## 2026-11-12 — E25 merged; E26 masked-B learnability checks registered

- **Merge:** `E25-scene-anchored-response-oracles` merged into `main` as 24eff5f (`--no-ff`). It had been verified on the branch at 431/431.
- **E26** (branch `E26-masked-b-learnability-checks`): spec `experiments/E26-masked-b-learnability-checks/spec.md`. The plan came from fable-driver; the user approved preparing it.
- **Checks** (no training): the masked-B target is shrunk (0.5×, 0.75×), blurred (σ 1 and 2), taken from another noise (cross-noise), and averaged over 4 other noises.
- **Diagnostics:** per-channel offset (the red cast), noise consistency, spectrum.
- **Reading rule:** flags for regression_learnable, state_dependent, noise_independent and too_sharp_for_regression.
- **Next:** implement and test, then ask the user to approve 3 jobs (about 1.5 GPU-h, ceiling 3).

## 2026-11-12 — E25 complete: masked B passes every gate (route "1a_target")

- **Jobs:** 8586167 (Stage 0, 85 s); 8586168, 8586169 and 8586170 (replicates 0–2, about 1,400 s each), L40S.
- **Committed copies:** aggregate `experiments/E25-.../final-report/aggregate-report.json`, `stage0.json`, and the image grids `grid-rep0-rows{0-7,8-15}.png`.
- **Stage 0:** the scene score is valid. AUC 0.861; teacher reference mean S 0.616 > B 0.452; M1's dark rows flagged. τ_S = 0.481. The labels were assigned by the assistant, not rated by the owner row by row.
- **Stage 1 (dev × 3 seeds):**
  - **b_mask (M ⊙ d) 72.9 ± 4.5:** CLIP 0.988, KID excess 0.0055, masked KID 0.0062, S 0.641. vs the strongest control (ctl_mask_e120, 46.9): +26.0 [+18.7, +33.9]. vs M1 (66.1): +6.8 [+0.5, +13.0]. PASS.
  - **b_safe 77.1:** passes, +10.9 [+5.2, +17.2] vs M1. It is a selection oracle; mean selected scale ≈ 0.98.
  - **Unmasked B 71.9:** masked KID 0.0225.
  - **Anchored-teacher variants 27–65:** clean quality, but none reaches 70. **b_contrast 56.8; mean-removed variants 50–55.**
  - **Masked student-nudge controls 44–47; M1 at 899 only 46.9.**
- **Diagnostics:**
  - 35–38% of ‖d‖² lies outside M.
  - In b_contrast, the mean over other boxes explains 23–34% of d outside M.
- **Results sent to fable-driver**, numbers only, at the user's request.
- **Fix:** `pixart/kid_check.py` now parses `--help`. Without it, `test_every_subcommand_and_module_entrypoint_help` ran the real A12 analysis and stalled the suite.
- **Verification:** full offline suite 431/431 OK (`e8_cpu_guard.py --cores 2 --tests`, 648 s on a loaded node).
- **Next:** E26, no-training learnability checks for the masked-B target (requested by fable-driver, approved by the user to prepare). Spec first; jobs only after user approval.

## 2026-11-12 — E25 implemented and approved

- **Code:**
  - `response_unet/anchored.py`:
    - pure pieces: `edit_region`, `other_tokens`, `contrast_boxes`, `scene_score`, `auc`;
    - `AnchoredBackend` on `OracleBackend`: student-attention region M; E24 displacement recomputed; box-specific displacements; unguided twin with clean estimates and other-token attention; anchored teacher loop with stop rule; 1a/control/1b/1c/1d oracles;
    - `stage0`; `execute` (masked KID via the evaluator's Inception, scene score, diagnostics); `decide` (registered pass rule and routing).
  - `run.py`: `e25-stage0`, `e25`, `e25-aggregate`.
  - `scripts/active/run_e25_scc.sh`.
  - `experiments/E25-.../config.json`.
- **Verification:**
  - `tests/pixart/test_anchored.py`: 7 tests OK (naming, edit region, tokens and boxes, scene score, b/mean-removed/contrast arithmetic, control masking, pass rule and routing).
  - Full offline suite: still running at commit time on a loaded node; the result is recorded below once it finishes.
  - GPU paths (Capture with two token sets, anchored teacher loop, masked features) are untested on GPU.
- **Approval:** user: "approved". `approval.json` covers 4 jobs: Stage 0, then replicates 0–2 held on it.
- **Jobs:** 8586167 (Stage 0); 8586168, 8586169 and 8586170 (replicates 0–2, `-hold_jid 8586167`), from `.worktrees/E25-execution-369d14f`.

## 2026-11-12 — A12 merged; E25 scene-anchored response oracles registered

- **Merge:** `A12-kid-layout-check` merged into `main` as 1012e52 (`--no-ff`, no conflicts).
- **E25 (branch `E25-scene-anchored-response-oracles`):** spec `experiments/E25-scene-anchored-response-oracles/spec.md`. The plan was sent by the fable-driver session at the user's request. Diagnostics only, no training.
  - **Stage 0:** validate a scene score (fidelity outside an attention-plus-box edit region M, and a flat/saturated fraction) on existing rep-0 E24 images.
  - **Stage 1a:** masked and mean-removed B, with a masked student-nudge control and M1 at 899 only.
  - **Stage 1b:** anchored teacher guidance (λ × τ grid).
  - **Stage 1c:** box-contrastive displacement.
  - **Stage 1d:** maximal-safe-strength selection.
  - **Pass rule:** IoU ≥ 70, both quality limits, masked KID ≤ 0.0073, and a win over the masked control.
- **Provenance note:** the Stage 0 good/unrealistic labels were assigned by the assistant from the A12 grids. The owner gave only a qualitative judgement.
- **Next:** implement, test, then ask the user to approve 4 jobs (Stage 0, then 3 replicates held on it).

## 2026-11-12 — A12 complete: KID failures are damage OUTSIDE the object region

- **Job:** 8584182 (L40S). Report: `results/A12-kid-layout-check/report.json`; committed copy `experiments/A12-kid-layout-check/final-report/report.json`.
- **Validity:**
  - The recomputed unmasked Inception features match the stored ones (min cosine 1.0).
  - Control is valid: masked excess is 0.0048 for tdm_plain and 0.0062 for M1, both ≤ 0.0068.
- **Masked KID excess (official → masked, mean of 3 replicates; mask covers 24–40% of the image):**
  - b_add674_e060: 0.0098 → **0.0225**;
  - a_swap449_e060_s2: 0.0128 → 0.0344;
  - teacher n05 / n10 / n15: 0.017 / 0.017 / 0.021 → 0.054 / 0.072 / 0.073.
  - Reference values: guided teacher reference 0.0073 masked, M1 0.0062.
- **Verdict (registered rule):** every officially failing method is "damage outside the object region". Its excess roughly doubles or more once objects are hidden. The KID limit is catching background/scene loss, not layout change.
- **This matches Check 1:** early or strong box-energy guidance tends to replace the scene with flat backgrounds, in the student oracles and in the 20-step teacher alike. The user notes that B is "pretty decent time to time"; the damage is frequent, not universal.
- **Implication:** the box energy rewards emptying the background. Any network target built from early-guided teacher runs would inherit this.

## 2026-11-12 — E24 merged; A12 KID layout check registered and submitted

- **Merge:** `E24-first-interval-response-oracles` merged into `main` as 8dafaae (`--no-ff`, no conflicts). It had been verified on the branch at 423/423.
- **A12 (branch `A12-kid-layout-check`):** spec `experiments/A12-kid-layout-check/spec.md`, registered before the job. Does the KID failure of strong-placement methods survive hiding every object region?
  - **Check 1 (visual, done):** grids `results/A12-kid-layout-check/check1-grid-rep0-rows{0-7,8-15}.png`. B, A and the early-nudged teacher often replace the scene with a flat white or single-colour background. The guided reference and M1 keep their scenes.
  - **Check 2 (GPU):** object-masked KID on the saved E24 images. The mask covers the box plus confident target detections. The decision rule and the plain/M1 validity control are in the spec.
- **Code:** `src/guidance_benchmark/pixart/kid_check.py`, `scripts/active/run_a12_scc.sh`; test `tests/pixart/test_kid_check.py` (1 test OK).
- **Approval:** user: "you run the check 2 on gpu".

## 2026-11-12 — E24 Stages 0–1 complete: both oracle gates FAIL (registered stop); B is a near miss on KID

- **Jobs:** 8583887, 8583888 and 8583889, all `replicate_completed` (949/889/1033 s, L40S). Aggregate: `results/E24-first-interval-response-oracles/report.json`; committed copy `experiments/E24-first-interval-response-oracles/final-report/aggregate-report.json`.
- **Scope:** IoU≥0.50, pooled over 64 dev prompts × 3 seeds. M1 scores 66.1 (CLIP 0.980, KID excess 0.0057); the guided teacher reference (window 1, η 0.30) scores 66.1; tdm_plain scores 16.7.
- **Stage 0:** the teacher with early η=0.06 nudges places far better but fails quality too.
  - n=5: 67.7 (CLIP 0.896).
  - n=10: 82.8 (CLIP 0.876, KID 0.017).
  - n=15: 83.3 (CLIP 0.841).
  - So the quality wall also appears in the 20-step teacher when guidance starts at 899. It is not specific to the student.
- **B (displacement add at 674):**
  - η=0.06 scores **71.9**, +5.7 vs M1 [−1.6, +13.5]. CLIP passes (0.954); **KID fails (0.0098 vs 0.0068)**.
  - η=0.30 breaks the images (2.1).
- **A (low-frequency destination swap):**
  - The best is swap449 η=0.06 σ=2 at 69.8, +3.6 [−3.1, +10.9], which fails CLIP (0.931) and KID (0.0128).
  - At 674 only, A falls to 35–50 (passes quality at σ ≥ 2). All η=0.30 variants break.
- **Diagnostics (mean per replicate):**
  - Student vs teacher box-energy gradient cosine at 899: 0.668 / 0.683 / 0.580.
  - Student 674 state vs unguided teacher 674 state, same noise: cosine 0.998, relative RMS 0.06–0.08. The student tracks the unguided teacher closely through step 1.
- **Decision:** by the registered gates (≥ M1 with both quality limits), A and B both fail. E24 stops; no training (Stage 2 not run).
- **Caveat:** the s/img column for the oracles is not a cost. The teacher trajectory is cached and timed only in the first method that uses it.
- **Next:** user decision. Any follow-up on B's near miss (for example a smaller displacement scale) would be new tuning and needs its own registered spec.

## 2026-11-11 — E24 Stages 0–1 implemented; awaiting approval

- **Code:**
  - `response_unet/oracle.py`:
    - names/parse; `band_swap`, `cosine`, `rel_rms`;
    - `OracleBackend` (on `WallBackend`): Stage 0 teacher via `sample_path`; guided teacher trajectories by `advance` over window 0 then window 1, cached per (row, seed, η); teacher clean estimates at 674/449; A swap at 674 or 674+449; B displacement add; per-row gradient cosine and state alignment;
    - `execute` (with per-replicate diagnostics), `decide` (A/B gates vs M1, Stage 0 bootstraps, teacher reference).
  - `run.py`: `e24` and `e24-aggregate`.
  - `scripts/active/run_e24_scc.sh`.
  - `experiments/E24-.../config.json`.
- **Verification:** `tests/pixart/test_oracle.py` 5 tests (naming, band swap keeps the teacher's coarse and the student's fine content, routing and teacher caching, B displacement and diagnostics, gates). Full offline suite 423/423 OK (`e8_cpu_guard.py --cores 2 --tests`, `.venv`, 214 s). The GPU paths (guided teacher `advance` from z, teacher clean estimates, the teacher energy gradient at 899) are untested on GPU.
- **Approval (2026-11-11):** user: "go aahead". Jobs 8583887, 8583888 and 8583889 (replicates 0–2) were submitted from `.worktrees/E24-execution-14941ab`.
- **Next:** user approval for 3 replicate jobs (1 L40S each, 3 h, about 2 GPU-h total, ceiling 4).

## 2026-11-11 — E24 first-interval response oracles registered (Stages 0–1)

- **Branch** `E24-first-interval-response-oracles`, from `main` c02e9cf. W4 (write-up draft) is parked unmerged on its branch at the user's request ("stop thinking about paper for now").
- **Spec** `experiments/E24-first-interval-response-oracles/spec.md`, from the plan proposed by Fable and approved by the user to register:
  - **Stage 0:** a stronger guided teacher at η=0.06 with 5/10/15 early nudges.
  - **Stage 1:** oracles with no training. A is a low-frequency destination swap of the teacher's clean estimate at 674 (and 449). B adds the teacher's guided-minus-unguided displacement at 674. Diagnostics: gradient cosine and state alignment.
  - **Gates:** an oracle must reach M1's score and pass both quality limits. Stages 2–4 need separate approval.
- **Discrepancy recorded:** the registered guided-teacher reference (`window-1-0.30`) applies no guidance during 899→674. The oracles therefore define first-interval teacher guidance as window 0 at η ∈ {0.06, 0.30}.
- **Next:** implement Stages 0–1, add tests, then ask the user to approve the 3 replicate jobs.

## 2026-11-11 — E23 complete: wall stands (B) and oracle fails (A), both NEGATIVE

- **Jobs:** 8580979, 8580980 and 8580981, all `replicate_completed` (1032/1045/1062 s, L40S). Aggregate: `results/E23-quality-wall-and-repair-oracle/report.json`; committed copy `experiments/E23-quality-wall-and-repair-oracle/final-report/aggregate-report.json`.
- **Scope:** IoU≥0.50, pooled over 64 dev prompts × 3 seeds. Reference M1 (η=0.06) scores 66.1 ± 0.9 (CLIP 0.980, KID excess 0.0057); tdm_plain scores 16.7.
- **B: no variant breaks the wall.**
  - Every η ≥ 0.09 variant fails quality, mostly on KID: excess 0.012–0.026 against the 0.0068 limit.
  - The best is b_lp2_e090 at 68.8 (CLIP 0.951 passes, KID 0.0128 fails), +2.6 vs M1 [−2.6, +7.8].
  - Unconstrained b_none_e120 reaches 70.8 but fails quality (CLIP 0.894).
  - The DSG adaptation is weak: g_r 0.1 gives 42.2 (passes quality), 0.2 gives 54.2 (fails), 0.4 gives 11.5 (breaks images).
- **A: the oracle fails its gate.**
  - a_oracle_e120 scores 60.4 with CLIP 0.902, below the student alone with the same nudges (a_student_e120, 64.1). Repair gain −3.6 [−10.4, +2.6].
  - The unguided teacher steps do not repair a strong push: quality stays broken, and some placement is lost.
  - a_oracle_none scores 20.3.
  - By the registered rule, the response network has no remaining role in this line.
- **GAD:** M1 − plain = +50.0 [+40.6, +58.9]; b_none_e120 − M1 = +2.6 [−5.2, +10.4], which also fails quality.
- **Conclusion:** M1 at η=0.06 is the result. Training-free constraints on the nudge (norm, low-pass, DSG-style) do not trade placement for quality better than simply using η=0.06. Phase 2 is not triggered.
- **Next:** merge E23 into `main`; write up M1 (E22 fresh numbers) with E19–E23 as the account of the response-network line.

## 2026-11-11 — E23 implemented (Amendment A) and approved

- **Amendment A (spec, before any run):**
  - DSG's closed form (Eqs. 13–15) needs a stochastic noise term. The faithful adaptation `b_dsg_g{0.1,0.2,0.4}` uses the student's deterministic re-noise term as d_sample. `b_sphere` stays as registered and is reported as "norm projection".
  - E23 runs as 3 jobs (one per replicate).
  - GAD scope: b_none_e120, M1 and plain.
- **Code:**
  - `response_unet/wall.py`:
    - names/parse; `lowpass`, `constrained_update`, `dsg_renoise`;
    - `WallBackend` (B schedule, DSG, oracle with the unguided teacher `advance` over 899→494 then student 449/224);
    - `execute`, `decide` (B wall gate and selection, A oracle gate, GAD contrasts).
  - `run.py`: `e23` and `e23-aggregate`.
  - `scripts/active/run_e23_scc.sh`.
  - `experiments/E23-.../config.json`.
- **Verification:** `tests/pixart/test_wall.py` (9 tests: naming, nudge arithmetic, norm preservation, low-pass, DSG g_r=0 equals the plain step and keeps the radius, oracle teacher windows and counts, GAD routing, decision gates). Full offline suite 418/418 OK (`e8_cpu_guard.py --cores 2 --tests`, `.venv`, 200 s). The GPU paths (teacher `advance` from a nudged student state, the DSG step) are untested on GPU; replicate jobs are the first run.
- **Approval:** user: "implement it and submit the job". `approval.json` covers replicates 0–2, 1 L40S each, 3 h, ceiling 3 GPU-h.
- **Jobs:** 8580979, 8580980 and 8580981 (replicates 0–2) from `.worktrees/E23-execution-c3fc673`.
- **Next:** when all three finish, run `e23-aggregate` (CPU) and report the B selection and the A gate.

## 2026-11-11 — E22 merged into main; E23 quality wall and repair oracle registered

- **Merge:** `E22-fresh-prompts-and-student-optimization` merged into `main` as 5b396e9 (`--no-ff`, no conflicts). The tree equals the E22 tip, last verified there at 409/409.
- **E23 (branch `E23-quality-wall-and-repair-oracle`):** spec `experiments/E23-quality-wall-and-repair-oracle/spec.md`, registered before implementation. Dev prompts only.
  - **B:** constrained nudges at η ∈ {0.09, 0.12}: none, DSG-style norm projection, gradient low-pass σ 2/4, and sphere + low-pass. Gate: passes both quality limits and is ≥ 5 points above M1 η=0.06, with bootstrap lower bound > 0.
  - **A:** repair oracle, a diagnostic only. Strong student nudges, with the unguided teacher across 899→449, then the student finishes. Gate: ≥ 70 with both quality limits. Only then does E24 (fit check, then training) follow.
  - Phase 2 (fresh rows, run once) is conditional and needs its own approval.
- **Budget:** about 1 GPU-h (ceiling 3), 1 L40S job. Not submitted; needs user approval.
- **Next:** implement (read DSG's method section first; record any deviation as an amendment), add tests, then ask for approval.

## 2026-11-11 — E22 complete: E19 CONFIRMED on fresh prompts; teacher-free M1 is the strongest method

- **Jobs:** 8576561, 8576562 and 8576563, all `replicate_completed` (4147/4180/3893 s, L40S). Aggregate: `results/E22-fresh-prompts-and-student-optimization/report.json`; committed copy `experiments/E22-fresh-prompts-and-student-optimization/final-report/aggregate-report.json`.
- **Primary (registered):** tdm_unet − tdm_scalar = +4.2 points, 95% CI [+1.6, +6.8], with quality gates passed. Outcome **confirmed**.
  - The absolute gain shrank on fresh prompts: tdm_unet 29.0 ± 2.0 vs tdm_scalar 24.9 ± 1.6, against 41.7 vs 32.3 on the dev prompts.
- **IoU≥0.50 on 256 fresh prompts × 3 seeds (mean ± std):**
  - teacher guided 67.3 (70.3/65.2/66.4);
  - **tdm M1 (899/674/449 × 2, η=0.06) 60.9 ± 0.4, 0.48 s/img**;
  - **gad M1, same config, 59.1 ± 3.9**;
  - M3 net K=10 51.2 ± 3.4 (1.59 s);
  - tdm_unet 29.0; tdm_scalar 24.9; M3 zero K=10 23.3; best-of-4 22.1 (0.46 s); M2 K=10 21.9 (2.47 s); tdm_plain 14.8; gad_plain 14.3.
  - All methods pass the quality limits. M1's CLIP ratio is 0.973, KID excess 0.0032.
- **Paired bootstraps (points, 95% CI):**
  - M1 − best-of-4 +38.8 [+34.2, +43.5];
  - M1 − tdm_unet +31.9 [+27.2, +36.6];
  - gad M1 − gad_plain +44.8 [+40.2, +49.3];
  - warm start (net − zero) +20.7 at K=1, +22.4 at K=2, +27.2 at K=5, +27.9 at K=10, all with lower bounds > 0, so by the registered criterion the network saves compute as a warm start;
  - best-of-4 is below tdm_unet (−6.9).
- **Interpretation:**
  - Repeated early student nudges, teacher-free, reach about 90% of the guided teacher on unseen prompts. They hold across both students and are not explained by spending the same compute on more samples.
  - The E19 response U-Net's advantage over scalar is real but small; as a stand-alone method it is far below M1.
  - M1's dev number (65.6) shrank by about 5 points on fresh prompts, consistent with selection bias.
- **Next:** E23 (registered before running): B's quality-wall sweep with DSG as the named baseline, plus A's repair-network oracle, on the dev prompts only.

## 2026-11-11 — E22 fresh-prompt replicates 0–2 submitted

- **Jobs:** 8576561 (replicate 0), 8576562 (replicate 1) and 8576563 (replicate 2), all `E22_COMMAND=e22` from the frozen checkout `.worktrees/E22-execution-afa6a26` (commit afa6a26). Each is 1 L40S, 8 slots, 3 h, with mail on begin/end/abort.
- **Deviation from the spec order:** the spec ran replicate 0 first. The user asked for all three at once ("approved and submit all jobs").
- **Next:** when all three finish, run `e22-aggregate` (CPU) and report the primary result (tdm_unet − tdm_scalar), M1 vs best-of-4, M1 vs tdm_unet, GAD M1 vs gad_plain, and the warm start.

## 2026-11-11 — E22 Amendment B: matched-cost control and GAD M1

- **Status:** implemented and tested; no job submitted. Fresh-set approval is still pending (`approval.json` covers `tune` only).
- **Why:** a review of the tuning results (M1 65.6 vs tdm_unet 42.2 on the dev prompts) found that E22 lacked a matched-cost control and a second student. Both additions were registered after the selection was frozen (a43fb5b) and need no tuning.
- **Changes:**
  - `spec.md`: new Amendment B section.
  - `config.json`: `best_of_n: 4`.
  - `fresh.py`:
    - `best_name`/`best_seed`, `FreshBackend.best_of` (4 plain samples; keeps the lowest student box energy summed over the 4 passes);
    - `m1_name(..., student)` and the `(tdm|gad)_m1` parse; `forward`/`m1` take the student model;
    - `fresh_methods` adds `tdm_best4`, `gad_m1_<frozen config>` and `gad_plain`;
    - `decide` reports `amendment_b` bootstraps.
- **Verification:** `tests/pixart/test_fresh.py` 12 tests (new: best-of keeps the lowest energy with earlier-on-tie and 16 forwards; GAD M1 routes to the GAD model). Full offline suite 409/409 OK (`e8_cpu_guard.py --cores 2 --tests`, `.venv`, 233 s).
- **Approval (2026-11-11):** user: "approved and submit all jobs"; `approval.json` now covers `fresh` for replicates 0–2.
- **Next:** on user approval, set `approval.json` modes to include `fresh`, then submit fresh replicate 0 (`E22_COMMAND=e22`) from a frozen worktree at the commit, then replicates 1–2.

## 2026-11-11 — E22 tuning complete; selection frozen

- **Job:** 8563201 (`e22-tune`, replicate 0, 64 dev prompts), `replicate_completed` on L40S in 1652 s, exit 0. Report: `results/E22-fresh-prompts-and-student-optimization/tuning/replicate-report.json`.
- **Selection (registered rule, `e22-select`, CPU):** `experiments/E22-fresh-prompts-and-student-optimization/tuning-selection.json`. IoU≥0.50 on the dev prompts:
  - M1 `tdm_m1_s899-674-449_n2_e060` 65.6 (0.47 s/img);
  - M3 net `tdm_m3_net_s010_k5` 54.7 (0.83 s/img);
  - M3 zero `tdm_m3_zero_s010_k5` 25.0;
  - M2 `tdm_m2_lr020_k10` 23.4 (2.4 s/img).
  - References in the same run: tdm_plain 20.3, tdm_scalar 39.1, tdm_unet 42.2. All selected configurations pass the quality limits.
- **Caveat:** these are tuning numbers. Each is the best of up to 18 configurations on the same 64 seen prompts with one noise seed, so they are optimistically biased. Only the fresh-prompt runs count.
- **Next:** user approval of the fresh-set jobs (3 replicates × 256 fresh prompts; estimated 4.6 GPU-h, ceiling 9), then `E22_COMMAND=e22`, replicate 0 first.

## 2026-11-11 — Merge E20 and E21 into main

- **Status:** E20 (`E20-gad-trained-response-adapter`, final 4f4fbdd) and E21 (`E21-teacher-free-response-inputs`, final f5be9c9) are merged into `main` with `--no-ff`. Both are complete and negative (see their entries below).
- **Conflicts resolved:**
  - `response_unet/core.py`: `UNET_METHODS` keeps both the E20 and the E21 method names.
  - `response_unet/run.py`: `run()` takes both flags (`e20`, `free`), with separate `BASE20`/`BASE21` roots and approvals, both aggregators, and both CLI commands (`e20`, `e20-aggregate`, `e21`, `e21-aggregate`).
  - `UPDATES.md` and `JOB_LOG.md`: both sides kept.
- **Verification:** full offline suite 397/397 OK (`e8_cpu_guard.py --cores 2 --tests`, `.venv`, 208 s).
- **Next:** merge `main` into E22 so its branch carries the E20/E21 code. The E22 tuning job runs from its frozen worktree (556b040) and is unaffected.

## 2026-11-10 — E20 complete: NEGATIVE (registered rule failed)

- **Jobs:** 8547709 (replicate 0, 4235 s), 8551459 (replicate 1, 3938 s) and 8551461 (replicate 2, 4042 s), all `replicate_completed` on L40S. Aggregate (CPU, from the frozen checkout): `results/E20-gad-trained-response-adapter/report.json`; committed copy `experiments/E20-gad-trained-response-adapter/final-report/aggregate-report.json`.
- **IoU≥0.50 (mean ± std, 3 seeds × 64 dev rows):** gad_plain 17.2 ± 1.6, gad_box_nudge 32.3 ± 3.9, gad_scalar_own 31.2 ± 1.6 (α_GAD 2.97/3.01/2.99), **gad_unet_own 37.0 ± 3.3**, gad_unet_transfer 35.9 ± 7.2, oracle 66.1 ± 3.3.
- **Primary:** gad_unet_own − gad_box_nudge = +4.7 points, 95% CI [−0.5, +9.9]. The lower bound is not > 0, so the outcome is **negative**. Quality gates pass (CLIP ratio 1.000, KID excess 6.09e-3 ≤ 6.85e-3, close to the limit).
- **Secondary:** own − scalar_own +5.7 [+1.0, +10.9]; own − transfer +1.0 [−3.1, +5.2]. Training on GAD's own pairs is no better than the TDM-trained transfer (fit cosine 0.665 vs 0.663 on seed 0). Selected epochs 11/11/10.
- **Reading:** the response network beats a refit scalar on GAD but not the plain 1× GAD nudge. Student-specific training data does not matter: the GAD and TDM responses look interchangeable.
- **Next:** merge E20 into main (core.py `UNET_METHODS` will conflict with E21/E22: keep all names).

## 2026-11-10 — E20 replicate 0 job 8547553 failed at startup (runner bug); fixed and resubmitted

- **Failure:** job 8547553 ran 178 s on an L40S, then raised `UnboundLocalError` in `run.py`. The new `gad` flag of `run()` was shadowed by the local `gad, gad_info = student_state(...)` and then deleted (`del tdm, gad`). No pairs, training or images were produced. The folder was moved to `results/E20-gad-trained-response-adapter/replicate-0-failed-8547553`.
- **Fix:** the flag is renamed to `e20`. New regression test `RunnerTests.test_run_flags_are_never_reassigned` (AST check that no `run()` parameter is reassigned or deleted). E21's flag (`free`) does not collide; the test will cover it after merge.
- **Verification:** full offline suite 393/393 OK (2 cores, 166 s).
- **Next:** resubmitted replicate 0 from the fixed commit (see JOB_LOG).

## 2026-11-10 — E20 implemented; replicate 0 pilot submitted

- **Code:**
  - `src/guidance_benchmark/pixart/response_unet/gad_trained.py` is new. It collects GAD pairs through the existing `collect_gad_pair`, fits α_GAD with `scalar_fit` on the train split, trains the E19 U-Net on GAD pairs, and evaluates 6 GAD methods. `decide` holds the registered rule.
  - `core.py` gains a shared `summarize` (extracted from `decide`, no behaviour change), and `UNET_METHODS` gains `gad_unet_own` and `gad_unet_transfer`.
  - `run.py` gains the `e20` and `e20-aggregate` commands.
  - `scripts/active/run_e20_scc.sh` is the E19 launcher pinned to L40S.
- **Integrity:** recollected GAD dev pairs must equal the E19 extension `gad_pairs` (`assert_same`). The GPU must match the E19 replicate (all six E19 runs were L40S). The transfer U-Net uses E19's own normalisation statistics.
- **Verification:** new `tests/pixart/test_gad_trained.py` (4 tests). Full offline suite 392/392 OK (`e8_cpu_guard.py --cores 2 --tests`, `.venv`, 167 s).
- **Approval:** user text "yes yes do off. dont over engineer." Resources are recorded in `experiments/E20-gad-trained-response-adapter/approval.json`.
- **Next:** when replicate 0 ends, check `results/E20-gad-trained-response-adapter/replicate-0/run.json`, then release replicates 1–2 (L40S) and run `e20-aggregate`.

## 2026-11-10 — E20 GAD-trained response adapter registered

- **Branch:** `E20-gad-trained-response-adapter` (E20 allocated).
- **Summary:** spec `experiments/E20-gad-trained-response-adapter/spec.md` registered before implementation. It trains the E19 layout U-Net on the GAD student's own 4,096 pairs per replicate. Primary gate: `gad_unet_own` beats `gad_box_nudge` at IoU≥0.50 (bootstrap lower bound > 0) with quality preserved.
- **Budget:** expected about 4.2 GPU-h on L40S (3 replicates × about 1.4 h), ceiling 9 GPU-h. Not submitted; needs user approval.
- **Next:** implement on the E19 `response_unet` code (GAD pair collection, GAD α fit, GAD-only method set), add tests, then a smoke job.

## 2026-11-10 — E21 complete: NEGATIVE for both teacher-free variants (A and B)

- **Jobs:** 8547689 (replicate 0, 1409 s), 8551460 (replicate 1, 1393 s) and 8551462 (replicate 2, 1296 s), all `replicate_completed` on L40S. Aggregate: `results/E21-teacher-free-response-inputs/report.json`; committed copy `experiments/E21-teacher-free-response-inputs/final-report/aggregate-report.json`.
- **IoU≥0.50 (mean ± std, 3 seeds × 64 dev rows; E19 rows read only):**
  - E19 tdm_unet 41.7 ± 2.4, **tdm_unet_student_attn 40.1 ± 3.3**;
  - E19 tdm_scalar 32.3 ± 6.3, tdm_student_box_nudge 31.2 ± 0.0;
  - **A tdm_unet_student_nudge 30.7 ± 0.9**, **B tdm_unet_no_nudge 30.7 ± 3.3**;
  - tdm_plain 16.7.
- **Primary:**
  - A − scalar −1.6 points [−7.3, +4.2];
  - B − scalar −1.6 [−7.8, +4.7].
  - Both **negative**; quality gates pass.
- **Secondary:**
  - student_attn − tdm_unet −1.6 [−5.2, +2.1]: swapping in the student's attention costs little or nothing.
  - A − tdm_unet −10.9 [−17.2, −5.2] and B − tdm_unet −10.9 [−17.7, −4.7]: removing the teacher's nudge loses the whole E19 gain.
  - A − student box nudge −0.5 [−5.2, +4.2].
- **Reading:** the teacher's attention map is replaceable; the teacher's first nudge is not. With only student-side inputs, the 12M U-Net does no better than plain student guidance.
- **Next:** merge E21 into main (core.py `UNET_METHODS` conflict with E20: keep all names).

## 2026-11-10 — E21 teacher-free response inputs: registered, implemented, replicate 0 submitted

- **Branch:** `E21-teacher-free-response-inputs`, branched from `main` while E20 runs. It does not stack on E20: E21 needs only E19 code. **Merge note:** both E20 and E21 add the same `core.summarize` (identical text) and each adds its own method names to `core.UNET_METHODS`, so that one line will conflict; keep both sets of names.
- **Summary:**
  - Spec: `experiments/E21-teacher-free-response-inputs/spec.md`. The E19 U-Net on TDM, with the teacher's attention and/or first nudge replaced by student versions. Variants: `tdm_unet_student_attn` (student attention + teacher nudge), A `tdm_unet_student_nudge` (student attention + student nudge, one student backward), B `tdm_unet_no_nudge` (student attention, no nudge, no backward). Baseline: `tdm_student_box_nudge`.
  - Primary gates: A and B, each vs E19 `tdm_scalar` at IoU≥0.50 (bootstrap lower bound > 0), with quality preserved.
- **Code:**
  - `src/guidance_benchmark/pixart/response_unet/teacher_free.py`: `StudentInputs` (LayoutBackend that routes `attention_map`/`first_nudge` to the student per method), reading E19 pairs read only, caching student inputs, three trainings, `decide`.
  - `run.py`: `e21` and `e21-aggregate` commands.
  - `scripts/active/run_e21_scc.sh`: pinned to L40S.
- **Verification:** `tests/pixart/test_teacher_free.py` (4 tests: end to end with resume, variant inputs, decision, teacher/student routing). Full offline suite 392/392 OK (`e8_cpu_guard.py --cores 2 --tests`, 159 s). Student attention capture and the student backward are untested on GPU; replicate 0 is the pilot.
- **Next:** check replicate 0's `run.json` when it ends, then release replicates 1–2 and run `e21-aggregate`.

## 2026-11-10 — E22 implemented; tuning job submitted

- **Code:**
  - `src/guidance_benchmark/pixart/response_unet/fresh.py`:
    - method naming and parsing;
    - `FreshBackend` with M1 (student nudges via `nudge` on student energy), M2 (norm-projected Adam on the initial noise through all 4 differentiable student steps), and M3 (normalised gradient refinement of the 449 correction, starting from the U-Net or from zero, through 449/224);
    - an optimization snapshot cache (one run serves all K for each row);
    - `select` (the registered tuning rule), `decide` and `execute`.
  - `core.summarize`: the same refactor as on E20/E21 (identical text).
  - `run.py`: `e22-tune`, `e22-select`, `e22` and `e22-aggregate` commands. The approval is checked per mode.
  - `scripts/active/run_e22_scc.sh`: L40S, `E22_COMMAND`.
- **Pre-run amendment A (spec):** the existing noise rule; the M3 step grid {0.1, 0.25, 0.5} × E19 training RMS of r*. With that unit, the zero-start control never calls the teacher.
- **Fresh rows:** dry check passed. 256 rows, no overlap with the E14 train/dev rows or the 256-row confirmation file.
- **Verification:** `tests/pixart/test_fresh.py` (10 tests: naming, selection rule, M2/M3 loop logic on a CPU stand-in, cache, end to end with resume and decision, runner flag regression). Full offline suite 398/398 OK (2 cores, 166 s). GPU-side Capture/backprop through the student and M2 memory are untested; M2/M3 run first in the tuning job so failures surface early.
- **Approval:** "ok implement it and run tuning". `approval.json` covers mode `tune` only. The fresh-prompt replicates need separate approval after `tuning-selection.json` is committed.

## 2026-11-10 — E22 fresh-prompt confirmation and frozen-student optimization baselines: registered

- **Branch:** `E22-fresh-prompts-and-student-optimization`, from `main`. It is not stacked on E20/E21, which are open with jobs running; E22 needs only E19 code on main.
- **Spec:** `experiments/E22-fresh-prompts-and-student-optimization/spec.md`.
  - **Primary:** confirm E19 `tdm_unet` > `tdm_scalar` on 256 fresh prompts (the first 256 STUDY1-pool rows, never used by any PixArt run; the confirmation file stays closed).
  - **Secondary:** teacher-free baselines with the student frozen: M1 repeated student nudges and M2 ReNO-style noise optimization. Also M3: U-Net correction refined by K student-energy gradient steps, against a zero-start control.
  - All strengths and step sizes are tuned on the 64 already-seen development prompts and frozen before the fresh set.
  - The user excluded the "guided teacher for the first step" hybrid (not teacher-free).
- **Budget:** about 4.6 GPU-h (ceiling 9). Not implemented, not submitted; needs user approval.
- **Next:** implement after approval; run tuning first.

## 2026-11-10 — DOC9 record STUDY1 merge reference

- **Merge:** `STUDY1-box-conditioned-distilled-pairs` merged into main as 033c2a4 (`merge: STUDY1-box-conditioned-distilled-pairs box conditioning survives few-step distillation (GLIGEN, FLUX)`), no conflicts. Full suite 388/388 on the branch head before the merge; study tests OK on main after it.
- **Cleanup:** the study worktree and its five execution worktrees were removed (their `runs/` were links to the main `runs/`; no logs lost), and the study branch was deleted. Results stay in the git-ignored `results/STUDY1-box-conditioned-distilled-pairs/`.
- **State:** the main method is on hold. The user-owned dirty AGENTS.md and untracked root files are untouched. Not pushed.

## 2026-11-10 — STUDY1 closed: study report written; branch closed for merge

- **Report:** `studies/STUDY1-box-conditioned-distilled-pairs/study-report.md` covers why the study was run, the three experiments (GLIGEN pair, GLIGEN timing addendum, FLUX pair), results with paired CIs, conclusions and limits, and a closing section on why training-free guidance still matters compared with box conditioning (user-provided rationale, with trade-offs).
- **Conclusion:**
  - Trained box conditioning survives few-step distillation when the box is read at a step the fast model takes (GLIGEN 90.4%→91.9% with the box at all steps; FLUX dev 70.5% → schnell 77.9%).
  - Box information arriving mid-generation has much less effect.
  - So the main project's guidance drop is specific to guidance.
- **Environments:** `.venv-ia` (git-ignored, InstanceAssemble pins plus opencv-python-headless 4.10.0.84) and `peft` 0.17.1 added to `.venv-t2i`; both recorded above.
- **Next:** merge into main and remove the study worktrees and branch.

## 2026-11-10 — STUDY1 FLUX pair complete

- **Job 8495002:** H200 NVL, 2026-11-07 06:17–11:28 UTC (qacct wall 18,655 s, exit 0, failed 0). 813 × 6 generated and scored, 0 invalid. Report: `final-report/flux-report.json`.
- **IoU≥0.50 (hits/813):**
  - dev (28 steps, box first 8 steps) 70.5% (573);
  - schnell (4 steps, box 1 step) 77.9% (633);
  - schnell_box_all 73.4% (597);
  - dev_at_4 61.7% (502);
  - schnell_box_off 14.5%; reference 17.7%.
- **Paired, points [95% CI]:**
  - schnell−dev +7.4 [+4.1, +10.8];
  - dev_at_4−dev −8.7 [−11.9, −5.5];
  - schnell_box_all−schnell −4.4 [−6.5, −2.5];
  - schnell−box_off +63.3.
- **Quality, KID×10³ vs reference:** dev 4.11, schnell 4.99, schnell_box_all 10.31, dev_at_4 13.14. CLIP: dev 0.313, schnell 0.317.
- **Reading:**
  - With FLUX, trained box conditioning does not degrade in the 4-step distilled model; schnell is slightly better than dev.
  - Reading the box at all 4 steps slightly hurts, unlike GLIGEN+LCM.
  - Running dev at 4 steps without distillation is worse.
  - Together with GLIGEN: trained box inputs survive few-step distillation when read at a step the fast model actually takes.
- **Limits:** dev and schnell are different distillations of the same base; it is unverified which model the adapter was trained on; one seed; RT-DETR at 512² after downscaling.

## 2026-11-07 — STUDY1 full FLUX run submitted (job 8495002)

- **Approval:** the user approved all 813 prompts ("yes submit all 813").
- **Job 8495002:** commit 4e42f31, checkout `.worktrees/STUDY1-execution-4e42f31`, H200, 8 h limit, 8 slots × 12 GB. Estimate about 4.5 h.
- **Output:** `results/STUDY1-box-conditioned-distilled-pairs/flux/`. Not actively monitored; when it ends, run `report.py --root .../flux`.

## 2026-11-06 — STUDY1 FLUX smoke 8482781 passed

- **8482781** (H200, commit 4e42f31): all 6 runs generated and scored 2/2; peak 57.8 GB, which confirms an 80 GB-class GPU is needed.
- **Timing:** FLUX-dev 28 steps about 7.1 s per image; 4-step runs about 1.1 s.
- **Estimate for all 813 prompts:** about 4.5 H200-hours (8 h limit).
- **Next:** awaiting user approval to submit the full FLUX job.

## 2026-11-06 — STUDY1 FLUX smoke 8482030: box-on runs OK, box-off failed; fixed

- **8482030** (H200 NVL): dev and dev_at_4 generated 2/2 each (FLUX-dev 28 steps about 7.1 s per image after warm-up). The reference run failed: InstanceAssemble's transformer raises `TypeError` when `layout=None` (`transformer.py:670`).
- **Fix:** box-off runs now pass the layout with `grounding_ratio=0`, so `layout_scale=0` from the first call. That is the release's own off-switch, the same one that ends grounding after 30%. Spec addendum B updated with a note before any full run; tests 12/12.
- **Job script:** pinned to H200 with an 8 h limit, since the timing was measured there.

## 2026-11-06 — STUDY1 FLUX smoke 8481899 failed (missing cv2); resubmitted as 8482030

- **8481899** (H200 NVL): failed at import. InstanceAssemble's code needs `cv2`. No images were generated; the start, GPU and rows files are kept in `results/.../flux-smoke/`.
- **Fix:** installed `opencv-python-headless==4.10.0.84` into `.venv-ia` (numpy stays 1.26.4). Every InstanceAssemble import (`src.flux.generate`, `src.layout`, `src.model_utils`) was verified on CPU.
- **Resubmitted** smoke 8482030 from the same checkout, 9f4bb27 (code unchanged).

## 2026-11-06 — STUDY1 FLUX pair implemented; smoke submitted

- **Access:** the user's Hugging Face token was saved to `hf_cache/token` (git-ignored); permissions tightened from 644 to 600. Downloaded FLUX.1-dev @ 3de623fc and FLUX.1-schnell @ 741f7c3c (diffusers format only, 32 GB each) and InstanceAssemble @ ef39f02e (`flux/`). `layout.pth` loads with `weights_only=True`.
- **Environment:** new `.venv-ia` (git-ignored, 5.9 GB) with InstanceAssemble's pins (diffusers 0.33.1, transformers 4.51.3, torch 2.8.0+cu126, accelerate 0.32.0, peft 0.17.1), because the frozen evaluator requires diffusers 0.35.2 / transformers 4.57.1. `.venv-t2i` is unchanged apart from the earlier peft addition.
- **Code (three stages):**
  - `score.py rows` writes the prompt list;
  - `flux_generate.py` generates in `.venv-ia` and imports nothing from the project;
  - `score.py score` scores with the frozen evaluator.
  - Job script: `scripts/active/run_study1_flux_scc.sh` (80 GB GPU, 12 GB per slot, 6 h).
- **Tests:** 12/12 study tests pass. Spec addendum B registered before any FLUX run.

## 2026-11-06 — STUDY1 addendum A (box timing) complete

- **Job 8479202:** completed on L40S scc-509, 18:18–19:22 UTC, 5 × 813 images, 0 invalid. The registered call windows were verified per image (e.g. slow_mid calls 15–29, the PixArt window 17–25, fast_mid {1}). The report is regenerated in `final-report/gligen-report.json`.
- **IoU≥0.50, box active at …:**
  - Slow: early 0–14: 90.4%; mid 15–29: 46.4%; late 30–50: 14.5%; PixArt window 674–494 (calls 17–25): 35.8%; never: 11.9%.
  - Fast: all 4 steps: 91.9%; step 1 only (default): 68.8%; step 2 only: 49.6%; steps 3–4: 19.7%; never: 11.6%.
- **Paired differences, points [95% CI]:**
  - slow_mid−slow −44.0 [−47.8, −40.2];
  - slow_late−slow −75.9 [−79.0, −72.8];
  - pixart_window−slow −54.6 [−58.2, −51.0];
  - fast_mid−fast_box_all −42.3;
  - fast_late−fast_box_all −72.2.
- **Reading:**
  - Box placement is decided early. The same model with the box read only mid-way recovers about half the effect; read late, almost none.
  - A box arriving in the same timestep window as the main project's guidance (674–494) reaches 35.8%, vs 90.4% when read from the start.
  - Quality is unchanged (KID within noise).
- **Limits:** one model family (GLIGEN-1.4), one seed, the RT-DETR detector; box conditioning, not training-free guidance.

## 2026-11-06 — STUDY1 addendum A (box timing) implemented and submitted

- **Spec:** addendum A registered in 8ed4bbc, before these runs. Five new runs: slow_mid, slow_late, slow_pixart_window, fast_mid, fast_late.
- **Code:**
  - `BoxWindow` switches GLIGEN's gated box layers per UNet call via forward pre-hooks, with `beta=1.0` so the pipeline does not switch them off itself.
  - `window_calls` derives the call indices from each run's own timestep list:
    - PNDM "50 steps" = 51 calls; mid = 15–29, late = 30–50, the PixArt window [494, 674] = calls 17–25;
    - LCM 4 steps at timesteps 999/759/499/259; mid = {1}, late = {2, 3}.
  - Every image fails unless the box was read at exactly the registered calls.
  - The report adds the addendum contrasts.
- **Tests:** 9/9 study tests pass on CPU.
- **Job:** submitted from a frozen checkout of this commit. The 7 completed runs are skipped; only the 5 new runs are generated (813 prompts each).

## 2026-11-05 — STUDY1 GLIGEN pair complete

- **Job 8457606:** completed on L40S scc-512, 21:33:51–22:39:29 UTC, peak 4.27 GB, 813/813 × 7 runs, 0 invalid. Report: `studies/STUDY1-box-conditioned-distilled-pairs/final-report/gligen-report.json`.
- **IoU≥0.50 (hits/813):**
  - slow 90.4% (735);
  - fast (LCM-LoRA, 4 steps, box read 1 step) 68.8% (559);
  - fast_box_all (box read all 4 steps) 91.9% (747);
  - slow_at_4 53.1% (432);
  - fast_box_off 11.6%, slow_box_off 11.9%, reference 10.6%.
- **Paired bootstrap, points [95% CI]:**
  - fast−slow −21.6 [−24.8, −18.6];
  - fast_box_all−fast +23.1 [+20.2, +26.3];
  - slow_at_4−slow −37.3 [−40.8, −33.7];
  - fast−box_off +57.2;
  - slow−box_off +78.5.
- **Quality:**
  - KID×10³ vs reference: slow 0.17, fast 2.25, fast_box_all 2.44, slow_at_4 24.21;
  - CLIP: slow 0.307, fast 0.298, fast_box_all 0.292.
- **Reading:**
  - Trained box conditioning survives LCM distillation when the box is read at every student step.
  - The default drop comes from GLIGEN's schedule (first 30% of steps, i.e. 1 of 4).
  - Using the slow model at 4 steps without distillation is far worse.
- **Limits:** one pair (LCM-LoRA, not a full distillation like TDM); one noise seed; RT-DETR detector; fast_box_all changes a sampling setting (no retraining).
- **Next:** the FLUX InstanceAssemble pair, pending user FLUX.1-dev access.

## 2026-11-05 — STUDY1 GLIGEN smoke passed; full run submitted

- **Smoke 8457441** (L40S, commit 700d5e8, 2 prompts × 7 runs): completed. PNDM default scheduler; LoRA 278 layers / 556 tensors; peak 4.27 GB; about 1.1 s per image at 50 steps and about 0.16 s at 4 steps. All 14 images were scored (descriptive only; 2 prompts).
- **Full run:** submitted from `.worktrees/STUDY1-execution-700d5e8` (813 prompts × 7 runs, L40S, 4 h limit; estimate about 1.3 h). Output: `results/STUDY1-box-conditioned-distilled-pairs/gligen/`. When it completes, run `report.py`.

## 2026-11-05 — STUDY1 smoke 8457205 failed at LoRA loading; fixed

- **Smoke job 8457205** (L40S scc-502): failed while loading. diffusers' `StableDiffusionGLIGENPipeline` has no `load_lora_weights`. Loading also sat outside the job's error handling, so `run-8457205.json` still reads `running` (kept as is). No images were generated.
- **Fix:**
  - The LCM-LoRA is now attached directly to the GLIGEN UNet (`StableDiffusionPipeline.lora_state_dict` + `load_lora_into_unet`) and switched with `unet.enable_adapters()`/`disable_adapters()`.
  - Loading is now inside the error handling.
  - Verified on CPU: 556 LoRA tensors attach to 278 UNet layers, and toggling changes the output.
- **Dependency:** `peft==0.17.1` installed into `.venv-t2i` with `--no-deps`, because diffusers requires it for LoRA loading. `pip freeze` before and after differs only by this line.
- **Next:** resubmit the smoke job.

## 2026-11-05 — STUDY1 box-conditioned distilled pairs registered

- **Unit/branch:** STUDY1-box-conditioned-distilled-pairs. The `STUDY` prefix is new, added at the user's request because this is a study, not an experiment of the main method, which is on hold.
- **Literature study:**
  - `studies/STUDY1-box-conditioned-distilled-pairs/literature-report.md` plus `research-notes/`.
  - No published work measures box grounding before vs after few-step distillation.
  - The only officially shared-weight pair is InstanceAssemble on FLUX.1-dev (28 steps) vs FLUX.1-schnell (4 steps).
  - U-Net box models (GLIGEN, InstanceDiffusion, MIGC, GLIGEN-XL) can be paired with LCM/Hyper LoRAs, untested by anyone.
- **Spec:** `studies/STUDY1-box-conditioned-distilled-pairs/spec.md`, registered before any run.
  - Pairs: GLIGEN-1.4 ± LCM-LoRA first; InstanceAssemble dev vs schnell after the user obtains FLUX.1-dev access.
  - 7 runs per pair.
  - 813 never-used COCO val prompts; the confirmation set is excluded.
  - The frozen RT-DETR/CLIP/Inception evaluator; inference only.
- **Assets:** GLIGEN-1.4 @ d2820dc1 (fp16 .bin, safety checker not downloaded) and LCM-LoRA-SD1.5 @ cf2fced5 in `hf_cache`. InstanceAssemble code cloned at 39f98cd into the ignored `third_party/`.
- **Implemented:**
  - `src/guidance_benchmark/studies/box_conditioned/{data,gligen,report}.py`, `scripts/active/run_study1_gligen_scc.sh` (L40S, 4 h, `STUDY1_LIMIT` sets smoke mode), `tests/studies/test_box_conditioned.py`.
  - 7/7 CPU tests pass, including the real COCO split (1,901 eligible → 813 study rows; no overlap with the confirmation, training or development rows).
  - An inline CPU check of LCM-LoRA loading onto the GLIGEN UNet was interrupted, so the GPU smoke job verifies it instead (the code fails if the LoRA attaches to zero layers).
- **Next:** GPU smoke job (2 rows × 7 runs), then the full job.

## 2026-11-05 — merge E17 into main; branch cleanup to main only

- **Merge:** E17-student-response-geometry merged into main after its verification 8434292 passed (354/354 at ba27203). The only conflicts were in UPDATES.md and JOB_LOG.md, where both sides added top entries. Both were kept: main's E18/E19/DOC8 entries first, then E17's. The outcome stays inconclusive.
- **Cleanup (user approved):**
  - Local branches deleted: 32 merged, plus E11 (merged into main but ahead of origin), plus A2-presentation-figures and W3-presentation-through-e7 (unmerged; their GitHub copies are kept).
  - 24 worktrees removed after copying their 12 real scheduler logs to `runs/worktree-logs/`.
  - 15 GitHub branches already in origin/main deleted.
  - The full SHA inventory is in `runs/branch-inventory-before-cleanup-2026-11-05.txt`.
- **Next:** delete the E17 branch and worktrees, push main to origin (user requested), then delete origin/E11 once it is contained in origin/main.

## 2026-11-05 — DOC8 record E19 merge reference

- **Unit/branch:** DOC8-e19-merge-reference (docs only).
- **Merge:** `E19-layout-aware-response-adapter` merged into main as 9dd181f (`merge: E19-layout-aware-response-adapter positive layout-aware response adapter with E18 negative costate push`), no conflicts. Main had not moved since branch point 20a9099.
- **Verification on main after merge:** E19, E18 and E14 test modules OK (2 cores). Full suite was 361/361 on the branch head immediately before the merge.
- **State:** E17 remains on its own unmerged branch. User-owned dirty AGENTS.md and untracked root files (.codex/, graphify-out/, research_notes/, sidechat-md, the midterm .pptx) are untouched.
- **Next:** GAD-trained response adapter as a new E-unit (spec first); confirmation on fresh prompts.

## 2026-11-05 — E18/E19 branch renamed and closed for merge

- **Branch:** `ReAttempt` (user-named) renamed to `E19-layout-aware-response-adapter` to follow the `<PREFIX><number>-<description>` convention. It holds E18 (learned costate push, negative) and E19 (layout-aware response adapter, positive exploratory signal, plus the matched TDM/GAD grid addendum), and a presentation helper `scripts/presentation/midterm_strips.py`.
- **Verification before merge:** full offline suite 361/361 OK (2 cores, `.venv`, 127 s) on the branch head. All E19 jobs complete; failed attempts are preserved under `*-failed-*` result folders and logged in JOB_LOG.md.
- **Not merged by this unit:** E17-student-response-geometry (separate unmerged branch); user-owned dirty AGENTS.md and untracked root files are untouched.
- **Next:** a GAD-trained response adapter (about 4 GPU-h on L40S); confirmation on fresh prompts.

## 2026-11-05 — E19 complete: POSITIVE exploratory signal (registered rule passed)

- **Jobs:** seed 1 rerun 8446617 (L40S, 4812 s) and extension 8446618 (L40S, 439 s) both completed. All 3 primaries and all 3 extensions are now complete. `aggregate` and `grid` were run on CPU; copies are in `experiments/E19-layout-aware-response-adapter/final-report/{aggregate-report,grid-report}.json`.
- **Outcome:** `positive_exploratory_signal`; every gate is true (complete, above_scalar, at_least_gad, clip_quality, kid_quality).
  - tdm_unet − tdm_scalar IoU≥0.50: +0.094, paired prompt-bootstrap 95% CI [+0.042, +0.151]. Hits are 80 vs 62 of 192.
  - tdm_unet − gad_box_nudge: +0.094 [+0.042, +0.146].
  - tdm_unet − no-layout ablation: +0.104 [+0.057, +0.151].
- **IoU≥0.50, mean±std over 3 seeds:**
  - teacher: unguided 18.8±4.7, guided 66.1±2.4;
  - TDM: plain 16.7±3.3, scaled nudge 32.3±6.3, 1× nudge 36.5±3.3, U-Net 41.7±2.4, oracle 64.6±1.8;
  - GAD: plain 17.2±1.6, nudge 32.3±3.9, TDM-α scalar 30.7±0.9, TDM-trained U-Net 35.9±7.2, oracle 66.1±3.3.
- **Quality and timing:** KID excess ×10⁻³: U-Net 3.2±0.8, scalar 3.5±1.0 (allowance 6.85). CLIP 0.315 vs 0.314. Time 0.27 s vs guided teacher 1.20 s.
- **Caveats:**
  - At IoU≥0.3 and center, the U-Net is level with or below the simple baselines (67.7 vs 65.6 scalar and 71.4 GAD nudge), so the gain is in tight placement.
  - Addendum contrasts are not gates. gad_unet − gad_box_nudge is +0.036 [−0.016, +0.094], an interval that includes zero.
  - Selected epochs 10/8/10, which indicates overfitting and that more data is needed.
  - The 64 development prompts were reused across E14–E19; confirmation on fresh prompts is still pending.
- **Presentation:** deck updated to the 3-seed numbers.
- **Next:** merge ReAttempt after review; confirmation on unused prompts; a GAD-trained adapter; more data.

## 2026-11-05 — E19 seed 1 failed on GPU mismatch; seeds 0 and 2 plus their extensions complete

- **Seed 1 primary (8438993):** ran on an A40 for 7243 s and collected all 4,160 pairs. It then failed the registered dev check against E14's seed-1 cache, which was produced on an L40S (ConsistencyError E19_dev_state_vs_E14). This is the same FP16 cross-architecture issue as extension 8439556. The primary jobs were never pinned to the source GPU type, which was an oversight when the extension fix was made. Its extension 8440547 then failed fast because no frozen primary report existed.
- **Complete:** seed 2 primary 8438994 (L40S, 4957 s) and extensions 8440546 (seed 0, 286 s) and 8440548 (seed 2, 279 s).
- **Preserved:** `results/E19-layout-aware-response-adapter/replicate-1/` (pairs cached on an A40) and `extension-1/`.
- **Rerun (user approved option A):** failed dirs moved intact to `replicate-1-failed-8438993/` and `extension-1-failed-8440547/`. Resubmitted 8446617 (seed 1 primary, L40S, 3 h, commit 35a630e) and 8446618 (seed 1 extension, L40S, -hold_jid 8446617, commit 2f58b6d); qstat confirms gpu_type=L40S.
- **2-seed interim (seeds 0 and 2, IoU≥0.50 mean±std, hits/128):**
  - TDM: plain 17.2±4.4 (22), scaled nudge 35.2±5.5 (45), 1× nudge at 674 35.9±4.4 (46), U-Net 43.0±1.1 (55), oracle 65.6±0.0 (84);
  - teacher: unguided 21.1±3.3 (27), guided 64.8±1.1 (83);
  - GAD: plain 18.0±1.1 (23), nudge 34.4±2.2 (44), TDM-α scalar 30.5±1.1 (39), TDM-trained U-Net 39.8±3.3 (51), oracle 68.0±1.1 (87).
  - KID excess ×10⁻³: U-Net 3.5±0.8, scalar 2.9±0.1, plain 2.5±0.6, GAD U-Net 6.0±4.5 (allowance 6.85). Both seeds select epoch 10.
  - Descriptive only: the registered decision waits for all 3 seeds.
- **Presentation:** midterm deck (Artifact, private) updated with these 2-seed numbers.

## 2026-11-04 — E19 extensions resubmitted on matching GPU types (user approved)

- **Fix:** 2f58b6d makes the extension fail fast unless its GPU name equals the primary run's `run.json` GPU. E19 tests 14/14 OK.
- **Preserved:** the failed seed 0 extension was moved intact to `results/E19-layout-aware-response-adapter/extension-0-failed-8439556/`.
- **Jobs:** held 8439557 and 8439558 were deleted before starting. Resubmitted from `.worktrees/E19x-execution-2f58b6d`:
  - 8440546: seed 0, L40S;
  - 8440547: seed 1, A40, -hold_jid 8438993;
  - 8440548: seed 2, L40S, -hold_jid 8438994.
  qstat confirms gpu_type and h_rt=3600. Not actively monitored.

## 2026-11-04 — E19 extension seed 0 failed (job 8439556); seed 1–2 extensions held

- **Failure:** 8439556 ran 525 s on an NVIDIA A100 80GB. gad_plain, gad_scalar, gad_unet and gad_transport_oracle completed 64/64. tdm_box_nudge failed the registered live-state check (`assert_same` atol 1e-4/rtol 1e-3) against the cached TDM s674, which seed 0's primary run produced on an L40S. FP16 kernels differ across GPU architectures; the check failed closed as designed. Outputs preserved in `results/E19-layout-aware-response-adapter/extension-0/`.
- **Implication:** the extension must run on the same GPU type as its primary seed (seed 0 L40S, seed 1 A40, seed 2 L40S). Otherwise every cross-run contrast, GAD ones included, mixes in hardware noise.
- **Action:** 8439557 and 8439558 put on user hold (qhold) so they cannot start on a mismatched GPU. Primaries 8438993 (A40) and 8438994 (L40S) are still running.
- **Proposed fix (awaiting user OK):**
  1. Add a fail-fast check that the extension's GPU name equals the primary run's.
  2. Move the failed extension-0 to `extension-0-failed-8439556` (preserved).
  3. Delete the held 8439557/8439558.
  4. Resubmit 3 extensions pinned by gpu_type (seed 0 L40S; seed 1 A40 with -hold_jid 8438993; seed 2 L40S with -hold_jid 8438994).
  That is about 3 × 10 min GPU, within the approved ceiling.

## 2026-11-04 — E19 matched TDM/GAD grid addendum implemented; seeds 1–2 released

- **Why:** the primary comparison with `gad_box_nudge` is confounded by student, strength, application step and training budget. The user asked to add the GAD methods, then release seeds.
- **Registered first:** `experiments/E19-layout-aware-response-adapter/addendum-gad-grid.md` (3e18011). It was registered after seeing seed 0's primary methods but before any new method ran. The new contrasts are descriptive, not gates; the primary E19 rule is unchanged.
- **New methods (per-seed extension job):**
  - gad_plain;
  - gad_scalar, using TDM's E14 α (transferred);
  - gad_unet, the TDM-trained U-Net on live GAD inputs (transfer test);
  - gad_transport_oracle, the teacher's r* from GAD's own s674;
  - tdm_box_nudge, a 1× δ674 at 674 on TDM, matching gad_box_nudge.
- **Inputs and outputs:** the extension reads the frozen primary report, best checkpoint and dev pairs read only, and writes `results/E19-layout-aware-response-adapter/extension-<i>/`. `grid` merges the primary and extension reports.
- **Code:**
  - `response_unet/extension.py`, plus extend/grid commands in `run.py`;
  - `LayoutBackend` now subclasses E18's `CostateBackend` and adds `collect_gad_pair`;
  - `scripts/active/run_e19_extension_scc.sh` (1 h);
  - `student_response/backend.py`: no teacher nudge for any `*_plain` method. E14's behaviour is unchanged because tdm_plain was the only one.
- **Seeds 1–2:** primary jobs 8438993/8438994 released with `qrls` (they run the unchanged frozen commit 35a630e).
- **Verification:**
  - 14/14 E19 tests;
  - full offline suite 361/361 OK (2 cores, 119 s);
  - on CPU, seed 0's real frozen report, selected epoch-10 weights and 64 dev pairs load and predict.
- **Approval:** the extension (3 × 1 GPU, 8 slots, 1 h) falls within the user-approved E19 ceiling of 9 GPU-h and is recorded under `approval.json` → `extension`.
- **Submitted:** extension commit 260a041, checkout `.worktrees/E19x-execution-260a041`. Jobs 8439556 (seed 0, queued), 8439557 (seed 1, -hold_jid 8438993), 8439558 (seed 2, -hold_jid 8438994). Primary seeds 1–2 are running (A40 scc-211, L40S scc-504). Not actively monitored; the user reports job end, then run `grid` and `aggregate` on CPU.

## 2026-11-04 — E19 replicate 0 completed; replicates 1–2 submitted (8438993, 8438994)

- **Replicate 0 (8435670):** replicate_completed, L40S scc-511, 5083 s app. Pairs: 3,680 train, 416 validation, 64 development, 0 errors. Dev pairs reproduce E14 exactly (max relative difference 0.0).
- **Training:** U-Net best epoch 10 (validation MSE 0.537); it overfits afterwards (epoch 60 validation 0.723 at train 0.129), and selection uses epoch 10. The no-layout ablation selects epoch 9 (0.551).
- **Fit on dev (relative MSE / cosine / norm ratio):**
  - scalar 0.701 / 0.569 / 0.587
  - U-Net 0.559 / 0.664 / 0.716
  - no-layout 0.562 / 0.657 / 0.660
  The adapter now genuinely beats the scalar at predicting r*; layout inputs add little to the fit.
- **Replicate 0 IoU≥0.50 (one seed, not a decision):** plain 0.203, scalar 0.391, GAD 0.328, oracle 0.656, U-Net 0.422, no-layout 0.328. KID excess U-Net 0.0029 (within the allowance), CLIP 0.3200 (highest). 0.267 s/image vs scalar 0.237.
- **Hold:** user asked to hold off on seeds 1–2 right after submission; both jobs put on user hold with `qhold` (state hqw), never started, no GPU used. Release with `qrls 8438993 8438994` or cancel with `qdel` on the user's instruction.
- **Next:** await user decision on replicates 1–2.

## 2026-11-04 — E19 replicate 0 pilot submitted (job 8435670)

- Execution commit 35a630e in `.worktrees/E19-execution-35a630e` (clean). qstat audit: project cs599bg, gpus=1, gpu_memory=48G, h_rt=10800, mem_per_core=8G × omp 8, mail abe. Output `results/E19-layout-aware-response-adapter/replicate-0/`.
- Not actively monitored at the user's request; the user reports job end. Then check `run.json`, `fit.json` and the report; submit replicates 1–2 only if replicate 0 completed cleanly.

## 2026-11-04 — E19 layout-aware response adapter implemented; approved

- **Unit/branch:** E19-layout-aware-response-adapter on `ReAttempt`; spec/config registered first in 65cb3e4.
- **Why:** E14/E18 learning-setup flaws: no box/prompt input, 512 pairs, renormalised MSE direction (E18), and ResponseNet's ≈29-pixel receptive field. Target returns to E14's r* (oracle 65%).
- **Design:**
  - inputs s674, δ674, box mask and teacher object-token attention at 674 (10×64×64);
  - LayoutUNet with widths 64/128/256/256 and 12,396,036 parameters (spec gives widths, not a count; my chat estimate of ~5M was wrong). Strided-conv down, conv+PixelShuffle up, so it is deterministic;
  - 512 train rows × 8 noise seeds = 4,096 pairs per replicate. Every 10th train row is validation for epoch selection; dev untouched;
  - AdamW 3e-4, cosine schedule, 60 epochs, keeping only `latest`/`best` checkpoints;
  - ablation without box/attention.
- **Files:** `src/guidance_benchmark/pixart/response_unet/{model,core,backend,run}.py`, `scripts/active/run_e19_scc.sh`, `tests/pixart/test_response_unet.py`.
- **Verification:** 11/11 E19 CPU-fake tests pass (2 cores). Full offline suite 358/358 OK (2 cores, `.venv`, 196 s). No local GPU, so GPU determinism of training is first exercised by the replicate 0 pilot; pairs are cached, so a fix would not recollect.
- **Approval:** user approved 3 jobs × (1 GPU, 8 slots, 3 h), pilot first, no active monitoring ("Yes. Also dont actively monitor. I will tell when job ends."). `approval.json` recorded.
- **Next:** commit after the suite passes, submit replicate 0, wait for the user to report job end, then check and submit replicates 1–2.

## 2026-11-04 — E18 complete: NEGATIVE

- **Jobs:** 8434431/8434526/8434527 all replicate_completed on L40S; app runtimes 514/463/423 s (≈0.39 GPU-h of 6 approved). Aggregate `results/E18-learned-costate-push/report.json`, committed copy `experiments/E18-learned-costate-push/final-report/aggregate-report.json`.
- **IoU≥0.50 (mean±std, 3 seeds × 64 rows):** plain 0.167±0.033, scalar 0.323±0.063, GAD+nudge 0.323±0.039, oracle 0.646±0.018, local push 0.375±0.031, exact costate 0.281±0.016, learned costate 0.198±0.018.
- **Quality:** KID excess (allowance 0.0068) scalar 0.003, GAD 0.003, local 0.035, exact 0.017, learned 0.053; CLIP ratio learned 0.903 (<0.95), local 0.910, exact 0.958. FID vs teacher ref: scalar 149, learned 271.
- **Gates:** complete ✓; learned>scalar ✗ (diff −0.125, 95% CI [−0.214, −0.042]); ≥GAD ✗; CLIP ✗; KID ✗. Secondary: exact−scalar −0.042 [−0.104, 0.016]; exact−local −0.094 [−0.177, −0.010]. Learned↔exact direction cosine on dev 0.079±0.017 (adapter did not learn the target; dev MSE rose while train fell).
- **Reading:** the one-step pulled-back box-energy gradient is not a better push direction than the teacher's own local nudge, and the 512-row adapter cannot predict it. η=0.30 (5×) breaks quality for all push methods. E14 baselines reproduced exactly (same scalar/GAD/oracle numbers).
- **Next:** user decision. Branch ReAttempt not yet merged into main.

## 2026-11-04 — E18 replicate 0 completed; replicates 1–2 submitted (8434526, 8434527)

- **Replicate 0 (8434431):** replicate_completed, NVIDIA L40S scc-503, 514 s app runtime (setup 133 s), peak 5.9 GB. All 7 methods complete 64/64.
- **Replicate 0 IoU≥0.50 (one seed, not a decision):** plain 0.203, scalar 0.391, GAD+nudge 0.328, oracle 0.656, local push 0.406, exact costate 0.281, learned costate 0.219. KID excess: local push 0.031, exact 0.010, learned 0.040 (allowance 0.0068); scalar 0.0029. Learned-vs-exact direction cosine on dev 0.09; adapter dev MSE rose 0.994→1.064 while train fell 0.997→0.835 (no generalisation of the costate direction).
- **Jobs:** 8434526 (replicate 1) and 8434527 (replicate 2) submitted from the same frozen checkout/commit per the approved release plan; both qw.
- **Next:** on completion, aggregate with `python -m guidance_benchmark.pixart.student_costate.run aggregate` (CPU) and report against the registered rule.

## 2026-11-04 — E18 replicate 0 pilot submitted (job 8434431)

- **Branch:** ReAttempt; execution commit 0308f26 in frozen checkout `.worktrees/E18-execution-0308f26` (clean tracked tree; runtime dirs symlinked to the main checkout as in earlier execution worktrees).
- **Job:** 8434431 `grmd-e18`, project cs599bg, qstat audit: gpus=1, gpu_memory=48G, gpu_type A40|A100|L40S|H200, h_rt=7200, mem_per_core=8G × omp 8, mail abe to dbeeby@bu.edu, notify TRUE. State qw at submission. Output `results/E18-learned-costate-push/replicate-0/`, scheduler log `runs/` in the execution checkout.
- **Next:** when 8434431 ends, check `run.json`/report and runtime. Submit replicates 1 and 2 from the same checkout only if replicate 0 completed cleanly; otherwise preserve outputs and diagnose before any new allocation. No automatic retries.

## 2026-11-04 — E18 learned costate push implemented on branch ReAttempt; awaiting resource approval

- **Unit/branch:** E18-learned-costate-push on branch `ReAttempt` (name requested by the user; departs from the `E<n>-description` convention). E17 is allocated on its own unmerged branch, so this is E18. Spec/config registered first in 34592d9.
- **Why:** E14–E16 asked the adapter to predict a five-nudge teacher response while it sees only the first nudge, so MSE training returned a shrunken mean (E15). E18 keeps the E14 adapter, inputs and optimiser and changes only the target to the costate push: the box-energy gradient at the student's own 449 landing state, pulled back through one differentiable TDM step to s674, applied at 674 with the teacher size rule and fixed η=0.30 (5×0.06).
- **Files:** `src/guidance_benchmark/pixart/student_costate/{core,backend,run}.py`, `scripts/active/run_e18_scc.sh`, `tests/pixart/test_student_costate.py`, `experiments/E18-learned-costate-push/{spec.md,config.json}`. No earlier unit's code changed.
- **Frozen inputs:** E14 replicate pair caches, teacher stores, scalar α and data rows are read only and hash-checked (checked on CPU for all three replicates: 512/64 pairs, matching seeds and teacher pairing). Teacher, students, detector, CLIP, thresholds unchanged; confirmation/test closed.
- **Methods:** tdm_plain, tdm_scalar, gad_box_nudge, tdm_transport_oracle, tdm_local_push (ablation), tdm_costate (exact), tdm_costate_learned (primary). Decision: paired prompt-bootstrap lower 95% bound of learned−scalar IoU≥0.50 > 0, learned ≥ GAD, CLIP ratio ≥ 0.95, KID excess ≤ 0.006848.
- **Verification:** 8/8 new E18 CPU-fake tests pass (2 cores). Full offline suite (2 cores, `.venv`): 347 tests, 345 passed; 2 failed only from setup — the launcher test read the walltime while it was being raised to 2 h mid-run, and an E13 test needed `third_party/GAD`, which the new worktree lacked (symlinked to the main checkout like earlier execution worktrees). Both modules rerun: 22/22 OK. No lint tool installed.
- **Approval:** user approved 2 h walltime and submission ("keep 2 hours. then submiut"); recorded in `experiments/E18-learned-costate-push/approval.json`.
- **Next:** submit replicate 0 as pilot (1 GPU, 8 slots, 2 h; user raised walltime from 1 h), replicates 1–2 only after it completes cleanly. Expected ~15 min per replicate, ceiling 6 GPU-hours.

## 2026-11-05 — E17 merge verification passed; closed for merge

- **QA:** 8434292 released and passed: 354/354 full offline tests at ba27203, 201.9 s on 2 CPU cores, no GPU. The report-count repair is therefore verified. The E17 scientific outcome stays **inconclusive** (288/288 cases complete).
- **Integration:** this branch is merged into main by the user-approved branch cleanup; main is then pushed to origin at the user's request. Original cases and reports are unchanged.

## 2026-11-04T19:33:06.235478+00:00 — branch cleanup gated on E17 report-fix verification

- **User scope:** Delete merged branches, integrate completed unmerged work; ReAttempt explicitly excluded, presentation branches retained under earlier exception. Origin refs fetched;30localbranches alreadyreachablefrommain,15remotebranches alreadyreachablefromorigin/main. Original worktreefiles/runtime data will remain; checked-outmergedrefs can be detachedatunchangedHEAD. Noforcepush/historyrewrite/mainpublication.
- **E17:** Report countfix/result commitba27203; original288cases/sharedreports unchanged, correctedoutputunderrepaired-report and final-report. CPU-only verification8434292 submitted held,resource/env/mailauditpassed;2slots16GiB30min,0GPU,expected3–5min afterstart. Frozen .worktrees/E17-merge-verify-ba27203; original354tests passedbeforefix,15narrowtests passafterfix. JOB_LOG hascompletedoriginaljobactualapplicationtimes andnewQAID.
- **Next:** ReleaseCPUQA;pruneonlyprovenmergedlocal/remote refs withSHAinventoryretained,neverReAttempt/presentations/unmergedE17. AfterfullQApassmergeE17,preserveuseredits,thenfinishcleanuprecordonboundedCHOREbranch. IfQAisqueued,do notmergeuntestedrepair. Do notread/modifyReAttemptfiles orlaunchmoremodeljobs.

## 2026-11-04T19:31:29.974431+00:00 — E17 report finalized before authorized branch cleanup

- **State:** Both E17jobs finished;354 original full-suite tests passed,288/288 authenticated case records complete,outcomeinconclusive. New final-report/report.json/report.md and verification/manifest generated from saved records only; no models/archives/newGPUjobs. GPU NVIDIA L40S, application411.182s; actualstart/end copiedtoJOB_LOG next.
- **Repair:** Cleanup audit found requested-case count overwritten by boolean FDgroup loop variable. Regression observed False!=9; renamedlocalvariable,15/15 focusedtests pass0.323s,Ruff andBlackcheckpass. Repaired aggregate exactly matches original except requested=288. Original run/cases/rootreports preserved (important for concurrentReAttempt); corrected runtime under repaired-report/ and committed final-report. Fullpostfixsuite pendingCPUverification beforemerge.
- **User request:** Mergefinishedbranches/prunemergedbranches;explicitlyignoreReAttempt. Preserveitsbranch/worktree and user-ownedmainAGENTS.md/untrackedskills/graph/research_notes/sidechat. Earlierpresentationexception remains; keepA2/W3. Remote refs refreshed successfully; only remove remotebranches alreadyreachablefromremote main,do notpublishunrequestedmainhistory.
- **Next:** Committhisnarrowrepair/results,runfullCPUQA2cores,noGPU;afterpassmergeE17andperformadministrativecleanup. DetachcleanmergeddevelopmentworktreesatunchangedHEADbeforedeletingtheirbranchrefs;retainallfiles,runtimeoutputsandhistoricalexecutioncheckouts. Noforcehistoryrewrite or deletingunmergedwork.

## 2026-11-04T18:01:59.379116+00:00 — E17 released; exact takeover state

- **Jobs:** qrls succeeded for8433252 CPUverification and8433253 GPUdiagnostic. One qstat confirmation:8433252 qw,8433253 hqw on predecessor8433252; no diagnostic models running at this check. All unrelated harness/desktop jobs untouched.
- **Source:** Frozen execution147b486a3e0c25f33aca7acd94a6d79e3b84f253; developmentbranch E17-student-response-geometry,submissionlogbf2ac12. Source/manifest/config remainunchanged; main20a9099 containscompletedE16 and user edits preserved. Local graph refreshed,guide points to activeE17.
- **Pending verification:** Full354-test QA must pass and logfileSHA match before GPUmodel loading. RealGPUFP16/VRAM/timeprojection pendingpilot. Desktop15focusedtests+tinyfixture,lint/annotations/Black/shell/sourcepreflightpass. No backgroundlogmonitor; not claiming fullQA or actualGPUresults yet.
- **Next requested status:** Read results/E17-student-response-geometry/verification/147b486a3e0c25f33aca7acd94a6d79e3b84f253/verification.json and run.json/report.json. If completed, authenticateall288cases,sourceSHA,reportedmetrics and collectboundedaccounting; commitcompactgeneratedsummary and updateJOB_LOG. Preserveinconclusive/negative/failedoutcomes. No replacementjob,training,conditioningarchitecture or integration until separately registered after findings. Ifpilotfails, preserveerror/partialsand diagnose; oneallocationbudget prohibits silentretry.

## 2026-11-04T18:00:40.615948+00:00 — E17 held submissions audited

- **Branch/execution:** E17-student-response-geometry, code147b486a3e0c25f33aca7acd94a6d79e3b84f253, immutable .worktrees/E17-execution-147b486. Registration64d642f and reviewed15-test implementation committed before submission.
- **Jobs:** CPUQA8433252 (2slots16GiB30min,noGPU) → diagnosticGPU8433253 (oneL40S48GB,omp8×8GiB64GiB,2workercores45min). qstat projectcs599bg/cache/source/commit/paths/mailabe+notify/dependency audit passed. All held before release. Runtime audit/jobs.json saved under results/E17-student-response-geometry/submission/,JOB_LOG updated.
- **Gates/next:** Release audited holds; code requires same-commit354-test pass before models, then measured≤2100s admission before bulk. GPU memory/precision reliability pending actual pilot. Expected15–35min afterGPUstart plusqueue/QA. No teacher/student/adapter training,decode,evaluatorinference,confirmation/test or retries. On next requested status read savedverification/run/report only; collectall288caseoutcomes,sourcechecksandaccounting,thenupdatehandoff. Do not start conditioning/target training until mechanism findings and separate registered unit.

## 2026-11-04T17:58:39.092399+00:00 — E17 implementation and reviewed regression checks pass

- **Branch/registration:** E17-student-response-geometry, preregistered64d642f. New response_geometry.py/response_geometry_run.py,15 analytic/boundary tests and CPU/GPU launchers; E1–E16 scientific source paths unchanged. Input manifest pins2445 existing files (613339bytes); real JSON/hash-only preflight completed, no model construction/inference locally.
- **Checks:** 15/15 focused tests pass0.135s, including tiny complete geometry/conflict/aggregation pipeline, fractional cells, nonlinear residual, corruption/orphan preservation, fatal GPU classification, source row/hash/per-image seed identity, nested checkpoint seed lookup, budget and QA gates. Black1worker, Ruff E/F/annotations and shell syntax passed; full354-test suite pending CPUbatch. Static type checker unavailable; annotation checks performed. Desktop commands affinity1–2cores,BLAS/OpenMP≤2,interop1,sequential tests/smoke.
- **Final review:** Fresh read-only review found two Important issues (corrupt/uncommitted recovery and omitted summary fields); tests observed failing then fixed. All registered per-replicate/snapshot means/std/undefined counts and separate unreliable probes now saved. Source preflight caught actual per-image E11 seed namespace, fixed with a literal seeded fixture. Ruling: fatal CUBLAS/device assertion handling upgraded to material because spec requires aborting fatalGPU failures; regression and explicit classifier implemented. No deferred minor findings or declined behaviors beyond allocation boundary.
- **Allocation ruling:** Under maxONE45min GPUallocation, checkpoints recover only within the same job/source fingerprint. Cross-allocation automatic resume is explicitly not implemented/authorized; future replacement requires separate budget/protocol decision. Original payloads and partials are preserved. This avoids silently exceeding0.75GPUh.
- **Next:** Commit exact source/manifest, freeze checkout; submit held2core CPUQA then dependent1L40S48GB/64GiB/2workerGPUdiagnostic, audit/log/release under existing authority. GPU memory, FP16 finite-directional reliability and actual admission remain unverified until pilot. No new training or confirmation/test access; future redesign requires findings and new spec.

## 2026-11-04T17:37:42.265490+00:00 — E17 frozen response mechanism study registered

- **Branch/base:** E17-student-response-geometry in .worktrees/E17-development, from main20a9099 (E16 local merge verified source-identical to339-test execution). User's dirty mainAGENTS.md/untracked skills/graph/sidechat untouched; isolated worktree clean at creation. No branch stacking or scientific source changes to E1–E16.
- **Spec/plan:** experiments/E17-student-response-geometry/spec.md/config.json and docs/superpowers/plans/2026-11-04-e17-response-geometry.md registered before code/inference. Measures all192 existing devcase finite-directional propagation plus96 train snapshot gradient conflicts. Full/target-region clean-latent metrics are proxies; no exact RGB geometry claim. No training, decoding, detector calls,confirmation/test access.
- **Authority/budget:** User “do it” approves proposed mechanism study; earlier necessary-submission authorization persists. One45min L40S48GBGPUjob maximum0.75GPUh,64GiBRAM,2workers; CPUQA2cores16GiB30min first. Pilot admission≤2100s before bulk,atomicpercase resume,no retries. Expected15–35min afterGPUstart subject to measuredpilot; emailbea enabled.
- **Next:** TDD diagnostic core/fixtures, read-only frozen orchestration, focused/staticchecks/fullCPUbatchQA then auditedGPUsubmission. Full model/GPU metrics unverified. Ruling: inline execution/preapproved bounded study takes precedence over skill requests for another plan confirmation; no user authorization is being inferred for later architecture/training changes.

## 2026-11-04T17:35:01.774480+00:00 — E16 closed for integration before E17 mechanism study

- **Unit:** E16-outcome-trained-residual; completed report c85d236, execution f26eaa1. Authenticated339-test QA log and unchanged scientific src/tests/scripts/configs rechecked; all three frozen-model runs complete, generated aggregate and negative/seed caveats retained.
- **Integration:** Local main merge is required by AGENTS work-unit ordering before E17; preserve user-owned dirty AGENTS.md and untracked skills/graph/sidechat. No source overlap with those edits. No files/worktrees deleted or pushed. Scheduler GPU accounting remains a disclosed bookkeeping limitation; application start/end/runtime/GPU and complete result hashes are recorded and scientific acceptance checked.
- **Authority/next:** User approved the theoretical mechanism study with “do it”; proceed with a new preregistered E17 under persistent necessary-job submission authority. First study diagnoses frozen-student propagation and loss-gradient conflict; no new training or evaluator changes. E16 remains exploratory; no confirmation/test access or scientific promotion.

## 2026-11-04T16:41:45.254118+00:00 — E16 all jobs completed; exploratory result saved and verified

- **Branch/source:** E16-outcome-trained-residual, executed f26eaa1; no scientific code/config changed since339/339 full-suite pass. CPU8431894 completed229s wall/224.115s app,exit0/failed0. GPU8431901/8431903/8431904 all report replicate_completed on L40S; app durations473.889/471.025/436.908s. No E16 jobs remain in qstat; unrelated harness/desktop jobs untouched.
- **Deliverables:** experiments/E16-outcome-trained-residual/final-report/report.md,report.json,verification.json,manifest.json generated from authenticated saved reports. Original outputs preserved. JOB_LOG records actual app start/end/GPU/runtime. Full GPU qacct lookup was slow and stopped, so allocation wall/exit accounting remains explicitly pending; no background lookup/monitor remains.
- **Verification:** All3 report SHA pointers, same execution commit,QA log SHA, frozen/input checks,576/576 finite method outputs/zero recorded failures,64/64 updates in both arms/replicate checked. Aggregate CSR means/sample std independently reproduce; all preregistered aggregate gates pass. No models/new images/training or jobs launched while collecting.
- **Interpretation:** Outcome positive_exploratory_signal, not confirmation/statistical-significance or uniform-seed superiority. Joint loses to both controls inreplicate0, wins in1/2; small aggregate improvement. Generated tables contain all IoU cutoffs/center/FID/KID/MSE and quality gates; E11/E14 negative results remain. No follow-up or full integration silently initiated.
- **Next:** User reviews small exploratory result and saved image examples. Complete GPU qacct accounting when responsive; leave E16 branch pending final closure/merge. Main has user-owned AGENTS.md edits and untracked skills/graph/sidechat, all preserved. Do not stash/discard them or duplicate training. Local collection commands sequential1–2cores.

## 2026-11-04T16:02:48.763757+00:00 — E16 released; waiting for CPU verification

- **Jobs/state:** qrls succeeded for8431894/8431901/8431903/8431904. One qstat confirmation: verification8431894 qw; GPU0 8431901 and GPU1/2 8431903/8431904 hqw because dependencies remain. No E16 training running at this check. Unrelated harness/desktop jobs untouched.
- **Branch:** E16-outcome-trained-residual; runtime code remains f26eaa1 in immutable execution checkout; submission records236eeba. JOB_LOG updated. No background log monitoring; queued jobs trigger email begin/end/abort.
- **Next:** On next requested status check inspect verification.json and scheduler. If QA fails, preserve report and fix before any replacement allocation; GPU code exits before models without authenticated pass. If QA and engineering pilot pass, remaining jobs proceed automatically. Collect all reports/accounting at completion; no merge until experiment complete.

## 2026-11-04T16:01:58.919067+00:00 — E16 submitted held and audited; ready for release

- **Branch/code:** E16-outcome-trained-residual; frozen execution f26eaa1e505816387fb69cf61b607f4ca74a830a, .worktrees/E16-execution-f26eaa1. Main/unrelated files untouched.
- **Jobs:** CPU verification8431894 → GPU replica0 8431901 → GPU replicas1/2 8431903/8431904. qstat audit passed projectcs599bg, exact checkout/cache/source/commit, mailabe+notify. CPU2slots16GiB30min,noGPU; GPU1L40S48GB,omp8×8GiB=64GiB,2actual CPUworkers,45min each. TotalGPUceiling2.25h. No desktop training.
- **Gates:** Authenticated same-commit full-suite pass before models; later replicas need engineering-complete0 regardless of scientific outcome. GPU parity/gradients/memory and measured runtime remain pending train-only pilot; preserve failures/checkpoints, no automatic retry/tuning. Existing frozen teacher/student/evaluators/data preserved.
- **Handoff:** JOB_LOG.md records IDs/times/resources; runtime held audit/results at results/E16-outcome-trained-residual/submission/. Release audited jobs next, confirm scheduler once. At completion collect full-suite result, all replica reports and qacct actual start/end/GPU/runtime; aggregate every outcome, update logs before merge. Leave experiment branch active until complete. Desktop helpers pinned sequential1–2cores. Audit helper initially hit system Python3.6 subprocess text incompatibility before writing; rerun uses universal_newlines, no dependency change.

## 2026-11-04 15:58 UTC — E16 implementation verified locally; preparing authorized batch submission

- **Branch:** E16-outcome-trained-residual; registration 7e4d2ad. New isolated outcome_response package, authenticated input-manifest, matched scalar/residual-MSE/residual-joint orchestration, atomic checkpoints, generated reports and CPU/GPU launchers implemented. Earlier experiment paths unchanged. Residual has 115236 trainable parameters; teacher/student/evaluators frozen.
- **Review fixes:** Preserve training memory peak across renderer resets; time actual accumulated control/joint steps and secondary evaluation; enforce 2100-second projected admission; paired transitions and historical scalar replay drift; calibration scaling; tiny complete fixture workflow; authenticated same-commit full-suite gate before GPU loading. All material whole-branch review findings covered by regression checks.
- **Verification:** Fresh 14/14 focused tests pass (2.997s), Black --workers 1, Ruff default/annotation checks and bash -n pass. Full suite pending separate two-core CPU SCC job; GPU gradient/memory/parity checks remain unverified until registered pilot. Existing env module Ruff launcher lacks a venv binary; used installed academic-ml Ruff executable successfully. No dependency installed.
- **Resources/authority:** Latest user explicitly says submit it. Three GPU allocations maximum, each L40S/48GB, eight reserved slots/64GiB RAM but only two CPU workers, 45min ceiling; total GPU ceiling 2.25h. L40S matches all E14 cached pair hardware to reduce cross-architecture RNG/hash drift. CPU-only verification two slots/16GiB/30min. Begin/end/abort email configured. Desktop checks sequential with affinity0–1 and BLAS/OpenMP2; no training/full suite on desktop. Original outputs and unrelated files preserved.
- **Next:** Freeze this commit, submit held CPU verification then dependent GPU replicas, audit resources/paths/dependencies and record job IDs before release. Training only after authenticated full-suite pass; replicas1/2 only after engineering-complete replica0 regardless of scientific outcome. Real throughput estimate produced by pilot before bulk training; no automatic retries or tuning.

## 2026-11-04 07:51 UTC — E16 paused for desktop CPU spike; hard cap verified

- **Incident/authority:** User reports repeated desktop crashes and clarifies8cores total. No test/model process was active at inspection. One VSCode process775853 used8.809cores,with affinity0–31; aggregate userCPU9.29cores. This identifies the observed spike,not a definitive historical crash cause.
- **Mitigation:** Reversibly capped VSCode tree775710 and Codexdaemon776339 plus descendants:21processes/389threads share CPUs0–1. Verified every selected thread inside cap; aggregate measured1.91cores afterward. Prior affinities saved/tmp/grmd-desktop-affinity-before.json. New children inheritcap;mustreapplyifdesktop/IDErestarted. All formatter calls must use --workers1;helpers taskset0,tests/smoke2max,sequential. Avoidlarge tooloutput. Realmodels/fulltraining remainSCC.
- **E16 state:** Registration7e4d2ad;newcore/inputs/backend/reporting/run andtests are currently uncommitted. Eight focusedCPUtests passed2.070s before the additional seed-boundary test;new9th test pending. No E16GPUjobs submitted. No original model/evaluator/data modifications.
- **Review outstanding:** Preserve pre-render training peakmemory (run_method resets stats);measureactual MSEfine8-micro optimizerstep andsecondaryCLIP cost;budgetmustfitsoftstop2160s minusfinishingreserve;add joint-vs-scalar/control paired transitions and scalar replaydrift;add CPUfake orchestrationcoverage. GPUcalibration should scale128 thenunscale gradients toavoidFP16underflow. These must be fixed/verified before release.
- **Next:** Continue lightweightimplementation under verifiedcap;single-workerformatting,shortCPUchecks only;fullverification canuseCPUbatch,then frozenGPUengineeringgate/training submission. Originaluserauthorization persists;do notclaimbuilt/ready orsubmitunverifiedGPUjobs. sidechat-md untouched.

## 2026-11-04 07:12 UTC — E16 outcome-trained residual registered

- **Branch:** E16-outcome-trained-residual from maina0a458d, .worktrees/E16-development. User approved proposed scalar+residual with final-placement supervision;prior explicit authority for needed submissions persists,desktop≤5CPU.
- **Spec/config/decision:** experiments/E16-outcome-trained-residual/spec.md/config.json,decision0005,proposalextension and implementationplan registered beforecode/runs. Same frozen teacher/TDM/E14cached512train+64dev×3. New zero-output residual115236params;warm30epochs then identical-start MSE-only vs joint one-epoch branches. Joint loss includes differentiable final-student latent consistency plus frozen teacher attention boxproxy;train-only8-row gradnorm weights,independent frozen detector/quality evaluation. No architecture/strength/split/evaluatorchanges.
- **Budget:** ≤3GPUjobs×45min=2.25GPUh,includingrep0 train-only engineeringpilot;2workerCPU/job,8slots64GiB,1GPU≥48GB,mailbea. Otherreplicas depend on engineering-complete0,not scientific outcome. Measuredpilotbudgetmustfit beforebulk;no newapprovalpause under userauthority. No teacher/student retraining or confirmation/test access. E14negativepreserved.
- **Next:** TDDcore and differentiablegradients/branch/resume,freezeGPUbackendandreport,CPUtinyverification/fullsuite/review,thenauditedsubmission. RealGPUgradients/memory remainunverified untilpilot. sidechat-md untouched.

## 2026-11-04 06:43 UTC — E15 merged; diagnostic complete and no follow-up submitted

- **Merge:** 3d2820378f9f7332fca7d9584326481028f2a787; E15-response-mechanism-diagnostic. Main src/tests/scripts match executed/tested b959967; report and all tested source hashes verified aftermerge.325/325suite previouslypassed; only generated result/metadata/docs followed. JOB_LOG now has job8424593actualstart/end,90swall/44.23sapp,2CPU,noGPU,exit0/failed0. All192cases verified andsummary reproduces exactly.
- **Evidence:** experiments/E15-response-mechanism-diagnostic/final-report/summary.md,report.json,accounting.json,verification.json; original rawoutputs andarrays preserved. Usesnudge;learnedimproves direction/global/targetboxMSE versus scalar,while E14placement stillworse. Below-oracle correction strength alone cannot explain scalar advantage (scalar magnitude evenlower). No causal remedy established. E14 staysnegative.
- **Next:** User reviews findings. Any frozen-student continuation or generation follow-up needs a new registered scope; none submitted. No E15job remainsqueued/running. Preserveexistingworktrees/branches and unrelatedsidechat-md.

## 2026-11-04 06:42 UTC — E15 completed and independently verified

- **Unit/branch:** E15-response-mechanism-diagnostic; job8424593 exit0/failed0,queuep-int,hostscc-pi4.scc.bu.edu,2CPUcores/noGPU. Start2026-11-03T22:12:42+00:00,end2026-11-03T22:14:12+00:00;wall90s,application44.23s,CPU86.248s. JOB_LOG/jobmetadata updated with actuals. Frozen executionb959967 unchanged.
- **Verification:** 192/192complete,three64-case replicates,no failures;all1939input hashes and576case-output hashes verified;all replaychecks pass,maxMSEdifference1e-08;summary regenerated exactly using existing committed summarizer. Tested source hashes still match325/325 suite and reviewed code;no code changed after that verification. Final report/summary/accounting/verification under experiments/E15-response-mechanism-diagnostic/final-report/. Bulky arrays/rawoutputs unchanged/ignored.
- **Findings:** Nudge helps in allthree;normalnormratio0.63497 versus scalar0.59307;normalcosine0.59273 vs scalar0.56872;normal targetboxMSE0.11955 vs scalar0.13147. Thus below-oracle magnitude is real but cannot alone explain scalar outperforming learned in placement. Ignoringnudge,worseglobaldirection or larger targetboxMSE not supported as simple explanations. Causal student-continuation/error-geometry explanation remains unverified.
- **Formatting limitation:** Raw runtime Markdown omitted MSE-gain tablecells although JSON contains all registered correlations; corrected complete final table generated from verified JSON,rawreportpreserved. No model rerun or scientific change.
- **Next:** Commit completed records,mergeverifiedE15 locally,verify source/report hashes andrecordmerge. No next experiment authorized/submitted; propose a bounded frozen-student continuation study separately ifrequested. PreserveE14negative,evaluators/splits/test/confirmation;no training/newimages done here.

## 2026-11-03 22:12 UTC — E15 job8424593 released; queued, precise handoff

- **Branch/unit:** E15-response-mechanism-diagnostic remains active/unmerged until formal diagnostic complete. Frozen execution b959967239a784d23f7ed20828941064d0d807c9, .worktrees/E15-execution-b959967; do not edit or duplicate it. Released8424593 after audited source/resources/mail and pre-release log commit a623f7c; last observed qw.
- **Job:** projectcs599bg,CPU2slots/2workers,16GiB,h_rt30min,no_gpuTRUE,0GPUhours; expected745s (~13min) afterstart. Mailbegin/end/abort dbeeby@bu.edu. Source/student/teacherweights untouched; no generation/training/decoder/detector. Desktopwork remains≤5cores,alltests/smoke2coressequential.
- **Records:** JOB_LOG.md and experiments/E15-response-mechanism-diagnostic/job-8424593.json updated; README has exact next-agent checks. Full325/325 passed109.930s,one-case parity and reviewregressions pass,lint/annotations/shell pass.
- **Next:** At requested completion boundary check8424593 andqacct;read results/E15-response-mechanism-diagnostic/formal/report.json/report.md and attemptmetadata. Require192/192complete,allthree64case replicates,sourceimmutable/replaychecks;report allsignals/failures,actualstart/end/runtime/host/noGPU inJOB_LOG,commit smallsummary/manifests andmergefinishedunit. Ifqueued,wait for usercheck-in/email;no backgroundlogmonitoring. Ifincomplete preserve errors;noautomaticretry/scientificchanges. OriginalE14negative stays. Main remains0245262; all in-flight E15 records on this branch/worktree,not main.

## 2026-11-03 22:10 UTC — E15 job8424593 held and audit passed

- **Branch:** E15-response-mechanism-diagnostic; frozen execution b959967, .worktrees/E15-execution-b959967. Submitted8424593 at2026-11-03T22:09:46+00:00 under explicit userauthority; exact qstatresource/project/mail/source audit passed. Request CPU2slots/2workers,16GiB,h_rt1800,no_gpuTRUE,projectcs599bg,mailabe/notify. NoGPU.
- **Records:** JOB_LOG.md, experiments/E15-response-mechanism-diagnostic/job-8424593.json and ignored submissionintent/auditrecord. Expected745s (~13min after start),30minceiling. Clean source/tested-file hashes verified. No model/training/evaluation gates changed.
- **Next:** Commit this record,release8424593,checkbounded schedulerstate. On completion collect all192cases/report/failures andqacctactuals,updateJOB_LOG/UPDATES;mergeonlycompletedverifiedunit. Ifqueued leave exacthandoff onbranch;do notmonitorlogs or launch extra scientific changes. Desktopremains≤5cores,verification2sequential.

## 2026-11-03 22:08 UTC — E15 verified; user-authorized CPU submission ready

- **Branch:** E15-response-mechanism-diagnostic. Full325/325 passes109.930s,two-core affinity/BLAS/OpenMP2,torchinterop1;10focusedtests pass0.493s. Ruffdefault/ANN,Black,bash-n pass. Budgetbuilder lambda lint finding corrected to typed function. Read-only review findings both fixed with observed red/green regressions. Legacy src paths unchanged. Public verification.json pins exact tested source/log/smoke/input hashes.
- **Smoke/budget:** Final clean2da267e one-case replay passes; MSEerror4.85e-09,case0.810s,sourcehashesunchanged. Generated expected745s (~13min),CPU2slots/16GiB,noGPU,30minceiling.0GPUhours. Later smoke slower than first; conservative final measurement retained,not selected forspeed.
- **Authority/next:** User explicitly permits needed jobs without waiting. Commit registration/budget/results-verification,createimmutablecheckout,hold-submitoneCPUjobprojectcs599bg,no_gpuTRUE,mailbea;auditsource/resources,writeJOB_LOG thenrelease. No retraining,new images,evaluator/test/confirmation changes. Full192-case diagnostic not yet run. sidechat-md untouched.

## 2026-11-03 22:04 UTC — E15 review fixes verified; CPU replay parity established

- **Branch:** E15-response-mechanism-diagnostic. Real one-case smoke on337337b completed0.727s (case0.180s),CPU2cores/interop1,noGPU; replayMSE discrepancy4.85e-9,original source hashes unchanged. Full formal192-case inference remains unrun.
- **Review/TDD:** Added paired scalar-minus-learned MSE-gain correlation; corrupted committed output now yields a preserved-artifact failure record while later cases continue. Both regression tests observed failing then fixed. Ten focused tests pass0.493s. Formal admission regenerates authenticated preflight manifest and requires exact equality; config/library/thread fingerprint binds resume.
- **Resources:** Registered2CPUslots/16GiB/noGPU/30min/mailbea,expected~4–5min with safety from one-case throughput. scripts/active/e15_budget.py generates exact budget and rejects estimate over ceiling. No dependencies/model/gates changed.
- **Next:** Commit reviewed code; final tiny replay smoke,generatebudget,full guarded suite;freezecheckout,heldsubmit/audit/release under explicituserauthority,recordJOB_LOG. No extraapproval needed,desktop≤5cores,tests/smoke2sequential.

## 2026-11-03 22:00 UTC — E15 diagnostic implemented; input manifest registered

- **Branch:** E15-response-mechanism-diagnostic. New response_diagnostic.py, response_diagnostic_run.py, response_diagnostic_report.py; no legacy model/training paths modified. Source SHA/pointer/row/noise/config validation,normalCPUparity,three fixed input conditions,region/geometry metrics,allseed summaries,atomic JSON+NPZ cases,signal-safe25minstop and fingerprint-bound resume. Only115236-param adapters loaded.
- **Registered inputs:** experiments/E15-response-mechanism-diagnostic/input-manifest.json pins all192cached devpairs,epoch30adapters and saved learned/scalar metadata. All source hashes reverified without loading archives in preflight. No train/test/confirmation data.
- **Checks:** Eight focused tests pass0.558s including real synthetic ResponseNet end-to-end/resume/sourceimmutability. Observed initial missingmodule failures and an undefined-metric aggregation failure,then fixed with regression coverage. Ruffdefault/ANN,Blackpass; bash-n CPUlauncherpasses. No deps.
- **Compute/next:** scripts/active/run_e15_scc.sh CPU2slots/16GiB/30min/no_gpuTRUE/mailbea; scheduler resource names verified,existing non-E15jobs untouched. Commit then tiny real one-case replay for CPU throughput/parity;derive budget,fullsuite/review,submit the explicitly user-authorized bounded CPUjob without anotherapproval. Desktoptests/smoke remain2coressequential.

## 2026-11-03 21:51 UTC — E15 response diagnostic registered

- **Branch:** E15-response-mechanism-diagnostic from main0245262, .worktrees/E15-development. User approved the four response diagnostics and explicitly permitted necessary job submission without waiting; desktop≤5cores,verification/smoke2sequential.
- **Spec/plan:** experiments/E15-response-mechanism-diagnostic/spec.md and docs/superpowers/plans/2026-11-03-e15-response-diagnostic.md register all192frozen devcases,normal/zero/fixednormmatchedshuffled-nudge adapter inference; norm/direction/target-box/background errors,baseoffset,savedIoU association; no new images/training/teacher/student/detector/tests or confirmation. E14negative remains.
- **Budget:** CPU-only SCC2slots/16GiB/30min,0GPUhours; expected runtime to be measured on a tiny one-case replay. No new deps. Atomic case resume and input manifest required.
- **Discrepancy/authority:** Latest explicit user request “submit jobs if u need to” supersedes AGENTS.md generic user-submission limitation for this bounded unit; no need ask again. Existing SCC allocation/project/resource pattern will be audited before release.
- **Next:** TDDmetrics/source/resume tests,implement andsmoke,commit manifest/budget,fullchecks/review,submitCPUbatch andupdateJOB_LOG. sidechat-md untouched.

## 2026-11-03 21:21 UTC — A11 merged and verified

- **Merge:** 9b7be15cb868aed1324bead71839f4ea16eb7273; branch A11-e14-response-diagnosis. Main analysis code matches2de7299 and all report/JSON/code hashes match verification.json; src/tests/scripts unchanged. Full315/315 pass123.035s,exact saved-JSON reproduction,Ruff/ANN/Black passed. No new experiments/inference/jobs/archives/dependencies or frozen-policy changes.
- **Deliverable:** analysis/A11-e14-response-diagnosis/report.md and diagnosis.json; public verification.json points at bulky source manifest/runtime verification logs. Shared frozen PixArt teacher identity clarified; current GAD+nudge is a controlled variant. Learned latentMSE improves but all placement criteria worsen versus scalar; hypotheses and recommended diagnostic/ablation sequence documented without claiming a cause. E14 remains negative.
- **Next:** User reviews recommendations; register and budget any chosen correction diagnostic/new experiment separately before execution. No follow-up run approved. Preserve existing worktrees/branches and unrelated sidechat-md.

## 2026-11-03 21:21 UTC — A11 verified and merge ready

- **Branch/code:** A11-e14-response-diagnosis, analysis pipeline2de7299. diagnosis.json/report.md regenerate exactly (--check) from6153 authenticated saved JSON inputs; source manifest hashes unchanged; zero arrays/models loaded. Public verification.json pins code/report/source/log hashes; bulky source manifest and logs in results/A11-e14-response-diagnosis/.
- **Checks:** Full315/315 suite passes123.035s after worktree pinned-upstream link restored (initial314pass/1setup error preserved in runtime log). Sequential2cores,BLAS/OpenMP2,torchinterop1. Ruffdefault/ANN and Blackpass. No analysis-specific mirror tests added; exact all-input regeneration is the meaningful verification. Mypy unavailable. Read-only review correction implemented; scientific/causal caveats explicit. No original E14/evaluator/threshold/split changes.
- **Next:** Localmerge,verify analysis/source equality and report hashes onmain,recordmergeref. Recommend registered direction/norm/region diagnostics,then scalar-residual/conditioning/deployment-aware ablations one at a time; no additional experiment or job authorized. Sharedteacher explanation answered; preserveallnegative outcomes and unrelated files.

## 2026-11-03 21:18 UTC — A11 analysis complete; final verification pending

- **Branch:** A11-e14-response-diagnosis. All192paired cases computed and exactly reproduced; authenticated source JSONs unchanged,arrays/model calls0. Generated tables cover all methods/teacher references,all seeds,learning curves,pairedcutoffs/center,category/size failures,cost/state checks. Full bulky input hashes stay in ignored results/A11-e14-response-diagnosis/source-manifest.json; compact diagnosis/report stay versioned.
- **Findings (generated):** learned lower MSE in135/192; lower MSE yet worse continuous IoU in83. Learned mean continuousIoU0.3467,scalar0.3825. Allcutoffs/center worse; exact-response headroom remains. No evidence that changing cutoff or more teacher training remedies this. Causal hypotheses remain unverified.
- **Review:** Corrected online epoch training loss versus final-checkpoint devloss wording; no same-checkpoint generalization-gap claim. No other material findings. Clarified unguided-reference FID/KID may also reflect desired layout changes. No model/evaluator/split/threshold modifications.
- **Verification:** Ruff default/ANN,Black pass; initial fullsuite314pass/1error due missing worktree third_party/GAD link. Existing pinned checkout linked; full sequentialtwo-core suite rerun pending. No deps downloaded.
- **Next:** Confirm final fullsuite,exact report reproduction,commit evidence and locally merge;recommend bounded correction diagnostics before any new experiment. No training/jobs authorized.

## 2026-11-03 21:10 UTC — A11 JSON-only analysis implementation ready

- **Branch:** A11-e14-response-diagnosis. Deterministic stdlib analyze.py authenticates committed reports and saved generated/scored JSON commit chains; same row/prompt/noise identity; all64×3 cases,all6student methods+shared teacher references. No array/checkpoint/image/model loading. Emits all gates/methods,training curves,paired cutoffs/center,continuousIoU/MSE association,detection failures,class/targetarea,cost/state consistency; renders generated tables and evidence-limited recommendations.
- **Verification:** Black and ANN passed; initial Ruff E741 corrected; final checks and real saved-data execution next. No model or evaluator code changed. No new experiment implemented or run.
- **Next:** Commit pipeline,generate/reproduce saved-only report,review findings,full guarded suite and local merge;retain all negative outcomes.

## 2026-11-03 21:08 UTC — A11 saved E14 diagnosis allocated

- **Branch:** A11-e14-response-diagnosis from main4f969cf, isolated .worktrees/A11-development. User requests deep diagnosis and teacher clarification. analysis/A11-e14-response-diagnosis/spec.md bounds saved-only statistics, learning/placement/cost evidence and hypotheses; no new models/jobs/arrays/archives.
- **Identity:** Both A10 teacher columns are shared frozen PixArt-XL-2-512 references; fresh E12 GAD/TDM differ only on student methods. GAD+box-nudge is a controlled variant,not the paper layout reproduction.
- **Next:** Commit analysis boundary,implement deterministic JSON-only report generation,verify paired provenance and compute all seeds;then review findings and merge. Original E14 negative outcome remains. sidechat-md untouched.

## 2026-11-03 20:30 UTC — A10 merged and handoff complete

- **Merge:** 6f3ed8bf38c5d27dff386c2db4895aca6fb02e0e, branch A10-e14-row-comparison. Main executable/test/template tree equals verified8edd069; manifest HTML/builder/template/spec hashes rechecked on main. Full315-test suite passed110.087s before merge; only evidence/handoff docs followed.
- **Artifact:** results/A10-e14-row-comparison/index.html, already open in isolated one-core Firefox. All64prompts×3replicates; saved references only; shared/unrun cells explicit. Compact manifest/README committed under analysis/A10-e14-row-comparison/. Original E14 negative outcome and outputs preserved. No new formal runs/jobs/dependencies/inference or testarchiveaccess.
- **Next:** User reviews page. No additional experiment authorized. Existing worktrees/branches and unrelated sidechat-md preserved. Mypy unavailable; Ruff default/ANN,Black,full suite and live browser checks passed.

## 2026-11-03 20:29 UTC — A10 complete and verified; merge ready

- **Branch:** A10-e14-row-comparison; tested/build commit8edd069. HTML results/A10-e14-row-comparison/index.html open in one-core Firefox. All64 devprompts×3replicates,960 distinct saved PNG references; exact prompt/target/noise pairing and all image hashes rechecked. No arrays/models loaded, no original outputs changed. Two rows/five requested columns, honest unrun GAD cells, shared references, response diagram, target toggles, saved placement diagnostics,zoom/navigation. E14 negative rule preserved.
- **Verification:** Full offline suite315/315 passes110.087s, sequentialtwo-core e8guard,BLAS/OpenMP2,PyTorchinterop1. Ruff(default+ANN),Black check pass. Browser tests pass navigation/case/replicate,scores,box toggle,zoom,lastcase512pximages; screenshots visually inspected. Read-only review fixes have regression tests. Mypy unavailable. Runtime verification logs/screenshots under results/A10-e14-row-comparison/verification/; committed compact manifest and README map sources/hashes/codecommit. No dependencies, formal training/inference/jobs or testarchives.
- **Next:** Merge locally per work-unit rules, verify merged executable/template identity and artifact hashes,record merge reference. No follow-up experiment authorized; user can review images. Preserve sidechat-md and existing worktrees/branches.

## 2026-11-03 20:30 UTC — A10 formatting and lint verified

- **Branch:** A10-e14-row-comparison, reviewed provenance fix35e882c. Existing shared environment Ruff binary located and used with --no-cache; default lint and ANN annotations pass. Black reformatted the two new Python files; Black --check passes. This supersedes the earlier unavailable-Ruff note. Mypy remains unavailable; no dependencies added.
- **Next:** Commit formatting, rebuild from clean commit, run final315-test suite sequentially under two-core guard; then record evidence and merge. Browser checks already pass; final HTML remains saved-only with no source-result changes.

## 2026-11-03 20:27 UTC — A10 browser verified; review hardening

- **Branch:** A10-e14-row-comparison; implementation91a8e04. Saved-only build succeeds:192 cases,960 PNG references,unchanged authenticated original files,zero model calls/arrays loaded. Firefox screenshot visually checked; live Firefox tests pass next/case/replicate selectors,score/box toggles,zoom,last case loading. Page open in isolated one-core Firefox.
- **Review:** Read-only reviewer found incomplete saved commit pointers and unchecked saved method identity. Require exact payload sets and method equality; regression fixtures added. Four focused tests pass0.027s. Earlier full suite314/314 passed116.120s; rerun final315-test tree next. Ruff/type-check executables unavailable in project environment; no dependencies added; annotations/manual review retained. No formal runs/jobs or original result changes.
- **Next:** Commit reviewed code,rebuild from clean commit,rerun full sequentialtwo-core suite,record final manifests and merge. GAD scalar/adapter cells remain explicitly unrun; shared teacher references and explanatory response diagram labeled. Negative E14 outcome preserved.

## 2026-11-03 20:19 UTC — A10 offline comparison implementation ready

- **Files:** stdlib-only pixart/row_comparison.py and analysis/A10-e14-row-comparison/template.html,three focused tests. Authenticate E14 accounting/report/config/data/store/PNG+JSON commits; require exact prompt,target and pairednoise. Safe embedded JSON/DOM text; no arrays/models loaded. Shared teacher references and unavailable GAD arms explicit; response is diagram and actual final image at right. All192cases browseable,actualtargetoverlay,scoresoptional,zoom,keyboard,offline/no externalassets.
- **Verification:** Three provenance/pairing/preservation/HTMLescape fixtures pass0.020s,observed initialmissingmodule and unsafeclosing-script regression beforefix. Sourcecode committed before real saved-output build; UI/source validation and full supported suite follow. No source results or scientific gates changed. Optional layout question had no narrower reply; recommended final-output/diagram default used.
- **Next:** Build all192cases/read-onlyPNGmetadata,verify originals andbrowserrender;fix any actual issue before final fullsuite/merge. Onecorehelpers/browser,testssequential≤2cores. No training/inference/checkpoints/testarchives/dependencies/jobs/push;sidechat-md untouched.

## 2026-11-03 20:12 UTC — A10 saved E14 HTML row comparison allocated

- **Unit / branch:** A10-e14-row-comparison from clean tracked maina866d54; isolated .worktrees/A10-development. E14 complete/merged,negative under registered rule. User requests one-pageGAD(top)/ours(bottom) comparison with five columns. No model/jobs requested or run.
- **Layout / evidence:** All64fixed freshdevrows×3replicates,exactprompts/targets/noise; shared teacher references,ours scalar,ours response diagram and final tdm_learned versus gad_box_nudge. GAD scalar/response arms unrun and explicitly unavailable. Final-output layout recommended in pending optional question; use this default after reasonable opportunity to reply. Preserve original PNGs/results and negative outcome.
- **Acceptance / next:** analysis/A10-e14-row-comparison/spec.md registers saved-only display mapping/provenance/security checks. Implement isolated stdlibbuilder+template,focused fixtures,build/verifyall192cases,browseroffline preview,full sequentialtwo-core suite and localmerge. All helper/browsercommands onecore; no checkpoints,model calls,evaluation,inference,training,archives,newdependencies or SCC submissions. sidechat-md untouched.

## 2026-11-03 19:40 UTC — E14 merged into main; no active job

- E14-student-response-training merged by `1101b60`. Executable tree (src/tests/scripts) identical to tested commit `f5ed9c9` (311/311 suite); later commits are approval, job records and generated results only. Main matches the branch for src/tests/scripts/experiments.
- Outcome NEGATIVE: learned adapter lowers response MSE vs scalar in all 3 replicates but places objects worse at IoU≥0.50 in all 3. Details in the 19:30 entry and `experiments/E14-student-response-training/final-report/`.
- No job queued. Next step is the user's call: stop, or register a follow-up on why better response MSE does not translate to placement.

## 2026-11-03 19:30 UTC — E14 COMPLETED: outcome NEGATIVE (registered rule)

- **Jobs:** 8420896 / 8420898 / 8420899 (replicates 0/1/2), all exit 0, all `replicate_completed`, NVIDIA L40S on scc-513 / scc-j09 / scc-506; 1162 / 1136 / 1194 s; total 3492s = 0.97 GPU-h (expected ≈2.0, ceiling 4.5). Source `536e3cc`. Zero pair errors, 512/64 pairs per replicate, 64/64 valid images for every method.
- **Outcome `negative`; gates:** {"complete": true, "mse_below_scalar": true, "csr_above_scalar": false, "clip_quality": true, "kid_quality": true, "oracle_headroom": true}. The learned adapter predicts the response better than scalar (lower MSE, every replicate) but places objects WORSE at IoU≥0.50 (every replicate). Oracle headroom exists, so the failure is translation of a better latent prediction into placement, not lack of headroom. GAD+box nudge ties scalar at IoU≥.50 and is best non-oracle at looser cutoffs.
- **Mean ± sample std over 3 replicates (64 dev rows each), generated from `experiments/E14-student-response-training/final-report/aggregate-report.json`:**
  - `tdm_plain`: MSE 0.096±0.003; IoU≥.50 0.167±0.033, .30 0.516±0.016, .20 0.656±0.031, .15 0.734±0.041; center 0.646±0.039; CLIP 0.313±0.004 (pooled ratio 0.995); KID excess 0.0025±0.0004; FID(teacher ref) 138.6±1.6; s/image 0.132±0.010
  - `tdm_identity`: MSE 0.078±0.002; IoU≥.50 0.219±0.031, .30 0.562±0.016, .20 0.688±0.016, .15 0.792±0.024; center 0.672±0.027; CLIP 0.314±0.004 (pooled ratio 0.997); KID excess 0.0023±0.0006; FID(teacher ref) 139.1±3.6; s/image 0.242±0.018
  - `tdm_scalar`: MSE 0.065±0.001; IoU≥.50 0.323±0.063, .30 0.656±0.000, .20 0.792±0.024, .15 0.833±0.036; center 0.729±0.009; CLIP 0.314±0.004 (pooled ratio 0.996); KID excess 0.0035±0.0010; FID(teacher ref) 149.1±7.4; s/image 0.237±0.010
  - `tdm_learned`: MSE 0.060±0.001; IoU≥.50 0.266±0.047, .30 0.589±0.018, .20 0.745±0.018, .15 0.792±0.009; center 0.688±0.000; CLIP 0.315±0.004 (pooled ratio 1.002); KID excess 0.0029±0.0005; FID(teacher ref) 142.2±6.1; s/image 0.238±0.008
  - `tdm_transport_oracle`: MSE 0.000±0.000; IoU≥.50 0.646±0.018, .30 0.859±0.016, .20 0.896±0.024, .15 0.917±0.018; center 0.854±0.050; CLIP 0.313±0.004 (pooled ratio 0.995); KID excess 0.0050±0.0007; FID(teacher ref) 161.4±8.4; s/image 0.237±0.010
  - `gad_box_nudge`: MSE —; IoU≥.50 0.323±0.039, .30 0.714±0.024, .20 0.823±0.045, .15 0.859±0.041; center 0.771±0.055; CLIP 0.316±0.001 (pooled ratio 1.003); KID excess 0.0034±0.0017; FID(teacher ref) 144.3±4.6; s/image 0.237±0.008
- **Cost note:** oracle's per-image time excludes the teacher rollouts it needs, so it is not a deployable cost. Learned/scalar/identity/GAD-nudge times include the live teacher first nudge.
- **Scope:** exploratory development evidence only; never a confirmed response pass; E11 remains failed; confirmation/test data untouched; teacher/evaluators/thresholds unchanged.
- **Records:** `experiments/E14-student-response-training/final-report/accounting.json`, `jobs.json`, JOB_LOG; per-replicate reports under `results/E14-student-response-training/replicate-*/replicate-report.json` (hashes in accounting).
- **Next (needs user decision):** stop here, or register a follow-up asking why lower response MSE does not improve placement (e.g. error concentrated in placement-relevant directions). Deferred baselines (E11 transfer, direct-nudge TDM, plain GAD) remain unrun.

## 2026-11-03 18:30 UTC — E14 implemented and verified; waiting for resource approval

- **Scope (user-agreed lean version, registered before any run, commit `41a3103`):** 6 methods (tdm_plain, tdm_identity, tdm_scalar, tdm_learned, tdm_transport_oracle, gad_box_nudge) + teacher original/original_guided/reference; 3 replicates; 512 train / 64 fresh dev; 30 epochs, exact final epoch. Deferred: E11 transfer, direct-nudge TDM, plain GAD. No duplicate recovery run (pilot already proved recovery); per-epoch checkpoints with validated resume kept.
- **Code (commit `f5ed9c981b91e35a5b0d6bc8975e8e767d6fba46`):** `student_response/formal.py` (replicate orchestration, decision rule), `formal_run.py` (SCC `run --replicate i`, CPU `aggregate`), `FormalBackend` in `backend.py` (adds frozen GAD student, live first nudge, every method run live from noise for real cost), `scripts/active/run_e14_scc.sh`, `scripts/active/e14_budget.py`.
- **Verification:** 8 new CPU-fake tests (end-to-end, interrupted resume equality, single-failure isolation, decision rule, admission/approval, budget, launcher cache override). Full suite **311/311 OK** (104.7s, two-core guard, `.venv`). Read-only CPU dry run: E13 partition yields 512/64 rows (first dev 167902), all six E12 checkpoints (TDM/GAD × 9601/9613/9623) authenticate. Real GPU path still untested until the first job.
- **Budget (generated, `budget.json`):** ≈40 min per replicate expected (60 with 1.5× safety); ≈2.0 GPU-h total expected; ceiling 3 × 1.5 h = 4.5 GPU-h.
- **Next:** user approves exact resources → write `approval.json`, commit, frozen checkout, hold-submit 3 jobs, audit, release; record job IDs in JOB_LOG.

## 2026-11-03 17:25 UTC — E14 allocated and registered before implementation

- **Unit / branch:** E14-student-response-training from main `801b46e`, worktree `.worktrees/E14-development`. User approved full training after the E13 pilot passed.
- **Registered:** `experiments/E14-student-response-training/spec.md` + `config.json` (hypothesis, frozen inputs, 512/64 partition from E13 manifest, 3 replicates of seeds, 9 student methods + 3 teacher references, metrics, decision rule, budget). E11 adapter epoch-030 hashes pinned in config.
- **Budget declared:** 3 jobs × h_rt 1.5h (ceiling 4.5 GPU-h, within DOC3's 6 GPU-h); expected ≈1.3 GPU-h from measured E13/E12 timings. Exact SCC request goes to the user before submission.
- **Next:** implement `pixart/student_response/formal.py` (replicate runner reusing E13 backend, E11 learning/protocol, E12 collect/report units), tests on CPU fixtures, full suite, review, then frozen checkout + held jobs.

## 2026-11-03 17:10 UTC — E13 pilot unit merged into main

- **Unit:** E13-student-response-pilot merged locally into main. Outcome: engineering pilot passed every gate (job 8419482); early n=4 diagnostic showed the learned adapter not beating scalar/identity/unguided response MSE. Merged executable tree (src/tests/scripts/configs/experiments) is identical to the branch, whose code commit 958bf83 passed the 303/303 suite; later branch commits are docs/records only, so no repeat suite.
- **Log merge:** UPDATES.md/JOB_LOG.md conflicts resolved by union of all sections, deduplicated by exact text and ordered newest-first; main's one-line JOB_LOG attempt-3 pointer dropped as superseded by the full entry. No factual entry removed.
- **Next:** user approved full training. Allocate E14 (formal student-state response adapter), write and commit `experiments/E14-…/spec.md` with hypothesis, protocol, metrics, decision rule and measured budget BEFORE implementation/run; then implement, test, and confirm the exact SCC request with the user before submission.

## 2026-11-03 17:00 UTC — E13 pilot attempt 3 COMPLETED (job 8419482); bulk training awaits approval

- **Run:** 8419482, L40S scc-510, scheduler 16:51:41–16:54:20 UTC (159s, exit 0, failed 0); application 137.5s, status `pilot_completed`, commit 958bf83. Peak GPU memory 11.6GB. Cumulative E13 GPU time 20+25+159 = 204s of the 3600s pilot budget.
- **Gates (all pass):** 12 pairs (8 train/4 dev), all numeric fields finite; 20/20 diagnostic images on disk; 12/12 zero-correction checks passed; frozen 610,856,096-parameter base verified unchanged; interrupted-recovery equality passed over all model/optimizer/RNG leaves (atol 1e-4, rtol 1e-3); manifest report hash matches. Records: `accounting-8419482.json`, `attempt3-job.json`, JOB_LOG; report `results/E13-student-response-pilot/attempt-3/report.json` sha256 `a40d7298c9636cad82dfa8e3da7c056f3b5833b1b44759489daacf9e5e283934`.
- **Diagnostic numbers (n=4 dev, one seed; NOT a quality claim):** response MSE unguided 0.1370, identity 0.1089, scalar 0.0736, learned 0.1385, transport_oracle 0. The learned adapter did not beat even unguided on dev; dev MSE rose 0.1374→0.1385 from epoch 1→2 while train MSE barely moved (0.0955→0.0946). Expected at 8 training pairs × 2 epochs, but it is a negative early signal to report, not hide.
- **Measured phase times:** model setup 75.8s, pair collection 14.6s for 12 pairs (~1.2s/pair with shared cached prefixes), training+recovery 1.4s, render 4.1s. Timing excludes end-to-end inference.
- **Next:** derive the bulk budget from these measurements and ask the user before any full training. No FID/KID from n=4; confirmation/test archives stay closed. E13 branch remains unmerged until the user decides how to close or extend the pilot unit.

## 2026-11-03 17:00 UTC — CURRENT E13 HANDOFF: pilot COMPLETED (job 8419482); no active job

- Pilot `pilot_completed` in 159s on L40S scc-510, exit 0; all engineering gates passed (12 finite pairs, 20 images, zero-correction, frozen weights, recovery equality). Cumulative E13 GPU 204s.
- Early diagnostic (n=4, one seed): learned response MSE 0.1385 vs scalar 0.0736 / identity 0.1089 / unguided 0.1370 — learned did not help. Not a quality result.
- Details on E13 branch (`.worktrees/E13-development`, commit after `d60fb01`). Next: measured bulk budget → user approval. No job queued.

## 2026-11-03 16:58 UTC — CURRENT E13 HANDOFF: attempt 3 released as job 8419482

**Supersedes the 07:10 "no active job" entry below.** User approved one third 59-minute pilot attempt. Bulk training and any further allocation are NOT approved; no automatic retries.

- **Work unit / branch:** DOC5-e13-attempt3-handoff (docs-only pointer). E13 code stays unmerged on `E13-student-response-pilot` in `.worktrees/E13-development` (handoff commit `d60fb01`). Executed source `958bf83b12f56e2837966d6921018f257dea33ef` is frozen in `.worktrees/E13-attempt3-958bf83`; never modify it while the job is pending/running.
- **Live job:** **8419482**, observed `qw` after release. 1 GPU nominal ≥48GB (A40/A100/L40S/H200), queues a40/a100/l40s/h200/csgpu, omp8 × 8G = 64GiB, 4 worker cores, h_rt 3540s, mail abe dbeeby@bu.edu, private `E13_HF_HOME` set. Output `results/E13-student-response-pilot/attempt-3`. Budget prior 45s + 3540s = 3585s ≤ 1 GPU-hour.
- **Verification:** full suite 303/303 OK (two-core guard, `.venv`); see E13 branch `UPDATES.md` / `verification.json`.
- **Relocation fixes:** `~/.bashrc` HF cache variables now point at the new project `hf_cache` (backup `~/.bashrc.bak-before-cs599bg-relocation-20261103`); `.venv` editable metadata repointed. Remaining `cs505am` mentions are historical run records or the completed, provenance-hashed `scripts/active/run_a8_scc.sh`, kept on purpose.
- **Next:** follow step list in the E13 branch `UPDATES.md` top entry: check `qstat`/`qacct -j 8419482`, read attempt-3 JSONs, record actuals, verify pilot success criteria, then propose measured bulk budget and ask the user.

## 2026-11-03 16:55 UTC — E13 attempt 3 released as job 8419482; relocation leftovers fixed

- **Authority:** User approved a third 59-minute pilot attempt ("ok do it") after the stopped-state summary. One allocation only; bulk training still NOT approved; no automatic retries.
- **Change (commit `958bf83b12f56e2837966d6921018f257dea33ef`):** `run.py` adds `third_attempt_policy` for root `results/E13-student-response-pilot/attempt-3`. It requires `experiments/E13-student-response-pilot/attempt3-proposal.json` with status `approved_third_attempt_only`, one allocation, `bulk_training_authorized=false`, and both failed ledgers (8406162, 8412526) hash-matching their `run.json` with `failed` status. Prior 45s + 3540s ≤ 3600s. Attempt ≥2 config now takes walltime from policy. Missing proposal → PermissionError; attempt-4 → ValueError. Data, seeds, models, metrics and gates unchanged.
- **Verification:** New test `test_third_attempt_requires_own_approval_and_both_failed_ledgers` plus updated replacement test. Full suite **303/303 OK** in 141.4s via `e8_cpu_guard.py --cores 2 --tests` under `taskset -c 0,1` with `.venv` (log `results/E13-student-response-pilot/verification/958bf83/full-suite.log`, sha256 `209c3da1…899f`). Note: `.venv-t2i` lacks matplotlib, so the full suite must use `.venv`; the pilot launcher uses `.venv-t2i` as before. Dry admission from the frozen checkout returned attempt 3 / 3540s / prior 45s. ruff/pytest not installed; no lint run.
- **Job:** 8419482 held, `qstat -j` audited (project cs599bg, gpus=1, gpu_memory=48G, gpu_type A40|A100|L40S|H200, h_rt=3540, mem_per_core=8G × omp8, queues a40,a100,l40s,h200,csgpu, mail abe, notify, E13_HF_HOME set), then released; observed `qw`. Records: `attempt3-job.json`, `attempt3-submission-intent.json`, JOB_LOG.
- **Relocation fixes (user request):** `~/.bashrc` lines 21–23 now point HF_HOME/HF_HUB_CACHE/TRANSFORMERS_CACHE at the new project `hf_cache` (hub at `hf_cache/hub`); backup `~/.bashrc.bak-before-cs599bg-relocation-20261103`; login shell verified. `.venv` editable `direct_url.json` metadata repointed (import path `.pth` was already correct). No other dotfile, worktree gitdir or live script points to cs505am except `scripts/active/run_a8_scc.sh` (`-P cs505am`), deliberately left because A8 is complete and `reassessment.py` hashes that script for provenance. Historical job/run records keep their original paths by design.
- **Known gap:** attempt-2's policy check still passes in isolation; replay is blocked by its existing allocation.json bound to 8412526 (pre-existing design).
- **Next:** Check `qstat -j 8419482` / `qacct -j 8419482`; read `results/E13-student-response-pilot/attempt-3/{run,progress,report,manifest}.json`. Record actual start/end/host/GPU/runtime/exit. Success needs `pilot_completed`, 12 finite pairs, 20 diagnostic images, unchanged frozen weights, zero-correction/upstream consistency and interrupted-recovery equality. Then measured bulk budget proposal → ask user. On failure: preserve, diagnose, no resubmission without new approval.

## 2026-11-03 07:15 UTC — E13 cache fix verified302/302; no active run

- **Verified source:** 97402a6e8cb16fb09d141fbd4ae598803b95a231 passed302/302 tests,zero failures/errors/skips,122.564s at exact initial/final affinity[0,1]. Thirteen focused pinned tests,offline full cache/hash preflight and memory-mapped final TDM checkpoint metadata pass. Cache hashes equal originalE12; no model construction or inference locally. Read-only review clean; user profiles/other projects unchanged.
- **Current result:**8406162failedGPUunitguard after20s;8412526passedGPUguard thenfailedoldcacheprofile override after25s. Both failed before model loading/training. Both originalrun SHA checks pass and ledgers intact. No pilot adapter/images, no active E13 job, no third allocation approved. Bulk remains blocked.
- **Required continuation:** Use latestE13branch,not oldfrozen91c/e86checkouts. Futurejob mustpassE13_HF_HOME=newrepo/hf_cache,which launcher restores after login. A third attempt requires explicit approval,separateattempt3admission/root and remainingbudget registration; currentCLI onlyadmits initial/attempt2 and both consumed. Do not copy/resubmit oldcommand or deleteledgers. RootmainUPDATES/JOB_LOG handoff being refreshed at user's explicitrequest; E13source remains unmerged.

## 2026-11-03 07:10 UTC — CURRENT E13 HANDOFF: both pilots stopped before training; no active job

**This entry supersedes the queued/released descriptions below. Training has not started. No E13 job is queued or running, and no third allocation is approved.**

- **Work location:** Continue in `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-development`, branch `E13-student-response-pilot`, repair commit `97402a6e8cb16fb09d141fbd4ae598803b95a231`. Main contains documentation only; E13 implementation remains unmerged. Do not run the old frozen execution checkouts: they preserve the two failed versions.
- **Attempt 1 — 8406162:** L40S on `scc-513.scc.bu.edu`, 2026-11-03T06:20:12+00:00 to 2026-11-03T06:20:32+00:00,20 allocated seconds,exit1. Incorrect47GiB capacity check rejected a valid nominal48GB card. Fixed with44GiB visible minimum plus unchanged scheduler48G requirement; smaller40GB-class still excluded.
- **Attempt 2 — 8412526:** L40S on `scc-506.scc.bu.edu`, 2026-11-03T06:53:12+00:00 to 2026-11-03T06:53:37+00:00,25 allocated seconds,exit1. Passed GPU check, then failed cache preflight before model loading/training. It started about2min after submission; scheduling was no longer the blocker for this attempt. This does not prove which queue change caused the shorter wait. No trained adapter or pilot output images exist. Cumulative allocation45s; preserve both failed run/admission files and exact accounting.
- **Confirmed second cause:** `.bashrc` lines21–22 reset generic `HF_HOME`/`HF_HUB_CACHE` to the old inaccessible cs505am cache during login,overriding qsub's generic variables. Restored new-project cache files are present and correct. User profile was NOT edited; other projects are unaffected.
- **Job-local repair:** Latest launcher requires **`E13_HF_HOME=/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/hf_cache`**, then restores generic `HF_HOME` and `HF_HUB_CACHE=$E13_HF_HOME/hub` after login/module setup. Runtime logs all cache variables and validates the resolved path before asset access. Future submissions must pass private `E13_HF_HOME`; do NOT copy the previous job environment using only `HF_HOME`.
- **Evidence:**13 focused tests pass, including an actual-shell stale-profile regression that failed before the fix. Offline full asset/hash preflight on the relocated cache passed and matches frozen E12 model hashes. TDM9601 final2000 checkpoint pointer/SHA and metadata passed CPU memory-mapped validation; no model construction/inference. Read-only review clean. Full **302/302** tests passed with zero failures/errors/skips at two-core affinity; verification.json authenticates the final source and report. Real CUDA model fit/recovery/throughput still have not run.

### Exact next steps for another agent

1. Read the E13 worktree's `UPDATES.md`,experiment `spec.md`,`verification.json`,`relocation-preflight.json`,`accounting-8406162.json`,`accounting-8412526.json`,`replacement-job.json` and Git status. Final tested source is `97402a6e8cb16fb09d141fbd4ae598803b95a231`; the full suite is complete. Latest branch handoff commit is `aa94add1d010e548302137bc7a1dc88a0ed1bada`. Verify saved result hashes and inspect state; do not rerun the suite unless code changes justify it. Main `UPDATES.md`/`JOB_LOG.md` are documentation pointers; do implementation commits on E13's branch.
2. Runtime records are `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/results/E13-student-response-pilot/run.json` (first failure) and `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/results/E13-student-response-pilot/attempt-2/run.json` (second failure). Do not treat either as an active run. Cache/checkpoint offline reports are listed in `relocation-preflight.json`. Keep both ledgers and all frozen checkouts; never delete them to bypass admission.
3. A third GPU allocation needs **explicit new user approval**. Original≤1GPU-hour aggregate budget has45s consumed; a further59min would total3585s<3600,but an additional allocation is not automatically authorized. Bulk training is also not approved. Do not submit a job in response only to “status” or this handoff.
4. If a third attempt is explicitly approved, first register a prospective attempt-3 root/admission policy and remaining budget. **Current CLI admits only original/attempt-2 roots**, and attempt-2 is consumed. Simply changing the job ID or copying the last qsub command will fail. Add/test a separately admitted attempt-3 policy while preserving both prior runs; keep data,seeds,models,metrics and evaluator gates unchanged. Verify actual login-shell cache environment before submission; pass `E13_HF_HOME`,not only generic cache variables.
5. Freeze the new fully verified commit,submit one held job with1compatible GPU nominal≥48GB,A40/A100/L40S/H200 filter,public+csgpu queues,64GiB hostRAM,8allocated slots/4worker cores,59min ceiling and emailabe. Audit exact source/root/private-cache/resources and record actual job ID in JOB_LOG before release. No automatic retries.
6. Pilot success still requires12finite pairs,20diagnostic images,unchanged frozen weights,zero-correction/upstream consistency and full interrupted-recovery equality. It trains only115236-parameter response adapter on frozen TDM9601,8train/4freshdev,twoepochs. It does NOT establish quality/GAD superiority. After verified pilot results,prepare measured bulk budget and ask before full training. No FID/KID from n4; no confirmation or official-test access.

- **CPU/user files:** Helper commands one core. Verification/smoke sequential≤2cores with explicit BLAS/OpenMP limits and inter-op1; current desktop allocation8cores,up to4 for approved analysis only. Never overlap test/smoke processes or train on desktop. Preserve unrelated root `sidechat-md`,runtime symlinks,all branches/checkouts/backups. No push,force rewrite or deletions requested.
- **Tool filesystem:** The tool sandbox still names the old cs505am writable root. Writes at this relocated repository may require `require_escalated`; the project work is already user-authorized. Keep the real repository here; do not copy work back to the inaccessible old path.
- **Documentation integration / verified:** Latest docs-only handoff merged by `37687fa28b1e7e36eb9ef4c2767e325e02cdcb58` (earlier pointer merge `56ecca60bc61a9bca9260b8e31fb9647f9c79a2a`). Root handoff/job-log files match the reviewed DOC4 branch; executable tree remains byte-identical to main base0618228,so no new numerical suite was needed for docs. E13 repair independently passed302 tests. Required referenced worktree/report/accounting paths checked; no active E13 job or third submission. Unfinished E13 code stays out of main. Resolve future log-only merge conflicts by preserving/deduplicating factual job and approval entries.

## 2026-11-03 07:09 UTC — E13 login-cache repair reviewed and offline preflight passed

- **Verification:**13 focusedtests pass1.933s; stale-profile launcher regression fails before fix and passes after. Read-only review clean; lint/shell checks pass. Full offline asset preflight on relocated cache passes,all frozen E12 model hashes identical. Exact finalTDM9601 checkpoint SHA/pointer/step2000 validated via CPU memory-mapped metadata,not model construction/inference; compact relocation-preflight.json authenticates runtime reports.
- **Fix scope:** E13_HF_HOME is a required job-private variable restored into genericHF_HOME/HF_HUB_CACHE AFTER login/module initialization. Runtime logs/validates resolved cache before access. User .bashrc/other projects untouched. Future qsub must passE13_HF_HOME=newrepo/hf_cache; copying previous genericHF_HOME environment is insufficient.
- **Current state / next:** Both8406162(20s) and8412526(25s) failed before model loading/training;45GPU-seconds total. No active E13 job,no trainedadapter or generatedpilot images. Commit repair/full302-test verification,then update rootmainUPDATES with exactfailedstate,sourcebranch and next steps. No third allocation approved; never delete either admission ledger or resubmit attempt2. Any further attempt needs explicit budget/admission approval and separateattempt3root.

## 2026-11-03 07:04 UTC — E13 replacement failed cache preflight; job-local repair in progress

- **Actual state:**8412526 started2026-11-03T06:53:12+00:00 onscc-506.scc.bu.eduL40S,ended2026-11-03T06:53:37+00:00,allocated25s,exit1,schedulerfailed0. Passed repaired GPU check,then failed assets.preflight before model loading/training. No E13 job active and no pilot adapter/images. Original20s+replacement25s=45s allocated; both records/ledgers preserved.
- **Root cause:** User .bashrc lines21–22 unconditionally reset genericHF_HOME/HF_HUB_CACHE to inaccessible oldcs505am path during login,overriding qsubHF_HOME. Confirmed traceback plus profile exports. New cache files exist and full offline preflight passes. No user profile or other-project settings changed.
- **Repair:** Job-privateE13_HF_HOME now restores generic variables after shell/module startup; runtime validates/logs actual/private paths before assets. Launcher regression reproducedoldpath then passes;13 focusedtests pass and read-only review clean. Preflight/checkpointmetadata validation and final full suite underway. Future requests must passE13_HF_HOME=newrepo/hf_cache,not rely on genericHF_HOME surviving login.
- **Next / authority:** Finish verification,commit repair,update exact rootmainUPDATES with failed currentstate and precise takeoversteps. No third allocation or bulk run approved; do not auto retry or delete either admission ledger. Separate attempt3/admission and explicit budget approval would be required for further GPU work.

## 2026-11-03 06:54 UTC — ACTIVE E13 HANDOFF: replacement8412526 released; start here

- **Current task / authority:** User approved exploratory frozen-student response-adapter pilot and,after its infrastructure failure,ONE59-minute replacement. Do not ask again to run the already-released replacement. Bulk training and any third allocation are NOT approved. This top entry supersedes older “approval pending” proposal entries below.
- **Important branch separation:** Main contains proposal/docs and completed A9,NOT the unfinished E13 implementation. Continue E13 in `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-development` on branch `E13-student-response-pilot`, current handoff commit `e996e3f2311b07a01f9398a64ab3a153b266afe9`. Do NOT start the pilot from main or cherry-pick partial code. Exact submitted/executing source `e86a64e7e7c7fcd6c7685fad76fa5e8232c6d71a` is frozen in `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-replacement-e86a64e`; never modify that checkout while its job is pending/running.
- **Live job:** **8412526**,released,observed scheduler`qw` at 2026-11-03T06:52:12.603104+00:00. Projectcs599bg;1GPU nominal≥48GB,A40/A100/L40S/H200 only;queuesa40/a100/l40s/h200/csgpu;8allocatedCPUslots,64GiBRAM,4workercores/BLAS4/interop1;59min hard limit;begin/end/abort emaildbeeby@bu.edu. Expected15–45min AFTER scheduling,queue duration unknown. Actualstart/end/host/GPU/runtime still pending. Jobrecord `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-development/experiments/E13-student-response-pilot/replacement-job.json`; submission-intent file prevents duplicate submissions.
- **Correct outputs:** `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/results/E13-student-response-pilot/attempt-2`. Inspect its `run.json`,`progress.json`,`report.json`,`manifest.json`; do not mistake the parent directory’s failed first-run `run.json` for replacement status. Pair caches,per-epoch adapter checkpoints and images live beneath attempt-2. Existing TDM/GAD students are already trained; this pilot trains only115236-parameter adapter on frozenTDM9601/teacher,8train+4freshdev,twoepochs,20diagnostic images. It is NOT full adapter training or a completed GAD-vs-ours quality comparison.
- **First failure / repair:** Original8406162 waited5h40m21s submission→start,then used20s on L40S(scc-513) before a faulty47GiB memory guard rejected a valid nominal48GB card reporting44.4203GiB. Failed BEFORE execute()/weight loading/training; schedulerfailed0,exit1. Corrected to44GiB visible floor while retaining nominal48G request and excluding40GB-class cards. Broader compatible csgpu eligibility validated. Originalrun/admission preserved,NOT deleted. Accounting/diagnosis/repair and approval records are in the E13 worktree’s experiment directory.
- **Verified:** Submitted source passed **301/301** full static/synthetic tests,zero failures/errors/skips,under sequential two-core affinity/BLAS2/interop1. Twelve focused pinned tests and tinyCPU end-to-end/recovery smoke pass; exactL40S regression,approved replacement/root/budget/tamper/replay tests,lint/annotations/shell and read-only review clean. Real CUDA fit/recovery/throughput and outputs are STILL UNVERIFIED until this pilot completes. No dependency,teacher/evaluator/threshold/split changes.

### Next agent actions (in order)

1. Read the E13 worktree’s `AGENTS.md`,`UPDATES.md`,experiment`spec.md`,`replacement-job.json`,`verification.json`,`replacement-proposal.json` and `accounting-8406162.json`; inspect that worktree’s Git status. Untracked `.venv`/`hf_cache` links are runtime setup. Root `sidechat-md` is unrelated; never read/stage/delete it. Main and all preserved branches/worktrees/backups stay intact.
2. Check `taskset -c 0 qstat -j 8412526` (or qstat XML). If absent,use `taskset -c 0 qacct -j 8412526`. Check structured attempt-2 JSONs,NOT continuous logs. Do not submit a duplicate or change the live source/config/resources.
3. On start/completion,record actual UTCstart/end,host,GPU,allocatedruntime andexit in the E13 branch’s `JOB_LOG.md`,jobJSON and `UPDATES.md`; refresh this root handoff too. A scheduler exit0 alone is not pilot success. Verify report status `pilot_completed`,12finite pairs,20diagnostic outputs,zero-correction checks,full interrupted-recovery equality and unchanged frozen base weights. Verify report/manifest hashes against the submitted code before claims.
4. If success,generate a small pilot report and compute the full experiment’s budget from actual measured phase times; the earlier≤6GPU-hour number is only a PROPOSAL. STOP for bulk-budget/experiment approval before full training. Four dev examples/one seed cannot establish placement/FID/KID superiority; do not compute/report FID from n4 or claim completed GAD-vs-ours. Full paired GAD/scalar/quality/latency comparisons remain later work.
5. If failure or soft stop,preserve atomic artifacts and admission ledger;diagnose before any proposed repair. Original20s+replacement≤3540s keeps total≤3560GPU-seconds,below1GPU-hour. A THIRD allocation is not approved; never delete admission metadata or automatically resubmit. Confirmation and all official test archives stay closed.
6. E13 remains unmerged while results are pending. Once its outcome/acceptance and required verification are complete,commit its generated small report/logs and merge locally;resolve documentation-only conflicts by preserving/deduplicating handoff entries and job records. No push,force rewrite,cleanup or deletions requested.

- **Desktop limits:** Current desktop has8allocatedcores,user explicitly permits up to4 for analysis; all helper commands one-core. Verification/smoke stays sequential≤2cores,explicit BLAS/OpenMP limits and PyTorchinterop1; no overlapping test/smoke processes. GPU pilot worker4 is already affinity-capped. No training on desktop.
- **Root-handoff work unit:** DOC4-e13-active-handoff frommain06182281b18bd5da70ec3149f74026e07bd31ccf,documentation-only pointer requested explicitly by user while E13 remains unfinished. This is a narrow exception to serial work-unit ordering so the exact requested root file is useful to another agent; NO unfinished E13 code or scientific result is merged by this docs update.

## 2026-11-03 06:52 UTC — E13 replacement8412526 released

- **State:** Actual8412526 released after audited registration; schedulerstateqw. Sourcee86a64e7e7c7fcd6c7685fad76fa5e8232c6d71a; outputresults/E13-student-response-pilot/attempt-2. job record/JOB_LOG updated. No additionaljob submitted.
- **Handoff next:** Inspect qstat for8412526 and saved attempt-2run/progress/report/manifestJSON,not logs. Finish jobaccounting and all pilotfit/recovery checks before proposing bulkbudget. Keep E13 onitsbranch while pending; no merge,thirdallocation,bulk,confirmation/testaccess,push or deletion. User requests root-main UPDATES handoff; add a documentation-only pointer there preserving this unfinished branch.

## 2026-11-03 06:52 UTC — E13 replacement8412526 audited and logged before release

- **Actual request:**8412526 submitted2026-11-03T06:51:03+00:00,held pending this registration commit. Exact tested executione86a64e7e7c7fcd6c7685fad76fa5e8232c6d71a in/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-replacement-e86a64e. Audit passes cs599bg/1GPU nominal48GB/testedGPUfilter/8slots/64GiB/59min/worker4,expandedcsgpu+publicqueues,emailabe/notify and exactattempt-2 root. All301 tests pass; sourceunchanged.
- **Next:** Release only8412526 aftercommit; no more submission or approval needed. Then check scheduler/structured results,complete actualstart/end/GPU/runtime. Pilot only,no bulk,no thirdallocation,no confirmation/test access. Originalfailed8406162records preserved.

## 2026-11-03 06:50 UTC — E13 replacement301-test verification passed; ready to submit

- **Verified execution:** Sourcee86a64e7e7c7fcd6c7685fad76fa5e8232c6d71a passed301/301 tests,zero failures/errors/skips,112.869s,exact initial/final affinity[0,1]. Twelve focused pinned tests pass; lint/annotation/format/shell checks and read-only review clean. No source changes after full pass.
- **Ready / authority:** Approved one59min replacement,exactattempt-2 root,original failed run preserved/authenticated,combined20+3540<3600GPU-seconds. Broader cs599bg-accessiblecsgpu plus publicqueues with compatibleGPUfilter,1GPU nominal48GB/8slots/64GiB/worker4/emailabe. No bulk or further retry.
- **Next:** Freeze passingSHA,one held submission,audit and commit actualjob/log before release. No further confirmation needed for the already-approved replacement. Record queued/running state and expected15–45min after scheduling.

## 2026-11-03 06:47 UTC — E13 approved replacement admission reviewed

- **Implementation:** Exactattempt-2 root allowed only under approved plan and authenticated original failed-run hash/accounting. Checks3540s replacement plus20s original≤3600s; one-job/commit admission retained perroot and original ledger untouched. Metadata/config reflect actual59min request; launcher requires exactroot. Approval/accounting enter source fingerprint; scientific protocol unchanged.
- **Verification / review:** Twelve focused tests pass1.829s,including replacement approval/root/budget/tamper/replay guards. Default/annotation lint,formatting and shell checks pass. Read-only final review no Critical/Important findings. GPUunit regression still accepts recordedL40S and rejects smallerclass. No job submitted yet.
- **Next:** Commit source,full301-test suite sequentially at two cores,freeze exactpassingSHA,validate expanded compatiblequeues and one held replacement,log/auditresources before release. No more permission needed; user explicitly approved. Bulk and any third allocation remain blocked.

## 2026-11-03 06:43 UTC — E13 replacement explicitly approved and registered

- **Authority:** User yes approves one59-minute replacement,broader compatible queues and preserved first-attempt records. replacement-proposal.json status now approved_replacement_only; spec amended prospectively before replacement implementation/run. Original20s+new3540s≤3600GPU-seconds; no further allocation or bulk training.
- **Implementation next:** Add exact approved attempt-2 root admission,authenticate original failed run/accounting,per-attempt3540s budget and actual resource metadata. Preserve existing first-run ledger and all scientific settings. Test guards/recovery paths,full sequential two-core suite,review,freeze then submit one held audited replacement/log before release. No further permission needed for this approved attempt.

## 2026-11-03 06:40 UTC — E13 GPU-unit repair fully verified; replacement approval pending

- **Verification:** Source1d9b05e299d7240db8e20efe5d73aeeeeaede544 passed300/300 tests,zero errors/failures/skips,125.214s under exact initial/final affinity[0,1]. Eleven focused regressions/default and annotation lint/shell/diff checks pass; read-only review clean. verification.json authenticates latest full report and preserves original298-test evidence. No further source changes.
- **Actual job:** Original8406162 used20s on L40S,scc-513 and failed the invalid47GiB guard before model/data loading or training. Original run SHA rechecked unchanged,admission ledger preserved,JOB_LOG/accounting completed. No active grmd-e13 job in scheduler; no replacement submitted.
- **Next / authority:** Ask approval for one59min replacement allocation with expanded compatible csgpu eligibility. Total worst-case20+3540=3560GPU-seconds stays below original1GPU-hour; second allocation still requires explicit override of original one-allocation limit and a new admitted attempt root. Bulk training,confirmation,test access and automatic retry remain blocked. Keep unfinished E13 on its branch; main0618228 and sidechat-md untouched. No push or deletion.

## 2026-11-03 06:37 UTC — E13 capacity repair reviewed; final full suite next

- **Fix evidence:** Exact L40S memory and main-entry regressions failed against old47GiB guard and pass with nominal48GB/visible44GiB validation. Eleven focused tests pass; default/annotation lint,shell syntax and diff checks pass. Read-only review no Critical/Important findings. No earlier experiment paths or scientific thresholds changed.
- **Records / request:** Accounting8406162 verified20s on L40S,schedulerfailed0/exit1. Original run/admission retained and hashed,JOB_LOG completed. Broader compatible csgpu request validated without submission; unsupported GPU types excluded. budget.json now marks original allocation consumed; replacement remains explicitly unapproved.
- **Next:** Commit repair,run full300-test supported suite sequentially at two cores,save hashes and report concise diagnosis. No GPU job,ledger deletion or bulk training. Ask for one59min replacement only after verification because original one-allocation approval is exhausted; keep E13 unfinished on its branch.

## 2026-11-03 06:35 UTC — E13 scheduling audit found pre-training GPU-unit failure

- **Actual outcome:** Job8406162 started2026-11-03T06:20:12+00:00 onscc-513.scc.bu.edu(NVIDIA L40S),ended2026-11-03T06:20:32+00:00,allocated20s,exit1,schedulerfailed0. Submission-to-start20421s includes initial hold. App failed0.189s after metadata start,before execute(),weights/data loading or training. Accounting and original run SHA saved; JOB_LOG/job.json completed. No trained adapter or generated pilot images.
- **Root cause / fix:** Runtime demanded47GiB(50.47GB),but valid nominal48GB L40S reports47695921152bytes(44.4203GiB). Visible floor corrected to44GiB with unchanged scheduler48G request;40GB-class still excluded and64GiB hostRAM preserved. Both actual-memory/pilot-body regressions observed fail then pass;11 focused tests pass1.855s. No scientific gate/model/split changes.
- **Scheduling:** Four public queues excluded accessible csgpu compatible hardware. FreeCPU slots did not imply freeGPUs; scheduler reasons disabled,so cannot attribute entire wait to one restriction. Broader csgpu request with tested GPU-type filter validates(qsub -w v),no submission. Unknown Blackwell/rp6k compatibility not assumed.
- **Boundary / next:** One-allocation approval consumed; original admission/run preserved. replacement-proposal.json proposes one59min attempt in a separate root:20+3540=3560GPU-seconds<1GPU-hour,but second allocation needs explicit approval/admission amendment. Finish full repair verification/review,commit,then ask. No new job or bulk training. Operational accounting parser initially tripped on padded qacct fields; whitespace normalized and values verified.

## 2026-11-03 00:44 UTC — E13 pilot8406162 released and queued

- **Actual state:** Released after complete audited log commit453c631; qstat confirms queued(qw),8slots,no host/start yet. job.json and JOB_LOG updated. Expected15–45min after start,1h hard limit,1GPU≥48GiB/64GiBRAM/worker4cores,emailabe. No other jobs canceled/submitted; exactly one approved pilot.
- **Verified / unverified:** Exact frozen execution91c87c843b30a1996b1a8b7922ac03cb800c696f passed298tests; source unchanged. Tiny smoke/recovery and annotation manifests verified; actual real-checkpoint/cache load,CUDAfit,recovery,images and throughput pending,not claimedcomplete. Teacher/basefrozen; only115236adapterparameters train.
- **Next:** Inspect scheduler and structured E13 run/progress/report JSONs without logs. Complete actual GPU/start/end/runtime/JOB_LOG and assess all pilot checks before proposing measured bulk budget. No automatic retry or bulk training,no confirmation/test access. E13 remains unfinished on E13-student-response-pilot in .worktrees/E13-development; main0618228/user sidechat-md remain untouched. Preserve branches/checkouts and do not merge unfinished work.

## 2026-11-03 00:43 UTC — E13 pilot 8406162 audited and logged before release

- **Actual request:** Submitted2026-11-03T00:39:51+00:00,still held. Exact tested source91c87c843b30a1996b1a8b7922ac03cb800c696f; job.json records immutable checkout. Live audit passes cs599bg,1GPU≥48GiB,8slots×8G=64GiB,worker4cores,1h,queuesa40/a100/l40s/h200,emailabe/notify,correct cache/approval/SHA and clean tracked execution tree. qsub validation finds suitable queues.
- **Audit correction:** First assertion expected pool label omp; SCC rewrites this8-slot request to omp8. Corrected parser checks pool and exact8 slots; resources unchanged. Registration snapshot9e0b7aa persisted job.json before complete audit/log due orchestration continuing after the failed assertion; release was stopped and XML confirms job remains held. This entry/JOB_LOG now complete before actual release; no allocation/model work occurred.
- **Next:** Commit verified log,release only8406162,expected15–45min after scheduling. Inspect scheduler/structured results only. Exactly one approved allocation,not bulk training or confirmation; preserve unfinished E13 branch/main/user files.

## 2026-11-03 00:39 UTC — E13 final298-test verification passed; approved pilot ready

- **Verified source:** 91c87c843b30a1996b1a8b7922ac03cb800c696f passed298/298 static/synthetic tests,zero failures/errors/skips,98.683s,exact initial/final affinity[0,1]. Nine focused pinned-environment tests and tiny five-image CPU smoke pass; exact adapter115236parameters,base610856096 frozen. Final read-only manifest-binding review no Important findings. verification.json authenticates source/result hashes; no source changes after this pass.
- **Authorization / release:** User-approved decision0004 permits exactly one≤1GPU-hour pilot,not bulk. budget.json copies reviewed DOC3 reference/proposal with pilot approval only. All fresh row hashes frozen before model calls. Real checkpoint/cache loading,CUDA fit,recovery/throughput remain for the pilot,not claimed locally.
- **Next:** Freeze exact tested SHA in detached execution checkout,validate one SCCrequest cs599bg/1GPU≥48GiB/8slots/64GiB/1h/worker4/emailabe,submitheld,audit exactsource/resources and record actualJOB_LOG before release. No new permission required for this approved pilot; no automatic retries or bulk submissions. Keep E13 unfinished on its branch until results; main still0618228,unrelated sidechat-md untouched.

## 2026-11-03 00:35 UTC — E13 full suite and tiny smoke pass; fresh rows frozen

- **Verification:** Source5dd90d4 passed297/297 tests,zero errors/failures/skips,104.455s,exact initial/final affinity[0,1]. Standalone one-core CPU smoke passed,two epochs,recovery and all5 synthetic images; exact formal adapter count115236. verification.json authenticates both runtime reports. No real model or checkpoint tensor loaded locally.
- **Data:** Original annotation hashes match; reconstructed E11 train512 SHA matches; fresh dev64 at1216:1280 frozen in prompt-manifest.json,first8/4 IDs fixed. Explicit runtime manifest equality/source fingerprint now binds these committed row hashes before model access. No sealed files opened. Nine focused tests pass after final binding; full suite repeat next because source guard changed.
- **Review / next:** Prior final review clean after one-allocation safeguard. No old experiment source changed. Commit final row binding/artifacts,repeat full supported suite sequentially at two cores,then freeze/audit exactSHA and submit one held pilot; record JOB_LOG/actualID before release. Pilot expected15–45min,one-hour hard ceiling; bulk training still not released.

## 2026-11-03 00:28 UTC — E13 pilot implementation reviewed; full verification next

- **Registered first:** Spec f0f32de before implementation/model calls. New isolated pixart/student_response modules for pure four-step continuation, teacher-difference targets, annotation-only fresh rows, authenticated E12 final checkpoint, per-pair/epoch caches, training/recovery, diagnostic rendering and single-allocation CLI. run_e13_scc.sh requests1GPU/48GiB,8slots/64GiB/1h,worker4cores,emailabe/offline.
- **Focused verification:** Eight synthetic tests pass1.680s at one core, including exact pinned upstream step equivalence, correct teacher subtraction/first input, scalar input boundaries, checkpoint resume/mismatch/corruption, fresh partition/seed namespace, terminal GPU-precondition metadata, and five-image end-to-end fixture. Default/annotation lint and shell syntax pass. Old E1–E12 execution paths/specs unchanged.
- **Review:** Important replay/provenance issue fixed with immutable admission before metadata overwrite, rejection of another allocation/source, attempt preservation and original deadline; new regression observed red then green. Separate phase timings/peak aggregation fixed. Re-review no Critical/Important findings. No real model/weight loading, generation or training yet.
- **Next:** Commit source, run full supported suite sequentially at two cores, run standalone tiny CPU smoke and freeze row manifest, verify all results/source hashes. Then freeze exact execution SHA,submit only one initially held approved pilot,audit request/logID before release. No bulk training or automatic retries; actual CUDA fit/recovery still unverified until the pilot.

## 2026-11-03 00:11 UTC — E13 student-state adapter pilot registered

- **Allocation / authority:** NextE13-student-response-pilot from clean main0618228 in isolated .worktrees/E13-development. User explicitly approves DOC3's exploratory exception and≤1GPU-hour pilot with “ok.” Decision0004/proposal add prospective pilot-only exception; E11 remains failed,confirmation closed.
- **Registered protocol:** experiments/E13-student-response-pilot/spec.md/config.json committed before implementation or model calls. First8 E11 training rows,first4 fresh dev rows1216:1280,teacher-difference target on frozenTDM9601states,adapter9703,two epochs,five diagnostic outputs,real interrupted recovery. No bulk stage/GAD-comparison outcome or FID/KID from n4.
- **Budget / next:** One SCC≥48GiBGPU/8slots/64GiB/1h,worker4cores,15–45min unmeasured,emailabe. Implement isolated adapters/checkpoints/tests after this commit; tiny CPU smoke/full suite sequential≤2cores,review/freeze,held submission/resource audit/JOB_LOG before release. No dependencies/downloads/old-path edits/protected archives.

## 2026-11-03 00:04 UTC — DOC3 merged; exploratory training approval pending

- **Completed docs unit:** DOC3-student-response-training-plan locally merged by7d9665107c37ed7c88b741eae08b6b07d16809e8; merged proposal/budget and unchanged executable tree verified against01afefa. No code/model/job changes. All branches/worktrees and sidechat-md preserved; no push.
- **User-facing decision:** Proposed reuse of fresh TDM with a newly trained student-state response adapter. Exact first-nudge/674→449 flow, fair controls and teacher inference cost documented. Request explicit exploratory exception because decision0003 requires a confirmed response pass that E11 lacks; propose≤1GPU-hour SCC pilot before throughput-gated bulk training. No approved exception, registered new experiment or job ID exists yet. Confirmation/test data remain closed.

## 2026-11-03 00:03 UTC — DOC3 proposal verified; ready for local merge

- **Acceptance:** Concrete student-response flow, training target versus base-model repair distinction, paired baselines, fresh development proposal, original gates, inference teacher cost, and bounded pilot budget documented. This is a design proposal, not authorization or registration of E13. No training implementation or model execution.
- **Checks:** Three local Markdown links valid; generated budget source SHA and2756/3600 GPU-hour arithmetic verified. Diff check passes; source/scripts/tests/configs/experiments/packaging byte-identical to main08a648d and passing289-test A9 source, so no repeated numerical suite for this docs-only unit. CUDA fit/throughput intentionally unverified. sidechat-md untouched.
- **Next:** Commit/merge DOC3 locally, verify merged files and record merge reference. Ask user to approve explicit exploratory-transfer exception to decision0003 and≤1GPU-hour pilot. No SCC submission, new dependency, metric threshold change or confirmation/test access.

## 2026-11-03 00:02 UTC — DOC3 student-response training proposal prepared

- **Allocation / branch:** DOC3-student-response-training-plan from clean tracked main08a648d; fetched origin, unrelated sidechat-md preserved. User asks to train the missing response-equipped student and clarify the GAD comparison. TDM/GAD baseline students already exist; our teacher-response examples are not student integration.
- **Scope / decision:** Prepared docs/plans/student-response-training/proposal.md and generated budget-proposal.json. Existing proposal/decision0003 require confirmed response before transfer; E11 is still failed. Concrete recommendation is a separately authorized exploratory student-state adapter on frozen fresh TDM, not another full student distillation. Explicit exception and bounded pilot budget remain for user review; no decision silently overridden.
- **Protocol proposal:** Student state674 + teacher first box nudge → adapter predicts paired guided-minus-unguided teacher response at449; add it to unguided student449, finish student. Includes scalar/identity/transported oracle/frozen transfer and controlled GAD retained-state baselines, fresh dev selection, original gates and all four IoU cutoffs/FID/KID. Teacher nudge inference cost disclosed; no speedup or full image-edit claim.
- **Budget:** Generated E11 reference job8213632 wall2756s from committed summary. Proposed one SCC pilot≤1GPU-h,48GiB GPU/64GiB RAM/8cores, expected15–45min unmeasured; subsequent≤6GPU-h adapter stage remains separately throughput-gated. No training, sampling, model loading, archive access, implementation, dependency or job submission performed.
- **Verification / next:** Check local links, budget source hash/arithmetic and unchanged executable tree against passing289-test A9 source. Commit/merge bounded docs only, then ask explicit exploratory-gate/pilot approval with concrete linked proposal. E-prefix experiment remains unallocated/unregistered; confirmation stays closed.

## 2026-11-02 23:18 UTC — A9 merged and verified; unit complete

- **Completed unit:** A9-pixart-placement-quality-scorecard merged locally by 92c5ad357f3a0bd05205093c56b8f4405bf7ecfb. Merged source/scripts/tests/configs/experiments byte-identical to fully verified desktop execution232824d8d4ec3bb51e0eb5c917ffe9bb8212a004; report/summary, runtime input manifest and full289-test result hashes verified again after merge. Metadata-only handoff adds no source changes or repeat full suite.
- **Final records:** Generated report/summary/provenance in analysis/A9-pixart-placement-quality-scorecard; completed JOB_LOG with actual local start/end234.563s, noGPU, tests2cores then analysis4cores. Canceled queued8403957 retained, genuine desktop8397728 recorded. All30groups complete and originals preserved.
- **Next recommended step:** Review the generated scorecard and complete saved-image manual review before any separately registered metric-policy/compatibility experiment. Current evidence does not justify response integration: learned trails scalar at all four IoU cutoffs; original E11 remains failed, official0.50 and existing quality gates unchanged, confirmation closed. No new run, push or cleanup authorized by this closure. Branches/worktrees/backups and unrelated sidechat-md retained.

## 2026-11-02 23:18 UTC — A9 final evidence review passed; ready to merge

- **Review:** Read-only final review found no Important gaps in the ten-method/three-seed report, runtime/input provenance, unchanged original outcomes or interpretation. No metrics recomputed for review. Remote fetched; main has no incoming changes.
- **Verified result:** Full289 tests passed at two cores; saved-output analysis completed all30 groups at four cores, no GPU/models; total234.563s. Public report/summary/manifest and completed JOB_LOG authenticated. Source232824d remains byte-identical to executed tree; report hashes checked before commit.
- **Integration:** Commit generated A9 artifacts, merge A9-pixart-placement-quality-scorecard locally into main, verify merged code and output hashes, record mergeSHA. Preserve all branches/execution checkouts and sidechat-md; no push, deletions, new jobs or new gate decision.

## 2026-11-02 23:16 UTC — A9 desktop scorecard completed and authenticated

- **Execution / verification:** User-approved desktop parent8397728, frozen source232824d8d4ec3bb51e0eb5c917ffe9bb8212a004. Local start 2026-11-02T23:09:58.686748+00:00, end 2026-11-02T23:13:53.250475+00:00, runtime 234.563s, exit0, no GPU. Full289/289 tests passed, zero errors/failures/skips, exact initial/final affinity[0,1]. Analysis89.471s at affinity[0,1,2,3], PyTorch/BLAS4 and inter-op1; memory ceiling16GiB per process. Queued8403957 canceled before allocation. JOB_LOG and desktop.json completed.
- **Outputs / evidence:** Generated analysis/A9-pixart-placement-quality-scorecard/report.md, summary.json and manifest.json. All10methods×3seeds,192 requested images/method, zero failures, all FID/KID available;16341 input hashes authenticated before/after. Same saved Inception extractor confirmed. All18 E12 distribution groups reproduce original metrics within registered1e-12 tolerance. Thirty group pointers and source code hashes verified; report Markdown roundtrip identical; ten small original report/provenance anchors rechecked at publication.
- **Generated placement evidence (fractions; mean±sample std fields):** {"e11_learned": {"iou_015": {"mean": 0.7916666666666666, "std": 0.03252603124165832}, "iou_020": {"mean": 0.734375, "std": 0.046875}, "iou_030": {"mean": 0.5625, "std": 0.015625}, "iou_050": {"mean": 0.2760416666666667, "std": 0.023867581744561665}}, "e11_oracle": {"iou_015": {"mean": 0.9583333333333334, "std": 0.023867581744561665}, "iou_020": {"mean": 0.953125, "std": 0.027063293868263706}, "iou_030": {"mean": 0.9270833333333334, "std": 0.023867581744561665}, "iou_050": {"mean": 0.7291666666666666, "std": 0.03252603124165832}}, "e11_scalar": {"iou_015": {"mean": 0.8645833333333334, "std": 0.023867581744561665}, "iou_020": {"mean": 0.796875, "std": 0.0}, "iou_030": {"mean": 0.6614583333333334, "std": 0.039322054350368486}, "iou_050": {"mean": 0.3177083333333333, "std": 0.047735163489123336}}}
- **Interpretation / limits:** Learned response trails scalar at all four cutoffs; lower thresholds do not reverse that descriptive result. Five-nudge teacher has stronger placement but larger teacher-reference FID/KID distance. Both fresh student baseline gates remain as originally reported; no superiority or response-integration claim. Teacher-reference distances are not canonical real-image FID or individual realism; n64/seed remains small. Original E11 failure/official0.50 rule and all quality gates preserved; confirmation closed.
- **Next:** Commit generated artifacts and final review, locally merge bounded A9, verify merge source equals tested232824d and report hashes. No new model runs, protected data, push, branch/worktree deletion or change to unrelated sidechat-md.

## 2026-11-02 23:09 UTC — A9 desktop execution registered

- **Actual execution:** Parent8397728, immutable232824d8d4ec3bb51e0eb5c917ffe9bb8212a004, checkout recorded in desktop.json and JOB_LOG. No new scheduler submission. Canceled queued8403957 remains preserved in job.json.
- **Next:** Launch sequential two-core full verification then four-core saved-output scorecard with16GiB virtual-address ceiling; expected5–15min. Save terminal launcher and phase JSONs; no log monitoring, models, downloads or protected data. Merge only after full verification and result authentication.

## 2026-11-02 23:06 UTC — A9 desktop launcher reviewed and ready

- **Implementation:** Added core/execution_budget.py and static guard fixture; explicit --desktop in verification and analysis, actual parent job provenance, unchanged strict batch defaults. scripts/active/run_a9_desktop.sh runs two-core verification then four-core analysis sequentially, inter-op1, all BLAS pools capped by existing guard, offline/no GPU, 16GiB virtual-address ceiling per process. No metric or original experiment code changed.
- **Verification:** Sixteen focused tests passed0.262s on one core; default lint, formatting, shell syntax and diff checks pass. Read-only final review reports no Important findings. Synthetic batch-metadata fixture now independent of outer worker affinity. Full suite and real metrics remain pending.
- **Next:** Freeze this source commit and start user-approved desktop execution under parent8397728; queue8403957 already canceled. Save per-phase progress/results, then verify originals and report accounting before merge. No separate scheduler job ID/email is fabricated for local execution.

## 2026-11-02 23:00 UTC — A9 desktop execution explicitly authorized

- **Authority / resources:** User reports eight desktop cores and requests the job locally capped at four. Scheduler confirms current parent desktop8397728, eight slots, projectcs599bg, scc-ge4. Physical available host memory ~173GiB; no desktop-specific RAM reservation was exposed, so this is not a reserved-memory claim.
- **Duplicate prevention:** Canceled8403957 while queued and confirmed absent before any local run; no outputs or allocation used. Other user jobs untouched. Execution-only amendment recorded in A9 spec before new metric computation.
- **Plan / next:** Add explicit desktop invocation validation and honest parent-allocation provenance; preserve batch defaults. Verify guards with tiny fixtures. Commit/freeze, run full static suite sequentially at two cores, then saved-only scorecard at four cores, inter-op1/BLAS caps. No model calls or new images. Expected5–15min. Publish/verify generated reports and merge only on full success.

## 2026-11-02 21:57 UTC — A9 released; waiting for CPU scheduling

- **Actual state:** Job 8403957 was released after registration commit 3fae6ae and remains queued (qw) at 2026-11-02T21:57:01.645959+00:00. No execution host/start time, verification report or new analysis metrics yet. Job JSON and JOB_LOG reflect queued state; other user jobs untouched.
- **Verified / unverified:** Eleven focused fixtures and lint/shell checks pass; full suite and real saved-input collection/FID/KID remain pending. Immutable execution ac3bdb4b46a9603d4de8b7bd6fa6395f39f52e49; registered spec 5929e21. No model work or desktop full-suite execution.
- **Precise next step:** After scheduling, inspect atomic verification and analysis result JSONs (not logs); verify all seeds/methods, original-source hashes and E12 concordance, publish the generated report/summary, complete accounting and locally merge A9 only if verification passes. Expected 10–15 minutes after start; queue duration unknown. Work remains on its dedicated branch; no push or deletion.

## 2026-11-02 21:53 UTC — A9 CPU job 8403957 registered before release

- **Branch / execution:** A9-pixart-placement-quality-scorecard; immutable source ac3bdb4b46a9603d4de8b7bd6fa6395f39f52e49, dedicated detached execution checkout recorded in analysis/A9-pixart-placement-quality-scorecard/job.json. Live held request audited against exact Git-derived SHA, clean tracked tree, project cs599bg, 2 slots, 16 GiB, no_gpu=TRUE, 1h and email abe.
- **Next:** Release only 8403957 after registration commit; expected 10–15 minutes after queue, full static suite then saved-only analysis sequentially, one-core worker. JOB_LOG records actual ID and pending timings. No models, inference, training, new images, protected archives or original-output changes.

## 2026-11-02 21:52 UTC — A9 saved-output implementation reviewed

- **Branch / registered spec:** A9-pixart-placement-quality-scorecard; spec committed as 5929e21 before implementation or new metric computation. Added isolated pixart/scorecard.py, eleven static-fixture tests and scripts/active/run_a9_scc.sh. Original E11/E12 code, outputs and gates preserved; unrelated sidechat-md untouched.
- **Behavior:** Authenticated saved detector records and features; all ten methods, three seeds, fixed 64 rows; IoU 0.50/0.30/0.20/0.15 and center rates plus common teacher-reference FID/KID. Atomic per-seed resume binds source/input hashes and current numerical environment. Invalid authenticated features/incompatible E11 extractors retain placement with unavailable distances; integrity corruption fails closed. Original E12 distance concordance required.
- **Verification:** Eleven tiny fixtures passed in 0.237s under one-core affinity/BLAS/inter-op limits; default and annotation Ruff, formatting, shell syntax and diff checks pass. Read-only review identified environment identity and feature-unavailability gaps, now fixed and re-reviewed with no Important findings. No real new metrics or model calls yet; full supported suite deferred to CPU batch to protect desktop. Standalone type checker unavailable; no dependencies added.
- **Budget / next:** Freeze committed source, submit one initially held CPU request on cs599bg: 2 slots, 16 GiB, 1h ceiling, worker one core, no GPU, email begin/end/abort. Expected 10–15 minutes after scheduling, full suite then saved analysis sequentially. Record and audit exact Git-derived SHA/job ID before release. No training, generation, detector inference, downloads, protected data or retrospective pass decision.

## 2026-11-02 18:46 UTC — A9 expanded placement and quality scorecard registered

- **Allocation / branch:** NextA9-pixart-placement-quality-scorecard fromcleantrackedmain6b8ed09 afterCHORE1merge50af7eb and277-test CPUverification8399826. Unrelatedsidechat-md untouched. UserasksFID+KID andIoU≥0.50/0.30/0.20/0.15;scopeclarificationrecommendedbothE11/E12 withno narrower instruction,so registerboth(all10distinct methods includingE12teachercontrols).
- **Protocol:** analysis/A9-pixart-placement-quality-scorecard/spec.md fixedbeforeimplementation/computation. Exact64devrows×3base seeds,originalmodelseeds/checkpoints,all192images/method. SavedA8/E12actual detectorrecords only,confidence≥.30,all4IoUs/center/maxIoU,mean±std/Wilson/retaineddenominators. FID+KID fromsavedInceptionfeatures againstcommonfixedE12independentteacherreference,withcross-extractor compatibility andoriginalE12roundoff concordance.
- **Limits / decision:** Post-hoc descriptive scorecard only,originalE11negative/IoU.50 andallqualitygates preserved. Teacher-referenceFID/KID are notreal-imageFID or individualrealism;no newqualitythresholds,winner orconfirmation/integration claim. No model/detector/training/sampling/download/officialtest/confirmation/weight reads.
- **Budget / next:** Tests-first implementation/readonlyreview,oneCPUjob2slots/16GiB/1h,workeronecore,expected10–15min includingsupportedfullsuite thenanalysissequentially,emailabe. Per-groupatomicresults/validatedreuse. Commit specnow; no realmetrics computedyet. No push/delete.

## 2026-11-02 18:42 UTC — CHORE1 migration merged and verified; ready for A9

- **Completed unit:** CHORE1-project-relocation locally merged by50af7eb7b256343df2630c594a1e69302d206010. Merged source/scripts/tests/configs/experiments/packaging byte-identical to passingCPUexecution4f7013866da9d0a0006e52f6bc280b4375452456;runtimeverification reportSHA andschedulerexit0 checkedaftermerge. Full277tests passedonCPUjob8399826 withonecoreworker,notonthedesktop. Metadata-onlyhandoff follows,no source changes/retests needed.
- **Runtime restored:**54backed-up environment/linkrepairs;33exactpinnedcachefilesfullhashauthenticated;10501mappedreferences verifiedwithdocumentedlargefilelimits. BothPythonenvironments/publicCLI andofflineM2metadatapreflight pass. Cacheatignoredrepo/hf_cache,userhasexportedHF_HOME/HF_HUB_CACHE. Sixhistoricaltrainingcheckpoints notfreshlyfullhashed/resumed,noGPUexecutionclaim. No scientificresults/gates changed.
- **Next:** AllocateA9 oncleanmain foruser-requestedFID+KID andplacementIoU≥.50/.30/.20/.15 scorecard acrosssavedE11/E12;existingteacher-referencefeatures,explicitlimitations,allmethods/seeds,no modelcalls. Preserveoriginalresults. Keepbranches/executioncheckouts/backups andsidechat-md;no push/delete. NewCPUanalysis spec beforecomputation/submission.

## 2026-11-02 18:38 UTC — CHORE1 full CPU batch verification passed; ready for merge

- **Verified result:** Job8399826 onp-int/scc-pi2 completed277/277tests,zero failures/errors/skips; workeraffinity[0],torch1/interop1 preserved. Schedulerfailed0/exit0,allocation2026-11-02T18:31:17→18:35:31UTC,254s,2slots/16GiBrequested,noGPU,maxvmem8.762G,187.706CPUseconds. Source4f7013866da9d0a0006e52f6bc280b4375452456;current source/tests/configs/scripts/experiments byte-identical byGitdiff. No desktopfullsuite orrealexperiment.
- **Records:** docs/operations/final-verification.json authenticatesfullruntime report andaccounting;verification-job.json,project-relocation docs/JSON andJOB_LOG completed. All33restoredcachefiles previouslyfullhashverified;10501mapped references verifywithreportedlargefilelimits. Sixhistoricaltrainingcheckpoints stillnotfreshlyfullhashed/loaded;noGPUreadinessclaim.
- **Next:** Commitclosure,mergeCHORE1 locallyinto main,verifyidenticalmergedsource andreport hasheswithoutrepeatdesktoptests,preservebranches/worktrees/backups/sidechat-md,nopush/deletion. ThenallocateA9 andpreregistersaved-onlyFID/KID+IoU.50/.30/.20/.15 scorecard forE11/E12 (recommendedscope,notusercountermanded),originalgates unchanged. No newgeneration/training.

## 2026-11-02 18:30 UTC — CHORE1 CPU verification8399826 registered before release

- **Actual request:** Approved CPU-only verification8399826,cs599bg,2slots×8G=16GiB,1hceiling,onecoreworker/BLAS/interop1,no_gpuTRUE,emailabe dbeeby@bu.edu. Expected5–10min afterqueue. Immutable execution4f7013866da9d0a0006e52f6bc280b4375452456;live qstat environment/commit/project/resources/mail/clean-tree assertions allpass. JOB_LOG anddocs/operations/verification-job.json record ID/pending timings/output path.
- **Corrected held attempt:**8399772 had an incorrect expected-commit value; detected whileheld before anyallocation. SCC JSV disallows qalterenvironment changes,so canceledthatheldrequest andconfirmedgone beforeonesuccessor submission usingGit-derivedfullSHA. Priorjobneverran/consumedcompute; bothIDs preserved. No scientific/jobresult invented.
- **Next:** Commitregistration,releaseonly8399826,inspectstate/per-testJSONwithoutlogs. MergeCHORE1 onlyaftercompleted fullpass andschedulerexit0. All desktopcommands onecore;no desktopfullsuite/GPU/training/models/downloads/deps/deletion/push. Aftermerge startseparateA9 expandedFID/KID+fourIoUthresholdscorecard fromsavedoutputs,keepingoriginalgates.

## 2026-11-02 18:27 UTC — CHORE1 CPU verification job approved and prepared

- **Authority / scope:** User explicitly saysrun it forproposed separateSCCCPU verification. Prepared active/verify_relocation_scc.sh andverify_project_relocation.py:2slots×8G=16GiB,zeroGPUs,1hceiling,onecoreworker/BLAS/inter-op1,offlinecache,expected5–10min afterqueue,emailabe dbeeby@bu.edu. Plan docs/operations/verification-job-plan.json. No desktopfullsuite orformalexperiment.
- **Reliable accounting:** Atomicpertest progress,planned/completedcounts,failures/errors/skips,terminalstatus andpost-suiteaffinity check. Expectedimmutablecommit/cleantrackedcheckout validated. Tiny4runnerfixtures pass0.032s(onecore,stdlibonly); reviewRED1failure1missingAPI→fixed; finalreview noImportantfindings. Default/annotationlint,shellsyntax anddiffcheck pass.
- **Next:** Commit/freeze source,validateSCCrequest,submitoneCPUjob initiallyheld,recordID/resources inJOB_LOG/UPDATES beforeexplicitrelease. Userapprovaloverridesstale manual-only reachability statementforthis job. MergeCHORE1 onlyafterfullpass andschedulerexit0. No GPU,pretrainedmodelcalls,training,downloads,deps,push ordeletions.
- **Steering:** Useralso requestsFID+KID andplacementIoU≥0.50/0.30/0.20/0.15. ExistingE12teacher-relativeFID/KID confirmed inreport; planseparateA9 saved-outputscorecard afterCHORE1merge,notretrospectivegatechanges. Clarificationpending onE11/E12coverage;recommendedboth. No scientificmetric codechangedhere.

## 2026-11-02 18:08 UTC — CHORE1 original model cache restored and verified

- **Completed cache recovery:** User-authorized restoredbc3c83 completed2026-11-02T17:56:04.825041+00:00→2026-11-02T18:02:03.446517+00:00,elapsed358.621s. Generated33files/25173505410bytes at/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/hf_cache;all fullSHA256 or pinnedGit/LFSobject checks pass,zero modelcalls,onecoreaffinity0/onefileworker,no GPU/dependency/jobs. Original scientific manifests/checkpoints unchanged. Atomicprogress andHFpartialdownloads retained forvalidatedresume.
- **Actual validation:** Offline M2 metadata/source/environment/cache preflight passes,zero tensors loaded. Newcache mapping removesall29PermissionErrors:10501mappedreferences nowverified-status,10486ordinary hashes match,15largeweight/tensor references readable. Nine ofthoseare restoredmodelweights fullyhashedbyrestore;the6originaltrainingcheckpoints remainnotfreshlyfullhashed/loaded. No hashmismatch ormissingfile. Fourcachehelper tests passed0.123s;fresh review noImportantfindings. No repeatedfullsuite ondesktop.
- **Files / startup:** docs/operations/cache-restoration-result.json,cache-restoration-plan.json andproject-relocation.md/json;helper core/cache_restore.py;runtimeprogress/preflight/audit underresults/CHORE1-project-relocation. SetHF_HOME=$PWD/hf_cache andHF_HUB_CACHE=$HF_HOME/hub fromnewrepo inexistingterminals;parent shell/profile/credentials were notchanged. Cachelivesinsideignoredrepository forfuturemoves.
- **Exact integration state:** CHORE1-project-relocation sourceandresults committed;finalauditanchor addition included. Original269tests passedbeforecachehelper,repeatinterrupted;fournewcachetests pass separately. Combinedfinalsuite andmainmerge remainpending saferverification afterdesktopfailure,not claimedcomplete. Keepunrelatedsidechat-md andallbackups;no push,delete,submission,training,generation orconfirmation/test reads.

## 2026-11-02 17:55 UTC — CHORE1 exact cache re-download authorized and prepared

- **Authority / budget:** User explicitly requests re-download of missing cache. Registered docs/operations/cache-restoration-plan.json:32HFfiles25,064,555,663bytes plus frozenInception≤150MiB(~25GBtotal),onecore/onefileatatime,expected10–40min,zeroGPUhours;~604GBfilesystem space available atcheck. Target ignoredrepo/hf_cache,not inaccessible oldproject. Restore original teacher/detector/CLIP plus legacyGAD/TAESDXL pins;no modelcalls/dependencies/jobs.
- **Implementation / recovery:** New core/cache_restore.py reads exactregistered files,checks originalSHA256 or pinnedGit/LFSobjecthash,records atomicperfile progress andvalidates plan/code/cache onresume. HF nativeincomplete downloads resume; corruptcompletefiles are preserved and rejected. Anonymous tokenFalse avoids stale oldtoken lookup;Xet/implicitcredentials/progressbartelemetry disabled. Smallfilesfirst; bounded-memory streaming,onecoreaffinity onEVERY command.
- **Verification:** Four network-freetests observedREDmissingmodule thenGREEN0.123s;Ruffformat/default pass,annotation/diff checks next. Fresh review no Important findings,read-onlyunderonecore. No repeated fullsuite on fragile desktop. Original reports/checkpoints/pins unchanged.
- **Next:** Commit restoration source+plan,download,verifyall33files fully (not tensorloading),rerun mappedmigration audit withnewcache mapping,update startupinstructions andhandoff. KeepunfinishedCHORE1branch untilsafe remaining integrationverification;no automaticjobsubmission,training,sampling or deletion.

## 2026-11-02 17:15 UTC — CHORE1 desktop interruption checked; stricter one-core operation

- **Observed:** User reports desktop crashed and confirms5core limit. Previous allocation8396790 accounting confirms5slots,failed100/exit137,2516s wall and15983.810s totalCPU(whole-session average~6.35cores). This covers all desktop processes; it does not identify the agent-only CPU contribution or establish CPU/RAM as the kill cause. Numeric commands used2core affinity/BLAS/interop1, but utility commands were not uniformly affinity-capped. Record: results/CHORE1-project-relocation/desktop-crash-accounting.json.
- **Preserved state:**54 backed-up migration repairs applied,zero remaining local path repairs. Initial269tests passed114.219s; repeated final suite interrupted,not reported passing. Final saved-reference audit10501checks:10466hashes match,29externalHFcache PermissionErrors,6largecheckpoints readable but not rehashed/loaded. No models or jobs launched. Bothenvironment activation/import checks andpublicCLI passed.
- **Current branch / next:** CHORE1-project-relocation remains unfinished after implementationea23472; final audit anchor addition andoperations docs remain uncommitted. No merge/push. Keep all work/backups andunrelated sidechat-md. Every further command uses1core affinity,sequentially;avoid further full-suite repeats on this desktop. Resolve missingHFcache location withuser; finish light verification/docs safely or separately scope a batch verification ifneeded. No inference/training/downloads.

## 2026-11-02 16:45 UTC — CHORE1 reversible relocation repairs verified before application

- **Implementation:** New core/relocation.py and active/audit_project_relocation.py map exact historical roots, back up generated environment text, repair runtime symlinks atomically and verify saved outputs without tensor/model loading. Original science manifests remain untouched. Large weights/checkpoints receive size/readability checks; normal files including review ZIP receive streaming SHA256.
- **Scheduler safety:** Future E12 queue submissions require explicit --project; project recorded in queue/job ledgers and mismatched or unbound legacy queue resumptions rejected before scheduler calls. Original submission records and frozen execution code unchanged.
- **Verification:** Initial missing utility/API and prefix-similarity RED observed; fresh review's3Important issues reproduced as3failing regressions,thenfixed (backup history,ZIPhash,project consistency). Focused11tests pass0.058s; Ruff/default/annotations anddiff checks pass; fresh review no Important findings. Tests synthetic only,sequential2core/interop1,no modelcalls/deps/jobs.
- **Next:** Commit verified code,apply backed-up local repairs and full saved-reference audit,run bothenvironment/entrypoint checks and full suite,document missing externalcache and unverified GPU/large-weight integrity. Cache location question still pending; no downloads or scientific runs.

## 2026-11-02 16:35 UTC — CHORE1 project relocation audit and repair allocated

- **Branch / scope:** CHORE1-project-relocation from clean tracked main e906330; unrelated sidechat-md untouched. User moved repository from cs505am/students/dbeeby to cs599bg/debesh and requests verification. Destination SCC project exists; no scheduler changes/submissions performed.
- **Diagnosis:** Both Python executables resolve; two-core guard works. Virtualenv activation/shebang/editable-install paths and14 execution-checkout runtime symlinks name inaccessible old root. Git worktree metadata already names new root. HF_HOME names inaccessible external old cache; no cache found at likely new locations, user location question pending.
- **Plan:** Reversible backed-up environment/symlink repairs, explicit SCC project selection, root-mapped saved-artifact checks and full local/environment verification. Preserve original scientific reports/images/checkpoints/hashes and frozen execution source. No dependencies/models/training/sampling/protected archives/deletions/push. Plan: docs/superpowers/plans/2026-11-02-project-relocation.md. Report missing assets, large-checkpoint and GPU validation limits precisely.
- **Environment discrepancy:** Harness still lists old workspace as writable while actual cwd is migrated root; sandbox writes there return read-only. Authorized migration writes therefore use reviewed escalation to the user-selected new repository; no external-directory edits.

## 2026-10-29 14:33 UTC — A8 merged and verified; manual review ready

- **Completed unit / merge:** A8-e11-placement-reassessment merged locally by 1cc2692016e2e0fea4964f90ed83619aed68c466;merged main full262tests passed116.278s under sequential2core/interop1. Frozen detector execution47c4424 and saved-only gallery builder6da781e retained. This final handoff changes only docs/verification metadata;no source or result change.
- **Ready for review:** Complete offline192case/768image page and235554656byteZIP,all PNG/HTML/ZIP hashes verified,Firefoxrender inspected. See analysis/A8-e11-placement-reassessment/README.md,report.md,summary.json andmanual-review.json. E12 final report remains completed/verified;bothindependentbaselinequalitygates pass. Original E11 remainsnegative andalloriginals preserved.
- **Decision / next:** Official E11 IoU≥0.50 unchanged. User will inspect all examples anddecide whetherto revise placementcriteria;0.30IoU/center remain diagnostic. Learned response trails scalar onboth revisedmeasures despitequality/MSEpass,so no studentcompatibilityproposal/execution. No pending A8compute. JOB_LOG records completed8326145,121sL40S,failed0/exit0. Keepbranch/executionworktree andunrelated sidechat-md;no push,deletion,newjobs,training orprotecteddata access.

## 2026-10-29 14:30 UTC — A8 complete offline review exported and verified before merge

- **Deliverables:** All192paired cases/768original PNGs exported by committed gallery builder6da781e; no inference or image generation. Offline page results/A8-e11-placement-reassessment/review/index.html; portable e11-manual-review.zip235554656bytes. Every ZIP entry matches its original PNG/HTML hash; complete manifest and compact manual-review.json authenticate source detector records and all exported files.
- **User choice preserved:** Official E11 IoU≥0.50 unchanged. Page shows original0.50 and diagnostic0.30/center labels,maxIoU,exact prompts,actual targets and optional saved detector boxes for every case. The user will decide metric policy after manual review. Negative original E11 status,all original outputs and confirmation closure preserved;no compatibility proposal or integration.
- **Verification:** Full262tests passed117.174s; fresh review no Important findings. Firefox offline/headless rendered first case correctly under2core affinity; screenshot visually inspected. Initial sandboxed browser hit IPC warnings/timeout; isolated-profile browser outside the Codex sandbox exited0. No model/network calls. Full input/cache/rebuilt-report verification and completed121s L40S allocation records retained. Frozen detector47c4424/spec/script byte-identical.
- **Integration next:** Merge A8-e11-placement-reassessment into localmain,verify merged result and record mergeSHA. Remote main fetched and remains ancestor. Preserve execution checkout,branch and unrelated untracked sidechat-md. No push,deletion,new SCC job,training or protected archive access.

## 2026-10-29 14:25 UTC — A8 reassessment verified; complete manual-review export ready

- **Outcome / provenance:** Detector-only job8326145 completed failed0/exit0 on NVIDIA L40S,scc-510; allocation2026-10-29T05:56:35–05:58:36UTC,121s(0.033611GPU-h),worker102.604s,maxvmem11.393G. All768 scores complete,no failures;all5382original hashes unchanged. Cache-only rebuild reproduces reportJSON andMarkdown exactly,zero original-IoU≥0.50 disagreements. Execution47c4424; E12 report verified first and remains unchanged.
- **Generated result:** {"unguided":{"placement_iou_030":{"mean":0.4375,"std":0.03125},"placement_center":{"mean":0.546875,"std":0.05633673867912483},"placement_iou_050":{"mean":0.125,"std":0.046875}},"scalar":{"placement_iou_030":{"mean":0.6614583333333334,"std":0.039322054350368486},"placement_center":{"mean":0.796875,"std":0.0},"placement_iou_050":{"mean":0.3177083333333333,"std":0.047735163489123336}},"learned":{"placement_iou_030":{"mean":0.5625,"std":0.015625},"placement_center":{"mean":0.7239583333333334,"std":0.039322054350368486},"placement_iou_050":{"mean":0.2760416666666667,"std":0.023867581744561665}},"oracle":{"placement_iou_030":{"mean":0.9270833333333334,"std":0.023867581744561665},"placement_center":{"mean":0.921875,"std":0.0},"placement_iou_050":{"mean":0.7291666666666666,"std":0.03252603124165832}}}. Learned retains old quality/MSE pass but trails scalar on both diagnostic placement measures; registered joint rule fails. Original E11 remains negative,confirmation closed. No student compatibility proposal or execution;no training/new image generation.
- **User decision:** User will manually review all cases before deciding whether to lower IoU. Official IoU≥0.50 remains unchanged. Added isolated saved-only gallery builder and3tests:all192paired cases/768byte-identical PNGs,exact prompts/targets,original/diagnostic labels,maxIoU,optional actual detector boxes,offlineZIP. No cherry-picked subset or model calls. Large outputs stay ignored.
- **Verification:** Full262 tests passed117.174s under sequential2core/BLAS2/interop1. Ruff format/default/annotations anddiff checks pass;type checker unavailable,no dependencies. Gallery RED source-module/directory-guard/source-cache regressions verified;fresh review confirms sole source-cache blocker fixed,no Important findings. Small report/summary/manifests and completed JOB_LOG now saved in analysis/A8-e11-placement-reassessment.
- **Next:** Commit reviewed saved-only export source,build complete portable gallery,check rendered page and all output hashes,then merge boundedA8 into localmain andverifymerge. No further SCC job,metric change,protected data,deletion orpush.

## 2026-10-29 05:51 UTC — A8 detector job registered before release

- **Branch / execution:** A8-e11-placement-reassessment; verified implementation47c4424 frozen in .worktrees/A8-execution-47c4424, tracked tree clean. Registered spec cb8897d. Immutable script passed qsub -w v again; submitted initially held as actual job8326145.
- **Resources / records:** Projectcs505am,2cores,8G/core=16GiB host RAM,one≥48GB GPU,a40/a100/l40s/h200,1h maximum,abe email dbeeby@bu.edu. Expected5–15min after queue,0.5GPU-h budget. JOB_LOG.md and analysis/A8-e11-placement-reassessment/job.json record actualID and pending start/end/hardware/runtime. Authoritative inventory768 units/5382hashes, output results/A8-e11-placement-reassessment/final; preliminary inventory retained.
- **Next:** Release only8326145 after this registration commit, inspect scheduler/progress/result JSON without logs, then verify strict-label concordance and original-source hashes, report both revised metric gates and unchanged quality. No student compatibility execution, training, generative calls or protected data access. E12 final remains verified; original E11 failure preserved.

## 2026-10-29 05:50 UTC — A8 detector-only reassessment implemented and verified

- **Branch / spec:** A8-e11-placement-reassessment, preregistered cb8897d. Added isolated pixart/reassessment.py, ten static-fixture tests, run_a8_scc.sh and execution plan; existing E1–E12 tracked code/config/spec paths unchanged from d7d1c65. E12 final report already verified first; originals remain untouched.
- **Provenance / recovery:** Inventory validates all768 saved images and5382 source references, committed E11/E10 manifests, original execution git blobs, exact detector weights/processor/versions, prompts/targets and paired noise. Atomic per-image scores retain actual detector boxes and all three placement measures. Resume rejects input/code/score mismatches, retains failures and the three-runtime-error stop. Failed detector initialization/inference now records terminal metadata.
- **Verification:** Full supported258 tests passed108.315s; pinned .venv-t2i CPU smoke10 tests passed, including24 fixture images, generated report, complete replay without repeat inference, and failure/mismatch regressions. All sequential2core/BLAS2/interop1. Ruff format/default/annotations, shell syntax and diff checks pass; full type checker unavailable, no dependencies. Fresh review's three Important findings fixed and reviewed again with none remaining. Evidence: analysis/A8-e11-placement-reassessment/verification.json.
- **Next / budget:** Commit verified source, create immutable execution checkout, submit one authorized detector-only SCC job2cores/16GiB/one48GB GPU/1h, begin/end/abort email; expected5–15min after queue, conservative0.5GPU-h. Record actualID before release. No training, new generated scientific images, quality-model calls, protected data, deletions or push. Preliminary inventory preserved; authoritative output root results/A8-e11-placement-reassessment/final. No placement conclusion before detector output.

## 2026-10-29 05:36 UTC — A8 E11 saved-image placement reassessment registered

- **Allocation / branch:** Next A8-e11-placement-reassessment from verified locally merged main d7d1c65(remote main fetched,ancestor). Unrelated sidechat-md remains untracked/untouched.
- **E12 first:** Final report complete;published report/teacher/JSON hashes,full manifest SHA and2760input-reference hashes reverified,6checkpoint validation records present,bothbaselinequalitygates pass. No E12 change required.
- **Scope / authority:** User explicitly requests identical detector-only reassessment of saved E11 learned/scalar/unguided/guided-teacher images under0.30IoU and center,retaining0.50;no training/new image generation. Register analysis/A8-e11-placement-reassessment/spec.md before implementation/inference:all768requested images,original3seeds/64rows,original detector pins/preprocessing/confidence,all failures/variance and strict-label concordance,immutable originals.
- **Decision:** Separate post-hoc development result,originalE11 failure/confirmation closure preserved. Require both revised placement measures to beat scalar and retain original absolute/gain/headroom,MSE and quality gates before proposing only a tiny TDM/GAD compatibility test. No compatibility execution/full integration authorized.
- **Budget / next:** One restartable detector-only SCC job2cores/16GiB/48GBGPU/1h,abe email,expected5–15min afterqueue,budget0.5GPU-h;per-image atomic outputs. Tests-first implementation/full2core verification/fresh review,then formal detector inference and generated report/conditional proposal. No dependencies,protected archives,push,deletions or generative calls.

## 2026-10-29 04:41 UTC — E12 merged locally and final report handoff verified

- **Completed unit:** E12-pixart-student-baselines locally integrated into main by mergef11b3cf8af792231e6f2a8f9ecdb131bd8482404,closureffcf377,repairsourcee739b5a. Remote main fetched read-only and already ancestor of local main;no push. Scientific executionde8493e and all original outputs remain preserved.
- **Merged verification:** Reviewed branch and merge trees identical;full supported249tests passed106.894s again on main under sequential2core/interop1. Published report/JSON/teacher-report hashes independently verified;manifest and repair verification record merge reference. This final handoff is a docs/metadata-only continuation on E12 branch fast-forwarded back to main,not a source change.
- **Deliverables:** experiments/E12-pixart-student-baselines/final-report/report.md with all6seeds,gates,teacher placement/CLIP/paired contrasts,teacher-relative FID/KID,applied/skipped updates and allocatedGPU cost;pairedJSON+provenance alongside. JOB_LOG points to corrected saved-only runtime report. Bothbaselinequalitygates pass;noGADsuperiority,response-transfer or canonicalreal-imageFID claim. E11 remainsclosed-negative.
- **Next:** Review report,then separately scope migration or a preregistered follow-up. No pending E12 compute or report integrity issue. Keep branch and execution worktrees for reproducibility;unrelated sidechat-md untouched. No dependencies,protected archives,deletions or new jobs.

## 2026-10-29 04:36 UTC — E12 final report repaired and verified from saved outputs

- **Scope / branch:** E12-pixart-student-baselines aftere739b5a;user-requested report completion achieved without training,sampling,evaluation model calls or SCC submission. Original executionde8493e retained;report-only repair e739b5ac0a37d9df354e76121841bb016fd7f747.
- **Actual validation:** Saved-only CLI exit0,reportstatuscompleted,all6model seeds validated;6 active checkpoint full SHA/fingerprint/path/state/completion checks passed via mmap.2760input reference hashes unchanged before/after and independently rechecked;frozen teacher/student reports and original incomplete aggregate byte-preserved. Actual2CPUthreads/interop1,modelcalls0,tracked source clean at rebuild. Source/FP64 boundary regressions plus full249tests passed107.390s;review findings fixed with tests. All output/package hashes verify.
- **Generated results:** BothTDM/GAD eligible under unchangedCLIP>=0.95 andKIDexcess<=Q gates. Raw generated summary: `{"tdm":{"pooled_clip_ratio":0.9950398138750738,"kid_excess":{"mean":0.0022957769271017745,"std":0.001671080043068703},"iou030":{"mean":0.46875,"std":0.0625},"center":{"mean":0.59375,"std":0.04133986423538423}},"gad":{"pooled_clip_ratio":0.9909814874893546,"kid_excess":{"mean":0.0030626498504922792,"std":0.000394255864979224},"iou030":{"mean":0.453125,"std":0.05633673867912483},"center":{"mean":0.578125,"std":0.046875}}}`. Means/std across3seeds;all rates retain requested denominators. No statisticalGADsuperiority,learned-response transfer,real-imageFID or matched-quality speedup claim. E11 remains closed-negative.
- **Files / provenance:** Published small final-report/report.md,report.json,teacher-report.json,compactmanifest;full manifests+original aggregate copy+allocation snapshot stay ignored under results/E12-pixart-student-baselines/report-repaired. README,queue/aggregatejob pointer,JOB_LOG and repair verification now reference corrected report;original scheduler/app records preserved. Actual allocated134.441111GPU-h includes setup/checkpoint/validation.
- **Integration / next:** This closure is followed by local main integration per repository workflow(no push). Review final tables before a separately scoped research decision or migration. No training/runs remain;future work must preserve authenticated artifacts and registered boundaries. Unrelated sidechat-md untouched;no dependencies,protected archives or deletions.

## 2026-10-29 04:29 UTC — E12 saved-source path normalization verified

- **Scope / branch:** E12-pixart-student-baselines after6908a2c,same report repair. First actual rebuild stopped safely before creating output:original provenance contains12absolute student-module paths inside the immutable execution checkout. The initial adapter accepted relative paths only.
- **Fix / evidence:** Normalize both formats relative to resolved execution root,verify exact immutable SHA,and compare active dependencies using normalized names. Reject absolute paths outside checkout,symlink/parent escapes;report-only allowlist unchanged. New boundary regression observed RED then full249tests pass107.390s under2cores;Ruff/default/annotations and diff checks pass. No source inputs,models or original reports changed by failed attempt.
- **Next:** Commit this verified boundary fix,rerun saved-only build to still-fresh report-repaired directory;no training,sampling,SCC submissions,dependencies,protected data,push or merge.

## 2026-10-29 04:24 UTC — E12 saved-report repair code verified

- **Scope / branch:** E12-pixart-student-baselines afterda3c7ff;continue authorized report completion from saved outputs only. No models,training,sampling or SCC jobs.
- **Repair:** New finite-float report comparator(abs/rel1e-12) preserves strict schema/count/type/null checks and exact unit/source/checkpoint hashes;authenticated canonical reports returned. Optional hash-verified checkpoint mmap validates step2000,completion outcome,resolved and pointer hashes without materializing model storage. Saved-only CLI writes fresh separate report directory,authenticates immutable execution and unchanged active dependencies,checks input hashes before/after,preserves original incomplete aggregate/frozen reports,records code/input/output/checkpoint/allocation provenance.
- **Reporting:** Generated Markdown retains all seeds,quality gates,negative/mixed outcomes,teacher placement+bothCLIP views,paired contrasts/transitions and teacher-reference FID/KID limits. Symlink-resolved protected input stores and nonempty outputs rejected. No learned-response/acceleration/superiority claim.
- **Verification:** Full supported suite248passed106.152s,including tiny saved-only build and mmap/corruption fixtures,under sequential2core/interop1. Initial RED and review regression evidence recorded. Fresh review3Important issues all fixed with regression tests;allocation provenance note also fixed. Ruff format/default/annotations,diff checks pass;full type checker unavailable. 182earlier files unchanged. report-repair-diagnosis.json and verification.json preserve evidence;ignored full log retained.
- **Next:** Commit verified source,run saved-only CLI once with .venv-t2i to fresh report-repaired directory;verify all6seeds/gates/input/output hashes,commit small generated final report/manifest and update JOB_LOG. No deletion,dependencies,protected archives,push or merge yet.

## 2026-10-29 04:11 UTC — E12 saved-report repair diagnosis and acceptance recorded

- **Scope / branch:** E12-pixart-student-baselines after5bc2f72;user requests finishing report. Continue same unfinished experiment unit;no training,sampling,model calls or new SCC jobs.
- **Diagnosis:** Two-core saved-only teacher/demo validation passes unit checksums and frozen report SHA. Recomputed teacher report differs in20floating leaves only,max4.440892098500626e-16. Exact dict equality incorrectly classifies FP64 aggregation roundoff as changed units;no current evidence of image/feature/score corruption.
- **Bounded repair:** Keep every artifact/fingerprint/checksum exact;accept abs1e-12/rel1e-12 finite floating report-roundtrip differences only,all structural/nonfloat values exact. Return authenticated canonical frozen per-seed reports to preserve original scores. Scientific thresholds/seeds/data/gates unchanged. Hash-check+memory-map final checkpoints for metadata-only offline validation;no model construction or inference.
- **Plan / next:** docs/superpowers/plans/2026-10-29-e12-saved-report-repair.md records acceptance/tests. Add regressions first,then saved-only rebuilt JSON/Markdown/provenance in separate report-repaired directory,full verification and fresh review. Preserve failed aggregate,frozen reports and immutable execution source. CPUcap2/interop1,no dependencies/protected archives/deletions/push.

## 2026-10-29 04:04 UTC — E12 training and jobs finished; final report integrity blocked

- **Scope / branch:** E12-pixart-student-baselines afteraae711f,user status request. One live scheduler snapshot,saved JSON/checkpoint-pointer reads,and final accounting. Systematic-debugging skill used to read unexpected final-report errors;no model calls,weights,logs,new metrics,evaluation,tests or scheduler changes.
- **Actual completion:** All19 E12 allocations finished with recorded scheduler failed0/exit0;none remain queued/running. All6students completed2000attempts,have final checkpoint files and completed per-seed evaluation reports. Last GAD9623 applied1997student/2000fake updates. Final8256993/94/95/96 GPU/start/end/runtime/exit accounting recorded;total allocated134.441111GPU-h includes setup/checkpoint/validation,not solely training.
- **Blocking evidence:** Final report.json statusincomplete;all6rows show teacher prerequisite:teacher report/unit integrity changed. aggregate-outcome and scheduler exit0 mean software returned,not that scientific validation passed. Do not call eligible_baseline=false a measured quality failure when the reference-integrity prerequisite prevented evaluation. Cause(data mutation,numerical comparison,or other reporting issue)not established by current saved errors.
- **Records / next:** Timestamped sanitized completion/accounting snapshot,queue/per-job GPU/times/runtime,JOB_LOG updated. Preserve all artifacts/frozen report. Next bounded work:diagnose saved teacher report vs unit comparison without training/sampling,then repair only if evidence supports it. E12 remains unmerged/incomplete scientifically;defer migration until integrity issue understood. No resubmission,push,merge or protected data access.

## 2026-10-28 15:08 UTC — E12 last GAD training at 78.5 percent

- **Scope / branch:** E12-pixart-student-baselines afterebe4adb,user status request. Read-only SCC/accounting and saved JSON/checkpoint pointer;no logs,models,weights,sampling,evaluation,tests or scheduler changes. Unrelated desktop jobs untouched.
- **Actual state:** {'completed': 15, 'running': 1, 'waiting_for_dependencies': 3}. Five of six student runs remain completed with evaluation. TDM completed-state continuation8256992 finished scheduler failed0/exit0;actualGPU(A10080GB),allocation start/end/runtime recorded. Last GAD9623 job8256993 on L40S/scc-510,last saved1569/2000(78.5%),atomic checkpoint file exists and actual-device resume preflight passed.
- **Estimate / remaining:** Mean26.737523s/attempt implies~3.2h training BEFORE checkpoint/evaluation overhead. Then8256994 validated continuation,8256995 final aggregation and8256996 viewer remain queued on dependencies;final aggregate absent,no E12 failure observed. Saved progress can lag,so no precise completion ETA or scientific conclusion yet.
- **Files / next:** Timestamped sanitized status/accounting snapshot,queue/per-job metadata and JOB_LOG updated. Check after4–5h or end email;keep project paths until report jobs finish. No resubmission,push,merge or protected data access.

## 2026-10-27 15:05 UTC — E12 all TDM finished; final GAD awaits continuation check

- **Scope / branch:** E12-pixart-student-baselines afterca493be,user status request. Read-only SCC/accounting and saved JSON/checkpoint-pointer inspection;no logs,models,weights,sampling,evaluation,tests or scheduler mutations. Unrelated sweep/desktop jobs untouched.
- **Actual state:** {'completed': 14, 'running': 1, 'waiting_for_dependencies': 4}. Five of six students finished2000attempts with saved evaluation: TDM9601/9613/9623 andGAD9601/9613. Newly completed TDM9623 job8256991 scheduler failed0/exit0,1996student/2000fake applied updates,final checkpoint exists. Source/student quality gates unchanged;final all-seed comparison unavailable until last GAD finishes.
- **Remaining:** Completed-state continuation8256992 running on a100@scc-212;no extra2000-update training implied. Final GAD9623 job8256993 and8256994 continuation,report8256995,viewer8256996 dependency-held. Earlier GAD throughput gives10.8–14.9h training once that worker starts,BEFORE queue/setup/checkpoint/evaluation. No precise start/end ETA or failure observed.
- **Files / next:** Timestamped sanitized accounting/status snapshot,queue/per-job GPU/start/end/runtime and JOB_LOG refreshed. Dependency chain continues automatically;check after final GAD begin email or several hours. Keep project paths in place;no resubmission,push,merge or protected data access.

## 2026-10-27 04:03 UTC — E12 four students finished; final seed still active

- **Scope / branch:** E12-pixart-student-baselines after8672749,user asks whether all runs complete. Read-only scheduler/accounting and saved JSON only;no models,logs,weights,sampling,evaluation,tests or scheduler changes. Unrelated user sweep/desktop jobs left untouched.
- **Actual status:** {'completed': 13, 'running': 1, 'waiting_for_dependencies': 5}. Four of six2000-attempt students completed with saved evaluations:TDM/GAD9601 and9613. GAD9613 applied1997student/2000fake updates;newly finished8256989/90 scheduler failed0/exit0,allocation times/GPU/runtimes recorded. All-seed comparison/quality conclusions remain pending.
- **Remaining:** TDM9623 job8256991 on A10080GB/scc-212,phaserestart_preflight;saved full5-attempt preflight completed and split-resume preflight running. No formal2000-attempt progress record yet;do not invent a completion percentage or precise ETA. GAD9623 and final aggregate/presentation still dependency-held;final report absent. No E12 failure observed.
- **Files / next:** Timestamped sanitized snapshot,queue/per-job metadata and JOB_LOG updated. Keep active repository/data/cache/checkpoint paths in place;postpone migration until remaining jobs/report finish. No cancellation/resubmission,push,merge or protected data access.

## 2026-10-26 15:48 UTC — E12 three students finished; second GAD running

- **Scope / branch:** E12-pixart-student-baselines after00ca97b,user status request. Read-only SCC/accounting and saved JSON/checkpoint-pointer inspection;no logs,model calls,weights,sampling,evaluation,tests or scheduler changes.
- **Actual state:** {'completed': 11, 'running': 1, 'waiting_for_dependencies': 7}. Student TDM9601,GAD9601 andTDM9613 each completed2000 attempted iterations,final checkpoints and evaluation reports. GAD9601 applied1996student/2000fake updates;TDM9613 applied1997student/2000fake;all counts retain FP16 skipped attempts. Newly finished8256985/86/87/88 scheduler failed0/exit0. No all-seed eligibility/superiority conclusion yet.
- **Running:** GAD9613 job8256989 on NVIDIA A10080GB PCIe/scc-212,last saved1124/2000(56.2%),checkpoint file exists. Mean19.628811s/attempt implies~4.8h training left before checkpoint/evaluation;last saved count may lag. Both9623 runs remain pending;7 successor jobs dependency-held,no failure observed.
- **Records / next:** Timestamped sanitized status/accounting snapshot,queue/per-job GPU/host/start/end/runtimes and JOB_LOG updated. No local numerical/model work or protected data. Check after5–6h or email notification;dependency chain advances automatically. No repair/resubmission,push or merge.

## 2026-10-25 03:52 UTC — E12 first GAD nearing training completion

- **Scope / branch:** E12-pixart-student-baselines after8ed3adb,user status request. One live scheduler snapshot and existing timing/outcome/checkpoint JSON only;no logs,model calls,weights,tests or scheduler mutations.
- **Actual state:** {'completed': 7, 'running': 1, 'waiting_for_dependencies': 11}. TDM9601 remains completed2000 attempts with saved evaluation. GAD9601 job8256985 on L40S,last saved1863/2000(93.2%),checkpoint target file present. Mean26.718496s/attempt implies~1.0h remaining training BEFORE checkpoint/evaluation overhead;last saved step can lag. No failure observed,no new completed job/accounting update needed.
- **Files / next:** Timestamped sanitized status snapshot,queue/per-job last-check metadata and JOB_LOG updated. Completed GPU/start/end/runtime records retained. Dependency chain will advance through8256986 then TDM9613 automatically. Check after1–2h or completion email;no automatic resubmission,push or merge. Earlier scientific gates unchanged.

## 2026-10-24 15:28 UTC — E12 first TDM finished; first GAD running with checkpoint

- **Scope / branch:** E12-pixart-student-baselines after12ea6dd,user requests status. Read-only scheduler/accounting and saved JSON inspection;no models,sampling,evaluation,tests or scheduler changes.
- **Actual status:** {'completed': 7, 'running': 1, 'waiting_for_dependencies': 11}. TDM9601 jobs8256983/84 completed scheduler failed0/exit0;training2000 attempted iterations,1997 student and2000 fake applied updates,final checkpoint pointer and completed evaluation report saved. No all-seed quality/superiority claim from this single seed. Earlier preparation/teacher/viewer remain completed.
- **Running:** GAD9601 job8256985 on L40S/scc-501,last saved203/2000 attempts. Actual-device resume preflight passed;checkpoint pointer and target file exist(no large checkpoint loaded/rehash locally). Measured mean26.461907s/attempt implies~13.2training hours left before checkpoint/evaluation;saved progress may lag.11 successors held normally;no failed job observed.
- **Records / next:** Saved timestamped sanitized accounting/progress snapshot,queue/per-job records and JOB_LOG with authoritative scheduler allocation times,runtimes,GPU and exit codes. Existing student report retained;no new metric calculation/model calls. Commit without push;check again in4–6h or at email notification. No auto-resubmission,protected data,dependencies or merge.

## 2026-10-23 20:11 UTC — E12 first student running; teacher controls completed

- **Scope / branch:** E12-pixart-student-baselines afterb5bc959,user requests status. Read-only scheduler/accounting and saved JSON inspection,no model calls,new sampling/evaluation/jobs or scheduler mutations.
- **Actual status:** {'completed': 5, 'running': 1, 'waiting_for_dependencies': 13}. Finished8256978/79 preparation,8256980/81 controls,8256982 viewer all scheduler failed0/exit0. Teacher report completed,960teacher+15demo images saved. First TDM9601 job8256983 running on L40S/scc-502;13 successors dependency-held,no GAD student started.
- **Actual GPU preflight:** Continuous-vs-interrupted5 attempts passed atol1e-4/rtol1e-3,610856096parameters/model,2CPUthreads/interop1; peak allocated GPU~24GB fits L40S. Formal worker statusrunning; first125-attempt checkpoint pointer absent at observation,so no fabricated progress count. Five-step timings estimate12.9–16.0h/2000attempts BEFORE checkpoint/evaluation and substantial setup; not a precise ETA. Whole-study98.53GPU-h remains planning-only.
- **Records / limits:** Saved sanitized snapshot/accounting,queue/per-job state and JOB_LOG with scheduler start/end/runtime,GPU and exits. Use scheduler durations; application start timestamps occur after setup. Earlier batch accounting syntax attempts were rejected,then supported -o owner/full-date query succeeded; no job state changed. No tests/smokes/numerical libraries or protected archives read. Next check after several hours or end email; no automatic resubmission,push or merge.

## 2026-10-23 05:40 UTC — E12 corrected replacement queue released

- **Branch / registration:** E12-pixart-student-baselines after1f7ee18; immutable scientific sourcede8493e,metric preregistration8d54d84. User-approved submission complete. qrls returned success for exactly8256978–8256996; no other user/desktop jobs touched.
- **Live verification:** One immediate qstat XML snapshot: {'qw': 1, 'hqw': 18}. At most one running allocation; all other experiment jobs remain ordered by declared dependencies. release.json and timestamped status snapshot preserve evidence; queue/per-job records and JOB_LOG updated. End/GPU/runtime remain pending until actual records exist. No background log monitoring or local numerical verification after release.
- **Protocol / estimate:** IoU>=0.30 and center placement with retained0.50,actual detector records,teacher-reference torchvision-feature FID/KID. Frozen quality gates and E1–E11 outcomes unchanged. GPU8cores*8G64GiB,48h,2numericworkers; serial GPU/CPU allocations,46h45m shutdown,125-attempt atomic checkpoints and bounded validated continuation; emailabe dbeeby@bu.edu. Expected98.53GPU-hours(~4.1serialdays),queue/CPU time extra; actual CUDA fit/resume/throughput remain gated at runtime.
- **Next:** Wait for begin email or requested status check; inspect saved outcomes only when asked. No auto-resubmission,protected archives,deps,push or merge. Source/metadata committed; full237test suite+2extra recovery checks and CPU smoke already verified before release.

## 2026-10-23 05:39 UTC — E12 corrected replacements submitted held and audited

- **Scope / branch:** E12-pixart-student-baselines,verified scientific executionde8493e1d017a7b43a354261da467f5e64a89df1 in clean immutable .worktrees/E12-execution-de8493e. User explicitly directs submit after approved metric changes. Original canceled19 records/queue/release preserved; attempt2 archive prevents stale-release confusion.
- **Actual IDs:** preparation8256978/8256979; controls8256980/8256981; teacher viewer8256982; TDM heads8256983/8256987/8256991 and GAD heads8256985/8256989/8256993 with paired continuation IDs; report8256995,final viewer8256996. All19 qsub calls accepted,all19 still hqw under registration hold,no job started.
- **Verified resources:** Every live qstat request exactly matches registry: GPU8cores,8G/core=64GiB,one>=48GB GPU,172800s; CPU2cores/16GiB/3600s. All scientific and serial ordering dependencies match; presentation barrier excluded from model-outcome inputs. Correct GRMD_REPO/HF_HOME/seed/arm/resume env,script hashes,projectcs505am,emailabe dbeeby@bu.edu. No overlapping allocation allowed. replacement-audit.json,queue/per-job records and JOB_LOG updated; release.json explicitly marks attempt2 held,old release archived.
- **Next / limits:** Commit registration/audit,then qrls only these19 IDs and verify once. Local tests/smokes already complete and will not overlap8core execution. Expected98.53GPU-h(~4.1serialdays) plus wait/CPU stages; actualGPU/start/end/runtime pending. Formal CUDA memory/8bit resume remain preflight gates. No protected archives,deps,push or merge; sidechat-md untouched.

## 2026-10-23 05:37 UTC — E12 approved metrics verified before replacement

- **Scope / branch:** E12-pixart-student-baselines after8d54d84. Approved relaxed placement and teacher-reference FID/KID implemented without earlier evaluator/source changes. User submission authorization persists.
- **Implementation:** New metrics.py detector recorder wraps exactly the existing postprocess return,no extra forward; saves real boxes/scores/labels,target label. Reports0.30 IoU and inclusive center placement,mean max IoU,original0.50 csr,Wilson intervals; failures count0,uncomputed scores null. FP64 low-rank covariance Frechet on frozen features,raw KID and existing excess; all labeled teacher-reference/torchvision,not canonical real-image FID. New score adapter normalizes frozen int0/1 CSR to bool,avoiding pre-existing E12 boundary rejection. Teacher/student evaluation and per-seed/aggregate reports wired; fixed quality gates unchanged.
- **Verification:** Initial five metric regressions RED missing APIs/fields→GREEN16 focused tests. Fresh review found no Critical/Important defect; its helper missing-score note was strengthened to registered null semantics: regression RED0.0!=None→GREEN. Full supported suite237 passed105.870s; additional2 failure-injected submission tests pass(partial retry without duplicate IDs,release archive/conflict preservation). Tiny .venv-t2i CPU smoke4attempts/10images/resume/cache passes,no real models/data. Sequential2core/interop1; Ruff format/default/annotations,shell and diff checks pass. Full type checker unavailable,no dependencies. All3 actual scripts SCC qsub -w v suitable; project quota13000GB,used6930.67GB supports reserve.182 earlier files byte-identical to registration8d54d84.
- **Files / next:** metrics/controls/evaluate/protocol,metric and submission-recovery tests,spec/config/README/amendment/plan,metric-verification.json; ignored logs/smoke summary copied under results/E12-verification. Commit clean source,create immutable checkout with existing runtime symlinks,then submit19 replacements held. Archive canceled attempt1,write fresh held release marker,audit every live request/dependency/email,commit JOB_LOG and metadata,then release only recorded IDs. No local numerical verification after8core allocation starts; no push or merge. CUDA memory/resume/throughput remain real-device gates.

## 2026-10-23 05:27 UTC — E12 approved metric amendment registered

- **Scope / authority:** E12-pixart-student-baselines afterf34142e. User explicitly approves IoU>=0.30,object-center placement,FID+existing KID and retained IoU>=0.50; instructs implement then submit and update job log. No new scheduler approval needed.
- **Registration:** New E12-only detector-output recorder; exact saved confidence>=0.30 boxes/scores/labels,target label. Separate relaxed IoU and center rates plus continuous max IoU; original csr still frozen0.50. All failures retained,Wilson intervals,per-seed/sample mean-std. No retroactive E10/E11 outcome change.
- **Distribution scope:** Reuse frozen torchvision Inception features and existing independent-noise teacher reference. FP64 low-rank Frechet distance labeled fid_teacher_reference,raw KID plus calibrated excess. Descriptive teacher-relative quality,not standard real-image FID or individual-image realism proof; no new reference dataset/model/dependency. Original quality gates/training/splits unchanged.
- **Next:** Tests-first implementation and full sequential2core verification/fresh review; then new clean immutable checkout,held19-slot replacement,live resource/dependency audit,metadata commit and release. No models or new jobs run yet; old attempt remains canceled.

## 2026-10-23 05:19 UTC — E12 scheduling repair verified; metric clarification pending

- **Scope / branch:** E12-pixart-student-baselines after863f631. User authorizes correct→verify→resubmit,then steers to relaxed placement metrics and FID plus an unnamed second realism measure before running. Required metric/reference clarification pending; no new jobs submitted.
- **Changes:** GPU8cores*8G=64GiB/48h,CPU2cores/16GiB/1h; all19 allocations serialized,scientific predecessors kept separate from CPU ordering barriers. Numeric parent/worker guards2cores; entry validation and provenance updated,deadline168300s(46h45m). Explicit new-attempt archives canceled queue/release only after oldIDs absent; preserves original jobs and idempotent registered retries. Regenerated budget records768GPU-h queued ceiling and unchanged98.53GPU-h estimate(~4.1serialdays before waits).
- **Verification:** Regression RED1failure4errors→GREEN6tests. Full supported suite231 passed113.222s; tiny .venv-t2i CPU fixture passes4iterations,10fixtureimages,resume/cache idempotency,no real models/data. Sequential2core affinity/BLAS,interop1. Ruff format/default/annotations(excluding pre-existing dynamic-Any ANN401),shell syntax and diff checks pass. Full type checker unavailable; no dependencies. All3 actual SCC scripts qsub -w v report found suitable queue(s),no submission; enabled L40S/H200 matches captured in scheduling-verification.json. Independent read-only review found no Critical/Important defects; documented minor coverage/provenance gaps in ledger. Earlier preregistration entry incorrectly called initial baseline pass: it imported after config amendment and failed old config guard; fresh full suite now verifies the repair.
- **Files / limits:** E12 protocol/queue/run/train/runtime,active GPU script,tests,README/planning generator/budget,scheduling-verification.json and metric-amendment-pending.md. No earlier executable sources,evaluators,splits,upstream or immutable c21fb8a checkout changed. Original jobs remain canceled; sidechat-md preserved. CUDA fit/resume/throughput remain unverified.
- **Next:** Settle exact placement/realism requirements and reference distribution; register/test metric amendment before replacement checkout/submission. Existing teacher-relative KID/torchvision features must not be mislabeled standard real-image FID. Authorization for eventual corrected submission persists; no new scheduler approval needed. No push or merge of incomplete E12.

## 2026-10-23 05:15 UTC — E12 scheduling amendment registered before replacement

- **Scope / authority:** Continue E12-pixart-student-baselines afteraf364e5; user requests correction,verification,then replacement submission. Explicitly use available general GPUs rather than32G/core-only disabled queues.
- **Registered amendment:** GPU8cores*8G=64GiB,one>=48GB GPU,48h; CPU2cores/16GiB/1h. Serialize every GPU/CPU allocation; numeric workers remain2cores. Separate scheduling barriers from scientific dependencies; soft stop46h45m(168300s),125-attempt checkpoints and finite continuation retained. Frozen scientific settings/data/gates unchanged.
- **Files / budget:** E12 spec/config and bounded implementation plan registered. Sixteen GPU slots now768h worst-case ceiling; expected empirical total remains98.53GPU-h(~4.1days serial excluding waits). Archive canceled attempt and preserve old job IDs. SCC supports48h on verified general L40S/H200; live exact eligibility still to recheck before submit.
- **Verification / next:** Existing queue test passes before changes under2core guard. Implement regression tests first,full supported checks/tiny CPU smoke and fresh review,then held replacements from clean immutable source. No model runs/submission yet; no deps/push or unrelated changes.

## 2026-10-23 05:08 UTC — E12 pending queue canceled at user request

- **Scope / branch:** E12-pixart-student-baselines after8837fd0. User explicitly requests canceling jobs after incompatible-memory diagnosis and notes48h walltime. Canceled exactly19 registered E12 jobs,successors first; three unrelated desktop sessions preserved.
- **Evidence / files:** qdel exit0 confirms all19 deleted; fresh qstat XML confirms all19 absent. All were qw/hqw before cancellation,so execution runtime0s,no GPU allocated,no scientific outputs lost. cancellation.json preserves sanitized before/deletion/after evidence; queue/per-job records and JOB_LOG updated. End times are cancellation-confirmation observations,not training completion timestamps. Historical submission/resource records retained.
- **Walltime / next:** qconf verifies h_rt48:00:00 on general L40S and H200 queues; earlier12h was our requested ceiling. No replacement submitted. Prepare a registered scheduling amendment preserving64GiB on eligible hosts and respecting eight total allocated batch cores; longer walltime alone does not fix32G/core mismatch. Longer job slots also require updating10h45m graceful-stop configuration and finite continuation plan deliberately.
- **Verification / limits:** Two-core-capped sequential metadata audit; all19 absent,JSON consistency and diff checks pass. No application code changed/tests rerun,no models/protected archives/dependencies/push. Existing E12 source/runtime preflight questions remain open; sidechat-md untouched.

## 2026-10-23 05:04 UTC — E12 scheduling eligibility blocker confirmed

- **Scope / branch:** E12-pixart-student-baselines after e73f2a0; user requests a complete scheduling check. Read-only SCC queries plus persistent diagnosis/status records; no scheduler or scientific source changes. Existing sidechat-md untouched.
- **Finding:** GPU jobs request mem_per_core=32G, a non-consumable minimum host attribute. This excludes general L40S/A100 (8G/core) and inspected H200 nodes (16/24G/core). Exact user-accessible 48G-GPU/32G-core/12h matching queues are cds-gpu-pub@scc-711, iris-gpu-pub@scc-303 and ivcbuyin-pub@scc-b01; all three disabled. Earlier status/availability reports missed this check. This is a verified eligibility blocker, not merely a GPU shortage.
- **Audit / files:** All19 live dependency lists and registered script hashes match. Two heads qw,17 successors hqw; no execution started. Project/email/resources correct as registered; general L40S/H200 48h ceiling accommodates12h. Immutable c21fb8a checkout clean, runtime paths present, shared free storage6169GiB; project storage quota unverified. Saved sanitized status JSON and scheduling-diagnosis.md; queue/per-job metadata and JOB_LOG refreshed.
- **Verification:** Sequential two-core-capped Python audit validates live IDs/dependencies/script hashes and XML queue states; JSON and git diff checks pass. No application code changed, so model/test suite not rerun. No logs monitored, model calls, protected data, dependencies or job mutations.
- **Next:** Amend scheduling explicitly before queue repair. Preserve64GiB via8cores*8G with serialized GPU/CPU allocations, or4cores*16G with narrower eligible GPUs and concurrency controls; retaining2cores*8G would reduce memory to16GiB and requires fit evidence. Do not silently shrink memory or exceed eight allocated batch cores. Actual CUDA fit/resume/throughput remain pending. No push or merge of incomplete E12.

## 2026-10-22 15:39 UTC — E12 status: prerequisites still awaiting allocation

- **Scope / branch:** E12-pixart-student-baselines after9387d83; status collection and persistent job-log update only. Unrelated untracked sidechat-md preserved.
- **Actual queue:** all19 recorded IDs still pending: preparation8238963 and teacher controls8238965 qw;17 dependent slots hqw. No r/Eqw state or completed E12 allocation observed; no application output root exists yet. Approximately14.9h since submission. Detailed scheduling-reason collection is disabled,so the exact allocation blocker is unknown.
- **Resources / accounting:** verified requests for prerequisite heads:one>=48GB GPU,two cores,32GiB/core(64GiB),12h,begin/end/abort email. Actual GPU,start/end/runtime remain null because jobs have not begun. Original98.5GPU-h whole-study estimate excludes queue wait.
- **Files / verification:** saved timestamped status snapshot20261022T153929Z.json,updated queue/per-job states and JOB_LOG.md. qstat IDs/states cross-checked against all19 registered jobs; JSON/diff checks only. No tests/models,training,sampling,evaluation,job submission,resource changes,log monitoring or protected data reads.
- **Next:** wait for begin email or request a later status check. Teacher examples depend on controls starting; student jobs await completed preparation/control prerequisites. No automatic resubmission or scheduler changes.

## 2026-10-22 05:31 UTC — E12 presentation groups placement-versus-usefulness discussion cases

- **Scope / branch:** Continue E12-pixart-student-baselines afterfa44da3; user supplies three selected discussion cases and exact questions/shared note. Presentation-only; frozen placement rule,scientific conclusions and gates unchanged.
- **Slide:** Added When placement scores disagree with visual usefulness as one slide after teacher evidence. Parking meter64495: scalar PASS,learned FAIL; sandwich567825: unguided FAIL,learned FAIL,oracle PASS; keyboard561366: learned FAIL,oracle PASS. All labels read from saved scored JSON,all seven PNGs byte-identical to saved files,and rectangles read from matching saved development records. No detector boxes or exact IoUs reconstructed. Three questions and shared note preserved; galleries/provenance distinguish these user-selected examples from representative results. Eight-slide navigation and documentation updated.
- **Verification / files:** New discussion loader rejects unrecorded/invalid scores and mismatched prompt/target metadata; regression observed RED missing API then GREEN.14 viewer tests pass0.099s under2-core guard. Ruff format/default/annotations and diff checks pass. Actual-file audit verifies seven labels,full development records,paired noise,512px PNG dimensions,unchanged image bytes,170 source hashes,28 embedded PNG payloads,exact shared note and ZIP integrity. Final two-core Firefox preview shows all three groups and note together. Changed builder/template,viewer tests,explanatory doc and small provenance manifest; runtime HTML/ZIP/preview stay ignored.
- **Next / limits:** Commit without push and deliver the slide. These cases are explicitly selected for discussion,not a performance summary or a metric change. No models,training,sampling,evaluation,scheduler queries,job submission,protected archives or dependencies. Frozen execution checkout remains unchanged.

## 2026-10-22 05:11 UTC — E12 presentation explains E11 response addition at449

- **Scope / branch:** Continue E12-pixart-student-baselines after60e50d4; user requests a saved-output-only explanation within Existing completed evidence. No experiment,model,configuration,job or result-label change.
- **Presentation:** Added an accessible two-path SVG directly above completed E11 image cards. Original prompt stays unchanged; true teacher state x674 and first computed box nudge enter the trained response network. It predicts the full five-nudge policy's endpoint change. Base teacher continues unguided674→449; a prominent plus/add-at449 marker precedes remaining teacher sampling and VAE decoding. Explicitly distinguishes latent change from complete image,network-input perturbation from base-path guidance,and current teacher examples from the future student. Existing prompts and result labels preserved.
- **Files / verification:** Updated template,explanatory doc and committed provenance manifest; offline HTML/ZIP/preview rebuilt.13 existing viewer tests pass0.359s under sequential2-core guard.155 source hashes,original prompts against pair_collection.row,unchanged card result labels,diagram placement/required distinctions and ZIP integrity pass; final two-core Firefox diagram/cards inspected. SVG/text-only change needs no new numerical test or full scientific-suite rerun.
- **Next / limits:** Commit without push and deliver updated presentation. No models,sampling,training,evaluation,submission,scheduler query,protected archives or dependency changes. Existing E11 negative outcome and all scientific gates remain unchanged.

## 2026-10-22 05:01 UTC — E12 presentation adds cats, card nudges and model architectures

- **Scope / branch:** Continue E12-pixart-student-baselines after8dc5b02; user requests saved cat/other images, nudge explanations on cards, teacher/student architecture diagrams and light presentation organization while retaining the current design. Presentation-only continuation; no scientific source/config/split/gate change or new work-unit branch.
- **Change:** Seven-section presentation with Back/Next, arrow-key navigation, shareable section hashes and Read all. Completed E10 cat-under-a-bench pair visible; first3 E11 comparisons visible together, with additional E10 couch/refrigerator-cat pairs retained in file order. Every card names no box nudge, actual saved gradient times/category/rectangle objective, or a single endpoint correction; pending/failed/planned states remain explicit. Cat/carrot-scene E11 target correctly says carrot,not cat. Teacher/student diagrams show T5,latent/time,PixArt DiT,sampling and VAE; same transformer parameter count comes from registered E12 config. Training-only teacher/fake-score models and planned response module are distinguished from inference.
- **Files:** explainer.html,make_explainer.py,small provenance manifest,docs/research/pixart-input-output.md and viewer tests. Existing colors/cards/narrative preserved. Offline HTML/ZIP/previews rebuilt in ignored results/E11-explainer. Frozen GPU execution checkout remains unchanged.
- **Verification:** New caption/gallery/architecture/presentation regressions observed RED then GREEN; caption ablations also reject incorrect five-nudge descriptions.13 viewer tests pass0.296s under sequential2-core guard; Ruff format/default/annotations pass.155 source hashes,21 embedded PNGs and ZIP integrity validate. Two-core Firefox architecture/cards reviewed; explicit browser assertions and visible check verify Next,ArrowRight,Read all and Present. No pretrained calls,sampling,training,evaluation,new jobs,protected archives or dependencies; full scientific suite not repeated for presentation-only edits.
- **Next / limitations:** Commit this incremental presentation update without push; open HTML or ZIP for the professor. New E12 outputs stay pending unless already saved; example figures are not evidence of aggregate success. Scientific runs and original E11 negative gate remain unchanged.

## 2026-10-22 00:56 UTC — E12 released and queued; presentation setup complete

- **Unit / branch / commits:** E12-pixart-student-baselines; executionc21fb8a,queue registration2f13580,presentation692c8ff. E11 closure is merged locally into main; E12 remains on its committed branch while scientific runs are pending. No push performed.
- **Actual release:** qrls succeeded for the exact19 recorded IDs at 2026-10-22T00:56:18.061107+00:00. One qstat verifies preparation8238963 and teacher8238965 in qw; successors hqw on declared dependencies,not remaining registration holds. release.json stores scheduler evidence and both execution/presentation commits. JOB_LOG and per-job records updated. No training completion or GPU hardware invented.
- **Verification / boundaries:** Verified source stays clean in detached shared checkout; all scientific code/gates unchanged since218-test/CPU-smoke/fresh-review evidence. Viewer tests9 pass and hashes/ZIP/browser diagrams verified. Rebuild presentation from queued saved records; no model calls,confirmation/test reads or monitoring loop. CPU renderer jobs refresh after teacher/final outputs.
- **Next / expected time:** Wait for begin email; teacher controls precede student results. Measured whole-study floor51.73GPU-h plus explicit margin/overhead gives98.5GPU-h budget across two lanes. Device fit/determinism/8-bit resume remain preflight gates; any failure is recorded and stops its dependent work. Check status on request and update actual start/end/GPU/runtime plus saved outputs; keep confirmation and ours-equipped transfer closed.

## 2026-10-22 00:55 UTC — E12 narrative presentation verified before queue release

- **Unit / branch:** E12-pixart-student-baselines after queue registration2f13580. Actual19 jobs remain under temporary registration holds; no GPU run was released during HTML edits. Execution remains immutable c21fb8a.
- **Presentation:** Replaced navigation tabs with ordered method→GAD→teacher neutral/prompted/prompted+box→fresh students→five-nudge computation→planned student-state correction. Added native SVG diagrams, equal comparison cards, exact prompts/paired noise, saved job IDs and explicit pending/failed/planned labels. Existing E11 figures retain actual captions and failed aggregate outcome; no random/released student substitution, unseen-state novelty or acceleration claim. New traces become shared-scale applied-latent RMS maps only when real arrays exist.
- **Files / evidence:** Updated explainer builder/template, small committed provenance manifest, docs/research/pixart-input-output.md and tests. Portable HTML/ZIP remain ignored in results/E11-explainer. New flow test observed RED before template implementation, then9 focused tests pass0.051s under2cores, including seed/script safety, protected-path/pointer/hash rejection, pending exact prompts and saved-trace integrity. Ruff format/default/annotations pass;110 source hashes,15 embedded PNGs and ZIP integrity validate. Main comparison and lower diagrams inspected in two-core Firefox. One preview attempt used a nonexistent profile and timed out; corrected existing-profile render passes. No model calls or scientific code changes.
- **Limits / next:** All new E12 model outputs pending. Page reads saved records, never polls scheduler; scheduled CPU refreshes occur after teacher/final jobs. Commit presentation,release only recorded19 holds,verify queue once,refresh queued status/manifest and commit handoff. E11 confirmation and response-equipped student remain blocked; no protected archives read,no dependencies or push.

## 2026-10-22 00:47 UTC — E12 finite jobs submitted under registration holds

- **Branch / execution:** E12-pixart-student-baselines, verified immutable c21fb8a shared checkout. All19 qsub calls returned actual IDs; no duplicate E11 job. User desktop was the only queued job before submission. Exact IDs/dependencies/submit times/scripts/resources and address in E12/queue.json and jobs/*.json; JOB_LOG.md updated.
- **IDs:** Preparation8238963/8238964; teacher8238965/8238966; teacher presentation8238967; student heads8238968,8238970,8238972,8238975,8238977,8238979 with paired continuation slots; final report8238981,presentation8238982. All held intentionally, no training started by this submission.
- **Verification / limits:** Source checkout clean with symlinked existing runtime paths. qsub accepted2cores and12h/GPU or1h/CPU resources,begin/end/abort email. Actual GPU,start/end/runtime pending. No protected data/model calls locally,no push.
- **Next:** Rewrite and verify narrative HTML with pending-job labels,commit it,then release only these19 recorded holds and verify queue once. Expected total98.5GPU-h,not an overnight completion promise.

## 2026-10-22 00:46 UTC — E12 fresh students and finite queue verified

- **Unit / branch:** E12-pixart-student-baselines; preregistration7fd5f96, core9013255. Fresh independent TDM/GAD initialize original pretrained PixArt, never random/released GAD weights; compatible adaptation deferred. User authorizes finite queue without another approval and commits without pushing.
- **Implementation:** New control/evaluation/orchestration/queue adapters and three SCC scripts. Paired original/spatial × box factorial, separate fixed first3 left-layout demos, actual five-nudge traces; six fresh2000-attempt students, two2-core GPU lanes, atomic recovery and actual-device split-resume preflight. Disk SQLite cache, full checkpoint/source/input hashes, explicit failed/missing seeds, setup/retrieval/denoise/decode/evaluator timing and paired differences. Frozen earlier sources byte-identical to main.
- **Review / verification:** Fresh read-only review found four Important issues, all addressed: evaluation graceful boundaries, aggregate artifact readiness, transitive source/calibration fingerprints, timing/paired reports. Initial regression RED3failures2errors, then GREEN;21 focused tests pass. Full supported suite218 passed106.363s; .venv-t2i tiny CPU smoke passes10 fixture images/four attempts/resume/cache reuse. Sequential2-core affinity/BLAS/inter-op1. Ruff format/default/annotations and shell syntax pass; full type checker unavailable, no dependencies added. verification.json records evidence and frozen digests.
- **Budget / limits:** Generated M2 accounting budget about98.5GPU-h including margin; finite16GPU slots*12h plus3CPU jobs, max2 concurrentGPU jobs,2CPU each. Actual48GB fit,CUDA/8-bit resume and throughput remain preflight questions; no batch/precision fallback. E11 remains closed-negative, confirmation/test unopened and response-equipped integration blocked.
- **Next:** Commit verified source, create immutable detached shared checkout, submit19 slots initially held, record actual IDs/JOB_LOG. Then rewrite narrative offline HTML, commit and release recorded holds; no push or background monitoring.

## 2026-10-22 00:20 UTC — E12 conditioning and restartable student adapters implemented

- **Unit / branch:** E12-pixart-student-baselines; preregistration7fd5f96. Implementing reviewed plan task3; no new jobs/models run.
- **Changes:** New isolated student/protocol,conditioning,runtime,prepare,train modules. Deterministic spatial prompt/order/step seeds; hash-verified transactional disk embeddings; inactive-pointer alternating full recovery for both models/optimizers/scaler/RNG/cursor; finite worker/preflight wrappers reuse pinned M2 upstream instrumentation. No E1–E11 executable or upstream modifications.
- **Verification:** Five initial boundary fixtures observed RED missing modules then GREEN. Six focused tests now pass2.181s under2-core cap,including exact continuous-vs-interrupted two-optimizer CPU training; same-parity checkpoint publication,corruption/mismatch,cache read-only/incomplete/hash and dependency failures covered. Ruff format/lint/ANN checks pass. Full suite and actual CUDA/8-bit/scaler resume remain pending task5; CPU fixture does not prove them.
- **Next:** Implement paired teacher controls/student evaluation,finite job orchestrator and tiny end-to-end CPU smoke; full checks/fresh review before submission. No scientific stage/gate change; E11 confirmation/response-equipped student remain blocked.

## 2026-10-22 00:10 UTC — E12 independent student controls preregistered

- **Allocation / branch:** Next E12-pixart-student-baselines from clean locally merged E11 main. User goal explicitly authorizes setup/finite GPU queueing without another approval; commits only,no push required. E11 closure84d72b7 merged into main; identical tree verified,197 tests passed before merge. Merge 603800f9467cbab77dba4c4daebce53602c5f224.
- **Protocol:** spec.md fixes fresh full-parameter TDM±GAD,three seeds,2000 attempted updates,batch64,original PixArt initialization,pinned loss/optimizer/precision and fixed final-checkpoint evaluation; independent teacher2x2 original/spatial-caption × no-box/five-nudge factorial. Training-only128000 fixed COCO captions;64 dev prompts and existing frozen evaluators. No confirmation/test or response-equipped student advancement.
- **Engineering / budget:** Disk-bounded hash-verified SQLite conditioning,validated two-model/two-optimizer/scaler/RNG recovery every125 iterations,graceful12h continuation; two2-core GPU dependency lanes. Budget generated from actual M2 measurements,not paper estimates; about51.73GPU-h compute floor plus explicit1.75 hardware/IO margin and8h preparation/evaluation allowance.500GiB disk reserve; actual48GB fit/throughput remain unverified.
- **Verification / next:** Design reviewed read-only; spec/config/budget JSON and diff checks before registration. Commit this spec before implementation/GPU runs; then tests-first new adapters and full sequential2-core verification. No new jobs or pretrained calls yet; implementation/queue/presentation tasks remain open in the plan.

## 2026-10-22 00:08 UTC — E11 closed-negative; fresh-baseline plan recorded

- **Unit / branch:** E11-pixart-window-response after4a04920. User goal authorizes autonomous GPU setup, fresh distillation and narrative presentation, no push required. Superpowers planning/execution/TDD/verification skills installed and read; design/implementation plan in docs/superpowers. Fresh builder review incorporated before new experiment implementation.
- **Actual evidence:** Job8213632 scheduler failed0/exit0,2026-10-20T19:07:02Z→19:52:58Z,2756s (0.765556GPU-h),one L40S,scc-511. All development completed but scientific development_response_failed. summarize.py generates all mean/sample-std and individual gate results from saved report; learned improves MSE but loses CSR to scalar and misses0.30. No confirmation/official tests opened; no causal diagnosis or rerun.
- **Files / scope:** Generated summary.json/.md,job record/JOB_LOG actuals,README,proposal/roadmap pointers and decision0003. Explicit limited stage-order exception permits independent fresh TDM±GAD and prompt controls while response transfer remains blocked. No earlier executable source changed. Baseline plan predicts at least51.73GPU-h for six2000-iteration students from measured M2 timing,plus preparation/checkpoint/evaluation; no old paper estimate substituted.
- **Verification:** New summary regression observed RED missing module,then GREEN; Ruff format/lint/annotation checks pass. Full supported suite197 passed117.231s,sequential2-core affinity/BLAS/inter-op1; expected confirmation CLI rejection appears in test log,not a test failure. Full type checker remains unavailable; no dependency added. No pretrained calls or new jobs in this closure. Live SCC queue contained only user's desktop; accounting collected outside sandbox with explicit current authorization.
- **Next:** Commit/merge E11 locally,verify identical tree,then allocate/register E12 before implementation. Keep new GPU jobs in finite dependencies with actual predecessor checks,validated restart and <=2 concurrent2-core jobs. Rewrite HTML after queueing; report student coming rather than invent success.

## 2026-10-21 23:54 UTC — E11 viewer distinguishes proposed prompt control and fast student

- **Scope / branch:** Continue E11 documentation afterc3724ce; user requests the prompt-only/rectangle comparison and asks about student training. No runs or new scientific claims.
- **Change:** Added a collapsed proposed-comparison panel using the identical rewritten sandwich prompt and paired-noise requirement in both arms, with/without the rectangle. Explicitly no outputs exist for this prompt; existing saved outputs retain original captions. Clarified E11 trains only the response network. A compatible fast student may be trained/adapted or reused, conditional on response confirmation and approximate-state/transfer gates in decision0002.
- **Verification / limits:** HTML parses; proposed/not-generated labels and all162 source hashes/output SHA validate; ZIP rebuilt; diff check passes. Presentation text only; generator/model paths unchanged, prior six-test/static/browser checks not redundantly repeated. No scheduler, aggregate results, protected archives, model calls, training or submission.
- **Next:** Deliver viewer and student-stage clarification. A formal rewritten-prompt baseline or fast-student experiment needs preregistration and its gated authorization; neither was started.

## 2026-10-21 23:52 UTC — E11 viewer exposes saved per-nudge diagnostics

- **Scope / branch:** Continue E11 documentation after9d93574. User asks to see each nudge and its practical purpose, then asks why prompting alone would not work. No models, training, sampling, new evaluation, jobs, scheduler or protected-data reads.
- **Change:** Optional collapsed See each nudge table reads each displayed oracle JSON's five intervention records directly: diffusion time, computed pre-rounding update RMS, before/after attention and whether the perturbation enters ours. E11 uses pair_collection.interventions; E10 uses interventions. No reconstructed intermediate RGB images, invented spatial vectors, pixel-shift interpretation or separate per-step response prediction. GAD tab hides this section because no box guidance was applied there.
- **Evidence / limitations:** Six existing focused tests pass under sequential two-core guard; all30 displayed intervention records match the five registered times and source/output hashes validate. Two-core Firefox render of expanded table visually inspected; git diff check passes. Only HTML/docs/generated provenance changed; prior Python static checks unchanged. Prompt-only spatial control may work and is not represented by a rewritten-spatial-prompt baseline in E11; documentation records this limit and the intended advertisement-layout use case without asserting practical speedup.
- **Next:** Deliver updated offline viewer/ZIP; any full nudge-tensor or decoded-frame visualization requires a separately authorized run. E11 aggregate outcome and job status remain unchecked; no merge of unfinished E11.

## 2026-10-21 21:52 UTC — E11 viewer simplified into matched comparison flow

- **Scope / branch:** User requests minimal presentation and equal comparisons; continue documentation within E11-pixart-window-response after93b93d2. No experiment change, model call, scheduler query, protected data access or job submission.
- **Presentation:** Default view is shared prompt/noise and layout objective followed by equal-size unguided/oracle/learned columns, each with input, output and intervention flow. Cat tab shows the actual unchanged “A black cat laying in the sun under a bench” caption and separate target-box objective. Removed repeated definitions, timeline, latent previews, scores and control cards; technical records/sources are collapsed. Parallel GAD/ours descriptions explain training and usage without suggesting a matched guided benchmark. GAD ordinary samples remain a separate reference tab because guided pairs do not exist.
- **Files / verification:** Updated HTML template, saved-output builder, explanatory doc and generated provenance manifest; removed unused latent rendering from builder (no model execution paths changed). Ruff format/lint/annotation checks and six focused tests pass under sequential two-core cap. Source/output hashes validate:162 source records,27 embedded PNG payloads,3 fixed examples per group. All three tabs render successfully in sequential two-core Firefox checks; E11/cat screenshots visually inspected. Rebuilt ignored HTML/ZIP/previews. Full model suite/type checker not repeated for presentation-only edits; no merge of unfinished E11.
- **Next:** Deliver updated viewer and explicit same-prompt explanation. A guided GAD-versus-ours result requires a separately specified, authorized comparison; current page claims neither matched guidance performance nor speedup. Job status and aggregate E11 results remain unchecked.

## 2026-10-21 21:40 UTC — E11 saved-output PixArt explainer prepared

- **Scope / branch:** Documentation within unfinished E11-pixart-window-response, requested before any job-status check. No new experiment, scheduler query, model call, sampling, evaluation, confirmation or test-archive access.
- **Artifact:** Offline `results/E11-explainer/pixart-explainer.html` and ZIP embed actual prompts, recorded noise identities, target boxes and saved images. Three tabs use the first three fixed indices each from E10 selection, E11 development and M2 released-GAD samples without quality/success filtering. Optional E11 latent channel previews use saved arrays; no invented initial-noise picture. Large payloads stay ignored; committed explainer-manifest.json records 168 source hashes and the output hash, source75982d0 and dirty utility-build state.
- **Clarifications:** Unguided means no extra layout nudges, with text conditioning retained. Oracle is the same frozen teacher with five nudges among twenty evaluations. E11 predicts the window response from true x674 and its first delta; it is not yet a complete accelerated student. M2 GAD samples use the authors' released four-step checkpoint and no layout nudges; no GAD layout-pair result is claimed. Job8213632 is identified as the latest submission, without a current status or aggregate outcome claim.
- **Files / verification:** Added make_explainer.py, HTML template, docs/research/pixart-input-output.md, small provenance manifest and six regression tests. Ruff formatting/lint/annotation checks pass; six focused tests pass under sequential two-core guard. All 33 embedded PNGs decode and all 168 source hashes plus output SHA validate. Local Firefox renders the viewer; no new dependencies or changes to model/evaluator execution paths. Full model suite not repeated for this documentation-only utility; E11 remains unmerged and its prior full-suite evidence unchanged.
- **Next:** Deliver the HTML/ZIP and explanation. Check scheduler/accounting and aggregate E11 results only when requested; no automatic follow-on run or protected-data access.

## 2026-10-20 19:02 UTC — E11 repaired development job8213632 submitted

- **Unit / branch / authority:** E11-pixart-window-response; preregistration044464d, repaird5df58f. User explicitly says so run it after repair summary and about6h/12h budget. Authorizes one repaired development submission; no gate/seed/threshold change or later-stage authorization.
- **Scheduler / provenance:** qsub -h -terse -P cs505am returned8213632; submit2026-10-20T15:02:02-04:00 /19:02:02UTC from clean d5df58f. qstat verifies fresh E11_RUN_ROOT, HF_HOME/repo, one>=48GB GPU/eight batch cores/64GB/12h and abe email dbeeby@bu.edu. No duplicate E11 job. Temporary hold only for clean metadata registration.
- **Verification / preservation:** All repair source digests still match190-test/24 focused tests/smoke/static evidence; metadata/JSON/diff checks only, no repeated numerical tests or local pretrained calls. Old job8196734/run/1536 caches and frozen gates preserved; new run root absent before submit. JOB_LOG and jobs/8213632.json record submit time, source/script hash, request, estimate and pending actuals.
- **Next / limits:** Commit/push registration, release8213632 and verify queue once. Runtime checks first train AND dev examples before bulk pairs/training; actual CUDA repair validation remains pending. About6h after start; atomic validated checkpoints allow12h-limit restart. No background monitoring, confirmation/test access or automatic follow-on run. Update actual GPU/start/end/runtime when user checks status.

## 2026-10-20 16:45 UTC — E11 sampler repair verified; fresh GPU retry pending

- **Unit / branch / scope:** Continue E11-pixart-window-response; repair acceptancee3e95e3, original spec044464d and failed job8196734 retained. No scientific setting, threshold, split, seed or evaluator change; no new experiment or stacked branch.
- **Fix:** E11 now captures boundaries from the frozen E10 sample_path instead of maintaining duplicate sampling math. All five policy gradients are computed inside one guided trajectory; the reference clean latent comes from that same realization. Reconstructed x449 and its unguided continuation must match at unchanged atol1e-4/rtol1e-3. Conditional after-update attention observations preserved. ConsistencyError records shape/dtype/max/RMS/error counts/tolerances; runtime persists diagnostics before failure. First train AND first dev cases preflight before bulk sampling, with atomic hashed validation record.
- **Evidence / limits:** CPU varying-gradient regression demonstrates the former independent-path comparison can fail despite correct continuation; a deliberately corrupted continuation is still rejected. This establishes the check's design flaw, not the precise CUDA cause in job8196734. Actual repaired GPU equivalence remains unverified. Full type checker unavailable; no dependency installed.
- **Verification:** Full supported sequential two-core suite190 passed107.319s; focused24 tests pass in both benchmark and actual .venv-t2i environments. FP16/FP32 frozen-path comparisons, exact five-gradient count, active observation ordering, saved-response reconstruction, preflight gating/cache corruption and runtime failure diagnostics covered. .venv-t2i synthetic smoke12pairs/36images passes with deliberate negative gate and blocked confirmation. Ruff format/lint/annotations, compileall, shell syntax and diff checks pass. verification-policy-repair.json records source/log hashes and116 byte-identical pre-existing main execution files; original verification.json preserved.
- **Persistence / files:** Changed trajectory/backend/engine/run plus regression tests, README/roadmap/JOB_LOG and repair verification artifact. Default CLI/script retry root results/E11-pixart-window-response-policy-fix; original1536 pairs/run/errors remain untouched. Old fingerprints must reject repaired-source reuse; no cache migration or deletion. Model architecture/training/checkpoint logic remains unchanged.
- **Next / budget / boundary:** Commit/push repair and exact retry command in E11 README. A separately approved SCC retry runs preflight before any bulk generation/training. Original conservative about6GPU-hour estimate/12h ceiling, atomic epoch/pair/image checkpoints and begin/end/abort email retained. No new SCC job, local pretrained calls, confirmation/test reads or formal training/evaluation in this repair. Keep E11 unmerged pending scientific evidence.

## 2026-10-20 16:35 UTC — E11 frozen-sampler repair scoped before implementation

- **Unit / branch:** Continue unfinished E11-pixart-window-response after e9f8110; user asks fix. No stacked work unit or experiment gate change. policy-repair.md records acceptance and preserves spec044464d.
- **Design flaw / evidence limit:** Old check recomputes five gradients in an independent trajectory despite logged nondeterministic attention backward. Its unrecorded discrepancy cannot isolate the precise GPU cause. Remove duplicate sampler math, use frozen E10 callbacks and same-realization continuation/reference checks, retain original tolerances, and record numerical diagnostics.
- **Acceptance / boundaries:** Preflight first train AND first dev row before bulk generation; verify saved-response round-trip; CPU FP16/varying-gradient/corruption regressions and full two-core checks. Preserve old caches/failure/verification, require fresh root because source fingerprints change. No old pair promotion, dependencies, evaluator/split/threshold changes, local pretrained calls, SCC submission or confirmation/test access.
- **Next:** Commit this repair scope, implement isolated E11 adapters/tests and push verified repair. Actual CUDA validation/retry remains separately approved; no claim the exact logged cause is proven.

## 2026-10-20 16:29 UTC — E11 job8196734 stopped at development policy-consistency check

- **Unit / branch / source:** E11-pixart-window-response; executed clean aab3314cc7d3104f6a024b5eee61f552dc3a4cef. Status collection only; no model calls, training, sampling, evaluation, resubmission, dependency or protected-data access in this check.
- **Accounting:** Scheduler failed0/exit1; start2026-10-19T21:40:17-04:00, end22:24:44-04:00,2667s (44m27s;0.740833GPU-h). One allocated NVIDIA A10080GB PCIe on scc-212, eight cores. Node inventory lists four cards, not four allocated GPUs. JOB_LOG and jobs/8196734.json updated with actuals and saved log/run hashes.
- **Outcome / saved progress:** Application incomplete: `window endpoint differs from frozen E10 policy` while collecting the first development pair. All1536 training pair commit pointers exist; zero development pair commits and zero response training checkpoints. The training-phase initial policy check passed; the new development backend's initial check failed. Saved evidence does not isolate whether arithmetic, instrumentation or CUDA nondeterminism causes the mismatch. No scientific response-model outcome or confirmation result exists.
- **Verification / next:** Metadata/JSON/diff checks only; execution sources and182-test evidence unchanged. Diagnose the frozen-policy mismatch before retry, preserving original caches/gates/tolerances and failure evidence. Status request authorizes no new run or threshold change; no automatic resubmission. Confirmation and official tests remain unopened.

## 2026-10-20 01:40 UTC — E11 development job8196734 submitted

- **Unit / branch / authority:** E11-pixart-window-response, preregistration044464d, clean submissiondcd4c14. User explicitly says do it after exact development command and about6GPU-hour budget, overriding the prior user-side handoff for this submission. SCC reachable outside sandbox. No new scientific settings or later-stage authorization.
- **Scheduler / provenance:** qsub -h -terse -P cs505am returns8196734, submit2026-10-19T21:39:03-04:00 /2026-10-20T01:39:03+00:00. qstat verifies grmd-e11, one>=48GB GPU/eight allocated batch cores/64GB/12h, configured HF_HOME/repo, abe email dbeeby@bu.edu. No duplicate E11 job. Temporary hold only for committing metadata before execution.
- **Files / recovery / verification:** JOB_LOG and jobs/8196734.json record ID, exact submit time, source/script SHA, resources/env/estimate, output paths and pending actuals. Runtime execution sources remain byte-identical to182-test/smoke/static verification; no model calls locally, new dependencies or protected data access. Atomic validated pair, epoch optimizer/RNG and image checkpoints retained. Documentation/metadata-only registration; diff/JSON checks, no redundant numerical runs.
- **Next / boundary:** Commit/push registration, release8196734 from clean state and verify queue once. Expected about6h after start,12h ceiling; no background monitoring. On user status request collect actual GPU/start/end/runtime/results. Development only; confirmation remains separately approved after passing gates.

## 2026-10-20 00:45 UTC — E11 implemented and verified; formal development not submitted

- **Unit / branch / preregistration:** E11-pixart-window-response; spec044464d committed before implementation, base mainfe76ebe after E10 closure/decision0002. User authorizes staged work; later stages remain contingent on actual results.
- **Implementation:** Isolated pixart/response modules implement annotation-only fresh512/64/128 splits (exclude all512 M2/E10 prompts),674→449 paired window responses, first-applied-delta-only input,115236-parameter network,30 epochs/three seeds, training-only scalar and immutable shared MSE epoch, five controls plus independent reference, original E10 G/Q/CSR/CLIP/KID gates, generated reports and separate confirmation authorization. Sources/evaluators/splits/thresholds of earlier experiments are unchanged.
- **Recovery / resources:** Atomic checksummed pair caches, per-epoch model/optimizer/RNG/history, per-image rendering/scoring; source/config/input mismatch and corrupt artifacts reject resume. One writer, foreign-output-root rejection, isolated permanent sample failures, incomplete results cannot pass, no fallback/reselection. SCC script requests one>=48GB GPU/eight allocated cores/64GB/12h and begin/end/abort email. JOB_LOG has a clearly planned entry, no invented job ID or times.
- **Data / provenance:** Fresh annotation manifests committed; original source hashes checked. Preparation wrote fresh confirmation metadata from annotations, but no confirmation prompt file opened by dev, no original confirmation prompt/raw-image or official-test archive access. No pretrained model calls, full training/sampling/evaluation, SCC submission, new dependencies or deletion.
- **Verification:** Final full supported .venv suite182 passed114.588s; focused regressions include deterministic shapes/counts, state/delta leakage exclusion, exact zero-guidance/boundary math, training interruption equality, corruption/config rejection, split/selection/confirmation gates, failure isolation/denominators, invalid evaluator outputs, foreign-root protection and launcher resources/mail. Synthetic .venv-t2i smoke:12 pairs/36 images,2 fixture epochs, cache/resume and intentionally negative gate/blocked confirmation verified. Ruff format/lint/annotations, compileall, shell syntax and diff checks pass. Verification.json records log/source digests and byte-identical pre-existing executable files. All numerical checks sequential two-core affinity/BLAS cap/inter-op1; no overlapping tests/smokes.
- **Budget / limits:** Generated budget5.918871 L40S GPU-h development (includes explicit1.5h unmeasured training allowance and factor2 margin), separate conditional confirmation1.945914h; request12h. Actual CUDA fit/equivalence/resume, throughput, scientific response/quality gates and full static type checking remain unverified; no type-checker dependency added. CPU fixture is not a GPU benchmark. Current inference still uses true teacher states/continuation, so no acceleration claim.
- **Next / boundary:** Commit/push ready branch, keep E11 unmerged until formal evidence. Under AGENTS.md, user submits the exact qsub in experiments/E11-pixart-window-response/README.md and returns job ID to register. Review dev report; confirmation only after all gates and separate explicit approval/reviewed selection SHA. Only a confirmed pass permits approximate-state preregistration, then matched-latency work after transfer passes. No automatic next run.

## 2026-10-20 00:35 UTC — E11 fixed-window feasibility preregistered

- **Allocation / branch:** Next E11 / E11-pixart-window-response from clean published mainfe76ebe, after E10 mergeeedc3ac and decision0002. User “OK DO ALL” authorizes the staged path; no speculative later experiment.
- **Protocol:** experiments/E11-pixart-window-response/spec.md fixes teacher/window674→449, first-applied-delta-only input, fresh512/64/128 prompts excluding all512 M2 records, seeds, compact6-block response,30 epochs and one shared MSE-selected epoch, scalar/identity/zero/oracle controls, original E10 CSR/CLIP/KID gates/G/Q. Three-seed sample std; confirmation separately locked.
- **Boundaries:** Register and commit before implementation. No changes E1–E10 sources, frozen evaluators/splits/thresholds, new dependencies, model calls or data archive opening. Only synthetic tiny offline verification locally. SCC user-submitted per AGENTS.md; prepare budget/command, no invented job. Approximation/matched-cost implementations wait on confirmed evidence.
- **Next:** Implement new isolated response pipeline, atomic validated recovery, fresh annotation-only preparation, tests/tiny smoke and full sequential verification; commit/push review branch.

## 2026-10-20 00:32 UTC — E10 merged and verified

- **Unit:** E10 closure8fc0fec merged into main as eedc3ac9bc8a80c2ec82bd6b871c01581fc7cef5. Reviewed branch and main trees identical. Full supported suite166 passed102.592s under sequential two-core guard; .venv-t2i legacy imports require absent Matplotlib, so complete suite used existing .venv. No dependency added.
- **Decision / next:** Decision0002 completes the mandated review; allocate E11 from clean published main. Fixed-window feasibility only; E10 frozen negative single-intervention result preserved. No new jobs/models/confirmation/test access.

## 2026-10-20 00:30 UTC — E10 closure and bounded window-response decision

- **Unit / branch:** E10-pixart-layout-headroom; completed result0375af3. User authorizes the proposed staged path with “OK DO ALL”. Decision0002 closes the registered review requirement without relabeling the single-intervention negative result.
- **Decision:** Permit a separately preregistered fixed-window oracle-state feasibility study; no accepted novelty/speedup claim. GAD/FMRG/guidance-distillation primary sources reviewed. Future state approximation and latency experiments require positive predecessor evidence, not speculative implementation.
- **Files / preservation:** docs/decisions/0002-pixart-window-response.md, roadmap pointers. E10 sources/spec/config/results unchanged; no model calls, protected data, jobs or dependencies.
- **Verification:** Full sequential two-core benchmark-environment suite passed (see results/E10-closure/tests-base.log); initial .venv-t2i attempt failed30 imports because Matplotlib is absent, no dependency installed. Source unchanged; diff check passed. Current environment lacks configured Git identity; use the established human identity from existing commits, never an agent identity.
- **Next:** Resolve verification, commit and merge E10, record merge reference. Start E11 only from merged main with fresh splits and committed spec. SCC is user-submitted under AGENTS.md; prepare exact command/budget rather than claiming a job.

## 2026-10-19 23:50 UTC — E10 confirmation completed: registered full_guidance_only outcome

- **Unit / branch / run:** E10-pixart-layout-headroom, confirmation job8193396, executed clean fed13211fd9d656f9140e39ec2de1683acac7fb0. Status collection only; no new model calls/evaluation/sampling/submission/dependencies or official-test access. Authorized held-out opening metadata matches the original selection SHA and approval ref.
- **Actuals:** Scheduler failed0/exit0; start2026-10-19T18:31:43-04:00, end2026-10-19T19:01:09-04:00, 1766s (29m 26s;0.490556 GPU-h), one NVIDIA L40S on scc-j09, eight cores. JOB_LOG and jobs/8193396.json updated with actual start/end/GPU/runtime. Node inventory lists two cards; allocation one.
- **Registered result:** Confirmation_pass=true, full_guidance_only. Unchanged window-1-0.30 CSR0.705729167 ± 0.039322054 versus unguided0.166666667 ± 0.031573843 (sample std,3 fresh seeds); gain0.539062500, pooled CLIP ratio0.985403743, KID excess0.001971027 <=Q0.006848151. All original gates pass. No single setting passed all development gates, so this is negative for the registered single-intervention premise, not a successful single-state response handoff.
- **Evidence / verification:** confirmation-summary.json/.md copy frozen result, accounting, per-seed metrics, gates and source hashes. Calibration/selection/confirmation/authorization/opening integrity pointers match; report equals frozen confirmation; original development archive remains intact. No code changes or new tests required for copied status metadata/docs; diff/JSON/hash checks only. Existing attention nondeterminism/unused-key warnings and untested interrupted CUDA resume remain disclosed.
- **Next / boundary:** Stop response work under this protocol and perform the bounded guidance/novelty decision review required by E10spec section10 before proposing another experiment. No retuning, expanded grid, confirmation-driven fallback, automatic student/response training, test archive or follow-on submission. Leave unit on its branch until that closure/decision work and merge are handled.

## 2026-10-19 22:30 UTC — E10 confirmation job8193396 submitted; metadata hold pending release

- **Unit / branch / authorization:** E10-pixart-layout-headroom. Separate user confirmation approval is recorded in confirmation-request.json; reviewed choice window-1-0.30, selection SHAda781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388, approval refe10-confirmation-20261019T222758Z-user-do-it. No new settings/gates, training or official-test access authorized.
- **Submission / provenance:** qsub -h -terse -P cs505am returned8193396, submitted2026-10-19T18:29:23-04:00 /2026-10-19T22:29:23+00:00 from clean 492784a. jobs/8193396.json and JOB_LOG record actual scheduler metadata. qstat verifies exact approval/SHA environment, cs505am, one>=48GB GPU/eight cores/64GB host memory/12h, abe email dbeeby@bu.edu, temporary hqw hold. No duplicate E10 job was present. Actual GPU/start/end/runtime pending.
- **Scope / recovery:** Only128 confirmation rows, new seeds8111/8117/8123, selected/unguided/independent reference,1152 images; no re-selection or dev rerun. Runtime gates the first opening and records authorized file SHA/time. Atomic validated image/score checkpoints and same run fingerprint retained. Original development files archived and hash-checked; no confirmation contents opened during local preparation or registration.
- **Verification / budget:** Existing164-test core/source fingerprints unchanged; two new launcher argv/failure tests pass, shell/lint/diff checks pass. Generated actual-L40S estimate 37.22min with factor-two allowance, operational estimate30–60min after start; original A100 planning allowance1.070449GPU-h,12h cap. No background monitoring or new dependency.
- **Next:** Commit this registration, release8193396, verify queue state once and publish branch. On user status request fill actualGPU/start/end/runtime and collect the immutable confirmation outcome. A confirmed window supports full_guidance_only, never hidden_intervention_viable; confirmation failure is no_useful_control/confirmation_failed, with no fallback. No subsequent job or experiment automatically.

## 2026-10-19 22:27 UTC — E10 selected-window confirmation authorized and prepared

- **Unit / branch / authority:** E10-pixart-layout-headroom; development result0e04f94 after completed job8174997. User says do it directly after the proposal for a separately approved confirmation run on fresh held-out prompts. Approval reference e10-confirmation-20261019T222758Z-user-do-it; authorizes only the registered selected-window confirmation, not training, tuning, reselection or official test access.
- **Frozen decision / protocol:** window-1-0.30, reviewed selection SHAda781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388; conditional nudges at674/629/584/539/494 with eta0.30/5. Reuse original calibration G/Q and all quality/control gates. Confirm128 frozen rows, seeds8111/8117/8123, selected/unguided/independent-reference,1152 images total. Passing yields full_guidance_only; failing yields no_useful_control with confirmation_failed, never a substitute candidate.
- **Preparation / preservation:** Added run_e10_confirmation_scc.sh, mirroring approved resources/env/email but requiring nonempty approval ref and exact selection SHA and invoking confirm. Original dev script/core/spec/config remain unchanged so the validated existing run fingerprint can resume. Script SHA and generated counts/estimate are in confirmation-request.json. Archive original development run/reports/selection/calibration before the current report/run files are updated by confirmation; archive manifest hashes and development-summary pointers preserve all prior evidence. No deleted/replaced scientific input or confirmation file opened locally.
- **Budget / recovery:** Registered one>=48GB GPU/eight cores/64GB host memory/12h maximum, begin/end/abort email, atomic image-level resume unchanged. From actual selected/unguided L40S latencies, generation estimate 1116.458s; factor-two total allowance 0.620h (about30–60min on comparable GPU). Original pre-registered A100 confirmation allowance is1.070449GPU-h. Queue/other-card timing unmeasured.
- **Verification / next:** Shell syntax and Ruff lint/format pass; two subprocess-based launcher tests passed in0.065s under sequential two-core guard/inter-op1, verifying exact confirm argv and no Python invocation without approval/SHA. Original164-test runtime hashes unchanged. Commit this launcher/request before submission. Submit held with exact approval/SHA, register real ID/time/resources in JOB_LOG/UPDATES and commit before release. Runtime confirmation fence verifies passing selection and SHA before opening held-out contents and logs the authorized opening. No default dev rerun, test archive or background monitoring.

## 2026-10-19 15:19 UTC — E10 development job8174997 completed; window selected, confirmation still closed

- **Unit / branch / source:** E10-pixart-layout-headroom; executed clean d6c0f782a19896a5ddadea0da8290a98e12cdb13. Status collection only, no new experiment/model calls, dependencies, protected data or submission. Completion/accounting and results generated by the committed E10 pipeline were read from disk.
- **Actuals:** qacct failed0/exit_status0; start2026-10-18T21:48:32-04:00, end2026-10-19T00:06:33-04:00, wallclock8281s (2h 18m 1s;2.300278 GPU-h), one allocated NVIDIA L40S on scc-503, eight cores. JOB_LOG and jobs/8174997.json now record actual start/end/GPU/runtime, replacing pending fields. Node inventory's four cards do not mean four allocated GPUs.
- **Development evidence:** All33 arms complete. No single passes all registered gates; four windows pass. Frozen selected window-1-0.30 CSR0.708333 ± 0.018042 versus unguided0.114583 ± 0.009021 (sample std,3 seeds); gain0.593750, pooled CLIP ratio0.979761, KID excess0.003466 <=Q0.006848. Calibration e0.010417, required gain0.100000. This supports a repeated-guidance development candidate, not the single-intervention premise or a confirmed full_guidance_only outcome.
- **Files / verification:** Committed development-summary.json/.md preserve all arms and failed gates plus full-report paths/SHA256s. Existing calibration/selection integrity pointers match; report and frozen selection are identical. Paired GPU zero-guidance first calibration/selection checks report max error0. No new tests needed for copied metadata/docs; diff/JSON checks only. Atomic checkpointing exists but actual interrupted CUDA resume is untested. Existing warn-only attention nondeterminism and unused checkpoint-key warning retained without a causal claim.
- **Next / boundary:** Status awaiting_confirmation_approval. Reviewed selection SHAda781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388. Present result; confirmation requires separate explicit approval and this frozen selection, never another grid/reselection or a test archive. No confirmation artifacts or run exist. Do not submit automatically or start another unit. Unit remains unmerged pending its confirmation/decision.

## 2026-10-19 01:45 UTC — E10 job8174997 submitted after explicit STOP override; registration hold pending release

- **Unit / branch / authority:** E10-pixart-layout-headroom. User explicitly says Submit E10 now; override the earlier STOP, resolving the automatic-review blocker. Applies only to registered development; confirmation and all official test data remain closed. No gate/config/source/model change.
- **Submission:** qsub -h -terse -P cs505am with approved absolute repo/HF_HOME and scripts/active/run_e10_scc.sh returned job8174997. Clean submission HEAD 53c01fa; authoritative submitted time 2026-10-18T21:43:34-04:00 / 2026-10-19T01:43:34+00:00. JOB_LOG.md and jobs/8174997.json record scheduler fields, resources, estimate and pending actuals. Initial hold only until this metadata commit is clean; then qrls8174997.
- **Verified allocation request:** cs505am, one GPU>=48GB,8 slots (omp8),8GB/core,43200s walltime, begin/end/abort email dbeeby@bu.edu (abe). GPU type/node/start/end/runtime are pending, not inferred. Fresh default output root results/E10-pixart-layout-headroom; log runs/grmd-e10.o8174997. No duplicate E10 job was present.
- **Verification:** All164-test runtime source hashes still match the committed verification record, prepared actual-evaluator CPU smoke passed, script syntax and clean source checked. No numerical rerun or new dependency needed for scheduler metadata. The first metadata-collection attempt used host Python without zoneinfo and exited before writing; rerunning the same read-only collector with .venv Python3 succeeded without another submission.
- **Runtime / recovery:** Generated development estimate 6.692289 A100 GPU-h excluding queue;12h requested, other cards/actual throughput unmeasured. Atomic image-level validation/resume, per-image provenance and attempt history are enabled. No background log monitoring. Do not open confirmation automatically even if selection passes.
- **Next:** Commit this job registration, release the hold, verify scheduler release once and publish branch. Report ID and approximately7h check-in after begin email. On a later user status request collect actual GPU/start/end/runtime and reports, updating JOB_LOG; do not silently rerun failures or submit follow-on jobs.

## 2026-10-18 22:52 UTC — E10 submission rejected by automatic approval review; no job created

- **Unit / branch / completed work:** E10-pixart-layout-headroom; preparation committed b0729e8, implementation cf4e988, registration2b18a52. Pinned assets, matching offline manifest and actual three-evaluator one-image CPU compatibility check are complete. Runtime source is unchanged from164-test verification; no further numerical rerun required.
- **Attempt / exact blocker:** Requested host-level qsub -h -terse -P cs505am with the registered repo/cache and scripts/active/run_e10_scc.sh. Automatic approval review rejected process creation as unacceptable risk: a costly12h SCC experiment conflicts with the user's earlier explicit STOP, and later ddo it was deemed ambiguous rather than a clear override. Do not bypass via another tool, wrapper or indirect execution. No qsub process/job ID/hold/allocation was created; JOB_LOG has no fabricated submission row.
- **Correction / status:** Earlier preparation entry interpreted the latest message as submission authorization; review did not accept that interpretation. README/sources now explicitly mark submission blocked, preparation complete. Default sandbox scheduler settings are unavailable; approved host qstat access was verified read-only, but the blocker is authorization, not scheduler reachability. No formal teacher sampling/evaluation, confirmation/test access or dependencies were introduced.
- **Next:** Push the completed preparation and this handoff, then ask the user to explicitly authorize submission of the E10 development-only SCC job (one>=48GB GPU, eight cores,64GB host memory,12h limit; about6.7A100 GPU-h expected). Once authorized submit held, register actual ID/time in JOB_LOG/UPDATES and commit before release. Confirmation remains separately gated. GPU fit/throughput/resume and full static type checking remain unverified.

## 2026-10-18 22:51 UTC — E10 assets prepared and actual evaluators smoke-checked; development submission authorized

- **Unit / branch / authorization:** E10-pixart-layout-headroom, implementation cf4e988. Latest user says ddo it after the submission-command handoff; authorizes pinned weight preparation and the dev-only submission. Confirmation still requires its later separate approval; no scientific protocol/gates/config changes.
- **Preparation:** Existing approved HF_HOME cache; assets fetch then local-only check under sequential two-core guard/inter-op1, no dependencies installed. Both manifests match exactly. asset-manifest.json commits full hashes for17 teacher files,3 detector files,8 CLIP files and the Inception checkpoint. preparation.json records generated CPU-check results/source/log hashes. No weight binaries enter Git.
- **Verification:** New committed check_evaluators_cpu.py loads the real pinned RT-DETR/CLIP/Inception weights locally on CPU and processes one synthetic constant512px RGB image: all80 labels compatible, CLIP features1x512, Inception1x2048, finite outputs; passed in4.458754s after loading/startup as measured by the checker. No teacher call, dataset read or scientific score reported. Ruff helper lint/format passed. All prior164-test executable source hashes still match cf4e988 verification; no rerun of unchanged core required. CUDA fit/throughput/resume remain unverified.
- **Provenance:** Rechecked primary RT-DETR card, official OpenAI CLIP card/upstream MIT and pinned torchvision source. Record official conversion provenance while retaining absence of a separate CLIP conversion licence field; no blanket ImageNet/weight relicensing or weight redistribution. Update README/sources/project provenance to actual preparation state.
- **SCC discrepancy / next:** Default sandbox shell cannot resolve SCC service settings, matching the old AGENTS capability note; approved host-level read-only qstat succeeds and shows no E10 job. Current user authorization plus verified host capability permits submission without another question. Commit this preparation first, then submit the registered dev-only12h/>=48GB-GPU/eight-core job held briefly to register JOB_LOG/UPDATES on a clean commit before release. Estimate6.7A100 GPU-h, slower cards unmeasured; no background monitoring, confirmation or test access.

## 2026-10-18 22:42 UTC — E10 implementation verified; STOP before assets/submission

- **Work unit / branch:** E10-pixart-layout-headroom. Approved protocol registered first in2b18a52, from draft41e46bc and main54b32c8. Four strengths0.01/0.03/0.10/0.30,33 arms, CSR floor0.30; all other registered gates, times, calibration and selection/outcomes preserved. The immutable agent-prompt link resolves to an existing54b32c8 file. Unit remains on its branch, unmerged pending scientific results.
- **Implementation:** New isolated src/guidance_benchmark/pixart/layout/ package: typed generator/evaluator interfaces; frozen grid/seeds/input validation and JSON-native resolved policy; fractional masks, conditional all28-block/all16-head attention energy and RMS-normalized latent gradients; pinned local PixArt/full-VAE and independent RT-DETR/CLIP/Inception adapters. Original attention processor is unchanged. Dev calibration precedes all guided arms; unbiased float64 KID, bootstrap allowance, sample std, paired transitions, gates and deterministic single-preferred selection are implemented. Report every arm/seed and supporting diagnostics, including invalid-token fractions by class and endpoint displacement.
- **Recovery / boundaries:** Atomic per-image PNG/endpoint/feature/JSON pointers, transitive hash checks, source/model/config/version/input fingerprints and resume mismatch rejection; preserve failed-image denominators and fail quality when no features exist. Root lease blocks concurrent writers. Immutable calibration/selection and guarded confirmation; confirmation loader cannot run without passing selection, explicit approval reference and reviewed selection SHA. Completed confirmation dependencies are also audited before reuse. SCC metadata/attempt history, initial-noise hashes and UTC times recorded. First valid image per generator session performs a separately logged real-GPU zero-guidance compatibility check in the eventual job; it has not run on GPU.
- **Files / operation:** scripts/active/run_e10_scc.sh mirrors M2: one>=48GB GPU,8 batch cores,64GB total host memory,12h, bea email dbeeby@bu.edu. Default runs calibration/selection only. Asset CLI supports explicit pinned fetch/check, full file hashes and offline model loading; no download/install was performed. Regenerated budget.json through committed planning.py; registered mapping metadata, E10 README/sources, root README/STAGES, research plan and provenance updated. JOB_LOG has no new row because there is no submitted E10 job.
- **Verification:** Final full suite **164 passed in100.616s** with sequential two-core affinity/BLAS limits and PyTorch inter-op1. Standalone synthetic end-to-end smoke:33 arms/234 generated+scored units, guarded synthetic confirmation and validated resume; no real data/models. Existing pinned T2I CPU bootstrap: slow/fast tokenizer parity, finite random-transformer attention gradient, exact FP16 zero-guidance equivalence to hash-verified upstream sampler, inclusive detector threshold adaptation. Ruff lint/format/annotation checks and bash -n pass; full static type checker unavailable, no dependency added. Source/log hashes and generated runtime estimates in experiments/E10-pixart-layout-headroom/verification.json; saved logs in results/E10-verification/.
- **Failures fixed / preservation:** First full suite164 tests/1 failure exposed budget-generator --help writing instead of exiting; argparse now guards writes and the unchanged public-entrypoint regression passes. Final regressions also cover empty unconditional token mapping, Unicode/offset gaps, nonfinite boxes, strict-vs-inclusive detector threshold, invalid outputs/tokens and corrupted cached decisions. No E1–E9/legacy/disk executable path changed. No pretrained model call, E10 formal sampling/evaluation/training, evaluator-weight download, confirmation/official-test read, SCC submission or dependency installation.
- **Budget / unverified:** Generated estimate development=6.692289 A100 GPU-h, maximum including separately authorized confirmation=7.762738 GPU-h, from M2 teacher timings plus assumed guidance overhead and factor-two allowance. Actual E10 throughput,>=48GB fit, CUDA zero-equivalence/resume and pretrained evaluators/full asset hashes remain unverified; slower cards may hit12h, then validated image-level resume applies. Evaluator conversion/licence caveats remain explicit in sources.md.
- **STOP / next:** Commit/push this implementation, then stop. Before any future submission, separately approve/complete evaluator-weight preparation and review its local-only hash manifest/licensing notes. Present the exact qsub command from E10 README and approximately6.7h A100 development estimate (12h requested). No automatic submission, confirmation opening or next work unit.

## 2026-10-18 22:11 UTC — E10 user-approved protocol registered before implementation

- **Work unit / branch:** E10-pixart-layout-headroom; prior draft41e46bc. User explicitly approves strengths0.01/0.03/0.10/0.30 for both families,33 total arms, CSR floor0.30, all other gates/time/calibration/selection/outcomes unchanged. Authorizes registration/implementation/tests, explicitly STOP before SCC submission.
- **Changes:** Register spec status and approved values, replace approval-task link with immutable GitHub blob54b32c8 at line303. Regenerate budget.json: max7872 trajectories /20352 backwards, factor-two estimate7.762738A100-class GPU-hours. No actual E10 timings or outcomes exist.
- **Verification / next:**33-arm arithmetic and registration text checked; commit this spec before implementation or model calls. Implement isolated E10 modules, offline/stub tests and SCC script under sequential two-core desktop guard; no new dependencies or confirmation/test access. After full checks commit/push and present qsub/runtime; do not submit or merge an unrun experiment.

## 2026-10-18 22:03 UTC — E10 allocated: unregistered layout-headroom draft for threshold approval

- **Work unit / branch:** Allocate next E10 / E10-pixart-layout-headroom from clean published main54b32c8 after M2 merge587706b. E9 last allocated experiment; no stacked unit. M2 acceptance/report140-test merge complete. User asks next/finish; task Part5 STOP still requires approval before registration.
- **Draft / files:** experiments/E10-pixart-layout-headroom/spec.md explicitly DRAFT_UNAPPROVED_NOT_REGISTERED; sources.md, detector-label-map.json, budget.json and draft-checks.json. Commit/push as reviewable draft only, not registered protocol. Proposes four hidden times by fixed midpoint rule×three strengths; four full-interval five-time windows×three strengths plus unguided. Independent RT-DETR, CLIP cosine and clearly labelled torchvision-feature KID; three generation seeds with sample std ddof1. Calibration only on disjoint unguided selection prompts, formulas fixed before guidance; confirmation opened once only after passing selection and separate permission.
- **Gates proposed / not approved:** Detector confidence0.30/IoU0.50; absolute CSR0.35; gain max(0.10,twice measured detector instability); CLIP ratio0.95; KID excess<=three calibration-null standard deviations; stop unstable evaluator above0.10. Strengths0.01/0.03/0.10. These are prospective engineering choices, not measured thresholds or universal literature values. User must approve/change before registration.
- **Budget / provenance:** Counts and budget generated from M2 planning.json: max6336 teacher trajectories, max15744 backwards, base2.616653GPU-h plus assumed guidance overhead; factor-two allowance6.208605A100-class GPU-h. Actual gradient/evaluator/slower-card cost unmeasured. Primary papers verified; immutable detector/CLIP revisions resolved and small detector config fetched (no weights).80 labels checked against annotation category metadata; conversion/weight-licence caveats and future full weight hashes explicitly recorded.
- **Verification / preservation:** Docs/metadata-only E10 draft; local links, exact80-label aliases, budget counts and M2 source digest checked under two-core affinity. No model calls, training, sampling, evaluation, dependency installation, SCC submission, COCO images, confirmation or test content access. Existing executable source/tests unchanged since merged140-test evidence; no unnecessary rerun.
- **STOP / next:** Publish draft for review; ask user to approve/change gate table and calibration policy. Task agent-prompt-housekeeping-and-pixart.md:303 says show spec for approval before committing it as registered and user chooses final thresholds. Do not register, implement, open confirmation or run anything until corresponding approval. After registration implement/tests/tiny stub, then STOP again before submission.

## 2026-10-18 21:54 UTC — M2 merged and verified

- **Work unit / branch:** M2-pixart-gad-setup, final result2f4150a, main merge587706b5564ea88025557e69575d60720b1b08b1. Unit acceptance complete with all failures, fallback3, FP16 skips and CUDA-resume/48GB-fit limits disclosed.
- **Verification:** Main tree exactly equals reviewed M2 tree after merge. All140-test source digests still match verification-merge.json; no execution changes since final107.130s suite. Existing source/static/CPU bootstrap/successful GPU smoke evidence applies. This merge-reference handoff is docs only, no redundant tests or model calls.
- **Next:** Publish this handoff/main and M2. Allocate next free E10 from clean updated main, draft protocol only, and STOP before committing it as registered until user approves thresholds per the task. No extra SCC job, dependency install, confirmation/test access or E10 implementation.

## 2026-10-18 15:04 UTC — M2 closure ready for merge

- **Work unit / branch:** M2-pixart-gad-setup, result record f2f52f9; remote main verified238afd2. User asks next/finish, authorizing completion of this unit before E10.
- **Closure:** Generated summary.md/planning.json from committed jobs/8157531.json using experiments/M2-pixart-gad-setup/summarize.py. Update README/STAGES/research plan and M2 status header to reflect completed infrastructure, pending scientific headroom. Preserve all registered protocol content and every failure/FP16-skip caveat. Teacher denoising mean/sample-std across eight prompts1.486735/0.158772s, explicitly not training-seed uncertainty. No new scientific quality claim.
- **Verification:** Final full suite140 passed107.130s under sequential two-core guard; includes report units/sample-std/error regression. Ruff lint/format/annotation presence and diff pass. verification-merge.json records source/log hashes. Full static type checker unavailable. No source changes since that suite except documentation/evidence; no new model calls, dependencies, archive reads or SCC jobs.
- **Acceptance / limits:** Both smoke conditions and three role grids/combined grid complete; prior139-test/real CPU bootstrap and atomic recovery checks retained. Twenty iterations mean17 applied student updates per arm; three OOM attempts retained. CUDA interruption/resume and48GB-card fit remain unverified, acceptable disclosed infrastructure limitations rather than quality claims.
- **Next:** Commit closure, merge main with explicit merge commit, verify identical tree, record merge reference and push. Only then allocate E10 from clean main and draft its spec for mandatory threshold approval; do not register/implement/run E10 yet.

## 2026-10-18 05:31 UTC — M2 smoke job8157531 completed; timing and grids collected

- **Work unit / branch:** M2-pixart-gad-setup, executed clean4b68f244134599aa0890f1a7a360621e646171bf. Status/results collection only; no model calls, training, sampling, new jobs, protected data or dependencies.
- **Accounting / hardware:** qacct failed0/exit_status0; start2026-10-17 12:55:26 EDT, end13:16:53 EDT,1287s (21m27s;0.3575GPU-h), scc-212, one allocated A10080GB PCIe/eight CPU cores. Node inventory lists four cards, allocation/visible CUDA count one. JOB_LOG actual start/end/GPU/runtime filled.
- **Outcome / all attempts:** Run and sampling status completed. GAD variants0/1/2 OOM preserved. Both conditions succeed at variant3: precomputed T5 off GPU,8-bit Adam, gradient checkpointing, batch64. Each executes20 iterations; FP16 scaler skips3 student steps, so17 applied student updates each, fake-score updates20. Do not describe these as20 successful student optimizer updates or a quality result.
- **Generated measurements:** GAD mean18.201145s/iteration, peak allocated30.962063GiB; TDM mean12.837463s/iteration, peak22.306944GiB. Compute timings exclude checkpoint I/O. Student/fake each610,856,096 parameters. Full generated records copied from saved JSONs into jobs/8157531.json, including all attempts, step-skip arrays, resource/config provenance, sample file hashes/latencies and source digests.
- **Artifacts / verification:**24 saved images plus four grids, all28 PNG SHA256s match sampling.json; completed20-iteration timing/outcome records and final recovery pointer targets present for both arms. No bulk weight load/hash during this lightweight status audit. Executed-source full139-test/CPU bootstrap evidence unchanged; documentation/data-summary diff check only, no unnecessary model/test rerun.
- **Limits / next:** Smoke pipeline and timing complete; no scientific image-quality claim from twenty iterations.48GB-card fit and actual CUDA interruption/resume remain unverified; kernel nondeterminism warnings retained. Review timing/grids and finalize M2's unit summary/merge before E10 specification. No E10 implementation, further run or submission on this status request.

## 2026-10-17 16:52 UTC — M2 tracker-fix retry job8157531 submitted

- **Work unit / branch:** M2-pixart-gad-setup; tested b266e8a; user explicitly says do it after fix report. Original protocol cc6d20f; no science/config change or further repair in this submission.
- **Submission / resources:** Job8157531, submitted2026-10-17 12:51:31 EDT /16:51:31 UTC. Initially held for metadata registration. qstat verifies cs505am, one>=48GB GPU, eight batch cores,8GB/core,12h, abe email and M2_RUN_ROOT results/M2-pixart-gad-setup-tracker-fix. Fresh root absent before submission, both failed roots preserved.
- **Verification / limits:** Clean repaired source at submission;139-test/full CPU bootstrap evidence unchanged. Metadata-only JOB_LOG/UPDATES change; diff check, no numerical rerun or new local model calls. Desktop remains under five-core ceiling, two-core verification; formal batch uses allocated eight. Hardware/start/end/timing/results pending, no completion claim.
- **Next:** Commit/push registration, verify clean tree, release only8157531 via qrls, report job ID and20–45min estimate after start. No background monitoring or extra submissions. Collect actuals/update JOB_LOG at next user check; M2 remains incomplete/unmerged and E10 unstarted.

## 2026-10-17 16:45 UTC — M2 repair resumed under desktop five-core ceiling

- **Work unit / branch:** `M2-pixart-gad-setup`; interruption occurred before commit, with logging repair and all evidence intact. User explicitly limits agent work on this SCC virtual desktop to at most five cores. Record that rule in AGENTS.md; continue sequential verification at two cores. Formal batch allocations remain separately capped at eight.
- **Verification / state:** Every repaired-source SHA in verification-tracker-fix.json still matches disk; existing139-test/real CPU bootstrap/static results remain valid. No code change or unnecessary numerical rerun after interruption; only CPU-policy documentation added. No new model loading/training/sampling or SCC submission.
- **Next:** Commit/push the verified logging fix, failed-run record, CPU bootstrap helper and handoff. Keep M2 unmerged pending an explicitly approved GPU retry into fresh results/M2-pixart-gad-setup-tracker-fix and actual completion evidence. No E10.

## 2026-10-17 16:40 UTC — M2 disabled-tracker bug fixed and real CPU startup verified

- **Work unit / branch:** Continue unfinished `M2-pixart-gad-setup` from clean5a40961, user says fix it. No SCC submission in this repair; no new experiment, dependency, training config, split, threshold or evaluator.
- **Fix / scope:** Hash-guarded adapter maps CLI args.report_to="none" to Python None for Accelerator.log_with; other tracker selections remain unchanged and source/anchor checks still fail closed. External GAD code untouched. Regression evaluates the actual instrumented keyword expression for none/wandb/tensorboard.
- **Integration evidence:** New scripts/active/check_m2_bootstrap.py runs the actual pinned upstream main on CPU with real accelerate0.32.0, FP16 smoke flags and disabled tracking. It reaches first encoder-loading hook after real Accelerator/seed/scheduler initialization, then deliberately stops before every pretrained factory; tracks no external service and verifies init_trackers is a no-op. Passed with model loads0, training updates0, external trackers0, affinity/pools2 and inter-op1. This closes the missing constructor integration check that allowed8155029 to fail. CPU kernel-version advisory observed in log; it did not prevent startup. CUDA execution is not claimed.
- **Files / provenance:** README documents repair/bootstrap/fresh-root requirement; jobs/8155029.json preserves sanitized failed-job metadata and log/run hashes. Original result directories and checkpoints/fingerprint rules remain untouched. Added verification-tracker-fix.json stores bootstrap details and source/version/test hashes; prior verification files retained.
- **Verification:** Sequential two-core full suite **139 passed in110.363s**. Ruff lint/format/annotation presence, compileall, batch shell syntax and diff check pass. Core/disk/legacy source/tests/job scripts unchanged. Full optional mypy/pyright unavailable; no new dependency. No pretrained model loads, actual training/sampling, new SCC job or protected data access in this fix.
- **Next:** Commit/push this repair, retain M2 unmerged, report ready for a separately approved GPU retry. Future retry must use fresh M2_RUN_ROOT results/M2-pixart-gad-setup-tracker-fix because changed source correctly rejects old fingerprints. Keep same one>=48GB GPU/eight cores/12h/email/checkpoint settings; update JOB_LOG upon submission. Real CUDA loading/training, timing/memory, OOM recovery and samples remain unverified. No E10.

## 2026-10-17 07:23 UTC — M2 job8155029 failed at Accelerate tracker initialization

- **Work unit / branch:** `M2-pixart-gad-setup`; executed clean f7d1ccaba00b0d2799a3361ce233b9aefec24272. Status request only; no new job or source modification.
- **Actuals / failure:** qacct: start2026-10-17 03:17:48 EDT, end03:19:41 EDT,113s, scc-704.scc.bu.edu, eight slots, failed0/exit_status1. Allocated NVIDIA H200 NVL143,771MiB, driver610.57.04; node inventory lists two, allocation one. Repaired capacity check passed. Pinned upstream main initializes Accelerator with args.report_to="none"; accelerate0.32.0 rejects that string as unsupported logging capability. Failure precedes model loading/training; no OOM, optimizer update, checkpoint, timing or samples.
- **Evidence / verification:** JOB_LOG.md records GPU/start/end/runtime/failure. Saved retry run/attempt/preflight/source/resolved records and scheduler log remain intact. Prior import/parser checks did not instantiate Accelerator, so they missed the integration error; this is a setup failure, not scientific evidence. Documentation diff check only, no redundant numerical rerun.
- **Next:** Repair disabled-tracker normalization (null/empty log_with), test actual CPU Accelerator initialization and upstream bootstrap before another approved run. Preserve both failed attempts and changed-source fingerprints. No resubmission on this status request; M2 incomplete/unmerged, no E10.

## 2026-10-17 07:15 UTC — M2 repaired smoke retry job8155029 submitted

- **Work unit / branch:** `M2-pixart-gad-setup`; repair3b348664cde6cb24f95c54ef3d2f2647290bed0d, original protocol cc6d20f. User explicitly authorizes fix/resubmit; one retry only.
- **Submission / actual state:** Job8155029 submitted2026-10-17 03:02:58 EDT /07:02:58 UTC, held for clean registration. qstat verifies cs505am, GPU>=48GB, eight slots,8GB/core,12h and configured abe email. JOB_LOG contains submission, resources, expected20–45min duration and pending start/end/GPU/runtime.
- **Provenance / verification:** Fresh M2_RUN_ROOT results/M2-pixart-gad-setup-a40-fix avoids bypassing changed-source validation. Failed8153591 data remains untouched and sanitized outcome committed. Source clean at submission; repair10-test/static/syntax verification unchanged. Metadata-only registration; no numerical rerun.
- **Next:** Commit/push registration, verify clean tree, release only8155029 with qrls and report job ID. No background monitoring or further jobs. On next user check collect actual status/results and update logs. M2 remains incomplete/unmerged; full suite before merge; no E10.

## 2026-10-17 05:35 UTC — M2 A40 guard repaired; user-authorized retry prepared

- **Work unit / branch:** Continue unfinished `M2-pixart-gad-setup` from clean04948ea; user explicitly asks to fix and retry. No new scientific experiment, dependency, split, metric or training setting.
- **Repair / reason:** smoke.validate_gpu_memory accepts >=44GiB reported usable memory while retaining scheduler gpu_memory48G. Observed nominal48GB A40's46,068MiB passes;40GiB/smaller fail. Previous47GiB cutoff incorrectly stopped job8153591 before model loading; actual training capacity is still unknown. Runtime single-GPU/scheduler checks and registered OOM order unchanged.
- **Provenance / scripts:** Add optional M2_RUN_ROOT forwarding in the batch script; retry into fresh `results/M2-pixart-gad-setup-a40-fix`. Do not bypass old-source fingerprint rejection or alter/delete original results. Commit sanitized failed-job record jobs/8153591.json, README reattempt instructions and verification-a40-fix.json.
- **Verification:** Sequential two-core guard:10 M2 tests passed in2.121s, including observed capacity, boundary rejection, recovery and all existing M2 checks. Ruff lint/format/annotation presence, compileall, shell syntax and diff pass. Previous full138-test evidence applies to unchanged tracks; full suite not rerun for this bounded repair and required before merge. No GPU model calls or new job yet; no full type checker installed.
- **Next:** Commit repair, submit exactly one held retry using the declared fresh root, register job ID/resources/time in JOB_LOG, commit/push clean state, release hold. Do not monitor logs in background. Check after20–45min from start or notification. GPU actuals and M2 completion remain pending; no E10.

## 2026-10-17 05:34 UTC — M2 job8153591 failed at GPU capacity guard

- **Work unit / branch:** `M2-pixart-gad-setup`; executed clean commit `e7fa049214b2744684b1f827934747d39d31a747`. User requested status; no new training/sampling/submission or source change.
- **Actuals / evidence:** qacct reports start2026-10-17 00:06:04 EDT, end00:07:17 EDT,73s, scc-218, eight slots, failed0/exit_status1. Log/run.json identify allocated NVIDIA A40,46,068MiB reported, driver610.57.04. Node inventory lists two cards, allocation one. First GAD arm failed before model loading at smoke.py's47GiB memory guard; its single-visible-GPU check had passed. No observed OOM, optimizer update, checkpoint, image grid or science result. Preflight hashes/failed run/attempt ledger persist under ignored results/M2-pixart-gad-setup.
- **Decision / verification:** Record negative outcome and actual GPU/runtime/start/end in JOB_LOG.md. Valid nominal48GB A40 is an intended target; usable-memory threshold is incompatible with this assigned card. Do not interpret this as training-capacity evidence. Existing138-test source evidence unchanged; documentation-only diff check, no unnecessary numerical rerun.
- **Next:** Fix the memory guard with an offline regression for the observed capacity and preserve failed-run provenance when reattempting changed source. User status request does not authorize another job; no resubmission. M2 remains incomplete/unmerged and E10 unstarted.

## 2026-10-17 04:03 UTC — M2 job8153591 submitted on explicit user instruction

- **Work unit / branch:** `M2-pixart-gad-setup`; protocol `cc6d20f`, verified implementation `7e3a6c0`. User now explicitly says submit, superseding the earlier user-submission STOP. Local qsub is actually available despite AGENTS' stale session-access statement; no script/scientific protocol changes.
- **Submission / resources:** Job8153591 (`grmd-m2`) submitted2026-10-17 00:02:56 EDT /04:02:56 UTC, held briefly for clean registration. qstat verifies cs505am, one>=48GB GPU, eight slots,8GB/core,43200s, email abe to configured address and correct repository/cache exports. `JOB_LOG.md` records description, submit time, estimate, recovery, pending start/end/GPU/runtime and expected paths.
- **Verification:** Source tree clean at submission, implementation unchanged from138-test verified7e3a6c0. This is job-registration documentation only; diff check applies, no numerical test rerun. Actual GPU/node/timing/results remain pending; do not claim queued/running/completed without scheduler evidence.
- **Next:** Commit/push registration, verify clean tree, release only job8153591 with qrls. No log monitoring. On user check, collect scheduler/accounting and existing run records, update JOB_LOG actuals and finish M2 only after complete smoke evidence; E10 remains unstarted.

## 2026-10-17 02:36 UTC — M2 prepared and offline verified; STOP before SCC submission

- **Work unit / branch:** `M2-pixart-gad-setup`, base DOC2 merge `238afd2`, pre-implementation protocol commit `cc6d20f`. Pulled main and read all five GAD notes before M2. HF_HOME is the user-approved `/projectnb/cs505am/students/dbeeby/hf_cache`; no SCC job submitted, no real model loading/training/sampling, no E10 or merge of unfinished M2.
- **Files / preparation:** `src/guidance_benchmark/pixart/` annotation policy, pinned-source instrumentation, atomic recovery, cache preflight and SCC smoke/sampling adapters; `scripts/active/` fetch/env/schedule/batch entrypoints; `configs/pixart/` and M2 spec/README/schedules/manifests/verification/environment freeze; `docs/PROVENANCE.md`. GAD pinned to f49dfd7f33eec1cbe107fa3e4929ca323632471c, unmodified in ignored third_party. Separate .venv-t2i built, teacher/GAD/tiny-VAE pinned snapshots cached. Official COCO annotation ZIP fetched through certificate-valid S3 path (custom host TLS failed); no images/test data. Prepared counts copied from generated manifest: {"confirmation": 256, "selection": 256, "train_prompt": 591753}. Confirmation is prepared/hashed only; preflight/smoke never reads its contents.
- **Dependency decision:** User-authorized separate T2I stack pins torch2.8.0/torchvision0.23.0 cu126, diffusers0.35.2, transformers4.57.1, accelerate0.32.0, NumPy1.26.4, remaining direct dependencies and full installed freeze. Import verification exposed the resolver's newer PyArrow requiring NumPy2; PyArrow21.0.0 satisfies datasets>=21 and imports with NumPy1.26.4. An interim20.0.0 imported but failed pip check and was replaced. Final upstream imports/parser/offline cache preflight and pip check all pass. Legacy environment/requirements untouched; no editable legacy install in T2I.
- **Code-derived decisions:** Upstream LR flag sets fake LR and student LR is divided by5; pass2e-5 for declared student4e-6. Hash-guarded in-memory instrumentation wires optimizer betas(.9,.999), skips unused GAD passes at lambda0, disables preview/validation side work, replaces incomplete upstream save/load hooks. Two-model/two-optimizer/scaler/scheduler/RNG/batch-position checkpoints every5 updates plus final20 use two atomic slots and reject source/config/software/model/data mismatches. Resume at a completed boundary cannot take an extra update, including batch32 fallback. All OOM attempts retained; matched arms use the same cumulative fallback variant. Full code/licence/config caveats in M2 README and PROVENANCE, including unresolved TDM derivation licence.
- **Schedule / reporting:** Primary upstream900-axis student [899,674,449,224] has four hidden teacher evaluations per interval; separate1000-axis model-card DPM path is explicitly different. Schedule JSON regenerates from committed helper/config without models. No assumption about public checkpoint training schedule/quality. Training records synchronized compute latency, peaks/T5 placement/rates/skipped optimizer updates; job records driver/resources/IDs/history and UTC times. Planned three individual eight-image grids plus combined grid and per-image hashes/timings; twenty-update TDM images have no quality claim.
- **Verification:** Final source snapshot unchanged through sequential two-core guard suite: **138 passed in 101.065s**, including nine M2 tests and all129 existing tests. Ruff lint/format, explicit annotation presence (ANN001/201/202), compileall, three shell syntax checks and diff check pass. Full optional ANN401 flags the intentionally dynamic upstream adapter signatures; no full mypy/pyright installed or claimed. `verification.json` records commands/hashes/versions; synthetic CPU two-model optimizer/RNG recovery and checkpoint interruption/integrity/mismatch, deterministic split/leak/idempotency, fallback order, grid rendering, schedules and instrumentation covered. All core/disk/legacy source/tests/job scripts byte-identical to main238afd2.
- **Limits / exact next step:** GPU memory, iteration latency, CUDA FP16 resume, actual OOM fallbacks, node-driver compatibility and real image pipeline remain unverified. CUDA module user-selected/TBD; no module invented. Estimate20–45min after job starts, about0.33–0.75 GPU-h including unmeasured overhead, not a measurement; request one>=48GB GPU/eight cores/12h, begin/end/abort email dbeeby@bu.edu. Task Part4 explicitly says STOP before user submits. Commit/push this branch, present exact command from M2 README, obtain user job ID/log, then update JOB_LOG/actuals and finish/merge M2 before E10. No job ID or result fabricated.

## 2026-10-15 11:38 EDT — E9 submitted; register then release

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; spec `b9d6789`, tested implementation `36c3227`. User explicitly authorized fifty more epochs, both families100→150.
- **Job / resources:** SCC accepted held `8131672` at11:38:33EDT. qstat confirms1GPU>=16GB,8cores/32GB/43200s, emailabe to configured address. JOB_LOG records submit time, checkpoint/report paths, estimate and pending actual GPU/start/end/runtime. No duplicate training job was present.
- **Verification / limits:** Parent-only guarded preflight passes all artifact/source hashes and confirms optimizer/global39100, next101, one CUDA RNG state for both.124-test/tiny-smoke/lint evidence applies to unchanged execution code; only registration docs change. No formal training while held; real confirmation/test access remains unauthorized. Estimated2–4h after scheduling from saved E8 timings; outcome and CUDA continuation pending.
- **Next:** Commit/push registration, verify clean tree, release8131672 and check initial scheduler state once; no continuous logs/monitoring. Keep branch/source stable while running. At user's next check-in record progress or actual completion/GPU/runtime, and report all outcomes without changing gates.

## 2026-10-15 02:27 EDT — E8 submitted held; approved twelve-hour budget

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; tested implementation `6db2ae1`, preregistration `ddafee1`.
- **Authorization / job:** User explicitly approved submission and emphasized restartability, then requested the available twelve-hour window. SCC accepted held job `8118391` at 02:23:41 EDT; no training started during registration.
- **Resource correction:** Original four-hour cap was a planning choice, not SCC's maximum. Official BU docs list default12h/sharedGPU48h; live `academic-gpu` queue has `h_rt=48:00:00` and includes `cs505am`. Update E8 script, pre-run compute spec, README and recorded walltime metadata to12h. An initial partial qalter replaced resource fields; restored the complete list while held. Final qstat verifies `hqw`, oneGPU>=16GB/eightcores/32GBRAM/43200s and email `abe`. No science/config/evaluator/gate changes.
- **Files / verification:** JOB_LOG and UPDATES, `scripts/run_e8_scc.sh`, E8 spec/README, metadata-only walltime constant in `capacity_experiment.py`. Existing119-test record and all protected pre-E8 paths verified; restart tests already cover both families' optimizer/EMA/dropout/global/loader/noise RNG and mismatch/corruption rejection. Resource-only follow-up passes Ruff check/format, compile, shell syntax and diff checks; no additional training/sampling smoke repeated. Earlier generated smoke evidence retains its source hashes/historical four-hour note rather than being rewritten.
- **Persistence / limits:** Atomic bounded epoch checkpoints and completed-unit caches; same-script resubmission validates inputs/config/source/spec and resumes. Queue `rerun=FALSE`: this is application-level restartability, not automatic scheduler relaunch. At most unfinished epoch/unit repeats. CUDA batch128 footprint and runtime remain unmeasured; future check-in uses actual progress. Real confirmation/test access remains unauthorized; default stops before confirmation.
- **Next:** Commit/push registration/resource adjustment, release held8118391 from a clean worktree, verify initial queue state and stop monitoring. Record actual GPU/timing/results only at user-requested check-ins; leave E8 branch open.

## 2026-10-14 17:09 EDT — E7 completed and merged; negative duration-study result

- **Work unit / branch:** E7 / `E7-mnist-longer-training`.
- **Summary:** Job `8101277` completed with registered outcome `development_no_eligible_duration_guidance`. Both teachers completed 100 epochs and every exact EMA snapshot/unguided seed evaluation. Quality improves with duration, but all six snapshots fail the unchanged quality floor; every guidance grid prospectively skipped and no eligible selection. Generated all-family/all-epoch metrics and seed variance in `experiments/E7-mnist-longer-training/summary.md`; full paired changes in the JSON report.
- **Files:** Generated summary and SHA-256 artifact manifest, `JOB_LOG.md` actual start/end/GPU/runtime, research-plan negative result and next diagnosis. Frozen execution code/spec/config unchanged; bulky outputs and all checkpoint/recovery files remain ignored with recorded hashes.
- **Provenance / completeness:** Clean executed `2d54202`; Tesla V100-SXM2-16GB on `scc-203.scc.bu.edu`, start/end 15:41:30/16:07:50 EDT, 1,580 seconds (26m20s), `failed=0`, `exit_status=0`. Verified source hashes, both 100-epoch histories, six snapshot hashes, all 18 arm-seed JSON/NPZ hashes and frozen classifier/threshold references. Selections are null; no confirmation artifacts exist. Formal run never opened confirmation; official/disk tests untouched.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-e7-complete-mpl .venv/bin/python -m unittest discover -s tests` — 105 passed (78.825s). Compile/shell/diff checks passed; scheduler accounting matches saved clean context. Remote main `99fee6d`, experiment `2d54202` verified. Recording results used only existing text/JSON/hash reads; no new model calls or formal jobs.
- **Decision / limits:** Duration helps these measured proxies but does not clear the registered handoff. Do not extrapolate improvement into guaranteed success or treat generation-seed variance as training replication. Preserve E6/E7 negative results and quality thresholds. Diagnose saved rejection components/images and training histories before registering an architecture/objective/sampler repair; no response training or automatic new submission.
- **Commit / merge:** Result record `67f4e71`, merge `7a7d6fe`. Main is clean and identical to the full-suite-tested experiment tree; diff checks passed. This branch follow-up records the verified merge reference and fast-forwards main.
- **Next step:** Diagnose existing saved outputs/histories under a separately registered bounded work unit before selecting a further teacher repair. Await user's direction; no new job submitted.

## 2026-10-14 15:38 EDT — E7 submitted; registration before release

- **Work unit / branch:** E7 / `E7-mnist-longer-training`.
- **Summary:** SCC accepted held job `8101277` (`grmd-e7`) from clean pushed implementation `3f53cd4`, under the user's approval for the longer teacher study. Preregistered spec `40e392f`; E6/A5 evidence and gates unchanged.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`; one >=16 GB GPU/eight cores/32 GB RAM, 4h ceiling, estimated 20--60min after scheduling. Epoch recovery and begin/end/abort email to the configured address.
- **Verification:** Full 105-test suite passed; final five E7 tests, compile/shell syntax/diff checks passed. Scheduler confirms project/cwd, GPU/memory/eight slots/14400-second ceiling and `mail_options=abe`. Submission timestamp verified in America/New_York. Tree clean at submission; no formal metrics yet.
- **Next step:** Commit/push registration, release hold and verify initial queue state. Keep branch open while running and await user-requested check-in; then record actual GPU/runtime and all generated outcomes before merging. No automatic response experiment.

## 2026-10-14 11:46 EDT — A5 completed and merged

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary:** Job `8089809` completed successfully with registered outcome `real_proxy_lower_bound_meets_gate`. Generated `analysis/A5-mnist-quality-proxy-audit/summary.md` records real membership/bounds and every saved arm's component rates/variance. The real-data baseline supports the quality floor; generated-image rejection remains substantial under both confidence and pixel-membership proxies.
- **Files:** Generated summary and artifact manifest, `JOB_LOG.md` actuals, research-plan next teacher-quality study. Frozen spec and execution code unchanged; report and figure remain ignored with SHA-256 references in manifest.
- **Provenance / completeness:** Clean executed `1a25e12`, 5,000 real development images and all 78 saved E6 units. NVIDIA Tesla V100-PCIE-16GB on `scc-q26.scc.bu.edu`; start/end 11:35:57/11:36:36 EDT, 39 seconds, `failed=0`, `exit_status=0`. No learned-model calls, sampling, training, confirmation/test reads or threshold changes.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-a5-complete-mpl .venv/bin/python -m unittest discover -s tests` — 100 passed. Compile/shell syntax/diff checks passed. Accounting agrees with saved clean context. Remote main `624bf5c`, branch `1a25e12` verified.
- **Decision / limits:** Follow the preregistered positive-real-baseline interpretation: register a teacher-quality study with frozen classifiers/proxies and development-only selection before more response learning. Real joint quality is a conservative bound, not a measured confidence conjunction or a perceptual validity guarantee. E6 remains failed.
- **Commit / merge:** Results `849f178`, merge `2f3d560`; clean merged tree/diff verification and identical tested execution tree. This branch follow-up records the merge reference and fast-forwards main. Presentation branch remains separate.
- **Next step:** Specify the bounded teacher-quality study (training duration and/or sampler accuracy) before any new training or generation. No new job submitted during this check.

## 2026-10-14 11:30 EDT — A5 submitted; registration before release

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary:** SCC accepted held job `8089809` (`grmd-a5`) from clean pushed implementation `acf7319`, following the user's `next` request. E6 negative results are merged; no new training or sampling submitted.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`; one >=16 GB GPU/four cores/16 GB host RAM, 15min cap, expected 1--3min. Per-batch recovery and configured begin/end/abort email.
- **Verification / limits:** Full 100-test suite and final four audit tests passed; compile/shell/diff checks passed. Scheduler confirms project/cwd, GPU/memory/four slots/900-second cap and `mail_options=abe`. Clean source before held submission. No actual A5 evidence yet; preserve E6's negative result.
- **Next step:** Commit/push registration, release/verify initial queue state, and await the user's requested check-in. Leave A5 branch open until complete generated audit evidence is recorded and merged.

## 2026-10-13 17:44 EDT — E6 submitted; metadata registration

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Submitted held job `8070857` (`grmd-e6`) via SCC login node from clean, pushed implementation `084de5a`, under the user's `ok do all` authorization. A4 is completed/merged; no other formal run submitted in this turn.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`. One >=16 GB GPU, eight CPU cores, 32 GB host memory, 4h ceiling, provisional 20--90min runtime; configured begin/end/abort email and epoch/unit recovery.
- **Verification:** Full suite 96 passed; compile/shell syntax/diff checks passed. Only the two official MNIST training resources downloaded; source checksums verified, separate fixed partition archives prepared. Scheduler verifies project/cwd, GPU/memory/8 slots/14400-second ceiling and `mail_options=abe`. Source clean before submission; held while job ID metadata is committed.
- **Limits / next:** No formal E6 metrics yet. Commit/push registration, release hold, verify initial queue state, then await requested check-in. Leave branch open until complete results are recorded and reviewed against the frozen calibration gates; no automatic response run.

## 2026-10-13 16:01 EDT — Completed and merged

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Job `7999572` completed Oct 9 with `failed=0`, `exit_status=0`. All three preregistered conditions pass. Selection was lambda 1.0, epoch 20. Full generated metrics and seed variance are committed in `experiments/E5-window-response/summary.md`, including the weak absolute learned validity and large oracle gap.
- **Files:** Generated summary and small artifact manifest under `experiments/E5-window-response/`; `JOB_LOG.md` completion actuals; `docs/RESEARCH_PLAN.md` E5 result and next recommendation. Frozen specification and execution code are unchanged.
- **Provenance / completeness:** Clean executed commit `8afa394`; all four weights have 20-epoch histories, training cache count 10,000 and development count 200. Confirmation seeds 83/89/97 and fresh target seed 9909 match registration. Start/end Oct 9 18:47:01/18:50:44 EDT, 223 seconds, `scc-201.scc.bu.edu`, one Tesla V100-SXM2-16GB. Original 2--9h estimate was substantially too high; measured completion is verified by accounting and the full report, not inferred from partial progress.
- **Verification:** Full supported suite: `MPLCONFIGDIR=/tmp/grmd-e5-completion-matplotlib .venv/bin/python -m unittest discover -s tests` — 76 tests passed. Compile, shell syntax and diff checks passed. Accounting confirms successful exit; saved report confirms clean provenance and registered conditions. Report/model SHA-256 values recorded in artifact manifest. Remote main remains `f6885a5`; E5 remote matches local pre-results `8afa394`.
- **Decision / limits:** E5's formal relative gate passes and permits separate approximate-state registration. Learned validity remains far below the full-window oracle, while scalar validity is also low. Recommend first diagnosing existing invalid outputs under a new analysis specification; do not quietly add an absolute-quality condition to the completed gate. No speedup or practical-quality claim, no confirmation tuning, no new job submitted.
- **Commit / merge:** Results commit `5d761f3`; merged into main as `94aef80`. Merge verification: clean worktree and diff check; identical execution tree to the branch with 76 passing tests. This branch follow-up records the merge reference and is fast-forwarded into main. Presentation branch remains separate.
- **Next step:** Register a bounded analysis of E5's saved invalid outputs and oracle gap with no new model calls. Use that evidence before deciding whether to repair validity or proceed with the frozen model to approximate states.

## 2026-10-09 18:45 EDT — Submitted held; release pending

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Job `7999572` (`grmd-e5`) accepted via `scc1` from clean implementation `73ec505`. The earlier overnight turn was interrupted after implementation commit, before pushing/submitting; no E5 job ran overnight. The user's status check resumes the previously authorized submission, and queue inspection confirmed no existing E5 job.
- **Files:** `JOB_LOG.md`, `UPDATES.md`; registered protocol and verified implementation unchanged. Spec `55a614d`; implementation `73ec505`; branch pushed.
- **Budget / recovery:** One >=16 GB GPU, eight CPU cores, 32 GB host memory, twelve-hour limit; expected 2--9h after scheduling. Per-batch generation and per-epoch training checkpoints; begin/end/abort email to configured address.
- **Verification:** Clean worktree before submission; prior full suite 76 passed, compile/shell syntax/diff checks passed. Scheduler confirms cwd, `cs505am`, one GPU >=16 GB, 8 slots, 4 GB per core, 43200-second ceiling, and `mail_options=abe`. Submission held until metadata is committed. No training/evaluation performed during this status check.
- **Known limits:** No formal E5 results yet. Earlier estimate did not account for the interrupted submission; actual walltime begins when scheduled.
- **Next step:** Commit/push metadata, release job `7999572`, verify initial scheduler state, then wait for the user's next requested check-in. Keep experiment branch open until results are complete.

## 2026-10-09 01:05 EDT — Implemented and verified; submission next

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Implemented the preregistered window-policy response experiment, atomic batch pair caches, per-epoch training recovery, development-only selection and fresh confirmation. Learner input is only state/first impulse at 0.16; future gradients enter targets only. No formal job submitted yet.
- **Files:** New `src/guidance_benchmark/window_response.py`, `scripts/run_e5_scc.sh`, `tests/test_window_response.py`. `response.py` accepts an injected pair provider, immutable recovery provenance and epoch callback; default E2 mechanics/checkpoint configuration remain unchanged. Spec committed before implementation as `55a614d`.
- **Recovery / provenance:** Cache each pair-generation batch; validate target/ID, source/spec/input/configuration hashes and artifact checksums. Record library versions and each attempt's Git state; permit documentation-only commit changes when execution hashes are identical. Freeze selected checkpoint/training report hashes before confirmation generation. Cache raw confirmation outputs and per-sample evaluator records by seed. Script uses clean-tree enforcement, deterministic cuDNN settings, configured begin/end/abort email and a twelve-hour ceiling.
- **Verification:** Narrow E5 suite: 10 tests passed. Full supported suite: `MPLCONFIGDIR=/tmp/grmd-e5-matplotlib .venv/bin/python -m unittest discover -s tests` — 76 tests passed. Includes bitwise E4 endpoint/first-impulse equivalence, first-gradient-only input, global-noise ordering across cached batches, interruption/resumption, input/corruption rejection, raw unclamped MSE, denominator counts, population std and inclusive validity gate, actual tiny training/no-eligible stop, complete confirmation plumbing and frozen selection, source changes, partition/checkpoint rejection, and exact provider-based epoch recovery. Compile, shell syntax and `git diff --check` passed. No formatter/linter/type-checker is configured in this repository.
- **Known limits:** Formal GPU training has not run; 2--9h estimate is provisional. A passing relative gate does not establish absolute useful learned control or inference speedup. Confirmation and raw training artifacts remain ignored.
- **Next step:** Push clean branch, submit one held E5 job under the user's overnight authorization, register scheduler/job metadata, release, and leave runtime/results for the user's next requested check-in.

## 2026-10-09 00:04 EDT — Completed and merged

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Job `7975143` completed successfully (`failed=0`, `exit_status=0`) with registered outcome `hidden_intervention_viable`. The smallest passing hidden guidance window is `long` at total strength 1600. The slide and full-guidance arms pass; single and short fail the CSR threshold. All selections, confirmation metrics and seed variance are in the generated `experiments/E4-teacher-control-headroom/summary.md`; no response model was trained by E4.
- **Files:** Generated summary and artifact manifest in `experiments/E4-teacher-control-headroom/`; completion status only in the frozen spec; `JOB_LOG.md` actuals; `docs/RESEARCH_PLAN.md` completed stage and next gate. Bulky artifacts remain ignored.
- **Run provenance:** Clean executed commit `cad1197`, development seeds 103/107/109, confirmation seeds 71/73/79, fresh target seed 8808. Scheduler start/end Oct 8 23:34:03/23:35:40 EDT, 97 seconds, host `scc-506.scc.bu.edu`, one NVIDIA L40S. Experiment-command runtime 67.151399 seconds. Artifact hashes and source paths are recorded in the manifest.
- **Verification:** `.venv/bin/python -m unittest discover -s tests` — all 66 tests passed. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e4_scc.sh`, and `git diff --check` passed. Generated summary read directly from the saved report; report confirms clean tree, job ID and hardware. Remote main matches local `1452a3f`. No new formal run or job was submitted during this check.
- **Decision / limits:** Follow E4's preregistered positive path: prefer the passing guidance window over the translation-specific slide. E1/E2 remain failed; approximate-state work remains blocked. E4 confirmation cannot be used for later tuning.
- **Commit / merge:** Results commit `447d52d`; merged into main as `f799c7b`. Merge verification: clean main worktree, `git diff --check` passed; the merge has the identical tree to the branch on which all 66 tests passed. Presentation branch remains separate. This branch follow-up records the merge reference and is fast-forwarded into main.
- **Next step:** Register a separate oracle-state response experiment for the long guidance window with fresh confirmation and the original response MSE/CSR/relative-validity gate. Do not start that run as part of this status check.

## 2026-10-08 23:30 EDT — Submitted held; release pending

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** User authorized formal submission. Job `7975143` (`grmd-e4`) was accepted via SCC login node `scc1` at 23:30:06 EDT, from clean implementation commit `beb5934`, held until this metadata is committed.
- **Files:** `JOB_LOG.md`, `UPDATES.md`; registered protocol and implementation are unchanged.
- **Resources:** Project `cs505am`, one GPU >=16 GB, four CPU cores, 32 GB host memory, one-hour ceiling. Estimated runtime 3--15 minutes after scheduling. Begin/end/abort email to `dbeeby@bu.edu` verified in scheduler metadata.
- **Verification:** Clean worktree before submission; scheduler verified working directory, resources, script, project, and email. `git diff --check` passed. Existing implementation verification records 66 passing tests; no code changed for submission.
- **Known issues:** Local scheduler lookup failed because the interactive node's directory service is unavailable; login-node submission succeeded. No experiment results yet.
- **Next step:** Commit and push metadata, release job `7975143`, then wait for the user's next check-in. Record actual host/GPU, runtime, exit status, and generated results after completion.

## 2026-10-23 — E12 scheduling verification provenance clarified

- **Branch / commit:** E12-pixart-student-baselines after707f023. An additional digest check against original pre-presentation verification failed on historical E11 viewer artifacts,which earlier presentation commits intentionally updated. This was a comparison-baseline mismatch,not a new executable change.
- **Verification:** Every file in that earlier frozen manifest now byte-compared with scheduling preregistration863f631; all match. scheduling-verification.json records checked count and pre-existing presentation differences. Default lint/format,shell syntax and diff checks pass;231-test suite and CPU smoke evidence unchanged. No jobs submitted; requested metric clarification still pending.
- **Next:** Settle metric amendment,then register/test it before replacement submission. No protected data,model runs,push or unrelated edits.

## 2026-10-17 — M2 allocated: pinned PixArt/GAD setup, no submitted job

- **Work unit / branch:** Allocate `M2-pixart-gad-setup` from clean fast-forwarded main `238afd2`; all DOC2 notes read before M2. User supplies cache preference under their cs505am storage; choose and create `/projectnb/cs505am/students/dbeeby/hf_cache` (explicit sandbox permission) and pass it via HF_HOME.
- **Protocol / acceptance:** Register `experiments/M2-pixart-gad-setup/spec.md` before implementation/smokes:20-iteration matched +/-GAD timing/memory pipeline, frozen COCO annotation prompt policy, eight-prompt grids, ordered OOM fallback, validated atomic recovery. No scientific guidance/evaluation, response model, confirmation/test or SCC submission.
- **Provenance / dependencies:** Git remote verifies GAD full SHA `f49dfd7f33eec1cbe107fa3e4929ca323632471c`. External checkout only in ignored third_party/GAD; no copied training code in src, TDM licence gap retained. Separate .venv-t2i and user-authorized pinned T2I dependencies; legacy environment unchanged. Model/CUDA/runtime evidence still pending.
- **Next:** Commit protocol, fetch/read pinned upstream, implement/test setup/data/smoke adapters and exact schedule account, prepare batch script and stop for user submission. Do not start E10 or merge unfinished M2.

## 2026-10-16 — DOC2: GAD background research notes committed

- **Work unit / branch:** `DOC2-gad-research-notes`, from main `7c399ae`; docs-only, added at the user's request.
- **Files:** `docs/research/gad/` holds the README index, `report.md`, `paper_method_experiments.md`, `code_availability.md` and `single_gpu_feasibility.md`. They cover the GAD paper (arXiv 2606.01651), public code/weights (`Hannah1102/GAD`, `Hannah1102/GAD-PixArt-XL-2-512x512`), the TDM licence gap, COCO vs JourneyDB prompts, and single-GPU 48 GB feasibility.
- **Caveats:** this is literature/code review only, with no runs. Wall-clock and memory figures not quoted from the paper are estimates that M2 must measure. The paper does not state the GPU count, global batch or CFG scale.
- **Verification:** docs-only; no code, results or protected files touched.
- **Next:** M2 PixArt setup reads these notes. `HF_HOME` is still to be supplied by the user.

## 2026-10-16 — DOC1 merged and verified; next-stage inputs pending

- **Work unit / branch:** `DOC1-close-mnist-track`; result `9ca8c5a`, merge `f1bbd92e86fd21b07b577b4c92875b970ba4154a`. Housekeeping already merged as `f7e256d` and published via `bb2404d`.
- **Verification / state:** Merged main tree exactly equals the verified DOC1 tree; diff check passes. Docs-only change preserves execution code and all historical evidence.17 copied rows/seven source digests/local links verified; prior129-test full-suite evidence applies to byte-identical code. No new job, model call, dependency or protected archive access.
- **Next:** Publish this merge-reference handoff to main and the DOC1 branch. M2 PixArt setup is next, not built yet: the required GAD background notes are missing from their task-specified paths, and HF_HOME must be supplied by the user. Pending asynchronous question requests both. Do not start E10 or submit any SCC job. Preserve the presentation branch and all results.

## 2026-10-16 — DOC1 verified: MNIST track closure documented

- **Work unit / branch:** `DOC1-close-mnist-track`, clean base `bb2404d`; docs-only acceptance met.
- **Files / outcome:** `docs/decisions/0001-close-mnist-track.md`, research-plan closed MNIST sequence/PixArt spec-pending stage, STAGES disk Stage4 complete through E5 and real-image Stage4 pending PixArt. Decision preserves E9 RF unguided pass versus failed guidance, DDPM failure, all earlier negatives, E9 preregistration, original population/sample std discrepancy and bounded reopening conditions.
- **Verification:** Under sequential two-core guard,17 copied numerical rows exactly match committed summaries, seven source SHA-256 values match current and base Git blobs, all local document links resolve, diff check passes. Source/tests/scripts and experiment/analysis records are byte-identical to the reviewed merged baseline; existing full129-test/Ruff evidence remains valid. No code changes or unnecessary model/test reruns for this docs-only unit. No existing archive/weight reads, dependencies or scheduler jobs.
- **Next:** Commit and merge DOC1 as authorized, verify identical main tree, record merge reference and publish. Before M2, obtain the task's required GAD background notes (named reports file and research_notes directory absent; broader Markdown filename search found neither) and the user-provided HF_HOME path. An asynchronous text question is pending; M2 has not started and no download/run is authorized by this docs merge.

## 2026-10-16 — DOC1 allocated: close MNIST and record the next real-image stage

- **Work unit / branch:** Allocate `DOC1-close-mnist-track` from clean published main `bb2404d`, after approved REFACTOR2 merge `f7e256d` and verified handoff.
- **Scope / acceptance:** Docs only: decision0001 covers E6–E9/A5–A7 with programmatically copied committed-report rows, preserves the RF teacher versus guidance distinction, E9 preregistration and population/sample std disclosure, reasons for moving to PixArt and bounded reopening conditions. Research plan closes MNIST and marks PixArt spec pending; STAGES marks disk Stage4 complete via E5 and real-image Stage4 pending PixArt headroom.
- **Preservation:** No code, experiment/analysis artifacts, evaluators, thresholds, splits, dependencies or jobs changed. Source digests in decision record; no model/runtime archive/confirmation/test reads.
- **Next:** Check every copied row/source digest, Markdown links, unchanged code and diff; retain the existing129-test evidence for byte-identical code, commit/merge/publish this docs-only unit. M2 awaits the named background notes/cache location and its own unit.

## 2026-10-16 — REFACTOR2 merged and verified

- **Work unit / branch:** `REFACTOR2-repo-layout`; user-approved merge `f7e256d4b6ceef06578f5479c5b19017d7a8629a` of reviewed branch `120c6fd` (result `1a053e4`).
- **Verification:** Main tree exactly matches the reviewed/verified unit tree; diff check passes and all129-test execution-source hashes remain unchanged. Existing lint/format/two-track numerical equivalence evidence applies; no unnecessary numerical rerun for a documentation-only approval/merge.
- **Next:** Fast-forward this merge-reference handoff to main and publish both branches. Start DOC1 from clean updated main; retain tags, all artifacts and presentation branch. No SCC submission or protected data access.

## 2026-10-16 — REFACTOR2 merge approved

- **Work unit / branch:** `REFACTOR2-repo-layout`; reviewed result `1a053e4`. User explicitly approves the required merge stop.
- **Verification:** Clean branch matches origin; main remains remote-verified `d9b7272`. Every full-suite source/test digest still matches the129-test verification record; final paired smoke hashes and static checks remain valid. No execution changes since review.
- **Next:** Commit approval handoff, merge without rewriting history, verify identical main tree, record merge reference on this unit branch, and publish main. Then start DOC1 from clean merged main. No jobs, downloads or protected data access.

## 2026-10-16 — REFACTOR2 verified; STOP for merge approval

- **Work unit / branch:** `REFACTOR2-repo-layout`; implementation `0219e64`, final verification-tool source `6549d028cd8ddd3c6948e4126b2c98efe40db0af`. Main remains `d9b7272`; presentation branch untouched. No DOC1/M2/E10 work started.
- **Outcome / files:** Core/disk/legacy MNIST layout complete. Inventory136 original files (core=15, disk=41, mnist-legacy=80, dead=0); full classification/import/job table, before/after trees, path-pin audit, source/export map and review at `docs/housekeeping/`. All16 annotated reproduction tags documented in `docs/REPRODUCING.md`; A4/A6 are disclosed source snapshots, A2 abandoned presentation skipped. Root CPU guard retained by AGENTS requirement; recursive package root retained because it already covers subpackages.
- **Verification:** Final sequential two-core full suite **129 passed (102.328s)**; source/test/guard bytes verified unchanged since suite execution. Import/help checks include legacy and archived helper parsers, no-input closed-run rejection, original pinned Git blobs and relocated-tree failure. Ruff lint/format/annotation, compileall, all12 shell syntax and diff checks pass. Full static type checker unavailable; no dependencies installed.
- **Numerical comparison:** Identical final-driver pipelines at detached pre-layout tag vs current source; disk SHA `613db418e7457a35a02456d6abec645620798cb3f6463c9d7843df8454acb20e`, MNIST SHA `f31cbdc477662b59ba4cfb8436764048a6e90878df75d4c7545d30ff28f0a8bc`. Arrays, model/RNG states/history and numerical metrics hashed; timing/provenance excluded. Exact commands/config/code hashes, seeds/software/UTC durations/CPU limits in `smoke-comparison.json` and individual records; all source hashes stable during comparisons. First dirty state after outputs reflects verification records, not changed execution source.
- **Preservation / limits:** All74 historical records audited: non-Python artifacts unchanged, specs/summaries only STATUS headers. Original executable modes restored. No existing datasets/weights, real confirmation/test archives, model downloads, full training or SCC jobs accessed/executed; JOB_LOG unchanged because no scheduler submission. Cross-hardware formal replay not performed or claimed.
- **Next / required reply:** Commit/push final evidence and tags; STOP before merge exactly as requested by `agent-prompt-housekeeping-and-pixart.md:136`. Ask user to review classification, trees, tags and verification and approve merging. Only then merge/verify main and start DOC1.

## 2026-10-16 — REFACTOR2 final code verification and comparison-driver cleanup

- **Work unit / branch:** `REFACTOR2-repo-layout`, implementation `0219e64`; no merge and no later unit started.
- **Verification:** Final sequential two-core full suite **129 passed in102.328s**, including package imports, all help parsers, archived helper help, early closed-run rejection before archive/weight access, original frozen-blob validation and live-tree rejection. Prior comparison matched disk and MNIST numerical digests at the exact detached pre-layout tag and modern tree.
- **Final cleanup:** Restore original executable bits on relocated scripts. Refine the standalone comparison fixture to use the correct response channel axis and record UTC/software/seeds; rerun both old/new comparisons with the identical final driver before collecting final evidence. Broaden inventory to include flat/package test-helper imports and source-pin occurrences; no numerical package changes after the full suite. Ruff/compile pass.
- **Records / limits:** Readme/reproduction/review tables document all paths, tags and A4/A6 limitations. All original non-Python historical records remain unchanged except requested STATUS headers. No runtime data/checkpoint read, new dependency, SCC job or scientific threshold change.
- **Next:** Commit this verification-tool/metadata cleanup, perform the final sequential comparisons/static/artifact checks, save verification.json, commit/push branch plus tags, and STOP for merge review as requested in the task file.

## 2026-10-16 — REFACTOR2 implementation ready for final numerical comparison

- **Work unit / branch:** `REFACTOR2-repo-layout`; base/tag `repo/pre-layout` at `d9b7272`. Historical annotated tags E1–E9 and A1/A3–A7 created before moves; A4/A6 source-snapshot caveats and skipped A2 documented. Root user task file retained unchanged.
- **Changes:** Shared device/model/persistence/provenance/plotting/statistics exports in core; disk reference code retained as disk; MNIST modules/tests under legacy/mnist; thin public CLI and root CPU guard retained. Archived job scripts name historical tags and stop before input/environment access. Closed formal loaders/commands reject relocated sources; fresh synthetic source lookup resolves new paths. No hash pins or registered metrics/seeds/gates changed.
- **Records:** Only STATUS headers added to experiment/analysis specs/summaries; 74 historical records audited (JSON/PNGs unchanged). Superseded plans moved unchanged to docs/archive. README/STAGES/packaging map updated; full inventory, path-pin audit, relocations and reproduction guide saved. Original frozen checks now additionally verify original Git blobs and reject the relocated tree; assertions not weakened.
- **Verification:** Sequential two-core suite129 passed107.906s after fixing two relocated test imports; subsequent formal-boundary/helper argument-parser additions pass both entrypoint tests1.657s. Ruff lint/format pass for src/tests/scripts/experiments. Final full-suite rerun and identical-driver pre/post numeric comparisons still pending; no type-checker dependency installed. No real archives/models, formal training or SCC jobs used.
- **Next:** Commit implementation, run final sequential verification/smokes from committed source and save hashes/results, then push review branch/tags. STOP before merge for user approval; DOC1/M2/E10 remain unstarted.

## 2026-10-16 — REFACTOR2 allocated: behavior-preserving layout and historical reproduction

- **Work unit / branch:** Allocate `REFACTOR2-repo-layout` from remote-verified main `d9b7272`; user task file preserved. Earlier interrupted sessions left only inventory drafts; no scientific run or source move completed.
- **Scope / acceptance:** Inventory all requested files/import and job edges, tag completed historical runs before moves, organize core/disk/legacy MNIST, preserve artifacts and frozen pins, maintain entrypoints and tiny pipelines, run full sequential two-core verification. Stop before merge for explicit review; do not start DOC1/M2/E10 yet.
- **Files / decisions:** `docs/housekeeping/` inventory and review, `docs/REPRODUCING.md`, source/scripts/tests layout, archive superseded plans, README/STAGES/package metadata. Historical pins must reject relocated sources. No dependencies, heavy jobs, model downloads or protected data access.
- **Tag caveat:** A4/A6 lack clean execution snapshots in UPDATES: use explicitly labeled result/source snapshots, never invent execution commits. A2 is an abandoned presentation allocation and is skipped. Historical reproducibility limitations remain disclosed.
- **Next:** Finish pre-move tiny synthetic baseline checks, move code/imports with documented shared exports, verify unchanged numerical hashes/full suite and commit/push review branch. User must approve the merge per the supplied task STOP marker.

## 2026-10-15 — A7 complete: saved guidance tradeoff documented

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; scope `5621cff`, implementation `fe99436`, clean final collection `c40db4c`. No model/evaluator calls in analysis; no dataset/checkpoint/confirmation/test access or new scheduler job.
- **Findings:** At largest-CSR setting t0.3-s0.1, CSR 0.078000→0.141333, quality 0.807333→0.622000; confidence-pass change -0.128000, membership change -0.110667. Confidence-only is the largest lost-quality stratum averaged over all settings; strong guidance harms both components. Late weak guidance preserves quality with negligible CSR gain. No nonfinite outputs. Saved endpoints do not identify an internal-gradient bug or establish more epochs as the fix. Rounding-edge quality failure disclosed separately from independently failing CSR gain; E9 frozen gates unchanged.
- **Files:** `analysis/A7-e9-guidance-diagnosis/summary.md`, detailed per-seed/component/paired/class `report.json`, two all-setting plots, twelve fixed first-six paired grids, source/output manifest and verification.json; reusable file-only source/static tests. All39 RF saved output pairs validated against committed E9 pins; DDPM report-only context.14 PNGs at300dpi/white background; reviewed corrected target/prediction/status labels. No changes to E1–E9 execution paths. Research plan links diagnosis.
- **Verification:** Final sequential two-core full suite **127 tests passed (105.764s)**; plot-spacing-only adjustment subsequently verified by successful clean-source file collection and visual review. Ruff lint/format/annotation and compile pass; full static type checker unavailable. Hash manifest checked for every permitted input/output; analysis started with clean source and CPU affinity2. Sample std in A7 explicitly distinguished from E9 population std.
- **Commit / merge:** Final results `158554a`; merge `a8aeef3b30928fe5c9509dd546f2a00a18ba9bd0`. Main tree matches the reviewed A7 result tree; output-manifest hashes verified after merge. This branch handoff records the merge and fast-forwards main.
- **Next:** Stop: diagnosis saved; no automatic repair/training/guidance/confirmation run. A future change requires a separate preregistered protocol and user authorization.

## 2026-10-15 — A7 saved diagnosis collected; final figure review

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; analysis execution `fe99436`, source tree clean before outputs; affinity/pools2.
- **Evidence:** Read only pinned39 RF NPZ/JSON pairs, E9 report/state/manifest. All paired identities/targets/teacher hashes and reconstructed quality/CSR/components/histograms agree; no nonfinite outputs. Save report, all-setting summary, two trend/transition figures and twelve first-six paired grids.
- **Findings:** Confidence-only is the largest lost-quality stratum averaged over settings; both confidence and membership deteriorate with strong guidance. Late weak guidance preserves quality but barely changes CSR. A near-floor float32 quality decision is disclosed; that setting independently fails CSR, so the handoff failure does not depend on rounding. No claim identifies internal gradients or proves that more training fixes this.
- **Visual correction / next:** Increase paired-grid height/padding after review found cramped second-row labels; this changes plotting only. Commit collected evidence/code, finish current sequential verification, regenerate figures from committed clean source, then commit final manifest and merge. No models/evaluator calls in analysis, no archives/checkpoints read, no SCC/new jobs.

## 2026-10-15 — A7 file-only diagnosis implemented and verified

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; scope registration `5621cff`, prior E9 merge `12fa2cc`.
- **Files / behavior:** New `guidance_saved_diagnosis.py` and static-array tests. Pinned39 RF output pairs (three controls plus36 guided), quality-component reconstruction, fixed-seed row pairing, quality/CSR/match losses and gains, class histograms and all-setting plots/first-six grids. Frozen gate decisions use original unrounded JSON means; no model/data/checkpoint imports or reads in analysis.
- **Verification:** Sequential two-core full suite127tests passed87.979s; final report/metadata-only refinements followed by all3 targeted tests passing0.251s. Ruff lint/format/annotation checks and compile pass. Existing full static type checker unavailable; no dependencies added. No actual output analysis executed yet.
- **Discrepancy:** E9 spec says sample std but frozen engine computes population std. A7 explicitly uses sample std and labels original convention; preserve E9 means, artifacts and frozen decisions. Near-floor float32 rounding is reported separately from genuine CSR gate failure.
- **Next:** Commit code, then run file-only collection from clean source under two-core guard; inspect figures, save generated evidence and limitations, commit/merge. No SCC job, training, sampling, evaluation, new settings or protected archive access.

## 2026-10-15 — A7 registered: saved E9 guidance diagnosis only

- **Work unit / branch:** Allocate A7 / `A7-e9-guidance-diagnosis` from clean main after E9 merge `12fa2cc1da95d86c9454b2733ddf68713f2afa96`. Completed E9 source124-test hashes verified; result branch published.
- **Scope / acceptance:** User authorizes only saved-output diagnosis and saving findings. Register fixed all-setting RF component, paired-row transition, class and first-six grid analysis in `analysis/A7-e9-guidance-diagnosis/spec.md`. DDPM report-only context. No model/evaluator calls, new samples/training, dataset/confirmation/test/checkpoint reads or scheduler jobs.
- **Next:** Implement/test file-only reader and reporting, commit code then collect from pinned E9 outputs under two-core guard. Save all-setting evidence/limits, verify, commit and merge A7. No new dependencies or scientific changes.

## 2026-10-15 — E9 final merge before authorized saved-output diagnosis

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; completed result `6298854`. User requests saved-output diagnosis only.
- **Verification:** All execution/test/helper hashes still match the124-test full-suite record; subsequent changes only results/docs. Both150-epoch histories, preserved100-epoch prefixes/controls and66 unit pairs verified. No need to repeat unchanged numerical checks.
- **Next:** Merge completed E9, record merge reference, then allocate A7 for saved RF guidance component/paired-transition diagnosis. No new run, model/evaluator call, training or protected archive read.

## 2026-10-15 — E9 completed: RF teacher passes, guidance handoff fails

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; clean executed `293247e5a6f92ba95d2b54f1bb97cb2d04b3597b`, job8131672.
- **Outcome:** RF epoch150/100steps unguided quality 0.807333 ± 0.001886 passes teacher quality/coverage, paired quality gain +0.032667. All12 RF guidance settings fail the frozen combined gates: maximum CSR gain 0.063333 (<0.10), with quality 0.622000 at that setting. DDPM best150-epoch quality 0.776667 ± 0.008994 (100steps) stays below0.80; its guidance skipped. Run status `development_no_eligible_teacher_guidance` refers to joint handoff, not RF unguided eligibility. No real confirmation/test archives or response training.
- **Resources / actuals:** Oct15 11:40:46–13:31:22EDT;6636s (1h50m36s), one Tesla V100-SXM2-16GB on scc-202,8cores/32GB/12h request, actual affinity/pools8 and inter-op1. Scheduler failed0/exit0; no restart required. Both trajectories reached150, preserved first100 history and full continuation state.
- **Files / verification:** JOB_LOG actuals, generated E9 summary/result-manifest, README/research plan completed state. Saved report/selection/source hashes, both150-epoch histories, four snapshot hashes and all66 JSON/NPZ output pairs checked using file-only reads; no model/evaluator/archive decoding. Existing124-test evidence applies to unchanged execution code. No new source/dependency/gate/split changes or new run.
- **Next:** Commit/push completed result record; leave E9 branch for review. No automatic follow-on, confirmation or threshold relaxation. Discuss a separately preregistered RF guidance diagnosis/repair before further training.

## 2026-10-15 — E9 verified and ready for approved submission

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; preregistration `b9d6789`, E8 merged `2542589`/handoff `d0ed4fe`.
- **Files / behavior:** New `capacity_extension.py` and SCC script reuse unchanged E8 training/evaluation engine through a separate bounded config and validated state-import adapter. Both full epoch100 states continue101–150 in an isolated root; current model/AdamW/EMA/RNG/global step/history preserved. Epoch100 control bytes retained; generated paired100→150 metrics and explicit parent/source/spec lineage. Atomic per-epoch recovery, idempotent import and cached replay. Default has no confirmation flag and always stops before real confirmation.
- **Verification:** Sequential two-core full suite **124 tests passed (94.848s)**, including tiny synthetic end-to-end continuation/interruption/replay. Both-family continuation matches uninterrupted model/EMA/optimizer/RNG exactly; mismatches, corrupted parent/child fingerprints, interrupted import and CUDA RNG count rejection tested. Frozen E1–E8 paths all match. Parent-only preflight verifies both checkpoint hashes, next_epoch101, optimizer/global39100 and one CUDA RNG state. Ruff lint/format/annotation checks, compile/shell/diff pass. Full static type checker unavailable; no dependencies added. Evidence in E9 verification.json, parent-preflight.json and ignored runs/e9-verification.log.
- **Compute / limits:** Saved E8 timings generate2.06GPU-hour unguided planning estimate;3.43 including heuristic conditional guidance allowance, on comparable V100. Plan2–4h after scheduling,12h maximum,1GPU>=16GB/8cores/32GB/email bea. Cross-GPU numerical identity, actual GPU continuation and quality improvement remain unverified. No real confirmation/test archive opened.
- **Authorization / next:** User explicitly authorizes training fifty more epochs and prior direct SCC submissions; use verified SSH access despite stale AGENTS note that this session cannot reach SCC. Commit/push tested code, submit held, record JOB_LOG/UPDATES then release from clean tree. No continuous monitoring or automatic confirmation/submission.

## 2026-10-15 — E9 preregistered: fifty-epoch exact continuation

- **Work unit / branch:** Allocate E9 / `E9-mnist-150-epochs` from clean merged main `d0ed4fe`; E8 merge `2542589`.
- **Authorization / protocol:** User authorizes both teachers100→150. Register spec before implementation/execution: preserve optimizer/model/EMA/RNG, settings, frozen E6 evaluation and paired seeds; isolated child lineage and epoch100/150 comparison. Existing E1–E8 sources and parent checkpoints remain immutable. Default stops before real confirmation even on development pass.
- **Budget / next:** One GPU>=16GB, eight cores/32GB/12h, begin/end/abort email. Measure cost from E8 histories; initially2–4h unguided, longer if guidance is eligible. Implement/test the validated bridge sequentially at two local cores, then submit only tested clean code and register job. No confirmation/test access or dependency additions.

## 2026-10-15 — E8 merge approved before E9 continuation

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; completed result commit `d3e8fa3`. User now authorizes fifty more epochs for both families, registered separately as E9 after merging E8.
- **Verification:** Sequential two-core guarded full suite: 119 tests passed in84.392s. E8 negative results, frozen sources and original epoch100 artifacts retained. No additional model run or protected data access.
- **Merge:** `2542589157dc3a5bd069090aaa303b4fa1a43eb2`; main matches the verified E8 tree. This handoff records the merge before fast-forwarding main.
- **Next:** Preregister E9 exact optimizer/EMA/RNG continuation to150 in a separate branch. Twelve-hour/eight-core SCC budget and email retained; confirmation still requires separate approval.

## 2026-10-15 — E8 completed; quality improves but development gate fails

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`, current clean executed `6a95d036a1be95cd44b0707997f2fce1c885d13a`.
- **Outcome:** Job `8118391` completed successfully, scientific status `development_no_eligible_teacher_guidance`. Best development summaries generated from JSON: flow epoch100/100steps quality 0.774667 ± 0.010873; diffusion epoch100/250steps quality 0.765333 ± 0.005249. Both below unchanged0.80 floor; all guidance grids skipped, null selections, no confirmation or response run. This joint architecture/optimizer/sampler repair improves observed quality over E7, but does not isolate a causal capacity benefit or establish a passing handoff.
- **Files / artifacts:** Generated `summary.md`, `result-manifest.json`, JOB_LOG actuals, root/E8 README and research-plan completed outcome. Full ignored report retains all15 candidates/three generation seeds, uncertainty, work/metrics and source/input/config provenance. Verified both100-epoch histories, all6 milestone hashes and all45 unit JSON/NPZ hashes. No model calls or archive decoding needed to record results.
- **Resources / actuals:** Tesla V100-SXM2-16GB on scc-203; Oct15 02:33:29–05:47:18 EDT,11629s (3h13m49s), scheduler failed0/exit0. Actual CPU affinity8, intra-op8/inter-op1 and BLAS/OpenMP8 recorded. No twelve-hour timeout or restart required. CPU-derived forecast was conservative; use measured3.23GPU-hours for this unguided-only run, not a forecast for unexecuted guidance/confirmation.
- **Verification / limits:** Scheduler and clean run context agree; source hashes and caches match. Existing119-test verification applies to execution code; later change only walltime metadata/request. Documentation-only result collection needs no model/test rerun. No evaluation procedure or frozen threshold/split changes. Real confirmation/test archives remain unopened.
- **Next:** Commit/push complete negative result record on E8 for review. No automatic follow-on run, gate relaxation or new experiment. A separate preregistered diagnosis would be needed before another repair; await user's instruction. Keep branch unmerged during this results review.

## 2026-10-15 — E8 prepared and verified; STOP before formal training

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; preregistration `ddafee1`, A6 merged (`e7401b3`, main handoff `29b4070`). User CPU clarification applied; no formal/full training or SCC submission.
- **Files / behavior:** New `capacity_unet.py`, `capacity_training.py`, `capacity_experiment.py`, `capacity_smoke.py`, `cpu_budget.py`; guarded check/SCC launchers, tests, spec/README/frozen paths/smoke/verification evidence, root docs and AGENTS CPU rule. No E1–E7 code-path changes; every pre-E8 manifest path verified. Default architecture has **6,469,889** trainable parameters, consistent with explicit base-64 dimensions (not a literal 510M).
- **Protocol:** Independent RF/DDPM, AdamW lr 2e-4/warmup500/clip1/EMA.999, batch128/max100 epochs, exact20/50/100 snapshots; atomic config/source/input-validated optimizer/EMA/RNG recovery. Fixed dev-only Euler50/100 and DDIM50/100/250 selection; frozen E6 classifiers, threshold, bank and gates. Confirmation seeds/target permutation retain unused E7 plan; default stops for separate real-confirmation approval. No official tests or real confirmation read.
- **Verification:** Final sequential TWO-CORE guarded full suite **119 tests passed (80.120s)**; guard tests verify every BLAS/OpenMP pool, Linux affinity and PyTorch inter-op1. Exact interrupted CPU resume for both families covers optimizer/warmup/EMA/dropout RNG, corruption/config/input rejection, zero-guidance/sampler equations, immutable selection/cache and approval isolation. Tiny synthetic end-to-end smoke and cached replay pass; default-size tiny CPU throughput measured only after tests exited. Ruff lint/format and annotation lint, compile/shell/diff checks pass. Full static type checker unavailable; no dependency added. Results/commands/source hashes in `verification.json` and `smoke.json`.
- **Compute:** Latest bounded CPU extrapolation yields **9.84–49.18 conditional GPU-hours** through worst-case development for both families, assuming explicitly UNMEASURED 10–50x CPU throughput plus25% overhead. Confirmation excluded and separately estimated. Tiny-batch scaling, GPU throughput, batch128 VRAM, numerical CUDA recovery and scientific quality improvement remain unverified. Four-hour job ceiling may require separately approved validated resumes; estimate is not an upper bound.
- **Next / stopping point:** Commit/push this separate E8 branch and stop, leaving main with merged A6. Submit command is documented but NOT executed. Ask before any SCC/full job, real confirmation, dependency/protected input/evaluator/threshold/split change or file deletion. Future checks remain sequential at two cores; approved jobs capped at eight.

## 2026-10-15 — E8 CPU budget correction after user-reported crash

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`. User reports another session crash from excess CPU use and limits total cores to eight (allocation approximately eight/nine).
- **Change:** New `cpu_budget.py` and `scripts/e8_cpu_guard.py` set every OpenMP/MKL/OpenBLAS/BLIS/NumExpr pool, disable nesting, use one PyTorch inter-op thread and pin all existing/future Linux threads to the allowed affinity subset. Verification/smoke use two CPUs sequentially; SCC uses allocated slots capped at eight. No overlapping test/smoke processes going forward. Persist policy in AGENTS and E8 docs/spec; E1–E7 source paths unchanged.
- **Evidence / limits:** Guard probe confirms affinity `[0,1]`, all eight thread-count variables `2`, PyTorch intra-op `2`, inter-op `1`. Prior test/smoke overlap was too aggressive; the exact crash mechanism is not independently established. New guard tests cover pool/affinity limits and reject over-allocation. Bounded full suite is running alone; bounded smoke follows only after it exits.
- **Next:** Finish sequential guarded verification, regenerate CPU-throughput estimate, commit/push E8 without a full training or SCC job. No protected data/evaluator changes, dependencies, or repository deletions.

## 2026-10-15 — E8 registered; implementation only, no formal run

- **Work unit / branch:** Allocate E8 / `E8-mnist-capacity-teacher` from clean merged A6/main `29b4070`.
- **Protocol:** `experiments/E8-mnist-capacity-teacher/spec.md`; pin pre-E8 paths in `frozen_paths.json`. New independent configurable base-64 residual/attention U-Net; RF/DDPM, AdamW warmup/clipping/EMA, exact milestone snapshots, fixed dev sampler selection and frozen E6 evaluator/threshold/gates. No E1–E7 path edits. Requested dimensions retained; ambiguous approximate parameter count will be replaced by exact instantiated count.
- **Authorization / budget:** Tiny CPU synthetic smoke/tests and implementation only. User explicitly forbids SCC/full training and real confirmation/test access without asking. CLI defaults stop after dev even if passing; confirmation needs a separate approval switch. No dependencies or protected changes. Four-hour SCC script ceiling retained; estimate throughput before asking to run.
- **Next:** Commit spec before implementation/smoke; implement/test and record exact parameter count, CPU throughput and conditional GPU-hour estimate. Stop committed on E8 branch without merging, submitting or full training.

## 2026-10-15 — A6 saved-output diagnosis complete

- **Work unit / branch:** A6 / `A6-e7-quality-diagnosis`; spec `9d8f7c5`.
- **Files / behavior:** New file-only `mnist_saved_diagnosis.py`, three static tests; generated analysis JSON/summary, source/output manifest, component/precision/recall plot and six first-pass/fail grids. All 18 E7 arrays/records and metrics reproduced with hash/config/ID checks; no dataset, checkpoint, confirmation/test or model/evaluator calls.
- **Findings:** Both confidence and membership contribute to rejection; no nonfinite outputs. All predicted classes present with low conditional quality; no complete class collapse. Precision and confidence improve with duration while recall remains high. Full per-class counts/rates and per-seed uncertainty generated in `analysis/A6-e7-quality-diagnosis/summary.md` and `report.json`; deterministic strata include recognizable proxy-rejected digits and distorted strokes.
- **Decision:** Capacity and optimization limitations remain plausible; existing fixed-sampler outputs cannot identify sampler causality. Retain requested base-64 architecture and frozen quality gates for the next joint repair; no evidence supports changing evaluators/thresholds/splits. Architecture parameter-count wording still ambiguous; literal specified dimensions take precedence over an approximate count unless user clarifies.
- **Verification:** Final full suite 108 tests passed; three diagnosis tests pass. Ruff check/format, compile and diff checks pass; available Ruff binary used from shared environment. No installed mypy/pyright/ty/pytype checker found; no dependency added. Analysis records source hashes and dirty analysis working state transparently. Existing suite uses synthetic model fixtures; formal diagnosis uses only saved E7 outputs.
- **Commit / merge:** Results `21101ee`, merge `e7401b3`; clean main is identical to the full-suite-tested A6 tree. This branch follow-up records the verified merge reference and fast-forwards main.
- **Next:** Register E8 capacity/optimizer/sampler repair. No SCC/full job, protected change or confirmation/test access authorized.

## 2026-10-15 — A6 registered; resume bounded research work

- **Work unit / branch:** Allocate A6 / `A6-e7-quality-diagnosis` from clean remote-verified main `e46ee20`; presentation branch remains separate.
- **Scope / acceptance:** User authorizes saved E7-only component/class/trend/grid diagnosis, then a separate capacity-scaled teacher implementation. Register `analysis/A6-e7-quality-diagnosis/spec.md` before analysis; all 18 units, fixed strata and integrity checks. No training, sampling, evaluator calls, data/confirmation/test reads or SCC submission in A6.
- **Decisions / limits:** Diagnose associations without claiming capacity/sampler/training causality. Only saved prediction labels exist for generated classes. E8 architecture parameter-count text is awaiting clarification while independent A6 work proceeds.
- **Verification / next:** Clean main/remote and existing tests inspected; no analysis executed yet. Implement/test, commit clean code, run file-only diagnosis, record results and merge A6 before starting E8. Stop before all formal/full jobs and protected changes.

## 2026-10-14 — E7 implemented and verified; ready for SCC

- **Work unit / branch:** E7 / `E7-mnist-longer-training`; preregistration `40e392f`, current remote main verified `99fee6d`.
- **Summary / files:** `src/guidance_benchmark/mnist_duration.py`, `tests/test_mnist_duration.py`, `scripts/run_e7_scc.sh`, README and research plan. Continuous RF/DDPM training exports exact EMA at 20/50/100; frozen E6 classifiers, threshold, input hashes, samplers and quality gates. Quality-gated development grids, deterministic longer-duration selection persisted before confirmation, fresh paired confirmation seeds 163/167/173 and target seed 1302. All failures remain reported; no response training.
- **Recovery / provenance:** Atomic optimizer/model/EMA/noise/loader/global RNG every epoch; retained snapshot integrity checks; per-arm/seed raw outputs and JSON caches. Reject source/spec/config/data/checkpoint/selection corruption. Record hardware, scheduler/resources/modules, attempts, software and hashes; documentation-only commits can resume unchanged execution code.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-e7-suite-mpl .venv/bin/python -m unittest discover -s tests` passed (105 tests). Final five E7 tests also passed after extra source/data-corruption coverage. Both teacher families match E6 EMA/training prefixes exactly and recover bitwise; synthetic end-to-end verifies frozen classifiers/threshold, selection-before-confirmation, fresh paired seeds, cached reuse, corruption rejection and failed-development confirmation isolation. Compile, shell syntax and diff checks passed. No separate formatting/lint/type tools configured; no dependency additions.
- **Budget / limits:** User approved one >=16 GB GPU/eight cores/32 GB RAM, 4h ceiling, expected 20--60min after scheduling; begin/end/abort email and epoch checkpoints. Formal results not yet available; generation-seed spread is not training replication. Confirmation and official tests remain untouched by formal E7 so far.
- **Next step:** Commit/push clean source, submit held E7 on SCC, record job ID/times in JOB_LOG/UPDATES, then release and verify initial queue state. Keep branch open until complete results; no automatic monitoring or response experiment.

## 2026-10-14 — E7 registered; implementation pending

- **Work unit / branch:** Allocate E7 / `E7-mnist-longer-training`, clean current main `99fee6d` verified against remote.
- **Summary / files:** User approved the 100-epoch duration study; register `experiments/E7-mnist-longer-training/spec.md` before implementation. RF/DDPM exact EMA snapshots at 20/50/100, frozen E6 classifiers/thresholds/splits/samplers, quality-gated development guidance and fresh confirmation only after eligible longer-training selection.
- **Decision:** Fresh epoch-20 controls share the same training prefix/device. Epochs 50/100 are repair candidates; require quality improvement and unchanged control-quality gates. No architecture/threshold tuning or automatic response run. Generation-seed variance is distinct from training replication.
- **Budget / verification:** One GPU/eight cores/32 GB RAM, 4h cap, expected 20--60min; user approval authorizes the study. Epoch/unit recovery and email required. Specification only; no job yet.
- **Next step:** Implement exact milestone training/evaluation, test, commit clean source and submit/register/release E7.

## 2026-10-14 — A5 implemented and verified; ready for SCC

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary / files:** `src/guidance_benchmark/mnist_audit.py`, `tests/test_mnist_audit.py`, `scripts/run_a5_scc.sh`; frozen audit spec. Reproduce every E6 saved unit/target/model/threshold/quality flag, decompose confidence/manifold rejection, compute real-development membership under exact E6 helpers and bound missing real joint confidence conservatively. Emit generated JSON/MD/300-dpi PNG.
- **Recovery / provenance:** Per-real-batch atomic cache with source/spec/data/software hashes and original IDs, integrity/config rejection. Report clean Git/scheduler/hardware/modules/resources and all saved input hashes. No checkpoint loading or learned-model calls; no real confirmation/test reads.
- **Verification:** Full supported suite 100 tests passed; final four audit tests passed after boundary validation. Tests cover rejection categories/denominators, bounds and inclusive arithmetic tolerance, cache reuse/corruption/config rejection, complete synthetic file-only audit with forbidden weight/model/confirmation calls, and saved-unit corruption. Compile, shell syntax and diff checks passed.
- **Limits / next:** E6 remains failed; no threshold tuning or training. Submit the 15-minute-ceiling short SCC analysis (expected 1--3min), register/release the job and await requested check-in before deciding on evaluator or teacher repair.

## 2026-10-14 — A5 registered; implementation pending

- **Work unit / branch:** Allocate A5 / `A5-mnist-quality-proxy-audit`, clean merged main `624bf5c`.
- **Summary / files:** User requests next stage; register `analysis/A5-mnist-quality-proxy-audit/spec.md`. Audit E6's saved rejection components and pixel-gate acceptance of real development images, without any learned-model call or threshold changes.
- **Decision:** Missing real confidence values require bounds, not invented joint rates or independence assumptions. Preserve E6's negative gate. Interpretation chooses evaluator audit vs teacher repair vs an additional frozen real-classifier check.
- **Budget / verification:** Short SCC numerical-analysis job, one GPU/four cores/16 GB RAM, 15min cap, expected 1--3min, checkpoints/email. Specification only; no new run yet.
- **Next step:** Implement/test, commit clean source, submit/register/release A5, then review generated evidence before further training.

## 2026-10-14 — E6 completed and merged

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Job `8070857` finished successfully but failed scientific development calibration: `development_no_eligible_teacher_guidance`. Both classifiers pass; all 26 development arms/three seeds completed. Neither family satisfies quality gates. Generated table in `experiments/E6-mnist-teacher-calibration/summary.md` reports all negative results; no response model or confirmation sampling.
- **Files:** Generated summary and small artifact manifest; `JOB_LOG.md` actuals; research-plan failure and next audit. Execution code and frozen protocol unchanged.
- **Provenance:** Clean executed `32ababf`; A40 on `scc-218.scc.bu.edu`, Oct 13 17:54:24--18:02:38 EDT, 494 seconds, `failed=0`, `exit_status=0`. Ten epochs/classifier and twenty/teacher. Report and output hashes retained. Real confirmation archive remained unopened; official tests untouched.
- **Verification:** Full supported suite 96 passed, compile/shell/diff checks passed; scheduler accounting and saved report agree. Remote main `5ecce5c` and branch `32ababf` verified.
- **Decision / limits:** Do not train a MNIST response yet or interpret proxy rejection as proven illegibility. Next bounded work unit audits real development-image pixel-manifold acceptance and decomposes confidence/manifold rejection from existing generated arrays, without model calls or retraining. Preserve E6's negative gate.
- **Commit / merge:** Results `8d61e62`, merge `97f6682`. Clean merged tree/diff checks and full 96-test verification passed; follow-up records the merge reference and fast-forwards main. Presentation branch remains separate.
- **Next step:** Register A5 quality-proxy audit and submit its short SCC numerical-analysis job under the user's `next` request.

## 2026-10-13 — E6 implemented and verified; ready for SCC

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Implemented train-only MNIST ingestion, separate disjoint-training guidance/evaluation CNNs, RF and DDPM/50-step DDIM teachers, EMA/epoch recovery, independent pixel-manifold precision/recall and recognition proxies, fixed guidance grid, frozen selection and fresh confirmation. No MNIST model trained outside tiny synthetic tests.
- **Files:** `mnist_data.py`, `mnist.py`, `tests/test_mnist.py`, `scripts/run_e6_scc.sh`, README and research-plan handoff. Preregistered spec `e5e310c`; clarified separate-archive isolation before formal execution, without changing splits, grid, metrics or gates.
- **Data / provenance:** Downloaded only official training image/label gzip files and verified published MD5. Manifest records SHA-256, publisher/license uncertainty and original IDs. Fixed 50,000/5,000/5,000 training-derived partitions; all 60,000 indices exhaustive and disjoint. Separate checked train/development/confirmation archives prevent confirmation-image loading during training/selection. Neither official test files nor disk test archives opened.
- **Verification:** Narrow MNIST suite passed; final full supported suite `MPLCONFIGDIR=/tmp/grmd-e6-mpl .venv/bin/python -m unittest discover -s tests` — 96 tests passed. Covers train-only download/checksum/IDX bounds/retry ceiling, splits/scales, RF/DDIM formulas and zero-guidance equivalence, RMS changes, neighbor self exclusion, confidence calibration, quality/class separation and nonfinite denominators, inclusive gates/ties, exact classifier and diffusion EMA/RNG epoch recovery, full synthetic save/resume, artifact/source rejection, classifier-failure gating, and no-eligible confirmation-file isolation. Compile, shell syntax and diff checks passed. No formatter/linter/type checker is configured.
- **Budget / limits:** One >=16 GB GPU, eight cores, 32 GB RAM, 4h ceiling; provisional 20--90min. Pixel-space precision/recall and confidence are proxies, not true validity. Classifier/teacher/guidance failures remain reported and stop progression. No MNIST response model or automatic follow-on run.
- **Next step:** Commit/push clean source, submit held E6 under the user's `ok do all` authorization, register job ID/resources/email, then release and wait for the user's check-in.

## 2026-10-13 — E6 registered; implementation pending

- **Work unit / branch:** Allocate E6 / `E6-mnist-teacher-calibration` from clean merged main `5ecce5c`.
- **Summary / files:** User authorized the complete MNIST transition; register `experiments/E6-mnist-teacher-calibration/spec.md` before implementation. Train-only MNIST ingestion, disjoint guidance/evaluation classifiers, RF and DDPM/DDIM teachers, development-only guidance selection and fresh confirmation.
- **Decisions:** Keep class success separate from independent pixel-manifold quality/recall and confidence proxies; no definitive validity claim. No torchvision dependency/test downloads. Preserve official test set and disk test archives. Publisher dataset license is unspecified; record uncertainty rather than invent one. Sources cited in spec.
- **Budget:** One >=16 GB GPU, eight cores, 32 GB RAM, 4h ceiling, provisional 20--90min; user `ok do all` authorizes this bounded stage. Epoch/unit checkpoints, source/input validation and begin/end/abort email. No automatic response-learning run.
- **Verification / next:** Documentation only. Implement and test frozen protocol; prepare data, commit verified source and submit SCC job with job-log registration.

## 2026-10-13 — A4 completed and merged

- **Work unit / branch:** A4 / `A4-e5-saved-validity`.
- **Summary:** Generated saved-output diagnosis from all E5 seeds, without model/evaluator calls. Disk IoU is the sole dominant failure flag in all three registered cohorts. All counts, rates, seed counts and raw clipping fractions are generated in `analysis/A4-e5-saved-validity/summary.md`; E5 remains passed.
- **Files:** `src/guidance_benchmark/saved_validity.py`, `tests/test_saved_validity.py`, generated summary, registered spec. Ignored `reports/a4-e5-saved-validity.json` records report/unit source hashes and unchanged E5 gate.
- **Verification:** Full supported suite passed (80 tests); compile and diff check passed. Unit hashes, IDs, saved records and report validity agree for all seeds. Four A4 tests cover overlapping flags, empty cohorts, dominance, corruption and validity reproduction rejection. Remote main verified at `4e66639`.
- **Decision / limits:** Saved flags establish shape distortion as the dominant observed failure, not a causal diagnosis. Move to MNIST; retain separate quality proxies and classifier success, rather than transfer disk thresholds or treat confidence as validity. No additional model or SCC run.
- **Merge:** Results `e3c0e4f`; merge `6690af3`. Clean merged tree verified with diff check and identical tested execution tree; follow-up records merge reference and fast-forwards main.
- **Next step:** Preregister E6 MNIST teacher/classifier calibration before implementation or training.

## 2026-10-13 — Registered A4 saved-output analysis

- **Work unit / branch:** Allocate A4 / `A4-e5-saved-validity` from clean main `4e66639`.
- **Summary / files:** User requested the E5 diagnosis and MNIST transition. Register `analysis/A4-e5-saved-validity/spec.md` before executing analysis. Read existing E5 evaluator records only; verify units and report validity, describe overlapping geometry failures for three fixed cohorts.
- **Decision / verification:** No model run, target archive access, tuning or SCC submission. E5's gate is frozen. Specification-only diff check; no analysis yet.
- **Next step:** Implement deterministic saved-record analysis and tests, generate/commit results and merge; then register MNIST calibration as E6.

## 2026-10-09 — Registered; implementation pending

- **Work unit / branch:** Allocate E5, next unused experiment number / `E5-window-response` from clean current main `f6885a5`.
- **Summary:** User authorized necessary longer overnight work. Register oracle-state learning for E4's passing long window before implementation or execution.
- **Files / protocol:** `experiments/E5-window-response/spec.md`; fixed 15-boundary window, strength 1600, input true state and first gradient at 0.16, target full-window endpoint response. Four objective weights 0/0.1/0.3/1, 20 epochs, development-only selection; fresh confirmation seed 9909 and noise seeds 83/89/97. Original response MSE/CSR/relative-validity gate.
- **Decision / discrepancy:** E4's registered follow-up extends the proposal's initial single-impulse scope to a fixed window policy. Explicitly document this extension; no future guided-path information enters learner inputs. E1/E2 remain frozen. No approximate-state or matched-cost claim yet.
- **Budget:** One >=16 GB GPU, eight cores, 32 GB RAM, 12h ceiling; provisional 2--9h runtime. Per-epoch and per-batch recovery plus begin/end/abort email required. User's overnight request supplies long-run authorization; no automatic follow-on run.
- **Verification:** Specification only; clean main confirmed against remote, no job submitted.
- **Next step:** Implement and test the frozen E5 protocol, commit clean source, submit held, record job ID, then release after job metadata is committed.

## 2026-10-08 — In progress (implemented and verified; awaiting SCC submission)

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Implemented the registered E4 protocol:
  - one sampler (`controlled_endpoint`) that applies centroid guidance over a window of boundaries, one integer state slide, or read-only clean-estimate centroid probes;
  - a resumable runner that sweeps 20 guidance and 12 slide settings on development data, selects per group (four windows plus slide), confirms selected arms against the E3 reference on fresh targets, and applies the fixed useful-control outcome rule;
  - distance-closed and centroid-bias diagnostics, report/figure/generated summary, CLI (`run-e4-headroom`, `summarize-e4`), and `scripts/run_e4_scc.sh`.
- **Files:**
  - new: `src/guidance_benchmark/control.py`, `src/guidance_benchmark/headroom.py`, `scripts/run_e4_scc.sh`, `tests/test_control.py`, `tests/test_headroom.py`;
  - modified: `src/guidance_benchmark/guidance.py` (extracted `soft_centroid`; `position_loss` unchanged in behavior), `src/guidance_benchmark/cli.py`, and the spec status line.
- **Decisions:** `calibration.py` and `teacher.py` are unmodified, preserving E3's recorded implementation hashes; E3's persistence/aggregation helpers are imported. Nonfinite summary values are stored as JSON `null`, so a numerically exploding strong-guidance arm counts as invalid rather than crashing the run.
- **Verification:**
  - `.venv/bin/python -m unittest discover -s tests` — 66 tests passed (37 existing + 29 new). The new tests include exact bitwise equivalence of the `single` window with E3's intervention, probes leaving endpoints unchanged, the slide sign convention on a rendered disk, inclusive thresholds and tie-breaks, outcome classification, the early stop when nothing is eligible, resume with hash rejection, confirmation deduplication, failing before execution on unaligned grids, and CLI summary equivalence.
  - `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e4_scc.sh`, and `git diff --check main...HEAD` passed.
- **Final review:** One whole-branch review (fresh reviewer, most capable model) found no Critical issues and confirmed the pairing, the E3 equivalence, the S/n strength, the slide sign, and the selection/outcome rules. Fixed with failing-first tests:
  1. run context now records hostname, `NSLOTS` and `QUEUE`;
  2. windows are registered as explicit boundary times, so a different `steps` fails rather than silently resizing them (the resolved indices are recorded in the config);
  3. the confirmation archive is created atomically, and an existing archive must equal a fresh regeneration.

  Kept as-is: resume is rejected after any new commit, matching E3's strictness. A crashed run restarts from an empty `results/E4-teacher-control-headroom/` (rerun at most about 15 minutes).
- **Known limits:** Runtime is still an estimate (3--15 minutes on an A40). The formal run has not been submitted. Implementation plan: `docs/superpowers/plans/2026-10-08-e4-teacher-control-headroom.md`.
- **Next step:** The user submits `qsub -h -v GRMD_REPO=<absolute repo path> scripts/run_e4_scc.sh` from an SCC login node and reports the job ID. Then record it in `JOB_LOG.md`, commit, and release the hold. After completion, run `gr-benchmark summarize-e4`, record results here, and follow the spec's decision rule.

## 2026-10-08 — In progress (specification registered; implementation pending)

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Registered a teacher-only experiment that tests whether any hidden internal intervention can reach useful control before more response learning. It runs two arms in parallel on paired noise and targets:
  - repeated centroid guidance over windows `single`/`short`/`long`/`all`, at total strengths 100--1600;
  - a single integer state slide toward the target, at times 0.1--0.5 and fractions 0.5--1.0.
- **Why:** E3's best intervention reached CSR `0.06567` against `0.02133` unguided. Mean valid position error fell only from `0.278` to `0.199`, against a `0.05` tolerance. No E3 setting exceeded `0.0717` CSR. E1/E2 learned responses imitate this intervention, so their ceiling is about 6.6%. The brief's assumptions 1 and 3 (a single internal intervention controls; local perturbations permit useful control) were never tested directly. The E3 handoff's "response repair" step is therefore deferred.
- **Files:** `experiments/E4-teacher-control-headroom/spec.md`, `docs/RESEARCH_PLAN.md` (sequence item 4), `docs/superpowers/plans/2026-10-08-e4-teacher-control-headroom.md` (task-by-task implementation plan).
- **Decisions:**
  - **One experiment, not two:** both options run as arms of one experiment rather than two concurrent work units. `AGENTS.md` permits one open unit, and paired arms make the comparison direct.
  - **Useful control:** confirmation CSR >=0.50 at validity >=0.90.
  - **Fixed outcomes:** `hidden_intervention_viable` / `full_guidance_only` / `no_useful_control`.
  - **Data:** development rows 0--199, seeds 103/107/109; fresh confirmation target seed 8808, noise seeds 71/73/79.
  - **Untouched code:** `calibration.py`/`teacher.py` stay unmodified to preserve E3's recorded implementation hashes; E3 helpers are imported.
- **Verification:** Documentation only; no code was written and no job was submitted. Plan self-review checked the following:
  - namespace imports of `tests.test_control`;
  - boundary arithmetic (`15/50 == 0.3` etc.);
  - hand-computed slide and shift expectations.
- **Known limits:** The slide is translation-specific and does not transfer unchanged to MNIST/CIFAR constraints. The 0.50 bar is an engineering threshold, not a significance claim. The runtime estimate (3--15 minutes) is scaled from E3, not measured.
- **Next step:** The user reviews the spec and plan. Then implement Tasks 1--6 of the plan on this branch, run the full suite, and hand the job script to the user for SCC submission.

## 2026-10-08 — Completed

- **Work unit / branch:** E3 teacher-guidance calibration / `E3-teacher-guidance-calibration`.
- **Summary:** Registered, implemented, and completed a frozen-teacher sweep of five strengths and three intervention times, development-only selection, and one fresh confirmation of the selected setting.
- **Files:** `experiments/E3-teacher-guidance-calibration/spec.md`, `experiments/E3-teacher-guidance-calibration/summary.md`, `docs/RESEARCH_PLAN.md`, `src/guidance_benchmark/calibration.py`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e3_scc.sh`, `tests/test_calibration.py`, and `JOB_LOG.md`.
- **Decision:** User prioritizes teacher control quality before more response training. Allocate E3, the next unused experiment number; previously planned approximate-state E3 was never registered and is now unnumbered and blocked. Passing calibration does not reopen E2 or satisfy the response gate.
- **Protocol:** Development rows 0--199 with seeds 103/107/109; confirmation target seed 7707 and noise seeds 59/61/67. Require at least one percentage point CSR gain over the current teacher intervention, validity within two points of that reference, and absolute validity >=90%. These prospective engineering thresholds do not assert statistical significance or practical sufficiency.
- **Transfer:** Document why the initial teacher is a compact pixel-space rectified flow rather than a VQ-VAE or conventional diffusion model: its explicit deterministic trajectory isolates intervention response cheaply. Preserve a teacher-neutral response interface; later MNIST should compare rectified flow with a small DDPM/DDIM teacher, while CIFAR-10 may use a standard pretrained diffusion or flow teacher with a deterministic sampler or explicitly paired randomness. Each dataset requires separate guidance and quality calibration.
- **Implementation:** Each phase/setting/seed unit is written atomically with raw endpoints, targets/IDs, perturbations, responses, and per-sample metrics. A hash-guarded recovery manifest validates the specification, implementation files, checkpoint/report, target archive, configuration, seeds, and every completed unit. Development selection is frozen before confirmation-target creation. Reports include per-seed and aggregate metrics, Wilson intervals, paired transitions, teacher work counts, runtime/provenance, a 300-dpi figure, and a generated Markdown summary. The SCC script requests one >=16 GB GPU, four cores, 32 GB host memory, a one-hour ceiling, and begin/end/abort email.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 37 tests passed, including exact threshold/tie behavior, nonfinite rejection, partition enforcement, paired-noise determinism, equivalence with the existing intervention implementation, no-eligible target gating, simulated interruption and retry, artifact/config hash rejection, exact resume, CLI smoke execution, figure output, and generated-summary equivalence. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e3_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7965113` ran clean executed commit `3ca0f89` on `scc-218.scc.bu.edu` with an NVIDIA A40. It started at 2026-10-08 13:29:21 EDT and completed successfully at 13:30:33 EDT (`failed=0`, `exit_status=0`, 72-second scheduler runtime; 57.38-second measured command runtime). Submission used SCC login node `scc1` because the interactive compute node's directory-service lookup was temporarily unavailable; the failed local attempts created no jobs.
- **Formal result:** Development selected strength 100 at intervention time 0.3. On fresh confirmation targets with noise seeds 59/61/67, selected versus current reference (strength 200, time 0.5) CSR was `0.06567 ± 0.01050` versus `0.04600 ± 0.00804`; validity was `0.97600 ± 0.00535` versus `0.90567 ± 0.00403`; valid-image position error was `0.19899 ± 0.00592` versus `0.22396 ± 0.00580`. The selected setting passed the required >=0.01 CSR gain, <=0.02 relative validity deficit, and >=0.90 absolute validity conditions, so **E3 passed**.
- **Decision:** Freeze strength 100 and intervention time 0.3 for the next response-learning specification. E3 improves the teacher control-quality tradeoff but does not change E2's failed result or unlock approximate-state work; a new oracle-state response model must still pass the response MSE/CSR/validity gate.
- **References:** Starts from A3 merge `6bc2e7b`, verified equal to remote main. E2/A3 jobs are 7932012/7963748.
- **Known limits:** This is one frozen disk teacher and three sampling-noise seeds; it calibrates an engineering operating point rather than establishing statistical significance or transfer to MNIST/CIFAR. Presentation branches remain separate.
- **Next step:** Merge E3 into `main`. Then register a new response-repair experiment using the frozen strength-100/time-0.3 teacher protocol, development-only model selection, and a fresh confirmation archive before any training run.

## 2026-10-08 — Completed

- **Work unit:** A3 E2 residual-validity analysis
- **Branch:** `A3-e2-validity-analysis`
- **Summary:** Registered, implemented, and completed a bounded replay analysis of the 247 scalar-valid/structured-invalid E2 confirmation pairs to identify the remaining validity mechanism without training, changing E2, or loading either test archive.
- **Important files:** `analysis/A3-e2-validity-analysis/spec.md`, `analysis/A3-e2-validity-analysis/summary.md`, `src/guidance_benchmark/analysis.py`, `src/guidance_benchmark/cli.py`, `scripts/run_a3_scc.sh`, `tests/test_e2.py`, and `JOB_LOG.md`.
- **Decision:** Allocate A3 because the user-abandoned presentation-assets branch already allocated A2 and branch numbers are never reused. Treat E2 confirmation only as a descriptive analysis cohort; any repair informed by A3 must use a new pre-registered confirmation archive.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 31 tests passed, including generic structured-candidate naming, exact tiny E2 aggregate reproduction, deterministic CSV rows, generated-summary equivalence, and diagnostic figure output. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_a3_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7963748` ran clean executed commit `243c21e` on `scc-202.scc.bu.edu` with an NVIDIA Tesla V100-SXM2-16GB. It started at 2026-10-08 12:06:04 EDT and completed successfully at 12:07:12 EDT (`failed=0`, `exit_status=0`, 68-second scheduler runtime). The replay reproduced the E2 reference within `6.61e-10`, below the registered `1e-6` tolerance, and recovered the exact 247-case primary cohort.
- **Formal result:** Low disk IoU affected 196 of 247 scalar-valid/structured-invalid pairs (79.35%) and was the sole flag above the registered 50% dominance threshold. Fragmentation affected 80 cases (32.39%) and too-small radius affected 25 (10.12%); failure flags overlap. The fixed interpretation rule recommends **stronger structure/shape preservation**.
- **Decision:** A3 is descriptive and does not reopen E2. E2 remains failed, and approximate-state E3 remains blocked. Any validity-repair experiment motivated by A3 must be pre-registered and use a fresh confirmation archive rather than tune on the E2 confirmation cohort.
- **Known issues:** The diagnostic identifies an endpoint geometry failure category but does not establish which training-objective or architecture change will fix it. The highest response-RMS quartile had a 12.93% cohort rate versus 3.60% in the lowest quartile, while target edge-distance quartiles were comparatively flat; these are descriptive associations from the observed confirmation data.
- **Next step:** Merge A3 into `main`, then specify a bounded structure/shape-preservation repair experiment with development-only selection and a fresh confirmation protocol before any new run.

## 2026-10-08 — Completed

- **Work unit:** E2 structure-aware oracle-state response
- **Branch:** `E2-structure-aware-response`
- **Summary:** Registered, implemented, and completed a follow-up oracle-state experiment that adds soft endpoint Dice loss to response MSE, trains four fixed candidates from shared response pairs, applies development-only eligibility and selection, and confirms the selected candidate once on fresh targets.
- **Important files:** `experiments/E2-structure-aware-response/spec.md`, `experiments/E2-structure-aware-response/summary.md`, `docs/RESEARCH_PLAN.md`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `src/guidance_benchmark/data.py`, `scripts/run_e2_scc.sh`, `JOB_LOG.md`, and `tests/test_e2.py`.
- **Decision:** Insert validity repair as E2 and shift approximate-state, matched-cost, and robustness work to E3--E5. Select only on E1 training/development data; exclude observed E1 evaluation rows and final test archives; confirm once on 1,000 new targets from seed 6606 with noise seeds 43/47/53.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 31 tests passed, including a simulated scheduler interruption that resumes to the same candidate history and rejects changed configuration, deterministic target generation, soft-Dice behavior, the no-eligible early stop, checkpoint/hash boundaries, six-method confirmation, and generated summary output. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e2_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7910819` started at 2026-10-06 22:03:15 EDT on an NVIDIA V100 and was killed at the six-hour wall-time limit at 2026-10-07 04:03:16 EDT (`failed=100`, `exit_status=137`). It generated only the fresh confirmation-target archive; the archive was not loaded, and no training report, checkpoint, candidate metric, or confirmation result was produced. This is an operational failure, not evidence for or against E2.
- **Decision:** Amend the pre-rerun compute ceiling from six to twelve hours without changing the registered model, data, candidates, seeds, metrics, or decision rules. The censored runtime and E1 timing imply a seven-to-nine-hour rerun. Add unbuffered progress, startup GPU identification, deterministic per-epoch recovery checkpoints guarded by resolved-config and input hashes, and scheduler email for begin/end/abort events.
- **Rerun:** SCC job `7932012` was submitted at 2026-10-07 12:51:03 EDT after checkpointing implementation commit `06b1103`, then held until job metadata commit `2db8024`; both training and confirmation reports record clean executed HEAD `2db8024`. It requested one GPU with at least 16 GB memory, eight CPU cores, and a twelve-hour ceiling; scheduler email was addressed to `dbeeby@bu.edu` for begin, end, and abort events.
- **Formal result:** Job `7932012` completed successfully on an NVIDIA Tesla V100-SXM2-16GB in 8:05:49. Development selected `lambda=0.1` at epoch 20. On 1,000 fresh targets paired across seeds 43/47/53, structured versus scalar metrics were response MSE `0.003801` versus `0.014047`, CSR `0.03933` versus `0.02333`, and validity `0.82800` versus `0.85333`; frozen E1 validity was `0.71267`. The structure-aware model passed three of four conditions but missed the required validity floor of `0.83333` by `0.00533`, so **E2 failed its registered gate**.
- **Decision:** Approximate-state E3 remains blocked. The structure-aware objective repaired most of E1's validity loss and retained its MSE/CSR gains, but the pre-registered rule requires every condition. The result must be treated as a near miss rather than rounded into a pass.
- **Known issues:** Confirmation paired validity across 3,000 cases included 247 scalar-valid/structured-invalid and 171 scalar-invalid/structured-valid transitions, a net validity loss of 76 cases. The aggregate report does not contain per-sample outputs sufficient to diagnose those transitions without a separately registered analysis run.
- **Next step:** Merge E2 into `main`. Do not start approximate-state work; first register a bounded follow-up analysis or validity-repair experiment with a fresh confirmation protocol and no reuse of E2 confirmation data for tuning.

## 2026-10-06 — Completed

- **Work unit:** A1 E1 validity-failure analysis
- **Branch:** `A1-e1-validity-analysis`
- **Summary:** Registered, implemented, and ran deterministic replay diagnostics for the learned response's E1 validity deficit, including per-sample geometry, paired validity transitions, clipping and response-magnitude measures, stratification, a generated summary, and a diagnostic figure.
- **Important files:** `analysis/A1-e1-validity-analysis/spec.md`, `analysis/A1-e1-validity-analysis/summary.md`, `src/guidance_benchmark/analysis.py`, `src/guidance_benchmark/cli.py`, `scripts/run_a1_scc.sh`, `tests/test_analysis.py`, and `JOB_LOG.md`.
- **Decision:** Low disk IoU is the sole dominant failure mechanism: it occurs in 326 of 367 scalar-valid/learned-invalid pairs (88.83%). The fixed interpretation rule therefore recommends a structure-aware response objective. A1 is descriptive; E1 remains failed and approximate-state work remains blocked.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 26 tests passed, including every invalidity flag, overlapping failures, deterministic row ordering, tiny end-to-end replay, aggregate reproduction, and generated summary equivalence. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_a1_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7908798`, clean commit `481c2b7`, validation seeds 29/31/37, NVIDIA Tesla V100-SXM2-16GB, runtime 30 seconds. The replay reproduced every registered E1 aggregate within `4.66e-10`. Paired transitions across 2,400 cases were 1,669 both valid, 367 scalar-valid/learned-invalid, 82 scalar-invalid/learned-valid, and 282 both invalid.
- **Known issues:** Failure flags overlap by design. Fragmentation occurred in 22.34% and too-small radius in 10.63% of the primary cohort, but neither met the registered 50% dominance threshold. Full CSV, JSON, and figure artifacts remain ignored as designed.
- **Next step:** Register a new pre-run experiment specification for a structure-aware response objective using a fresh confirmatory validation protocol. Do not reuse the observed E1 evaluation rows for model selection or claim confirmation, and do not start approximate-state work (now E3).

## 2026-10-06 — Completed

- **Work unit:** E1 oracle-state response
- **Branch:** `E1-oracle-response`
- **Summary:** Registered, implemented, and ran oracle-state response learning: true-state capture, deterministic response training and best-checkpoint selection, learned-baseline evaluation, provenance reports, and an SCC batch entrypoint. Updated the entrypoint to keep future scheduler logs under ignored `runs/`.
- **Important files:** `experiments/E1-oracle-response/spec.md`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e1_scc.sh`, `JOB_LOG.md`, `tests/`, and `README.md`.
- **Decision:** E1 failed its registered gate. The learned method beat the scalar baseline on response MSE and constraint satisfaction but exceeded the permitted two-point validity deficit, so the then-planned approximate-state stage must not start.
- **Formal run:** SCC job `7899825`, commit `3a1e4e0`, validation seeds 29/31/37, NVIDIA Tesla V100-SXM2-16GB, runtime 1:38:11. Learned versus scalar aggregate metrics: response MSE `0.005005` versus `0.015315`; CSR `0.03292` versus `0.02250`; valid-image rate `0.72958` versus `0.84833`.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 23 tests passed before submission. The scheduled job completed with `failed=0` and `exit_status=0`; all registered reports were generated. `bash -n scripts/run_e1_scc.sh`, `.venv/bin/python -m compileall -q src tests`, and `git diff --check` passed after the scheduler-log fix.
- **Known issues:** The teacher-training report records a dirty tree solely because Grid Engine initially opened its untracked output file in the repository root. Response-training and evaluation reports record the clean submitted commit. Full runtime reports and checkpoints remain ignored as designed.
- **Next step:** Allocate `A1-e1-validity-analysis` to diagnose where the learned correction creates invalid disks, using only E1 artifacts and the registered validation data. Do not start E2 or tune a replacement model until that analysis motivates a new pre-run experiment specification.

## 2026-10-06 — Completed

- **Work unit:** W2 research plan
- **Branch:** `W2-research-plan`
- **Summary:** Derived the staged research plan and registered the E1 oracle-state protocol, partitions, seeds, model, baselines, metrics, decision rule, provenance, and compute ceiling.
- **Important files:** `docs/RESEARCH_PLAN.md`, `AGENTS.md`.
- **Decision:** Use train centers for response fitting, validation rows 0–199 for model selection, rows 200–999 with seeds 29/31/37 for registered evaluation, and leave the test split untouched.
- **Verification:** Cross-checked the protocol against `docs/PROPOSAL.md` and repository research principles; `git diff --check` passed.
- **Known issues:** SCC project, queue, modules, and storage paths remain submission-time parameters.
- **Next step:** Create and commit the E1 experiment specification before implementing response learning.

## 2026-10-06 — Completed

- **Work unit:** W1 finalize proposal
- **Branch:** `W1-finalize-proposal`
- **Summary:** Finalized the research proposal with the research question, hypotheses, contribution boundary, staged method, evaluation requirements, and the oracle-state Stage 4 gate.
- **Important files:** `docs/PROPOSAL.md`.
- **Decision:** Treat the positioned-disk experiment as mechanistic evidence and require learned response MSE, CSR, and validity criteria before attempting hidden-state approximation.
- **Verification:** Reviewed the proposal against `docs/RESEARCH_BRIEF.md`, `Writeup.md`, and the research principles in `AGENTS.md`; `git diff --check` passed.
- **Known issues:** Publication novelty remains unresolved and SCC-specific resources are not yet known.
- **Next step:** Derive and approve `docs/RESEARCH_PLAN.md` before implementing the registered experiment.

## 2026-10-05 — Completed

- **Work unit:** REFACTOR1 remove reviewed redundancy
- **Branch:** `REFACTOR1-remove-reviewed-redundancy`
- **Summary:** Applied the Ponytail review findings: made `requirements.txt` delegate to `pyproject.toml`, removed a redundant intervention wrapper and unused model attribute, simplified preview generation, and removed test-module launchers.
- **Important files:** `requirements.txt`, `README.md`, `src/guidance_benchmark/cli.py`, `src/guidance_benchmark/teacher.py`, and `tests/`.
- **Decision:** The user's explicit request to apply the reviewed fixes authorizes this bounded refactor despite the pending proposal. No experiment or training run was performed.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 21 tests passed. `.venv/bin/python -m compileall -q src tests` — passed.
- **Known issues:** The workspace has no writable `.git` directory; temporary Git metadata is required to commit and push. The proposal and research plan remain pending.
- **Next step:** Finalize `docs/PROPOSAL.md`, then derive `docs/RESEARCH_PLAN.md` before further implementation or formal runs.

## 2026-10-05 — Completed

- **Work unit:** M1 initial project scaffold
- **Branch:** `M1-project-scaffold`
- **Summary:** Added the deterministic positioned-disk benchmark, evaluator, differentiable guidance, compact rectified-flow teacher, intervention and response-baseline commands, tests, installation instructions, research brief, staged roadmap, and repository working rules.
- **Important files:** `src/guidance_benchmark/`, `tests/`, `docs/RESEARCH_BRIEF.md`, `README.md`, `STAGES.md`, `AGENTS.md`, `pyproject.toml`, and `requirements.txt`.
- **Decisions:** Keep generated data, checkpoints, plots, and reports outside git. Treat all results produced before the formal experiment workflow as exploratory evidence.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 21 tests passed. `.venv/bin/python -m compileall -q src tests` — passed.
- **Commit:** `fad93f3` (`feat: establish guidance response research scaffold`). As the repository's root work unit, this branch initializes `main` directly after review.
- **Exploratory results:** The existing 20-epoch teacher produced 98.4% valid samples. Across three validation seeds, oracle intervention mean CSR was 5.7% versus 3.1% unguided; the fitted scalar baseline reached 3.4%. These runs have no committed run ID or complete environment manifest and therefore are not formal project evidence.
- **Known issues:** `docs/PROPOSAL.md` and `docs/RESEARCH_PLAN.md` are pending. Historical runs lack the provenance now required by `AGENTS.md`. This environment cannot create `.git` inside the workspace, so the initial commit and push use temporary Git metadata.
- **Next step:** Refine and approve the proposal before starting another implementation unit or experiment.
