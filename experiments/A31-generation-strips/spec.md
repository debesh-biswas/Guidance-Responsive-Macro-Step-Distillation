# A31: generation strips for the paper (window D, window comparison)

Branch `A31-generation-strips` (from main `8a2239a`). Visualisation only; makes no quantitative claim.

**Why:** the user wants qualitative figures that show each method's generation from noise to the final image, row by row: one main-paper figure for the main window, one main-paper window comparison, and one appendix example with every ablation row. Window D is the main window (chosen on the tuning prompts before the test run; user, 2026-12-11).

**Rows (fixed before the run):** 8 test prompts drawn from the 1,024 test rows with `random.Random(31).sample` (`trace.a31_rows`): 15839 refrigerator, 44039 sink, 110490 person, 140943 bus, 142806 couch, 242465 stop sign, 449256 giraffe, 551636 toilet. Replicate-0 networks and the test runs' replicate-0 noise, so each traced final image is the image the test tables score. The user picks one prompt for the main paper and one for the appendix by eye; the paper will say the examples were chosen visually from this fixed draw.

**Methods (22 per prompt):**
- Baselines (`trace.run`): `teacher_unguided`, `student_unguided`, `student_self_guidance` (direct student guidance).
- Guided teacher in every window (`teacher_window_A`..`F`, `trace.teacher_trace` with the window's steps at 0.06 per step, as `run_teacher_runb_box`).
- Hooked students (`trace.run23`): window D learned push only (`winD_runa_push_p075_nolate`); our method in every window, full method and full method with the background copied back (`A31_OURS`: A `combo_full_n2_e030_p075_rmask` / `_rboth_c449`, B–E `winW_ladA_6` / `winW_ladA_7_6`, F `ladA_6` / `ladA_7_6`).

**Frames:** every recorded moment (decoded clean estimate x0): start, each student step or teacher step, after nudges, after marking the edit region, after the push, after the background copy, final. Figures later select columns: noise, after student steps 1–3 (teacher steps 6, 11, 16), final, plus the student's push/nudge moments (user: shared-moment columns).

**Fidelity check:** each traced final image must equal an untraced run of the same method, row and noise (mean absolute pixel difference ≤ 1); `trace.json` records every check and `all_match`. Afterwards, finals are compared with the stored test-set images where they exist.

**Not in this unit:** the appendix example with every window-D ablation row (needs the user's choice of prompt; a follow-up trace unit), slide and paper figures (made from these traces).

**Resources:** 1 job, 1× L40S, bu-mlb project, about 1 h (A28: 162 s for 9 methods, about 18 s per method with its check; 8 × 22 = 176). h_rt 3 h. Outputs (about 1 GB of frames) in `results/A31-generation-strips`, stored on bu-mlb with a link back.
