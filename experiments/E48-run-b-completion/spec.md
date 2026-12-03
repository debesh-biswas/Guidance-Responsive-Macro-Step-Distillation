# E48: complete the run-B results table on the test rows

Branch `E48-run-b-completion`, from `main` 53efd21. User (2026-12-02): rerun the run-B rows that are missing or measured only on tuning prompts.

## Methods (fixed now)

- **`teacher_runb_box`: Teacher with box guidance (run B).** The teacher (classifier-free guidance 4.5, 20 steps) nudged once before each of steps 1–5 (899…719, η 0.06 each, whole image). This is E10 arm `window-0-0.30`; `layout.guidance.sample_path` with `WINDOW0`.
- **`combo_full_n2_e030_p075_rboth_a224`: … background kept (run B).** The run-B method (`…_rmask`) plus the plain student path from the same noise. Before the 674, 449 and 224 steps, the state outside M is replaced by the plain path's state at that noise level. This is `…_rboth` from E35/E38 plus the 224 anchoring, matching the E43 teacher and E47 run-A rule (anchor before every step whose input noise level is ≥ 224). It replaces the A22 tuning-prompt row (‡).
- **`combo_late_n2_e030_p075_rmask`: … no early nudges (run B).** The run-B method without the 2 whole-image half nudges at 899 (E38 candidate, unchanged code).

## Rows, comparison, jobs

- **Rows and comparison:** as in E41–E47 (the E38 rows; placement against the run-B method by paired bootstrap; per-shard quality means; A19 background kept).
- **Jobs:** 12 (4 shards × 3 replicates), all three methods per job, about 25 min each, about 5 GPU-h. 1× L40S, 8 slots, h_rt 24:00:00, email bea.
