# E50: run-B learned push only, on the test rows

Branch `E50-run-b-push-only`, from `E49-run-b-background-kept-nudges`, which carries the E46–E49 code and the frame hooks. User (2026-12-03): "add no nudges at all only learned push for run b".

## Method (fixed now)

`combo_full_n0_e030_p075`: plain student step 1, then the run-B learned push (E31 `big_all_s{replicate}`, ×0.75, inside the edit region by construction), then plain steps 2–4. There are no nudges anywhere. This is the E39 part-A ablation, which then ran on different rows; here it runs on the E38 test rows.

## Rows, comparison, jobs

- **Rows and measures:** as in E44–E49 (the E38 rows; placement by paired bootstrap against the run-B method; quality; A24 pooled realism; A19 background kept).
- **Jobs:** 12 (4 shards × 3 replicates), about 10 min each, about 2 GPU-h. 1× L40S, 8 slots, h_rt 24:00:00, email bea.
