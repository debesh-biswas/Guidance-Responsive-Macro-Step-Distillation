# E47: run-A student variants (background kept; no later nudges)

Branch `E47-run-a-student-variants`, from `E46-run-a-evaluation` 17b1364. It is stacked on E46 because it reuses E46's `run_runa_student`; E46's jobs are running and its code is final. User (2026-12-02): "queue the remaining student runs for run A".

## Methods (fixed now)

Both start from the E46 run-A student (`runa_push_p075`: plain steps 1–2; the run-A push ×0.75 at 449 inside M; 2 half nudges at 449, fenced once per pair; steps 3–4):

- **`runa_push_p075_anchor`, background kept.** The plain student path (no push, no nudges) runs alongside from the same noise. Before step 3 (at 449) and before step 4 (at 224), the state outside M is replaced by the plain path's state at the same noise level: x ← plain + M ⊙ (x − plain). At 449 this changes nothing (the push and the nudges are already inside M); at 224 it removes what step 3 spread outside M. This mirrors the E43 teacher rule (anchor after every step whose new noise level is ≥ 224).
- **`runa_push_p075_nolate`, no later nudges.** The run-A push only: no half nudges at 449.

**"No early nudges" for run A is the E46 method itself:** the run-A student has no nudges before step 3, so there is nothing separate to run.

## Rows, comparison, jobs

- **Rows and comparison:** as in E46 (the E38 rows; placement against the run-B method by paired bootstrap; per-shard quality means; A19 background kept).
- **Jobs:** 12 (4 shards × 3 replicates), both methods per job, about 15 min each, about 3 GPU-h. 1× L40S, 8 slots, h_rt 24:00:00, email bea.
