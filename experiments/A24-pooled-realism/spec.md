# A24: pooled realism gap for the rows marked † (stored features, CPU)

Branch `A24-pooled-realism`, from `main`. User: "yes compute it for all rows".

## Why

The rows added after E38 report the realism gap as an average over test-set quarters (†). The E38 rows report the pooled value from `kid_ci`. The two bases differ (learned push, run B: 3.6 pooled, 4.0 per quarter), so they are not comparable.

## Method (fixed now)

The `kid_ci.excess_draws` point estimate, unchanged:
- **Per replicate:** the 1,024 E38 rows, with the four shards concatenated in row order. KID(method, `reference`) − KID(`original`, `reference`), unbiased MMD² with the project polynomial kernel, on the stored Inception features (`*.features.npz`).
- **Then:** the mean over the 3 replicates.
- **Interval:** 95% from 2,000 prompt resamples (seed 19), the same resampling as `kid_ci`.

**Validation (must pass before any value is reported):** the E38 `kid-ci` points for `tdm_plain`, self-guidance, the run-B method and `original_guided` must be reproduced to within 1e-6.

## Methods

`teacher_fenced` (E42), `teacher_anchored` (E43), `combo_early_n2_e030_p075` (E44), `teacher_runa_fenced`, `teacher_runa_anchored`, `runa_push_p075` (E46), `runa_push_p075_anchor`, `runa_push_p075_nolate` (E47), `teacher_runb_box`, `combo_full_n2_e030_p075_rboth_a224`, `combo_late_n2_e030_p075_rmask` (E48).

CPU only, 2 cores.
