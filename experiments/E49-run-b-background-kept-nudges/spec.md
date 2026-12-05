# E49: which region-only nudge sets the run-B background-kept student needs

Branch `E49-run-b-background-kept-nudges`, from `A23-animation-traces`, which carries the E48 code and the generator frame hooks. User (2026-12-03): remove one set of the student's half nudges, then both sets, and compare all three with the current method.

## Variants (fixed now)

All are `combo_full_n2_e030_p075_rboth_a224` (E48): 2 whole-image half nudges at 899; the run-B push ×0.75 inside M; plain-student background copied outside M before the 674, 449 and 224 steps. Only the region-only half-nudge sets differ:

| Method | Set before step 2 (674) | Set before step 3 (449) |
|---|---|---|
| `…_rboth_a224` (E48, existing) | yes | yes |
| `…_rboth_a224_no674` | no | yes |
| `…_rboth_a224_no449` | yes | no |
| `…_rboth_a224_nolate` | no | no |

When a set is dropped, the state still gets its background copy before that step. Only the nudges are removed.

## Rows, comparison, jobs

- **Rows:** the E38 rows (4 shards × 256 × 3 replicates).
- **Measures:**
  - placement by paired bootstrap against the run-B method and against the E48 background-kept student;
  - per-shard quality, plus the A24 pooled realism and the A19 background kept for each new variant.
- **Jobs:** 12 (4 shards × 3 replicates), all three new methods per job, about 15 min each, about 3 GPU-h. 1× L40S, 8 slots, h_rt 24:00:00, email bea.
