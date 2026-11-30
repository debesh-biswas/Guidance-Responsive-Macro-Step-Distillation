# E38: select a background-cleaner configuration on 1,024 used rows, then confirm once on 1,024 new train2017 rows

Branch `E38-clean-background-large-confirmation`, from `main` 0c8d551 (E37 merged). User: "ok do 3", meaning (1) make the background clearly cleaner, then (2) a larger final test. The teacher, the students and the E31 networks are frozen; nothing is trained.

## Why

**E37 was not confirmed.** Placement vs M1 was +13.5 [+9.6, +17.6], but the masked KID (background) difference vs M1, +0.0007 [−0.0007, +0.00225], missed the 0.002 non-inferiority margin at its upper bound.

**Two causes:**
1. The selected `combo_full_n2_e030_p075` is not cleaner than M1. Its background is only tied with M1's.
2. With 256 rows, the interval is wide.

**E35 Stage 1 found cleaner configurations.** On the E22 fresh rows, masked KID was: `full_p075_rmask` 0.0059, and `late_p075` variants 0.0049–0.0051. M1 scored 0.0064 on the same rows.

## Stage 1: selection on 1,024 used rows (tuning; nothing here is a result)

**Row sets** (all have teacher stores and M1 from earlier units):
- **A:** the E22 fresh rows (E22/E34/E35 Stage 1);
- **B:** STUDY1 rows 256–511 (E35 Stage 2);
- **C:** STUDY1 rows 512–767 (E36);
- **D:** the closed confirmation rows (E37).

Each set has 256 rows × 3 replicates, with the same noise rule.

**Candidates:**
- `combo_full_n2_e030_p075` (current);
- `combo_full_n2_e030_p075_rmask`;
- `combo_full_n2_e030_p075_rboth`;
- `combo_late_n2_e030_p075`;
- `combo_late_n2_e030_p075_rmask`.

These are the E35 region options, unchanged.
- **Set A:** all candidates and their scores already exist (E35 Stage 1 reports), and are reused.
- **Sets B–D:** the four new candidates are generated here (9 jobs) and scored against that set's existing teacher store.
- **Existing results reused:** `combo_full_n2_e030_p075` and M1 on B–D come from the E35/E36/E37 reports. M1's masked KID on A comes from A14 (0.006433); pusheval and `kid_ci` point estimates are identical, as verified in A14 and A15.

**Per candidate c:**
- **ΔIoU:** pooled IoU≥0.5 − M1, by paired prompt-cluster bootstrap over all 1,024 rows × 3 replicates (10,000 resamples, seed 19);
- **CLIP:** the mean over the 4 sets of the pooled CLIP ratio;
- **KID:** the mean over the 4 sets of KID excess;
- **Δmask:** the mean over the 4 sets of (masked KID c − masked KID M1).

**Selection rule (fixed now):**
- **Eligible:** CLIP ≥ 0.96, KID ≤ 0.9 × 0.006848, ΔIoU lower95 > 0, and Δmask ≤ 0.
- **Clearly cleaner:** Δmask ≤ −0.0005. Among the clearly cleaner eligible candidates, pick the highest pooled IoU; ties go to the lower Δmask.
- **If no eligible candidate is clearly cleaner:** pick the eligible candidate with the lowest Δmask.
- **If none is eligible:** stop with a negative result, and Stage 2 does not run.
- `selection.json` is committed before Stage 2.

## Stage 2: confirmation on 1,024 new rows (run once)

**Rows:** train2017 pool rows 12,288–13,311 (`pushdata.train_pool(13312)[12288:]`, the project eligibility rule), × 3 replicates (noise seeds 9203/9209/9221).
- **Asserted:**
  - the pool order is prefix-stable (verified: `train_pool(12288)` is the prefix of `train_pool(13312)`);
  - no image overlaps the 12,288 rows the push networks were trained on;
  - no val2017 image is included (checked inside `train_pool`).
- **Disclosed:** these captions come from the same train2017 source as the push-network training prompts (different images), and the students were distilled on train2017 captions. Both affect M1 equally, so the comparison with M1 is fair, but this is a same-source test, not a val2017 one.

**Generated** in 4 shards of 256 rows per replicate (12 jobs):
- the teacher stores `original`, `original_guided` and `reference`;
- `tdm_plain`, M1 and the selected configuration.

Then one `kid_ci --unit e38` job pools all 1,024 rows per replicate:
- the KID reference is the union of the shard reference sets;
- the pipeline checks are the stored-feature cosine gap ≤ 0.001, and per-shard masked KID of the selected configuration reproducing the shard reports within 1e-6.

**SUCCESS** (all four; the E36 rule, computed on the pooled 1,024 rows):
1. **Placement:** pooled IoU≥0.5 − M1, paired prompt-cluster bootstrap, lower95 > 0;
2. **CLIP:** pooled CLIP ratio ≥ 0.95, averaged over the shards;
3. **KID:** pooled KID excess (`kid_ci` point) ≤ 0.006848;
4. **Background:** masked KID (selected − M1), `kid_ci` pooled bootstrap, upper95 ≤ 0.002.

Anything else is `not_confirmed`; failed pipeline checks give `invalid`. The test runs once.

## Resources

- **Stage 1:** 9 jobs, 4 configurations × 256 rows, about 20–30 min each.
- **Stage 2:** 12 jobs, 256 rows × 6 methods, about 25–30 min each; then 1 `kid_ci` job (1,024 rows, about 30–40 min; 2 h limit).
- **Total:** about 10 GPU-h. Jobs use 1× L40S and 8 slots, with email bea.
