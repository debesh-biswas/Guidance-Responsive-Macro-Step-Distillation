# E37: full confirmation of the frozen E35 method on the project's closed confirmation set (run once)

Branch `E37-closed-set-confirmation`, from `main` ad0f08d (E36 merged). User: "do full confirmation then", choosing the closed confirmation set over unused train2017 prompts.

- **Method and rule:** identical to E36. The method is frozen at `combo_full_n2_e030_p075`. The rule was fixed in the A15 spec (fae385d) and is reused unchanged. Nothing is tuned.

## Rows

All 256 rows of `data/coco2017-prompts/confirmation.jsonl` (COCO val2017), in file order, × 3 replicates (noise seeds 9203/9209/9221, the project noise rule).

- **History of these rows:** opened once before, in E10 (teacher layout-guidance headroom, job 8193396). No student, response network, push network or tuning step has used them.
- **Asserted:**
  - the file hash is recorded;
  - the rows are disjoint from all 813 STUDY1 rows (E22/E34/E35/E36 and the remainder), and from PixArt train/dev.

## Generated in the same jobs

- the teacher stores `original`, `original_guided` and `reference`;
- `tdm_plain`, M1 (`tdm_m1_s899-674-449_n2_e060`) and `combo_full_n2_e030_p075`.

Afterwards, a `kid_ci --unit e37` job runs the paired bootstrap with the A13 pipeline checks.

## SUCCESS (all four; identical to E36)

1. **Placement:** pooled IoU≥0.5 − M1, paired prompt-cluster bootstrap (10,000 resamples, seed 19), lower95 > 0;
2. **CLIP:** pooled CLIP ratio ≥ 0.95;
3. **KID:** mean KID excess ≤ 0.006848;
4. **Background non-inferiority:** masked KID (method − M1) upper95 ≤ 0.002 (`kid_ci`).

Anything else is `not_confirmed`. If the pipeline checks fail, the outcome is `invalid`. The test runs once and is not repeated. This uses the reserved confirmation set.

## Resources

- **Generation:** 3 jobs (1× L40S, 8 slots, h_rt 24:00:00, email bea), about 25–30 min each.
- **Intervals:** 1 `kid_ci` job, about 10 min.
- **Total:** about 1.5 GPU-h.
