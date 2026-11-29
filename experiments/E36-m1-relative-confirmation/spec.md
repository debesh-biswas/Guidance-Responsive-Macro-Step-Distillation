# E36: M1-relative confirmation of the frozen E35 method on new rows (run once)

Branch `E36-m1-relative-confirmation`, from `main` 9760aa7 (A15 merged). User: "do".
- **The rule** was fixed in `experiments/A15-confirm-masked-kid/spec.md` (commit fae385d) before A15's job ran. It is restated here unchanged.
- **Nothing is tuned.** The method is frozen: `combo_full_n2_e030_p075`, the E35 selection; the teacher, the students and the E31 networks are frozen.

## Rows

STUDY1 rows 512–767 (`study_rows(eligible())[512:768]`), × 3 replicates, with noise seeds 9203/9209/9221 (the E22 noise rule).
- **Asserted:** disjoint from STUDY1 rows 0–511 (E22/E34/E35), from PixArt train/dev, and from the closed confirmation file.
- **Unused so far:** no PixArt unit has generated or scored these rows.

## Generated in the same jobs

- the teacher stores `original`, `original_guided` and `reference`, as the KID reference;
- `tdm_plain`, M1 (`tdm_m1_s899-674-449_n2_e060`) and `combo_full_n2_e030_p075`.

Afterwards, one `kid_ci --unit e36` job recomputes the masked features and runs the A13 paired bootstrap. It must reproduce the job-computed masked KID within 1e-6, and the stored-feature cosine gap must be ≤ 0.001.

## SUCCESS (all four)

1. **Placement:** pooled IoU≥0.5 of the method − M1, paired prompt-cluster bootstrap (10,000 resamples, seed 19), lower95 > 0;
2. **CLIP:** pooled CLIP ratio ≥ 0.95;
3. **KID:** mean KID excess ≤ 0.006848;
4. **Background non-inferiority to M1:** masked KID (method − M1), by the `kid_ci` paired bootstrap, has upper95 ≤ 0.002.

Anything else is `not_confirmed`. If the `kid_ci` pipeline checks fail, the outcome is `invalid`; this is reported, and the run is not repeated with changes.

## Resources

- **Generation:** 3 jobs (1× L40S, 8 slots, h_rt 24:00:00, email bea), about 25 min each.
- **Intervals:** 1 `kid_ci` job (1 h limit), about 10 min.
- **Total:** about 1.5 GPU-h.
