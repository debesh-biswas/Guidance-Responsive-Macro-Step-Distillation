# A22: per-image background kept for the background-anchored student variant (stored E38 tuning images)

Branch `A22-anchored-student-background`, from `main` de38682. CPU only, no new generation. User: "just do the background kept for it".

## Rows and methods

- **Rows:** the E38 tuning sets B, C and D (3 × 256 rows × 3 replicates), from the stores `results/E38-…/tune-{B,C,D}-replicate-r`.
- **Plain student and self-guidance:** from the E35, E36 and E37 confirm stores, same rows and replicate noise. The noise hash was checked to match.
- **Methods compared with the plain student (`tdm_plain`):**
  - `combo_full_n2_e030_p075_rmask` (the method);
  - `combo_full_n2_e030_p075_rboth` (fence plus the plain-student background copied back before the 674 and 449 steps);
  - `tdm_m1_s899-674-449_n2_e060` (self-guidance).

## Measures

The A19 measures, unchanged: background SSIM to the plain student (background kept), detail ratio and flat-patch share. The background is outside the box + 16 px. Means with 95% prompt-cluster bootstrap intervals (2,000 resamples, seed 19).

This is descriptive. It informs whether to run a full background-anchored student on the test set.
