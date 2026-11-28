# A14: masked KID and KID intervals on the fresh rows (E34 selected vs E22 M1)

Branch `A14-fresh-masked-kid`, from `main` 9ea7435 (E34 merged). Registered before its job. No images are generated and nothing is trained. User: "yes run the check".

## Question

E34 Stage 2 failed only on masked KID: 0.0090 against the 0.0073 limit, which was derived on dev. M1's masked KID was never measured on the fresh rows. This unit asks:

1. Is the E34 masked-KID failure distinguishable from noise across prompts?
2. Is the E34 method worse than M1 on masked and unmasked KID, on the same fresh rows and noise?

## Data (read only)

- **Rows:** the 256 E22 fresh rows × 3 replicates (noise seeds 9203/9209/9221), exactly the rows scored in E34 Stage 2.
- **Student:**
  - `combo_late_n2_e030_p100` (E34 fresh stores);
  - `tdm_m1_s899-674-449_n2_e060` (M1) and `tdm_plain` (E22 fresh stores).
- **Teacher:** `original_guided`, plus the KID reference sets `reference` and `original` (E22 fresh teacher stores).

## Method

The A13 method (`pixart/kid_ci`), unchanged:
- stored Inception features for KID;
- the A12 masking, with features recomputed on GPU, for masked KID;
- the official unbiased KID excess, averaged over replicates;
- a paired prompt-cluster bootstrap (10,000 resamples, seed 19; the same row indices for all replicates and methods).

The row boxes come from each unit's stored `generated.json` row, and must agree across stores (asserted).

**Pipeline check:** recomputed unmasked features must match the stored ones (max cosine gap ≤ 0.001). The E34 masked-KID point estimate must reproduce the Stage 2 value, 0.009022 (within 1e-6).

**Reported, for KID excess and masked KID per row:**
- the point estimate and its 95% interval;
- the interval's position relative to its limit;
- the paired difference vs M1, with its interval.

## Reading (fixed now)

- If E34 − M1 masked KID has lower95 > 0, E34 really is worse than M1 at the edit area on fresh rows.
- If the interval crosses 0, the failure is not distinguishable from M1's level. This is a report only: it changes no limit and does not reverse the E34 `not_confirmed` decision.

## Resources

1 job: 1× L40S, 8 slots, 4 worker cores, h_rt 1 h, email bea. About 2,300 images are masked and featurized; estimated at 15–25 min.
