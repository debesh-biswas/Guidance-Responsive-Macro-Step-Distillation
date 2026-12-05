# A25: visible seams at the edit-region border (run A and run B students)

Branch `A25-edit-region-seams`, from `A23-animation-traces`, which carries the E46–E48 code. User: run-B background-kept images show visible patches around the object; measure the seam "for both A and B".

## Stage 1 (GPU): recompute the edit regions used

For every E38 row and replicate (1,024 × 3):

- **Run-B pipeline** (`combo_full_n2_e030_p075_rmask` and `…_rboth_a224`): noise → 2 half nudges at 899 → student step → M from the student's attention at 674 (`inputs674`).
- **Run-A pipeline** (`runa_push_p075` and `…_anchor`): noise → plain steps at 899 and 674 → M at 449 (`inputs449`).

The noise seed is read from each stored image's `generated.json`. The regenerated noise must match its stored `initial_noise_sha256`, otherwise the row is an error. Output is M at 64 × 64 per row.

**Jobs:** 12 (4 shards × 3 replicates), 1× L40S, about 5 min each, about 1 GPU-h.

## Stage 2 (CPU): seam measures (fixed now)

Per image, M is upsampled to 512 × 512 (bilinear) and thresholded at 0.5. Two bands along its border:
- **inner:** within 8 px inside the border;
- **outer:** within 8 px outside it.

Each method is compared with the plain student (`tdm_plain`) from the same noise:

1. **Edge ratio:** mean Sobel gradient magnitude (grayscale) over the inner ∪ outer band, method ÷ plain. 1 means no extra edges at the border.
2. **Colour step:** |mean RGB(inner) − mean RGB(outer)|, method minus plain, on a 0–255 scale. 0 means no extra jump across the border.

Images whose outer band is empty (the region covers the whole image) are skipped and counted. Results are means with 95% prompt-cluster bootstrap intervals (2,000 resamples, seed 19).

**Methods:**
- **Run B:** `combo_full_n2_e030_p075_rmask` (E38), `combo_full_n2_e030_p075_rboth_a224` (E48).
- **Run A:** `runa_push_p075` (E46), `runa_push_p075_anchor` (E47).

This is descriptive.
