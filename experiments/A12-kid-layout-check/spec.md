# A12: is the KID failure layout change or image damage? (object-masked KID)

Branch `A12-kid-layout-check`, from `main` at 8dafaae (E24 merged). This is an analysis of existing E24 images. It generates no new images and trains nothing. It is registered before the analysis job runs.

## Question

In E23 and E24, every method that places objects better than M1 failed the KID limit (excess ≤ 0.006848). Many of them passed or nearly passed CLIP.

KID compares the guided images with **unguided** teacher images. Moving the object into the box, which is the intended effect, could therefore raise KID even without visible damage. This analysis asks: does the KID failure remain when every object region is hidden?

**Check 1 (visual, already done, not gating).** These grids are in `results/A12-kid-layout-check/`. They compare 16 dev prompts from replicate 0 across the plain student, M1, B, A swap449, the teacher with 10 early nudges, the guided teacher reference and the unguided teacher.
- B, A and the early-nudged teacher often replace the scene with a flat white or single-colour background ("product shot" look).
- The passing guided reference keeps its scenes; M1 mostly does.

## Method

- **Images:** the saved E24 PNGs for each replicate (0–2) × 64 dev rows, plus the E14 teacher store (`original`, `reference`, `original_guided`) for the same rows and noise seed.
- **Mask per image:** the given target box, plus every detection of the target category with confidence ≥ 0.3 (from that image's stored RT-DETR record). The mask is filled with mid-grey (127, 127, 127).
  - The reference and unguided images get their own detections masked, so the object is hidden wherever it is.
  - The mean masked area fraction is reported.
- **Features and KID:** the same frozen Inception-v3 (avgpool 2048) and the same preprocessing as the evaluator. KID excess is computed exactly as in `student.controls`: masked excess = KID(method, reference) − KID(original, reference), all masked.
- **Pipeline check:** unmasked features are recomputed for every image and must match the stored features (cosine ≥ 0.999 for every image). Otherwise the analysis is invalid.
- **Methods:**
  - From E24: `tdm_plain`, `tdm_m1_s899-674-449_n2_e060`, `b_add674_e060`, `a_swap449_e060_s2`, `s0_teacher_n05`, `s0_teacher_n10`, `s0_teacher_n15`.
  - From the E14 store: `original_guided`.

## Decision rule (fixed now)

**Control (validity).** The masked excess of `tdm_plain` and of M1 must be ≤ 0.006848 (mean over replicates). Otherwise masking itself creates excess and the analysis is inconclusive.

**For each method that fails the official KID limit:**
- If its mean masked excess is ≤ 0.006848, the failure is **"layout-attributable"**.
- Otherwise it is **"damage outside the object region"**.

This analysis does not change any registered limit or past decision. Any proposal to change the quality metric would be a separate registered protocol change.

## Resources

1 job, 1× L40S, 8 slots, 1 h walltime, email on begin/end/abort. About 4,600 images through Inception, roughly 10 min. Approved by the user ("you run the check 2 on gpu").
