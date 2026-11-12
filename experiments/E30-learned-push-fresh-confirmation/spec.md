# E30: fresh-prompt confirmation of the learned push (Stage 4)

Registered before implementation and before any run, on branch `M3-learned-push-pipeline`. This is Stage 4 of the approved staged plan. It runs **only if E29 selects a method:** `net12`, or `net1` per E29's rule. Everything is frozen beforehand, and the fresh rows are looked at once.

## Data

- The 256 E22 fresh rows (the first 256 of `study_rows(eligible())`) × 3 replicates.
- The noise rule is the same as E22's, so every image pairs with E22's M1 images and teacher stores.
- E22's fresh teacher stores (`reference`, `original`, `original_guided`) and its M1 per-image results are read only.

## Method

- **Generate:** the selected learned method, with replicate r using network seed r, into a new store under `results/E30-…`.
- **Score:** as in E22, with the same evaluator. KID excess is computed against E22's fresh `reference`/`original`. Masked KID uses the A12 masks.

## Decision rule (fixed now)

**Success** requires both:
- **placement:** pooled IoU≥0.5 of the method − E22 M1 (same rows and noises) > 0, by a paired prompt-cluster bootstrap (10,000 resamples, seed 19) with lower95 > 0;
- **quality:** pooled CLIP ratio ≥ 0.95, mean KID excess ≤ 0.006848, and mean masked KID ≤ 0.0073.

**Also reported:** the A13-style KID intervals vs M1, and seconds per image.

## Resources

3 jobs, one per replicate, 1× L40S each, about 30 min each.
