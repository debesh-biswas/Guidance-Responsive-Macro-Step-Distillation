# A19: paired background check (CPU, stored images only)

Branch `A19-paired-background-check`, from `main` 13c32d9.

## Why

The user asked why the guided teacher's background gap (6.4) is higher than ours (5.4) when its images look better. Three traced examples showed:
- the guided teacher's backgrounds are simplified and blurred;
- ours shows flat dark or blue blocks near the edit region.

The background gap is a set-level distance with the box and detections greyed out, so it may undercount artefacts next to the box.

## Measurements (fixed now)

**Rows:** the E38 rows (1,024 prompts × 3 replicates, 3,072 images per method) from the stored E38 images.

**Methods:**
- teacher unguided (`original`);
- teacher guided, table setting (`original_guided`);
- plain student (`tdm_plain`);
- student self-guidance;
- ours (`combo_full_n2_e030_p075_rmask`).

**Background:** the pixels outside the requested box dilated by 16 px. This is fixed for each row, so it is the same for every method.

**Per image, on 512 × 512 grayscale:**
1. **SSIM to the unguided teacher**, same prompt and noise, averaged over the background.
2. **SSIM to the method's own unguided model**, same prompt and noise: the guided teacher against the unguided teacher; the student methods against the plain student. This measures how much the guidance changed the background.
3. **Detail:** the background's mean absolute Laplacian. It is reported as a mean, and as a ratio to the unguided model's value.
4. **Flat-block share:** the fraction of background 16 × 16 patches (entirely in the background) whose grayscale standard deviation is below 4 (on a 0–255 scale).

**Uncertainty:** means with 95% intervals from 2,000 bootstrap resamples of prompts, keeping each prompt's 3 replicates together (seed 19).

**Visual:** a grid of 30 rows drawn at random (seed 2026) from replicate 0. Columns are the 5 methods, with the box drawn. The grid is not hand-picked.

This is descriptive and changes no earlier decision. It runs on 2 CPU cores and needs no GPU.
