# A13: uncertainty of KID excess and masked KID (analysis of existing images)

Branch `A13-kid-uncertainty`, from `main` 0070c4c (E27 merged). This is Stage 0 of the staged plan the user approved. The plan was reviewed by fable-driver and its amendments are adopted here. The unit is registered before its job runs. No images are generated and nothing is trained.

## Question

In E27, `mask2` failed the KID limits by a small margin: KID excess 0.0099 against 0.006848, and masked KID 0.0117 against 0.0073. No interval was ever placed on these KID numbers. This unit asks whether those failures, and the passes of the other rows, are distinguishable from noise across prompts.

## Data (read only)

- **Student rows**, from the E27 stores (`results/E27-stronger-masked-target-headroom/replicate-{0,1,2}/student`), all generated in the same run and from the same noise: `tdm_plain`, `tdm_m1_s899-674-449_n2_e060` (M1), `b_mask`, `mask2`, `mask_k2_s075`.
- **Teacher rows**, from the E14 teacher stores of the same replicates:
  - `original_guided`, the guided teacher reference;
  - `reference` and `original`, the KID reference sets as in every earlier unit.
- **Scope:** 64 dev rows × 3 replicates.

## Method

**Unmasked features.** The stored Inception features (`*.features.npz`) are used as they are.

**Masked features.** One GPU job recomputes them with the A12 procedure:
- grey out the target box and every confident (≥ 0.3) target-category detection from the image's own stored RT-DETR record;
- then compute frozen Inception-v3 avgpool features.

The masks are built for every listed row and for the teacher `reference` and `original` sets.

**Point estimate.** KID excess = KID(method, reference) − KID(original, reference). This is the official unbiased MMD (`layout/metrics.kid`), computed per replicate and then averaged over the 3 replicates. It reproduces the reported values.

**Bootstrap (prompt clusters, paired).**
- 10,000 resamples, seed 19.
- Each resample draws 64 dev rows with replacement. The same indices are used for every replicate and every row, so the comparison is paired.
- For each replicate, the MMD terms are recomputed on the resampled sets. Within-set kernel pairs that come from the same original row, including the diagonal, are excluded: this is the U-statistic. Cross-set pairs are all kept.
- The excess is averaged over the replicates, and the 2.5 and 97.5 percentiles give the interval.

**Reported, per row, for both KID excess and masked KID:**
- the point estimate and its 95% interval;
- the position of the interval relative to its limit (0.006848, or 0.0073 for masked KID): entirely above, entirely below, or across;
- the paired difference vs M1, with its interval.

This is a report only. It changes no registered limit or past decision.

## Resources

1 job: 1× L40S, 8 slots, 1 h walltime, email on begin/end/abort. It covers about 8 × 64 × 3 = 1,536 masked images through Inception, plus the CPU bootstrap, in roughly 10 min.
