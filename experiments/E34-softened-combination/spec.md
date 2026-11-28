# E34: softened learned-push + M1 combination (tuned on dev, confirmed once on fresh prompts)

Branch `E34-softened-combination`, from `main` 32773de (E32 and E33 merged). Registered before implementation and before any run. This is the user's choice ("try 1"). There is no training and no teacher at generation. The teacher, the students and the E31 networks are frozen.

## Why

E32 found that combining the E31 learned push with M1's nudges places objects far better than M1:
- `combo_full` 81.2, +15.1 [+8.3, +22.4];
- `combo_late` 75.5, +9.4 [+3.1, +16.1].

Both failed every quality limit, because the stacked guidance is too strong. E34 looks for a softer combination that keeps part of the placement gain and passes quality.

## Stage 1: tuning grid (dev, 64 E14 rows × 3 replicates, E25 noise pairing)

Every configuration uses the E31 `big_all_s{r}` network, with replicate r using seed r, from the plain student path, as trained.

| Factor | Values |
|---|---|
| Structure | `late`: push at 674, then M1 nudges before 674 and 449. `full`: M1 nudges at 899 first; the network sees the nudged start; then the push at 674 and the nudges before 674 and 449. These are the E32 definitions. |
| M1 nudges per step, n | 1, 2 |
| Nudge strength, η | 0.03, 0.06 (the project's normalized step) |
| Push scale, s | 0.75, 1.0 (multiplies the network's push) |

That is 16 configurations, named `combo_{late,full}_n{n}_e{η×1000}_p{s×100}`. Two of them repeat E32 (n2, η 0.06, s 1.0). The references `tdm_plain` and M1 are run in the same jobs.

**Selection rule (fixed now; dev data, so this is tuning):**
- Among configurations that pass quality (pooled CLIP ratio ≥ 0.95, mean KID excess ≤ 0.006848, mean masked KID ≤ 0.0073), pick the highest pooled IoU≥0.5.
- Ties go to the cheaper configuration (fewer nudges, then `late` before `full`).
- If no configuration passes quality, stop: report a negative result, and Stage 2 does not run.
- The selection is written to `selection.json` and committed before Stage 2.

## Stage 2: fresh confirmation (run once)

- **Rows:** the 256 E22 fresh rows × 3 replicates, with E22's noise rule, so every image pairs with E22's M1 images and teacher stores. E22's results are read only.
- **Generated:** only the selected configuration.
- **Scoring:** E22's fresh `reference` and `original` teacher stores serve as the KID reference. Masked KID uses the A12 masks.
- **SUCCESS** requires:
  - pooled IoU≥0.5 of the selected configuration − E22 M1 > 0 by the paired prompt-cluster bootstrap (10,000 resamples, seed 19), with lower95 > 0; AND
  - quality passing: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, mean masked KID ≤ 0.0073.
- **Reported:** the result, seconds per image, and the A13-style KID difference vs M1.
- **No further tuning on the fresh rows.** Anything changed after Stage 2 needs a new unseen set.

## Resources

- **Stage 1:** 3 jobs (one per replicate), 18 methods × 64 images, about 45–60 min each.
- **Stage 2:** 3 jobs, 1 method × 256 images, about 20 min each.
- **Total:** about 3.5 GPU-h. Jobs use 1× L40S, 8 slots, h_rt 24:00:00, with email on begin/end/abort.
- **Approved by the user:** "try 1". This covers the tuning and the single confirmation it described.
