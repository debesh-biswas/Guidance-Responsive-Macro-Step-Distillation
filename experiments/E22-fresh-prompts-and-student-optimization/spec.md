# E22 — fresh-prompt confirmation and frozen-student optimization baselines

Branch `E22-fresh-prompts-and-student-optimization`, from `main`. Registered before implementation and any run. E20 and E21 are still open on their own branches while their jobs run; E22 needs only code already on `main` (E19), so it is not stacked on them.

## Why

1. **Reused prompts.** Every result since E14 used the same 64 development prompts, and choices (architecture, inputs, baselines) were made while looking at them. The E19 gain (TDM U-Net − scalar, +9.4 points, 95% CI [4.2, 15.1]) has never been checked on unseen prompts.
2. **Weak baselines.** The only teacher-free baseline so far is a single 1× nudge. Reviewers will ask what simply guiding the frozen student harder, or optimizing through it, achieves, and at what cost per image.
3. **A role for the response network.** E21 (seed 0) suggests the network is weaker without the teacher. Even so, it may still save compute as a starting guess for optimization.

The teacher and the students are never retrained. The user excluded the "guided teacher for the first step" hybrid because it is not teacher-free.

## Prompts

- **Fresh test set:** the first 256 rows of the STUDY1 pool (`guidance_benchmark.studies.box_conditioned.data.study_rows(eligible())`, its fixed order). These COCO val2017 prompt/box pairs were never used by any PixArt experiment. They were seen only in STUDY1 with other models (GLIGEN, FLUX), and no PixArt method decision was made on them. The project confirmation file (positions 256–511, opened once by E10) stays closed and is asserted absent.
- **Tuning set:** the existing 64 E14 development prompts. They are already seen, so every strength and step size below is chosen on them and then frozen before the fresh set is generated.
- **Noise:** per replicate, one noise per fresh row, from the project's existing per-row rule (`response.protocol.noise_seed('development', development_noise_seed, row)`, the same rule E14–E21 use). The rows are new, so the noises are new.

## Frozen components (read only, hash-checked)

- The teacher PixArt-α, and the E12 TDM students 9601/9613/9623.
- E14 scalar α per replicate.
- The E19 selected `tdm_unet` weights and normalisation statistics per replicate.
- The detector (RT-DETR, confidence ≥ 0.3), CLIP, IoU cutoffs, CLIP ratio 0.95 and KID allowance 0.006848.

## Methods (TDM student, frozen)

| Method | What | Teacher at generation? |
|---|---|---|
| `teacher_unguided`, `teacher_guided` | 20-step teacher, without and with box guidance (the reference and the ceiling) | — |
| `tdm_plain` | no guidance | no |
| `tdm_scalar` | α · teacher δ674, added at 449 (E14) | yes |
| `tdm_unet` | E19 U-Net correction, added at 449 | yes |
| **M1 `tdm_student_nudges`** | box nudge computed through the student, applied before student steps in a tuned set S ⊆ {899, 674, 449}, n nudges per step, strength η | no |
| **M2 `tdm_noise_opt_K`** | Adam on the initial noise z for K steps. Loss: the student box energy summed over the student's 4 forward passes, plus a ReNO-style penalty keeping ‖z‖ near its initial value. Backprop through all 4 student steps. The image is generated from the final z. | no |
| **M3 `tdm_refine_net_K`** | correction c at 449, initialised at the E19 U-Net output, then K gradient steps on the student box energy over the student's 449 and 224 forward passes (backprop through 2 student steps) | yes (the U-Net uses the teacher δ674 and attention) |
| **M3 control `tdm_refine_zero_K`** | identical to M3, but c starts at 0 | no |

- K ∈ {1, 2, 5, 10} for M2 and M3. Each K is one image from the same optimization run, saved at that iteration.
- The box energy is the project's existing E = 1 − (object-token attention inside box) / (total), computed with the student's cross-attention (the same layers as the teacher's). The detector is never used for any gradient or tuning.
- Every method is timed on the same GPU type (seconds per image, including all backward passes) and counts its forward and backward passes.

## Tuning (on the 64 development prompts, replicate 0 noise, then frozen)

- **M1:** S ∈ {{899}, {899, 674}, {899, 674, 449}}, n ∈ {1, 2}, η ∈ {0.06, 0.12, 0.18}, 18 configurations.
- **M2:** Adam learning rate ∈ {0.005, 0.01, 0.02}, at K = 10.
- **M3:** normalised gradient step size ∈ {0.1, 0.25, 0.5} × (E19 training-set RMS of r*) per step, at K = 5. This applies to both starts, and each start is tuned separately.
- **Selection:** highest IoU ≥ 0.50 among configurations with CLIP ratio ≥ 0.95 and KID excess ≤ 0.006848; ties go to the cheaper configuration. If none passes the quality limits, the method is reported as failing quality, using its best configuration.
- The selected configurations are written to `tuning-selection.json` and committed before any fresh-set job is submitted.

## Primary question and decision rule (fixed in advance)

Pool 3 replicates × 256 fresh rows. Run a paired prompt-cluster bootstrap (10,000 resamples, seed 19) of the IoU ≥ 0.50 success difference.

- **Confirmation (primary):** `tdm_unet` − `tdm_scalar` has a 95% lower bound > 0, pooled CLIP ratio ≥ 0.95 and mean KID excess ≤ 0.006848.
  - Outcome `confirmed`, `not_confirmed` or `incomplete`.
  - If `not_confirmed`, the E19 claim is withdrawn.
- **Secondary (reported, not gating):**
  - `tdm_unet` vs M1, M2 (each K) and M3 (each K).
  - **Warm start:** `tdm_refine_net_K` − `tdm_refine_zero_K` at each K. The network "saves compute" if this is positive with a lower bound > 0 at K ≤ 2.
  - **Pareto:** a placement vs seconds-per-image chart over all methods, with the frontier marked.
- All IoU cutoffs (0.50/0.30/0.20/0.15), center-in-box, mean IoU, CLIP, FID/KID against `teacher_unguided`, and failure counts are reported for every method.

## Caveats stated up front

- The fresh rows come from the same COCO val2017 pool and eligibility rule, so this tests prompt overfitting, not domain shift.
- Training-seed variance is shown as mean ± std over 3 replicates. The bootstrap resamples prompts only.
- M3 is not teacher-free. Its control is.

## Resources

- **Tuning job:** 1× L40S, about 1 h.
- **Fresh-set jobs:** one per replicate, 1× L40S (pinned), 8 slots, 3 h walltime, email on begin/end/abort. Estimate per replicate:
  - teacher references, about 256 × 2.5 s ≈ 11 min;
  - plain/scalar/U-Net/M1, about 5 min;
  - M2, about 256 × 10 × 0.6 s ≈ 26 min;
  - M3 net and zero start, about 26 min.
- **Total:** about 1 + 3 × 1.2 ≈ 4.6 GPU-h, ceiling 9 GPU-h. Tuning runs first; fresh-set replicate 0 next; replicates 1–2 after it completes cleanly.
- **Memory risk:** M2 backpropagates through 4 PixArt passes. If it exceeds 48 GB, gradient checkpointing is turned on; the results do not change, only the time.
- Submitted only after explicit user approval.

## Amendment A (before implementation and any run, 2026-11-10)

1. **Noise rule.** The fresh-row noise uses the project's existing per-row derivation, so the shared evaluation code and the teacher-pairing checks apply unchanged.
2. **M3 step grid and scale.** It was {0.5, 1, 2} and is now {0.1, 0.25, 0.5}. The unit is now the training-set RMS of r* (E19 normalisation statistic, one constant per replicate) instead of the per-image U-Net output. This keeps the zero-start control teacher-free, because it never runs the U-Net. With K up to 10, the old grid could move c by up to 20× the U-Net's own correction. E18 showed that a single push 5× the normal size already breaks image quality.
3. **Exact grids.** All grids are fixed in `config.json`.

## Amendment B (2026-11-11, after the tuning selection was frozen at a43fb5b, before any fresh-set job)

The two additions below need no tuning. Neither changes the primary question, its decision rule, or any selected configuration.

1. **Matched-cost control `tdm_best4`.**
   - Draw 4 plain TDM samples per row and keep the one with the lowest student box energy, summed over the student's 4 forward passes. This is the same energy and summation as M2's loss. No gradients are used.
   - Sample 0 uses the row's paired noise, the same as every other method. Samples j = 1–3 use `sha256("E22|best_of|<seed>|<j>")` (first 8 bytes, mod 2^63).
   - Cost: 16 student forwards. That is about 4× `tdm_plain` and roughly the cost of the selected M1 (0.47 s, which is 3.6× plain).
   - Reported (not gating): selected M1 − `tdm_best4` (paired bootstrap), and `tdm_unet` − `tdm_best4`.
2. **M1 on the GAD student `gad_m1_<frozen TDM config>`, with reference `gad_plain`.**
   - The selected TDM M1 configuration is applied unchanged to the frozen GAD student (E12), using GAD's own cross-attention energy.
   - Reported (not gating): `gad_m1` − `gad_plain`.
   - Context only, not a comparison: E20's GAD dev numbers.
3. **Resources:** about 6 extra minutes per replicate. The total estimate is about 5 GPU-h, within the 9 GPU-h ceiling.
4. **Test-set use:** the 256 fresh rows are evaluated once per frozen method. A later method may use them only if its settings are frozen on the 64 dev prompts first. Any method that is iterated after seeing fresh results needs a separate unseen set.
