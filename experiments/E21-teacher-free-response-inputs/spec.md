# E21 — teacher-free response inputs (TDM)

Branch `E21-teacher-free-response-inputs`. Registered before implementation and any run.

## Why

E19's U-Net (TDM, 41.7 ± 2.4% IoU≥0.50 vs scalar 32.3 ± 6.3%) needs the frozen teacher at generation time for two inputs:

1. **the teacher's cross-attention map** for the object token at s674 (one teacher forward);
2. **the teacher's first nudge δ674** (teacher forward + attention + backward).

The goal is a student that does not call the teacher. Training targets r* stay teacher-made, which is normal distillation.

## Hypotheses

Same TDM student, same 4,096 E19 training pairs and targets r*, same U-Net and training. Only the two inputs change.

| Variant | Attention input | Nudge input | Teacher at generation? |
|---|---|---|---|
| `tdm_unet_student_attn` | student | teacher δ674 | yes (isolates the attention swap) |
| `tdm_unet_student_nudge` (**A**) | student | student δ674 (same box-energy rule on the student, η = 0.06; one student backward) | no |
| `tdm_unet_no_nudge` (**B**) | student | none (channel zeroed) | no, and no backward pass |

- **H_A (primary):** A beats E19's `tdm_scalar` at IoU≥0.50.
- **H_B (primary):** B beats E19's `tdm_scalar` at IoU≥0.50.
- **Secondary:** each variant vs E19's teacher-input `tdm_unet` (the cost of removing the teacher), and A vs the plain student-guidance baseline `tdm_student_box_nudge` (1× student δ674 at 674, the standard teacher-free baseline).

## Data

- **Read only:** E19 replicate pairs (train/validation/development: s674, teacher δ674, r*). They are hash/fingerprint-checked through E19's stores.
- **New, per pair:** the student's attention mass at s674 (32×32, repeated to 64×64, the same layers and token as the teacher map) and the student δ674. These come from one student forward and backward, with no teacher calls.
- Rows, seeds, validation split and the development rows (64, E14 noise) are identical to E19. Confirmation/test stay closed.

## Model, training

E19 `LayoutUNet`, width 64, 10 input channels. The normalisation (training-set RMS per input group), AdamW, lr 3e-4, wd 0.01, cosine schedule, batch 32, clip 1.0, 60 epochs, selection by lowest validation MSE, and adapter seeds are all identical to E19. Each epoch is an atomic checkpoint.

## Image methods (TDM, 64 development rows, E14 noise)

`tdm_unet_student_attn`, `tdm_unet_student_nudge`, `tdm_unet_no_nudge` and `tdm_student_box_nudge` are generated live. At generation time, every input comes from the same source as in training.

E19's `tdm_plain`, `tdm_scalar` and `tdm_unet` per-image IoUs are read from the frozen E19 reports. Pairing is valid because the images are deterministic: same GPU type (L40S), same noise, and the live s674 is checked against the E19 pair.

Metrics are the same as E19: IoU 0.50/0.30/0.20/0.15, center, CLIP and pooled ratio, KID excess, FID and seconds per image.

## Decision rule (fixed in advance)

Pool 3 replicates × 64 rows. Run a paired prompt-cluster bootstrap of the IoU≥0.50 success difference (10,000 resamples, seed 19). This is done separately for A and B:

- **positive:** the variant − `tdm_scalar` has a 95% lower bound > 0, pooled CLIP ratio ≥ 0.95, and mean KID excess ≤ 0.006848.
- **negative:** complete, but any condition fails.
- **incomplete:** any replicate is missing.

There are two primary tests and no correction for running both, so the outcome is labelled exploratory. The 64 development prompts were seen in E14–E20.

## Resources

- One GPU job per replicate: 1× L40S (pinned, to match E19), 8 slots, 3 h walltime (same as E19; usage, not walltime, is charged), email on begin/end/abort.
- Estimate about 40 min per replicate:
  - student inputs, about 4,160 × 0.15 s ≈ 10 min;
  - three U-Net trainings, about 20 min;
  - four methods × 64 images, about 5 min.
- About 2 GPU-h total, with a ceiling of 6 GPU-h. Replicate 0 runs first.
- Submitted only after explicit user approval.
