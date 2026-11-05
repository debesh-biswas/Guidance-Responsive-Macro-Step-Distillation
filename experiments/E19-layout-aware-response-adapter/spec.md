# E19 — layout-aware response adapter (fixed learning setup)

Branch `ReAttempt` (user-named). Registered before implementation and any run.

## Why

E14 and E18 failed for learning-setup reasons visible in their own logs:

1. **Missing inputs.** The adapter saw only [s674, δ674]: no box, no prompt. The target depends directly on both.
2. **Too little data.** 512 pairs for a 4×64×64 output; E18 dev error rose from epoch 1 and train error only fell 0.997→0.835 (normalised).
3. **Wrong objective/use.** E18 trained MSE on a unit direction and then rescaled the output to a fixed size, amplifying prediction noise (KID excess 0.053).
4. **Too small a view.** ResponseNet is 14 stacked 3×3 convolutions at 64×64, a ≈29-pixel receptive field. Moving an object into a distant box needs global context.

The E14 target r* = guided449 − unguided449 (five teacher nudges) is the right target: transported exactly it gives 65% IoU≥0.50 (vs 32% for the scalar). The four later nudges are not unobservable. The teacher is deterministic, so they are a function of s674, the prompt and the box. E14 simply did not give the adapter the prompt or box, or the capacity to use them.

## Hypothesis

H1 (primary): a layout-aware U-Net adapter trained on 8× more data to predict r* gives higher IoU≥0.50 placement than the fitted scalar, with quality preserved.
H2 (ablation): removing the box and attention inputs from the same U-Net (same data and training) reduces placement. This isolates fix 1.

## Inputs, target, model

- **Inputs (10 channels, 64×64):**
  - s674 (4)
  - δ674 (4)
  - the target box mask at 64×64 (1)
  - the frozen teacher's cross-attention mass for the object token at s674 (1). This is 32×32, upsampled by pixel repetition, and computed by one teacher forward.
- **Normalisation:** each group is divided by its training-set RMS. The target is divided by its training-set RMS and multiplied back at output.
- **Target:** r* at t=449, the correction added to the student's own 449 state (exactly as E14). No rescaling at inference; the output is used at its predicted size.
- **Model:** a U-Net, 64→32→16→8 with strided-conv down and conv+PixelShuffle up, so it is deterministic on GPU. It has residual GroupNorm/SiLU blocks and skip connections, base width 64 (widths 64/128/256/256) and a zero-initialised output. Receptive field covers the whole latent.

## Data

- **Train/validation:** E14's 512 train rows × 8 noise seeds = 4,096 pairs per replicate. Seed k = SHA256(`E19|train|{train_noise_seed}|{k}|{image_id}|{caption_id}`), k=0..7. Every 10th train row (train index % 10 == 0, 52 rows, all 8 seeds) is validation, used only to choose the epoch.
- **Development:** E14's 64 rows and noise seeds, recollected (deterministic) and checked against the E14 cache.
- Confirmation/test stay closed. Teacher, students, detector, CLIP and thresholds are unchanged. Scalar α is E14's frozen per-replicate value.

## Training

- **Optimiser:** AdamW, lr 3e-4, weight decay 0.01, cosine decay to 0, batch 32, grad clip 1.0, 60 epochs, fp32, deterministic algorithms.
- **Loss and selection:** MSE in normalised units. The chosen epoch is the one with the lowest validation MSE (ties go to the earliest). Every epoch is an atomic checkpoint with validated resume.
- The ablation is trained identically with the box and attention channels set to zero.

## Fit evaluation (before images)

On validation and development pairs, report for U-Net, ablation, scalar α·δ and identity:
- relative MSE ‖ĉ−r*‖²/‖r*‖²
- cosine
- norm ratio ‖ĉ‖/‖r*‖
These are reported, not gating.

## Image methods (development rows, live from the E14 noise)

tdm_plain, tdm_scalar, gad_box_nudge, tdm_transport_oracle, tdm_unet, tdm_unet_no_layout. Metrics as E14: IoU 0.50/0.30/0.20/0.15, center, CLIP and pooled ratio, teacher-reference FID/KID, KID excess and seconds per image. E14's teacher store is the reference (read only).

## Decision rule (fixed in advance)

Pool 3 replicates × 64 rows. Run a paired prompt-cluster bootstrap of the IoU≥0.50 success difference (10,000 resamples, seed 19).

- **positive:** `tdm_unet` beats `tdm_scalar` with bootstrap 95% lower bound > 0, its pooled rate ≥ `gad_box_nudge`, pooled CLIP ratio ≥ 0.95 and mean KID excess ≤ 0.006848.
- **negative:** complete, but any condition fails.
- **incomplete:** any replicate is missing.
- **Secondary (not gating):** `tdm_unet` vs `tdm_unet_no_layout`.

## Resources

One GPU job per replicate (1× 48 GB-class GPU, 8 slots, 3 h walltime), email on begin/end/abort. Replicate 0 runs first as the pilot; replicates 1–2 follow only after it completes cleanly. Expected about 1.5 h per replicate (pair collection ≈0.95 s/pair from E14 records), about 4.5 GPU-h total, ceiling 9 GPU-h. Submitted only after explicit user approval.
