# E20 — GAD-trained response adapter

Branch `E20-gad-trained-response-adapter`. Registered before implementation and any run.

## Why

In E19 the GAD student's U-Net was the **TDM-trained** model applied to GAD inputs (a transfer test). Its contrast against the plain GAD nudge, gad_unet − gad_box_nudge, was +3.6 points [−1.6, +9.4], an interval that includes zero. So E19 cannot say whether a response network helps the GAD student. GAD's own oracle (66.1 ± 3.3 at IoU≥0.50) shows the headroom is the same as TDM's. The open question is whether the network fails on GAD, or only the transfer does.

## Hypothesis

H1 (primary): a layout-aware U-Net trained on **GAD's own** pairs gives higher IoU≥0.50 placement on the GAD student than the 1× GAD box nudge, with quality preserved.
H2 (secondary): it beats GAD's own fitted scalar and the E19 TDM-trained transfer U-Net.

## Data, model, training (identical to E19 except the student)

- **Pairs:** E19's 512 train rows × 8 noise seeds = 4,096 per replicate (same seed derivation, `E19|train|…`). Each pair holds the GAD student's own s674, the teacher's δ674 and r* computed from that state (`collect_gad_pair`), and the teacher attention map. Every 10th train row is validation, as in E19.
- **Development:** the same 64 rows and noise seeds as E14–E19, reused from E19 extension `gad_pairs` (read only, hash checked) or recollected and checked equal.
- **Model and training:** the E19 `LayoutUNet` (width 64, 10 input channels), with the same normalisation, AdamW, lr 3e-4, wd 0.01, cosine schedule, batch 32, clip 1.0 and 60 epochs. Selection is by lowest validation MSE. Training uses the E19 adapter seeds, and each epoch is an atomic checkpoint.
- **GAD scalar:** α_GAD is a least-squares fit of r* on δ674 over GAD train pairs (E14 rule), frozen before images.
- The teacher, students (E14 per-replicate GAD weights), evaluator and thresholds are unchanged. Confirmation/test stay closed.

## Image methods (GAD student, development rows, E14 noise)

| Method | Correction |
|---|---|
| gad_plain | none |
| gad_box_nudge | δ674 at 674 (1×) |
| gad_scalar_own | α_GAD · δ674, at 449 |
| gad_unet_own | GAD-trained U-Net, at 449 |
| gad_unet_transfer | E19 TDM-trained U-Net (read from the E19 report), at 449 |
| gad_transport_oracle | teacher r* from GAD's s674, at 449 |

Metrics are the same as E19: IoU 0.50/0.30/0.20/0.15, center, CLIP and its pooled ratio, teacher-reference FID/KID, KID excess and seconds per image. Fit metrics (relative MSE, cosine, norm ratio) are reported but do not gate.

## Decision rule (fixed in advance)

Pool 3 replicates × 64 rows. Run a paired prompt-cluster bootstrap of the IoU≥0.50 success difference (10,000 resamples, seed 19).

- **positive:** `gad_unet_own` − `gad_box_nudge` has a 95% lower bound > 0, pooled CLIP ratio ≥ 0.95, and mean KID excess ≤ 0.006848.
- **negative:** complete, but any condition fails.
- **incomplete:** any replicate is missing.
- **Secondary (not gating):**
  - `gad_unet_own` − `gad_scalar_own`
  - `gad_unet_own` − `gad_unet_transfer`
  - `gad_unet_own` vs E19 `tdm_unet` (descriptive only: different student)

## Caveat stated up front

The 64 development prompts have been seen across E14–E19. A positive E20 is still exploratory; confirmation on fresh prompts is a separate unit.

## Resources

- One GPU job per replicate: 1× L40S (pinned, to match the E14/E19 cached states), 8 slots, 3 h walltime, email on begin/end/abort.
- Replicate 0 runs first; replicates 1–2 follow after it completes cleanly.
- Expected about 1.4 h per replicate, from E19's 5,083 s on L40S for the same pair count and training. About 4.2 GPU-h in total, with a ceiling of 9 GPU-h.
- Submitted only after explicit user approval.
