# E19 addendum — matched TDM/GAD grid (registered after replicate 0, before replicates 1–2)

## Why

The E19 primary comparison against `gad_box_nudge` is confounded. GAD differs from the TDM methods in four ways: the student, the strength (1× nudge vs a fitted/learned ≈3×), the application step (674 vs 449) and the training budget. Plain GAD was never run. The user asked for the GAD methods to be added before releasing replicates 1–2. This addendum was written after seeing replicate 0's primary methods but before any of the new methods were run.

## Methods (extension job per replicate; same 64 development rows and noise)

| Method | Student | Correction |
|---|---|---|
| gad_plain | GAD | none |
| gad_scalar | GAD | E14 **TDM** α × δ674(GAD state), at 449. Transferred α, not refit |
| gad_unet | GAD | the replicate's **TDM-trained** `tdm_unet`, live GAD inputs, at 449. Transfer test, not a GAD-trained model |
| gad_transport_oracle | GAD | the teacher's r* computed from GAD's own s674, at 449 |
| tdm_box_nudge | TDM | δ674 at 674 (1×), the same rule as gad_box_nudge |

Together with E19's tdm_plain/tdm_scalar/tdm_unet/tdm_transport_oracle/gad_box_nudge, this gives a 2-student × {plain, 1× nudge at 674, scalar, U-Net, oracle} grid.

## Integrity

- **Read only:** the replicate's frozen E19 report (selected U-Net weights, normalisation statistics), its pair store and E14's teacher store. These are hash- and fingerprint-checked.
- **New writes:** go under `results/E19-layout-aware-response-adapter/extension-<i>/` with their own fingerprint.
- **Unchanged:** the primary E19 run, its code commit, its gates and the decision rule. Teacher, students, evaluator and thresholds are also unchanged; confirmation/test stay closed.

## Reporting (descriptive, not gating)

- Per-method IoU 0.50/0.30/0.20/0.15, center, CLIP, KID excess, FID and seconds per image, as mean±std over 3 replicates.
- Paired prompt-cluster bootstrap (seed 19, 10,000 resamples) for:
  - gad_unet − gad_scalar
  - gad_unet − gad_box_nudge
  - tdm_unet − tdm_box_nudge
  - tdm_box_nudge − gad_box_nudge
  - gad_plain − tdm_plain
- No new success claim. The primary E19 outcome stays the pre-registered tdm_unet rule.

## Resources

One GPU job per replicate (1× 48 GB-class GPU, 8 slots, 1 h walltime). Expected ~10 min each. Replicates 1–2 extensions run after their primary jobs (scheduler dependency). Within the user-approved E19 ceiling of 9 GPU-hours.
