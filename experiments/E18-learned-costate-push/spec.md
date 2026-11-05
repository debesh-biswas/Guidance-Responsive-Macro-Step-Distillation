# E18 — learned costate push for the four-step student

Branch `ReAttempt` (name chosen by the user; it departs from the `E<n>-...` convention, recorded in UPDATES.md). E17 is allocated on another branch, so this unit is E18. Registered before implementation and before any run.

## Why

E14–E16 trained an adapter to predict the teacher's guided−unguided state at t=449. That target contains five teacher nudges (674, 629, 584, 539, 494); the adapter sees only the first. Four nudges act on states it never observes, so MSE training returns a shrunken conditional mean (E15: norm ratio 0.63, projection gain 0.38, ~80% unexplained) and lower MSE did not improve placement.

## Hypothesis

If the target is a push that is fully determined by what the adapter sees, the learned correction recovers placement. The registered target is the **costate push**: the box-energy gradient measured where the student actually lands, pulled back through the student's own step.

  g(s674) = ∇_s E_teacher( StudentStep_{674→449}(s), t=449 )
  push    = −η · rms(s674) · g / rms(g),   η = 5 × 0.06 = 0.30

E is the frozen teacher's box attention energy (same `objective` as every earlier unit). η = 5×0.06 matches the five 0.06 teacher nudges the skipped window would have applied; fixed in advance, never tuned.

H1 (primary): the learned costate push (`tdm_costate_learned`) gives higher IoU≥0.50 placement than the fitted scalar baseline, with quality preserved.

## Frozen inputs (no retraining of teacher or students)

- E14's three replicates exactly: students 9601/9613/9623 (E12 TDM and GAD final checkpoints), adapter seeds 9703/9713/9719, the same 512 train and 64 development rows and noise seeds.
- E14's hash-committed pair caches (s674, δ674, oracle response r*) are read, never written. E14's frozen per-replicate scalar α (2.9457, 2.9185, 3.0283) is reused, not refit.
- E14's teacher store (original / reference images) is the FID/KID/CLIP reference, read only.
- Detector, CLIP, IoU cutoffs, CLIP ratio 0.95 and KID allowance 0.006848 are unchanged. Confirmation/test data stay closed.

## Methods (development rows, live from the same initial noise)

| Method | Where applied | What |
|---|---|---|
| tdm_plain | — | no guidance |
| tdm_scalar | 449 | α·δ674 (E14 baseline) |
| gad_box_nudge | 674 | δ674 on the GAD student (E14 baseline) |
| tdm_transport_oracle | 449 | cached teacher r* (upper reference) |
| tdm_local_push | 674 | δ674 rescaled to η=0.30 (same size as costate; ablation: does the pulled-back direction matter?) |
| tdm_costate | 674 | exact costate push, computed live (teacher + student backward) |
| tdm_costate_learned | 674 | adapter output, rescaled with the same rule to η=0.30 |

Learned adapter: E14's ResponseNet (32 channels, 6 blocks), same inputs [s674, δ674], same optimiser and 30 epochs, exact final epoch, no selection. Only the target changes: the unit-RMS costate direction −g/rms(g) for each training row. At inference the output direction is used with the fixed rule above, so magnitude is never learned.

## Metrics

IoU ≥ 0.50/0.30/0.20/0.15, center placement, CLIP and pooled CLIP ratio vs teacher, teacher-reference FID/KID and KID excess, seconds per image (student, teacher nudge, costate, adapter, decode), and cosine of the learned push to the exact costate push.

## Decision rule (fixed in advance)

Pool 3 replicates × 64 rows. Paired prompt-cluster bootstrap (10,000 resamples of the 64 rows, seed 18) of IoU≥0.50 success difference.

- **positive**: `tdm_costate_learned` rate > `tdm_scalar` with bootstrap 95% lower bound > 0, rate ≥ `gad_box_nudge`, pooled CLIP ratio ≥ 0.95 and mean KID excess ≤ 0.006848.
- **negative**: complete but any of the above fails.
- **incomplete**: any replicate missing.

Secondary (reported, not gating): `tdm_costate` vs `tdm_scalar`; `tdm_costate` vs `tdm_local_push`. All methods, replicates and failures are reported.

## Resources

One GPU job per replicate (1× 48 GB-class GPU, 8 slots, 2 h walltime; raised from 1 h by the user before any run), email on begin/end/abort. Replicate 0 runs first and acts as the pilot; replicates 1–2 are submitted only after it completes cleanly. Expected ~15 min per replicate, ceiling 6 GPU-hours total (3 × 2 h). Exact resources are submitted only after explicit user approval.

## Integrity

Atomic hash-committed costate targets, adapter epochs and image units; resume only against the same fingerprint. Every E14 input is hash-checked before use. Records: commit and dirty state, config, seeds, job ID, host, GPU, versions, start/end, timings and all errors.
