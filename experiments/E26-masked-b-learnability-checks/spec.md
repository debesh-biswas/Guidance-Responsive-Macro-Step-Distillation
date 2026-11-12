# E26 — learnability checks for the masked-B target (no training)

Branch `E26-masked-b-learnability-checks`, from `main` 24eff5f (E25 merged). The plan comes from the fable-driver session; the user approved preparing it. This spec is registered before implementation and before any run. It covers diagnostics only, and **no network is trained.** Jobs are submitted only after the user approves this spec and its compute estimate.

## Why

In E25, `b_mask` (student 674 state + M ⊙ d, then the student finishes) passed every gate on the dev prompts:
- IoU≥0.5 72.9;
- +26.0 [+18.7, +33.9] over the masked student-nudge control;
- +6.8 [+0.5, +13.0] over M1.

The open risk is whether a regression network could predict this target from student-side inputs. E21 showed that the earlier network only worked when it was given the teacher's nudge. The checks below perturb the exact target in the ways a regression network's prediction typically differs from it: too weak, too smooth, or computed without seeing the specific noise. They report whether the gain survives each of these.

## Setup (identical to E25 unless stated)

- **Data:** 64 E14 dev rows × 3 replicates (E12 TDM student per replicate), with the E25 noise pairing.
- **Edit region M:** E25's rule. It is computed from the receiving sample's own plain-student attention at 674.
- **d = x^Tg_674 − x^Tu_674:** guided teacher (window 0, η 0.06) minus unguided teacher, from the same noise, as in E24/E25. E24/E25 cached their teacher trajectories in memory only, so d is recomputed with the same code.
- **Rules carried over:** there are no student nudges inside any oracle, and the detector is used for evaluation only (including the masked-KID masks, as in A12/E25).
- **Every oracle** is x^s_674 + Δ, after which the student finishes (674, 449, 224). Here x^s_674 is the receiving sample's plain student 674 state.

## Oracles (Δ for each)

| Name | Δ |
|---|---|
| `mask_s050`, `mask_s075` | 0.5 · M ⊙ d, 0.75 · M ⊙ d |
| `mask_blur1`, `mask_blur2` | M ⊙ LP_σ(d), with σ = 1 and σ = 2 latent pixels (E23 `lowpass`, per channel) |
| `mask_xnoise` | M ⊙ d', where d' is computed for the same prompt and box from the noise of replicate (r + 1) mod 3, i.e. the other replicate's per-row development noise. M is the receiving sample's. |
| `mask_avg4` | M ⊙ mean_k d_k over **K = 4** noises that **exclude the receiving sample's own noise**: the other two replicates' per-row development noises, plus two extra noises with seeds `noise_seed('e26_extra', k, row)` for k = 1, 2. This is the floor a state-blind (prompt-and-box-only) network would reach. |

**Cache note.** E25 Stage 1d generated its 0.5× and 0.75× candidates, but did not store the unselected images, so they are regenerated here. Cross-noise and noise-averaged need 4 extra teacher guided/unguided pairs per row; they are computed in-job.

**References, in the same run:**
- `tdm_plain`;
- M1 (`tdm_m1_s899-674-449_n2_e060`, frozen E22);
- `b_mask` (scale 1.0);
- `ctl_mask_e120` (the strongest E25 masked student-nudge control, same definition).

## Metrics per method

- IoU≥0.5 (mean ± std over seeds, and pooled), IoU≥0.3, CLIP ratio, KID excess;
- masked KID excess (A12/E25 procedure);
- scene score S (E25 definition, anchored on `tdm_plain`).

**Paired prompt-cluster bootstraps** (10,000 resamples, seed 19) of IoU≥0.5 success: each oracle vs M1, vs `ctl_mask_e120`, and vs `b_mask`.

## Diagnostics (no generation)

- **Per-channel offset of d:** mean over latent cells inside the box and inside M (M ≥ 0.5), per sample. Reported as the mean and std across samples, plus the fraction of samples sharing the sign of the across-sample mean.
- **Decoded colour shift:** the mean RGB of `b_mask` minus `tdm_plain`, inside and outside the box, from the saved images. This checks the red cast seen in E25.
- **Noise consistency:**
  - the cosine between d (own noise) and each d_k, inside M;
  - the fraction of M ⊙ d energy explained by the noise-averaged d: 1 − ‖M ⊙ (d − d̄)‖² / ‖M ⊙ d‖².
- **Spectrum:** ‖M ⊙ LP_σ(d)‖² / ‖M ⊙ d‖², for σ = 1 and σ = 2.

## Reading rule (fixed now)

**Quality** means all three of:
- pooled CLIP ratio ≥ 0.95;
- mean KID excess ≤ 0.006848;
- mean masked KID excess ≤ 0.0073.

**Definitions**, for an oracle X:
- **not-below-M1:** X passes quality, and the paired bootstrap X − M1 has upper95 ≥ 0, i.e. the interval is not entirely below zero.
- **above-control:** the paired bootstrap X − `ctl_mask_e120` has lower95 > 0.
- **holds-good:** X is both not-below-M1 and above-control.

**Outcome flags.** These are reported together, and more than one can be true.
- **regression_learnable:** at least one of {`mask_s050`, `mask_s075`} AND at least one of {`mask_blur1`, `mask_blur2`} holds good.
- **state_dependent:** `mask_xnoise` and `mask_avg4` are both NOT above-control, while regression_learnable is true. The network must read the target from the student state, which is expected and acceptable.
- **noise_independent:** `mask_xnoise` or `mask_avg4` passes quality, and its paired bootstrap vs `b_mask` has upper95 ≥ 0 (not significantly below `b_mask`). In that case the target is mostly a function of the prompt and box.
- **too_sharp_for_regression:** none of {`mask_s050`, `mask_s075`, `mask_blur1`, `mask_blur2`} is not-below-M1. A network would then need a generative form, and no regression training should be proposed.

**STOP and report to the user after these checks.** No training is part of this unit.

## Report

- One table (method, IoU≥0.5 mean ± std, IoU≥0.3, CLIP ratio, KID excess, masked KID, S, and the differences vs M1, vs the control and vs `b_mask` with intervals).
- The diagnostics.
- The outcome flags.
- An E25-format grid (replicate 0, dev rows 0–15, same noise) with columns: student plain, M1, `b_mask`, 0.5×, blur σ = 2, cross-noise, noise-averaged.
- Anything that could not be verified.
- The report restates that the E25 Stage 0 labels were assigned by the assistant; the user may rate the 16 `b_mask` rows.

## Resources

- **Jobs:** 3, one per replicate. Each is 1× L40S (pinned), 8 slots, 3 h walltime, email on begin/end/abort.
- **Estimate per replicate:**
  - teacher pairs for 5 noises × 64 rows (≈ 2.5 s each): ≈ 14 min;
  - 10 student-finished methods with evaluation and masked features: ≈ 12 min.
- **Total:** about 0.5 h per replicate and 1.5 GPU-h overall, with a ceiling of 3 GPU-h.
