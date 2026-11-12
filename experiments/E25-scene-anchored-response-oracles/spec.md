# E25: scene-anchored response target (Stages 0–1 oracles, no training)

Branch `E25-scene-anchored-response-oracles`, from `main` 1012e52 (A12 merged). The plan comes from the fable-driver session, at the user's request. This spec is registered before implementation and before any run. Everything here is diagnostic and may use the teacher. **No network is trained in this unit.** Later stages (fit check, dev, fresh) need the user's approval and their own registered rules.

## Why

- E24's first-interval teacher displacement (B-oracle) places objects well: 71.9 vs M1 66.1.
- A12 found that it also erases the scene outside the object; masked KID excess 0.0225.
- **Hypothesis:** a displacement restricted to, or anchored to, the edit region keeps B's placement without the erasure, and is a learnable target for a network with student-side inputs.
- The student's 674 state is nearly identical to the unguided teacher's (cosine 0.998), so the student's own state is the scene to preserve.

## Fixed components

- Teacher PixArt-α (20 steps, CFG 4.5); E12 TDM student per replicate.
- Data: 64 E14 dev rows; 3 replicates; the E24 noise pairing (`noise_seed('development', development_noise_seed, row)`); the E14 teacher stores.
- Detector RT-DETR (≥ 0.3): evaluation only. Here that includes the masked-KID metric's masks, as in A12. It is never used for any oracle, target, selection or the scene score.
- Quality limits: CLIP ratio ≥ 0.95, KID excess ≤ 0.006848.
- M1 = `tdm_m1_s899-674-449_n2_e060` (frozen E22). It is a reference only.
- No student nudges inside any proposed oracle.

## Definitions

- **z:** the initial noise.
- **x^s_674:** the student's plain 674 state from z.
- **Teacher (window 0 = teacher steps 899, 854, 809, 764, 719; window 1 = 674, 629, 584, 539, 494):**
  - x^Tg_674(box): the guided teacher at 674, with window-0 nudges at η = 0.06 for the given box (E24 definition).
  - x^Tu_674: the unguided teacher at 674.
- **d = x^Tg_674(real box) − x^Tu_674.** This is E24's B displacement. The E24 teacher trajectories were cached in memory only, so they are recomputed here with the same code (`OracleBackend.teacher`).
- **Edit region M** (64 × 64 latent grid, values in [0, 1]):
  - a = the student's object-token cross-attention at t = 674 on x^s_674, upsampled from 32 × 32, divided by its maximum;
  - H = (a ≥ 0.5) ∪ (box cells, where `box_mask` at grid 64 is > 0);
  - H is dilated by 4 latent pixels (max-pool 9 × 9), then blurred (Gaussian σ = 2, E23 `lowpass`);
  - M = max(blur, box), clipped to [0, 1].
  - No detector is used.
- **Other content tokens:** every valid prompt token that is not an object token and not the last valid token (EOS).

## Stage 0: validate a scene-preservation score (job 0; no image generation)

Score for an image I against its **anchor** A, which is the unguided image of the same model from the same noise:
- for student-finished images, the anchor is the E24 `tdm_plain` image;
- for teacher-finished images, it is the E14 teacher `original` image.

The outside region is O = the pixels where M (upsampled ×8) < 0.5.

1. **Fidelity:** F = 1 − mean_O |pool8(I) − pool8(A)| / 255, where pool8 is 8 × 8 average pooling and the difference is averaged over RGB.
2. **Flat fraction:** Φ = the share of pixels outside the target box that are flat or saturated:
   - flat means the 7 × 7 local std of grey is < 3 (0–255 scale);
   - saturated means all channels ≥ 250 or all channels ≤ 5.
3. **Scene score:** S = 0.5 F + 0.5 (1 − Φ).

**Validation**, on replicate-0 E24 images, with M computed with the replicate-0 student:
- **(a) Separates good from unrealistic B images.** The labels for `b_add674_e060` on rep-0 dev rows 0–15 come from the A12 grids. They were assigned by the assistant from the grids and shown to the owner, who said B is "pretty decent time to time". The owner did not label the rows individually.
  - Good: rows 4, 5, 6, 12, 13, 15.
  - Unrealistic: rows 1, 3, 7, 8, 10, 11.
  - Excluded: rows 0, 2, 9, 14.
  - Pass if AUC(S, good vs unrealistic) ≥ 0.85.
- **(b) Ranks the teacher reference above B.** Pass if mean S of `original_guided` (anchor: teacher `original`) > mean S of `b_add674_e060` (anchor: `tdm_plain`), over the 64 rep-0 rows.
- **(c) Flags M1's dark-background rows.** Pass if at least 3 of M1's rows {0, 1, 8, 10} have S below M1's median S over the 64 rep-0 rows.

**Outcome:**
- **Valid** if (a), (b) and (c) all pass. The threshold τ_S = the 25th percentile of M1's S on the 64 rep-0 rows is then fixed.
- **If invalid:** S is reported but marked invalid, Stage 1d is not run, and masked KID alone carries the realism question.
- S is a reported metric and a filter for teacher targets. It is never a pass/fail limit.

## Stage 1 oracles (jobs 1–3 = replicates 0–2; they start after job 0)

**References:** `tdm_plain`, M1, unmasked B (`b_add674_e060`, recomputed), and the late-window guided teacher reference (E14 `original_guided`, from the store).

**Like-for-like reference:** `m1_s899` = M1 restricted to its 2 nudges at 899 only (η = 0.06). This replaces the earlier single-seed 50.0.

### 1a: displacement oracles (no new teacher configuration)

| Name | 674 state, then the student finishes |
|---|---|
| `b_mask` | x^s_674 + M ⊙ d |
| `b_meanrm` | x^s_674 + (d − μ), where μ = d's per-channel mean over latent cells outside the box, subtracted everywhere |
| `b_mask_meanrm` | x^s_674 + M ⊙ (d − μ) |

**Control, masked student nudge `ctl_mask_e{060,090,120}`.**
- The student makes 2 box-energy nudges at 899 with the update restricted to M: Δ = −η · RMS(x) · (M ⊙ g) / RMS(M ⊙ g).
- It then takes its plain steps 899, 674, 449, 224.
- This is a control, not a method. If it matches masked B, the teacher displacement adds nothing.

**Diagnostics:** the fraction of ‖d‖² outside M (M < 0.5), and μ per channel.

### 1b: anchored teacher guidance (new teacher runs)

The guided teacher and its unguided twin run from z. At each teacher step t in windows 0 and 1, unless stopped, take one nudge (η = 0.06, the project's normalized step) on

L = E_box + λ (E_anchor + E_tok)

- **E_box:** the project's box energy, from the teacher's conditional forward pass.
- **E_anchor:** mean over the (1 − M)-weighted latent of (ĉ − ĉ_twin)², divided by mean(ĉ_twin²). Here ĉ is the clean estimate from the conditional prediction at that step, and ĉ_twin is the twin's at the same t.
- **E_tok:** Σ |A_other − A_other,twin| / Σ A_other,twin, where A_other is the other-content tokens' spatial attention mass.
- **Stop rule:** once E_box < τ at some step, no further nudges are taken.
- **Grid, fixed:** λ ∈ {0.5, 2.0}; τ ∈ {0.3, 0.5}. That is 4 configurations: `anch_l{050,200}_t{030,050}`.

**Per configuration:**
- **(i) `…_teacher`:** the anchored teacher finishes by itself (unguided after window 1). Its anchor is the teacher `original`.
- **(ii) `…_b674`:** x^s_674 + (x^Tanch_674 − x^Tu_674), then the student finishes.
- **(iii) `…_b449`:** as (ii); then, at the student's 449 state, add (x^Tanch_449 − x^Tu_449), then the student finishes.

### 1c: box-contrastive displacement (new teacher runs)

- **K = 4 other boxes,** the same size as the real one: its horizontal mirror, its vertical mirror, both mirrors, and the same box centred at (256, 256).
- **For each box:** d_k = x^Tg_674(box_k) − x^Tu_674.
- **`b_contrast`:** x^s_674 + (d − mean_k d_k), then the student finishes.
- **Diagnostic:** the fraction of the outside-M part of d explained by mean_k d_k, i.e. 1 − ‖out(d − mean_k d_k)‖² / ‖out(d)‖².

### 1d: maximal-safe-strength selection (only if Stage 0 is valid)

- **Candidates:** s · d and s · (M ⊙ d), for s ∈ {0.25, 0.5, 0.75, 1.0}.
- **Selection:** per row, pick the largest s whose final image has S ≥ τ_S. At equal s, the unmasked candidate is preferred. If none qualifies, use 0.25 · M ⊙ d.
- **`b_safe`:** the selected image.

### Metrics, per method

- IoU ≥ 0.50 / 0.30, CLIP ratio, KID excess.
- **Masked KID excess:** A12's procedure, with the box and confident target detections greyed out in the method's images and in the teacher `reference` and `original` images.
- Mean scene score S (Stage 0 definition and anchors).

## Pass rule (per oracle; pooled over 3 seeds × 64 rows)

An oracle passes if all of these hold:
- IoU ≥ 0.50 rate ≥ 0.70;
- CLIP ratio ≥ 0.95;
- KID excess ≤ 0.006848;
- masked KID excess ≤ 0.0073 (the mean over replicates);
- IoU ≥ 0.50 is above the strongest masked-nudge control (the `ctl_mask_*` variant with the highest pooled IoU), with a paired prompt-cluster bootstrap (10,000 resamples, seed 19) whose 95% interval excludes zero.

Differences vs M1 are reported with intervals but do not gate.

**Routing:**
- If a 1a oracle passes, that masked displacement is the training target, and 1b is noted as the cleaner candidate.
- If 1a fails on quality only, 1b decides.
- If 1a and 1b fail, 1c decides.
- If everything fails, or nothing beats the control, the result is negative: stop, no training.

**STOP after Stage 1 and report.** The report gives one table per stage (method, IoU ≥ 0.50, IoU ≥ 0.30, CLIP ratio, KID excess, masked KID, S); the paired differences vs M1 and vs the control; an A12-format image grid (rep 0, rows 0–15) that includes the new oracles; which gates passed; and anything that could not be verified.

## Resources

- **Job 0 (Stage 0):** 1 L40S, ~10 min.
- **Jobs 1–3 (Stage 1, one per replicate):** each 1 L40S, 8 slots, 3 h walltime.
- **Estimate per replicate:**
  - teacher: B and its twin ~3 min; 1b 4 configurations ~20 min; 1c ~9 min;
  - about 24 student-finished methods with evaluation and masked features: ~30 min.
- **Total:** about 1 h per replicate, 3.5 GPU-h overall, ceiling 6 GPU-h. All jobs request email on begin, end and abort.
- Submitted only after explicit user approval.
