# E27: headroom of a stronger masked teacher target (oracles, no training)

Branch `E27-stronger-masked-target-headroom`, from `main` 92da794 (E26 merged). The plan comes from the fable-driver session; the user approved preparing it. Its first version was corrected after the assistant pointed out that, under E24's one-nudge-per-teacher-step schedule, 10- and 15-nudge displacements measured at 674 equal the 5-nudge one, because nudges after 674 cannot change the 674 state.

This spec is registered before implementation and before any run. It is diagnostics only, and **no network is trained.** Jobs are submitted only after the user approves this spec and its compute estimate.

## Why

- `b_mask` (5 teacher nudges in window 0, η 0.06, masked to M) is only +6.8 [+0.5, +13.0] above M1.
- E26 shows that a 25% size error or a σ-2 blur removes that margin, so a trained network would most likely tie M1.
- This unit asks whether a stronger masked teacher target has headroom. That decides whether training is worth the compute.

## Setup (as in E25/E26 unless stated)

- 64 E14 dev rows × 3 replicates (E12 TDM student per replicate), with the E25 noise pairing.
- Teacher PixArt-α: 20-step schedule, CFG 4.5, the project's normalized nudge `nudge` (step η · RMS(x)), and the box energy from the teacher's cross-attention.
- Edit region M: the E25 definition, from the receiving sample's plain student 674 state. The same M (the 674 one) is **reused at 449**; it is not recomputed.
- There are no student nudges inside any oracle. The detector is used for evaluation only. There is no tuning beyond the listed grid.
- **References in every table:** `tdm_plain`, M1 (`tdm_m1_s899-674-449_n2_e060`), `b_mask` (k = 1, recomputed as in E26), `ctl_mask_e120`.

## Part 1: stronger push at the first step (one injection point)

**Definition.** Starting from the noise z, the teacher runs its window-0 steps 899, 854, 809, 764 and 719.
- At each of those steps it takes **k nudges**. Each nudge recomputes the gradient: x ← nudge(x, E_box(·, t), 0.06), repeated k times.
- After the k nudges, it takes the ordinary CFG step.
- d^(k) = (that state at 674) − (unguided teacher state at 674 from z).
- So k = 1 is E24/E25/E26's d, and `b_mask` = M ⊙ d^(1).
- k = 2 gives 10 nudges and k = 3 gives 15, all before 674.

**This is a new teacher schedule.** E24's 82.8 (10 nudges at one per step over 899…494, with the teacher finishing the image itself) is **not** a reference for it.

| Name | Δ added to the student's 674 state; then the student takes plain steps 674, 449, 224 |
|---|---|
| `mask_k2` | M ⊙ d^(2) |
| `mask_k3` | M ⊙ d^(3) |
| `mask_k2_s075` | 0.75 · M ⊙ d^(2) |
| `mask_k2_blur1` | M ⊙ LP_1(d^(2)) (E23 `lowpass`, σ = 1, applied before masking) |
| `mask_k2_avg4` | M ⊙ mean_j d_j^(2), over E26's K = 4 other noises (the other two replicates' per-row dev noises and `noise_seed('e26_extra', k, row)` for k = 1, 2) |
| `unmask_k2` | d^(2), unmasked (the erasure reference) |

## Part 2: two injection points (E24's one-nudge-per-step teacher)

1. **First correction:** x^c_674 = x^s_674 + M ⊙ d^(1), exactly as in `b_mask`.
2. **Second displacement, d2:**
   - The teacher runs from x^c_674 over 674 → 449 (steps 674, 629, 584, 539, 494), guided with one nudge per step at η 0.06, and also unguided from the same state.
   - d2 = guided − unguided at 449.
   - This is E19's r* definition, applied after the first correction. It does not double-count the 674 push.
3. **Student:** take the plain student step from x^c_674 to get x^s_449.

| Name | 449 state; then the student takes plain steps 449, 224 |
|---|---|
| `mask2` | x^s_449 + M ⊙ d2 |
| `unmask2` | x^s_449 + d2 (the first push is still masked) |
| `mask2_only` | No 674 push. d2' is computed as above but from the **uncorrected** x^s_674. The student steps from x^s_674 to 449, then M ⊙ d2' is added. This is E19's setting, now masked. |

## Diagnostics (per sample, pooled)

- **Part 1:**
  - RMS(M ⊙ d^(k)) / RMS(M ⊙ d^(1)) for k = 2, 3;
  - the cosine of M ⊙ d^(k) with M ⊙ d^(1);
  - the fraction of ‖d^(k)‖² outside M (M < 0.5).
- **Part 2:** RMS(M ⊙ d2) / RMS(M ⊙ d^(1)), and the fraction of ‖d2‖² outside M.
- **Decoded colour shift** against `tdm_plain`, inside and outside the box, for `mask_k2`, `mask2` and `b_mask` (E26 measure).

## Metrics

- Per method: IoU≥0.5 (mean ± std over seeds, and pooled), IoU≥0.3, CLIP ratio, KID excess, masked KID excess (A12/E25), and scene score S (E25, anchored on `tdm_plain`).
- Paired prompt-cluster bootstraps (10,000 resamples, seed 19) of each method vs M1, vs `b_mask` and vs `ctl_mask_e120`.

## Reading rule (fixed now)

The rule is applied separately to **Part 1**, whose candidate is whichever of {`mask_k2`, `mask_k3`} has the higher pooled IoU≥0.5, and to **Part 2**, whose candidate is `mask2`. Two primaries are tested without a multiplicity correction; the report states this.

**Quality** means all of: pooled CLIP ratio ≥ 0.95, mean KID excess ≤ 0.006848, and mean masked KID excess ≤ 0.0073.

**Outcome for a candidate X:**
- **headroom:** quality, AND the bootstrap X − `b_mask` has lower95 > 0, AND the pooled IoU≥0.5 of X − M1 is ≥ 0.10 (10 points).
- **quality_limited:** X − `b_mask` lower95 > 0, but quality fails. The report says which limit fails and by how much.
- **no_headroom:** anything else. If X − `b_mask` lower95 > 0 and quality passes but the gain over M1 is < 10 points, the label is "no_headroom (above b_mask, < 10 over M1)".

**Also reported (not gating):** whether `mask_k2_s075` and `mask_k2_blur1` are clearly above M1 (bootstrap lower95 > 0).

**Routing:**
- If only Part 1 has headroom, the one-point stronger displacement is the proposed training target.
- If only Part 2 has headroom, the proposed method is a two-correction network (674 and 449).
- If both have headroom, prefer Part 1, unless `mask2` − (the Part 1 candidate) has lower95 > 0.
- If neither has headroom, the ceiling of this method is about `b_mask`. Report it and propose no training.

**STOP and report to the user after these oracles.**

## Report

- One table (method, IoU≥0.5 mean ± std, IoU≥0.3, CLIP ratio, KID excess, masked KID, S, and the differences vs M1, vs `b_mask` and vs the control, with intervals).
- The diagnostics.
- The outcome for each part, and the routing.
- An E25-format grid (replicate 0, dev rows 0–15, same noise) with columns: student plain, M1, `b_mask`, `mask_k2`, `mask_k3`, `mask2`, `unmask_k2`.
- Anything that could not be verified.

## Resources

- **Jobs:** 3, one per replicate. Each is 1× L40S (pinned), 8 slots, 3 h walltime, email on begin/end/abort.
- **Teacher cost per row:**
  - Part 1 own noise: k = 1, 2, 3 guided runs, about 30 nudges.
  - Part 1 avg4: 4 noises × k = 2, about 40 nudges, plus 4 unguided runs.
  - Part 2: 2 × (window-1 guided with 5 nudges, plus unguided).
  - Together that is about 20 s per row, or about 21 min per replicate.
- **Student methods:** 13, with evaluation and masked features, about 15 min per replicate.
- **Total:** about 40 min per replicate and about 2 GPU-h overall, with a ceiling of 4 GPU-h.
