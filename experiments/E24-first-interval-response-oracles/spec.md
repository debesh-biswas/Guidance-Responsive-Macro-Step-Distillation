# E24 — first-interval response networks: Stage 0 (teacher strength) and Stage 1 (oracles)

Branch `E24-first-interval-response-oracles`, from `main` at c02e9cf (E23 merged). This spec is registered before implementation and before any run. **It covers Stages 0 and 1, which are diagnostics only and involve no training.** Stages 2–4 are planned below, and each needs the user's approval before it starts.

## Why

E22 found two things:
- The first student step (899 → 674) is where guidance acts on the 4-step student.
- M1 is teacher-free and close to the teacher on fresh prompts. M1 is 2 student nudges before each of 899, 674 and 449, at η = 0.06. It scores 60.9; the guided teacher scores 67.3.

The response network (E19) only ever acted at 674 → 449 and needed the teacher's nudge as an input. E23 found that unguided teacher steps do not repair a strong student push.

This unit asks whether a teacher-trained network on the **first** interval could carry the teacher's guided behaviour into the student. There are two designs:
- **A, destination swap:** the network predicts the coarse (low-frequency) content of the guided teacher's clean estimate at 674, and the student keeps its own fine detail and noise.
- **B, displacement add:** the network predicts the teacher's guided-minus-unguided state difference at 674, and it is added to the student's 674 state.

Before any training, oracles that use the real teacher quantities must show that each design could beat M1 at all.

**M1 is the baseline, not a component.** A and B contain no student nudges.

## A discrepancy found while writing this spec

The registered guided-teacher reference (`original_guided`, 67.3 on fresh prompts) is arm `window-1-0.30`:
- It nudges at teacher steps 674, 629, 584, 539 and 494, with η = 0.30.
- It applies **no guidance during 899 → 674.**
- The E14–E19 targets r* used η = 0.06 over the same 674–494 window.

A "guided teacher 899 → 674" therefore has to be defined here. This spec defines it as the teacher with nudges at its five steps 899, 854, 809, 764 and 719 (the project's window 0), at η ∈ {0.06, 0.30}. That is the registered target strength and the reference arm's strength. For the 449 variants, the guidance continues through window 1 (674–494) at the same η.

## Frozen components (read only, hash-checked)

- Teacher PixArt-α (20 steps, CFG 4.5) and the E12 TDM student, per replicate.
- E14 development rows (64), E14 teacher reference stores, and the per-row noise rule (`noise_seed('development', development_noise_seed, row)`), for replicates 0–2.
- Teacher and student start from the **same initial noise**.
- Detector RT-DETR (≥ 0.3), CLIP, IoU cutoffs, CLIP ratio ≥ 0.95, KID allowance 0.006848.
- Low-pass is a per-channel Gaussian blur over the 64 × 64 latent grid (E23's `lowpass`).

## Stage 0 — does a stronger teacher exceed 67.3 within quality?

- Guided teacher, 20 steps, with small in-loop nudges at η = 0.06 on the first n teacher steps:
  - `s0_teacher_n05`: 899–719, which is window 0;
  - `s0_teacher_n10`: 899–494, which is windows 0–1;
  - `s0_teacher_n15`: 899–269, which is windows 0–2.
- Same noise as every other method. The E14 `original_guided` reference (window 1, η 0.30) is reported alongside.
- This is reported only and gates nothing. It tells Stage 2 what the strongest usable teacher target is.

## Stage 1 — oracles (no training)

Notation for one row, given the initial noise z:

- **Teacher:**
  - T_g(η) is the guided teacher run from z, with nudges at window 0, then window 1, at strength η. Its states at 674 and 449 are x^T_674 and x^T_449.
  - Its clean estimates are ĉ^T_674 and ĉ^T_449. These are the teacher's CFG prediction at that state, converted to x̂0.
  - T_u is the unguided teacher from z. Its state at 674 is x^Tu_674.
- **Student:**
  - Step 1 from z gives ε_s (predicted noise) and ĉ_s = (z − σ_899 ε_s) / α_899.
  - The plain 674 state is x^s_674 = √ᾱ_674 ĉ_s + √(1−ᾱ_674) ε_s.

**A-oracle, destination swap: `a_swap{674|449}_e{060|300}_s{2|4|8}`**
- At 674: ĉ' = LP_σ(ĉ^T_674) + (ĉ_s − LP_σ(ĉ_s)). This keeps the student's high frequencies and ε_s. The 674 state is recomposed with the student's own step arithmetic, √ᾱ_674 ĉ' + √(1−ᾱ_674) ε_s.
- `swap674`: the student then finishes (674, 449, 224).
- `swap449`: the same swap is also applied at the student's second step. Take the student's ε and ĉ at 674, swap in LP_σ(ĉ^T_449), and recompose at 449. The student then finishes (449, 224).
- Grids, fixed: η ∈ {0.06, 0.30}; σ ∈ {2, 4, 8} latent pixels. That makes 12 methods.

**B-oracle, displacement add: `b_add674_e{060|300}`**
- The 674 state is x^s_674 + (x^T_674(η) − x^Tu_674), and the student finishes. That makes 2 methods.

**Diagnostics, per row, summarized as mean ± std per replicate:**
- `grad_cosine`: the cosine between the student's and the teacher's box-energy gradient at z, at t = 899.
- `state_cosine` and `state_rel_rms`: alignment between x^s_674 and x^Tu_674. The relative RMS is RMS(x^s − x^Tu) / RMS(x^Tu).

**References in the same run:** `tdm_plain` and `tdm_m1_s899-674-449_n2_e060` (the frozen E22 M1). The E14 guided teacher (`original_guided`) is read from the teacher store.

### Gates (pooled over 3 seeds × 64 dev rows)

- **A passes** if at least one A-oracle variant has a pooled IoU≥0.50 ≥ M1's pooled IoU≥0.50 in this run, a pooled CLIP ratio ≥ 0.95, and a mean KID excess ≤ 0.006848.
- **B passes** under the same rule, applied to the B-oracle variants.
- **If both fail, E24 stops** with a negative result and no training.
- A paired prompt-cluster bootstrap (10,000 resamples, seed 19) of each oracle − M1 is reported, but it does not gate.

**STOP after Stage 1 and report.** The report gives one table (method, IoU≥0.50, IoU≥0.30, CLIP ratio, KID excess), the cosine and alignment numbers, the gates, and anything that could not be verified.

## Stages 2–4 (planned; each needs separate user approval and an amendment before it runs)

### Stage 2: fit check

This stage starts with A, using the existing LayoutUNet design, E14 training rows (512 × 8 noises) and new first-interval targets from the passing oracle configuration.
- **A network:** inputs are the student step-1 ĉ_s, the student attention at 899, the box mask and the prompt embedding. The target is LP_σ(ĉ^T_674). A second copy for 449 is trained only if the `swap449` oracle passed.
- **B network**, run only if A stops or the user asks: inputs are z, the student energy gradient at 899, the student attention and the box mask. The target is x^T_674 − x^Tu_674.
- **Trivial predictors the network must clearly beat**, on pairs held out by prompt:
  - For A: LP_σ(ĉ_s) unchanged, and the same with an average object blob pasted in the box. The blob is the training-set mean of LP_σ(ĉ^T_674) inside boxes, resized to the box.
  - For B: zero, and one fitted scalar times the student gradient.
- If the network only matches them, stop and report. There are no architecture changes without the user's agreement.

### Stage 3: dev evaluation, teacher-free

- **A:** student step 1, then the network, then the band swap, then the student finishes.
- **B:** one student gradient at 899, then the network, then add at 674, then the student finishes.
- **Reported:** IoU≥0.50/0.30, CLIP ratio, KID excess and s/img, against M1, the plain student and the guided teacher.

### Stage 4: fresh confirmation

- Everything is frozen, then run once on the 256 E22 fresh rows × 3 seeds, with the same bootstrap.
- **Success:** method − M1 > 0, with the 95% interval excluding 0, within both quality limits.

## Resources (Stages 0–1)

- **Jobs:** 3, one per replicate. Each is 1× L40S (pinned), 8 slots, 3 h walltime, email on begin/end/abort.
- **Estimate per replicate:**
  - Stage 0: 3 × 64 teacher runs × ~4 s ≈ 13 min.
  - Oracle teacher trajectories (2 η × 64 rows, each guided plus one unguided, cached across methods): ≈ 10 min.
  - 16 student methods with evaluation: ≈ 10 min.
- **Total:** about 0.6 h per replicate, 2 GPU-h overall, with a ceiling of 4 GPU-h.
- Submitted only after explicit user approval.
