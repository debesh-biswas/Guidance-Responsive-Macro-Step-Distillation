# E23 — quality wall and repair oracle (frozen students, dev prompts)

Branch `E23-quality-wall-and-repair-oracle`, from `main` at 5b396e9 (E22 merged). This spec is registered before implementation and before any run.

## Why

E22 (fresh prompts, 3 seeds) found:
- **M1 is teacher-free and close to the teacher.** M1 is 2 student nudges before each of the student steps 899, 674 and 449, at η = 0.06. It reaches IoU≥0.50 of 60.9 ± 0.4. The guided teacher reaches 67.3.
- **Stronger nudging hits a quality wall.** In E22 tuning, the same schedule at η = 0.12 reached 73.4 on the dev prompts but failed quality (CLIP ratio 0.894, KID excess 0.024).

Two questions follow. Both are diagnostics on the 64 dev prompts only.
- **B. Can a training-free constraint on the nudge pass the quality limits at a strength above 0.06?** DSG (Yang et al., arXiv 2402.03201) is the named baseline. It attributes guidance damage to "manifold deviation" and keeps guided steps on a sphere.
- **A. Is there a repair worth learning?** In the teacher, guidance is a push followed by many small steps that absorb it. The student can make the push itself (M1), but it has no steps left to absorb a strong one. If the unguided teacher's own steps can repair a strong student push without losing placement, a network could learn that repair. This oracle uses the teacher at generation time, so it is **a diagnostic only, never a method**. The hybrid stays excluded.

The teacher and the students are never trained.

## Frozen components (read only, hash-checked)

- The teacher PixArt-α (20 steps, CFG 4.5, the E14 scheduler).
- The E12 TDM student and the E12 GAD student.
- The E14 development rows (64) and the E14 teacher reference stores per replicate.
- Noise: the existing per-row rule (`noise_seed('development', development_noise_seed, row)`) for replicates 0, 1 and 2.
- The detector (RT-DETR, ≥ 0.3), CLIP, IoU cutoffs, CLIP ratio ≥ 0.95, KID allowance 0.006848.
- The nudge is the project's `nudge` (normalized gradient of the student box energy, step size η × RMS(x)).

## Part B — constrained nudges (TDM, training-free)

Common schedule: the frozen M1 schedule, 2 nudges before each of 899, 674 and 449. Strengths η ∈ {0.09, 0.12}.

| Variant | Each nudge Δ before it is added | Name |
|---|---|---|
| none | as in M1 | `b_none_e{η}` |
| sphere (DSG adaptation) | after adding Δ, rescale x to its pre-nudge norm: x ← (x + Δ) · ‖x‖ / ‖x + Δ‖ | `b_sphere_e{η}` |
| low-pass σ=2 | Gaussian-blur the energy gradient over the 64×64 latent grid (σ = 2 latent pixels, per channel) before normalization | `b_lp2_e{η}` |
| low-pass σ=4 | same, σ = 4 | `b_lp4_e{η}` |
| sphere + low-pass σ=2 | both | `b_sphlp2_e{η}` |

That makes 10 variants. References in the same run: `tdm_plain` and `m1_e060` (the frozen E22 M1).

- **DSG fidelity.** DSG's published closed form is written for a stochastic sampler: it mixes the guidance direction with that step's noise. Our student step is deterministic. Before coding, the implementer reads DSG's method section. If its sphere constraint differs materially from the norm projection above, the difference and the choice are recorded as an amendment before any run. The variant is reported as "DSG-style norm projection", not as DSG.
- **Excluded:** timestep-dependent strength scaling. E22 showed that the early (899) nudges carry the effect, and scaling by the signal level would shrink exactly those.

**B decision (per variant, pooled over 3 seeds × 64 rows):**
- A variant **breaks the wall** if all of these hold:
  - η ≥ 0.09;
  - pooled CLIP ratio ≥ 0.95 and mean KID excess ≤ 0.006848;
  - IoU≥0.50 at least 5 points above `m1_e060` in the same run, with a paired prompt-cluster bootstrap (10,000 resamples, seed 19) lower bound > 0.
- If several break it, the highest IoU≥0.50 is chosen; ties go to the simpler variant (none < sphere < low-pass < both). That variant and strength are frozen in `selection.json`.
- If none breaks it, the wall stands for training-free constraints, and that is reported.

## Part A — repair oracle (TDM, diagnostic)

| Name | Nudges | Interval 899→674 | Interval 674→449 | 449, 224 |
|---|---|---|---|---|
| `a_student_e120` | M1 schedule at η = 0.12, 2 per step, before 899 and 674 only | student | student | student |
| `a_oracle_e120` | same nudges | **unguided teacher** (its 20-step schedule inside the interval) | **unguided teacher** | student |
| `a_oracle_e060` | same, η = 0.06 | unguided teacher | unguided teacher | student |
| `a_oracle_none` | no nudges | unguided teacher | unguided teacher | student |

- "Unguided teacher across an interval" uses the existing `advance` path (as in `teacher_pair`) with no guidance, starting from the nudged student state, over the teacher steps inside the interval. The student then continues from the teacher's state at 449.
- `a_oracle_none` separates "teacher steps alone" from "teacher repair of a push".
- **A gate (pooled):** `a_oracle_e120` has IoU≥0.50 ≥ 70, CLIP ratio ≥ 0.95 and KID excess ≤ 0.006848.
  - **If it passes,** the next unit (E24, its own spec) runs the fit check and only then training. Fit check: on pairs held out by prompt, the repair network must clearly beat a zero predictor and a single fitted scalar times the student's own response.
  - **If it fails, or lands ≤ 66,** the response network has no remaining role in this line, and M1 (plus B, if it wins) is the result.

## Optional GAD check

`b_none_e120` and the winning B variant, if any, are also run on GAD. This is reported only: one more method pair, cost minutes.

## Metrics and reporting

- **For every method:** IoU≥0.50/0.30/0.20/0.15, center-in-box, mean IoU, CLIP ratio, FID/KID against the E14 `reference` teacher store, seconds per image, forward/backward counts, failure counts. Mean ± std over 3 seeds, plus pooled values.
- **Bootstraps (paired, prompt clusters):**
  - each B variant − `m1_e060`;
  - `a_oracle_e120` − `a_student_e120` (the repair gain);
  - `a_oracle_e120` − `a_oracle_none`.

## Test-set rule

The decisions here use the dev prompts only. These numbers are hypotheses, not findings, because dev prompts carry selection bias (E22: M1 fell from 65.6 on dev to 60.9 on fresh).
- **Phase 2, conditional, with its own approval.** If B breaks the wall, its frozen selection is run once on the 256 E22 fresh rows × 3 seeds. It is compared against E22's M1 rows (same rows and noises, read only). Pass = paired bootstrap lower bound > 0 with both quality limits.
- **No further tuning on the fresh rows.** If anything is changed after Phase 2, the change needs a new unseen set, registered first. The project confirmation file stays closed.

## Resources

- **One job:** 1× L40S (pinned for FP16 determinism), 8 slots, 3 h walltime, email on begin/end/abort.
- **Estimate:**
  - B: 12 methods × 192 images × ~0.6 s ≈ 25 min.
  - A: 4 methods × 192 × ~2 s ≈ 25 min (about 10 teacher steps with CFG).
  - GAD and setup: ~10 min.
  - Total about 1 GPU-h, ceiling 3 GPU-h.
- Submitted only after explicit user approval. Phase 2 would be about 1 GPU-h and needs separate approval.

## Amendment A (2026-11-11, before implementation and any run)

1. **DSG, read from the method section (arXiv 2402.03201, Eqs. 13–15).**
   - The guided step is x_{t−1} = μθ(x_t) + r · d_m / ‖d_m‖, with:
     - d_m = d_sample + g_r (d* − d_sample);
     - d_sample = σ_t ε (the sampler's fresh noise);
     - d* = −√n σ_t ∇L / ‖∇L‖;
     - r = √n σ_t.
   - With a deterministic sampler (σ_t = 0) the sphere collapses and the rule does not apply. Our student step is deterministic, but it re-noises its clean prediction with its own ε: x_{t−225} = √ᾱ' x̂0 + √(1−ᾱ') ε. That re-noise term plays DSG's d_sample role.
   - **Added variant `b_dsg_g{g_r}`, the faithful adaptation.** At student steps 899, 674 and 449:
     - set d_sample = √(1−ᾱ') ε and r = ‖d_sample‖;
     - set d* = −r · ∇E / ‖∇E‖, where ∇E is the student box-energy gradient at x_t (from the same forward pass);
     - output x' = √ᾱ' x̂0 + r · d_m / ‖d_m‖.
   - Step 224 is plain. There are no M1 nudges.
   - g_r ∈ {0.1, 0.2, 0.4}. The B gate applies to these without the η condition.
   - The `b_sphere` norm projection stays as registered and is reported as "norm projection", not as DSG.
2. **Jobs.** E23 runs as 3 jobs, one per replicate. Each replicate has its own student seed and E14 teacher store, and this matches E19–E22. The estimate is about 25 min each, 1.3 GPU-h total, within the 3 GPU-h ceiling.
3. **Plain and reference paths.** `tdm_plain`, `gad_plain` and `m1_e060` (= `tdm_m1_s899-674-449_n2_e060`) are generated by the same differentiable student path as the B/A methods (`FreshBackend.step`), from the paired noise.
4. **GAD scope.** Only `gad_b_none_e120`, `gad_m1_e060` and `gad_plain` run on GAD. The winning variant on GAD moves to Phase 2, because the winner is unknown inside the run.
