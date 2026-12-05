# E51: teacher with spherical Gaussian constraint guidance (stage 1 of a possible new push-network teacher)

Branch `E51-sphere-guided-teacher`, from `A29-all-seams`. Main does not yet hold the E45–A29 stack; the user deferred merging ("do housekeeping later"), so this branch is stacked by necessity. Recorded in UPDATES.

## Question

Does a 20-step teacher guided with spherical Gaussian constraint guidance (Yang et al., ICML 2024) place objects in the box better than the current box-guidance teacher (run A), within the same quality limits? Only if it does is it worth training a push network on it (stage 2, registered separately).

## Method under test

The same box energy as now: 1 − the share of the object word's cross-attention inside the box, averaged over the 16 heads and 28 blocks. What changes is how each guided step uses the gradient g of that energy with respect to x_t.

- **Unguided step:** x_{t−1} = √ᾱ_{t−1} · x̂₀ + d, where d = √(1−ᾱ_{t−1}) · ε̂ (deterministic re-noise direction, classifier-free guidance 4.5).
- **Guided step:** d is replaced by d_m = d + gr·(d* − d), with d* = −‖d‖ · g/‖g‖, then rescaled to ‖d‖. This is DSG Eqs. 14–15, the same function as the student baseline `wall.dsg_renoise`, so the state stays on the sphere of radius ‖d‖.
- **No other nudge is applied.** One gradient is taken per guided step.

## Stage 1a: tuning (registered now)

- **Rows:** E38 tuning set B (256 val2017 rows, `e38_tune_rows("B")`), replicate-0 noise. These are not test rows.
- **Settings:** 9, a 3 × 3 grid.
  - **window:** steps 1–5 (899…719), steps 6–10 (674…494), or steps 1–10;
  - **guidance rate gr:** 0.05, 0.10 or 0.20.
- **References in the same jobs:**
  - teacher with no guidance;
  - run-A box-guidance teacher (arm window-1-0.30);
  - run-B box-guidance teacher (arm window-0-0.30).
- **Metrics:** as E38.
  - Placement: RT-DETR, IoU ≥ 0.5.
  - Prompt match: CLIP ratio vs the unguided teacher.
  - Realism gap: KID excess vs the unguided-teacher reference images.
  - Background kept: SSIM outside box + 16 px vs the unguided teacher, same noise.
- **Selection rule (fixed now):** among the settings with CLIP ratio ≥ 0.95 and KID excess ≤ 0.00685 (the E38 limits), pick the highest placement; ties go to lower gr. With 256 rows, KID is noisy, and that is noted with the result.
- **Go/no-go to stage 1b:** the selected setting's placement on these rows must be ≥ the run-A teacher's placement on the same rows. Otherwise E51 stops and reports a negative result.

## Stage 1b: test set (runs only if 1a says go)

- **Run:** the selected setting on the E38 test rows (1,024 × 3 seeds), 12 jobs, compared with the stored run-A and run-B teachers.
- **Go/no-go to stage 2 (training data, push network, student; its own spec):** placement ≥ 66.0% (the run-A teacher on the test set) and within both quality limits.

## Implementation (before any run)

- **Teacher sampler:** `teacher_dsg(row, seed, window, gr)` in the push-eval backend.
- **Unit test:** with gr = 0 it equals the unguided teacher exactly.
- **Unit test:** the guided step reuses `dsg_renoise`, with a synthetic check that ‖d_m‖ = ‖d‖.
- **Recording:** every image records its noise hash, as in E38.

## Compute (estimate, replaced by the measured time after the first job)

- **Stage 1a:** 256 rows × 12 methods × about 1.5 s, roughly 1.5 GPU-h in 2 jobs.
- **Stage 1b:** about 5 GPU-h in 12 jobs.
- **Stage 2:** if reached, about 25–35 GPU-h, registered and approved separately.

## Follow-up noted for later (2026-12-05, not run)

Stage 1a was a no-go, but steps 6–10 at gr 0.10 placed 77.0% and missed only the CLIP limit (0.942 vs 0.95). Suggested next try, which needs its own amendment and approval before running:
- **Settings:** steps 6–10 only, gr ∈ {0.06, 0.07, 0.08}.
- **Rows and rule:** the same E38 tuning set B and the same selection rule. Go only if a passing setting beats run A's 69.5%.
- **Cost:** one job, about 25 GPU-min.
- **Afterwards:** if one passes, stage 1b (test set) then stage 2 as planned.
- **Also worth considering:** a teacher that combines a mild spherical step with the edit-region fence, since fencing helped the box-guidance teacher's prompt match.

## Amendment (2026-12-05): user override of the stage-1a no-go

**User decision:** "I mean step 1-5 to 6-10 for spherical" and "yes go ahead with step 1". This proceeds with a spherical-constraint teacher in each run's window despite the registered no-go. Both settings were fixed from the tuning rows only, before any test-set run:
- **Spherical run A (steps 6–10):** `teacher_dsg_w1_g010` (tuning: 77.0% in box, CLIP 0.942, KID 0.0061).
- **Spherical run B (steps 1–5):** `teacher_dsg_w0_g005` (tuning: 66.8%, CLIP 0.940, KID 0.0064).

Both miss the CLIP limit on the tuning rows by about 0.01. This is reported with every result, the same way the run-B box teacher's limit failure is.

**Stage 1b (this amendment):**
- **Run:** both teachers on the E38 test rows (1,024 × 3 seeds), parts `e51-K` (4 shards × 3 replicates = 12 jobs, both methods per job).
- **Scoring:** as E46/E48, with pooled realism (A24 method) and per-image background kept added afterwards on CPU.
- **Reported against:** the stored run-A and run-B box-guidance teachers on the same rows.
- **Purpose:** descriptive. Whether to build training data (stage 2, about 50–70 GPU-h) is decided by the user after seeing these rows.
