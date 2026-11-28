# E35: background-protected learned-push + M1 combination (tuned on 256 rows, confirmed once on 256 new rows)

Branch `E35-background-protected-combination`, from `main` 68920dd (E34 and A14 merged). Registered before implementation and before any run. User: "try it". There is no training and no teacher at generation. The teacher, the students and the E31 networks are frozen.

## Why

**E34.** The selected `combo_late_n2_e030_p100` beat M1 on placement on fresh rows: +15.4 [+11.2, +19.8]. It failed masked KID (0.0090 > 0.0073).

**A14** showed the masked-KID gap vs M1 is real: +0.0026 [+0.0007, +0.0049].

**Masked KID greys out the target box and the target detections** (A12), so the loss is in the **background**. Two background-protecting mechanisms are tested here:

- **`mask`, region-restricted nudges.** Each M1-style nudge's latent change is multiplied by the edit region M before it is applied: x ← x + M ⊙ (update(x) − x).
  - M is the E25 region (student attention at 674 ≥ 0.5 of max ∪ box, dilated 4, blurred σ 2), computed by `inputs674` on the path that is pushed.
  - The `full` structure's 899 nudges stay unmasked, because M does not exist before 674.
- **`anchor`, background anchoring.** Before the student steps at 674 and 449, the latent outside M is replaced by the plain (unguided) student path's latent at the same time: x ← M ⊙ x + (1 − M) ⊙ x_plain,t.
  - x_plain comes from the same noise: x_plain,674 is the plain 899 step, and x_plain,449 is the plain step from it.
  - This costs 1 extra student forward.
- **`both`:** mask and anchor together.

**A14 also showed that 64-row dev masked KID did not predict the fresh value.** On dev, E34 scored 0.0056 against M1's 0.0062; on fresh rows it scored 0.0090 against 0.0064. So tuning uses 256 rows, and the selection keeps a quality margin.

## Stage 1: tuning (the 256 E22 fresh rows × 3 replicates; now a tuning set)

- **Rows and references.** The E22 fresh rows, noise rule, teacher stores (KID reference), and M1 per-image results are read only. They are no longer an unseen set: E34 confirmed on them, and from now on they are tuning data.
- **Bases** (E34 dev-tuned, quality-passing):
  - `combo_late_n2_e030_p100` (E34 selected);
  - `combo_full_n2_e030_p075` (its tie);
  - `combo_late_n2_e030_p075` (the gentler push).
- **Grid:** each base × region ∈ {none, mask, anchor, both} = **12 configurations**.
  - Names are the base name, plus `_rmask`, `_ranchor` or `_rboth`.
  - `combo_late_n2_e030_p100` (none) re-generates the E34 fresh configuration; the same code and noise should reproduce E34's numbers.
- **Selection rule** (fixed now):
  - **Eligible** configurations meet all four conditions:
    - pooled CLIP ratio ≥ 0.96;
    - mean KID excess ≤ 0.9 × 0.006848 = 0.006163;
    - masked KID ≤ 0.9 × 0.0073 = 0.00657 (about M1's A14 fresh level, 0.00643);
    - pooled IoU≥0.5 − E22 M1 with paired bootstrap lower95 > 0.
  - The margins are 10% for the limits and +0.01 for CLIP. They allow for tuning-to-confirmation noise, which is why E34 went from "just under" on dev to failing on fresh.
  - **Pick** the highest pooled IoU≥0.5 among the eligible configurations. Ties go to the lower masked KID.
  - **If none is eligible:** stop with a negative result, and Stage 2 does not run.
  - The selection is written to `selection.json` and committed before Stage 2.

## Stage 2: confirmation on new unseen rows (run once)

- **Rows:** STUDY1 rows 256–511 (`study_rows(eligible())[256:512]`), × 3 replicates (noise seeds 9203/9209/9221, the E22 noise rule).
  - Asserted: disjoint from the E22 fresh rows and from PixArt train/dev, and outside the closed confirmation file.
  - No PixArt unit has generated or scored these rows. (The separate box-conditioned GLIGEN study scored other methods on them; that used no PixArt result.)
- **Generated in the same jobs:**
  - the teacher stores `original`, `original_guided` and `reference`, as in E22 fresh;
  - `tdm_plain`, M1 (`tdm_m1_s899-674-449_n2_e060`) and the selected configuration.
- **SUCCESS** requires both:
  - selected − M1 pooled IoU≥0.5 by paired prompt-cluster bootstrap (10,000 resamples, seed 19), with lower95 > 0; AND
  - the project limits: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, mean masked KID ≤ 0.0073.
- **Reported:** seconds per image, and (in a follow-up A-unit using `kid_ci`) the KID intervals vs M1.

## Resources

- **Stage 1:** 3 jobs, 12 configurations × 256 rows, about 70–90 min each.
- **Stage 2:** 3 jobs, 3 teacher + 3 student methods × 256 rows, about 30–40 min each.
- **Total:** about 6 GPU-h. Jobs use 1× L40S, 8 slots, h_rt 24:00:00, with email on begin/end/abort.
- **Approved by the user:** "try it". This covers both stages as written.
