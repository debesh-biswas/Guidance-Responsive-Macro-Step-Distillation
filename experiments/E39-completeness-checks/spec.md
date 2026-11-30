# E39: completeness checks for the E38 method — matched latency, ablations, other baselines and students, val2017

Branch `E39-completeness-checks`, from `main` 10823ea (E38 merged). User: "do 1-4 please". The user approved the full plan (~20 GPU-h) and chose the 512 E14 "train" rows for the val2017 check.
- **Method:** frozen `combo_full_n2_e030_p075_rmask`, the E38 selection ("the method" below).
- **Frozen:** the teacher, the students and the E31 networks. Nothing is tuned.
- **Every run happens once.**

## Part A (items 1–3): 1,024 new train2017 rows

**Rows:** train2017 pool rows 13,312–14,335 (`pushdata.train_pool(14336)[13312:]`), in 4 shards of 256, × 3 replicates (noise seeds 9203/9209/9221).
- **Asserted:** prefix stability vs `train_pool(13312)`, and no image overlap with the first 13,312 pool rows (the push-network training pool and the E38 rows).
- **Same-source caveat** as E38: these are train2017 captions.

**Generated in the same jobs:**
- **teacher:** `original`, `original_guided`, `reference` (KID reference);
- **TDM student:**
  - `tdm_plain`;
  - M1 ladder (M1 nudges at 899/674/449, η 0.06): `tdm_m1_s899-674-449_n2_e060` (M1); `tdm_m1_s899-674-449_n3_e060`; `tdm_m1_s899-674-449_n4_e060`;
  - the method;
  - **ablations** (item 2):
    - `combo_full_n0_e030_p075`: push only, no nudges;
    - `combo_full_n2_e030_p000_rmask`: masked nudges only, push scale 0;
    - `combo_full_n2_e030_p075`: no mask;
  - **other baselines** (item 3), each fixed from existing tuning evidence:
    - `b_dsg_g010`: DSG-style spherical-constraint guidance. It is the only E23 DSG setting that passed quality on dev (dev IoU 42.2);
    - `tdm_m2_lr020_k10`: initial-noise optimization, the E22-selected learning rate at the largest k;
- **GAD student** (item 3):
  - `gad_plain`;
  - `gad_m1_e060` (M1 on GAD);
  - `combo_full_n2_e030_p075_rmask_sgad`: the same method with the GAD student in place of TDM everywhere. The push network is still the E31 TDM-trained one; this is a transfer test.

**Then** one `kid_ci --unit e39a` job pools the 4 shards for `tdm_plain`, the M1 ladder and the method. Its pipeline checks are the cosine gap ≤ 0.001 and per-shard masked-KID reproduction of the method within 1e-6.

### Registered checks

**Item 1, matched latency (primary).**
- Let L = the method's mean generation seconds and L_v each M1-ladder variant's, all measured in these jobs.
- **For every variant v with L_v ≥ L:** the method − v pooled IoU≥0.5 must have paired bootstrap (10,000 resamples, seed 19) lower95 > 0.
- **Outcome:**
  - `matched_latency_confirmed` if this holds for every such v, there is at least one such v, and the method passes the E36 quality rule:
    - CLIP ≥ 0.95;
    - pooled KID excess ≤ 0.006848;
    - masked KID vs M1 (n2) upper95 ≤ 0.002;
  - `not_confirmed` if not;
  - `matched_latency_not_reached` if no variant is at least as slow.
- **Also reported:** each variant's quality, and masked-KID intervals of the method vs each variant.

**Item 2, ablations.**
- For each ablation a: method − a pooled IoU, with paired bootstrap lower95 > 0 required (`ablation_supported`).
- Also reported: the masked KID (point) and latency of each ablation.

**Item 3, baselines and students.**
- **TDM:** method − `b_dsg_g010` and method − `tdm_m2_lr020_k10`, pooled IoU, lower95 > 0 required.
- **GAD:** `..._sgad` − `gad_m1_e060`, pooled IoU, lower95 > 0 required (`transfers_to_gad`).
- **Also reported:** the GAD method's quality (CLIP ratio and KID points).

## Part B (item 4): 512 val2017 rows

**Rows:** the 512 E14 "train" rows (identical across E14 replicates; md5 e0df49bc…), in 2 shards of 256, × 3 replicates.
- **Previous use:** they trained the abandoned E19 response U-Net. They were never used by M3, E28–E38, or any selection of the current method.
- **Asserted:** disjoint from the E14 dev rows, all STUDY1 rows and the closed confirmation file.

**Generated:**
- the teacher stores (as in Part A);
- `tdm_plain`, M1 and the method.

**Then** `kid_ci --unit e39b` pools the 2 shards.

**SUCCESS:** the E36 rule on the pooled 512 rows.
1. placement vs M1 lower95 > 0;
2. CLIP ≥ 0.95;
3. KID ≤ 0.006848;
4. masked KID vs M1 upper95 ≤ 0.002.

The outcome is `confirmed` or `not_confirmed`; failed pipeline checks give `invalid`.

## Resources

- **Part A:** 12 jobs (16 methods × 256 rows; about 70–90 min each), plus `kid_ci` (2–3 h; h_rt 4 h).
- **Part B:** 6 jobs (about 25–30 min each), plus `kid_ci` (about 45 min; h_rt 2 h).
- **Total:** about 20 GPU-h. Jobs use 1× L40S and 8 slots, with email bea.
