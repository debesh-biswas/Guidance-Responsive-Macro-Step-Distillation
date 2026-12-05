# E52: learned push trained on the spherical-constraint teacher, steps 1–5 (spherical "run B")

Branch `E51-sphere-guided-teacher` (this unit and E53 belong to E51 stage 2). User: "do both, thats fine. queue all jobs, similar to what we did for the other method. no need to do animation jobs now".

**Teacher:** the E51 sampler at steps 1–5 (899…719), gr 0.05 (`teacher_dsg_w0_g005`). Test set: 66.5% in box, CLIP 0.939, realism gap 7.18. It misses both limits narrowly, which is reported with every result.

**Target:** as the run-B push (E31). From the noise, the teacher runs steps 1–5 twice, unguided and guided (both through `PushDataBackend.sphere_advance`). d = guided − unguided at 674 (`example`, `teacher_pair` with `sphere_gr` = 0.05).

**Inputs:** as E31 (`pushnet.FIRST`): student x674, clean estimate, student nudges at 899 and 674, attention, box, M, prompt.

**Data:** the E45 recipe, which differs from E31 in using 1 noise for budget.
- 12,288 pool prompts × noise 0 × {real, alternative} box, about 24.5k examples;
- 12 shards (prompt i in shard i mod 12, student replicate (K mod 6) mod 3);
- held-out prompts 3687–4095. Output: `results/E52-sphere-runb-push/data/shard-K`.

**Training:** `big` width, all data, variant `both`, seeds 0–2; E31/E45 optimiser settings. Continue rule as E45: seed-mean held-out net cosine > the scalar-nudge cosine. A network that fails it is refused at evaluation (`sphere_network`).

**Students (test set, E38 rows, 1,024 × 3 seeds):** the run-B recipes with the E52 network in place of E31's:
- `sphb_combo_full_n2_e030_p075_rmask` (+ nudges);
- `sphb_combo_full_n2_e030_p075_rboth_a224` (background kept);
- `sphb_combo_early_n2_e030_p075` (no later nudges);
- `sphb_combo_late_n2_e030_p075_rmask` (no early nudges);
- `sphb_combo_full_n0_e030_p075` (learned push only).

The student's own nudges remain box-attention nudges, as in run B; only the teacher behind the push changes. Metrics are as E46–E50. Pooled realism, background kept and border seams are added afterwards on CPU.

**Not included:** matched, fenced and anchored spherical teachers; animations (the user said not now).

**Jobs:** 12 data jobs (about 35 min each), then 3 training jobs held on the data, then 12 evaluation jobs held on training. About 14 GPU-h.
