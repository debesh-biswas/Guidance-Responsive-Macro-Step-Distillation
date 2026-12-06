# E53: learned push trained on the spherical-constraint teacher, steps 6–10 (spherical "run A")

Branch `E51-sphere-guided-teacher` (E51 stage 2, together with E52). Same user approval as E52.

**Teacher:** the E51 sampler at steps 6–10 (674…494), gr 0.10 (`teacher_dsg_w1_g010`). Test set: 73.6% in box, CLIP 0.947, realism gap 5.89. It misses the CLIP limit by 0.003, which is reported with every result.

**Target:** as E45. From the plain student's state after its step 1 (x674, no push), the teacher runs steps 6–10 twice, unguided and guided (both through `sphere_advance`). d = guided − unguided at 449 (`example449` with `no_first_push`, `teacher_pair` with `sphere_gr` = 0.10).

**Inputs:** as E45 (`pushnet.SECOND`, after plain student step 2).

**Data and training:** identical to E45 (12,288 prompts × 1 noise × 2 boxes, 12 shards, held-out 3687–4095, `big` width, seeds 0–2), with E45's continue rule. Output: `results/E53-sphere-runa-push/`.

**Students (test set):** the run-A recipes with the E53 network:
- `spha_runa_push_p075` (+ nudges);
- `spha_runa_push_p075_anchor` (background kept);
- `spha_runa_push_p075_nolate` (learned push only).

Metrics are as E46/E47, with CPU summaries afterwards.

**Jobs:** 12 data, 3 training and 12 evaluation jobs, chained by holds. About 12 GPU-h.
