# E29: learned second push as a correction (Stage 3)

Registered before implementation and before any run, on branch `M3-learned-push-pipeline`. This is Stage 3 of the approved staged plan, and it runs **only if E28's continue rule passes.** The teacher and the students stay frozen.

## Frozen first network

One E28 network is used. It is the full-data, primary-variant model (seed 0, 1 or 2) with the **lowest held-out E28 loss**. No dev information enters this choice.

## Data (training-pool prompts; noise k = 0 only; both boxes)

For each M3 example with noise k = 0, using the same student as M3:
1. Apply the frozen first network at 674, which gives the corrected state x^c_674.
2. Take a plain student step to x^s_449.
3. **Target d2** = window-1 guided − unguided teacher (steps 674, 629, 584, 539 and 494, η 0.06), run from x^c_674 and measured at 449.
4. **M449** = `edit_region`, built from the student object attention on x^s_449 at t = 449, with the box. M is recomputed here, not reused from 674.
5. **Stored:** x^s_449, ĉ at 449, the student nudge at 449, the attention at 449, the box mask, M449, d2, the real/alternative flag, and the teacher box energy at 449 for the guided and unguided states.

The data is built in 6 shards with the M3 student assignment, which gives up to 8,192 examples. Train/held-out prompts are as in M3.

## Second network

- **Architecture and training:** `PushNet`, with the E28 architecture, loss, targets and training rules applied to d2 with M449.
- **Inputs:** x^s_449, ĉ_449, the nudge at 449, the attention, the box and M449 (15 image channels), plus the text path.
- **Seeds:** 0, 1 and 2.
- **At generation:** replicate r uses seed r.

## Dev evaluation (64 × 3)

| Method | What it is |
|---|---|
| `tdm_plain`, M1, `b_mask`, `ctl_mask_e120` | References |
| `mask2` | The E27 two-push oracle, with the teacher at both points |
| `net1` | The frozen first network only |
| `net1_exact2` | The first network at 674, plus the exact masked d2 at 449, computed from the network-corrected state with M449. This separates first-network error from second-network error. |
| `net12` | Both networks, teacher-free |

Metrics are as in E28. The KID intervals use the A13 bootstrap for `net12` vs M1.

## Decision rule (fixed now)

**PROCEED to Stage 4** if `net12`:
- beats M1 on IoU≥0.5 (bootstrap lower95 > 0), AND
- passes quality: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, and mean masked KID ≤ 0.0073.

**Otherwise:**
- if `net1` itself beats M1 with quality, Stage 4 tests `net1`;
- else stop with a negative result.

## Resources

- **Data:** 6 jobs, about 4 GPU-h in total.
- **Training:** 1 job, about 1.5 h.
- **Evaluation:** 3 jobs, about 0.5 h each.
- **Total:** about 7 GPU-h, ceiling 12.
