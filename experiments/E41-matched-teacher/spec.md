# E41: teacher with guidance matched to the method (how close is the student to the teacher at equal guidance?)

Branch `E41-matched-teacher`, from `main` (E40 merged; CHORE2 merged). M4 (Stable Diffusion 1.5 backend) is paused on its own branch; the transfer study drafted there will take the next free number, not E41.

User: "run the matched teacher". The trigger was a question about the main table: the guided-teacher reference (E10's best quality-passing setting, guidance in one 5-step stretch, steps 674–494, total strength 0.30) places fewer objects (66.0%) than the method (77.1%). That reference was allowed only one guidance stretch, while the method guides at more points.

## Question

Given exactly the guidance the method applies, placed at the same points of the trajectory, does the 20-step teacher place more objects than the 4-step student method?

## Matched teacher (fixed now)

Same teacher as every unit:
- PixArt-α, 20 steps (899 → 44, every 45);
- classifier-free guidance scale 4.5;
- same text, box energy and normalised nudge as the E10 guided reference.

Guidance is applied at the points where the method guides, with the method's strengths:

1. **What the push learned:** one nudge at each teacher step of window 0 (899, 854, 809, 764, 719), strength 0.045. This is the push target's 0.06 per step times the method's push scale of 0.75.
2. **Self-guidance at 899:** 2 nudges, strength 0.03, unrestricted. They are applied before item 1's nudge at 899, matching the method's order.
3. **Self-guidance at 674 and 449:** 2 nudges each, strength 0.03, limited to the edit region M.
   - M is computed from the teacher's own object attention at 674, plus the box, with the project `edit_region` rule.
   - M is computed once at 674 and reused at 449, as in the method.

The method name is `teacher_matched`.

## Rows and comparison

- **Rows:** the E38 rows (train2017 pool rows 12,288–13,311, 4 shards × 256) with the E38 replicate noise.
- **Pairing:** every image pairs with the method's E38 image and shares E38's teacher stores (the KID references).

**Reported** (pooled over 1,024 rows × 3):
- placement for `teacher_matched` vs the method, by paired prompt-cluster bootstrap (10,000 resamples, seed 19);
- CLIP ratio, KID excess and masked KID: per-shard values, averaged over shards and replicates, computed identically for both;
- seconds per image.

**Reading (fixed now):**
- if `teacher_matched` − method has lower95 > 0, the teacher is still better at equal guidance;
- if the interval includes 0, the student method matches the teacher at equal guidance;
- if upper95 < 0, the student method exceeds it.

This is a descriptive comparison and changes no earlier decision.

## Resources

12 jobs (4 shards × 3 replicates), 1× L40S, 8 slots, h_rt 24:00:00, email bea. Each job is about 15–20 min; total about 3 GPU-h.
