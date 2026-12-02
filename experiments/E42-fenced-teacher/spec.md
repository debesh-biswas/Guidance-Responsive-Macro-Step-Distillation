# E42: teacher with the method's guidance, fully fenced to the edit region

Branch `E42-fenced-teacher`, from `main` 53a3abb (E41 merged). User: "run teacher and add flow".

## Why

**E41:** the 20-step teacher given the method's guidance placed slightly more objects than the method (79.3% vs 77.1%), but failed every quality limit:
- CLIP ratio 0.90;
- KID excess 0.0118;
- masked KID 0.0653.

**One difference was left unmatched.** In the method, the learned push (which replaces the teacher's window-0 guidance) is multiplied by the edit region M. In E41, the teacher's window-0 nudges changed the whole image. E42 closes that gap.

## Fenced teacher (fixed now)

The E41 matched teacher, except that every guidance step after the first is limited to an edit region from the teacher's own attention:
1. **899:** 2 self-guidance nudges, strength 0.03, unrestricted. This is as in E41 and the method; no region exists yet.
2. **Region pre-pass:** from that state, run the teacher **without guidance** over 899–719 to 674, and compute M from the teacher's object attention there (the project `edit_region` rule: attention ≥ 0.5 × max ∪ box, dilated 4, blurred σ 2). The pre-pass state is discarded.
3. **Main pass** from the post-899 state:
   - window 0 (899, 854, 809, 764, 719): one nudge per step at 0.045, applied as `x ← x + M ⊙ (nudged − x)`;
   - 674 and 449: 2 nudges each at 0.03, fenced the same way;
   - classifier-free guidance 4.5, 20 steps.

The method name is `teacher_fenced`.

## Rows and comparison

- **Rows:** the E38 rows (4 shards × 256 × 3 replicates), scored against the E38 teacher stores.
- **Compared with:** the method (E38 reports) and with `teacher_matched` (E41), using the E41 descriptive comparison: placement by paired bootstrap; quality as per-shard means.

**Reading (fixed now):**
- placement: teacher better / student matches / student exceeds, as in E41;
- quality: reported against the project limits (CLIP ≥ 0.95, KID ≤ 0.006848, masked KID ≤ 0.0073).

This is descriptive and changes no earlier decision.

## Resources

12 jobs, 1× L40S, 8 slots, h_rt 24:00:00, email bea. Each job is about 15 min (E41 took about 11 min, plus the pre-pass); total about 3 GPU-h.
