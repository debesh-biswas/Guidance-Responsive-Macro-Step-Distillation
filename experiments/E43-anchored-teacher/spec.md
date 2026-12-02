# E43: fenced teacher with its background anchored to the unguided teacher

Branch `E43-anchored-teacher`, from `main` 39ae636 (E42 merged). User: "also now for fenced teacher can we preserve background?" then "yes try that".

## Why

**E42:** the fenced teacher placed 79.2% of objects (method 77.1%; difference +2.1, interval [+0.6, +3.7]). It passed CLIP ratio (0.960) and KID excess (0.0045), but its masked KID was 0.0204, about 3× the 0.0073 limit.

**Explanation under test:** the fence limits only each nudge's direct change. The teacher's 15 later steps redraw the background around the changed object. Anchoring the background to an unguided teacher run should remove that drift. This is the standard blended-diffusion step.

## Anchored teacher (fixed now)

This is the E42 fenced teacher (same nudges, same edit region M from the unguided pre-pass), plus:
- **Parallel run:** an unguided teacher run from the same initial noise, with no nudges and classifier-free guidance 4.5.
- **Anchoring:** after every teacher step whose new state has noise level ≥ 224 (steps 899 → 854 … 269 → 224), the state is set to `x ← u + M ⊙ (x − u)`, where u is the unguided run's state at the same noise level.
- **Free steps:** the last 5 steps (224 … 44) run without anchoring, so the seam at the region's edge is harmonised.

The method name is `teacher_anchored`.

## Rows, comparison, reading

These are as in E41/E42:
- the E38 rows (4 shards × 256 × 3 replicates), scored against the E38 teacher stores;
- placement compared with the method by paired bootstrap (`decide41`), giving teacher better / student matches / student exceeds;
- quality as per-shard means against the project limits (CLIP ≥ 0.95, KID ≤ 0.006848, masked KID ≤ 0.0073).

**Additional reading (fixed now):**
- **"Background preserved":** the anchored teacher passes all three quality limits.
- **Otherwise "background not preserved"**, and the failing limits are reported.

This is descriptive and changes no earlier decision.

## Resources

12 jobs, 1× L40S, 8 slots, h_rt 24:00:00, email bea. E42 took about 15 min per job; anchoring adds 15 teacher steps per image (≈ +35%), so about 20 min per job, about 4 GPU-h in total.
