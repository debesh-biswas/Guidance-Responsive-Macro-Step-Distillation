# E44: the method without its later nudges (start nudges + learned push, then the student finishes)

Branch `E44-early-nudges-push-only`, from `main` 13c32d9. User: "for our method can we try not doing the last two half nudges and letting it generate … i think background may be preserved", then "try that".

## Variant (fixed now)

`combo_early_n2_e030_p075`:
1. **899:** 2 half-strength nudges (η 0.03), whole image, as in the method.
2. **Push:** the student step to 674, then the E31 learned push × 0.75, multiplied by the edit region M, as in the method.
3. **No nudges after the push:** the student takes its steps at 674, 449 and 224 with no nudges.

This differs from the method (`combo_full_n2_e030_p075_rmask`) only by dropping the 2 + 2 fenced half-strength nudges at 674 and 449.

**Nearby earlier rows (E39 part A, same rows):**
- push only, no nudges anywhere: 61.3% placement;
- method: 77.3%.

## Rows and comparison

- **Rows:** the E38 rows (4 shards × 256 × 3 replicates), scored against the E38 teacher stores. This is the same setup as E41–E43.
- **Placement:** variant − method, by paired prompt-cluster bootstrap (`decide41`, method = E39 method).
- **Quality:** per-shard means against the project limits (CLIP ratio ≥ 0.95, KID ≤ 0.006848, masked KID ≤ 0.0073).

**Reading (fixed now):**
- **Placement:** variant better / matches / worse than the method.
- **Background:** report whether the variant's masked KID is lower than the method's per-shard mean (0.0056).

This is descriptive and changes no earlier decision.

## Resources

12 jobs, 1× L40S, 8 slots, h_rt 24:00:00, email bea. The student only (no teacher at generation) runs at about 0.3 s per image plus scoring, so about 10 min per job and about 2 GPU-h in total.
