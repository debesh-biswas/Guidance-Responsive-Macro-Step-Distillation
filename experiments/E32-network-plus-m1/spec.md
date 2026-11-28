# E32: learned push plus M1 nudges (no training)

Branch `E32-combined-and-outcome-push`, from `main` 6894945 (E31 merged). Registered before implementation and before any run. This is the user's option B ("try a and b"). There is no training and no teacher at generation; the teacher and the students are frozen.

## Question

E28 and E31 found that the learned first push ties M1: net_big_all 66.7 against M1 66.1. Do the two help in different ways, so that combining them beats M1?

## Methods (dev: 64 E14 rows × 3 replicates, E25 noise pairing)

**References:** `tdm_plain`, M1 (`tdm_m1_s899-674-449_n2_e060`), `net_big_all` (E31 `big_all_s{r}`; replicate r uses seed r).

**`combo_late`:**
1. Compute the E31 push from the plain student path, as it was trained, and add it at 674.
2. Apply M1's nudges (2 per step, η 0.06, the project's normalized step) before student steps 674 and 449.
3. Take the plain 224 step.

The learned push replaces M1's 899 nudges.

**`combo_full`:**
1. Apply M1's 2 nudges at 899 to the noise.
2. Take the student's first step from the nudged noise, and compute the E31 push from that state, treating the nudged noise as the start. Add the push at 674.
3. Apply M1's nudges at 674 and 449, then the student finishes.

**Same network for both:** each combination uses the same network seed per replicate as `net_big_all`.

## Metrics

As in E28 and E31: IoU≥0.5 and 0.3, CLIP ratio, KID excess, masked KID, scene score S, and seconds per image. Paired prompt-cluster bootstraps (10,000 resamples, seed 19) against M1 and against `net_big_all`.

## Decision rule (fixed now)

A combination **beats M1** if:
- bootstrap lower95 > 0 against M1, AND
- quality passes: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, mean masked KID ≤ 0.0073.

Both combinations are reported, without a multiplicity correction. This is a dev result only. A fresh-prompt run would need its own approval.

## Resources

3 jobs, one per replicate, each 1× L40S, about 10 min, with h_rt 24:00:00. That is about 0.5 GPU-h in total. Approved by the user ("ok try a and b").
