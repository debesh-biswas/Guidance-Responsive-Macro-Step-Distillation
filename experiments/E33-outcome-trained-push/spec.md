# E33: a push network trained on the outcome through the frozen student

Branch `E32-combined-and-outcome-push`. Registered before implementation and before any run. This is the user's option A ("try a and b"). The teacher and the students stay frozen. Training touches only the small push network.

## Why

E28 and E31 trained the network to **copy** the teacher's masked push. It captures only about 20% of that push, and the result only ties M1. The student does not need the teacher's exact push, only one that **works for the student**. E33 trains the network directly on the student's result.

## Model and initialisation

- **Architecture:** E31 PushNet, big width, with the same inputs and the same output form (a direction field at 32×32 plus a size; push = M ⊙ upsampled direction × size).
- **Per-student networks:** network r is initialised from E31 `big_all_s{r}` and fine-tuned only on examples whose data was built with student r. That is M3/E31 prompts with (i mod 6) mod 3 = r, training prompts only.

## Loss for one example (computed on GPU through the frozen student r)

Let x_674 be the stored student 674 state, and Δ = PushNet(inputs).
1. **Corrected path:** x = x_674 + Δ. Run student r's passes at 674, 449 and 224, with gradients flowing to Δ through each student step. At each pass, compute the project's box energy E_t from the student's own cross-attention.
2. **Plain reference (no gradient):** the same three passes from x_674, giving the final clean latent c_plain. The corrected path gives c_final.
3. **Loss:** L = (E_674 + E_449 + E_224) + λ_s · S + λ_a · L_teacher.
   - **Scene term:** S = mean((1 − M) ⊙ (c_final − c_plain))² / mean(c_plain²), with M the stored edit region.
   - **Teacher anchor:** L_teacher is the E28 regression loss to the stored teacher push d. It keeps the push near the teacher's.
   - **Weights, fixed:** λ_s = 10, λ_a = 0.5.

No detector is used.

## Training

- **Optimiser:** AdamW, lr 1 × 10⁻⁴, weight decay 10⁻⁴.
- **Batch:** 1 example per student pass, with gradients accumulated over 8 examples.
- **Length:** one pass over student r's training examples, capped at 12,000 examples. Examples are in a shuffled order (seed r).
- **Held-out:** every 1,500 examples, the outcome loss is computed on 300 held-out examples (prompts 3,687–4,095, student r). The checkpoint with the lowest held-out outcome loss is kept. **Dev data is never used for selection.**
- **Pilot first:** student 0, 200 examples, to measure seconds per example and memory. If the full extrapolation exceeds 15 GPU-h, the user is asked before the full run.

## Dev evaluation (64 × 3)

- **Methods:** `tdm_plain`, M1, `net_big_all` (E31), and **`net_outcome`** (E33 network r on replicate r). Generation is identical to `net_big_all`: one push at 674, then the plain student finishes.
- **Metrics:** as in E32.

## Decision rule (fixed now)

**SUCCESS** if `net_outcome`:
- beats M1 (bootstrap lower95 > 0), AND
- passes quality: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, mean masked KID ≤ 0.0073.

Also reported: `net_outcome` vs `net_big_all`, and the held-out values of each loss term before and after fine-tuning.

## Resources

- **Estimate:** about 0.5–1 s per example (3 student passes with backward). That is about 2–4 GPU-h per student, so **about 6–12 GPU-h** for 3 students, plus about 0.5 GPU-h of evaluation.
- **Jobs:** 1× L40S each, 8 slots, h_rt 24:00:00.
- **Approval:** the pilot and E32 are covered by the user's "ok try a and b". The full training is confirmed with the user after the pilot.
