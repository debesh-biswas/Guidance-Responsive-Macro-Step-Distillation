# A27: animation trace of a prompt where run A fails

Branch `A27-run-a-failure-trace` (from `E50-run-b-push-only`). It is a visualisation only and makes no claim.

**Why:** the deck's animation prompt (polar bear) shows run B failing. For balance the deck gets a second animation where run A fails.

**Row choice, made before tracing:** image 558436 ("fire hydrant"), the first prompt of the 8-prompt random grid (`random.seed(7)`, replicate-0 E38 confirm rows). That grid was drawn to compare run A and run B, not to find failures. On it, all three run-A students keep the old hydrant and add a second one, while run-B "+ nudges" draws a single hydrant. The row is not hand-picked from a failure search over many prompts.

**Methods (students only):** run A `runa_push_p075`, `runa_push_p075_anchor`, `runa_push_p075_nolate`; run B `combo_full_n2_e030_p075_rmask`, `combo_full_n2_e030_p075_rboth_a224`, `combo_early_n2_e030_p075`, `combo_late_n2_e030_p075_rmask`, `combo_full_n0_e030_p075`. Recorded with `trace.run23` and replicate-0 noise.

**Fidelity:** each traced final image must equal an untraced run (`trace.run23` check). After the job, the final frames are also compared with the stored test-set images for this row (E38/E44/E46/E47/E48/E50 stores).

**Resources:** 1 L40S job, about 10 min.
