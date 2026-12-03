# A26: animation trace of the run-B learned push only

Branch `E50-run-b-push-only`, registered together with E50. It is a visualisation only and makes no claim.

**Method:** `combo_full_n0_e030_p075`, recorded through the generator's `_frame` hooks with `trace.run23` (the A23 method, with the method list set to this one method). The A16 rows and replicate-0 noise are used. **Fidelity:** the final image must equal an untraced run.

The run-A push only (`runa_push_p075_nolate`) was already traced in A23.

**Hook fix (before any run):** `_run_combo` records the "2 half nudges" frames only when the method has nudges (n > 0). With n = 0 they would otherwise show an unchanged image labelled as a nudge. Generation is unchanged.

**Resources:** 1 job, about 5 min.
