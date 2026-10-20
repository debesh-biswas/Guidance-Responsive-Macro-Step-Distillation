# Decision 0002: close E10 and test fixed-window response feasibility

Status: accepted for bounded feasibility by user instruction “OK DO ALL”.
Unit: E10 closure; subsequent implementation requires a separate E11 registration.

## Evidence and decision

E10 has the frozen outcome `full_guidance_only`. Its selected five-time window
passes confirmation; no tested single intervention passes every development gate.
Use the generated [confirmation summary](../../experiments/E10-pixart-layout-headroom/confirmation-summary.md)
and [complete development summary](../../experiments/E10-pixart-layout-headroom/development-summary.md).
These are the numerical evidence; this decision adds no measurements or causal diagnosis.
Some single interventions help control. The experiment does not isolate why they
miss the joint control/quality gates, nor rule out other single interventions.

Close E10 without changing its protocol or result. Proceed conditionally to a
small, separately registered oracle-state experiment on the endpoint response to
the fixed successful window policy. This is a scope extension, not a reversal of
the negative single-impulse result. E5 is a disk mechanism precedent, not evidence
of PixArt transfer. No further single-strength sweep or teacher training is justified.

## Literature and novelty review

[GAD](https://arxiv.org/abs/2606.01651) matches teacher/student input-noise
Jacobian-vector responses. Matching endpoint differences alone is therefore not
novel. At our proposed window start (674), the state is also a retained student
boundary: we cannot claim an unobserved start state as the distinguishing feature.
[FMRG](https://arxiv.org/abs/2604.27147) uses flow maps for training-free guidance.
It is a direct practical comparator for any later claim about efficient control.
[Guided diffusion distillation](https://arxiv.org/abs/2210.03142) already establishes
learning guided behavior; a fixed layout-policy predictor may simply be another
instance. Primary abstracts reviewed 2026-10-20; detailed local GAD review remains
in [research/gad](../research/gad/README.md). No novelty or speedup claim is accepted.

The bounded question is whether the cumulative response of a feedback policy
inside a skipped interval is predictable from its starting state and first
perturbation, beyond identity/scalar transport. A positive result would establish
mechanistic feasibility only. A publication claim additionally needs error-aware
state transfer, unseen-constraint generalization and a matched-latency frontier
against retained-state sensitivity matching and extra-evaluation guidance/FMRG.
This review supports feasibility with those limits, not immediate student training.

## Staged go/no-go plan

1. Register E11 before implementation: frozen policy, fresh train/dev/confirmation
   prompts, paired noise, no future-state leakage, exact metrics and selection.
2. Learn a compact residual response at the true window start; compare no correction,
   identity, training-fitted scalar, learned and oracle endpoints. Retain E10's
   frozen evaluator, quality gates and calibration allowance. Report seed variance.
3. Stop on development failure. If development passes, freeze checkpoint hashes
   before separately authorizing fresh confirmation. Never reuse E10 confirmation
   or official tests. A failed confirmation has no fallback selection.
4. Only a confirmed response pass permits a new approximate-state specification.
   Characterize error under teacher-to-student state shift before claiming usefulness.
5. Only after transfer works, register measured end-to-end latency comparisons,
   including first-gradient cost, state construction, decoding, response inference
   and all extra evaluations. Compare plain student, retained-state sensitivity,
   ordinary/extra-evaluation guidance and a justified compatible FMRG baseline.

Later stages cannot be implemented honestly before their prerequisite results.
They remain conditional work, not automatically approved successful experiments.
No model calls, new data contents or test archives were needed for this review.
SCC scripts can be prepared here; repository rules require user-side submission.
