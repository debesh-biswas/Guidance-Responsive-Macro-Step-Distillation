# Research Brief: Guidance Responses Inside Skipped Sampling Intervals

Date reviewed: 2026-10-05

Presentation update, 2026-10-14: current paper titles and venue qualifications,
the completed evidence through E7, and the distinction between supported
results and future claims are consolidated in
[presentation/CONTENT.md](presentation/CONTENT.md). E5 passes only its
fixed-policy oracle-state relative gate; E6/E7 fail MNIST teacher quality.
Approximate-state and matched-latency benefits remain unestablished. Experiment
work is paused for presentation preparation; the earlier review below is
retained as a historical research-positioning record.

## Research question

Can a few-step diffusion or flow student reproduce the endpoint effect of one guidance intervention applied *inside* a teacher interval that the student skips, while avoiding execution of those skipped teacher steps at inference?

Let the teacher continuation from an internal time `tau` to the end of a macro-step be `T_tau->b`. For an intervention `delta` at the true internal state `x_tau`, the response target is

`T_tau->b(x_tau + delta) - T_tau->b(x_tau)`.

The proposed student would predict that response using information available at the macro-step boundary plus an inexpensive approximation of the internal state. The state approximation is part of the research problem, not an implementation detail.

## Closest work

| Work | What is learned or applied | Intervention location | Inference requirements | Relationship to this question |
|---|---|---|---|---|
| [On Distillation of Guided Diffusion Models](https://arxiv.org/abs/2210.03142) | A model conditioned on classifier-free guidance strength, followed by progressive step distillation | Guidance is part of the teacher prediction at retained sampling states | A few student evaluations; the distilled guidance family is fixed during training | Establishes that guided behavior can be distilled, but does not target a new constraint gradient injected inside a skipped interval. |
| [How to build a consistency model: Learning flow maps via self-distillation](https://arxiv.org/abs/2505.18825) | Direct flow maps across time intervals | The learned map starts from a supplied state and time | A flow-map evaluation per retained step | Supplies the natural macro-step representation. It does not by itself specify how to reproduce an intervention introduced at an unobserved internal state. |
| [Restoring Initial Noise Sensitivity via Geometric Alignment (GAD)](https://arxiv.org/abs/2606.01651) | Teacher/student Jacobian-vector responses, approximated by paired finite differences | At the input to the mapped function; for few-step models this may be an intermediate noisy state | Two nearby student evaluations for the practical finite-difference training objective; downstream control operates through input/noise sensitivity | Strong overlap with the response-matching motivation. A contribution cannot be claimed merely for matching output changes or Jacobian responses. The proposed distinction is the location of the intervention inside a macro-step and the need to estimate that hidden state. |
| [How to Guide Your Flow: Flow Map Reward Guidance (FMRG)](https://arxiv.org/abs/2604.27147) | Training-free reward guidance derived from deterministic optimal control and flow maps | Guidance is applied while integrating/guiding a flow-map trajectory | A differentiable reward and a few flow-map evaluations; reported experiments use as few as three NFEs | The most direct threat to the practical claim. Any proposed method must show an advantage over applying guidance through an existing flow map or spending the same latency on another evaluation. |

The search also covered the citation trails and terminology around response alignment, flow-map guidance, Jacobian-vector matching, perturbation transport, and intermediate interventions. Absence from this search is not proof of novelty.

## Candidate contribution

The narrow candidate contribution is:

> Distill the causal endpoint response to a guidance perturbation introduced at a hidden time inside a macro-step, and learn to use that response from an approximate internal state available without replaying the skipped teacher trajectory.

This differs from GAD only if the experiments demonstrate that internal intervention timing and state approximation create a problem not solved by sensitivity matching at an existing student state. It differs from FMRG only if it reduces total inference cost or improves the control-quality tradeoff under a matched budget.

## Assumptions that must survive experiments

1. A single teacher intervention improves constraint satisfaction without invalidating the sample.
2. The endpoint response contains structure beyond an identity or fitted scalar correction.
3. The locally accurate perturbation range is large enough to produce useful control.
4. An inexpensive estimate of the internal state and clean image produces a useful constraint gradient.
5. The full method beats an extra-step baseline at matched end-to-end latency.
6. Improvements transfer to unseen target values and intervention times rather than memorizing a control grid.

## Required comparisons

- Unguided teacher and teacher with the internal intervention.
- Ordinary distilled student with no response correction.
- Identity and fitted scalar response corrections.
- GAD-style response/sensitivity matching at an existing student state.
- Flow-map or ordinary guidance using an additional evaluation under the same latency budget.
- Oracle internal state versus the inference-time state approximation.

Report constraint satisfaction, validity, quality/coverage, and all inference work. Paired initial noise should be used for method comparisons.

## Novelty verdict

**Unresolved, with substantial overlap.** The general thesis that output matching loses useful differential behavior is directly covered by GAD, and FMRG already performs few-step guidance through flow maps. The potentially distinct unit is the response to an intervention at an uncomputed internal time combined with an inference-time approximation of that state. A publication claim depends on proving that this setting is materially different and improves the matched-cost frontier.

The positioned-disk benchmark can test the mechanics and failure modes, but it cannot establish publication-level impact on its own.

## Ranked pivots if the distinction collapses

1. **Error-aware internal response transport:** characterize and correct the interaction between hidden-state error and response error, with explicit bounds or calibration.
2. **Adaptive step splitting:** learn when an internal intervention warrants one additional evaluation, rather than always predicting a correction.
3. **Constraint-family transfer:** train response transport on generic perturbation directions and test whether it transfers to unseen differentiable constraint families.

No pivot is selected at this stage.
