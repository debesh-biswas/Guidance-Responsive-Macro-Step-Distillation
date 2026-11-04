# Guidance-Responsive Macro-Step Distillation

## Objective

Determine whether a few-step diffusion or flow generator can reproduce the
endpoint effect of guidance introduced inside a teacher interval that the
student skips. The intended result is better constraint satisfaction at a
matched end-to-end inference cost without materially reducing sample validity,
quality, or diversity.

## Research Question

Let a teacher continuation from an internal time `tau` to the end of a
macro-step be `T_tau->b`. For an intervention `delta` at the teacher's internal
state `x_tau`, the response target is

```text
T_tau->b(x_tau + delta) - T_tau->b(x_tau).
```

Can a compact response model learn this change, first from the true internal
state and later from an inexpensive approximation available without replaying
the skipped teacher steps?

## Hypotheses

1. The endpoint response contains predictable structure that is not captured
   by applying the perturbation directly or multiplying it by one fitted
   scalar.
2. With the true internal state, a learned response model will reduce held-out
   response error, improve constraint satisfaction, and retain sample validity
   relative to the fitted-scalar baseline.
3. A useful portion of that advantage will remain when the true internal state
   is replaced by an inference-time approximation.
4. The complete method will improve the control-quality tradeoff over existing
   few-step guidance methods at matched latency.

Hypotheses 3 and 4 are contingent on the earlier hypotheses succeeding.

## Proposed Method

For a teacher interval starting at `a` and ending at `b`, collect an unguided
endpoint `y`, apply one differentiable constraint intervention at `tau`, and
collect the guided endpoint `y_c`. The response target is `y_c - y`.

The first experiment trains a compact convolutional model to predict this
response from the true `x_tau`, the applied `delta`, and `tau`. The predicted
response is added to the unguided endpoint. This oracle-state experiment
isolates response learning from hidden-state approximation. Only after it
succeeds will the project introduce an approximate internal state and then a
few-step student.

The initial benchmark uses 32x32 positioned disks, a compact rectified-flow
teacher, differentiable centroid guidance, and an independent geometry-based
evaluator. The benchmark is intended to expose mechanics and failure modes; it
cannot establish publication-level impact by itself.

## Contribution Boundary

Prior work already distills guided behavior, learns flow maps, matches
sensitivity or Jacobian responses, and guides flow maps with additional model
evaluations. The candidate contribution is narrower: learning the causal
endpoint response to an intervention introduced at an uncomputed internal time
and using it from an approximate state without replaying the skipped path.

The novelty claim remains unresolved. It depends on showing that intervention
timing and state-estimation error create a distinct problem and that the method
improves a matched-cost frontier. `docs/RESEARCH_BRIEF.md` records the closest
known work and required comparisons.

## Evaluation

The primary outcome is constraint satisfaction rate on unseen constraint
parameters at matched end-to-end latency. Supporting outcomes are response
mean-squared error, valid-image rate, position error among valid samples,
quality, coverage, and measured inference work. Comparisons use paired initial
noise and fixed, documented splits.

Required baselines are unguided generation, identity response, fitted-scalar
response, the oracle teacher intervention, ordinary few-step distillation,
sensitivity matching at an existing student state, and an additional-evaluation
guidance baseline under a matched latency budget.

The final test split remains untouched until the method, thresholds, and
evaluation procedure are frozen. All registered runs, including negative and
null results, will be reported with uncertainty across seeds.

## Stage 4 Success Criteria

The oracle-state response experiment succeeds only if, across the registered
validation seeds, the learned response:

- has lower aggregate response mean-squared error than the fitted-scalar
  baseline;
- has higher mean constraint satisfaction than the fitted-scalar baseline;
- retains valid-image rate within two percentage points of the fitted-scalar
  baseline.

Failure stops progression to state approximation and triggers a review of the
first two hypotheses.

## Scope

The initial scope is one small intervention at one internal time on the
positioned-disk benchmark. Approximate states, multiple intervention times,
held-out constraint families, larger image models, and complete latency-matched
comparisons are later stages gated by evidence. Multi-intervention control and
large-scale image generation are optional extensions.

## Reproducibility and Compute

Every formal run records its Git state, resolved configuration, seeds, dataset
and checkpoint hashes, dependency versions, hardware, scheduler resources, and
timestamps. Heavy training and evaluation run through the BU SCC scheduler;
local Apple Silicon is limited to development and tiny smoke tests. Generated
data, model weights, and bulky reports remain outside Git.

## Intended Outcome

The project should establish either a reproducible improvement in the
control-cost tradeoff or a well-supported negative result identifying which
assumption fails. Claims must trace to committed experiment specifications and
recorded runs.

## Authorized fixed-window feasibility extension (decision 0002)

E10's registered single-intervention prerequisite is negative; its repeated-window
control passed confirmation. Following the required review and the user's
authorization, a new experiment may test the cumulative response to that frozen
feedback policy using the true pre-window state and its first perturbation.
This extends the initial scope, as E5 did for disks; it does not validate the
original single-impulse premise or establish hidden-state novelty. See
[decision 0002](decisions/0002-pixart-window-response.md). Preserve the staged
response, approximation and matched-cost gates. The new oracle study must use
fresh splits and separately registered metrics/selection before implementation.

## Independent student-baseline setup after E11

[Decision0003](decisions/0003-independent-student-baselines.md) permits fresh
plain/sensitivity-matched student baselines and teacher prompt controls after
E11's negative development outcome. This changes only when independent
baselines can be prepared; approximation and ours-equipped student transfer
still require a separately confirmed response pass. No E11 gate is weakened.

## Bounded exploratory student-state pilot (decision0004)

[Decision0004](decisions/0004-exploratory-student-response-pilot.md) authorizes a
separate one-GPU-hour engineering pilot despite unresolved E11 response gates.
It may train a new compact adapter on frozen fresh-student states. This changes
only that pilot's stage order; it does not mark E11 passed,open confirmation,
authorize bulk training or establish the contingent project hypotheses.

## Exploratory outcome-trained residual extension (decision0005)

The user-approved [decision0005](decisions/0005-outcome-trained-residual.md) permits E16 to train a scalar-anchored compact adapter through frozen student continuations with a teacher-attention placement proxy and reference consistency. It changes the exploratory loss,not teacher/student/evaluator weights or prior gates. E11/E14 remain negative;confirmation and test sets stay closed. Compare against matched MSE-only residual and scalar controls before claiming improvement.
