# Proposal Presentation Content: Guidance-Responsive Macro-Step Distillation

**Document purpose:** This is a detailed content source for a later slide deck.
It contains more explanation than should appear on slides. When building the
deck, extract short claims, diagrams, equations, and tables from this document
and move the supporting detail into speaker notes.

**Project status represented here:** Proposal and research plan are finalized.
The initial oracle-state experiment (E1) and its failure analysis (A1) are
complete. The structure-aware repair experiment (E2) is in progress as of
October 7, 2026. E2 has no result yet, so it must not be presented as evidence.

---

## One-Sentence Project Summary

The project asks whether a fast, few-step diffusion or flow model can learn the
*downstream effect* of guidance applied at an internal time that its large
sampling step skips, thereby improving controllability without paying the cost
of replaying the skipped teacher trajectory.

## Short Spoken Pitch

Diffusion and flow generators are controllable because we can alter their
states while they sample, but strong control often requires many model
evaluations. Distillation makes sampling fast by replacing several teacher
steps with one large student step. That creates a new problem: a guidance
intervention that would have occurred inside the skipped interval no longer has
a state at which it can be applied. This project learns the endpoint response
caused by that hidden intervention. It first tests whether the response is
predictable when the true internal teacher state is available, then asks
whether enough of the advantage remains when that state is approximated at
inference time. The final standard is better constraint satisfaction at matched
end-to-end latency without materially damaging validity, quality, or diversity.

---

# 1. Brief Overview

## 1.1 What Is the Objective of the Final Project?

The objective is to develop and evaluate a **guidance-responsive macro-step**
for a distilled diffusion or flow generator. A macro-step replaces a sequence
of smaller teacher steps. The proposed method augments that macro-step with a
compact response model that predicts how an intervention at a skipped internal
time would have changed the teacher's endpoint.

The desired final behavior is:

1. generate with only a few expensive model evaluations;
2. respond accurately to differentiable constraints that may not have been
   instantiated during training;
3. avoid explicitly executing the teacher steps inside each macro-step;
4. preserve valid outputs, visual quality, and coverage; and
5. improve the control-versus-cost tradeoff over existing alternatives at the
   same measured latency.

The research objective is deliberately conditional. A full few-step method is
worth building only if the internal guidance response is learnable under an
oracle state and remains useful under an inexpensive state approximation. A
clear negative result at either gate is also a valid outcome because it locates
the failed assumption.

## 1.2 What Problem Is Being Solved?

### The efficiency problem

Diffusion and continuous-time flow models often require many sequential neural
network evaluations. Guidance adds more work because it may require gradients,
conditional and unconditional predictions, reward evaluations, or repeated
updates along the trajectory. This makes controlled generation slow.

### The distillation problem

Few-step distillation compresses multiple teacher transitions into a small
number of large student transitions. It normally trains the student to match
the teacher's ordinary endpoint. Endpoint matching does not necessarily
preserve how the teacher would react to a perturbation introduced *during* the
skipped interval.

Suppose a student jumps directly from time `a` to time `b`, while the teacher
would visit an internal time `tau`:

```text
teacher:  x_a -----> x_tau -----> y
                       +delta ----> y_c

student:  x_a ------------------> y_hat
```

The unguided teacher endpoint is `y`. If an intervention `delta` is applied at
the hidden state `x_tau`, the guided endpoint becomes `y_c`. A large student
step has no explicit `x_tau`, so it cannot simply apply `delta` at the correct
location.

### The response-transport problem

The missing quantity is the propagated endpoint change

```text
r = y_c - y
  = T_{tau->b}(x_tau + delta) - T_{tau->b}(x_tau).
```

Applying `delta` directly at the endpoint assumes that the remaining dynamics
do nothing to it. Multiplying it by one scalar assumes that all perturbations
are transported in the same way. Both ignore the state-dependent and spatially
structured transformation performed by the teacher after time `tau`.

The project therefore solves two linked problems:

- **Response learning:** predict the structured endpoint effect `r`, rather
  than only the ordinary endpoint.
- **Hidden-state access:** obtain a useful approximation of `x_tau` without
  executing the skipped teacher steps.

### Why the problem matters

If ordinary distillation preserves samples but flattens or distorts local
responses, fast generators may become difficult to steer with new losses,
layouts, rewards, or inverse-problem constraints. A successful response model
would preserve a useful form of controllability while retaining the efficiency
of large sampling steps.

## 1.3 Expected Deliverables

### Core research deliverables

1. **A precise formulation of hidden-time guidance response.** Define the
   intervention, teacher continuation, endpoint response target, and inference
   constraint without assuming access to skipped states.
2. **A reproducible mechanistic benchmark.** Provide a deterministic
   positioned-disk task with fixed splits, differentiable centroid guidance,
   a compact rectified-flow teacher, and an independent geometry evaluator.
3. **An oracle-state response study.** Measure whether a learned response from
   the true internal state improves over identity and fitted-scalar response
   baselines.
4. **A validity-preserving response objective.** Test whether a structure-aware
   endpoint loss can retain response and control gains without corrupting the
   generated object.
5. **An approximate-state study, conditional on the oracle gate.** Replace the
   true hidden state with an inference-time approximation and quantify the loss
   relative to the oracle response model.
6. **A matched-cost few-step comparison, conditional on earlier success.**
   Compare the complete method with ordinary distillation, sensitivity
   matching, and an alternative allowed to spend the same latency on extra
   model evaluations.
7. **A robustness study and final report.** Evaluate fixed choices across
   unseen targets, seeds, intervention times, strengths, and eventually a
   held-out constraint family.

### Engineering and reproducibility deliverables

- versioned experiment specifications written before each run;
- deterministic dataset generation and fixed sample identifiers;
- training, evaluation, and report-generation commands;
- formal SCC job scripts with checkpoints and hardware/runtime records;
- JSON reports, figures, and small committed summaries;
- paired-seed comparisons and uncertainty reporting;
- a final presentation and written report that include negative and null
  results rather than only successful runs.

### Minimum defensible deliverable if a gate fails

If response learning or state approximation fails, the minimum final product is
a reproducible negative result that identifies the limiting assumption. For
example, the project may show that endpoint response MSE improves while
geometric validity collapses, or that hidden-state approximation error removes
the oracle advantage. This is preferable to claiming a complete fast-control
method without evidence.

---

# 2. Approach

## 2.1 Core Idea

Let `T_{s->t}` denote the teacher transition from time `s` to time `t`. For one
teacher interval `[a,b]`:

1. Start from `x_a` and run the teacher without intervention to obtain
   `y = T_{a->b}(x_a)`.
2. Recreate the same trajectory up to internal time `tau`.
3. Compute a differentiable guidance perturbation

   ```text
   delta = -lambda * grad_{x_tau} L_c(x0_hat(x_tau, tau)),
   ```

   where `L_c` is a constraint loss and `x0_hat` is the teacher's clean-image
   estimate.
4. Continue from `x_tau + delta` to obtain the guided endpoint
   `y_c = T_{tau->b}(x_tau + delta)`.
5. Use `r = y_c - y` as the response-learning target.

The response model learns

```text
r_hat = R_psi(state_information, delta, tau).
```

The corrected endpoint is

```text
y_hat_c = y_hat + r_hat,
```

where `y_hat` is the unguided endpoint predicted by the few-step student or,
during the oracle mechanics study, the teacher's unguided endpoint.

### Why predict a response instead of the full guided image?

Predicting the difference isolates the effect of guidance from the base
generation problem. The ordinary macro-step can specialize in accurate
unguided transport, while the response model specializes in how a perturbation
is transformed by the remaining dynamics. This separation also makes identity
and scalar baselines natural and interpretable.

### Staged de-risking strategy

The project separates three questions that would otherwise be confounded:

1. **Is the teacher's endpoint response predictable?** Use the true `x_tau`.
2. **Can prediction preserve semantic or geometric validity?** Add
   structure-aware supervision and selection.
3. **Can inference approximate the hidden state cheaply enough?** Replace
   `x_tau` only after the first two questions succeed.

Only then is the response mechanism attached to a complete few-step student
and evaluated against matched-cost alternatives.

## 2.2 Conceptual System Diagram

```mermaid
flowchart LR
    A[Macro-step input x_a] --> B[Unguided macro-step]
    B --> C[Unguided endpoint y_hat]
    A --> D[Cheap hidden-state estimator]
    D --> E[Approximate internal state x_tau_hat]
    E --> F[Differentiable constraint gradient]
    F --> G[Intervention delta]
    E --> H[Response model R_psi]
    G --> H
    H --> I[Predicted endpoint response r_hat]
    C --> J[Add response]
    I --> J
    J --> K[Controlled endpoint y_hat_c]
```

During the current oracle-stage experiments, `x_tau_hat` is replaced by the
true teacher state `x_tau`. That choice tests response learning without hiding
failure behind a state estimator.

## 2.3 Input and Output

| Component | Input | Output | Role |
|---|---|---|---|
| Teacher transition | State and time interval | Next state or endpoint | Defines the trajectory to compress |
| Constraint loss | Clean-image estimate and target constraint | Scalar loss | Expresses what the user wants |
| Guidance operation | Internal state, loss gradient, strength | Perturbation `delta` | Alters the trajectory at `tau` |
| Response target generator | Paired unguided/guided teacher continuations | `r = y_c - y` | Provides supervised response labels |
| Response model | Internal state or estimate, `delta`, and `tau` | Predicted endpoint response `r_hat` | Transports guidance through the skipped interval |
| Macro-step model | Boundary state, start time, end time | Unguided endpoint `y_hat` | Provides fast base generation |
| Final composition | `y_hat` and `r_hat` | Controlled endpoint `y_hat_c` | Produces the final guided sample |
| Independent evaluator | Generated image and requested target | Validity and control metrics | Prevents the training loss from defining success |

### Initial benchmark inputs and outputs

- **Input images:** `32 x 32` grayscale images containing one antialiased disk.
- **Data parameters:** disk center in `[0.25, 0.75]^2` and radius from 3 to 5
  pixels.
- **Constraint input:** a requested two-dimensional target center.
- **Model output:** a generated disk image, plus an explicit response tensor for
  response-model methods.
- **Evaluator output:** detected center, position error, disk intersection over
  union, radius, connected-component quality, valid/invalid status, and
  constraint-satisfaction status.

## 2.4 Current Structure-Aware Repair

The first oracle response model used raw response mean-squared error. It learned
a response closer to the oracle than the scalar baseline and improved
constraint satisfaction, but it damaged image validity. The registered repair
adds a soft Dice overlap term at the corrected endpoint:

```text
p = clamp(u + r_hat, 0, 1)
q = clamp(u + r,     0, 1)

L_dice = 1 - (2 * sum(p*q) + epsilon)
             / (sum(p^2) + sum(q^2) + epsilon)

L = MSE(r_hat, r) + lambda * L_dice.
```

Here `u` is the unguided endpoint. The Dice term is used because the diagnosed
failure is loss of disk overlap and structure, while MSE alone can reward
pixelwise averages that blur or deform a small object. The fixed candidate
weights are `lambda in {0, 0.01, 0.03, 0.1}`. Selection uses development data
only and requires improvement over the scalar in both response MSE and
constraint satisfaction while staying within two percentage points of scalar
validity.

This repair does not change the final scientific question. It tests whether the
response can be learned without sacrificing the object structure needed for
the response to be useful.

## 2.5 Evaluation of Success

### Datasets

#### Mechanistic dataset: positioned disks

The first benchmark is intentionally small and interpretable:

| Split | Size | Use |
|---|---:|---|
| Training | 10,000 | Teacher and response fitting according to each registered protocol |
| Validation | 1,000 | Fixed development and registered evaluation partitions |
| Test | 2,000 | Untouched until method and thresholds are frozen |

Each split is deterministically generated with distinct seeds and checked for
rendered-image overlap. Validation and test constraints use separate target
archives. E2 additionally uses a fresh 1,000-target confirmation archive after
development selection is frozen.

The disk task is appropriate for the first stage because position, validity,
radius, overlap, and fragmentation can be measured directly. It reveals
mechanisms that a single perceptual score could conceal. It is not sufficient
for a publication-scale claim about natural images.

#### Later-stage datasets

If the mechanistic gates succeed, the complete method should be evaluated on a
standard image benchmark and a realistic conditional task. The exact datasets
must be registered before those experiments. Candidate categories include:

- a conventional image benchmark for FID/KID and precision-recall comparison;
- layout or spatial-control prompts with unseen target parameters;
- an inverse problem or differentiable reward task; and
- a held-out constraint family to test whether the response model learns
  perturbation transport rather than memorizing one control rule.

No natural-image dataset should be named as finalized until its license,
preprocessing, compute requirement, and evaluator are registered.

### Primary metrics and why they were chosen

| Metric | What it answers | Why it is needed |
|---|---|---|
| **Constraint satisfaction rate (CSR)** | Did the generated sample meet the requested constraint? | This is the main task outcome. A low pixel error is irrelevant if the requested control is not achieved. |
| **Response MSE to the oracle** | Did the model reproduce the teacher's propagated endpoint change? | Directly tests the response-learning hypothesis and supports mechanistic diagnosis. |
| **Valid-image rate** | Did control preserve a recognizable sample from the intended data family? | Prevents apparent control gains caused by malformed, missing, fragmented, or collapsed objects. |
| **End-to-end latency / NFE** | Was the control improvement obtained at comparable cost? | The final claim is about the control-cost frontier, so quality without matched cost is insufficient. |

### Supporting metrics

- valid-image position error;
- disk IoU, radius, and main-component fraction;
- paired validity transitions between methods;
- mean and standard deviation across fixed seeds;
- per-seed 95% Wilson intervals for CSR;
- FID or KID for distributional image quality at larger scale;
- generative precision and recall for fidelity and coverage; and
- measured memory, gradient, state-estimation, correction, and decoding costs.

### Why these metrics instead of common alternatives alone?

#### Why CSR instead of only MSE?

MSE measures numerical imitation of the teacher response, but it does not say
whether the final output satisfies the constraint. Small errors can occur in
task-critical pixels, and a lower average error can coexist with worse control.
CSR measures the behavior the method is intended to improve.

#### Why MSE in addition to CSR?

CSR is thresholded and can hide how the mechanism behaves near the boundary.
Response MSE indicates whether the model actually learned teacher transport or
found a benchmark-specific shortcut. The combination separates mechanism from
task outcome.

#### Why validity instead of counting every target hit as success?

A model could increase apparent target hits by producing fragments, diffuse
blobs, or collapsed outputs near the requested location. Validity makes the
control metric conditional on retaining the intended object structure; missing
or invalid objects count as failures.

#### Why not use FID alone?

FID is an aggregate distribution metric. It does not directly measure whether
an individual sample follows its assigned constraint, and it can obscure mode
loss or pairing-specific failures. FID/KID becomes useful at natural-image
scale, but it must be paired with CSR, precision-recall, and cost.

#### Why report latency as well as number of function evaluations?

One function evaluation may include different networks, resolutions,
gradients, or reward computations. NFE is easy to interpret, while measured
end-to-end latency captures the actual cost of state estimation, guidance,
response correction, and decoding. Both are needed for a fair fast-generation
claim.

### Baselines and variations

| Alternative | Question answered |
|---|---|
| Unguided endpoint | How much control exists without intervention? |
| Identity response `r_hat = delta` | Is post-hoc application of the raw perturbation sufficient? |
| Fitted scalar `r_hat = alpha*delta` | Is a single global amplification or attenuation sufficient? |
| Oracle guided teacher | What control is achievable when the true internal state and skipped continuation are executed? |
| Ordinary few-step distillation | Does response learning add value beyond endpoint distillation? |
| MSE-only learned response | Does structural supervision repair validity beyond ordinary regression? |
| True internal state vs. approximate state | How much performance is lost because the skipped state must be estimated? |
| Sensitivity/Jacobian matching at an existing student state | Is hidden-time response learning distinct from preserving local input sensitivity? |
| Extra-evaluation guidance baseline | Would spending the same latency on another model/flow-map evaluation work better? |
| Loss-weight and intervention-time ablations | Which benefit comes from structure awareness, and how dependent is it on timing? |

### Registered success gates

#### Oracle response gate

The learned response must simultaneously:

1. have lower aggregate response MSE than the fitted scalar;
2. have higher mean CSR than the fitted scalar; and
3. retain valid-image rate within `0.02` of the fitted scalar.

Passing only one or two conditions is not sufficient. This prevents declaring
success from better numerical fit or better control when the samples become
substantially less valid.

#### Complete-method gate

The final method must improve CSR relative to relevant few-step baselines at
matched end-to-end latency while preserving quality and coverage. It must also
retain an advantage on unseen constraint parameters, intervention settings,
and at least one held-out constraint family. Exact final thresholds will be
registered before the final test split is accessed.

## 2.6 Experimental Controls and Reproducibility

- Fix train, development, confirmation, and final test partitions before use.
- Pair methods with identical initial noise so comparisons reflect the method,
  not easier random samples.
- Fit scalar baselines only on training response pairs.
- Select models on development data and evaluate confirmation once.
- Keep final test archives untouched until all choices are frozen.
- Record Git commit and dirty state, resolved configuration, random seeds,
  dataset and checkpoint hashes, library versions, GPU, scheduler job ID, and
  timestamps.
- Report all formal runs, including failures and null results.
- Save atomic recovery checkpoints for long jobs without changing the
  registered scientific protocol.

---

# 3. Literature Position

## 3.1 Works Related to the Problem

### Fast diffusion and flow sampling

[Progressive Distillation for Fast Sampling of Diffusion Models](https://openreview.net/pdf?id=TIdIXIpzhoI)
(Salimans and Ho, ICLR 2022) repeatedly halves the number of deterministic
sampling steps while retaining sample quality. [Consistency Models](https://proceedings.mlr.press/v202/song23a.html)
(Song et al., ICML 2023) learns mappings that support one-step generation and
multistep refinement. [Flow Straight and Fast](https://openreview.net/pdf?id=XVjTT1nw5z)
(Liu, Gong, and Liu, ICLR 2023) learns rectified flows with straighter transport
paths that can be integrated efficiently.

These works establish the fast-generation setting. They primarily optimize
ordinary sample transport or endpoint fidelity. This project asks whether the
compressed model also preserves the teacher's *reaction to an intervention
inside a skipped interval*.

### Distillation of guided behavior

[On Distillation of Guided Diffusion Models](https://openaccess.thecvf.com/content/CVPR2023/html/Meng_On_Distillation_of_Guided_Diffusion_Models_CVPR_2023_paper.html)
(Meng et al., CVPR 2023) distills classifier-free guided predictions and then
progressively reduces sampling steps. It demonstrates that a family of
guidance strengths can be compressed into fast models.

This project targets a different guidance setting. The constraint intervention
is computed from a differentiable loss at a particular hidden time, may be
instantiated after training, and occurs inside a macro-step that the student
does not execute. The object to learn is the causal endpoint difference
created by that intervention, rather than a fixed combination of conditional
and unconditional model predictions at retained states.

## 3.2 Works Related to the Approach

### Learning flow maps

[How to Build a Consistency Model: Learning Flow Maps via Self-Distillation](https://arxiv.org/abs/2505.18825)
(Boffi, Albergo, and Vanden-Eijnden, NeurIPS 2025) gives a systematic framework
for directly learning finite-time flow maps. It provides the natural
mathematical representation for a macro-step: a map from a supplied state and
start time to a later state.

The present project does not claim flow maps themselves as novel. It augments a
macro-step with a learned map from a *hidden-time intervention* to its endpoint
effect. The practical challenge is that the intervention state is not supplied
at inference and must be estimated without replaying the interval.

### Preserving local sensitivity under distillation

[Restoring Initial Noise Sensitivity in Text-to-Image Distillation via Geometric Alignment](https://arxiv.org/abs/2606.01651)
(Huang et al., 2026 preprint) argues that pointwise output matching can flatten
the input-output geometry of distilled generators. Its Geometry-Aware
Distillation matches Jacobian-vector responses to preserve sensitivity to
initial-noise perturbations.

This is close to the response-matching motivation and limits the novelty that
can be claimed. The proposed distinction is where the perturbation occurs. GAD
matches sensitivity with respect to an input or existing model state. This
project studies a perturbation introduced at an internal state that a
macro-step never computes, followed by a nontrivial teacher continuation.
Demonstrating that timing and hidden-state approximation matter is necessary
for the distinction to hold.

### Guidance through flow maps

[How to Guide Your Flow: Few-Step Alignment via Flow Map Reward Guidance](https://arxiv.org/abs/2604.27147)
(Huang et al., 2026 preprint) formulates reward guidance as deterministic
optimal control and uses flow maps to guide a trajectory with few function
evaluations. It is a direct practical competitor because it may obtain strong
control by evaluating and differentiating an existing flow map rather than
learning a separate response correction.

This project must therefore compare at matched latency. A response model is
useful only if predicting the hidden intervention's endpoint effect gives a
better control-quality-cost point than spending the same budget on an
additional flow-map or guidance evaluation.

## 3.3 The Two to Three Most Related Works

### 1. Meng et al., *On Distillation of Guided Diffusion Models* — CVPR 2023

**Shared ground:** Both projects seek few-step generation that retains guided
behavior.

**Difference:** Meng et al. distill classifier-free guidance already defined in
the teacher prediction and train over guidance strengths. This project focuses
on a new differentiable constraint perturbation injected at an uncomputed
internal time and predicts its propagated endpoint response.

**Required evidence for differentiation:** Show generalization to unseen
constraint parameters or families and demonstrate that simply distilling
guided endpoints does not solve the hidden-time intervention problem.

### 2. Huang et al., *Restoring Initial Noise Sensitivity via Geometric Alignment* — 2026 preprint

**Shared ground:** Both argue that pointwise output matching can fail to
preserve how a generator responds to perturbations, and both learn a response
or derivative-like property.

**Difference:** GAD aligns Jacobian-vector sensitivity with respect to initial
noise or an existing input state. This project transports an explicit
intervention applied after part of the teacher trajectory, at a state absent
from the student's macro-step.

**Required evidence for differentiation:** Compare with GAD-style sensitivity
matching at the student boundary and isolate the effect of intervention timing
and hidden-state estimation.

### 3. Huang et al., *How to Guide Your Flow* — 2026 preprint

**Shared ground:** Both use finite-time flow behavior to obtain controllable
generation with very few evaluations.

**Difference:** Flow Map Reward Guidance computes guidance through a flow map
at inference and is training-free with respect to the reward. This project
learns a compact correction for the endpoint effect of an internal
intervention, aiming to avoid extra integration or flow-map evaluations.

**Required evidence for differentiation:** Measure the full inference path and
beat or complement flow-map guidance under the same latency, including gradient
and state-estimation costs.

## 3.4 Concise Literature Positioning Statement

The project sits at the intersection of few-step generative distillation,
guidance, flow-map learning, and sensitivity preservation. Existing work shows
that ordinary and classifier-free guided generation can be distilled, that
finite-time flow maps can be learned, that distillation can damage local
sensitivity, and that flow maps can support few-evaluation reward guidance. The
candidate contribution is narrower: **learn the endpoint response to a
constraint intervention introduced at a hidden time inside a skipped
macro-step, then recover that response from an inexpensive approximation of the
hidden state.** The novelty is unresolved until matched comparisons show that
this hidden-time setting creates a distinct and practically useful problem.

## 3.5 Claims to Avoid in the Presentation

- Do not claim to be the first method to distill guidance.
- Do not claim to be the first method to learn finite-time flow maps.
- Do not claim that response or Jacobian matching is new in general.
- Do not call the positioned-disk benchmark evidence of natural-image impact.
- Do not call E1 successful: it improved MSE and CSR but failed its registered
  validity gate.
- Do not present E2 as successful until its confirmation report exists.

---

# 4. Timeline and Milestones

The project uses evidence gates rather than assuming every later stage will be
run. Dates for later work should be aligned with the course deadline; the table
below is a six-phase working schedule that can be mapped to calendar weeks.

| Phase | Milestone | Deliverable and decision | Status |
|---|---|---|---|
| 1 | Problem formulation and infrastructure | Final proposal, research plan, deterministic benchmark, teacher, evaluator, reproducibility rules | **Complete** |
| 2 | E1: oracle-state response | MSE response model; compare identity, scalar, learned, and oracle methods; apply three-part gate | **Complete; gate failed on validity** |
| 3 | A1 and E2: diagnose and repair validity | Identify failure mechanism; test fixed structure-aware loss grid on untouched confirmation targets | **A1 complete; E2 in progress** |
| 4 | E3: approximate internal state | Freeze the response model, replace true `x_tau`, and quantify degradation versus oracle state | **Blocked until E2 passes** |
| 5 | E4: complete matched-cost method | Integrate with a few-step student; compare ordinary distillation, boundary sensitivity matching, and extra-evaluation guidance at measured latency | **Planned and gated** |
| 6 | E5 and final communication | Robustness across targets/times/strengths/families, frozen final test, ablations, report, and presentation | **Planned and gated** |

## Proposed Week-by-Week Presentation Timeline

### Week 1 — Foundation

- finalize the research question and novelty boundary;
- implement deterministic data, teacher, guidance, and evaluator;
- register the oracle-state protocol.

**Exit criterion:** reproducible benchmark and pre-run experiment specification.

### Week 2 — Oracle response and diagnosis

- train the oracle-state response model;
- compare against identity and scalar responses;
- run paired evaluation across fixed seeds;
- diagnose any failed gate before changing the method.

**Observed outcome:** response MSE and CSR improved, but validity fell more than
allowed. Low disk IoU explained 326 of 367 scalar-valid/learned-invalid cases.

### Week 3 — Structure-aware repair

- train the fixed soft-Dice weight grid;
- select only among development-eligible checkpoints;
- run the fresh confirmation once if an eligible checkpoint exists;
- report failure if no candidate qualifies.

**Exit criterion:** lower MSE and higher CSR than scalar, validity within 0.02
of scalar, and validity above the frozen E1 model.

### Week 4 — Hidden-state approximation

- specify the state estimator before running E3;
- freeze the response model that passed E2;
- compare true-state and approximate-state responses;
- measure estimator cost and error propagation.

**Exit criterion:** retain a pre-registered useful fraction of the oracle
advantage at low inference cost. The threshold must be specified before E3.

### Week 5 — Complete few-step method and matched-cost evaluation

- combine the base macro-step, state estimator, constraint gradient, and
  response model;
- measure all inference components;
- compare with ordinary distillation, sensitivity matching, and an
  extra-evaluation guidance baseline.

**Exit criterion:** improve the control-quality frontier at comparable total
latency.

### Week 6 — Robustness, final test, and communication

- freeze method, thresholds, and evaluators;
- vary unseen targets, times, strengths, and constraint families;
- access the final test split once;
- generate tables and figures from run artifacts;
- write the final report and prepare the presentation.

**Exit criterion:** every claim links to a registered run, table, or figure;
limitations and negative results are explicit.

## Risk-Adjusted Milestones

| Risk | Consequence | Planned response |
|---|---|---|
| No E2 candidate meets validity gate | Approximate-state work remains unjustified | Report the negative result and analyze response parameterization or adaptive step splitting |
| Approximate state removes oracle gain | Full method cannot avoid skipped computation | Quantify error sensitivity; consider calibrated or error-aware response transport |
| Extra evaluation wins at matched latency | Learned correction has no practical cost advantage | Reframe around adaptive step splitting or identify regimes where response prediction is cheaper |
| Disk gains do not transfer | Mechanism is benchmark-specific | Limit claims and test a held-out constraint family before scaling further |
| Quality improves while diversity drops | Control is achieved through collapse | Use precision-recall and paired qualitative analysis in addition to FID/KID |

---

# 5. Optional Preliminary-Progress Section

This material is useful if the proposal presentation allows a progress update.
It should be omitted if the assignment requires a proposal with no results.

## E1 Result

Across the registered evaluation seeds, the learned oracle-state response
compared with the fitted scalar achieved:

| Metric | Scalar | Learned response | Desired direction | Gate outcome |
|---|---:|---:|---|---|
| Response MSE | 0.015315 | 0.005005 | Lower | Pass |
| Constraint satisfaction rate | 0.02250 | 0.03292 | Higher | Pass |
| Valid-image rate | 0.84833 | 0.72958 | No more than 0.02 lower | **Fail** |

The result supports the claim that endpoint response contains learnable
structure beyond a scalar, but it does not support the full oracle-state
hypothesis because the correction damages validity.

## A1 Diagnosis

Among 367 cases where the scalar output was valid and the learned output was
invalid, 326 cases (88.83%) failed the disk-IoU threshold. This made low overlap
the sole pre-registered dominant failure mechanism. The diagnosis motivated a
structure-aware endpoint objective rather than immediate progression to hidden
state approximation.

## E2 Status

E2 tests a fixed set of soft-Dice weights under a fresh confirmation protocol.
The experiment is still running. No E2 result should appear in the deck until
the training and confirmation reports are complete.

---

# 6. Recommended Slide Extraction

This is one possible 13-slide structure. Each slide should carry one main
message; use speaker notes for most of the detail above.

1. **Title and one-sentence thesis** — fast generation loses the opportunity to
   intervene inside skipped intervals.
2. **Motivation** — controllability is useful, iterative guidance is expensive,
   and few-step students remove internal states.
3. **Problem diagram** — teacher visits `x_tau`; student jumps over it.
4. **Research question and hypotheses** — can the endpoint response be learned,
   and can it later be recovered from an approximate state?
5. **Core method** — paired teacher continuations and response target
   `r = y_c - y`.
6. **Inference pipeline** — macro-step, state estimate, constraint gradient,
   response correction.
7. **Inputs and outputs** — compact table showing each component.
8. **Dataset and experimental controls** — positioned disks, fixed splits,
   paired noise, untouched test.
9. **Metrics and success gate** — CSR, response MSE, validity, latency; all
   required rather than cherry-picked.
10. **Baselines and ablations** — identity, scalar, oracle, ordinary
    distillation, sensitivity matching, extra evaluation.
11. **Literature position** — guided distillation, GAD, FMRG, and the hidden-time
    distinction.
12. **Timeline and gated milestones** — E1 through E5 with stop/go decisions.
13. **Expected contribution and risks** — either a better matched-cost frontier
    or a precise negative result about response transport/state approximation.

If a progress slide is appropriate, insert it after evaluation and use the E1
table plus one sentence on the A1 diagnosis. Label E2 as in progress.

---

# 7. Reference List for the Presentation

1. Tim Salimans and Jonathan Ho. [Progressive Distillation for Fast Sampling of
   Diffusion Models](https://openreview.net/pdf?id=TIdIXIpzhoI). ICLR 2022.
2. Chenlin Meng et al. [On Distillation of Guided Diffusion
   Models](https://openaccess.thecvf.com/content/CVPR2023/html/Meng_On_Distillation_of_Guided_Diffusion_Models_CVPR_2023_paper.html).
   CVPR 2023.
3. Yang Song et al. [Consistency
   Models](https://proceedings.mlr.press/v202/song23a.html). ICML 2023.
4. Xingchao Liu, Chengyue Gong, and Qiang Liu. [Flow Straight and Fast: Learning
   to Generate and Transfer Data with Rectified
   Flow](https://openreview.net/pdf?id=XVjTT1nw5z). ICLR 2023.
5. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. [How to Build
   a Consistency Model: Learning Flow Maps via
   Self-Distillation](https://arxiv.org/abs/2505.18825). NeurIPS 2025.
6. Huayang Huang et al. [Restoring Initial Noise Sensitivity in Text-to-Image
   Distillation via Geometric Alignment](https://arxiv.org/abs/2606.01651).
   arXiv preprint, 2026.
7. Jerry Y. Huang et al. [How to Guide Your Flow: Few-Step Alignment via Flow
   Map Reward Guidance](https://arxiv.org/abs/2604.27147). arXiv preprint, 2026.

