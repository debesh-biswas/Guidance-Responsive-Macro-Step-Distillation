# Guidance-Responsive Macro-Step Distillation

Detailed presentation source, updated through E7 on 2026-10-14.

This document is the narrative source for the proposal/progress presentation.
The finalized [proposal](../PROPOSAL.md) remains the source of truth for the
research objective. Registered protocols and completed evidence are linked
throughout. Numerical result tables are generated in [RESULTS.md](RESULTS.md);
slide structure is in [SLIDE_OUTLINE.md](SLIDE_OUTLINE.md).

**Current position:** learning an oracle-state response works under E5's fixed
guidance-window policy and relative-quality criterion on disks. It has not
established absolute quality, hidden-state approximation, a complete few-step
student, or a matched-latency advantage. MNIST teacher quality remains below its
registered gate after E7. Experiment work is paused while this presentation is
prepared.

## 1. Project overview

### Objective

The final project asks whether a fast generative model can preserve the effect
of guidance introduced inside a sampling interval that it skips. A conventional
teacher takes many small steps. A distilled student replaces several of those
steps with one macro-step. The desired intervention may belong at an internal
teacher time that the student never explicitly visits.

Our objective is to learn the resulting endpoint change and eventually use an
inexpensive internal-state estimate to apply that change without replaying the
skipped trajectory. The practical goal is better constraint satisfaction at
matched end-to-end inference cost while retaining quality and diversity. That
practical goal remains a hypothesis rather than a demonstrated result.

### Problem being solved

Matching unguided endpoints does not explicitly supervise how an endpoint
changes after an internal intervention. A correction applied directly to the
output ignores its transport through the remaining generative dynamics. A
single fitted scalar can adjust magnitude but cannot represent a general
state-dependent spatial transformation.

For example, a target disk position defines a centroid loss. A perturbation
that moves an intermediate noisy state toward that target is transformed by
the remaining teacher steps. Adding the original perturbation directly to the
final disk can distort its shape even if its centroid moves in the right
direction. The digit version replaces centroid control with target-class
guidance, but introduces a harder quality-evaluation problem.

This is a causal paired experiment: the same initial noise and continuation
are used with and without the intervention. Their difference isolates the
effect of the intervention rather than unrelated sampling randomness.

### Expected deliverables

| Deliverable | Current state | Completion criterion |
|---|---|---|
| Reproducible data, teacher and evaluation pipeline | Implemented for disks and MNIST | Fixed splits, independent evaluation, input/model hashes and run records |
| Oracle-state response model and baselines | Disk experiments completed | Report all preregistered decisions, including E1/E2 failures and E5 success |
| Failure analyses and teacher calibration | A1/A3/A4/A5 and E3/E4/E6/E7 completed | Explain observed failure components without overstating their causes |
| Internal-state approximation | Deferred | Separately registered comparison against the frozen oracle-state reference |
| Full few-step method and matched-cost comparisons | Pending | Count every forward/backward operation and measure total latency |
| Presentation and final report | This branch | Clear question, approach, evidence, limits, related work and milestones |

A well-supported negative result is an acceptable research outcome. The report
should identify which assumption failed instead of lowering its criterion
after inspecting results.

## 2. Approach

### Core idea and notation

Let `a` and `b` be the macro-step boundaries. Let `x_tau` be the teacher state
at internal time `tau`, and let `T_tau->b` denote the remaining teacher
continuation. For an intervention `delta`, define:

```text
y   = T_tau->b(x_tau)
y_c = T_tau->b(x_tau + delta)
r*  = y_c - y

r_hat = R_theta(x_tau, delta, tau)
y_hat = y + r_hat
```

Training first supplies the true internal state. This isolates whether the
response itself is learnable. Using the true state requires teacher work;
therefore this stage is not a claim of accelerated inference.

The later approximation stage would replace `x_tau` with an estimate obtained
from information available to the student. It must quantify the degradation
relative to the oracle-state model and include the estimator's cost. A final
student would combine a macro-step endpoint prediction with response
correction. Neither later component has been established by the current runs.

```mermaid
flowchart LR
    N[Paired initial noise] --> T[Teacher trajectory]
    T --> X[True internal state]
    X --> U[Unguided continuation]
    X --> G[Intervention and guided continuation]
    U --> D[Endpoint difference target]
    G --> D
    X --> R[Response learner]
    D --> R
    R --> E[Independent quality and control evaluation]
```

### Important change in scope: E1 versus E5

E1 targets one perturbation at one internal time. E5 targets the endpoint
effect of a fixed multi-intervention guidance policy over a hidden window.
The E5 learner receives the true starting state and first impulse; it does not
receive future guided states or gradients. Its target includes the effect of
the full registered window.

Consequently, E5 is evidence that this fixed-policy response can be learned.
It does not establish arbitrary impulse transport, arbitrary guidance windows,
new constraint families, or intervention-time generalization. Its positive
result does not retrospectively change E1 or E2.

### Inputs and outputs

| Component | Input | Output |
|---|---|---|
| Teacher | Gaussian noise, time and current state | Velocity or predicted noise; iterative continuation |
| Guidance | Internal state, differentiable objective and target | Internal-state perturbation |
| Response learner | True internal state, perturbation and time | Predicted endpoint response tensor |
| Corrected generator | Unguided endpoint and predicted response | Corrected image |
| Disk evaluator | Corrected image and target position | Geometric validity, CSR and position error |
| MNIST evaluator | Generated image and target class | Class outcome, confidence and distribution-quality proxies |

The response model is a compact time-conditioned convolutional U-Net. The
initial disk setup uses a two-channel state/perturbation input and a one-channel
response output. Model specifications and losses are frozen separately for
each experiment rather than selected on its confirmation cohort.

### Teacher model: why rectified flow, and where diffusion fits

The initial disk teacher is a pixel-space rectified-flow U-Net. It learns a
velocity field and generates an image by integrating from Gaussian noise with
a deterministic sampler. It is not a VQ-VAE: no encoder/decoder codebook or
discrete latent representation is involved.

Rectified flow provides a simple continuous trajectory with an explicit state
and internal time. Deterministic continuation makes the paired endpoint target
easy to interpret and inexpensive enough for controlled experiments. This
choice simplifies the initial study; it does not establish that flow is a
better model family.

We now also use diffusion. E6 and E7 compare the rectified-flow teacher with a
pixel-space DDPM noise-prediction teacher using deterministic DDIM sampling.
The response question applies to either family. For a stochastic sampler,
guided and unguided continuations must share all subsequent random draws to
avoid contaminating the response target with unrelated noise.

See [the research-plan model rationale](../RESEARCH_PLAN.md). Transfer to a
different dataset requires fresh objective, sampler and quality calibration;
disk-specific strengths and geometry thresholds are not transferable.

## 3. Evaluation of success

### Datasets and splits

**Positioned disks:** a reproducible synthetic grayscale benchmark provides a
known object geometry and target center. Fixed training, development and
registered evaluation partitions support paired response comparisons. The
geometry evaluator can distinguish valid disks from images that merely move
their centroid. Disk tests remain reserved; later experiments register fresh
confirmation cohorts rather than repeatedly tuning on an old cohort.

**MNIST:** only the official training resources were prepared. Their fixed
training-derived partitions are 50,000 training, 5,000 development and 5,000
real confirmation images. Guidance and evaluation classifiers use disjoint
25,000-image training subsets; each teacher uses all 50,000 training images.
These are registered protocol counts from the [E6 spec](../../experiments/E6-mnist-teacher-calibration/spec.md).
The prepared MNIST confirmation archive remains unopened through E7
because no teacher family passed development selection. The official MNIST
test set and disk test archives remain untouched.

**CIFAR-10:** a later optional transfer target, not an existing completed
experiment. It needs its own model, data provenance, guidance task, evaluation
features and preregistered budget. It should not appear in the slides as an
achieved result or a guaranteed final deliverable.

Exact counts, seeds, hashes and thresholds belong to the linked experiment
specifications; [RESULTS.md](RESULTS.md) preserves their generated evidence.

### Metrics, and why each is needed

| Metric | What it answers | Why it cannot stand alone |
|---|---|---|
| Response MSE | Did the model reproduce the paired teacher endpoint difference? | Pixel similarity does not guarantee useful control or valid geometry |
| Constraint satisfaction rate (CSR) | Did a generated sample satisfy the requested constraint? | A malformed object can have the desired centroid or class prediction |
| Disk valid-image rate | Did the result preserve the registered object geometry? | Valid objects may still miss their requested positions |
| Position error among valid images | How accurately are valid objects positioned? | Conditional evaluation omits invalid samples and can appear favorable despite failures |
| MNIST quality proxy | Does an image jointly pass finiteness, independent confidence and pixel-manifold membership? | The conjunction is not a perceptual validity oracle |
| Pixel precision/recall and class coverage | Does generation remain near and cover the reference distribution? | A proxy feature space can miss semantic or perceptual defects |
| Total latency and operation counts | Is the complete method efficient under the same budget? | Forward counts omit gradient, estimator, batching and implementation costs |

MNIST CSR requires the requested class together with the quality proxy. Bare
classifier accuracy or high classifier confidence would let recognizable but
poor samples count as successes. Disk validity and MNIST quality are distinct
definitions; their percentages cannot be compared as though they measured
the same event.

FID alone would not answer whether an individual sample satisfies its target
or whether the internal response is accurate. It is not the primary metric
for this small controlled stage. A later image-scale study must preregister
appropriate distribution/perceptual measures and enough samples rather than
retrofitting a convenient score after observing failures.

### Baselines and ablations

The current disk comparisons include unguided generation, identity response,
a scalar fitted on allowed training pairs, learned response, and the oracle
teacher continuation. These separate the value of any correction from the
value of learning a state-dependent correction.

Registered variations include structure-aware loss (E2), intervention-strength
and timing calibration (E3), guidance-window/headroom comparisons (E4), and
fixed-window response learning (E5). MNIST compares RF and DDPM/DDIM teachers
(E6) and exact training-duration snapshots (E7).

Future comparisons must include ordinary few-step distillation, sensitivity
matching at an existing student state, an extra-evaluation guidance baseline,
and true-state versus estimated-state response under measured matched latency.
These comparisons are still required before a novelty or speedup claim.

### Decision rules and uncertainty

The original oracle-state response gate requires lower response MSE than the
scalar baseline, higher CSR, and validity within the registered scalar margin.
The margin is two percentage points, not a two-percent relative change.
All conditions must pass. E5 passes this relative rule, but the scalar's
absolute validity is weak; passing does not establish a strong absolute-quality
generator.

MNIST teacher calibration adds an absolute quality floor, class coverage,
guided control gain and quality retention. E7 keeps these fixed while testing
duration. Failed unguided snapshots skip guidance and confirmation according
to a prospective rule; this is not selective omission of inconvenient results.

The fixed MNIST rules require unguided mean quality at least 0.80, every
unguided predicted-class fraction at least 0.01, guided CSR at least 0.10 above
matching unguided CSR, guided quality at least 0.80 and no more than 0.02 below
matching unguided quality. The classifier development-accuracy prerequisite
is 0.98. E7 additionally requires longer-duration unguided quality to exceed
its fresh epoch-20 control. These are protocol thresholds, not measured results;
see the [E6](../../experiments/E6-mnist-teacher-calibration/spec.md) and
[E7](../../experiments/E7-mnist-longer-training/spec.md) specifications.

Paired noise supports fair within-run comparisons. Report mean and population
standard deviation over registered generation seeds, with per-seed intervals
where produced. These seeds are not independent teacher-training replications.
Current pass/fail bars are engineering decision rules, not significance tests.

## 4. Completed evidence and interpretation

Use [RESULTS.md](RESULTS.md) for the exact generated tables and run references.
The following descriptions summarize the decisions rather than replacing
those records.

### Foundation and first response experiments

The foundation provides deterministic disk generation, a trained flow teacher,
differentiable centroid guidance, an independent geometry evaluator, formal
run provenance and baseline comparisons. E1 improved response error and CSR
relative to scalar correction but failed validity retention. A1 identified
low disk overlap as the dominant saved geometric failure component. E2 added
structure awareness and improved validity over the frozen E1 model, but still
failed its registered scalar-relative margin.

The lesson is that a better response tensor loss can coexist with invalid
output geometry. Low disk overlap is an observed rejection component; it does
not by itself prove a particular optimization or architecture cause.

### Teacher headroom and E5

E3 showed that calibrated teacher intervention could pass its own registered
confirmation rule. E4 established useful teacher control for the longer
hidden-guidance window. This justified E5's separately registered policy target.

E5 passed its response-MSE, CSR and scalar-relative validity conditions on
fresh confirmation. It is the strongest positive result in the project so far.
However, its learned output quality is substantially below the oracle and
unguided teacher. A4's saved-output diagnosis again identifies disk overlap
as the dominant failure flag among invalid learned samples.

The presentation should say: **a fixed-window oracle-state response is
learnable under the registered relative gate, with substantial remaining
geometry failures.** It should not say the full distilled generator is solved.

### MNIST transition, E6 and A5

MNIST replaces simple geometric objects with recognizable handwritten digits.
E6's guidance and evaluation classifiers cleared their accuracy checks, but
the teachers and guided outputs did not clear the independent quality gate.
Increasing target-class pressure cannot substitute for a usable base teacher.

A5 audited existing E6 outputs and real development-image pixel membership
without new model calls. Its conservative real joint-quality lower bound meets
the gate, supporting a teacher-quality study rather than an immediate lowering
of the threshold. Real confidence was not saved; the bound is not a directly
measured joint-confidence rate and does not prove the proxy is perfect.

### E7: does longer training fix the teacher?

E7 compared exact EMA snapshots along the same continuous training history for
each family. Both families improve their quality proxies as duration increases,
but every snapshot remains below the frozen quality floor. No guidance grid
or confirmation evaluation was triggered, and no MNIST response was trained.

This is evidence that duration matters in the tested range, and that increasing
epochs alone to the registered endpoint did not solve the teacher handoff.
It does not identify architecture, objective, sampler or optimization as the
cause. It also does not show that arbitrarily longer training would succeed.
Checkpoints and raw outputs are saved for a future bounded diagnosis.

### Claims we can defend

| Supported claim | Limit that should accompany it |
|---|---|
| Response MSE can improve while validity worsens | E1/E2 show this under their registered disk settings |
| A longer teacher guidance policy provides control headroom | E4 concerns the teacher, not an accelerated student |
| E5's fixed-policy oracle response passes its relative gate | Absolute quality, estimated-state use and speedup remain unresolved |
| Longer MNIST training improves measured quality | E7 still fails; no family is eligible for response training |
| Evaluation separates control from quality | MNIST measures proxies, not definitive perceptual validity |

## 5. Literature position

The candidate contribution is the endpoint response to intervention at an
uncomputed internal time, combined eventually with inexpensive internal-state
estimation. Learning guidance, flow maps or sensitivity in general is already
covered by prior work. The proposed distinctions below are interpretations to
be tested; the current experiments do not prove novelty.

### Three closest works for the main literature slide

| Work | Relevant problem/approach | Proposed distinction and required evidence |
|---|---|---|
| Meng et al., *On Distillation of Guided Diffusion Models*, CVPR 2023 | Distills classifier-free guided behavior and reduces sampling steps | We target an explicit internal intervention response; demonstrate transfer beyond a fixed distilled guidance family |
| Huang et al., *Restoring Initial Noise Sensitivity in Text-to-Image Distillation via Geometric Alignment* | Matches input-noise Jacobian-vector sensitivity; author arXiv record lists ICML 2026 | Matching responses alone is overlapping; show that hidden-time intervention and estimation require more than sensitivity at an available state |
| Huang et al., *How to Guide Your Flow: Few-Step Alignment via Flow Map Reward Guidance* | Training-free reward guidance using flow maps and deterministic control; arXiv preprint | Compare against direct flow-map guidance or another evaluation at equal total latency; no advantage is established yet |

The source for the guided-distillation description is
[Meng et al.](https://arxiv.org/abs/2210.03142). Sources for the sensitivity and
flow-map-guidance descriptions are
[GAD](https://arxiv.org/abs/2606.01651) and
[FMRG](https://arxiv.org/abs/2604.27147). The GAD venue label comes from its
author-supplied arXiv comment; do not invent a proceedings citation. FMRG's
opened arXiv record supplies no conference venue.

### Related works on the representation and acceleration approach

Song et al.'s [*Consistency Models*, ICML 2023](https://proceedings.mlr.press/v202/song23a.html)
provides a central fast-generation reference. Boffi, Albergo and Vanden-Eijnden's
[*How to build a consistency model: Learning flow maps via self-distillation*,
NeurIPS 2025](https://arxiv.org/abs/2505.18825) frames accelerated generation
through learned solution maps.

Our proposed response can be viewed as augmenting such a map with information
about an intervention introduced after its starting boundary. A direct map
from a supplied state does not itself settle how to construct the unavailable
internal state or how much extra inference work is justified. This is our
research interpretation, not a claim that these papers rule out an extension.

### How the project differs, and what remains unresolved

The project emphasizes paired causal continuation targets, the timing of an
intervention inside a skipped interval, explicit separation of oracle and
estimated state, and control/quality/cost evaluation together. Existing E5
evidence covers only a fixed policy with the true state. It has not yet shown
that hidden-time handling differs materially from GAD-style sensitivity or
that a learned correction beats FMRG-style guidance under a matched budget.

The novelty verdict therefore remains **unresolved with substantial overlap**.
A useful final project can still contribute a reproducible diagnosis of why
response accuracy, quality preservation and internal-state approximation fail
to coincide. The presentation should distinguish that concrete contribution
from an unearned claim of a new state-of-the-art method.

## 6. Timeline and milestones

No course deadline has been supplied. The proposed remaining schedule is
relative to restarting experiments, not a promise of specific completion dates.
The current pause is explicit; this roadmap does not authorize new runs.

| Milestone | Evidence/state | Next acceptance condition |
|---|---|---|
| Foundation and single-intervention mechanics | Complete; E1/E2 negative | Preserve all outcomes and documented failure components |
| Teacher guidance and fixed-window response | E3/E4/E5 complete | Present E5's relative success with its absolute-quality limitation |
| MNIST calibration and duration study | E6/A5/E7 complete; teacher handoff fails | Diagnose saved outputs before proposing a new bounded repair |
| Presentation preparation | Active; experiment work paused | Review this content, select narrative, then build slides |
| First period after restart | Planned saved-artifact diagnosis | Preregister component/history audit; identify discriminating evidence |
| Second period after restart | Conditional teacher repair | Frozen quality/coverage/control rules pass fresh confirmation |
| Third period after restart | Conditional response learning or state approximation | Register protocol and compare against frozen relevant baselines |
| Final period | Conditional matched-cost study and final writing | Include estimator/gradient cost, all results and remaining limits |

If the MNIST teacher remains below its quality floor, the final report should
include that negative transfer result rather than rush into response learning.
If time becomes limited, prioritize a complete and honest disk study plus the
MNIST diagnosis. CIFAR-10 remains optional; the proposed deadline cannot depend
on an uncalibrated new dataset.

## 7. Reproducibility and operational evidence

Formal computation runs through BU SCC batch jobs. Runs retain clean Git
provenance, resolved configurations, seeds, source/data/model hashes, software,
hardware and scheduler timing. Epoch checkpoints include optimizer, EMA and
random-state recovery; completed evaluation units are cached and checked before
reuse. Scheduler notifications are enabled for begin/end/abort.

[JOB_LOG.md](../../JOB_LOG.md) records submission and actual timing/GPU details.
[UPDATES.md](../../UPDATES.md) records decisions, verification, result and merge
references. Large arrays and weights remain outside Git. Presentation assets
have a separate source manifest, and presentation generation uses existing
reports/files without training, sampling, evaluation or test-archive reads.

## 8. Questions likely to arise during the presentation

**Is the base model a VQ-VAE?** No. The disk teacher is a pixel-space flow U-Net;
MNIST includes both RF and DDPM/DDIM teachers.

**Why not start with diffusion?** Flow simplified deterministic internal-state
experiments. Diffusion is now explicitly included in MNIST comparisons.

**Why can low MSE still yield bad images?** MSE averages tensor error; output
geometry or distribution membership can fail despite accurate average response.
The saved geometry flags locate observed failures without identifying the cause.

**Did E5 solve the project?** It clears a relative oracle-state policy-response
gate. It does not demonstrate approximate-state inference or latency advantage.

**Would more epochs fix MNIST?** E7 observed improvement but failed the fixed
quality criterion. Another duration extension would require a new justified
protocol; success cannot be assumed from the trend.

**Is MNIST validity guaranteed by its classifier?** No. Recognition is one
component; independent confidence and pixel-manifold checks are quality proxies.

**What happens next?** Experiment work is paused. After presentation review,
the recommended research step is a separately registered saved-output diagnosis,
followed only by the repair supported by that evidence.
