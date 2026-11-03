# Proposed student-state response experiment

Status: design proposal, not a registered executable experiment. No GPU run or
new training is started. The user's request is to obtain our response-equipped
student, rather than another plain TDM baseline. Prepare a new E-prefix spec
only after the scope exception below is approved.

## What exists and what is missing

E12 trained fresh plain TDM and TDM+GAD students. Each generates in four steps:
899 → 674 → 449 → 224 → clean. E11 trained a separate compact response network,
but evaluated it with true teacher states and teacher continuation. It failed
its original placement gate. A9 did not reverse that result at lower IoU cutoffs.
No completed experiment combines that response with the fresh students.

Our intended combined model is a four-step student plus a response adapter.
The prompt stays unchanged. The adapter predicts a latent change; it does not
produce a full image or edit a decoded image. The correction is added during
sampling, before the final student steps and image decoding.

## Prerequisite that needs an explicit decision

The [proposal](../../PROPOSAL.md) makes approximate-state/student progression
conditional on the earlier response pass. [Decision0003](../../decisions/0003-independent-student-baselines.md)
says: “ours-equipped student transfer remains contingent on a separately confirmed
response pass.” That condition has not been met.

The requested new work can instead be a separately authorized exploratory
student-state experiment. It must preserve E11 as failed, keep confirmation and
all official tests closed, and avoid claiming that the staged hypothesis passed.
No full training or student-guidance run is started under this proposal.

## Recommended approach and alternative

**Recommend:** reuse the fresh E12 plain TDM students, freeze their weights,
and train a new small response adapter on the states those students actually
visit. This is training a response-equipped system; it is not retraining the
610M-parameter student. It isolates response adaptation with less compute.

**Defer:** joint full-student fine-tuning or another from-scratch distillation.
It changes more than the response module, costs more, and would require new
matched TDM/GAD controls. The existing failed E11 adapter can be a frozen
transfer baseline, not presumed to be a working integration.

## Proposed flow and training target

For each frozen TDM model and paired prompt/target/noise:

1. Run the student from899 to its state s674.
2. Compute the first box perturbation δ674 using the frozen teacher attention
   objective at s674, with the same token/box/normalization/strength policy.
3. For training targets only, roll the teacher from s674 to449 twice: unguided
   and with the five frozen nudges at674/629/584/539/494. Their difference is r*.
4. Train a newly initialized ResponseNet on [s674, δ674] → r*. Only the adapter
   receives optimizer updates. Teacher, base student and evaluators stay frozen.
5. At inference the base student continues unguided s674 → s449. Add the adapter
   prediction at449, then run student449 →224 →clean and decode.

The exact response target is guided-teacher449 minus unguided-teacher449, both
starting from the SAME s674. Do not use guided-teacher449 minus student449:
that would also train base trajectory-error repair and change the question.
Applying the exact r* to student449 is a diagnostic transport oracle, not the
full five-nudge teacher image and not proof of the same endpoint quality.

The first nudge is at the retained student time674; the other four teacher
nudges lie inside the skipped674→449 interval. This does not implement a
general estimator for an arbitrary hidden intervention time.

Teacher attention is still needed for the first nudge at inference. Record its
forward/backward work, loading/memory and latency. This is not a teacher-free
four-evaluation method or a demonstrated speedup.

## Proposed fixed protocol for the later pre-run spec

- First a single bounded pilot: first8 ordered response-training rows and first4
  fresh development rows, first frozen TDM seed9601, adapter initialization9703;
  two training epochs. Check shape/time/zero-correction equivalence and actual
  interrupted/resumed recovery before any bulk stage. Pilot weights never
  initialize the formal adapters. No image-based selection of the pilot cases.
- Formal proposal: existing E11 response-training512 rows; new64 development
  rows from the same original annotation shuffle at indices1216:1280. Exclude
  the full first1216 positions, including reserved confirmation indices, by
  index without opening any sealed confirmation file. Freeze row hashes first;
  stop if disjointness/counts cannot be established. Never use old reviewed
  development images to choose the new model or quality threshold.
- Three frozen TDM checkpoints9601/9613/9623, adapter seeds9703/9713/9719;
  one registered training-noise seed per corresponding student9101/9109/9127,
  development9203/9209/9221. Register a distinct noise namespace and full hashes.
- Reuse the fixed E11 ResponseNet architecture and AdamW settings. Proposed
  final30 epochs, batch32, lr2e-4, weight decay.01, clip1.0. No architecture,
  strength, loss or checkpoint search. Exact final epoch, not CSR-selected.
- Fit scalar on each corresponding training-pair set only. Report all three
  seeds, mean±sample std, all failures, actual applied updates and denominators.
- Baselines: plain TDM; TDM with identity/scalar/learned response at449;
  TDM with exact transported r*; frozen E11-response transfer; plain fresh GAD;
  retained-state direct-nudge TDM and GAD. The retained-state baselines compute
  the same teacher box nudge at their own674 state and apply it there before
  the student step. Label these our controlled GAD-student variants, not a
  reproduction of the paper's initial-noise BoxDiff benchmark.
- Report separate full-teacher unguided/five-nudge references with paired initial
  noise. They are references, not the transported-response oracle.
- Primary mechanistic comparisons: endpoint449 latent response MSE and IoU≥.50
  placement against the train-fitted scalar on the SAME frozen TDM backbone.
  Report IoU≥.30/.20/.15, object-center placement, CLIP, teacher-reference FID,
  KID and unchanged original quality gates as separate outcomes. Keep quality
  and placement visible together; no arbitrary new perceptual-quality gate.
- Proposed positive signal requires lower response MSE, higher IoU≥.50 placement
  than scalar, complete finite outputs, CLIP ratio≥.95 and KID allowance from
  the frozen calibration. Transported-oracle headroom must be checked and its
  absence reported. This is an exploratory development signal, never a
  confirmed response pass. A later fresh confirmation needs a new decision.
- Actual synchronized generation latency includes conditioning retrieval,
  teacher nudge forwards/backwards, adapter, student sampling and VAE decoding;
  setup and evaluator time separately reported. Compare measured cost/quality
  frontiers; no matched-cost superiority claim from step counts alone.
- Atomic bounded-unit pair caches and per-epoch adapter/model/optimizer/RNG
  checkpoints; resume validates source/config/data/teacher/student hashes.
  Preserve E1–E12 execution code, all historical results, splits and evaluators.

## Compute proposal and release boundary

[budget-proposal.json](budget-proposal.json) generates the historical timing
reference from the committed E11 summary. Proposal: ONE initial SCC GPU pilot,
one≥48GiB GPU,8allocatedCPU cores,64GiB host RAM,1h maximum; expected15–45min is
unmeasured. Email begin/end/abort, configured cache in the relocated repository,
actual scheduler/GPU/start/end/runtime in JOB_LOG. No full training on desktop.

A later formal adapter-training budget ceiling of6GPU-h is a proposal, not a
reservation or measured estimate. Release it only after pilot fit/recovery and
measured throughput produce a committed budget for the complete method/seed
counts. Do not automatically submit bulk jobs, expand the pilot or retry OOM.

## Acceptance before an executable experiment is registered

Explicitly authorize exploratory student transfer despite the unresolved E11
gate and approve the one-GPU-hour pilot ceiling. Then allocate the next E number,
commit its precise hypothesis/config/inputs/gates/budget before implementation,
add isolated adapters/scripts/tests, run tiny synthetic CPU verification and
review, and prepare the exact SCC request. No dependencies, confirmation access,
new quality thresholds or full-transformer retraining are implied.
