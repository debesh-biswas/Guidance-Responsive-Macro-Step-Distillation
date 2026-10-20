# E11: PixArt fixed-window oracle-state response feasibility

STATUS: REGISTERED before implementation or model execution.
Branch: E11-pixart-window-response; base main fe76ebe. User “OK DO ALL”
authorizes the staged plan following decision0002. This registers feasibility,
not a claim of novelty, the original single-impulse hypothesis, or acceleration.

## Hypothesis and frozen policy

A compact model predicts the endpoint change of E10's successful fixed feedback
window better than a training-fitted scalar, yielding better detector CSR while
passing the unchanged quality/control gates. Teacher/evaluators, pins, precision,
attention hooks, normalization, box policy, noise shape, CFG4.5 and 20-step
900-axis schedule are exactly E10. Never change E1–E10 execution paths.

Policy: window-1-0.30, local strength0.06 at674/629/584/539/494, recomputing each
gradient. Prefix is unguided899..719. Inputs are true pre-window x674 and only
the first *applied* perturbation (rounded updated FP16 state minus original),
concatenated as8 channels. No prompt embedding, later gradients, states,
accumulated updates or guided endpoint is a model input. Target is guided
x449 minus paired unguided x449, in FP32. The shared5-step window maps674→449.
Apply a predicted correction to unguided x449, cast FP16, then continue the
same unguided teacher449..44 and decode with the full frozen VAE. This is an
oracle-state teacher experiment. It skips no teacher prefix or base continuation
at inference and does not establish a practical few-step speedup.

## Fresh annotation-only partitions

Rebuild the same eligible COCO-val2017 annotation records and original deterministic
shuffle seed20261017 using M2's exact three annotation hashes and eligibility rules.
Exclude **all first512 eligible image IDs**, covering both entire M2 selection and
confirmation files, without opening either confirmation file or generated E10 images.
Take next512 train, next64 development, next128 fresh confirmation, one row/image.
Freeze generated manifests and ordered row hashes before any model call. No COCO
images, official tests, disk/MNIST archives or old confirmation results are inputs.
If not enough rows, stop; do not change counts, constraints or exclusions.

Preparation may write sealed confirmation metadata; run/development never reads
that file. Confirmation requires an immutable passing selection and a separately
recorded approval plus reviewed selection SHA, checked before any data/model access.
Use original annotations' CC BY4.0 provenance, PixArt OpenRAIL++ weights and all
E10 evaluator pins/licensing caveats. No new dependency or weight download.

Training pair noise base seeds9101/9109/9127; development9203/9209/9221;
confirmation9301/9311/9319. Hash `E11|phase|base_seed|image_id|caption_id` using
SHA256 first8 bytes big-endian modulo2^63. Independent quality reference uses
base_seed+1000000. Pairing exact within each sample/method. Three response model
initialization seeds9403/9413/9419 share identical training pairs. Development
and confirmation noise seed index i is paired with model seed index i; report
both identifiers. This is combined generation/training variability, not a full
factorial study. Training has1536 pairs, development192, confirmation384.

## Architecture, optimization and immutable selection

New ResponseNet: FP32 Conv2d8→32 (3x3,padding1), SiLU; six residual blocks, each
GroupNorm(8,32),SiLU,Conv3x3,GroupNorm(8,32),SiLU,Conv3x3 with residual addition;
Conv2d32→4 (3x3,padding1). No dropout or attention; output convolution zero-initialized.
Report exact parameter count from code. Fixed interval/policy needs no time input.
AdamW lr0.0002, betas(0.9,0.999), weight_decay0.01, batch32,30 epochs, grad clip1.0,
plain raw latent-response MSE. No auxiliary objective or architecture/lambda grid.
Shuffle by independent CPU generator seed(model_seed*1000+epoch), no workers.
Record all epoch train/dev MSE. Fit a single alpha=sum(delta*target)/sum(delta²)
on training only in float64 (zero denominator→0). Identity uses first delta;
unguided response0; oracle uses the saved target. All methods use same inputs.

Select **one shared epoch** with lowest mean development response MSE across
three models; exact ties choose earlier. Freeze its three checkpoint hashes
before image evaluation. Evaluate only that epoch: if it misses a gate, stop
`development_response_failed`; never search other epochs by CSR/quality.

## Metrics and gate

Five methods: unguided, identity, scalar, learned, oracle. For each generation/
model seed report raw response MSE, detector CSR and Wilson95%, CLIP cosine,
torchvision-feature KID to independent-noise unguided reference, paired CSR
transitions, token-invalid/algorithm-failure fractions, gradient/update diagnostics,
all latency/work/memory (including prefix and first gradient), and parameter count.
Aggregate arithmetic mean and sample std ddof1; ratio gate uses pooled mean CLIP.
No new perceptual validity metric or claim that detector CSR proves human validity.

Reuse E10 calibration from committed confirmation-summary.json (its original
calibration source hash is preserved): G and Q unchanged, no recalibration.
Learned must be complete/finite and have:
1. strictly lower mean response MSE than scalar;
2. strictly higher mean CSR than scalar;
3. E10 gates: CSR>=0.30, gain over unguided>=G, pooled CLIP/unguided>=0.95,
   mean KID excess over unguided<=Q.
Additionally oracle must pass E10 gates on the fresh distribution. If oracle
fails, report `fresh_policy_headroom_failed`, not response success. Failed samples
stay in CSR denominator with CSR0/CLIP0; missing/nonfinite feature or response
means incomplete and cannot pass. No exclusions/replacements or automatic retries
of deterministic failures. Infrastructure failures are incomplete, not negative science.

## Confirmation and subsequent stages

Only a passing complete dev report permits freeze of selection JSON including
three model hashes, epoch, alpha, all data/model/source/calibration fingerprints.
Separate explicit approval and reviewed selection SHA needed to open new
confirmation. Evaluate unchanged five methods plus independent reference, same
G/Q and gates, three fresh noise seeds. Pass=`confirmed_window_response_feasible`;
fail=`confirmation_response_failed`, no reselection. Stop after reporting either.
Official tests stay unopened. A confirmed pass merely permits a new approximate-
state protocol; no student/speed experiment automatically. Future comparison must
include retained-state sensitivity matching/GAD and ordinary extra-evaluation
or compatible FMRG guidance at measured matched end-to-end latency.

## Recovery, provenance, budget and execution boundary

One local writer lease. Atomic hashed per-pair caches and per-image generation/
score commits, immutable stage decisions; save each epoch/seed model+optimizer,
RNG, epoch and complete history with integrity pointer. Resume validates resolved
config, spec/code, annotation/row/model/evaluator/calibration hashes and artifact
checksums; mismatches/corruption stop. Docs-only commits may resume when execution
fingerprints match. Preserve old epoch checkpoints; no deletion. Incomplete
trajectory/pair is replayed; completed validated units are reused.

Record every attempt's clean Git commit, versions, seeds, dataset/model/source
hashes, actual GPU/node, scheduler allocation, modules, UTC start/end/error, timing
and work counts. Use existing pinned .venv-t2i, local-only caches, warn-only CUDA
determinism and explicit nondeterminism disclosure. Formal jobs SCC-only, one
>=48GB-class GPU,8cores,64GB RAM,12h, begin/end/abort email dbeeby@bu.edu.
No background monitoring. JOB_LOG records job ID/submit/start/end/GPU/runtime.

Generate budget.json from measured E10 summary latencies and fixed counts,
conservative two-full-trajectory cost per pair, six dev images/pair, independent
reference,1.5 GPU-h unmeasured training allowance and factor2 margin. Report
actual costs separately. First formal run is development only; confirmation
budget is separately visible. Scripts resume the same root without changing
source/config. This session follows AGENTS.md's user-side SCC submission rule:
prepare scripts/command, do not pretend to submit. Long-job budget must be
reviewed before execution. Later contingent stages are not executable yet.

## Required offline verification

Shapes and exact parameter count; model determinism; first-gradient-only input;
window boundary674→449 and zero-guidance full-path equivalence; paired noise;
scalar fit on training only; split exclusion/disjointness and locked confirmation;
MSE/tie/gate/failure-denominator/ddof1 arithmetic; atomic cache/checkpoint corruption
and mismatch rejection; interrupted/resumed training identical to uninterrupted;
immutable no-fallback selection and confirmation guards before loads; tiny CPU
synthetic end-to-end pipeline, full supported suite, Ruff/static/shell checks.
Verification sequential with two-core affinity/BLAS limits and PyTorch inter-op1.
No pretrained model runs locally. Real CUDA fit/resume/equivalence, throughput,
scientific outcomes and full static type checking are disclosed if unavailable.
