# E12: fresh PixArt student baselines and prompt/box controls

STATUS: REGISTERED before implementation and any formal GPU run.
Authority: user goal2026-10-21; decision0003 permits independent baselines only.
E11 development failed; its confirmation and ours-equipped transfer remain blocked.

## Questions and hypotheses

H1: fresh full-parameter TDM and TDM+GAD students can retain caption alignment
and teacher-relative quality at four evaluations, with identical training data,
initialization,seed sets and attempted update budget. Report either outcome;
GAD superiority is not assumed. H2: explicit spatial wording and fixed five-time
attention guidance produce different placement/quality tradeoffs on paired noise.
Test a2x2 caption/box factorial rather than presume prompt-only control fails.
Neither question validates our response method,novelty or matched-quality speedup.

## Frozen assets, data and partitions

Use exact M2 upstream GAD f49dfd7f33eec1cbe107fa3e4929ca323632471c,script
SHAe732f234d1602279c1f436d96fa0e3778611aef539833ff81b5534bf968b20d0,
original PixArt-XL-2-512 teacher revision50f702106901db6d0f8b67eb88e814c56ded2692,
and E10 frozen evaluator pins,label map,detector box rule,CLIP/Inception features,
normalization and calibration. Original teacher initializes BOTH trainable
student and fake-score model from the same pretrained weights; NEVER use released
GAD,an M2 smoke checkpoint or random generator initialization.

Data: original `data/coco2017-prompts/train_prompt.jsonl`,hash from its committed
M2 manifest,COCO train captions only. Deterministically sample128000 rows without
replacement with Python Random(20261021),fixed order across all six arms. There
are591753 eligible captions; repeated image IDs/captions remain declared,not
filtered post hoc. Fixed effective batch64,2000 batches,one pass. Student seeds
9601/9613/9623. Within a seed,iterate in identical order; reset exogenous training
RNG each iteration by SHA256(E12|seed|zero-based-step),first8bytes modulo2^63.
The extra GAD perturbation consumes its own in-iteration draws; no subsequent
iteration inherits those extra draws. Log seed formula and initialization hashes.

Development: exact64 E11 development records in frozen file order,noise base
seeds9203/9209/9221 and E11 development noise derivation. Three model seed indices
pair with the three generation indices,not a full factorial. No confirmation
prompt file,COCO image archive,official test,MNIST/disks test archive is read.
No training/model selection on dev captions. Publish hashes before GPU calls.

## Training protocol

Use pinned upstream TDM/GAD loss and alternating generator/fake score updates
via new E12 adapters; preserve E1–E11 and upstream source byte-for-byte.
Two arms: lambda_nsp0 (TDM) and1 (GAD). h0.01,Huber,use_separate,total900,
teacher CFG4.5,student4 steps at899/674/449/224 with clean sentinel-1.
Full student and fake transformer each610856096 parameters; runtime verifies.
FP16 autocast,AdamW8bit,studentLR4e-6,fakeLR2e-5,betas(.9,.999),constant scheduler,
no warmup,gradient clipping1.0,gradient checkpointing,no EMA,no LoRA,xformers off,
workers0,gradient accumulation1,batch64,one GPU. This is a controlled COCO-caption
study with M2's working implementation,not a reproduction of the paper's unknown
global batch/JourneyDB training or a final CVPR-quality benchmark.

Use the2000-attempted-iteration checkpoint only: no CSR/visual checkpoint search,
no validation-driven early stopping. Log attempted/applied/skipped optimizer
updates separately for both models; no claim that2000 attempts means2000 applied
updates. Nonfinite losses/divergence/incomplete jobs remain visible; never silently
change batch,precision,objective or iteration budget after OOM.

Text conditioning: precompute exact frozen T5 embeddings once in an atomic,
resumable,hash-bound SQLite store. FP16 shape(120,4096),bounded cache reads,one
writer with DELETE journal; no all-embedding materialization or WAL assumption.
Include empty and pinned upstream preview prompts so setup performs no live
T5 calls during training. Maximum raw128000*120*4096*2=125829120000bytes before
deduplication. Check >=500GiB free before preparation for embeddings plus all
six two-slot checkpoints/temporary writes. Record actual bytes/count/hash root.
Only initialized/committed rows count; fingerprint/key/shape/dtype/hash mismatch
rejects before use. Resume preparation from committed rows.

Before bulk formal training,run a bounded actual-device5-iteration fit and
interrupted recovery check through the same real runtime,without promoting
its weights to formal initialization. A mismatch/nonfinite/OOM stops that arm;
no silent fallback. Compare recovered model/optimizer/scaler/RNG leaves at atol1e-4/rtol1e-3
for floating tensors and exact equality for integer/RNG arrays and scalars.
Training uses torch.use_deterministic_algorithms(True,warn_only=False)
to enable deterministic attention backward explicitly,as the saved M2 PyTorch
warning recommends. Unsupported nondeterministic kernels fail closed. Teacher
controls retain frozen warn-only behavior. Record FP16/cross-device limits. CPU fixtures do not establish actual CUDA/8-bit equivalence.

## Teacher caption/box factorial

Four arms,64 prompts*3 seeds=192 images each:
1 original caption,no extra box nudges;
2 spatially augmented caption,no box nudges;
3 original caption,registered window-1-0.30;
4 augmented caption,same registered window.

Spatial template: append ` Place the {category} in the {vertical} {horizontal}
region of the image.` to the unchanged original caption. Box-center thirds
of512 determine vertical(top,middle,bottom) and horizontal(left,center,right),
using floor(3*center/512),clamped0..2. This does NOT measure blank text space,
precise margins or image editing. Preserve the exact category phrase,record
slow/fast token agreement and truncation; invalid guided tokens count as failure.
All arms share exactly the same generated noise shape/dtype/hash and paired seed.
Teacher20 frozen evaluations,CFG4.5; guided times674/629/584/539/494,localeta0.06,
recompute gradient at each time. Save final images/latents,all nudge diagnostics,
and actual before/after/applied perturbation arrays for first3 fixed dev rows,
first generation seed only. These arrays are diagnostic,not new model inputs.
No invented intermediate RGB progression; decoding a noisy state is not a clean
teacher preview. Never present an old-caption output under the augmented caption.

A fifth technical reference uses the original caption/no nudges with base seed
+1000000,under the same E11 seed derivation. It supplies an independent-noise
teacher feature reference for KID excess: subtract original-vs-reference KID
from each arm/student-vs-reference KID. It is not another caption/box arm.

## Fixed qualitative advertisement demo

For presentation only,first3 development categories in file order. Neutral
caption `A photo of a {category}.`;explicit caption `A {category} on the left,
leaving room for text.`;same left rectangle[16,128,240,432] at512px;single base
seed9803 with the same paired derivation and complete caption/box factorial
plus technical reference. All15 outputs are retained in a separate demo store,
never mixed with64-prompt statistics or used for selection. The prompted and
prompted+box panels share exactly the explicit caption/noise. Diagnostics/arrays
are saved using the same first3 rule. No blank-space metric is registered; do
not claim compliance with text-space/margin requirements from detector CSR.
No cherry-picking or substitution of an old-caption output into this demo.

## Evaluation and predeclared decisions

Freeze original-caption CLIP as primary for EVERY arm,including augmented arms;
conditioning-caption CLIP is secondary and separately named. Frozen detector
CSR and Wilson95%,CLIP cosine,teacher-relative KID using frozen torchvision
features,all failures/work/latency/memory are reported. Per-seed means and
sample std(ddof1);denominators retain all192 requested items. No claim that
attention/detector score proves human validity. All failures included.

Students: evaluate only final2000 checkpoint on the same64 original captions,
4 steps,no inference CFG,no box guidance. Pair train seed index with generation
seed index; compare to original-caption20-step teacher. Both arms reported even
if either fails. A student is an eligible baseline only if complete/finite,
pooled CLIP/teacher>=.95 and mean teacher-relative KID excess<=frozen E10 Q.
CSR is supporting,not a student quality-selection criterion. No checkpoint or
hyperparameter reselection. Absence of a completed checkpoint is incomplete,
not a zero-quality successful generation.

Teacher factorial: report paired CSR transitions and mean±std differences,
CLIP/KID to the common original teacher. Do not choose a winning prompt by looking
at images or call a mere positive difference statistically established superiority.
No new response-learning or confirmation gates are opened by E12.

Actual synchronized inference timings: text embedding retrieval,denoising,
decoding,evaluation separately; generation total excludes evaluators but includes
conditioning retrieval and all guidance forwards/backwards. Record setup/offline
conditioning costs separately. Cold-first and remaining images reported; no matched
latency superiority claim from4-vs20 steps alone. Larger fresh held-out benchmarks,
robustness/unseen constraints and matched total-latency comparison remain required
for a publication claim and require later preregistration.

## Recovery, job dependencies and budget

Every run fingerprints execution sources/spec/config/upstream,prompt order and
model files/library versions independently of unrelated docs/job-log commits.
Record actual git commit/dirty state,resources,GPU,node,start/end,RNG/config.
Atomic inactive-slot checkpoint of both models,both8-bit optimizers,scaler,
scheduler,batch cursor,RNG/history every125 attempted iterations and final.
Alternate based on active pointer,not step parity; hash before pointer publication.
Validate complete checkpoints even if a finished marker exists. Signal/graceful
stop before46h45m saves a complete bounded state and resume_ready outcome.

Finite scheduler plan (amended2026-10-23 before replacement runs): retain16 GPU
slots and3 CPU-only slots,with one finite continuation per scientific task.
Serialize ALL allocations in deterministic job-list order,including presentation
and report slots. GPU slots allocate8 cores*8G/core=64GiB host RAM and one>=48GB
GPU; CPU-only slots allocate2 cores*8G/core=16GiB. Numeric workers remain capped
at2 cores. Never overlap verification/smoke with an8-core formal allocation.
Scheduler ordering dependencies are distinct from scientific predecessors:
CPU-only presentation must not be treated as a scientific outcome prerequisite.
Use hold_jid only for ordering; each task validates its own prerequisite outcome
and artifact hashes before allocating models. Fatal predecessor state stops;
completed validated training makes continuation a documented no-op. Do not let
scheduler completion imply scientific success. No endless auto-resubmission.

SCC project cs505am,one>=48GB GPU,8 cores,mem_per_core8G(64GB),48h,mail begin/end/
abort dbeeby@bu.edu. Offline HF_HOME user-chosen existing cache. Earlier M2 used
A10080GB;48GB fit remains a real-device preflight question,not a measured fact.
Measured M2 seconds/iteration12.83746287212125 TDM and18.20114475429873 GAD imply
7.132/10.112GPU-h per2000 attempts and51.731GPU-h total before checkpoint/cache/
evaluation. budget.json computes exact values and an explicit1.75 hardware/IO
margin plus preparation/evaluation allowance. Finite queued walltime caps are
ceilings,not expected resource consumption. Stop/resume rather than weaken settings.

## Pre-run engineering clarifications

Teacher controls and conditioning remain independent scientific prerequisites,
but run serially for resource eligibility. All8-core GPU and2-core CPU slots
share a single ordering chain; only one allocation runs at a time. Two CPU-only
presentation refreshes read saved outputs after teacher controls and final
aggregation. Declared eight-core total formal allocation limit is preserved.
Execution uses a detached immutable shared-storage checkout of the verified
commit,with runtime/data/environment symlinks; later presentation/doc commits
cannot change queued scientific code. A presentation refresh never advances
a scientific gate or generates model outputs. Final CPU aggregation reports
incomplete/failed arms even when a predecessor failed.

## Pre-run review corrections

Controls and final student evaluation check the allocation-wide stop deadline
before model setup and between atomic generation/scoring units. A graceful
stop publishes resume_ready; committed generations are never repeated merely
because scoring was interrupted. Final aggregation derives expected identities
from registered sources and validated final checkpoints, revalidates all teacher,
demo, student and trace artifacts, and reports every registered seed explicitly.
Fingerprints include transitive response code and frozen E10 calibration.
Traced and ordinary controls share the same generation timing boundary; trace
copy overhead is recorded inside denoising. Retrieval includes conditioning
transfer/noise preparation, decode includes CPU PNG-array conversion, evaluation
is separate. Initial zero-guidance validation is setup work excluded from the
steady generation total and recorded separately. Invalid tokens invalidate
guided arms; unguided arms retain normal generation and diagnostic flags.
Fresh means an independent run from original pretrained PixArt weights, never
random initialization or a released GAD student. Compatible-student adaptation
is a later generalization study, not the primary controlled comparison.

## Scheduling amendment — 2026-10-23, before replacement submission

Authority: user explicitly requests correcting,verifying,and resubmitting jobs.
Original19 jobs canceled before start; no E12 outputs/checkpoints exist. SCC
non-consumable mem_per_core32G excluded general GPUs; all3 matching accessible
queue instances were disabled. Verified general L40S/H200 walltime is48h.
Use48h slots with soft_stop_seconds168300(46h45m),retaining75min shutdown margin,
atomic125-attempt checkpoints and one finite validated continuation per task.
This changes scheduling and interruption timing only; hypotheses,batch64,
2000 attempted updates,all3 seeds,objective,precision,input hashes,evaluators,
metrics,selection and protected-data boundaries stay frozen. Sixteen48h GPU
slots give a768GPU-hour worst-case queued ceiling,not expected usage; empirical
planning estimate remains98.53GPU-hours,approximately4.1days serial compute
excluding queue waits and CPU stages. Do not spend the ceiling to extend training.
Preserve canceled queue/release records under attempts/ and retain old jobs/ IDs.
Replacement submission requires explicit new-attempt and verifies old IDs are
absent; partial new submissions resume idempotently. All replacements initially
held; register metadata,verify every live request and predecessor,and only then
release the explicit recorded IDs. Begin/end/abort email remains dbeeby@bu.edu.

## Metric amendment — 2026-10-23, before replacement runs

Authority: user explicitly approves IoU>=0.30,object-center placement,FID plus
existing KID,and retained IoU>=0.50,then directs submission and JOB_LOG update.
Use the existing registered independent-noise teacher reference; no real-image
archive or new feature model/dependency is introduced. This is teacher-relative
quality/distribution evidence,not a real-image realism certification or a
standard externally comparable FID benchmark.

E12-only evaluator wrapper reuses exactly one frozen detector call per image,
plus unchanged frozen CLIP/Inception evaluations. Save detector outputs actually
returned at the frozen confidence>=0.30 floor: boxes in512 coordinates,scores,
labels,target detector label. Never invent detector boxes. For correct-category
finite detections with confidence>=0.30,report placement_iou_030=any box IoU>=0.30;
placement_center=any valid clipped box center inclusively inside the target;
max_target_iou=maximum IoU or0 if no eligible detection. Existing csr remains the
original IoU>=0.50 rule. These are separate outcomes; do not OR them together or
reinterpret E10/E11 decisions. All failed/invalid requested images count as zero
for placement rates and mean maximum IoU. Wilson95 intervals accompany both new
binary rates. Missing uncomputed scores are null,never fabricated successes.

Compute fid_teacher_reference from the same frozen torchvision ImageNet
Inception-v3 avgpool2048 features,FP64 empirical means and unbiased covariances:
||mu_x-mu_y||^2+tr(Cx)+tr(Cy)-2tr((Cx^0.5 Cy Cx^0.5)^0.5).
Use the equivalent low-rank nuclear norm of the cross-product of centered feature
matrices to support rank-deficient64-image sets without2048-square roots or any
new dependency. Per seed,compare every arm to the registered independent-noise
teacher reference,including reference-to-itself0; save raw kid_teacher_reference
alongside existing calibrated kid_excess. Per-seed64 images and sample mean/std
over3 registered seeds; existing demo has3 images and is labeled qualitative.
Require complete finite feature sets for distances; otherwise report null and
failure counts. Label feature extractor/reference/sample count everywhere these
scores appear; finite-sample FID is descriptive and no new quality threshold is
selected from it. It is not canonical TensorFlow/clean-FID and must not be compared
numerically with published FID. Frozen CLIP/KID student eligibility gates,all
training settings,seeds,data hashes and E10/E11 evaluators remain unchanged.
