# E13 — bounded student-state response training pilot

REGISTERED before implementation and any model run. User approval: explicit
“ok” following the repeated DOC3 scope/pilot confirmation. Branch
E13-student-response-pilot, base0618228. This authorizes one≤1GPU-hour SCC pilot,
not bulk adapter training or full-student retraining.

## Question, hypothesis and decision

Can the frozen fresh E12 TDM student produce consistent674/449 states, support
the unchanged teacher's five-nudge response target on its own674 state, and
train/recover the small response adapter without modifying base weights?
This is an engineering feasibility hypothesis. Pilot passes only if every
registered row completes finitely, zero-correction sampling matches pinned
upstream, response roundtrip matches, actual two-epoch interrupted recovery
matches uninterrupted training, all model/data/source integrity checks pass,
and the job stays within its one-hour allocation. No placement/quality
superiority, gate pass, novelty, significance or acceleration conclusion from
four development images or two adapter updates. Record all failures; no
replacement of invalid-token prompts, reruns, checkpoint search or auto retry.

## Inputs and splits

Frozen E12 TDM student9601 final2000 attempts only, active-pointer/hash and
original final-report provenance authenticated before model loading. Frozen
original PixArt teacher/T5/VAE, local pinned M2/E10 cache and .venv-t2i versions.
Never use released GAD or a smoke checkpoint as the base. E1–E12 execution
paths/checkpoints/results remain unchanged. All base weights frozen.

Rebuild annotation-only eligible rows with original hashes/policy/shuffle seed
20261017. Require≥1281 rows via records(selection_count1280,confirmation_count1);
do not read any sealed confirmation file. Reproduce E11 train rows512:1024 and
match their frozen manifest SHA. New development rows1216:1280; exclude all
first1216 eligible IDs, including reserved confirmation positions by index.
Pilot uses first8 training and first4 new development rows, in fixed file order.
Freeze complete row manifests/hashes BEFORE any model call. No COCO images,
confirmation, official tests, MNIST/disk archive or old reviewed images loaded.
COCO annotations CC BY4.0, teacher weights OpenRAIL++ and frozen upstream licenses
as already recorded. New dependency/download not authorized.

Seed: SHA256 of E13|phase|base_seed|image_id|caption_id; first8 bytes big-endian
modulo2^63. Training base9101,dev9203,student9601,adapter9703. Seed Python,NumPy,
Torch/CUDA; fixed settings and disclosed CUDA limitations. Pilot is one seed,
not evidence of across-seed uncertainty.

## Exact target and inference boundary

Four-step student times899/674/449/224,clean sentinel-1. New pure interval
implementation matches upstream predicted-clean epsilon/re-noising arithmetic,
including half-precision boundaries. Verify actual all-step zero-correction
latent against hash-pinned upstream reference_sampler before pair collection.

From student s674: frozen teacher rolls unguided and five-nudge674→449 paths,
active times674/629/584/539/494,localeta.06,unchanged attention energy/mask/CFG4.5
and FP16 application. Capture the first actually applied perturbationδ674.
Target r* = teacher_guided449 − teacher_unguided449 starting from SAME s674.
Never subtract student449,which would conflate base trajectory-error repair.

ResponseNet([s674,δ674]) predicts r*. It sees no future guidance,teacher endpoint,
prompt embeddings or development targets. At inference student674→449 remains
unguided; add predicted response at449,castFP16,finish student449→224→clean,
decode with full frozen teacher VAE. Exact r* at student449 is labeled transport
oracle,NOT the five-nudge teacher image. First nudge still costs a teacher
attention forward/backward. This is not teacher-free four-evaluation inference.

## Training, diagnostics and recovery

Fixed E11 ResponseNet32channels/sixResBlocks; report exact count. FP32 adapter,
AdamW lr2e-4,weight_decay.01,clip1.0,batch32,two epochs,train8/dev4; order seeded
by9703*1000+epoch. Exactly finalepoch2,no model selection. Fit scalar least
squares only on eight training pairs. Frozen teacher and base student receive
no optimizer updates. Validate their parameter versions/no gradients.

Keep atomic per-pair arrays/JSON with fingerprint and SHA; every adapter epoch
stores model/optimizer/Torch/CUDA RNG/config/history. Restart validates source,
config,input/data/teacher/student hashes before reuse. Recovery test executes
an uninterrupted2-epoch adapter and a separate1-epoch interruption,then resumes
that SAME two-epoch config. Compare all floating model/optimizer/history leaves
at atol1e-4/rtol1e-3,integer/RNG/config exact. Record comparison; do not promote
pilot weights to future formal initialization. Original helper's config cannot
be changed to simulate interruption; use a bounded new trainer stop boundary.

Render all five methods unguided/identity/scalar/learned/transport_oracle for all
four fixed dev rows,20 PNGs,save exact prompts,target rectangles and paired noise
hashes. Compute response MSE for all methods. No RT-DETR/CLIP/Inception calls or
FID/KID from n4; full fair GAD/teacher controls and placement/quality evaluation
remain the later separately budgeted stage from DOC3. Pilot images are diagnostic,
not a final GAD-vs-ours result. Do not invent GAD outputs under TDM labels.

Save setup/pair collection/adapter training/recovery/render times separately,
peak GPU allocated/reserved,actual GPU/CPU/thread/version/module/start/end and
source config hashes. Rendering shares cached prefix/nudge only as a pilot
optimization; it is not an end-to-end inference latency benchmark. Record this
limitation rather than exclude nudge cost from a speed claim.

## Stop, execution and budget

One SCC allocation,cs599bg,one≥48GiB GPU,8allocatedCPUslots×8G=64GiB host RAM,
one-hour hard limit,worker≤4 CPUcores/BLAS4/inter-op1,offline,existing HF_HOME,
email begin/end/abort dbeeby@bu.edu. Expected15–45min UNMEASURED,≤1GPU-hour.
Notify/signals and soft stop3000s between bounded pairs/epochs/renders save
restart-ready state; checkpoints survive hard kills. No automatic resubmission;
any restart needs remaining-budget review and cannot exceed one approved
allocation. Fail terminal metadata on any exception; no silent OOM fallback.

## Before submission

Static/synthetic tests for step shapes/determinism/upstream-equivalence,
zero-correction path,correct teacher-difference target,first-nudge-only input,
fresh split exclusion,noise pairing,scalar train-only,atomic integrity/config
mismatch,full-state recovery and injected interruption; tinyCPU end-to-end smoke.
Run full supported suite sequentially under≤2core/BLAS limits,interop1,never
concurrent with smoke. Lint/annotation/format/shell checks,read-only review.
Commit/freeze exact execution SHA; submit held,verify live project/resources,
notify/email/path/SHA then recordJOB_LOG before release. No repeated approval
needed for this pilot. Bulk training remains blocked pending pilot report and
registered measured budget. Official tests/confirmation stay closed.

## Pre-training infrastructure diagnosis and unit correction

Job8406162 reached a nominal48GB L40S on scc-513 and exited before execute(),
weight/data loading or training: runtime guard incorrectly demanded47GiB
(50.47GB),while PyTorch reports47,695,921,152bytes=44.4203GiB. The scheduler
resource gpu_memory=48G correctly denotes the nominal GPU class. Correct the
runtime visible-capacity floor to44GiB,which accepts this recorded L40S and
still rejects40GB-class cards; preserve the48G scheduler requirement. Earlier
“48GiB GPU” prose is a unit-label error,not a new hardware requirement. Host RAM
remains64GiB. This does not relax scientific gates or alter inputs/models.

A compatible gpu_type filter A40|A100|L40S|H200 permits future queue requests
to include accessible csgpu without silently accepting untested Blackwell GPUs.
The original four-queue restriction excluded accessible compatible CS-pool
hardware; current CPU-slot availability alone did not imply a free GPU.

Original allocation consumed20s,exited1. No automatic second allocation is
authorized: preserve allocation.json/run.json and request explicit replacement
approval after repair verification. A proposed59-minute replacement plus the
original20s would stay below the original one-GPU-hour total,but would be a
second allocation and must use a separately admitted attempt root. Bulk stage
remains blocked. No replacement has been submitted by this amendment.

## Approved bounded replacement

User explicitly approves one59-minute replacement after the20-second GPU-unit
failure. Exactly one additional allocation,output root
results/E13-student-response-pilot/attempt-2. Preserve original run/admission,
authenticate original accounting/run hash before admitting the replacement,
keep one-allocation admission inside that new root. Combined requested maximum
20+3540=3560seconds<3600; no further retry or bulk stage authorized.
The replacement uses same rows,seeds,teacher/student,target,epochs and metrics.
Only approved attempt admission and59-minute resource metadata differ.
Queues may include csgpu with A40|A100|L40S|H200 filter,48G nominal class,
64GiB host RAM,8allocatedCPUslots/4worker cores,emailabe.

## Replacement infrastructure failure and job-local cache repair

Replacement8412526 started on L40S,scc-506,passed the corrected GPU check,
then failed before model loading: login-shell .bashrc unconditionally exports
HF_HOME/HF_HUB_CACHE to inaccessible oldcs505am cache,overriding qsub values.
Actual allocation25s; no teacher/student weights loaded or adapter trained.
Use private E13_HF_HOME in future request,then explicitly export generic cache
variables after login/module startup and verify/log resolved paths before
asset access. Do not modify user profiles or other projects. Preserve both
failed runs/admission ledgers. No third allocation authorized by this repair.
