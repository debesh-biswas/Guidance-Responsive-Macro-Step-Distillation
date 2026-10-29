# A8: saved E11 placement reassessment

Status: registered before implementation or detector inference. User explicitly
requests E12 verification,then saved E11 reassessment and a conditional small
student-compatibility proposal. This is post-hoc development analysis,not an
E11 confirmation,retrospective E11 pass,or authorization for integration.

## Inputs and fixed scope

E12 final report is completed/merged(f11b3cf,d7d1c65);both fresh TDM/GAD baseline
quality gates pass. On2026-10-29 its published output hashes,full manifest SHA,
2760 input-reference hashes and all6 validated checkpoint records were checked
again before A8. E12 report/metrics are unchanged.

Use ONLY repaired E11 run8213632 outputs under
results/E11-pixart-window-response-policy-fix:all64 development rows in original
file order × seeds9203/9209/9221 × unguided/scalar/learned/oracle=768 saved images.
Oracle here means the five-nudge guided teacher. Selected epoch30,response
models,scalar fit,noise,prompts,targets and all saved images remain frozen.
Identity and independent reference images are not rescored because user requests
four specified methods;original quality/MSE use the complete original report.
No train-pair/checkpoint tensor,confirmation or official test archive is opened.

Validate source fingerprint,development row hash,generated/scored commit hashes,
PNG hashes,exact saved row/target/prompt and paired initial-noise hash across all
four methods. Inventory every requested seed/row/method before inference;missing
or changed valid inputs stop rather than silently shrink denominators. Preserve
all original images,scores,frozen reports and experiment/decision documents.
New records/reports live under a separate A8 output root and reference originals.

## Detector and scoring

Only the frozen E11 RT-DETR r50vd detector and its processor/label map may run.
Reuse exact saved assets.pins/models/model_sha256 and original installed versions
in .venv-t2i;local_files_only,no downloads/dependencies. Do not instantiate PixArt,
T5,VAE,response network,CLIP or Inception. Single-image FP32 eval/no_grad,
512px RGB inputs,original preprocessing,confidence>=0.30 and correct category.
Record library/hardware/determinism settings;all methods use identical inference
and ordering,with no method-specific filtering or thresholds.

Save the actual postprocessed detector boxes/scores/labels and target label.
Report independently: any correct-category box IoU>=0.30,any valid clipped-box
center inclusively inside target,and retained IoU>=0.50. Also report maximum IoU,
per-seed rates,Wilson95 intervals,mean±sample std(ddof1),paired learned-minus-scalar
and method-minus-unguided differences,and per-image transitions. All192 requested
items/method remain in denominators;invalid/failed detector items count0 with
explicit errors. No detector box is invented or derived from the target.
Compare rescored0.50 labels to original saved scores and disclose every mismatch.

## Decision rule fixed before reassessment

Keep original E11 development_response_failed and confirmation closed. Existing
MSE and quality numbers/conditions are copied by hash from original E11 report,
not recomputed/tuned:learned MSE<scalar;pooled CLIP/unguided>=0.95;KID excess<=Q,
with Q=original frozen calibration. For EACH revised metric(IoU0.30 and center),
require:complete finite scoring,learned mean>scalar mean,learned mean>=0.30,
learned-minus-unguided gain>=originalG(0.10),and oracle headroom>=0.30/gain>=G
with original oracle quality gates. Print every condition even if another fails.
For a compatibility proposal require BOTH revised metrics to pass plus original
MSE/quality and zero unexplained0.50-label disagreement. Ties fail. If measures
disagree or concordance fails,report that ambiguity and do not advance silently.
These are exploratory criteria chosen after original E11 results were seen;
no confirmatory significance or original-gate success claim is permitted.

If the joint rule passes,write a bounded fresh-student compatibility proposal
(no execution):fixed first8 dev rows,one existing TDM and GAD seed9601,paired
noise,no tuning,retrain or full integration. It must check source/checkpoint
interfaces,state/timestep/shape/dtype/zero-correction equivalence,finite behavior,
response-vs-scalar placement and unchanged quality diagnostics,and full extra
teacher/nudge/response compute accounting. Generation/quality inference for that
future test requires separate approval/spec;A8 authorizes none of it. If the
joint rule fails,document the blocker instead of running compatibility work.

## Execution,recovery and budget

One short restartable SCC GPU job,projectcs505am,2cores,8G/core(16GiB host RAM),
one>=48GB GPU in known a40/a100/l40s/h200 queues,1h ceiling,emailabe dbeeby@bu.edu.
Unlike E12 training,this loads only the small detector,not full generative models;
16GiB is the detector-only budget,not a reduction of a training allocation.
Expected5–15min inference/setup after queue,conservative budget0.5GPU-h;
actual timings/hardware recorded. No long/expensive training is authorized.
Atomically commit each scored image with input/model/code/config fingerprint and
checksum. Resume only matching inputs;no repeated inference on intact results.
Preserve failures,no automatic retries or scheduler resubmissions. Stop after
3 consecutive runtime failures;bad individual image records remain observable.

Local verification/smoke uses synthetic static fixtures and fake detectors only,
sequential2core affinity/BLAS and interop1,max5interactiveCPU. Formal real detector
inference is SCC-only. User explicitly authorizes this detector inference;
current SCC reachability overrides AGENTS.md's stale manual-only reachability
statement for this bounded job. No new generation/training/evaluator inference
outside the detector,no metric/frozen-source edits,and no deletion/push.
