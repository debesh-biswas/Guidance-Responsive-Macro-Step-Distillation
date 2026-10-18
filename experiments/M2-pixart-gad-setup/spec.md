# M2: PixArt-α/GAD reproducible setup and timing smoke

STATUS: completed infrastructure smoke; frozen protocol below retained. See summary.md and jobs/8157531.json. No formal scientific quality comparison.

## Scope and acceptance

Read DOC2's GAD notes (main merge238afd2) and verify primary code/model sources.
Pin the external GAD checkout, separate environment, models, annotation provenance,
deterministic prompt splits and teacher/student schedule account. Do not copy
third-party training code into src. Preserve all disk/MNIST paths and artifacts.

One user-submitted SCC smoke measures two20-iteration conditions (lambda_nsp1/0),
batch64/device, one GPU, FP16, generator LR4e-6, AdamW betas(.9,.999), h.01,
CFG4.5 and total_steps900. Explicitly disclose missing paper fake-score LR/schedule
and any code adjustments needed to implement the declared generator LR. This is
pipeline/timing evidence; do not judge the20-iteration checkpoint's image quality.

Record per-iteration synchronized latency, CUDA allocated/reserved peak memory,
GPU/driver, T5 placement, config/software/source/model/data hashes, seeds, Git
state, scheduler resources, UTC times and all failed attempts. Save atomic bounded
checkpoints every five updates with full optimizer/model/scaler/RNG/prompt-sampler recovery and
validated resume; never silently reuse incompatible state.

On a genuine CUDA OOM only, cumulatively attempt precomputed T5 embeddings,
8-bit Adam, gradient checkpointing, then batch32. Record failures and matched
configuration; no unrelated-error retries. Never install packages inside a job.
Generate eight fixed prompts with the20-step teacher, public4-step GAD student
(guidance_scale0), and20-iteration plain-TDM output, saving grids and run JSON.
No layout/class guidance, response model, metric models or confirmation/test access.

## Data policy fixed before preparation

COCO2017 annotations only: train captions become sorted JSONL prompt records.
Validation selection/confirmation are disjoint by image ID, not just caption.
Seed20261017; select256 images and reserve256 confirmation images when available.
Take one qualifying caption/category/object per image with deterministic ID order.
An object category must occur exactly once (include crowd instances in that count;
the selected object must be noncrowd). Match the exact COCO category name as a
case-insensitive whole-token phrase after Unicode NFKC/whitespace normalization;
no synonyms/plural stemming. Box area must lie in[.05,.50] of image area, box fully
inside the annotated image. Rescale xyxy to512×512. Shuffle eligible image IDs
with a local seeded RNG; first selection then confirmation. Keep all training
captions, including any captions matching validation text, out of validation by
COCO train/val image split. Never use confirmation prompts for smoke or selection.
Freeze source SHA and output hashes; reject conflicting re-preparation in place.

## Compute and stopping

SCC request:1GPU>=48GB, omp8,12h, begin/end/abort email to configured user.
Cache chosen by user: /projectnb/cs505am/students/dbeeby/hf_cache, passed as HF_HOME.
CUDA module remains user-selected/TBD; no invented module/queue constraints.
Only tiny offline synthetic/static verification locally, sequential2-core affinity,
all numerical pools2 and torch inter-op1. No SCC job submission by the agent.

Success is a complete reproducible pipeline record with both conditions and three
eight-prompt grids, measured schedule/timing/memory and resumability. Failure/OOM
is reported transparently, never changed into a scientific quality claim.
STOP before the user submits: present exact qsub, prerequisites and estimated
runtime (research estimates scaled to20 iterations plus loading). After user job
ID/log, record actuals and complete/merge M2. E10 has not started.

Infrastructure clarification before any GPU execution: keep two rotating atomic recovery slots (no file removal). Five-update checkpoints bound replay while avoiding a full two-model/optimizer disk write at every measured update. Use upstream four-step validation sampler and its nested twenty-step teacher continuation, total_steps900; record the separate model-card DPM schedule as a disclosed alternative, not the same trajectory.
