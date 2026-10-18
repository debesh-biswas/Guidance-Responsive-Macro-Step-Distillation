# M2: pinned PixArt/GAD setup

STATUS: completed infrastructure smoke; see [generated results](summary.md). Historical preparation and pre-run notes below are retained.
Registered protocol: [spec.md](spec.md). Background: [DOC2](../../docs/research/gad/README.md).
No layout guidance, response-model training or scientific quality comparison belongs to M2.

## Local preparation and submission

Use the repository root. HF_HOME is the user-approved SCC storage path:

```bash
export HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache
scripts/active/fetch_third_party.sh
T2I_PYTHON=.venv/bin/python taskset -c 0,1 scripts/active/setup_t2i.sh
export PYTHONPATH="$PWD/src"
.venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.assets -- fetch
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module scripts.active.fetch_coco_annotations
.venv/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.annotations -- --annotations data/coco2017-annotations
.venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module guidance_benchmark.pixart.assets -- check
```

Build/download steps require network; they never load models or train. Do not install this project's editable package into `.venv-t2i`: legacy NumPy requirements differ. The job uses PYTHONPATH instead. Torch2.8.0/torchvision0.23.0 CUDA12.6 wheels are pinned, with diffusers0.35.2, transformers4.57.1 and accelerate0.32.0. PyArrow21.0.0 is explicitly pinned because the resolver's newer build required NumPy2, incompatible with this environment's NumPy1.26.4. The resolved [environment-freeze.txt](environment-freeze.txt) is committed; bootstrap also refreshes an ignored copy in runs/. To reproduce transitive packages after the torch-wheel install, install that freeze with pip before rerunning pip check. CUDA module is user-selected/TBD; compatibility with the allocated node driver remains unverified until the job.

Before submitting, verify: third_party/GAD is the pinned clean checkout; `.venv-t2i` exists and preflight passes; teacher, GAD and tiny-VAE weights are cached; COCO prompt manifest exists; Git tree is clean; storage has room for optimizer checkpoints. Optional `T2I_CUDA_MODULE` must name a real available module supplied by the user. No guessed module is loaded. Job requests one GPU with >=48GB, eight cores,64GB host RAM,12h, and start/end/abort email to dbeeby@bu.edu.

**STOP: user submits this command; the agent does not submit.**

```bash
qsub -P cs505am -v GRMD_REPO=/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation,HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache scripts/active/run_m2_scc.sh
```

Check in approximately20–45minutes after start, excluding queue time. This is an estimate, not a measured promise: DOC2 estimates2K GAD updates at2.2h A100 to5.5h A40, giving1.32–3.3min for20 GAD updates; applying its plain-TDM/GAD cost ratio4.38/5.97 gives about0.97–2.42min for plain TDM. Together roughly2.3–5.7min compute, plus substantial model loading, embedding precomputation if needed, full-state checkpoint I/O and24 image generations. OOM attempts add cost;12h is the walltime ceiling. Actual single-GPU batch64 feasibility is unknown.

## Frozen annotation-only prompts

COCO2017 annotation ZIP only, no image or test downloads. The official custom hostname failed TLS hostname verification; the fetcher uses the same official bucket via `https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip`, keeping certificate verification enabled. Publisher checksum is unavailable; the local archive and all extracted source files are hashed. Source licensing and code/model pins: [PROVENANCE](../../docs/PROVENANCE.md).

Training contains every nonempty train2017 caption, sorted by image/caption ID, field `prompt`. Validation candidates name an exact COCO category that occurs once in the image (crowd instances count toward multiplicity; selected instance must be noncrowd). Caption matching uses Unicode NFKC, whitespace normalization, casefold, exact whole-token category phrases, no synonyms or stemming. Require a positive fully contained box with area fraction in[0.05,0.50]; rescale xyxy independently in each dimension to512×512. Pick the first qualifying caption/category/object by stable IDs, one record per image. Shuffle eligible image IDs with local seed20261017; first256 selection, next256 confirmation, disjoint by image. Train and validation image IDs cannot overlap. This policy is fixed in the pre-implementation spec.

Preparation writes `data/coco2017-prompts/{train_prompt,selection,confirmation}.jsonl` and `manifest.json` with source/output hashes. It refuses changed inputs or existing conflicting bytes. Confirmation is created and hashed during preparation only; neither preflight nor the smoke reads its contents. Smoke training fixes1280 training captions using seed5101, no dataloader shuffling/workers. Image generation uses only selection indices0–7, seeds5150+index, paired initial noise across the three models. No official test data is used.

## Schedule and hidden times

`PYTHONPATH=src .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module scripts.active.write_m2_schedule` regenerates [timesteps.json](timesteps.json). It is generated from the pinned sampler and scheduler definitions, without a model call. The primary M2 path is upstream `generate_new`: deterministic predicted-clean/epsilon re-noising, on its `total_steps=900` training/validation axis. Four student evaluations are899,674,449,224; the clean endpoint-1 is virtual and has no network evaluation. Teacher uses the same sampler with20 evaluations:

| Student interval | Hidden teacher evaluations |
|---|---|
|899 →674|854,809,764,719|
|674 →449|629,584,539,494|
|449 →224|404,359,314,269|
|224 →-1|179,134,89,44|

These are the hidden states relevant to a later E10 intervention. Teacher CFG4.5 uses conditional and unconditional network calls, so20 sampler steps cost40 forwards; students have four forwards each. Wall-clock cost must be measured, rather than equated with a5× step ratio.

**Different public model-card path:** default PixArt DPM scheduler uses a1000-step axis with four evaluations999,749,500,250; its20-step schedule is also recorded in timesteps.json. That is not the nested900-step upstream validation trajectory. M2 deliberately uses the upstream900-axis sampler consistently across all three models. The public GAD checkpoint's full training config is unavailable, so compatibility/quality under this path cannot be assumed. E10 must explicitly register its chosen trajectory; M2 images establish pipeline execution only.

## CFG and geometric alignment

Read the pinned `train_gad_distillation.py`, not just the CLI examples. Student generation calls `generate_new` without `add_cfg`: no conditional/unconditional extrapolation at inference (`guidance_scale=0` in pipeline terminology). Teacher CFG is baked into its distillation objective via conditional/unconditional teacher predictions at noisy student-generated states. This does not prove that20 updates have learned CFG.

For GAD, upstream draws a per-sample Gaussian direction `v`, normalizes its full latent L2 norm to1 and uses perturbation `h*v`, h0.01. It forms forward finite differences of the predicted-clean outputs returned by `Predictor.predict(..., steps=1)`, divided by h, at the noisy states sampled by the training objective. These are not derivatives of the final multi-step generated image. With conditional/unconditional teacher derivatives, the cooperative target is

```
d_coop = stopgrad(d_student) + d_teacher_cond - d_fake
         + (cfg - 1) * (d_teacher_cond - d_teacher_uncond)
L = L_base + lambda_nsp * L_nsp
```

The loss compares the student derivative with this target using the selected Huber form (MSE is an upstream alternative), with upstream weighting; optional timestep weighting is disabled. This aligns local score/cooperative directions at the states chosen inside distillation training intervals. It does not apply our proposed guidance intervention at a teacher-only skipped time. Initial-noise steering, directional consistency and hidden-time control remain distinct claims.

## Conflicting recipes and chosen smoke settings

| Source | Batch / updates | Rates and optimizer | Other details |
|---|---|---|---|
|GAD Table11|64 /2000|Student4e-6, AdamW(.9,.999)|FP16,h.01,lambda1; GPU count/global batch, fake LR, CFG and schedule unspecified|
|GAD README|16 /10001|CLI2e-5 → actual student4e-6,fake2e-5|cosine_restarts,warmup50,CFG4.5,total900,Huber,use_separate|
|TDM paper|32 /approximately500|Generator2e-6,fake2e-5,betas(0,.999)|CFG3.5; distinct training recipe|

For a later matched retrain, recommend known Table11 fields with every missing field explicitly registered. M2 uses those known fields,20 updates only, upstream fake LR2e-5,CFG4.5,total900,Huber/use_separate, constant LR/warmup0,clip1,noEMA. It is a declared infrastructure recipe, not a faithful reproduction of undisclosed paper settings. Both arms share inputs/seed/options; disabling GAD changes random draws and computation, so no claim of identical per-update training noise.

The wrapper fixes three concrete upstream mismatches in memory after exact SHA validation: (1) CLI LR is divided by5 for the student, so pass2e-5 to obtain4e-6; (2) optimizer betas were hardcoded(0,.95), so wire the declared(.9,.999) flags; (3) lambda0 still computed unused GAD passes, so skip that block. It also disables preview/validation side work and replaces incomplete upstream checkpoints with bounded recovery. External source is never edited or copied into src. Unexpected source/anchor hashes fail closed.

## Recovery, outputs and remaining verification

Atomic recovery every five updates plus final20 owns both student and fake models, both optimizers, LR scheduler, FP16 scaler, all Python/NumPy/CPU/CUDA RNG states and deterministic batch position. Two rotating slots preserve the published slot until the next pointer commits; no files are deleted. Resume rejects source/config/software/model/data mismatches and checksum corruption. Use the same command and results directory to resume; never edit inputs to force reuse. Each arm's two full-state slots can retain tens of GB; budget roughly60GB for both arms before OOM fallback artifacts and temporary writes. No personal quota was measured.

On genuine CUDA OOM only, cumulatively try precomputed T5,8-bit Adam, gradient checkpointing, batch32. Both arms must complete under the same variant. Keep every attempt and error. T5 precomputation is one prompt at a time then CPU embedding storage; otherwise upstream T5 remains FP16 on GPU. Compute latency excludes checkpoint writes; job wall time includes them. Record skipped FP16 optimizer steps, parameter counts, effective rates, synchronized iteration latency, allocated/reserved GPU peaks, hardware and T5 placement.

Ignored outputs under `results/M2-pixart-gad-setup/`: run.json, attempts.json, preflight.json, run-source.json, smoke-train.jsonl, attempt-N/{gad,tdm}/{resolved,timing,outcome}.json, atomic checkpoint slots/pointers; samples/{teacher,gad,tdm}/000–007.png plus per-image metadata and one eight-tile grid per role, samples/comparison.png and sampling.json. Node driver is printed by nvidia-smi in the scheduler log. Deterministic algorithms run in warn-only mode, with cuDNN benchmarking disabled; remaining kernel nondeterminism is possible and warnings remain in logs. Resubmitted scheduler IDs and prior run summaries remain in job_history and the attempt ledger. No scientific quality metrics are computed. Keep JOB_LOG.md current once the user provides the actual scheduler ID; record actual duration/GPU on completion.

Offline tests cover split determinism/leak rejection, box/matching boundaries, preparation idempotency/corruption rejection, atomic pointer interruption, fingerprint/hash rejection, CPU two-model/optimizer/RNG recovery, cached embeddings, fallback ordering and sampler/instrumentation invariants. Real CUDA training, OOM fallbacks, FP16 resume, node-driver compatibility and generated image pipelines remain unverified until the user-submitted job. M2 actuals are now recorded in the generated summary; E10 still needs its own approved specification.

## Job8153591 infrastructure repair and reattempt

The first job failed before model loading: the allocated A40 reported46,068MiB, below our incorrect47GiB guard. See [failed-job record](jobs/8153591.json); this was not an OOM or a measured training failure. Accept at least44GiB **reported usable** memory while retaining the scheduler's `gpu_memory=48G` nominal-class request. The observed A40 passes;40GiB and smaller devices fail the guard. Actual training fit remains unknown and follows the same registered OOM fallback order.

Changed source cannot resume an old fingerprint. Preserve the original result directory untouched and submit this repaired source into a fresh root via `M2_RUN_ROOT`; later resumes must reuse that same root. All training settings, splits, seeds, checkpoint policy and outputs remain unchanged. Explicit user instruction now authorizes the agent to resubmit despite the earlier user-submission STOP.

```bash
qsub -P cs505am -v GRMD_REPO=/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation,HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache,M2_RUN_ROOT=results/M2-pixart-gad-setup-a40-fix scripts/active/run_m2_scc.sh
```

## Disabled-tracker repair after job8155029

Job8155029 passed the device check but stopped before model loading: Accelerate0.32.0 rejects the literal logging backend `"none"`. See [failed-job record](jobs/8155029.json). The hash-guarded adapter now passes Python `None` for this CLI value, while preserving other tracker selections. External GAD source remains unchanged.

The added bootstrap check instantiates the real pinned Accelerator on CPU with the smoke's FP16/tracker arguments, runs the adapted upstream startup through seed/scheduler initialization, and intercepts the first encoder-loading boundary. It verifies no pretrained factory is called and `init_trackers` creates no external tracker. It performs no model loading, training, sampling or dataset access:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONPATH=src .venv-t2i/bin/python scripts/e8_cpu_guard.py --cores 2 --module scripts.active.check_m2_bootstrap
```

This repair does not submit a job. A future approved retry must use a fresh root, e.g. `M2_RUN_ROOT=results/M2-pixart-gad-setup-tracker-fix`; preserve both previous failed result directories. Changed-source fingerprint rejection remains enforced. Training settings, data, checkpoints, resources and email settings are unchanged. Passing CPU startup does not verify CUDA model loading or training.
