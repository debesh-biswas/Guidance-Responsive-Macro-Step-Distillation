# Project Updates

## 2026-10-19 01:45 UTC — E10 job8174997 submitted after explicit STOP override; registration hold pending release

- **Unit / branch / authority:** E10-pixart-layout-headroom. User explicitly says Submit E10 now; override the earlier STOP, resolving the automatic-review blocker. Applies only to registered development; confirmation and all official test data remain closed. No gate/config/source/model change.
- **Submission:** qsub -h -terse -P cs505am with approved absolute repo/HF_HOME and scripts/active/run_e10_scc.sh returned job8174997. Clean submission HEAD 53c01fa; authoritative submitted time 2026-10-18T21:43:34-04:00 / 2026-10-19T01:43:34+00:00. JOB_LOG.md and jobs/8174997.json record scheduler fields, resources, estimate and pending actuals. Initial hold only until this metadata commit is clean; then qrls8174997.
- **Verified allocation request:** cs505am, one GPU>=48GB,8 slots (omp8),8GB/core,43200s walltime, begin/end/abort email dbeeby@bu.edu (abe). GPU type/node/start/end/runtime are pending, not inferred. Fresh default output root results/E10-pixart-layout-headroom; log runs/grmd-e10.o8174997. No duplicate E10 job was present.
- **Verification:** All164-test runtime source hashes still match the committed verification record, prepared actual-evaluator CPU smoke passed, script syntax and clean source checked. No numerical rerun or new dependency needed for scheduler metadata. The first metadata-collection attempt used host Python without zoneinfo and exited before writing; rerunning the same read-only collector with .venv Python3 succeeded without another submission.
- **Runtime / recovery:** Generated development estimate 6.692289 A100 GPU-h excluding queue;12h requested, other cards/actual throughput unmeasured. Atomic image-level validation/resume, per-image provenance and attempt history are enabled. No background log monitoring. Do not open confirmation automatically even if selection passes.
- **Next:** Commit this job registration, release the hold, verify scheduler release once and publish branch. Report ID and approximately7h check-in after begin email. On a later user status request collect actual GPU/start/end/runtime and reports, updating JOB_LOG; do not silently rerun failures or submit follow-on jobs.

## 2026-10-18 22:52 UTC — E10 submission rejected by automatic approval review; no job created

- **Unit / branch / completed work:** E10-pixart-layout-headroom; preparation committed b0729e8, implementation cf4e988, registration2b18a52. Pinned assets, matching offline manifest and actual three-evaluator one-image CPU compatibility check are complete. Runtime source is unchanged from164-test verification; no further numerical rerun required.
- **Attempt / exact blocker:** Requested host-level qsub -h -terse -P cs505am with the registered repo/cache and scripts/active/run_e10_scc.sh. Automatic approval review rejected process creation as unacceptable risk: a costly12h SCC experiment conflicts with the user's earlier explicit STOP, and later ddo it was deemed ambiguous rather than a clear override. Do not bypass via another tool, wrapper or indirect execution. No qsub process/job ID/hold/allocation was created; JOB_LOG has no fabricated submission row.
- **Correction / status:** Earlier preparation entry interpreted the latest message as submission authorization; review did not accept that interpretation. README/sources now explicitly mark submission blocked, preparation complete. Default sandbox scheduler settings are unavailable; approved host qstat access was verified read-only, but the blocker is authorization, not scheduler reachability. No formal teacher sampling/evaluation, confirmation/test access or dependencies were introduced.
- **Next:** Push the completed preparation and this handoff, then ask the user to explicitly authorize submission of the E10 development-only SCC job (one>=48GB GPU, eight cores,64GB host memory,12h limit; about6.7A100 GPU-h expected). Once authorized submit held, register actual ID/time in JOB_LOG/UPDATES and commit before release. Confirmation remains separately gated. GPU fit/throughput/resume and full static type checking remain unverified.

## 2026-10-18 22:51 UTC — E10 assets prepared and actual evaluators smoke-checked; development submission authorized

- **Unit / branch / authorization:** E10-pixart-layout-headroom, implementation cf4e988. Latest user says ddo it after the submission-command handoff; authorizes pinned weight preparation and the dev-only submission. Confirmation still requires its later separate approval; no scientific protocol/gates/config changes.
- **Preparation:** Existing approved HF_HOME cache; assets fetch then local-only check under sequential two-core guard/inter-op1, no dependencies installed. Both manifests match exactly. asset-manifest.json commits full hashes for17 teacher files,3 detector files,8 CLIP files and the Inception checkpoint. preparation.json records generated CPU-check results/source/log hashes. No weight binaries enter Git.
- **Verification:** New committed check_evaluators_cpu.py loads the real pinned RT-DETR/CLIP/Inception weights locally on CPU and processes one synthetic constant512px RGB image: all80 labels compatible, CLIP features1x512, Inception1x2048, finite outputs; passed in4.458754s after loading/startup as measured by the checker. No teacher call, dataset read or scientific score reported. Ruff helper lint/format passed. All prior164-test executable source hashes still match cf4e988 verification; no rerun of unchanged core required. CUDA fit/throughput/resume remain unverified.
- **Provenance:** Rechecked primary RT-DETR card, official OpenAI CLIP card/upstream MIT and pinned torchvision source. Record official conversion provenance while retaining absence of a separate CLIP conversion licence field; no blanket ImageNet/weight relicensing or weight redistribution. Update README/sources/project provenance to actual preparation state.
- **SCC discrepancy / next:** Default sandbox shell cannot resolve SCC service settings, matching the old AGENTS capability note; approved host-level read-only qstat succeeds and shows no E10 job. Current user authorization plus verified host capability permits submission without another question. Commit this preparation first, then submit the registered dev-only12h/>=48GB-GPU/eight-core job held briefly to register JOB_LOG/UPDATES on a clean commit before release. Estimate6.7A100 GPU-h, slower cards unmeasured; no background monitoring, confirmation or test access.

## 2026-10-18 22:42 UTC — E10 implementation verified; STOP before assets/submission

- **Work unit / branch:** E10-pixart-layout-headroom. Approved protocol registered first in2b18a52, from draft41e46bc and main54b32c8. Four strengths0.01/0.03/0.10/0.30,33 arms, CSR floor0.30; all other registered gates, times, calibration and selection/outcomes preserved. The immutable agent-prompt link resolves to an existing54b32c8 file. Unit remains on its branch, unmerged pending scientific results.
- **Implementation:** New isolated src/guidance_benchmark/pixart/layout/ package: typed generator/evaluator interfaces; frozen grid/seeds/input validation and JSON-native resolved policy; fractional masks, conditional all28-block/all16-head attention energy and RMS-normalized latent gradients; pinned local PixArt/full-VAE and independent RT-DETR/CLIP/Inception adapters. Original attention processor is unchanged. Dev calibration precedes all guided arms; unbiased float64 KID, bootstrap allowance, sample std, paired transitions, gates and deterministic single-preferred selection are implemented. Report every arm/seed and supporting diagnostics, including invalid-token fractions by class and endpoint displacement.
- **Recovery / boundaries:** Atomic per-image PNG/endpoint/feature/JSON pointers, transitive hash checks, source/model/config/version/input fingerprints and resume mismatch rejection; preserve failed-image denominators and fail quality when no features exist. Root lease blocks concurrent writers. Immutable calibration/selection and guarded confirmation; confirmation loader cannot run without passing selection, explicit approval reference and reviewed selection SHA. Completed confirmation dependencies are also audited before reuse. SCC metadata/attempt history, initial-noise hashes and UTC times recorded. First valid image per generator session performs a separately logged real-GPU zero-guidance compatibility check in the eventual job; it has not run on GPU.
- **Files / operation:** scripts/active/run_e10_scc.sh mirrors M2: one>=48GB GPU,8 batch cores,64GB total host memory,12h, bea email dbeeby@bu.edu. Default runs calibration/selection only. Asset CLI supports explicit pinned fetch/check, full file hashes and offline model loading; no download/install was performed. Regenerated budget.json through committed planning.py; registered mapping metadata, E10 README/sources, root README/STAGES, research plan and provenance updated. JOB_LOG has no new row because there is no submitted E10 job.
- **Verification:** Final full suite **164 passed in100.616s** with sequential two-core affinity/BLAS limits and PyTorch inter-op1. Standalone synthetic end-to-end smoke:33 arms/234 generated+scored units, guarded synthetic confirmation and validated resume; no real data/models. Existing pinned T2I CPU bootstrap: slow/fast tokenizer parity, finite random-transformer attention gradient, exact FP16 zero-guidance equivalence to hash-verified upstream sampler, inclusive detector threshold adaptation. Ruff lint/format/annotation checks and bash -n pass; full static type checker unavailable, no dependency added. Source/log hashes and generated runtime estimates in experiments/E10-pixart-layout-headroom/verification.json; saved logs in results/E10-verification/.
- **Failures fixed / preservation:** First full suite164 tests/1 failure exposed budget-generator --help writing instead of exiting; argparse now guards writes and the unchanged public-entrypoint regression passes. Final regressions also cover empty unconditional token mapping, Unicode/offset gaps, nonfinite boxes, strict-vs-inclusive detector threshold, invalid outputs/tokens and corrupted cached decisions. No E1–E9/legacy/disk executable path changed. No pretrained model call, E10 formal sampling/evaluation/training, evaluator-weight download, confirmation/official-test read, SCC submission or dependency installation.
- **Budget / unverified:** Generated estimate development=6.692289 A100 GPU-h, maximum including separately authorized confirmation=7.762738 GPU-h, from M2 teacher timings plus assumed guidance overhead and factor-two allowance. Actual E10 throughput,>=48GB fit, CUDA zero-equivalence/resume and pretrained evaluators/full asset hashes remain unverified; slower cards may hit12h, then validated image-level resume applies. Evaluator conversion/licence caveats remain explicit in sources.md.
- **STOP / next:** Commit/push this implementation, then stop. Before any future submission, separately approve/complete evaluator-weight preparation and review its local-only hash manifest/licensing notes. Present the exact qsub command from E10 README and approximately6.7h A100 development estimate (12h requested). No automatic submission, confirmation opening or next work unit.

## 2026-10-18 22:11 UTC — E10 user-approved protocol registered before implementation

- **Work unit / branch:** E10-pixart-layout-headroom; prior draft41e46bc. User explicitly approves strengths0.01/0.03/0.10/0.30 for both families,33 total arms, CSR floor0.30, all other gates/time/calibration/selection/outcomes unchanged. Authorizes registration/implementation/tests, explicitly STOP before SCC submission.
- **Changes:** Register spec status and approved values, replace approval-task link with immutable GitHub blob54b32c8 at line303. Regenerate budget.json: max7872 trajectories /20352 backwards, factor-two estimate7.762738A100-class GPU-hours. No actual E10 timings or outcomes exist.
- **Verification / next:**33-arm arithmetic and registration text checked; commit this spec before implementation or model calls. Implement isolated E10 modules, offline/stub tests and SCC script under sequential two-core desktop guard; no new dependencies or confirmation/test access. After full checks commit/push and present qsub/runtime; do not submit or merge an unrun experiment.

## 2026-10-18 22:03 UTC — E10 allocated: unregistered layout-headroom draft for threshold approval

- **Work unit / branch:** Allocate next E10 / E10-pixart-layout-headroom from clean published main54b32c8 after M2 merge587706b. E9 last allocated experiment; no stacked unit. M2 acceptance/report140-test merge complete. User asks next/finish; task Part5 STOP still requires approval before registration.
- **Draft / files:** experiments/E10-pixart-layout-headroom/spec.md explicitly DRAFT_UNAPPROVED_NOT_REGISTERED; sources.md, detector-label-map.json, budget.json and draft-checks.json. Commit/push as reviewable draft only, not registered protocol. Proposes four hidden times by fixed midpoint rule×three strengths; four full-interval five-time windows×three strengths plus unguided. Independent RT-DETR, CLIP cosine and clearly labelled torchvision-feature KID; three generation seeds with sample std ddof1. Calibration only on disjoint unguided selection prompts, formulas fixed before guidance; confirmation opened once only after passing selection and separate permission.
- **Gates proposed / not approved:** Detector confidence0.30/IoU0.50; absolute CSR0.35; gain max(0.10,twice measured detector instability); CLIP ratio0.95; KID excess<=three calibration-null standard deviations; stop unstable evaluator above0.10. Strengths0.01/0.03/0.10. These are prospective engineering choices, not measured thresholds or universal literature values. User must approve/change before registration.
- **Budget / provenance:** Counts and budget generated from M2 planning.json: max6336 teacher trajectories, max15744 backwards, base2.616653GPU-h plus assumed guidance overhead; factor-two allowance6.208605A100-class GPU-h. Actual gradient/evaluator/slower-card cost unmeasured. Primary papers verified; immutable detector/CLIP revisions resolved and small detector config fetched (no weights).80 labels checked against annotation category metadata; conversion/weight-licence caveats and future full weight hashes explicitly recorded.
- **Verification / preservation:** Docs/metadata-only E10 draft; local links, exact80-label aliases, budget counts and M2 source digest checked under two-core affinity. No model calls, training, sampling, evaluation, dependency installation, SCC submission, COCO images, confirmation or test content access. Existing executable source/tests unchanged since merged140-test evidence; no unnecessary rerun.
- **STOP / next:** Publish draft for review; ask user to approve/change gate table and calibration policy. Task agent-prompt-housekeeping-and-pixart.md:303 says show spec for approval before committing it as registered and user chooses final thresholds. Do not register, implement, open confirmation or run anything until corresponding approval. After registration implement/tests/tiny stub, then STOP again before submission.

## 2026-10-18 21:54 UTC — M2 merged and verified

- **Work unit / branch:** M2-pixart-gad-setup, final result2f4150a, main merge587706b5564ea88025557e69575d60720b1b08b1. Unit acceptance complete with all failures, fallback3, FP16 skips and CUDA-resume/48GB-fit limits disclosed.
- **Verification:** Main tree exactly equals reviewed M2 tree after merge. All140-test source digests still match verification-merge.json; no execution changes since final107.130s suite. Existing source/static/CPU bootstrap/successful GPU smoke evidence applies. This merge-reference handoff is docs only, no redundant tests or model calls.
- **Next:** Publish this handoff/main and M2. Allocate next free E10 from clean updated main, draft protocol only, and STOP before committing it as registered until user approves thresholds per the task. No extra SCC job, dependency install, confirmation/test access or E10 implementation.

## 2026-10-18 15:04 UTC — M2 closure ready for merge

- **Work unit / branch:** M2-pixart-gad-setup, result record f2f52f9; remote main verified238afd2. User asks next/finish, authorizing completion of this unit before E10.
- **Closure:** Generated summary.md/planning.json from committed jobs/8157531.json using experiments/M2-pixart-gad-setup/summarize.py. Update README/STAGES/research plan and M2 status header to reflect completed infrastructure, pending scientific headroom. Preserve all registered protocol content and every failure/FP16-skip caveat. Teacher denoising mean/sample-std across eight prompts1.486735/0.158772s, explicitly not training-seed uncertainty. No new scientific quality claim.
- **Verification:** Final full suite140 passed107.130s under sequential two-core guard; includes report units/sample-std/error regression. Ruff lint/format/annotation presence and diff pass. verification-merge.json records source/log hashes. Full static type checker unavailable. No source changes since that suite except documentation/evidence; no new model calls, dependencies, archive reads or SCC jobs.
- **Acceptance / limits:** Both smoke conditions and three role grids/combined grid complete; prior139-test/real CPU bootstrap and atomic recovery checks retained. Twenty iterations mean17 applied student updates per arm; three OOM attempts retained. CUDA interruption/resume and48GB-card fit remain unverified, acceptable disclosed infrastructure limitations rather than quality claims.
- **Next:** Commit closure, merge main with explicit merge commit, verify identical tree, record merge reference and push. Only then allocate E10 from clean main and draft its spec for mandatory threshold approval; do not register/implement/run E10 yet.

## 2026-10-18 05:31 UTC — M2 smoke job8157531 completed; timing and grids collected

- **Work unit / branch:** M2-pixart-gad-setup, executed clean4b68f244134599aa0890f1a7a360621e646171bf. Status/results collection only; no model calls, training, sampling, new jobs, protected data or dependencies.
- **Accounting / hardware:** qacct failed0/exit_status0; start2026-10-17 12:55:26 EDT, end13:16:53 EDT,1287s (21m27s;0.3575GPU-h), scc-212, one allocated A10080GB PCIe/eight CPU cores. Node inventory lists four cards, allocation/visible CUDA count one. JOB_LOG actual start/end/GPU/runtime filled.
- **Outcome / all attempts:** Run and sampling status completed. GAD variants0/1/2 OOM preserved. Both conditions succeed at variant3: precomputed T5 off GPU,8-bit Adam, gradient checkpointing, batch64. Each executes20 iterations; FP16 scaler skips3 student steps, so17 applied student updates each, fake-score updates20. Do not describe these as20 successful student optimizer updates or a quality result.
- **Generated measurements:** GAD mean18.201145s/iteration, peak allocated30.962063GiB; TDM mean12.837463s/iteration, peak22.306944GiB. Compute timings exclude checkpoint I/O. Student/fake each610,856,096 parameters. Full generated records copied from saved JSONs into jobs/8157531.json, including all attempts, step-skip arrays, resource/config provenance, sample file hashes/latencies and source digests.
- **Artifacts / verification:**24 saved images plus four grids, all28 PNG SHA256s match sampling.json; completed20-iteration timing/outcome records and final recovery pointer targets present for both arms. No bulk weight load/hash during this lightweight status audit. Executed-source full139-test/CPU bootstrap evidence unchanged; documentation/data-summary diff check only, no unnecessary model/test rerun.
- **Limits / next:** Smoke pipeline and timing complete; no scientific image-quality claim from twenty iterations.48GB-card fit and actual CUDA interruption/resume remain unverified; kernel nondeterminism warnings retained. Review timing/grids and finalize M2's unit summary/merge before E10 specification. No E10 implementation, further run or submission on this status request.

## 2026-10-17 16:52 UTC — M2 tracker-fix retry job8157531 submitted

- **Work unit / branch:** M2-pixart-gad-setup; tested b266e8a; user explicitly says do it after fix report. Original protocol cc6d20f; no science/config change or further repair in this submission.
- **Submission / resources:** Job8157531, submitted2026-10-17 12:51:31 EDT /16:51:31 UTC. Initially held for metadata registration. qstat verifies cs505am, one>=48GB GPU, eight batch cores,8GB/core,12h, abe email and M2_RUN_ROOT results/M2-pixart-gad-setup-tracker-fix. Fresh root absent before submission, both failed roots preserved.
- **Verification / limits:** Clean repaired source at submission;139-test/full CPU bootstrap evidence unchanged. Metadata-only JOB_LOG/UPDATES change; diff check, no numerical rerun or new local model calls. Desktop remains under five-core ceiling, two-core verification; formal batch uses allocated eight. Hardware/start/end/timing/results pending, no completion claim.
- **Next:** Commit/push registration, verify clean tree, release only8157531 via qrls, report job ID and20–45min estimate after start. No background monitoring or extra submissions. Collect actuals/update JOB_LOG at next user check; M2 remains incomplete/unmerged and E10 unstarted.

## 2026-10-17 16:45 UTC — M2 repair resumed under desktop five-core ceiling

- **Work unit / branch:** `M2-pixart-gad-setup`; interruption occurred before commit, with logging repair and all evidence intact. User explicitly limits agent work on this SCC virtual desktop to at most five cores. Record that rule in AGENTS.md; continue sequential verification at two cores. Formal batch allocations remain separately capped at eight.
- **Verification / state:** Every repaired-source SHA in verification-tracker-fix.json still matches disk; existing139-test/real CPU bootstrap/static results remain valid. No code change or unnecessary numerical rerun after interruption; only CPU-policy documentation added. No new model loading/training/sampling or SCC submission.
- **Next:** Commit/push the verified logging fix, failed-run record, CPU bootstrap helper and handoff. Keep M2 unmerged pending an explicitly approved GPU retry into fresh results/M2-pixart-gad-setup-tracker-fix and actual completion evidence. No E10.

## 2026-10-17 16:40 UTC — M2 disabled-tracker bug fixed and real CPU startup verified

- **Work unit / branch:** Continue unfinished `M2-pixart-gad-setup` from clean5a40961, user says fix it. No SCC submission in this repair; no new experiment, dependency, training config, split, threshold or evaluator.
- **Fix / scope:** Hash-guarded adapter maps CLI args.report_to="none" to Python None for Accelerator.log_with; other tracker selections remain unchanged and source/anchor checks still fail closed. External GAD code untouched. Regression evaluates the actual instrumented keyword expression for none/wandb/tensorboard.
- **Integration evidence:** New scripts/active/check_m2_bootstrap.py runs the actual pinned upstream main on CPU with real accelerate0.32.0, FP16 smoke flags and disabled tracking. It reaches first encoder-loading hook after real Accelerator/seed/scheduler initialization, then deliberately stops before every pretrained factory; tracks no external service and verifies init_trackers is a no-op. Passed with model loads0, training updates0, external trackers0, affinity/pools2 and inter-op1. This closes the missing constructor integration check that allowed8155029 to fail. CPU kernel-version advisory observed in log; it did not prevent startup. CUDA execution is not claimed.
- **Files / provenance:** README documents repair/bootstrap/fresh-root requirement; jobs/8155029.json preserves sanitized failed-job metadata and log/run hashes. Original result directories and checkpoints/fingerprint rules remain untouched. Added verification-tracker-fix.json stores bootstrap details and source/version/test hashes; prior verification files retained.
- **Verification:** Sequential two-core full suite **139 passed in110.363s**. Ruff lint/format/annotation presence, compileall, batch shell syntax and diff check pass. Core/disk/legacy source/tests/job scripts unchanged. Full optional mypy/pyright unavailable; no new dependency. No pretrained model loads, actual training/sampling, new SCC job or protected data access in this fix.
- **Next:** Commit/push this repair, retain M2 unmerged, report ready for a separately approved GPU retry. Future retry must use fresh M2_RUN_ROOT results/M2-pixart-gad-setup-tracker-fix because changed source correctly rejects old fingerprints. Keep same one>=48GB GPU/eight cores/12h/email/checkpoint settings; update JOB_LOG upon submission. Real CUDA loading/training, timing/memory, OOM recovery and samples remain unverified. No E10.

## 2026-10-17 07:23 UTC — M2 job8155029 failed at Accelerate tracker initialization

- **Work unit / branch:** `M2-pixart-gad-setup`; executed clean f7d1ccaba00b0d2799a3361ce233b9aefec24272. Status request only; no new job or source modification.
- **Actuals / failure:** qacct: start2026-10-17 03:17:48 EDT, end03:19:41 EDT,113s, scc-704.scc.bu.edu, eight slots, failed0/exit_status1. Allocated NVIDIA H200 NVL143,771MiB, driver610.57.04; node inventory lists two, allocation one. Repaired capacity check passed. Pinned upstream main initializes Accelerator with args.report_to="none"; accelerate0.32.0 rejects that string as unsupported logging capability. Failure precedes model loading/training; no OOM, optimizer update, checkpoint, timing or samples.
- **Evidence / verification:** JOB_LOG.md records GPU/start/end/runtime/failure. Saved retry run/attempt/preflight/source/resolved records and scheduler log remain intact. Prior import/parser checks did not instantiate Accelerator, so they missed the integration error; this is a setup failure, not scientific evidence. Documentation diff check only, no redundant numerical rerun.
- **Next:** Repair disabled-tracker normalization (null/empty log_with), test actual CPU Accelerator initialization and upstream bootstrap before another approved run. Preserve both failed attempts and changed-source fingerprints. No resubmission on this status request; M2 incomplete/unmerged, no E10.

## 2026-10-17 07:15 UTC — M2 repaired smoke retry job8155029 submitted

- **Work unit / branch:** `M2-pixart-gad-setup`; repair3b348664cde6cb24f95c54ef3d2f2647290bed0d, original protocol cc6d20f. User explicitly authorizes fix/resubmit; one retry only.
- **Submission / actual state:** Job8155029 submitted2026-10-17 03:02:58 EDT /07:02:58 UTC, held for clean registration. qstat verifies cs505am, GPU>=48GB, eight slots,8GB/core,12h and configured abe email. JOB_LOG contains submission, resources, expected20–45min duration and pending start/end/GPU/runtime.
- **Provenance / verification:** Fresh M2_RUN_ROOT results/M2-pixart-gad-setup-a40-fix avoids bypassing changed-source validation. Failed8153591 data remains untouched and sanitized outcome committed. Source clean at submission; repair10-test/static/syntax verification unchanged. Metadata-only registration; no numerical rerun.
- **Next:** Commit/push registration, verify clean tree, release only8155029 with qrls and report job ID. No background monitoring or further jobs. On next user check collect actual status/results and update logs. M2 remains incomplete/unmerged; full suite before merge; no E10.

## 2026-10-17 05:35 UTC — M2 A40 guard repaired; user-authorized retry prepared

- **Work unit / branch:** Continue unfinished `M2-pixart-gad-setup` from clean04948ea; user explicitly asks to fix and retry. No new scientific experiment, dependency, split, metric or training setting.
- **Repair / reason:** smoke.validate_gpu_memory accepts >=44GiB reported usable memory while retaining scheduler gpu_memory48G. Observed nominal48GB A40's46,068MiB passes;40GiB/smaller fail. Previous47GiB cutoff incorrectly stopped job8153591 before model loading; actual training capacity is still unknown. Runtime single-GPU/scheduler checks and registered OOM order unchanged.
- **Provenance / scripts:** Add optional M2_RUN_ROOT forwarding in the batch script; retry into fresh `results/M2-pixart-gad-setup-a40-fix`. Do not bypass old-source fingerprint rejection or alter/delete original results. Commit sanitized failed-job record jobs/8153591.json, README reattempt instructions and verification-a40-fix.json.
- **Verification:** Sequential two-core guard:10 M2 tests passed in2.121s, including observed capacity, boundary rejection, recovery and all existing M2 checks. Ruff lint/format/annotation presence, compileall, shell syntax and diff pass. Previous full138-test evidence applies to unchanged tracks; full suite not rerun for this bounded repair and required before merge. No GPU model calls or new job yet; no full type checker installed.
- **Next:** Commit repair, submit exactly one held retry using the declared fresh root, register job ID/resources/time in JOB_LOG, commit/push clean state, release hold. Do not monitor logs in background. Check after20–45min from start or notification. GPU actuals and M2 completion remain pending; no E10.

## 2026-10-17 05:34 UTC — M2 job8153591 failed at GPU capacity guard

- **Work unit / branch:** `M2-pixart-gad-setup`; executed clean commit `e7fa049214b2744684b1f827934747d39d31a747`. User requested status; no new training/sampling/submission or source change.
- **Actuals / evidence:** qacct reports start2026-10-17 00:06:04 EDT, end00:07:17 EDT,73s, scc-218, eight slots, failed0/exit_status1. Log/run.json identify allocated NVIDIA A40,46,068MiB reported, driver610.57.04. Node inventory lists two cards, allocation one. First GAD arm failed before model loading at smoke.py's47GiB memory guard; its single-visible-GPU check had passed. No observed OOM, optimizer update, checkpoint, image grid or science result. Preflight hashes/failed run/attempt ledger persist under ignored results/M2-pixart-gad-setup.
- **Decision / verification:** Record negative outcome and actual GPU/runtime/start/end in JOB_LOG.md. Valid nominal48GB A40 is an intended target; usable-memory threshold is incompatible with this assigned card. Do not interpret this as training-capacity evidence. Existing138-test source evidence unchanged; documentation-only diff check, no unnecessary numerical rerun.
- **Next:** Fix the memory guard with an offline regression for the observed capacity and preserve failed-run provenance when reattempting changed source. User status request does not authorize another job; no resubmission. M2 remains incomplete/unmerged and E10 unstarted.

## 2026-10-17 04:03 UTC — M2 job8153591 submitted on explicit user instruction

- **Work unit / branch:** `M2-pixart-gad-setup`; protocol `cc6d20f`, verified implementation `7e3a6c0`. User now explicitly says submit, superseding the earlier user-submission STOP. Local qsub is actually available despite AGENTS' stale session-access statement; no script/scientific protocol changes.
- **Submission / resources:** Job8153591 (`grmd-m2`) submitted2026-10-17 00:02:56 EDT /04:02:56 UTC, held briefly for clean registration. qstat verifies cs505am, one>=48GB GPU, eight slots,8GB/core,43200s, email abe to configured address and correct repository/cache exports. `JOB_LOG.md` records description, submit time, estimate, recovery, pending start/end/GPU/runtime and expected paths.
- **Verification:** Source tree clean at submission, implementation unchanged from138-test verified7e3a6c0. This is job-registration documentation only; diff check applies, no numerical test rerun. Actual GPU/node/timing/results remain pending; do not claim queued/running/completed without scheduler evidence.
- **Next:** Commit/push registration, verify clean tree, release only job8153591 with qrls. No log monitoring. On user check, collect scheduler/accounting and existing run records, update JOB_LOG actuals and finish M2 only after complete smoke evidence; E10 remains unstarted.

## 2026-10-17 02:36 UTC — M2 prepared and offline verified; STOP before SCC submission

- **Work unit / branch:** `M2-pixart-gad-setup`, base DOC2 merge `238afd2`, pre-implementation protocol commit `cc6d20f`. Pulled main and read all five GAD notes before M2. HF_HOME is the user-approved `/projectnb/cs505am/students/dbeeby/hf_cache`; no SCC job submitted, no real model loading/training/sampling, no E10 or merge of unfinished M2.
- **Files / preparation:** `src/guidance_benchmark/pixart/` annotation policy, pinned-source instrumentation, atomic recovery, cache preflight and SCC smoke/sampling adapters; `scripts/active/` fetch/env/schedule/batch entrypoints; `configs/pixart/` and M2 spec/README/schedules/manifests/verification/environment freeze; `docs/PROVENANCE.md`. GAD pinned to f49dfd7f33eec1cbe107fa3e4929ca323632471c, unmodified in ignored third_party. Separate .venv-t2i built, teacher/GAD/tiny-VAE pinned snapshots cached. Official COCO annotation ZIP fetched through certificate-valid S3 path (custom host TLS failed); no images/test data. Prepared counts copied from generated manifest: {"confirmation": 256, "selection": 256, "train_prompt": 591753}. Confirmation is prepared/hashed only; preflight/smoke never reads its contents.
- **Dependency decision:** User-authorized separate T2I stack pins torch2.8.0/torchvision0.23.0 cu126, diffusers0.35.2, transformers4.57.1, accelerate0.32.0, NumPy1.26.4, remaining direct dependencies and full installed freeze. Import verification exposed the resolver's newer PyArrow requiring NumPy2; PyArrow21.0.0 satisfies datasets>=21 and imports with NumPy1.26.4. An interim20.0.0 imported but failed pip check and was replaced. Final upstream imports/parser/offline cache preflight and pip check all pass. Legacy environment/requirements untouched; no editable legacy install in T2I.
- **Code-derived decisions:** Upstream LR flag sets fake LR and student LR is divided by5; pass2e-5 for declared student4e-6. Hash-guarded in-memory instrumentation wires optimizer betas(.9,.999), skips unused GAD passes at lambda0, disables preview/validation side work, replaces incomplete upstream save/load hooks. Two-model/two-optimizer/scaler/scheduler/RNG/batch-position checkpoints every5 updates plus final20 use two atomic slots and reject source/config/software/model/data mismatches. Resume at a completed boundary cannot take an extra update, including batch32 fallback. All OOM attempts retained; matched arms use the same cumulative fallback variant. Full code/licence/config caveats in M2 README and PROVENANCE, including unresolved TDM derivation licence.
- **Schedule / reporting:** Primary upstream900-axis student [899,674,449,224] has four hidden teacher evaluations per interval; separate1000-axis model-card DPM path is explicitly different. Schedule JSON regenerates from committed helper/config without models. No assumption about public checkpoint training schedule/quality. Training records synchronized compute latency, peaks/T5 placement/rates/skipped optimizer updates; job records driver/resources/IDs/history and UTC times. Planned three individual eight-image grids plus combined grid and per-image hashes/timings; twenty-update TDM images have no quality claim.
- **Verification:** Final source snapshot unchanged through sequential two-core guard suite: **138 passed in 101.065s**, including nine M2 tests and all129 existing tests. Ruff lint/format, explicit annotation presence (ANN001/201/202), compileall, three shell syntax checks and diff check pass. Full optional ANN401 flags the intentionally dynamic upstream adapter signatures; no full mypy/pyright installed or claimed. `verification.json` records commands/hashes/versions; synthetic CPU two-model optimizer/RNG recovery and checkpoint interruption/integrity/mismatch, deterministic split/leak/idempotency, fallback order, grid rendering, schedules and instrumentation covered. All core/disk/legacy source/tests/job scripts byte-identical to main238afd2.
- **Limits / exact next step:** GPU memory, iteration latency, CUDA FP16 resume, actual OOM fallbacks, node-driver compatibility and real image pipeline remain unverified. CUDA module user-selected/TBD; no module invented. Estimate20–45min after job starts, about0.33–0.75 GPU-h including unmeasured overhead, not a measurement; request one>=48GB GPU/eight cores/12h, begin/end/abort email dbeeby@bu.edu. Task Part4 explicitly says STOP before user submits. Commit/push this branch, present exact command from M2 README, obtain user job ID/log, then update JOB_LOG/actuals and finish/merge M2 before E10. No job ID or result fabricated.

## 2026-10-17 — M2 allocated: pinned PixArt/GAD setup, no submitted job

- **Work unit / branch:** Allocate `M2-pixart-gad-setup` from clean fast-forwarded main `238afd2`; all DOC2 notes read before M2. User supplies cache preference under their cs505am storage; choose and create `/projectnb/cs505am/students/dbeeby/hf_cache` (explicit sandbox permission) and pass it via HF_HOME.
- **Protocol / acceptance:** Register `experiments/M2-pixart-gad-setup/spec.md` before implementation/smokes:20-iteration matched +/-GAD timing/memory pipeline, frozen COCO annotation prompt policy, eight-prompt grids, ordered OOM fallback, validated atomic recovery. No scientific guidance/evaluation, response model, confirmation/test or SCC submission.
- **Provenance / dependencies:** Git remote verifies GAD full SHA `f49dfd7f33eec1cbe107fa3e4929ca323632471c`. External checkout only in ignored third_party/GAD; no copied training code in src, TDM licence gap retained. Separate .venv-t2i and user-authorized pinned T2I dependencies; legacy environment unchanged. Model/CUDA/runtime evidence still pending.
- **Next:** Commit protocol, fetch/read pinned upstream, implement/test setup/data/smoke adapters and exact schedule account, prepare batch script and stop for user submission. Do not start E10 or merge unfinished M2.

## 2026-10-16 — DOC2: GAD background research notes committed

- **Work unit / branch:** `DOC2-gad-research-notes`, from main `7c399ae`; docs-only, added at the user's request.
- **Files:** `docs/research/gad/` holds the README index, `report.md`, `paper_method_experiments.md`, `code_availability.md` and `single_gpu_feasibility.md`. They cover the GAD paper (arXiv 2606.01651), public code/weights (`Hannah1102/GAD`, `Hannah1102/GAD-PixArt-XL-2-512x512`), the TDM licence gap, COCO vs JourneyDB prompts, and single-GPU 48 GB feasibility.
- **Caveats:** this is literature/code review only, with no runs. Wall-clock and memory figures not quoted from the paper are estimates that M2 must measure. The paper does not state the GPU count, global batch or CFG scale.
- **Verification:** docs-only; no code, results or protected files touched.
- **Next:** M2 PixArt setup reads these notes. `HF_HOME` is still to be supplied by the user.

## 2026-10-16 — DOC1 merged and verified; next-stage inputs pending

- **Work unit / branch:** `DOC1-close-mnist-track`; result `9ca8c5a`, merge `f1bbd92e86fd21b07b577b4c92875b970ba4154a`. Housekeeping already merged as `f7e256d` and published via `bb2404d`.
- **Verification / state:** Merged main tree exactly equals the verified DOC1 tree; diff check passes. Docs-only change preserves execution code and all historical evidence.17 copied rows/seven source digests/local links verified; prior129-test full-suite evidence applies to byte-identical code. No new job, model call, dependency or protected archive access.
- **Next:** Publish this merge-reference handoff to main and the DOC1 branch. M2 PixArt setup is next, not built yet: the required GAD background notes are missing from their task-specified paths, and HF_HOME must be supplied by the user. Pending asynchronous question requests both. Do not start E10 or submit any SCC job. Preserve the presentation branch and all results.

## 2026-10-16 — DOC1 verified: MNIST track closure documented

- **Work unit / branch:** `DOC1-close-mnist-track`, clean base `bb2404d`; docs-only acceptance met.
- **Files / outcome:** `docs/decisions/0001-close-mnist-track.md`, research-plan closed MNIST sequence/PixArt spec-pending stage, STAGES disk Stage4 complete through E5 and real-image Stage4 pending PixArt. Decision preserves E9 RF unguided pass versus failed guidance, DDPM failure, all earlier negatives, E9 preregistration, original population/sample std discrepancy and bounded reopening conditions.
- **Verification:** Under sequential two-core guard,17 copied numerical rows exactly match committed summaries, seven source SHA-256 values match current and base Git blobs, all local document links resolve, diff check passes. Source/tests/scripts and experiment/analysis records are byte-identical to the reviewed merged baseline; existing full129-test/Ruff evidence remains valid. No code changes or unnecessary model/test reruns for this docs-only unit. No existing archive/weight reads, dependencies or scheduler jobs.
- **Next:** Commit and merge DOC1 as authorized, verify identical main tree, record merge reference and publish. Before M2, obtain the task's required GAD background notes (named reports file and research_notes directory absent; broader Markdown filename search found neither) and the user-provided HF_HOME path. An asynchronous text question is pending; M2 has not started and no download/run is authorized by this docs merge.

## 2026-10-16 — DOC1 allocated: close MNIST and record the next real-image stage

- **Work unit / branch:** Allocate `DOC1-close-mnist-track` from clean published main `bb2404d`, after approved REFACTOR2 merge `f7e256d` and verified handoff.
- **Scope / acceptance:** Docs only: decision0001 covers E6–E9/A5–A7 with programmatically copied committed-report rows, preserves the RF teacher versus guidance distinction, E9 preregistration and population/sample std disclosure, reasons for moving to PixArt and bounded reopening conditions. Research plan closes MNIST and marks PixArt spec pending; STAGES marks disk Stage4 complete via E5 and real-image Stage4 pending PixArt headroom.
- **Preservation:** No code, experiment/analysis artifacts, evaluators, thresholds, splits, dependencies or jobs changed. Source digests in decision record; no model/runtime archive/confirmation/test reads.
- **Next:** Check every copied row/source digest, Markdown links, unchanged code and diff; retain the existing129-test evidence for byte-identical code, commit/merge/publish this docs-only unit. M2 awaits the named background notes/cache location and its own unit.

## 2026-10-16 — REFACTOR2 merged and verified

- **Work unit / branch:** `REFACTOR2-repo-layout`; user-approved merge `f7e256d4b6ceef06578f5479c5b19017d7a8629a` of reviewed branch `120c6fd` (result `1a053e4`).
- **Verification:** Main tree exactly matches the reviewed/verified unit tree; diff check passes and all129-test execution-source hashes remain unchanged. Existing lint/format/two-track numerical equivalence evidence applies; no unnecessary numerical rerun for a documentation-only approval/merge.
- **Next:** Fast-forward this merge-reference handoff to main and publish both branches. Start DOC1 from clean updated main; retain tags, all artifacts and presentation branch. No SCC submission or protected data access.

## 2026-10-16 — REFACTOR2 merge approved

- **Work unit / branch:** `REFACTOR2-repo-layout`; reviewed result `1a053e4`. User explicitly approves the required merge stop.
- **Verification:** Clean branch matches origin; main remains remote-verified `d9b7272`. Every full-suite source/test digest still matches the129-test verification record; final paired smoke hashes and static checks remain valid. No execution changes since review.
- **Next:** Commit approval handoff, merge without rewriting history, verify identical main tree, record merge reference on this unit branch, and publish main. Then start DOC1 from clean merged main. No jobs, downloads or protected data access.

## 2026-10-16 — REFACTOR2 verified; STOP for merge approval

- **Work unit / branch:** `REFACTOR2-repo-layout`; implementation `0219e64`, final verification-tool source `6549d028cd8ddd3c6948e4126b2c98efe40db0af`. Main remains `d9b7272`; presentation branch untouched. No DOC1/M2/E10 work started.
- **Outcome / files:** Core/disk/legacy MNIST layout complete. Inventory136 original files (core=15, disk=41, mnist-legacy=80, dead=0); full classification/import/job table, before/after trees, path-pin audit, source/export map and review at `docs/housekeeping/`. All16 annotated reproduction tags documented in `docs/REPRODUCING.md`; A4/A6 are disclosed source snapshots, A2 abandoned presentation skipped. Root CPU guard retained by AGENTS requirement; recursive package root retained because it already covers subpackages.
- **Verification:** Final sequential two-core full suite **129 passed (102.328s)**; source/test/guard bytes verified unchanged since suite execution. Import/help checks include legacy and archived helper parsers, no-input closed-run rejection, original pinned Git blobs and relocated-tree failure. Ruff lint/format/annotation, compileall, all12 shell syntax and diff checks pass. Full static type checker unavailable; no dependencies installed.
- **Numerical comparison:** Identical final-driver pipelines at detached pre-layout tag vs current source; disk SHA `613db418e7457a35a02456d6abec645620798cb3f6463c9d7843df8454acb20e`, MNIST SHA `f31cbdc477662b59ba4cfb8436764048a6e90878df75d4c7545d30ff28f0a8bc`. Arrays, model/RNG states/history and numerical metrics hashed; timing/provenance excluded. Exact commands/config/code hashes, seeds/software/UTC durations/CPU limits in `smoke-comparison.json` and individual records; all source hashes stable during comparisons. First dirty state after outputs reflects verification records, not changed execution source.
- **Preservation / limits:** All74 historical records audited: non-Python artifacts unchanged, specs/summaries only STATUS headers. Original executable modes restored. No existing datasets/weights, real confirmation/test archives, model downloads, full training or SCC jobs accessed/executed; JOB_LOG unchanged because no scheduler submission. Cross-hardware formal replay not performed or claimed.
- **Next / required reply:** Commit/push final evidence and tags; STOP before merge exactly as requested by `agent-prompt-housekeeping-and-pixart.md:136`. Ask user to review classification, trees, tags and verification and approve merging. Only then merge/verify main and start DOC1.

## 2026-10-16 — REFACTOR2 final code verification and comparison-driver cleanup

- **Work unit / branch:** `REFACTOR2-repo-layout`, implementation `0219e64`; no merge and no later unit started.
- **Verification:** Final sequential two-core full suite **129 passed in102.328s**, including package imports, all help parsers, archived helper help, early closed-run rejection before archive/weight access, original frozen-blob validation and live-tree rejection. Prior comparison matched disk and MNIST numerical digests at the exact detached pre-layout tag and modern tree.
- **Final cleanup:** Restore original executable bits on relocated scripts. Refine the standalone comparison fixture to use the correct response channel axis and record UTC/software/seeds; rerun both old/new comparisons with the identical final driver before collecting final evidence. Broaden inventory to include flat/package test-helper imports and source-pin occurrences; no numerical package changes after the full suite. Ruff/compile pass.
- **Records / limits:** Readme/reproduction/review tables document all paths, tags and A4/A6 limitations. All original non-Python historical records remain unchanged except requested STATUS headers. No runtime data/checkpoint read, new dependency, SCC job or scientific threshold change.
- **Next:** Commit this verification-tool/metadata cleanup, perform the final sequential comparisons/static/artifact checks, save verification.json, commit/push branch plus tags, and STOP for merge review as requested in the task file.

## 2026-10-16 — REFACTOR2 implementation ready for final numerical comparison

- **Work unit / branch:** `REFACTOR2-repo-layout`; base/tag `repo/pre-layout` at `d9b7272`. Historical annotated tags E1–E9 and A1/A3–A7 created before moves; A4/A6 source-snapshot caveats and skipped A2 documented. Root user task file retained unchanged.
- **Changes:** Shared device/model/persistence/provenance/plotting/statistics exports in core; disk reference code retained as disk; MNIST modules/tests under legacy/mnist; thin public CLI and root CPU guard retained. Archived job scripts name historical tags and stop before input/environment access. Closed formal loaders/commands reject relocated sources; fresh synthetic source lookup resolves new paths. No hash pins or registered metrics/seeds/gates changed.
- **Records:** Only STATUS headers added to experiment/analysis specs/summaries; 74 historical records audited (JSON/PNGs unchanged). Superseded plans moved unchanged to docs/archive. README/STAGES/packaging map updated; full inventory, path-pin audit, relocations and reproduction guide saved. Original frozen checks now additionally verify original Git blobs and reject the relocated tree; assertions not weakened.
- **Verification:** Sequential two-core suite129 passed107.906s after fixing two relocated test imports; subsequent formal-boundary/helper argument-parser additions pass both entrypoint tests1.657s. Ruff lint/format pass for src/tests/scripts/experiments. Final full-suite rerun and identical-driver pre/post numeric comparisons still pending; no type-checker dependency installed. No real archives/models, formal training or SCC jobs used.
- **Next:** Commit implementation, run final sequential verification/smokes from committed source and save hashes/results, then push review branch/tags. STOP before merge for user approval; DOC1/M2/E10 remain unstarted.

## 2026-10-16 — REFACTOR2 allocated: behavior-preserving layout and historical reproduction

- **Work unit / branch:** Allocate `REFACTOR2-repo-layout` from remote-verified main `d9b7272`; user task file preserved. Earlier interrupted sessions left only inventory drafts; no scientific run or source move completed.
- **Scope / acceptance:** Inventory all requested files/import and job edges, tag completed historical runs before moves, organize core/disk/legacy MNIST, preserve artifacts and frozen pins, maintain entrypoints and tiny pipelines, run full sequential two-core verification. Stop before merge for explicit review; do not start DOC1/M2/E10 yet.
- **Files / decisions:** `docs/housekeeping/` inventory and review, `docs/REPRODUCING.md`, source/scripts/tests layout, archive superseded plans, README/STAGES/package metadata. Historical pins must reject relocated sources. No dependencies, heavy jobs, model downloads or protected data access.
- **Tag caveat:** A4/A6 lack clean execution snapshots in UPDATES: use explicitly labeled result/source snapshots, never invent execution commits. A2 is an abandoned presentation allocation and is skipped. Historical reproducibility limitations remain disclosed.
- **Next:** Finish pre-move tiny synthetic baseline checks, move code/imports with documented shared exports, verify unchanged numerical hashes/full suite and commit/push review branch. User must approve the merge per the supplied task STOP marker.

## 2026-10-15 — A7 complete: saved guidance tradeoff documented

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; scope `5621cff`, implementation `fe99436`, clean final collection `c40db4c`. No model/evaluator calls in analysis; no dataset/checkpoint/confirmation/test access or new scheduler job.
- **Findings:** At largest-CSR setting t0.3-s0.1, CSR 0.078000→0.141333, quality 0.807333→0.622000; confidence-pass change -0.128000, membership change -0.110667. Confidence-only is the largest lost-quality stratum averaged over all settings; strong guidance harms both components. Late weak guidance preserves quality with negligible CSR gain. No nonfinite outputs. Saved endpoints do not identify an internal-gradient bug or establish more epochs as the fix. Rounding-edge quality failure disclosed separately from independently failing CSR gain; E9 frozen gates unchanged.
- **Files:** `analysis/A7-e9-guidance-diagnosis/summary.md`, detailed per-seed/component/paired/class `report.json`, two all-setting plots, twelve fixed first-six paired grids, source/output manifest and verification.json; reusable file-only source/static tests. All39 RF saved output pairs validated against committed E9 pins; DDPM report-only context.14 PNGs at300dpi/white background; reviewed corrected target/prediction/status labels. No changes to E1–E9 execution paths. Research plan links diagnosis.
- **Verification:** Final sequential two-core full suite **127 tests passed (105.764s)**; plot-spacing-only adjustment subsequently verified by successful clean-source file collection and visual review. Ruff lint/format/annotation and compile pass; full static type checker unavailable. Hash manifest checked for every permitted input/output; analysis started with clean source and CPU affinity2. Sample std in A7 explicitly distinguished from E9 population std.
- **Commit / merge:** Final results `158554a`; merge `a8aeef3b30928fe5c9509dd546f2a00a18ba9bd0`. Main tree matches the reviewed A7 result tree; output-manifest hashes verified after merge. This branch handoff records the merge and fast-forwards main.
- **Next:** Stop: diagnosis saved; no automatic repair/training/guidance/confirmation run. A future change requires a separate preregistered protocol and user authorization.

## 2026-10-15 — A7 saved diagnosis collected; final figure review

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; analysis execution `fe99436`, source tree clean before outputs; affinity/pools2.
- **Evidence:** Read only pinned39 RF NPZ/JSON pairs, E9 report/state/manifest. All paired identities/targets/teacher hashes and reconstructed quality/CSR/components/histograms agree; no nonfinite outputs. Save report, all-setting summary, two trend/transition figures and twelve first-six paired grids.
- **Findings:** Confidence-only is the largest lost-quality stratum averaged over settings; both confidence and membership deteriorate with strong guidance. Late weak guidance preserves quality but barely changes CSR. A near-floor float32 quality decision is disclosed; that setting independently fails CSR, so the handoff failure does not depend on rounding. No claim identifies internal gradients or proves that more training fixes this.
- **Visual correction / next:** Increase paired-grid height/padding after review found cramped second-row labels; this changes plotting only. Commit collected evidence/code, finish current sequential verification, regenerate figures from committed clean source, then commit final manifest and merge. No models/evaluator calls in analysis, no archives/checkpoints read, no SCC/new jobs.

## 2026-10-15 — A7 file-only diagnosis implemented and verified

- **Work unit / branch:** A7 / `A7-e9-guidance-diagnosis`; scope registration `5621cff`, prior E9 merge `12fa2cc`.
- **Files / behavior:** New `guidance_saved_diagnosis.py` and static-array tests. Pinned39 RF output pairs (three controls plus36 guided), quality-component reconstruction, fixed-seed row pairing, quality/CSR/match losses and gains, class histograms and all-setting plots/first-six grids. Frozen gate decisions use original unrounded JSON means; no model/data/checkpoint imports or reads in analysis.
- **Verification:** Sequential two-core full suite127tests passed87.979s; final report/metadata-only refinements followed by all3 targeted tests passing0.251s. Ruff lint/format/annotation checks and compile pass. Existing full static type checker unavailable; no dependencies added. No actual output analysis executed yet.
- **Discrepancy:** E9 spec says sample std but frozen engine computes population std. A7 explicitly uses sample std and labels original convention; preserve E9 means, artifacts and frozen decisions. Near-floor float32 rounding is reported separately from genuine CSR gate failure.
- **Next:** Commit code, then run file-only collection from clean source under two-core guard; inspect figures, save generated evidence and limitations, commit/merge. No SCC job, training, sampling, evaluation, new settings or protected archive access.

## 2026-10-15 — A7 registered: saved E9 guidance diagnosis only

- **Work unit / branch:** Allocate A7 / `A7-e9-guidance-diagnosis` from clean main after E9 merge `12fa2cc1da95d86c9454b2733ddf68713f2afa96`. Completed E9 source124-test hashes verified; result branch published.
- **Scope / acceptance:** User authorizes only saved-output diagnosis and saving findings. Register fixed all-setting RF component, paired-row transition, class and first-six grid analysis in `analysis/A7-e9-guidance-diagnosis/spec.md`. DDPM report-only context. No model/evaluator calls, new samples/training, dataset/confirmation/test/checkpoint reads or scheduler jobs.
- **Next:** Implement/test file-only reader and reporting, commit code then collect from pinned E9 outputs under two-core guard. Save all-setting evidence/limits, verify, commit and merge A7. No new dependencies or scientific changes.

## 2026-10-15 — E9 final merge before authorized saved-output diagnosis

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; completed result `6298854`. User requests saved-output diagnosis only.
- **Verification:** All execution/test/helper hashes still match the124-test full-suite record; subsequent changes only results/docs. Both150-epoch histories, preserved100-epoch prefixes/controls and66 unit pairs verified. No need to repeat unchanged numerical checks.
- **Next:** Merge completed E9, record merge reference, then allocate A7 for saved RF guidance component/paired-transition diagnosis. No new run, model/evaluator call, training or protected archive read.

## 2026-10-15 — E9 completed: RF teacher passes, guidance handoff fails

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; clean executed `293247e5a6f92ba95d2b54f1bb97cb2d04b3597b`, job8131672.
- **Outcome:** RF epoch150/100steps unguided quality 0.807333 ± 0.001886 passes teacher quality/coverage, paired quality gain +0.032667. All12 RF guidance settings fail the frozen combined gates: maximum CSR gain 0.063333 (<0.10), with quality 0.622000 at that setting. DDPM best150-epoch quality 0.776667 ± 0.008994 (100steps) stays below0.80; its guidance skipped. Run status `development_no_eligible_teacher_guidance` refers to joint handoff, not RF unguided eligibility. No real confirmation/test archives or response training.
- **Resources / actuals:** Oct15 11:40:46–13:31:22EDT;6636s (1h50m36s), one Tesla V100-SXM2-16GB on scc-202,8cores/32GB/12h request, actual affinity/pools8 and inter-op1. Scheduler failed0/exit0; no restart required. Both trajectories reached150, preserved first100 history and full continuation state.
- **Files / verification:** JOB_LOG actuals, generated E9 summary/result-manifest, README/research plan completed state. Saved report/selection/source hashes, both150-epoch histories, four snapshot hashes and all66 JSON/NPZ output pairs checked using file-only reads; no model/evaluator/archive decoding. Existing124-test evidence applies to unchanged execution code. No new source/dependency/gate/split changes or new run.
- **Next:** Commit/push completed result record; leave E9 branch for review. No automatic follow-on, confirmation or threshold relaxation. Discuss a separately preregistered RF guidance diagnosis/repair before further training.

## 2026-10-15 11:38 EDT — E9 submitted; register then release

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; spec `b9d6789`, tested implementation `36c3227`. User explicitly authorized fifty more epochs, both families100→150.
- **Job / resources:** SCC accepted held `8131672` at11:38:33EDT. qstat confirms1GPU>=16GB,8cores/32GB/43200s, emailabe to configured address. JOB_LOG records submit time, checkpoint/report paths, estimate and pending actual GPU/start/end/runtime. No duplicate training job was present.
- **Verification / limits:** Parent-only guarded preflight passes all artifact/source hashes and confirms optimizer/global39100, next101, one CUDA RNG state for both.124-test/tiny-smoke/lint evidence applies to unchanged execution code; only registration docs change. No formal training while held; real confirmation/test access remains unauthorized. Estimated2–4h after scheduling from saved E8 timings; outcome and CUDA continuation pending.
- **Next:** Commit/push registration, verify clean tree, release8131672 and check initial scheduler state once; no continuous logs/monitoring. Keep branch/source stable while running. At user's next check-in record progress or actual completion/GPU/runtime, and report all outcomes without changing gates.

## 2026-10-15 — E9 verified and ready for approved submission

- **Work unit / branch:** E9 / `E9-mnist-150-epochs`; preregistration `b9d6789`, E8 merged `2542589`/handoff `d0ed4fe`.
- **Files / behavior:** New `capacity_extension.py` and SCC script reuse unchanged E8 training/evaluation engine through a separate bounded config and validated state-import adapter. Both full epoch100 states continue101–150 in an isolated root; current model/AdamW/EMA/RNG/global step/history preserved. Epoch100 control bytes retained; generated paired100→150 metrics and explicit parent/source/spec lineage. Atomic per-epoch recovery, idempotent import and cached replay. Default has no confirmation flag and always stops before real confirmation.
- **Verification:** Sequential two-core full suite **124 tests passed (94.848s)**, including tiny synthetic end-to-end continuation/interruption/replay. Both-family continuation matches uninterrupted model/EMA/optimizer/RNG exactly; mismatches, corrupted parent/child fingerprints, interrupted import and CUDA RNG count rejection tested. Frozen E1–E8 paths all match. Parent-only preflight verifies both checkpoint hashes, next_epoch101, optimizer/global39100 and one CUDA RNG state. Ruff lint/format/annotation checks, compile/shell/diff pass. Full static type checker unavailable; no dependencies added. Evidence in E9 verification.json, parent-preflight.json and ignored runs/e9-verification.log.
- **Compute / limits:** Saved E8 timings generate2.06GPU-hour unguided planning estimate;3.43 including heuristic conditional guidance allowance, on comparable V100. Plan2–4h after scheduling,12h maximum,1GPU>=16GB/8cores/32GB/email bea. Cross-GPU numerical identity, actual GPU continuation and quality improvement remain unverified. No real confirmation/test archive opened.
- **Authorization / next:** User explicitly authorizes training fifty more epochs and prior direct SCC submissions; use verified SSH access despite stale AGENTS note that this session cannot reach SCC. Commit/push tested code, submit held, record JOB_LOG/UPDATES then release from clean tree. No continuous monitoring or automatic confirmation/submission.

## 2026-10-15 — E9 preregistered: fifty-epoch exact continuation

- **Work unit / branch:** Allocate E9 / `E9-mnist-150-epochs` from clean merged main `d0ed4fe`; E8 merge `2542589`.
- **Authorization / protocol:** User authorizes both teachers100→150. Register spec before implementation/execution: preserve optimizer/model/EMA/RNG, settings, frozen E6 evaluation and paired seeds; isolated child lineage and epoch100/150 comparison. Existing E1–E8 sources and parent checkpoints remain immutable. Default stops before real confirmation even on development pass.
- **Budget / next:** One GPU>=16GB, eight cores/32GB/12h, begin/end/abort email. Measure cost from E8 histories; initially2–4h unguided, longer if guidance is eligible. Implement/test the validated bridge sequentially at two local cores, then submit only tested clean code and register job. No confirmation/test access or dependency additions.

## 2026-10-15 — E8 merge approved before E9 continuation

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; completed result commit `d3e8fa3`. User now authorizes fifty more epochs for both families, registered separately as E9 after merging E8.
- **Verification:** Sequential two-core guarded full suite: 119 tests passed in84.392s. E8 negative results, frozen sources and original epoch100 artifacts retained. No additional model run or protected data access.
- **Merge:** `2542589157dc3a5bd069090aaa303b4fa1a43eb2`; main matches the verified E8 tree. This handoff records the merge before fast-forwarding main.
- **Next:** Preregister E9 exact optimizer/EMA/RNG continuation to150 in a separate branch. Twelve-hour/eight-core SCC budget and email retained; confirmation still requires separate approval.

## 2026-10-15 — E8 completed; quality improves but development gate fails

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`, current clean executed `6a95d036a1be95cd44b0707997f2fce1c885d13a`.
- **Outcome:** Job `8118391` completed successfully, scientific status `development_no_eligible_teacher_guidance`. Best development summaries generated from JSON: flow epoch100/100steps quality 0.774667 ± 0.010873; diffusion epoch100/250steps quality 0.765333 ± 0.005249. Both below unchanged0.80 floor; all guidance grids skipped, null selections, no confirmation or response run. This joint architecture/optimizer/sampler repair improves observed quality over E7, but does not isolate a causal capacity benefit or establish a passing handoff.
- **Files / artifacts:** Generated `summary.md`, `result-manifest.json`, JOB_LOG actuals, root/E8 README and research-plan completed outcome. Full ignored report retains all15 candidates/three generation seeds, uncertainty, work/metrics and source/input/config provenance. Verified both100-epoch histories, all6 milestone hashes and all45 unit JSON/NPZ hashes. No model calls or archive decoding needed to record results.
- **Resources / actuals:** Tesla V100-SXM2-16GB on scc-203; Oct15 02:33:29–05:47:18 EDT,11629s (3h13m49s), scheduler failed0/exit0. Actual CPU affinity8, intra-op8/inter-op1 and BLAS/OpenMP8 recorded. No twelve-hour timeout or restart required. CPU-derived forecast was conservative; use measured3.23GPU-hours for this unguided-only run, not a forecast for unexecuted guidance/confirmation.
- **Verification / limits:** Scheduler and clean run context agree; source hashes and caches match. Existing119-test verification applies to execution code; later change only walltime metadata/request. Documentation-only result collection needs no model/test rerun. No evaluation procedure or frozen threshold/split changes. Real confirmation/test archives remain unopened.
- **Next:** Commit/push complete negative result record on E8 for review. No automatic follow-on run, gate relaxation or new experiment. A separate preregistered diagnosis would be needed before another repair; await user's instruction. Keep branch unmerged during this results review.


## 2026-10-15 02:27 EDT — E8 submitted held; approved twelve-hour budget

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; tested implementation `6db2ae1`, preregistration `ddafee1`.
- **Authorization / job:** User explicitly approved submission and emphasized restartability, then requested the available twelve-hour window. SCC accepted held job `8118391` at 02:23:41 EDT; no training started during registration.
- **Resource correction:** Original four-hour cap was a planning choice, not SCC's maximum. Official BU docs list default12h/sharedGPU48h; live `academic-gpu` queue has `h_rt=48:00:00` and includes `cs505am`. Update E8 script, pre-run compute spec, README and recorded walltime metadata to12h. An initial partial qalter replaced resource fields; restored the complete list while held. Final qstat verifies `hqw`, oneGPU>=16GB/eightcores/32GBRAM/43200s and email `abe`. No science/config/evaluator/gate changes.
- **Files / verification:** JOB_LOG and UPDATES, `scripts/run_e8_scc.sh`, E8 spec/README, metadata-only walltime constant in `capacity_experiment.py`. Existing119-test record and all protected pre-E8 paths verified; restart tests already cover both families' optimizer/EMA/dropout/global/loader/noise RNG and mismatch/corruption rejection. Resource-only follow-up passes Ruff check/format, compile, shell syntax and diff checks; no additional training/sampling smoke repeated. Earlier generated smoke evidence retains its source hashes/historical four-hour note rather than being rewritten.
- **Persistence / limits:** Atomic bounded epoch checkpoints and completed-unit caches; same-script resubmission validates inputs/config/source/spec and resumes. Queue `rerun=FALSE`: this is application-level restartability, not automatic scheduler relaunch. At most unfinished epoch/unit repeats. CUDA batch128 footprint and runtime remain unmeasured; future check-in uses actual progress. Real confirmation/test access remains unauthorized; default stops before confirmation.
- **Next:** Commit/push registration/resource adjustment, release held8118391 from a clean worktree, verify initial queue state and stop monitoring. Record actual GPU/timing/results only at user-requested check-ins; leave E8 branch open.

## 2026-10-15 — E8 prepared and verified; STOP before formal training

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`; preregistration `ddafee1`, A6 merged (`e7401b3`, main handoff `29b4070`). User CPU clarification applied; no formal/full training or SCC submission.
- **Files / behavior:** New `capacity_unet.py`, `capacity_training.py`, `capacity_experiment.py`, `capacity_smoke.py`, `cpu_budget.py`; guarded check/SCC launchers, tests, spec/README/frozen paths/smoke/verification evidence, root docs and AGENTS CPU rule. No E1–E7 code-path changes; every pre-E8 manifest path verified. Default architecture has **6,469,889** trainable parameters, consistent with explicit base-64 dimensions (not a literal 510M).
- **Protocol:** Independent RF/DDPM, AdamW lr 2e-4/warmup500/clip1/EMA.999, batch128/max100 epochs, exact20/50/100 snapshots; atomic config/source/input-validated optimizer/EMA/RNG recovery. Fixed dev-only Euler50/100 and DDIM50/100/250 selection; frozen E6 classifiers, threshold, bank and gates. Confirmation seeds/target permutation retain unused E7 plan; default stops for separate real-confirmation approval. No official tests or real confirmation read.
- **Verification:** Final sequential TWO-CORE guarded full suite **119 tests passed (80.120s)**; guard tests verify every BLAS/OpenMP pool, Linux affinity and PyTorch inter-op1. Exact interrupted CPU resume for both families covers optimizer/warmup/EMA/dropout RNG, corruption/config/input rejection, zero-guidance/sampler equations, immutable selection/cache and approval isolation. Tiny synthetic end-to-end smoke and cached replay pass; default-size tiny CPU throughput measured only after tests exited. Ruff lint/format and annotation lint, compile/shell/diff checks pass. Full static type checker unavailable; no dependency added. Results/commands/source hashes in `verification.json` and `smoke.json`.
- **Compute:** Latest bounded CPU extrapolation yields **9.84–49.18 conditional GPU-hours** through worst-case development for both families, assuming explicitly UNMEASURED 10–50x CPU throughput plus25% overhead. Confirmation excluded and separately estimated. Tiny-batch scaling, GPU throughput, batch128 VRAM, numerical CUDA recovery and scientific quality improvement remain unverified. Four-hour job ceiling may require separately approved validated resumes; estimate is not an upper bound.
- **Next / stopping point:** Commit/push this separate E8 branch and stop, leaving main with merged A6. Submit command is documented but NOT executed. Ask before any SCC/full job, real confirmation, dependency/protected input/evaluator/threshold/split change or file deletion. Future checks remain sequential at two cores; approved jobs capped at eight.


## 2026-10-15 — E8 CPU budget correction after user-reported crash

- **Work unit / branch:** E8 / `E8-mnist-capacity-teacher`. User reports another session crash from excess CPU use and limits total cores to eight (allocation approximately eight/nine).
- **Change:** New `cpu_budget.py` and `scripts/e8_cpu_guard.py` set every OpenMP/MKL/OpenBLAS/BLIS/NumExpr pool, disable nesting, use one PyTorch inter-op thread and pin all existing/future Linux threads to the allowed affinity subset. Verification/smoke use two CPUs sequentially; SCC uses allocated slots capped at eight. No overlapping test/smoke processes going forward. Persist policy in AGENTS and E8 docs/spec; E1–E7 source paths unchanged.
- **Evidence / limits:** Guard probe confirms affinity `[0,1]`, all eight thread-count variables `2`, PyTorch intra-op `2`, inter-op `1`. Prior test/smoke overlap was too aggressive; the exact crash mechanism is not independently established. New guard tests cover pool/affinity limits and reject over-allocation. Bounded full suite is running alone; bounded smoke follows only after it exits.
- **Next:** Finish sequential guarded verification, regenerate CPU-throughput estimate, commit/push E8 without a full training or SCC job. No protected data/evaluator changes, dependencies, or repository deletions.

## 2026-10-15 — E8 registered; implementation only, no formal run

- **Work unit / branch:** Allocate E8 / `E8-mnist-capacity-teacher` from clean merged A6/main `29b4070`.
- **Protocol:** `experiments/E8-mnist-capacity-teacher/spec.md`; pin pre-E8 paths in `frozen_paths.json`. New independent configurable base-64 residual/attention U-Net; RF/DDPM, AdamW warmup/clipping/EMA, exact milestone snapshots, fixed dev sampler selection and frozen E6 evaluator/threshold/gates. No E1–E7 path edits. Requested dimensions retained; ambiguous approximate parameter count will be replaced by exact instantiated count.
- **Authorization / budget:** Tiny CPU synthetic smoke/tests and implementation only. User explicitly forbids SCC/full training and real confirmation/test access without asking. CLI defaults stop after dev even if passing; confirmation needs a separate approval switch. No dependencies or protected changes. Four-hour SCC script ceiling retained; estimate throughput before asking to run.
- **Next:** Commit spec before implementation/smoke; implement/test and record exact parameter count, CPU throughput and conditional GPU-hour estimate. Stop committed on E8 branch without merging, submitting or full training.

## 2026-10-15 — A6 saved-output diagnosis complete

- **Work unit / branch:** A6 / `A6-e7-quality-diagnosis`; spec `9d8f7c5`.
- **Files / behavior:** New file-only `mnist_saved_diagnosis.py`, three static tests; generated analysis JSON/summary, source/output manifest, component/precision/recall plot and six first-pass/fail grids. All 18 E7 arrays/records and metrics reproduced with hash/config/ID checks; no dataset, checkpoint, confirmation/test or model/evaluator calls.
- **Findings:** Both confidence and membership contribute to rejection; no nonfinite outputs. All predicted classes present with low conditional quality; no complete class collapse. Precision and confidence improve with duration while recall remains high. Full per-class counts/rates and per-seed uncertainty generated in `analysis/A6-e7-quality-diagnosis/summary.md` and `report.json`; deterministic strata include recognizable proxy-rejected digits and distorted strokes.
- **Decision:** Capacity and optimization limitations remain plausible; existing fixed-sampler outputs cannot identify sampler causality. Retain requested base-64 architecture and frozen quality gates for the next joint repair; no evidence supports changing evaluators/thresholds/splits. Architecture parameter-count wording still ambiguous; literal specified dimensions take precedence over an approximate count unless user clarifies.
- **Verification:** Final full suite 108 tests passed; three diagnosis tests pass. Ruff check/format, compile and diff checks pass; available Ruff binary used from shared environment. No installed mypy/pyright/ty/pytype checker found; no dependency added. Analysis records source hashes and dirty analysis working state transparently. Existing suite uses synthetic model fixtures; formal diagnosis uses only saved E7 outputs.
- **Commit / merge:** Results `21101ee`, merge `e7401b3`; clean main is identical to the full-suite-tested A6 tree. This branch follow-up records the verified merge reference and fast-forwards main.
- **Next:** Register E8 capacity/optimizer/sampler repair. No SCC/full job, protected change or confirmation/test access authorized.

## 2026-10-15 — A6 registered; resume bounded research work

- **Work unit / branch:** Allocate A6 / `A6-e7-quality-diagnosis` from clean remote-verified main `e46ee20`; presentation branch remains separate.
- **Scope / acceptance:** User authorizes saved E7-only component/class/trend/grid diagnosis, then a separate capacity-scaled teacher implementation. Register `analysis/A6-e7-quality-diagnosis/spec.md` before analysis; all 18 units, fixed strata and integrity checks. No training, sampling, evaluator calls, data/confirmation/test reads or SCC submission in A6.
- **Decisions / limits:** Diagnose associations without claiming capacity/sampler/training causality. Only saved prediction labels exist for generated classes. E8 architecture parameter-count text is awaiting clarification while independent A6 work proceeds.
- **Verification / next:** Clean main/remote and existing tests inspected; no analysis executed yet. Implement/test, commit clean code, run file-only diagnosis, record results and merge A6 before starting E8. Stop before all formal/full jobs and protected changes.

## 2026-10-14 17:09 EDT — E7 completed and merged; negative duration-study result

- **Work unit / branch:** E7 / `E7-mnist-longer-training`.
- **Summary:** Job `8101277` completed with registered outcome `development_no_eligible_duration_guidance`. Both teachers completed 100 epochs and every exact EMA snapshot/unguided seed evaluation. Quality improves with duration, but all six snapshots fail the unchanged quality floor; every guidance grid prospectively skipped and no eligible selection. Generated all-family/all-epoch metrics and seed variance in `experiments/E7-mnist-longer-training/summary.md`; full paired changes in the JSON report.
- **Files:** Generated summary and SHA-256 artifact manifest, `JOB_LOG.md` actual start/end/GPU/runtime, research-plan negative result and next diagnosis. Frozen execution code/spec/config unchanged; bulky outputs and all checkpoint/recovery files remain ignored with recorded hashes.
- **Provenance / completeness:** Clean executed `2d54202`; Tesla V100-SXM2-16GB on `scc-203.scc.bu.edu`, start/end 15:41:30/16:07:50 EDT, 1,580 seconds (26m20s), `failed=0`, `exit_status=0`. Verified source hashes, both 100-epoch histories, six snapshot hashes, all 18 arm-seed JSON/NPZ hashes and frozen classifier/threshold references. Selections are null; no confirmation artifacts exist. Formal run never opened confirmation; official/disk tests untouched.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-e7-complete-mpl .venv/bin/python -m unittest discover -s tests` — 105 passed (78.825s). Compile/shell/diff checks passed; scheduler accounting matches saved clean context. Remote main `99fee6d`, experiment `2d54202` verified. Recording results used only existing text/JSON/hash reads; no new model calls or formal jobs.
- **Decision / limits:** Duration helps these measured proxies but does not clear the registered handoff. Do not extrapolate improvement into guaranteed success or treat generation-seed variance as training replication. Preserve E6/E7 negative results and quality thresholds. Diagnose saved rejection components/images and training histories before registering an architecture/objective/sampler repair; no response training or automatic new submission.
- **Commit / merge:** Result record `67f4e71`, merge `7a7d6fe`. Main is clean and identical to the full-suite-tested experiment tree; diff checks passed. This branch follow-up records the verified merge reference and fast-forwards main.
- **Next step:** Diagnose existing saved outputs/histories under a separately registered bounded work unit before selecting a further teacher repair. Await user's direction; no new job submitted.

## 2026-10-14 15:38 EDT — E7 submitted; registration before release

- **Work unit / branch:** E7 / `E7-mnist-longer-training`.
- **Summary:** SCC accepted held job `8101277` (`grmd-e7`) from clean pushed implementation `3f53cd4`, under the user's approval for the longer teacher study. Preregistered spec `40e392f`; E6/A5 evidence and gates unchanged.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`; one >=16 GB GPU/eight cores/32 GB RAM, 4h ceiling, estimated 20--60min after scheduling. Epoch recovery and begin/end/abort email to the configured address.
- **Verification:** Full 105-test suite passed; final five E7 tests, compile/shell syntax/diff checks passed. Scheduler confirms project/cwd, GPU/memory/eight slots/14400-second ceiling and `mail_options=abe`. Submission timestamp verified in America/New_York. Tree clean at submission; no formal metrics yet.
- **Next step:** Commit/push registration, release hold and verify initial queue state. Keep branch open while running and await user-requested check-in; then record actual GPU/runtime and all generated outcomes before merging. No automatic response experiment.

## 2026-10-14 — E7 implemented and verified; ready for SCC

- **Work unit / branch:** E7 / `E7-mnist-longer-training`; preregistration `40e392f`, current remote main verified `99fee6d`.
- **Summary / files:** `src/guidance_benchmark/mnist_duration.py`, `tests/test_mnist_duration.py`, `scripts/run_e7_scc.sh`, README and research plan. Continuous RF/DDPM training exports exact EMA at 20/50/100; frozen E6 classifiers, threshold, input hashes, samplers and quality gates. Quality-gated development grids, deterministic longer-duration selection persisted before confirmation, fresh paired confirmation seeds 163/167/173 and target seed 1302. All failures remain reported; no response training.
- **Recovery / provenance:** Atomic optimizer/model/EMA/noise/loader/global RNG every epoch; retained snapshot integrity checks; per-arm/seed raw outputs and JSON caches. Reject source/spec/config/data/checkpoint/selection corruption. Record hardware, scheduler/resources/modules, attempts, software and hashes; documentation-only commits can resume unchanged execution code.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-e7-suite-mpl .venv/bin/python -m unittest discover -s tests` passed (105 tests). Final five E7 tests also passed after extra source/data-corruption coverage. Both teacher families match E6 EMA/training prefixes exactly and recover bitwise; synthetic end-to-end verifies frozen classifiers/threshold, selection-before-confirmation, fresh paired seeds, cached reuse, corruption rejection and failed-development confirmation isolation. Compile, shell syntax and diff checks passed. No separate formatting/lint/type tools configured; no dependency additions.
- **Budget / limits:** User approved one >=16 GB GPU/eight cores/32 GB RAM, 4h ceiling, expected 20--60min after scheduling; begin/end/abort email and epoch checkpoints. Formal results not yet available; generation-seed spread is not training replication. Confirmation and official tests remain untouched by formal E7 so far.
- **Next step:** Commit/push clean source, submit held E7 on SCC, record job ID/times in JOB_LOG/UPDATES, then release and verify initial queue state. Keep branch open until complete results; no automatic monitoring or response experiment.

## 2026-10-14 — E7 registered; implementation pending

- **Work unit / branch:** Allocate E7 / `E7-mnist-longer-training`, clean current main `99fee6d` verified against remote.
- **Summary / files:** User approved the 100-epoch duration study; register `experiments/E7-mnist-longer-training/spec.md` before implementation. RF/DDPM exact EMA snapshots at 20/50/100, frozen E6 classifiers/thresholds/splits/samplers, quality-gated development guidance and fresh confirmation only after eligible longer-training selection.
- **Decision:** Fresh epoch-20 controls share the same training prefix/device. Epochs 50/100 are repair candidates; require quality improvement and unchanged control-quality gates. No architecture/threshold tuning or automatic response run. Generation-seed variance is distinct from training replication.
- **Budget / verification:** One GPU/eight cores/32 GB RAM, 4h cap, expected 20--60min; user approval authorizes the study. Epoch/unit recovery and email required. Specification only; no job yet.
- **Next step:** Implement exact milestone training/evaluation, test, commit clean source and submit/register/release E7.

## 2026-10-14 11:46 EDT — A5 completed and merged

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary:** Job `8089809` completed successfully with registered outcome `real_proxy_lower_bound_meets_gate`. Generated `analysis/A5-mnist-quality-proxy-audit/summary.md` records real membership/bounds and every saved arm's component rates/variance. The real-data baseline supports the quality floor; generated-image rejection remains substantial under both confidence and pixel-membership proxies.
- **Files:** Generated summary and artifact manifest, `JOB_LOG.md` actuals, research-plan next teacher-quality study. Frozen spec and execution code unchanged; report and figure remain ignored with SHA-256 references in manifest.
- **Provenance / completeness:** Clean executed `1a25e12`, 5,000 real development images and all 78 saved E6 units. NVIDIA Tesla V100-PCIE-16GB on `scc-q26.scc.bu.edu`; start/end 11:35:57/11:36:36 EDT, 39 seconds, `failed=0`, `exit_status=0`. No learned-model calls, sampling, training, confirmation/test reads or threshold changes.
- **Verification:** Full supported suite `OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/grmd-a5-complete-mpl .venv/bin/python -m unittest discover -s tests` — 100 passed. Compile/shell syntax/diff checks passed. Accounting agrees with saved clean context. Remote main `624bf5c`, branch `1a25e12` verified.
- **Decision / limits:** Follow the preregistered positive-real-baseline interpretation: register a teacher-quality study with frozen classifiers/proxies and development-only selection before more response learning. Real joint quality is a conservative bound, not a measured confidence conjunction or a perceptual validity guarantee. E6 remains failed.
- **Commit / merge:** Results `849f178`, merge `2f3d560`; clean merged tree/diff verification and identical tested execution tree. This branch follow-up records the merge reference and fast-forwards main. Presentation branch remains separate.
- **Next step:** Specify the bounded teacher-quality study (training duration and/or sampler accuracy) before any new training or generation. No new job submitted during this check.

## 2026-10-14 11:30 EDT — A5 submitted; registration before release

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary:** SCC accepted held job `8089809` (`grmd-a5`) from clean pushed implementation `acf7319`, following the user's `next` request. E6 negative results are merged; no new training or sampling submitted.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`; one >=16 GB GPU/four cores/16 GB host RAM, 15min cap, expected 1--3min. Per-batch recovery and configured begin/end/abort email.
- **Verification / limits:** Full 100-test suite and final four audit tests passed; compile/shell/diff checks passed. Scheduler confirms project/cwd, GPU/memory/four slots/900-second cap and `mail_options=abe`. Clean source before held submission. No actual A5 evidence yet; preserve E6's negative result.
- **Next step:** Commit/push registration, release/verify initial queue state, and await the user's requested check-in. Leave A5 branch open until complete generated audit evidence is recorded and merged.

## 2026-10-14 — A5 implemented and verified; ready for SCC

- **Work unit / branch:** A5 / `A5-mnist-quality-proxy-audit`.
- **Summary / files:** `src/guidance_benchmark/mnist_audit.py`, `tests/test_mnist_audit.py`, `scripts/run_a5_scc.sh`; frozen audit spec. Reproduce every E6 saved unit/target/model/threshold/quality flag, decompose confidence/manifold rejection, compute real-development membership under exact E6 helpers and bound missing real joint confidence conservatively. Emit generated JSON/MD/300-dpi PNG.
- **Recovery / provenance:** Per-real-batch atomic cache with source/spec/data/software hashes and original IDs, integrity/config rejection. Report clean Git/scheduler/hardware/modules/resources and all saved input hashes. No checkpoint loading or learned-model calls; no real confirmation/test reads.
- **Verification:** Full supported suite 100 tests passed; final four audit tests passed after boundary validation. Tests cover rejection categories/denominators, bounds and inclusive arithmetic tolerance, cache reuse/corruption/config rejection, complete synthetic file-only audit with forbidden weight/model/confirmation calls, and saved-unit corruption. Compile, shell syntax and diff checks passed.
- **Limits / next:** E6 remains failed; no threshold tuning or training. Submit the 15-minute-ceiling short SCC analysis (expected 1--3min), register/release the job and await requested check-in before deciding on evaluator or teacher repair.

## 2026-10-14 — A5 registered; implementation pending

- **Work unit / branch:** Allocate A5 / `A5-mnist-quality-proxy-audit`, clean merged main `624bf5c`.
- **Summary / files:** User requests next stage; register `analysis/A5-mnist-quality-proxy-audit/spec.md`. Audit E6's saved rejection components and pixel-gate acceptance of real development images, without any learned-model call or threshold changes.
- **Decision:** Missing real confidence values require bounds, not invented joint rates or independence assumptions. Preserve E6's negative gate. Interpretation chooses evaluator audit vs teacher repair vs an additional frozen real-classifier check.
- **Budget / verification:** Short SCC numerical-analysis job, one GPU/four cores/16 GB RAM, 15min cap, expected 1--3min, checkpoints/email. Specification only; no new run yet.
- **Next step:** Implement/test, commit clean source, submit/register/release A5, then review generated evidence before further training.

## 2026-10-14 — E6 completed and merged

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Job `8070857` finished successfully but failed scientific development calibration: `development_no_eligible_teacher_guidance`. Both classifiers pass; all 26 development arms/three seeds completed. Neither family satisfies quality gates. Generated table in `experiments/E6-mnist-teacher-calibration/summary.md` reports all negative results; no response model or confirmation sampling.
- **Files:** Generated summary and small artifact manifest; `JOB_LOG.md` actuals; research-plan failure and next audit. Execution code and frozen protocol unchanged.
- **Provenance:** Clean executed `32ababf`; A40 on `scc-218.scc.bu.edu`, Oct 13 17:54:24--18:02:38 EDT, 494 seconds, `failed=0`, `exit_status=0`. Ten epochs/classifier and twenty/teacher. Report and output hashes retained. Real confirmation archive remained unopened; official tests untouched.
- **Verification:** Full supported suite 96 passed, compile/shell/diff checks passed; scheduler accounting and saved report agree. Remote main `5ecce5c` and branch `32ababf` verified.
- **Decision / limits:** Do not train a MNIST response yet or interpret proxy rejection as proven illegibility. Next bounded work unit audits real development-image pixel-manifold acceptance and decomposes confidence/manifold rejection from existing generated arrays, without model calls or retraining. Preserve E6's negative gate.
- **Commit / merge:** Results `8d61e62`, merge `97f6682`. Clean merged tree/diff checks and full 96-test verification passed; follow-up records the merge reference and fast-forwards main. Presentation branch remains separate.
- **Next step:** Register A5 quality-proxy audit and submit its short SCC numerical-analysis job under the user's `next` request.

## 2026-10-13 17:44 EDT — E6 submitted; metadata registration

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Submitted held job `8070857` (`grmd-e6`) via SCC login node from clean, pushed implementation `084de5a`, under the user's `ok do all` authorization. A4 is completed/merged; no other formal run submitted in this turn.
- **Files / resources:** `JOB_LOG.md`, `UPDATES.md`. One >=16 GB GPU, eight CPU cores, 32 GB host memory, 4h ceiling, provisional 20--90min runtime; configured begin/end/abort email and epoch/unit recovery.
- **Verification:** Full suite 96 passed; compile/shell syntax/diff checks passed. Only the two official MNIST training resources downloaded; source checksums verified, separate fixed partition archives prepared. Scheduler verifies project/cwd, GPU/memory/8 slots/14400-second ceiling and `mail_options=abe`. Source clean before submission; held while job ID metadata is committed.
- **Limits / next:** No formal E6 metrics yet. Commit/push registration, release hold, verify initial queue state, then await requested check-in. Leave branch open until complete results are recorded and reviewed against the frozen calibration gates; no automatic response run.

## 2026-10-13 — E6 implemented and verified; ready for SCC

- **Work unit / branch:** E6 / `E6-mnist-teacher-calibration`.
- **Summary:** Implemented train-only MNIST ingestion, separate disjoint-training guidance/evaluation CNNs, RF and DDPM/50-step DDIM teachers, EMA/epoch recovery, independent pixel-manifold precision/recall and recognition proxies, fixed guidance grid, frozen selection and fresh confirmation. No MNIST model trained outside tiny synthetic tests.
- **Files:** `mnist_data.py`, `mnist.py`, `tests/test_mnist.py`, `scripts/run_e6_scc.sh`, README and research-plan handoff. Preregistered spec `e5e310c`; clarified separate-archive isolation before formal execution, without changing splits, grid, metrics or gates.
- **Data / provenance:** Downloaded only official training image/label gzip files and verified published MD5. Manifest records SHA-256, publisher/license uncertainty and original IDs. Fixed 50,000/5,000/5,000 training-derived partitions; all 60,000 indices exhaustive and disjoint. Separate checked train/development/confirmation archives prevent confirmation-image loading during training/selection. Neither official test files nor disk test archives opened.
- **Verification:** Narrow MNIST suite passed; final full supported suite `MPLCONFIGDIR=/tmp/grmd-e6-mpl .venv/bin/python -m unittest discover -s tests` — 96 tests passed. Covers train-only download/checksum/IDX bounds/retry ceiling, splits/scales, RF/DDIM formulas and zero-guidance equivalence, RMS changes, neighbor self exclusion, confidence calibration, quality/class separation and nonfinite denominators, inclusive gates/ties, exact classifier and diffusion EMA/RNG epoch recovery, full synthetic save/resume, artifact/source rejection, classifier-failure gating, and no-eligible confirmation-file isolation. Compile, shell syntax and diff checks passed. No formatter/linter/type checker is configured.
- **Budget / limits:** One >=16 GB GPU, eight cores, 32 GB RAM, 4h ceiling; provisional 20--90min. Pixel-space precision/recall and confidence are proxies, not true validity. Classifier/teacher/guidance failures remain reported and stop progression. No MNIST response model or automatic follow-on run.
- **Next step:** Commit/push clean source, submit held E6 under the user's `ok do all` authorization, register job ID/resources/email, then release and wait for the user's check-in.

## 2026-10-13 — E6 registered; implementation pending

- **Work unit / branch:** Allocate E6 / `E6-mnist-teacher-calibration` from clean merged main `5ecce5c`.
- **Summary / files:** User authorized the complete MNIST transition; register `experiments/E6-mnist-teacher-calibration/spec.md` before implementation. Train-only MNIST ingestion, disjoint guidance/evaluation classifiers, RF and DDPM/DDIM teachers, development-only guidance selection and fresh confirmation.
- **Decisions:** Keep class success separate from independent pixel-manifold quality/recall and confidence proxies; no definitive validity claim. No torchvision dependency/test downloads. Preserve official test set and disk test archives. Publisher dataset license is unspecified; record uncertainty rather than invent one. Sources cited in spec.
- **Budget:** One >=16 GB GPU, eight cores, 32 GB RAM, 4h ceiling, provisional 20--90min; user `ok do all` authorizes this bounded stage. Epoch/unit checkpoints, source/input validation and begin/end/abort email. No automatic response-learning run.
- **Verification / next:** Documentation only. Implement and test frozen protocol; prepare data, commit verified source and submit SCC job with job-log registration.

## 2026-10-13 — A4 completed and merged

- **Work unit / branch:** A4 / `A4-e5-saved-validity`.
- **Summary:** Generated saved-output diagnosis from all E5 seeds, without model/evaluator calls. Disk IoU is the sole dominant failure flag in all three registered cohorts. All counts, rates, seed counts and raw clipping fractions are generated in `analysis/A4-e5-saved-validity/summary.md`; E5 remains passed.
- **Files:** `src/guidance_benchmark/saved_validity.py`, `tests/test_saved_validity.py`, generated summary, registered spec. Ignored `reports/a4-e5-saved-validity.json` records report/unit source hashes and unchanged E5 gate.
- **Verification:** Full supported suite passed (80 tests); compile and diff check passed. Unit hashes, IDs, saved records and report validity agree for all seeds. Four A4 tests cover overlapping flags, empty cohorts, dominance, corruption and validity reproduction rejection. Remote main verified at `4e66639`.
- **Decision / limits:** Saved flags establish shape distortion as the dominant observed failure, not a causal diagnosis. Move to MNIST; retain separate quality proxies and classifier success, rather than transfer disk thresholds or treat confidence as validity. No additional model or SCC run.
- **Merge:** Results `e3c0e4f`; merge `6690af3`. Clean merged tree verified with diff check and identical tested execution tree; follow-up records merge reference and fast-forwards main.
- **Next step:** Preregister E6 MNIST teacher/classifier calibration before implementation or training.

## 2026-10-13 — Registered A4 saved-output analysis

- **Work unit / branch:** Allocate A4 / `A4-e5-saved-validity` from clean main `4e66639`.
- **Summary / files:** User requested the E5 diagnosis and MNIST transition. Register `analysis/A4-e5-saved-validity/spec.md` before executing analysis. Read existing E5 evaluator records only; verify units and report validity, describe overlapping geometry failures for three fixed cohorts.
- **Decision / verification:** No model run, target archive access, tuning or SCC submission. E5's gate is frozen. Specification-only diff check; no analysis yet.
- **Next step:** Implement deterministic saved-record analysis and tests, generate/commit results and merge; then register MNIST calibration as E6.

## 2026-10-13 16:01 EDT — Completed and merged

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Job `7999572` completed Oct 9 with `failed=0`, `exit_status=0`. All three preregistered conditions pass. Selection was lambda 1.0, epoch 20. Full generated metrics and seed variance are committed in `experiments/E5-window-response/summary.md`, including the weak absolute learned validity and large oracle gap.
- **Files:** Generated summary and small artifact manifest under `experiments/E5-window-response/`; `JOB_LOG.md` completion actuals; `docs/RESEARCH_PLAN.md` E5 result and next recommendation. Frozen specification and execution code are unchanged.
- **Provenance / completeness:** Clean executed commit `8afa394`; all four weights have 20-epoch histories, training cache count 10,000 and development count 200. Confirmation seeds 83/89/97 and fresh target seed 9909 match registration. Start/end Oct 9 18:47:01/18:50:44 EDT, 223 seconds, `scc-201.scc.bu.edu`, one Tesla V100-SXM2-16GB. Original 2--9h estimate was substantially too high; measured completion is verified by accounting and the full report, not inferred from partial progress.
- **Verification:** Full supported suite: `MPLCONFIGDIR=/tmp/grmd-e5-completion-matplotlib .venv/bin/python -m unittest discover -s tests` — 76 tests passed. Compile, shell syntax and diff checks passed. Accounting confirms successful exit; saved report confirms clean provenance and registered conditions. Report/model SHA-256 values recorded in artifact manifest. Remote main remains `f6885a5`; E5 remote matches local pre-results `8afa394`.
- **Decision / limits:** E5's formal relative gate passes and permits separate approximate-state registration. Learned validity remains far below the full-window oracle, while scalar validity is also low. Recommend first diagnosing existing invalid outputs under a new analysis specification; do not quietly add an absolute-quality condition to the completed gate. No speedup or practical-quality claim, no confirmation tuning, no new job submitted.
- **Commit / merge:** Results commit `5d761f3`; merged into main as `94aef80`. Merge verification: clean worktree and diff check; identical execution tree to the branch with 76 passing tests. This branch follow-up records the merge reference and is fast-forwarded into main. Presentation branch remains separate.
- **Next step:** Register a bounded analysis of E5's saved invalid outputs and oracle gap with no new model calls. Use that evidence before deciding whether to repair validity or proceed with the frozen model to approximate states.

## 2026-10-09 18:45 EDT — Submitted held; release pending

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Job `7999572` (`grmd-e5`) accepted via `scc1` from clean implementation `73ec505`. The earlier overnight turn was interrupted after implementation commit, before pushing/submitting; no E5 job ran overnight. The user's status check resumes the previously authorized submission, and queue inspection confirmed no existing E5 job.
- **Files:** `JOB_LOG.md`, `UPDATES.md`; registered protocol and verified implementation unchanged. Spec `55a614d`; implementation `73ec505`; branch pushed.
- **Budget / recovery:** One >=16 GB GPU, eight CPU cores, 32 GB host memory, twelve-hour limit; expected 2--9h after scheduling. Per-batch generation and per-epoch training checkpoints; begin/end/abort email to configured address.
- **Verification:** Clean worktree before submission; prior full suite 76 passed, compile/shell syntax/diff checks passed. Scheduler confirms cwd, `cs505am`, one GPU >=16 GB, 8 slots, 4 GB per core, 43200-second ceiling, and `mail_options=abe`. Submission held until metadata is committed. No training/evaluation performed during this status check.
- **Known limits:** No formal E5 results yet. Earlier estimate did not account for the interrupted submission; actual walltime begins when scheduled.
- **Next step:** Commit/push metadata, release job `7999572`, verify initial scheduler state, then wait for the user's next requested check-in. Keep experiment branch open until results are complete.

## 2026-10-09 01:05 EDT — Implemented and verified; submission next

- **Work unit / branch:** E5 hidden-window oracle-state response / `E5-window-response`.
- **Summary:** Implemented the preregistered window-policy response experiment, atomic batch pair caches, per-epoch training recovery, development-only selection and fresh confirmation. Learner input is only state/first impulse at 0.16; future gradients enter targets only. No formal job submitted yet.
- **Files:** New `src/guidance_benchmark/window_response.py`, `scripts/run_e5_scc.sh`, `tests/test_window_response.py`. `response.py` accepts an injected pair provider, immutable recovery provenance and epoch callback; default E2 mechanics/checkpoint configuration remain unchanged. Spec committed before implementation as `55a614d`.
- **Recovery / provenance:** Cache each pair-generation batch; validate target/ID, source/spec/input/configuration hashes and artifact checksums. Record library versions and each attempt's Git state; permit documentation-only commit changes when execution hashes are identical. Freeze selected checkpoint/training report hashes before confirmation generation. Cache raw confirmation outputs and per-sample evaluator records by seed. Script uses clean-tree enforcement, deterministic cuDNN settings, configured begin/end/abort email and a twelve-hour ceiling.
- **Verification:** Narrow E5 suite: 10 tests passed. Full supported suite: `MPLCONFIGDIR=/tmp/grmd-e5-matplotlib .venv/bin/python -m unittest discover -s tests` — 76 tests passed. Includes bitwise E4 endpoint/first-impulse equivalence, first-gradient-only input, global-noise ordering across cached batches, interruption/resumption, input/corruption rejection, raw unclamped MSE, denominator counts, population std and inclusive validity gate, actual tiny training/no-eligible stop, complete confirmation plumbing and frozen selection, source changes, partition/checkpoint rejection, and exact provider-based epoch recovery. Compile, shell syntax and `git diff --check` passed. No formatter/linter/type-checker is configured in this repository.
- **Known limits:** Formal GPU training has not run; 2--9h estimate is provisional. A passing relative gate does not establish absolute useful learned control or inference speedup. Confirmation and raw training artifacts remain ignored.
- **Next step:** Push clean branch, submit one held E5 job under the user's overnight authorization, register scheduler/job metadata, release, and leave runtime/results for the user's next requested check-in.

## 2026-10-09 — Registered; implementation pending

- **Work unit / branch:** Allocate E5, next unused experiment number / `E5-window-response` from clean current main `f6885a5`.
- **Summary:** User authorized necessary longer overnight work. Register oracle-state learning for E4's passing long window before implementation or execution.
- **Files / protocol:** `experiments/E5-window-response/spec.md`; fixed 15-boundary window, strength 1600, input true state and first gradient at 0.16, target full-window endpoint response. Four objective weights 0/0.1/0.3/1, 20 epochs, development-only selection; fresh confirmation seed 9909 and noise seeds 83/89/97. Original response MSE/CSR/relative-validity gate.
- **Decision / discrepancy:** E4's registered follow-up extends the proposal's initial single-impulse scope to a fixed window policy. Explicitly document this extension; no future guided-path information enters learner inputs. E1/E2 remain frozen. No approximate-state or matched-cost claim yet.
- **Budget:** One >=16 GB GPU, eight cores, 32 GB RAM, 12h ceiling; provisional 2--9h runtime. Per-epoch and per-batch recovery plus begin/end/abort email required. User's overnight request supplies long-run authorization; no automatic follow-on run.
- **Verification:** Specification only; clean main confirmed against remote, no job submitted.
- **Next step:** Implement and test the frozen E5 protocol, commit clean source, submit held, record job ID, then release after job metadata is committed.

## 2026-10-09 00:04 EDT — Completed and merged

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Job `7975143` completed successfully (`failed=0`, `exit_status=0`) with registered outcome `hidden_intervention_viable`. The smallest passing hidden guidance window is `long` at total strength 1600. The slide and full-guidance arms pass; single and short fail the CSR threshold. All selections, confirmation metrics and seed variance are in the generated `experiments/E4-teacher-control-headroom/summary.md`; no response model was trained by E4.
- **Files:** Generated summary and artifact manifest in `experiments/E4-teacher-control-headroom/`; completion status only in the frozen spec; `JOB_LOG.md` actuals; `docs/RESEARCH_PLAN.md` completed stage and next gate. Bulky artifacts remain ignored.
- **Run provenance:** Clean executed commit `cad1197`, development seeds 103/107/109, confirmation seeds 71/73/79, fresh target seed 8808. Scheduler start/end Oct 8 23:34:03/23:35:40 EDT, 97 seconds, host `scc-506.scc.bu.edu`, one NVIDIA L40S. Experiment-command runtime 67.151399 seconds. Artifact hashes and source paths are recorded in the manifest.
- **Verification:** `.venv/bin/python -m unittest discover -s tests` — all 66 tests passed. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e4_scc.sh`, and `git diff --check` passed. Generated summary read directly from the saved report; report confirms clean tree, job ID and hardware. Remote main matches local `1452a3f`. No new formal run or job was submitted during this check.
- **Decision / limits:** Follow E4's preregistered positive path: prefer the passing guidance window over the translation-specific slide. E1/E2 remain failed; approximate-state work remains blocked. E4 confirmation cannot be used for later tuning.
- **Commit / merge:** Results commit `447d52d`; merged into main as `f799c7b`. Merge verification: clean main worktree, `git diff --check` passed; the merge has the identical tree to the branch on which all 66 tests passed. Presentation branch remains separate. This branch follow-up records the merge reference and is fast-forwarded into main.
- **Next step:** Register a separate oracle-state response experiment for the long guidance window with fresh confirmation and the original response MSE/CSR/relative-validity gate. Do not start that run as part of this status check.

## 2026-10-08 23:30 EDT — Submitted held; release pending

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** User authorized formal submission. Job `7975143` (`grmd-e4`) was accepted via SCC login node `scc1` at 23:30:06 EDT, from clean implementation commit `beb5934`, held until this metadata is committed.
- **Files:** `JOB_LOG.md`, `UPDATES.md`; registered protocol and implementation are unchanged.
- **Resources:** Project `cs505am`, one GPU >=16 GB, four CPU cores, 32 GB host memory, one-hour ceiling. Estimated runtime 3--15 minutes after scheduling. Begin/end/abort email to `dbeeby@bu.edu` verified in scheduler metadata.
- **Verification:** Clean worktree before submission; scheduler verified working directory, resources, script, project, and email. `git diff --check` passed. Existing implementation verification records 66 passing tests; no code changed for submission.
- **Known issues:** Local scheduler lookup failed because the interactive node's directory service is unavailable; login-node submission succeeded. No experiment results yet.
- **Next step:** Commit and push metadata, release job `7975143`, then wait for the user's next check-in. Record actual host/GPU, runtime, exit status, and generated results after completion.

## 2026-10-08 — In progress (implemented and verified; awaiting SCC submission)

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Implemented the registered E4 protocol:
  - one sampler (`controlled_endpoint`) that applies centroid guidance over a window of boundaries, one integer state slide, or read-only clean-estimate centroid probes;
  - a resumable runner that sweeps 20 guidance and 12 slide settings on development data, selects per group (four windows plus slide), confirms selected arms against the E3 reference on fresh targets, and applies the fixed useful-control outcome rule;
  - distance-closed and centroid-bias diagnostics, report/figure/generated summary, CLI (`run-e4-headroom`, `summarize-e4`), and `scripts/run_e4_scc.sh`.
- **Files:**
  - new: `src/guidance_benchmark/control.py`, `src/guidance_benchmark/headroom.py`, `scripts/run_e4_scc.sh`, `tests/test_control.py`, `tests/test_headroom.py`;
  - modified: `src/guidance_benchmark/guidance.py` (extracted `soft_centroid`; `position_loss` unchanged in behavior), `src/guidance_benchmark/cli.py`, and the spec status line.
- **Decisions:** `calibration.py` and `teacher.py` are unmodified, preserving E3's recorded implementation hashes; E3's persistence/aggregation helpers are imported. Nonfinite summary values are stored as JSON `null`, so a numerically exploding strong-guidance arm counts as invalid rather than crashing the run.
- **Verification:**
  - `.venv/bin/python -m unittest discover -s tests` — 66 tests passed (37 existing + 29 new). The new tests include exact bitwise equivalence of the `single` window with E3's intervention, probes leaving endpoints unchanged, the slide sign convention on a rendered disk, inclusive thresholds and tie-breaks, outcome classification, the early stop when nothing is eligible, resume with hash rejection, confirmation deduplication, failing before execution on unaligned grids, and CLI summary equivalence.
  - `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e4_scc.sh`, and `git diff --check main...HEAD` passed.
- **Final review:** One whole-branch review (fresh reviewer, most capable model) found no Critical issues and confirmed the pairing, the E3 equivalence, the S/n strength, the slide sign, and the selection/outcome rules. Fixed with failing-first tests:
  1. run context now records hostname, `NSLOTS` and `QUEUE`;
  2. windows are registered as explicit boundary times, so a different `steps` fails rather than silently resizing them (the resolved indices are recorded in the config);
  3. the confirmation archive is created atomically, and an existing archive must equal a fresh regeneration.

  Kept as-is: resume is rejected after any new commit, matching E3's strictness. A crashed run restarts from an empty `results/E4-teacher-control-headroom/` (rerun at most about 15 minutes).
- **Known limits:** Runtime is still an estimate (3--15 minutes on an A40). The formal run has not been submitted. Implementation plan: `docs/superpowers/plans/2026-10-08-e4-teacher-control-headroom.md`.
- **Next step:** The user submits `qsub -h -v GRMD_REPO=<absolute repo path> scripts/run_e4_scc.sh` from an SCC login node and reports the job ID. Then record it in `JOB_LOG.md`, commit, and release the hold. After completion, run `gr-benchmark summarize-e4`, record results here, and follow the spec's decision rule.

## 2026-10-08 — In progress (specification registered; implementation pending)

- **Work unit / branch:** E4 teacher control headroom / `E4-teacher-control-headroom`.
- **Summary:** Registered a teacher-only experiment that tests whether any hidden internal intervention can reach useful control before more response learning. It runs two arms in parallel on paired noise and targets:
  - repeated centroid guidance over windows `single`/`short`/`long`/`all`, at total strengths 100--1600;
  - a single integer state slide toward the target, at times 0.1--0.5 and fractions 0.5--1.0.
- **Why:** E3's best intervention reached CSR `0.06567` against `0.02133` unguided. Mean valid position error fell only from `0.278` to `0.199`, against a `0.05` tolerance. No E3 setting exceeded `0.0717` CSR. E1/E2 learned responses imitate this intervention, so their ceiling is about 6.6%. The brief's assumptions 1 and 3 (a single internal intervention controls; local perturbations permit useful control) were never tested directly. The E3 handoff's "response repair" step is therefore deferred.
- **Files:** `experiments/E4-teacher-control-headroom/spec.md`, `docs/RESEARCH_PLAN.md` (sequence item 4), `docs/superpowers/plans/2026-10-08-e4-teacher-control-headroom.md` (task-by-task implementation plan).
- **Decisions:**
  - **One experiment, not two:** both options run as arms of one experiment rather than two concurrent work units. `AGENTS.md` permits one open unit, and paired arms make the comparison direct.
  - **Useful control:** confirmation CSR >=0.50 at validity >=0.90.
  - **Fixed outcomes:** `hidden_intervention_viable` / `full_guidance_only` / `no_useful_control`.
  - **Data:** development rows 0--199, seeds 103/107/109; fresh confirmation target seed 8808, noise seeds 71/73/79.
  - **Untouched code:** `calibration.py`/`teacher.py` stay unmodified to preserve E3's recorded implementation hashes; E3 helpers are imported.
- **Verification:** Documentation only; no code was written and no job was submitted. Plan self-review checked the following:
  - namespace imports of `tests.test_control`;
  - boundary arithmetic (`15/50 == 0.3` etc.);
  - hand-computed slide and shift expectations.
- **Known limits:** The slide is translation-specific and does not transfer unchanged to MNIST/CIFAR constraints. The 0.50 bar is an engineering threshold, not a significance claim. The runtime estimate (3--15 minutes) is scaled from E3, not measured.
- **Next step:** The user reviews the spec and plan. Then implement Tasks 1--6 of the plan on this branch, run the full suite, and hand the job script to the user for SCC submission.

## 2026-10-08 — Completed

- **Work unit / branch:** E3 teacher-guidance calibration / `E3-teacher-guidance-calibration`.
- **Summary:** Registered, implemented, and completed a frozen-teacher sweep of five strengths and three intervention times, development-only selection, and one fresh confirmation of the selected setting.
- **Files:** `experiments/E3-teacher-guidance-calibration/spec.md`, `experiments/E3-teacher-guidance-calibration/summary.md`, `docs/RESEARCH_PLAN.md`, `src/guidance_benchmark/calibration.py`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e3_scc.sh`, `tests/test_calibration.py`, and `JOB_LOG.md`.
- **Decision:** User prioritizes teacher control quality before more response training. Allocate E3, the next unused experiment number; previously planned approximate-state E3 was never registered and is now unnumbered and blocked. Passing calibration does not reopen E2 or satisfy the response gate.
- **Protocol:** Development rows 0--199 with seeds 103/107/109; confirmation target seed 7707 and noise seeds 59/61/67. Require at least one percentage point CSR gain over the current teacher intervention, validity within two points of that reference, and absolute validity >=90%. These prospective engineering thresholds do not assert statistical significance or practical sufficiency.
- **Transfer:** Document why the initial teacher is a compact pixel-space rectified flow rather than a VQ-VAE or conventional diffusion model: its explicit deterministic trajectory isolates intervention response cheaply. Preserve a teacher-neutral response interface; later MNIST should compare rectified flow with a small DDPM/DDIM teacher, while CIFAR-10 may use a standard pretrained diffusion or flow teacher with a deterministic sampler or explicitly paired randomness. Each dataset requires separate guidance and quality calibration.
- **Implementation:** Each phase/setting/seed unit is written atomically with raw endpoints, targets/IDs, perturbations, responses, and per-sample metrics. A hash-guarded recovery manifest validates the specification, implementation files, checkpoint/report, target archive, configuration, seeds, and every completed unit. Development selection is frozen before confirmation-target creation. Reports include per-seed and aggregate metrics, Wilson intervals, paired transitions, teacher work counts, runtime/provenance, a 300-dpi figure, and a generated Markdown summary. The SCC script requests one >=16 GB GPU, four cores, 32 GB host memory, a one-hour ceiling, and begin/end/abort email.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 37 tests passed, including exact threshold/tie behavior, nonfinite rejection, partition enforcement, paired-noise determinism, equivalence with the existing intervention implementation, no-eligible target gating, simulated interruption and retry, artifact/config hash rejection, exact resume, CLI smoke execution, figure output, and generated-summary equivalence. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e3_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7965113` ran clean executed commit `3ca0f89` on `scc-218.scc.bu.edu` with an NVIDIA A40. It started at 2026-10-08 13:29:21 EDT and completed successfully at 13:30:33 EDT (`failed=0`, `exit_status=0`, 72-second scheduler runtime; 57.38-second measured command runtime). Submission used SCC login node `scc1` because the interactive compute node's directory-service lookup was temporarily unavailable; the failed local attempts created no jobs.
- **Formal result:** Development selected strength 100 at intervention time 0.3. On fresh confirmation targets with noise seeds 59/61/67, selected versus current reference (strength 200, time 0.5) CSR was `0.06567 ± 0.01050` versus `0.04600 ± 0.00804`; validity was `0.97600 ± 0.00535` versus `0.90567 ± 0.00403`; valid-image position error was `0.19899 ± 0.00592` versus `0.22396 ± 0.00580`. The selected setting passed the required >=0.01 CSR gain, <=0.02 relative validity deficit, and >=0.90 absolute validity conditions, so **E3 passed**.
- **Decision:** Freeze strength 100 and intervention time 0.3 for the next response-learning specification. E3 improves the teacher control-quality tradeoff but does not change E2's failed result or unlock approximate-state work; a new oracle-state response model must still pass the response MSE/CSR/validity gate.
- **References:** Starts from A3 merge `6bc2e7b`, verified equal to remote main. E2/A3 jobs are 7932012/7963748.
- **Known limits:** This is one frozen disk teacher and three sampling-noise seeds; it calibrates an engineering operating point rather than establishing statistical significance or transfer to MNIST/CIFAR. Presentation branches remain separate.
- **Next step:** Merge E3 into `main`. Then register a new response-repair experiment using the frozen strength-100/time-0.3 teacher protocol, development-only model selection, and a fresh confirmation archive before any training run.

## 2026-10-08 — Completed

- **Work unit:** A3 E2 residual-validity analysis
- **Branch:** `A3-e2-validity-analysis`
- **Summary:** Registered, implemented, and completed a bounded replay analysis of the 247 scalar-valid/structured-invalid E2 confirmation pairs to identify the remaining validity mechanism without training, changing E2, or loading either test archive.
- **Important files:** `analysis/A3-e2-validity-analysis/spec.md`, `analysis/A3-e2-validity-analysis/summary.md`, `src/guidance_benchmark/analysis.py`, `src/guidance_benchmark/cli.py`, `scripts/run_a3_scc.sh`, `tests/test_e2.py`, and `JOB_LOG.md`.
- **Decision:** Allocate A3 because the user-abandoned presentation-assets branch already allocated A2 and branch numbers are never reused. Treat E2 confirmation only as a descriptive analysis cohort; any repair informed by A3 must use a new pre-registered confirmation archive.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 31 tests passed, including generic structured-candidate naming, exact tiny E2 aggregate reproduction, deterministic CSV rows, generated-summary equivalence, and diagnostic figure output. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_a3_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7963748` ran clean executed commit `243c21e` on `scc-202.scc.bu.edu` with an NVIDIA Tesla V100-SXM2-16GB. It started at 2026-10-08 12:06:04 EDT and completed successfully at 12:07:12 EDT (`failed=0`, `exit_status=0`, 68-second scheduler runtime). The replay reproduced the E2 reference within `6.61e-10`, below the registered `1e-6` tolerance, and recovered the exact 247-case primary cohort.
- **Formal result:** Low disk IoU affected 196 of 247 scalar-valid/structured-invalid pairs (79.35%) and was the sole flag above the registered 50% dominance threshold. Fragmentation affected 80 cases (32.39%) and too-small radius affected 25 (10.12%); failure flags overlap. The fixed interpretation rule recommends **stronger structure/shape preservation**.
- **Decision:** A3 is descriptive and does not reopen E2. E2 remains failed, and approximate-state E3 remains blocked. Any validity-repair experiment motivated by A3 must be pre-registered and use a fresh confirmation archive rather than tune on the E2 confirmation cohort.
- **Known issues:** The diagnostic identifies an endpoint geometry failure category but does not establish which training-objective or architecture change will fix it. The highest response-RMS quartile had a 12.93% cohort rate versus 3.60% in the lowest quartile, while target edge-distance quartiles were comparatively flat; these are descriptive associations from the observed confirmation data.
- **Next step:** Merge A3 into `main`, then specify a bounded structure/shape-preservation repair experiment with development-only selection and a fresh confirmation protocol before any new run.

## 2026-10-08 — Completed

- **Work unit:** E2 structure-aware oracle-state response
- **Branch:** `E2-structure-aware-response`
- **Summary:** Registered, implemented, and completed a follow-up oracle-state experiment that adds soft endpoint Dice loss to response MSE, trains four fixed candidates from shared response pairs, applies development-only eligibility and selection, and confirms the selected candidate once on fresh targets.
- **Important files:** `experiments/E2-structure-aware-response/spec.md`, `experiments/E2-structure-aware-response/summary.md`, `docs/RESEARCH_PLAN.md`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `src/guidance_benchmark/data.py`, `scripts/run_e2_scc.sh`, `JOB_LOG.md`, and `tests/test_e2.py`.
- **Decision:** Insert validity repair as E2 and shift approximate-state, matched-cost, and robustness work to E3--E5. Select only on E1 training/development data; exclude observed E1 evaluation rows and final test archives; confirm once on 1,000 new targets from seed 6606 with noise seeds 43/47/53.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 31 tests passed, including a simulated scheduler interruption that resumes to the same candidate history and rejects changed configuration, deterministic target generation, soft-Dice behavior, the no-eligible early stop, checkpoint/hash boundaries, six-method confirmation, and generated summary output. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_e2_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7910819` started at 2026-10-06 22:03:15 EDT on an NVIDIA V100 and was killed at the six-hour wall-time limit at 2026-10-07 04:03:16 EDT (`failed=100`, `exit_status=137`). It generated only the fresh confirmation-target archive; the archive was not loaded, and no training report, checkpoint, candidate metric, or confirmation result was produced. This is an operational failure, not evidence for or against E2.
- **Decision:** Amend the pre-rerun compute ceiling from six to twelve hours without changing the registered model, data, candidates, seeds, metrics, or decision rules. The censored runtime and E1 timing imply a seven-to-nine-hour rerun. Add unbuffered progress, startup GPU identification, deterministic per-epoch recovery checkpoints guarded by resolved-config and input hashes, and scheduler email for begin/end/abort events.
- **Rerun:** SCC job `7932012` was submitted at 2026-10-07 12:51:03 EDT after checkpointing implementation commit `06b1103`, then held until job metadata commit `2db8024`; both training and confirmation reports record clean executed HEAD `2db8024`. It requested one GPU with at least 16 GB memory, eight CPU cores, and a twelve-hour ceiling; scheduler email was addressed to `dbeeby@bu.edu` for begin, end, and abort events.
- **Formal result:** Job `7932012` completed successfully on an NVIDIA Tesla V100-SXM2-16GB in 8:05:49. Development selected `lambda=0.1` at epoch 20. On 1,000 fresh targets paired across seeds 43/47/53, structured versus scalar metrics were response MSE `0.003801` versus `0.014047`, CSR `0.03933` versus `0.02333`, and validity `0.82800` versus `0.85333`; frozen E1 validity was `0.71267`. The structure-aware model passed three of four conditions but missed the required validity floor of `0.83333` by `0.00533`, so **E2 failed its registered gate**.
- **Decision:** Approximate-state E3 remains blocked. The structure-aware objective repaired most of E1's validity loss and retained its MSE/CSR gains, but the pre-registered rule requires every condition. The result must be treated as a near miss rather than rounded into a pass.
- **Known issues:** Confirmation paired validity across 3,000 cases included 247 scalar-valid/structured-invalid and 171 scalar-invalid/structured-valid transitions, a net validity loss of 76 cases. The aggregate report does not contain per-sample outputs sufficient to diagnose those transitions without a separately registered analysis run.
- **Next step:** Merge E2 into `main`. Do not start approximate-state work; first register a bounded follow-up analysis or validity-repair experiment with a fresh confirmation protocol and no reuse of E2 confirmation data for tuning.

## 2026-10-06 — Completed

- **Work unit:** A1 E1 validity-failure analysis
- **Branch:** `A1-e1-validity-analysis`
- **Summary:** Registered, implemented, and ran deterministic replay diagnostics for the learned response's E1 validity deficit, including per-sample geometry, paired validity transitions, clipping and response-magnitude measures, stratification, a generated summary, and a diagnostic figure.
- **Important files:** `analysis/A1-e1-validity-analysis/spec.md`, `analysis/A1-e1-validity-analysis/summary.md`, `src/guidance_benchmark/analysis.py`, `src/guidance_benchmark/cli.py`, `scripts/run_a1_scc.sh`, `tests/test_analysis.py`, and `JOB_LOG.md`.
- **Decision:** Low disk IoU is the sole dominant failure mechanism: it occurs in 326 of 367 scalar-valid/learned-invalid pairs (88.83%). The fixed interpretation rule therefore recommends a structure-aware response objective. A1 is descriptive; E1 remains failed and approximate-state work remains blocked.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 26 tests passed, including every invalidity flag, overlapping failures, deterministic row ordering, tiny end-to-end replay, aggregate reproduction, and generated summary equivalence. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_a1_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7908798`, clean commit `481c2b7`, validation seeds 29/31/37, NVIDIA Tesla V100-SXM2-16GB, runtime 30 seconds. The replay reproduced every registered E1 aggregate within `4.66e-10`. Paired transitions across 2,400 cases were 1,669 both valid, 367 scalar-valid/learned-invalid, 82 scalar-invalid/learned-valid, and 282 both invalid.
- **Known issues:** Failure flags overlap by design. Fragmentation occurred in 22.34% and too-small radius in 10.63% of the primary cohort, but neither met the registered 50% dominance threshold. Full CSV, JSON, and figure artifacts remain ignored as designed.
- **Next step:** Register a new pre-run experiment specification for a structure-aware response objective using a fresh confirmatory validation protocol. Do not reuse the observed E1 evaluation rows for model selection or claim confirmation, and do not start approximate-state work (now E3).

## 2026-10-06 — Completed

- **Work unit:** E1 oracle-state response
- **Branch:** `E1-oracle-response`
- **Summary:** Registered, implemented, and ran oracle-state response learning: true-state capture, deterministic response training and best-checkpoint selection, learned-baseline evaluation, provenance reports, and an SCC batch entrypoint. Updated the entrypoint to keep future scheduler logs under ignored `runs/`.
- **Important files:** `experiments/E1-oracle-response/spec.md`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e1_scc.sh`, `JOB_LOG.md`, `tests/`, and `README.md`.
- **Decision:** E1 failed its registered gate. The learned method beat the scalar baseline on response MSE and constraint satisfaction but exceeded the permitted two-point validity deficit, so the then-planned approximate-state stage must not start.
- **Formal run:** SCC job `7899825`, commit `3a1e4e0`, validation seeds 29/31/37, NVIDIA Tesla V100-SXM2-16GB, runtime 1:38:11. Learned versus scalar aggregate metrics: response MSE `0.005005` versus `0.015315`; CSR `0.03292` versus `0.02250`; valid-image rate `0.72958` versus `0.84833`.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 23 tests passed before submission. The scheduled job completed with `failed=0` and `exit_status=0`; all registered reports were generated. `bash -n scripts/run_e1_scc.sh`, `.venv/bin/python -m compileall -q src tests`, and `git diff --check` passed after the scheduler-log fix.
- **Known issues:** The teacher-training report records a dirty tree solely because Grid Engine initially opened its untracked output file in the repository root. Response-training and evaluation reports record the clean submitted commit. Full runtime reports and checkpoints remain ignored as designed.
- **Next step:** Allocate `A1-e1-validity-analysis` to diagnose where the learned correction creates invalid disks, using only E1 artifacts and the registered validation data. Do not start E2 or tune a replacement model until that analysis motivates a new pre-run experiment specification.

## 2026-10-06 — Completed

- **Work unit:** W2 research plan
- **Branch:** `W2-research-plan`
- **Summary:** Derived the staged research plan and registered the E1 oracle-state protocol, partitions, seeds, model, baselines, metrics, decision rule, provenance, and compute ceiling.
- **Important files:** `docs/RESEARCH_PLAN.md`, `AGENTS.md`.
- **Decision:** Use train centers for response fitting, validation rows 0–199 for model selection, rows 200–999 with seeds 29/31/37 for registered evaluation, and leave the test split untouched.
- **Verification:** Cross-checked the protocol against `docs/PROPOSAL.md` and repository research principles; `git diff --check` passed.
- **Known issues:** SCC project, queue, modules, and storage paths remain submission-time parameters.
- **Next step:** Create and commit the E1 experiment specification before implementing response learning.

## 2026-10-06 — Completed

- **Work unit:** W1 finalize proposal
- **Branch:** `W1-finalize-proposal`
- **Summary:** Finalized the research proposal with the research question, hypotheses, contribution boundary, staged method, evaluation requirements, and the oracle-state Stage 4 gate.
- **Important files:** `docs/PROPOSAL.md`.
- **Decision:** Treat the positioned-disk experiment as mechanistic evidence and require learned response MSE, CSR, and validity criteria before attempting hidden-state approximation.
- **Verification:** Reviewed the proposal against `docs/RESEARCH_BRIEF.md`, `Writeup.md`, and the research principles in `AGENTS.md`; `git diff --check` passed.
- **Known issues:** Publication novelty remains unresolved and SCC-specific resources are not yet known.
- **Next step:** Derive and approve `docs/RESEARCH_PLAN.md` before implementing the registered experiment.

## 2026-10-05 — Completed

- **Work unit:** REFACTOR1 remove reviewed redundancy
- **Branch:** `REFACTOR1-remove-reviewed-redundancy`
- **Summary:** Applied the Ponytail review findings: made `requirements.txt` delegate to `pyproject.toml`, removed a redundant intervention wrapper and unused model attribute, simplified preview generation, and removed test-module launchers.
- **Important files:** `requirements.txt`, `README.md`, `src/guidance_benchmark/cli.py`, `src/guidance_benchmark/teacher.py`, and `tests/`.
- **Decision:** The user's explicit request to apply the reviewed fixes authorizes this bounded refactor despite the pending proposal. No experiment or training run was performed.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 21 tests passed. `.venv/bin/python -m compileall -q src tests` — passed.
- **Known issues:** The workspace has no writable `.git` directory; temporary Git metadata is required to commit and push. The proposal and research plan remain pending.
- **Next step:** Finalize `docs/PROPOSAL.md`, then derive `docs/RESEARCH_PLAN.md` before further implementation or formal runs.

## 2026-10-05 — Completed

- **Work unit:** M1 initial project scaffold
- **Branch:** `M1-project-scaffold`
- **Summary:** Added the deterministic positioned-disk benchmark, evaluator, differentiable guidance, compact rectified-flow teacher, intervention and response-baseline commands, tests, installation instructions, research brief, staged roadmap, and repository working rules.
- **Important files:** `src/guidance_benchmark/`, `tests/`, `docs/RESEARCH_BRIEF.md`, `README.md`, `STAGES.md`, `AGENTS.md`, `pyproject.toml`, and `requirements.txt`.
- **Decisions:** Keep generated data, checkpoints, plots, and reports outside git. Treat all results produced before the formal experiment workflow as exploratory evidence.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 21 tests passed. `.venv/bin/python -m compileall -q src tests` — passed.
- **Commit:** `fad93f3` (`feat: establish guidance response research scaffold`). As the repository's root work unit, this branch initializes `main` directly after review.
- **Exploratory results:** The existing 20-epoch teacher produced 98.4% valid samples. Across three validation seeds, oracle intervention mean CSR was 5.7% versus 3.1% unguided; the fitted scalar baseline reached 3.4%. These runs have no committed run ID or complete environment manifest and therefore are not formal project evidence.
- **Known issues:** `docs/PROPOSAL.md` and `docs/RESEARCH_PLAN.md` are pending. Historical runs lack the provenance now required by `AGENTS.md`. This environment cannot create `.git` inside the workspace, so the initial commit and push use temporary Git metadata.
- **Next step:** Refine and approve the proposal before starting another implementation unit or experiment.
