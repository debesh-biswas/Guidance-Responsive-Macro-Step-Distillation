# Project Updates

## 2026-10-14 — W3 retain presentation content without slide outline

- **Work unit / branch:** W3 / `W3-presentation-through-e7`, following user review of `a5fea3f`.
- **Summary / files:** Remove `docs/presentation/SLIDE_OUTLINE.md` and its links/mentions from presentation CONTENT/README and root README. Retain detailed content, generated results, source references and assets. Experiment work remains paused; branch stays separate.
- **Verification:** Documentation link and diff checks pass; no experimental code, models, outputs or jobs changed. Historical handoff entries retain their description of the earlier snapshot.
- **Next step:** User can copy only `docs/` to their local machine with SCP from the checked-out presentation workspace; review CONTENT/RESULTS for presentation drafting.

## 2026-10-14 — W3 final formatting verification

- **Work unit / branch:** W3 / `W3-presentation-through-e7`; content/assets commit `1873b6f`.
- **Summary / files:** Normalize the generated RESULTS appendix to one final newline and regenerate its source/output manifest. The first staged diff check found an extra blank line at EOF; presentation content, metrics and PNGs are unchanged.
- **Verification:** Builder regeneration, all 13 figure/input/output/generator hashes, local presentation links, compile and staged diff checks. No model calls, archive reads or jobs. Main and original A2 branch remain unchanged.
- **Next step:** Push the final presentation-only correction and review CONTENT/SLIDE_OUTLINE. Experiment work stays paused; this branch remains separate.

## 2026-10-14 18:08 EDT — W3 presentation snapshot; experiments paused

- **Work unit / branch:** Allocate W3 / `W3-presentation-through-e7`, from clean remote-verified main `e46ee20`. User explicitly pauses experiment work and requests a fresh presentation branch with all current content. Keep this branch separate, consistent with the user's presentation-branch preference; original `A2-presentation-figures` remains unchanged.
- **Acceptance / scope:** Detailed presentation source answering objective/problem/deliverables, approach/input-output/datasets/metrics/baselines, literature/differences/closest works, and timeline. Consolidate all completed evidence through E7 with negative results and clear claim limits; slide outline, generated result appendix and traceable existing-output figures. No training, sampling, evaluation, new submissions or dataset/test-archive reads.
- **Files:** `docs/presentation/{README,CONTENT,SLIDE_OUTLINE,RESULTS}.md`, `scripts/build_presentation_snapshot.py`, `analysis/presentation-assets/` (13 PNGs and manifests); root README, research brief and research-plan presentation/pause pointers. Historical A2's three PNGs and manifest copied from pinned Git commit without merging its branch. New E5 metrics/E7 quality plots read only existing JSON; A5/E5 saved figures and all six E7 first-six snapshot grids copied verbatim. All E1–E7 results and A1/A3/A4/A5 summaries retained in generated appendix.
- **Decisions / evidence:** Present E5 as fixed-policy oracle-state success under a relative gate, with weak absolute validity and no estimated-state/speedup claim. E6/E7 remain failed. MNIST quality is a proxy, and duration variance is over generation seeds. Finalized proposal/specs preserved. Future timeline is conditional/relative because no deadline is supplied; CIFAR remains optional. Primary literature records checked; GAD's ICML 2026 label is explicitly author-supplied arXiv metadata, FMRG remains a preprint.
- **Verification:** Builder ran successfully using existing JSON/Markdown/Git blobs/images only; source/output hashes and historical E1 source hash verified, all local presentation links resolve, new plots visually checked (300 dpi/white/readable), compile/diff checks passed. No model imports/calls, new jobs or archive reads. No behavior change to experimental pipeline; full 105-test suite already passed for source main and is not rerun for this writing/plotting unit.
- **Next step:** Commit/push presentation branch and review CONTENT/SLIDE_OUTLINE before building the actual slides. Remain on the separate presentation branch with experiments paused; do not start another research stage without the user's instruction.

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
