# Project Updates

## 2026-10-08 — Completed

- **Work unit:** A2 presentation figures
- **Branch:** `A2-presentation-figures`
- **Summary:** Added a read-only figure-generation entrypoint that builds slide-ready assets from artifacts already on disk, and committed the resulting PNGs with a provenance manifest. No sampling, training, evaluation, or scheduler submission was performed, and neither test archive was opened.
- **Important files:** `scripts/make_presentation_figures.py`, `analysis/presentation-assets/{e1_metrics.png,dataset_samples.png,e1_output_examples.png,manifest.json}`.
- **Figures:** `e1_metrics.png` plots response MSE, constraint satisfaction rate, and valid-image rate for identity/scalar/learned/oracle as mean ± std over seeds 29/31/37, read directly from `reports/e1-oracle-response.json` (E1 job `7899825`, commit `3a1e4e0`); no number is hand-typed. `dataset_samples.png` shows the first 12 `data/benchmark/train.npz` disks. `e1_output_examples.png` is a verbatim copy of the E1 run figure `reports/e1-oracle-response.png`.
- **Decision:** Ship the existing E1 run figure verbatim rather than regenerating a per-row example grid. E1 persisted only aggregate metrics, so a fresh grid would require re-running the teacher and response models, which this unit is not authorized to do.
- **Verification:** `.venv/bin/python -m unittest discover -s tests` — 26 tests passed (the suite as it stands on `main`). `.venv/bin/python -m compileall -q src tests scripts` and `git diff --check` passed. All three PNGs confirmed 300 dpi with a white background, except the verbatim copy, which retains its source 150 dpi.
- **Known issues:** The figure sources (`reports/`, `data/`) are git-ignored runtime artifacts, so `manifest.json` records each source path with its SHA-256 and the originating scheduler job to keep the committed figures traceable. `e1_output_examples.png` is 1200x1500 at 150 dpi because it is copied, not regenerated. Skipped: a per-row `e1_examples.png` and any teacher sample grid, both of which require a model run.
- **Next step:** Close out the unmerged `E2-structure-aware-response` work unit. Its rerun (job `7932012`) appears to have completed — `reports/e2-structure-aware-confirmation.json` and the `artifacts/e2-structured-*.pt` checkpoints are dated 2026-10-07 21:00–21:01 — but `UPDATES.md` on that branch still records the job as held and the branch is not merged into `main`.

## 2026-10-06 — Completed

- **Work unit:** A1 E1 validity-failure analysis
- **Branch:** `A1-e1-validity-analysis`
- **Summary:** Registered, implemented, and ran deterministic replay diagnostics for the learned response's E1 validity deficit, including per-sample geometry, paired validity transitions, clipping and response-magnitude measures, stratification, a generated summary, and a diagnostic figure.
- **Important files:** `analysis/A1-e1-validity-analysis/spec.md`, `analysis/A1-e1-validity-analysis/summary.md`, `src/guidance_benchmark/analysis.py`, `src/guidance_benchmark/cli.py`, `scripts/run_a1_scc.sh`, `tests/test_analysis.py`, and `JOB_LOG.md`.
- **Decision:** Low disk IoU is the sole dominant failure mechanism: it occurs in 326 of 367 scalar-valid/learned-invalid pairs (88.83%). The fixed interpretation rule therefore recommends a structure-aware response objective. A1 is descriptive; E1 remains failed and E2 remains blocked.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 26 tests passed, including every invalidity flag, overlapping failures, deterministic row ordering, tiny end-to-end replay, aggregate reproduction, and generated summary equivalence. `.venv/bin/python -m compileall -q src tests`, `bash -n scripts/run_a1_scc.sh`, and `git diff --check` passed.
- **Formal run:** SCC job `7908798`, clean commit `481c2b7`, validation seeds 29/31/37, NVIDIA Tesla V100-SXM2-16GB, runtime 30 seconds. The replay reproduced every registered E1 aggregate within `4.66e-10`. Paired transitions across 2,400 cases were 1,669 both valid, 367 scalar-valid/learned-invalid, 82 scalar-invalid/learned-valid, and 282 both invalid.
- **Known issues:** Failure flags overlap by design. Fragmentation occurred in 22.34% and too-small radius in 10.63% of the primary cohort, but neither met the registered 50% dominance threshold. Full CSV, JSON, and figure artifacts remain ignored as designed.
- **Next step:** Register a new pre-run experiment specification for a structure-aware response objective using a fresh confirmatory validation protocol. Do not reuse the observed E1 evaluation rows for model selection or claim confirmation, and do not start approximate-state E2.

## 2026-10-06 — Completed

- **Work unit:** E1 oracle-state response
- **Branch:** `E1-oracle-response`
- **Summary:** Registered, implemented, and ran oracle-state response learning: true-state capture, deterministic response training and best-checkpoint selection, learned-baseline evaluation, provenance reports, and an SCC batch entrypoint. Updated the entrypoint to keep future scheduler logs under ignored `runs/`.
- **Important files:** `experiments/E1-oracle-response/spec.md`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e1_scc.sh`, `JOB_LOG.md`, `tests/`, and `README.md`.
- **Decision:** E1 failed its registered gate. The learned method beat the scalar baseline on response MSE and constraint satisfaction but exceeded the permitted two-point validity deficit, so E2 must not start.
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
