# Project Updates

## 2026-10-06 — In progress

- **Work unit:** E1 oracle-state response
- **Branch:** `E1-oracle-response`
- **Summary:** Registered and implemented oracle-state response learning: true-state capture, deterministic response training and best-checkpoint selection, learned-baseline evaluation, provenance reports, and an SCC batch entrypoint.
- **Important files:** `experiments/E1-oracle-response/spec.md`, `src/guidance_benchmark/teacher.py`, `src/guidance_benchmark/response.py`, `src/guidance_benchmark/cli.py`, `scripts/run_e1_scc.sh`, `tests/`, and `README.md`.
- **Decision:** Freeze the protocol defined in `docs/RESEARCH_PLAN.md`; test archives remain inaccessible to E1.
- **Verification:** `.venv/bin/python -m unittest discover -s tests -v` — 23 tests passed. `.venv/bin/python -m compileall -q src tests` and `git diff --check` passed. The local CLI smoke test used four training examples, two teacher steps, one epoch, and CPU; it is not research evidence.
- **Known issues:** No formal run has started because this session cannot reach SCC. The work unit remains in progress and must not merge until the scheduled run ID, resources, outputs, and pass/fail result are recorded. Submission still requires the user's SCC project, prepared CUDA environment, and repository path.
- **Next step:** On SCC, submit `qsub -P <project> -v GRMD_REPO=<absolute-repository-path> scripts/run_e1_scc.sh`, then record the job ID and returned reports here.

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
