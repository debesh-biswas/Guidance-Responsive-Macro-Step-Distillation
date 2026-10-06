# Project Updates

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
