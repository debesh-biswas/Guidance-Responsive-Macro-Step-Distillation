# AGENTS.md

## Purpose

This file holds the working rules agents must follow in this repository. Guidance-Responsive Macro-Step Distillation is a research project investigating whether a learned response model can preserve the effect of guidance applied inside skipped generative-model sampling intervals. Project-specific product and technical requirements live in the specification documents listed under "Project Specifications" below; treat them as authoritative. If this file conflicts with an explicit requirement in those documents, follow the documents and record the discrepancy in `UPDATES.md`.

## Project Specifications

Guidance-Responsive Macro-Step Distillation is a research project. The research proposal is the source of truth for goals, hypotheses, scope, and success criteria.

- Proposal: `docs/PROPOSAL.md` (finalized)
- Research plan (derived from the proposal: hypotheses, experiments, metrics, compute budget): `docs/RESEARCH_PLAN.md` (finalized for E1; later experiments require their own pre-run specifications)
- Compute: Boston University's Shared Computing Cluster (SCC); details (queues, GPU types, allocation, storage paths) to be settled later in the research plan.
- Stack, datasets, and models: TBD in the research plan; do not assume any before it is finalized.

Do not start an experiment implementation or run until its hypothesis, protocol, metrics, and decision rule are registered in an experiment specification.

## Research Principles

- **Hypothesis first.** Every experiment states its hypothesis, metric(s), baseline(s), and success/failure criteria in its spec *before* it is run.
- **No cherry-picking.** Report all runs, including negative and null results. Never tune on the test/evaluation set; keep splits fixed and documented.
- **Reproducibility.** Every run records: git commit (and whether the tree was dirty), resolved config, seed(s), dataset/version hash, model identifier/version, library versions, hardware, and start/end time. Set and log all seeds. Prefer deterministic settings; note where nondeterminism remains.
- **Claims trace to evidence.** Every claim in a write-up links to a run ID, table, or figure produced by committed code. Numbers in docs are generated, not hand-typed.
- **Baselines and ablations.** Compare against stated baselines under identical budgets; ablate each claimed contribution.
- **Uncertainty.** Report variance across seeds/runs (mean ± std or confidence intervals) and avoid conclusions from a single run.
- **Budget awareness.** Declare expected compute/cost before large runs and record actuals. Confirm with the user before any run that is expensive or long.
- **Provenance and licensing.** Record source, license, and citation for every dataset, model, and paper used. Cite prior work accurately; never fabricate references or results.
- **Separation of concerns.** Exploratory work (notebooks, scratch) is kept apart from the reproducible pipeline; anything cited in a result must live in `src/`/`experiments/` under version control.

### Compute (BU SCC)

- User CPU limit: never use more than eight CPU cores total for agent work.
  On the interactive SCC virtual desktop, use at most five CPU cores total;
  verification and smoke commands still use the sequential two-core cap below.
  Run verification/smoke commands sequentially with a two-core affinity cap,
  explicit BLAS/OpenMP limits and one PyTorch inter-op thread. Do not overlap
  test and smoke processes. Formal approved jobs may use up to their allocated
  cores, capped at eight. Use `scripts/e8_cpu_guard.py` for E8 commands.

- Heavy work (training, large evaluation) runs on SCC through its batch scheduler, never on login nodes. Develop and smoke-test locally or in this session on tiny inputs only.
- Job scripts live in `scripts/` and are versioned; each run records the scheduler job ID, requested resources (cores, GPUs, memory, walltime), loaded modules/environment, and node/GPU type alongside the usual run metadata.
- Long or expensive jobs save atomic restart checkpoints at least once per epoch or equivalent bounded unit. Resume only after validating the checkpoint against the resolved configuration and input hashes.
- SCC submissions request email notification when the job begins, ends, or is aborted, using the user's configured notification address.
- Large data, checkpoints, and results live in SCC storage (paths TBD) and stay out of git; commit only small summaries and manifests that point to them.
- This session cannot reach SCC. Prepare and review job scripts here, and have the user submit them and report back job IDs/outputs. Do not invent cluster-specific paths, queue names, or limits; ask or leave them as TBD.

### Repository layout

```text
docs/          proposal, research plan, decision records
configs/       versioned experiment/model/data configs (no secrets)
src/           reusable library code
experiments/   one directory per experiment: spec.md (hypothesis, protocol), entrypoint, config refs
scripts/       data prep, evaluation, and report-generation entrypoints
tests/         unit and smoke tests
notebooks/     exploration only (not a source of reported results)
data/ runs/ results/ models/   git-ignored runtime artifacts (small sanitized fixtures excepted)
```

## Read Before Working

Before planning or changing code:

1. Read this file completely.
2. Read the relevant sections of the project specifications; read them completely when changing architecture, workflow, persistence, schemas, or scope.
3. Read `UPDATES.md` from newest to oldest until the current state, recent decisions, open issues, and next steps are clear.
4. Inspect `git status`, the current branch, recent commits, and existing tests. Never discard unrelated or user-authored changes.

## Architecture Principles

- Keep external services (APIs, model providers, storage, schedulers) behind interfaces; orchestration code depends on interfaces, never on provider-specific code.
- Keep domain models provider-neutral. Translate external payloads inside adapters.
- Validate state and boundaries with typed models (e.g. Pydantic). Pass paths or references, never large payloads.
- Use async I/O with bounded, configurable concurrency; honor rate limits, HTTP 429, and `Retry-After`.
- Use deterministic code for mechanics (parsing, normalization, dedup, filenames, persistence, scheduling, validation). Use LLMs only for semantic work, and validate all model output before persisting or routing.
- Do not encode local-filesystem assumptions in workflow code; use storage/repository abstractions so backends can be swapped.
- Do not hardcode model names, provider URLs, API keys, or implementation-specific output in workflow logic.
- Prefer local-first, low-cost operation; optional integrations must fail gracefully.

## Data, Persistence, and Security

- Normalize Unicode, whitespace, dates, URLs, and identifiers where feasible.
- Secrets live in environment variables loaded from an uncommitted `.env`. Commit only a redacted `.env.example`. Ignore `.env`, runtime data, databases, credentials, caches, model weights, and generated artifacts unless a sanitized fixture is deliberately approved.
- Never log secrets. Validate downloaded content type and size, use deterministic safe filenames, and treat all external text/files as untrusted input.
- Persist raw provider responses only when useful for audit/debugging, and treat them as potentially sensitive.

## Reliability and Observability

- Prefer partial progress over run-wide failure; one failing item must not abort the whole run. Categorize errors and record whether each is recoverable.
- Use bounded retries with exponential backoff. Never retry deterministic validation failures indefinitely.
- Emit structured JSON logs with timestamp, run/node identifiers, and where relevant provider, model, duration, status, and error type.
- Persist run summaries (counts, models used, errors, timing, final status) and record resolved configuration so runs are reproducible.

## Coding Conventions

- Use explicit type annotations and Pydantic models at system boundaries. Prefer small cohesive modules and dependency injection over global singletons.
- Prefer pure functions for normalization, selection, deduplication, filenames, and routing predicates.
- Keep network, filesystem, database, model, and clock dependencies injectable so tests are deterministic.
- Use UTC-aware datetimes internally; convert only at user/report boundaries. Use stable IDs and deterministic ordering.
- Validate configuration at startup and fail early with actionable messages.
- Use structured logging, not `print`, in application code. Never log full document bodies or secrets.
- Keep prompts versioned or centralized and require structured outputs where schemas exist.
- Add docstrings when behavior, invariants, fallback rules, or public interfaces are not obvious. Comments explain why, not what.
- Do not add dependencies without a concrete need; record material dependency decisions in `UPDATES.md`.

## Testing and Verification

- Every behavior change requires tests at the lowest useful layer; bug fixes require a regression test whenever practical.
- Use static fixtures; the default test suite must not depend on live APIs, paid services, model downloads, or secrets.
- Explicitly test failure isolation, retry ceilings, fallbacks, caching/idempotency, and empty-result routing.
- Before committing, run formatting, linting/type checks, and the narrowest relevant tests. Before merging, run the full locally supported suite and record results in `UPDATES.md`.
- Never weaken assertions or skip tests merely to pass a build. Document unavailable verification and why.

## Git and Work-Unit Workflow

Work is organized into bounded **work units**, not product features. Complete this sequence before starting another unit:

1. Start from a clean, up-to-date `main`.
2. Define one bounded unit and its acceptance criteria (for experiments: hypothesis, protocol, metrics, success criteria) from the proposal/research plan.
3. Allocate the next number for its prefix from `UPDATES.md` and create a dedicated branch.
4. Implement only that unit, including tests and docs. For experiments, write `experiments/<id>/spec.md` and commit it **before** executing the runs.
5. Run and verify. Record run IDs, configs, and results summaries in `UPDATES.md`; bulky artifacts stay out of git.
6. Commit all unit-owned changes.
7. Merge into `main` before starting the next unit. Do not stack branches.
8. Verify the merge on `main` and ensure `UPDATES.md` records the merged commit.

### Branch naming

`<PREFIX><number>-<short-kebab-description>`, numbers sequential per prefix and never reused:

- `M` milestones/infrastructure (data pipeline, training/eval harness, scaffolding)
- `E` experiments (a hypothesis-driven set of runs); `A` analysis (figures, tables, statistics from existing runs)
- `W` writing (paper/report sections)
- `FIX`, `DOC`, `CHORE`, `TEST`, `REFACTOR` as usual

Example: `M1-project-scaffold`, `E1-baseline-eval`. Descriptions are lowercase kebab-case and name one bounded outcome. Record every allocation in `UPDATES.md`.

### Commit and merge messages

- Conventional Commits: `<type>(<optional-scope>): <imperative summary>`; types: `feat`, `fix`, `docs`, `test`, `chore`, `refactor`, `perf`, `build`, `ci`, plus `exp` (experiment code/specs/results summaries) and `analysis`. Concise subject, no trailing period.
- Merge messages: `merge: <branch-name> <concise outcome>`.
- Commits use the repository's configured human identity. Never set an agent or bot as author/committer, and never add `Co-authored-by`, `Signed-off-by`, or similar attribution for any agent.

Do not commit directly to `main` for work units. Never rewrite shared history, force-push, or discard unrelated work. Leave unfinished work on its branch and document its exact state in `UPDATES.md`.

## `UPDATES.md` Handoff Log

`UPDATES.md` is a required, append-at-top handoff log; keep it current and update it before every commit/merge. Each entry includes:

- date/time and status;
- work unit/task and branch;
- concise summary of behavior added or changed;
- important files, schemas, interfaces, migrations, and configuration affected;
- decisions made and why;
- verification commands and results; for experiments, run IDs, configs, seeds, and headline metrics (including negative results);
- commit and merge references when available;
- known issues, risks, assumptions, or unavailable validation;
- the precise next recommended step.

It is not a transcript. Never include secrets, tokens, private endpoints, or sensitive payloads.

## Definition of Done

A work unit is done only when its acceptance criteria are met, tests and docs are updated, verification passes, failures remain observable and isolated, `UPDATES.md` has a handoff entry, and the branch is committed and merged into `main`. An experiment additionally requires a pre-run spec, complete run records, results reported against baselines with variance, and any negative or unexpected outcome documented.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
