# E15 Response Diagnostic Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for inline implementation and one fresh final review.

**Goal:** Diagnose frozen E14 adapters using saved development states and small CPU inference only.
**Architecture:** A read-only authenticated source adapter, pure correction metrics, atomic per-case output/resume, deterministic aggregate report and SCC CLI. No teacher, student generator or evaluator construction.
**Tech Stack:** Existing Python/NumPy/PyTorch/stdlib; no dependencies.
**Spec:** experiments/E15-response-mechanism-diagnostic/spec.md.

## Global constraints

Desktop≤5cores; tests/smoke sequential≤2cores,torchinterop1. Formal192-case replay uses CPU SCC2slots/16GiB/30min/noGPU. Frozen epoch30/64devrows×3. Three nudge conditions, fixed norm-matched next-row shuffle. No image generation/training/test or confirmation. Original E14 unchanged. Explicit user submission authorization applies.

## Review focus

Zero vectors/thin boxes produce defined/null metrics correctly; cyclic shuffle never self-pairs; corrupted sources/checkpoint hashes rejected before loading; replay mismatch cannot silently pass; partial case output cannot be resumed as complete; formal run never opens training or sealed data.

### Task1 — metrics and replay contract

- [x] Write failing tests in tests/pixart/test_response_diagnostic.py for norm/direction, fractional-region conservation, zero vectors, fixed shuffle and nonfinite rejection.
- [x] Implement src/guidance_benchmark/pixart/response_diagnostic.py pure metrics and run_case(callback) returning finite JSON-safe measurements and predicted arrays; tests green.

### Task2 — authenticated runner and report

- [x] Test hash/fingerprint mismatch, replay tolerance, interrupted case resume, output corruption and failure isolation using static fixtures and a small real ResponseNet checkpoint.
- [x] Implement source-manifest preflight, trusted checkpoint loading, atomic case commits/resume and all-replicate report. CLI preflight/smoke/run/report; reject dirty/wrong source commit for formal runs.
- [x] Commit code with UPDATES.md, run tiny synthetic end-to-end and one real dev case only on desktop, record measured throughput/budget; full fixture suite/lint/type annotations.

### Task3 — approved batch execution and closure

- [x] Generate frozen input manifest and budget; commit before formal run. scripts/active/run_e15_scc.sh CPU2slots/16GiB/30min,mailbea,offline. Full supported suite and one read-only branch review; fix material findings with regression coverage.
- [x] Create immutable execution checkout; user authorized job submission. Submit held CPU job,audit scheduler project/resources/commit/mail,noGPU,write JOB_LOG before release,release only validated request. No new approval pause.
- [x] At completion boundary collect metrics/errors/runtime,report all seeds/update job log. If incomplete preserve errors and exact next step; no automatic scientific modifications. Merge only verified completed unit; otherwise leave branch documented.
