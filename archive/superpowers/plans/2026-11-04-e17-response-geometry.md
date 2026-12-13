# E17 response geometry implementation plan

> Execute inline using executing-plans; one fresh whole-branch review. User already requested execution and necessary job submission; do not ask again for routine choices.

**Goal:** Diagnose frozen student error propagation and E16 loss conflict without training.
**Architecture:** New pixart/response_geometry.py contains tested tensor metrics, read-only adapter, per-case diagnostic and aggregate. New response_geometry_run.py authenticates E14/E16 inputs, frozen backend, admission/persistence and batch CLI. Existing experiment paths unchanged.
**Tech stack:** Existing PyTorch/NumPy/stdlib; no new dependencies.
**Spec:** experiments/E17-student-response-geometry/spec.md

## Constraints and review focus

All192dev/96train-snapshot cases, no decoded images/archives/evaluator changes. One45minGPUallocation plus CPUQA. Desktop1–2cores; fullQA CPUbatch. Check fractional box masks, finite-difference reliability, gradient-sign interpretation, exact saved-score identity, read-only cached targets, incomplete denominators, fingerprints and budget rejection.

## Task1: diagnostic mechanics

- [x] Write failing analytic linear/nonlinear propagation, mask, gradient conflict, Spearman and completeness tests in tests/pixart/test_response_geometry.py.
- [x] Implement response_geometry.py, deterministic records and generated report; validate against independent fixture values.
- [x] Run focused2core CPUtests and tiny same-interface fake-backend workflow.

## Task2: frozen orchestration

- [x] Implement source manifest/checkpoint/score authentication, geometry and train-only conflict loops using existing frozen OutcomeBackend; checkpoint each case and preserve failures.
- [x] Add admitted pilot, CPUQA gate and scripts/active/run_e17_{scc,verify_scc}.sh; no pretrained desktop work.
- [ ] Run Black1worker,Ruff/ANN,bash syntax; wholebranch review and regression fixes. Commit manifest/code/handoff.

## Task3: authorized execution

- [ ] Freeze exact checkout, submit held CPUQA and dependentGPUjob, auditresource/env/mail/dependency, recordJOB_LOG/UPDATES and release.
- [ ] Report IDs/runtime or completed findings when available; no background monitoring. Collectallnegative/inconclusive outputs, no new training until separate specification. Merge only verified complete unit.
