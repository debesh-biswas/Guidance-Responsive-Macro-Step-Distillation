# E16 Outcome-Trained Residual Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline;one fresh final branch review.

**Goal:** Improve actual dev placement using scalar-anchored R and frozen differentiable student-tail supervision.
**Architecture:** New outcome_response modules only: core residual/tail/loss/checkpoint functions;GPU backend wrapping existing frozen teacher/student interfaces;authenticated input orchestration and report/SCC CLI. Existing E1–E15 paths unchanged.
**Tech Stack:** Existing PyTorch/NumPy/diffusers/stdlib;no dependencies.
**Spec:** experiments/E16-outcome-trained-residual/spec.md;decision0005.

## Global constraints

Three45min GPUjobs max2.25GPUh;rep0 real gradient/memory/resume gate first;others depend on engineering-complete0. Teacher/student/evaluators frozen;R115236params. Warm30epochs,paired one-epoch MSE/joint fine-tuning,accum8,512train/64dev×3,same seeds/splits/strength. Train-only8-row gradient calibration;no dev tuning. Desktop≤5cores;tests/smoke2sequential. No confirmation/tests/downloads/deleting older outputs.

## Review focus

Differentiable tail must not detach inputs;frozen parameters must not get grads;attention proxy gradients survive hooks;zero norms/calibration reject;resume validates source/scaler/order;two arms branch from identical state;quality metrics never train;job dependencies gate engineering only;all errors/denominators persist.

### Task1 — pure trainable mechanism

- [ ] Write failing tests for residual zero equivalence/count,tail value and gradient parity,finite calibration and same-start branch/resume.
- [ ] Implement outcome_response/core.py with new residual wrapper,differentiable two-step tail,normalized objective,atomic warm/fine training;CPU fake backend for meaningful end-to-end checks.

### Task2 — frozen GPU integration and reporting

- [ ] Add authenticated E14 train/dev reader,E12 student and frozen teacher backend,target-cache and final-attention proxy;real pilot zero/parity/grad/frozen/recovery/timing checks,discard pilot weights.
- [ ] Implement per-replicate warm/control/joint/evaluation pipeline and generated aggregate decision/report;unit tests for leakage boundaries,failures and mismatches.
- [ ] Add scripts/active/run_e16_scc.sh,dependency/admission/budget gates,atomic resume/source metadata. CPUtinyend-to-end,lint/format/annotations/full suite and one branch review;fix material findings with regressions.

### Task3 — authorized execution and handoff

- [ ] Pin input manifest/config/code/resources;freeze checkout;heldsubmit threeGPUjobs,1/2dependent0,audit/log/release under existing authorization;no models on desktop.
- [ ] At completion boundary collect all outcomes/accounting;update JOB_LOG/UPDATES and small summaries. Preserve negatives,stop on engineering failure/budget overrun without scientific fallback;merge only verified complete unit orleave precise active-branch handoff.
