# E12 saved-output report repair plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use test-driven-development and verification-before-completion; implement inline and request one fresh final code review.

**Goal:** Finish the final E12 report from existing artifacts without models,runs or weakening artifact integrity/scientific gates.
**Spec:** experiments/E12-pixart-student-baselines/spec.md; reporting clarification below.
**Architecture:** Exact checksum/fingerprint validation stays intact. Recomputed aggregate floats tolerate FP64 rounding; canonical published per-seed reports remain unchanged. A saved-only CPU entrypoint memory-maps hash-verified checkpoints for metadata validation and writes a separate repaired aggregate,Markdown report and provenance manifest.
**Tech Stack:** Existing Python,NumPy,PyTorch/PIL only; no dependencies.

## Evidence and acceptance

Teacher/demo unit checksums and frozen report SHA passed. Exactly20 recomputed teacher report floating leaves differ,max4.440892098500626e-16. Structural/nonfloating values match. Comparison accepts only finite floating differences at abs1e-12/rel1e-12; bool,int,string,keys,list order,null stay exact. This is a reporting roundtrip tolerance,not a scientific metric/gate threshold. Return the authenticated canonical frozen report after validation so no historic score is rewritten. Actual model outputs,source hashes,fingerprints and declared gate thresholds stay exact.

## Global constraints

- Remain on unfinished E12 branch;preserve immutable de8493e execution checkout and all original runtime reports.
- No model calls,training,sampling,downloads,new SCC jobs,protected archives or deletion.
- Sequential two-core affinity/BLAS cap,PyTorch interop1;no overlapping verification processes.
- Hash final active checkpoints before metadata-only mmap load;validate same resolved config,step2000 and outcome/pointer identities.
- New results in report-repaired/,small committed summary/manifests and current UPDATES/JOB_LOG;no bulky artifacts in Git.

## Review focus

- Changed/corrupt units and checkpoints still rejected;no dropping integrity guard.
- Numeric tolerance never accepts bool/int/schema mismatch,NaN/Inf,or meaningful score drift.
- Reporting path must never construct models or call teacher/student generation.
- Original failed aggregate and frozen per-seed reports remain byte-identical.
- Every seed,quality gate,negative/null outcome and FID/KID reference limitation is reported.

### Task 1: Correct report roundtrip and checkpoint metadata validation

- [x] Regression tests: accept FP64 rounding but reject altered counts,structure,null/nonfinite/material metric changes; teacher/student roundtrip uses authenticated canonical report.
- [x] Metadata mmap uses identical checkpoint SHA/fingerprint/path checks and state validation; test corruption/mismatch/step readiness and no model constructor calls.
- [x] Observe RED,implement minimal fix,focused tests GREEN.

### Task 2: Rebuild and deliver saved-only report

- [x] Add saved-only report entrypoint preserving original report.json,archiving no files destructively,and recording input/output/code hashes and repair provenance.
- [x] Validate all teacher/demo/student committed units and final checkpoint metadata;run aggregation with canonical per-seed values and frozen gates.
- [x] Generate short Markdown summary/tables from aggregate JSON,seeds,budget and accounting;explicitly label teacher-reference torchvision-feature FID/KID and development-only evidence.
- [x] Full supported suite,format/lint/annotations and tiny saved-only fixture smoke under two cores;fresh final review and any regression fixes.
- [x] Commit source/docs/handoff then execute saved-only rebuild,verify all seeds and output integrity,commit small generated summary/manifests and update JOB_LOG/UPDATES. No push.

Completed: actual saved-only rebuild e739b5a validates all6checkpoints,2760input reference records and all outputs;bothquality gates pass. Original outputs and failed aggregate preserved. Final249-test suite passed;no model calls/new jobs.
