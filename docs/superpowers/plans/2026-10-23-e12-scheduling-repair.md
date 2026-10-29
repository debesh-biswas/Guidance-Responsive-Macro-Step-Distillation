# E12 scheduling repair implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Correct,verify and replace canceled E12 jobs within the user's CPU cap.
**Architecture:** One allocation ordering chain,separate scientific prerequisites; eight allocated GPU-job cores but two numeric workers; explicit archived replacement queue.
**Tech Stack:** Existing Python,unittest,bash,SGE; no dependencies.
**Spec:** experiments/E12-pixart-student-baselines/spec.md (2026-10-23 amendment).

## Global Constraints

- GPU8cores*8G/core=64GiB,one>=48GB GPU,48h; CPU2cores/16GiB/1h.
- One allocation at a time; local tests/smokes sequential2cores and finish before release.
- Soft stop168300s; checkpoint125attempts; unchanged training/evaluation protocol.
- Preserve canceled records; submit held; email begin/end/abort; no push.

## Review Focus

- CPU presentation ordering must not become an invalid scientific predecessor.
- Canceled IDs must be verified absent before archive/replacement; retries must not duplicate jobs.
- Worker subprocess affinity must stay2 even with NSLOTS8.
- Slot metadata,entry validation and shell resource requests must agree.
- All CPU/GPU jobs must be serialized,including postprocessing.

### Task 1: Implement and verify scheduling repair

**Files:** protocol.py,queue.py,run.py,train.py under src/guidance_benchmark/pixart/student; scripts/active/run_e12_scc.sh; tests/pixart/student/test_queue.py and scheduling tests; E12 README,budget generator and verification metadata.
**Interfaces:** Job.ordering_dependencies for scheduler only; allocation_resources(action) and validate_allocation(action,environment); enqueue(...,new_attempt=False).

- [x] Write failing tests: full graph maximum weighted concurrency<=8,all CPU barriers; science-vs-order separation;8/2core allocation validation;48h/168300s consistency;worker subprocess2core cap;explicit replacement archives and absent-ID checks;idempotent partial queue.
- [x] Run focused tests and observe RED.
- [x] Implement minimal repair and regenerate budget/docs.
- [x] Run focused/full supported suites,tiny CPU smoke,Ruff/shell/JSON checks sequentially under2cores. Expected all pass; frozen E1–E11 paths unchanged.
- [x] Fresh final reviewer checks changed scheduling/runtime paths; fix important findings with regression tests. Commit verified source and UPDATES.

### Task 2: Validate SCC eligibility and replace queue

**Files:** immutable execution checkout; E12 jobs/,queue/release/attempt records; JOB_LOG.md,UPDATES.md.
**Interfaces:** verified Task1 checkout and explicit new-attempt enqueue.

- [x] Validate general enabled queue eligibility for8G/core,48G GPU,48h and eight slots; expected at least one enabled compatible queue.
- [x] Create clean immutable checkout with existing ignored runtime symlinks; verify source and shell hashes.
- [x] Submit19 replacement slots held,archive canceled queue/release,commit metadata. Expected19 real unique IDs.
- [x] Audit all live resources,mail,dependencies and worker settings before release; expected exact matches and serial ordering.
- [x] Release only recorded19 user holds,verify first ready/rest dependency-held,and record actual IDs and estimates. No local tests overlap running8core allocation.

### Approved continuation: E12 metrics, then Task2 submission

**Spec:** spec.md Metric amendment2026-10-23; user approves exact proposed metrics.
**Interfaces:** student/metrics.py placement_metrics,frechet_distance,DetectionRecorder,PlacementEvaluator; controls.report_units adds per-seed/aggregate fields and metric_protocol; evaluate uses E12 wrapper and preserves quality gates.

- [x] Register amendment before runs; no new dependencies or real-image archive.
- [x] Five regression tests RED: missing metric API/report fields.
- [x] Implement metrics/recorder and pipeline wiring; preserve E1–E11 paths.
- [x] Full sequential2core suite,tiny CPU smoke,lint/shell; fresh metric review.
- [x] Continue Task2: verify all3scripts suitable via qsub -w v,clean execution checkout,explicit new-attempt held19slots,record/audit/commit,release/verify/update job log.

Completion: corrected sources de8493e; audited registration1f7ee18; all19 attempt2 IDs8256978–8256996 released2026-10-23T05:40:45Z. Immediate snapshot1queued/18dependency-held. Experimental results remain pending; no merge/push.
