# PixArt CVPR Run Setup Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans task by task, with
> test-driven-development and verification-before-completion.

**Goal:** Queue reproducible fresh PixArt distillation and teacher prompt controls,
close E11 from its actual evidence, and deliver the requested narrative HTML.
**Architecture:** Frozen E1–E11 execution paths stay untouched. E12 adapters reuse
pinned upstream/M2 interfaces while new disk-backed conditioning and full recovery
keep formal jobs bounded and restartable. Scientific response transfer stays gated.
**Tech Stack:** Existing Python/PyTorch/diffusers/accelerate/bitsandbytes/Pillow,
stdlib SQLite, SGE SCC scheduler, offline HTML/inline SVG.
**Spec:** docs/superpowers/specs/2026-10-21-pixart-cvpr-runs-design.md

## Global Constraints

- Local numerical verification: sequential2-core affinity,BLAS limits,inter-op1.
- Batch:2cores/job,at most2 concurrent GPU jobs,48GB GPU,64GB RAM,12h,email abe.
- No confirmation/test access,new runtime dependencies,gate changes or deletions.
- E11 closure/merge before E12 branch; preregistration before model execution.
- Fresh initialization from original teacher,not released GAD or smoke weights.

## Review Focus

- Scheduler predecessor failure must not be mistaken for readiness.
- Interrupted cache publication must not expose partial embeddings.
- Resume must reject configuration/source/data/model corruption before GPU work.
- A finished marker alone must not validate a checkpoint or selected model.
- Prompt rewrite must retain category tokens and paired noise; no image substitution.

## Task 1: Close E11 and register bounded baseline decision

Files: E11 summarize.py,summary.json/.md,jobs/8213632.json,JOB_LOG.md,
UPDATES.md,docs/decisions/0003-independent-student-baselines.md,roadmap/README.
Interfaces: consume report.json/run.json and scheduler accounting; emit generated
summary/provenance and preserved negative decision. No new model execution.
- [ ] Generate seed-aware summary directly from saved JSON; validate source hashes.
- [ ] Record scheduler times/GPU/runtime and all failed gates without changing spec.
- [ ] Run full suite with two-core guard; commit; merge locally; record merge.
Expected: full suite passes; negative report preserved; confirmation absent.

## Task 2: Register E12

Files: experiments/E12-pixart-student-baselines/spec.md,README.md,config.json,
budget.json,sources.md; docs decision/plan ledger; UPDATES.md.
Interfaces: consumes E11 closure and M2 timing; produces immutable E12 protocol.
- [ ] Allocate next E12 from clean main; pin teacher control factorial, prompt
  rewrite, embedding/training order,all seeds,iterations,evaluators and decisions.
- [ ] Generate budget from actual M2 timing,explicit checkpoint/hardware margin.
- [ ] Commit spec before implementing/running formal jobs.
Expected: new registered commit; unchanged earlier experiment paths.

## Task 3: Disk conditioning and robust formal distillation

Files: src/guidance_benchmark/pixart/student/{protocol,conditioning,runtime,train}.py;
tests/pixart/student/{test_protocol,test_conditioning,test_runtime}.py.
Interfaces: protocol validates config and inputs; ConditioningStore retrieves
hash-verified tensors by token key; StudentHooks supplies encoder/runtime to
pinned instrumented upstream; Runtime snapshots both models/optimizers/RNG.
- [ ] RED tests: fixed order/template,cache incomplete/corrupt/mismatch,bounded
  retrieval,unsafe paths,atomic resume,two-optimizer continuous/resumed equality,
  completed checkpoint validation,predecessor failure and zero-GAD control.
- [ ] Run focused tests and observe failures before implementing owning modules.
- [ ] Implement existing upstream hooks with new bounded cache and full recovery;
  sources/config mismatch fail closed,no automatic OOM or precision changes.
- [ ] GREEN focused tests; commit with UPDATES evidence.
Expected: all new fixtures pass; actual pretrained calls restricted to batch.

## Task 4: Paired teacher controls and student evaluation

Files: student/controls.py,evaluate.py,run.py; tests/pixart/student/test_controls.py;
scripts/active/run_e12_scc.sh.
Interfaces: consume fixed prompts and source hashes; emit resumable atomic PNG/
latent/score units,per-seed summaries and final checkpoints; evaluate exact final
step only. Existing frozen teacher/evaluator interfaces are imported unchanged.
- [ ] RED tests: same prompt pairing,deterministic spatial templates,category
  preservation,empty/per-item failure,total-denominator reporting,identity of
  zero-box baseline,dependency/phase protection and scheduler resources.
- [ ] Implement teacher4-arm factorial and unguided4-step student evaluation;
  bounded first3 per-step traces; no confirmation/test phases exposed.
- [ ] GREEN tests; tiny CPU fixture end-to-end,cache/resume/corrupt checks.
Expected: saved fixture reports reproduce; failures observable; sources untouched.

## Task 5: Verify and queue

Files: E12 verification.json,jobs/*.json,JOB_LOG.md,UPDATES.md,finite submission plan.
- [ ] Sequential two-core full suite/static checks/shell syntax; fresh branch review.
- [ ] Fix material findings with regression tests and rerun affected checks.
- [ ] Commit execution sources before submitting; read-only SCC queue dedup check.
- [ ] Queue common conditioning/control prerequisite then6 matched arm/seed runs
  in2 finite dependency lanes with validated continuation slots; log actual IDs,
  submission times,resources,source commits,expected duration and outputs.
Expected: qstat confirms actual queued jobs and dependencies; no local model runs.

## Task 6: Narrative presentation after queueing

Files: E11 explainer template/builder or new presentation adapter,docs/research/
pixart-input-output.md,ignored HTML/ZIP/preview,UPDATES.md.
- [ ] Replace navigation tabs with ordered sections:method,GAD comparison,
  original/prompted/guided teacher,student coming,five nudges,planned student state.
- [ ] Add inline SVG diagrams for teacher gradient nudges and planned student
  boundary/response interface; mark retained674 boundary honestly.
- [ ] Populate only existing images/results and real submitted-job manifests;
  label queued/missing outputs. Preserve exact prompts,paired seeds,source hashes.
- [ ] Render browser,verify order/labels/source hashes and archive;commit locally.
Expected: portable offline HTML suitable for professor,all pending claims explicit.

## Execution ledger

- Ruling: User explicitly authorizes autonomous execution; Superpowers' extra
  design approval pauses are superseded. Work in the current dedicated branch,
  then clean main/new E12; preserve runtime paths rather than add a worktree.
- Ruling: E11 failed development. No E11 confirmation or response-equipped
  student run is eligible. Fresh plain/GAD student baselines are independent;
  response transfer remains gated. Cost: the full method is still not validated.
- Prior goal turn: progress (viewer committed). Current authoritative E11 report
  changes next action: close failed study rather than re-submit unchanged E11.

- Builder review: independent design reviewer completed, no code/tests/models run.
  Incorporated decision0003 scope exception, measured51.73GPU-hour training
  floor, pointer-alternated checkpoints, graceful continuation status checks,
  disk reserve and matched four-arm prompt evaluation.
- Task1 RED: summary regression fails on missing summarize module; GREEN passes
  after implementation. Full supported suite197 passed117.231s; no pretrained calls.

- Task1: complete, E11 closure84d72b7 locally merged; closure regression RED→GREEN, full197 pass.

- Task2: E12 spec/config/budget written before implementation; registration commit next.

- Task2: complete; scientific preregistration7fd5f96 precedes new execution code.
- Task3: core protocol/cache/recovery implemented. Six focused CPU tests pass,
  including exact continuous-vs-resumed two-model optimizer recovery. Initial
  five boundary tests observed RED missing modules then GREEN. Ruff format/lint/
  annotations pass. Formal actual-device preflight/worker written; GPU evidence
  pending. No formal training or sampling locally.
