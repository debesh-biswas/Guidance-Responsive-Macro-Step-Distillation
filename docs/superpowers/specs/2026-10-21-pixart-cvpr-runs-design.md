# PixArt controlled experiments and professor presentation

User authority: 2026-10-21 goal explicitly asks to plan then implement, preregister
new experiments as necessary, queue GPU jobs without another approval, commit
without prioritizing pushes, and build a narrative HTML for the professor.
This is setup and submission, not a guarantee of CVPR acceptance or completion
of training overnight.

## Evidence and design choices

E11 repaired job8213632 has terminated normally: scheduler exit0,2756s,
NVIDIA L40S, scc-511,2026-10-20T19:07:02Z–19:52:58Z. Scientific status is
`development_response_failed`: learned response improves MSE but loses CSR to
scalar and misses the absolute floor. Do not rerun, open confirmation, change
E11 gates or present true-state response as a successful fast student.

Preferred approach: close E11 with generated summaries and a bounded evidence
review, then E12 independently establishes fresh student baselines and the
missing prompt-only control. Alternative reuse of released GAD is useful as a
reference, but confounds student training. Random initialization of a generator
would change the problem and waste established teacher pretraining. Use fresh
copies of the original pretrained PixArt transformer for TDM and TDM+GAD.
The user chose fresh student distillation; the exact implementation below is
an agent design choice, not a reported user hyperparameter decision.

E12 is independent baseline evidence, not advancement of the failed response
hypothesis. Document that distinction in decision0003. Approximate response
transfer and an ours-equipped student remain blocked until separately registered
response work passes its confirmation. Do not implement a speculative estimator
as if it were validated. Illustrate the proposed student-state interface as planned.

## Components

1. Close E11 on its current branch, full supported verification, merge locally
   to main before allocating E12. Retain all original caches and null findings.
2. Register E12 before execution: fixed teacher prompt/box factorial and fresh
   full-parameter TDM ± GAD, matched initialization/seeds/data/schedule/budget.
3. Reuse pinned upstream GAD and proven M2 instrumentation through NEW modules.
   Never alter upstream or earlier experiment execution files. Implement a
   bounded disk embedding store instead of loading128K T5 outputs into RAM.
4. Distillation: original PixArt initialization,64 examples/iteration,2000
   attempted alternating updates,student4e-6/fake2e-5,AdamW8bit,betas(.9,.999),
   FP16,gradient checkpointing,maxnorm1,total900,CFG4.5,h.01,λ0/1.
   Seeds9601/9613/9623. No LoRA, released distilled initialization or smoke
   checkpoint promotion. Log skipped applied updates separately.
5. Training-only fixed128000 caption order (64*2000) from original COCO train
   manifests, disjoint from every validation image. Same order for all arms;
   independent per-iteration RNG seed from training seed/iteration for paired
   exogenous draws; extra GAD random draws do not change next iteration's seed.
6. CPU-memory-bounded atomic SQLite embedding cache, pinned textencoder/tokenizer,
   hash-verified entries and resumable preparation on GPU. No new dependencies.
7. Atomic two-model/two-optimizer/scaler/scheduler/RNG/batch recovery every125
   iterations and final; validate sources/config/input/model hashes BEFORE
   restoring or trusting a completed marker. GPU-hours estimated from actual
   M2 throughput with explicit hardware/checkpoint overhead uncertainty.
   Alternate checkpoint slots from the active pointer, never step parity.
   Stop gracefully before10h45m with a validated checkpoint and resume_ready
   outcome; fatal predecessors must reject continuation. Check disk for at
   least500GiB reserve: raw embedding upper bound125829120000bytes plus
   six two-slot checkpoints and temporary writes. One SQLite writer,DELETE
   journal,read-only bounded retrieval,no WAL filesystem assumption.
8. Scheduler: configured project/email,48GB GPU,2 CPU cores/job,64GB host memory,
   12h walltime. At most two GPU jobs concurrently via two dependency lanes;
   <=4 batch cores plus sequential2-core desktop verification. Queue finite
   continuation jobs; inspect actual predecessor success/checkpoints rather
   than treating hold_jid completion as success. No automatic parameter fallback.
9. New teacher control job:64 fixed E11 dev prompts*3 paired noise seeds*4 arms
   (original/no box,spatial prompt/no box,original/5nudges,spatial/5nudges).
   Spatial caption template fixed from box-center thirds before sampling.
   Shared original-caption CLIP primary; conditioning-caption CLIP secondary.
   Frozen detector,box rule,CLIP/KID definitions; no threshold changes.
   Save all images,latents,nudge diagnostics and bounded first3 per-nudge arrays.
10. Fresh student final checkpoints evaluated on the same dev prompts with
    original captions,4 steps,no box nudges; no gated ours-transfer run.
    Report every seed,quality,time/work and raw uncertainty; no best-image selection.
11. After submitting all appropriate jobs, rewrite HTML as one narrative:
    approach/method → GAD difference → teacher original/prompted/guided → student
    coming/status → five-nudge mechanics → planned student intermediate-state
    interface. Inline deterministic SVG diagrams,actual sources and prompts,
    equal image sizing, fixed first indices, no fabricated pending outputs.

## Constraints and acceptance

No official test archives or confirmation prompt contents. No model calls on
interactive desktop. No new runtime dependencies. Local verification sequential
2-core affinity/BLAS/inter-op1; formal batch total cores bounded as above.
No destructive cleanup. User opts out of repeated design approval: plan is
recorded and executed autonomously. Commit scientific specs BEFORE runs.
Superpowers are installed; native execution, tests-first code and final fresh
review are used. Work in existing checkout/dedicated branch to preserve shared
runtime artifact paths; do not create speculative stacked worktrees.

Acceptance: E11 closed with provenance; E12 spec committed; tiny CPU smoke,
resume/corruption/mismatch tests,static checks/full suite and independent review;
real queued job IDs/resources recorded in JOB_LOG and versioned manifests; HTML
rendered with correct ordering/diagrams and explicit pending/gated statuses.
Completed training/scientific success is NOT claimed merely from queueing.
