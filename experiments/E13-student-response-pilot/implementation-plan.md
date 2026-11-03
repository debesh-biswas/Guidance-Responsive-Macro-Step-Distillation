# E13 implementation ledger

Spec: spec.md. Native execution, isolated worktree, no new dependencies.

- [x] TDD pure four-step intervals/teacher-difference pairs and split exclusion.
- [x] Hash-bound pair/epoch recovery; uninterrupted versus resumed state test.
- [x] Lazy GPU adapter authenticates final E12 checkpoint and relocated cache;
      validates upstream equivalence and frozen parameters; renders all20images.
- [x] Tiny synthetic CPU smoke; lint/types available; full supported suite.
- [x] Whole-branch read-only review and fixes; commit execution source.
- [x] Freeze/audit one held GPU submission,log before release,reportID/runtime.

Ruling: E13 is pilot-only; real GAD comparison and bulk training are deferred
until actual fit/recovery/timing evidence and a registered new budget. No
full-student fine-tuning,threshold changes or confirmation access.

Review finding resolved before submission: immutable allocation admission binds
firstJOB_ID/source and rejects a second allocation; same-allocation attempts
archived and original soft deadline retained. Separate training/recovery timing
and setup/collection peak aggregation fixed. Eight focused tests pass.

Frozen row manifest generated from original annotations before model access:
train512 (E11 order reproduced),fresh dev64 after excluded prefix1216;pilot8/4.
Explicit runtime equality now binds that committed manifest before model calls.
Initial297-test suite passed; repeat final suite after this binding change.

Submitted exactly one pilot8406162,source91c87c843b30a1996b1a8b7922ac03cb800c696f,
live request audited,JOB_LOG committed before release. Queued; actual CUDA
fit/recovery/outcomes remain pending. Final supported suite298/298 passed.
