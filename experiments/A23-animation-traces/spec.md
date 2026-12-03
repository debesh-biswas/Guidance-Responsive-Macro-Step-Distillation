# A23: animation traces for the remaining run-A and run-B methods

Branch `A23-animation-traces`, from `E47-run-a-student-variants`, with `E48-run-b-completion` merged in (the code of E46, E47 and E48). This is a visualisation only and makes no claim. User: "queue animation jobs".

## Methods

- **Run A:** `teacher_runa_fenced`, `teacher_runa_anchored`, `runa_push_p075`, `runa_push_p075_anchor`, `runa_push_p075_nolate`.
- **Run B:** `teacher_anchored` (E43), `combo_full_n2_e030_p075_rboth_a224`, `combo_early_n2_e030_p075` (no later nudges), `combo_late_n2_e030_p075_rmask` (no early nudges).

## How frames are recorded

The generation routines (`_run_combo`, `run_runa_student`, `run_teacher_matched`, `run_teacher_runa`) call an optional `_frame` hook at each step, nudge pair, region marking, push and background copy. With no hook set the calls do nothing, so generation is unchanged. `trace.run23` sets the hook and records the decoded clean estimate at each point.

**Fidelity check:** each traced final image must equal a second, untraced `run_push` of the same method, row and noise (mean pixel difference ≤ 1).

**Rows:** the A16 rows (541911, 529649, 400554), replicate-0 noise and replicate-0 networks.

**Resources:** 1 job, 1× L40S, about 15 min.
