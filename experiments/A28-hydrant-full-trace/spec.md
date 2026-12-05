# A28: teacher and baseline traces for the fire-hydrant prompt

Branch `A28-hydrant-full-trace` (from `A27-run-a-failure-trace`). It is a visualisation only and makes no claim.

**Why:** the user wants the hydrant prompt (A27 row 558436) shown like the polar bear: a teacher slide and a student slide ("Generation example 2").

**Methods:**
- **A16-style traces (`trace.run`):**
  - `teacher_unguided`;
  - `teacher_guided` (run A, arm window-1-0.30);
  - `teacher_runb_box` (run B, arm window-0-0.30, the same nudges as `pusheval.run_teacher_runb_box`);
  - `teacher_fenced` (run-B matched, fenced);
  - `student_unguided`;
  - `student_self_guidance`.
- **A23-style hooked traces (`trace.run23`):**
  - `teacher_runa_fenced`;
  - `teacher_runa_anchored`;
  - `teacher_anchored` (run-B matched, fenced, background kept).

The students with learned push come from A27. Replicate-0 noise is used.

**Fidelity:**
- Each traced final image must equal the project generator (`all_match`).
- After the job, the finals are compared with the stored test-set images where they exist: E38 teacher and student stores, E42/E43 and E46 teacher stores, and E48 `teacher_runb_box`.

**Resources:** 1 L40S job, about 15 min.
