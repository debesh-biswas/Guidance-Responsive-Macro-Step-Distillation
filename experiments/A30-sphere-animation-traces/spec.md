# A30: animation traces for the spherical Gaussian constraint teachers and their students

Branch `A30-sphere-animation-traces` (from `E51-sphere-guided-teacher`). It is a visualisation only and makes no claim. User: "do animation jobs for spherical teacher, same two exampels".

**Rows:** the deck's two animation prompts, polar bear (541911) and fire hydrant (558436); replicate-0 noise.

**Methods:**
- **Teachers:** `teacher_dsg_w1_g010` (run A window) and `teacher_dsg_w0_g005` (run B window).
- **Run-A recipe students (E53 network):** `spha_runa_push_p075`, `spha_runa_push_p075_anchor`, `spha_runa_push_p075_nolate`.
- **Run-B recipe students (E52 network):** `sphb_combo_full_n2_e030_p075_rmask`, `sphb_combo_full_n2_e030_p075_rboth_a224`, `sphb_combo_early_n2_e030_p075`, `sphb_combo_late_n2_e030_p075_rmask`, `sphb_combo_full_n0_e030_p075`.

**Hooks:** `run_teacher_sphere` now emits `_frame` calls:
- a start frame;
- one frame per teacher step, of kind "sphere" on guided steps and "step" otherwise.

The student methods already emit frames. Generation is unchanged.

**Fidelity:**
- every traced final must equal an untraced run (`trace.run23`);
- finals are compared afterwards with the stored test-set images (E51, E52, E53 stores).

**Resources:** 1 L40S job, about 15 min.
