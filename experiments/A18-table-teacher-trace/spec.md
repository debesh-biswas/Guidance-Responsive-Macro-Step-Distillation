# A18: trace the results-table guided teacher

Branch `A18-table-teacher-trace`, from `main` 8fe38a8 (A17 merged). This is a visualisation only and makes no claim.

## Why

The user: "in teacher with box guidance … it should be normal like the older one with less guidance".

The A16/A17 `teacher_guided` trace used the push-target guidance: window 0 (899–719), 0.06 per step, whole image. That is how the training data are made, not the guided teacher in the results table.

## Change

`teacher_guided` is traced with the registered table setting `window-1-0.30`: one nudge per step at 674, 629, 584, 539 and 494, strength 0.06 each (total 0.30), whole image, classifier-free guidance 4.5, 20 steps.

## Rows and check

- **Rows and noise:** the same as A16/A17. All six methods are traced again.
- **Fidelity check:** every final image equals `sample_path` with the same arm and noise.

## Resources

1 job, about 5 min.
