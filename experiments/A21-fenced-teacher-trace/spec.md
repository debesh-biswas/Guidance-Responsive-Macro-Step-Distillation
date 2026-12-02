# A21: trace the E42 fenced teacher

Branch `A21-fenced-teacher-trace`, from `main` b8d021b. This is a visualisation only and makes no claim.

## Why

The user: the animation slide should show the fenced teacher, which is the one in the main table, not the E41 unfenced one.

## Change

`teacher_fenced` is traced frame by frame as `run_teacher_matched(..., fence_all=True)` does it:
1. **899:** 2 whole-image half nudges.
2. **Edit region:** from an unguided look-ahead (pre-pass) to 674.
3. **Window 0:** nudges at 0.045, fenced to the region.
4. **674 and 449:** 2 half nudges each, fenced to the same region.

## Rows and check

- **Rows and noise:** as in A16–A18; all 7 methods are traced.
- **Fidelity check:** each final image equals the generator's image.

## Resources

1 job, about 6 min.
