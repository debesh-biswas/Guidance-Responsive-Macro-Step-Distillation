# E46: run-A student and matched run-A teachers on the test rows

Branch `E46-run-a-evaluation`, from `main` 53efd21. This is stage 4 of E45. User (2026-12-02): "queue the remaining two teachers for run A and the student with learned push on run A".

**Precondition, met before registration:** the E45 continue rule. The held-out net cosine is 0.592 (s0) and 0.591 (s1), against a scalar-nudge reference of 0.166; s2 was still training at registration. The student method refuses to run if its replicate's network fails this rule.

## Methods (fixed now)

### Student with learned push (run A): `runa_push_p075`

1. Plain student steps at 899 and 674 (no nudges, as in the E45 training inputs).
2. Edit region M from the student's own attention at 449 (`inputs449`).
3. The run-A push from E45 `big_all_s{replicate}` (`pushnet.SECOND`), ×0.75 (the run-B method's scale, kept for symmetry and not tuned), inside M by construction.
4. 2 half-strength nudges at 449 (η 0.03), applied in sequence and fenced once per pair to M.
5. Student steps at 449 and 224.

### Teacher with matched guidance, fenced (run A): `teacher_runa_fenced`

1. Teacher steps 1–5 (899…719) unguided.
2. At 674: edit region M from an unguided teacher look-ahead to 449 (teacher attention at 449).
3. Before each of steps 6–10 (674…494): one nudge at η 0.045 (= 0.06 × 0.75), kept inside M.
4. At 449: 2 half nudges (η 0.03), each kept inside M.
5. Steps continue to the end; classifier-free guidance 4.5 throughout.

### Teacher, matched, fenced, background kept (run A): `teacher_runa_anchored`

As `teacher_runa_fenced`, plus an unguided teacher run from the same state at 674. After every step whose new noise level is ≥ 224, the state outside M is replaced by that run's state (as in E43). The last 5 steps run free.

## Rows and comparison

- **Rows:** the E38 rows (4 shards × 256 × 3 replicates) and the E38 teacher stores, as in E41–E44.
- **Comparison:** placement by paired bootstrap against the run-B method (`decide41`); quality as per-shard means; background kept with the A19 per-image measure.

This is descriptive and changes no earlier decision.

## Jobs

12 jobs (4 shards × 3 replicates), each running all three methods. They are held until E45 training ends, because the student needs `big_all_s{replicate}`. About 50 min each, about 10 GPU-h. 1× L40S, 8 slots, h_rt 24:00:00, email bea.

**Amendment, before any run:** the teacher and student were first planned as separate job sets (E46 and E47). They are merged into one unit so all three methods write one store per shard.
