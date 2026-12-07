# E59: box-guidance teacher on shifted windows (steps 2–6, 3–7, 4–8, 5–9)

Branch `E59-shifted-teacher-windows`, from `main` (`ed0a7d2`).

User: "Can we run them quickly? 2 to 6, 3 to 7, 4 to 8, and 5 to 9. And can we do it right now before the other jobs?"

## Question

Run B (teacher steps 1–5) places the most objects but drifts and fails the quality limits; run A (steps 6–10) is clean but late. Does a window in between keep most of run B's placement while passing both limits?

## Methods (fixed now)

The 20-step teacher (classifier-free guidance 4.5) with one 0.06 whole-image box-energy nudge before each step of the window, exactly as the run-A and run-B teachers (`sample_path`): `teacher_box_s2_6`, `s3_7`, `s4_8`, `s5_9`, plus the run-B teacher (`teacher_runb_box`) on the same rows. The run-A teacher and the unguided teacher are read from the E35/E38 teacher store of the same rows.

## Rows and measures

E38 tuning set B (256 val2017 rows, `e38_tune_rows("B")`), replicate-0 noise — **tuning rows, not the test set**, so no window is chosen on test results. As E51 stage 1a: objects in box (IoU ≥ 0.5), CLIP ratio, KID excess, masked KID; background kept afterwards on CPU.

## Decision rule (fixed now)

A shifted window is a candidate for its own student only if it places at least 3 points more objects than the run-A teacher on these rows **and** passes both limits (CLIP ratio ≥ 0.95, KID excess ≤ 0.00685). Otherwise no new student is built. Building a student for a candidate is a separate, separately approved unit (new push data and network).

## Compute

1 job (`e59-tune-B`, replicate 0), 1 L40S, h_rt 3 h, mail on begin/end/abort; about 1 GPU-hour. Queued ahead of the pending E57/E58 jobs (their priority lowered; running jobs untouched).
