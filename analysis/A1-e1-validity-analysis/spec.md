# A1: E1 Validity-Failure Analysis

STATUS: completed

## Question

Why did the learned E1 response reduce aggregate valid-image rate from
`0.84833` for the fitted-scalar baseline to `0.72958`, despite improving
response MSE and constraint satisfaction?

## Inputs and Scope

- Reuse the frozen E1 teacher and response checkpoints.
- Replay validation target rows 200--999 with E1 seeds 29, 31, and 37,
  50 teacher steps, intervention time 0.5, and guidance strength 200.
- Analyze scalar, learned, and oracle outputs paired by seed and sample ID.
- Do not retrain either model, vary E1 settings, or load `test.npz` or
  `test_targets.npz`.

## Diagnostics

For every method and paired sample, record the existing evaluator geometry,
position error, raw response MSE, correction norm, raw output range, and the
fraction of pixels clamped below zero or above one. Record each applicable
invalidity flag independently:

- empty foreground;
- main-component fraction below 0.95;
- radius below 2.5 pixels;
- radius above 5.5 pixels;
- fitted-disk IoU below 0.85.

The primary diagnostic cohort is scalar-valid/learned-invalid pairs. Summarize
that cohort per seed and in aggregate. Also stratify it by quartiles of target
distance to the image boundary, perturbation norm, learned-response norm, and
clipped-pixel fraction. Quartile boundaries are computed once from all 2,400
registered sample-seed pairs and included in the report.

## Interpretation Rule

An invalidity mechanism is called dominant only when its flag occurs in at
least 50% of scalar-valid/learned-invalid pairs. Multiple mechanisms may be
dominant because flags overlap. If none reaches 50%, report a mixed failure.

Map the observed result to one follow-up direction without implementing it:

- clipping or response-norm concentration: response magnitude control;
- fragmentation or low disk IoU: structure-aware response objective;
- radius failure: mass or radius preservation;
- boundary concentration: spatially conditioned correction;
- no dominant pattern: response-parameterization review.

## Outputs and Acceptance Criteria

- An ignored per-sample CSV, aggregate JSON report, and diagnostic PNG.
- A generated, committed Markdown summary whose numbers come from the JSON
  report rather than manual transcription.
- Aggregate scalar, learned, and oracle metrics reproduce the E1 report within
  numerical tolerance.
- Every row is keyed by seed, sample ID, and method with deterministic ordering.
- Unit tests cover every invalidity flag and a tiny deterministic end-to-end
  analysis run.
- The SCC replay records commit, dirty state, configuration, hashes, hardware,
  scheduler job ID, and start/end time.

This analysis is descriptive. It makes no significance claim and cannot reopen
the failed E1 gate or authorize approximate-state work.
