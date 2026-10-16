# A3: E2 Residual Validity Analysis

STATUS: completed

## Question

Why did the selected E2 structure-aware response reach confirmation validity
`0.82800` rather than the registered scalar-relative floor `0.83333`, despite
beating the scalar on response MSE and constraint satisfaction and recovering
most of E1's validity loss?

## Inputs and Scope

- Reuse the frozen E1 teacher checkpoint and selected E2 structured-response
  checkpoint (`lambda=0.1`, epoch 20).
- Replay the existing E2 confirmation targets with seeds 43, 47, and 53, 50
  teacher steps, intervention time 0.5, and guidance strength 200.
- Analyze fitted-scalar, structured, and oracle outputs paired by seed and
  confirmation sample ID.
- Verify the replay reproduces every registered aggregate in
  `reports/e2-structure-aware-confirmation.json` within `1e-6` before accepting
  any diagnostic output.
- Do not train or select a model, vary any E2 setting, load either test archive,
  or treat the E2 confirmation cohort as development data.

This is a descriptive post-confirmation analysis. Any later repair experiment
must register a new protocol and use a new, untouched confirmation archive.

## Diagnostics

For every method and paired sample, record the existing evaluator geometry,
position error, raw response MSE, correction norm, perturbation norm, raw output
range, and clamped-pixel fractions. Record each applicable invalidity flag
independently:

- empty foreground;
- main-component fraction below 0.95;
- radius below 2.5 pixels;
- radius above 5.5 pixels;
- fitted-disk IoU below 0.85.

The primary cohort is the 247 registered scalar-valid/structured-invalid
sample-seed pairs. Summarize it by seed and in aggregate. Also stratify it by
quartiles of target distance to the image boundary, perturbation norm,
structured-response norm, and clipped-pixel fraction. Quartile boundaries are
computed once from all 3,000 structured sample-seed pairs.

## Interpretation Rule

An invalidity mechanism is dominant only if its flag occurs in at least 50% of
the primary cohort. Flags may overlap. If none reaches 50%, report a mixed
failure.

Map the result to one follow-up direction without implementing it:

- clipping or response-norm concentration: response magnitude calibration;
- fragmentation or low disk IoU: stronger structure/shape preservation;
- radius failure: mass or radius preservation;
- boundary concentration: spatially conditioned correction;
- no dominant pattern: response-parameterization review.

The analysis recommends a direction only. It does not choose hyperparameters,
reopen the failed E2 gate, or authorize approximate-state work.

## Outputs and Acceptance Criteria

- Ignored per-sample CSV, aggregate JSON report, and diagnostic PNG.
- A generated, committed Markdown summary whose numbers come from the JSON.
- Exact reproduction within `1e-6` of scalar, structured, and oracle aggregate
  validity, CSR, position error, and response MSE in the E2 confirmation report.
- Exactly 9,000 deterministic diagnostic rows keyed by seed, sample ID, and
  method, including exactly 247 scalar-valid/structured-invalid pairs.
- Unit tests cover generic candidate naming and a tiny deterministic E2 replay.
- The SCC replay records commit, dirty state, configuration, hashes, hardware,
  scheduler job ID, and start/end time.

## Compute Budget

Use one SCC GPU with at least 16 GB memory, at most four CPU cores, and a
one-hour wall-time ceiling. Expected runtime is 5--15 minutes based on A1 and
the E2 confirmation runtime. Request begin, end, and abort email notifications
to `dbeeby@bu.edu`. This replay does not require a training checkpoint because
it contains no iterative fitting; partial CSV/JSON persistence is unnecessary
at the registered scale.

Approximate-state E3 remains blocked regardless of the diagnostic outcome.
