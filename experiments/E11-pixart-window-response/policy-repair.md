# E11 policy-consistency implementation repair

Work continues on unfinished E11, preserving original spec044464d and failed
job8196734. This is an implementation repair, not a new scientific setting.

## Observed failure and limits of diagnosis

Job8196734 saved1536 training pairs, then stopped before training on the first
development pair with `window endpoint differs from frozen E10 policy`.
Its logs explicitly warn that attention backward operations can be nondeterministic.
The old check compared two independently recomputed five-gradient trajectories
and did not record the discrepancy magnitude or the first differing boundary.
Thus saved evidence cannot attribute the actual mismatch to a particular CUDA
kernel or exclude differences in the duplicate implementation.

## Repair acceptance criteria (before any retry)

- Keep the frozen E10 sample_path, evaluator, policy, strengths, seeds, splits,
  input/target definitions, quality gates and atol1e-4/rtol1e-3 unchanged.
- Eliminate E11's duplicate sampling loop: capture noisy segment boundaries
  using callbacks around the existing frozen sample_path. The same conditional
  attention-observation path runs at active steps, including after-update mass.
- Compute all five local gradients inside that one guided reference trajectory.
  Capture first applied delta and x449 from it. Validate both actual raw x449
  and the saved response reconstruction by unguided continuation against the
  final clean latent from that SAME guided trajectory. Never re-run guidance
  to construct a supposedly deterministic reference. This tests continuation
  and serialization without treating independently varying gradients as equal.
- Keep strict mismatch rejection; persist shapes/dtypes, maximum/RMS error,
  failed-element counts and tolerance in failure diagnostics. Test that an
  actual endpoint or continuation error still fails.
- Before bulk generation, validate BOTH the first training and first development
  row with their registered noise seeds, then atomically save the validation
  record. No response training in this preflight. Per-backend checks remain.
- Add offline tests with deliberately varying gradient realizations: the old
  independent comparison can disagree while a same-realization split is exact;
  the repaired check must compute each policy gradient once. Add FP16 tests,
  active observation ordering and deliberate corruption/mismatch rejection.
- Preserve every failed-run artifact and the original verification.json. Changed
  execution fingerprints MUST reject old caches. Retry uses a fresh root
  `results/E11-pixart-window-response-policy-fix`; no implicit migration or reuse
  of the1536 old pairs. They remain diagnostic evidence, not revalidated data.
- Full sequential two-core suite, tiny CPU fixture in the PixArt environment,
  Ruff/annotations/compile/shell checks; no dependencies or local pretrained calls.

## Execution boundary

User asks to fix the failure, not to submit another full job. Prepare and push
this repair and exact retry command; no automatic SCC job or confirmation access.
GPU equivalence and actual nondeterminism mechanism remain unverified until a
separately approved SCC retry/preflight. The existing conservative budget bounds
two full trajectories per pair and still covers the frozen-loop implementation;
retain about6GPU-hours planning allowance and12h checkpointed request.
