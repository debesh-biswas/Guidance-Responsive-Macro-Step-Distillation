# E3: Teacher Guidance Calibration

STATUS: completed

## Status and Motivation

Pre-run specification; implementation is complete and formal execution is pending.
E2 failed its validity gate. A3 diagnosed residual endpoint geometry failures,
but improving response imitation alone cannot make the teacher intervention
more effective. Existing evidence is recorded in
`experiments/E2-structure-aware-response/summary.md` and
`analysis/A3-e2-validity-analysis/summary.md` (jobs 7932012 and 7963748).
E1 and E2 decisions remain unchanged.

The oracle is the exact frozen teacher continuation after one intervention,
not an optimal constraint solver. This experiment isolates its control-quality
tradeoff before any further response training.

## Hypothesis

Changing the strength and time of a single centroid-guidance intervention can
increase teacher constraint satisfaction by at least one absolute percentage
point over the current intervention, while losing at most two absolute
percentage points of validity and retaining at least 90% valid images.
These are new prospective calibration criteria, not revised E2 criteria.
A one-point improvement is an engineering threshold, not a significance claim
or evidence that the resulting absolute success rate is sufficient for a
practical application.

## Frozen Model and Mechanics

- Teacher: `artifacts/e1-teacher.pt`; check SHA-256 against
  `reports/e1-teacher-training.json` before any model execution.
- Pixel-space rectified-flow `VelocityUNet(base_channels=32)`; no teacher or
  response training, checkpoint changes, or response-model calls.
- Preserve the existing 50-step sampler, centroid objective, endpoint estimate,
  gradient scaling, batch size 128, image clamping, and geometry evaluator.
- One intervention per trajectory; no multi-intervention schedule.
- Guidance strength multiplies the state gradient. It is separate from E2's
  soft-Dice loss weight, which is absent from this experiment.
- Position tolerance stays 0.05; validity thresholds stay main-component
  fraction >=0.95, radius in [2.5, 5.5], and disk IoU >=0.85.

## Development Sweep and Baselines

Use only `data/benchmark/validation_targets.npz` rows 0--199 and their IDs,
paired across teacher noise seeds 103, 107, 109. These are development targets
already used for model selection; no independent confirmation claim is made
from them. Record the archive hash and exact row slice.

Evaluate the Cartesian grid:

- guidance strengths: 50, 100, 200, 400, 800;
- intervention times: 0.3, 0.5, 0.7.

This gives 15 settings, including the current reference (200, 0.5).
Include unguided generation as a control. Use identical initial noise and
target order for every setting within each seed. All intervention times align
with the existing sampler boundaries. Compute the unguided control once per
seed; any cached trajectory reuse must preserve numerical equivalence.
Report all settings, including invalid outputs and negative results.

For each setting, summarize across seeds with arithmetic mean and population
standard deviation (ddof=0). Development eligibility requires all three:

1. mean CSR >= current-reference mean CSR + 0.01;
2. mean validity >= current-reference mean validity - 0.02;
3. mean validity >= 0.90.

Select the eligible setting with highest mean CSR, then highest mean validity,
then lower mean valid-image position error, then smaller strength, then earlier
intervention time. Nonfinite selection metrics make a candidate ineligible.
If none qualifies, report a negative development result and stop without
creating or loading the confirmation archive. Never extend the grid after
seeing these results under this specification.

## Fresh Confirmation and Decision

Before creating or loading confirmation targets, persist the selected setting,
its complete development results, teacher hash, resolved config, and Git commit
in an immutable selection record. Confirmation cannot revise this selection.

Generate 1,000 targets uniformly over [0.25, 0.75]^2 with NumPy default_rng seed
7707, float32 coordinates, and IDs `e3-confirmation-000000` through
`e3-confirmation-000999`, using the existing standalone target generator.
Save as `data/benchmark/e3_confirmation_targets.npz` and record its SHA-256.
Evaluate only the selected setting, current reference (200, 0.5), and unguided
control, paired over noise seeds 59, 61, 67. Do not evaluate the full grid here.

E3 passes only if the selected setting meets all three development eligibility
inequalities again on confirmation aggregate metrics, using the reference
computed on those same confirmation samples. Report each condition explicitly.
Failure is a negative calibration result; do not select a runner-up on this
archive. An operational failure is reported separately from a scientific
failure and may resume only the same frozen protocol.

Never load either final test archive, E1 evaluation rows 200--999, or E2's
confirmation archive. Their published summaries motivate this experiment but
are not selection inputs. A later experiment cannot tune on E3 confirmation.

## Metrics and Interpretation

Primary: CSR (valid image AND position error <=0.05) and valid-image rate.
Supporting: valid-image position error, disk IoU, radius, main-component
fraction, applied perturbation RMS, endpoint response RMS, raw out-of-range
pixel fraction, actual runtime, and teacher forward/backward work counts.
Report per-seed metrics, mean plus standard deviation, per-seed CSR Wilson
95% intervals, and paired success/validity transitions against the reference.
Valid-image position error is conditional on a changing subset and cannot
replace the joint CSR/validity decision. Invalid outputs stay in denominators.
Response MSE is not a primary metric: this experiment has no learned response.

Produce a development CSR-versus-validity plot marking every grid setting,
reference, unguided, and selected candidate. A small separate confirmation
comparison shows uncertainty across seeds. Do not interpret seed variation as
capturing teacher-training uncertainty: there is only one frozen teacher.

Passing supports registering response learning for the calibrated protocol;
it does not pass E2, unlock approximate states, or prove a usable control
system. A negative result motivates a separate examination of the endpoint
estimate or guidance schedule. Strong perturbations may violate a local-response
assumption; report their magnitudes and avoid extrapolating to linear behavior.

## Dataset Transfer Boundary

This unit uses disks only. Keep the general response-learning formulation and
reporting interface independent of disk geometry. MNIST and CIFAR require later
specifications for teacher, constraints, quality/diversity evaluators, splits,
and compute. Do not transfer numerical strengths or binary foreground Dice
objectives unchanged across datasets. No disk projection, radius repair, or
other geometry-specific output postprocessing is added here.

## Artifacts, Recovery, and Provenance

Implementation: `src/guidance_benchmark/calibration.py`, the
`calibrate-teacher-guidance` and `summarize-e3` CLI entries,
`scripts/run_e3_scc.sh`, and focused tests.
Persist every completed (phase, setting, seed) unit atomically under
`results/E3-teacher-guidance-calibration/`, including per-sample metrics and
raw endpoint arrays plus IDs/targets sufficient for deterministic later plots.
Save all rows in index order, not success-selected examples. Process one unit
at a time to bound memory. Persist the development selection separately.

Resume validates config, specification and implementation identity, input
hashes, seeds, completed-unit IDs and artifact hashes. Reject changed inputs,
corrupt records, duplicate units, and confirmation without frozen selection.
Reuse verified completed units; rerun only unfinished units. A failed unit
must remain observable; incomplete grids cannot trigger selection or a pass.

Reports: `reports/e3-teacher-guidance-calibration.json` and `.png`;
generate a small committed `experiments/E3-teacher-guidance-calibration/summary.md`
from the report. Record clean Git commit, resolved config, dataset/model hashes,
software versions, deterministic settings, scheduler job/resources, environment,
host/GPU, and UTC start/end times. Runtime artifacts remain ignored.

## Compute and Acceptance

One SCC GPU >=16 GB, four CPU cores, 32 GB host memory, one-hour walltime ceiling.
Provisional runtime estimate: 5--20 minutes after scheduling, based on the A3
replay runtime and the larger sweep; this is not a measured guarantee. No
training is included. Log submission, expected runtime, start/end, hardware,
exit status, and report paths in `JOB_LOG.md`. Request begin/end/abort email to
`dbeeby@bu.edu`. Check status only when requested; no continuous monitoring.

Before submission, test deterministic selection and tie-breaking, exact
threshold boundaries, no-eligible early stop, partition enforcement, paired
noise, recovery/hash rejection, incomplete-run handling, generated summaries,
and tiny end-to-end execution. Run the full supported local suite before merge.

This specification is committed before implementation or formal execution.
The experiment remains open until all registered results or a documented
operational failure are recorded. No job is submitted by this specification-only
work. A future expensive or long run requires approval under AGENTS.md.
