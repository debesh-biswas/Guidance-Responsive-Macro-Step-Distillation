# E5: Oracle-State Response to a Hidden Guidance Window

STATUS: completed

## Hypothesis and Scope

E4 job 7975143 found useful teacher control with the long window (see its
generated summary). Freeze that intervention before response training.
Hypothesis: a learned endpoint response to this fixed policy has lower raw
response MSE and higher constraint satisfaction than a training-fitted scalar,
while retaining validity within two percentage points of the scalar.

This is the new oracle-state experiment required by E4's positive decision
rule. It explicitly extends the proposal's initial single-impulse scope to a
fixed window policy; it does not revise E1/E2 or establish their hypotheses
for a single impulse. The research plan's E4 follow-up authorizes this scope
extension. Approximate states and matched-cost claims remain gated.

## Frozen Teacher, Input and Target

- E1 pixel-space rectified-flow U-Net: `artifacts/e1-teacher.pt`; validate
  against `reports/e1-teacher-training.json` before any execution.
- Fifty deterministic midpoint-Euler steps, unchanged geometry evaluator,
  tolerance 0.05, batch size 128.
- Long guidance window at boundaries 0.16, 0.18, ..., 0.44 (15 boundaries).
  Total strength 1600, per-boundary strength 1600/15, freshly recomputed
  centroid gradient at every boundary, exactly as registered in E4.
- Response input: true pre-intervention state at time 0.16 and ONLY the
  first applied perturbation at that time. Concatenate as two image channels
  and use time 0.16 in the existing time embedding. Do not give the learner
  the later guided states, accumulated perturbation, guided endpoint, or
  future gradients. Target information is encoded by the first gradient.
- Response target: full-window guided endpoint minus paired unguided endpoint.
  Therefore the learner predicts the response to a fixed future guidance
  policy, rather than the continuation of one isolated impulse.
- Identity and scalar use the same first perturbation. Fit the least-squares
  scalar on training pairs only. Oracle uses the full-window response.

The fixed window and first-gradient input are known before this run. E4's
confirmation results cannot be reused for training, selection, or confirmation.
No speedup is claimed: inputs still use a true teacher state and first gradient.
The interval [0.16, 0.44] is inside the skipped teacher path; inference-time
state approximation and cost comparisons require later registered experiments.

## Training and Development

- Training: all 10,000 centers/IDs in `data/benchmark/train.npz`, paired noise
  seed 101. Development: validation target rows 0--199, noise seed 103.
- Generate and atomically cache train/development pairs once. Reuse identical
  data for every candidate; validate source/configuration/input hashes when
  recovering. Record target coordinates and sample IDs with pair artifacts.
- Existing two-channel response U-Net, base channels 32, Adam, learning rate
  0.001, batch size 128, 20 epochs per candidate, initialization/loader seed 41.
- Fixed objective grid: lambda in {0.0, 0.1, 0.3, 1.0}, with
  `MSE(predicted_response, oracle_response) + lambda * soft_dice_loss`.
  Soft Dice is exactly E2's overlap objective on clamped predicted and oracle
  endpoints. Zero controls the objective; stronger registered weights test
  shape preservation for the larger response. No adaptive grid expansion.
- Same initialization and batch order for every candidate. Evaluate every
  epoch on development only; report every candidate history, including failures.
- Eligibility: lower response MSE than scalar, higher CSR than scalar, and
  validity >= scalar validity minus 0.02. Among eligible checkpoints select
  highest validity, then lower MSE, smaller lambda, earlier epoch (E2 rule).
- Save atomic recovery after each epoch and candidate boundary, including
  optimizer, RNG/loader states and best eligible checkpoint. Save pair-generation
  progress after every batch (128 samples) so a terminated run can continue.
  Hash-validate configuration, source, spec, input archives and cached outputs.
- If no checkpoint is eligible, stop with a negative result without generating
  or loading confirmation targets. No confirmation-dependent selection.

## Fresh Confirmation

Freeze selection and selected checkpoint hash before creating confirmation.
Generate exactly 1,000 uniform targets in [0.25, 0.75]^2 with NumPy
`default_rng(9909)`, float32, IDs `e5-confirmation-000000` through
`e5-confirmation-000999`, archive `data/benchmark/e5_confirmation_targets.npz`.
If that archive already exists, compare its full contents against fresh
deterministic generation. Confirmation noise seeds: 83, 89, 97.

Evaluate unguided, identity, fitted scalar, selected learned response, and
full-window oracle from identical initial noise and target order. Record raw
outputs and per-sample metrics. Commit small generated summary only. Cache
per-seed confirmation pairs and evaluation units atomically; validate hashes
and frozen selection on recovery. No model or protocol changes after selection.

Never open either final test archive, E1 evaluation rows 200--999, or E2/E3/E4
confirmation archives. No historical learned model is a matched baseline:
its teacher intervention differs from E5's policy.

## Metrics and Decision Rule

Primary: raw response MSE to full-window oracle, CSR (valid AND position error
<=0.05), valid-image rate. Supporting: valid position error, disk IoU, radius,
main-component fraction, paired scalar/learned validity transitions, runtime
and teacher work. All invalid outputs stay in denominators. Report each seed,
mean and population std (ddof=0); CSR has per-seed Wilson 95% intervals.

E5 passes only if, over confirmation seeds 83/89/97, learned has:
1. strictly lower mean response MSE than scalar;
2. strictly higher mean CSR than scalar;
3. mean validity >= scalar mean validity minus 0.02.

These are the original oracle-response engineering gates, not a significance
claim or a claim of practically sufficient control. Report oracle gap and
absolute learned CSR/validity even if the relative gate passes. Passing permits
registration of an approximate-state experiment; failure requires response
diagnostics before progression. No automatic follow-on experiment overnight.

## Compute, Provenance and Overnight Authorization

User explicitly authorized any needed longer job before sleeping on Oct 9.
One SCC GPU >=16 GB, eight cores, 32 GB host RAM, twelve-hour ceiling. Expected
runtime roughly 2--9 hours depending on GPU, based on E2's four-candidate run
(8h06 on V100); the stronger teacher adds pair-generation work, not extra epochs.
This estimate is uncertain. Do not increase ceiling or queue duplicate jobs.
Begin/end/abort email to the configured `dbeeby@bu.edu` address. Script in
`scripts/run_e5_scc.sh`; job ID and expected/actual timing in `JOB_LOG.md`.

Use ignored `results/E5-window-response/`, `artifacts/e5-window-*.pt` and
`reports/e5-window-*.json/.png/.md`. Record clean Git state, resolved config,
source/spec/dataset/checkpoint hashes, all seeds, hardware, scheduler resources,
environment and UTC times. Resume permits documentation-only commit changes
only when every execution-source/spec/input/config hash remains identical;
record each resumed attempt's Git state. No heavy work on login nodes.

Pre-submission verification: first state/delta match the single-impulse helper,
full-window endpoints match E4, paired noise and first-gradient-only input,
cache validation/corruption rejection, recovery equality and bounded progress,
selection and inclusive validity threshold, no-eligible confirmation gating,
fresh target generation and integrity, raw MSE, seed aggregation and decision,
tiny end-to-end smoke, full supported test suite, compile and shell syntax.
