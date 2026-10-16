# E2: Structure-Aware Oracle-State Response

STATUS: completed

## Motivation and Hypothesis

E1 reduced response MSE and improved constraint satisfaction over the fitted
scalar, but failed its validity gate. A1 found that 326 of 367
scalar-valid/learned-invalid pairs (88.83%) failed the disk-IoU threshold, while
neither clipping nor boundary concentration met the registered diagnostic rule.

**Hypothesis:** adding a soft endpoint-overlap term to response MSE can preserve
the propagated-response and constraint-satisfaction advantages while restoring
valid-image rate to within two percentage points of the fitted scalar.

## Frozen Inputs

- Teacher: the E1 checkpoint `artifacts/e1-teacher.pt`; verify its SHA-256
  against `reports/e1-teacher-training.json` before training.
- Architecture, intervention, and optimizer: the E1 response U-Net,
  intervention time 0.5, guidance strength 200, Adam with learning rate 0.001,
  batch size 128, 20 epochs, and model/data-loader seed 41.
- Response-training pairs: all 10,000 training centers with teacher noise seed
  101, generated once and reused identically across objective candidates.
- Development pairs: existing validation target rows 0--199 with teacher noise
  seed 103.
- Frozen comparison model: the E1 MSE-only response checkpoint.
- The observed E1 evaluation rows 200--999 and both test archives are excluded
  from E2 training, selection, and confirmation.

## Structure-Aware Objective

For unguided endpoint `u`, oracle response `r`, and prediction `r_hat`, define
`p = clamp(u + r_hat, 0, 1)` and `q = clamp(u + r, 0, 1)`. For each sample,

```text
soft_dice_loss = 1 - (2 * sum(p * q) + 1e-6)
                     / (sum(p^2) + sum(q^2) + 1e-6)
loss = mse(r_hat, r) + lambda * soft_dice_loss
```

Train candidates with `lambda` in the fixed grid `{0.0, 0.01, 0.03, 0.1}`.
Every candidate uses the same initialized weights, training pairs, batch order,
and epoch count. The `lambda=0` candidate controls for the revised checkpoint
selection rule; the frozen E1 model remains the historical baseline.

## Development Selection

At every epoch, evaluate raw response MSE, constraint satisfaction, and
valid-image rate on the 200 development pairs. Fit the scalar only on the
response-training pairs.

A checkpoint is eligible only if, on development data, it:

1. has lower response MSE than the scalar;
2. has higher CSR than the scalar; and
3. has valid-image rate no more than 0.02 below the scalar.

Among eligible checkpoints, select the one with highest valid-image rate, then
lower response MSE, then smaller `lambda`, then earlier epoch. If no checkpoint
is eligible, E2 fails before confirmation and the confirmation archive must not
be loaded. Report every candidate's full development history regardless of the
selection outcome.

## Fresh Confirmation Protocol

Committed deterministic code will generate exactly 1,000 target coordinates
uniformly over `[0.25, 0.75]^2` using NumPy generator seed 6606, with stable IDs
`confirmation-000000` through `confirmation-000999`. Store the ignored archive
as `data/benchmark/e2_confirmation_targets.npz` and record its SHA-256.

After development selection is frozen, evaluate the selected structure-aware
checkpoint, fitted scalar, frozen E1 learned checkpoint, unguided endpoint,
identity response, and oracle guided endpoint on all 1,000 targets with paired
teacher noise seeds 43, 47, and 53. Report each seed and aggregate mean plus
standard deviation. CSR retains its per-seed 95% Wilson interval.

The confirmation archive may be generated before training but must not be
loaded until the selected checkpoint and its hash have been recorded. No model,
threshold, loss weight, or selection rule may change after confirmation begins.

## Metrics and Decision Rule

Primary metrics remain raw response MSE, constraint satisfaction rate, and
valid-image rate. Supporting metrics include valid-image position error, disk
IoU, radius, main-component fraction, paired validity transitions, and measured
runtime.

E2 passes only if the selected structure-aware method, aggregated over seeds
43, 47, and 53:

1. has lower response MSE than the fitted scalar;
2. has higher mean CSR than the fitted scalar;
3. has valid-image rate no more than 0.02 below the fitted scalar; and
4. has higher valid-image rate than the frozen E1 learned model on the same
   confirmation samples.

All four conditions are required. Report every registered baseline and
candidate, including null and negative outcomes. No significance claim is made
at this mechanistic stage. Failure keeps approximate-state E3 blocked.

## Provenance, Outputs, and Compute Ceiling

The formal run records the Git commit and dirty state, resolved configuration,
all seeds and candidate weights, dataset and checkpoint hashes, selected
candidate and epoch, dependency versions, hardware, scheduler job ID, UTC
timestamps, per-candidate development histories, confirmation metrics, and the
four decision-rule booleans.

Runtime artifacts remain under ignored `artifacts/`, `runs/`, `reports/`, and
`results/`. Commit only this specification and a generated small result
summary. Use one SCC GPU with at least 16 GB GPU memory, at most 8 CPU cores,
32 GB host memory, and a twelve-hour wall-time ceiling. Generate response pairs
once and reuse them across candidates.

## Pre-Rerun Compute Amendment (2026-10-07)

SCC job `7910819` reached the original six-hour wall-time limit during the
fixed four-candidate training grid and was terminated with exit status 137.
It emitted no candidate metrics, training report, checkpoint, or confirmation
result, so no experimental observation informed this amendment. The fixed
protocol, candidate grid, seeds, selection rule, and confirmation rule remain
unchanged. The ceiling is increased to twelve hours, with an expected runtime
of seven to nine hours based on the observed censored runtime and the E1
single-candidate runtime. The rerun must log its GPU identity at startup and
emit unbuffered progress so candidate timing is observable. It must also save
an atomic recovery checkpoint after every epoch, validate the resolved config
and input hashes before resuming, and request scheduler email at job begin,
end, and abort. Recovery changes execution mechanics only; the registered
training and selection protocol remains fixed.
