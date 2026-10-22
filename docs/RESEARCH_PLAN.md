# Research Plan: Guidance-Responsive Macro-Step Distillation

## Research Sequence

E1 and E2 failed their registered validity gates. E5 completed the disk
oracle-state response gate for a fixed hidden guidance window; absolute disk
validity remains weak. The MNIST stages and their saved-output analyses are now
**closed-negative** as a track. E9's RF unguided teacher passes, but its guidance
handoff fails; DDPM remains below the teacher floor. See
[decision 0001](decisions/0001-close-mnist-track.md) for evidence, the disclosed
standard-deviation discrepancy and explicit reopening conditions.

The **PixArt-α E10 gate reports full_guidance_only** after separately authorized
held-out confirmation. See the [confirmation summary](../experiments/E10-pixart-layout-headroom/confirmation-summary.md)
and all development settings for evidence. Repeated-window guidance passes;
no registered single-intervention setting passes all development gates. Under
E10's fixed outcome rule, stop response work under that premise and complete a
bounded guidance/novelty decision review before proposing another experiment.
That review is now complete in decision 0002; the authorized extension is a
separately registered fixed-window feasibility study, with no accepted novelty claim.
M2 remains infrastructure/timing evidence. This roadmap authorizes no new runs.

1. **E1 — oracle-state response:** completed; failed validity.
2. **E2 — structure-aware response:** completed; failed validity.
3. **E3 — teacher-guidance calibration:** completed; selected strength 100 at
   time 0.3 and passed fresh confirmation. See
   `experiments/E3-teacher-guidance-calibration/spec.md`.
4. **E4 — teacher control headroom:** completed; `hidden_intervention_viable`.
   The smallest passing hidden guidance window is `long` (15 boundaries,
   total strength 1600). The state slide and full-guidance arm also pass;
   single and short windows fail the CSR threshold. See the generated
   `experiments/E4-teacher-control-headroom/summary.md` for all results and
   `experiments/E4-teacher-control-headroom/spec.md` for the frozen protocol.
5. **E5 — hidden-window oracle-state response:** completed; passed the original
   response MSE/CSR/relative-validity gate on fresh confirmation. Selected loss
   weight 1.0 at epoch 20. See `experiments/E5-window-response/summary.md` for
   all methods and seed variance. This is a fixed-window policy response,
   extending the initial single-impulse scope; E1/E2 results remain unchanged.
6. **A4 — saved E5 validity diagnosis:** completed without model calls. Disk
   IoU is the sole dominant saved failure flag. See
   `analysis/A4-e5-saved-validity/summary.md`; E5 remains passed.
7. **E6 — MNIST teacher/evaluator calibration:** closed-negative; development
   outcome (`development_no_eligible_teacher_guidance`). Both classifiers pass
   accuracy; neither teacher/guidance family passes quality. Full results in
   `experiments/E6-mnist-teacher-calibration/summary.md`; frozen protocol in
   `experiments/E6-mnist-teacher-calibration/spec.md`. Train-only data and fixed
   splits, disjoint guidance/evaluation classifiers, RF and DDPM/DDIM teachers,
   class-control guidance calibrated before any response learning. Quality
   uses independent pixel-manifold and recognition proxies, not disk geometry
   or a claim that classifier confidence proves validity. Official tests stay
   untouched. A5 completed the real-image and saved-rejection audit; see
   `analysis/A5-mnist-quality-proxy-audit/summary.md`. Its real joint-quality
   lower bound meets the fixed gate; the later teacher studies retained frozen
   evaluators. A5 is complete; this track is now closed under decision0001.
8. **E7 — MNIST longer teacher training:** closed-negative; development
   outcome (`development_no_eligible_duration_guidance`). Both families improve
   with training duration but all exact 20/50/100 EMA snapshots fail the frozen
   quality floor. All guidance grids were prospectively skipped; confirmation
   remained unopened and no response model trained. Generated evidence:
   `experiments/E7-mnist-longer-training/summary.md`; frozen protocol:
   `experiments/E7-mnist-longer-training/spec.md`. A6 completed the saved-output
   diagnosis before the E8 repair; no further
   repair is scheduled under the closed-track decision.
   A6 now decomposes all saved E7 outputs by confidence/membership, predicted
   class and epoch, with fixed pass/fail grids. Both components fail across
   represented classes; recall stays high relative to precision. This is
   compatible with capacity/training limitations but does not isolate sampler
   error. See `analysis/A6-e7-quality-diagnosis/summary.md`. A6 is complete; E8
   subsequently tested a separately registered joint repair.
   No further MNIST study is scheduled.
9. **E8 — capacity-scaled MNIST teacher:** closed-negative; development
   outcome (`development_no_eligible_teacher_guidance`). Both teachers reached
   100 epochs; all milestone/sampler candidates remain below the unchanged
   quality floor despite substantial improvement over E7. Guidance grids and
   confirmation were skipped. New residual/attention U-Net plus AdamW and
   sampler variations are a joint repair, not an isolated capacity ablation.
   Generated evidence: `experiments/E8-mnist-capacity-teacher/summary.md`;
   frozen protocol: `experiments/E8-mnist-capacity-teacher/spec.md`.
10. **E9 — exact fifty-epoch MNIST continuation:** closed-negative; both full E8
   recovery states continued100→150 with optimizer/EMA/RNG and other choices fixed.
   RF passes the unguided quality/coverage gate at150, but all RF guidance settings
   fail the combined frozen guidance gates; DDPM remains below the teacher floor.
   Joint handoff remains negative; no real confirmation/response run. Generated
   evidence: `experiments/E9-mnist-150-epochs/summary.md`; registered protocol:
   `experiments/E9-mnist-150-epochs/spec.md`. Parent artifacts and E1–E8 sources
   remain unchanged. A7 diagnoses the saved RF guidance tradeoff in
   `analysis/A7-e9-guidance-diagnosis/summary.md`: stronger guidance reduces
   confidence and pixel membership, while late weak guidance provides little
   control. This does not identify an internal-gradient cause or establish more
   epochs as the remedy. No additional experiment is authorized.
11. **Future approximate-state response:** the passing disk E5 remains the
   reference mechanism. Defer approximation while establishing real-image
   headroom and an oracle-state response result. E5 does not establish absolute
   quality or inference speedup.
12. **MNIST response and matched-cost stages:** closed, not pending additional
   teacher epochs. Reopening requires the bounded new protocol and relevance
   conditions in [decision0001](decisions/0001-close-mnist-track.md). Never weaken
   or reopen earlier gates retrospectively.
13. **PixArt-α real-image track — E10 registered:** M2's pinned environment,
   provenance, prompt splits, schedule account and SCC timing/memory smoke are complete.
   See the generated M2 summary for all failures, successful fallback and skipped FP16 updates.
   E10 was registered in2b18a52 and completed all33 development arms plus separately
   approved selected-window confirmation. The registered result is full_guidance_only;
   the single-intervention handoff did not pass. Perform the predeclared guidance/novelty
   decision review before any new response experiment; no reselection from confirmation.

E3 is allocated to calibration. Earlier references to approximate-state E3 and
planned E4/E5 are historical roadmap labels, not registered experiments; future
numbers will be allocated when their work units start. E1/E2 protocols and
results remain frozen. E1 is specified below; E2's protocol lives in
`experiments/E2-structure-aware-response/spec.md`.

## E1 Hypothesis

Given the true pre-intervention teacher state `x_tau` and perturbation `delta`,
a compact learned response model predicts the propagated endpoint change more
accurately than a fitted scalar and consequently improves constraint
satisfaction without materially reducing validity.

## Fixed Benchmark and Teacher

- Dataset: the deterministic positioned-disk benchmark described by
  `data/benchmark/manifest.json` and generated by committed code.
- Teacher: `VelocityUNet(base_channels=32)` trained for 20 epochs with batch
  size 128, learning rate `1e-3`, and seed 17.
- Sampling: 50 deterministic midpoint-Euler steps.
- Intervention: time `0.5`, strength `200`, differentiable centroid loss.
- Final test data: `test.npz` and `test_targets.npz`; neither may be loaded by
  E1 training, model selection, or evaluation.

The teacher is recreated as a formal run because the exploratory checkpoint
does not have the complete provenance required for evidence.

## Why Rectified Flow Is the Initial Teacher

This is the historical E1 rationale; the current MNIST closure and PixArt
direction are recorded in the Research Sequence above.

The current teacher is a small, time-conditioned U-Net trained by
rectified-flow matching. It generates 32x32 grayscale disks directly in pixel
space by integrating a learned velocity field from Gaussian noise for 50
deterministic steps. It is not a VQ-VAE: there is no encoder, decoder, discrete
codebook, or compressed latent representation. It is also not a conventional
DDPM trained to reverse a stochastic noising chain.

Rectified flow is the initial experimental teacher because this project studies
the endpoint effect of an intervention inserted inside a sampling interval. Its
continuous trajectory provides an explicit internal state, continuation map,
and intervention time. We can therefore form and measure the exact paired
response

```text
T_tau->b(x_tau + delta) - T_tau->b(x_tau)
```

without adding stochastic differences between the guided and unguided
continuations. The compact pixel-space model also makes controlled sweeps,
paired failure analysis, and exact replay inexpensive. This choice is an
experimental simplification, not a claim that rectified flow is inherently
better than diffusion.

The response-learning question is intended to be independent of the teacher
family. A deterministic DDIM sampler or diffusion probability-flow ODE exposes
the same state/continuation structure and can use the same response interface.
For a stochastic reverse-diffusion sampler, guided and unguided continuations
must share every subsequent random draw; otherwise their endpoint difference
mixes the intervention response with sampling noise.

Dataset transfer will be registered separately. A later MNIST study should
compare a small pixel-space DDPM/DDIM teacher with the rectified-flow teacher.
A later CIFAR-10 study may use a standard pretrained diffusion or flow teacher,
but it should use a deterministic sampler or explicitly paired randomness.
Each dataset needs its own guidance objective, quality/diversity evaluation,
split protocol, and calibration. Numerical strengths, disk-validity thresholds,
and the disk-specific overlap loss must not be transferred unchanged. The
model and storage interfaces should remain teacher-family neutral so these
comparisons do not require redesigning the experiment pipeline.

## E1 Data Protocol

- **Response training:** all 10,000 centers and IDs from `train.npz`, with
  teacher noise seed 101.
- **Development:** validation targets and IDs at rows 0–199, with teacher noise
  seed 103. Select the response checkpoint with the lowest development response
  MSE across 20 fixed epochs; ties select the earlier epoch.
- **Registered evaluation:** validation targets and IDs at rows 200–999, paired
  across methods with noise seeds 29, 31, and 37.
- **Scalar fit:** least-squares fit on the response-training pairs only.

All partitions are positional and fixed before execution. Changing a seed,
boundary, model, or threshold requires a new experiment specification rather
than editing E1 after results are known.

## Response Model and Training

Reuse the existing compact time-conditioned U-Net with two input channels and
one output channel. Concatenate `x_tau` and `delta`; pass the fixed `tau` through
the existing time embedding. Train the model to predict the teacher endpoint
response with mean-squared error.

Fixed configuration:

```text
base channels: 32
epochs: 20
batch size: 128
learning rate: 0.001
optimizer: Adam
model/data-loader seed: 41
```

The learned endpoint is `unguided + predicted_response`. Clamp only for image
evaluation; compute response MSE on raw tensors.

## Baselines and Metrics

Evaluate paired outputs from identical initial noise:

- unguided endpoint;
- identity correction `unguided + delta`;
- fitted-scalar correction `unguided + alpha * delta`;
- learned correction `unguided + predicted_response`;
- oracle guided endpoint.

Primary E1 metrics are response MSE, constraint satisfaction rate, and
valid-image rate. Also report mean valid-image position error and the existing
disk geometry metrics. Report each seed and aggregate mean plus standard
deviation. CSR reports its existing 95% Wilson interval per seed.

## Decision Rule

E1 passes only if the learned method, aggregated over the three evaluation
seeds:

1. has lower response MSE than the fitted-scalar method;
2. has higher mean CSR than the fitted-scalar method;
3. has valid-image rate no more than 0.02 below the fitted-scalar method.

All three conditions are required. No significance claim is made at this
mechanistic stage. Failure stops E2 and triggers analysis of response targets,
model error, and the strength/locality assumption.

## Provenance and Outputs

Each formal command writes a JSON record containing the Git commit and dirty
state, resolved arguments, all seeds, dataset-manifest SHA-256, input checkpoint
SHA-256, Python/PyTorch/NumPy versions, selected device, hardware name,
scheduler job ID when present, UTC start/end times, training history, and final
metrics. Checkpoints include architecture parameters and the selected epoch.

Runtime artifacts live under ignored `artifacts/`, `runs/`, and `reports/`.
Only the experiment specification and small result summary are committed.

## Compute Budget

- Local MPS or CPU: tiny smoke data only; at most one epoch and two teacher
  steps.
- Formal E1: one SCC GPU job, one GPU with at least 16 GB memory, at most 8 CPU
  cores, 32 GB host memory, and 12 hours walltime for teacher recreation,
  response training, and evaluation.
- SCC project, queue, module versions, and storage paths are submission-time
  parameters and must be copied into the run record. No work runs on a login
  node.

If the formal run exceeds the ceiling, stop it and revise the registered
experiment rather than silently increasing resources.

## Later-Stage Requirements

The approximate-state stage must compare oracle and approximate state using
the frozen response model that clears the oracle-state gate. The matched-cost
stage must include ordinary distillation, sensitivity matching, and an
extra-evaluation guidance baseline at measured end-to-end latency. Robustness
work must freeze all choices before the final test split is accessed.

E10 closure: [decision 0002](decisions/0002-pixart-window-response.md) completes the required review. A separately registered fixed-window oracle-response feasibility study may follow; E10 remains full_guidance_only. Approximation and matched-latency claims remain conditional.

[E11 fixed-window response feasibility](../experiments/E11-pixart-window-response/README.md)
is closed-negative on development after repaired job8213632. Software completed;
learned MSE improves but CSR is below scalar and the absolute floor. Generated
[summary](../experiments/E11-pixart-window-response/summary.md) preserves all
seeds and gates; confirmation stays closed. Independent fresh TDM±GAD students
and the missing prompt-only control are authorized for separate registration
by [decision0003](decisions/0003-independent-student-baselines.md). They are
baseline evidence, not successful approximate-state response progression.
