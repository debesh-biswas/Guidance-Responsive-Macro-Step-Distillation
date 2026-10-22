# Decision0003: preserve failed E11 and establish independent student controls

Status: accepted for setup/submission by explicit user goal2026-10-21.

The generated [E11 summary](../../experiments/E11-pixart-window-response/summary.md)
records development failure under the unchanged spec. Improved latent MSE does
not compensate for lower CSR than scalar. Confirmation stays closed, no new
image-based checkpoint selection, no retroactive metric/threshold/split changes.
This evidence does not isolate why control fails.

User asks for fresh student distillation and the missing prompt-only spatial
control, with a professor-facing explanation. Register E12 as independent
baseline evidence: original PixArt initialization,TDM±GAD under matched conditions,
and paired teacher caption/box factorial. This is NOT implementation of the
failed response's approximate-state or matched-latency stage. It supplies the
ordinary and sensitivity-matched student controls needed by any future method.

This is a limited workflow exception to the proposal's original stage order:
plain/sensitivity baseline training may proceed independently after E11 failure;
ours-equipped student transfer remains contingent on a separately confirmed
response pass. Preserve decision0002's gates for actual method advancement.
No claim of novelty, final paper quality or performance advantage follows from
training these baselines. Prompt-only control is measured,not presumed inferior.

Separate future response repair requires saved-output diagnosis and a new
hypothesis/spec/fresh selection protocol. Do not automatically increase epochs,
scale responses or tune on E11 confirmation. Describe the student interface as
planned,never as a completed approximate-state estimator.

All future scientific claims need paired prompts/noise,seed uncertainty,quality
controls,actual end-to-end work/latency and appropriately held-out evaluation.
Official test archives remain unopened. This decision authorizes no hidden
confirmation access or external publication.
