# E9: exact MNIST teacher continuation from 100 to 150 epochs

STATUS: closed-negative

Registered before E9 implementation, smoke or formal execution. User explicitly
authorizes fifty more epochs after E8's negative development outcome. E8 is merged
at 2542589 (handoff d0ed4fe); its outcomes and source paths remain immutable.

## Hypothesis and scope

Continuing E8's RF and DDPM teachers for exactly fifty further epochs, with all
other training choices fixed, may raise development quality above the frozen E6
teacher gate. This is a duration intervention on the existing trajectories, not
an independent seed replication or evidence that capacity caused improvement.
Both families continue from their full epoch100 recovery state; neither is
reinitialized from its EMA sample checkpoint. No new architecture, data, evaluator,
threshold, optimizer setting, loss, guidance rule or dependency is introduced.

## Frozen protocol

- Parent: job8118391, clean executed commit6a95d036a1be95cd44b0707997f2fce1c885d13a;
  committed E8 result-manifest.json pins report, recovery, history and snapshots.
- Architecture: existing CapacityUNet, base64, multipliers(1,2,2), two residual
  blocks/level, lowest-resolution attention, dropout0.1; 6,469,889 parameters.
- RF and DDPM each resume epochs101–150, same ordered train/dev splits, hashes,
  initialization301, loader313, noise307/311, validation noise401. Preserve current
  model, AdamW state/step counters, EMA, warmup position, CPU/CUDA/global/noise/
  loader RNG and all first100 history rows. Learning rate2e-4, warmup500steps,
  weight decay0.01, betas(0.9,0.999), eps1e-8, gradclip1.0, EMA0.999, batch128,
  diffusion schedule1000, unchanged. Do not replay epochs1–100.
- New isolated results/E9-mnist-150-epochs root. Validate parent hashes, exact
  fingerprint, epochs and source/software/config/input compatibility BEFORE
  importing state. Child fingerprints explicitly add immutable parent lineage and
  E9 source/spec hashes; the original E8 fingerprint is never edited in place.
  Refuse incompatible/corrupted state; never silently start fresh or reset RNG.
- Retain byte-identical epoch100 EMA control and new epoch150 EMA snapshot.
  Preserve atomic per-epoch recovery and validated cached evaluation units.
  An interrupted import is idempotent and cannot overwrite advanced recovery.
  Reject CUDA RNG device-count mismatch rather than silently resetting it.
- Reuse E8's immutable training/evaluation engine through a separate E9 config
  validator and validated import adapter; E8 still rejects >100 epoch configs.
  E9 run/root/report identify the extension; inherited paired sample IDs may retain
  E8 development prefix, with explicit lineage and separate artifact namespace.
- E6 frozen guidance/evaluator weights, confidence threshold, quality proxy,
  reference IDs, splits, metrics and gates are unchanged. Only train/dev archives
  are read. Real confirmation and all official/disk test archives remain unopened.

## Development grid, selection and decision

At epochs100 and150, RF Euler50/100 and DDIM50/100/250; 500 balanced targets
(seed1201), paired generation seeds131/137/139. Report every candidate and
mean ± sample std over generation seeds (not training-seed uncertainty).
Primary metrics: E6 quality fraction and minimum predicted-class fraction.
Secondary, inherited E8 metrics only: per-class count/quality, confidence and
pixel-membership components, CSR, pixel precision/recall, validation loss,
sampling time and neural-function evaluations. Do not select on secondary metrics.

Teacher eligibility: mean quality >=0.80 AND mean minimum class fraction >=0.01.
Within each family rank eligible candidates by highest mean quality, then highest
minimum class fraction, earlier epoch, fewer sampling steps (identical E8 rule).
If none qualify, report failure and skip guidance for that family. For an eligible
teacher use the exact frozen E6/E8 dev guidance grid, fixed selection and gates:
CSR gain >=0.10, guided quality >=0.80 and >=unguided quality−0.02. No fallback to
another teacher after guidance failure. No further tuning after results.

Report paired epoch100→150 changes for matching sampler and seed. Interpret a
new passing150 teacher as evidence compatible with duration helping this fixed
trajectory; no passing teacher means the extension failed. A passing guidance
selection is only a development handoff: STOP for separate approval before real
confirmation. Never open confirmation automatically; no response training.

## Verification, compute, stopping and artifacts

Tests: E8 cap remains100; extension bound150; optimizer/EMA/model/RNG round-trip
and exact tiny uninterrupted-vs-continued training for both families; validated
resume after child interruption; reject config/input/source/parent corruption and
CUDA RNG count mismatches; idempotent imports and parent immutability. Tiny CPU
end-to-end extension exercises both families, caches and no-confirmation boundary.
Existing shape/count/determinism/zero-guidance and E1–E8 frozen-path tests remain.
Run all checks sequentially under two-core guard, then lint/format/annotation
checks (record if no full static type checker). No new dependencies.

Use measured E8 per-epoch and unit durations to estimate extension cost before
submission. Initial planning 2–4 GPU-hours without guidance, potentially longer
if a family qualifies for its twelve-setting guidance grid. Request one >=16GB
GPU, eight CPU cores, 32GB RAM and twelve-hour cap; queue delay additional.
All numerical pools/affinity capped at eight, inter-op one. Email begin/end/abort
to dbeeby@bu.edu. Atomic recovery every epoch and completed-unit hashes permit
same-script resubmission after timeout, with at most unfinished epoch/unit lost;
no automatic scheduler resubmission. No continuous log monitoring.

Version scripts/run_e9_scc.sh; record job ID, submit/start/end, GPU and actual
runtime in JOB_LOG.md. Keep large checkpoints/outputs ignored. Commit generated
small summaries/manifests with exact source/config/input hashes and all negative
results. E9 remains committed on its branch while running; no subsequent unit
until it is complete and merged. Stop before real confirmation, official tests,
new dependencies, changed frozen artifacts, file deletion or additional experiments.
