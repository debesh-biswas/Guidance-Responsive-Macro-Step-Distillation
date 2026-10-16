# E7: Longer MNIST Teacher Training

STATUS: closed-negative

Registered before implementation/execution. The user approved the proposed
100-epoch teacher study after A5 supported the existing real-data quality gate.

## Hypothesis and Frozen Inputs

Longer teacher training (50/100 epochs versus a 20-epoch control) improves
MNIST quality enough to pass the unchanged teacher and guidance gates.
This tests duration, not larger architectures, new objectives or samplers.
E6 remains negative; A5 does not prove more epochs will help.

Freeze E6 data manifest and 50,000/5,000/5,000 training-derived splits,
normalization, architecture, Adam/lr/batch, seeds, EMA=0.999, 50-step samplers,
guidance grid, reference bank, independent evaluation/guidance classifiers and
confidence threshold. Read classifier checkpoint hashes/threshold from the
saved E6 report; verify all inputs before execution. No classifier retraining
or recalibration, new data, official test download or disk test access.

## Training Duration Comparison

Train RF and DDPM teachers from scratch to exactly 100 epochs, with the E6
initialization seed 301, loader seed 313, noise seeds 307/311, validation noise
401, architecture base channels 32, batch 128, Adam lr 0.001 and EMA 0.999.
One continuous run per family; identical initialized weights and batch order
across families. Export exact EMA snapshots at epochs 20, 50 and 100, not
loss-selected checkpoints from different intervals. Every snapshot sees the
same training prefix. Record all epoch losses and snapshot hashes.

Fresh E7 epoch-20 snapshots are the primary controls: they isolate duration
within the same run/device. Historical E6 results are contextual, not silently
substituted for these controls. No early stopping or grid/epoch expansion.
Training seed variance is not measured; generation-seed variation is reported
and must not be called independent training replication.

Save atomic optimizer/model/EMA/noise/loader/RNG recovery every epoch and retain
all three exported snapshots. Validate source/spec/config/data/input hashes and
snapshot integrity before resuming. Documentation-only commit changes are
permitted with each attempt's provenance recorded.

## Development Evaluation and Selection

Evaluate all six family/epoch unguided snapshots on the fixed 500 balanced
development targets (target seed 1201) and noise seeds 131/137/139. Use the
frozen E6 evaluator, pixel reference bank and real-development recall bank.
Report quality, CSR, class accuracy, precision/recall, class coverage, confidence
and disagreement, diversity, clipping and work/runtime. Mean/population std;
per-seed CSR Wilson intervals. Pair duration differences by noise seed.

An unguided snapshot is eligible if mean quality_proxy_rate >=0.80 and every
predicted-class fraction >=0.01. Only eligible snapshots receive the unchanged
12-setting guidance grid (tau 0.3/0.5/0.7, RMS strength 0.005/0.02/0.05/0.1).
Report the prospectively skipped grids as quality-gated; never hide unguided
failures. Epoch 20 is the control, not a longer-training repair candidate.

Select one epoch/setting per family among epochs 50/100 that:
1. has strictly greater unguided mean quality than epoch 20;
2. passes unguided quality/coverage;
3. improves guided CSR_proxy by >=0.10 over matching unguided;
4. guided quality >=0.80 and within 0.02 of matching unguided.

Select highest guided CSR, then guided quality, earlier epoch, smaller strength,
earlier tau. All fixed bars are engineering gates, not significance claims.
If neither family has an eligible selection, stop before opening real
confirmation or generating confirmation targets. No response training.

## Frozen Confirmation and Decision

Persist selections, snapshot/classifier hashes, reference IDs and frozen
threshold before accessing real confirmation. Use its unchanged, still-unopened
5,000-image real split for recall; first 200 examples per class as in E6.
Generate fresh 1,000 balanced targets using permutation seed 1302 with stable
`e7-confirmation-*` IDs; pair noise seeds 163/167/173.

Confirm selected guided, matching selected unguided, and epoch-20 unguided
control for each selected family. No unselected snapshot/grid is confirmed.
Each family passes only if the five selection conditions above also pass on
confirmation (including strict selected-vs-20 unguided quality improvement).
Among passing families choose highest guided CSR, then quality, lower sampling
time, then family name. Only this frozen passing handoff permits a separately
registered MNIST response experiment. Failure requires another diagnosis;
never weaken E6/E7 gates or tune on confirmation. Official tests untouched.

## Outputs, Verification and Compute

Versioned script `scripts/run_e7_scc.sh`; ignored
`results/E7-mnist-longer-training/` for snapshot/recovery checkpoints, histories,
raw arm-seed outputs, fixed first-six grids, frozen selection and confirmation
targets. Reports in `reports/e7-mnist-longer-training.json/.md`. Small generated
summary/manifests only in git. Record source/data/model hashes, full resolved
configuration, software, clean Git, scheduler/modules/resources, hardware,
seeds and UTC start/end; keep errors observable and completed units recoverable.

One SCC GPU >=16 GB, eight cores, 32 GB RAM, four-hour ceiling. Provisional
20--60 minutes after scheduling, based on E6's eight-minute run and fivefold
teacher epochs. User's approval authorizes this bounded study; no automatic
response run. Email begin/end/abort to configured address; record job ID and
actual GPU/runtime in JOB_LOG.md. Never train/sample on login nodes.

Pre-submission tests: common E6 training-prefix/EMA equivalence; exact epoch
recovery and immutable exported snapshots; source/input/corruption rejection;
snapshot-quality gating and duration comparison/selection/ties; frozen classifier
and confidence reuse; paired target/noise and per-seed aggregates; no-eligible
confirmation isolation; tiny end-to-end save/resume; full suite/compile/shell.
Models are repository implementations trained from scratch; MNIST source and
licensing uncertainty plus RF/DDPM/DDIM/evaluation citations remain as in E6.
