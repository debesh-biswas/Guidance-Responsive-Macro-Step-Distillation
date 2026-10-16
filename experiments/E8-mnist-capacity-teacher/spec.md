# E8: Capacity-scaled MNIST teacher repair

STATUS: closed-negative

Registered before implementation, smoke tests or formal runs. A6 is merged
(`e7401b3`, handoff `29b4070`). All E6/E7 negative outcomes remain frozen.

## Hypothesis and scope

The specified larger residual/attention U-Net plus AdamW/warmup can produce
usable MNIST teachers under unchanged E6 quality/control gates. A6 finds joint
confidence/membership failures across represented classes and duration gains,
but does not identify capacity, optimization or sampler causality. This is a
joint repair, not an isolated capacity ablation. Do not change the requested
architecture defaults in response to the saved images.

Implement a NEW configurable model, trainer and sampler/runner; never edit
VelocityUNet or any E1–E7 code path. Existing frozen pure helpers may be called
without monkey-patching. Preserve a SHA-256 manifest of all pre-E8 tracked
src/config/scripts/experiment/test files and assert they remain unchanged.

## Architecture and training

Pixel-space 32x32 single-channel U-Net: base 64, channel multipliers (1,2,2),
two time-conditioned ResBlocks per encoder level, three decoder blocks per
level to consume the standard block/downsample skip stack, two middle blocks,
GroupNorm (8 groups), SiLU, dropout 0.1, four-head self-attention only at the
lowest 8x8 resolution (encoder/middle/decoder). Learned stride-2 convolutions,
nearest-neighbor upsample + convolution, sinusoidal time embedding with width
4*base. Report exact trainable parameter count from instantiated model. The
user's approximate “510M” count is ambiguous; preserve their explicit dimensions
rather than inventing hundreds of millions of parameters. Clarification may
update this spec before formal execution; no formal run is currently authorized.

Train independent RF velocity and DDPM epsilon models from scratch. Freeze E6
input/split/model/reference hashes, normalization, alpha schedule and seeds:
initialization 301, loader 313, noise 307/311, validation 401. Fixed original
50,000/5,000/5,000 train-derived partition; teachers see all training data.
AdamW lr 0.0002, betas (0.9,0.999), eps 1e-8, weight decay 0.01; linear warmup
first 500 optimizer steps, then constant lr. Global grad clip 1.0, EMA 0.999,
batch 128. Exactly 100 epochs if approved (no automatic early stopping), exact
EMA snapshots at 20/50/100 and all per-epoch train/validation losses. Validation
uses fixed noise per epoch and does not select a best-loss checkpoint. Atomic
per-epoch optimizer/current-model/EMA/global and CPU/CUDA/loader/noise RNG
checkpoint; configuration, input/source/spec hashes, epoch and retained snapshot
integrity validated before resume. Record each attempt, hardware, resources,
seeds, source/model/data hashes, software and UTC times. No new dependencies.

## Frozen evaluation and prospective selection

Reuse ONLY frozen E6 guidance/evaluation classifiers, confidence threshold,
training reference IDs/bank, quality helpers and engineering gates. Verify
checkpoint/data/source hashes before model work; do not recalibrate anything.

Evaluate all snapshots with dev-only RF forward Euler 50/100 steps and DDIM
eta=0 50/100/250 steps, each on the same 500 balanced targets (seed 1201) and
paired noise 131/137/139. RF evaluates velocity at the start of each step;
DDIM follows frozen E6 equations. RF step timing differs explicitly from E7's
midpoint-time rule. Do not directly call this a matched-budget comparison to E7.
Report primary quality, class coverage and CSR with mean/population std;
secondary frozen E6 metrics: precision/recall, plain target-class rate,
disagreement, diversity, clipping/nonfinite fractions, confidence decomposition,
per-class outcomes, sampling time and forward/backward work. No new metric
can change selection or pass/fail.

For each family choose one unguided snapshot/sampler among eligible quality
>=0.80 and minimum predicted-class fraction >=0.01: highest mean quality,
then highest minimum class fraction, earlier epoch, fewer steps. No eligible
teacher means no guidance grid for that family. For this ONE selected teacher
run the frozen 12 guidance settings tau {0.3,0.5,0.7}, RMS strength
{0.005,0.02,0.05,0.1}; same targets/noise. Choose among settings passing frozen
E6 gate: guided CSR >= unguided+0.10, guided quality >=0.80 and >=unguided-0.02,
unguided quality/coverage still passing. Tie: highest guided CSR, guided quality,
smaller strength, earlier tau. Do not try another checkpoint after seeing its
guidance failure. Save all negative/skipped results and immutable selection
including checkpoint/classifier hashes, threshold and complete dev metrics.

## Confirmation requires an additional explicit approval

Default CLI/script MUST STOP before opening real confirmation, including after
a dev pass. Emit `awaiting_confirmation_approval` with frozen selection. No real
confirmation read is authorized by the current request. A separate explicit
`--allow-confirmation` is required after user approval; cannot bypass dev gates.
On approval only, use unchanged real confirmation bank and new balanced 1,000
targets with the unchanged E7-planned seed 1302 and IDs `e8-confirmation-*`,
paired noise 163/167/173. E7 never generated confirmation, so these remain
unused confirmation seeds and preserve the user's same-seed requirement.
Confirm only selected guided and matching unguided per eligible family; apply
exact E6 gate. Choose passing family by guided CSR, quality, fewer sampling
seconds, lexicographic name. Do not tune or fall back after confirmation.
Official tests and disk test archives are NEVER read or hashed. No response
model or follow-on job is authorized. Synthetic smoke confirmation is an
injected in-memory fixture, never the real archive.

## Verification, budget and stop condition

Tests: configurable shapes/invalid configs, exact parameter count, seeded eval
and dropout training determinism, exact interrupted resume including optimizer,
EMA/RNG/warmup and mismatch/corruption rejection, zero-guidance equivalence,
Euler/DDIM equations, gates/ties/seed pairing, immutable dev selection and
confirmation approval isolation, input corruption, per-unit cache reuse, and
pre-E8 file hashes. Tiny CPU-only end-to-end smoke on synthetic fixtures;
also time tiny batches with DEFAULT architecture to estimate throughput.
Lint/format, available type checker, compile/shell and full existing test suite.
Unavailable type tooling is reported; adding it requires approval.

Estimate total compute from measured CPU throughput, separately training,
validation, worst-case unguided/guided development and conditional confirmation.
Any GPU-speed conversion is a stated assumption, not measured GPU throughput.
One >=16GB GPU/eight cores/32GB host RAM, twelve-hour ceiling per approved SCC
job mirroring E7; save/resume rather than silently extending limits. Require
approval if projected work exceeds that ceiling. Email begin/end/abort to
configured address. `scripts/run_e8_scc.sh` must fail on dirty source and use
checkpointed recovery; no auto-confirmation flag.

Execution authorization 2026-10-15: user approved submission and requested
using the available twelve-hour window. This resource-only update is registered
before the held job is released; it supersedes the original four-hour planning
cap and implementation-only stop below. BU documents twelve hours as default
and forty-eight hours as the shared GPU maximum; live `academic-gpu` queue
reports `h_rt=48:00:00` and includes project `cs505am`. No model, optimizer,
selection/evaluation rule or confirmation authorization changes.

User CPU-limit clarification before any formal run: never exceed eight cores.
Run tiny checks/smoke sequentially through the two-core affinity/thread-pool
guard; PyTorch inter-op is one. The SCC launcher applies the same guard up to
the allocated slots, maximum eight. CPU/BLAS limits are recorded in context.

Stop with A6 merged and E8 implementation/spec/tests/docs committed on its
separate branch, UPDATES current. DO NOT submit jobs or perform full training.
User approval is also required before dependencies, frozen inputs/evaluators/
thresholds/splits, real confirmation/test access or file deletion. Existing
MNIST provenance/licensing and RF/DDPM/DDIM citations remain in the E6 spec;
new residual U-Net code is implemented here without downloaded weights.
