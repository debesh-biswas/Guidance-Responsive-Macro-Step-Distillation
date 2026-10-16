# E4: Teacher Control Headroom

STATUS: completed

## Status and Motivation

Frozen pre-run specification. Formal job `7975143` completed with outcome
`hidden_intervention_viable`; see [generated results](summary.md). The protocol
below is unchanged.

E3 (job 7965113) calibrated the single centroid-guidance intervention and
passed its registered gate, but the resulting control is weak. On fresh
confirmation targets the selected setting reached CSR `0.06567` against
`0.02133` unguided, and valid-image position error fell only from `0.278` to
`0.199`. The success tolerance is `0.05`. Across all fifteen E3 development
settings, CSR never exceeded `0.0717`; the strongest settings lowered position
error to `0.139` while validity fell to `0.345`
(`reports/e3-teacher-guidance-calibration.json`).

Every learned response in E1/E2 imitates this intervention, so its CSR ceiling
is the teacher's ~6.6%. Further response training cannot repair a teacher
intervention that does not control. The research brief's assumptions 1 and 3
(a single internal intervention improves satisfaction; the local perturbation
range permits useful control) were never tested directly. E4 tests them before
any further response learning. It replaces the "response repair" step proposed
in the E3 handoff, which is deferred until E4 reports.

E4 compares two families of teacher interventions in the same run, on paired
noise and targets:

1. **Guidance windows:** repeat the existing centroid-guidance update at every
   sampling boundary in a window. Windows inside the macro-step keep the
   intervention at internal times the student never observes.
2. **State slide:** at one internal time, translate the teacher state by the
   integer pixel offset between the clean-estimate centroid and the target.

## Hypotheses

- **H-A (windows):** repeating guidance at more internal boundaries raises CSR
  at validity >=0.90. The registered question is the smallest window that
  reaches useful control.
- **H-B (slide):** one integer translation of the internal state reaches useful
  control while preserving validity.
- **H-C (mechanism, descriptive):** the one-step clean-estimate centroid used
  by both families is biased toward the image center at early times. Its
  regression slope against the final unguided disk center is below 1.

**Useful control** means confirmation mean CSR >=0.50 and mean validity >=0.90.
This is a prospective engineering bar for "control worth distilling". It is not
a significance claim.

## Frozen Model and Mechanics

- Teacher: `artifacts/e1-teacher.pt`. Before any model execution, check its
  SHA-256 against `reports/e1-teacher-training.json`. No training occurs.
- Sampler: the existing 50-step midpoint-time Euler integration. Step `k`
  (1-based) ends at boundary `k/50`. Use identical initial noise generation
  (`torch.Generator().manual_seed(seed)`, shape `(N, 1, 32, 32)`), batch size
  128, endpoint clamping only for evaluation, and the unchanged geometry
  evaluator. Position tolerance is 0.05. Validity thresholds stay at
  main-component fraction >=0.95, radius in [2.5, 5.5], and disk IoU >=0.85.
- Clean estimate at boundary `b`: `x + (1 - b) * v(x, b)`. Soft centroid:
  mass-weighted `(x, y)` in [0, 1] of the estimate's nonnegative part. This is
  the existing `position_loss` weighting, factored out without behavior change.

### Guidance windows

At each boundary `k/50` inside a window, after step `k`, apply the E3 update
`x <- x - s * grad_x [N * ||soft_centroid(clean_estimate(x)) - target||^2]`
with per-boundary strength `s = S / n`. Here `n` is the window's boundary count
and `S` the registered total strength. The gradient is recomputed at the
current state for each boundary.

| Window | Boundaries | n |
|---|---|---|
| `single` | 0.30 | 1 |
| `short` | 0.26, 0.28, 0.30, 0.32, 0.34 | 5 |
| `long` | 0.16, 0.18, ..., 0.44 | 15 |
| `all` | 0.02, 0.04, ..., 0.98 | 49 |

Total strengths `S`: 100, 200, 400, 800, 1600. This gives 20 settings.
`single` with `S=100` reproduces E3's selected setting exactly and is the E3
reference.

### State slide

At one boundary `tau`, compute the soft centroid `c` of the clean estimate
without gradients. Compute integer pixel offsets
`round((target - c) * 31 * f)` per axis. Translate the state `x_tau` by those
offsets with circular wrap (`torch.roll`). Rolling permutes pixels, so the
state's value distribution and noise statistics are unchanged. Rounding error
is at most 0.5 px (0.016 normalized). Then continue the unguided teacher.

- Slide times `tau`: 0.1, 0.2, 0.3, 0.5.
- Slide fractions `f`: 0.5, 0.75, 1.0.
- This gives 12 settings. Guidance and slide are never combined in one
  trajectory.

The slide is translation-specific. It does not transfer unchanged to
non-positional constraints (e.g. MNIST class). A positive result shows that
structured single interventions can control this benchmark. It does not show a
general intervention.

## Development Sweep

Use only `data/benchmark/validation_targets.npz` rows 0--199 and their IDs,
paired over teacher noise seeds 103, 107, 109 (the E3 development seeds). These
rows are development data already used by E3; no confirmation claim is made
from them. Record the archive hash and slice. Evaluate unguided generation plus
all 32 settings for each seed, with identical noise and target order. The
unguided run records soft centroid probes at boundaries 0.1, 0.2, 0.3, 0.5;
probes are read-only and must not change the trajectory.

For each setting, aggregate across seeds with arithmetic mean and population
standard deviation (ddof=0). Selection is made separately within each of five
**groups**: the four windows and the slide family. Within a group, a setting is
eligible if mean validity >=0.90 and its CSR and validity are finite. Select the
eligible setting with the highest mean CSR. Break ties by:

1. higher mean validity;
2. fewer teacher backward evaluations per sample;
3. fewer forward evaluations per sample;
4. smaller `S` (guidance) or smaller `f` (slide);
5. earlier slide time.

A group with no eligible setting records `null` and is not confirmed. If no
group has a selection, report a negative development result. Then stop without
creating or loading the confirmation archive. Never extend the grid after
seeing these results under this specification.

## Fresh Confirmation and Decision

Before creating or loading confirmation targets, persist an immutable selection
record. It contains the group selections, complete development results, teacher
hash, resolved config, and Git commit. Confirmation cannot revise it.

Generate 1,000 targets uniformly over [0.25, 0.75]^2 with NumPy `default_rng`
seed 8808, float32, IDs `e4-confirmation-000000` through
`e4-confirmation-000999`, using the existing standalone target generator. Save
as `data/benchmark/e4_confirmation_targets.npz` and record its SHA-256.
Evaluate unguided generation (with probes), the E3 reference
(`single`, `S=100`), and every group's selected setting, deduplicated. Pair
everything over noise seeds 71, 73, 79.

Each confirmed arm **passes** if confirmation mean CSR >=0.50 and mean validity
>=0.90. Exact boundaries pass. The run's outcome is fixed in advance:

- `hidden_intervention_viable`: the slide arm or any of `single`, `short`,
  `long` passes. Report which ones, and the smallest passing window in the
  order single < short < long.
- `full_guidance_only`: only `all` passes.
- `no_useful_control`: no arm passes.

Interpretation and next steps:

- **Hidden intervention viable:** register a new oracle-state response
  experiment that imitates the smallest passing hidden intervention, preferring
  a guidance window over the slide for generality. Use a fresh confirmation
  archive and the original MSE/CSR/relative-validity gate. If only the slide
  passes, that experiment must document the slide's translation-specificity.
- **Full guidance only:** this is a negative result for the hidden internal
  intervention premise on this benchmark. Report it. Before any response work,
  write a decision record that re-reviews novelty against guided distillation
  and FMRG (`docs/RESEARCH_BRIEF.md`) and selects a pivot.
- **No useful control:** this is a teacher or benchmark controllability
  failure. Do not do response work. Next is a separately registered
  teacher-strength or objective study.

E4 does not reopen E1/E2, unlock approximate states, or claim a usable control
system. Never load either final test archive, E1 evaluation rows 200--999, E2's
confirmation archive, or E3's confirmation archive. A later experiment cannot
tune on E4 confirmation.

## Metrics

Primary: CSR (valid AND position error <=0.05) and valid-image rate.

Supporting:

- valid-image position error, disk IoU, radius, and main-component fraction;
- total applied state change RMS and endpoint response RMS;
- raw out-of-range pixel fraction;
- runtime, and teacher forward/backward evaluations per sample:
  - guidance: `50 + n` forward and `n` backward;
  - slide: 51 forward;
  - unguided: `50 + probes` forward.

**Distance closed** for an arm, computed against paired unguided samples where
both are valid:

```text
1 - sum(arm position error) / sum(unguided position error)
```

Report it with the pair count. It shows partial movement that the binary CSR
hides.

**Centroid diagnostic (H-C).** Computed on unguided runs over valid endpoints.
For each probe time, report the mean absolute error between the probe centroid
and the final evaluator center. Also report the pooled-axis least-squares slope
of probe on final center, `cov / var`, after centering each.

Report per-seed metrics, mean ± population std, per-seed CSR Wilson 95%
intervals, and paired success/validity transitions of each confirmed arm
against the E3 reference. Invalid outputs stay in denominators.

## Artifacts, Recovery, and Provenance

- **Implementation:**
  - `src/guidance_benchmark/control.py`: sampling mechanics;
  - `src/guidance_benchmark/headroom.py`: protocol, selection, reporting;
  - `soft_centroid` in `guidance.py`;
  - the `run-e4-headroom` and `summarize-e4` CLI entries;
  - `scripts/run_e4_scc.sh`;
  - focused tests.
- **Per-unit records:** persist every completed (phase, arm, seed) unit
  atomically under `results/E4-teacher-control-headroom/units/`. Each record
  holds raw endpoints, IDs, targets, per-sample metrics, and (for unguided)
  probe centroids.
- **Recovery:** the recovery manifest validates the config, the spec and
  implementation hashes, the teacher/target hashes, the seeds, and every
  completed-unit hash. It rejects changes and corruption. Only unfinished units
  are rerun; a failed unit stays recorded in the manifest. Incomplete grids
  cannot trigger selection or an outcome.
- **Reports:** `reports/e4-teacher-control-headroom.json` and `.png`. The
  generated summary is committed as
  `experiments/E4-teacher-control-headroom/summary.md`. The report records the
  clean Git commit, resolved config, hashes, software versions, scheduler
  job/resources, host/GPU, and UTC start/end. Runtime artifacts remain ignored.

## Compute and Acceptance

- **Resources:** one SCC GPU >=16 GB, four CPU cores, 32 GB host memory, a
  one-hour walltime ceiling, and begin/end/abort email to `dbeeby@bu.edu`.
- **Expected runtime:** about 3--15 minutes. Development is roughly 19,800
  trajectories plus about 160k guidance backward passes; confirmation is at
  most about 21,000 trajectories. Scaled from E3's 945k forward evaluations in
  57 s on an A40, this is a provisional estimate, not a guarantee. A V100 may
  be 2--3x slower.
- **Job log:** log submission, start/end, hardware, exit status, and report
  paths in `JOB_LOG.md`.
- **Tests required before submission:**
  - window/boundary mapping;
  - exact equivalence of `single` with E3's intervention;
  - unchanged unguided endpoints when probing;
  - slide offsets, sign conventions, and zero-sum translation;
  - selection thresholds and tie-breaks;
  - outcome classification at exact boundaries;
  - distance-closed and slope arithmetic;
  - stopping early when nothing is eligible;
  - partition enforcement;
  - resume and hash rejection;
  - generated-summary equivalence;
  - a tiny CLI end-to-end run.

Run the full supported local suite before merge.

This specification is committed before implementation or formal execution.
No job is submitted by this specification-only work.
