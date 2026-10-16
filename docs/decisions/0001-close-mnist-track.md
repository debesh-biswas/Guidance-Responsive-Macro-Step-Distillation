# Decision 0001: close the MNIST track and pursue PixArt layout guidance

Status: accepted by the authorized project direction; MNIST closed-negative.
Work unit: DOC1-close-mnist-track. This is a documentation decision, not a new experiment.

## Decision and scope

Close the MNIST teacher/class-guidance track as a documented negative result.
Keep its datasets, models, checkpoints, frozen evaluators, thresholds, splits,
reports, source tags and unsuccessful runs intact. Do not train a MNIST response
model or schedule more teacher epochs by default.

The last RF unguided teacher passes its registered teacher-quality/coverage gate.
Its saved class-guidance settings do not deliver the required control gain while
preserving quality. The remaining RF bottleneck is the guidance handoff, rather
than a continuing failure of that unguided teacher gate. DDPM still fails the
teacher floor; earlier teacher-quality failures remain part of the result.
Quality and CSR here are frozen proxies, not human-annotated image validity.

Next pursue a separately registered PixArt-α real-image track, beginning with a
reproducible environment and then teacher layout-control headroom. This does not
register or authorize a scientific run, choose thresholds, open confirmation,
or establish that PixArt guidance will succeed.

## Evidence copied from committed reports

The tables and quoted numerical lines below are copied programmatically from the
committed summaries named at each table. Values are not retyped, recomputed by a
model, or tuned here. Original aggregation conventions are retained and labeled.
Generation-seed uncertainty is not independent teacher-training replication.

### E6: initial teacher/evaluator calibration

[E6 committed summary](../../experiments/E6-mnist-teacher-calibration/summary.md); status remains `development_no_eligible_teacher_guidance`. Both classifiers passed accuracy, but the teacher/guidance handoff did not pass. The unguided controls illustrate the initial quality problem. Original summary uncertainty is population std.

| Family/arm | CSR proxy | Quality proxy | Pixel precision | Pixel recall |
|---|---|---|---|---|
| flow/unguided | 0.0227 ± 0.0009 | 0.2027 ± 0.0052 | 0.4127 ± 0.0093 | 0.9008 ± 0.0054 |
| diffusion/unguided | 0.0133 ± 0.0052 | 0.0967 ± 0.0068 | 0.2680 ± 0.0201 | 0.9063 ± 0.0081 |

### A5: quality-proxy audit

[A5 committed summary](../../analysis/A5-mnist-quality-proxy-audit/summary.md); outcome `real_proxy_lower_bound_meets_gate`. This supported retaining the frozen quality proxy rather than weakening it retrospectively. The lower bound uses recognition calibration and pixel membership without assuming independence; real confidence scores were not saved.

Real pixel membership: 0.891800; Wilson 95%: `[0.8828871210478253, 0.900111307708028]`.

Real joint-quality bound: [0.832300, 0.891800].

### E7 and A6: duration improves proxies without a passing teacher

[E7 committed summary](../../experiments/E7-mnist-longer-training/summary.md) preserves all exact duration controls and the negative `development_no_eligible_duration_guidance` outcome. Guidance was prospectively skipped for every ineligible snapshot. [A6 committed summary](../../analysis/A6-e7-quality-diagnosis/summary.md) decomposes the saved confidence/membership failures and preserves all fixed pass/fail grids. Original tables use population std.

| Family/epoch | Confidence pass | Membership/precision | Joint quality | Recall |
|---|---|---|---|---|
| flow/20 | 0.448000 ± 0.013367 | 0.407333 ± 0.016357 | 0.201333 ± 0.005249 | 0.898000 ± 0.002944 |
| flow/50 | 0.540667 ± 0.015521 | 0.508000 ± 0.004321 | 0.304667 ± 0.017988 | 0.906833 ± 0.011441 |
| flow/100 | 0.588000 ± 0.012754 | 0.592000 ± 0.002828 | 0.386667 ± 0.009843 | 0.918167 ± 0.007983 |
| diffusion/20 | 0.371333 ± 0.009843 | 0.263333 ± 0.023907 | 0.099333 ± 0.010873 | 0.910000 ± 0.006416 |
| diffusion/50 | 0.442000 ± 0.007483 | 0.390667 ± 0.013199 | 0.192000 ± 0.000000 | 0.906333 ± 0.012113 |
| diffusion/100 | 0.482000 ± 0.025665 | 0.470667 ± 0.016357 | 0.247333 ± 0.001886 | 0.904000 ± 0.015105 |

Both components contribute to rejection across represented predicted classes. High recall relative to precision is compatible with overly broad/off-manifold outputs; saved endpoints do not identify a sampler cause or prove a capacity cause.

### E8: joint capacity/optimizer/sampler repair

[E8 committed summary](../../experiments/E8-mnist-capacity-teacher/summary.md) records a negative handoff. The best reported unguided candidates remain below the unchanged quality floor. This joint repair does not isolate a causal capacity effect. Original aggregate uncertainty is population std.

| Family/epoch/steps/arm | Quality | CSR | Precision | Recall |
|---|---|---|---|---|
| flow/100/100/None,0.0 | 0.774667 ± 0.010873 | 0.080000 ± 0.008641 | 0.862000 ± 0.010198 | 0.899833 ± 0.016362 |
| diffusion/100/250/None,0.0 | 0.765333 ± 0.005249 | 0.080000 ± 0.009092 | 0.844667 ± 0.011813 | 0.905833 ± 0.007420 |

### E9: registered continuation and the distinction between teacher and guidance

[E9 committed summary](../../experiments/E9-mnist-150-epochs/summary.md) preserves the epoch controls and negative joint handoff. The RF unguided gate passes; its strongest-CSR guided setting loses quality and does not meet the required CSR gain. DDPM remains below the teacher floor. These E9 aggregate rows retain the original population std.

| Family/epoch/steps/arm | Quality | CSR | Precision | Recall |
|---|---|---|---|---|
| flow/100/100/None,0.0 | 0.774667 ± 0.010873 | 0.080000 ± 0.008641 | 0.862000 ± 0.010198 | 0.899833 ± 0.016362 |
| flow/150/100/None,0.0 | 0.807333 ± 0.001886 | 0.078000 ± 0.011431 | 0.875333 ± 0.008055 | 0.897833 ± 0.017361 |
| flow/150/100/0.3,0.1 | 0.622000 ± 0.005888 | 0.141333 ± 0.008219 | 0.764667 ± 0.004989 | 0.918500 ± 0.011098 |
| diffusion/150/100/None,0.0 | 0.776667 ± 0.008994 | 0.081333 ± 0.005249 | 0.849333 ± 0.008994 | 0.902833 ± 0.010881 |

The continuation was its own preregistered E9 work unit, not an unregistered extension of E8 after inspecting results. [E9 spec](../../experiments/E9-mnist-150-epochs/spec.md) states the fixed duration intervention and preserved optimizer/EMA/RNG lineage. UPDATES records preregistration `b9d6789` before implementation and formal execution; [reproduction tags](../REPRODUCING.md) retain the original specifications/source hashes. No new architecture, evaluator, split or guidance tuning was folded into that extension.

### A7: guidance is the unresolved RF handoff

[A7 committed summary](../../analysis/A7-e9-guidance-diagnosis/summary.md) uses paired saved development outputs only. Its uncertainty is explicitly **sample std**, unlike original E9. These descriptive control and strongest-CSR rows retain every metric/gate label from A7.

| Setting (time/strength) | Quality | Confidence pass | Membership/precision | Recall | CSR | Target match | Failed frozen gates |
|---|---|---|---|---|---|---|---|
| unguided | 0.807333 ± 0.002309 | 0.905333 ± 0.011015 | 0.875333 ± 0.009866 | 0.897833 ± 0.021262 | 0.078000 ± 0.014000 | 0.101333 ± 0.012858 | n/a: unguided control |
| t0.3-s0.1 | 0.622000 ± 0.007211 | 0.777333 ± 0.033005 | 0.764667 ± 0.006110 | 0.918500 ± 0.013592 | 0.141333 ± 0.010066 | 0.206667 ± 0.006110 | csr_gain, quality_floor, quality_margin |

The matching paired transition row measures quality lost/gained and endpoint displacement. It does not measure the internal classifier gradient or establish why a particular guidance step behaves this way.

| Setting | Quality lost | Quality gained | CSR gained | CSR lost | Lost quality: confidence only | membership only | both | Endpoint pixel RMS |
|---|---|---|---|---|---|---|---|---|
| t0.3-s0.1 | 0.282667 ± 0.006429 | 0.097333 ± 0.010066 | 0.070667 ± 0.005033 | 0.007333 ± 0.001155 | 0.114000 ± 0.005292 | 0.112667 ± 0.025166 | 0.056000 ± 0.016371 | 0.369807 ± 0.003491 |

Stronger guidance causes substantial endpoint movement but only limited class-control improvement while reducing both confidence and pixel membership. Late weak guidance preserves much more quality but provides negligible control. These observations support closing this guidance prerequisite; they do not show that more training, a different sampler, or a gradient repair would fix it.

## Population-versus-sample standard deviation

The original E9 engine computes population std (`ddof=0`) although the registered
spec requested sample std. A7 already disclosed this discrepancy and reports
sample std (`ddof=1`) over the same generation seeds. Keep original E9 artifacts,
means and frozen gate decisions unchanged; do not mix the two spreads or present
them as training replication. Subsequent specifications must state sample std
explicitly and test its implementation.

A7 also documents a floating-point boundary at the highest-quality weak-guidance
setting. Its CSR-gain failure is independent of that boundary. Preserve the
unrounded frozen decision; the closure does not depend on rounding the quality
number to the displayed floor.

## Why move to PixArt

The disk mechanism already passed its registered oracle-state response gate via
[E5](../../experiments/E5-window-response/summary.md), for a fixed hidden guidance
window and with weak absolute validity. MNIST has instead consumed effort on
teacher and class-guidance prerequisites before response learning could be tested.
Further repairing those prerequisites would expand the project without directly
testing its central skipped-interval response question.

The proposed PixArt track uses a pretrained real-image teacher and spatial
box/layout control, bringing the intervention closer to the disk task's geometric
control. A named object's class is a global semantic target; this difference is a
plausible task-fit consideration, not a demonstrated cause of the MNIST failure.
Spatial guidance on PixArt remains an untested hypothesis.

First establish pinned third-party/model/data provenance and actual timing/memory
in M2, then register a teacher-only headroom experiment. Only a passing headroom
gate permits an oracle-state response study on real images. The proposed public
GAD student and matched plain-TDM baseline require source/config/license review;
this decision does not claim those comparisons or the novelty case are settled.
Approximate-state response and full matched-cost claims remain later gates.

## What could reopen MNIST

Reopen only for a bounded, separately preregistered diagnostic with a clear role
in the active project. For example, if PixArt layout control fails headroom, a
cheap MNIST comparison could isolate a guidance issue shared across tracks:
noise-trained versus clean-only guidance classifiers, or one intervention versus
a fixed guidance window. State that hypothesis, paired controls, budgets, metrics
and decision rule before running. A proposal to simply add epochs is insufficient.

Keep the original evaluators, thresholds, development/confirmation boundaries and
negative results intact. Any newly selected variant requires a prospectively
registered confirmation policy; old confirmation/test archives are not tuning
data. Official tests remain unopened. A later MNIST study gets a new unit number.

## Consequences and reproduction

MNIST response learning and automatic teacher extensions are closed. Preserve
legacy APIs for tiny tests and saved evidence inspection; exact historical
execution/resume requires the tags in [REPRODUCING](../REPRODUCING.md). New PixArt
data prep, model access, guidance thresholds and scientific runs belong to their
own work units and approval stops. No model calls or runtime archive reads were
needed for this decision.

## Source snapshot

Extracted from committed summaries at `bb2404d1f55fdbbd1c828e98a50fd0b73ea40358`. Source digests refer to their STATUS-bearing post-housekeeping copies; original run digests remain available at the historical tags.

| Source | SHA-256 |
|---|---|
| `experiments/E6-mnist-teacher-calibration/summary.md` | `d4a143a2133cdc33e8949e69f956ed37712fe0a3e7537128c28da85d0bdfcea2` |
| `experiments/E7-mnist-longer-training/summary.md` | `a4f7081ed74b6b7a2a3cf45691b6ef9066091ffd6a845c39c2f657afc9f48650` |
| `experiments/E8-mnist-capacity-teacher/summary.md` | `02b722b056be70a332091f795ad7f7e9b45fc502c9265c9ec2c9ec7a535fa27c` |
| `experiments/E9-mnist-150-epochs/summary.md` | `8b630bd2de35ceb05a4f261e9f7a4bf0b5ae969954257f23dd484eb567d77752` |
| `analysis/A5-mnist-quality-proxy-audit/summary.md` | `33ef3ad08705462a5b337e87c3c81725351655d94b028e7e43c36fb3c9a0f5a1` |
| `analysis/A6-e7-quality-diagnosis/summary.md` | `dbbcd6c33d76bd0c4afeaa1f7247c8d747e316c7f47330e4df256d8a449e58ad` |
| `analysis/A7-e9-guidance-diagnosis/summary.md` | `eef7a65509513c23825616c9231db512cb659195cc39d506c4d3e97a64c394f8` |
