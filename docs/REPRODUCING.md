# Reproducing historical results

The modern layout separates shared infrastructure, the disk reference track and
legacy MNIST. Historical execution-source/spec/config/input fingerprints remain
unchanged. Moving code deliberately invalidates those fingerprints. Do not edit
their pins or use new-layout hashes to resume a historical run.

Use `git checkout <tag>` in a separate checkout/worktree, supply the same recorded
environment and ignored inputs, and use the **original** `scripts/` path there.
The tags preserve code, not ignored datasets, models, caches or reports. Verify
input hashes using each unit's manifest before any separately authorized rerun.
This document does not authorize training, replay sampling or protected split access.

## Run tags and commands

`qsub` below abbreviates `qsub -P <project> -v GRMD_REPO=<absolute checkout path>`;
use only on SCC after user authorization. Inputs listed are references, not files
opened by this refactor. Timing and hardware are in JOB_LOG.md/UPDATES.md.

| Unit | Annotated tag | Full target commit | Command at tag | Required inputs |
|---|---|---|---|---|
| E1 | `exp/E1-final` | `3a1e4e0689c679ab9adbb117561b4c3075d53fee` | `qsub scripts/run_e1_scc.sh` | Disk training/validation archives + manifest; recreates teacher |
| E2 | `exp/E2-final` | `2db8024ddbb2ef9f4f2260a4d114e8f13d94db05` | `qsub scripts/run_e2_scc.sh` | E1 teacher/checkpoint/report; disk train/validation and registered E2 confirmation policy |
| E3 | `exp/E3-final` | `3ca0f89807fa44751d413585d64735fc82990f27` | `qsub scripts/run_e3_scc.sh` | E1 teacher/report; validation targets; frozen spec |
| E4 | `exp/E4-final` | `cad119755133c58e8b767a87d9e87da3fd9aaca4` | `qsub scripts/run_e4_scc.sh` | E1 teacher/report; validation targets; frozen spec |
| E5 | `exp/E5-final` | `8afa3940f27ff8991b037ca1c0a4d2f0a1a20492` | `qsub scripts/run_e5_scc.sh` | E1 teacher/report; disk train/validation; passing E4 window |
| E6 | `exp/E6-final` | `32ababf05890acbd59405349310fa5f99e4af58f` | `qsub scripts/run_e6_scc.sh` | MNIST training-only resources, frozen train/development splits + manifest |
| E7 | `exp/E7-final` | `2d5420278c8771573443e9b896babc99cc99ebbc` | `qsub scripts/run_e7_scc.sh` | E6 frozen classifiers/report/reference bank and train/development partitions |
| E8 | `exp/E8-final` | `6a95d036a1be95cd44b0707997f2fce1c885d13a` | `qsub scripts/run_e8_scc.sh` | E6 frozen inputs; pre-E8 pinned source paths |
| E9 | `exp/E9-final` | `293247e5a6f92ba95d2b54f1bb97cb2d04b3597b` | `qsub scripts/run_e9_scc.sh` | E8 epoch100 full recovery states and manifests; frozen E6 inputs |
| A1 | `analysis/A1-final` | `481c2b79d1ad69cb02234bcaed97c2b8612158dc` | `qsub scripts/run_a1_scc.sh` | E1 saved teacher/response/checkpoint/reports and validation targets; historical replay samples |
| A3 | `analysis/A3-final` | `243c21e9eecbc05acb8f091a7fb15fb21bbc9b93` | `qsub scripts/run_a3_scc.sh` | E2 checkpoints and prior confirmation cohort; historical replay samples |
| A4 | `analysis/A4-final` | `e3c0e4fc885b4874711b74961533429176fe48de` | `python -m guidance_benchmark.saved_validity` | Existing E5 result report/units only; no model calls |
| A5 | `analysis/A5-final` | `1a25e1262beb8e67bf7561154249049b6086343e` | `qsub scripts/run_a5_scc.sh` | Saved E6 outputs/report; existing real training/development images |
| A6 | `analysis/A6-final` | `21101ee23edde14cd513b8076239d7584ad9eed2` | `python -m guidance_benchmark.mnist_saved_diagnosis` | Existing E7 report/run state and 18 JSON/NPZ units only |
| A7 | `analysis/A7-final` | `c40db4ce32665a6ed11a2c3150bb1d25676aa698` | `python -m guidance_benchmark.guidance_saved_diagnosis` | Existing E9 report/run state/result manifest and 39 RF JSON/NPZ pairs only |

All target commits above come from UPDATES.md. `repo/pre-layout` targets
`d9b727206fb64dd05e79d4bc963a29666926b457`, the last main before REFACTOR2.
A2 was an abandoned presentation-assets allocation, not a completed analysis;
there is no `analysis/A2-final` tag. The presentation branch remains unmerged.

**Historical limitations:** A4's tag is the committed result/source snapshot
listed in UPDATES; a separate clean execution commit was never recorded. A6's
recorded analysis HEAD was a spec-only commit with dirty new code; its final tag
therefore uses UPDATES's result/source snapshot `21101ee`, whose source digest
matches the saved report, rather than falsely labeling the earlier HEAD as an
executable snapshot. Neither is claimed to reconstruct the original clean Git
state. E1 records its scheduler-log dirty-tree caveat. Re-running can also vary
with hardware/libraries; tags alone do not promise identical CUDA kernels.

## New-layout boundary

Archived job scripts in `scripts/legacy/` immediately name their tag and stop,
before environment activation, runtime input reads or training. Their retained
command bodies show the updated module paths, but are deliberately unreachable
for a closed formal run. New-layout formal MNIST/window-response entrypoints
parse `--help` and reject execution before loading old inputs. E8/E9 GPU-batch
validation remains in place. Direct historical frozen-input loading also stops.
Generic reusable APIs and tiny static/synthetic tests remain supported. The
unchanged historical pin maps are tested against Git blobs at `repo/pre-layout`
and are required to reject the relocated live tree; no silent re-pinning occurs.

Only STATUS lines were added to specs and summary headers. JSON manifests,
verification records, generated reports and PNGs remain byte-identical. Use the
tag for an original spec digest, not the new STATUS-bearing copy. Superseded
planning notes are retained unchanged in `docs/archive/`.

## Layout verification

See [inventory/classification](housekeeping/inventory-before.md),
[review and provenance audit](housekeeping/layout-review.md),
[before tree](housekeeping/tree-before.txt) and
[after tree](housekeeping/tree-after.txt). Both tracks have identical pre/post
numerical smoke digests; the driver hashes arrays, model state and numerical
metrics, excluding timing/provenance fields that necessarily change. Baselines
run in a detached worktree at `repo/pre-layout` with its `src/` first on
`PYTHONPATH`, using the same driver/environment/two-core limits as the modern tree.
The driver is `scripts/layout_smoke.py`; baseline/new output records and final
verification are under `docs/housekeeping/`. No existing dataset/model archive
is opened by those comparison smokes.
