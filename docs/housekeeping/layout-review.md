# REFACTOR2 layout review

STATUS: verified; awaiting user approval before merge.

## Acceptance criteria and scope

Reorganize shared infrastructure, the disk reference mechanism, and closed MNIST code. Preserve all scientific choices and numerical outputs. Keep historical artifacts and their pins unchanged. Verify imports, help entrypoints, the full suite and deterministic synthetic pipelines before asking to merge. Do not start DOC1, M2 or E10 before the required reply.

The starting main commit is `d9b727206fb64dd05e79d4bc963a29666926b457` (`repo/pre-layout`), verified against origin. The user-provided root task file was the only pre-existing untracked file and is preserved unchanged as the work request. The two interrupted sessions made no source moves, tags or saved smoke results; recovered inventory files were retained.

## Inventory

See [the complete file classification table](inventory-before.md), [machine-readable edges and hashes](inventory-before.json), and [the before tree](tree-before.txt). The table covers all 136 pre-existing nonignored files in the requested directories, including all 25 package modules. AST edges include function-local imports; literal module/path references and transitive job reachability are included. No executable is declared dead based only on lack of imports: CLI and module entrypoints are roots.

Shared exports in initially mixed disk modules are extracted without changing their function/class bodies: device selection and VelocityUNet from teacher; atomic persistence from calibration/response; run context/grid rendering from cli; Wilson interval from evaluation. These become core. The remaining teacher/calibration/evaluation algorithms belong to disk, and MNIST imports the shared exports directly. CPU guard is core because it enforces the repository-wide CPU policy, including both comparison smokes and the whole test suite. Track-specific sampling and RNG algorithms stay with their track.

`cli.py` becomes a thin dispatcher to the disk CLI implementation; all existing disk/analysis subcommands remain available. No old module re-export shims are necessary: historical hashes belong to the reproduction tags, not to a silently re-pinned modern run. Archived specs still document their original paths.

## Frozen path audit

- `experiments/E8-mnist-capacity-teacher/frozen_paths.json` and E9's corresponding manifest pin pre-existing source, tests, scripts, specs and docs. Never edit either manifest.
- E8/E9 `verification.json`, `smoke.json`, result manifests and preflight/compute records contain historical source/artifact hashes. Keep them byte-identical.
- E6 report source hashes are consumed by E7/A5/E8; E8 report source/optimizer fingerprints by E9. E3/E4/E5 execution manifests and all resumable caches fingerprint source/config/spec/input state. Those comparisons must still reject changed code.
- A6/A7 reports/manifests include source file paths and digests. Preserve all JSON, reports and PNGs; only add the explicitly requested STATUS line to spec/summary Markdown.
- Closed formal entrypoints and job scripts must fail before opening old data/checkpoints and name their reproduction tag. Tiny synthetic library tests remain supported; current source hashing resolves moved modules but never substitutes for historical pins.
- Existing frozen-path tests will verify both sides: historical Git blobs match every unchanged pinned digest, while the relocated tree is rejected. This tests the intentional new boundary rather than bypassing it.

## Reproduction tag limitations

UPDATES identifies clean executed commits for E1–E9, A1/A3/A5/A7. E1 also documents its initial scheduler-log dirty-state caveat. A4 has only a result/source snapshot; A6 ran with a dirty implementation not present at its recorded analysis HEAD. Tag A4/A6 to their UPDATES-listed result/source snapshots, explicitly labeled as such. Do not claim those two tags identify a clean historical execution, and do not tag A6's spec-only HEAD as executable code. A2 was allocated to an abandoned presentation-assets branch, not a completed analysis, so no final tag is created. See REPRODUCING.md for exact commands and caveats.

## Before and after

| Before | After | Reason |
|---|---|---|
| 25 modules together under `guidance_benchmark/` | Thin `cli.py`; `core/`, `disk/`, `legacy/mnist/` | Track ownership visible without discarding history |
| Shared exports embedded in disk orchestration | `core/devices.py`, `models.py`, `io.py`, `runtime.py`, `plotting.py`, `statistics.py` | Import graph shows use by disk and MNIST |
| `scripts/run_e1..e9`, `run_a1/a3/a5` | `scripts/legacy/` | Immutable historical protocols; scripts stop and name tags |
| `scripts/e8_cpu_guard.py` | Same public script, core policy implementation | AGENTS.md explicitly requires this path; also used for disk and whole-suite checks |
| No active-script boundary | Empty tracked `scripts/active/` | Reserved for a later, separately started PixArt unit |
| Flat tests | `tests/core`, `tests/disk`, `tests/legacy/mnist` | Same 127 checks plus two new import/entrypoint tests |
| Historical experiment/analysis records | Same paths with STATUS headers only | Preserve all scientific content and generated artifact bytes |
| Superseded tasks/superpowers plans | `docs/archive/`, contents unchanged | Proposal/research plan and registered specs supersede them |

The [complete before](tree-before.txt) and [after](tree-after.txt) file trees,
[all-file classification table](inventory-before.md) and
[exact old/new module/export map](relocations.json) are the reviewable inventory.
A code-only import closure is conservative: importing the disk CLI makes every
handler potentially reachable, so job lists do not claim every arm executes
every reachable module. The line-by-line [path/pin audit](path-pin-audit.json)
records source-fingerprint, resume, source-path and protected-list occurrences.
No files are labeled dead merely because their entrypoint is a script.

## Explicit deviations and limits

- Preserve the root CPU guard path rather than moving the launcher into legacy:
  this is shared infrastructure required by the current AGENTS CPU rule.
- A4/A6 final tags are honest source/result snapshots, not fabricated clean-run
  commits; see the historical limitations above and REPRODUCING.md.
- Packaging keeps its original recursive `src/guidance_benchmark` wheel root:
  it already includes the new subpackages. Description/comment document them;
  changing the build backend or dependencies is unnecessary.
- Imports and Ruff formatting change execution-source digests, as expected.
  Old pin maps are unedited; live historical runs must use their tagged layout.
- The original plans and scientific records are retained. New STATUS headers
  intentionally change spec/summary hashes, so original hashes require the tag.
- Full static typing is limited to installed tooling; do not add dependencies
  just for this refactor. Numerical identity is checked on tiny deterministic
  CPU fixtures, not asserted for cross-hardware formal re-executions.

Final verification details are saved in [verification.json](verification.json). **STOP remains
in force before merging this branch.** DOC1, M2 and E10 have not started.

## Review snapshot

```text
BEFORE                            AFTER
src/guidance_benchmark/*.py        src/guidance_benchmark/
  25 flat modules                   cli.py (thin public dispatcher)
                                    core/ (shared exports and CPU policy)
                                    disk/ (reference mechanism)
                                    legacy/mnist/ (closed study)
scripts/run_e*,run_a*             scripts/legacy/run_e*,run_a*
                                 scripts/active/ (empty)
scripts/e8_cpu_guard.py           scripts/e8_cpu_guard.py (kept)
tests/test_*.py                   tests/core/,disk/,legacy/mnist/
tasks/plan.md,todo.md             docs/archive/plan.md,todo.md
docs/superpowers/plans/*          docs/archive/*
experiments/,analysis/            same paths; STATUS headers only
```

Full suite: **129 passed in 102.328s**; original127 plus two new tests. Ruff lint/format and annotation checks, compileall and all archived shell syntax pass. Verification runs sequentially with two-core affinity/thread caps and one PyTorch inter-op thread. Full static type checking is unavailable; no dependencies added.

| Inventory class | Files |
|---|---|
| core | 15 |
| disk | 41 |
| mnist-legacy | 80 |
| dead | 0 |

| Tiny CPU pipeline | Identical pre/post numerical SHA-256 |
|---|---|
| disk | `613db418e7457a35a02456d6abec645620798cb3f6463c9d7843df8454acb20e` |
| mnist | `f31cbdc477662b59ba4cfb8436764048a6e90878df75d4c7545d30ff28f0a8bc` |

All 74 historical experiment/analysis records were audited: JSON/PNGs unchanged; only requested STATUS insertion in specs/summaries. All old executable modes are retained. No scientific run, existing archive/weight read, download, confirmation or test access occurred.

Annotated tags created before moves:

- `analysis/A1-final` → `481c2b79d1ad69cb02234bcaed97c2b8612158dc`
- `analysis/A3-final` → `243c21e9eecbc05acb8f091a7fb15fb21bbc9b93`
- `analysis/A4-final` → `e3c0e4fc885b4874711b74961533429176fe48de`
- `analysis/A5-final` → `1a25e1262beb8e67bf7561154249049b6086343e`
- `analysis/A6-final` → `21101ee23edde14cd513b8076239d7584ad9eed2`
- `analysis/A7-final` → `c40db4ce32665a6ed11a2c3150bb1d25676aa698`
- `exp/E1-final` → `3a1e4e0689c679ab9adbb117561b4c3075d53fee`
- `exp/E2-final` → `2db8024ddbb2ef9f4f2260a4d114e8f13d94db05`
- `exp/E3-final` → `3ca0f89807fa44751d413585d64735fc82990f27`
- `exp/E4-final` → `cad119755133c58e8b767a87d9e87da3fd9aaca4`
- `exp/E5-final` → `8afa3940f27ff8991b037ca1c0a4d2f0a1a20492`
- `exp/E6-final` → `32ababf05890acbd59405349310fa5f99e4af58f`
- `exp/E7-final` → `2d5420278c8771573443e9b896babc99cc99ebbc`
- `exp/E8-final` → `6a95d036a1be95cd44b0707997f2fce1c885d13a`
- `exp/E9-final` → `293247e5a6f92ba95d2b54f1bb97cb2d04b3597b`
- `repo/pre-layout` → `d9b727206fb64dd05e79d4bc963a29666926b457`

A4/A6 limitations and the skipped A2 allocation are explained above. The branch is ready for review, **not merged**. Next step after approval: merge REFACTOR2, verify main, then start DOC1 as its own work unit.
