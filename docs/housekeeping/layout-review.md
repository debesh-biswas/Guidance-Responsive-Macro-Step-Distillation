# REFACTOR2 layout review

STATUS: in progress; stop before merge for user review.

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

Final verification details will be saved in `verification.json`. **STOP remains
in force before merging this branch.** DOC1, M2 and E10 have not started.
