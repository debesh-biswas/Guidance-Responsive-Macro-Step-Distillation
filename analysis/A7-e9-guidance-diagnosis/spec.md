# A7: saved E9 RF guidance diagnosis

STATUS: completed

## Scope and acceptance

File-only descriptive diagnosis of E9 job8131672's saved RF epoch150/100-step
unguided control and all twelve guidance settings, generation seeds131/137/139.
The already-observed failure motivates asking which saved quality-proxy components
change, whether control is gained at the expense of quality, and which classes
and paired rows are affected. This is retrospective description, not a new
hypothesis test, threshold change, guidance selection or estimate of human validity.

Read only the committed E9 result manifest, E9 report/run JSON, and explicitly
matched development unit JSON/NPZ outputs. Verify report/state/unit/array hashes,
config, teacher snapshot identity, seeds, target/row alignment and frozen threshold.
Never open dataset archives, checkpoints, real confirmation or official tests.
No model/evaluator calls, new sampling, training, SCC jobs or dependencies.

## Fixed analysis

- RF: all36 guided unit outputs and3 matching unguided controls. DDPM: summarize
  existing unguided metrics from report only, explaining why guidance was skipped.
- Reconstruct confidence-only, membership-only, both and nonfinite rejection;
  reproduce saved quality, CSR, predicted target rate, precision and class counts.
  Report saved pixel recall without recomputing its reference bank.
- Mean ± sample standard deviation across generation seeds, not training-seed
  replication. For every setting compute paired differences and transitions:
  quality lost/gained, target match lost/gained, CSR lost/gained, baseline quality
  pass→guided rejection component, and endpoint pixel RMS change. Report per-target
  and per-evaluator-class quality/count histograms and per-target CSR.
- Reproduce exact frozen guidance gate decisions from stored resolved config.
  Report every setting, including near-boundary failures; no rounding for decisions.
- Plots: full strength/timing curves for quality, CSR and rejection components;
  paired transition plot; no cherry-picked subset of settings.
- Example grids: for each of twelve settings, seed131 first six row indices,
  paired unguided/guided tiles labeled target, evaluator class and proxy status.
  Visualizations use saved images, common fixed [-1,1] display clipping and300dpi;
  include sample IDs/indices in manifest. They are illustrative, not a human study.
- Conclude only what the saved endpoints establish. They cannot identify gradient
  correctness, intervention-state accuracy, guidance implementation bugs, or
  whether more epochs/different samplers/guidance objectives would fix failures.
  Do not authorize any new repair/run or relax frozen gates.

## Deliverables and verification

Save summary.md (all settings, seed uncertainty, class tables, limits), report.json,
PNG figures and source/output hash manifest under analysis/A7-e9-guidance-diagnosis/.
Reproducible code under src/, unit tests with static synthetic saved arrays for
pair alignment, transitions, metrics and integrity failure. Run sequential guarded
checks at two cores, no overlapping smoke/test jobs; full supported suite before
merge. Commit analysis code before formal file-only collection, then results and
UPDATES.md; merge to main and push. Preserve presentation branch and all E1–E9
execution paths. No SCC job and no JOB_LOG entry needed for this local file analysis.
