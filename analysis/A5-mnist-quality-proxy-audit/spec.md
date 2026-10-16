# A5: MNIST Quality-Proxy Audit

STATUS: completed

Registered before execution, following E6's negative development outcome.
No learned model calls, training, new generation or threshold changes.
Never open real confirmation or any official/disk test archives.

Read E6 report and all 26 development arms with noise seeds 131/137/139;
verify unit JSON/NPZ hashes, exact targets/IDs/counts, and reproduce saved
quality/CSR from confidence, finite-image, manifold and class flags. For every
arm flags must match exactly; reported float32 rates allow 1e-6 rounding tolerance.
Computed-bound threshold comparisons allow 1e-12 arithmetic rounding tolerance.
For every
arm/seed report confidence-pass, pixel-membership and joint-quality rates,
confidence quantiles, four disjoint rejection categories and nonfinite count.
Keep rejected/nonfinite images in denominators. Report mean/population std.

Using ONLY `data/mnist/train.npz` and `development.npz`, reproduce E6's exact
2,000-reference bank, pooled-pixel features and k=3 radii. Compute membership
for all 5,000 real development images, including per-digit rate, Wilson 95%
interval, radius quantiles and nearest-distance quantiles. Hash-validate input
partitions/manifest against E6. This numeric distance computation runs through
SCC, not the login node; no classifier/teacher checkpoint is loaded.

Actual real confidence scores were not saved by E6. Do not fabricate them or
assume independence. From its fifth-percentile threshold on correctly
classified real development images, the real confidence-pass fraction is at
least 0.95 times the recorded evaluator accuracy (ties may increase it).
Therefore the real joint-quality fraction lies between
`max(0, membership_rate + 0.95*accuracy - 1)` and `membership_rate`.

Fixed interpretation:
- real membership <0.80: the pixel gate alone rejects more real images than
  the quality allowance; prioritize a separately registered evaluator study;
- lower bound >=0.80: the real baseline supports the threshold; prioritize a
  separately registered teacher-quality study informed by generated-component
  rejection and full E6 training histories;
- otherwise: joint real quality is undetermined; register a frozen-classifier
  real-data evaluation before selecting either repair path.

None of these outcomes reopens E6, asserts classifier validity or changes its
failed gate. All figures/tables derive from saved files or deterministic
distance calculations. Report every arm; fixed first-six existing grids remain
available, with no cherry-picking or new model-generated images.

Outputs: `reports/a5-mnist-quality-proxy-audit.json`, generated Markdown and
300-dpi component PNG; atomic recovery for real membership calculations.
Record clean Git, spec/source/input hashes, software, device, scheduler job,
start/end, seeds/reference IDs and complete results. Commit small summary after
completion; bulky arrays stay ignored. One >=16 GB GPU, four cores, 16 GB host
memory, 15-minute ceiling, estimated 1--3 minutes after scheduling. Email
begin/end/abort and job-log actuals. User's `next` request authorizes this short
diagnostic. No automatic training/response job.

Tests: rejection partition sums/finite denominators, joint-quality bounds and
inclusive decisions, real reference self exclusion, saved unit/config/flags
integrity rejection, tiny complete file-only audit, confirmation isolation,
cache recovery/hash rejection, full supported suite, compile/shell checks.
