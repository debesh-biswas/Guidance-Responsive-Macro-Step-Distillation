# A4: E5 Saved-Output Validity Diagnosis

STATUS: completed

Registered before analysis execution. Read only the completed E5 report,
confirmation seed JSON/NPZ units (83/89/97) and their saved per-sample evaluator
records. No model calls, new sampling, recomputed evaluator, target archives,
training or parameter selection. Verify every unit's recorded artifact SHA-256
and IDs/counts, and reproduce report validity from saved flags.

Describe all learned-invalid samples, oracle-valid/learned-invalid samples,
and scalar-valid/learned-invalid samples. For each cohort report count, failure
flags (empty/nonfinite, main-component fraction <0.95, radius outside [2.5,5.5],
disk IoU <0.85), overlapping flag rates, raw clipping fraction and seed counts.
Report per-seed validity and mean/population std for all methods. Flags overlap;
their percentages need not sum to 100%. Use a strict >50% pooled cohort rate
only to describe a dominant failure, not to claim causation.

Preserve E5's passing relative gate. If shape flags dominate, record shape
distortion as the remaining limitation; do not retune disks or use confirmation
for MNIST choices. Transition to separately preregistered MNIST teacher
calibration with independent guidance/evaluation classifiers and an independent
image-distribution quality proxy. Never treat classifier confidence as validity.

Outputs: ignored `reports/a4-e5-saved-validity.json`; small generated committed
`analysis/A4-e5-saved-validity/summary.md` and provenance. No SCC job needed.
Tests cover overlapping flags, empty cohorts, artifact rejection and report
reproduction failure. Accept when all saved seeds are accounted for and a
generated summary plus source hashes is committed; then merge before E6.
