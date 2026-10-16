# A6: Saved E7 quality diagnosis

STATUS: completed

Registered before analysis. Hypothesis: E7's aggregate quality failure reflects
confidence rejection, pixel-membership rejection, or their intersection, with
potential class imbalance. Saved outputs cannot identify a causal capacity,
sampler or optimization defect.

Only read E7's report, run state and 18 existing development unit JSON/NPZ
files (RF/DDPM, epochs 20/50/100, seeds 131/137/139). Verify recorded hashes,
configs, sample IDs and saved quality/CSR flags before analysis. No data split,
model checkpoint, confirmation or test archive is opened; no model calls,
sampling, training, evaluator reruns or SCC jobs.

For each family/epoch report generation-seed mean/population std of confidence
pass, pixel membership, joint quality, precision and saved recall. Partition
finite outputs into confidence-only, membership-only, both-rejected and both-pass;
report nonfinite separately. Include per-seed records and pooled counts.
Report predicted-class histogram and quality conditioned on evaluator-predicted
class; also report target-conditioned quality, explicitly noting that unguided
targets are random labels, not true generated-digit annotations. Empty classes
get null rates, not zero. Do not interpret pooled precision/recall as recomputed
distribution metrics: recall is read from saved per-seed results.

For each family/epoch show first four passing and first four failing samples
ordered by seed then saved row, with IDs, predicted class and failing components;
missing categories are explicitly blank. These are diagnostic strata, not an
estimate of overall visual quality. White-background PNG at 300 dpi.

Success means complete, integrity-checked accounting for all units, class tables,
component/trend plots and six diagnostic grids. Preserve negative outcomes and
frozen gates. Conclude which hypotheses are compatible with the evidence, and
which require new controlled experiments. No thresholds change. Small generated
summary/JSON/PNGs and source manifest are versioned under this analysis unit.
CPU-only file aggregation/plotting, expected under two minutes; no SCC request.
