# A9: expanded placement and feature-distribution scorecard

Status: registered before implementation or formal analysis. User requests FID
and KID together with placement rates at IoU≥0.50/0.30/0.20/0.15. This is a
post-hoc saved-development-output analysis, not a changed experiment gate.
CHORE1 completed first: CPU job8399826 passed277tests; main merge50af7eb,
handoff6b8ed09. No new generation, detector inference, training or downloads.

## Scope and immutable inputs

Cover both E11 and E12; user was offered scope clarification with both recommended
and no narrower instruction was received before registration. Preserve all
original reports and the official E11 IoU≥0.50 rule.

Use the exact64 development rows/file order from
`data/e11-pixart-prompts/development.jsonl`, authenticated against committed E11
prompt-manifest. Base noise seeds9203/9209/9221;192 requested images per method.
Report all ten methods separately:

- E11 unguided, scalar, learned response, five-nudge guided teacher (oracle),
  repaired run8213632, selected epoch30/models9403/9413/9419; saved root
  results/E11-pixart-window-response-policy-fix.
- E12 original-caption teacher, spatial-caption teacher, original-caption guided
  teacher, spatial-caption guided teacher; results/E12-pixart-student-baselines/teacher.
- E12 fresh TDM and GAD students, fixed final2000-attempt checkpoints; saved
  student-images/9601,9613,9623 paired by index with the three base noise seeds.

Use saved A8 detector records (run8326145) for the four E11 methods. E12 scores
already contain actual detector boxes/labels/confidences and max target IoU.
No identity/reference/demo samples are silently promoted to evaluation arms.
E12 independent-noise teacher reference is a technical distribution reference,
not an additional placement arm. No train/confirmation/test archive, checkpoints,
model weights, latent arrays or qualitative demo is loaded; only existing JSONs
and saved Inception .features.npz arrays (allow_pickle=False).

Authenticate E11 source commits via A8 inventory and its published SHA, A8
per-image result commits/fingerprint/input hashes, and E12 source commit pointers
via the published final-report full manifest/input hashes. Validate generated/
scored commit chains and feature hashes; match saved row,prompt,target,base seed,
model-seed mapping and paired noise. Use explicit old→new root mapping only for
reference lookup; never rewrite original provenance. Missing/corrupt inputs remain
observable; never invent boxes or silently shrink denominators.

## Placement, fixed before computation

Same correct-category detection confidence≥0.30 and original512px target for all
methods. Recompute geometry only from saved actual detector boxes, using frozen
clipping/IoU conventions. Independently report any eligible detection with
IoU≥0.50,≥0.30,≥0.20 and≥0.15, plus existing clipped-object-center placement and
mean maximum IoU as supporting diagnostics. No detector/model runs.

All64 requested rows remain in each seed denominator; invalid/failed items count
as placement failures. Rates must be monotone as IoU is relaxed. Saved0.50 labels
must match originals exactly;0.30/center/maxIoU must match saved A8/E12 scores.
Record every disagreement; no unexplained disagreement may be called complete.
Per-seed rates, Wilson95 intervals, pooled counts and mean±sample std(ddof1)
over all3seeds are reported; no independent-run/significance claim from duplicates.

## FID and KID: common reference and limitations

Use E12 original-caption independent-noise teacher reference features at the same
64rows/base seeds for EVERY method. That reference was fixed by E12 before this
analysis (base seed+1000000 under the frozen seed derivation). Require identical
Inception-v3 ImageNet avgpool2048 weights, preprocessing source hash and evaluator
versions across E11/E12 before comparing their saved features. If compatibility
cannot be authenticated, mark distances unavailable rather than rerun a model.

FID: reuse existing frozen FP64 empirical Gaussian Frechet implementation with
unbiased covariance and sample-sized low-rank SVD. KID: reuse frozen unbiased
polynomial-kernel MMD; negative finite unbiased estimates are valid. Both are
computed per seed from complete64×2048 feature matrices, then mean±sample std.
Also report common-reference KID excess relative to E12 original-caption teacher.
No feature/model extraction, bootstrap selection, feature normalization changes
or new dependency. Missing/nonfinite feature groups have unavailable distances
and explicit errors; do not filter to favorable images.

These are TEACHER-REFERENCE feature-distribution distances, not canonical
real-image/clean-FID, human realism ratings or individual-image quality scores.
The small64-image seed samples limit interpretation. Lower distances are closer
to the frozen teacher reference; placement and distribution quality must be
viewed together. Existing E11/E12 CLIP/KID quality gates and statuses are copied
unchanged and shown separately. No arbitrary new FID/KID pass threshold is chosen.

For E12, recomputed FID/KID must agree with published per-seed metrics using
abs/rel1e-12 float-roundoff tolerance. E11 has no original FID; new common-reference
KID is explicitly labeled separately from the frozen original E11 quality result.

## Decision and deliverables

Success means a complete, authenticated, generated scorecard with all methods,
all four IoU cutoffs, both distances, all seeds/uncertainty, and disclosed missing
or failed inputs. No retrospective E11 pass, checkpoint reselection, new
confirmation, guidance integration or winner claim. User manual review remains
necessary to decide any future metric-policy revision. New research gates require
separate preregistration.

Generate analysis report.md, compact summary.json and provenance manifest pointing
to original source/feature commits, exact analysis code/config, environment,
start/end and CPU job. Preserve old reports byte-for-byte. No image generation or
editing. Use separate ignored results/A9-pixart-placement-quality-scorecard root.

## Execution and verification budget

One CPU-only SCC allocation,projectcs599bg,2slots×8G=16GiB,1hceiling,noGPU,onecore
worker/BLAS/inter-op1,emailbegin/end/abort dbeeby@bu.edu. Expected10–15min after
queue including new full static/synthetic suite followed SEQUENTIALLY by analysis.
No expensive/model run authorized. Register code/spec before submission, initial
hold and exact Git-derived SHA audit before release, actualID/JOB_LOG recorded.
Per-method/seed atomic results permit validated source/config/input-bound reuse;
no automatic scheduler resubmission. Local fixtures are tiny/synthetic and
onecore only. Test threshold boundaries/denominators/monotonicity, Gaussian FID,
KID/concordance, missing groups, original preservation and no model constructors.
Merge only after the required supported suite and artifact verification pass.

## Execution amendment — 2026-11-02T23:00:46.439834+00:00

User explicitly authorizes execution on the current eight-core desktop, with
a four-core maximum, instead of waiting for the CPU batch queue. Job8403957
was canceled while queued and confirmed absent before desktop work. No results
or metric selection changed; none computed at this amendment.

Use the genuine parent desktop allocation8397728 on scc-ge4, projectcs599bg,
NSLOTS8. A separate explicit --desktop mode validates the allocation, clean
registered commit, affinity and numerical threads. Full static verification
runs first with a two-core affinity/BLAS cap and PyTorch inter-op1, followed
sequentially by saved-feature analysis with affinity/BLAS≤4 and inter-op1.
No overlapping test/analysis workers; helper commands one core. Record desktop
execution type, actual parent job, limits, runtime versions, start/end and
per-phase reports. Do not manufacture a new scheduler ID or overwrite batch
provenance. CPU-only, offline, no models or new image generation.

Expected5–15min; use immutable execution checkout and the same atomic groups
and input/code/runtime validation. The batch-only defaults remain strict.
Only invocation guards/provenance change; frozen metrics, all inputs, gates,
methods, rows and report interpretation remain unchanged.
