# E17: frozen-student response geometry and loss conflict

REGISTERED before implementation/inference. User approved the theoretical study (“do it”). This bounded first unit diagnoses mechanisms; no conditioning model, new response training, teacher/student training, evaluator change or integration is authorized by this spec. E16 merged20a9099; E11/E14 negatives and exploratory E16 remain unchanged.

## Hypotheses and fixed sources

H_G: among scalar, E16 MSE-only and joint residuals, response errors propagated through the frozen TDM tail provide a more placement-relevant ranking than uniform endpoint MSE. H_C: the E16 weighted combined objective sometimes conflicts locally with its placement proxy, despite initial norm calibration. These are diagnostic hypotheses, not causal proofs.

Use all64 existing DEVELOPMENT rows per each of the three E14/E16 replicates, same prompts/boxes/noise and frozen E12 students9601/9613/9623. Use first16 TRAIN rows per replicate for loss conflict at E16 warm30 and joint64 snapshots. Pin E14 input manifest, E16 resolved fingerprints/checkpoints/score pointers before execution. No confirmation or official test archives. No cherry-picked rows, no new decoding/RGB images, no detector/CLIP/Inception execution. Saved independent scores only. Teacher/student/nudge policy/strengths and earlier code paths unchanged.

## Measurements

For correction r and exact response r*, define e=r-r*, F(r)=the existing frozen student449→224→clean continuation applied at its cached endpoint. Record input response MSE, ||F(r)-F(r*)||² means globally and weighted by the saved target rectangle's fractional64×64 cell overlaps, error amplification, and actual saved method IoU/detection/CLIP. Target-region latent error is a spatial PROXY, not an object geometry certificate. Reference r* is the exact TEACHER response, not a globally optimal student correction.

Use central directional secants D_h=[F(r*+h e)-F(r*-h e)]/(2h) for h=1/8 and1/16. Record Taylor residual ||F(r)-F(r*)-D_(1/16)||/max(||F(r)-F(r*)||,1e-12), and derivative consistency ||D_(1/8)-D_(1/16)||/max(||D_(1/16)||,1e-12). Mark reliable if consistency≤.25; retain all results/denominators and report unreliable separately. This is finite-difference evidence under FP16 rounding, not an exact Jacobian claim. No full Jacobian or unverified double backward is required.

For first16 training rows at warm30 and joint64, reuse E16 response/final-latent/attention losses and exact frozen train-calibrated weights. Compute all three gradients with respect to correction (FP16 path scaled128 then unscaled, as E16). Report pairwise cosines, norms, weighted combined gradient norm and directional derivative g_box dot (g_response+lambda_final*g_final+lambda_box*g_box). A negative dot means that infinitesimal gradient descent on the combination locally increases the box proxy; it does not establish the effect of AdamW or a finite training step. Zero norms are explicitly undefined. Log both snapshots, all rows and nonfinite failures.

## Predeclared summaries and decision

Per replicate and method: means/std of every metric; Spearman correlations between scalar-minus-method input MSE gain and method-minus-scalar saved continuous IoU, and the analogous target-region tail-error gain. Record lower-input-error yet worse-tail-error/worse-IoU counts. Primary diagnostic compares MSE-only versus scalar; joint comparison is secondary. Geometry-consistent descriptive flag iff correlations are defined and target-tail correlation is strictly larger in at least2/3 replicates AND at least90% of primary finite-difference probes per replicate are reliable. Gradient-conflict-consistent flag iff at joint64 a negative combined box derivative occurs in≥25% of defined training rows in at least2/3 replicates. Flags can coexist; otherwise inconclusive. No statistical significance, unique cause, impossibility, changed quality gate or confirmation claim. Empty/failed/undefined cases remain observable; incomplete counts prevent a supported outcome. No next training arm selected from category/threshold cherry-picking.

## Compute, persistence and gates

One CPU-only verification job2slots16GiB30min, then at mostONE GPU jobL40S48GB,omp8×8GiB=64GiB,2actualCPUworkers,45min: ceiling0.75GPUh. Begin/end/abort email dbeeby@bu.edu. Private relocated cache/offline env/no downloads/dependencies. Latest explicit submission authority persists. Desktop reads/helpers1core; focused tests/smoke sequential2cores with BLAS/OpenMP2 and torchinterop1; full suite in CPUbatch. No real model work on desktop.

GPU requires authenticated same-commit CPU verification before models. First two dev cases and two training conflict cases of replicate0 measure geometry/conflict throughput. Budget=startup+1.5*(192*geometry_case_seconds+96*conflict_case_seconds)+120s; require≤2100s before bulk. Pilot records are valid diagnostic cases and reused; no weights trained. Fail rather than silently reduce counts/precision/probes. Requested45min includes admission. Expected15–35min after GPUstart, to be replaced by measured projection.

Atomic per-case hash checkpoints keyed by phase/replicate/image/snapshot bind code/config/source hashes,hardware/library identity. Per-case failure records; fatal CUDA failures stop, all other cases retain error categorization. Softstop36min/scheduler notification at bounded case boundary. Resume only matching fingerprint and separately validated allocation/budget; no automatic retry/requeue. Source stores read-only, missing targets/checkpoints fail instead of generating replacements. Bulk runtime outputs stay ignored; commit only compact generated report/manifest/accounting.

## Verification

Analytic linear-tail fixture verifies directional derivative/error amplification; nonlinear-tail fixture detects Taylor residual; fractional mask fixture verifies partial cells and empty/outside boxes reject; conflict/alignment/zero-gradient cases; score-source/hash and resume mismatch/corruption rejection; deterministic complete tiny CPU pipeline and failure retention; aggregate Spearman/ties/undefined and decision counts. E1–E16 source paths unchanged. Lint/format/annotations/narrow tests then full offline suite; a fresh final branch review. RealGPUmemory/FP16 finite-difference reliability remain unverified until registered diagnostic job. Next work only after reporting this unit; conditioning/target redesign gets its own preregistration.
