# E15 — frozen E14 adapter mechanism diagnostic

Registered before implementation and any formal diagnostic run. User authorized the four proposed diagnostics with “do it”, then explicitly authorized necessary job submissions without waiting for approval and capped this desktop at five CPU cores. Verification/smoke remain sequential, two-core affinity and BLAS/OpenMP cap, torch inter-op1.

## Question, hypotheses and scope

Why does E14 lower response MSE yet worsen placement relative to scalar? Test descriptive hypotheses: (H1) correction magnitude/direction differs from the exact response; (H2) learned error versus scalar concentrates in the requested target-box region; (H3) removing or mismatching the nudge worsens predictions. These are mechanism diagnostics, not a new placement/quality pass and not causal proof of a training remedy. E14 stays negative. No retraining, new image generation, teacher/student/decoder/detector inference, downloads, evaluator/threshold/split changes, confirmation or test access.

## Frozen inputs

All64 E14 development rows in original order, three replicates (student9601/9613/9623, adapter9703/9713/9719, noise9203/9209/9221). Exactly the final epoch030 adapters (ResponseNet32channels/6blocks/115236params), existing cached E14 development pairs only: state674,first nudge,unguided/guided teacher449,response,student449. No training-pair arrays. E14 config, prompt manifest, aggregate/accounting and per-replicate report SHA chains authenticate inputs. Register a generated input manifest containing every required pair/checkpoint/metadata/scored/generated file SHA before submission; every loaded artifact must match. Read only trusted local checkpoints after digest+fingerprint checks. Original stores never receive writes.

## Conditions and measurements

Adapter eval mode,CPU FP32,torch inference_mode,deterministic algorithms; one example at a time to match E14 live inference. Baseline uses cached state and delta rounded FP16→FP32, matching E14 live adapter input. No parameter or strength fitting.

Conditions: normal nudge; zero nudge; cyclic next-row nudge within the same replicate, norm-matched to the original nudge (no self-pairs, fixed row order, no random search). If either norm is zero, define shuffled input zero and explicitly flag the degeneracy. Shuffling is a mismatched/OOD input check, not proof the model ignores or understands guidance. Also compute identity, frozen train-fitted scalar and exact-response baselines from arrays, with no model calls. No student images are regenerated for ablations; their placement effects remain unmeasured.

Per case: response MSE; L2 norm and ratio to target; cosine direction and projection gain; normalized residual; target-box-region and background MSE/relative error. Region is exact fractional overlap of the saved512px target rectangle with64×64 latent cells, shared across four channels; it is a spatial proxy, not segmentation or proof of where an object is generated. Zero norm/empty region ratios are null with explicit undefined counts, not zero. Baseline offset student449−teacher449 RMS/norm/cosine is descriptive. Report output-change norm for zero/shuffled versus normal, and their response-MSE penalties. Join saved learned/scalar IoU and center scores identically; correlate MSE gain and direction/strength with saved continuous IoU changes, with all cases retained.

Normal replay response MSE must match E14 saved per-image response MSE within atol1e-5+rtol1e-3 (CPU/device/library differences); report actual discrepancies. A mismatch fails that case and marks the experiment incomplete; do not loosen tolerances or change conditions after results. All input integrity failures stay visible. No selection by images, seed, case, epoch or threshold.

## Aggregation and interpretation fixed in advance

Per-replicate means/undefined denominators for every measurement, then mean±sample std across the three independent replicates. Counts pooled across192 cases are descriptive, not192 independent model fits. Report all three replicates and failures. No significance or dataset-generalization claim.

Signals (not success gates): consistent under-magnitude iff mean norm_ratio<1 AND mean projection_gain<1 in each replicate; direction deficit iff learned mean cosine<scalar mean cosine in each replicate; target-region deficit iff learned target-region MSE>scalar in each replicate (also report energy-normalized errors and background); nudge benefit iff zero-minus-normal and shuffled-minus-normal mean MSE are positive in all replicates. Otherwise report mixed/not-supported evidence without forcing a cause. Overall status complete only with192/192 valid cases and replay checks; original E14 gates unchanged. Observed associations cannot establish that more epochs, larger architecture or a different loss will fix placement.

## Resources, persistence and authorization

One CPU-only SCC job,2slots×8GiB=16GiB,2worker cores,30min walltime, no GPU (0 GPU-hours; ceiling1 CPU-core-hour). Existing cs599bg project, no_gpu=TRUE, prior A9 CPU submission pattern; begin/end/abort email dbeeby@bu.edu. Expected runtime generated from a tiny one-case real-adapter CPU smoke, with4× safety+120s startup; reject a budget above30min rather than silently extending resources. This desktop does not execute the full192-case formal diagnostic. User's latest explicit submission authorization overrides AGENTS.md's generic “have the user submit” limitation for this unit; record the discrepancy in UPDATES.md.

Output in separate ignored results/E15-response-mechanism-diagnostic. Atomic case JSON+NPZ with final hash commit pointer, fingerprint-bound resume. Persist predicted normal/zero/shuffled corrections for later diagnosis, small metrics/report manifests in git. No automated retry of integrity/config failures; resume complete cases only after validating all input and output hashes. A fresh scheduler attempt records a new job ID without rewriting earlier run history. No background log monitoring; status check at a bounded job/completion boundary only.

## Verification and deliverables

Register spec/input manifest; metric and shuffle edge cases, zero norms, fractional boxes, finite checks; parity/replay tolerance and method/source mismatch rejection; source hashes unchanged; atomic resume and mismatch rejection, corrupt-case isolation; a tiny CPU end-to-end fixture and one-case real replay smoke; lint/annotations and full offline suite sequentially on≤2cores. scripts/active/run_e15_scc.sh requests the exact CPU resources/email/offline env and commit checks. Record source commit/dirty state, resolved config, seeds, model/input/library hashes/versions, hardware,scheduler job ID,start/end/runtime and all errors. Update UPDATES.md and JOB_LOG.md on submission/completion. No automatic next experiment.
