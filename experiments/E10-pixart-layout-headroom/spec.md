# E10: PixArt teacher layout-control headroom

**STATUS: REGISTERED — user approved with four strengths and CSR floor0.30. Implementation/testing authorized; STOP before SCC submission.**

Branch: `E10-pixart-layout-headroom`, from completed M2 main `54b32c8` (merge `587706b`). User approved all gates/time/calibration/selection/outcome rules, changing strengths to0.01/0.03/0.10/0.30 and absolute CSR floor to0.30. This registration precedes implementation. The [agent task's approval rule](https://github.com/debesh-biswas/Guidance-Responsive-Macro-Step-Distillation/blob/54b32c8/agent-prompt-housekeeping-and-pixart.md#L303) is satisfied; its submission STOP remains in force.

## 1. Question, hypothesis and scope

Can one latent intervention at a teacher-only hidden time improve the placement of a named object into its target box, without unacceptable loss of image quality? A positive result establishes useful teacher control worth distilling. It does not establish response learning, student controllability or an inference speedup.

Primary hypothesis: at least one of sixteen single-intervention settings passes the prospective control/quality gates on selection and fresh confirmation. Compare sixteen five-intervention full-interval windows and an unguided teacher as controls. The window distinguishes single-intervention failure from a need for repeated guidance; it is a fallback result, not evidence for the single-intervention premise. No student or response model is trained or evaluated in E10. M2's tiny TDM checkpoint is not a baseline-quality model.

The intervention is an adaptation of backward cross-attention guidance, inspired by [Chen, Laina and Vedaldi, WACV2024](https://openaccess.thecvf.com/content/WACV2024/html/Chen_Training-Free_Layout_Control_With_Cross-Attention_Guidance_WACV_2024_paper.html) and [Xie et al., BoxDiff, ICCV2023](https://openaccess.thecvf.com/content/ICCV2023/html/Xie_BoxDiff_Text-to-Image_Synthesis_with_Training-Free_Box-Constrained_Diffusion_ICCV_2023_paper.html). We use our explicitly defined outside-mass objective, rather than claim reproduction of either paper's full recipe or BoxDiff's multiple constraint terms.

## 2. Fixed teacher, trajectory and precision

- Teacher: `PixArt-alpha/PixArt-XL-2-512x512`, revision `50f702106901db6d0f8b67eb88e814c56ded2692`, original transformer/full VAE,512px RGB. Reuse M2's pinned tokenizer/T5 encoder; freeze every parameter. Precompute text embeddings then release T5 from GPU. No optimizer or EMA.
- Reuse `.venv-t2i` and M2's pinned external GAD source `f49dfd7f33eec1cbe107fa3e4929ca323632471c` / training-script SHA `e732f234d1602279c1f436d96fa0e3778611aef539833ff81b5534bf968b20d0`. No third-party source copied into src.
- Deterministic upstream `generate_new` predicted-clean/epsilon re-noising, total_steps900,20 teacher steps, CFG4.5, batch1. Shared exact initial noise for each arm. No new independent randomness in continuation. Match M2's full VAE scaling/rounding/clamping for PNG evaluation.
- Teacher FP16; attention probabilities, energy reductions, gradient norm and update arithmetic FP32; cast updated latent back to teacher dtype. No gradient through earlier sampling steps, no parameter gradients, no loss scaler or optimizer. Compute a local gradient only through the conditional teacher evaluation at the intervention state.
- This is the **900-axis upstream path**, not the default1000-axis DPM model-card sampler. Changing the sampler requires a new specification revision before any results. Retain warn-only deterministic settings and report any kernel nondeterminism.

M2 generated the exact [schedule](../M2-pixart-gad-setup/timesteps.json):

| Interval | Student boundaries | Hidden teacher times | Proposed single time |
|---|---|---|---|
|0|899 →674|854,809,764,719|809|
|1|674 →449|629,584,539,494|584|
|2|449 →224|404,359,314,269|359|
|3|224 →virtual clean endpoint-1|179,134,89,44|134|

Use the hidden time nearest each interval midpoint, choosing the earlier/noisier time on an exact tie. This fixes four representative times before results; the remaining twelve hidden times are covered by window controls, not an exhaustive single-time search. Report this limitation. Apply each intervention **before** the ordinary denoising evaluation at that time; recompute the conditional/unconditional prediction after changing the latent. Never reuse the pre-update prediction as the guided continuation.

## 3. Data, splits, targets and seeds

Use only M2's frozen annotation-derived prompt files. Verify [manifest](../M2-pixart-gad-setup/prompt-manifest.json) and selected-file SHA `b3af36fe446db8f0a7e655eb259e3f8dbe48613f5ead6522891fa6264ab5bea0`. No COCO images, official test data, disk/MNIST archives or training prompt optimization.

Positions are zero-based within the frozen files, with no reordering or substitutions:

| Phase | Prompt rows | Images per seed/arm | Main generation seeds |
|---|---|---:|---|
|Unguided calibration|selection0–31|32|5161,5167,5171|
|Selection grid|selection32–95|64|5161,5167,5171|
|Confirmation, only after selection passes and approval to open|confirmation0–127|128|8111,8117,8123|

Each phase additionally draws an unguided reference using its listed seeds plus1,000,000. These references use the same prompts with independent noise. Calibration therefore creates192 teacher images; grid unguided is one of its33 arms; selection reference adds192 images. The remaining selection/confirmation rows stay unused. M2's displayed selection0–7 images are not scored as E10 results; calibration regenerates them with E10 noise.

Targets are the existing `category_id` and `box_xyxy_512` in each prompt record, never boxes predicted by the guidance signal. Preserve the single-instance, exact phrase matching, area[.05,.50], NFKC/whitespace and512px rescaling policy from M2. Do not adjust boxes after seeing generated images.

For each prompt row and base seed, derive a CUDA noise seed from the first eight bytes of SHA256(`E10|phase|base_seed|image_id|caption_id`), big-endian, modulo2^63. Record the resolved integers and initial-noise hash. References substitute the offset base seed. No Python hash or global dataloader RNG. Row IDs and all seed derivations are frozen before generation. Confirmation contents are not read by draft/implementation smoke/calibration/selection. Existing manifest hashes may be read without opening that file.

## 4. Attention, token handling and guidance update

Use conditional cross-attention only: `transformer_blocks[0..27].attn2`, all16 heads, all28 blocks, equal head/block weighting. At512px with64×64 latents and patch_size2, queries form a32×32 spatial grid. Do not use self-attention, unconditional attention, detector gradients or CLIP gradients. Assert architecture/counts/grid; mismatch stops before the grid rather than silently changing layers.

Use `T5TokenizerFast` converted from the same frozen SentencePiece tokenizer with legacy behavior. Require its input IDs/attention mask to match M2's slow T5 tokenizer exactly with max_length120, truncation and max-length padding. Offsets select every subword overlapping the first exact whole-token category phrase in the normalized caption; exclude special/padding tokens. Keep multiword categories intact. If any token is truncated, offset mapping fails or IDs disagree, record the row as token-invalid, apply no intervention, retain its denominator and assign control failure for guided arms. Never select replacement prompts. Report token-invalid fractions by class.

For block l/head h, masked text softmax attention is A[l,h,q,j]. For target tokens J, let

```
M[q] = mean over blocks and heads of sum(j in J) A[l,h,q,j]
w[q] = area(cell[q] intersect target_box) / area(cell[q])
r = sum_q w[q]*M[q] / (sum_q M[q] + 1e-8)
E = 1 - r
```

Rasterize fractional cell overlap in512px coordinates; do not round the box to a single cell. Attention softmax includes all unmasked text tokens; padding must be excluded before softmax. Uniform attention is not success, and attention-in-box is only a diagnostic.

At each selected time use one descent update, with no inner optimization or line search:

```
g = grad_x E(x, time, prompt, target_box)
rms(v) = sqrt(mean(v**2)) over the sample's latent coordinates
scale = stopgrad(max(rms(x), 1e-3))
x_new = x - eta_local * scale * g / (rms(g) + 1e-8)
```

If g is nonfinite, record algorithm failure; do not proceed with a corrupted latent. If rms(g)<=1e-12, use a no-op and record zero gradient. Do not replace with a different energy. The rule controls update size relative to state RMS; it does not import disk strengths. Record actual update RMS, endpoint change and attention fraction before/after the step (reuse the normal post-update conditional evaluation for the after diagnostic). No thresholded attention score can enter the primary gate.

## 5. Fixed candidate grid and controls

Registered strengths eta: **0.01,0.03,0.10,0.30**.

- **Single:** four representative hidden times ×four strengths =16 settings; eta_local=eta.
- **Full interval window:** four intervals ×four strengths =16 settings. Apply at the start boundary plus all four hidden teacher times in that interval (five evaluations, excluding the next interval boundary), eta_local=eta/5 each. This matches nominal cumulative strength, not exact total displacement; report actual cumulative RMS. Only this control includes the interval-start student boundary; single arms remain strictly hidden-time interventions.
- **Unguided:** one arm, shared across all comparisons. Total33 grid arms per seed.

No expanding times/strengths/layers/prompts after seeing results. Report all settings, not only the winner. “Full guidance” below means all five teacher evaluation times of one interval (e.g.899,854,809,764,719); it does not mean all20 trajectory times. This operational definition must appear in reports.

## 6. External control evaluator and label mapping

Use `PekingU/rtdetr_r50vd` revision `df939e661d8c52e80608d1ec566561aabd25a4e7`, Apache2 model card/source, via already pinned Transformers. Freeze model/processor JSONs and actual file hashes before model execution. Model eval FP32, no test-time augmentation for primary scores. Use its pinned processor defaults and convert detections back to original512×512 coordinates. Postprocess threshold0.30, no extra NMS, no top-detection reranking by target position.

Map target COCO category IDs to the model's contiguous zero-based80-label order using [detector-label-map.json](detector-label-map.json), verified against the pinned config. Alias differences (motorcycle/motorbike, airplane/aeroplane, couch/sofa, potted plant/pottedplant, dining table/diningtable, tv/tvmonitor) are explicit metadata, not fuzzy matching. Validate all80 mappings before inference.

For an image, **CSR=1** iff at least one detection of the target category has score>=0.30 and box IoU>=0.50 with the frozen target box; otherwise0. Compute IoU on clipped positive-area xyxy boxes, no epsilon in a nonzero union; degenerate boxes fail. Multiple detections are retained, with success defined by any matching box; also report target detection count as a diagnostic. This evaluator is independent of PixArt attention, but is an imperfect pretrained proxy, not ground-truth human validity.

The detector card describes COCO train/val evaluation. These prompt/box lists do not claim dataset-unseen detector generalization. E10's causal comparison is paired guidance under a fixed evaluator on newly generated images.

## 7. Quality, uncertainty and why these metrics

- **CLIP alignment:** `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; pinned CLIPProcessor, RGB input, text truncated at77 tokens. Use cosine of L2-normalized image/text features, no softmax or learned logit temperature. Report mean cosine and ratio to paired unguided. This is a defined alignment score, not an assertion that CLIP proves perceptual validity or an unqualified reproduction of another CLIPScore implementation.
- **Quality/diversity distribution diagnostic and gate:** polynomial-kernel unbiased MMD (“torchvision-feature KID”) against independent-noise unguided teacher samples with identical prompts. Features are2048-dimensional `avgpool` outputs of torchvision0.23.0 InceptionV3, `IMAGENET1K_V1`, eval FP32, official resize342/center-crop299/normalization and default pretrained transform_input. Extract before dropout/fc. Freeze URL `https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth`, enforce its hash prefix, record full SHA on approved download. This feature extractor differs from common TensorFlow/torch-fidelity FID/KID checkpoints; no cross-paper absolute-score comparison.
- Kernel k(a,b)=(a·b/2048+1)^3; compute float64 full-set U-statistic: exclude within-set diagonal, denominators n(n-1),m(m-1), cross term2/(nm). Do not clip negative unbiased estimates. Compute each generation seed separately; no class filtering or per-method sample exclusion.
- Prefer this KID estimator to plug-in FID at n64/128: the covariance-based FID estimate is unreliable at such small sample counts, and KID avoids requiring a30K-image reference. Feature/domain and finite-sample limitations remain; CLIP alone ignores distribution collapse, attention alone can be optimized without genuine placement.
- Primary: CSR and paired gain. Supporting, pre-registered: CLIP, KID, detector confidence/count, attention-in-box, token/zero-gradient/nonfinite failures, latency, transformer forward/backward counts, peak memory and displacement RMS. No additional evaluator is introduced after seeing failures.
- For every metric report each seed, arithmetic mean and **sample std ddof=1** across the three seeds; sample std is null/unavailable for fewer than two seeds, never silently0. Also report paired success transitions and per-seed CSR Wilson95% intervals as descriptive uncertainty. Gates are prospective engineering rules, not significance tests.

## 8. Unguided calibration before any guidance grid

No detector noise or quality-null measurements exist yet; the values below are not claimed measured. Approval fixes the procedure/formulas before model calls. Use calibration prompts0–31 and their192 unguided main/reference images only, independent of selection prompts32–95. Persist calibration.json with all model/input/config hashes **before** running guided arms.

1. Evaluate primary CSR on each main image, then after deterministic horizontal reflection with the target box reflected identically, and JPEG quality95 RGB recompression at unchanged512px size. Let e be the maximum, over these two transforms, of the mean absolute binary CSR change across all96 main images. This measures evaluator **stability**, not semantic accuracy. If e>0.10, stop with `evaluator_unstable`; do not interpret it as failed controllability or tune detector thresholds.
2. Set required control gain G=max(0.10,2e), with the formula frozen. It demands at least ten percentage points and exceeds twice measured instability. Do not lower G after the guidance grid.
3. For quality-null calibration, pool the64 unguided Inception features per calibration seed (main32+reference32). Use NumPy default_rng seed6211 for1000 bootstrap replicates. For each replicate/seed independently draw three64-feature sets with replacement from that pool, U0,U1,R; compute d=KID(U1,R)-KID(U0,R). Take the arithmetic mean d across the three seeds. Let s_null be the **sample std** of these1000 mean differences. Set quality allowance Q=3*s_null; save all replicates. The same fixed allowance applies to selection and larger confirmation (not a formal confidence bound).
4. Fail calibration on nonfinite metrics, zero/negative unguided mean CLIP, incompatible processor/label configurations or missing files. No reseeding, replacement prompts or guided data may influence calibration. Record `calibration_incomplete`/`evaluator_unstable` separately from the three scientific outcome categories.

The detector's semantic error rate remains unmeasured. The e-calibration does not justify treating detector CSR as human-ground-truth success.

## 9. Registered pass rule and immutable selection

**USER APPROVED:** registered gates, inclusive at exact boundaries:

| Gate | Proposal |
|---|---|
|Detector confidence / target-box IoU|>=0.30 / >=0.50|
|Absolute mean CSR|>=0.30|
|Paired mean CSR gain over unguided|>=G=max(0.10,2e)|
|Mean CLIP cosine / unguided mean cosine|>=0.95|
|Mean KID(arm,reference) − mean KID(unguided,reference)|<=Q=3*s_null|
|Calibration detector instability|e<=0.10|

These follow E4's logic of useful absolute control plus a quality margin, not its numerical disk gates or population std. The30% floor is the user-approved practical bar for a difficult real-image task, not a literature-derived universal constant. Calibration formulas account for measured stability/null variation without observing guided success. Thresholds must not be selected from E10 guided or confirmation results.

Select only settings passing **all** gates and finite/complete outputs. Prefer the single family if any single passes; otherwise consider window settings. Within that family choose highest mean CSR, ties within1e-12 broken by higher CLIP ratio, lower KID excess, fewer backward calls, lower measured end-to-end latency, smaller eta, then lower interval index. Freeze an immutable selection.json with full grid/config/model/data/source hashes, calibration thresholds and selected arm before confirmation. If none passes, record `no_useful_control` on development only and never open confirmation.

## 10. Confirmation and fixed outcomes

After a complete passing selection and **explicit approval to open confirmation**, open only frozen confirmation rows0–127 once. Evaluate just selected setting, paired unguided and independent-noise teacher reference over the three new seeds. Reuse calibration G/Q unchanged; never reselect or fall back to another arm using confirmation. Successful opening is logged by file SHA, authorizing message/run ID and UTC time. Official test sets remain untouched forever for this unit.

- `hidden_intervention_viable`: selected single passes all confirmation gates. Next unit is oracle-state response; no inference-time approximation yet.
- `full_guidance_only`: no single passed development; selected five-time full-interval window passes confirmation. This is negative for the single-intervention premise. Stop response work and write the decision/novelty review.
- `no_useful_control`: no development arm passes, or the selected arm fails confirmation (explicit reason `confirmation_failed`). A confirmation failure does not prove every unconfirmed arm ineffective. Stop response work and write a bounded guidance/novelty decision record.

Infrastructure/calibration failure or incomplete grids yield no scientific outcome and cannot trigger selection. Single-pass results never license claims about GAD+naive or a response model; those comparisons belong to later units.

## 11. Budget, recovery and verification required after approval

[budget.json](budget.json) is generated from the fixed candidate/sample counts and M2's [planning.json](../M2-pixart-gad-setup/planning.json), including maximum confirmation. It is an estimate, not measured E10 throughput. It excludes formal restarts and evaluator calibration failures. The maximum7872 trajectories include independent references; the maximum20352 guidance backward calls assumes a selected window. The budget applies M2's measured teacher mean, assumes an additional three forward-equivalents per intervention (one conditional forward plus backward≈two forwards), then a factor-two margin for attention capture, evaluation, loading and storage. See the generated artifact for exact arithmetic; expected total is roughly eight A100-class GPU-hours. Gradient/evaluator overhead and slower48GB-card throughput are unmeasured.

Registered batch request: one GPU>=48GB, eight allocated cores,64GB host memory,12h walltime, begin/end/abort email to dbeeby@bu.edu. No submission now. Use offline pinned caches after approved weight preparation; do not install dependencies inside jobs. No new Python dependency is presently proposed: Transformers/torchvision/Pillow/NumPy are already installed, but evaluator compatibility must be verified before submission. A dependency addition still requires permission.

Persist each completed image and per-image JSON atomically with seed/initial-noise/config/source/model/split hashes; use atomic pointers/manifests and checksums to skip only validated completed units. This bounds replay to one trajectory and supports12h interruption without changing the experiment. Persist errors/OOM attempts; bounded retries only for transient infrastructure errors, never deterministic validation failures. Do not silently reduce N, precision, layers or strengths to fit memory. Record Git clean state, hardware/driver/software, scheduler ID/resources/modules and UTC times; update JOB_LOG submit/start/end/GPU/runtime. No background log monitoring.

Implementation must pass offline tests for fractional box rasterization/rescaling, category/token offsets/truncation and exact label mapping, energy/gradient direction on synthetic attention, normalization/zero-gradient/nonfinite cases, unbiased KID and ddof1, threshold inclusivity/tie/outcome logic, gate-before-confirmation enforcement, failed-image denominators, atomic cache recovery/mismatch/corruption, and a tiny stub end-to-end run. Zero-strength must bypass intervention machinery: exact equality on CPU stubs; real GPU paired check records max error with proposed atol1e-4/rtol1e-3 for nondeterministic FP16, without changing default unguided attention processing. No detector-guidance leakage. Run full supported suite, Ruff/static checks and CPU bootstrap sequentially under the two-core guard (desktop ceiling five); prepare the SCC script and STOP before submission.

## 12. Provenance, limitations and approval boundary

See [sources.md](sources.md) for primary references, immutable evaluator revisions, licences and unresolved conversion/hash checks. The detector/CLIP/Inception weights have not been downloaded; no E10 model call or dependency install has happened. The detector config alone was read to freeze label names; annotation metadata was used for COCO categories, never confirmation contents or images.

M2 generated a credible pipeline and timing baseline but not a scientific quality verdict. The novelty distinction remains unresolved against GAD/FMRG. Even a passing E10 gate only establishes this teacher/guidance policy on this box distribution. The small grid may miss other useful times/strengths. A failing gate motivates the predeclared decision branch, not extra teacher epochs or an expanded grid under the same ID.

**STOP before SCC submission:** implementation and tiny offline verification are authorized. Present the exact qsub command and runtime estimate after verification. No formal model run, confirmation access, dependency addition or SCC submission is authorized by this registration.
