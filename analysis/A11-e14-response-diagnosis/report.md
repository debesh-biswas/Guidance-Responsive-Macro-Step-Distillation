# A11: Why E14 predicts response better but places objects worse

Saved-only development diagnosis. Three independent model/adapter replicates, the same 64 prompts per replicate. Pooled counts describe 192 paired cases; they are not 192 independent training runs. Original E14 remains **negative**. No model inference, array/checkpoint loading, new images, confirmation/test access or threshold changes.

## Which teacher is shown?

Both A10 rows share the SAME frozen PixArt-XL-2-512 teacher (revision50f702106901db6d0f8b67eb88e814c56ded2692). Its 20-step unguided and five-nudge outputs are repeated references. The rightmost images differ: independently trained fresh E12 GAD student plus direct nudge versus fresh E12 TDM student plus our response adapter. Both students were initialized from that teacher and trained for 2,000 attempted updates; only the adapter trains in E14. GAD here is our controlled box-nudge variant, not the published initial-noise layout benchmark.

## All methods, generated from saved aggregate

|Method|IoU≥.50|IoU≥.30|IoU≥.20|IoU≥.15|Center|Response MSE|FID vs teacher reference|KID excess|s/image|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|tdm_plain|0.1667 ± 0.0325|0.5156 ± 0.0156|0.6562 ± 0.0312|0.7344 ± 0.0413|0.6458 ± 0.0393|0.0959 ± 0.0028|138.5764 ± 1.6003|0.0025 ± 0.0004|0.1317 ± 0.0098|
|tdm_identity|0.2188 ± 0.0312|0.5625 ± 0.0156|0.6875 ± 0.0156|0.7917 ± 0.0239|0.6719 ± 0.0271|0.0784 ± 0.0021|139.1200 ± 3.6437|0.0023 ± 0.0006|0.2419 ± 0.0184|
|tdm_scalar|0.3229 ± 0.0631|0.6562 ± 0.0000|0.7917 ± 0.0239|0.8333 ± 0.0361|0.7292 ± 0.0090|0.0646 ± 0.0010|149.0840 ± 7.4039|0.0035 ± 0.0010|0.2369 ± 0.0097|
|tdm_learned|0.2656 ± 0.0469|0.5885 ± 0.0180|0.7448 ± 0.0180|0.7917 ± 0.0090|0.6875 ± 0.0000|0.0596 ± 0.0011|142.2154 ± 6.0962|0.0029 ± 0.0005|0.2377 ± 0.0084|
|tdm_transport_oracle|0.6458 ± 0.0180|0.8594 ± 0.0156|0.8958 ± 0.0239|0.9167 ± 0.0180|0.8542 ± 0.0502|0.0000 ± 0.0000|161.4344 ± 8.4072|0.0050 ± 0.0007|0.2370 ± 0.0098|
|gad_box_nudge|0.3229 ± 0.0393|0.7135 ± 0.0239|0.8229 ± 0.0451|0.8594 ± 0.0413|0.7708 ± 0.0549|—|144.3416 ± 4.6093|0.0034 ± 0.0017|0.2371 ± 0.0082|

Mean±sample std over three replicates. Oracle time excludes required teacher rollouts and is not a deployable cost. FID uses 64 generated images per replicate against independent-noise teacher features, not real COCO images; it is descriptive and insufficient to establish realism. Frozen CLIP/KID gates pass; this does not establish acceptable appearance for every image. The reference is unguided: feature distances can reflect intended layout/content changes as well as defects. The oracle has the strongest student placement yet the highest FID here; this does not identify whether the distance comes from valid control or degraded realism. Human quality ratings remain necessary for that distinction. Lower cutoffs and center were already registered, not selected after inspecting examples.

## Teacher references

|Arm|IoU≥.50|IoU≥.30|Center|
|---|---:|---:|---:|
|original|0.1875 ± 0.0469|0.5156 ± 0.0541|0.6406 ± 0.0469|
|original_guided|0.6615 ± 0.0239|0.8750 ± 0.0271|0.8698 ± 0.0325|

## Training curves and paired response/placement

|Replicate|Scalar α|Online train MSE epoch1→30|Dev MSE epoch1→30|Dev MSE gain20→30|Final dev−online train|
|---|---:|---:|---:|---:|---:|
|1|2.9457|0.09109→0.05941|0.08976→0.05989|2.62%|0.00048|
|2|2.9185|0.09236→0.05951|0.08424→0.05833|1.54%|-0.00118|
|3|3.0283|0.09299→0.05928|0.08735→0.06044|4.19%|0.00115|

|Replicate|Lower learned MSE /64|Lower MSE AND worse IoU|Mean learned−scalar IoU|Correlation(MSE gain,IoU change)|
|---|---:|---:|---:|---:|
|1|45|29|-0.05104|0.1138|
|2|45|23|-0.02385|0.0876|
|3|45|31|-0.03261|-0.0270|

|Replicate|Criterion|Learned-only PASS|Scalar-only PASS|Both PASS|Neither PASS|
|---|---|---:|---:|---:|---:|
|1|iou_0.50|0|5|20|39|
|1|iou_0.30|2|7|35|20|
|1|iou_0.20|2|5|47|10|
|1|iou_0.15|1|6|50|7|
|1|center|2|5|42|15|
|2|iou_0.50|4|7|10|43|
|2|iou_0.30|1|6|36|21|
|2|iou_0.20|2|6|45|11|
|2|iou_0.15|3|5|47|9|
|2|center|3|6|41|14|
|3|iou_0.50|2|5|15|42|
|3|iou_0.30|3|6|36|19|
|3|iou_0.20|2|4|45|13|
|3|iou_0.15|2|3|49|10|
|3|center|2|4|42|16|

## Detection versus overlap failures (all 192 cases)

|Method|Fail IoU.50|No qualified target detection|Qualified target but IoU too low|Mean continuous IoU|
|---|---:|---:|---:|---:|
|tdm_plain|160|12|148|0.3024|
|tdm_identity|150|11|139|0.3265|
|tdm_scalar|130|12|118|0.3825|
|tdm_learned|141|13|128|0.3467|
|tdm_transport_oracle|68|9|59|0.5610|
|gad_box_nudge|130|8|122|0.3987|
|original|156|10|146|0.2979|
|original_guided|65|6|59|0.5846|

## Target-size and runtime checks

|Target box area|Cases (64 prompts ×3)|Scalar IoU.50 hits|Learned hits|Oracle hits|
|---|---:|---:|---:|---:|
|under10percent|57|9|3|17|
|10to30percent|93|35|33|73|
|atleast30percent|42|18|15|34|

Learned method mean time: 237.74 ms/image; teacher first nudge 109.57 ms; adapter 1.16 ms. Nudge accounts for 46.1% of observed total. This is measured overhead, not a speed claim.

Live versus cached TDM state max absolute error: 0.0000000; first-nudge max absolute difference: 0.0002441. The cached pair keeps a float difference while the live path rounds its difference to FP16. This observed discrepancy is not evidence that it causes the placement gap; a new controlled check would be needed.


A qualified target is the saved correct detector category with confidence≥.30. A missed detection can reflect generation or detector limitations; it does not prove the object is absent. Full category and target-size breakdowns, epoch histories, state/nudge checks and runtime component means are in diagnosis.json. The bins were declared in A11 before this analysis, not in the E14 run protocol. They are descriptive, not subgroup selection rules.

## Interpretation grounded in code

1. The target is guided_teacher449(s674)−unguided_teacher449(s674). Training optimizes uniform latent MSE only. The deployment adds the prediction to student449(s674) and finishes with the student. The exact-response oracle succeeds substantially better, so transport is possible, but a lower average tensor error need not preserve the placement-relevant directions after the nonlinear remaining steps. This objective/outcome mismatch is observed; its internal cause is unproven.

2. Even the oracle endpoint equals guided_teacher449 + (student449−unguided_teacher449). It is not exactly the teacher guided endpoint. This baseline offset is a mechanistic risk, not established as the dominant failure; the strong oracle limits that explanation.

3. ResponseNet has 115,236 parameters, a 32-channel convolutional trunk with 6 residual blocks, no spatial attention/downsampling, and no explicit prompt, category, box mask or endpoint input. Its 14 stride-1 3×3 convolutions have a nominal 29×29 convolutional receptive field on a 64×64 latent; GroupNorm does share global statistics, so this is not a strict 29×29 dependency bound. A five-step feedback policy depends on prompt/target and changing future states. Whether [state,first nudge] contains sufficient information is untested. More capacity alone cannot guarantee recovery of missing conditioning.

4. The adapter is trained on 512 fixed pairs per replicate, one noise per prompt. Extra epochs reuse those pairs. The training curves quantify optimization progress. Training MSE is the average collected during optimizer updates across each epoch; development MSE is evaluated afterward on the final epoch checkpoint. Their subtraction is not a same-checkpoint generalization gap and does not establish overfitting or underfitting. Neither curve proves that more epochs will improve placement. There is no saved per-epoch placement curve.

5. The learned branch predicts the full response from a zero-initialized output; scalar is separately fitted. There is no scalar-residual skip connection. A train-fitted scalar plus a zero-initialized residual is a clean small follow-up, but it does not mathematically guarantee placement retention.

6. Same-TDM learned versus scalar is the strongest current controlled comparison. GAD+nudge versus TDM+adapter also changes the backbone training and nudge insertion, so E14 cannot isolate those effects. Direct-nudge TDM and plain GAD were explicitly deferred. GAD+nudge uses a live teacher gradient, as do our nonplain methods; no teacher-free inference or matched-cost superiority is established.

## Ordered recommendations; no new experiment run

1. Preserve the negative result and frozen thresholds. Use the all-case gallery for a blinded human placement/realism rubric, alongside continuous IoU and center, rather than choosing thresholds from attractive examples. Teacher-reference FID/KID remain population descriptors, not per-image quality tests.

2. First register a bounded saved-array diagnostic: correction norm/direction versus oracle, projection along the target response, object-region versus background residual, and student449−teacher449 base offset. E14 did not persist live predicted correction arrays, so some require adapter inference on cached states; label that as a new bounded evaluation and budget it separately. Do not claim saved-only access can reconstruct them.

3. If the diagnosis supports response shrinkage/misdirection, test scalar+learned residual against the current full-response adapter under identical data, architecture and compute. Separately ablate prompt/box conditioning or a multiscale trunk to test missing context/global geometry. Do not change all of them together.

4. If better response MSE still fails to improve placement, pre-register a deployment-aware loss through the frozen student continuation (with a differentiable layout/semantic surrogate and latent/quality regularization). This costs more and can overfit the guidance proxy; frozen detector/human checks must stay independent. It must be compared against the same-TDM scalar baseline.

5. Add direct-nudge TDM and plain GAD under the same prompts/boxes/noise before attributing a GAD-versus-ours effect. Select only on allowed development data; any later confirmation needs separate authorization. Do not launch larger student training, an epoch sweep or adapter-strength sweep merely because the final gate failed.

## References and limitations

- E14 spec/config and committed final-report aggregate/accounting; E12 spec establishes common frozen teacher and fresh independent students. Source JSON hashes accompany this report.
- Code: response/model.py, response/protocol.py, student_response/core.py, backend.py and formal.py. No code bug causing the placement gap has been established. Live state and first-nudge numerical checks are descriptive in diagnosis.json.
- GAD primary paper: https://arxiv.org/html/2606.01651 (§4 sensitivity matching, §5.3 initial-noise layout control); official code https://github.com/Hannah1102/GAD. Our direct teacher-nudge comparison is a different protocol.
- Only three model replicates and 64 development prompts; no confirmation opened. No claim of statistical significance, dataset generality, acceptable human realism, novelty, publication readiness or speed superiority.
