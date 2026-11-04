# E16 — outcome-trained scalar-residual response

STATUS: REGISTERED before implementation or GPU execution. User approved the proposed scalar-plus-learned residual with a final-placement signal ("ok do it"). Earlier explicit authority to submit needed jobs without waiting persists; desktop≤5CPU,verification/smoke sequential≤2cores. No teacher/student retraining. Decision0005 authorizes this bounded exploratory extension; E11/E14 remain negative and no confirmation/test is opened.

## Hypothesis and frozen controls

H: a scalar-anchored response adapter trained with a differentiable placement signal through the remaining frozen student steps improves final IoU≥.50 placement over both scalar and an otherwise matched MSE-only residual, while retaining the frozen caption-alignment and teacher-relative KID gates.

One frozen PixArt-XL-2-512 teacher revision50f702106901db6d0f8b67eb88e814c56ded2692; E12 final2000-iteration TDM students seeds9601/9613/9623; frozen E10/E12 independent detector,CLIP,Inception/quality protocol and label map. Existing E14 per-replicate512 training/64 development cached pairs,rows,seeds and hashes; no new teacher trajectories or prompt/split selection. Train E14 rows512:1024,dev1216:1280; same original prompts/boxes and cached development noise9203/9209/9221. Three adapter seeds9803/9811/9829. Pin generated training/dev pair manifests,checkpoint/model/config/version hashes before formal execution. E15 input-manifest anchors dev sources; E14 fingerprints plus E13 prompt manifest authenticate training sources. E1–E15 paths and original outputs remain unchanged.

## Model and arms

R has the unchanged ResponseNet32channels/6blocks/115236trainable parameters. New wrapper predicts full correction alpha*delta+R([s674,delta]); alpha is each replicate's already train-fitted E14 scalar,never fit on dev. R output is zero-initialized,exactly reproducing scalar before training. Input delta follows E14 liveFP16→FP32 rounding. No new prompt/box input,capacity or first-nudge strength change. All base teacher/student/VAE weights remain eval/frozen/no gradients.

Warm-start one residual per seed for30 fixed epochs on512 cached pairs,AdamW2e-4,wd.01,batch32,clip1,MSE(full correction,r*),same fixed E14-style seeded epoch permutation. No checkpoint selection: exact epoch30. Clone the SAME warm model/optimizer/RNG state into two arms for exactly one additional epoch with microbatch1,accumulation8 (64 attempted optimizer steps),same data order,LR and clipping:
- residual_mse: response MSE only;
- residual_joint: response MSE + normalized final-outcome and placement terms below.

A third arm is freshly rendered scalar on the same frozen student,prompt,box and initial noise. Report E14 historical learned results only as context,not a newly latency-matched arm. No GAD retraining or transfer here.

## Differentiable continuation and losses

Implement a NEW differentiable449→224→clean path algebraically identical to existing student_path,which stays unchanged. Frozen parameters require_gradFalse but gradients flow from final latent through the two student evaluations into R. Enable non-reentrant gradient checkpointing on student blocks,not teacher attention capture;eval-mode forward results must agree with the existing path at atol1e-4/rtol1e-3.

For cached s449 and r* define predicted final clean latent z=StudentTail(s449+correction),and detached oracle reference z*=StudentTail(s449+r*). Cache z* atomically per training pair,source-bound; it is a student continuation with exact teacher response,not a claim of a perfectly realistic target. Do not generate RGBs for training.

L_response=MSE(correction,r*). L_final=MSE(z,z*) is a teacher-response consistency/appearance regularizer,not a direct realism metric. L_box=the existing frozen teacher attention outside-box energy,queried on a re-noised version of z at t224. Probe noise is fixed per row by SHA256('E16|probe224|<probe_seed>|<image_id>|<caption_id>') first8bytes mod2^63. Teacher conditional prompt/category tokens and saved target rectangle are unchanged; no evaluator/CLIP/detector is used for training or gradients. This is a differentiable placement PROXY,not optimization of detector IoU. Independent evaluation and quality gates decide whether it actually helps images.

After warm epoch30,calibrate lambda_box and lambda_final on the first8 TRAIN rows only: compute RMS gradients of each loss with respect to the correction; lambda_term=median(RMS grad_response)/median(RMS grad_term),stop on missing/nonfinite or median≤1e-12,or ratio outside[1e-8,1e8]. No clamping,search or dev information. Freeze both weights before fine-tuning. Total joint loss=L_response+lambda_final*L_final+lambda_box*L_box. Pilot weights/calibration are discarded; formal calibration uses exact warm checkpoint. Attention capture never changes teacher processors. FID/KID/CLIP are evaluation-only. No claim that this regularizer proves realism.

Fine phases use GPU GradScaler initial128 (dynamic scaler state persisted),same setting for both arms;record every attempted/applied/skipped update,no compensating epochs. Positive signal requires all64 attempted fine updates applied in each arm/replicate; otherwise report training-incomplete rather than hide unequal update budgets. CPU fixtures disable scaling. Losses/gradients/parameters finite;clip only R to1. Frozen models must never gain gradients or mutate.

## Engineering pilot and execution gates

Replicate0 starts with a train-only real-GPU engineering pilot before bulk formal work. Validate: zero-residual scalar equality; differentiable-tail versus original-tail equality; finite nonzero R gradients through frozen student and teacher proxy; base parameters unchanged; interrupted versus uninterrupted two-update optimizer/model/scaler/RNG round-trip (atol1e-4/rtol1e-3); peak memory/throughput. Use first16 train rows (two accumulation8 updates),pilot seed+100000,never promote these weights. Pilot initializes from scalar; formal initializes afresh and warms30epochs. Initial calibration for pilot is train-only and temporary. A failure stopsreplicate0; no silent precision/batch/loss/strength fallback.

Measure microbatch forward/backward,oracle target cache,warm/calibration and render/evaluator timing on this GPU. Generate expected per-replicate runtime with startup plus1.5× measured projection for512 fine microbatches,512 oracle targets,30 warm epochs,8 calibration rows,64 MSE-control microbatches? Control actually has512 microbatches/64 optimizer steps;use the real512 count. Include192 evaluation images and scoring. Admit only within the effective soft-stop window: min(hard2700s,soft2160s) minus60s finishing reserve (=2100s). If projected budget exceeds2100s,stop before formal bulk and revise the spec explicitly;never silently shorten the protocol. Log all phase timings.

Jobs1/2 depend on replicate0 and require an authenticated replicate0 engineering-complete report before model loading; dependence is engineering status only,never whether seed0's scientific outcome is positive. If seed0 fails/stops,other jobs exit before heavy work. All failures remain recorded. No automatic further allocations or hyperparameter modifications.

## Evaluation and predeclared decision

Exactly64 dev rows per replicate,live-from-noise scalar/residual_mse/residual_joint,paired seeds and unchanged prompts/boxes. Reuse E14 first-nudge/student generation semantics in NEW adapters only. Independent frozen PlacementEvaluator and E12 report/feature protocol. Reuse original E14 teacher original/reference features on these same rows/noise and verify source hashes; no writes to original stores. Report any scalar replay drift from E14 rather than rewriting older results; primary comparisons use the new within-job scalar baseline.

Primary: mean-over-three-seeds IoU≥.50 joint > scalar AND joint > residual_mse. Quality: joint pooled CLIP / teacher original CLIP≥.95 and mean KID excess≤.006848151475780859. Complete:64/64 finite images per arm/replicate,all fine updates applied,source/frozen checks pass. POSITIVE iff all these hold;otherwise NEGATIVE or INCOMPLETE. Endpoint response MSE is secondary,not a success prerequisite for an outcome-trained model. Report every seed mean±sample std,paired transitions,continuous IoU,IoU≥.30/.20/.15,center,FID/KID/CLIP,all failures and work/latency including live teacher first nudge. FID is teacher-relative64-sample descriptive,not a per-image realism certificate;quality regularizers are proxies. No matched-latency,novelty,confirmation or publication-readiness claim.

## Resources, persistence and scope limits

At most3 SCC GPU jobs (one per replicate),45min each: upper2.25GPU-hours total INCLUDING replica0 pilot. Projectcs599bg,1nominal48GBL40SGPU (same family as all cached E14 pairs,avoiding cross-architecture CUDA RNG/hash drift),8slots×8GiB=64GiB,2CPUworkers each (jobs1/2 may overlap after0,≤4worker cores total);desktop helpers≤5,verification2sequential. Offline restored private E16_HF_HOME;no dependencies/downloads. Begin/end/abort email dbeeby@bu.edu. Latest explicit user authority permits necessary submission without new approval,overriding generic AGENTS user-submission text;record exact request and measured estimate before release. Rep0 pilot timing is not a result-selection gate. No formal execution on this desktop.

Atomic warm checkpoints every epoch;fine checkpoints every optimizer step include model/optimizer/scaler/RNG,phase/step/data order,frozen calibration,input/config/code hashes. Resume only identical fingerprints and remaining admitted budget;preserve failed attempts and partial arrays. Stop signal/soft36min boundary after the bounded8-sample step. No deletion/rewriting earlier E14/E15 artifacts. Runtime data under results/E16-outcome-trained-residual;commit only small specs/manifests/summaries. Exact source/job/hardware/start/end/versions/seeds/config recorded.

## Verification

Full offline verification may use one separate CPU-only SCC job (2slots/16GiB/30min,noGPU),so desktop load stays bounded. This does not add GPU budget. The GPU jobs must validate its same-commit passed result before model loading.

CPU: residual zero equivalence,paramcount,differentiable-tail value parity,input gradients,frozen base immutability,train-only calibration finite/zero rejection,matched branching,atomic warm/fine resume round-trip/mismatch/corruption rejection,failed-case isolation,decision/report logic,launcher/admission/offline/CPU budget checks. Tiny synthetic CPU end-to-end only,then formatting/lint/annotations/full supported suite sequentially≤2cores and one whole-branch review. Real GPU gradient/memory/equality/recovery are explicitly unverified until the registered pilot. No speculative success claims or new run after this experiment without a separate spec.
