# E12 final report: fresh PixArt student baselines and placement controls

Status: **completed from saved outputs**. All six registered student runs are included. This report preserves the original training protocol, frozen evaluators and quality gates.

## Outcome

Both TDM and GAD pass the preregistered baseline-quality gates.
No statistical superiority of GAD over TDM is claimed. These are independent fresh-student baselines; E11 remains closed-negative and response-equipped student transfer remains blocked.

## Protocol and quality gates

Each arm starts independently from the original pretrained PixArt teacher weights. Three seeds (9601, 9613, 9623), 128,000 fixed COCO training captions, batch 64 and 2,000 attempted updates per run. Student and fake-score transformers each have 610,856,096 parameters. Students use four sampling evaluations; the frozen teacher uses twenty. The student evaluation uses 64 development captions per seed (192 images per arm), with original-caption CLIP as primary. No confirmation or official test archive was opened.

Eligibility requires all seeds complete, pooled original-caption CLIP ratio ≥ **0.950000** and mean teacher-relative KID excess ≤ **0.006848**. Placement is descriptive and does not select a checkpoint or change these gates.

| Arm | Complete | Pooled CLIP ratio | Mean KID excess ± sample std | Eligible |
|---|---|---:|---:|---|
| TDM | True | 0.995040 | 0.002296 ± 0.001671 | True |
| GAD | True | 0.990981 | 0.003063 ± 0.000394 | True |

## Student placement and distribution results

Values are means ± sample standard deviation over three seeds. Placement rates retain all requested images; failed/invalid images count as failures. Center placement and IoU are separate outcomes.

| Arm | IoU ≥0.30 (%) | Center inside (%) | Original IoU ≥0.50 (%) | Mean max IoU |
|---|---:|---:|---:|---:|
| TDM | 46.875000 ± 6.250000 | 59.375000 ± 4.133986 | 19.270833 ± 5.022735 | 0.282314 ± 0.020260 |
| GAD | 45.312500 ± 5.633674 | 57.812500 ± 4.687500 | 15.625000 ± 2.706329 | 0.276474 ± 0.022508 |

| Arm | Teacher-relative FID ± std | Raw teacher-relative KID ± std | Original-caption CLIP ± std |
|---|---:|---:|---:|
| TDM | 150.743672 ± 13.778687 | -0.003948 ± 0.001226 | 0.314791 ± 0.002316 |
| GAD | 157.445669 ± 8.347929 | -0.003181 ± 0.001084 | 0.313507 ± 0.000499 |

FID/KID compare to the registered independent-noise teacher reference using frozen torchvision ImageNet Inception-v3 avgpool features. FID here is **teacher-relative and not canonical TensorFlow/clean-FID or real-image FID**; it does not certify individual-image realism. The small 64-image seed sets limit interpretation. Raw unbiased KID can be negative. Full precision, per-seed Wilson intervals and all student metrics remain in report.json; all teacher metrics and transitions remain in [teacher-report.json](teacher-report.json).

## Teacher prompt/box controls

Same paired noise and target rectangle across arms. Spatial wording is a separate conditioning control; box guidance is the fixed five-nudge policy. The independent-noise reference and separate 15-image qualitative demo are not additional selection arms.

| Teacher arm | IoU ≥0.30 (%) | Center inside (%) | IoU ≥0.50 (%) | KID excess ± std |
|---|---:|---:|---:|---:|
| original | 43.750000 ± 3.125000 | 54.687500 ± 5.633674 | 12.500000 ± 4.687500 | 0.000000 ± 0.000000 |
| spatial | 41.145833 ± 0.902110 | 58.854167 ± 7.707629 | 12.500000 ± 6.810780 | 0.000049 ± 0.001283 |
| original_guided | 93.229167 ± 0.902110 | 92.708333 ± 0.902110 | 75.000000 ± 4.133986 | 0.002574 ± 0.001569 |
| spatial_guided | 89.583333 ± 0.902110 | 91.666667 ± 1.804220 | 72.916667 ± 0.902110 | 0.002964 ± 0.000910 |

| Teacher arm | Original-caption CLIP | Conditioning-caption CLIP | CLIP / original teacher |
|---|---:|---:|---:|
| original | 0.316361 ± 0.002166 | 0.316361 ± 0.002166 | 1.000000 ± 0.000000 |
| spatial | 0.313228 ± 0.000258 | 0.317095 ± 0.000967 | 0.990129 ± 0.006880 |
| original_guided | 0.305792 ± 0.001709 | 0.305792 ± 0.001709 | 0.966600 ± 0.002183 |
| spatial_guided | 0.304773 ± 0.003707 | 0.311958 ± 0.003785 | 0.963407 ± 0.013969 |

### Paired placement contrasts

Strict IoU ≥0.50 CSR differences are percentage points, paired by prompt/noise. Per-seed 00/01/10/11 transitions and all raw teacher distributions are preserved in [teacher-report.json](teacher-report.json).

| Contrast | Mean difference ± sample std (pp) |
|---|---:|
| spatial_minus_original | 0.000000 ± 3.125000 |
| original_guided_minus_original | 62.500000 ± 1.562500 |
| spatial_guided_minus_spatial | 60.416667 ± 7.707629 |
| spatial_guided_minus_original_guided | -2.083333 ± 5.022735 |

## Training completion and timing

| Seed | Arm | Attempted | Student applied | Fake applied | Training GPU |
|---:|---|---:|---:|---:|---|
| 9601 | TDM | 2000 | 1997 | 2000 | NVIDIA L40S |
| 9601 | GAD | 2000 | 1996 | 2000 | NVIDIA L40S |
| 9613 | TDM | 2000 | 1997 | 2000 | NVIDIA A40 |
| 9613 | GAD | 2000 | 1997 | 2000 | NVIDIA A100 80GB PCIe |
| 9623 | TDM | 2000 | 1996 | 2000 | NVIDIA A100 80GB PCIe |
| 9623 | GAD | 2000 | 1997 | 2000 | NVIDIA L40S |

Actual allocated GPU time: **134.441 GPU-hours**, including setup, conditioning, checkpoint IO and completed-state validation. This is not solely optimizer time or an inference-latency comparison. FP16 skipped updates are reported above; 2,000 attempted updates do not imply 2,000 applied student updates.

| Arm | Generation seconds/image, mean ± std |
|---|---:|
| TDM | 0.205482 ± 0.046056 |
| GAD | 0.181331 ± 0.034376 |

Measured generation includes retrieval/noise preparation, denoising and decoding, excluding evaluation. Setup and cold-first/per-stage timings are retained in saved reports. Four versus twenty evaluations alone is not evidence of matched-quality acceleration.

## Integrity repair and provenance

The scheduler aggregate originally returned an incomplete report because it compared recomputed floating aggregates with exact dictionary equality. Teacher/demo payload and frozen-report checksums passed; the diagnosed discrepancy was 20 float leaves with maximum absolute difference 4.440892098500626e-16. The repaired comparison permits finite FP64 roundoff (absolute/relative 1e-12), while structure, counts, booleans, nulls, artifact SHA-256, source/data fingerprints and gate thresholds remain exact. Canonical saved per-seed metrics are retained. No model was called and no training or image generation was repeated.

Original execution: `de8493e1d017a7b43a354261da467f5e64a89df1`. Report repair: `e739b5ac0a37d9df354e76121841bb016fd7f747`. Input/code/output hashes and checkpoint validation are recorded in manifest.json; the original incomplete aggregate remains untouched.

## Interpretation and next step

These development results establish eligible fresh TDM/GAD baselines and describe prompt/box placement tradeoffs. They do not validate our learned response model, guidance at skipped student times, unseen constraints, real-image realism or publication-scale superiority. Any response-transfer follow-up needs its own preregistered protocol and must respect the closed-negative E11 gate. No hyperparameter or checkpoint reselection was performed.
