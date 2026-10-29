# A8 — saved E11 placement reassessment

Post-hoc development only. Original E11 remains failed; confirmation closed. Reused CLIP/KID are limited diagnostics, not proof of visual realism.

Same saved images, prompts, targets and frozen RT-DETR for all four methods. Confidence≥0.30. Guided teacher=original oracle (five nudges). Rates are mean±sample std across three seeds, 64 rows/seed, 192 images/method. Centers use clipped detector boxes, inclusive target boundaries.

| Method | IoU≥0.30 | Center inside | IoU≥0.50 | Mean maximum IoU |
|---|---|---|---|---|
| unguided | 0.437500 ± 0.031250 | 0.546875 ± 0.056337 | 0.125000 ± 0.046875 | 0.258452 ± 0.020837 |
| scalar | 0.661458 ± 0.039322 | 0.796875 ± 0.000000 | 0.317708 ± 0.047735 | 0.382005 ± 0.015098 |
| learned | 0.562500 ± 0.015625 | 0.723958 ± 0.039322 | 0.276042 ± 0.023868 | 0.352190 ± 0.011717 |
| guided teacher | 0.927083 ± 0.023868 | 0.921875 ± 0.000000 | 0.729167 ± 0.032526 | 0.594129 ± 0.008255 |

## Paired learned minus scalar

- placement_iou_030: -0.098958 ± 0.036084 (per-seed paired difference).
- placement_center: -0.072917 ± 0.039322 (per-seed paired difference).
- placement_iou_050: -0.041667 ± 0.032526 (per-seed paired difference).

## Existing quality and MSE (unchanged original E11 report)

| Method | MSE | Pooled CLIP ratio | KID excess |
|---|---|---|---|
| unguided | 0.09927808941988055 | 1.0 | 0.0 |
| scalar | 0.06761664736596694 | 0.995116800843593 | -3.590873079121574e-05 |
| learned | 0.05972335128317783 | 0.9944506380783702 | 0.00032948943564085437 |
| oracle | 0.0 | 0.9641889894540889 | 0.002615345315438944 |

Original calibration: {"gain": 0.1, "instability": 0.010416666666666666, "kid_allowance": 0.006848151475780859, "null_sample_std": 0.0022827171585936197, "status": "completed"}

## Decision (post-hoc compatibility proposal only)

```json
{
  "gates": {
    "scoring_complete": true,
    "strict_concordance": true,
    "learned_quality": true,
    "oracle_quality": true,
    "learned_mse_below_scalar": true
  },
  "metric_gates": {
    "placement_iou_030": {
      "learned_beats_scalar": false,
      "learned_absolute": true,
      "learned_gain": true,
      "oracle_absolute": true,
      "oracle_gain": true
    },
    "placement_center": {
      "learned_beats_scalar": false,
      "learned_absolute": true,
      "learned_gain": true,
      "oracle_absolute": true,
      "oracle_gain": true
    }
  }
}
```

Strict IoU≥0.50 disagreements with originals: 0. Every mismatch is listed in report.json.
Compatibility proposal eligible: False.

Per-seed Wilson95 intervals, paired transitions, full method-minus-unguided comparisons, original quality/MSE and provenance are in report.json and inventory.json. All requested images remain in denominators. No confirmation/test data or generative/quality models were run.

The joint rule fails; no student compatibility test is proposed or executed. Failed flags above identify the blocker. Do not reinterpret a single favorable metric as a pass.
