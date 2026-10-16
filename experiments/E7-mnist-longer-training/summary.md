# E7: Longer MNIST Teacher Training

STATUS: closed-negative

Status: **development_no_eligible_duration_guidance**.

Exact EMA snapshots share a continuous training prefix. Evaluators/quality gates are frozen.

## development

| Family/epoch/arm | CSR proxy | Quality proxy | Pixel precision | Pixel recall |
|---|---|---|---|---|
| flow/20/unguided | 0.0220 ± 0.0016 | 0.2013 ± 0.0052 | 0.4073 ± 0.0164 | 0.8980 ± 0.0029 |
| flow/50/unguided | 0.0313 ± 0.0066 | 0.3047 ± 0.0180 | 0.5080 ± 0.0043 | 0.9068 ± 0.0114 |
| flow/100/unguided | 0.0407 ± 0.0068 | 0.3867 ± 0.0098 | 0.5920 ± 0.0028 | 0.9182 ± 0.0080 |
| diffusion/20/unguided | 0.0133 ± 0.0052 | 0.0993 ± 0.0109 | 0.2633 ± 0.0239 | 0.9100 ± 0.0064 |
| diffusion/50/unguided | 0.0247 ± 0.0009 | 0.1920 ± 0.0000 | 0.3907 ± 0.0132 | 0.9063 ± 0.0121 |
| diffusion/100/unguided | 0.0273 ± 0.0034 | 0.2473 ± 0.0019 | 0.4707 ± 0.0164 | 0.9040 ± 0.0151 |

Skipped guidance grids: `[{'family': 'flow', 'epoch': 20, 'reason': 'unguided_quality_or_coverage'}, {'family': 'flow', 'epoch': 50, 'reason': 'unguided_quality_or_coverage'}, {'family': 'flow', 'epoch': 100, 'reason': 'unguided_quality_or_coverage'}, {'family': 'diffusion', 'epoch': 20, 'reason': 'unguided_quality_or_coverage'}, {'family': 'diffusion', 'epoch': 50, 'reason': 'unguided_quality_or_coverage'}, {'family': 'diffusion', 'epoch': 100, 'reason': 'unguided_quality_or_coverage'}]`.
Selections: `{'flow': None, 'diffusion': None}`.
Decision: `None`.
Variance is over generation seeds, not independent teacher-training seeds.
No response model trained; official tests untouched.
