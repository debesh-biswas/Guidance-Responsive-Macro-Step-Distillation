# E5: Hidden-Window Oracle-State Response

STATUS: completed

Status: **passed**.

Selected: `{'loss_weight': 1.0, 'epoch': 20, 'development_response_mse': 0.027450790628790855, 'development_constraint_satisfaction_rate': 0.39, 'development_valid_image_rate': 0.73}`.

| Method | Response MSE | CSR | Validity |
|---|---|---|---|
| unguided | 0.080093 ± 0.000567 | 0.018667 ± 0.006944 | 0.982667 ± 0.004784 |
| identity | 0.059971 ± 0.000645 | 0.024333 ± 0.006650 | 0.718333 ± 0.011585 |
| scalar | 0.059472 ± 0.000644 | 0.025333 ± 0.006236 | 0.656667 ± 0.013888 |
| learned | 0.028679 ± 0.000340 | 0.368667 ± 0.006848 | 0.663000 ± 0.014967 |
| oracle | 0.000000 ± 0.000000 | 0.635333 ± 0.007409 | 0.986000 ± 0.002449 |

Decision: `{'response_mse_below_scalar': True, 'csr_above_scalar': True, 'validity_within_scalar_margin': True, 'passed': True}`.

Input: true state and first impulse at 0.16; target: full 15-boundary
window response. No future guided states or gradients enter the learner.
This is a fixed-policy response experiment; no inference speedup is claimed.
All candidate histories and per-seed metrics remain in the report.
