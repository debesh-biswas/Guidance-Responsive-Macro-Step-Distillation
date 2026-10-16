# A3: E2 Residual Validity Analysis

STATUS: completed

This summary is generated from `reports/a3-e2-validity.json`.

## Aggregate E2 Replay

| Method | Valid rate | CSR | Response MSE |
|---|---:|---:|---:|
| scalar | 0.85333 | 0.02333 | 0.014047 |
| structured | 0.82800 | 0.03933 | 0.003801 |
| oracle | 0.90067 | 0.04233 | 0.000000 |

## Paired Failure Diagnosis

Scalar-valid/structured-invalid pairs: **247** (8.23% of registered pairs).

| Failure flag | Count | Cohort rate |
|---|---:|---:|
| empty foreground | 0 | 0.00% |
| fragmented | 80 | 32.39% |
| radius too small | 25 | 10.12% |
| radius too large | 0 | 0.00% |
| low disk iou | 196 | 79.35% |

## Conclusion

Dominant mechanism(s): low_disk_iou.
Recommended follow-up direction: **stronger structure/shape preservation**.

A3 is descriptive and does not reopen E2 or authorize approximate-state work.
