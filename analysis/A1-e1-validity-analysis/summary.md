# A1: E1 Validity-Failure Analysis

STATUS: completed

This summary is generated from `reports/a1-e1-validity.json`.

## Aggregate E1 Replay

| Method | Valid rate | CSR | Response MSE |
|---|---:|---:|---:|
| scalar | 0.84833 | 0.02250 | 0.015315 |
| learned | 0.72958 | 0.03292 | 0.005005 |
| oracle | 0.90500 | 0.04083 | 0.000000 |

## Paired Failure Diagnosis

Scalar-valid/learned-invalid pairs: **367** (15.29% of registered pairs).

| Failure flag | Count | Cohort rate |
|---|---:|---:|
| empty foreground | 0 | 0.00% |
| fragmented | 82 | 22.34% |
| radius too small | 39 | 10.63% |
| radius too large | 0 | 0.00% |
| low disk iou | 326 | 88.83% |

## Conclusion

Dominant mechanism(s): low_disk_iou.
Recommended follow-up direction: **structure-aware response objective**.

A1 is descriptive and does not reopen E1 or authorize approximate-state work.
