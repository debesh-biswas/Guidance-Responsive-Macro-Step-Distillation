# E11 completed development result

Status: **development_response_failed**.

| Method | Response MSE, mean ± sample std | CSR, mean ± sample std |
|---|---:|---:|
|unguided|0.099278 ± 0.001741|0.125000 ± 0.046875|
|identity|0.081488 ± 0.001560|0.145833 ± 0.045105|
|scalar|0.067617 ± 0.001235|0.317708 ± 0.047735|
|learned|0.059723 ± 0.000551|0.276042 ± 0.023868|
|oracle|0.000000 ± 0.000000|0.729167 ± 0.032526|

Shared MSE-selected epoch: 30. No alternate-epoch image selection.

| Registered condition | Passed |
|---|---|
|complete|True|
|oracle_headroom|True|
|mse_below_scalar|True|
|csr_above_scalar|False|
|absolute_csr|False|
|csr_gain|True|
|clip_quality|True|
|kid_quality|True|

Learned response lowers MSE but loses CSR to scalar and misses the absolute CSR floor. This shows endpoint MSE improvement is insufficient for the registered control gate. It does not establish a capacity, training-duration or sampler cause. No confirmation was opened; approximate-state response transfer remains blocked.

Scheduler exit0 means software completed, not scientific success. Sources, seeds, variance and actual runtime are in summary.json. Official tests and confirmation stay unopened. Independent student baselines may be registered under decision0003; they are not evidence of a passing response method.
