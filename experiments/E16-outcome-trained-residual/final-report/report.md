# E16 outcome-trained residual

Outcome: **positive_exploratory_signal**. Fixed scalar baseline and matched MSE-only residual control; final placement is primary. No teacher/student training or retrospective gate changes.

|Method|IoU≥.50|IoU≥.30|IoU≥.20|IoU≥.15|Center|Response MSE|FID teacher-ref|KID excess|s/image|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|tdm_scalar|0.32292 ± 0.06315|0.65625 ± 0.00000|0.79167 ± 0.02387|0.83333 ± 0.03608|0.72917 ± 0.00902|0.06457 ± 0.00097|149.08395 ± 7.40386|0.00346 ± 0.00096|0.24823 ± 0.00866|
|tdm_residual_mse|0.31771 ± 0.06315|0.64062 ± 0.04688|0.77083 ± 0.05023|0.82292 ± 0.03932|0.72917 ± 0.03253|0.05705 ± 0.00095|142.01422 ± 2.25318|0.00276 ± 0.00032|0.24409 ± 0.00515|
|tdm_residual_joint|0.33854 ± 0.02387|0.67188 ± 0.05634|0.78646 ± 0.03932|0.83333 ± 0.03253|0.73438 ± 0.04134|0.06207 ± 0.00368|143.43571 ± 4.34776|0.00369 ± 0.00122|0.24807 ± 0.00944|

Mean±sample std over the three replicates. FID/KID are descriptive against unguided teacher references,not per-image realism measures. The training attention/latent losses are proxies; independent frozen detector and quality gates decide success. Endpoint MSE is secondary. All seeds and failures remain in the per-replicate reports. No matched-cost or confirmed response claim.

Gates: {'complete': True, 'all_fine_updates_applied': True, 'csr_above_scalar': True, 'csr_above_mse_control': True, 'clip_quality': True, 'kid_quality': True}

## Per-replicate placement and interpretation

|Replicate|Scalar IoU>=.50|MSE-only residual|Outcome-trained residual|
|---|---:|---:|---:|
|0|0.39062|0.39062|0.35938|
|1|0.26562|0.28125|0.31250|
|2|0.31250|0.28125|0.34375|

The aggregate passes the preregistered exploratory rule, but the gain is small and does not hold in every replicate: replicate0 loses to both controls. This is not evidence of statistical significance, confirmed generalization or consistently superior visual quality. FID/KID use teacher references. No additional experiment or integration is submitted.

Full offline suite:339/339 passed for the exact execution commit. All576 requested method images completed without recorded failures; both fine arms applied64/64 updates per replicate. Source/model immutability flags passed in every report.

Scheduler accounting: CPU job8431894 exit0/failed0,229s wall on scc-pi3. GPU application start/end, runtime and actual L40S identity are recorded in JOB_LOG.md and verification.json. Full GPU qacct accounting remains unavailable: the read-only lookup was slow and stopped; do not substitute application time for total allocation walltime. No background monitor remains.
