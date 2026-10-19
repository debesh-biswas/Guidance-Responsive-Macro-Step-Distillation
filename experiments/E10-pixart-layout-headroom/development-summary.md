# E10 development result

Status: **awaiting confirmation approval**. This is a development selection, not a confirmed scientific outcome.

Job8174997 completed with exit0 on NVIDIA L40S (scc-503.scc.bu.edu); scheduler runtime 2h 18m 1s (8281s). Executed clean commit d6c0f782a19896a5ddadea0da8290a98e12cdb13. No new sampling/evaluation was performed during collection.

All33 arms are complete. Passing windows: window-0-0.10, window-1-0.10, window-1-0.30, window-2-0.30. No single-intervention setting passes every registered gate.

Selected **window-1-0.30**: CSR 0.708333 ± 0.018042; paired unguided 0.114583 ± 0.009021, sample std across three seeds.
Gain 0.593750, pooled CLIP ratio 0.979761, KID excess 0.003466; calibrated required gain 0.100000, KID allowance 0.006848, evaluator instability 0.010417.

Full guidance means five teacher evaluations in one interval, not all twenty. No response model was trained. Single-time failure concerns this registered grid and joint gates; it does not establish that every possible single intervention is ineffective.

GPU zero-guidance paired checks recorded max absolute error0 on the first calibration and selection images. Actual interrupted CUDA resume remains untested; warn-only Flash/memory-efficient attention nondeterminism warnings are retained. The pinned loader also warns about an unused caption_projection.y_embedding checkpoint key; no causal claim is made from that warning.

Confirmation remains closed. Only a separately authorized confirmation run of this frozen selection can determine the registered full_guidance_only or confirmation_failed outcome. Never reselect using confirmation.

Reviewed selection SHA256: `da781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388`.

All arms and failed gates are preserved in [development-summary.json](development-summary.json). Full seed/diagnostic reports remain at `results/E10-pixart-layout-headroom/development-archive/report.json` and `development-archive/report.md`, with hashes in the summary.

| Arm | CSR mean | CLIP ratio | KID excess | Failed gates |
|---|---:|---:|---:|---|
| unguided | 0.114583 | 1.000000 | 0.000000 | csr_floor, gain |
| single-0-0.01 | 0.140625 | 1.006934 | -0.000186 | csr_floor, gain |
| single-0-0.03 | 0.223958 | 1.002457 | 0.000245 | csr_floor |
| single-0-0.10 | 0.296875 | 0.971861 | 0.002038 | csr_floor |
| single-0-0.30 | 0.057292 | 0.673312 | 0.066967 | csr_floor, gain, clip_ratio, kid_excess |
| single-1-0.01 | 0.119792 | 1.001689 | -0.000174 | csr_floor, gain |
| single-1-0.03 | 0.140625 | 1.000044 | -0.000398 | csr_floor, gain |
| single-1-0.10 | 0.229167 | 1.003418 | 0.000109 | csr_floor |
| single-1-0.30 | 0.317708 | 0.924335 | 0.019793 | clip_ratio, kid_excess |
| single-2-0.01 | 0.119792 | 0.999712 | 0.000023 | csr_floor, gain |
| single-2-0.03 | 0.125000 | 1.000603 | 0.000014 | csr_floor, gain |
| single-2-0.10 | 0.140625 | 0.999537 | 0.000146 | csr_floor, gain |
| single-2-0.30 | 0.229167 | 0.982736 | 0.008457 | csr_floor, kid_excess |
| single-3-0.01 | 0.114583 | 0.999824 | 0.000020 | csr_floor, gain |
| single-3-0.03 | 0.114583 | 0.998894 | 0.000038 | csr_floor, gain |
| single-3-0.10 | 0.119792 | 0.998440 | 0.000318 | csr_floor, gain |
| single-3-0.30 | 0.119792 | 0.983699 | 0.010117 | csr_floor, gain, kid_excess |
| window-0-0.01 | 0.140625 | 1.004515 | -0.000388 | csr_floor, gain |
| window-0-0.03 | 0.250000 | 1.000592 | 0.000128 | csr_floor |
| window-0-0.10 | 0.447917 | 0.996019 | 0.000677 | none |
| window-0-0.30 | 0.692708 | 0.894204 | 0.013636 | clip_ratio, kid_excess |
| window-1-0.01 | 0.114583 | 1.003698 | 0.000177 | csr_floor, gain |
| window-1-0.03 | 0.192708 | 1.001359 | -0.000124 | csr_floor, gain |
| window-1-0.10 | 0.380208 | 0.999890 | 0.000386 | none |
| window-1-0.30 | 0.708333 | 0.979761 | 0.003466 | none |
| window-2-0.01 | 0.109375 | 1.001503 | 0.000023 | csr_floor, gain |
| window-2-0.03 | 0.130208 | 0.999970 | 0.000015 | csr_floor, gain |
| window-2-0.10 | 0.187500 | 0.998047 | 0.000372 | csr_floor, gain |
| window-2-0.30 | 0.390625 | 0.995083 | 0.004975 | none |
| window-3-0.01 | 0.114583 | 0.999754 | 0.000021 | csr_floor, gain |
| window-3-0.03 | 0.114583 | 0.999271 | 0.000037 | csr_floor, gain |
| window-3-0.10 | 0.130208 | 1.000284 | 0.000121 | csr_floor, gain |
| window-3-0.30 | 0.208333 | 0.992770 | 0.003130 | csr_floor, gain |
