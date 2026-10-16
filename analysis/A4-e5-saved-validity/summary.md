# A4: E5 Saved Validity Diagnosis

STATUS: completed

No model calls or evaluator reruns. All three saved confirmation seeds verified.

| Method | Validity mean ± std |
|---|---|
| unguided | 0.982667 ± 0.004784 |
| identity | 0.718333 ± 0.011585 |
| scalar | 0.656667 ± 0.013888 |
| learned | 0.663000 ± 0.014967 |
| oracle | 0.986000 ± 0.002449 |

## learned_invalid

Count: 1011; per seed: `{'83': 317, '89': 353, '97': 341}`.

| Failure flag (overlapping) | Count | Rate |
|---|---|---|
| empty_or_nonfinite | 0 | 0.000000 |
| fragmentation | 201 | 0.198813 |
| radius | 32 | 0.031652 |
| disk_iou | 890 | 0.880317 |

Dominant (>50%): `['disk_iou']`.
Raw clipping fraction: `0.7326962011622157`.

## oracle_valid_learned_invalid

Count: 988; per seed: `{'83': 312, '89': 340, '97': 336}`.

| Failure flag (overlapping) | Count | Rate |
|---|---|---|
| empty_or_nonfinite | 0 | 0.000000 |
| fragmentation | 195 | 0.197368 |
| radius | 29 | 0.029352 |
| disk_iou | 870 | 0.880567 |

Dominant (>50%): `['disk_iou']`.
Raw clipping fraction: `0.7341091140561741`.

## scalar_valid_learned_invalid

Count: 683; per seed: `{'83': 224, '89': 232, '97': 227}`.

| Failure flag (overlapping) | Count | Rate |
|---|---|---|
| empty_or_nonfinite | 0 | 0.000000 |
| fragmentation | 129 | 0.188873 |
| radius | 21 | 0.030747 |
| disk_iou | 616 | 0.901903 |

Dominant (>50%): `['disk_iou']`.
Raw clipping fraction: `0.7428952575951684`.

Flags describe saved geometry failures, not their cause. E5 remains passed.
Transition to MNIST separately; use independent class and distribution-quality checks.
Do not treat classification confidence as validity or tune on these confirmation outputs.
