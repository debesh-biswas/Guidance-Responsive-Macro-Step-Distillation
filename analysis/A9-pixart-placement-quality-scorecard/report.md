# A9 — placement and distribution-quality scorecard

Teacher-reference torchvision ImageNet-Inception feature distances, not canonical real-image FID or individual realism.64images/seed,3seeds; descriptive uncertainty only. Original quality/gates unchanged.

All cutoffs refer to IoU, not the proportion of images. Correct-category detector confidence remains≥0.30. Values are mean±sample std over three seeds;192 requested images/method. All failures remain in placement denominators.

| Method | IoU≥0.50 (%) | IoU≥0.30 (%) | IoU≥0.20 (%) | IoU≥0.15 (%) | Center (%) | Teacher-FID | Teacher-KID |
|---|---:|---:|---:|---:|---:|---:|---:|
| E11 unguided teacher | 12.500 ± 4.688 | 43.750 ± 3.125 | 57.812 ± 5.634 | 63.542 ± 2.387 | 54.688 ± 5.634 | 149.478 ± 3.681 | -0.006240 ± 0.000751 |
| E11 scalar | 31.771 ± 4.774 | 66.146 ± 3.932 | 79.688 ± 0.000 | 86.458 ± 2.387 | 79.688 ± 0.000 | 153.077 ± 2.544 | -0.006275 ± 0.000346 |
| E11 learned response | 27.604 ± 2.387 | 56.250 ± 1.562 | 73.438 ± 4.688 | 79.167 ± 3.253 | 72.396 ± 3.932 | 154.158 ± 1.071 | -0.005909 ± 0.000085 |
| E11 guided teacher (five nudges) | 72.917 ± 3.253 | 92.708 ± 2.387 | 95.312 ± 2.706 | 95.833 ± 2.387 | 92.188 ± 0.000 | 175.200 ± 2.568 | -0.003624 ± 0.001122 |
| E12 original-caption teacher | 12.500 ± 4.688 | 43.750 ± 3.125 | 57.812 ± 5.634 | 63.542 ± 2.387 | 54.688 ± 5.634 | 149.498 ± 3.687 | -0.006244 ± 0.000753 |
| E12 spatial-caption teacher | 12.500 ± 6.811 | 41.146 ± 0.902 | 55.208 ± 6.315 | 62.500 ± 2.706 | 58.854 ± 7.708 | 151.876 ± 4.166 | -0.006195 ± 0.000820 |
| E12 original-caption guided teacher | 75.000 ± 4.134 | 93.229 ± 0.902 | 96.354 ± 1.804 | 96.354 ± 1.804 | 92.708 ± 0.902 | 175.395 ± 2.180 | -0.003670 ± 0.000876 |
| E12 spatial-caption guided teacher | 72.917 ± 0.902 | 89.583 ± 0.902 | 94.271 ± 0.902 | 95.312 ± 0.000 | 91.667 ± 1.804 | 179.298 ± 1.995 | -0.003279 ± 0.000159 |
| E12 fresh TDM student | 19.271 ± 5.023 | 46.875 ± 6.250 | 62.500 ± 4.134 | 69.271 ± 2.387 | 59.375 ± 4.134 | 150.744 ± 13.779 | -0.003948 ± 0.001226 |
| E12 fresh GAD student | 15.625 ± 2.706 | 45.312 ± 5.634 | 61.458 ± 3.608 | 67.188 ± 4.134 | 57.812 ± 4.688 | 157.446 ± 8.348 | -0.003181 ± 0.001084 |

Reference: E12 original-caption independent-noise teacher; same64 rows/base seed for every method.

FID and KID use exactly the same saved feature reference for every row. Lower means closer to that teacher distribution. Negative unbiased KID estimates are valid. These metrics do not independently prove image realism, sensible rectangles or undistorted object proportions.

E11 uses teacher continuation; E12 students use four sampling steps. This is not a matched-compute comparison or evidence of response integration into students.

All10methods are retained with separate run lineages; visually/byte-identical teacher samples across experiments are not independent evidence. No checkpoint, sampler or example was selected by these new cutoffs.

The official E11 IoU≥0.50 rule and original failed E11 outcome remain unchanged. Existing E12 baseline-quality eligibility is preserved. No new FID/KID pass threshold, winner, confirmation or integration decision is introduced; user manual review and a separately registered future decision remain necessary.

Per-seed values/Wilson95 intervals,pooled counts,KID excess,feature compatibility,original quality results andinput hashes are in report.json/input-manifest.json. No model/detector inference,training,sampling,downloads or official/confirmation archive was used.
