# A7: saved E9 RF guidance diagnosis

STATUS: completed

## Findings

The RF unguided teacher passes; none of the saved guidance settings passes the combined guidance gates.
All figures and numbers use saved development outputs only; no model, evaluator or dataset reads.
Mean ± sample std over generation seeds131/137/139; not independent training replications.
Original E9 aggregation uses population std despite its spec saying sample std. A7 explicitly uses sample std; no frozen gate/mean changes.

| Setting (time/strength) | Quality | Confidence pass | Membership/precision | Recall | CSR | Target match | Failed frozen gates |
|---|---|---|---|---|---|---|---|
| unguided | 0.807333 ± 0.002309 | 0.905333 ± 0.011015 | 0.875333 ± 0.009866 | 0.897833 ± 0.021262 | 0.078000 ± 0.014000 | 0.101333 ± 0.012858 | n/a: unguided control |
| t0.3-s0.005 | 0.769333 ± 0.013317 | 0.874000 ± 0.012166 | 0.860667 ± 0.006429 | 0.896833 ± 0.020502 | 0.090667 ± 0.015011 | 0.120667 ± 0.009018 | csr_gain, quality_floor, quality_margin |
| t0.3-s0.02 | 0.720667 ± 0.002309 | 0.847333 ± 0.010066 | 0.830667 ± 0.011015 | 0.901500 ± 0.021656 | 0.112000 ± 0.017776 | 0.148667 ± 0.017926 | csr_gain, quality_floor, quality_margin |
| t0.3-s0.05 | 0.673333 ± 0.019218 | 0.797333 ± 0.008083 | 0.806000 ± 0.013115 | 0.910667 ± 0.015251 | 0.130000 ± 0.020298 | 0.179333 ± 0.016773 | csr_gain, quality_floor, quality_margin |
| t0.3-s0.1 | 0.622000 ± 0.007211 | 0.777333 ± 0.033005 | 0.764667 ± 0.006110 | 0.918500 ± 0.013592 | 0.141333 ± 0.010066 | 0.206667 ± 0.006110 | csr_gain, quality_floor, quality_margin |
| t0.5-s0.005 | 0.792667 ± 0.003055 | 0.892000 ± 0.012000 | 0.872000 ± 0.013115 | 0.899333 ± 0.018583 | 0.082000 ± 0.012166 | 0.105333 ± 0.012702 | csr_gain, quality_floor |
| t0.5-s0.02 | 0.766000 ± 0.002000 | 0.871333 ± 0.009452 | 0.860667 ± 0.009018 | 0.905167 ± 0.016003 | 0.086667 ± 0.013317 | 0.108000 ± 0.012490 | csr_gain, quality_floor, quality_margin |
| t0.5-s0.05 | 0.696000 ± 0.009165 | 0.810667 ± 0.011719 | 0.832667 ± 0.012220 | 0.905000 ± 0.018378 | 0.090667 ± 0.016773 | 0.119333 ± 0.009238 | csr_gain, quality_floor, quality_margin |
| t0.5-s0.1 | 0.603333 ± 0.016166 | 0.748000 ± 0.018000 | 0.768000 ± 0.018000 | 0.911833 ± 0.012473 | 0.094000 ± 0.010583 | 0.140000 ± 0.015875 | csr_gain, quality_floor, quality_margin |
| t0.7-s0.005 | 0.800000 ± 0.005292 | 0.896000 ± 0.008718 | 0.876000 ± 0.011136 | 0.896000 ± 0.021290 | 0.078667 ± 0.013317 | 0.104000 ± 0.012166 | csr_gain, quality_floor |
| t0.7-s0.02 | 0.788000 ± 0.005292 | 0.887333 ± 0.011015 | 0.870000 ± 0.015100 | 0.899167 ± 0.018428 | 0.082667 ± 0.011547 | 0.106000 ± 0.012166 | csr_gain, quality_floor |
| t0.7-s0.05 | 0.737333 ± 0.021572 | 0.848000 ± 0.012166 | 0.854667 ± 0.017926 | 0.899833 ± 0.022816 | 0.084000 ± 0.012166 | 0.111333 ± 0.014468 | csr_gain, quality_floor, quality_margin |
| t0.7-s0.1 | 0.654667 ± 0.016289 | 0.777333 ± 0.019732 | 0.818000 ± 0.012166 | 0.904833 ± 0.020410 | 0.086000 ± 0.019079 | 0.123333 ± 0.016166 | csr_gain, quality_floor, quality_margin |

Descriptive extremes across the complete grid (not new selections):
- Largest CSR: t0.3-s0.1, 0.141333 versus unguided 0.078000; quality 0.622000 versus 0.807333.
- At that setting, confidence-pass change -0.128000; pixel-membership change -0.110667.
- Highest guided quality: t0.7-s0.005, 0.800000000; CSR gain +0.000667. Gate decisions above use unrounded stored means.

## Paired changes and losses

Rates use all500 aligned rows per seed. Lost and gained rows can cancel in the net change.

| Setting | Quality lost | Quality gained | CSR gained | CSR lost | Lost quality: confidence only | membership only | both | Endpoint pixel RMS |
|---|---|---|---|---|---|---|---|---|
| t0.3-s0.005 | 0.066667 ± 0.006110 | 0.028667 ± 0.009018 | 0.014667 ± 0.003055 | 0.002000 ± 0.002000 | 0.038667 ± 0.008083 | 0.022000 ± 0.003464 | 0.006000 ± 0.002000 | 0.061443 ± 0.002502 |
| t0.3-s0.02 | 0.152000 ± 0.013115 | 0.065333 ± 0.014468 | 0.038000 ± 0.005292 | 0.004000 ± 0.002000 | 0.070000 ± 0.003464 | 0.062667 ± 0.006110 | 0.019333 ± 0.004163 | 0.182845 ± 0.004849 |
| t0.3-s0.05 | 0.224000 ± 0.004000 | 0.090000 ± 0.019079 | 0.056667 ± 0.007572 | 0.004667 ± 0.003055 | 0.101333 ± 0.006110 | 0.077333 ± 0.006429 | 0.045333 ± 0.005033 | 0.290663 ± 0.001972 |
| t0.3-s0.1 | 0.282667 ± 0.006429 | 0.097333 ± 0.010066 | 0.070667 ± 0.005033 | 0.007333 ± 0.001155 | 0.114000 ± 0.005292 | 0.112667 ± 0.025166 | 0.056000 ± 0.016371 | 0.369807 ± 0.003491 |
| t0.5-s0.005 | 0.024000 ± 0.002000 | 0.009333 ± 0.002309 | 0.004000 ± 0.003464 | 0.000000 ± 0.000000 | 0.014667 ± 0.003055 | 0.009333 ± 0.001155 | 0.000000 ± 0.000000 | 0.019443 ± 0.001000 |
| t0.5-s0.02 | 0.064667 ± 0.006429 | 0.023333 ± 0.005033 | 0.009333 ± 0.001155 | 0.000667 ± 0.001155 | 0.036667 ± 0.006429 | 0.025333 ± 0.003055 | 0.002667 ± 0.003055 | 0.065365 ± 0.000846 |
| t0.5-s0.05 | 0.151333 ± 0.013317 | 0.040000 ± 0.005292 | 0.014667 ± 0.003055 | 0.002000 ± 0.002000 | 0.085333 ± 0.003055 | 0.049333 ± 0.009018 | 0.016667 ± 0.004619 | 0.124457 ± 0.000693 |
| t0.5-s0.1 | 0.249333 ± 0.019732 | 0.045333 ± 0.008327 | 0.019333 ± 0.005033 | 0.003333 ± 0.002309 | 0.124667 ± 0.014048 | 0.084000 ± 0.012166 | 0.040667 ± 0.003055 | 0.186756 ± 0.000895 |
| t0.7-s0.005 | 0.011333 ± 0.003055 | 0.004000 ± 0.000000 | 0.000667 ± 0.001155 | 0.000000 ± 0.000000 | 0.008000 ± 0.002000 | 0.003333 ± 0.001155 | 0.000000 ± 0.000000 | 0.008908 ± 0.000190 |
| t0.7-s0.02 | 0.033333 ± 0.007024 | 0.014000 ± 0.000000 | 0.005333 ± 0.002309 | 0.000667 ± 0.001155 | 0.018667 ± 0.006429 | 0.014667 ± 0.003055 | 0.000000 ± 0.000000 | 0.033179 ± 0.000058 |
| t0.7-s0.05 | 0.092000 ± 0.020785 | 0.022000 ± 0.002000 | 0.007333 ± 0.001155 | 0.001333 ± 0.001155 | 0.056000 ± 0.013115 | 0.034000 ± 0.011136 | 0.002000 ± 0.002000 | 0.073281 ± 0.000322 |
| t0.7-s0.1 | 0.186667 ± 0.016166 | 0.034000 ± 0.008718 | 0.012000 ± 0.003464 | 0.004000 ± 0.002000 | 0.106667 ± 0.009238 | 0.058000 ± 0.015620 | 0.022000 ± 0.002000 | 0.125518 ± 0.000581 |

Numerical boundary: t0.7-s0.005 reconstructs quality 0.800000000 from Boolean flags; original float32 aggregation stores 0.799999992053, tested without rounding against 0.8. Its stored CSR gain is 0.000666666, so a failed CSR gate remains independent of this quality-rounding edge. Frozen decisions are preserved.

Across the equally weighted twelve settings, the largest lost-quality stratum is **confidence_only_reject**. This descriptive setting average reuses the same baseline rows and is not an independent-sample estimate.

![Full timing/strength trends](guidance-trends.png)

![Paired transitions](paired-transitions.png)

## Per-class quality and histograms

Predicted labels are evaluator outputs, not human annotations. Target-class quality includes wrong-class outputs; CSR additionally requires a target match.

### unguided

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 143 | 0.811189 | 150 | 0.793333 | 0.066667 |
| 1 | 157 | 0.898089 | 150 | 0.813333 | 0.080000 |
| 2 | 145 | 0.765517 | 150 | 0.820000 | 0.060000 |
| 3 | 178 | 0.825843 | 150 | 0.813333 | 0.126667 |
| 4 | 139 | 0.805755 | 150 | 0.780000 | 0.066667 |
| 5 | 138 | 0.782609 | 150 | 0.846667 | 0.106667 |
| 6 | 134 | 0.798507 | 150 | 0.853333 | 0.086667 |
| 7 | 144 | 0.756944 | 150 | 0.820000 | 0.046667 |
| 8 | 154 | 0.831169 | 150 | 0.806667 | 0.073333 |
| 9 | 168 | 0.785714 | 150 | 0.726667 | 0.066667 |

### t0.3-s0.005

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 142 | 0.788732 | 150 | 0.800000 | 0.073333 |
| 1 | 150 | 0.886667 | 150 | 0.746667 | 0.093333 |
| 2 | 148 | 0.729730 | 150 | 0.773333 | 0.066667 |
| 3 | 175 | 0.782857 | 150 | 0.800000 | 0.133333 |
| 4 | 135 | 0.792593 | 150 | 0.713333 | 0.086667 |
| 5 | 141 | 0.730496 | 150 | 0.793333 | 0.120000 |
| 6 | 132 | 0.727273 | 150 | 0.813333 | 0.086667 |
| 7 | 135 | 0.777778 | 150 | 0.786667 | 0.073333 |
| 8 | 171 | 0.748538 | 150 | 0.766667 | 0.086667 |
| 9 | 171 | 0.730994 | 150 | 0.700000 | 0.086667 |

![First six paired rows, seed131](t0.3-s0.005-first-six.png)

### t0.3-s0.02

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 140 | 0.742857 | 150 | 0.720000 | 0.073333 |
| 1 | 149 | 0.845638 | 150 | 0.733333 | 0.113333 |
| 2 | 154 | 0.701299 | 150 | 0.666667 | 0.086667 |
| 3 | 179 | 0.703911 | 150 | 0.726667 | 0.140000 |
| 4 | 135 | 0.718519 | 150 | 0.653333 | 0.093333 |
| 5 | 137 | 0.693431 | 150 | 0.726667 | 0.160000 |
| 6 | 124 | 0.758065 | 150 | 0.786667 | 0.106667 |
| 7 | 136 | 0.669118 | 150 | 0.780000 | 0.093333 |
| 8 | 178 | 0.702247 | 150 | 0.753333 | 0.133333 |
| 9 | 168 | 0.684524 | 150 | 0.660000 | 0.120000 |

![First six paired rows, seed131](t0.3-s0.02-first-six.png)

### t0.3-s0.05

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 137 | 0.766423 | 150 | 0.680000 | 0.086667 |
| 1 | 152 | 0.743421 | 150 | 0.680000 | 0.120000 |
| 2 | 166 | 0.710843 | 150 | 0.673333 | 0.120000 |
| 3 | 178 | 0.623596 | 150 | 0.666667 | 0.166667 |
| 4 | 141 | 0.680851 | 150 | 0.600000 | 0.120000 |
| 5 | 136 | 0.625000 | 150 | 0.706667 | 0.180000 |
| 6 | 117 | 0.632479 | 150 | 0.713333 | 0.126667 |
| 7 | 129 | 0.666667 | 150 | 0.646667 | 0.080000 |
| 8 | 185 | 0.605405 | 150 | 0.680000 | 0.140000 |
| 9 | 159 | 0.691824 | 150 | 0.686667 | 0.160000 |

![First six paired rows, seed131](t0.3-s0.05-first-six.png)

### t0.3-s0.1

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 137 | 0.664234 | 150 | 0.646667 | 0.086667 |
| 1 | 152 | 0.657895 | 150 | 0.606667 | 0.126667 |
| 2 | 161 | 0.683230 | 150 | 0.646667 | 0.133333 |
| 3 | 174 | 0.545977 | 150 | 0.666667 | 0.173333 |
| 4 | 138 | 0.644928 | 150 | 0.593333 | 0.140000 |
| 5 | 150 | 0.573333 | 150 | 0.693333 | 0.200000 |
| 6 | 113 | 0.619469 | 150 | 0.626667 | 0.140000 |
| 7 | 134 | 0.597015 | 150 | 0.573333 | 0.093333 |
| 8 | 185 | 0.610811 | 150 | 0.606667 | 0.166667 |
| 9 | 156 | 0.634615 | 150 | 0.560000 | 0.153333 |

![First six paired rows, seed131](t0.3-s0.1-first-six.png)

### t0.5-s0.005

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 143 | 0.797203 | 150 | 0.793333 | 0.066667 |
| 1 | 158 | 0.886076 | 150 | 0.806667 | 0.086667 |
| 2 | 146 | 0.732877 | 150 | 0.806667 | 0.066667 |
| 3 | 181 | 0.806630 | 150 | 0.793333 | 0.133333 |
| 4 | 139 | 0.812950 | 150 | 0.753333 | 0.080000 |
| 5 | 138 | 0.775362 | 150 | 0.813333 | 0.106667 |
| 6 | 134 | 0.776119 | 150 | 0.833333 | 0.086667 |
| 7 | 141 | 0.744681 | 150 | 0.806667 | 0.046667 |
| 8 | 153 | 0.830065 | 150 | 0.806667 | 0.073333 |
| 9 | 167 | 0.754491 | 150 | 0.713333 | 0.073333 |

![First six paired rows, seed131](t0.5-s0.005-first-six.png)

### t0.5-s0.02

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 142 | 0.760563 | 150 | 0.733333 | 0.066667 |
| 1 | 156 | 0.871795 | 150 | 0.780000 | 0.086667 |
| 2 | 147 | 0.700680 | 150 | 0.766667 | 0.073333 |
| 3 | 179 | 0.810056 | 150 | 0.780000 | 0.133333 |
| 4 | 141 | 0.780142 | 150 | 0.720000 | 0.093333 |
| 5 | 137 | 0.773723 | 150 | 0.793333 | 0.113333 |
| 6 | 129 | 0.798450 | 150 | 0.793333 | 0.086667 |
| 7 | 140 | 0.692857 | 150 | 0.780000 | 0.046667 |
| 8 | 159 | 0.761006 | 150 | 0.780000 | 0.086667 |
| 9 | 170 | 0.705882 | 150 | 0.733333 | 0.080000 |

![First six paired rows, seed131](t0.5-s0.02-first-six.png)

### t0.5-s0.05

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 139 | 0.719424 | 150 | 0.686667 | 0.073333 |
| 1 | 156 | 0.775641 | 150 | 0.726667 | 0.093333 |
| 2 | 144 | 0.708333 | 150 | 0.700000 | 0.073333 |
| 3 | 182 | 0.730769 | 150 | 0.673333 | 0.133333 |
| 4 | 143 | 0.678322 | 150 | 0.646667 | 0.093333 |
| 5 | 143 | 0.671329 | 150 | 0.706667 | 0.113333 |
| 6 | 123 | 0.764228 | 150 | 0.713333 | 0.080000 |
| 7 | 141 | 0.624113 | 150 | 0.760000 | 0.060000 |
| 8 | 159 | 0.698113 | 150 | 0.686667 | 0.093333 |
| 9 | 170 | 0.600000 | 150 | 0.660000 | 0.093333 |

![First six paired rows, seed131](t0.5-s0.05-first-six.png)

### t0.5-s0.1

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 139 | 0.618705 | 150 | 0.586667 | 0.066667 |
| 1 | 151 | 0.688742 | 150 | 0.640000 | 0.100000 |
| 2 | 148 | 0.641892 | 150 | 0.606667 | 0.086667 |
| 3 | 183 | 0.595628 | 150 | 0.660000 | 0.146667 |
| 4 | 144 | 0.555556 | 150 | 0.560000 | 0.086667 |
| 5 | 137 | 0.656934 | 150 | 0.626667 | 0.126667 |
| 6 | 126 | 0.650794 | 150 | 0.640000 | 0.093333 |
| 7 | 133 | 0.586466 | 150 | 0.620000 | 0.066667 |
| 8 | 166 | 0.596386 | 150 | 0.560000 | 0.093333 |
| 9 | 173 | 0.473988 | 150 | 0.533333 | 0.073333 |

![First six paired rows, seed131](t0.5-s0.1-first-six.png)

### t0.7-s0.005

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 143 | 0.804196 | 150 | 0.800000 | 0.066667 |
| 1 | 157 | 0.891720 | 150 | 0.793333 | 0.080000 |
| 2 | 145 | 0.758621 | 150 | 0.806667 | 0.066667 |
| 3 | 181 | 0.806630 | 150 | 0.800000 | 0.126667 |
| 4 | 140 | 0.785714 | 150 | 0.766667 | 0.066667 |
| 5 | 137 | 0.795620 | 150 | 0.826667 | 0.106667 |
| 6 | 134 | 0.783582 | 150 | 0.860000 | 0.086667 |
| 7 | 143 | 0.755245 | 150 | 0.813333 | 0.046667 |
| 8 | 154 | 0.831169 | 150 | 0.806667 | 0.073333 |
| 9 | 166 | 0.777108 | 150 | 0.726667 | 0.066667 |

![First six paired rows, seed131](t0.7-s0.005-first-six.png)

### t0.7-s0.02

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 142 | 0.802817 | 150 | 0.773333 | 0.066667 |
| 1 | 158 | 0.879747 | 150 | 0.786667 | 0.086667 |
| 2 | 145 | 0.737931 | 150 | 0.800000 | 0.066667 |
| 3 | 181 | 0.823204 | 150 | 0.820000 | 0.133333 |
| 4 | 137 | 0.802920 | 150 | 0.746667 | 0.086667 |
| 5 | 138 | 0.760870 | 150 | 0.806667 | 0.100000 |
| 6 | 133 | 0.781955 | 150 | 0.826667 | 0.086667 |
| 7 | 141 | 0.744681 | 150 | 0.800000 | 0.046667 |
| 8 | 155 | 0.806452 | 150 | 0.806667 | 0.080000 |
| 9 | 170 | 0.729412 | 150 | 0.713333 | 0.073333 |

![First six paired rows, seed131](t0.7-s0.02-first-six.png)

### t0.7-s0.05

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 140 | 0.750000 | 150 | 0.733333 | 0.066667 |
| 1 | 157 | 0.821656 | 150 | 0.760000 | 0.086667 |
| 2 | 146 | 0.712329 | 150 | 0.720000 | 0.066667 |
| 3 | 183 | 0.770492 | 150 | 0.740000 | 0.126667 |
| 4 | 137 | 0.751825 | 150 | 0.700000 | 0.093333 |
| 5 | 137 | 0.700730 | 150 | 0.773333 | 0.106667 |
| 6 | 129 | 0.775194 | 150 | 0.733333 | 0.086667 |
| 7 | 141 | 0.666667 | 150 | 0.786667 | 0.046667 |
| 8 | 159 | 0.729560 | 150 | 0.726667 | 0.080000 |
| 9 | 171 | 0.690058 | 150 | 0.700000 | 0.080000 |

![First six paired rows, seed131](t0.7-s0.05-first-six.png)

### t0.7-s0.1

| Digit | Predicted count | Quality among predicted | Target count | Quality for target | Target CSR |
|---|---|---|---|---|---|
| 0 | 139 | 0.690647 | 150 | 0.686667 | 0.073333 |
| 1 | 156 | 0.679487 | 150 | 0.706667 | 0.080000 |
| 2 | 147 | 0.659864 | 150 | 0.620000 | 0.073333 |
| 3 | 185 | 0.691892 | 150 | 0.673333 | 0.133333 |
| 4 | 138 | 0.666667 | 150 | 0.653333 | 0.093333 |
| 5 | 142 | 0.633803 | 150 | 0.686667 | 0.113333 |
| 6 | 124 | 0.766129 | 150 | 0.653333 | 0.086667 |
| 7 | 143 | 0.566434 | 150 | 0.653333 | 0.046667 |
| 8 | 157 | 0.656051 | 150 | 0.620000 | 0.080000 |
| 9 | 169 | 0.556213 | 150 | 0.593333 | 0.080000 |

![First six paired rows, seed131](t0.7-s0.1-first-six.png)

## Interpretation and limits

The saved paired endpoints establish a control/quality tradeoff for this fixed intervention grid. Confidence-only and membership-only losses are distinct from losing both; inspect the paired decomposition before attributing rejection to one component.
Target-match rate counts recognized targets without requiring image quality; CSR requires both. A target-rate gain alone does not establish a usable guided teacher.
Endpoint pixel RMS measures how far saved outputs move, not the internal guidance gradient norm. Figures clip to the same fixed [-1,1] range; raw arrays remain unchanged.
First-six grids use fixed row indices, not selected best/worst examples, and do not constitute a human validity study. Pixel precision/recall and confidence are proxies.
DDPM received no guidance evaluation because every saved unguided candidate failed the teacher floor; its original metrics are retained in report.json.
These saved outputs cannot identify an implementation bug, a bad gradient direction, internal-state accuracy, or whether more epochs or another sampler/objective would fix the tradeoff. No new guidance setting is selected or authorized here. The next decision should register a targeted guidance-method comparison before any new run; more training is not established as the remedy.
