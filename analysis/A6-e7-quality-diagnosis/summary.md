# A6: saved E7 quality diagnosis

STATUS: completed

All 18 saved development units; mean ± population std over generation seeds.
No model calls, training, sampling, evaluator reruns or data/confirmation/test archive reads.

| Family/epoch | Confidence pass | Membership/precision | Joint quality | Recall |
|---|---|---|---|---|
| flow/20 | 0.448000 ± 0.013367 | 0.407333 ± 0.016357 | 0.201333 ± 0.005249 | 0.898000 ± 0.002944 |
| flow/50 | 0.540667 ± 0.015521 | 0.508000 ± 0.004321 | 0.304667 ± 0.017988 | 0.906833 ± 0.011441 |
| flow/100 | 0.588000 ± 0.012754 | 0.592000 ± 0.002828 | 0.386667 ± 0.009843 | 0.918167 ± 0.007983 |
| diffusion/20 | 0.371333 ± 0.009843 | 0.263333 ± 0.023907 | 0.099333 ± 0.010873 | 0.910000 ± 0.006416 |
| diffusion/50 | 0.442000 ± 0.007483 | 0.390667 ± 0.013199 | 0.192000 ± 0.000000 | 0.906333 ± 0.012113 |
| diffusion/100 | 0.482000 ± 0.025665 | 0.470667 ± 0.016357 | 0.247333 ± 0.001886 | 0.904000 ± 0.015105 |

## flow, epoch 20

Pooled component counts: `{'confidence_pass': 672, 'membership_pass': 611, 'quality': 302, 'confidence_only_reject': 309, 'membership_only_reject': 370, 'both_reject': 519, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 142 | 30 | 0.211268 |
| 1 | 85 | 22 | 0.258824 |
| 2 | 203 | 45 | 0.221675 |
| 3 | 165 | 28 | 0.169697 |
| 4 | 131 | 24 | 0.183206 |
| 5 | 111 | 26 | 0.234234 |
| 6 | 119 | 29 | 0.243697 |
| 7 | 141 | 33 | 0.234043 |
| 8 | 209 | 34 | 0.162679 |
| 9 | 194 | 31 | 0.159794 |

![First passing/failing saved samples](flow-e20-pass-fail.png)

## flow, epoch 50

Pooled component counts: `{'confidence_pass': 811, 'membership_pass': 762, 'quality': 457, 'confidence_only_reject': 305, 'membership_only_reject': 354, 'both_reject': 384, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 135 | 32 | 0.237037 |
| 1 | 108 | 38 | 0.351852 |
| 2 | 184 | 60 | 0.326087 |
| 3 | 191 | 53 | 0.277487 |
| 4 | 130 | 43 | 0.330769 |
| 5 | 137 | 40 | 0.291971 |
| 6 | 117 | 33 | 0.282051 |
| 7 | 138 | 56 | 0.405797 |
| 8 | 169 | 47 | 0.278107 |
| 9 | 191 | 55 | 0.287958 |

![First passing/failing saved samples](flow-e50-pass-fail.png)

## flow, epoch 100

Pooled component counts: `{'confidence_pass': 882, 'membership_pass': 888, 'quality': 580, 'confidence_only_reject': 308, 'membership_only_reject': 302, 'both_reject': 310, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 133 | 46 | 0.345865 |
| 1 | 110 | 45 | 0.409091 |
| 2 | 187 | 62 | 0.331551 |
| 3 | 178 | 70 | 0.393258 |
| 4 | 137 | 54 | 0.394161 |
| 5 | 149 | 55 | 0.369128 |
| 6 | 109 | 45 | 0.412844 |
| 7 | 144 | 69 | 0.479167 |
| 8 | 158 | 52 | 0.329114 |
| 9 | 195 | 82 | 0.420513 |

![First passing/failing saved samples](flow-e100-pass-fail.png)

## diffusion, epoch 20

Pooled component counts: `{'confidence_pass': 557, 'membership_pass': 395, 'quality': 149, 'confidence_only_reject': 246, 'membership_only_reject': 408, 'both_reject': 697, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 125 | 14 | 0.112000 |
| 1 | 102 | 12 | 0.117647 |
| 2 | 223 | 32 | 0.143498 |
| 3 | 154 | 9 | 0.058442 |
| 4 | 154 | 11 | 0.071429 |
| 5 | 98 | 9 | 0.091837 |
| 6 | 121 | 12 | 0.099174 |
| 7 | 153 | 20 | 0.130719 |
| 8 | 228 | 18 | 0.078947 |
| 9 | 142 | 12 | 0.084507 |

![First passing/failing saved samples](diffusion-e20-pass-fail.png)

## diffusion, epoch 50

Pooled component counts: `{'confidence_pass': 663, 'membership_pass': 586, 'quality': 288, 'confidence_only_reject': 298, 'membership_only_reject': 375, 'both_reject': 539, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 128 | 24 | 0.187500 |
| 1 | 103 | 24 | 0.233010 |
| 2 | 205 | 50 | 0.243902 |
| 3 | 155 | 23 | 0.148387 |
| 4 | 156 | 28 | 0.179487 |
| 5 | 112 | 18 | 0.160714 |
| 6 | 119 | 25 | 0.210084 |
| 7 | 149 | 38 | 0.255034 |
| 8 | 205 | 30 | 0.146341 |
| 9 | 168 | 28 | 0.166667 |

![First passing/failing saved samples](diffusion-e50-pass-fail.png)

## diffusion, epoch 100

Pooled component counts: `{'confidence_pass': 723, 'membership_pass': 706, 'quality': 371, 'confidence_only_reject': 335, 'membership_only_reject': 352, 'both_reject': 442, 'nonfinite': 0}`.

Predicted-class conditioning (these are evaluator labels, not human annotations).

| Class | Count | Quality pass | Conditional quality |
|---|---|---|---|
| 0 | 122 | 27 | 0.221311 |
| 1 | 118 | 34 | 0.288136 |
| 2 | 191 | 51 | 0.267016 |
| 3 | 162 | 40 | 0.246914 |
| 4 | 137 | 37 | 0.270073 |
| 5 | 112 | 24 | 0.214286 |
| 6 | 139 | 32 | 0.230216 |
| 7 | 151 | 50 | 0.331126 |
| 8 | 196 | 34 | 0.173469 |
| 9 | 172 | 42 | 0.244186 |

![First passing/failing saved samples](diffusion-e100-pass-fail.png)

## Interpretation

Both confidence and pixel-membership rejection must be examined together; a conjunction cannot be repaired by interpreting recognition alone as validity.
Every predicted class is represented in each pooled snapshot, yet conditional quality remains poor across classes; this is not complete predicted-class collapse. Deterministic example strata include distorted strokes and some recognizable digits rejected by the proxy. Visual examples do not redefine the frozen gate or constitute human-label evaluation.
Changes across epochs support a training-duration effect in this fixed setting. Predicted-class coverage and conditional quality describe imbalance without supplying ground-truth generated labels.
High saved recall with lower precision is compatible with broad but off-manifold generation; pixel-space recall is not proof of perceptual diversity.
These outputs are compatible with limited capacity or incomplete optimization, but cannot distinguish either from sampler discretization. E7 contains only one sampler resolution per family, so it cannot identify a sampler cause.
A larger teacher with changed optimizer and a preregistered sampler grid is a joint repair test, not a causal capacity ablation. Preserve E6/E7 gates and report a negative result if it fails.
