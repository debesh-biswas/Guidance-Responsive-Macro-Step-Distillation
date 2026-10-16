# E9: MNIST teacher continuation to 150 epochs

STATUS: closed-negative

Status: **development_no_eligible_teacher_guidance**.
Trainable parameters: 6469889.

| Family/epoch/steps/arm | Quality | CSR | Precision | Recall |
|---|---|---|---|---|
| flow/100/50/None,0.0 | 0.772667 ± 0.011470 | 0.080667 ± 0.009568 | 0.860000 ± 0.008641 | 0.893833 ± 0.015970 |
| flow/100/100/None,0.0 | 0.774667 ± 0.010873 | 0.080000 ± 0.008641 | 0.862000 ± 0.010198 | 0.899833 ± 0.016362 |
| flow/150/50/None,0.0 | 0.794667 ± 0.009568 | 0.078667 ± 0.011116 | 0.872000 ± 0.004320 | 0.894833 ± 0.019137 |
| flow/150/100/None,0.0 | 0.807333 ± 0.001886 | 0.078000 ± 0.011431 | 0.875333 ± 0.008055 | 0.897833 ± 0.017361 |
| flow/150/100/0.3,0.005 | 0.769333 ± 0.010873 | 0.090667 ± 0.012257 | 0.860667 ± 0.005249 | 0.896833 ± 0.016740 |
| flow/150/100/0.3,0.02 | 0.720667 ± 0.001886 | 0.112000 ± 0.014514 | 0.830667 ± 0.008994 | 0.901500 ± 0.017682 |
| flow/150/100/0.3,0.05 | 0.673333 ± 0.015691 | 0.130000 ± 0.016573 | 0.806000 ± 0.010708 | 0.910667 ± 0.012452 |
| flow/150/100/0.3,0.1 | 0.622000 ± 0.005888 | 0.141333 ± 0.008219 | 0.764667 ± 0.004989 | 0.918500 ± 0.011098 |
| flow/150/100/0.5,0.005 | 0.792667 ± 0.002494 | 0.082000 ± 0.009933 | 0.872000 ± 0.010708 | 0.899333 ± 0.015173 |
| flow/150/100/0.5,0.02 | 0.766000 ± 0.001633 | 0.086667 ± 0.010873 | 0.860667 ± 0.007364 | 0.905167 ± 0.013066 |
| flow/150/100/0.5,0.05 | 0.696000 ± 0.007483 | 0.090667 ± 0.013695 | 0.832667 ± 0.009978 | 0.905000 ± 0.015006 |
| flow/150/100/0.5,0.1 | 0.603333 ± 0.013199 | 0.094000 ± 0.008641 | 0.768000 ± 0.014697 | 0.911833 ± 0.010184 |
| flow/150/100/0.7,0.005 | 0.800000 ± 0.004320 | 0.078667 ± 0.010873 | 0.876000 ± 0.009092 | 0.896000 ± 0.017383 |
| flow/150/100/0.7,0.02 | 0.788000 ± 0.004321 | 0.082667 ± 0.009428 | 0.870000 ± 0.012329 | 0.899167 ± 0.015046 |
| flow/150/100/0.7,0.05 | 0.737333 ± 0.017613 | 0.084000 ± 0.009933 | 0.854667 ± 0.014636 | 0.899833 ± 0.018629 |
| flow/150/100/0.7,0.1 | 0.654667 ± 0.013300 | 0.086000 ± 0.015578 | 0.818000 ± 0.009933 | 0.904833 ± 0.016665 |
| diffusion/100/50/None,0.0 | 0.760000 ± 0.015578 | 0.080000 ± 0.009092 | 0.850000 ± 0.000000 | 0.900500 ± 0.006819 |
| diffusion/100/100/None,0.0 | 0.762000 ± 0.009092 | 0.080667 ± 0.008994 | 0.848000 ± 0.009092 | 0.904000 ± 0.007561 |
| diffusion/100/250/None,0.0 | 0.765333 ± 0.005249 | 0.080000 ± 0.009092 | 0.844667 ± 0.011813 | 0.905833 ± 0.007420 |
| diffusion/150/50/None,0.0 | 0.774000 ± 0.008485 | 0.080000 ± 0.005657 | 0.850667 ± 0.013888 | 0.901667 ± 0.010209 |
| diffusion/150/100/None,0.0 | 0.776667 ± 0.008994 | 0.081333 ± 0.005249 | 0.849333 ± 0.008994 | 0.902833 ± 0.010881 |
| diffusion/150/250/None,0.0 | 0.775333 ± 0.008055 | 0.080667 ± 0.006182 | 0.849333 ± 0.008994 | 0.905833 ± 0.012037 |

Selections: `{'flow': None, 'diffusion': None}`.
Generation-seed variance is not training replication.
Confirmation is never opened without explicit approval. Official tests untouched.

| Family/steps | Paired quality change (150 minus 100) |
|---|---|
| flow/50 | +0.022000 ± 0.010000 |
| flow/100 | +0.032667 ± 0.013013 |
| diffusion/50 | +0.014000 ± 0.017088 |
| diffusion/100 | +0.014667 ± 0.008327 |
| diffusion/250 | +0.010000 ± 0.014000 |

Epoch100 controls are byte-identical E8 EMA snapshots. Paired sample IDs retain the inherited E8 prefix; all E9 artifacts use a separate root.

RF passes the unguided teacher gate at epoch150/100steps, but every guided setting fails the combined frozen guidance gates. DDPM has no eligible unguided teacher. No family is ready for confirmation or response training.

The run-level negative status concerns the joint teacher-and-guidance handoff; it does not mean the RF unguided teacher failed. Generation-seed uncertainty is not independent training replication. No real confirmation or official tests were opened.
