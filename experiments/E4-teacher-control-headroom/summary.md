# E4: Teacher Control Headroom

STATUS: completed

Status: **hidden_intervention_viable**.

## Development Selection

- `single`: `guidance-single-s100`
- `short`: `guidance-short-s400`
- `long`: `guidance-long-s1600`
- `all`: `guidance-all-s1600`
- `slide`: `slide-t0p5-f1`

## Centroid Estimate Bias (H-C, development unguided)

| Time | Valid n | Mean distance | Slope |
|---|---|---|---|
| 0.1 | 587 | 0.1780 | 0.1657 |
| 0.2 | 587 | 0.1244 | 0.4220 |
| 0.3 | 587 | 0.0690 | 0.6926 |
| 0.5 | 587 | 0.0237 | 0.8930 |

## Confirmation

| Arm | CSR | Validity | Distance closed | Backward/sample |
|---|---|---|---|---|
| unguided | 0.0200 | 0.9803 | — | 0 |
| `guidance-single-s100` | 0.0610 ± 0.0008 | 0.9720 ± 0.0016 | 0.2744 | 1 |
| `guidance-short-s400` | 0.1867 ± 0.0088 | 0.9820 ± 0.0024 | 0.5557 | 5 |
| `guidance-long-s1600` | 0.6480 ± 0.0042 | 0.9857 ± 0.0024 | 0.8193 | 15 |
| `guidance-all-s1600` | 0.6443 ± 0.0026 | 0.9623 ± 0.0057 | 0.8323 | 49 |
| `slide-t0p5-f1` | 0.8690 ± 0.0028 | 0.9797 ± 0.0037 | 0.9031 | 0 |

Outcome: **hidden_intervention_viable** (useful control: CSR >= 0.5 and validity >= 0.9).
Smallest passing hidden window: long; slide viable: True; full guidance viable: True.

E4 measures teacher control only. It does not reopen E1/E2 or unlock approximate-state work.
