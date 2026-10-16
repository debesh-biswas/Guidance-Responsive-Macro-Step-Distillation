# E2: Structure-Aware Oracle-State Response

STATUS: completed

This summary is generated from `reports/e2-structure-aware-confirmation.json`.

Selected structure weight: `0.1` at epoch `20`.

| Method | Valid rate | CSR | Response MSE |
|---|---:|---:|---:|
| scalar | 0.85333 | 0.02333 | 0.014047 |
| e1_learned | 0.71267 | 0.03367 | 0.004399 |
| structured | 0.82800 | 0.03933 | 0.003801 |
| oracle | 0.90067 | 0.04233 | 0.000000 |

## Registered Decision Rule

- Response MSE below scalar: **True**
- CSR above scalar: **True**
- Validity within 0.02 of scalar: **False**
- Validity above frozen E1 model: **True**
- **E2 pass: False**

Approximate-state E3 remains blocked unless every condition passes.
