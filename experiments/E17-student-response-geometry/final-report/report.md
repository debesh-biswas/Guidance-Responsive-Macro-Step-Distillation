# E17 frozen student mechanism diagnosis

Outcome: **inconclusive**. Complete 288/288.

|Replicate|Method|Input MSE|Final latent MSE|Target-region final MSE|Saved IoU|
|---|---|---:|---:|---:|---:|
|0|tdm_scalar|0.0652755|0.537011|0.895989|0.408711|
|0|tdm_residual_mse|0.0569796|0.475763|0.88221|0.398024|
|0|tdm_residual_joint|0.0607168|0.486241|0.91199|0.39846|
|1|tdm_scalar|0.0634672|0.520594|0.869352|0.368536|
|1|tdm_residual_mse|0.0561294|0.462935|0.863271|0.370599|
|1|tdm_residual_joint|0.059261|0.473492|0.885188|0.376903|
|2|tdm_scalar|0.0649593|0.494792|0.894414|0.370311|
|2|tdm_residual_mse|0.0580264|0.443932|0.881104|0.367469|
|2|tdm_residual_joint|0.066242|0.449779|0.900271|0.379476|

## Ranking associations

|Replicate|Method|Input-error gain / IoU rho|Target-tail gain / IoU rho|FD reliable fraction|
|---|---|---:|---:|---:|
|0|tdm_residual_mse|-0.0425006|0.00824365|0|
|0|tdm_residual_joint|-0.0886344|-0.117149|0|
|1|tdm_residual_mse|0.110053|0.148248|0|
|1|tdm_residual_joint|0.100172|0.151093|0|
|2|tdm_residual_mse|0.147014|0.0182307|0|
|2|tdm_residual_joint|0.153395|0.222716|0|

## Local objective conflict

|Replicate|Snapshot|Defined|Negative box derivatives|Fraction|
|---|---|---:|---:|---:|
|0|warm|16|0|0.0|
|0|joint|16|0|0.0|
|1|warm|16|0|0.0|
|1|joint|16|1|0.0625|
|2|warm|16|1|0.0625|
|2|joint|16|0|0.0|

Exploratory associations and local correction-gradient conflicts; latent-region metrics and attention are proxies, not causal proof, actual object geometry or finite optimizer-step guarantees.

No training, decoded images, detector calls, confirmation/test access or evaluator changes. Original E16 outputs remain unchanged. A supported flag motivates a separately registered intervention; an inconclusive result does not prove the mechanism absent.
