# E15 completed diagnostic

Job8424593 completed 192/192 cases, exit0/failed0, 90s scheduler walltime (44.23s application),2CPUcores,noGPU. All three replicates have64 cases; all source/output hashes and replay checks pass, summary reproduces exactly from committed case JSONs. No training,new images,teacher/student generator,decoder,detector,confirmation or test access. Original E14 remains negative.

## Geometry and errors

|Method|Norm ratio to oracle|Cosine|Projection gain|Global MSE|Target-box MSE|Background MSE|
|---|---:|---:|---:|---:|---:|---:|
|normal|0.63497 ± 0.00237|0.59273 ± 0.00617|0.37967 ± 0.00305|0.05955 ± 0.00109|0.11955 ± 0.00288|0.05092 ± 0.00076|
|zero_delta|0.21082 ± 0.01247|0.08226 ± 0.02338|0.01612 ± 0.00438|0.09632 ± 0.00339|0.16828 ± 0.00830|0.09128 ± 0.00258|
|shuffled_delta|0.63833 ± 0.00404|0.08940 ± 0.01108|0.05615 ± 0.00654|0.12126 ± 0.00491|0.21122 ± 0.00921|0.11208 ± 0.00474|
|identity|0.20010 ± 0.00191|0.56872 ± 0.01039|0.11167 ± 0.00136|0.07839 ± 0.00213|0.12604 ± 0.00538|0.07612 ± 0.00128|
|scalar|0.59307 ± 0.00800|0.56872 ± 0.01039|0.33106 ± 0.01041|0.06457 ± 0.00097|0.13147 ± 0.00116|0.05728 ± 0.00089|
|oracle|1.00000 ± 0.00000|1.00000 ± 0.00000|1.00000 ± 0.00000|0.00000 ± 0.00000|0.00000 ± 0.00000|0.00000 ± 0.00000|
|unguided|0.00000 ± 0.00000|undefined|0.00000 ± 0.00000|0.09592 ± 0.00276|0.15906 ± 0.00768|0.09331 ± 0.00147|

Mean±sample std across three replicate means. Scalar and learned responses are both smaller than oracle on average, but learned is larger than scalar and improves cosine and both spatial error measures. Under-magnitude is therefore not a sufficient explanation of the learned-versus-scalar placement loss. A global cosine/norm or target-box latent proxy cannot isolate placement-critical directions after nonlinear student continuation.

## Nudge input ablations

|Condition|MSE penalty versus normal|Relative output change|
|---|---:|---:|
|zero_delta|0.03677 ± 0.00239|0.96687 ± 0.00627|
|shuffled_delta|0.06171 ± 0.00383|1.31270 ± 0.01506|

Removing or mismatching the nudge worsens MSE in all three replicates. The model uses the nudge on these cached inputs; the simple explanation that it ignores guidance is not supported. Ablated image placement was not measured and OOD input sensitivity does not prove semantic understanding.

## Per-replicate associations

|Replicate|Cases|Norm ratio vs IoU change|Cosine vs IoU change|MSE gain vs IoU change|Max replay MSE error|
|---|---:|---:|---:|---:|---:|
|1|64|0.02285|0.18002|0.11377|8.55e-09|
|2|64|0.02179|0.26208|0.08756|8.02e-09|
|3|64|0.03978|0.11835|-0.02696|1e-08|

The original runtime Markdown omitted the last association cells despite the data being present in JSON. This generated table includes the registered MSE-gain association; raw outputs are preserved and the verified report JSON is the numeric source.

## Interpretation and next step

- Supported: responses are below exact-response magnitude, and original nudges help prediction in every replicate.
- Not supported as explanations versus scalar: generally worse direction, larger target-box MSE, or ignoring the nudge. Learned improves these numerical measures yet still loses saved placement.
- The remaining issue is how the particular prediction errors affect the remaining frozen student steps and image geometry. This diagnosis has not identified the causal failure direction or proved that rescaling/longer training will help.
- Next proposal: a separately registered bounded frozen-student continuation analysis, comparing scalar and learned corrections and controlled error components; preserve the existing placement and quality rules. That requires new generation/continuation work and is not part of this completed inference-only diagnostic. No additional experiment submitted.

All192 cases are descriptive repeated-prompt observations across three model/noise replicates, not192 independent trained models. Target-box masks are latent spatial proxies, not segmentation. Full per-replicate means,defined counts,normalized errors,offsets and failure denominators remain in report.json.
