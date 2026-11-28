# E31: more prompts and a larger network for the learned first push

Branch `E31-larger-push-network`, from `main` 5508aaf (M3/E28 merged). Registered before implementation and before any run. It is the user's choice after E28 ("try 2"). The teacher and the students stay frozen. Epoch and model selection use held-out training-pool prompts only, never dev IoU or the detector.

## Why

E28's learned first push (`net_full`) reached 65.6 against M1's 66.1, with KID excess 0.0074 against a 0.0068 limit. The exact target, put through the same output form (`oracle_ds`), reaches 72.4. So the output form is not the limit; the prediction is. The network explains about 15% of the push energy on held-out prompts.

Two levers are still untested:
- **Data:** the curve rose from 57.8 (¼) to 63.5 (½) to 65.6 (full) and is still rising.
- **Capacity:** E28 used a single model size.

## Data

- **Pool:** `train_pool(12288)`. Its first 4,096 rows are identical to M3's pool (checked in code), so all M3 files are reused. **New prompts are 4,096–12,287** (8,192 prompts).
- **Per prompt,** exactly as in M3: 2 noises (`noise_seed('m3_train', k, row)`), the real box plus the alternative box, the same stored fields, and float32 nudges.
- **Extension shards:** 12 jobs. Shard K builds prompts i ∈ [4096, 12288) with i mod 12 = K, using the replicate-(K mod 6) mod 3 student. This is the same student assignment rule as M3, (i mod 6) mod 3. Output goes to `results/M3-first-push-training-data/ext-shard-K`.
- **Held-out set:** fixed to **M3's held-out prompts 3,687–4,095**, so fit numbers stay comparable with E28. Every new prompt is a training prompt.

## Models (PushNet; E28 inputs, targets, loss and training rules unless stated)

- **Widths:** base = (64, 128, 256, 256), as in E28. **big** = (128, 256, 512, 512) with 4 bottleneck cross-attention blocks.
- **Training limits:** at most 60 epochs and patience 8. This applies to all E31 runs.

| Run | Width | Training data | Seeds |
|---|---|---|---|
| **`big_all` (primary)** | big | all training prompts (M3 training + extension) | 0, 1, 2 |
| `base_all` | base | all | 0 |
| `big_4k` | big | M3 training prompts only | 0 |

Every run uses the `both` variant (both nudges).

## Fit check (held-out)

As in E28: cosine, explained energy and size ratio, against the zero, scalar×nudge and other-noise references.

## Dev evaluation (64 × 3)

| Method | Model |
|---|---|
| `tdm_plain`, M1, `b_mask`, `ctl_mask_e120` | References |
| `net_e28` | E28 `net_full_s{r}` (paired re-evaluation) |
| `net_base_all` | `base_all_s0` |
| `net_big_4k` | `big_4k_s0` |
| **`net_big_all`** | **`big_all_s{r}`**, where replicate r uses seed r |

Metrics as in E28: IoU≥0.5/0.3, CLIP, KID excess, masked KID, S, s/img, and paired bootstraps (10,000 resamples, seed 19).

## Decision rule (fixed now)

**Quality** means: pooled CLIP ≥ 0.95, mean KID excess ≤ 0.006848, and mean masked KID ≤ 0.0073.

**SUCCESS** requires `net_big_all` to beat **M1** (bootstrap lower95 > 0) AND to pass quality. Then E29 runs as registered, except that its frozen first network becomes the `big_all` seed with the lowest held-out loss. This is recorded as an E29 amendment before E29 runs.

**Otherwise:** stop this line, and report which lever (data or capacity) moved placement, held-out fit and KID. The comparisons are `net_base_all` vs `net_e28` (data) and `net_big_4k` vs `net_e28` (capacity).

## Resources

- **Extension data:** M3 measured about 3.7 s/prompt, so 8,192 prompts ≈ **8.4 GPU-h** over 12 jobs (about 45 min each), plus about **16 GB** of disk.
- **Training:** 5 models, at most 3 h each. The estimate is about 2–3× E28's per-epoch cost for big × 3× data: **about 6–9 GPU-h**, in 3 jobs.
- **Evaluation:** 3 jobs, about 0.5 h each.
- **Total:** about 16–19 GPU-h, ceiling 25.
- Submitted only after user approval.
