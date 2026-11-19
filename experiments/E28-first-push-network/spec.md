# E28: learned first push, its learning curve and nudge ablations (Stage 2)

Registered before implementation and before any run, on branch `M3-learned-push-pipeline`. This is Stage 2 of the approved staged plan. It trains small networks only; the teacher and the students stay frozen. Epoch and model selection use held-out training-pool prompts only, never dev IoU or the detector.

## Data

- M3 examples. Training uses M3 pool rows 0–3,686; held-out rows 3,687–4,095 are used for fit checks and epoch selection.
- **Subsets for the learning curve:** the first ¼ and the first ½ of the training prompts, plus all of them. The subsets nest, and all examples of a selected prompt are kept.

## Model (`PushNet`)

**Image inputs** (64 × 64, each channel normalized by its training-set RMS):
- x^s_674 (4 channels), ĉ_s (4);
- the student nudge at 899 (4) and at 674 (4);
- the attention map (1), the box mask (1), M (1).

**Variants:**
- **primary `both`:** both nudge channels;
- ablations: `none` (both nudge channels zeroed), `n899` (only the 899 nudge), `n674` (only the 674 nudge).

**Text path:**
- the T5 token sequence, projected 4096 → 256, enters through 2 cross-attention blocks at the 8 × 8 bottleneck, with the padding mask;
- FiLM (per-level scale and shift) from the mean of the object-token embeddings.

**Encoder and decoder:** conv blocks with GroupNorm and SiLU at 64 → 32 → 16 → 8 (64, 128, 256, 256 channels), and a decoder back to 32 × 32 with skip connections.

**Outputs:**
- a **direction field** P, 4 × 32 × 32;
- a scalar **log-size**, from the pooled bottleneck through an MLP.

**Target definitions** (consistent everywhere; M is in [0, 1] at 64 × 64, and M₃₂ = avgpool2(M)):
- **size:** s = √( Σ (M ⊙ d)² / (4 · Σ M) );
- **direction target:** T = avgpool2(M ⊙ d) / s.

**Reconstruction at use:**
- U = M ⊙ upsample(P), nearest ×2;
- U is rescaled so that √( Σ U² / (4 · Σ M) ) = 1;
- Δ = ŝ · U is added to x^s_674, and the student finishes (674, 449, 224).

**Loss:**
- the direction term is (1 − cosine(P, T)), computed over cells weighted by M₃₂;
- the size term is (log ŝ − log s)²;
- the two terms are summed.

**Training:**
- AdamW (lr 3 × 10⁻⁴, weight decay 10⁻⁴), batch 32;
- at most 40 epochs, keeping the epoch with the lowest held-out loss; stop after 6 epochs without improvement.

**Runs (8):**

| Group | Data | Seeds | Variant |
|---|---|---|---|
| Learning curve | ¼, ½ | 0 | primary `both` |
| Full size | all | 0, 1, 2 | primary `both` |
| Ablations | all | 0 | `none`, `n899`, `n674` |

## Fit check (held-out prompts, no generation)

For every run and each reference predictor:
- the cosine to T (M₃₂-weighted);
- the explained energy after reconstruction, 1 − ‖M ⊙ (Δ − d)‖² / ‖M ⊙ d‖², using the predicted size (or the reference's own size);
- the median size ratio ŝ / s.

**Reference predictors:**
- zero;
- a fitted scalar × M ⊙ (student nudge at 899), with α fitted on the training set by least squares;
- the **other noise's d** for the same prompt and box (the best a state-blind network can do).

## Dev evaluation (generation; 64 dev rows × 3 replicates)

**Methods, all from the same noise:**

| Method | What it is |
|---|---|
| `tdm_plain`, M1, `b_mask`, `ctl_mask_e120` | References, as in E25–E27 |
| `oracle_ds` | The exact d, passed through the output form: T from the true d, reconstructed with the true s. The ceiling of the output form. |
| `net_full` | The full-data primary. Replicate r uses the model trained with seed r. |
| `net_q`, `net_h` | ¼ and ½ data, seed 0 |
| `abl_none`, `abl_n899`, `abl_n674` | Ablations, seed 0 |

**Teacher use at generation:** network methods use the student only (nudges come from student gradients). `abl_none` needs no gradient at all.

**Metrics:**
- IoU≥0.5 (mean ± std, pooled), IoU≥0.3, CLIP ratio, KID excess, masked KID, scene score S;
- seconds per image;
- paired prompt-cluster bootstraps (10,000 resamples, seed 19) vs M1, vs `b_mask` and vs `ctl_mask_e120`.

## Decision rule (fixed now)

**Quality** means all of: pooled CLIP ratio ≥ 0.95, mean KID excess ≤ 0.006848, and mean masked KID ≤ 0.0073.

**CONTINUE to Stage 3** only if `net_full`:
- clearly beats `ctl_mask_e120` (bootstrap lower95 > 0), AND
- has pooled IoU≥0.5 ≥ 0.62, AND
- passes quality.

**FLAT CURVE** (reported):
- pooled IoU≥0.5 of `net_full` − `net_q` < 0.03, AND
- `net_full` < `ctl_mask_e120` + 0.05.

If the curve is flat, or the continue rule fails, stop: report a negative result and train no further networks.

**Also reported:** the ablation results; whether `abl_none` meets the continue rule (generation without gradients); and `net_full` vs `oracle_ds`.

## Resources

- **Training:** 3 GPU jobs (curve, extra full seeds, ablations), each 1× L40S, 3 h walltime. Estimate about 1 h each.
- **Dev evaluation:** 3 jobs (one per replicate), each about 30 min, and they need the teacher only for the `oracle_ds` and `b_mask` rows.
- **Total:** about 4.5 GPU-h, ceiling 9.
