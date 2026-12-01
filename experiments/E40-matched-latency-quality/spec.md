# E40: matched-latency confirmation against quality-passing M1 variants (run once)

Branch `E40-matched-latency-quality`, from `main` 4703de2 (E39 merged). User: "do 1".

## Why

**The E39 item-1 rule failed on a tie with M1 n4.** M1 n4 (0.83 s) matched the method's placement (77.5 vs 77.3) but broke every quality limit:
- CLIP 0.889;
- KID 0.0124;
- masked KID 0.040.

The rule had not required competitors to pass quality. It is corrected here, before any data. The M1 ladder also gains gentler variants (smaller η), so more nudges can be spent without the quality collapse. This makes the comparison fairer to M1.

## Rows

train2017 pool rows 14,336–15,103 (`pushdata.train_pool(15104)[14336:]`), 768 new images in 3 shards of 256, × 3 replicates (noise seeds 9203/9209/9221).
- **Asserted:** prefix stability vs `train_pool(14336)`, and no image overlap with the first 14,336 pool rows (push training, E38, E39).
- **Same-source caveat** as E38/E39.

## Generated in the same jobs

- **teacher:** `original`, `original_guided`, `reference`;
- **student (TDM):** `tdm_plain`; the method `combo_full_n2_e030_p075_rmask` (frozen, E38);
- **the M1 ladder** (nudges at 899/674/449):
  - n2 η 0.06 (M1);
  - n3: η 0.04, 0.06;
  - n4: η 0.03, 0.045, 0.06.

**Then** `kid_ci --unit e40` pools the 3 shards for all student methods, with the usual pipeline checks.

## SUCCESS (all required)

1. **Method quality (E36 rule):**
   - pooled CLIP ≥ 0.95;
   - KID excess (`kid_ci` point) ≤ 0.006848;
   - masked KID − M1 (n2) upper95 ≤ 0.002.
2. **Competitors.** A ladder variant v is a **competitor** if both hold:
   - its mean generation seconds L_v ≥ the method's L (measured in these jobs);
   - it passes the project quality limits (point estimates): pooled CLIP ≥ 0.95, KID excess ≤ 0.006848, masked KID ≤ 0.0073.
3. **Beat every competitor:** the method − v pooled IoU≥0.5 must have paired bootstrap (10,000 resamples, seed 19) lower95 > 0.

**Outcome:**
- `confirmed` if 1 holds and 3 holds for every competitor. If there is no competitor, the outcome is `confirmed`, reported as "no M1 variant at ≥ equal latency passes quality".
- Otherwise `not_confirmed`.
- If the pipeline checks fail, `invalid`.

**Also reported:** every variant's latency, IoU, quality, and IoU/masked-KID difference vs the method.

## Resources

- **Generation:** 9 jobs (11 image types × 256 rows; about 45–55 min each).
- **Intervals:** 1 `kid_ci` job (h_rt 5 h).
- **Total:** about 9–10 GPU-h. 768 rows were chosen instead of 1,024 to stay near the ~6–8 GPU-h quoted to the user, after adding the gentler variants.
- Jobs use 1× L40S and 8 slots, with email bea.
