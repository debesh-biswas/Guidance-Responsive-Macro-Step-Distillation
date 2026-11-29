# A15: KID and masked KID intervals on the E35 confirmation rows (+ E36 rule fixed in advance)

Branch `A15-confirm-masked-kid`, from `main` 2c8421a (E35 merged). Registered before its job. No images are generated and nothing is trained. User: "do", for both steps proposed after E35: (1) this interval check, and (2) an M1-relative final test.

## Question

On STUDY1 rows 256–511, E35's `combo_full_n2_e030_p075` scored masked KID 0.00751 and M1 scored 0.00811. Both are above the dev-derived 0.0073 limit. Is the selected method's background cleaner than M1's, tied with it, or worse, once prompt-level uncertainty is included?

## Data (read only)

- **Rows:** E35 Stage 2 stores (`results/E35-background-protected-combination/confirm-replicate-{0,1,2}`), 256 rows × 3 replicates.
- **Student:** `tdm_plain`, M1 and `combo_full_n2_e030_p075`.
- **Teacher:** `original_guided`, with `reference` and `original` as the KID reference sets.

## Method

The A13/A14 method (`pixart/kid_ci`), unchanged, with the same pipeline checks:
- the stored-feature cosine gap is ≤ 0.001;
- masked KID reproduces the E35 Stage 2 value, 0.0075099, read from `confirm-report.json` (within 1e-6).

**Reported:** points, 95% intervals, the position relative to the limits, and the paired difference vs M1. This is a report only: the E35 `not_confirmed` decision stands.

## E36 rule, fixed here before A15 runs (so A15 cannot influence it)

E36 tests the frozen `combo_full_n2_e030_p075` once on STUDY1 rows 512–767 (× 3 replicates). The teacher stores, `tdm_plain` and M1 are generated in the same jobs.

**SUCCESS** requires all four:
1. **Placement:** pooled IoU≥0.5 − M1, paired prompt-cluster bootstrap (10,000 resamples, seed 19), lower95 > 0;
2. **CLIP:** pooled CLIP ratio ≥ 0.95;
3. **KID:** mean KID excess ≤ 0.006848;
4. **Background non-inferiority to M1:** masked KID (selected − M1), by the `kid_ci` paired bootstrap, has upper95 ≤ **0.002**.
   - The margin is about 25% of M1's fresh masked level. It would have rejected E34's selection (A14: +0.0026, upper95 +0.0049).
