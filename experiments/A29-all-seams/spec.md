# A29: border seams for every row that edits inside a region

Branch `A29-all-seams` (A28 plus the merged A25 branch). The measures are descriptive and the same as A25.

**Why:** the user wants the border columns in both main-results tables filled for every row that uses an edit region, with "n/a" elsewhere.

**Rows:**
- **No edit region, so "n/a":**
  - teacher with no guidance;
  - teacher with box guidance (runs A and B);
  - student self-guidance.
- **Reference:** the plain student.

**Stage 1 (GPU): regions.** For each test row, each method is run through its own generator, with the noise verified against the hash stored with its test-set image. The run stops at the method's first "Mark edit region" frame, and that region is kept (`regions.region_of`). Methods:
- **Run B:** `combo_early_n2_e030_p075` ("no later nudges"), `combo_late_n2_e030_p075_rmask` ("no early nudges"), `teacher_fenced`, `teacher_anchored`.
- **Run A:** `runa_push_p075_nolate` (learned push only), `teacher_runa_fenced`, `teacher_runa_anchored`.
- **Checks:** `combo_full_n2_e030_p075_rmask` and `runa_push_p075` must reproduce the A25 regions MB and MA.

**Jobs:** 12 (4 shards × 3 replicates), 1× L40S each. Teachers run only until they mark the region (about 6 of 20 steps), estimated 30 min per job (about 6 GPU-h in total).

**Stage 2 (CPU):** the A25 measures (8 px bands; edge ratio and colour step against the plain student; prompt-cluster bootstrap), applied to each method with its own region.
