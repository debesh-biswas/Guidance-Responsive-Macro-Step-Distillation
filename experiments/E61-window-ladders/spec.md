# E61: full ablation ladder for shifted window D (later B, C, E)

Branch `E61-window-ladders`, from `main` `9a9df4f` (E56–E58 and E60 merged).

User (2026-12-08): "lets run full ladder for d first" (B, C, E may follow; the whole-image push is dropped).

## Rows (fixed now)

**Window D:** the 18 window-F ladder rows (`E57_ROWS`, run-A recipe), each run with window D's own push networks (`results/E60-shifted-window-students/models/D/big_all_s{replicate}`).
- Prefix: `winD_ladA_*`.
- **Not rerun:** the two rows without a push (2-ii nudges only, and 7·2-ii). They do not use the network, so they are identical to window F's E57 rows and are shared.
- **Added:** `ladA_7_3a`, 3-i with one background copy before step 4 (the level-7 rule). Window F's version came from E47.
- **Already in E60:** 2-i (`winD_runa_push_p075_nolate`) and 3-i (`winD_runa_push_p075`).

That makes 17 new rows.

## Rows, prompts, measures

E38 test rows: 1,024 prompts × 3 replicates, 4 shards (as E57). Each job also saves `regions61.npz`, each row's own edit region, for the border seams.

**Summaries:** `push-aggregate`-style table, pooled realism, background kept vs `tdm_plain`, and seams.

This unit is descriptive; no decision rule. It reports how each ladder step behaves for window D next to windows A and F.

## Compute

12 jobs × about 75 min (E57 measured 74–78 min), 1 L40S each, h_rt 3 h, mail bea. **About 15 GPU-h.**

The jobs are split between projects `cs599bg` and `bu-mlb` (user-approved). The project used for each job is recorded in `JOB_LOG.md`.

## Extension (2026-12-08, user: "lets do ladder for all remaining. Split between two")

Windows E, C and B get the same 17 rows with their own networks (`E61_METHODS[w]`), the same rows and measures, 12 jobs each, submitted in the order E, C, B. That's 36 jobs, about 45 GPU-h. Projects alternate as for D.
