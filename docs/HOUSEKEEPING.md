# Housekeeping record (planned and done 2026-12-05)

## Status
- **1. Done:** merged into `main` (`66ae677` E45, `bf7f821` A24, `dc7ca16` A29 stack). Full suite: 519 tests OK, 1 skipped (`.venv`).
- **2. Done:**
  - 85 pending JOB_LOG rows filled from their logs;
  - E45–E50 final numbers recorded in `UPDATES.md` (2026-12-05 housekeeping entry).
- **3. Done:**
  - 192 job logs copied to `runs/scc-logs/<worktree>/`, with counts verified;
  - 26 finished worktrees removed;
  - shared folders (results, data, hf_cache, third_party, environments) checked intact afterwards.
- **4. Done:** `scripts/results_index.py` writes `docs/RESULTS_INDEX.md` (47 rows).
  - Old configs were left unchanged, because their hashes guard runs. The teacher families of old units live in the script.
  - New units set `teacher_guidance` in their config.
- **2026-12-06 round (done):**
  - merged `E51-sphere-guided-teacher` (`ed2ce91`, carrying E51, E52, E53) and `A30-sphere-animation-traces` (`9e51ca0`) into `main`;
  - full suite: 528 tests OK, 1 skipped;
  - 68 more job logs archived to `runs/scc-logs/`;
  - 6 more worktrees removed (only `main-merge` remains);
  - results index regenerated (50 rows), with method families renamed to the deck's names ("training-free layout control" / "spherical Gaussian constraint").
- **Loose files (2026-12-06, user: "gitignored"):** the user's notes were moved into `notes/` (git-ignored): `context.md`, `conversation.md`, `presentation.md`, `survey.md`, `sidechat-md`, `research_notes/`, and the 2025-11 .pptx. `.codex/` (Codex hooks/skills, must stay at the root) is ignored in place. `graphify-out/` is unchanged.
- **Old branches (2026-12-06, user: "leave first. delete old"):**
  - `M4-sd15-transfer-backend` is kept unmerged. Its jobs all failed; it is the starting point for the SD 1.5 plan item.
  - `W4-m1-results-writeup` was deleted (tip `21d583f`, recoverable from the reflog for a while).
- **5. Open:** the user's loose files (needs the user's answer); `M4` and `W4` branches (needs the user's decision).

## Original plan (as written before the work)

Nothing in this list has been changed yet. Rule for every step: don't touch `results/`, `data/` or `hf_cache/` contents, the running job's worktree (`.worktrees/E51-execution-d009af1`), or the user's uncommitted files and `AGENTS.md` edits.

## 1. Bring `main` up to date

`main` stops at `53efd21` (A22 merge). Everything since lives on branches.

**Merge, in this order** (in a separate worktree on `main`; the main checkout is on `E50-run-b-push-only` with the user's uncommitted files):

1. `E45-run-a-push`: the run-A push network. Its 3 commits (spec, targets and training, job log) are not in any later branch.
2. `A24-pooled-realism`: pooled realism gap for all rows. Its 3 commits are not in the stack.
3. `A29-all-seams`, which already contains:
   - A23 (animation traces);
   - A25 (seams; merged into it, conflicts resolved);
   - A27 (hydrant students);
   - A28 (hydrant teachers);
   - E46–E50 (run-A evaluation, variants, run-B completion, background-kept nudge sets, push only).

**Conflicts to expect:** `UPDATES.md`, `JOB_LOG.md`, `src/guidance_benchmark/pixart/response_unet/run.py` (`PUSH_UNITS`, `push_parts`, dispatch) and `tests/pixart/test_push.py`. Keep both sides. A25 into A29 was resolved this way before; see commit `57f4f7e`.

**After merging:**
- run the full suite (`scripts/e8_cpu_guard.py --cores 2 --tests`);
- record the merge commits in `UPDATES.md`.

**Do not merge yet:**
- `E51-sphere-guided-teacher`: running; merge after its stages finish.
- `M4-sd15-transfer-backend` (SD 1.5 + LCM-LoRA transfer backend, 6 commits, last 2026-12-01): decide with the user whether it is still part of the plan (Dec 1–7 SD 1.5 item).
- `W4-m1-results-writeup` (old M1 write-up draft, 2026-11-11): likely superseded; ask the user.

## 2. Records still missing before or with the merge

Check each unit's `UPDATES.md` and `JOB_LOG.md` entries, and set the job rows still marked "pending" to their real outcome:
- **E45, E46, E47, E48:** results were aggregated into `results/deck-builder/e46_48.json` but never written up as final reports in their branches.
- **E49, E50:** CPU summaries are noted only in the A27 `UPDATES.md` entry. Add them to their own records:
  - E49: no674 67.1% in box / realism gap 3.75 / background kept 0.68; no449 72.8 / 3.93 / 0.68; nolate 61.9 / 3.66 / 0.68;
  - E50: 58.6 / 3.12 / 0.44.
- **A26 (run-B push-only trace):** completed (job 9082559); check that its record says so.
- **A29:** the teacher seams were rerun against the unguided teacher (`seams-teachers.json`); the first `seams.json` teacher rows are superseded. Already recorded on the A29 branch.

## 3. Job logs inside worktrees (provenance, must be kept)

180 SCC logs live in `.worktrees/*/runs/`. Removing a worktree deletes its logs.

**Plan:** copy every `.worktrees/<name>/runs/*.o*` to `runs/scc-logs/<name>/` (`runs/` is git-ignored), check the counts match, then remove the finished worktrees.

| Worktree | Logs |
|---|---|
| A16-execution-23aa801, A16-execution-f1b5708 | 1 + 1 |
| A18-execution-f2097a0, A21-execution-35b8646 | 1, 1 |
| A23-execution-624c931, A23-execution-af2ed73 | 1 + 1 |
| A25-execution-3966fe2 / 6da859a / c263eae | 12 / 12 / 8 (includes approval failures) |
| A27-execution-9aaaaba, A28-execution-26b9a8f | 1, 1 |
| A29-execution-b65e811 | 12 |
| E41–E44, E46–E49 execution worktrees | 12 each |
| E45-execution-408db45 | 15 |
| E50-execution-2627dd3 | 13 |
| M4-execution-860e156, M4-execution-e0e6efa | 2, 1 |
| E51-execution-d009af1 | 1 (running; keep) |

**Branch-edit worktrees** (`A25-branch-edit`, `A27-branch`, `A28-branch`, `A29-branch`): remove after their branches are merged. Keep `E51-branch`.

Total `.worktrees` size is about 1.2 GB.

## 4. Organize results without moving them

Code reads `results/<unit folder>` directly (`run.py` `PUSH_UNITS`, `regions.py`, `seams.py`, `kid_pooled.py`, `bg_paired.py`), so the folders must keep their names.

- **Add `docs/RESULTS_INDEX.md`,** generated by a script, with one row per `results/` folder (47 now):
  - unit;
  - what it tested (from `experiments/<unit>/spec.md`);
  - teacher guidance family;
  - commit;
  - status (complete / failed / superseded);
  - link to its report.
  - Mark `A16-generation-traces-mismatch-9062766` and `A23-animation-traces-failed-9078766` as failed runs kept for the record.
  - Mark `deck-builder` as a deck-build helper, not an experiment.
- **Add a `teacher_guidance` field** to each experiment `config.json` (new units at least, older ones in the index):
  - `box_attention_runA` (window-1-0.30, steps 6–10);
  - `box_attention_runB` (window-0-0.30, steps 1–5);
  - `spherical_constraint` (E51 onward);
  - `none`.
- **Spherical-constraint follow-ups:** they use the same convention (`experiments/E5x-.../`, `results/E5x-.../`), with stage 2 (data, push network, student) as its own unit. The index then lists the two teacher families side by side.

## 5. Loose files in the project root (user-owned; ask first)

**Untracked:** `context.md`, `conversation.md` (keep uncommitted), `presentation.md`, `survey.md`, `sidechat-md`, `research_notes/`, `Box guidance in fast diffusion models.pptx`, `.codex/`, `graphify-out/`.

**Option:** move them to a git-ignored `notes/` folder. Only with the user's OK. `graphify-out/` stays where the graphify rules expect it.

**Tracked but old-looking:** `agent-prompt-housekeeping-and-pixart.md`, `STAGES.md`, `Writeup.md`. Ask the user before moving them to `docs/archive/`.

**Uncommitted `AGENTS.md` edits:** user's; never touch.

## 6. Order when the user says go

1. Steps 1–2 (merges and records), then the full test suite.
2. Step 3: copy logs, verify, remove finished worktrees.
3. Step 4: index and config fields.
4. Step 5: only with the user's answers.
5. After E51 finishes: record it, merge it, and add it to the index.
