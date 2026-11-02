# Project relocation: cs599bg

Repository: `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation`.
The previous cs505am project location is inaccessible. The move preserved Git history, saved development results and the offline review gallery.

## What was repaired

Generated virtual-environment activation files, executable shebangs and the editable package path now name the new repository. Runtime data/results/runs/environment/third-party symlinks in the three frozen execution checkouts now reach the migrated files. Frozen checkout source, original scientific JSON/PNGs/checkpoints and registered thresholds were not rewritten. Backups, old symlink targets and the full audit are under `results/CHORE1-project-relocation/`.

In an already-open terminal, reactivate the environment to replace inherited old PATH/VIRTUAL_ENV values:

```bash
cd /projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation
source .venv/bin/activate
```

For future approved PixArt commands, use `.venv-t2i/bin/activate` and `PYTHONPATH="$PWD/src"`, as in the versioned SCC scripts. No dependencies were installed or upgraded.

## Model cache restored

The original pinned cache has been restored inside the ignored repository directory `hf_cache/`: teacher, detector, CLIP, original M2 GAD/TAESDXL and frozen Inception. Every file was authenticated against its original SHA256 or pinned Git/LFS object hash. See [generated restoration record](cache-restoration-result.json) and the [registered file plan](cache-restoration-plan.json). No weights were initialized or used for inference/training.

Already-open terminals still inherit the old HF_HOME until you update them. From the new repository folder run:

```bash
export HF_HOME="$PWD/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
```

Pass this HF_HOME explicitly to any separately approved future SCC job. No user shell profile or credentials were edited. The one-core downloader preserves partial transfers and atomic per-file progress; it is safe to resume with the identical registered plan/code/cache. Never replace the original scientific manifests to change their old cache paths; use explicit relocation mappings.

## Saved results and historical provenance

Historical manifests intentionally retain original absolute paths and hashes. They describe their original execution and must not be mass-replaced. The relocation audit maps those roots while reading the unchanged files. Large tensor/weight files receive readability/size checks only; normal archives, including the offline review ZIP, receive streaming SHA256 checks. Official test and confirmation archives are not opened.

The manual-review HTML is self-contained except for its relative `images/` directory and remains usable at `results/A8-e11-placement-reassessment/review/index.html`. Its portable ZIP is beside it. The E12 final report remains under `experiments/E12-pixart-student-baselines/final-report/`.

Historical formal loaders can still reject relocated path/config fingerprints. This is intentional provenance protection: do not rewrite checkpoints or repin closed experiments to bypass it. Use their original execution checkout and separately approved, explicitly mapped reconstruction if a rerun/resume is ever needed. No historical rerun/resume was attempted here.

## Recheck the migration

The following is metadata/hash verification only; it does not run a model:

```bash
TMPDIR=/tmp PYTHONPATH=src .venv/bin/python scripts/e8_cpu_guard.py --cores 2 \
  --module scripts.active.audit_project_relocation -- \
  --old-root /projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation \
  --verify-saved
```

For an existing migrated cache add both `--old-cache-root <original-HF_HOME>` and `--cache-root <existing-new-HF_HOME>`. An inaccessible/missing file produces `needs_attention` and exit2; it is not silently ignored. `--apply` is reserved for backed-up generated-environment/symlink repairs and is idempotent after successful repair. Its backup ledger retains all batches. Original generated-file bytes live under `backups/files/`; symlink preimages live in `backups/repairs.json`.

## Future SCC allocation selection

`cs599bg` exists and the current account is listed in its ACL. Future E12 queue CLI submissions require an explicit `--project cs599bg`. New queue/job records retain that project; resuming a partial registry with a different or unrecorded project is rejected. Historical queue/job records are preserved. Direct qsub calls must explicitly pass the approved `-P <project>`; retained historical scripts may document their original allocation. This document is not approval to submit or reopen completed experiments.

## Final batch verification

The complete277-test static/synthetic suite passed in CPU-only job8399826 on a separate compute node, with one-core worker/BLAS/inter-op1. Scheduler failed0/exit0,254sallocation,16GiBrequested,maxvmem8.762G; no desktop full-suite rerun. See [generated final verification](final-verification.json). Model cache files were authenticated during restoration; six historical training checkpoints have not received a new fullhash/resume/GPU check.
