# Project relocation repair plan

**Goal:** Verify the moved repository and repair relocation-only runtime plumbing without changing scientific inputs or provenance.
**Unit:** CHORE1-project-relocation, from main e906330. Destination: `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation`.
**Architecture:** Isolated metadata-only utility plans and backs up generated-environment edits and runtime symlink repairs. Explicit prefix mapping verifies historical references without rewriting manifests or loading tensors. Future SCC queue submissions explicitly select their project; no submissions here.
**Constraints:** No dependencies, scientific runs, model construction/downloads, test/confirmation archive access, provenance rewriting, file deletion or push. Sequential two-core affinity/BLAS/inter-op1 for tests/smokes. Missing external HF cache remains a reported blocker until its user-selected location is known.

- [x] Tests first: safe prefix mapping; generated-environment repairs/backups/idempotence; runtime symlinks; input mismatch rejection; saved-file hash checks without tensor loading.
- [x] Implement isolated relocation utility/CLI; preserve original reports/configs/checkpoints and frozen execution source.
- [x] Require explicit SCC project on future E12 CLI submission, preserving historical submission records.
- [x] Apply backed-up local repairs. Verify both environments/entrypoints, worktree links and readable saved A8/E12 artifacts through root mapping; no large-checkpoint hashing or model calls.
- [x] Full suite, static/shell checks and fresh review. Verify offline gallery hashes; record missing cache/GPU/large-weight validation limits.
- [ ] Update UPDATES.md, commit and merge locally; verify merged state. No jobs.

## Authorized cache restoration

User explicitly authorizes re-downloading the missing model cache. Restore only the original pinned teacher/detector/CLIP plus original M2 GAD andTAESDXL snapshots and frozen Inception file. docs/operations/cache-restoration-plan.json records32 HFfiles(25,064,555,663bytes) plus atmost150MiBInception; expected10–40min,zeroGPUhours,newignoredhf_cache directory. Onecore/onefile atatime,publicanonymous downloads,disableXet/implicit token lookup,per-file atomic progress andvalidated resume. Verify everyfile against original SHA256 or pinned Git/LFS object hash; preserveoriginal scientific manifests. No dependencies/models/inference/training/jobs. Do not repeat full-suite tests on the fragile desktop; report remaining integration verification.

Cache restoration completed with33authenticated files. Metadata preflight andall10,501mappedreferences pass. First269tests completed; laterrepeatedsuiteinterrupted. Fournewstaticcachetests pass separately. Finalcombinedsuite andmerge remain deferred ratherthan risk anotherdesktop crash; no batchjob was submitted.

## Authorized final CPU batch verification

User explicitly saysrun it after proposed separateCPU verification job. Use2slots×8G=16GiB host,zeroGPUs,1hceiling,onecoreworker/BLAS/inter-op1,offlineimmutablecheckout,emailabe. Expected5–10min afterqueue. Fourstaticrunnerfixtures verifytruthful success/failure,empty-suite refusal,classsetup errors andfailedaffinitypostcheck; no localfullsuite. RegisterrealjobID before releasing heldsubmission. User's explicitauthorization overridesstale manual-only SCC reachability statementforthis job. Mergeonlyaftercompletepassingresult andschedulerexit0; preservefrozeninputs/backups/worktrees,neverpush/delete.

Useralso requests expandedFID+KID andIoU≥.50/.30/.20/.15 scorecard. Finish/mergeCHORE1 first,thenregister separateA9 saved-outputanalysis; preserveoriginalgates andlabelteacher-reference distances explicitly. Scope clarificationpending (recommendedbothE11/E12). No newgeneration ortraining.

FinalCPUjob8399826 completed all277tests withzero failures/errors andschedulerexit0. Source4f7013866da9d0a0006e52f6bc280b4375452456 unchanged sinceexecution. Request2slots/16GiB,noGPU; workeronecore. Account254s. Readyforlocalmergewithsource-tree comparison,withoutrepeatingthefullsuiteonthedesktop.
