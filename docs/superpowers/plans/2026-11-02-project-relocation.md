# Project relocation repair plan

**Goal:** Verify the moved repository and repair relocation-only runtime plumbing without changing scientific inputs or provenance.
**Unit:** CHORE1-project-relocation, from main e906330. Destination: `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation`.
**Architecture:** Isolated metadata-only utility plans and backs up generated-environment edits and runtime symlink repairs. Explicit prefix mapping verifies historical references without rewriting manifests or loading tensors. Future SCC queue submissions explicitly select their project; no submissions here.
**Constraints:** No dependencies, scientific runs, model construction/downloads, test/confirmation archive access, provenance rewriting, file deletion or push. Sequential two-core affinity/BLAS/inter-op1 for tests/smokes. Missing external HF cache remains a reported blocker until its user-selected location is known.

- [ ] Tests first: safe prefix mapping; generated-environment repairs/backups/idempotence; runtime symlinks; input mismatch rejection; saved-file hash checks without tensor loading.
- [ ] Implement isolated relocation utility/CLI; preserve original reports/configs/checkpoints and frozen execution source.
- [ ] Require explicit SCC project on future E12 CLI submission, preserving historical submission records.
- [ ] Apply backed-up local repairs. Verify both environments/entrypoints, worktree links and readable saved A8/E12 artifacts through root mapping; no large-checkpoint hashing or model calls.
- [ ] Full suite, static/shell checks and fresh review. Verify offline gallery hashes; record missing cache/GPU/large-weight validation limits.
- [ ] Update UPDATES.md, commit and merge locally; verify merged state. No jobs.
