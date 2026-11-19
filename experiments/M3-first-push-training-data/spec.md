# M3: training data for a learned first push (Stage 1)

Registered before implementation and before any run, on branch `M3-learned-push-pipeline` from `main` fb9a7d1 (A13 merged). This is Stage 1 of the staged plan approved by the user and reviewed by fable-driver, with its amendments adopted.

**Deviation from AGENTS.md.** The user asked for all stages to be built before any run starts. So this branch carries the registered specs of M3, E28, E29 and E30 together; one branch per unit is the normal rule. Every unit's runs still need the user's approval and stop at the unit's registered rule. The teacher and the students are frozen, and nothing is trained in M3.

## Prompt pool (train2017, disjoint from every test set)

- **Rule:** the project's eligibility rule, `pixart/annotations.records` (POLICY unchanged, seed 20261017), applied to COCO **train2017**:
  - `instances_train2017.json` is read from `data/coco2017-annotations/annotations_trainval2017.zip`;
  - `captions_train2017.json` and `captions_val2017.json` are read from disk;
  - the call is `records(train=captions_val, captions=captions_train, instances=instances_train)`, which satisfies the function's train/validation image-disjointness check.
- **Selection:** the first N = 4,096 shuffled eligible rows.
- **Asserted in code:** no pool `image_id` appears in `instances_val2017` images. Every dev, fresh and confirmation set is drawn from val2017, so this covers them all. The confirmation file is never opened.
- **Held out:** the last 10% of the pool by index (rows 3,687 to 4,095) are fit-check prompts and are never trained on.

## Examples

**Per prompt:**
- **2 noises:** `noise_seed('m3_train', k, row)`, k = 0, 1. This is a new namespace, separate from the dev noises.
- **2 boxes:**
  - the real box;
  - one alternative box of the same width and height, at a position drawn with `random.Random(sha256('M3|alt|<image_id>'))`, accepted only if IoU < 0.3 with the real box (up to 200 tries). If no position qualifies, there is no alternative box, and this is flagged.

That gives up to 16,384 examples.

**Student assignment:** prompt i uses the E12 TDM student of replicate `(i mod 6) mod 3`. The data is built in 6 shards, shard k = prompts with i mod 6 = k, run with replicate k mod 3. So the network sees all three frozen students.

**Stored per example** (fp16 arrays; computations reuse E25–E27 code):
- the noise seed, a real/alternative flag, and the box;
- the student 674 state, x^s_674 = plain student step from z;
- the student clean estimate after step 1, ĉ_s = (z − σ₈₉₉ ε) / α₈₉₉;
- the student box-energy gradients, at z (t = 899) and at x^s_674 (t = 674) (`WallBackend.grad`);
- the student object attention at 674 (Capture; 32 × 32 upsampled to 64);
- the box mask at grid 64;
- the edit region M (`anchored.edit_region`);
- the target d = window-0 (η 0.06) guided − unguided teacher state at 674, from z, for that box (E24–E26 rule);
- the teacher box energy at 674, for the guided and the unguided state (teacher cross-attention; no detector).

**Stored per prompt:** the T5 token embeddings (120 × 4096, fp16), the attention mask, and the object token indices.

## Pilot, then the full build

- **Pilot:** the first 64 pool prompts, replicate 0, one job.
- **Pilot report:**
  - seconds per prompt and per teacher pair, and bytes per prompt;
  - the distribution of the teacher's box-energy drop (unguided − guided at 674), split by real and alternative box;
  - the fraction of prompts with an alternative box;
  - an extrapolated GPU-h and disk total for N = 4,096.
- **Full build:** 6 shard jobs. Each is resumable: it writes one atomic file per prompt and skips files already done.
- **Scale-up rule:** if the pilot extrapolation exceeds 12 GPU-h, report to the user before the full build. Below that, the user's "start runs" covers it. If budget is spare, add prompts, not noises (fable-driver review).

## Resources (estimate, replaced by the pilot)

About 1.5 s per teacher pair, 4 guided and 2 unguided runs per prompt, plus student passes. That is about 8 GPU-h for 4,096 prompts and about 7 GB on disk. Jobs run on 1× L40S each, 8 slots, 3 h walltime, with email on begin/end/abort.
