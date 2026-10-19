# E10 held-out confirmation

**Outcome: full_guidance_only.** The frozen five-time guidance window passes confirmation. No registered single-intervention setting passed all development gates, so the protocol stops response work under that premise and calls for a bounded guidance/novelty decision review. This is not evidence that all possible single-intervention schemes are impossible.

Job8193396 completed with scheduler failed0/exit0, one allocated NVIDIA L40S on scc-j09.scc.bu.edu. Start 2026-10-19T18:31:43-04:00, end 2026-10-19T19:01:09-04:00, 1766s (29m 26s;0.490556 GPU-h). Executed clean fed13211fd9d656f9140e39ec2de1683acac7fb0.

Unchanged choice: **window-1-0.30**, five teacher evaluations674/629/584/539/494 within one interval, nominal eta0.30 (0.06 per nudge). No fallback or reselection. Same calibration thresholds; confirmation128 prompts × three fresh seeds8111/8117/8123, selected/unguided/independent reference (1152 images). Only the authorized confirmation split was opened; official test data were not accessed.

CSR **70.57% ± 3.93pp**, versus unguided **16.67% ± 3.16pp**; paired gain53.91pp. Values are mean ± sample std across three generation seeds. CSR is a fixed external detector proxy, not human validity. CLIP/Inception gates are the registered proxies, not proof of all aspects of image quality.

| Gate | Observed | Rule | Pass |
|---|---:|---|---|
| Absolute CSR | 0.705729167 | >=0.300000000 | yes |
| Paired CSR gain | 0.539062500 | >=0.100000000 | yes |
| Pooled CLIP ratio | 0.985403743 | >=0.950000000 | yes |
| KID excess | 0.001971027 | <=0.006848151 | yes |

| Seed | Selected CSR | Unguided CSR | Gain |
|---|---:|---:|---:|
| 8111 | 0.742187500 | 0.171875000 | 0.570312500 |
| 8117 | 0.664062500 | 0.195312500 | 0.468750000 |
| 8123 | 0.710937500 | 0.132812500 | 0.578125000 |

Authorized opening time 2026-10-19T22:32:41.444072+00:00, selection SHA `da781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388`, confirmation-file SHA `c51658af217752d208ec85a095914c36dd8a262485c83149bd497432a37e4f09`. Immutable confirmation/report and complete per-seed diagnostics are linked by hashes in [confirmation-summary.json](confirmation-summary.json). All33 development settings remain in [development-summary.md](development-summary.md), with the original reports archived.

Existing warn-only Flash/memory-efficient attention nondeterminism and unused caption_projection.y_embedding checkpoint-key warnings remain disclosed. Actual interrupted CUDA resume remains untested. No new model calls, sampling, evaluation, jobs or protected-data reads were performed during status collection.

**Next:** bounded decision/novelty review. Do not automatically train a response model, expand the grid, reselect from confirmation or submit a follow-on experiment.
