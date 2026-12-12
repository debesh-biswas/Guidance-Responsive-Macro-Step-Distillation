# SCC Job Log

Record every formal SCC job here. Add the submission details when the job is
queued and fill in the end time, actual runtime, execution host, GPU model, exit
status, and report paths after it leaves the scheduler.

## E20 GAD-trained response adapter (branch E20-gad-trained-response-adapter)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8547553|Replicate 0 pilot (seed 9601): 4,160 GAD pairs, GAD U-Net, 6 GAD methods; commit 65f2131, checkout .worktrees/E20-execution-65f2131|2026-11-10|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|ran 178 s|NVIDIA L40S / **failed**: UnboundLocalError (run flag shadowed); no outputs; moved to replicate-0-failed-8547553|
|8547709|Replicate 0 pilot resubmitted from fixed commit 36367fb, checkout .worktrees/E20-execution-36367fb|2026-11-10|same as 8547553|ran 4235 s|NVIDIA L40S / replicate_completed|
|8551459|Replicate 1; same commit/checkout as 8547709|2026-11-10|same|ran 3938 s|NVIDIA L40S / replicate_completed|
|8551461|Replicate 2; same commit/checkout as 8547709|2026-11-10|same|ran 4042 s|NVIDIA L40S / replicate_completed|

## E21 teacher-free response inputs (branch E21-teacher-free-response-inputs)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8547689|Replicate 0 pilot (seed 9601): student inputs for 4,160 E19 pairs, 3 U-Nets, 4 live methods; commit f898230, checkout .worktrees/E21-execution-f898230|2026-11-10|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|ran 1409 s|NVIDIA L40S / replicate_completed|
|8551460|Replicate 1; same commit/checkout|2026-11-10|same|ran 1393 s|NVIDIA L40S / replicate_completed|
|8551462|Replicate 2; same commit/checkout|2026-11-10|same|ran 1296 s|NVIDIA L40S / replicate_completed|

## E34 softened combination (branch E34-softened-combination)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8995786|E34 Stage 1 dev grid, replicate 0 (18 methods); commit db1113c, checkout .worktrees/E34-execution-db1113c|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 1085 s; replicate_completed|
|8995787|E34 Stage 1 dev grid, replicate 1 (18 methods); commit db1113c, checkout .worktrees/E34-execution-db1113c|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 886 s; replicate_completed|
|8995788|E34 Stage 1 dev grid, replicate 2 (18 methods); commit db1113c, checkout .worktrees/E34-execution-db1113c|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 1027 s; replicate_completed|
|8995948|E34 Stage 2 fresh confirmation, replicate 0 (combo_late_n2_e030_p100 on 256 E22 fresh rows); commit 27665a5, checkout .worktrees/E34-execution-27665a5|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 347 s; replicate_completed|
|8995949|E34 Stage 2 fresh confirmation, replicate 1 (combo_late_n2_e030_p100 on 256 E22 fresh rows); commit 27665a5, checkout .worktrees/E34-execution-27665a5|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 322 s; replicate_completed|
|8995950|E34 Stage 2 fresh confirmation, replicate 2 (combo_late_n2_e030_p100 on 256 E22 fresh rows); commit 27665a5, checkout .worktrees/E34-execution-27665a5|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-28|L40S / 386 s; replicate_completed|

## E32/E33 (branch E32-combined-and-outcome-push)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8992440|E32 dev evaluation, replicate 0 (5 methods); commit 4069d3f, checkout .worktrees/E32-execution-4069d3f|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|failed at startup (~60 s): source fingerprint needed E33 config absent at that commit; moved to replicate-*-failed-startup|
|8992441|E32 dev evaluation, replicate 1 (5 methods); commit 4069d3f, checkout .worktrees/E32-execution-4069d3f|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|failed at startup (~60 s): source fingerprint needed E33 config absent at that commit; moved to replicate-*-failed-startup|
|8992442|E32 dev evaluation, replicate 2 (5 methods); commit 4069d3f, checkout .worktrees/E32-execution-4069d3f|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|failed at startup (~60 s): source fingerprint needed E33 config absent at that commit; moved to replicate-*-failed-startup|
|8992451|E33 pilot: outcome fine-tuning, student 0, 200 examples + 20 held-out; commit db5b48a, checkout .worktrees/E33-execution-db5b48a|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 347 s; replicate_completed|
|8992486|E32 dev evaluation rerun, replicate 0; commit db5b48a, checkout .worktrees/E33-execution-db5b48a|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 305 s; replicate_completed|
|8992487|E32 dev evaluation rerun, replicate 1; commit db5b48a, checkout .worktrees/E33-execution-db5b48a|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 387 s; replicate_completed|
|8992488|E32 dev evaluation rerun, replicate 2; commit db5b48a, checkout .worktrees/E33-execution-db5b48a|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 299 s; replicate_completed|
|8992834|E33 training: outcome fine-tuning of big_all_s0 on student 0 (≤12,000 examples); commit 6a24fe8, checkout .worktrees/E33-execution-6a24fe8|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27/28|L40S; failed after 3816 s: nonfinite_outcome_loss at about 10,500 examples|
|8992835|E33 training: outcome fine-tuning of big_all_s1 on student 1 (≤12,000 examples); commit 6a24fe8, checkout .worktrees/E33-execution-6a24fe8|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27/28|L40S; failed after 2260 s: nonfinite_outcome_loss at about 6,000 examples|
|8992836|E33 training: outcome fine-tuning of big_all_s2 on student 2 (≤12,000 examples); commit 6a24fe8, checkout .worktrees/E33-execution-6a24fe8|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27/28|L40S; replicate_completed, 3622 s, 12,000 examples|

## E31 larger push network (branch E31-larger-push-network)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8755641|E31 extension data shard 0 (prompts 4096–12287 with i mod 12 = 0; student replicate 0); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2783 s; replicate_completed|
|8755642|E31 extension data shard 1 (prompts 4096–12287 with i mod 12 = 1; student replicate 1); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2448 s; replicate_completed|
|8755643|E31 extension data shard 2 (prompts 4096–12287 with i mod 12 = 2; student replicate 2); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2598 s; replicate_completed|
|8755644|E31 extension data shard 3 (prompts 4096–12287 with i mod 12 = 3; student replicate 0); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2596 s; replicate_completed|
|8755645|E31 extension data shard 4 (prompts 4096–12287 with i mod 12 = 4; student replicate 1); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2564 s; replicate_completed|
|8755646|E31 extension data shard 5 (prompts 4096–12287 with i mod 12 = 5; student replicate 2); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2519 s; replicate_completed|
|8755647|E31 extension data shard 6 (prompts 4096–12287 with i mod 12 = 6; student replicate 0); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2432 s; replicate_completed|
|8755648|E31 extension data shard 7 (prompts 4096–12287 with i mod 12 = 7; student replicate 1); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2433 s; replicate_completed|
|8755649|E31 extension data shard 8 (prompts 4096–12287 with i mod 12 = 8; student replicate 2); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2784 s; replicate_completed|
|8755650|E31 extension data shard 9 (prompts 4096–12287 with i mod 12 = 9; student replicate 0); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2647 s; replicate_completed|
|8755651|E31 extension data shard 10 (prompts 4096–12287 with i mod 12 = 10; student replicate 1); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2798 s; replicate_completed|
|8755652|E31 extension data shard 11 (prompts 4096–12287 with i mod 12 = 11; student replicate 2); commit a61b25f, checkout .worktrees/E31-execution-a61b25f|2026-11-18|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-18/19|L40S / 2473 s; replicate_completed|
|8760589|E31 training big_all_s0; commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /8 slots /4 workers /128GiB /h_rt 24h; mail abe|never started|cancelled: mem_per_core=16G selects nodes with ≥16 GB/core; L40S nodes have ~7.8 GB/core, so no node qualified|
|8760590|E31 training big_all_s1; commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /8 slots /4 workers /128GiB /h_rt 24h; mail abe|never started|cancelled: mem_per_core=16G selects nodes with ≥16 GB/core; L40S nodes have ~7.8 GB/core, so no node qualified|
|8760591|E31 training big_all_s2; commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /8 slots /4 workers /128GiB /h_rt 24h; mail abe|never started|cancelled: mem_per_core=16G selects nodes with ≥16 GB/core; L40S nodes have ~7.8 GB/core, so no node qualified|
|8760592|E31 training base_all_s0; commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /8 slots /4 workers /128GiB /h_rt 24h; mail abe|never started|cancelled: mem_per_core=16G selects nodes with ≥16 GB/core; L40S nodes have ~7.8 GB/core, so no node qualified|
|8760594|E31 training big_4k_s0; commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /8 slots /4 workers /128GiB /h_rt 24h; mail abe|never started|cancelled: mem_per_core=16G selects nodes with ≥16 GB/core; L40S nodes have ~7.8 GB/core, so no node qualified|
|8768960|E31 training big_all_s0 (resubmit: -pe omp 16 × 8 GB = 128 GB); commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /16 slots /4 workers /128GiB /h_rt 24h; mail abe|2026-11-19|L40S / 2533 s; exit 0; maxvmem ~93 GB|
|8768961|E31 training big_all_s1 (resubmit: -pe omp 16 × 8 GB = 128 GB); commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /16 slots /4 workers /128GiB /h_rt 24h; mail abe|2026-11-19|L40S / 2307 s; exit 0; maxvmem ~93 GB|
|8768962|E31 training big_all_s2 (resubmit: -pe omp 16 × 8 GB = 128 GB); commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /16 slots /4 workers /128GiB /h_rt 24h; mail abe|2026-11-19|L40S / 2394 s; exit 0; maxvmem ~93 GB|
|8768963|E31 training base_all_s0 (resubmit: -pe omp 16 × 8 GB = 128 GB); commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /16 slots /4 workers /128GiB /h_rt 24h; mail abe|2026-11-19|L40S / 1541 s; exit 0; maxvmem ~93 GB|
|8768964|E31 training big_4k_s0 (resubmit: -pe omp 16 × 8 GB = 128 GB); commit 7712fae, checkout .worktrees/E31-execution-7712fae|2026-11-19|1 L40S /16 slots /4 workers /128GiB /h_rt 24h; mail abe|2026-11-19|L40S / 1438 s; exit 0; maxvmem ~93 GB|
|8991849|E31 dev evaluation, replicate 0 (8 methods); commit 0a8aa9c, checkout .worktrees/E31-execution-0a8aa9c|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 493 s; replicate_completed|
|8991850|E31 dev evaluation, replicate 1 (8 methods); commit 0a8aa9c, checkout .worktrees/E31-execution-0a8aa9c|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 491 s; replicate_completed|
|8991851|E31 dev evaluation, replicate 2 (8 methods); commit 0a8aa9c, checkout .worktrees/E31-execution-0a8aa9c|2026-11-27|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail abe|2026-11-27|L40S / 415 s; replicate_completed|

## M3/E28/E29/E30 learned-push pipeline (branch M3-learned-push-pipeline)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8595801|M3 pilot: 64 train2017 prompts × 2 noises × 2 boxes, replicate-0 student; commit 6ecf2b7, checkout .worktrees/PUSH-execution-6ecf2b7|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12 14:54–15:03 (local)|L40S / 495 s app (setup 150 s); replicate_completed|
|8595940|M3 full build shard 0 (student replicate 0); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2459 s app; replicate_completed, exit 0|
|8595941|M3 full build shard 1 (student replicate 1); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2604 s app; replicate_completed, exit 0|
|8595942|M3 full build shard 2 (student replicate 2); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2518 s app; replicate_completed, exit 0|
|8595943|M3 full build shard 3 (student replicate 0); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2487 s app; replicate_completed, exit 0|
|8595944|M3 full build shard 4 (student replicate 1); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2355 s app; replicate_completed, exit 0|
|8595945|M3 full build shard 5 (student replicate 2); commit de951df, checkout .worktrees/PUSH-execution-de951df|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12|L40S / 2492 s app; replicate_completed, exit 0|
|8752459|E28 training: net_q_s0 (¼), net_h_s0 (½), net_full_s0; commit 9cf0f58, checkout .worktrees/PUSH-execution-9cf0f58|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 317 s; exit 0; only net_q_s0 trained (comma bug)|
|8752460|E28 training: net_full_s1, net_full_s2; commit 9cf0f58, checkout .worktrees/PUSH-execution-9cf0f58|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 717 s; exit 0; only net_full_s1 trained (comma bug)|
|8752461|E28 training: abl_none_s0, abl_n899_s0, abl_n674_s0; commit 9cf0f58, checkout .worktrees/PUSH-execution-9cf0f58|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 523 s; exit 0; only abl_none_s0 trained (comma bug)|
|8753844|E28 training: net_h_s0, net_full_s0; commit 7625062, checkout .worktrees/PUSH-execution-7625062|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 809 s; exit 0|
|8753845|E28 training: net_full_s2; commit 7625062, checkout .worktrees/PUSH-execution-7625062|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 596 s; exit 0|
|8753846|E28 training: abl_n899_s0, abl_n674_s0; commit 7625062, checkout .worktrees/PUSH-execution-7625062|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 1140 s; exit 0|
|8754788|E28 dev evaluation, replicate 0 (11 methods); commit 8598e10, checkout .worktrees/PUSH-execution-8598e10|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|failed after 463 s: AttributeError (method `model` shadowed by the teacher attribute); moved to replicate-0-failed-8754788|
|8754789|E28 dev evaluation, replicate 1 (11 methods); commit 8598e10, checkout .worktrees/PUSH-execution-8598e10|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|cancelled (same bug); moved aside|
|8754790|E28 dev evaluation, replicate 2 (11 methods); commit 8598e10, checkout .worktrees/PUSH-execution-8598e10|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|cancelled before start|
|8755028|E28 dev evaluation rerun, replicate 0; commit 244fc71, checkout .worktrees/PUSH-execution-244fc71|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 697 s; replicate_completed|
|8755029|E28 dev evaluation rerun, replicate 1; commit 244fc71, checkout .worktrees/PUSH-execution-244fc71|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 588 s; replicate_completed|
|8755030|E28 dev evaluation rerun, replicate 2; commit 244fc71, checkout .worktrees/PUSH-execution-244fc71|2026-11-18|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-18|L40S / 591 s; replicate_completed|

## A13 KID uncertainty (branch A13-kid-uncertainty)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8595587|Masked-feature recomputation + KID bootstrap (E27 rows, 3 replicates); commit 43b8ed5, checkout .worktrees/A13-execution-43b8ed5|2026-11-12|1 L40S /8 slots /4 workers /64GiB /1h; mail abe|2026-11-12 14:30–14:32 (local)|L40S / 122 s; exit 0|

## E27 stronger masked-target headroom (branch E27-stronger-masked-target-headroom)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8591487|Headroom oracles, replicate 0 (13 methods); commit de7ee6f, checkout .worktrees/E27-execution-de7ee6f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T15:50:09Z / 16:09:52Z|L40S / 1182 s app; replicate_completed|
|8591488|Headroom oracles, replicate 1 (13 methods); commit de7ee6f, checkout .worktrees/E27-execution-de7ee6f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T15:50:09Z / 16:09:39Z|L40S / 1170 s app; replicate_completed|
|8591489|Headroom oracles, replicate 2 (13 methods); commit de7ee6f, checkout .worktrees/E27-execution-de7ee6f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T16:12:35Z / 16:28:32Z|L40S / 957 s app; replicate_completed|

## E26 masked-B learnability checks (branch E26-masked-b-learnability-checks)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8587786|Learnability checks, replicate 0 (10 methods); commit 396d69e, checkout .worktrees/E26-execution-396d69e|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T06:11:37Z / 06:22:09Z|L40S / 632 s app; replicate_completed|
|8587787|Learnability checks, replicate 1 (10 methods); commit 396d69e, checkout .worktrees/E26-execution-396d69e|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T06:11:37Z / 06:22:22Z|L40S / 645 s app; replicate_completed|
|8587788|Learnability checks, replicate 2 (10 methods); commit 396d69e, checkout .worktrees/E26-execution-396d69e|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T06:11:37Z / 06:21:33Z|L40S / 597 s app; replicate_completed|

## E25 scene-anchored response oracles (branch E25-scene-anchored-response-oracles)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8586167|Stage 0: scene-score validation on rep-0 E24 images; commit 369d14f, checkout .worktrees/E25-execution-369d14f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T04:48:27Z / 04:49:52Z|L40S / 85 s app; completed|
|8586168|Stage 1 oracles, replicate 0 (held on 8586167); commit 369d14f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T04:52:17Z / 05:16:16Z|L40S / 1440 s app; completed|
|8586169|Stage 1 oracles, replicate 1 (held on 8586167); commit 369d14f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T04:52:17Z / 05:16:29Z|L40S / 1452 s app; completed|
|8586170|Stage 1 oracles, replicate 2 (held on 8586167); commit 369d14f|2026-11-12|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T04:52:33Z / 05:15:58Z|L40S / 1405 s app; completed|

## A12 KID layout check (branch A12-kid-layout-check)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8584182|Object-masked KID on saved E24 images (3 replicates, 8 methods); commit 4c8d4a1, checkout .worktrees/A12-execution-4c8d4a1|2026-11-12|1 L40S /8 slots /4 workers /64GiB /1h; mail abe|2026-11-12 / ~10 min|L40S; completed, pipeline and control valid|

## E24 first-interval response oracles (branch E24-first-interval-response-oracles)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8583887|Dev-prompt replicate 0: Stage 0 (3 teacher schedules) + Stage 1 oracles (12 A, 2 B) + references; commit 14941ab, checkout .worktrees/E24-execution-14941ab|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T00:44:29Z / 01:00:18Z|L40S / 949 s app; replicate_completed|
|8583888|Dev-prompt replicate 1: Stage 0 (3 teacher schedules) + Stage 1 oracles (12 A, 2 B) + references; commit 14941ab, checkout .worktrees/E24-execution-14941ab|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T00:44:29Z / 00:59:18Z|L40S / 889 s app; replicate_completed|
|8583889|Dev-prompt replicate 2: Stage 0 (3 teacher schedules) + Stage 1 oracles (12 A, 2 B) + references; commit 14941ab, checkout .worktrees/E24-execution-14941ab|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-12T00:44:40Z / 01:01:53Z|L40S / 1033 s app; replicate_completed|

## E23 quality wall and repair oracle (branch E23-quality-wall-and-repair-oracle)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8580979|Dev-prompt replicate 0: 13 B variants, 4 A oracle methods, references, 3 GAD methods; commit c3fc673, checkout .worktrees/E23-execution-c3fc673|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T22:48:36Z / 23:05:48Z|L40S / 1032 s app; replicate_completed|
|8580980|Dev-prompt replicate 1: 13 B variants, 4 A oracle methods, references, 3 GAD methods; commit c3fc673, checkout .worktrees/E23-execution-c3fc673|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T22:48:36Z / 23:06:01Z|L40S / 1045 s app; replicate_completed|
|8580981|Dev-prompt replicate 2: 13 B variants, 4 A oracle methods, references, 3 GAD methods; commit c3fc673, checkout .worktrees/E23-execution-c3fc673|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T22:48:51Z / 23:06:33Z|L40S / 1062 s app; replicate_completed|

## E22 fresh prompts and student optimization (branch E22-fresh-prompts-and-student-optimization)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8563201|Tuning on the 64 dev prompts, replicate 0 (30 methods: M2/M3/M1 grids + references); commit 556b040, checkout .worktrees/E22-execution-556b040|2026-11-10|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-10T21:08:09Z / 21:35:41Z|L40S / 1652 s app; replicate_completed|
|8576561|Fresh-prompt replicate 0 (256 STUDY1-pool rows; selected M1/M2/M3 + references + Amendment B); commit afa6a26, checkout .worktrees/E22-execution-afa6a26|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T18:07:15Z / 19:16:22Z|L40S / 4147 s app; replicate_completed|
|8576562|Fresh-prompt replicate 1 (256 STUDY1-pool rows; selected M1/M2/M3 + references + Amendment B); commit afa6a26, checkout .worktrees/E22-execution-afa6a26|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T18:12:06Z / 19:21:45Z|L40S / 4180 s app; replicate_completed|
|8576563|Fresh-prompt replicate 2 (256 STUDY1-pool rows; selected M1/M2/M3 + references + Amendment B); commit afa6a26, checkout .worktrees/E22-execution-afa6a26|2026-11-11|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-11T18:52:40Z / 19:57:33Z|L40S / 3893 s app; replicate_completed|

## E19 layout-aware response adapter (branch ReAttempt, renamed E19-layout-aware-response-adapter) — all jobs completed

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8435670|Replicate 0 (seed 9601) pilot: 4,160 pairs, two U-Nets, fit check, 6 methods; commit 35a630e, checkout .worktrees/E19-execution-35a630e|2026-11-04|1 GPU ≥48GB (A40/A100/L40S/H200) /8 slots /4 workers /64GiB /3h; mail abe|2026-11-04T22:02:24Z / 2026-11-04T23:27:07Z|NVIDIA L40S (scc-511) / 5083s app; replicate_completed|
|8438993|Replicate 1 (seed 9613); same commit/checkout; held then released (qrls)|2026-11-04|same as 8435670|2026-11-05T00:55:16Z / 02:56:00Z|NVIDIA A40 (scc-211) / 7243 s; **failed**: ConsistencyError E19_dev_state_vs_E14 (A40 vs E14's L40S dev cache) after all 4,160 pairs|
|8438994|Replicate 2 (seed 9623); same commit/checkout; held then released (qrls)|2026-11-04|same as 8435670|see run.json|NVIDIA L40S (scc-504) / 4957 s; replicate_completed|
|8439556|Grid extension, seed 0; commit 260a041, checkout .worktrees/E19x-execution-260a041|2026-11-04|1 GPU ≥48GB /8 slots /4 workers /64GiB /1h; mail abe|ran 525 s|NVIDIA A100 80GB / **failed**: ConsistencyError E19_extension_live_state674 on tdm_box_nudge (A100 vs L40S cached state); 4 GAD methods 64/64 done|
|8439557|Grid extension, seed 1; held then deleted (qdel) before start|2026-11-04|same as 8439556|never started|—|
|8439558|Grid extension, seed 2; held then deleted (qdel) before start|2026-11-04|same as 8439556|never started|—|
|8440546|Grid extension, seed 0, pinned gpu_type=L40S; commit 2f58b6d, checkout .worktrees/E19x-execution-2f58b6d|2026-11-04|1 L40S /8 slots /4 workers /64GiB /1h; mail abe|see run.json|NVIDIA L40S / 286 s; extension_completed|
|8440547|Grid extension, seed 1, pinned gpu_type=A40; -hold_jid 8438993|2026-11-04|1 A40, otherwise same|2026-11-05T02:57Z / 02:58Z|NVIDIA A40 / 84 s; **failed**: no frozen seed-1 primary report|
|8446617|Replicate 1 rerun from scratch, pinned gpu_type=L40S (E14 seed 1 ran on L40S); commit 35a630e|2026-11-05|1 L40S /8 slots /4 workers /64GiB /3h; mail abe|2026-11-05T07:24:55Z start|NVIDIA L40S (scc-505) / 4812 s; replicate_completed|
|8446618|Grid extension, seed 1 rerun, pinned gpu_type=L40S; -hold_jid 8446617; commit 2f58b6d|2026-11-05|1 L40S /1h|see run.json|NVIDIA L40S / 439 s; extension_completed|
|8440548|Grid extension, seed 2, pinned gpu_type=L40S; -hold_jid 8438994|2026-11-04|1 L40S, otherwise same|see run.json|NVIDIA L40S / 279 s; extension_completed|

## E18 learned costate push (branch ReAttempt) — all three jobs completed

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8434431|Replicate 0 (seed 9601) pilot: costate targets, adapter, 7 methods; commit 0308f26, checkout .worktrees/E18-execution-0308f26|2026-11-04T19:52:02Z|1 GPU ≥48GB (A40/A100/L40S/H200) /8 slots /4 workers /64GiB /2h; mail abe|2026-11-04T19:53:58Z / 2026-11-04T20:02:32Z|NVIDIA L40S (scc-503) / 514s app; replicate_completed|
|8434526|Replicate 1 (seed 9613); same commit/checkout|2026-11-04T20:03:59Z|same as 8434431|see run.json|NVIDIA L40S (scc-513) / 463s app; replicate_completed|
|8434527|Replicate 2 (seed 9623); same commit/checkout|2026-11-04T20:04:00Z|same as 8434431|see run.json|NVIDIA L40S (scc-503) / 423s app; replicate_completed|

## E17 frozen response geometry and loss conflict — completed; merge verification passed

|Job|Brief description|Submitted UTC|Resources|Start/end UTC|Actual GPU/runtime|
|---|---|---|---|---|---|
|8433252|Full offline QA,354tests required before GPU|2026-11-04T17:59:38+00:00|2CPU/16GiB/30min/noGPU|2026-11-04T18:04:17.503947+00:00 / 2026-11-04T18:07:19.350971+00:00|none / 181.847s app;exit0|
|8433253|All192dev propagation and96train-snapshot conflict cases; depends8433252|2026-11-04T17:59:50+00:00|1L40S48GB/8reserved slots/2workers/64GiB/45min|2026-11-04T18:09:06.895175+00:00 / 2026-11-04T18:15:58.077323+00:00|NVIDIA L40S / 411.182s app;completed;allocation wall pending|

CPU-only post-report-fix verification 8434292 submitted held 2026-11-04T19:33:06Z (2 cores/16 GiB/30 min/no GPU; source ba27203), released by the user-approved cleanup on 2026-11-05. Ran 2026-11-05T16:50:39Z–16:54:01Z on scc-td2, 201.9 s, exit 0: **passed**, 354/354 tests (log sha256 4ec815fb…b347, `results/E17-student-response-geometry/verification/ba27203…/`). No new scientific or model run.

Frozen execution147b486, .worktrees/E17-execution-147b486; projectcs599bg, private relocated E17_HF_HOME, mailbegin/end/abort dbeeby@bu.edu. Held qstat resource/env/dependency audit passed; user holds released. Scheduler confirmed8433252 qw and8433253 hqw on the CPU dependency. ExpectedGPU15–35min afterstart, replaced by pilot projection before bulk; hard ceiling45min=0.75GPUh, plusCPUQA andunknownqueuewait. No training/decoding/newimages/evaluatorchanges; original E16 outputs preserved. Atomic per-case checkpoints preserve partials; this one-allocation spec does not implement automatic cross-job resume/retry. Outputresults/E17-student-response-geometry/. Fillactualstart/end/GPU/runtime aftercompletion; do notmonitorlogsinbackground.

## E16 outcome-trained scalar residual — all four jobs completed

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8431894|Full offline verification; GPU jobs require authenticated pass|2026-11-04T15:59:26Z|2CPU /16GiB /30min /noGPU|2026-11-04T16:03:37.062032+00:00 / 2026-11-04T16:07:21.177097+00:00|none /229s scheduler wall;224.115s app;exit0|
|8431901|Replicate0 pilot, training and evaluation; depends8431894|2026-11-04T16:00:11Z|1L40S48GB /8reserved slots /2workers /64GiB /45min|2026-11-04T16:08:45.509752+00:00 / 2026-11-04T16:16:39.398411+00:00|NVIDIA L40S /473.889s app; allocation wall pending|
|8431903|Replicate1; depends engineering-complete8431901|2026-11-04T16:00:23Z|same GPU resources|2026-11-04T16:20:45.829118+00:00 / 2026-11-04T16:28:36.854430+00:00|NVIDIA L40S /471.025s app; allocation wall pending|
|8431904|Replicate2; depends engineering-complete8431901|2026-11-04T16:00:26Z|same GPU resources|2026-11-04T16:29:44.171621+00:00 / 2026-11-04T16:37:01.079375+00:00|NVIDIA L40S /436.908s app; allocation wall pending|

Frozen execution `f26eaa1e505816387fb69cf61b607f4ca74a830a`, checkout `.worktrees/E16-execution-f26eaa1`. Project cs599bg; email begin/end/abort dbeeby@bu.edu. Held resource/environment/dependency audit passed; all user holds released. Scheduler confirmed8431894 queued and8431901/8431903/8431904 waiting on dependencies. CPU verification normally a few minutes (30min ceiling). GPU allocations45min each; first train-only pilot measures actual estimate before bulk and enforces admission. Total GPU ceiling2.25hours, execution chain up to90min plus CPU verification and unknown queue delays. Atomic epoch/optimizer checkpoints with fingerprint validation; no automatic retries. Outputs results/E16-outcome-trained-residual/, audit under submission/. Actual start/end/GPU/runtime pending; fill after completion. No background log monitoring.

Final saved report: experiments/E16-outcome-trained-residual/final-report/report.md. All576 requested outputs complete; registered exploratory gates pass. GPU actual scheduler wall/exit accounting pending (slow lookup stopped); application completion and runtime authenticated. Do not automatically submit follow-up.

## E15 frozen response mechanism diagnostic — CPU only

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8424593|Completed:192/192 normal/zero/shuffled nudge cases verified|2026-11-03T22:09:46+00:00|2CPUslots /2workers /16GiB /30min /noGPU|2026-11-03T22:12:42+00:00 / 2026-11-03T22:14:12+00:00|none / 90s wall;44.23s app;exit0|

User authorized needed submissions without another approval. Expected **about13min after start**, including4× throughput safety and120s startup; ceiling30min (0GPU-h,1CPU-core-h). Frozen code b959967239a784d23f7ed20828941064d0d807c9, .worktrees/E15-execution-b959967; source E14 outputs preserved; only115236-parameter response adapters load. No teacher/student generation,decoder/detector,training or new images. CPU-only projectcs599bg/no_gpuTRUE,mailbegin/end/abort dbeeby@bu.edu. Atomic per-case resume validates code/input/library/thread fingerprints; no automatic retry. Full325tests pass,one-case CPU parity passes. Output results/E15-response-mechanism-diagnostic/formal/report.md and report.json. Completed on scc-pi4.scc.bu.edu,queue p-int,exit0/failed0;all192cases and source/output hashes verified. Actual90s versus conservative745s estimate. Final summary experiments/E15-response-mechanism-diagnostic/final-report/summary.md. No background log monitoring.

## E14 formal student-state response adapter training

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8420896|Completed replicate 0 (seed 9601): replicate_completed|2026-11-03T18:33Z|1GPU≥48GB /8slots /4worker /64GiB /1.5h|2026-11-03T18:48:20+00:00 / 2026-11-03T19:07:42+00:00|NVIDIA L40S(scc-513.scc.bu.edu) / 1162s;exit0|
|8420898|Completed replicate 1 (seed 9613): replicate_completed|same|same|2026-11-03T18:58:17+00:00 / 2026-11-03T19:17:13+00:00|NVIDIA L40S(scc-j09.scc.bu.edu) / 1136s;exit0|
|8420899|Completed replicate 2 (seed 9623): replicate_completed|same|same|2026-11-03T19:01:16+00:00 / 2026-11-03T19:21:10+00:00|NVIDIA L40S(scc-506.scc.bu.edu) / 1194s;exit0|

Source `536e3cc02b53597a723321c2e0a3a2a708bd5d5f`, frozen checkout `.worktrees/E14-execution-536e3cc`. Outputs `results/E14-student-response-training/replicate-{0,1,2}`. Queues a40/a100/l40s/h200/csgpu, omp8, email abe dbeeby@bu.edu, private `E14_HF_HOME`. User-approved ceiling 4.5 GPU-h, expected ≈2.0 (generated `budget.json`); actual 3492s = 0.97 GPU-h. Replicate 0 released first; 1 and 2 released after it passed setup/teacher references and 54 pairs. Held requests audited before release. No automatic retries.

## E13 approved third pilot attempt — attempt3

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8419482|Completed: pilot_completed, all engineering gates passed|2026-11-03T16:51:08+00:00|1GPU nominal48GB /8slots /4worker /64GiB /59min|2026-11-03T16:51:41+00:00 / 2026-11-03T16:54:20+00:00|NVIDIA L40S(scc-510.scc.bu.edu) / 159s;exit0|

Source `958bf83b12f56e2837966d6921018f257dea33ef`, frozen checkout `.worktrees/E13-attempt3-958bf83`. Output `results/E13-student-response-pilot/attempt-3`; both prior failed roots preserved. Passes private `E13_HF_HOME`=new project hf_cache. Queues a40/a100/l40s/h200/csgpu, A40/A100/L40S/H200 filter, omp8, email abe dbeeby@bu.edu. Held request audited before release. Budget: prior 45s + 3540s = 3585s ≤ 3600s. Exactly one allocation; no automatic retry; bulk training not approved. Expected 15–45 min after start.

## E13 approved replacement pilot — attempt2

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8412526|Infrastructure failure: login profile restored inaccessible old cache; no training|2026-11-03T06:51:03+00:00|1GPU nominal48GB /8slots /4worker /64GiB /59min|2026-11-03T06:53:12+00:00 / 2026-11-03T06:53:37+00:00|NVIDIA L40S(scc-506.scc.bu.edu) / 25s;exit1|

Expected15–45min after scheduling; exact tested source `e86a64e7e7c7fcd6c7685fad76fa5e8232c6d71a`. Broader public+csgpu queues,compatible A40/A100/L40S/H200 filter,email begin/end/abort dbeeby@bu.edu. Output `results/E13-student-response-pilot/attempt-2`; original8406162run/admission preserved. Exactly one approved replacement;20s+3540s≤3600s totalGPU budget. No automatic retry or bulk training. All301 tests pass; source/resource/root/email audit complete before release. Restart uses atomic pair/epoch checkpoints and same admitted job/source; another allocation requires a new explicit decision. No background log monitoring.

## E13 frozen-student response adapter pilot

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8406162|Infrastructure failure before model loading/training: GPU GB/GiB guard|2026-11-03T00:39:51+00:00|1GPU nominal48GB /8slots /4worker /64GiB /1h|2026-11-03T06:20:12+00:00 / 2026-11-03T06:20:32+00:00|NVIDIA L40S (scc-513.scc.bu.edu) / 20s;exit1|

Expected15–45min after scheduling,unmeasured. One approved allocation only,≤1GPU-hour; no automatic retry or bulk training. Frozen execution `91c87c843b30a1996b1a8b7922ac03cb800c696f` at `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E13-execution-91c87c8`. Live held request passed exact source/project/resources/queues/mail/notify audit before release; SCC pool is omp8. Subsequently failed the GPU-unit check before training; allocated20s,exit1. No retry submitted. Email begin/end/abort dbeeby@bu.edu. Atomic per-pair/per-epoch checkpoints and immutable allocation admission; restart needs identical hashes and remaining-budget review. Only115236-parameter adapter updates;610856096-parameter TDM and teacher frozen. Four image cases are diagnostic,not a final GAD comparison or quality claim. Output `results/E13-student-response-pilot`; no background log monitoring.

## A9 local desktop execution — parent allocation 8397728

| Parent job / local run | Brief description | Registered UTC | CPU limits | Start / end UTC | GPU / runtime |
|---|---|---|---|---|---|
|8397728 / A9-desktop|Completed:289 tests passed,30 scorecard groups|2026-11-02T23:09:51.153321+00:00|2-core verification, then 4-core analysis; sequential; allocation8 cores|2026-11-02T23:09:58.686748+00:00 / 2026-11-02T23:13:53.250475+00:00|none / 234.563s (local run)|

User explicitly requested desktop execution. Source `232824d8d4ec3bb51e0eb5c917ffe9bb8212a004` frozen in `/projectnb/cs599bg/debesh/Guidance-Responsive-Macro-Step-Distillation/.worktrees/A9-desktop-232824d`. Sixteen-GiB virtual-address ceiling per process, offline, inter-op1. Actual local run234.563s (verification120.008s, analysis89.471s, remainder startup). Exit0; no GPU. All16341 recorded source references authenticated and unchanged; all30 groups complete. Expected5–15min; output `results/A9-pixart-placement-quality-scorecard`, per-phase JSONs. This is the existing desktop allocation, not a newly submitted scheduler job; no separate scheduler notification. Queued duplicate8403957 canceled before starting. No models or new images.

## A9 saved-output placement and FID/KID scorecard — CPU only

| Job | Brief description | Submitted UTC | Resources | Start / end UTC | GPU / runtime |
|---|---|---|---|---|---|
|8403957|Canceled while queued: moving to user-approved desktop execution|2026-11-02T21:52:36+00:00|2 slots / 1 worker / 16 GiB / 1h / no GPU|never started / canceled before allocation|none / 0s|

Expected 10–15 minutes after scheduling. Immutable execution `ac3bdb4b46a9603d4de8b7bd6fa6395f39f52e49`; begin/end/abort email to dbeeby@bu.edu. Held request audited for exact source SHA, project cs599bg, no_gpu=TRUE, RAM, slots and mail. Full tests and analysis run sequentially on one core. Atomic per-group resume; no training, sampling, detector inference or downloads. Output `results/A9-pixart-placement-quality-scorecard`; job registration preceded release, and the request was canceled before starting at the user’s request. No background log monitoring.

## CHORE1 final migration verification — CPU only

| Job | Brief description | Submitted / recorded UTC | Resources | Start / end | Actual GPU / runtime |
|---|---|---|---|---|---|
|8399826|Completed: full277 static/synthetic tests passed|2026-11-02T18:29:16+00:00|2allocatedCPUslots / 1worker / 16GiB / 1h / noGPU|2026-11-02T18:31:17+00:00 / 2026-11-02T18:35:31+00:00|CPU,scc-pi2 / 254s / failed0,exit0|
|8399772|Canceled while held: incorrect expected-commit value; never ran|2026-11-02T18:28:14+00:00|same CPU request|not started / cancellation confirmed|not allocated / 0s|

Expected5–10min after queue. Registered execution4f7013866da9d0a0006e52f6bc280b4375452456 at `.worktrees/CHORE1-verification-4f70138`; offline worker onecore/BLAS1/interop1,no real experiment or downloads. Begin/end/abort email dbeeby@bu.edu. Atomic per-test report `results/CHORE1-project-relocation/verification/8399826/report.json`. CPUjob remains held until this registration commit; request audited against exact GitSHA,cs599bg,16GiB,no_gpuTRUE,emailabe. No test log monitoring; inspect scheduler/result JSON. Prior held request canceled because SCC policy forbids editing its environment; zero compute consumed.

## A8 saved E11 detector-only reassessment

| Job | Brief description | Submitted UTC (recorded) | Resources | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8326145|Completed:768 saved E11 images, detector only; no failures|2026-10-29T05:51:13+00:00|2cores / 1GPU / 16GiB RAM / 1h requested|2026-10-29T05:56:35+00:00 / 2026-10-29T05:58:36+00:00|NVIDIA L40S (scc-510) / 121s; failed0,exit0|

Completed with 768/768 scores,zero failures and zero strict-IoU label disagreements; actual allocation0.033611GPU-h,worker102.604s,maxvmem11.393G. Full source/hash verification passed. Learned response passes old quality/MSE gates but trails scalar under both diagnostic placement measures; no compatibility proposal. Official IoU≥0.50 remains unchanged pending user review.

Initially held for registration, then released explicitly. Expected5–15min after queue; conservative0.5GPU-h budget. Frozen RT-DETR only; no training or image generation. Atomic per-image restart scores, validated input/code/model hashes, no automatic retries; begin/end/abort email dbeeby@bu.edu. Execution47c4424 at `.worktrees/A8-execution-47c4424`; outputs `results/A8-e11-placement-reassessment/final`. Queue list a40/a100/l40s/h200. No background log monitoring.

## E12 finite GPU and presentation queue — attempt 2

**Final report verified 2026-10-29T04:36:22.706742+00:00:** all19 E12 allocations and all6students complete;final report repaired from existing outputs without models/training/sampling. BothTDM/GAD pass frozen baseline-quality gates. Root report.json remains the original incomplete record;current validated report is `/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation/results/E12-pixart-student-baselines/report-repaired/report.json`,readable copy `experiments/E12-pixart-student-baselines/final-report/report.md`. Six final checkpoints SHA/fingerprint/state-validated,2760input reference hashes unchanged,all original frozen reports preserved;FP64 report roundtrip tolerance only(no metric/gate changes). Actual allocatedGPU time134.441h;all job GPU/start/end/runtime/exit records below unchanged. No GAD superiority or response-transfer claim. Repair commite739b5ac0a37d9df354e76121841bb016fd7f747;full provenance `/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation/results/E12-pixart-student-baselines/report-repaired/manifest.json`.

Fresh original-PixArt TDM/GAD students; independent baselines after negative E11. Serial GPU/CPU allocations,GPU8cores/64GiB/48h,CPU2cores/16GiB/1h; numerical workers2cores. Second slots resume only validated graceful checkpoints or verify completed no-op. Measured compute floor51.73GPU-h before IO; conservative total budget in E12/budget.json. Begin/end/abort email dbeeby@bu.edu; no background log monitoring.

| Job | Brief description | Submitted UTC | Cores / GPU | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8256978|prepare (completed)|2026-10-23T05:38:25.943427+00:00|8 / 1|2026-10-23T05:41:08+00:00 / 2026-10-23T09:47:51+00:00|NVIDIA L40S / 14803s|
|8256979|prepare-continue (completed)|2026-10-23T05:38:26.145593+00:00|8 / 1|2026-10-23T09:48:36+00:00 / 2026-10-23T14:15:45+00:00|NVIDIA L40S / 16029s|
|8256980|controls (completed)|2026-10-23T05:38:26.235674+00:00|8 / 1|2026-10-23T14:16:24+00:00 / 2026-10-23T14:37:56+00:00|NVIDIA L40S / 1292s|
|8256981|controls-continue (completed)|2026-10-23T05:38:26.342413+00:00|8 / 1|2026-10-23T14:38:15+00:00 / 2026-10-23T14:38:50+00:00|NVIDIA L40S / 35s|
|8256982|presentation-teacher (completed)|2026-10-23T05:38:26.427529+00:00|2 / 0|2026-10-23T14:40:31+00:00 / 2026-10-23T14:40:59+00:00|CPU / 28s|
|8256983|train-9601-tdm (completed)|2026-10-23T05:38:26.499836+00:00|8 / 1|2026-10-23T14:46:27+00:00 / 2026-10-24T09:24:52+00:00|NVIDIA L40S / 67105s|
|8256984|train-9601-tdm-continue (completed)|2026-10-23T05:38:26.594639+00:00|8 / 1|2026-10-24T09:27:13+00:00 / 2026-10-24T10:36:07+00:00|NVIDIA L40S / 4134s|
|8256985|train-9601-gad (completed)|2026-10-23T05:38:26.653519+00:00|8 / 1|2026-10-24T10:38:36+00:00 / 2026-10-25T04:57:25+00:00|NVIDIA L40S / 65929s|
|8256986|train-9601-gad-continue (completed)|2026-10-23T05:38:26.711314+00:00|8 / 1|2026-10-25T05:01:44+00:00 / 2026-10-25T06:15:51+00:00|NVIDIA A40 / 4447s|
|8256987|train-9613-tdm (completed)|2026-10-23T05:38:26.770366+00:00|8 / 1|2026-10-25T06:20:11+00:00 / 2026-10-26T04:07:13+00:00|NVIDIA A40 / 78422s|
|8256988|train-9613-tdm-continue (completed)|2026-10-23T05:38:26.886147+00:00|8 / 1|2026-10-26T04:08:52+00:00 / 2026-10-26T05:18:02+00:00|NVIDIA A100 80GB PCIe / 4150s|
|8256989|train-9613-gad (completed)|2026-10-23T05:38:26.986797+00:00|8 / 1|2026-10-26T05:20:06+00:00 / 2026-10-26T20:34:02+00:00|NVIDIA A100 80GB PCIe / 54836s|
|8256990|train-9613-gad-continue (completed)|2026-10-23T05:38:27.043443+00:00|8 / 1|2026-10-26T20:35:08+00:00 / 2026-10-26T21:56:36+00:00|NVIDIA A100 80GB PCIe / 4888s|
|8256991|train-9623-tdm (completed)|2026-10-23T05:38:27.098804+00:00|8 / 1|2026-10-26T21:58:40+00:00 / 2026-10-27T14:10:24+00:00|NVIDIA A100 80GB PCIe / 58304s|
|8256992|train-9623-tdm-continue (completed)|2026-10-23T05:38:27.185426+00:00|8 / 1|2026-10-27T14:11:13+00:00 / 2026-10-27T15:55:16+00:00|NVIDIA A100 80GB PCIe / 6243s|
|8256993|train-9623-gad (completed)|2026-10-23T05:38:27.242292+00:00|8 / 1|2026-10-27T15:59:28+00:00 / 2026-10-28T18:26:36+00:00|NVIDIA L40S / 95228s|
|8256994|train-9623-gad-continue (completed)|2026-10-23T05:38:27.300056+00:00|8 / 1|2026-10-28T18:28:09+00:00 / 2026-10-28T20:43:52+00:00|NVIDIA L40S / 8143s|
|8256995|report (completed; report incomplete)|2026-10-23T05:38:27.395396+00:00|2 / 0|2026-10-28T20:47:28+00:00 / 2026-10-28T20:53:07+00:00|CPU / 339s|
|8256996|presentation-final (completed)|2026-10-23T05:38:27.466527+00:00|2 / 0|2026-10-28T20:56:48+00:00 / 2026-10-28T20:57:17+00:00|CPU / 29s|

Execution commit `de8493e1d017a7b43a354261da467f5e64a89df1` in immutable `/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E12-execution-de8493e`. Outputs: `results/E12-pixart-student-baselines/`; exact dependencies/scripts/resources/submit times are in `experiments/E12-pixart-student-baselines/jobs/`. All jobs initially held for registration and presentation commit,then released together; no additional approval required.

## E12 replacement preparation — superseded by attempt 2

Corrected GPU request8cores*8G/core=64GiB,one>=48GB GPU,48h; serial allocations,
numeric workers2cores;46h45m checkpoint/stop deadline. All3 scripts passed SCC
validation-only checks. Existing total estimate98.53GPU-h is about4.1days serial
compute plus queue/CPU time. Original19 jobs remain canceled. Metric amendment is now registered and verified; attempt2 IDs and current status are above.

## E12 finite GPU and presentation queue

**Last checked 2026-10-23T05:08:41.098541+00:00:** all19 E12 experiment jobs canceled at user request before starting; verified absent from scheduler. No GPU allocated; actual execution runtime0s. End times in registry mark cancellation confirmation, not training completion. Desktop sessions preserved. General L40S/H200 queues verified to allow48h walltime. Evidence: `experiments/E12-pixart-student-baselines/cancellation.json`. No replacement submitted.


Registration holds released at `2026-10-22T00:56:18.061107+00:00`. One queue verification: preparation8238963 and controls8238965 are `qw`; successors are `hqw` on their declared dependencies. Actual starts,GPUs,ends and runtimes remain pending. No background monitoring.


Fresh original-PixArt TDM/GAD students; independent baselines after negative E11. Two GPU lanes,2cores/job,12h ceiling; starts/ends/actual GPU/runtime pending. Second slots resume only validated graceful checkpoints or verify completed no-op. Measured compute floor51.73GPU-h before IO; conservative total budget in E12/budget.json. Begin/end/abort email dbeeby@bu.edu; no background log monitoring.

| Job | Brief description | Submitted UTC | Cores / GPU | Start / end UTC | Actual GPU / runtime |
|---|---|---|---|---|---|
|8238963|prepare (canceled)|2026-10-22T00:47:25.223398+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238964|prepare-continue (canceled)|2026-10-22T00:47:25.309813+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238965|controls (canceled)|2026-10-22T00:47:25.369231+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238966|controls-continue (canceled)|2026-10-22T00:47:25.427892+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238967|presentation-teacher (canceled)|2026-10-22T00:47:25.519959+00:00|2 / 0|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238968|train-9601-tdm (canceled)|2026-10-22T00:47:25.580137+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238969|train-9601-tdm-continue (canceled)|2026-10-22T00:47:25.654618+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238970|train-9601-gad (canceled)|2026-10-22T00:47:25.730643+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238971|train-9601-gad-continue (canceled)|2026-10-22T00:47:25.822199+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238972|train-9613-tdm (canceled)|2026-10-22T00:47:25.883317+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238973|train-9613-tdm-continue (canceled)|2026-10-22T00:47:25.943213+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238975|train-9613-gad (canceled)|2026-10-22T00:47:26.003959+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238976|train-9613-gad-continue (canceled)|2026-10-22T00:47:26.113629+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238977|train-9623-tdm (canceled)|2026-10-22T00:47:26.205920+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238978|train-9623-tdm-continue (canceled)|2026-10-22T00:47:26.268032+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238979|train-9623-gad (canceled)|2026-10-22T00:47:26.327548+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238980|train-9623-gad-continue (canceled)|2026-10-22T00:47:26.385408+00:00|2 / 1|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238981|report (canceled)|2026-10-22T00:47:26.443527+00:00|2 / 0|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|
|8238982|presentation-final (canceled)|2026-10-22T00:47:26.536488+00:00|2 / 0|not started / 2026-10-23T05:08:41.098541+00:00 (cancel confirmed)|not allocated / 0s|

Execution commit `c21fb8a1d59d0138784a79d0b8f303999115f38e` in immutable `/projectnb/cs505am/students/dbeeby/Guidance-Responsive-Macro-Step-Distillation/.worktrees/E12-execution-c21fb8a`. Outputs: `results/E12-pixart-student-baselines/`; exact dependencies/scripts/resources/submit times are in `experiments/E12-pixart-student-baselines/jobs/`. All jobs initially held for registration and presentation commit,then released together; no additional approval required.

## Job 8213632 — E11 repaired frozen-sampler development

- **Description / branch / authorization:** E11-pixart-window-response; user says so run it after repaird5df58f and about6h estimate. First train/dev sampling checks run before bulk generation. Development only; confirmation/test remain locked.
- **Submitted / source:** 2026-10-20T15:02:02-04:00 /2026-10-20T19:02:02+00:00; clean d5df58f. qstat submission time verified. Metadata-only registration commit precedes release from temporary hold.
- **Status:** Completed software execution, scheduler failed0/exit0; scientific result development_response_failed. Learned MSE improves but CSR loses to scalar and misses the absolute floor. Confirmation remains closed.
- **Resources / estimate:** cs505am, one>=48GB GPU,8 allocated batch cores,64GB RAM,12h; scheduler allocation requests verified. About6h after start, exclude queue; original conservative budget5.918871GPU-h. Actual repaired GPU throughput unmeasured.
- **Started / ended / GPU / host / actual runtime:** 2026-10-20T19:07:02Z→19:52:58Z; NVIDIA L40S on scc-511.scc.bu.edu;2756s (45m56s),0.765556 GPU-hours,one allocated GPU. Application records19:07:53.500→19:52:53.715UTC within scheduler allocation.
- **Recovery / email:** Atomic validated pairs, epoch model/optimizer/RNG/history, image/score checkpoints. Same repaired source/config/root resumes. Begin/end/abort notifications dbeeby@bu.edu verified.
- **Environment / outputs / preservation:** Existing .venv-t2i and offline HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache. Fresh root results/E11-pixart-window-response-policy-fix explicitly verified absent before submission; original job8196734/run/1536 pairs untouched, not migrated. Scheduler log runs/grmd-e11.o8213632; jobs/8213632.json stores provenance.
- **Next:** Close E11 negative; preserve all pairs/checkpoints/images. Independent fresh-student/prompt baselines need their own preregistration; no E11 confirmation or response-equipped student is eligible.

## Job 8196734 — E11 fixed-window oracle-response development

- **Description / branch:** Fixed-window PixArt oracle-response feasibility; E11-pixart-window-response, preregistered044464d, clean submission sourcedcd4c14. Development only; no confirmation or official tests.
- **Authorization:** User says do it after exact qsub and about6GPU-hour estimate, explicitly requesting agent-side submission. SCC is reachable outside sandbox; this overrides the earlier manual-handoff instruction for this submission.
- **Submitted:** 2026-10-19T21:39:03-04:00 /2026-10-20T01:39:03+00:00, verified qstat submission_time.
- **Status:** Ended with exit1 (scheduler failed0). Application incomplete: window endpoint differs from frozen E10 policy on the first development pair. All1536 training pairs saved; no development pair or response-model checkpoint. Not a scientific negative result.
- **Resources / estimate:** cs505am, one>=48GB-class GPU,8 allocated batch cores,64GB RAM,12h. All scheduler resources verified. Generated budget experiments/E11-pixart-window-response/budget.json; about6GPU-hours on L40S planning assumptions, excluding queue. Check around6h after begin email; E11 throughput unmeasured.
- **Started / ended / actual GPU / host / runtime:** Scheduler2026-10-19T21:40:17-04:00→22:24:44-04:00 (2026-10-20T01:40:17Z→02:24:44Z),2667s (44m27s;0.740833GPU-h). One NVIDIA A10080GB PCIe on scc-212.scc.bu.edu; node inventory lists four cards, allocation one.
- **Recovery / notification:** Atomic validated pair, per-epoch optimizer/RNG and per-image checkpoints; unchanged command/root resumes. Begin/end/abort email dbeeby@bu.edu verified. No background monitoring.
- **Environment / outputs:** Existing .venv-t2i, offline cached models, HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache. Results results/E11-pixart-window-response; scheduler log runs/grmd-e11.o8196734. jobs/8196734.json stores submission provenance.
- **Next:** Frozen-loop implementation repair prepared on E11 branch; original run/caches preserved. Retry needs a fresh root results/E11-pixart-window-response-policy-fix (old source fingerprint must still reject reuse). Both first train/dev cases preflight before bulk generation. No new job submitted; real CUDA repair validation and response training remain pending. Original gates/tolerances retained.

## Job 8193396 — E10 frozen-window held-out confirmation

- **Description:** Confirm only frozen window-1-0.30 versus unguided and independent-noise teacher reference on128 held-out prompts × three new seeds8111/8117/8123 (1152 images). No grid, tuning, reselection or training. Official test data never read.
- **Authorization / frozen choice:** User says do it directly after the proposed separately approved confirmation run. Approval reference e10-confirmation-20261019T222758Z-user-do-it; reviewed selection SHAda781c5bd361563253451721ce548bcd23f92f8067cc5cb2f7d122bf64b5c388. Original calibration thresholds/quality gates stay fixed.
- **Branch / commits:** E10-pixart-layout-headroom; registered2b18a52, development source d6c0f78, launcher/preparation 492784a. Clean submission; actual execution commit recorded in run.json after this metadata commit.
- **SCC project:** cs505am.
- **Submitted:** 2026-10-19T18:29:23-04:00 / 2026-10-19T22:29:23+00:00, authoritative scheduler time. Temporary hqw registration hold will be released immediately after clean metadata commit.
- **Status:** Completed successfully; qacct failed0/exit_status0, immutable confirmation_pass=true, registered result full_guidance_only. Temporary registration hold was released after fed1321; no background monitoring.
- **Requested resources:** One GPU>=48GB, eight allocated cores,8GB/core (64GB total),12h maximum. Verified scheduler hard resources: h_rt=43200,nvlink=FALSE,gpu_compute_capability=3.5,gpus=1,mem_per_core=8G,gpu_memory=48G.
- **Estimated duration:** About30–60min on a GPU comparable to development's L40S, excluding queue time; observed-latency generation estimate 1116.458s and factor-two allowance 37.22min. Other-card/confirmation overhead unmeasured; original registered A100 confirmation allowance 1.070449GPU-h. Check about1h after begin email.
- **Started:** 2026-10-19T18:31:43-04:00 / 2026-10-19T22:31:43+00:00, qacct.
- **Ended:** 2026-10-19T19:01:09-04:00 / 2026-10-19T23:01:09+00:00, qacct.
- **Actual runtime:** 1766s (29m 26s), 0.490556 GPU-hours for one allocated GPU.
- **GPU / execution host:** One allocated NVIDIA L40S, scc-j09.scc.bu.edu, driver610.57.04;46068MiB per reported card. Node inventory lists two cards, allocation/visible count one.
- **Recovery:** Same validated run fingerprint; atomic per-image generation/score checkpoints, frozen confirmation authorization and opening metadata, no automatic resubmission/reselection. Source/config/model/input mismatch rejects resume. Existing development reports archived with hashes before confirmation updates current report/run files.
- **Email:** Begin/end/abort to dbeeby@bu.edu; abe verified.
- **Environment / outputs:** Existing .venv-t2i and cached offline models; HF_HOME /projectnb/cs505am/students/dbeeby/hf_cache; no dependencies/modules added. Root results/E10-pixart-layout-headroom; confirmation*.json, units/confirmation/, current report.json/.md and appended run.json. Original development-archive/ preserved. Scheduler log runs/grmd-e10-confirm.o8193396.
- **Verification / limits:** Original164-test model/runtime sources unchanged; two new launcher subprocess tests pass with exact confirm args and fail-before-Python on missing approval/SHA. Shell syntax/lint pass. Guarded runtime alone opens confirmation after verifying frozen passing selection and SHA. Actual interrupted CUDA resume still untested.
- **Decision rule:** Pass => full_guidance_only (negative for the single-intervention premise); failure => no_useful_control with confirmation_failed. No replacement setting or response experiment follows automatically.

- **Confirmation result:** window-1-0.30 CSR70.57% ± 3.93pp versus unguided16.67% ± 3.16pp; pooled CLIP ratio0.985404, KID excess0.001971 <=Q0.006848, all gates pass. Outcome full_guidance_only confirms repeated-window control, not single-intervention viability. Summary: experiments/E10-pixart-layout-headroom/confirmation-summary.md/.json. No follow-on job authorized.

## Job 8174997 — E10 PixArt teacher layout-headroom development

- **Description:** Frozen192-image unguided calibration, followed only if evaluator stability passes by33-arm selection (16 single,16 five-time-window, unguided), three generation seeds5161/5167/5171 and independent-noise references. No training; no confirmation or test access.
- **Branch / commits:** E10-pixart-layout-headroom; registered2b18a52, implementation cf4e988, prepared assets b0729e8, clean submission HEAD 53c01fa. Runtime source hashes match committed164-test verification; run.json captures actual clean execution HEAD after this registration commit.
- **Authorization:** User explicitly said Submit E10 now; override the earlier STOP. This overrides the earlier submission boundary for development only.
- **SCC project:** cs505am.
- **Submitted:** 2026-10-18T21:43:34-04:00 / 2026-10-19T01:43:34+00:00, verified scheduler time. Initial user hold is only for committing this job registration; release immediately after clean metadata commit.
- **Status:** Completed successfully; qacct failed0/exit_status0 and run status awaiting_confirmation_approval. Initial registration hold was released after commit d6c0f78. All33 development arms complete; confirmation remains closed.
- **Requested resources:** One GPU>=48GB, eight allocated batch cores (scheduler omp8, range8),8GB/core (64GB total),12h walltime. Verified scheduler hard resources: gpu_compute_capability=3.5,nvlink=FALSE,gpu_memory=48G,mem_per_core=8G,gpus=1,h_rt=43200.
- **Estimated duration:** About 6.7 A100 GPU-hours after start, excluding queue time; real E10 gradient/evaluator throughput and slower48GB cards remain unmeasured. Check around7h after the begin email. A12h cutoff can be resumed from validated image-level checkpoints.
- **Started:** 2026-10-18T21:48:32-04:00 / 2026-10-19T01:48:32+00:00, scheduler accounting.
- **Ended:** 2026-10-19T00:06:33-04:00 / 2026-10-19T04:06:33+00:00, scheduler accounting.
- **Actual runtime:** 8281s (2h 18m 1s), 2.300278 GPU-hours for one allocated GPU, scheduler wallclock.
- **GPU / execution host:** One allocated NVIDIA L40S, scc-503.scc.bu.edu; driver610.57.04,46068MiB reported per card. Node inventory lists four cards; the job allocated and exposed one, not four.
- **Recovery:** Atomic per-image PNG/endpoint/feature/JSON with checksum pointers; same-root resume validates source/config/model/input/software fingerprints and skips only intact committed units. No automatic resubmission or silent grid reduction.
- **Email:** Begin/end/abort to dbeeby@bu.edu; scheduler mail_options=abe verified.
- **Environment / config:** .venv-t2i; HF_HOME=/projectnb/cs505am/students/dbeeby/hf_cache; all weights cached/offline with committed asset-manifest.json. No new dependencies or CUDA module. Formal batch uses its allocated8 cores and one PyTorch inter-op thread; interactive verification used sequential2-core guard.
- **Output root / reports:** results/E10-pixart-layout-headroom; run.json, fingerprint.json, units/, calibration.json, selection.json, report.json and report.md. Development reports complete; committed summary experiments/E10-pixart-layout-headroom/development-summary.md and .json; raw report paths below remain on SCC. Script scripts/active/run_e10_scc.sh; scheduler output runs/grmd-e10.o8174997.
- **Verification / limits:**164 offline tests passed; actual three-evaluator CPU compatibility check on one synthetic image passed; file-hash preflight matched offline. This L40S allocation completed; paired GPU zero-guidance max absolute error0 for first calibration/selection images. Actual interrupted CUDA resume remains unverified, and attention nondeterminism warnings are retained. Unit remains unmerged pending confirmation/decision.

- **Development result:** Selected window-1-0.30; CSR 70.83% ± 1.80pp versus unguided 11.46% ± 0.90pp across three seeds. Four windows pass; no single passes every gate. CLIP ratio0.979761, KID excess0.003466 <= calibrated0.006848. No final scientific outcome or confirmation score yet.

## Job 8157531 — M2 retry with disabled-tracker repair

- **Description:** Both20-update GAD/plain-TDM timing/memory smoke arms, then eight fixed selection prompts with teacher/public GAD/tiny-trained TDM. Includes usable-memory guard and disabled-tracker fixes; no scientific setting changes.
- **Branch / commits:** `M2-pixart-gad-setup`; tested repair b266e8a, original protocol cc6d20f. Clean execution HEAD is captured by run.json after this registration commit.
- **SCC project:** cs505am.
- **Submitted:** 2026-10-17 12:51:31 EDT (16:51:31 UTC), qstat verified; held briefly for clean metadata registration before release.
- **Status:** Completed successfully (qacct failed0/exit_status0; run/sampling status completed). Both arms finished20 iterations. FP16 scaler skipped3 student optimizer steps per arm:17 applied student updates each; fake-score model applied all20. This smoke establishes pipeline/timing, not image quality.
- **Started:**2026-10-17 12:55:26 EDT (16:55:26 UTC), qacct.
- **Ended:**2026-10-17 13:16:53 EDT (17:16:53 UTC), qacct.
- **Requested resources:** One GPU>=48GB, eight batch CPU cores,8GB/core (64GB total),12h walltime. qstat confirms gpus1/gpu_memory48G/h_rt43200/slots8 and configured email. Desktop agent work stays<=5 cores, verification sequential2; batch may use its allocated8, numerical inter-op1.
- **GPU / execution host:** NVIDIA A10080GB PCIe,81,920MiB reported, driver610.57.04; scc-212.scc.bu.edu. Node inventory lists four cards; allocation and visible CUDA device count one.
- **Estimated duration:**20–45min after start (roughly0.33–0.75GPU-h), excluding queue time; OOM attempts, loading, checkpoint writes and sampling can extend this estimate. Check about30min after begin email. No background log monitoring.
- **Actual runtime:**1,287seconds (21m27s), about0.3575GPU-h, scheduler start to end. Queue/registration delay3m55s.
- **Recovery:** Full two-model/two-optimizer/scaler/scheduler/RNG/batch recovery every five updates plus final20, two atomic rotating slots, validated source/config/software/model/data hashes. Same-root resubmission resumes; completed sampling units reused. No automatic scheduler resubmission.
- **Email:** Begin/end/abort to dbeeby@bu.edu; qstat abe verified.
- **Scheduler output:** runs/grmd-m2.o8157531.
- **Generated outputs:**24 image tiles, three eight-image role grids, one comparison grid; all28 PNG hashes verified. Both final checkpoint pointer targets present; no checkpoint-weight loading or CUDA restart test during this audit. Run/attempt/timing/sampling records and per-image metadata present.
- **Output root:** `results/M2-pixart-gad-setup-tracker-fix`, fresh because source changed; both prior failed roots remain untouched. Expected run/attempt/timing/checkpoint/sample/grid JSON/PNGs. No confirmation/test use.
- **Environment / config:** .venv-t2i, HF_HOME /projectnb/cs505am/students/dbeeby/hf_cache; configs/pixart/m2.json; training seed5101, generation5150–5157. No CUDA module or new dependencies.
- **Verification:**139 full offline tests passed110.363s; actual CPU Accelerator/upstream startup with FP16 and log_with=None reached pretrained boundary with zero model loads/training/external trackers. Lint/format/annotation presence/compile/shell pass. Actual complete path used fallback3: precomputed T5 embeddings (T5 off GPU),8-bit Adam and gradient checkpointing; batch64 retained. GAD attempts0/1/2 all CUDA OOM and preserved. Successful GAD mean18.201145s/iteration, peak allocated30.962063GiB; TDM mean12.837463s/iteration, peak22.306944GiB. Compute timing excludes checkpoint I/O. Each student/fake has610,856,096 parameters. CUDA interruption/resume and48GB-card training not tested; no image-quality claim.

## Job 8155029 — M2 retry after A40 capacity-guard repair

- **Description:** Retry both20-update GAD/plain-TDM smoke arms and eight fixed teacher/GAD/TDM selection-prompt samples. Fix the pre-training usable-memory check; retain all scientific settings and failed job8153591 evidence.
- **Branch / commits:** `M2-pixart-gad-setup`; tested repair `3b348664cde6cb24f95c54ef3d2f2647290bed0d`, original protocol cc6d20f. Clean execution HEAD is recorded by run.json after job registration.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-17 03:02:58 EDT (07:02:58 UTC), verified by qstat; initially held to commit registration before release.
- **Status:** Failed before model loading/training (`failed=0`, `exit_status=1`). Allocated GPU passed repaired capacity check; Accelerate0.32.0 then rejected log_with="none" as an unsupported tracker. No optimizer updates, checkpoint or samples; no automatic retry.
- **Started:** 2026-10-17 03:17:48 EDT (07:17:48 UTC), qacct.
- **Ended:** 2026-10-17 03:19:41 EDT (07:19:41 UTC), qacct.
- **Requested resources:** One GPU>=48GB, eight CPU cores,8GB/core (64GB total),12h walltime; qstat confirms gpus1/gpu_memory48G/h_rt43200/omp8 range8. Numerical affinity/pools capped at eight; inter-op one.
- **GPU / execution host:** NVIDIA H200 NVL,143,771MiB reported, driver610.57.04; scc-704.scc.bu.edu. Node inventory lists two cards; one allocated. Capacity check passed; actual training fit remains unmeasured.
- **Estimated duration:**20–45min after start (about0.33–0.75GPU-h), excluding queue; loading/checkpoint/OOM fallback overhead may extend this. Check in about30min after begin email; no background log monitoring.
- **Actual runtime:**113seconds (1m53s), scheduler start to end. No training updates completed.
- **Recovery:** Two atomic rotating slots per condition every five updates and final20, full model/optimizer/scaler/scheduler/RNG/batch position and validated fingerprints. Resubmit with the same M2_RUN_ROOT after interruption. No automatic scheduler resubmission.
- **Email:** Begin/end/abort to dbeeby@bu.edu, qstat abe verified.
- **Scheduler output:** `runs/grmd-m2.o8155029`.
- **Existing outputs:** Failed run.json, attempts.json, preflight.json, run-source.json, smoke-train.jsonl and first-arm resolved.json; no timing/checkpoint/images.
- **Output root:** `results/M2-pixart-gad-setup-a40-fix`; fresh root required by changed-source fingerprint. Original `results/M2-pixart-gad-setup` remains untouched. Expected run/attempt/timing/checkpoint/sample/grid JSON/PNGs; no confirmation/test use.
- **Environment / config:** `.venv-t2i`; HF_HOME `/projectnb/cs505am/students/dbeeby/hf_cache`; config configs/pixart/m2.json; seed5101, generation5150–5157. No new dependencies or CUDA module.
- **Verification:**10 targeted M2 tests passed2.121s including A40/boundary memory regression; lint/format/annotation presence, compile and shell syntax pass. Prior full138-test evidence belongs to previous source; full suite required before merge. Real model loading/training/recovery and images remain unverified. Next repair: normalize disabled tracking to an Accelerate-supported null/empty value and exercise actual Accelerator construction on CPU before resubmission.

## Job 8153591 — M2 PixArt/GAD timing and memory smoke

- **Description:** Two matched 20-update PixArt distillation smoke conditions (GAD lambda1 / plain TDM lambda0), followed by eight fixed selection prompts with teacher/public GAD/tiny-trained TDM. Pipeline/timing evidence only; no quality claim or layout guidance.
- **Branch / commits:** `M2-pixart-gad-setup`; protocol `cc6d20f`, verified implementation `7e3a6c034fcdebf355a1f62507c5379a5d2ff463`. Execution HEAD and clean state are captured by run.json after this metadata registration commit.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-17 00:02:56 EDT (04:02:56 UTC), verified by qstat. User explicitly requested agent submission; initially held to commit registration before release.
- **Status:** Failed before model loading/training (`failed=0`, `exit_status=1`). The software memory guard rejected the allocated A40: reported46,068MiB is below its47GiB threshold. This is a guard compatibility failure, not an observed OOM or scientific result. No automatic retry/fallback/resubmission.
- **Started:** 2026-10-17 00:06:04 EDT (04:06:04 UTC), scheduler accounting.
- **Ended:** 2026-10-17 00:07:17 EDT (04:07:17 UTC), scheduler accounting.
- **Requested resources:** One GPU >=48GB, eight CPU cores,8GB/core (64GB total),12h walltime. qstat confirms gpus1, gpu_memory48G, h_rt43200, parallel slots8. Guard caps numerical affinity/pools at eight, PyTorch inter-op one.
- **GPU / execution host:** NVIDIA A40,46,068MiB reported, driver610.57.04; `scc-218.scc.bu.edu`. Node inventory lists two physical A40s; one GPU was allocated. Child reached the memory guard after its single-visible-GPU check.
- **Estimated duration:** About20–45min after start (0.33–0.75GPU-h), excluding queue time; unmeasured loading/checkpoint/fallback overhead can extend this. Check in about30min after the begin email; no background log monitoring.
- **Actual runtime:** 73seconds (1m13s), scheduler start to end; no training updates completed.
- **Recovery:** Two rotating atomic checkpoint slots per condition, every five updates and final20; both models/optimizers, scaler/scheduler, CPU/CUDA/Python/NumPy RNG and batch position. Resume validates source/config/software/model/data hashes and cannot exceed20 updates. Resubmit the same command after interruption; no automatic resubmission.
- **Email:** Begin/end/abort to `dbeeby@bu.edu`; qstat confirms abe.
- **Scheduler output:** `runs/grmd-m2.o8153591`.
- **Existing outputs:** `results/M2-pixart-gad-setup/run.json` (failed), attempts.json, preflight.json, run-source.json, smoke-train.jsonl. No training checkpoint/timing or generated samples. Planned outputs: `results/M2-pixart-gad-setup/` run/attempt/preflight/source records, per-arm timing/checkpoints, three eight-image grids plus comparison and sample metadata. No confirmation/test content read by the job.
- **Environment:** `.venv-t2i`, HF_HOME `/projectnb/cs505am/students/dbeeby/hf_cache`; no CUDA module selected. Config `configs/pixart/m2.json`, training seed5101, generation seeds5150–5157.
- **Verification:** Existing138-test final suite and environment/import/parser/cache checks apply to unchanged code. GPU training memory/timing, real model pipeline and CUDA resume remain unverified. Next: fix/test the nominal-48GB GPU guard, preserve this failed attempt, and obtain approval for resubmission.

## Job 8131672 — E9 continue MNIST teachers100→150

- **Description:** Continue both E8 RF/DDPM teachers for fifty additional epochs from full current-model/AdamW/EMA/RNG recovery. Preserve epoch100 control, save epoch150 and run the fixed development sampler grid with unchanged E6 evaluation/gates. No real confirmation or response training.
- **Branch / commits:** `E9-mnist-150-epochs`; preregistration `b9d6789`, tested implementation `36c32272485dc52f5c905111efed2805f577ef68`. Clean executed HEAD `293247e5a6f92ba95d2b54f1bb97cb2d04b3597b`. Parent job8118391 / clean source6a95d03, artifacts pinned by E8 result-manifest.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-15 11:38:33 EDT via `scc1`, held while registering job metadata, then released from the clean registered tree.
- **Started:** 2026-10-15 11:40:46 EDT.
- **Ended:** 2026-10-15 13:31:22 EDT.
- **Status:** Completed (`failed=0`, `exit_status=0`); no eligible teacher-and-guidance handoff.
- **Requested resources:** 1 GPU>=16GB,8 CPU cores,4GB/core (32GB total),12h walltime (`h_rt=43200`). Actual qstat verifies all resources and parallel omp8/range8. Numerical affinity/pools <=8, inter-op1.
- **Execution host / GPU:** `scc-202.scc.bu.edu`; one allocated Tesla V100-SXM2-16GB (16,384MiB). Node-wide listing includes four physical GPUs; job used one.
- **Actual runtime:** 6,636seconds (1h50m36s), scheduler start to end.
- **Estimated duration:** About2–4h after start on comparable V100; generated saved-timing planning estimates2.06GPUh unguided /3.43GPUh conditional guidance. Heuristic margins, not bounds; queue delay additional. Check in about3h after begin email or at end/abort notification.
- **Recovery:** `results/E9-mnist-150-epochs/models/{flow,diffusion}-recovery.pt`, atomic every epoch. Validated full parent-state import starts101 without rerunning1–100; subsequent same-command submissions reuse advanced recovery and completed sampling caches. Resume validates source/spec/config/input hashes and parent lineage; incompatible state fails instead of resetting. At most unfinished epoch/unit repeats; no automatic scheduler resubmission.
- **Email:** Begin/end/abort to `dbeeby@bu.edu`; qstat verified `mail_options=abe`.
- **Scheduler output:** `runs/grmd-e9.o8131672`.
- **Generated outputs:** `reports/e9-mnist-150-epochs.json/.md`; child snapshots100/150, per-seed NPZ/JSON/grid caches, paired changes and selection under ignored `results/E9-mnist-150-epochs/`. All formal outputs present; both150-epoch histories, four retained milestone hashes and all66 completed unit JSON/NPZ pairs verified.
- **Verification:** 124 tests passed (94.848s), tiny synthetic end-to-end interruption/replay and exact continuation both families; parent preflight hashes/optimizer39100/next101 match. No real confirmation/test archives opened. Formal CUDA continuation succeeded; checkpoint/software/source provenance and eight-core affinity/pools verified. No restart required.

- **Result:** RF epoch150/100steps unguided quality 0.807333 ± 0.001886 passes teacher quality/coverage, paired quality gain +0.032667. All12 RF guidance settings fail the frozen combined gates: maximum CSR gain 0.063333 (<0.10), with quality 0.622000 at that setting. DDPM best150-epoch quality 0.776667 ± 0.008994 (100steps) stays below0.80; its guidance skipped. Both selections null; no confirmation/response run. Generated evidence: `experiments/E9-mnist-150-epochs/summary.md` and `result-manifest.json`.

## Job 8118391 — E8 capacity-scaled MNIST teacher

- **Description:** Train independent 6,469,889-parameter RF/DDPM teachers with AdamW, warmup/clipping/EMA; compare exact 20/50/100 snapshots and fixed dev-only Euler/DDIM grid with frozen E6 evaluation. Default execution stops before real confirmation, including after a dev pass.
- **Branch / commits:** `E8-mnist-capacity-teacher`; preregistration `ddafee1`, tested implementation `6db2ae1`. Pre-release follow-up records the approved twelve-hour budget, scheduler resources and job ID; clean executed HEAD `6a95d036a1be95cd44b0707997f2fce1c885d13a`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-15 02:23:41 EDT via `scc1`, initially held for registration. Initial four-hour request changed to twelve hours while held, following user steering.
- **Started:** 2026-10-15 02:33:29 EDT.
- **Ended:** 2026-10-15 05:47:18 EDT.
- **Status:** Completed (`failed=0`, `exit_status=0`); scientific development gate failed.
- **Requested resources:** 1 GPU >=16 GB, 8 CPU cores, 4 GB memory per core (32 GB total), twelve-hour walltime (`h_rt=43200`). CPU affinity and all numerical pools capped at eight allocated cores; PyTorch inter-op one.
- **Execution host / GPU:** `scc-203.scc.bu.edu`; one allocated Tesla V100-SXM2-16GB (16,384 MiB). Node-wide listing shows four physical GPUs; one requested/used.
- **Actual runtime:** 11,629 seconds (3h 13m 49s), scheduler start to end.
- **Estimated duration:** Rough CPU-derived planning range 9.84--49.18 GPU-hours through worst-case development for both families, using unmeasured 10--50x GPU speed assumptions. This is not a GPU benchmark or upper bound. First job capped at twelve hours; check in about 3--4 hours after start for measured progress, or at email notification. Queue delay is additional.
- **Recovery:** Atomic per-epoch current model/AdamW/EMA/global step/warmup/RNG/loader/noise state; milestone and completed-output integrity checks. Resume automatically when the same script is resubmitted against unchanged execution source/spec/config/inputs. At most the current unfinished epoch or sampling unit is repeated. Completed teachers/units are reused. Checkpoints: `results/E8-mnist-capacity-teacher/models/{flow,diffusion}-recovery.pt`; no automatic resubmission is configured.
- **Email:** Begin, end and abort to `dbeeby@bu.edu`; scheduler verifies `mail_options=abe`.
- **Scheduler output:** `runs/grmd-e8.o8118391`.
- **Generated outputs:** `reports/e8-mnist-capacity-teacher.json/.md`; ignored model/recovery/milestone files, training histories, grids, raw unit NPZ/JSON caches and frozen selection under `results/E8-mnist-capacity-teacher/`.
- **Result:** `development_no_eligible_teacher_guidance`. Both 100-epoch histories, six snapshots and all 45 unguided arm-seed units verified. flow epoch100/100steps quality 0.774667 ± 0.010873; diffusion epoch100/250steps quality 0.765333 ± 0.005249. Every candidate remains below 0.80 quality, so no guidance/confirmation or response training. Generated table and hashes: `experiments/E8-mnist-capacity-teacher/summary.md` and `result-manifest.json`. No restart was needed; official tests and real confirmation remain untouched.

## Job 8101277 — E7 MNIST longer teacher training

- **Description:** Train RF and DDPM teachers continuously to 100 epochs; compare exact EMA snapshots at 20/50/100 with frozen E6 classifiers, samplers and quality gates. Confirm only eligible longer-training selections; no response training.
- **Branch / commits:** `E7-mnist-longer-training`; preregistration `40e392f`, implementation `3f53cd4`, clean executed HEAD `2d54202`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-14 15:37:40 EDT via `scc1`, initially held for metadata registration.
- **Started:** 2026-10-14 15:41:30 EDT.
- **Ended:** 2026-10-14 16:07:50 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`); scientific development gate failed.
- **Requested resources:** 1 GPU >=16 GB, 8 CPU cores, 4 GB memory per core (32 GB total), four-hour ceiling.
- **Execution host / GPU:** `scc-203.scc.bu.edu`; one allocated Tesla V100-SXM2-16GB (16,384 MiB). The node-level nvidia-smi listing shows four physical GPUs; the job requested/used one.
- **Actual runtime:** 1,580 seconds (26 minutes 20 seconds), scheduler start to end.
- **Estimated duration:** 20--60 minutes after scheduling; queue delay is additional.
- **Recovery:** Atomic model/optimizer/EMA/noise/loader/global RNG recovery every epoch, retained 20/50/100 snapshots and arm-seed output caches under `results/E7-mnist-longer-training/`; source/spec/config/input/checkpoint integrity verified on resume.
- **Email:** Begin, end, and abort to `dbeeby@bu.edu`; scheduler verifies `mail_options=abe`.
- **Scheduler output:** `runs/grmd-e7.o8101277`.
- **Generated outputs:** `reports/e7-mnist-longer-training.json`, `reports/e7-mnist-longer-training.md`; ignored training histories/checkpoints, arm-seed NPZ/JSON outputs, first-six grids and frozen selection. Confirmation artifacts only if development has an eligible longer-duration selection.
- **Result:** `development_no_eligible_duration_guidance`. Both teachers completed 100 epochs, all six exact EMA snapshots and all 18 unguided arm-seed units. Longer duration improves the measured quality proxies, but all snapshots remain below the fixed quality floor; all guidance grids skipped and confirmation remained unopened. Generated result table: `experiments/E7-mnist-longer-training/summary.md`; hashes/paths: `experiments/E7-mnist-longer-training/manifest.md`. Official tests stay untouched; no follow-on response job submitted.

## Job 8089809 — A5 MNIST quality-proxy audit

- **Description:** Decompose E6 saved quality rejections and measure real development-image pixel-manifold acceptance. No learned-model calls, sampling, training or threshold changes.
- **Branch / commits:** `A5-mnist-quality-proxy-audit`; implementation `acf7319`, clean executed HEAD `1a25e12`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-14 11:30:13 EDT via `scc1`, initially held for metadata registration.
- **Started:** 2026-10-14 11:35:57 EDT.
- **Ended:** 2026-10-14 11:36:36 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU >=16 GB, 4 CPU cores, 4 GB memory per core (16 GB total), fifteen-minute ceiling.
- **Execution host / GPU:** `scc-q26.scc.bu.edu`; one allocated NVIDIA Tesla V100-PCIE-16GB (16,384 MiB reported).
- **Actual runtime:** 39 seconds, scheduler start to end.
- **Estimated duration:** 1--3 minutes after scheduling, fifteen-minute ceiling.
- **Recovery:** Atomic per-real-image-batch caches under `results/A5-mnist-quality-proxy-audit/`, with source/spec/config/data/hash validation.
- **Email:** Begin, end, and abort to `dbeeby@bu.edu` (`mail_options=abe`).
- **Scheduler output:** `runs/grmd-a5.o8089809`.
- **Generated outputs:** `reports/a5-mnist-quality-proxy-audit.json`, `reports/a5-mnist-quality-proxy-audit-summary.md`, `reports/a5-mnist-quality-proxy-audit.png` (300 dpi), and real-membership cache units. Generated summary committed as `analysis/A5-mnist-quality-proxy-audit/summary.md`.
- **Result:** `real_proxy_lower_bound_meets_gate`. See generated summary for real acceptance/bounds and every saved arm's rejection components. The registered interpretation prioritizes a new teacher-quality study with frozen evaluators. E6 remains negative; no model calls, new sampling or training occurred. Real confirmation and official/disk test archives remain unopened. Check only at user-requested check-ins.

## Job 8070857 — E6 MNIST teacher and evaluation calibration

- **Description:** Train separate guidance/evaluation classifiers and RF/DDPM teachers on MNIST training-derived splits; calibrate internal digit guidance with independent quality/diversity proxies and confirm only eligible selections.
- **Branch / commits:** `E6-mnist-teacher-calibration`; implementation `084de5a`, clean executed HEAD `32ababf`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-13 17:44:22 EDT via `scc1`, initially held for metadata registration.
- **Started:** 2026-10-13 17:54:24 EDT.
- **Ended:** 2026-10-13 18:02:38 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`); scientific outcome is negative development calibration.
- **Requested resources:** 1 GPU >=16 GB, 8 CPU cores, 4 GB host memory per core (32 GB total), four-hour walltime.
- **Execution host / GPU:** `scc-218.scc.bu.edu`; one allocated NVIDIA A40 (46,068 MiB reported).
- **Actual runtime:** 8:14 (494 seconds), scheduler start to end.
- **Estimated duration:** About 20--90 minutes after scheduling; provisional four-hour ceiling.
- **Recovery:** Atomic per-epoch optimizer/EMA/RNG/loader checkpoints in `results/E6-mnist-teacher-calibration/models/`, plus hash-validated arm/seed evaluation units and frozen selection. Same script resumes with unchanged execution sources/spec/configuration/inputs.
- **Email:** Begin, end, and abort to `dbeeby@bu.edu` (`mail_options=abe`).
- **Scheduler output:** `runs/grmd-e6.o8070857`.
- **Expected outputs:** `reports/e6-mnist-teacher-calibration.json`, `reports/e6-mnist-teacher-calibration-summary.md`, and `results/E6-mnist-teacher-calibration/` including model histories/checkpoints, raw image units and fixed-order sample grids. Real confirmation file opens only after eligible selection; official test files were never downloaded.
- **Result:** `development_no_eligible_teacher_guidance`; neither family passed the unguided/guided quality gates. Both classifiers passed accuracy requirements. Complete generated results in `experiments/E6-mnist-teacher-calibration/summary.md`. Real confirmation stayed unopened, no confirmation samples were generated, and no response model was trained. Next is a separately registered quality-proxy audit. Check status only when the user requests it.

## Job 7999572 — E5 hidden-window oracle-state response

- **Description:** Train four fixed response objectives for E4's passing long guidance window; select on development only, then confirm an eligible model on fresh targets.
- **Branch / commits:** `E5-window-response`; implementation `73ec505`, clean executed HEAD `8afa394`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-09 18:44:54 EDT via `scc1`, initially held for metadata registration. The prior overnight turn was interrupted before submission; this is the first E5 job.
- **Started:** 2026-10-09 18:47:01 EDT.
- **Ended:** 2026-10-09 18:50:44 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB memory, 8 CPU cores, 4 GB host memory per core (32 GB total), twelve-hour walltime.
- **Execution host / GPU:** `scc-201.scc.bu.edu`; one allocated NVIDIA Tesla V100-SXM2-16GB (16,384 MiB reported; startup inventory lists all four host GPUs).
- **Actual runtime:** 3:43 (223 seconds), from scheduler start to end.
- **Estimated duration at submission:** About 2--9 hours after scheduling, hardware dependent; twelve-hour ceiling. This estimate was substantially too high; all four 20-epoch candidates completed in the recorded 223-second job.
- **Recovery:** Atomic per-batch pair caches in `results/E5-window-response/`; per-epoch/candidate checkpoint `artifacts/e5-window-recovery.pt`. Resume validates configuration, execution sources, specification, inputs and cached output hashes.
- **Email:** Begin, end, and abort to `dbeeby@bu.edu` (`mail_options=abe`).
- **Scheduler output:** `runs/grmd-e5.o7999572`.
- **Generated outputs:** `reports/e5-window-response.json`, `.png`, `reports/e5-window-response-summary.md`, `results/E5-window-response/`, selected model `artifacts/e5-window-response.pt`, recovery checkpoint `artifacts/e5-window-recovery.pt`, and fresh `data/benchmark/e5_confirmation_targets.npz`. Generated summary committed as `experiments/E5-window-response/summary.md`.
- **Result:** Passed all three registered relative-to-scalar conditions; selected lambda 1.0 at epoch 20. See the generated summary for all methods and confirmation-seed variance. Absolute learned validity remains substantially below oracle validity; passing does not establish useful image quality or an inference speedup. Status checked only at user-requested check-ins.

## Job 7975143 — E4 teacher control headroom

- **Description:** Compare repeated centroid guidance over four windows and single state slides; select on development data and confirm selected arms on fresh targets.
- **Branch / commits:** `E4-teacher-control-headroom`; implementation `beb5934`, clean executed HEAD `cad1197`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-08 23:30:06 EDT via `scc1`, initially held for metadata registration.
- **Started:** 2026-10-08 23:34:03 EDT.
- **Ended:** 2026-10-08 23:35:40 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB memory, 4 CPU cores, 8 GB host memory per core (32 GB total), 1-hour walltime.
- **Execution host / GPU:** `scc-506.scc.bu.edu`; one allocated NVIDIA L40S (46,068 MiB reported; startup inventory lists all four host GPUs).
- **Actual runtime:** 1:37 (97 seconds), from scheduler start to end; the experiment command reported 67.151399 seconds.
- **Estimated duration:** 3--15 minutes after scheduling, with a 1-hour ceiling.
- **Recovery:** Atomic per-phase/arm/seed units and hash-validated recovery manifest under `results/E4-teacher-control-headroom/`.
- **Email:** Begin, end, and abort to `dbeeby@bu.edu` (`mail_options=abe`).
- **Scheduler output:** `runs/grmd-e4.o7975143`.
- **Generated outputs:** `reports/e4-teacher-control-headroom.json`, `.png`, `reports/e4-teacher-control-headroom-summary.md`, `results/E4-teacher-control-headroom/`, and `data/benchmark/e4_confirmation_targets.npz`. The generated summary is committed as `experiments/E4-teacher-control-headroom/summary.md`.
- **Result:** `hidden_intervention_viable`. See the generated summary for all arms and seed variance. The smallest passing hidden guidance window is `long` (15 boundaries, total strength 1600); the selected state slide also passes. Single and short windows fail the CSR threshold. E4 measures teacher control; approximate-state work still requires a successful new oracle-state response experiment. Status is checked only at user-requested check-ins.

## Job 7965113 — E3 teacher-guidance calibration

- **Description:** Sweep the registered five guidance strengths and three intervention times on development data, freeze one eligible setting if present, and evaluate only that setting against the current reference and unguided control on fresh confirmation targets.
- **Branch / commits:** `E3-teacher-guidance-calibration`; implementation `9b6e65b`, clean executed HEAD `3ca0f89`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-08 13:22:04 EDT, initially held for job-log registration.
- **Started:** 2026-10-08 13:29:21 EDT.
- **Ended:** 2026-10-08 13:30:33 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 4 CPU cores, 8 GB per core (32 GB total), and a 1-hour wall-time limit.
- **Execution host:** `scc-218.scc.bu.edu`.
- **GPU model:** NVIDIA A40 (46,068 MiB reported).
- **Actual runtime:** 1:12 (72 seconds), from scheduler start to end; the calibration command reported 57.38 seconds.
- **Estimated duration at submission:** About 5--20 minutes after scheduling; the run completed faster. The enforced upper bound was 1 hour.
- **Recovery:** Atomic per-phase/setting/seed NPZ units and `results/E3-teacher-guidance-calibration/recovery.json`; resume validates source, configuration, inputs, and every completed artifact hash.
- **Email notifications:** Begin, end, and abort events to `dbeeby@bu.edu` (`mail_options=abe`).
- **Combined scheduler output:** `runs/grmd-e3.o7965113`.
- **Generated outputs:** `results/E3-teacher-guidance-calibration/`, `data/benchmark/e3_confirmation_targets.npz`, `reports/e3-teacher-guidance-calibration.json`, `reports/e3-teacher-guidance-calibration.png`, and `reports/e3-teacher-guidance-calibration-summary.md`; the generated summary is committed as `experiments/E3-teacher-guidance-calibration/summary.md`.
- **Result:** Development selected guidance strength 100 at intervention time 0.3. On fresh confirmation, selected versus reference (strength 200, time 0.5) CSR was `0.06567 ± 0.01050` versus `0.04600 ± 0.00804`, and validity was `0.97600 ± 0.00535` versus `0.90567 ± 0.00403`. All three registered conditions passed. E3 calibrates the teacher but does not reopen E2 or unlock approximate-state work.

## Job 7963748 — A3 E2 residual-validity analysis

- **Description:** Replay the frozen E2 confirmation protocol and diagnose the 247 scalar-valid/structured-invalid pairs without training, model selection, or test-archive access.
- **Branch / commits:** `A3-e2-validity-analysis`; implementation `f3ce5b4`, clean executed HEAD `243c21e`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-08 12:04:54 EDT, initially held for job-log registration.
- **Started:** 2026-10-08 12:06:04 EDT.
- **Ended:** 2026-10-08 12:07:12 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 4 CPU cores, and a 1-hour wall-time limit.
- **Execution host:** `scc-202.scc.bu.edu`.
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 1:08 (68 seconds), from scheduler start to end; the analysis command ran for about 19 seconds.
- **Estimated duration at submission:** About 5--15 minutes after scheduling; the run completed faster. The enforced upper bound was 1 hour.
- **Email notifications:** Begin, end, and abort events to `dbeeby@bu.edu` (`mail_options=abe`).
- **Combined scheduler output:** `runs/grmd-a3.o7963748`.
- **Generated outputs:** `results/A3-e2-validity-analysis/per-sample.csv`, `reports/a3-e2-validity.json`, `reports/a3-e2-validity.png`, and `reports/a3-e2-validity-summary.md`; the generated summary is committed as `analysis/A3-e2-validity-analysis/summary.md`.
- **Result:** The clean replay reproduced the E2 reference within `6.61e-10`, below the registered `1e-6` tolerance, and recovered the exact 247-case primary cohort. Low disk IoU affected 196 cases (79.35%) and was the sole failure flag above the 50% dominance threshold. The registered interpretation recommends stronger structure/shape preservation. A3 is descriptive; E2 remains failed and approximate-state E3 remains blocked.

## Job 7932012 — E2 structure-aware response rerun

- **Description:** Rerun the unchanged registered E2 four-candidate grid with per-epoch recovery checkpoints, then run the fresh confirmation only if a candidate passes the development eligibility gate.
- **Branch / commits:** `E2-structure-aware-response`; checkpointing implementation `06b1103`, clean executed HEAD `2db8024`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-07 12:51:03 EDT, initially held for job-log registration.
- **Started:** 2026-10-07 12:55:22 EDT.
- **Ended:** 2026-10-07 21:01:11 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 8 CPU cores, and a 12-hour wall-time limit.
- **Execution host:** `scc-202.scc.bu.edu`.
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 8:05:49 (29,149 seconds), from scheduler start to end.
- **Estimated duration at submission:** About 7--9 hours after scheduling; the actual runtime was within this estimate. The enforced upper bound was 12 hours.
- **Recovery checkpoint:** `artifacts/e2-structured-recovery.pt`, written atomically after every epoch and candidate boundary. Resume validates the teacher checkpoint, dataset archives, resolved hyperparameters, seeds, and candidate grid.
- **Email notifications:** Begin, end, and abort events to `dbeeby@bu.edu` (`mail_options=abe`).
- **Combined scheduler output:** `runs/grmd-e2.o7932012`.
- **Generated outputs:** `reports/e2-structured-training.json`, `artifacts/e2-structured-recovery.pt`, `artifacts/e2-structured-response.pt`, `reports/e2-structure-aware-confirmation.json`, and `reports/e2-structure-aware-confirmation.png`.
- **Result:** The selected candidate (`lambda=0.1`, epoch 20) passed development eligibility and improved confirmation response MSE (`0.003801 < 0.014047`), CSR (`0.03933 > 0.02333`), and validity relative to frozen E1 (`0.82800 > 0.71267`). It failed the required scalar-validity margin: scalar validity was `0.85333`, requiring at least `0.83333`, while the structured model reached `0.82800`. E2 therefore failed and approximate-state E3 remains blocked.

## Job 7910819 — E2 structure-aware oracle-state response

- **Description:** Train four registered structure-aware response candidates from shared E1 training pairs, select only an eligible candidate on the fixed development partition, and, if eligible, evaluate it once on the fresh E2 confirmation archive.
- **Branch / implementation commit:** `E2-structure-aware-response` / `d58433e0f4f65a5984fa2d7ecd7b144b64023b57`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-06 21:59:57 EDT, initially held for job-log registration.
- **Started:** 2026-10-06 22:03:15 EDT.
- **Ended:** 2026-10-07 04:03:16 EDT.
- **Status:** Failed at the wall-time limit (`failed=100`, `exit_status=137`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 8 CPU cores, and a 6-hour wall-time limit.
- **Execution host:** `scc-201.scc.bu.edu`.
- **GPU model:** NVIDIA V100 (from the SCC host resource record).
- **Actual runtime:** 6:00:01 (21,601 seconds), from scheduler start to forced termination.
- **Estimated duration at submission:** About 2--3 hours after scheduling; this estimate was too low. The run reached the enforced 6-hour limit before completing the four-candidate grid.
- **Combined scheduler output:** `runs/grmd-e2.o7910819`.
- **Generated output:** `data/benchmark/e2_confirmation_targets.npz`. No training report, checkpoint, or confirmation report was produced.
- **Result:** Operational failure before any candidate result was reported. The process was killed during the fixed training grid, so this job provides no E2 metric or selection evidence and requires a clean rerun under a revised compute ceiling.

## Job 7908798 — A1 E1 validity-failure analysis

- **Description:** Replay the fixed E1 validation evaluation and diagnose paired scalar-valid/learned-invalid outputs without retraining.
- **Branch / implementation commit:** `A1-e1-validity-analysis` / `7b989d835ce1b19ee69ca2d85ff8af31adb40cbe`.
- **SCC project:** `cs505am`.
- **Submitted:** 2026-10-06 19:00:55 EDT, initially held for job-log registration.
- **Started:** 2026-10-06 19:04:46 EDT.
- **Ended:** 2026-10-06 19:05:16 EDT.
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 4 CPU cores, and a 1-hour wall-time limit.
- **Execution host:** `scc-203.scc.bu.edu`.
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 30 seconds from scheduler start to end; the analysis command ran for 14 seconds.
- **Estimated duration at submission:** About 5--15 minutes after scheduling; the actual run completed faster. The enforced upper bound was 1 hour.
- **Combined scheduler output:** `runs/grmd-a1.o7908798`.
- **Generated outputs:** `results/A1-e1-validity-analysis/per-sample.csv`, `reports/a1-e1-validity.json`, `reports/a1-e1-validity.png`, and `reports/a1-e1-validity-summary.md`.
- **Result:** The replay matched every registered E1 aggregate within `4.66e-10`. Among 367 scalar-valid/learned-invalid pairs, 326 (88.83%) failed the disk-IoU threshold, making low disk IoU the sole dominant mechanism. The registered interpretation rule recommends a structure-aware response objective.

## Job 7899825 — E1 oracle-state response

- **Description:** Recreated the registered teacher, trained the oracle-state response model, and evaluated E1 on the fixed validation partition and seeds.
- **Branch / commit:** `E1-oracle-response` / `3a1e4e0689c679ab9adbb117561b4c3075d53fee`
- **SCC project:** `cs505am`
- **Submitted:** 2026-10-06 12:32:01 EDT
- **Started:** 2026-10-06 12:32:41 EDT
- **Ended:** 2026-10-06 14:10:52 EDT
- **Status:** Completed successfully (`failed=0`, `exit_status=0`).
- **Requested resources:** 1 GPU with at least 16 GB GPU memory, 8 CPU cores, and a 12-hour wall-time limit.
- **Execution host:** `scc-204.scc.bu.edu`
- **GPU model:** NVIDIA Tesla V100-SXM2-16GB.
- **Actual runtime:** 1:38:11 (5,891 seconds), from scheduler start to end.
- **Combined scheduler output:** `runs/grmd-e1.o7899825`.
- **Generated reports:** `reports/e1-teacher-training.json`, `reports/e1-response-training.json`, `reports/e1-oracle-response.json`, and `reports/e1-oracle-response.png`.
- **Result:** The learned response beat the scalar baseline on response MSE (`0.005005 < 0.015315`) and constraint satisfaction (`0.03292 > 0.02250`) but failed the validity criterion (`0.72958` versus `0.84833`; maximum permitted deficit `0.02`). E1 therefore failed its registered gate.
- **Provenance note:** The teacher-training report records `git_dirty=true` because Grid Engine created its untracked scheduler-output file in the repository root before that report captured provenance. The response-training and evaluation reports record clean commit `3a1e4e0`; no tracked source file differed from that commit.

## A14 fresh masked KID check (branch A14-fresh-masked-kid)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8998582|A14 masked/unmasked KID intervals on 256 E22 fresh rows × 3 (E34 selected, M1, tdm_plain, guided teacher); commit a97760c, checkout .worktrees/A14-execution-a97760c|2026-11-28|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-11-28 12:19–12:27 UTC-local|scc-503 L40S / 475 s; exit 0; results/A14-fresh-masked-kid/report.json|

## E35 background-protected combination (branch E35-background-protected-combination)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|8999647|E35 Stage 1 tuning grid on E22 fresh rows, replicate 0 (12 configs); commit ccfca12, checkout .worktrees/E35-execution-ccfca12|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|**failed at startup**: ValueError approved immutable SCC E19 job required (E19_COMMIT passed as short hash); no outputs|
|8999648|E35 Stage 1 tuning grid, replicate 1; same commit/checkout|2026-11-28|same|2026-11-28|**failed at startup**: ValueError approved immutable SCC E19 job required (E19_COMMIT passed as short hash); no outputs|
|8999649|E35 Stage 1 tuning grid, replicate 2; same commit/checkout|2026-11-28|same|2026-11-28|**failed at startup**: ValueError approved immutable SCC E19 job required (E19_COMMIT passed as short hash); no outputs|
|8999688|E35 Stage 1 tuning grid, replicate 0 (resubmitted with full commit hash); commit ccfca12, checkout .worktrees/E35-execution-ccfca12|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 2525 s; replicate_completed|
|8999689|E35 Stage 1 tuning grid, replicate 1 (resubmitted with full commit hash); commit ccfca12, checkout .worktrees/E35-execution-ccfca12|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 2751 s; replicate_completed|
|8999690|E35 Stage 1 tuning grid, replicate 2 (resubmitted with full commit hash); commit ccfca12, checkout .worktrees/E35-execution-ccfca12|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 2552 s; replicate_completed|
|8999885|E35 Stage 2 confirmation, replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075 on STUDY1 rows 256–511); commit 372876b, checkout .worktrees/E35-execution-372876b|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 1499 s; replicate_completed|
|8999886|E35 Stage 2 confirmation, replicate 1 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075 on STUDY1 rows 256–511); commit 372876b, checkout .worktrees/E35-execution-372876b|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 1537 s; replicate_completed|
|8999887|E35 Stage 2 confirmation, replicate 2 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075 on STUDY1 rows 256–511); commit 372876b, checkout .worktrees/E35-execution-372876b|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 1481 s; replicate_completed|

## A15 confirm-row KID intervals (branch A15-confirm-masked-kid)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9010304|A15 KID/masked KID intervals on E35 confirmation rows (256 × 3); commit 919d110, checkout .worktrees/A15-execution-919d110|2026-11-28|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-11-28|scc-513 L40S / 485 s; exit 0; results/A15-confirm-masked-kid/report.json|

## E36 M1-relative confirmation (branch E36-m1-relative-confirmation)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9010348|E36 generation, replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075 on STUDY1 rows 512–767); commit 955e0d1, checkout .worktrees/E36-execution-955e0d1|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 1600 s; replicate_completed|
|9010349|E36 generation, replicate 1; same commit/checkout|2026-11-28|same|2026-11-28|L40S / 1662 s; replicate_completed|
|9010350|E36 generation, replicate 2; same commit/checkout|2026-11-28|same|2026-11-28|L40S / 1550 s; replicate_completed|
|9010844|E36 kid_ci intervals (KID_UNIT=e36); same checkout|2026-11-28|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-11-28|scc-505 L40S / 350 s; exit 0; results/E36-m1-relative-confirmation/kid-ci/report.json|

## E37 closed-set confirmation (branch E37-closed-set-confirmation)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9011063|E37 generation, replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075 on the 256 closed confirmation rows); commit be2df78, checkout .worktrees/E37-execution-be2df78|2026-11-28|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-28|L40S / 1807 s; replicate_completed|
|9011064|E37 generation, replicate 1; same commit/checkout|2026-11-28|same|2026-11-28|L40S / 2019 s; replicate_completed|
|9011065|E37 generation, replicate 2; same commit/checkout|2026-11-28|same|2026-11-28|L40S / 1723 s; replicate_completed|
|9015290|E37 kid_ci intervals (KID_UNIT=e37); same checkout|2026-11-29|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-11-29|scc-508 L40S / 456 s; exit 0; results/E37-closed-set-confirmation/kid-ci/report.json|

## E38 clean-background selection and large confirmation (branch E38-clean-background-large-confirmation)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9018975|E38 Stage 1 tuning, set B replicate 0 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1012 s; replicate_completed|
|9018976|E38 Stage 1 tuning, set B replicate 1 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 978 s; replicate_completed|
|9018977|E38 Stage 1 tuning, set B replicate 2 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 929 s; replicate_completed|
|9018978|E38 Stage 1 tuning, set C replicate 0 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1012 s; replicate_completed|
|9018979|E38 Stage 1 tuning, set C replicate 1 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 930 s; replicate_completed|
|9018980|E38 Stage 1 tuning, set C replicate 2 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1012 s; replicate_completed|
|9018981|E38 Stage 1 tuning, set D replicate 0 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 941 s; replicate_completed|
|9018982|E38 Stage 1 tuning, set D replicate 1 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 976 s; replicate_completed|
|9018983|E38 Stage 1 tuning, set D replicate 2 (4 new candidates); commit dd4c047, checkout .worktrees/E38-execution-dd4c047|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 947 s; replicate_completed|
|9019499|E38 Stage 2 confirmation, shard 0 replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12288–12543); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1532 s; replicate_completed|
|9019501|E38 Stage 2 confirmation, shard 0 replicate 1 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12288–12543); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1536 s; replicate_completed|
|9019502|E38 Stage 2 confirmation, shard 0 replicate 2 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12288–12543); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1497 s; replicate_completed|
|9019503|E38 Stage 2 confirmation, shard 1 replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12544–12799); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1497 s; replicate_completed|
|9019504|E38 Stage 2 confirmation, shard 1 replicate 1 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12544–12799); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1548 s; replicate_completed|
|9019505|E38 Stage 2 confirmation, shard 1 replicate 2 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12544–12799); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1502 s; replicate_completed|
|9019506|E38 Stage 2 confirmation, shard 2 replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12800–13055); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1490 s; replicate_completed|
|9019507|E38 Stage 2 confirmation, shard 2 replicate 1 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12800–13055); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1722 s; replicate_completed|
|9019508|E38 Stage 2 confirmation, shard 2 replicate 2 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 12800–13055); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1708 s; replicate_completed|
|9019509|E38 Stage 2 confirmation, shard 3 replicate 0 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 13056–13311); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1485 s; replicate_completed|
|9019510|E38 Stage 2 confirmation, shard 3 replicate 1 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 13056–13311); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1745 s; replicate_completed|
|9019511|E38 Stage 2 confirmation, shard 3 replicate 2 (teacher stores + tdm_plain + M1 + combo_full_n2_e030_p075_rmask on train2017 pool rows 13056–13311); commit c872313, checkout .worktrees/E38-execution-c872313|2026-11-29|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-29|L40S / 1788 s; replicate_completed|
|9021000|E38 pooled kid_ci (KID_UNIT=e38, 1,024 rows × 3); same checkout|2026-11-29|1 L40S /8 slots /4 workers /h_rt 2h; mail bea|2026-11-29|scc-510 L40S / 5269 s; exit 0; results/E38-clean-background-large-confirmation/kid-ci/report.json|

## E39 completeness checks (branch E39-completeness-checks)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9024806|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 0 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3904 s; replicate_completed|
|9024807|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 0 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 4004 s; replicate_completed|
|9024808|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 0 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3719 s; replicate_completed|
|9024809|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 1 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3907 s; replicate_completed|
|9024810|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 1 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3761 s; replicate_completed|
|9024811|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 1 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3839 s; replicate_completed|
|9024812|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 2 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3844 s; replicate_completed|
|9024813|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 2 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3837 s; replicate_completed|
|9024814|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 2 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 4076 s; replicate_completed|
|9024815|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 3 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 4104 s; replicate_completed|
|9024816|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 3 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3941 s; replicate_completed|
|9024817|E39 Part A (13 methods + teacher, train2017 rows 13312–14335), shard 3 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 3713 s; replicate_completed|
|9024818|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 0 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1567 s; replicate_completed|
|9024819|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 0 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1595 s; replicate_completed|
|9024820|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 0 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1587 s; replicate_completed|
|9024821|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 1 replicate 0; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1551 s; replicate_completed|
|9024822|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 1 replicate 1; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1580 s; replicate_completed|
|9024823|E39 Part B (tdm_plain/M1/method + teacher, 512 E14 val2017 rows), shard 1 replicate 2; commit 733f42c, checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 1512 s; replicate_completed|
|9028528|E39 Part A pooled kid_ci (KID_UNIT=e39a); checkout .worktrees/E39-execution-733f42c|2026-11-30|1 L40S /8 slots /4 workers /h_rt 4h; mail bea|2026-11-30|scc-511 L40S / 8633 s; exit 0|
|9028529|E39 Part B pooled kid_ci (KID_UNIT=e39b); same checkout|2026-11-30|1 L40S /8 slots /4 workers /h_rt 2h; mail bea|2026-11-30|scc-504 L40S / 1436 s; exit 0|

## E40 quality-aware matched latency (branch E40-matched-latency-quality)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9042336|E40 shard 0 replicate 0 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2807 s; replicate_completed|
|9042337|E40 shard 0 replicate 1 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2732 s; replicate_completed|
|9042338|E40 shard 0 replicate 2 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2643 s; replicate_completed|
|9042339|E40 shard 1 replicate 0 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2707 s; replicate_completed|
|9042340|E40 shard 1 replicate 1 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2779 s; replicate_completed|
|9042341|E40 shard 1 replicate 2 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2592 s; replicate_completed|
|9042342|E40 shard 2 replicate 0 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2753 s; replicate_completed|
|9042343|E40 shard 2 replicate 1 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2748 s; replicate_completed|
|9042344|E40 shard 2 replicate 2 (M1 ladder ×6 + method + tdm_plain + teacher, train2017 rows 14336–15103); commit e246912, checkout .worktrees/E40-execution-e246912|2026-11-30|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-11-30|L40S / 2670 s; replicate_completed|
|9044915|E40 pooled kid_ci (KID_UNIT=e40); checkout .worktrees/E40-execution-e246912|2026-12-01|1 L40S /8 slots /4 workers /h_rt 5h; mail bea|2026-12-01 (end 02:21)|scc-511 L40S / 6698 s; exit 0; results/E40-matched-latency-quality/kid-ci/report.json|

## E41 matched teacher (branch E41-matched-teacher)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9051133|E41 teacher_matched, shard 0 replicate 0 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 780 s; replicate_completed|
|9051134|E41 teacher_matched, shard 0 replicate 1 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 665 s; replicate_completed|
|9051135|E41 teacher_matched, shard 0 replicate 2 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 654 s; replicate_completed|
|9051136|E41 teacher_matched, shard 1 replicate 0 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 660 s; replicate_completed|
|9051137|E41 teacher_matched, shard 1 replicate 1 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 647 s; replicate_completed|
|9051138|E41 teacher_matched, shard 1 replicate 2 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 639 s; replicate_completed|
|9051139|E41 teacher_matched, shard 2 replicate 0 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 630 s; replicate_completed|
|9051140|E41 teacher_matched, shard 2 replicate 1 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 597 s; replicate_completed|
|9051141|E41 teacher_matched, shard 2 replicate 2 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 736 s; replicate_completed|
|9051142|E41 teacher_matched, shard 3 replicate 0 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 607 s; replicate_completed|
|9051143|E41 teacher_matched, shard 3 replicate 1 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 627 s; replicate_completed|
|9051144|E41 teacher_matched, shard 3 replicate 2 (E38 rows, E38 teacher stores as KID reference); commit f222719, checkout .worktrees/E41-execution-f222719|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01|L40S / 609 s; replicate_completed|

## A16 generation traces (branch A16-generation-traces)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9062766|A16 step-by-step traces: 3 E38 rows × 5 methods, frames + change maps + fidelity check; commit f1b5708, checkout .worktrees/A16-execution-f1b5708|2026-12-02|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-12-02, 160 s|completed, but the fidelity check **failed for `ours`** (trace fenced each nudge; the method fences each pair). Output moved to results/A16-generation-traces-mismatch-9062766|
|9062779|A16 traces re-run after the fix; commit 23aa801, checkout .worktrees/A16-execution-23aa801|2026-12-02|same|2026-12-02|completed; fidelity check passes for all 15 traces (mean pixel difference 0)|

## E42 fenced teacher (branch E42-fenced-teacher)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9062079|E42 teacher_fenced, shard 0 replicate 0 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062080|E42 teacher_fenced, shard 0 replicate 1 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062081|E42 teacher_fenced, shard 0 replicate 2 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062082|E42 teacher_fenced, shard 1 replicate 0 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062083|E42 teacher_fenced, shard 1 replicate 1 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062084|E42 teacher_fenced, shard 1 replicate 2 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062085|E42 teacher_fenced, shard 2 replicate 0 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062086|E42 teacher_fenced, shard 2 replicate 1 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062087|E42 teacher_fenced, shard 2 replicate 2 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062088|E42 teacher_fenced, shard 3 replicate 0 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062089|E42 teacher_fenced, shard 3 replicate 1 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|
|9062090|E42 teacher_fenced, shard 3 replicate 2 (E38 rows); commit d3fe7f8, checkout .worktrees/E42-execution-d3fe7f8|2026-12-01|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-01/02|replicate_completed|

## A17 matched-teacher trace (branch A17-matched-teacher-trace)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9067897|A17 traces: 3 E38 rows × 6 methods (adds the E41 matched teacher), frames + change maps + fidelity check; commit 0fd6677, checkout .worktrees/A17-execution-0fd6677|2026-12-02|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-12-02|completed; fidelity check passes for all 18 traces (mean pixel difference 0)|

## A18 table-teacher trace (branch A18-table-teacher-trace)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9068096|A18 traces: guided teacher with the table setting window-1-0.30 (+ the other 5 methods); commit f2097a0, checkout .worktrees/A18-execution-f2097a0|2026-12-02|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-12-02|completed; fidelity check passes for all 18 traces (mean pixel difference 0). Queued E43 jobs were set to priority -10 so this short job ran first|

## E44 early nudges + push only (branch E44-early-nudges-push-only)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9068478|E44 combo_early_n2_e030_p075, shard 0 replicate 0 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068480|E44 combo_early_n2_e030_p075, shard 0 replicate 1 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068481|E44 combo_early_n2_e030_p075, shard 0 replicate 2 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068482|E44 combo_early_n2_e030_p075, shard 1 replicate 0 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068483|E44 combo_early_n2_e030_p075, shard 1 replicate 1 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068484|E44 combo_early_n2_e030_p075, shard 1 replicate 2 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068485|E44 combo_early_n2_e030_p075, shard 2 replicate 0 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068486|E44 combo_early_n2_e030_p075, shard 2 replicate 1 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068487|E44 combo_early_n2_e030_p075, shard 2 replicate 2 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068488|E44 combo_early_n2_e030_p075, shard 3 replicate 0 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068489|E44 combo_early_n2_e030_p075, shard 3 replicate 1 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9068490|E44 combo_early_n2_e030_p075, shard 3 replicate 2 (E38 rows); commit a8d75f4, checkout .worktrees/E44-execution-a8d75f4|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|

## A21 fenced-teacher trace (branch A21-fenced-teacher-trace)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9070697|A21 traces: E42 fenced teacher (+ the other 6 methods); commit 35b8646, checkout .worktrees/A21-execution-35b8646|2026-12-02|1 L40S /8 slots /4 workers /h_rt 1h; mail bea|2026-12-02|completed; fidelity check passes for all 21 traces (mean pixel difference 0)|

## E43 anchored teacher (branch E43-anchored-teacher)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9067972|E43 teacher_anchored, shard 0 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067973|E43 teacher_anchored, shard 0 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067974|E43 teacher_anchored, shard 0 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067975|E43 teacher_anchored, shard 1 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067976|E43 teacher_anchored, shard 1 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067977|E43 teacher_anchored, shard 1 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067978|E43 teacher_anchored, shard 2 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071203|
|9071203|E43 teacher_anchored, shard 2 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067979|E43 teacher_anchored, shard 2 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071205|
|9071205|E43 teacher_anchored, shard 2 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067980|E43 teacher_anchored, shard 2 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071207|
|9071207|E43 teacher_anchored, shard 2 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067981|E43 teacher_anchored, shard 3 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071210|
|9071210|E43 teacher_anchored, shard 3 replicate 0 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067982|E43 teacher_anchored, shard 3 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071212|
|9071212|E43 teacher_anchored, shard 3 replicate 1 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
|9067983|E43 teacher_anchored, shard 3 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|—|cancelled while queued (priority had been lowered to -10 for A18/A21; users cannot raise it back); resubmitted as 9071215|
|9071215|E43 teacher_anchored, shard 3 replicate 2 (E38 rows); commit d33227a, checkout .worktrees/E43-execution-d33227a|2026-12-02 (resubmission)|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|2026-12-02|replicate_completed|
## E45 run-A push (branch E45-run-a-push)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9072530|E45 data shard 0 (prompts i mod 12 = 0; student replicate 0; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072531|E45 data shard 1 (prompts i mod 12 = 1; student replicate 1; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072532|E45 data shard 2 (prompts i mod 12 = 2; student replicate 2; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072533|E45 data shard 3 (prompts i mod 12 = 3; student replicate 0; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072534|E45 data shard 4 (prompts i mod 12 = 4; student replicate 1; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072535|E45 data shard 5 (prompts i mod 12 = 5; student replicate 2; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072536|E45 data shard 6 (prompts i mod 12 = 6; student replicate 0; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072537|E45 data shard 7 (prompts i mod 12 = 7; student replicate 1; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072538|E45 data shard 8 (prompts i mod 12 = 8; student replicate 2; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072539|E45 data shard 9 (prompts i mod 12 = 9; student replicate 0; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072540|E45 data shard 10 (prompts i mod 12 = 10; student replicate 1; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072541|E45 data shard 11 (prompts i mod 12 = 11; student replicate 2; run-A targets, 1 noise × 2 boxes); commit 408db45, checkout .worktrees/E45-execution-408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9072542|E45 training big_all_s0 (second stage, run-A targets); held on 9072530–9072541; commit 408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed: models big_all_s0–s2 saved; no traceback (filled 2026-12-05)|
|9072543|E45 training big_all_s1 (second stage, run-A targets); held on 9072530–9072541; commit 408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed: models big_all_s0–s2 saved; no traceback (filled 2026-12-05)|
|9072544|E45 training big_all_s2 (second stage, run-A targets); held on 9072530–9072541; commit 408db45|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed: models big_all_s0–s2 saved; no traceback (filled 2026-12-05)|

## E46 run-A evaluation (branch E46-run-a-evaluation)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9075862|E46 run-A student + 2 matched run-A teachers, shard 0 replicate 0 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075863|E46 run-A student + 2 matched run-A teachers, shard 0 replicate 1 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075864|E46 run-A student + 2 matched run-A teachers, shard 0 replicate 2 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075865|E46 run-A student + 2 matched run-A teachers, shard 1 replicate 0 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075866|E46 run-A student + 2 matched run-A teachers, shard 1 replicate 1 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075867|E46 run-A student + 2 matched run-A teachers, shard 1 replicate 2 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075868|E46 run-A student + 2 matched run-A teachers, shard 2 replicate 0 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075869|E46 run-A student + 2 matched run-A teachers, shard 2 replicate 1 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075870|E46 run-A student + 2 matched run-A teachers, shard 2 replicate 2 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075871|E46 run-A student + 2 matched run-A teachers, shard 3 replicate 0 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075873|E46 run-A student + 2 matched run-A teachers, shard 3 replicate 1 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9075874|E46 run-A student + 2 matched run-A teachers, shard 3 replicate 2 (E38 rows); held on 9072544; commit 4edf56d, checkout .worktrees/E46-execution-4edf56d|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|

## E47 run-A student variants (branch E47-run-a-student-variants)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9076168|E47 run-A student variants (anchor, nolate), shard 0 replicate 0 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076169|E47 run-A student variants (anchor, nolate), shard 0 replicate 1 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076170|E47 run-A student variants (anchor, nolate), shard 0 replicate 2 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076171|E47 run-A student variants (anchor, nolate), shard 1 replicate 0 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076172|E47 run-A student variants (anchor, nolate), shard 1 replicate 1 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076173|E47 run-A student variants (anchor, nolate), shard 1 replicate 2 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076174|E47 run-A student variants (anchor, nolate), shard 2 replicate 0 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076175|E47 run-A student variants (anchor, nolate), shard 2 replicate 1 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076176|E47 run-A student variants (anchor, nolate), shard 2 replicate 2 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076177|E47 run-A student variants (anchor, nolate), shard 3 replicate 0 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076178|E47 run-A student variants (anchor, nolate), shard 3 replicate 1 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076179|E47 run-A student variants (anchor, nolate), shard 3 replicate 2 (E38 rows); commit 76edd54, checkout .worktrees/E47-execution-76edd54|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|

## E48 run-B completion (branch E48-run-b-completion)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9076262|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 0 replicate 0 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076263|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 0 replicate 1 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076264|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 0 replicate 2 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076265|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 1 replicate 0 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076266|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 1 replicate 1 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076267|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 1 replicate 2 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076268|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 2 replicate 0 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076269|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 2 replicate 1 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076270|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 2 replicate 2 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076271|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 3 replicate 0 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076272|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 3 replicate 1 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9076273|E48 run-B completion (box teacher, background-kept student, no-early-nudge student), shard 3 replicate 2 (E38 rows); commit c61a139, checkout .worktrees/E48-execution-c61a139|2026-12-02|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|

## A23 animation traces (branch A23-animation-traces)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9078766|A23 hooked traces: 9 run-A/run-B methods × 3 rows, fidelity against untraced run_push; commit af2ed73, checkout .worktrees/A23-execution-af2ed73|2026-12-03|1 L40S /8 slots /4 workers /h_rt 2h; mail bea|see log|failed: traceback (filled from log 2026-12-05)|

## E49 run-B background-kept nudge sets (branch E49-run-b-background-kept-nudges)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9082350|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 0 replicate 0; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082351|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 0 replicate 1; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082352|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 0 replicate 2; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082353|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 1 replicate 0; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082354|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 1 replicate 1; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082355|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 1 replicate 2; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082356|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 2 replicate 0; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082357|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 2 replicate 1; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082358|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 2 replicate 2; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082359|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 3 replicate 0; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082360|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 3 replicate 1; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082361|E49 run-B background-kept nudge-set variants (no674, no449, nolate), shard 3 replicate 2; commit 6d12fd2|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|

## E50 run-B push only and A26 trace (branch E50-run-b-push-only)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9082547|E50 run-B learned push only (combo_full_n0_e030_p075), shard 0 replicate 0; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082548|E50 run-B learned push only (combo_full_n0_e030_p075), shard 0 replicate 1; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082549|E50 run-B learned push only (combo_full_n0_e030_p075), shard 0 replicate 2; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082550|E50 run-B learned push only (combo_full_n0_e030_p075), shard 1 replicate 0; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082551|E50 run-B learned push only (combo_full_n0_e030_p075), shard 1 replicate 1; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082552|E50 run-B learned push only (combo_full_n0_e030_p075), shard 1 replicate 2; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082553|E50 run-B learned push only (combo_full_n0_e030_p075), shard 2 replicate 0; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082554|E50 run-B learned push only (combo_full_n0_e030_p075), shard 2 replicate 1; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082555|E50 run-B learned push only (combo_full_n0_e030_p075), shard 2 replicate 2; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082556|E50 run-B learned push only (combo_full_n0_e030_p075), shard 3 replicate 0; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082557|E50 run-B learned push only (combo_full_n0_e030_p075), shard 3 replicate 1; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082558|E50 run-B learned push only (combo_full_n0_e030_p075), shard 3 replicate 2; commit 2627dd3|2026-12-03|1 L40S /8 slots /4 workers /64GiB /h_rt 24h; mail bea|see log|completed (filled from log 2026-12-05)|
|9082559|A26 trace of run-B push only (3 rows), fidelity against untraced run; commit 2627dd3|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090290|A27 run-A failure animation trace (fire hydrant 558436, 8 student methods); commit 9aaaaba|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|157 s|completed; all traced finals match untraced runs and stored test images|
|9091922|A28 hydrant teacher and baseline traces (558436, 9 methods); commit 26b9a8f|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|162 s|completed; all traced finals match untraced runs and stored test images|
## A25 edit-region seams (branch A25-edit-region-seams)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9082309|A25 edit regions (run A and run B), shard 0 replicate 0; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082498|
|9082498|A25 edit regions (run A and run B), shard 0 replicate 0; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|completed|
|9082310|A25 edit regions (run A and run B), shard 0 replicate 1; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082499|
|9082499|A25 edit regions (run A and run B), shard 0 replicate 1; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090036|
|9082311|A25 edit regions (run A and run B), shard 0 replicate 2; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082500|
|9082500|A25 edit regions (run A and run B), shard 0 replicate 2; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090037|
|9082312|A25 edit regions (run A and run B), shard 1 replicate 0; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082501|
|9082501|A25 edit regions (run A and run B), shard 1 replicate 0; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|completed|
|9082313|A25 edit regions (run A and run B), shard 1 replicate 1; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082502|
|9082502|A25 edit regions (run A and run B), shard 1 replicate 1; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090038|
|9082314|A25 edit regions (run A and run B), shard 1 replicate 2; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082503|
|9082503|A25 edit regions (run A and run B), shard 1 replicate 2; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090039|
|9082315|A25 edit regions (run A and run B), shard 2 replicate 0; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082504|
|9082504|A25 edit regions (run A and run B), shard 2 replicate 0; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|completed|
|9082316|A25 edit regions (run A and run B), shard 2 replicate 1; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082505|
|9082505|A25 edit regions (run A and run B), shard 2 replicate 1; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090040|
|9082317|A25 edit regions (run A and run B), shard 2 replicate 2; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082506|
|9082506|A25 edit regions (run A and run B), shard 2 replicate 2; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090041|
|9082318|A25 edit regions (run A and run B), shard 3 replicate 0; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082507|
|9082507|A25 edit regions (run A and run B), shard 3 replicate 0; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|completed|
|9082319|A25 edit regions (run A and run B), shard 3 replicate 1; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082508|
|9082508|A25 edit regions (run A and run B), shard 3 replicate 1; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090042|
|9082320|A25 edit regions (run A and run B), shard 3 replicate 2; noise verified by hash; commit 3966fe2|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed mode 'trace', not 'matched' (nothing ran); resubmitted as 9082509|
|9082509|A25 edit regions (run A and run B), shard 3 replicate 2; noise verified by hash; commit 6da859a|2026-12-03|1 L40S /8 slots /h_rt 2h; mail bea|—|failed at start: approval listed only replicate 0 (nothing ran); resubmitted as 9090043|
|9090036|A25 edit regions (run A and run B), shard 0 replicate 1; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090037|A25 edit regions (run A and run B), shard 0 replicate 2; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090038|A25 edit regions (run A and run B), shard 1 replicate 1; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090039|A25 edit regions (run A and run B), shard 1 replicate 2; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090040|A25 edit regions (run A and run B), shard 2 replicate 1; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090041|A25 edit regions (run A and run B), shard 2 replicate 2; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090042|A25 edit regions (run A and run B), shard 3 replicate 1; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9090043|A25 edit regions (run A and run B), shard 3 replicate 2; noise verified by hash; commit c263eae|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|see log|completed (filled from log 2026-12-05)|
|9091982|A29 region pilot, shard 0 replicate 0; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|931 s|completed; reproduced A25 regions exactly|
|9092115|A29 regions, shard 0 replicate 1; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092116|A29 regions, shard 0 replicate 2; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092117|A29 regions, shard 1 replicate 0; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092118|A29 regions, shard 1 replicate 1; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092119|A29 regions, shard 1 replicate 2; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092120|A29 regions, shard 2 replicate 0; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092121|A29 regions, shard 2 replicate 1; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092122|A29 regions, shard 2 replicate 2; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092123|A29 regions, shard 3 replicate 0; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092124|A29 regions, shard 3 replicate 1; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9092125|A29 regions, shard 3 replicate 2; commit b65e811|2026-12-04|1 L40S /8 slots /h_rt 2h; mail bea|about 15 min|completed|
|9103601|E51 stage 1a tuning: 9 spherical-constraint teacher settings plus the run-B box teacher on E38 tuning set B (256 rows), replicate 0; commit d009af1|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|3,648 s|completed; no-go by registered rule (best passing 61.7% < run A 69.5%)|
|9104827|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 0 replicate 0; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104828|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 0 replicate 1; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104829|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 0 replicate 2; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104830|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 1 replicate 0; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104831|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 1 replicate 1; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104832|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 1 replicate 2; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104833|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 2 replicate 0; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104834|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 2 replicate 1; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104835|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 2 replicate 2; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104836|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 3 replicate 0; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104837|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 3 replicate 1; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|
|9104838|E51 stage 1b: spherical teachers (steps 6–10 gr 0.10; steps 1–5 gr 0.05) on E38 test rows, shard 3 replicate 2; commit a1a655c|2026-12-05|1 L40S /8 slots /h_rt 4h; mail bea|about 20–30 min|completed|

## E52/E53 spherical-teacher push networks (branch E51-sphere-guided-teacher, commit 3d4f249)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9107555|E52 (spherical steps 1–5) data shard 0, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107556|E52 (spherical steps 1–5) data shard 1, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107557|E52 (spherical steps 1–5) data shard 2, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107558|E52 (spherical steps 1–5) data shard 3, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107559|E52 (spherical steps 1–5) data shard 4, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107560|E52 (spherical steps 1–5) data shard 5, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107561|E52 (spherical steps 1–5) data shard 6, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107562|E52 (spherical steps 1–5) data shard 7, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107563|E52 (spherical steps 1–5) data shard 8, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107564|E52 (spherical steps 1–5) data shard 9, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107565|E52 (spherical steps 1–5) data shard 10, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107566|E52 (spherical steps 1–5) data shard 11, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107567|E52 (spherical steps 1–5) training big_all_s0; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107568|E52 (spherical steps 1–5) training big_all_s1; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107569|E52 (spherical steps 1–5) training big_all_s2; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107570|E52 (spherical steps 1–5) students on test rows, shard 0 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107571|E52 (spherical steps 1–5) students on test rows, shard 0 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107572|E52 (spherical steps 1–5) students on test rows, shard 0 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107573|E52 (spherical steps 1–5) students on test rows, shard 1 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107574|E52 (spherical steps 1–5) students on test rows, shard 1 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107575|E52 (spherical steps 1–5) students on test rows, shard 1 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107576|E52 (spherical steps 1–5) students on test rows, shard 2 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107577|E52 (spherical steps 1–5) students on test rows, shard 2 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107578|E52 (spherical steps 1–5) students on test rows, shard 2 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107579|E52 (spherical steps 1–5) students on test rows, shard 3 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107580|E52 (spherical steps 1–5) students on test rows, shard 3 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107581|E52 (spherical steps 1–5) students on test rows, shard 3 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107582|E53 (spherical steps 6–10) data shard 0, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107583|E53 (spherical steps 6–10) data shard 1, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107584|E53 (spherical steps 6–10) data shard 2, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107585|E53 (spherical steps 6–10) data shard 3, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107586|E53 (spherical steps 6–10) data shard 4, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107587|E53 (spherical steps 6–10) data shard 5, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107588|E53 (spherical steps 6–10) data shard 6, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107589|E53 (spherical steps 6–10) data shard 7, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107590|E53 (spherical steps 6–10) data shard 8, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107591|E53 (spherical steps 6–10) data shard 9, student replicate 0; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107592|E53 (spherical steps 6–10) data shard 10, student replicate 1; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107593|E53 (spherical steps 6–10) data shard 11, student replicate 2; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107594|E53 (spherical steps 6–10) training big_all_s0; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107595|E53 (spherical steps 6–10) training big_all_s1; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107596|E53 (spherical steps 6–10) training big_all_s2; held on its 12 data jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107597|E53 (spherical steps 6–10) students on test rows, shard 0 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107598|E53 (spherical steps 6–10) students on test rows, shard 0 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107599|E53 (spherical steps 6–10) students on test rows, shard 0 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107600|E53 (spherical steps 6–10) students on test rows, shard 1 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107601|E53 (spherical steps 6–10) students on test rows, shard 1 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107602|E53 (spherical steps 6–10) students on test rows, shard 1 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107603|E53 (spherical steps 6–10) students on test rows, shard 2 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107604|E53 (spherical steps 6–10) students on test rows, shard 2 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107605|E53 (spherical steps 6–10) students on test rows, shard 2 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107606|E53 (spherical steps 6–10) students on test rows, shard 3 replicate 0; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107607|E53 (spherical steps 6–10) students on test rows, shard 3 replicate 1; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9107608|E53 (spherical steps 6–10) students on test rows, shard 3 replicate 2; held on its 3 training jobs; commit 3d4f249|2026-12-05|1 L40S /8 slots /h_rt 24h; mail bea|see runs/scc-logs|completed|
|9114253|A30 spherical-teacher animation traces (2 rows × 10 methods); commit 4a1642e|2026-12-05|1 L40S /8 slots /h_rt 2h; mail bea|208 s|completed; all finals match untraced runs and stored test images|

## E54 background-kept plain teachers and run-A matched teacher (branch E54-background-kept-teachers, commit f731252)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9122719|E54: 5 teacher rows on E38 test rows, shard 0 replicate 0, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122720|E54: 5 teacher rows on E38 test rows, shard 0 replicate 1, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122721|E54: 5 teacher rows on E38 test rows, shard 0 replicate 2, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122722|E54: 5 teacher rows on E38 test rows, shard 1 replicate 0, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122723|E54: 5 teacher rows on E38 test rows, shard 1 replicate 1, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122724|E54: 5 teacher rows on E38 test rows, shard 1 replicate 2, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122725|E54: 5 teacher rows on E38 test rows, shard 2 replicate 0, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122726|E54: 5 teacher rows on E38 test rows, shard 2 replicate 1, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122727|E54: 5 teacher rows on E38 test rows, shard 2 replicate 2, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122728|E54: 5 teacher rows on E38 test rows, shard 3 replicate 0, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122729|E54: 5 teacher rows on E38 test rows, shard 3 replicate 1, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9122730|E54: 5 teacher rows on E38 test rows, shard 3 replicate 2, plus regions for seams; commit f731252|2026-12-06|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
## E55 background-copy schedule check (branch E55-copy-schedule-check, commit 9303e3a)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9130882|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 0 replicate 0; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130883|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 0 replicate 1; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130884|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 0 replicate 2; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130885|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 1 replicate 0; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130886|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 1 replicate 1; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130888|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 1 replicate 2; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130889|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 2 replicate 0; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130890|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 2 replicate 1; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130891|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 2 replicate 2; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130893|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 3 replicate 0; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130894|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 3 replicate 1; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|
|9130895|E55: run-B copy schedules (before 2+3; before 3) on E38 test rows, shard 3 replicate 2; commit 9303e3a|2026-12-06|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted|

## E59 shifted teacher windows (branch E59-shifted-teacher-windows, commit 1aacd5d)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9137116|E59: box-guidance teacher on windows 2–6, 3–7, 4–8, 5–9 (+ run B) on E38 tuning set B, replicate 0; commit 1aacd5d; pending E57/E58 jobs set to priority -100 so this starts first|2026-12-07|1 L40S /8 slots /h_rt 3h; mail bea|pending|submitted|
## E56/E57/E58 ablation-ladder rows (branch E56-ablation-ladder, commit cda1510)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9134275|E56: 18 run-B ladder rows + regions, shard 0 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134276|E56: 18 run-B ladder rows + regions, shard 0 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134277|E56: 18 run-B ladder rows + regions, shard 0 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134278|E56: 18 run-B ladder rows + regions, shard 1 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134279|E56: 18 run-B ladder rows + regions, shard 1 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134280|E56: 18 run-B ladder rows + regions, shard 1 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134281|E56: 18 run-B ladder rows + regions, shard 2 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134282|E56: 18 run-B ladder rows + regions, shard 2 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134283|E56: 18 run-B ladder rows + regions, shard 2 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134284|E56: 18 run-B ladder rows + regions, shard 3 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134285|E56: 18 run-B ladder rows + regions, shard 3 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134286|E56: 18 run-B ladder rows + regions, shard 3 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134287|E57: 18 run-A ladder rows + regions, shard 0 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134288|E57: 18 run-A ladder rows + regions, shard 0 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134289|E57: 18 run-A ladder rows + regions, shard 0 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134290|E57: 18 run-A ladder rows + regions, shard 1 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134291|E57: 18 run-A ladder rows + regions, shard 1 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134292|E57: 18 run-A ladder rows + regions, shard 1 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134293|E57: 18 run-A ladder rows + regions, shard 2 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134294|E57: 18 run-A ladder rows + regions, shard 2 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134295|E57: 18 run-A ladder rows + regions, shard 2 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134296|E57: 18 run-A ladder rows + regions, shard 3 replicate 0; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134297|E57: 18 run-A ladder rows + regions, shard 3 replicate 1; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134298|E57: 18 run-A ladder rows + regions, shard 3 replicate 2; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134299|E58 training whole_b_s0 (first stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134300|E58 training whole_b_s1 (first stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134301|E58 training whole_b_s2 (first stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134302|E58 training whole_a_s0 (second stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134303|E58 training whole_a_s1 (second stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134304|E58 training whole_a_s2 (second stage, region = whole image); commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 4h; mail bea|pending|submitted|
|9134305|E58: row 2c (both runs), shard 0 replicate 0; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134306|E58: row 2c (both runs), shard 0 replicate 1; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134307|E58: row 2c (both runs), shard 0 replicate 2; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134308|E58: row 2c (both runs), shard 1 replicate 0; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134309|E58: row 2c (both runs), shard 1 replicate 1; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134310|E58: row 2c (both runs), shard 1 replicate 2; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134311|E58: row 2c (both runs), shard 2 replicate 0; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134312|E58: row 2c (both runs), shard 2 replicate 1; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134313|E58: row 2c (both runs), shard 2 replicate 2; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134314|E58: row 2c (both runs), shard 3 replicate 0; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134315|E58: row 2c (both runs), shard 3 replicate 1; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|
|9134316|E58: row 2c (both runs), shard 3 replicate 2; held on 9134299–9134304; commit cda1510|2026-12-07|1 L40S /8 slots /h_rt 2h; mail bea|pending|submitted (held)|

2026-12-07: E57 jobs 9134289–9134298 (queued, priority lowered to -100 for E59) were cancelled while queued and resubmitted at priority 0 with the same commit, checkout, parts and replicates, h_rt 4h: 9137547 (e57-0 r2), 9137548–9137550 (e57-1 r0–r2), 9137551–9137553 (e57-2 r0–r2), 9137554–9137556 (e57-3 r0–r2). E60 data jobs 9137473–9137484 now hold on 9134288 and these.

## E60 shifted-window students (branch E60-shifted-window-students, commit 55dc868, checkout .worktrees/E60-execution-55dc868)

All jobs: 1 L40S /8 slots /h_rt 24h; mail bea; submitted 2026-12-07. Submitted in order D, E, C, B (same priority, FIFO).

|Job(s)|Purpose|Hold|Outcome|
|---|---|---|---|
|9137473–9137484|data shards 0–11 (all four window targets per example; replicate (k mod 6) mod 3)|remaining E57 jobs 9134288–9134298|pending|
|9137485–9137487|window D training, seeds 0–2|all data jobs|pending|
|9137488–9137499|window D test set, replicates 0–2 × shards 0–3|D training of the same seed|pending|
|9137500–9137502|window E training, seeds 0–2|all data jobs|pending|
|9137503–9137514|window E test set|E training|pending|
|9137515, 9137517, 9137518|window C training, seeds 0–2|all data jobs|pending|
|9137519–9137530|window C test set|C training|pending|
|9137531–9137533|window B training, seeds 0–2|all data jobs|pending|
|9137534–9137545|window B test set|B training|pending|

### E60 resubmission (commit 3b5bd4c, checkout .worktrees/E60-execution-3b5bd4c), 2026-12-07

First submission 9137473–9137545: all 72 exited at start-up (approval walltime check; missing --window), no GPU work. Resubmitted, same resources:

|Job(s)|Purpose|Hold|Outcome|
|---|---|---|---|
|9141116–9141127|data shards 0–11|–|pending|
|9141128–9141130|window D training, seeds 0–2|all data|pending|
|9141131–9141142|window D test set|D training (same seed)|pending|
|9141143–9141145|window E training|all data|pending|
|9141146–9141157|window E test set|E training|pending|
|9141158–9141160|window C training|all data|pending|
|9141161–9141172|window C test set|C training|pending|
|9141173–9141175|window B training|all data|pending|
|9141176–9141187|window B test set|B training|all 12 exit 0, completed (720–1507 s each; scc-501/502/503/508/513)|

## E61 window D full ladder (branch E61-window-ladders, commit 345afae, checkout .worktrees/E61-execution-345afae)

All: 1 L40S /8 slots /h_rt 3h; mail bea; submitted 2026-12-08. Projects alternate.

|Job|Part|Project|Outcome|
|---|---|---|---|
|9167873|e61-D-0 r0|cs599bg|scc-509, ran 4522s / exit 0, completed|
|9167874|e61-D-1 r0|bu-mlb|scc-j03, ran 76s / exit 0, completed|
|9167875|e61-D-2 r0|cs599bg|scc-509, ran 4152s / exit 0, completed|
|9167876|e61-D-3 r0|bu-mlb|scc-j04, ran 4406s / exit 0, completed|
|9167877|e61-D-0 r1|cs599bg|scc-j10, ran 4393s / exit 0, completed|
|9167878|e61-D-1 r1|bu-mlb|scc-513, ran 4635s / exit 0, completed|
|9167879|e61-D-2 r1|cs599bg|scc-511, ran 4006s / exit 0, completed|
|9167880|e61-D-3 r1|bu-mlb|scc-513, ran 4583s / exit 0, completed|
|9167881|e61-D-0 r2|cs599bg|scc-512, ran 3895s / exit 0, completed|
|9167882|e61-D-1 r2|bu-mlb|scc-j05, ran 4751s / exit 0, completed|
|9167883|e61-D-2 r2|cs599bg|scc-509, ran 4677s / exit 0, completed|
|9167884|e61-D-3 r2|bu-mlb|scc-j01, ran 4645s / exit 0, completed|

### E61 extension: windows E, C, B (commit e8ece4f, checkout .worktrees/E61-execution-e8ece4f), 2026-12-08

|Job|Part|Project|Outcome|
|---|---|---|---|
|9178510|e61-E-0 r0|cs599bg|scc-505 / exit 1 after 182s|
|9178511|e61-E-1 r0|bu-mlb|scc-505, ran 1817s / exit 0, completed|
|9178512|e61-E-2 r0|cs599bg|scc-505 / exit 1 after 63s|
|9178513|e61-E-3 r0|bu-mlb|scc-506 / exit 1 after 351s|
|9178514|e61-E-0 r1|cs599bg|no accounting record (did not start; superseded by the resubmission)|
|9178515|e61-E-1 r1|bu-mlb|scc-j07 / exit 1 after 4786s|
|9178516|e61-E-2 r1|cs599bg|scc-506 / exit 1 after 79s|
|9178517|e61-E-3 r1|bu-mlb|scc-j01 / exit 1 after 182s|
|9178518|e61-E-0 r2|cs599bg|scc-505 / exit 1 after 110s|
|9178519|e61-E-1 r2|bu-mlb|scc-507 / exit 1 after 104s|
|9178520|e61-E-2 r2|cs599bg|scc-506 / exit 1 after 86s|
|9178521|e61-E-3 r2|bu-mlb|scc-j01 / exit 1 after 3898s|
|9178522|e61-C-0 r0|cs599bg|scc-504 / exit 1 after 131s|
|9178523|e61-C-1 r0|bu-mlb|scc-j02 / exit 1 after 3196s|
|9178524|e61-C-2 r0|cs599bg|scc-504 / exit 1 after 4507s|
|9178525|e61-C-3 r0|bu-mlb|scc-j01 / exit 1 after 157s|
|9178526|e61-C-0 r1|cs599bg|scc-507 / exit 1 after 132s|
|9178527|e61-C-1 r1|bu-mlb|scc-j02 / exit 1 after 167s|
|9178528|e61-C-2 r1|cs599bg|scc-504 / exit 1 after 76s|
|9178529|e61-C-3 r1|bu-mlb|scc-j07 / exit 1 after 4074s|
|9178530|e61-C-0 r2|cs599bg|scc-504 / exit 1 after 96s|
|9178531|e61-C-1 r2|bu-mlb|scc-505 / exit 1 after 111s|
|9178532|e61-C-2 r2|cs599bg|scc-507 / exit 1 after 84s|
|9178533|e61-C-3 r2|bu-mlb|scc-j08 / exit 1 after 4697s|
|9178534|e61-B-0 r0|cs599bg|scc-504 / exit 1 after 82s|
|9178535|e61-B-1 r0|bu-mlb|scc-j01 / exit 1 after 129s|
|9178536|e61-B-2 r0|cs599bg|scc-504 / exit 1 after 60s|
|9178537|e61-B-3 r0|bu-mlb|scc-j02 / exit 1 after 139s|
|9178538|e61-B-0 r1|cs599bg|scc-504 / exit 1 after 69s|
|9178539|e61-B-1 r1|bu-mlb|no accounting record (did not start; superseded by the resubmission)|
|9178540|e61-B-2 r1|cs599bg|scc-507 / exit 1 after 59s|
|9178541|e61-B-3 r1|bu-mlb|scc-j01 / exit 1 after 4852s|
|9178542|e61-B-0 r2|cs599bg|scc-504 / exit 1 after 72s|
|9178543|e61-B-1 r2|bu-mlb|no accounting record (did not start; superseded by the resubmission)|
|9178544|e61-B-2 r2|cs599bg|scc-504 / exit 1 after 61s|
|9178545|e61-B-3 r2|bu-mlb|no accounting record (did not start; superseded by the resubmission)|

### E61 E, C, B resubmission after disk-quota failure, 2026-12-09 (same commit e8ece4f)

First E/C/B submission (9178510–9178545): 1 job completed (e61-E-1 r0); the rest failed when /projectnb/cs599bg hit its 1,000 GB quota (logs moved to runs/failed-quota/). E61, E52 and E53 results were moved to /projectnb/bu-mlb/dbeeby/grmd-results/ with links back. Resubmitted, about 2/3 on bu-mlb:

|Job|Part|Project|Outcome|
|---|---|---|---|
|9182526|e61-E-0 r0|bu-mlb|scc-512 / exit 1 after 60s|
|9182527|e61-E-2 r0|bu-mlb|scc-504 / exit 1 after 12s|
|9182528|e61-E-3 r0|cs599bg|scc-508 / exit 1 after 4s|
|9182529|e61-E-0 r1|bu-mlb|scc-507, ran 3s / exit 0, completed|
|9182530|e61-E-1 r1|bu-mlb|scc-j08 / exit 1 after 4s|
|9182531|e61-E-2 r1|cs599bg|scc-508 / exit 1 after 3s|
|9182532|e61-E-3 r1|bu-mlb|scc-j03 / exit 1 after 3s|
|9182533|e61-E-0 r2|bu-mlb|scc-j07 / exit 1 after 15s|
|9182534|e61-E-1 r2|cs599bg|scc-508 / exit 1 after 2s|
|9182535|e61-E-2 r2|bu-mlb|scc-j01 / exit 1 after 4s|
|9182536|e61-E-3 r2|bu-mlb|scc-506 / exit 1 after 2s|
|9182537|e61-C-0 r0|cs599bg|scc-508 / exit 1 after 1s|
|9182538|e61-C-1 r0|bu-mlb|scc-511 / exit 1 after 4s|
|9182539|e61-C-2 r0|bu-mlb|scc-j08 / exit 1 after 2s|
|9182540|e61-C-3 r0|cs599bg|scc-508 / exit 1 after 4s|
|9182541|e61-C-0 r1|bu-mlb|scc-j03 / exit 1 after 3s|
|9182542|e61-C-1 r1|bu-mlb|scc-j07 / exit 1 after 3s|
|9182543|e61-C-2 r1|cs599bg|scc-508 / exit 1 after 3s|
|9182544|e61-C-3 r1|bu-mlb|scc-j01 / exit 1 after 2s|
|9182545|e61-C-0 r2|bu-mlb|scc-506 / exit 1 after 2s|
|9182546|e61-C-1 r2|cs599bg|scc-508 / exit 1 after 3s|
|9182547|e61-C-2 r2|bu-mlb|scc-511 / exit 1 after 3s|
|9182548|e61-C-3 r2|bu-mlb|scc-j08 / exit 1 after 4s|
|9182549|e61-B-0 r0|cs599bg|scc-508 / exit 1 after 2s|
|9182550|e61-B-1 r0|bu-mlb|scc-j03 / exit 1 after 4383s|
|9182551|e61-B-2 r0|bu-mlb|scc-j07 / exit 1 after 2s|
|9182552|e61-B-3 r0|cs599bg|scc-508 / exit 1 after 2s|
|9182553|e61-B-0 r1|bu-mlb|scc-j01 / exit 1 after 2s|
|9182554|e61-B-1 r1|bu-mlb|scc-506, ran 54001s / exit 0, completed|
|9182555|e61-B-2 r1|cs599bg|scc-508 / exit 1 after 3s|
|9182556|e61-B-3 r1|bu-mlb|scc-511 / exit 1 after 4s|
|9182557|e61-B-0 r2|bu-mlb|scc-j04 / exit 1 after 18s|
|9182558|e61-B-1 r2|cs599bg|scc-508, ran 4807s / exit 0, completed|
|9182559|e61-B-2 r2|bu-mlb|scc-510 / exit 1 after 2s|
|9182560|e61-B-3 r2|bu-mlb|scc-j07, ran 3860s / exit 0, completed|

### E61 second resubmission, 2026-12-09 (commit e8ece4f)

The first resubmission failed at admission: incomplete folders were still claimed by the failed jobs. As with earlier units, those 27 folders were renamed to <root>-failed-<job> (kept), and 9 complete slices were left untouched. Failed logs are in runs/failed-admit/.

|Job|Part|Project|Outcome|
|---|---|---|---|
|9188268|e61-B-0 r0|bu-mlb|scc-j02, ran 4378s / exit 0, completed|
|9188269|e61-B-1 r0|bu-mlb|scc-j05, ran 4736s / exit 0, completed|
|9188270|e61-B-2 r0|cs599bg|scc-508, ran 3866s / exit 0, completed|
|9188271|e61-B-3 r0|bu-mlb|scc-j03, ran 4298s / exit 0, completed|
|9188272|e61-B-0 r1|bu-mlb|scc-503, ran 4092s / exit 0, completed|
|9188273|e61-B-2 r1|cs599bg|scc-513, ran 4075s / exit 0, completed|
|9188274|e61-B-3 r1|bu-mlb|scc-513, ran 3960s / exit 0, completed|
|9188275|e61-B-0 r2|bu-mlb|scc-j04, ran 4587s / exit 0, completed|
|9188276|e61-B-2 r2|cs599bg|scc-501, ran 4385s / exit 0, completed|
|9188277|e61-C-0 r0|bu-mlb|scc-j03, ran 4272s / exit 0, completed|
|9188278|e61-C-1 r0|bu-mlb|scc-j02, ran 4540s / exit 0, completed|
|9188279|e61-C-2 r0|cs599bg|scc-508, ran 4254s / exit 0, completed|
|9188280|e61-C-3 r0|bu-mlb|scc-j05, ran 4789s / exit 0, completed|
|9188281|e61-C-0 r1|bu-mlb|scc-j04, ran 4419s / exit 0, completed|
|9188282|e61-C-1 r1|cs599bg|scc-501, ran 4017s / exit 0, completed|
|9188283|e61-C-2 r1|bu-mlb|scc-513 / exit 1 after 5s: no visible GPU; rerun below|
|9188284|e61-C-3 r1|bu-mlb|scc-513 / exit 1 after 3s: no visible GPU; rerun below|
|9188285|e61-C-0 r2|cs599bg|scc-508, ran 4655s / exit 0, completed|
|9188286|e61-C-1 r2|bu-mlb|scc-j03, ran 4370s / exit 0, completed|
|9188287|e61-C-2 r2|bu-mlb|scc-510, ran 4126s / exit 0, completed|
|9188288|e61-C-3 r2|cs599bg|scc-508, ran 4621s / exit 0, completed|
|9188289|e61-E-0 r0|bu-mlb|scc-j02, ran 4392s / exit 0, completed|
|9188290|e61-E-2 r0|bu-mlb|scc-j05, ran 4722s / exit 0, completed|
|9188291|e61-E-2 r1|cs599bg|scc-510, ran 4027s / exit 0, completed|
|9188292|e61-E-0 r2|bu-mlb|scc-j04, ran 4897s / exit 0, completed|
|9188293|e61-E-2 r2|bu-mlb|scc-501, ran 3998s / exit 0, completed|
|9188294|e61-E-3 r2|cs599bg|scc-508, ran 4574s / exit 0, completed|

### E61 reruns and region rebuild (commit e8ece4f, checkout .worktrees/E61-execution-e8ece4f), 2026-12-09

|Job|Part|Outcome|
|---|---|---|
|9190930|e61-C-2 r1 (rerun of 9188283), host filter `!(scc-513*\|scc-504*)` added later|scc-508, ran 4193s / exit 0, completed|
|9190931|e61-C-3 r1 (rerun of 9188284)|scc-504 / exit 1 after 20s: no visible GPU|
|9196058|e61-C-3 r1 (second rerun), with host filter|scc-510, ran 4144s / exit 0, completed|
|9198539|e61r-E-3 r0: rebuild empty `regions61.npz` (regions only, no new images)|scc-j04, ran 1128s / exit 0|
|9198540|e61r-E-1 r1|scc-j05, ran 1171s / exit 0|
|9198541|e61r-E-3 r1|scc-502, ran 1337s / exit 0|
|9198542|e61r-E-1 r2|scc-502, ran 1270s / exit 0|

Rebuilt region files were checked (ids match the slice, every method present, all values finite) and copied over the empty ones. Missing seams for rows that never saved a region were then filled on the desktop CPU (no jobs): see `UPDATES.md` 2026-12-11.

## A31 generation strips (branch A31-generation-strips, commit 21afd8c, checkout .worktrees/A31-execution-21afd8c)

|Job|Purpose|Submitted|Resources|Start / end|Outcome|
|---|---|---|---|---|---|
|9220844|A31 traces: 8 fixed-seed test prompts × 22 methods (baselines, teacher windows A–F, window D push only, ours with and without background copy in A–F); replicate 0|2026-12-11|1 L40S /8 slots /4 workers /8G per core /h_rt 3h; project bu-mlb; hosts !(scc-513*\|scc-504*); mail bea|ran 867 s|completed; all 176 traced finals equal untraced runs (max mean pixel difference 0.0)|
|9221556|A32 traces: 2 hand-picked test prompts (558436 hydrant, 541911 polar bear) × 39 methods (A31 set + 17 window-D ablation rows); commit 218053d, checkout .worktrees/A32-execution-218053d|2026-12-11|1 L40S /8 slots /h_rt 2h; project bu-mlb; hosts !(scc-513*\|scc-504*); mail bea|—|cancelled while queued (moved bu-mlb → cs599bg, then duplicated as 9221701 on bu-mlb; that copy started first)|
|9221701|A32 duplicate of 9221556 on bu-mlb (user: submit to both projects, cancel whichever is slower); same commit and checkout|2026-12-11|same as 9221556, project bu-mlb|ran 448 s|completed; all 78 traced finals equal untraced runs (max mean pixel difference 0.0)|
