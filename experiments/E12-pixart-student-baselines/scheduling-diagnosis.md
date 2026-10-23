# E12 scheduling diagnosis — 2026-10-23

Live evidence: [sanitized audit](status/20261023T050409Z-scheduling-diagnosis.json), collected 05:04 UTC. All 19 jobs remain pending: two ready heads, 17 dependency-held successors. No scheduler error state or E12 output root exists.

## Confirmed blocking request

GPU jobs request two cores and `mem_per_core=32G`. SCC defines this resource as a non-consumable host attribute with a minimum-match comparison, not an arbitrary reservation drawn from the host's free RAM. L40S hosts inspected advertise 8G/core; the A100 host advertises 8G/core; general H200 hosts inspected advertise 16G or 24G/core. They cannot satisfy 32G/core even when GPUs and RAM are idle.

`qselect -U dbeeby -l gpus=1,gpu_memory=48G,mem_per_core=32G,h_rt=43200` returns only:

- `cds-gpu-pub@scc-711.scc.bu.edu`
- `iris-gpu-pub@scc-303.scc.bu.edu`
- `ivcbuyin-pub@scc-b01.scc.bu.edu`

The corresponding `qstat -f -U dbeeby` XML marks all three `d` (disabled). Changing only the memory filter to 8G includes general L40S/A100/A40/H200 queues. This establishes an eligibility blocker even though detailed scheduler-reason collection is disabled. Earlier availability replies missed this compatibility check; free-card counts alone were insufficient.

## Other checks

All 19 live predecessor lists match registration; no circular or unexpected dependency was found. All 19 saved script hashes match the submitted script paths. Project cs505am, two-core requests, 12-hour GPU requests and begin/end/abort email match registration. General L40S/H200 queue walltime maximum is 48 hours, so the 12-hour request fits. Shared GPU quotas allow two GPUs and 16 slots per user; none of our GPU jobs is running. The immutable execution checkout is clean and matches c21fb8a; runtime/environment paths exist. Shared storage has approximately 6169 GiB free, above the registered 500 GiB reserve; project-specific storage quotas were not checked. Scripts/environment paths were inspected without running models. No official test or confirmation archive was opened.

## Repair choices, not applied

Preserving the registered 64 GiB host-memory budget on 8G/core nodes requires eight allocated cores. To respect the user's eight-core total batch limit, GPU jobs would need to run serially; CPU postprocessing must also be ordered to avoid overlapping an eight-core allocation. Numeric worker affinity can stay at two cores. This requires a documented scheduling/spec amendment, adjusted dependencies and registry, and a validated execution checkout before altering the queue.

Keeping two cores and requesting 8G/core retains the original two-lane allocation plan but reduces the corresponding memory budget to 16 GiB. Actual peak host-memory fit has not been established, so simply lowering the request is not a validated repair. Four cores at 16G/core preserves 64 GiB and two GPU lanes within eight allocated cores, but excludes 8G/core L40S nodes and requires CPU-only work not to overlap the full allocation.

No jobs were altered, canceled, released or submitted during this audit. Runtime CUDA memory fit, resume and throughput remain unverified because no E12 job has started.
