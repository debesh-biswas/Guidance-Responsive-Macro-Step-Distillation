# E8 synthetic CPU smoke and planning estimate

Exact default parameters: **6,469,889**.
Tiny end-to-end status: `awaiting_confirmation_approval`; cached resume identical.
Two families, synthetic images/random fixture classifiers only. No real data/weights/confirmation/test reads or SCC jobs.

| Family | CPU train examples/s | CPU forward examples/s | Conditional GPU-hours through dev (10–50x assumption) |
|---|---|---|---|
| flow | 8.142 | 42.839 | 4.77–23.83 |
| diffusion | 8.874 | 41.411 | 5.07–25.35 |

Both-family conditional dev total: **9.84–49.18 GPU-hours**.

- GPU throughput is NOT measured. 10–50x CPU throughput is an explicit planning assumption, not evidence.
- Linear tiny-batch extrapolation does not measure batch-128 scaling, VRAM use, or hardware-specific kernels.
- Worst-case guidance for both families; add 25% allowance for classifier, checkpoint and host overhead (unmeasured).
- Four-hour script cap may require approved validated resumes; estimate is not a guaranteed upper bound.
- Confirmation is conditional and excluded from dev total; no real confirmation access authorized.

No GPU benchmark or formal scientific result is claimed. Unit tests separately exercise synthetic approved confirmation.
