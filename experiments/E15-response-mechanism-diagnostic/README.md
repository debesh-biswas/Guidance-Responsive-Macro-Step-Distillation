# E15 frozen-adapter diagnostic

User-authorized inference-only replay of all192 E14 development cases. Predict normal/zero/norm-matched cyclic shuffled-nudge responses, compare against exact teacher response and scalar, measure norm/direction/target-box versus background error, and join saved placement scores. Only115236-parameter response adapters load; no teacher/student generator/decoder/detector,training or new image generation. Confirmation/test untouched; E14 remains negative.

Spec.md fixes hypotheses,metrics,conditions and interpretation. Input-manifest.json pins original files; budget.json is generated from a single existing-case CPU smoke. Verification.json records all325 passing tests,source hashes and exact smoke/log references. Scripts/active/run_e15_scc.sh requests2CPUslots/16GiB/30min/noGPU and begin/end/abort mail. Expected745s includes4× throughput safety and120s startup; actual runtime will be recorded.

Formal output: results/E15-response-mechanism-diagnostic/formal/report.md and report.json; per-case hash-committed NPZ/JSON under cases/. Interrupted runs preserve complete cases and resume only with the identical code/input/library/thread fingerprint. Corrupt outputs remain preserved and explicitly failed; deterministic errors are not retried automatically. Job attempts have separate start/end metadata. Never interpret adapter-input ablations as measured new image placement.

Current job8424593 is **completed and verified**,192/192 cases,exit0/failed0,onscc-pi4.scc.bu.edu. Scheduler walltime90s;application44.23s;2cores,noGPU. See final-report/summary.md,report.json,accounting.json and verification.json. Original runtime output and arrays remain unchanged.

The model uses the nudge and improves global/target-box MSE and cosine versus scalar. Its correction magnitude is below oracle but above scalar; weakness alone does not explain why scalar places objects better. A new bounded continuation study needs its own spec; no follow-up run submitted. E14 remains negative.
