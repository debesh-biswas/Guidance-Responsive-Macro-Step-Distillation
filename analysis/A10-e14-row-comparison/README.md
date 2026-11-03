# E14 row comparison

Open [the comparison](../../results/A10-e14-row-comparison/index.html) locally in Firefox. Runtime HTML, original PNGs, and verification captures remain on SCC; the template, builder and compact manifest are versioned here. Copying only the HTML does not include its linked images.

Top row: GAD + one box nudge. Bottom: fresh TDM + trained response adapter. Columns follow the requested order: teacher unguided, scalar, teacher guided, learned response, final student output. Shared teacher references are repeated explicitly. GAD scalar/response arms were not run; these cells say so. The response diagram explains a correction during sampling; it is not a generated intermediate image.

All 64 development prompts and all three replicates are available in fixed order, with original prompt, target rectangle and paired initial noise validated. Select a prompt/seed, use arrows, toggle target rectangles or saved placement scores, and click images to enlarge. Scores are placement diagnostics, not human quality labels. The registered E14 outcome remains negative. No source images, thresholds, results or archives were changed.

Rebuild from repository root with `PYTHONPATH=src .venv/bin/python -m guidance_benchmark.pixart.row_comparison`, under a one-core taskset cap. This reads saved JSON/PNG metadata and hashes saved payloads; no model calls or array loading. See manifest.json for the exact build commit, artifact hashes and verification evidence.

Verification: 315/315 full-suite tests passed in 110.087 seconds under the sequential two-core guard; Ruff default/ANN and Black check passed. Browser checks cover both rows, seven photo tiles, 64 prompts, three replicates, navigation, scores, boxes, zoom and final-case image loading. Mypy unavailable. Read-only review findings (complete saved commit records and matching method identity) addressed with regression coverage. No dependencies or jobs added.
