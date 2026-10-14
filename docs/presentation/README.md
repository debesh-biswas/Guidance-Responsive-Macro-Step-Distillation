# Presentation snapshot through E7

Experiment work is paused at the user's request. This presentation branch is
kept separate from main; it does not authorize any further experiment.

Start with [CONTENT.md](CONTENT.md), the detailed source document covering all
requested proposal questions. [SLIDE_OUTLINE.md](SLIDE_OUTLINE.md) turns it into
a slide sequence. [RESULTS.md](RESULTS.md) contains generated result tables,
including negative experiments and saved-output analyses.

Figures live in [analysis/presentation-assets](../../analysis/presentation-assets/).
Their [manifest](../../analysis/presentation-assets/manifest.json) records source
hashes, run/branch provenance and generation methods. Historical A2 figures
were copied without modifying or merging their original branch. The original
A2 manifest is retained as `legacy_a2_manifest.json`.

Rebuild the evidence appendix and figures from the existing local reports:

```bash
MPLCONFIGDIR=/tmp/grmd-presentation-mpl .venv/bin/python scripts/build_presentation_snapshot.py
```

The builder reads existing report JSONs, committed Markdown summaries and
historical Git image blobs. It imports no project models, loads no dataset or
output-array archives, and submits no jobs. It needs ignored runtime reports
already present in this workspace; missing reports fail visibly rather than
triggering new computation.

The finalized proposal and preregistered experiment specs are preserved. This
is a presentation/progress snapshot, not a retrospective rewrite of their
hypotheses. Literature links were checked against primary paper records on
2026-10-14; venue labels in CONTENT distinguish verified records from
author-supplied arXiv comments.
