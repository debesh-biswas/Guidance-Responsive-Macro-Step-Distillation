# Implementation Plan: Stages 1–2

## Overview

Create an evidence-backed novelty brief and a deterministic positioned-disk benchmark. Teacher and student model training remain later stages.

## Decisions

- Use 32×32 antialiased grayscale disks with continuous centers and radii.
- Store reproducible splits and targets in compressed NumPy archives.
- Keep guidance differentiable in PyTorch and evaluation independent in NumPy.
- Expose generation, preview, and evaluation through one small CLI.

## Task List

1. Add project metadata and behavioral tests.
2. Implement rendering, deterministic split generation, and serialization.
3. Implement independent geometry evaluation and differentiable position loss.
4. Add CLI, preview generation, and end-to-end verification.
5. Write the research brief and usage documentation.

## Risks

- A smooth disk can be evaluated trivially; this benchmark tests mechanics, not semantic image understanding.
- Existing work may subsume the proposed novelty; the brief must distinguish evidence from interpretation.
- Runtime claims cannot be measured until Stage 3 provides models.
