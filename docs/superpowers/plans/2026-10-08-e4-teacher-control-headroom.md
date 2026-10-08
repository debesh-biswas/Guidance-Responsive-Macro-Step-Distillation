# E4 Teacher Control Headroom Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the registered E4 run. On paired noise it compares repeated centroid-guidance windows with a single integer state slide on the frozen disk teacher. It selects one setting per group on development data, confirms on fresh targets, and classifies the outcome with the pre-registered rule.

**Architecture:** `control.py` holds the pure sampling mechanics. It provides one sampler, `controlled_endpoint`, which can apply guidance at a set of boundaries, slide once, or record read-only centroid probes. `headroom.py` holds the protocol: arm grid, selection, diagnostics, recovery, reports. It reuses E3's tested persistence and aggregation helpers from `calibration.py` without modifying that file. The CLI and SCC script mirror E3's.

**Tech Stack:** Python 3.12, PyTorch, NumPy, matplotlib, `unittest`; no new dependencies.

**Spec:** `experiments/E4-teacher-control-headroom/spec.md`. Read it fully before starting. It defines every number used below.

## Global Constraints

- Do not modify `calibration.py` or `teacher.py`. E3's recorded implementation hashes cover them; import their helpers instead.
- `guidance.py` may change only by extracting `soft_centroid`. `position_loss` must keep identical outputs.
- Sampler: 50 steps, midpoint-time Euler. Initial noise is `torch.Generator().manual_seed(seed)` then `torch.randn((N, 1, 32, 32), generator=generator)`. Batch size 128.
- Windows (boundaries `k/50`): `single` 0.30; `short` 0.26–0.34; `long` 0.16–0.44; `all` 0.02–0.98. Per-boundary strength is `S / n`.
- Total strengths `S`: 100, 200, 400, 800, 1600. Slide times: 0.1, 0.2, 0.3, 0.5. Slide fractions: 0.5, 0.75, 1.0.
- Development: validation rows 0–199, seeds 103, 107, 109.
- Confirmation: 1,000 targets, seed 8808, prefix `e4-confirmation`, file `data/benchmark/e4_confirmation_targets.npz`, noise seeds 71, 73, 79.
- Group eligibility: mean validity >=0.90. Useful control: confirmation mean CSR >=0.50 and validity >=0.90; exact boundaries pass.
- E3 reference arm: `single`, `S=100` (`guidance-single-s100`).
- Never load test archives, E1 rows 200–999, or the E2/E3 confirmation archives.
- Commits use the repository's human identity. Never add `Co-authored-by` or any agent attribution (`AGENTS.md`). Use Conventional Commits with the `exp` type.
- Tests run with `.venv/bin/python -m unittest`. They must not need a GPU, downloads, or the real teacher.

## Review Focus

1. **Nonfinite endpoints under strong guidance (`S=1600`).** `inf` values in a summary would make `json.dumps(allow_nan=False)` crash the unit and abort the run. Expected: nonfinite summary values are stored as `null` and the outputs count as invalid. Test: `test_nonfinite_summary_values_become_null` (Task 3).
2. **Slide sign convention.** Centroids are `(x, y)` but `torch.roll` dims are `(rows=y, cols=x)`. A swapped axis silently moves disks the wrong way. Expected: a rendered disk rolled with fraction 1 lands within 0.02 of its target. Test: `test_slide_moves_rendered_disk_to_target` (Task 2).
3. **Probes perturbing the trajectory.** Probes run extra forward passes. Expected: they never change the endpoint. Test: `test_probes_do_not_change_unguided_endpoint` (Task 2).
4. **Misaligned windows or times for a given `steps`.** Expected: a clear `ValueError` before any model or file work. Test: `test_unaligned_grid_fails_before_execution` (Task 4).
5. **Reference also selected by a group.** Expected: confirmation runs each arm once, with no duplicate unit IDs. Test: `test_confirmation_deduplicates_reference` (Task 4).

---

### Task 1: Extract `soft_centroid`

**Files:**
- Modify: `src/guidance_benchmark/guidance.py`
- Test: `tests/test_control.py` (create)

**Interfaces:**
- Produces: `soft_centroid(images: torch.Tensor, eps: float = 1e-6) -> torch.Tensor`. It accepts shape `(N, 1, H, W)` or `(N, H, W)` and returns `(N, 2)` `(x, y)` in [0, 1]. `position_loss(images, targets, eps)` is unchanged in behavior.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_control.py
import unittest

import torch

from guidance_benchmark.data import render_disk
from guidance_benchmark.guidance import position_loss, soft_centroid


class SoftCentroidTests(unittest.TestCase):
    def test_rendered_disk_centroid_matches_center(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        torch.testing.assert_close(
            soft_centroid(image), torch.tensor([[0.3, 0.6]]), atol=0.01, rtol=0
        )

    def test_position_loss_is_squared_centroid_distance(self):
        image = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        target = torch.tensor([[0.5, 0.5]])
        expected = ((soft_centroid(image) - target) ** 2).sum()
        torch.testing.assert_close(position_loss(image, target), expected)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_control -v`
Expected: FAIL with `ImportError: cannot import name 'soft_centroid'`

- [ ] **Step 3: Implement**

Replace the body of `src/guidance_benchmark/guidance.py` with:

```python
"""Differentiable guidance objectives."""

from __future__ import annotations

import torch


def soft_centroid(images: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mass-weighted (x, y) centroid in [0, 1] of each image's nonnegative part."""
    if images.ndim == 3:
        images = images[:, None]
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("images must have shape (N, 1, H, W) or (N, H, W)")
    height, width = images.shape[-2:]
    weights = images.clamp_min(0)
    mass = weights.sum(dim=(-2, -1)).clamp_min(eps)
    xs = torch.linspace(0, 1, width, device=images.device, dtype=images.dtype)
    ys = torch.linspace(0, 1, height, device=images.device, dtype=images.dtype)
    center_x = (weights * xs.view(1, 1, 1, width)).sum(dim=(-2, -1)) / mass
    center_y = (weights * ys.view(1, 1, height, 1)).sum(dim=(-2, -1)) / mass
    return torch.cat((center_x, center_y), dim=1)


def position_loss(images: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Squared distance between smooth image centroids and normalized targets."""
    if targets.shape != (images.shape[0], 2):
        raise ValueError("targets must have shape (N, 2)")
    return ((soft_centroid(images, eps) - targets) ** 2).sum(dim=1).mean()
```

- [ ] **Step 4: Run the new and existing tests**

Run: `.venv/bin/python -m unittest tests.test_control tests.test_teacher tests.test_calibration -v`
Expected: all PASS. The existing E3 equivalence tests prove the guidance behavior is unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/guidance_benchmark/guidance.py tests/test_control.py
git commit -m "refactor(guidance): extract soft centroid for E4"
```

---

### Task 2: Controlled sampler (`control.py`)

**Files:**
- Create: `src/guidance_benchmark/control.py`
- Test: `tests/test_control.py` (extend)

**Interfaces:**
- Consumes: `soft_centroid`, `position_loss` (Task 1).
- Produces:
  - `WINDOWS: dict[str, tuple[float, float]]`
  - `window_boundaries(window: str, steps: int) -> tuple[int, ...]`: 1-based step indices, ascending.
  - `slide_shift_pixels(centroids, targets, fraction, size=32) -> torch.LongTensor`: shape `(N, 2)` as `(dy, dx)`.
  - `roll_each(states: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor`
  - `controlled_endpoint(model, *, targets, steps, device, seed, batch_size=128, guidance_steps=(), strength_per_step=0.0, slide_step=None, slide_fraction=0.0, probe_steps=()) -> dict`. The dict has `"endpoint"` `(N, 32, 32)` raw, `"delta"` `(N, 32, 32)`, and `"probe_centroids"` `(N, len(probe_steps), 2)`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_control.py`:

```python
import json
import tempfile
from pathlib import Path

from guidance_benchmark.calibration import file_sha256
from guidance_benchmark.control import (
    controlled_endpoint,
    roll_each,
    slide_shift_pixels,
    window_boundaries,
)
from guidance_benchmark.data import save_benchmark
from guidance_benchmark.teacher import load_teacher, teacher_intervention_endpoint, train_teacher


def tiny_teacher(root: Path) -> dict[str, Path]:
    """Train a one-epoch 8-channel CPU teacher on a 4-image benchmark."""
    data = root / "data"
    save_benchmark(data, sizes={"train": 4, "validation": 4, "test": 4})
    checkpoint = root / "teacher.pt"
    train_teacher(data, checkpoint, epochs=1, batch_size=4, base_channels=8, limit=4, device_name="cpu")
    report = root / "teacher.json"
    report.write_text(json.dumps({"checkpoint_sha256": file_sha256(checkpoint)}) + "\n")
    spec = root / "spec.md"
    spec.write_text("registered test protocol\n")
    return {"data": data, "checkpoint": checkpoint, "teacher_report": report, "spec": spec}


class WindowAndSlideTests(unittest.TestCase):
    def test_registered_windows_at_fifty_steps(self):
        self.assertEqual(window_boundaries("single", 50), (15,))
        self.assertEqual(window_boundaries("short", 50), tuple(range(13, 18)))
        self.assertEqual(window_boundaries("long", 50), tuple(range(8, 23)))
        self.assertEqual(window_boundaries("all", 50), tuple(range(1, 50)))

    def test_window_without_boundary_or_unknown_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no sampling boundary"):
            window_boundaries("single", 2)
        with self.assertRaisesRegex(ValueError, "unknown window"):
            window_boundaries("middle", 50)

    def test_shift_is_rows_then_columns_and_scales_with_fraction(self):
        centroids = torch.tensor([[0.5, 0.5]])
        targets = torch.tensor([[0.75, 0.25]])
        self.assertEqual(slide_shift_pixels(centroids, targets, 1.0).tolist(), [[-8, 8]])
        self.assertEqual(slide_shift_pixels(centroids, targets, 0.0).tolist(), [[0, 0]])

    def test_slide_moves_rendered_disk_to_target(self):
        state = torch.from_numpy(render_disk(0.3, 0.6, 4.0))[None, None]
        target = torch.tensor([[0.6, 0.4]])
        moved = roll_each(state, slide_shift_pixels(soft_centroid(state), target, 1.0))
        torch.testing.assert_close(soft_centroid(moved), target, atol=0.02, rtol=0)


class ControlledEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        fixture = tiny_teacher(Path(cls._directory.name))
        cls.model, _ = load_teacher(fixture["checkpoint"], torch.device("cpu"))
        cls.targets = torch.tensor([[0.4, 0.6], [0.7, 0.3]], dtype=torch.float32)
        cls.common = {"targets": cls.targets, "steps": 50, "device": torch.device("cpu"), "seed": 9}

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_single_window_reproduces_e3_intervention_exactly(self):
        e3 = teacher_intervention_endpoint(
            self.model, intervention_time=0.3, guidance_strength=1.0, **self.common
        )
        ours = controlled_endpoint(
            self.model, guidance_steps=(15,), strength_per_step=1.0, **self.common
        )
        torch.testing.assert_close(ours["endpoint"], e3["endpoint"], rtol=0, atol=0)
        torch.testing.assert_close(ours["delta"], e3["delta"], rtol=0, atol=0)

    def test_probes_do_not_change_unguided_endpoint(self):
        plain = controlled_endpoint(self.model, **self.common)
        probed = controlled_endpoint(self.model, probe_steps=(5, 10, 15, 25), **self.common)
        torch.testing.assert_close(probed["endpoint"], plain["endpoint"], rtol=0, atol=0)
        self.assertEqual(tuple(probed["probe_centroids"].shape), (2, 4, 2))
        self.assertTrue(torch.isfinite(probed["probe_centroids"]).all())

    def test_zero_fraction_slide_is_unguided_and_slide_conserves_mass(self):
        plain = controlled_endpoint(self.model, **self.common)
        still = controlled_endpoint(self.model, slide_step=15, slide_fraction=0.0, **self.common)
        torch.testing.assert_close(still["endpoint"], plain["endpoint"], rtol=0, atol=0)
        moved = controlled_endpoint(self.model, slide_step=15, slide_fraction=1.0, **self.common)
        torch.testing.assert_close(
            moved["delta"].sum(dim=(1, 2)), torch.zeros(2), atol=1e-4, rtol=0
        )

    def test_invalid_control_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            controlled_endpoint(
                self.model, guidance_steps=(15,), strength_per_step=1.0, slide_step=15, **self.common
            )
        with self.assertRaisesRegex(ValueError, "interior step"):
            controlled_endpoint(self.model, slide_step=50, **self.common)
        with self.assertRaisesRegex(ValueError, "distinct interior"):
            controlled_endpoint(self.model, probe_steps=(5, 5), **self.common)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_control -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'guidance_benchmark.control'`

- [ ] **Step 3: Implement `src/guidance_benchmark/control.py`**

```python
"""Teacher sampling with windowed centroid guidance or one internal state slide (E4)."""

from __future__ import annotations

import torch
from torch import nn

from .guidance import position_loss, soft_centroid

WINDOWS: dict[str, tuple[float, float]] = {
    "single": (0.30, 0.30),
    "short": (0.26, 0.34),
    "long": (0.16, 0.44),
    "all": (0.02, 0.98),
}


def window_boundaries(window: str, steps: int) -> tuple[int, ...]:
    """Return 1-based step indices whose end boundary `k / steps` lies in the window."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}")
    start, end = WINDOWS[window]
    indices = tuple(
        index for index in range(1, steps) if start - 1e-9 <= index / steps <= end + 1e-9
    )
    if not indices:
        raise ValueError(f"window {window!r} contains no sampling boundary at {steps} steps")
    return indices


def slide_shift_pixels(
    centroids: torch.Tensor, targets: torch.Tensor, fraction: float, size: int = 32
) -> torch.Tensor:
    """Integer (dy, dx) rolls moving each (x, y) centroid `fraction` of the way to its target.

    `torch.round` rounds halves to even; the rule is deterministic and at most 0.5 px off.
    """
    shift = torch.round((targets - centroids) * (size - 1) * fraction).to(torch.long)
    return shift.flip(1)


def roll_each(states: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Circularly translate each state; a permutation, so noise statistics are preserved."""
    return torch.stack(
        [
            torch.roll(state, shifts=(int(dy), int(dx)), dims=(-2, -1))
            for state, (dy, dx) in zip(states, shifts.tolist())
        ]
    )


def _clean_estimate(model: nn.Module, states: torch.Tensor, time: float) -> torch.Tensor:
    tau = torch.full((len(states),), time, device=states.device)
    return states + (1 - time) * model(states, tau)


def controlled_endpoint(
    model: nn.Module,
    *,
    targets: torch.Tensor,
    steps: int,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
    guidance_steps: tuple[int, ...] = (),
    strength_per_step: float = 0.0,
    slide_step: int | None = None,
    slide_fraction: float = 0.0,
    probe_steps: tuple[int, ...] = (),
) -> dict[str, torch.Tensor]:
    """Integrate one trajectory per target with optional guidance window, slide, or probes.

    Step indices are 1-based: index k acts after sampling step k, at time k / steps.
    Probes record the clean-estimate centroid before any intervention at that boundary.
    """
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("targets must have shape (N, 2)")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    interior = range(1, steps)
    for name, indices in (("guidance_steps", guidance_steps), ("probe_steps", probe_steps)):
        if len(set(indices)) != len(indices) or any(index not in interior for index in indices):
            raise ValueError(f"{name} must be distinct interior step indices")
    if slide_step is not None and slide_step not in interior:
        raise ValueError("slide_step must be an interior step index")
    if guidance_steps and slide_step is not None:
        raise ValueError("guidance and slide cannot be combined in one trajectory")

    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((len(targets), 1, 32, 32), generator=generator)
    step_size = 1.0 / steps
    guided = set(guidance_steps)
    model.eval()
    endpoints: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    probes: list[torch.Tensor] = []
    for start in range(0, len(targets), batch_size):
        samples = noise[start : start + batch_size].to(device)
        batch_targets = targets[start : start + batch_size].to(device=device, dtype=samples.dtype)
        delta = torch.zeros_like(samples)
        probe = torch.zeros((len(samples), len(probe_steps), 2), device=device, dtype=samples.dtype)
        for index in range(steps):
            times = torch.full((len(samples),), (index + 0.5) * step_size, device=device)
            with torch.no_grad():
                samples = samples + step_size * model(samples, times)
            boundary = index + 1
            time = boundary / steps
            if boundary in probe_steps:
                with torch.no_grad():
                    probe[:, probe_steps.index(boundary)] = soft_centroid(
                        _clean_estimate(model, samples, time)
                    )
            if boundary in guided and strength_per_step:
                state = samples.detach().requires_grad_(True)
                loss = position_loss(_clean_estimate(model, state, time), batch_targets) * len(state)
                gradient, = torch.autograd.grad(loss, state)
                change = -strength_per_step * gradient
                samples = (state + change).detach()
                delta = delta + change.detach()
            if boundary == slide_step:
                with torch.no_grad():
                    centroids = soft_centroid(_clean_estimate(model, samples, time))
                    moved = roll_each(
                        samples, slide_shift_pixels(centroids, batch_targets, slide_fraction)
                    )
                delta = delta + (moved - samples)
                samples = moved
        endpoints.append(samples[:, 0].detach().cpu())
        deltas.append(delta[:, 0].cpu())
        probes.append(probe.cpu())
    return {
        "endpoint": torch.cat(endpoints),
        "delta": torch.cat(deltas),
        "probe_centroids": torch.cat(probes),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_control -v`
Expected: all PASS. If the exact-equivalence test fails, compare the time value with E3's literal: `15 / 50 == 0.3` is `True` in Python, so the mismatch is elsewhere. Check that the guided state is detached before `requires_grad_`.

- [ ] **Step 5: Commit**

```bash
git add src/guidance_benchmark/control.py tests/test_control.py
git commit -m "exp(e4): add windowed guidance and state slide sampler"
```

---

### Task 3: Protocol primitives (`headroom.py`, pure parts)

**Files:**
- Create: `src/guidance_benchmark/headroom.py`
- Test: `tests/test_headroom.py` (create)

**Interfaces:**
- Consumes: `_finite` from `calibration.py`; `window_boundaries` (Task 2).
- Produces:
  - `Arm(family, window=None, total_strength=0.0, slide_time=None, slide_fraction=0.0)`: a frozen dataclass with `.arm_id` and `.group`.
  - `boundary_index(time, steps) -> int`
  - `work_per_sample(arm, steps, probe_count) -> {"forward": int, "backward": int}`
  - `select_arm(candidates, *, minimum_validity=0.90) -> (selected | None, annotated)`
  - `distance_closed(arm_units, unguided_units) -> {"fraction": float | None, "pairs": int}`
  - `centroid_bias(unguided_units, probe_times) -> list[dict]`
  - `classify_outcome(arms) -> dict`
  - `finite_or_none(value)`
  - Constants `USEFUL_CSR = 0.50`, `MINIMUM_VALIDITY = 0.90`, `HIDDEN_WINDOWS`.

A candidate dict has the shape `{"arm_id": str, "arm": asdict(Arm), "group": str, "work_per_sample": {...}, "metrics": {metric: {"mean", "std"}}, ...}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_headroom.py
import json
import unittest
from dataclasses import asdict

import numpy as np

from guidance_benchmark.headroom import (
    Arm,
    boundary_index,
    centroid_bias,
    classify_outcome,
    distance_closed,
    finite_or_none,
    select_arm,
    work_per_sample,
)


def candidate(arm: Arm, csr: float, validity: float, backward: int = 0, forward: int = 51):
    return {
        "arm_id": arm.arm_id,
        "arm": asdict(arm),
        "group": arm.group,
        "work_per_sample": {"forward": forward, "backward": backward},
        "metrics": {
            "constraint_satisfaction_rate": {"mean": csr, "std": 0.0},
            "valid_image_rate": {"mean": validity, "std": 0.0},
        },
    }


class ArmTests(unittest.TestCase):
    def test_ids_groups_and_work(self):
        guidance = Arm("guidance", window="short", total_strength=100.0)
        slide = Arm("slide", slide_time=0.3, slide_fraction=0.75)
        self.assertEqual(guidance.arm_id, "guidance-short-s100")
        self.assertEqual(slide.arm_id, "slide-t0p3-f0p75")
        self.assertEqual((guidance.group, slide.group), ("short", "slide"))
        self.assertEqual(work_per_sample(guidance, 50, 4), {"forward": 55, "backward": 5})
        self.assertEqual(work_per_sample(slide, 50, 4), {"forward": 51, "backward": 0})
        self.assertEqual(work_per_sample(Arm("unguided"), 50, 4), {"forward": 54, "backward": 0})

    def test_boundary_index_requires_interior_alignment(self):
        self.assertEqual(boundary_index(0.3, 50), 15)
        for bad in (0.31, 0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "interior sampling boundary"):
                boundary_index(bad, 50)


class SelectionTests(unittest.TestCase):
    def test_validity_floor_is_inclusive_and_ties_prefer_less_work(self):
        cheap = Arm("guidance", window="single", total_strength=200.0)
        costly = Arm("guidance", window="single", total_strength=100.0)
        below = Arm("guidance", window="single", total_strength=400.0)
        selected, annotated = select_arm([
            candidate(costly, 0.6, 0.90, backward=5),
            candidate(cheap, 0.6, 0.90, backward=1),
            candidate(below, 0.9, 0.8999),
        ])
        self.assertEqual(selected["arm_id"], cheap.arm_id)
        self.assertFalse(next(a for a in annotated if a["arm_id"] == below.arm_id)["eligible"])

    def test_strength_then_time_break_remaining_ties(self):
        late = Arm("slide", slide_time=0.5, slide_fraction=0.5)
        early = Arm("slide", slide_time=0.1, slide_fraction=0.5)
        selected, _ = select_arm([candidate(late, 0.3, 0.95), candidate(early, 0.3, 0.95)])
        self.assertEqual(selected["arm_id"], early.arm_id)

    def test_nonfinite_or_empty_selects_nothing(self):
        arm = Arm("slide", slide_time=0.3, slide_fraction=1.0)
        self.assertIsNone(select_arm([candidate(arm, float("nan"), 0.95)])[0])
        self.assertIsNone(select_arm([])[0])


class DiagnosticTests(unittest.TestCase):
    def test_distance_closed_uses_jointly_valid_pairs(self):
        ids = np.array(["a", "b", "c"])
        unguided = {"sample_ids": ids, "valid": np.array([1, 1, 0], bool), "position_error": np.array([0.2, 0.4, np.nan])}
        arm = {"sample_ids": ids, "valid": np.array([1, 1, 1], bool), "position_error": np.array([0.1, 0.1, 0.0])}
        result = distance_closed([arm], [unguided])
        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["fraction"], 1 - 0.2 / 0.6)
        with self.assertRaisesRegex(ValueError, "different sample IDs"):
            distance_closed([arm | {"sample_ids": np.array(["x", "b", "c"])}], [unguided])

    def test_centroid_bias_recovers_shrinkage_slope(self):
        final = np.array([[0.3, 0.7], [0.6, 0.4], [0.7, 0.6], [0.4, 0.3]])
        probe = 0.5 + 0.5 * (final - 0.5)
        unit = {"valid": np.ones(4, bool), "center": final, "probe_centroids": probe[:, None, :]}
        (row,) = centroid_bias([unit], (0.3,))
        self.assertAlmostEqual(row["slope"], 0.5)
        self.assertEqual(row["count"], 4)

    def test_nonfinite_summary_values_become_null(self):
        cleaned = finite_or_none({"a": float("inf"), "b": [1.0, float("nan")], "c": "x", "d": 2})
        self.assertEqual(cleaned, {"a": None, "b": [1.0, None], "c": "x", "d": 2})
        json.dumps(cleaned, allow_nan=False)


class OutcomeTests(unittest.TestCase):
    def _arms(self, *items):
        return {c["arm_id"]: c for c in items}

    def test_exact_bar_passes_and_slide_counts_as_hidden(self):
        slide = Arm("slide", slide_time=0.2, slide_fraction=1.0)
        result = classify_outcome(self._arms(candidate(slide, 0.50, 0.90)))
        self.assertEqual(result["outcome"], "hidden_intervention_viable")
        self.assertTrue(result["slide_viable"])

    def test_smallest_hidden_window_and_full_only(self):
        single = Arm("guidance", window="single", total_strength=100.0)
        long = Arm("guidance", window="long", total_strength=800.0)
        full = Arm("guidance", window="all", total_strength=800.0)
        both = classify_outcome(self._arms(candidate(long, 0.6, 0.95), candidate(single, 0.55, 0.92), candidate(full, 0.9, 0.95)))
        self.assertEqual(both["smallest_hidden_window"], "single")
        only_full = classify_outcome(self._arms(candidate(single, 0.07, 0.97), candidate(full, 0.9, 0.95)))
        self.assertEqual(only_full["outcome"], "full_guidance_only")
        nothing = classify_outcome(self._arms(candidate(full, 0.49, 0.99)))
        self.assertEqual(nothing["outcome"], "no_useful_control")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_headroom -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'guidance_benchmark.headroom'`

- [ ] **Step 3: Implement the pure parts of `src/guidance_benchmark/headroom.py`**

```python
"""Resumable E4 teacher control-headroom protocol: guidance windows versus state slide."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .calibration import _finite
from .control import window_boundaries

USEFUL_CSR = 0.50
MINIMUM_VALIDITY = 0.90
HIDDEN_WINDOWS = ("single", "short", "long")
CONFIRMATION_PREFIX = "e4-confirmation"


@dataclass(frozen=True)
class Arm:
    """One registered teacher intervention: `guidance`, `slide`, or `unguided`."""

    family: str
    window: str | None = None
    total_strength: float = 0.0
    slide_time: float | None = None
    slide_fraction: float = 0.0

    @property
    def arm_id(self) -> str:
        if self.family == "unguided":
            return "unguided"
        if self.family == "guidance":
            text = f"guidance-{self.window}-s{self.total_strength:g}"
        else:
            text = f"slide-t{self.slide_time:g}-f{self.slide_fraction:g}"
        return text.replace(".", "p")

    @property
    def group(self) -> str:
        return str(self.window) if self.family == "guidance" else self.family


def boundary_index(time: float, steps: int) -> int:
    """Map a registered time to its 1-based interior sampling boundary."""
    index = round(time * steps)
    if not 0 < index < steps or not math.isclose(index / steps, time, abs_tol=1e-9):
        raise ValueError(f"time {time} must align with an interior sampling boundary")
    return index


def work_per_sample(arm: Arm, steps: int, probe_count: int) -> dict[str, int]:
    if arm.family == "guidance":
        count = len(window_boundaries(str(arm.window), steps))
        return {"forward": steps + count, "backward": count}
    if arm.family == "slide":
        return {"forward": steps + 1, "backward": 0}
    return {"forward": steps + probe_count, "backward": 0}


def finite_or_none(value: object) -> object:
    """Recursively replace nonfinite floats with None so reports stay strict JSON."""
    if isinstance(value, dict):
        return {key: finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_or_none(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mean(item: dict[str, object], metric: str) -> object:
    return item["metrics"][metric]["mean"]


def select_arm(
    candidates: list[dict[str, object]], *, minimum_validity: float = MINIMUM_VALIDITY
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    """Pick the highest-CSR candidate at or above the validity floor (spec tie-break order)."""
    annotated = []
    for item in candidates:
        csr = _mean(item, "constraint_satisfaction_rate")
        validity = _mean(item, "valid_image_rate")
        eligible = _finite(csr) and _finite(validity) and float(validity) >= minimum_validity
        annotated.append(dict(item) | {"eligible": eligible})
    eligible = [item for item in annotated if item["eligible"]]
    if not eligible:
        return None, annotated

    def key(item: dict[str, object]) -> tuple[float, ...]:
        arm = item["arm"]
        size = arm["total_strength"] if arm["family"] == "guidance" else arm["slide_fraction"]
        return (
            -float(_mean(item, "constraint_satisfaction_rate")),
            -float(_mean(item, "valid_image_rate")),
            float(item["work_per_sample"]["backward"]),
            float(item["work_per_sample"]["forward"]),
            float(size),
            float(arm["slide_time"] or 0.0),
        )

    return min(eligible, key=key), annotated


def distance_closed(
    arm_units: list[dict[str, np.ndarray]], unguided_units: list[dict[str, np.ndarray]]
) -> dict[str, float | int | None]:
    """Aggregate fraction of unguided position error removed, over jointly valid pairs."""
    arm_total = unguided_total = 0.0
    pairs = 0
    for arm, unguided in zip(arm_units, unguided_units, strict=True):
        if not np.array_equal(arm["sample_ids"], unguided["sample_ids"]):
            raise ValueError("paired units have different sample IDs")
        mask = (
            arm["valid"].astype(bool)
            & unguided["valid"].astype(bool)
            & np.isfinite(arm["position_error"])
            & np.isfinite(unguided["position_error"])
        )
        arm_total += float(arm["position_error"][mask].sum())
        unguided_total += float(unguided["position_error"][mask].sum())
        pairs += int(mask.sum())
    if pairs == 0 or unguided_total == 0:
        return {"fraction": None, "pairs": pairs}
    return {"fraction": 1 - arm_total / unguided_total, "pairs": pairs}


def centroid_bias(
    unguided_units: list[dict[str, np.ndarray]], probe_times: tuple[float, ...]
) -> list[dict[str, object]]:
    """Per probe time: mean distance to the final disk center and pooled-axis slope (H-C)."""
    rows = []
    for index, time in enumerate(probe_times):
        estimates = np.concatenate(
            [unit["probe_centroids"][unit["valid"].astype(bool), index, :] for unit in unguided_units]
        )
        finals = np.concatenate([unit["center"][unit["valid"].astype(bool)] for unit in unguided_units])
        row: dict[str, object] = {"time": time, "count": int(len(finals)), "mean_distance": None, "slope": None}
        if len(finals) >= 2:
            centered_estimates = estimates - estimates.mean(axis=0)
            centered_finals = finals - finals.mean(axis=0)
            denominator = float(np.sum(centered_finals**2))
            row["mean_distance"] = float(np.mean(np.hypot(*(estimates - finals).T)))
            if denominator > 0:
                row["slope"] = float(np.sum(centered_estimates * centered_finals) / denominator)
        rows.append(row)
    return rows


def classify_outcome(arms: dict[str, dict[str, object]]) -> dict[str, object]:
    """Apply the registered useful-control bar and fixed outcome rule to confirmed arms."""
    passed = {}
    for arm_id, item in arms.items():
        csr = _mean(item, "constraint_satisfaction_rate")
        validity = _mean(item, "valid_image_rate")
        passed[arm_id] = (
            _finite(csr) and _finite(validity)
            and float(csr) >= USEFUL_CSR and float(validity) >= MINIMUM_VALIDITY
        )
    passing = [arms[arm_id]["arm"] for arm_id, ok in passed.items() if ok]
    slide = any(arm["family"] == "slide" for arm in passing)
    hidden = [
        window for window in HIDDEN_WINDOWS
        if any(arm["family"] == "guidance" and arm["window"] == window for arm in passing)
    ]
    full = any(arm["family"] == "guidance" and arm["window"] == "all" for arm in passing)
    if slide or hidden:
        outcome = "hidden_intervention_viable"
    elif full:
        outcome = "full_guidance_only"
    else:
        outcome = "no_useful_control"
    return {
        "useful_csr": USEFUL_CSR,
        "minimum_validity": MINIMUM_VALIDITY,
        "arm_passed": passed,
        "slide_viable": slide,
        "passing_hidden_windows": hidden,
        "smallest_hidden_window": hidden[0] if hidden else None,
        "full_guidance_viable": full,
        "outcome": outcome,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_headroom -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/guidance_benchmark/headroom.py tests/test_headroom.py
git commit -m "exp(e4): add selection, diagnostics, and outcome rule"
```

---

### Task 4: Resumable protocol runner, report, figure, summary

**Files:**
- Modify: `src/guidance_benchmark/headroom.py` (append)
- Test: `tests/test_headroom.py` (extend)

**Interfaces:**
- Consumes:
  - From `calibration.py`: `_aggregate`, `_atomic_json`, `_atomic_npz`, `_atomic_text`, `_complete_unit`, `_manifest`, `_paired_transitions`, `_read_unit`, `_unit_summary`, `_validate_target_archive`, `_work_counts`, `file_sha256`. These are E3's tested helpers. The unit-record keys `summary`, `seed`, `teacher_forward_evaluations_per_sample`, and `teacher_backward_evaluations_per_sample` must match what those helpers read.
  - From `control.py`: `controlled_endpoint`, `window_boundaries`, `WINDOWS`.
  - From `teacher.py`: `load_teacher`.
  - From Task 3: all primitives.
- Produces:
  - `run_headroom(*, teacher_checkpoint, teacher_report, development_targets, confirmation_targets, results_dir, report_path, figure_path, summary_path, spec_path, run_context, device, windows, total_strengths, slide_times, slide_fractions, development_count, development_seeds, confirmation_count, confirmation_target_seed, confirmation_seeds, steps, batch_size, reference_strength=100.0, minimum_validity=0.90, target_generator=save_target_archive) -> dict`
  - `render_e4_summary_markdown(report: dict) -> str`

Report `status` is one of `development_no_eligible_arm`, `hidden_intervention_viable`, `full_guidance_only`, or `no_useful_control`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_headroom.py`:

```python
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from guidance_benchmark.headroom import render_e4_summary_markdown, run_headroom
from tests.test_control import tiny_teacher


def arguments(root: Path, fixture: dict[str, Path]) -> dict[str, object]:
    return {
        "teacher_checkpoint": fixture["checkpoint"],
        "teacher_report": fixture["teacher_report"],
        "development_targets": fixture["data"] / "validation_targets.npz",
        "confirmation_targets": root / "confirmation.npz",
        "results_dir": root / "results",
        "report_path": root / "report.json",
        "figure_path": root / "figure.png",
        "summary_path": root / "summary.md",
        "spec_path": fixture["spec"],
        "run_context": {"git_commit": "test", "git_dirty": False},
        "device": torch.device("cpu"),
        "windows": ("single", "all"),
        "total_strengths": (1.0,),
        "slide_times": (0.3,),
        "slide_fractions": (1.0,),
        "development_count": 2,
        "development_seeds": (3,),
        "confirmation_count": 2,
        "confirmation_target_seed": 8808,
        "confirmation_seeds": (5,),
        "steps": 50,
        "batch_size": 2,
        "reference_strength": 1.0,
    }


class RunTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.fixture = tiny_teacher(self.root)
        self.arguments = arguments(self.root, self.fixture)

    def tearDown(self):
        self._directory.cleanup()

    def test_no_eligible_arm_stops_before_confirmation(self):
        def reject(*args, **kwargs):
            raise AssertionError("confirmation must remain untouched")

        report = run_headroom(**self.arguments, minimum_validity=1.01, target_generator=reject)
        self.assertEqual(report["status"], "development_no_eligible_arm")
        self.assertFalse((self.root / "confirmation.npz").exists())
        self.assertTrue((self.root / "figure.png").exists())
        self.assertIn("not created", (self.root / "summary.md").read_text())

    def test_confirmation_is_resumable_and_hash_guarded(self):
        report = run_headroom(**self.arguments, minimum_validity=0.0)
        resumed = run_headroom(**self.arguments, minimum_validity=0.0)
        self.assertIn(report["status"], {"hidden_intervention_viable", "full_guidance_only", "no_useful_control"})
        self.assertEqual(resumed["outcome"], report["outcome"])
        self.assertEqual((self.root / "summary.md").read_text(), render_e4_summary_markdown(resumed))
        with np.load(self.root / "confirmation.npz", allow_pickle=False) as archive:
            self.assertEqual(str(archive["split"]), "e4-confirmation")
        self.assertEqual(len(report["centroid_bias"]["development"]), 1)
        unit = sorted((self.root / "results" / "units").glob("development__unguided__*.npz"))[0]
        with np.load(unit, allow_pickle=False) as archive:
            self.assertEqual(archive["probe_centroids"].shape, (2, 1, 2))
        unit.write_bytes(unit.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            run_headroom(**self.arguments, minimum_validity=0.0)

    def test_confirmation_deduplicates_reference(self):
        report = run_headroom(**self.arguments, minimum_validity=0.0)
        arm_ids = list(report["confirmation"]["arms"])
        self.assertEqual(len(arm_ids), len(set(arm_ids)))
        self.assertIn("guidance-single-s1", arm_ids)
        units = [p.name for p in (self.root / "results" / "units").glob("confirmation__*.npz")]
        self.assertEqual(len(units), len(set(units)))

    def test_unaligned_grid_fails_before_execution(self):
        with patch("guidance_benchmark.headroom.load_teacher", side_effect=AssertionError("too late")):
            with self.assertRaisesRegex(ValueError, "interior sampling boundary"):
                run_headroom(**(self.arguments | {"slide_times": (0.31,)}))
            with self.assertRaisesRegex(ValueError, "no sampling boundary"):
                run_headroom(**(self.arguments | {"steps": 2}))
        self.assertFalse((self.root / "results").exists())

    def test_development_partition_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "development partition"):
            run_headroom(**(self.arguments | {"development_count": 5}))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.test_headroom -v`
Expected: FAIL with `ImportError: cannot import name 'render_e4_summary_markdown'`

- [ ] **Step 3: Implement the runner**

Extend the imports at the top of `src/guidance_benchmark/headroom.py`:

```python
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from .calibration import (
    _aggregate,
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    _complete_unit,
    _manifest,
    _paired_transitions,
    _read_unit,
    _unit_summary,
    _validate_target_archive,
    _work_counts,
    file_sha256,
)
from .control import WINDOWS, controlled_endpoint
from .data import save_target_archive
from .teacher import load_teacher

LOGGER = logging.getLogger(__name__)
```

Then append:

```python
def _log(unit_id: str, status: str, **extra: object) -> None:
    LOGGER.info(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "unit_id": unit_id, "status": status} | extra))


def _run_arm(
    model: torch.nn.Module, device: torch.device, arm: Arm, *, targets: np.ndarray,
    steps: int, batch_size: int, seed: int, probe_steps: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    controls: dict[str, object] = {}
    if arm.family == "guidance":
        boundaries = window_boundaries(str(arm.window), steps)
        controls = {"guidance_steps": boundaries, "strength_per_step": arm.total_strength / len(boundaries)}
    elif arm.family == "slide":
        controls = {"slide_step": boundary_index(float(arm.slide_time), steps), "slide_fraction": arm.slide_fraction}
    else:
        controls = {"probe_steps": probe_steps}
    return controlled_endpoint(
        model, targets=torch.from_numpy(targets), steps=steps, device=device,
        seed=seed, batch_size=batch_size, **controls,
    )


def _write_arm_unit(
    path: Path, *, phase: str, arm: Arm, seed: int, result: dict[str, torch.Tensor],
    unguided_raw: np.ndarray | None, targets: np.ndarray, sample_ids: np.ndarray, work: dict[str, int],
) -> np.ndarray:
    raw = result["endpoint"].numpy()
    paired = raw if unguided_raw is None else unguided_raw
    delta = result["delta"].numpy()
    summary, per_sample = _unit_summary(raw, paired, delta, targets, sample_ids)
    metadata = {
        "format_version": 1,
        "phase": phase,
        "arm": asdict(arm),
        "arm_id": arm.arm_id,
        "seed": seed,
        "teacher_forward_evaluations_per_sample": work["forward"],
        "teacher_backward_evaluations_per_sample": work["backward"],
        "summary": finite_or_none(summary),
    }
    _atomic_npz(
        path,
        metadata_json=np.array(json.dumps(metadata, allow_nan=False)),
        raw_endpoint=raw.astype(np.float32),
        unguided_raw=paired.astype(np.float32),
        delta=delta.astype(np.float32),
        targets=targets.astype(np.float32),
        sample_ids=sample_ids,
        probe_centroids=result["probe_centroids"].numpy().astype(np.float64),
        **per_sample,
    )
    return raw


def run_headroom(
    *,
    teacher_checkpoint: Path,
    teacher_report: Path,
    development_targets: Path,
    confirmation_targets: Path,
    results_dir: Path,
    report_path: Path,
    figure_path: Path,
    summary_path: Path,
    spec_path: Path,
    run_context: dict[str, object],
    device: torch.device,
    windows: tuple[str, ...] = ("single", "short", "long", "all"),
    total_strengths: tuple[float, ...] = (100.0, 200.0, 400.0, 800.0, 1600.0),
    slide_times: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5),
    slide_fractions: tuple[float, ...] = (0.5, 0.75, 1.0),
    development_count: int = 200,
    development_seeds: tuple[int, ...] = (103, 107, 109),
    confirmation_count: int = 1000,
    confirmation_target_seed: int = 8808,
    confirmation_seeds: tuple[int, ...] = (71, 73, 79),
    steps: int = 50,
    batch_size: int = 128,
    reference_strength: float = 100.0,
    minimum_validity: float = MINIMUM_VALIDITY,
    target_generator: Callable[..., None] = save_target_archive,
) -> dict[str, object]:
    """Run or resume the registered E4 development sweep, group selection, and confirmation."""
    started = datetime.now(timezone.utc)
    if development_count < 1 or confirmation_count < 1 or batch_size < 1:
        raise ValueError("counts and batch size must be positive")
    if not all((windows, total_strengths, slide_times, slide_fractions, development_seeds, confirmation_seeds)):
        raise ValueError("grids and seed lists must be nonempty")
    for window in windows:
        window_boundaries(window, steps)
    probe_steps = tuple(boundary_index(time, steps) for time in slide_times)
    arms = [Arm("guidance", window=w, total_strength=float(s)) for w in windows for s in total_strengths]
    arms += [Arm("slide", slide_time=float(t), slide_fraction=float(f)) for t in slide_times for f in slide_fractions]
    reference = Arm("guidance", window="single", total_strength=float(reference_strength))
    if reference not in arms:
        raise ValueError("the E3 reference (single window, reference strength) must be in the grid")
    if len({arm.arm_id for arm in arms}) != len(arms):
        raise ValueError("arm grid contains duplicate settings")

    teacher_record = json.loads(teacher_report.read_text())
    teacher_hash = file_sha256(teacher_checkpoint)
    if teacher_hash != teacher_record.get("checkpoint_sha256"):
        raise ValueError("teacher checkpoint hash does not match its training report")
    with np.load(development_targets, allow_pickle=False) as archive:
        all_targets, all_ids, split = archive["targets"], archive["sample_ids"], str(archive["split"])
    if split != "validation" or development_count > len(all_targets):
        raise ValueError("development partition must be validation rows 0 through count-1")
    targets = all_targets[:development_count].copy()
    sample_ids = all_ids[:development_count].copy()

    source = Path(__file__)
    config = {
        "format_version": 1,
        "git_commit": run_context.get("git_commit"),
        "git_dirty": run_context.get("git_dirty"),
        "spec_sha256": file_sha256(spec_path),
        "implementation_sha256": {
            name: file_sha256(source.with_name(f"{name}.py"))
            for name in ("headroom", "control", "guidance", "calibration", "teacher", "cli")
        },
        "teacher_checkpoint_sha256": teacher_hash,
        "teacher_report_sha256": file_sha256(teacher_report),
        "development_targets_sha256": file_sha256(development_targets),
        "development_slice": [0, development_count],
        "windows": {window: list(WINDOWS[window]) for window in windows},
        "total_strengths": list(total_strengths),
        "slide_times": list(slide_times),
        "slide_fractions": list(slide_fractions),
        "development_seeds": list(development_seeds),
        "confirmation_count": confirmation_count,
        "confirmation_target_seed": confirmation_target_seed,
        "confirmation_seeds": list(confirmation_seeds),
        "steps": steps,
        "batch_size": batch_size,
        "reference_arm_id": reference.arm_id,
        "minimum_validity": minimum_validity,
        "useful_csr": USEFUL_CSR,
    }
    unguided = Arm("unguided")
    all_ids_expected = {
        f"{phase}__{arm.arm_id}__seed-{seed}"
        for phase, seeds in (("development", development_seeds), ("confirmation", confirmation_seeds))
        for arm in [unguided, *arms]
        for seed in seeds
    }
    manifest_path = results_dir / "recovery.json"
    manifest = _manifest(manifest_path, config, all_ids_expected)
    _atomic_json(manifest, manifest_path)
    model, _ = load_teacher(teacher_checkpoint, device)

    def execute(phase: str, arm: Arm, seed: int, phase_targets: np.ndarray, phase_ids: np.ndarray,
                unguided_raw: np.ndarray | None) -> np.ndarray:
        unit_id = f"{phase}__{arm.arm_id}__seed-{seed}"
        if unit_id in manifest["completed"]:
            _log(unit_id, "reused")
            _, arrays = _read_unit(results_dir / manifest["completed"][unit_id]["path"])
            return arrays["raw_endpoint"]
        _log(unit_id, "started")
        unit_path = results_dir / "units" / f"{unit_id}.npz"
        try:
            result = _run_arm(model, device, arm, targets=phase_targets, steps=steps,
                              batch_size=batch_size, seed=seed, probe_steps=probe_steps)
            raw = _write_arm_unit(
                unit_path, phase=phase, arm=arm, seed=seed, result=result, unguided_raw=unguided_raw,
                targets=phase_targets, sample_ids=phase_ids,
                work=work_per_sample(arm, steps, len(probe_steps)),
            )
        except Exception as error:
            manifest["failures"].append({
                "unit_id": unit_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                "error_type": type(error).__name__, "message": str(error),
            })
            _atomic_json(manifest, manifest_path)
            _log(unit_id, "failed", error_type=type(error).__name__)
            raise
        _complete_unit(manifest, manifest_path, unit_id, unit_path)
        _log(unit_id, "completed", sha256=manifest["completed"][unit_id]["sha256"])
        return raw

    def units(phase: str, arm: Arm, seeds: tuple[int, ...]) -> list[str]:
        return [f"{phase}__{arm.arm_id}__seed-{seed}" for seed in seeds]

    def loaded(unit_ids: list[str]) -> list[dict[str, np.ndarray]]:
        return [_read_unit(results_dir / manifest["completed"][u]["path"])[1] for u in unit_ids]

    def summarize(phase: str, arm: Arm, seeds: tuple[int, ...]) -> dict[str, object]:
        unit_ids = units(phase, arm, seeds)
        return {
            "arm_id": arm.arm_id,
            "arm": asdict(arm),
            "group": arm.group,
            "work_per_sample": work_per_sample(arm, steps, len(probe_steps)),
            **_aggregate(unit_ids, manifest["completed"], results_dir),
            "distance_closed": distance_closed(loaded(unit_ids), loaded(units(phase, unguided, seeds))),
        }

    for seed in development_seeds:
        base = execute("development", unguided, seed, targets, sample_ids, None)
        for arm in arms:
            execute("development", arm, seed, targets, sample_ids, base)

    candidates = [summarize("development", arm, development_seeds) for arm in arms]
    groups = [*windows, "slide"]
    selections: dict[str, dict[str, object] | None] = {}
    annotated: list[dict[str, object]] = []
    for group in groups:
        chosen, marked = select_arm([c for c in candidates if c["group"] == group], minimum_validity=minimum_validity)
        selections[group] = None if chosen is None else chosen["arm_id"]
        annotated.extend(marked)
    development = {
        "unguided": _aggregate(units("development", unguided, development_seeds), manifest["completed"], results_dir),
        "candidates": annotated,
        "selections": selections,
    }
    bias = {"development": centroid_bias(loaded(units("development", unguided, development_seeds)), tuple(slide_times))}
    report: dict[str, object] = run_context | {
        "started_at": started.isoformat(),
        "status": "development_no_eligible_arm",
        "outcome": None,
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_sha256": teacher_hash,
        "development_targets": str(development_targets),
        "development_targets_sha256": config["development_targets_sha256"],
        "confirmation_targets": None,
        "confirmation_targets_sha256": None,
        "resolved_config": config,
        "reference_arm_id": reference.arm_id,
        "development": development,
        "centroid_bias": bias,
        "confirmation": None,
        "decision_rule": None,
        "recovery_manifest": str(manifest_path),
    }

    def finish() -> dict[str, object]:
        ended = datetime.now(timezone.utc)
        report.update({
            "ended_at": ended.isoformat(),
            "runtime_seconds": (ended - started).total_seconds(),
            "work_counts": _work_counts(sorted(manifest["completed"]), manifest["completed"], results_dir),
            "recovery_manifest_sha256": file_sha256(manifest_path),
        })
        cleaned = finite_or_none(report)
        _atomic_json(cleaned, report_path)
        _save_e4_figure(cleaned, figure_path)
        _atomic_text(render_e4_summary_markdown(cleaned), summary_path)
        return cleaned

    if all(value is None for value in selections.values()):
        return finish()

    selection_record = finite_or_none({
        "format_version": 1,
        "selections": selections,
        "development": development,
        "teacher_checkpoint_sha256": teacher_hash,
        "resolved_config": config,
        "git_commit": run_context.get("git_commit"),
        "git_dirty": run_context.get("git_dirty"),
    })
    selection_path = results_dir / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection_record:
            raise ValueError("frozen development selection does not match this run")
    else:
        _atomic_json(selection_record, selection_path)

    if not confirmation_targets.exists():
        target_generator(confirmation_targets, count=confirmation_count,
                         seed=confirmation_target_seed, prefix=CONFIRMATION_PREFIX)
    confirmation_values, confirmation_ids = _validate_target_archive(
        confirmation_targets, count=confirmation_count, seed=confirmation_target_seed, prefix=CONFIRMATION_PREFIX
    )
    confirmation_hash = file_sha256(confirmation_targets)
    saved_hash = manifest.get("confirmation_targets_sha256")
    if saved_hash is not None and saved_hash != confirmation_hash:
        raise ValueError("confirmation target hash does not match the recovery manifest")
    if saved_hash is None:
        manifest["confirmation_targets_sha256"] = confirmation_hash
        _atomic_json(manifest, manifest_path)

    by_id = {arm.arm_id: arm for arm in arms}
    confirmed = list(dict.fromkeys([reference.arm_id, *[a for a in selections.values() if a is not None]]))
    for seed in confirmation_seeds:
        base = execute("confirmation", unguided, seed, confirmation_values, confirmation_ids, None)
        for arm_id in confirmed:
            execute("confirmation", by_id[arm_id], seed, confirmation_values, confirmation_ids, base)

    confirmation_arms = {arm_id: summarize("confirmation", by_id[arm_id], confirmation_seeds) for arm_id in confirmed}
    for arm_id, item in confirmation_arms.items():
        item["paired_transitions_against_reference"] = _paired_transitions(
            units("confirmation", by_id[arm_id], confirmation_seeds),
            units("confirmation", reference, confirmation_seeds),
            manifest["completed"], results_dir,
        )
    decision = classify_outcome(confirmation_arms)
    bias["confirmation"] = centroid_bias(loaded(units("confirmation", unguided, confirmation_seeds)), tuple(slide_times))
    report.update({
        "status": decision["outcome"],
        "outcome": decision["outcome"],
        "confirmation_targets": str(confirmation_targets),
        "confirmation_targets_sha256": confirmation_hash,
        "selection_record": str(selection_path),
        "selection_record_sha256": file_sha256(selection_path),
        "confirmation": {
            "unguided": _aggregate(units("confirmation", unguided, confirmation_seeds), manifest["completed"], results_dir),
            "arms": confirmation_arms,
        },
        "decision_rule": decision,
    })
    return finish()


def _save_e4_figure(report: dict[str, object], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_confirmation = report.get("confirmation") is not None
    figure, axes = plt.subplots(1, 2 if has_confirmation else 1, figsize=(13 if has_confirmation else 7, 5))
    axes_array = np.atleast_1d(axes)
    development = axes_array[0]
    colors = {"single": "tab:blue", "short": "tab:orange", "long": "tab:green", "all": "tab:red", "slide": "tab:purple"}
    selected = set(v for v in report["development"]["selections"].values() if v)
    for group, color in colors.items():
        items = [c for c in report["development"]["candidates"] if c["group"] == group]
        if not items:
            continue
        development.scatter(
            [c["metrics"]["valid_image_rate"]["mean"] or 0.0 for c in items],
            [c["metrics"]["constraint_satisfaction_rate"]["mean"] or 0.0 for c in items],
            color=color, label=group, s=[130 if c["arm_id"] in selected else 40 for c in items],
            marker="o",
        )
    base = report["development"]["unguided"]["metrics"]
    development.scatter(base["valid_image_rate"]["mean"], base["constraint_satisfaction_rate"]["mean"],
                        color="black", marker="x", label="unguided")
    development.axvline(MINIMUM_VALIDITY, color="gray", linestyle=":", linewidth=1)
    development.axhline(USEFUL_CSR, color="gray", linestyle=":", linewidth=1)
    development.set(xlabel="Valid-image rate", ylabel="Constraint satisfaction rate", title="Development (large = selected)")
    development.legend(fontsize=8)
    development.grid(alpha=0.25)
    if has_confirmation:
        panel = axes_array[1]
        names = ["unguided", *report["confirmation"]["arms"]]
        rows = [report["confirmation"]["unguided"], *report["confirmation"]["arms"].values()]
        x = np.arange(len(names))
        for offset, metric, marker in ((-0.1, "constraint_satisfaction_rate", "o"), (0.1, "valid_image_rate", "s")):
            panel.errorbar(x + offset, [r["metrics"][metric]["mean"] or 0.0 for r in rows],
                           yerr=[r["metrics"][metric]["std"] or 0.0 for r in rows],
                           marker=marker, linestyle="none", label=metric.replace("_", " "))
        panel.axhline(USEFUL_CSR, color="gray", linestyle=":", linewidth=1)
        panel.set_xticks(x, names, rotation=30, ha="right", fontsize=7)
        panel.set(ylim=(0, 1), title="Fresh confirmation (mean ± std over seeds)")
        panel.legend(fontsize=8)
        panel.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.patch.set_facecolor("white")
    figure.tight_layout()
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def render_e4_summary_markdown(report: dict[str, object]) -> str:
    """Render the committed E4 result summary from a generated report."""
    lines = ["# E4: Teacher Control Headroom", "", f"Status: **{report['status']}**.", "", "## Development Selection", ""]
    for group, arm_id in report["development"]["selections"].items():
        lines.append(f"- `{group}`: {'no eligible setting' if arm_id is None else f'`{arm_id}`'}")
    lines.extend(["", "## Centroid Estimate Bias (H-C, development unguided)", "",
                  "| Time | Valid n | Mean distance | Slope |", "|---|---|---|---|"])
    for row in report["centroid_bias"]["development"]:
        lines.append(f"| {row['time']:g} | {row['count']} | {_format(row['mean_distance'])} | {_format(row['slope'])} |")
    if report.get("confirmation") is None:
        lines.extend(["", "No group had an eligible setting. Confirmation targets were not created or loaded."])
    else:
        lines.extend(["", "## Confirmation", "",
                      "| Arm | CSR | Validity | Distance closed | Backward/sample |", "|---|---|---|---|---|"])
        unguided = report["confirmation"]["unguided"]["metrics"]
        lines.append(f"| unguided | {_format(unguided['constraint_satisfaction_rate']['mean'])} | "
                     f"{_format(unguided['valid_image_rate']['mean'])} | — | 0 |")
        for arm_id, item in report["confirmation"]["arms"].items():
            metrics = item["metrics"]
            lines.append(
                f"| `{arm_id}` | {_format(metrics['constraint_satisfaction_rate']['mean'])} ± "
                f"{_format(metrics['constraint_satisfaction_rate']['std'])} | "
                f"{_format(metrics['valid_image_rate']['mean'])} ± {_format(metrics['valid_image_rate']['std'])} | "
                f"{_format(item['distance_closed']['fraction'])} | {item['work_per_sample']['backward']} |"
            )
        decision = report["decision_rule"]
        lines.extend(["", f"Outcome: **{decision['outcome']}** (useful control: CSR >= "
                      f"{decision['useful_csr']:g} and validity >= {decision['minimum_validity']:g}).",
                      f"Smallest passing hidden window: {decision['smallest_hidden_window'] or 'none'}; "
                      f"slide viable: {decision['slide_viable']}; full guidance viable: {decision['full_guidance_viable']}."])
    lines.extend(["", "E4 measures teacher control only. It does not reopen E1/E2 or unlock approximate-state work.", ""])
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_headroom -v`
Expected: all PASS. The tiny runs use 50 steps on an 8-channel CPU model with 2 samples, so expect under a minute in total.

- [ ] **Step 5: Commit**

```bash
git add src/guidance_benchmark/headroom.py tests/test_headroom.py
git commit -m "exp(e4): implement resumable headroom protocol and reports"
```

---

### Task 5: CLI entry points and SCC script

**Files:**
- Modify: `src/guidance_benchmark/cli.py`: add handlers after `_summarize_e3`, and parsers after the `summarize-e3` parser.
- Create: `scripts/run_e4_scc.sh`
- Test: `tests/test_headroom.py` (extend)

**Interfaces:**
- Consumes: `run_headroom`, `render_e4_summary_markdown` (Task 4); `_run_context`, `select_device`.
- Produces: the CLI commands `gr-benchmark run-e4-headroom` and `gr-benchmark summarize-e4`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_headroom.py`:

```python
from guidance_benchmark.cli import main


class CliTests(unittest.TestCase):
    def test_cli_runs_and_summary_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = tiny_teacher(root)
            runtime_summary = root / "runtime-summary.md"
            main([
                "run-e4-headroom",
                "--teacher-checkpoint", str(fixture["checkpoint"]),
                "--teacher-report", str(fixture["teacher_report"]),
                "--development-targets", str(fixture["data"] / "validation_targets.npz"),
                "--confirmation-targets", str(root / "confirmation.npz"),
                "--results-dir", str(root / "results"),
                "--report", str(root / "report.json"),
                "--figure", str(root / "figure.png"),
                "--summary", str(runtime_summary),
                "--spec", str(fixture["spec"]),
                "--windows", "single", "all",
                "--total-strengths", "1",
                "--slide-times", "0.3",
                "--slide-fractions", "1",
                "--development-count", "2",
                "--development-seeds", "3",
                "--confirmation-count", "2",
                "--confirmation-seeds", "5",
                "--batch-size", "2",
                "--reference-strength", "1",
                "--device", "cpu",
            ])
            generated = root / "generated.md"
            main(["summarize-e4", "--report", str(root / "report.json"), "--output", str(generated)])
            self.assertEqual(generated.read_text(), runtime_summary.read_text())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_headroom.CliTests -v`
Expected: FAIL with `argparse` error `invalid choice: 'run-e4-headroom'` (`SystemExit: 2`)

- [ ] **Step 3: Implement the CLI**

Add the handlers after `_summarize_e3` in `cli.py`:

```python
def _run_e4_headroom(args: argparse.Namespace) -> None:
    from .headroom import run_headroom
    from .teacher import select_device

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = select_device(args.device)
    report = run_headroom(
        teacher_checkpoint=args.teacher_checkpoint,
        teacher_report=args.teacher_report,
        development_targets=args.development_targets,
        confirmation_targets=args.confirmation_targets,
        results_dir=args.results_dir,
        report_path=args.report,
        figure_path=args.figure,
        summary_path=args.summary,
        spec_path=args.spec,
        run_context=_run_context(device),
        device=device,
        windows=tuple(args.windows),
        total_strengths=tuple(args.total_strengths),
        slide_times=tuple(args.slide_times),
        slide_fractions=tuple(args.slide_fractions),
        development_count=args.development_count,
        development_seeds=tuple(args.development_seeds),
        confirmation_count=args.confirmation_count,
        confirmation_target_seed=args.confirmation_target_seed,
        confirmation_seeds=tuple(args.confirmation_seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        reference_strength=args.reference_strength,
    )
    print(f"E4 status={report['status']}")


def _summarize_e4(args: argparse.Namespace) -> None:
    from .headroom import render_e4_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_e4_summary_markdown(report))
```

Add the parsers after the `summarize-e3` parser block, before `return parser`:

```python
    headroom = commands.add_parser("run-e4-headroom", help="run or resume the registered E4 teacher control-headroom study")
    headroom.add_argument("--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt"))
    headroom.add_argument("--teacher-report", type=Path, default=Path("reports/e1-teacher-training.json"))
    headroom.add_argument("--development-targets", type=Path, default=Path("data/benchmark/validation_targets.npz"))
    headroom.add_argument("--confirmation-targets", type=Path, default=Path("data/benchmark/e4_confirmation_targets.npz"))
    headroom.add_argument("--results-dir", type=Path, default=Path("results/E4-teacher-control-headroom"))
    headroom.add_argument("--report", type=Path, default=Path("reports/e4-teacher-control-headroom.json"))
    headroom.add_argument("--figure", type=Path, default=Path("reports/e4-teacher-control-headroom.png"))
    headroom.add_argument("--summary", type=Path, default=Path("reports/e4-teacher-control-headroom-summary.md"))
    headroom.add_argument("--spec", type=Path, default=Path("experiments/E4-teacher-control-headroom/spec.md"))
    headroom.add_argument("--windows", nargs="+", default=["single", "short", "long", "all"])
    headroom.add_argument("--total-strengths", type=float, nargs="+", default=[100, 200, 400, 800, 1600])
    headroom.add_argument("--slide-times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    headroom.add_argument("--slide-fractions", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    headroom.add_argument("--development-count", type=int, default=200)
    headroom.add_argument("--development-seeds", type=int, nargs="+", default=[103, 107, 109])
    headroom.add_argument("--confirmation-count", type=int, default=1000)
    headroom.add_argument("--confirmation-target-seed", type=int, default=8808)
    headroom.add_argument("--confirmation-seeds", type=int, nargs="+", default=[71, 73, 79])
    headroom.add_argument("--steps", type=int, default=50)
    headroom.add_argument("--batch-size", type=int, default=128)
    headroom.add_argument("--reference-strength", type=float, default=100.0)
    headroom.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    headroom.set_defaults(handler=_run_e4_headroom)

    summarize_e4 = commands.add_parser("summarize-e4", help="render the committed E4 summary")
    summarize_e4.add_argument("--report", type=Path, default=Path("reports/e4-teacher-control-headroom.json"))
    summarize_e4.add_argument("--output", type=Path, default=Path("experiments/E4-teacher-control-headroom/summary.md"))
    summarize_e4.set_defaults(handler=_summarize_e4)
```

- [ ] **Step 4: Create `scripts/run_e4_scc.sh`**

```bash
#!/bin/bash -l
#$ -N grmd-e4
#$ -cwd
#$ -o runs
#$ -j y
#$ -l h_rt=01:00:00
#$ -l gpus=1
#$ -l gpu_memory=16G
#$ -l mem_per_core=8G
#$ -pe omp 4
#$ -m bea
#$ -M dbeeby@bu.edu

set -euo pipefail

: "${GRMD_REPO:?submit with qsub -v GRMD_REPO=/absolute/path/to/repository}"

cd "$GRMD_REPO"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib" gr-benchmark run-e4-headroom \
  --teacher-checkpoint artifacts/e1-teacher.pt \
  --teacher-report reports/e1-teacher-training.json \
  --development-targets data/benchmark/validation_targets.npz \
  --confirmation-targets data/benchmark/e4_confirmation_targets.npz \
  --results-dir results/E4-teacher-control-headroom \
  --report reports/e4-teacher-control-headroom.json \
  --figure reports/e4-teacher-control-headroom.png \
  --summary reports/e4-teacher-control-headroom-summary.md \
  --spec experiments/E4-teacher-control-headroom/spec.md \
  --windows single short long all \
  --total-strengths 100 200 400 800 1600 \
  --slide-times 0.1 0.2 0.3 0.5 \
  --slide-fractions 0.5 0.75 1.0 \
  --development-count 200 \
  --development-seeds 103 107 109 \
  --confirmation-count 1000 \
  --confirmation-target-seed 8808 \
  --confirmation-seeds 71 73 79 \
  --steps 50 \
  --batch-size 128 \
  --reference-strength 100 \
  --device cuda
```

- [ ] **Step 5: Verify and commit**

Run: `.venv/bin/python -m unittest tests.test_headroom.CliTests -v && bash -n scripts/run_e4_scc.sh`
Expected: PASS, and no syntax error output.

```bash
chmod +x scripts/run_e4_scc.sh
git add src/guidance_benchmark/cli.py scripts/run_e4_scc.sh tests/test_headroom.py
git commit -m "exp(e4): add headroom CLI and SCC job script"
```

---

### Task 6: Full verification and pre-submission handoff

**Files:**
- Modify: `UPDATES.md` (new top entry), `JOB_LOG.md` (new top entry at submission), `experiments/E4-teacher-control-headroom/spec.md` (status line only)

- [ ] **Step 1: Run the full supported suite and static checks**

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q src tests
bash -n scripts/run_e4_scc.sh
git diff --check main...HEAD
```

Expected: every test passes (the 37 existing tests plus the new ones); the other commands print nothing. Record the exact test count in `UPDATES.md`.

- [ ] **Step 2: Update the spec status and `UPDATES.md`**

Change the spec's status line to "Pre-run specification; implementation is complete and formal execution is pending." Add a top `UPDATES.md` entry that records:

- the implementation commits;
- the verification output;
- the reused E3 helpers;
- that `calibration.py` and `teacher.py` were not modified;
- the next step: the user submits `qsub -v GRMD_REPO=<repo path> scripts/run_e4_scc.sh` from an SCC login node.

```bash
git add UPDATES.md experiments/E4-teacher-control-headroom/spec.md
git commit -m "docs: record E4 implementation and verification"
```

- [ ] **Step 3: Hand off for submission (the user runs this, not the agent)**

The user submits the job, ideally with `-h` so it is held until it is logged. They report the job ID. Then add a `JOB_LOG.md` entry with the submission details, commit it as `docs: register E4 SCC headroom job`, and have the user release the hold. After the job ends, record results and generate the committed summary with `gr-benchmark summarize-e4`. Then update `UPDATES.md` with the outcome and the next step that the spec's decision rule dictates, and merge.
