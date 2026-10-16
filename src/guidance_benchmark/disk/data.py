"""Synthetic positioned-disk dataset generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

IMAGE_SIZE = 32
SUPERSAMPLE = 4
DEFAULT_SIZES = {"train": 10_000, "validation": 1_000, "test": 2_000}
SPLIT_SEEDS = {"train": 1101, "validation": 2202, "test": 3303}
TARGET_SEEDS = {"validation": 4404, "test": 5505}


def render_disk(
    center_x: float,
    center_y: float,
    radius: float,
    *,
    size: int = IMAGE_SIZE,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Render an antialiased white disk on black as float32 in [0, 1]."""
    high_size = size * supersample
    y, x = np.ogrid[:high_size, :high_size]
    cx = center_x * (high_size - 1)
    cy = center_y * (high_size - 1)
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= (radius * supersample) ** 2
    return (
        mask.reshape(size, supersample, size, supersample)
        .mean((1, 3))
        .astype(np.float32)
    )


def generate_split(name: str, count: int, seed: int) -> dict[str, np.ndarray]:
    """Generate one deterministic dataset split."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.25, 0.75, size=(count, 2)).astype(np.float32)
    radii = rng.uniform(3.0, 5.0, size=count).astype(np.float32)
    images = np.stack(
        [
            render_disk(float(cx), float(cy), float(radius))
            for (cx, cy), radius in zip(centers, radii)
        ],
        dtype=np.float32,
    )
    sample_ids = np.array([f"{name}-{index:06d}" for index in range(count)])
    return {
        "images": images,
        "centers": centers,
        "radii": radii,
        "sample_ids": sample_ids,
        "split": np.array(name),
        "seed": np.array(seed, dtype=np.int64),
    }


def _image_hashes(images: np.ndarray) -> set[str]:
    return {hashlib.sha256(image.tobytes()).hexdigest() for image in images}


def save_target_archive(path: Path, *, count: int, seed: int, prefix: str) -> None:
    """Write a deterministic standalone target archive with stable IDs."""
    if count < 1 or not prefix:
        raise ValueError("count must be positive and prefix must be nonempty")
    rng = np.random.default_rng(seed)
    targets = rng.uniform(0.25, 0.75, size=(count, 2)).astype(np.float32)
    sample_ids = np.array([f"{prefix}-{index:06d}" for index in range(count)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        targets=targets,
        sample_ids=sample_ids,
        split=np.array(prefix),
        seed=np.array(seed, dtype=np.int64),
    )


def save_benchmark(
    output_dir: Path,
    *,
    sizes: dict[str, int] | None = None,
) -> None:
    """Write the three dataset splits and independent validation/test targets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = DEFAULT_SIZES if sizes is None else sizes
    splits: dict[str, dict[str, np.ndarray]] = {}
    seen_hashes: set[str] = set()

    for name in ("train", "validation", "test"):
        split = generate_split(name, sizes[name], SPLIT_SEEDS[name])
        hashes = _image_hashes(split["images"])
        if seen_hashes.intersection(hashes):
            raise RuntimeError("Rendered image overlap detected between dataset splits")
        seen_hashes.update(hashes)
        splits[name] = split
        np.savez_compressed(output_dir / f"{name}.npz", **split)

    for name, seed in TARGET_SEEDS.items():
        rng = np.random.default_rng(seed)
        targets = rng.uniform(0.25, 0.75, size=(sizes[name], 2)).astype(np.float32)
        np.savez_compressed(
            output_dir / f"{name}_targets.npz",
            targets=targets,
            sample_ids=splits[name]["sample_ids"],
            split=np.array(name),
            seed=np.array(seed, dtype=np.int64),
        )

    manifest = {
        "format_version": 1,
        "image_size": IMAGE_SIZE,
        "supersample": SUPERSAMPLE,
        "center_range": [0.25, 0.75],
        "radius_range_pixels": [3.0, 5.0],
        "sizes": sizes,
        "split_seeds": SPLIT_SEEDS,
        "target_seeds": TARGET_SEEDS,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
