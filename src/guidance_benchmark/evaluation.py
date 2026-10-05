"""Independent NumPy evaluator for positioned-disk predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import pi, sqrt

import numpy as np

THRESHOLD = 0.5
POSITION_TOLERANCE = 0.05


@dataclass(frozen=True)
class DiskInspection:
    valid: bool
    center_x: float | None
    center_y: float | None
    radius: float | None
    main_component_fraction: float
    disk_iou: float


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    visited = np.zeros_like(mask, dtype=bool)
    components: list[list[tuple[int, int]]] = []
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if visited[y, x]:
            continue
        visited[y, x] = True
        stack = [(int(y), int(x))]
        component: list[tuple[int, int]] = []
        while stack:
            cy, cx = stack.pop()
            component.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        components.append(component)
    return components


def inspect_disk(image: np.ndarray) -> DiskInspection:
    """Measure validity and geometry without using the differentiable guidance rule."""
    image = np.asarray(image)
    if image.shape != (32, 32) or not np.isfinite(image).all():
        return DiskInspection(False, None, None, None, 0.0, 0.0)
    mask = image >= THRESHOLD
    foreground = int(mask.sum())
    if foreground == 0:
        return DiskInspection(False, None, None, None, 0.0, 0.0)

    components = _components(mask)
    main = max(components, key=len)
    main_mask = np.zeros_like(mask)
    ys, xs = np.array(main).T
    main_mask[ys, xs] = True
    area = len(main)
    center_x_pixels = float(xs.mean())
    center_y_pixels = float(ys.mean())
    radius = sqrt(area / pi)

    grid_y, grid_x = np.ogrid[:32, :32]
    fitted = (grid_x - center_x_pixels) ** 2 + (grid_y - center_y_pixels) ** 2 <= radius**2
    union = int(np.logical_or(main_mask, fitted).sum())
    disk_iou = float(np.logical_and(main_mask, fitted).sum() / union)
    main_fraction = area / foreground
    valid = main_fraction >= 0.95 and 2.5 <= radius <= 5.5 and disk_iou >= 0.85
    return DiskInspection(
        valid,
        center_x_pixels / 31.0,
        center_y_pixels / 31.0,
        radius,
        main_fraction,
        disk_iou,
    )


def _wilson_interval(successes: int, count: int, z: float = 1.959963984540054) -> list[float]:
    if count == 0:
        return [0.0, 0.0]
    proportion = successes / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    margin = z * sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return [center - margin, center + margin]


def evaluate_predictions(
    images: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
) -> dict[str, object]:
    """Evaluate prediction validity and target-position satisfaction."""
    images = np.asarray(images)
    targets = np.asarray(targets)
    sample_ids = np.asarray(sample_ids)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError("images must have shape (N, 32, 32)")
    if targets.shape != (len(images), 2) or sample_ids.shape != (len(images),):
        raise ValueError("targets and sample_ids must match the number of images")
    if not np.isfinite(targets).all():
        raise ValueError("targets must be finite")

    inspections = [inspect_disk(image) for image in images]
    errors: list[float] = []
    successes = 0
    for inspection, target in zip(inspections, targets):
        if not inspection.valid:
            continue
        error = float(np.hypot(inspection.center_x - target[0], inspection.center_y - target[1]))
        errors.append(error)
        successes += error <= POSITION_TOLERANCE

    valid_count = len(errors)
    disk_ious = [item.disk_iou for item in inspections if item.valid]
    radii = [item.radius for item in inspections if item.valid]
    grouped_variances: list[float] = []
    for target in np.unique(targets, axis=0):
        group = images[np.all(targets == target, axis=1)]
        if len(group) > 1:
            grouped_variances.append(float(np.var(group, axis=0).mean()))

    count = len(images)
    return {
        "count": count,
        "success_count": successes,
        "constraint_satisfaction_rate": successes / count if count else 0.0,
        "constraint_satisfaction_wilson_95": _wilson_interval(successes, count),
        "valid_count": valid_count,
        "valid_image_rate": valid_count / count if count else 0.0,
        "position_error_valid_mean": float(np.mean(errors)) if errors else None,
        "position_error_valid_median": float(np.median(errors)) if errors else None,
        "disk_iou_valid_mean": float(np.mean(disk_ious)) if disk_ious else None,
        "radius_valid_mean": float(np.mean(radii)) if radii else None,
        "radius_valid_std": float(np.std(radii)) if radii else None,
        "within_target_pixel_variance_mean": float(np.mean(grouped_variances)) if grouped_variances else None,
        "thresholds": {
            "binary": THRESHOLD,
            "position_tolerance": POSITION_TOLERANCE,
            "main_component_fraction_min": 0.95,
            "radius_pixels": [2.5, 5.5],
            "disk_iou_min": 0.85,
        },
        "samples": [asdict(item) | {"sample_id": str(sample_id)} for item, sample_id in zip(inspections, sample_ids)],
    }


def summarize_samples(images: np.ndarray) -> dict[str, object]:
    """Summarize unconditional sample validity and position coverage."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError("images must have shape (N, 32, 32)")
    inspections = [inspect_disk(image) for image in images]
    valid = [item for item in inspections if item.valid]
    centers = np.array([[item.center_x, item.center_y] for item in valid], dtype=np.float64)
    occupied: set[tuple[int, int]] = set()
    if len(centers):
        bins = np.floor((centers - 0.25) / 0.1).astype(int)
        occupied = {tuple(index) for index in bins if np.all((0 <= index) & (index < 5))}
    return {
        "count": len(images),
        "valid_count": len(valid),
        "valid_image_rate": len(valid) / len(images) if len(images) else 0.0,
        "center_mean": centers.mean(axis=0).tolist() if len(centers) else None,
        "center_std": centers.std(axis=0).tolist() if len(centers) else None,
        "center_min": centers.min(axis=0).tolist() if len(centers) else None,
        "center_max": centers.max(axis=0).tolist() if len(centers) else None,
        "supported_grid_coverage_5x5": len(occupied) / 25,
        "disk_iou_valid_mean": float(np.mean([item.disk_iou for item in valid])) if valid else None,
        "radius_valid_mean": float(np.mean([item.radius for item in valid])) if valid else None,
    }
