"""Shared plotting primitives, moved without numerical changes."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def _save_grid(
    images: np.ndarray,
    output: Path,
    titles: list[str] | None = None,
    points: np.ndarray | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = min(4, len(images))
    rows = (len(images) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(2 * columns, 2 * rows)
    )
    for index, (axis, image) in enumerate(zip(axes.flat, images)):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        if titles:
            axis.set_title(titles[index])
        if points is not None:
            axis.scatter(
                points[index, 0] * 31,
                points[index, 1] * 31,
                marker="x",
                color="red",
                s=35,
            )
        axis.axis("off")
    for axis in axes.flat[len(images) :]:
        axis.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
