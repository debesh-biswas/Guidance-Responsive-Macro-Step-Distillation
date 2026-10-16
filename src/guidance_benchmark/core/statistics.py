"""Shared statistics primitives, moved without numerical changes."""

from __future__ import annotations

from math import sqrt


def _wilson_interval(
    successes: int, count: int, z: float = 1.959963984540054
) -> list[float]:
    if count == 0:
        return [0.0, 0.0]
    proportion = successes / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    margin = (
        z
        * sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count))
        / denominator
    )
    return [center - margin, center + margin]
