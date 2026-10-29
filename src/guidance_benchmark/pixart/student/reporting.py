"""Finite FP64 roundtrip checks for derived reports, never artifact checksums."""

from __future__ import annotations
import math
from typing import Any

ABS_TOLERANCE = 1e-12
REL_TOLERANCE = 1e-12


def assert_report_equivalent(
    saved: Any, recomputed: Any, label: str = "report"
) -> list[dict[str, Any]]:
    """Check JSON structure exactly and audit only harmless finite float roundoff.

    Callers must authenticate source/unit checksums separately,then retain the
    canonical saved report. This tolerance does not apply to scientific gates.
    """
    differences: list[dict[str, Any]] = []

    def compare(a: Any, b: Any, path: str) -> None:
        def fail() -> None:
            raise ValueError(
                label + " report/unit integrity changed at " + (path or "/")
            )

        if type(a) is not type(b):
            fail()
        if isinstance(a, dict):
            if a.keys() != b.keys():
                fail()
            for name in a:
                compare(a[name], b[name], path + "/" + name)
        elif isinstance(a, list):
            if len(a) != len(b):
                fail()
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path + "/" + str(index))
        elif isinstance(a, float):
            if not math.isfinite(a) or not math.isfinite(b):
                fail()
            if a != b:
                if not math.isclose(a, b, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE):
                    fail()
                differences.append(
                    dict(
                        path=path, saved=a, recomputed=b, absolute_difference=abs(a - b)
                    )
                )
        elif a != b:
            fail()

    compare(saved, recomputed, "")
    return differences
