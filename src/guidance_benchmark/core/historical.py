"""Explicit boundary between current development and immutable historical runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def reject_closed_run(tag: str) -> None:
    raise ValueError(
        f"Closed historical protocol: relocated sources cannot execute/resume its frozen run. "
        f"Use git checkout {tag} and the original scripts/ path; see docs/REPRODUCING.md."
    )


def verify_historical_pins(manifest: Path) -> None:
    """Check original Git blobs, never substitute historical bytes in a live resume."""
    for path, expected in json.loads(manifest.read_text()).items():
        payload = subprocess.run(
            ["git", "show", f"repo/pre-layout:{path}"],
            check=True,
            capture_output=True,
        ).stdout
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Historical pinned source mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    args = parser.parse_args()
    reject_closed_run(args.tag)


if __name__ == "__main__":
    main()
