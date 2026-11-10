"""STUDY1 prompt+box rows: 813 COCO val2017 pairs never used elsewhere in the project."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
from guidance_benchmark.pixart.annotations import POLICY, records

SOURCE = Path("data/coco2017-annotations")
# Positions in the project's shuffled eligible list (seed 20261017).
UNUSED_POOL = range(1024, 1216)  # inside the 1,280-row pool, never assigned
BEYOND_POOL_START = 1280  # eligible rows never put in the pool
CLOSED = dict(e10_development=range(0, 256), confirmation=range(256, 512), train=range(512, 1024), development=range(1216, 1280))


def eligible(source: Path = SOURCE) -> list[dict[str, Any]]:
    """The project's eligibility rule, unchanged; all eligible rows in shuffled order."""
    load = lambda name: json.loads((source / name).read_text())
    instances = load("instances_val2017.json")
    captions_train, captions_val = load("captions_train2017.json"), load("captions_val2017.json")
    try:  # records() reports the eligible count when asked for too many rows
        records(captions_train, captions_val, instances, policy=dict(POLICY, selection_count=10**7, confirmation_count=1))
        raise ValueError("unexpected: more than 10**7 eligible rows")
    except ValueError as exc:
        if "found" not in str(exc):
            raise
        total = int(str(exc).rsplit(" ", 1)[-1])
    group = records(captions_train, captions_val, instances, policy=dict(POLICY, selection_count=total - 1, confirmation_count=1))
    return group["selection"] + group["confirmation"]


def study_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unused pool rows plus everything beyond the pool; closed ranges are asserted absent."""
    picked = [rows[i] for i in UNUSED_POOL] + rows[BEYOND_POOL_START:]
    closed = {rows[i]["image_id"] for r in CLOSED.values() for i in r}
    if any(r["image_id"] in closed for r in picked) or len({r["image_id"] for r in picked}) != len(picked):
        raise ValueError("study rows overlap closed or duplicate rows")
    return picked


def check_confirmation(rows: list[dict[str, Any]], confirmation_file: Path = Path("data/coco2017-prompts/confirmation.jsonl")) -> int:
    """The project's closed confirmation file must not appear in the study rows."""
    if not confirmation_file.exists():
        return 0
    closed = {json.loads(line)["image_id"] for line in confirmation_file.read_text().splitlines()}
    if closed & {r["image_id"] for r in rows}:
        raise ValueError("confirmation prompts leaked into study rows")
    return len(closed)


def noise_seed(row: dict[str, Any], stream: str = "main") -> int:
    value = f"STUDY1|{stream}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def normalized_box(row: dict[str, Any], size: float = 512.0) -> list[float]:
    box = [float(v) / size for v in row["box_xyxy_512"]]
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("box outside the image")
    return box
