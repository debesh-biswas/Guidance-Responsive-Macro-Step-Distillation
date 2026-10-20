"""Fresh ordered annotation partitions; all original 512 prompt IDs are excluded."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from guidance_benchmark.core.io import _atomic_json, _atomic_text
from guidance_benchmark.pixart.annotations import POLICY, digest, records
from guidance_benchmark.pixart.layout.protocol import validate_row


def partitions(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    if len(rows) < 1216 or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("need 1216 distinct eligible image rows")
    return dict(
        train=rows[512:1024], development=rows[1024:1088], confirmation=rows[1088:1216]
    )


def prepare(source: Path, output: Path) -> dict[str, Any]:
    frozen = json.loads(
        Path("experiments/M2-pixart-gad-setup/prompt-manifest.json").read_text()
    )
    hashes = {name: digest(source / name) for name in frozen["source_sha256"]}
    if hashes != frozen["source_sha256"]:
        raise ValueError("original annotation source hashes changed")
    names = (
        "captions_train2017.json",
        "captions_val2017.json",
        "instances_val2017.json",
    )
    groups = records(
        *(json.loads((source / name).read_text()) for name in names),
        policy=dict(POLICY, selection_count=1088, confirmation_count=128),
    )
    eligible = groups["selection"] + groups["confirmation"]
    split = partitions(eligible)
    blobs = {
        name: "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        for name, rows in split.items()
    }
    import hashlib

    manifest = dict(
        protocol="E11",
        source_sha256=hashes,
        exclusion_ids=[r["image_id"] for r in eligible[:512]],
        output_sha256={
            name: hashlib.sha256(blob.encode()).hexdigest()
            for name, blob in blobs.items()
        },
        counts={name: len(rows) for name, rows in split.items()},
        policy=dict(POLICY, excluded_prefix=512),
        license="CC BY4.0 annotations; no images",
    )
    if (output / "manifest.json").exists() and json.loads(
        (output / "manifest.json").read_text()
    ) != manifest:
        raise ValueError("fresh partition manifest mismatch; use new output")
    for name, blob in blobs.items():
        path = output / (name + ".jsonl")
        if path.exists() and path.read_text() != blob:
            raise ValueError("partition changed")
        _atomic_text(blob, path)
    _atomic_json(manifest, output / "manifest.json")
    return manifest


def load(data: Path, phase: str, approved: bool = False) -> list[dict[str, Any]]:
    if phase not in ("train", "development", "confirmation"):
        raise ValueError("unregistered phase")
    if phase == "confirmation" and not approved:
        raise PermissionError(
            "passing selection and explicit confirmation approval required"
        )
    manifest = json.loads((data / "manifest.json").read_text())
    path = data / (phase + ".jsonl")
    if (
        manifest["protocol"] != "E11"
        or digest(path) != manifest["output_sha256"][phase]
    ):
        raise ValueError("fresh partition integrity mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = dict(train=512, development=64, confirmation=128)[phase]
    if len(rows) != expected or len({r["image_id"] for r in rows}) != expected:
        raise ValueError("partition count/duplicates mismatch")
    if {r["image_id"] for r in rows} & set(manifest["exclusion_ids"]):
        raise ValueError("old M2/E10 prompt leakage")
    for row in rows:
        validate_row(row)
    return rows
