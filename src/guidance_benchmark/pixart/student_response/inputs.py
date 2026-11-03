"""Annotation-only fresh split and authenticated relocated E12 final checkpoint."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.core.relocation import RootMapping, resolve_reference
from guidance_benchmark.pixart.annotations import records, POLICY, digest
from guidance_benchmark.pixart.student_response.core import partition

UNIT = Path("experiments/E13-student-response-pilot")


def load(path: Path, expected: str | None = None) -> Any:
    if expected is not None and digest(path) != expected:
        raise ValueError("input integrity mismatch: " + str(path))
    return json.loads(path.read_text())


def prepare_rows(output: Path) -> dict[str, Any]:
    frozen = load(Path("experiments/M2-pixart-gad-setup/prompt-manifest.json"))
    source = Path("data/coco2017-annotations")
    hashes = {name: digest(source / name) for name in frozen["source_sha256"]}
    if hashes != frozen["source_sha256"]:
        raise ValueError("annotation source hashes differ")
    names = (
        "captions_train2017.json",
        "captions_val2017.json",
        "instances_val2017.json",
    )
    group = records(
        *(load(source / name) for name in names),
        policy=dict(POLICY, selection_count=1280, confirmation_count=1),
    )
    split = partition(group["selection"])
    import hashlib

    blobs = {
        name: "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        for name, rows in split.items()
    }
    old = load(Path("experiments/E11-pixart-window-response/prompt-manifest.json"))
    if (
        hashlib.sha256(blobs["train"].encode()).hexdigest()
        != old["output_sha256"]["train"]
    ):
        raise ValueError("E11 training order reconstruction mismatch")
    manifest = dict(
        source_sha256=hashes,
        output_sha256={
            name: hashlib.sha256(blob.encode()).hexdigest()
            for name, blob in blobs.items()
        },
        counts={name: len(rows) for name, rows in split.items()},
        excluded_prefix=1216,
        license="COCO annotation CC BY4.0; no image archive",
        pilot_ids={
            name: [r["image_id"] for r in rows[: 8 if name == "train" else 4]]
            for name, rows in split.items()
        },
    )
    if manifest != load(UNIT / "prompt-manifest.json"):
        raise ValueError("frozen E13 prompt manifest mismatch before model access")
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        p = output / (name + ".jsonl")
        if p.exists() and p.read_text() != blob:
            raise ValueError("saved pilot split mismatch")
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_text(blob)
            tmp.replace(p)
    p = output / "manifest.json"
    if p.exists() and load(p) != manifest:
        raise ValueError("pilot data manifest changed")
    _atomic_json(manifest, p)
    return dict(
        manifest=manifest,
        train=split["train"][:8],
        development=split["development"][:4],
    )


def checkpoint(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    public = load(
        Path("experiments/E12-pixart-student-baselines/final-report/manifest.json")
    )
    mapping = [
        RootMapping(Path(public["full_runtime_manifest"]).parents[1], root.resolve())
    ]
    manifest = load(
        resolve_reference(public["full_runtime_manifest"], mapping),
        public["full_runtime_manifest_sha256"],
    )
    anchors = manifest["input_hashes"]
    prepared = load(root / "prepared.json", anchors["prepared.json"])
    for suffix in ("resolved.json", "latest.json", "outcome.json"):
        name = "training/9601/tdm/" + suffix
        load(root / name, anchors[name])
    from guidance_benchmark.pixart.student.evaluate import final_checkpoint

    state, pointer = final_checkpoint(root, prepared, "tdm", 9601, metadata_only=True)
    record = load(root / "training/9601/tdm/latest.json")
    return state, dict(
        prepared=prepared,
        pointer_sha256=pointer,
        checkpoint_sha256=record["sha256"],
        source_manifest_sha256=public["full_runtime_manifest_sha256"],
    )


def source_hashes() -> dict[str, str]:
    paths = [
        *Path("src/guidance_benchmark/pixart").rglob("*.py"),
        *Path("src/guidance_benchmark/core").glob("*.py"),
        UNIT / "spec.md",
        UNIT / "config.json",
        UNIT / "prompt-manifest.json",
        UNIT / "replacement-proposal.json",
        UNIT / "accounting-8406162.json",
        Path("scripts/active/run_e13_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
    ]
    return {str(p): digest(p) for p in sorted(paths)}
