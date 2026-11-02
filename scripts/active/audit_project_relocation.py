"""Repair generated runtime paths and audit saved artifacts without model calls."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from guidance_benchmark.core.relocation import (
    RootMapping,
    apply_repairs,
    atomic_bytes,
    plan_repairs,
    resolve_reference,
    verify_reference,
)


def saved_references(root: Path, mappings: list[RootMapping]) -> dict[str, str]:
    """Read small, existing provenance JSONs; never datasets or checkpoint tensors."""
    references: dict[str, str] = {}
    a8_package = root / "analysis/A8-e11-placement-reassessment"
    anchor = json.loads((a8_package / "manifest.json").read_text())
    for name in ("source_inventory", "source_report", "full_runtime_manifest"):
        references[str(root / anchor[name])] = anchor[name + "_sha256"]
    references.update(
        {
            str(a8_package / name): expected
            for name, expected in anchor["package_files"].items()
        }
    )
    a8 = root / "results/A8-e11-placement-reassessment/final/inventory.json"
    if a8.is_file():
        value = json.loads(a8.read_text())
        references.update(value["sources"])
        references.update(value["model_files"])
        fp = (
            root
            / "results/E11-pixart-window-response-policy-fix/images/fingerprint.json"
        )
        assets = json.loads(fp.read_text())["assets"]
        for role, hashes in assets["model_sha256"].items():
            for name, expected in hashes.items():
                references[str(Path(assets["models"][role]) / name)] = expected
        references[assets["inception"]] = assets["inception_sha256"]
    package = root / "experiments/E12-pixart-student-baselines/final-report"
    published = json.loads((package / "manifest.json").read_text())
    full = resolve_reference(published["full_runtime_manifest"], mappings)
    references[published["full_runtime_manifest"]] = published[
        "full_runtime_manifest_sha256"
    ]
    value = json.loads(full.read_text())
    input_root = resolve_reference(value["input_root"], mappings)
    references.update(
        {
            str(input_root / name): expected
            for name, expected in value["input_hashes"].items()
        }
    )
    for name, expected in published["output_sha256"].items():
        references[str(package / name)] = expected
        references[str(full.parent / name)] = expected
    for checkpoint in value["checkpoint_audit"]:
        references[str(root / checkpoint["file"])] = checkpoint["sha256"]
    review = root / "results/A8-e11-placement-reassessment/review"
    manifest = json.loads((review / "manifest.json").read_text())
    references.update(
        {str(review / name): expected for name, expected in manifest["files"].items()}
    )
    records_root = root / "results/A8-e11-placement-reassessment/final"
    references.update(
        {
            str(records_root / name): expected
            for name, expected in manifest["source_records"].items()
        }
    )
    # Public anchors authenticate the gallery's actual detector data provenance.
    anchor = json.loads(
        (root / "analysis/A8-e11-placement-reassessment/manual-review.json").read_text()
    )
    references[str(root / anchor["full_manifest_path"])] = anchor[
        "full_manifest_sha256"
    ]
    return references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--old-cache-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Back up and repair generated environment files and runtime links only",
    )
    parser.add_argument(
        "--verify-saved",
        action="store_true",
        help="Stream hashes of saved development artifacts; do not load tensors/models",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "results/CHORE1-project-relocation"
    mappings = [RootMapping(args.old_root, root)]
    if args.cache_root is not None:
        if args.old_cache_root is None:
            parser.error("--cache-root requires --old-cache-root")
        mappings.append(RootMapping(args.old_cache_root, args.cache_root))
    changes = plan_repairs(root, args.old_root)
    if args.apply:
        apply_repairs(root, changes, output / "backups")
    remaining = plan_repairs(root, args.old_root)
    records = []
    if args.verify_saved:
        references = saved_references(root, mappings)
        for name, expected in references.items():
            records.append(verify_reference(name, expected, mappings))
    statuses = Counter(record["status"] for record in records)
    attention = [
        r
        for r in records
        if r["status"]
        not in (
            "verified",
            "readable_large_unhashed",
            "readable_unhashed",
            "protected_archive_not_read",
        )
    ]
    report: dict[str, Any] = dict(
        at=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        old_root=str(args.old_root),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        mappings=[dict(old=str(m.old), new=str(m.new)) for m in mappings],
        repairs_planned=len(changes),
        repairs_applied=len(changes) if args.apply else 0,
        repairs_remaining=len(remaining),
        backup=str(output / "backups"),
        references_checked=len(records),
        reference_status_counts=dict(statuses),
        attention=attention,
        references=records,
        model_calls=0,
        checkpoints_loaded=0,
        tensor_hash_limit_bytes=64 * 1024 * 1024,
        limits=[
            "Large weights/checkpoints: readability/size only, not full checksum or resume validation.",
            "No GPU/model/training/sampling validation; original run manifests remain unchanged.",
            "Historical formal resume still requires its original fingerprint and explicit authorization.",
        ],
        inherited_hf_home=os.environ.get("HF_HOME"),
        status="needs_attention" if attention or remaining else "verified",
    )
    atomic_bytes(output / "report.json", (json.dumps(report, indent=2) + "\n").encode())
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("relocation").info(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "repairs_applied",
                    "repairs_remaining",
                    "references_checked",
                    "reference_status_counts",
                )
            }
        )
    )
    if report["status"] != "verified":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
