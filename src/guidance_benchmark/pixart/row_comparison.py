"""Build an offline two-row E14 comparison from authenticated saved PNG/JSONs."""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
import subprocess
from datetime import datetime, timezone
from typing import Any

UNIT = Path("analysis/A10-e14-row-comparison")
DISPLAY = {
    "teacher_unguided": ("teacher", "original"),
    "scalar": ("student", "tdm_scalar"),
    "teacher_guided": ("teacher", "original_guided"),
    "gad_output": ("student", "gad_box_nudge"),
    "ours_output": ("student", "tdm_learned"),
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


class Sources:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def checked(self, path: Path, expected: str | None = None) -> Path:
        path = path.resolve()
        actual = sha(path)
        if expected is not None and actual != expected:
            raise ValueError("source integrity mismatch: " + str(path))
        if str(path) in self.files and self.files[str(path)] != actual:
            raise ValueError("source changed during build")
        self.files[str(path)] = actual
        return path

    def json(self, path: Path, expected: str | None = None) -> Any:
        return json.loads(self.checked(path, expected).read_text())

    def verify(self) -> None:
        for name, expected in self.files.items():
            if sha(Path(name)) != expected:
                raise ValueError("source changed after collection: " + name)


def validate_output(output: Path, source: Path) -> None:
    target = output.parent.resolve()
    original = source.resolve()
    if target == original or target in original.parents or original in target.parents:
        raise ValueError("comparison output must be separate from original results")


def validate_pairing(row: dict[str, Any], records: dict[str, dict[str, Any]]) -> None:
    noise = set()
    seeds = set()
    for record in records.values():
        if record.get("row") != row or record.get("conditioning_row") != row:
            raise ValueError("saved row/prompt/target mismatch")
        value = record.get("initial_noise_sha256")
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError("missing paired noise hash")
        noise.add(value)
        seeds.add(record.get("noise_seed"))
    if len(noise) != 1 or len(seeds) != 1 or None in seeds:
        raise ValueError("unpaired saved initial noise")


def render_html(data: dict[str, Any], template: str) -> str:
    if template.count("__DATA_JSON__") != 1:
        raise ValueError("one data placeholder required")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
    for char, escape in (("&", "u0026"), ("<", "u003c"), (">", "u003e")):
        encoded = encoded.replace(char, chr(92) + escape)
    return template.replace("__DATA_JSON__", encoded)


def saved_unit(
    inputs: Sources,
    root: Path,
    scope: str,
    seed: int,
    image_id: int,
    method: str,
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = root / scope / "units" / str(seed) / str(image_id)
    allowed = {
        "generated": {".png", ".latent.npz", ".generated.json"},
        "scored": {".generated.commit.json", ".features.npz", ".scored.json"},
    }
    for stage in ("generated", "scored"):
        pointer = inputs.json(base / (method + "." + stage + ".commit.json"))
        if set(pointer) != allowed[stage]:
            raise ValueError("unexpected saved unit payload")
        for suffix, expected in pointer.items():
            p = base / (method + suffix)
            if not p.resolve().is_relative_to((root / scope).resolve()):
                raise ValueError("saved unit path escapes store")
            inputs.checked(p, expected)
    gen = inputs.json(base / (method + ".generated.json"))
    score = inputs.json(base / (method + ".scored.json"))
    if gen.get("method") != method:
        raise ValueError("saved method identity mismatch")
    png = base / (method + ".png")
    if not gen.get("valid", False) or not png.is_file():
        return (
            dict(available=False, reason="Saved generation failed", method=method),
            gen,
        )
    with png.open("rb") as stream:
        header = stream.read(24)
    if (
        len(header) != 24
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
        or struct.unpack(">II", header[16:24]) != (512, 512)
    ):
        raise ValueError("saved512pxPNG required")
    iou = score.get("max_target_iou")
    if not isinstance(iou, (int, float)) or not math.isfinite(iou) or not 0 <= iou <= 1:
        raise ValueError("finite saved IoU required")
    if bool(score["csr"]) != bool(score["placement_iou_050"]):
        raise ValueError("original placement labels disagree")
    return (
        dict(
            available=True,
            method=method,
            src=os.path.relpath(png.resolve(), output.parent.resolve()),
            sha256=inputs.files[str(png.resolve())],
            max_iou=iou,
            placement_050=score["placement_iou_050"],
            center=score["placement_center"],
            valid=score["valid"],
            confidence=score["target_detection_confidence"],
            clip=score["clip"],
            seconds=gen["end_to_end_seconds"],
        ),
        gen,
    )


def build(source: Path, output: Path) -> dict[str, Any]:
    validate_output(output, source)
    inputs = Sources()
    source = source.resolve()
    accounting = inputs.json(
        Path("experiments/E14-student-response-training/final-report/accounting.json")
    )
    aggregate = inputs.json(
        Path(
            "experiments/E14-student-response-training/final-report/aggregate-report.json"
        ),
        accounting["aggregate_report_sha256"],
    )
    expected_data = inputs.json(
        Path("experiments/E13-student-response-pilot/prompt-manifest.json")
    )
    cfg = inputs.json(Path("experiments/E14-student-response-training/config.json"))
    cases = []
    fixed_rows = None
    for index in range(3):
        root = source / f"replicate-{index}"
        audit = accounting["jobs"][str(index)]
        report = inputs.json(root / "replicate-report.json", audit["report_sha256"])
        inputs.json(root / "run.json", audit["run_sha256"])
        if report["status"] != "replicate_completed" or report["replicate"] != index:
            raise ValueError("completed E14 replicate required")
        fp = inputs.json(root / "fingerprint.json")
        if (
            fp["config"] != cfg
            or fp["data"] != expected_data
            or fp["replicate"] != index
        ):
            raise ValueError("replicate source/config/data fingerprint mismatch")
        for scope in ("teacher", "student"):
            if inputs.json(root / scope / "fingerprint.json") != dict(fp, scope=scope):
                raise ValueError("image store fingerprint mismatch")
        rows_path = inputs.checked(
            root / "data/development.jsonl",
            expected_data["output_sha256"]["development"],
        )
        rows = [
            json.loads(line)
            for line in rows_path.read_text().splitlines()
            if line.strip()
        ]
        if len(rows) != 64 or len({r["image_id"] for r in rows}) != 64:
            raise ValueError("all64fixed rows required")
        if fixed_rows is not None and fixed_rows != rows:
            raise ValueError("replicate row order differs")
        fixed_rows = rows
        rep = report["seeds"]
        seed = rep["development_noise_seed"]
        if rep != cfg["replicates"][index]:
            raise ValueError("replicate seed mapping differs")
        for position, row in enumerate(rows):
            box = row["box_xyxy_512"]
            if (
                len(box) != 4
                or not all(math.isfinite(x) for x in box)
                or not (0 <= box[0] < box[2] <= 512 and 0 <= box[1] < box[3] <= 512)
            ):
                raise ValueError("saved target rectangle invalid")
            photos = {}
            records = {}
            for label, (scope, method) in DISPLAY.items():
                photos[label], records[method] = saved_unit(
                    inputs, root, scope, seed, row["image_id"], method, output
                )
            validate_pairing(row, records)
            cases.append(
                dict(
                    replicate=index,
                    index=position,
                    row=row,
                    seeds=rep,
                    noise_sha256=records["original"]["initial_noise_sha256"],
                    photos=photos,
                )
            )
    code = {
        str(p): sha(p)
        for p in (Path(__file__).resolve(), UNIT / "template.html", UNIT / "spec.md")
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
    )
    data = dict(
        cases=cases,
        case_count=64,
        replicate_count=3,
        outcome=aggregate["outcome"],
        build=dict(
            commit=commit,
            tracked_dirty=dirty,
            created=datetime.now(timezone.utc).isoformat(),
        ),
        mapping=DISPLAY,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    document = render_html(data, (UNIT / "template.html").read_text())
    temp = output.with_suffix(".html.tmp")
    temp.write_text(document)
    temp.replace(output)
    inputs.verify()
    manifest = dict(
        status="completed",
        source_commit=commit,
        tracked_dirty=dirty,
        html=str(output.resolve()),
        html_sha256=sha(output),
        cases=len(cases),
        photos_per_case=len(DISPLAY),
        image_references=len(cases) * len(DISPLAY),
        photo_slots_with_shared_references=len(cases) * 7,
        source_hashes=inputs.files,
        code_hashes=code,
        original_inputs_unchanged=True,
        model_calls=0,
        arrays_loaded=0,
        original_outcome=aggregate["outcome"],
        unavailable_arms=["gad_scalar", "gad_learned_response"],
        shared_references=["teacher_unguided", "teacher_guided"],
        response_diagram="explanatory only; actual corrected final student image at right",
    )
    target = output.parent / "manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("results/E14-student-response-training")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/A10-e14-row-comparison/index.html")
    )
    args = parser.parse_args()
    result = build(args.source, args.output)
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("A10").info(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "html",
                    "cases",
                    "image_references",
                    "model_calls",
                    "original_outcome",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
