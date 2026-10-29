"""Finish E12 from authenticated saved outputs only; no model constructors/runs."""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.response.protocol import calibration
from guidance_benchmark.pixart.student import evaluate
from guidance_benchmark.pixart.student.protocol import UNIT, config
from guidance_benchmark.pixart.student.reporting import ABS_TOLERANCE, REL_TOLERANCE

REPAIRED_SOURCES = {
    "src/guidance_benchmark/pixart/student/evaluate.py",
    "src/guidance_benchmark/pixart/student/runtime.py",
}


def validate_output_directory(root: Path, output: Path) -> None:
    root = root.resolve()
    output = output.resolve()
    if output == root or output in root.parents:
        raise ValueError("separate repaired-report directory required")
    for name in ("teacher", "demo", "student-images", "training"):
        original = (root / name).resolve()
        if output == original or original in output.parents:
            raise ValueError("cannot write a report into original input stores")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            "a fresh empty output directory is required; preserve prior reports"
        )


def verify_execution(execution: Path, expected: dict[str, str]) -> str:
    """Authenticate recorded code; only this explicit reporting repair may differ."""
    execution = execution.resolve()
    for name, sha in expected.items():
        relative = Path(name)
        if ".." in relative.parts:
            raise ValueError("unsafe execution provenance path")
        source = (
            relative.resolve()
            if relative.is_absolute()
            else (execution / relative).resolve()
        )
        try:
            relative = source.relative_to(execution)
        except ValueError as exc:
            raise ValueError("unsafe execution provenance path") from exc
        if digest(source) != sha:
            raise ValueError("immutable execution source changed: " + name)
        if str(relative) not in REPAIRED_SOURCES and digest(relative) != sha:
            raise ValueError("unregistered reporting dependency changed: " + name)
    return subprocess.check_output(
        ["git", "-C", str(execution), "rev-parse", "HEAD"], text=True
    ).strip()


def input_hashes(root: Path) -> dict[str, str]:
    """Commit-pointer hashes bind already-validated unit payloads transitively."""
    paths = [root / "prepared.json", root / "report.json"]
    for name in (
        "teacher",
        "demo",
        *[
            f"student-images/{seed}/{arm}"
            for seed in (9601, 9613, 9623)
            for arm in ("tdm", "gad")
        ],
    ):
        directory = root / name
        paths += [
            directory / "fingerprint.json",
            directory / "report.json",
            directory / "report.sha256.json",
        ]
        paths += sorted(directory.glob("units/**/*.commit.json"))
    for seed in (9601, 9613, 9623):
        for arm in ("tdm", "gad"):
            directory = root / "training" / str(seed) / arm
            paths += [
                directory / name
                for name in ("resolved.json", "outcome.json", "latest.json")
            ]
    return {
        str(p.relative_to(root)): digest(p) for p in sorted(set(paths)) if p.is_file()
    }


def fmt(value: dict[str, Any] | None, percent: bool = False) -> str:
    if value is None:
        return "unavailable"
    scale = 100 if percent else 1
    return (
        f"{value['mean'] * scale:.6f} ± {value['std'] * scale:.6f}"
        if value.get("std") is not None
        else f"{value['mean'] * scale:.6f}"
    )


def render_markdown(
    report: dict[str, Any],
    teacher: dict[str, Any],
    provenance: dict[str, Any],
    thresholds: dict[str, Any],
) -> str:
    methods = report["methods"]
    lines = [
        "# E12 final report: fresh PixArt student baselines and placement controls",
        "",
        "Status: **completed from saved outputs**. All six registered student runs are included. "
        "This report preserves the original training protocol, frozen evaluators and quality gates.",
        "",
        "## Outcome",
        "",
    ]
    eligible = [name.upper() for name, m in methods.items() if m["eligible_baseline"]]
    lines += [
        "Both TDM and GAD pass the preregistered baseline-quality gates."
        if len(eligible) == 2
        else "Eligible baseline arms: " + (", ".join(eligible) or "none") + ".",
        "No statistical superiority of GAD over TDM is claimed. These are independent fresh-student baselines; "
        "E11 remains closed-negative and response-equipped student transfer remains blocked.",
        "",
        "## Protocol and quality gates",
        "",
        "Each arm starts independently from the original pretrained PixArt teacher weights. "
        "Three seeds (9601, 9613, 9623), 128,000 fixed COCO training captions, batch 64 and "
        "2,000 attempted updates per run. Student and fake-score transformers each have "
        "610,856,096 parameters. Students use four sampling evaluations; the frozen teacher uses twenty. "
        "The student evaluation uses 64 development captions per seed (192 images per arm), "
        "with original-caption CLIP as primary. No confirmation or official test archive was opened.",
        "",
        f"Eligibility requires all seeds complete, pooled original-caption CLIP ratio ≥ **{0.95:.6f}** "
        f"and mean teacher-relative KID excess ≤ **{thresholds['kid_allowance']:.6f}**. "
        "Placement is descriptive and does not select a checkpoint or change these gates.",
        "",
        "| Arm | Complete | Pooled CLIP ratio | Mean KID excess ± sample std | Eligible |",
        "|---|---|---:|---:|---|",
    ]
    for name, m in methods.items():
        lines.append(
            f"| {name.upper()} | {m['complete']} | {m['pooled_clip_ratio']:.6f} | {fmt(m['statistics']['kid_excess'])} | {m['eligible_baseline']} |"
        )
    lines += [
        "",
        "## Student placement and distribution results",
        "",
        "Values are means ± sample standard deviation over three seeds. Placement rates retain all requested "
        "images; failed/invalid images count as failures. Center placement and IoU are separate outcomes.",
        "",
        "| Arm | IoU ≥0.30 (%) | Center inside (%) | Original IoU ≥0.50 (%) | Mean max IoU |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in methods.items():
        s = m["statistics"]
        lines.append(
            f"| {name.upper()} | {fmt(s['placement_iou_030'], True)} | {fmt(s['placement_center'], True)} | {fmt(s['csr'], True)} | {fmt(s['mean_max_target_iou'])} |"
        )
    lines += [
        "",
        "| Arm | Teacher-relative FID ± std | Raw teacher-relative KID ± std | Original-caption CLIP ± std |",
        "|---|---:|---:|---:|",
    ]
    for name, m in methods.items():
        s = m["statistics"]
        lines.append(
            f"| {name.upper()} | {fmt(s['fid_teacher_reference'])} | {fmt(s['kid_teacher_reference'])} | {fmt(s['clip'])} |"
        )
    lines += [
        "",
        "FID/KID compare to the registered independent-noise teacher reference using frozen "
        "torchvision ImageNet Inception-v3 avgpool features. FID here is **teacher-relative and not canonical "
        "TensorFlow/clean-FID or real-image FID**; it does not certify individual-image realism. "
        "The small 64-image seed sets limit interpretation. Raw unbiased KID can be negative. "
        "Full precision, per-seed Wilson intervals and all student metrics remain in report.json; "
        "all teacher metrics and transitions remain in [teacher-report.json](teacher-report.json).",
        "",
        "## Teacher prompt/box controls",
        "",
        "Same paired noise and target rectangle across arms. Spatial wording is a separate conditioning "
        "control; box guidance is the fixed five-nudge policy. The independent-noise reference and separate "
        "15-image qualitative demo are not additional selection arms.",
        "",
        "| Teacher arm | IoU ≥0.30 (%) | Center inside (%) | IoU ≥0.50 (%) | KID excess ± std |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("original", "spatial", "original_guided", "spatial_guided"):
        s = teacher["methods"][name]["statistics"]
        lines.append(
            f"| {name} | {fmt(s['placement_iou_030'], True)} | {fmt(s['placement_center'], True)} | {fmt(s['csr'], True)} | {fmt(s['kid_excess'])} |"
        )
    lines += [
        "",
        "| Teacher arm | Original-caption CLIP | Conditioning-caption CLIP | CLIP / original teacher |",
        "|---|---:|---:|---:|",
    ]
    for name in ("original", "spatial", "original_guided", "spatial_guided"):
        stats = teacher["methods"][name]["statistics"]
        lines.append(
            f"| {name} | {fmt(stats.get('clip'))} | {fmt(stats.get('conditioning_clip'))} | {fmt(stats.get('clip_ratio'))} |"
        )
    lines += [
        "",
        "### Paired placement contrasts",
        "",
        "Strict IoU ≥0.50 CSR differences are percentage points, paired by prompt/noise. "
        "Per-seed 00/01/10/11 transitions and all raw teacher distributions are preserved "
        "in [teacher-report.json](teacher-report.json).",
        "",
        "| Contrast | Mean difference ± sample std (pp) |",
        "|---|---:|",
    ]
    for name, contrast in teacher.get("paired_csr_differences", {}).items():
        lines.append(f"| {name} | {fmt(contrast['statistics'], True)} |")
    lines += [
        "",
        "## Training completion and timing",
        "",
        "| Seed | Arm | Attempted | Student applied | Fake applied | Training GPU |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for a in provenance["checkpoint_audit"]:
        lines.append(
            f"| {a['seed']} | {a['arm'].upper()} | {a['attempted_iterations']} | {a['student_applied_updates']} | {a['fake_applied_updates']} | {a['gpu']} |"
        )
    lines += [
        "",
        f"Actual allocated GPU time: **{provenance['actual_allocated_gpu_hours']:.3f} GPU-hours**, "
        "including setup, conditioning, checkpoint IO and completed-state validation. "
        "This is not solely optimizer time or an inference-latency comparison. FP16 skipped updates are "
        "reported above; 2,000 attempted updates do not imply 2,000 applied student updates.",
        "",
        "| Arm | Generation seconds/image, mean ± std |",
        "|---|---:|",
    ]
    for name, m in methods.items():
        lines.append(
            f"| {name.upper()} | {fmt(m['statistics']['generation_seconds_mean'])} |"
        )
    lines += [
        "",
        "Measured generation includes retrieval/noise preparation, denoising and decoding, excluding "
        "evaluation. Setup and cold-first/per-stage timings are retained in saved reports. "
        "Four versus twenty evaluations alone is not evidence of matched-quality acceleration.",
        "",
        "## Integrity repair and provenance",
        "",
        "The scheduler aggregate originally returned an incomplete report because it compared recomputed "
        "floating aggregates with exact dictionary equality. Teacher/demo payload and frozen-report "
        "checksums passed; the diagnosed discrepancy was 20 float leaves with maximum absolute difference "
        "4.440892098500626e-16. The repaired comparison permits finite FP64 roundoff "
        "(absolute/relative 1e-12), while structure, counts, booleans, nulls, artifact SHA-256, "
        "source/data fingerprints and gate thresholds remain exact. Canonical saved per-seed metrics "
        "are retained. No model was called and no training or image generation was repeated.",
        "",
        f"Original execution: `{provenance['original_execution_commit']}`. "
        f"Report repair: `{provenance['repair_commit']}`. Input/code/output hashes and checkpoint validation "
        "are recorded in manifest.json; the original incomplete aggregate remains untouched.",
        "",
        "## Interpretation and next step",
        "",
        (
            "These development results establish eligible fresh TDM/GAD baselines and describe prompt/box placement tradeoffs. "
            if len(eligible) == 2
            else "Completed baseline runs are not all eligible under the frozen quality gates; retain the negative outcomes above. "
        )
        + "They do not validate our learned response model, guidance at skipped "
        "student times, unseen constraints, real-image realism or publication-scale superiority. "
        "Any response-transfer follow-up needs its own preregistered protocol and must respect the "
        "closed-negative E11 gate. No hyperparameter or checkpoint reselection was performed.",
        "",
    ]
    return "\n".join(lines)


def build_report(root: Path, output: Path, execution: Path) -> dict[str, Any]:
    validate_output_directory(root, output)
    prepared = json.loads((root / "prepared.json").read_text())
    cfg = config()
    original_commit = verify_execution(execution, prepared["fingerprint"]["sources"])
    if prepared["fingerprint"]["config"] != cfg:
        raise ValueError("registered config changed")
    for name, sha in cfg["input_sha256"].items():
        if digest(Path(name)) != sha:
            raise ValueError("registered input changed: " + name)
    before = input_hashes(root)
    output.mkdir(parents=True, exist_ok=True)
    aggregate = evaluate.aggregate(
        root, prepared, metadata_only=True, output_path=output / "report.json"
    )
    if aggregate["status"] != "completed":
        errors = [
            row.get("error")
            for m in aggregate["methods"].values()
            for row in m["per_seed"]
            if not row["complete"]
        ]
        raise ValueError("saved report remains incomplete: " + str(errors))
    if input_hashes(root) != before:
        raise ValueError("input files changed during report rebuild")
    teacher = json.loads((root / "teacher/report.json").read_text())
    registration_bytes = (UNIT / "queue.json").read_bytes()
    queue = json.loads(registration_bytes)
    checkpoint_audit = []
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            folder = root / "training" / str(seed) / arm
            outcome = json.loads((folder / "outcome.json").read_text())
            pointer = json.loads((folder / "latest.json").read_text())
            checkpoint_audit.append(
                dict(
                    seed=seed,
                    arm=arm,
                    **{
                        k: outcome[k]
                        for k in (
                            "attempted_iterations",
                            "student_applied_updates",
                            "fake_applied_updates",
                            "gpu",
                        )
                    },
                    file=str(folder / pointer["file"]),
                    sha256=pointer["sha256"],
                    pointer_sha256=digest(folder / "latest.json"),
                    metadata_validated=True,
                )
            )
    code_paths = [*Path(__file__).parent.glob("*.py")]
    provenance = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        original_execution_commit=original_commit,
        repair_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        repair_tracked_dirty=bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], text=True
            ).strip()
        ),
        input_root=str(root.resolve()),
        input_hashes=before,
        input_manifest_sha256=hashlib.sha256(
            json.dumps(before, sort_keys=True).encode()
        ).hexdigest(),
        checkpoint_audit=checkpoint_audit,
        actual_allocated_gpu_hours=queue["actual_allocated_gpu_hours"],
        allocation_registry_sha256=hashlib.sha256(registration_bytes).hexdigest(),
        roundtrip_tolerance=dict(absolute=ABS_TOLERANCE, relative=REL_TOLERANCE),
        code_sha256={str(p): digest(p) for p in sorted(code_paths)},
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        hostname=os.uname().nodename,
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        model_calls=0,
        original_reports_preserved=True,
    )
    (output / "original-incomplete-aggregate.json").write_bytes(
        (root / "report.json").read_bytes()
    )
    (output / "teacher-report.json").write_bytes(
        (root / "teacher/report.json").read_bytes()
    )
    (output / "allocation-record.json").write_bytes(registration_bytes)
    (output / "report.md").write_text(
        render_markdown(aggregate, teacher, provenance, calibration())
    )
    provenance["output_sha256"] = {
        name: digest(output / name)
        for name in (
            "report.json",
            "report.md",
            "teacher-report.json",
            "allocation-record.json",
            "original-incomplete-aggregate.json",
        )
    }
    _atomic_json(provenance, output / "manifest.json")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execution-repo", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = build_report(
        args.root, args.output or args.root / "report-repaired", args.execution_repo
    )
    logging.getLogger("e12.saved_report").info(
        json.dumps(
            dict(
                status="completed",
                report=str(args.output or args.root / "report-repaired"),
                model_calls=manifest["model_calls"],
            )
        )
    )


if __name__ == "__main__":
    main()
