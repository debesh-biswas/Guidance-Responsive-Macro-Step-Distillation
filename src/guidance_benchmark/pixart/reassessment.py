"""A8: immutable saved-image, detector-only E11 development reassessment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.assets import label_map
from guidance_benchmark.pixart.layout.metrics import mean_std, wilson
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student.metrics import placement_metrics

METHODS = ("unguided", "scalar", "learned", "oracle")
METRICS = ("placement_iou_030", "placement_center", "placement_iou_050")
SPEC = Path("analysis/A8-e11-placement-reassessment/spec.md")
ORIGINAL_SUMMARY = Path("experiments/E11-pixart-window-response/summary.json")
DEV = Path("data/e11-pixart-prompts/development.jsonl")
FROZEN_MANIFEST = Path("experiments/E11-pixart-window-response/prompt-manifest.json")
FROZEN_ASSETS = Path("experiments/E10-pixart-layout-headroom/asset-manifest.json")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_hashes() -> dict[str, str]:
    files = [
        SPEC,
        ORIGINAL_SUMMARY,
        FROZEN_MANIFEST,
        FROZEN_ASSETS,
        Path(__file__),
        Path("src/guidance_benchmark/core/io.py"),
        Path("src/guidance_benchmark/core/cpu_budget.py"),
        Path("src/guidance_benchmark/pixart/student/metrics.py"),
        Path("src/guidance_benchmark/pixart/layout/metrics.py"),
        Path("src/guidance_benchmark/pixart/layout/storage.py"),
        Path("src/guidance_benchmark/pixart/layout/assets.py"),
        Path("src/guidance_benchmark/pixart/annotations.py"),
        Path("experiments/E10-pixart-layout-headroom/detector-label-map.json"),
        Path("scripts/active/run_a8_scc.sh"),
        Path("scripts/e8_cpu_guard.py"),
    ]
    return {
        str(p.resolve().relative_to(Path.cwd().resolve())): digest(p) for p in files
    }


def verify_files(files: dict[str, str]) -> None:
    for name, sha in files.items():
        if not Path(name).is_file() or digest(Path(name)) != sha:
            raise ValueError("input/source integrity mismatch: " + name)


def authenticate_original(fp: dict[str, Any], run: dict[str, Any]) -> None:
    """Bind saved provenance to registered manifests and immutable execution blobs."""
    if fp["manifest"] != read(FROZEN_MANIFEST):
        raise ValueError("original development manifest differs from committed record")
    registered = read(FROZEN_ASSETS)
    for key in ("pins", "model_sha256"):
        if fp["assets"][key]["detector"] != registered[key]["detector"]:
            raise ValueError("original detector differs from registered assets")
    if fp["assets"]["versions"] != registered["versions"]:
        raise ValueError("original detector library versions differ")
    attempt = run["attempts"][-1]
    if attempt["git_dirty"]:
        raise ValueError("original execution was not clean")
    for name, sha in fp["sources"].items():
        path = Path(name)
        if path.is_absolute():
            # Old absolute paths name the same immutable repository, not this worktree.
            parts = path.parts
            marker = "Guidance-Responsive-Macro-Step-Distillation"
            if marker not in parts:
                raise ValueError("unrecognized original repository path")
            relative = Path(*parts[parts.index(marker) + 1 :])
        else:
            relative = path
        content = subprocess.check_output(
            ["git", "show", attempt["git_commit"] + ":" + relative.as_posix()]
        )
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError("original source differs from execution commit: " + name)


def prepare(original: Path, output: Path) -> dict[str, Any]:
    """Inventory exactly the four requested methods without loading a model."""
    original = original.resolve()
    if output.resolve() == original or original in output.resolve().parents:
        raise ValueError("analysis output must be separate from immutable originals")
    committed = read(ORIGINAL_SUMMARY)
    sources = {}
    for name, sha in committed["source_sha256"].items():
        path = Path(name).resolve()
        if original not in path.parents:
            raise ValueError("original summary path outside original root")
        if digest(path) != sha:
            raise ValueError(
                "original E11 report does not match committed summary: " + name
            )
        sources[str(path)] = sha
    fp_path = original / "images/fingerprint.json"
    old_fp = read(fp_path)
    authenticate_original(old_fp, read(original / "run.json"))
    sources[str(fp_path)] = digest(fp_path)
    if digest(DEV) != old_fp["manifest"]["output_sha256"]["development"]:
        raise ValueError("frozen development split hash changed")
    sources[str(DEV.resolve())] = digest(DEV)
    rows = [json.loads(line) for line in DEV.read_text().splitlines() if line.strip()]
    if len(rows) != 64 or len({r["image_id"] for r in rows}) != 64:
        raise ValueError("expected 64 unique E11 development rows")
    assets = old_fp["assets"]
    folder = Path(assets["models"]["detector"])
    model_files = {
        str(folder / name): sha
        for name, sha in assets["model_sha256"]["detector"].items()
    }
    verify_files(model_files)
    mapping = label_map(folder)
    store = Store(original / "images", old_fp)
    seeds = [9203, 9209, 9221]
    units = []
    for seed in seeds:
        for row in rows:
            noise = set()
            for method in METHODS:
                key = f"development/{seed}/{row['image_id']}/{method}"
                generated, scored = (
                    store.load(key, "generated"),
                    store.load(key, "scored"),
                )
                if generated is None or scored is None:
                    raise ValueError("missing requested original unit: " + key)
                if generated["pair_collection"]["row"] != row:
                    raise ValueError(
                        "saved prompt/target differs from frozen dev row: " + key
                    )
                noise.add(generated["pair_collection"]["initial_noise_sha256"])
                valid = generated["valid"] and scored["valid"]
                png = store.path(key, ".png")
                if valid and not png.is_file():
                    raise ValueError("missing valid original image: " + key)
                for stage in ("generated", "scored"):
                    pointer = store.path(key, f".{stage}.commit.json")
                    sources[str(pointer)] = digest(pointer)
                    for suffix, sha in read(pointer).items():
                        sources[str(store.path(key, suffix))] = sha
                units.append(
                    dict(
                        key=f"{seed}/{row['image_id']}/{method}",
                        seed=seed,
                        image_id=row["image_id"],
                        method=method,
                        path=str(png),
                        image_sha256=digest(png) if png.exists() else None,
                        target=row["box_xyxy_512"],
                        target_label=mapping[row["category_id"]],
                        prompt=row["prompt"],
                        original_csr=bool(scored["csr"]),
                        original_valid=bool(valid),
                    )
                )
            if len(noise) != 1:
                raise ValueError("unpaired original noise")
    report = read(original / "report.json")
    value = dict(
        protocol="A8-v1-detector-only",
        original_root=str(original),
        sources=sources,
        code=source_hashes(),
        model_files=model_files,
        detector=str(folder),
        detector_pin=assets["pins"]["detector"],
        versions=assets["versions"],
        units=units,
        seeds=seeds,
        rows_per_seed=64,
        image_size=512,
        original_methods={m: report["methods"][m] for m in METHODS},
        calibration=report["calibration"],
        original_status=report["status"],
    )
    value["fingerprint"] = fingerprint(value)
    path = output / "inventory.json"
    if path.exists() and read(path) != value:
        raise ValueError("analysis inventory mismatch; use a new output root")
    _atomic_json(value, path)
    return value


def validate_inventory(value: dict[str, Any]) -> None:
    body = {k: v for k, v in value.items() if k != "fingerprint"}
    if fingerprint(body) != value["fingerprint"] or source_hashes() != value["code"]:
        raise ValueError("analysis fingerprint/code changed")
    verify_files(value["sources"])
    verify_files(value["model_files"])


def run_units(
    inventory: dict[str, Any],
    output: Path,
    predict: Callable[[np.ndarray], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Atomic per-image resume; failures count zero and are never silently retried."""
    root = output / "scores"
    root.mkdir(parents=True, exist_ok=True)
    guard = root / "fingerprint.json"
    expected = {"fingerprint": inventory["fingerprint"]}
    if guard.exists() and read(guard) != expected:
        raise ValueError("resume fingerprint mismatch")
    _atomic_json(expected, guard)
    records = []
    consecutive = 0
    for unit in inventory["units"]:
        if (
            unit["image_sha256"] is not None
            and digest(Path(unit["path"])) != unit["image_sha256"]
        ):
            raise ValueError("saved image changed: " + unit["key"])
        if len(Path(unit["key"]).parts) != 3 or any(
            p in (".", "..") for p in unit["key"].split("/")
        ):
            raise ValueError("unsafe unit key")
        path = root / (unit["key"] + ".json")
        pointer = root / (unit["key"] + ".commit.json")
        if pointer.exists():
            if read(pointer) != dict(
                sha256=digest(path),
                fingerprint=inventory["fingerprint"],
                input_sha256=fingerprint(unit),
            ):
                raise ValueError("saved detector score integrity mismatch")
            record = read(path)
        else:
            record = dict(
                unit,
                status="failed",
                placement_iou_030=False,
                placement_center=False,
                placement_iou_050=False,
                max_target_iou=0.0,
                detections=None,
            )
            start = time.monotonic()
            if not unit["original_valid"]:
                record["error"] = dict(
                    type="original_invalid", message="original E11 unit invalid"
                )
            else:
                try:
                    with Image.open(unit["path"]) as image:
                        if (
                            image.mode != "RGB"
                            or image.size != (inventory["image_size"],) * 2
                        ):
                            raise ValueError("saved RGB image dimensions changed")
                        rgb = np.asarray(image).copy()
                    detection = predict(rgb)
                    placement = placement_metrics(
                        detection["boxes"],
                        detection["scores"],
                        detection["labels"],
                        unit["target_label"],
                        unit["target"],
                    )
                    record.update(status="completed", detections=detection, **placement)
                except (RuntimeError, ValueError, OSError) as exc:
                    record["error"] = dict(
                        type=type(exc).__name__, message=str(exc)[:1000]
                    )
                    record["runtime_failure"] = isinstance(exc, RuntimeError)
            record["detector_seconds"] = time.monotonic() - start
            _atomic_json(record, path)
            _atomic_json(
                dict(
                    sha256=digest(path),
                    fingerprint=inventory["fingerprint"],
                    input_sha256=fingerprint(unit),
                ),
                pointer,
            )
        consecutive = consecutive + 1 if record.get("runtime_failure", False) else 0
        records.append(record)
        _atomic_json(
            dict(
                updated_at=now(),
                completed=len(records),
                total=len(inventory["units"]),
                failed=sum(r["status"] != "completed" for r in records),
            ),
            output / "progress.json",
        )
        if consecutive >= 3:
            raise RuntimeError(
                "three consecutive detector runtime failures; no automatic retry"
            )
    return records


def summarize(
    inventory: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    n = inventory["rows_per_seed"]
    seeds = inventory["seeds"]
    index = {(r["seed"], r["image_id"], r["method"]): r for r in records}
    if len(index) != len(records) or any(
        r["method"] not in METHODS or r["seed"] not in seeds for r in records
    ):
        raise ValueError("duplicate/unexpected analysis records")
    if "units" in inventory and set(index) != {
        (u["seed"], u["image_id"], u["method"]) for u in inventory["units"]
    }:
        raise ValueError("record set differs from frozen inventory")
    complete = len(records) == len(seeds) * n * len(METHODS) and all(
        r["status"] == "completed" for r in records
    )
    methods = {}
    for method in METHODS:
        per_seed = []
        for seed in seeds:
            rows = [r for r in records if r["method"] == method and r["seed"] == seed]
            if len(rows) > n:
                raise ValueError("incorrect seed denominator")
            entry = dict(
                seed=seed,
                requested=n,
                scored=len(rows),
                failures=sum(r["status"] != "completed" for r in rows),
            )
            for metric in METRICS:
                successes = sum(
                    bool(r[metric]) and r["status"] == "completed" for r in rows
                )
                entry[metric] = successes / n
                entry[metric + "_wilson95"] = wilson(successes, n)
            entry["max_target_iou"] = (
                sum(
                    r["max_target_iou"] if r["status"] == "completed" else 0.0
                    for r in rows
                )
                / n
            )
            per_seed.append(entry)
        methods[method] = dict(
            per_seed=per_seed,
            statistics={
                k: mean_std([r[k] for r in per_seed])
                for k in (*METRICS, "max_target_iou")
            },
            original_quality_mse=inventory["original_methods"][method],
        )

    def paired(a: str, b: str) -> dict[str, Any]:
        result = {}
        for metric in METRICS:
            per_seed = []
            transitions = []
            for seed in seeds:
                counts = {k: 0 for k in ("00", "01", "10", "11")}
                for (s, image, method), row in index.items():
                    if s != seed or method != a:
                        continue
                    other = index.get((seed, image, b))
                    av = row["status"] == "completed" and bool(row[metric])
                    bv = (
                        other is not None
                        and other["status"] == "completed"
                        and bool(other[metric])
                    )
                    counts[f"{int(bv)}{int(av)}"] += 1
                    transitions.append(
                        dict(
                            seed=seed,
                            image_id=image,
                            baseline=bool(bv),
                            compared=bool(av),
                        )
                    )
                per_seed.append(
                    dict(
                        seed=seed,
                        difference=(counts["01"] - counts["10"]) / n,
                        transitions=counts,
                    )
                )
            result[metric] = dict(
                per_seed=per_seed,
                statistics=mean_std([p["difference"] for p in per_seed]),
                transitions=transitions,
            )
        return result

    strict = [
        dict(
            seed=r["seed"],
            image_id=r["image_id"],
            method=r["method"],
            original=bool(r["original_csr"]),
            rescored=bool(r["placement_iou_050"]),
            max_target_iou=r["max_target_iou"],
            status=r["status"],
        )
        for r in records
        if bool(r["original_csr"]) != bool(r["placement_iou_050"])
    ]
    quality = inventory["original_methods"]
    q = inventory["calibration"]["kid_allowance"]
    g = inventory["calibration"]["gain"]

    def quality_pass(method: str) -> bool:
        m = quality[method]
        return bool(
            m["complete"]
            and np.isfinite([m["clip_ratio"], m["kid_excess"]]).all()
            and m["clip_ratio"] >= 0.95
            and m["kid_excess"] <= q
        )

    gates = dict(
        scoring_complete=complete,
        strict_concordance=not strict,
        learned_quality=quality_pass("learned"),
        oracle_quality=quality_pass("oracle"),
        learned_mse_below_scalar=bool(
            np.isfinite([quality["learned"]["mse"], quality["scalar"]["mse"]]).all()
            and quality["learned"]["mse"] < quality["scalar"]["mse"]
        ),
    )
    metric_gates = {}
    for metric in METRICS[:2]:
        rates = {m: methods[m]["statistics"][metric]["mean"] for m in METHODS}
        metric_gates[metric] = dict(
            learned_beats_scalar=rates["learned"] > rates["scalar"],
            learned_absolute=rates["learned"] >= 0.30,
            learned_gain=rates["learned"] - rates["unguided"] >= g,
            oracle_absolute=rates["oracle"] >= 0.30,
            oracle_gain=rates["oracle"] - rates["unguided"] >= g,
        )
    eligible = all(gates.values()) and all(
        all(v.values()) for v in metric_gates.values()
    )
    return dict(
        status="completed" if complete else "incomplete",
        original_status=inventory["original_status"],
        fingerprint=inventory.get("fingerprint"),
        methods=methods,
        gates=gates,
        metric_gates=metric_gates,
        paired_learned_minus_scalar=paired("learned", "scalar"),
        paired_minus_unguided={
            m: paired(m, "unguided") for m in METHODS if m != "unguided"
        },
        strict_disagreements=len(strict),
        strict_disagreement_records=strict,
        compatibility_proposal_eligible=eligible,
        calibration=inventory["calibration"],
        limitation="Post-hoc development only. Original E11 remains failed; confirmation closed. Reused CLIP/KID are limited diagnostics, not proof of visual realism.",
    )


class Detector:
    """Only the frozen detector/processor are constructed; local FP32 inference."""

    def __init__(self, inventory: dict[str, Any]) -> None:
        import torch
        from transformers import AutoImageProcessor, RTDetrForObjectDetection

        self.processor = AutoImageProcessor.from_pretrained(
            inventory["detector"], local_files_only=True, use_fast=False
        )
        self.model = (
            RTDetrForObjectDetection.from_pretrained(
                inventory["detector"], local_files_only=True
            )
            .float()
            .to("cuda")
            .eval()
            .requires_grad_(False)
        )
        self.torch = torch

    def __call__(self, image: np.ndarray) -> dict[str, Any]:
        with self.torch.no_grad():
            output = self.model(
                **self.processor(images=Image.fromarray(image), return_tensors="pt").to(
                    "cuda"
                )
            )
            detections = self.processor.post_process_object_detection(
                output,
                threshold=float(np.nextafter(np.float32(0.30), np.float32(-np.inf))),
                target_sizes=self.torch.tensor([[512, 512]], device="cuda"),
            )[0]
        return {k: detections[k].cpu().tolist() for k in ("boxes", "scores", "labels")}


def write_report(
    output: Path, report: dict[str, Any], inventory: dict[str, Any]
) -> None:
    _atomic_json(report, output / "report.json")
    lines = [
        "# A8 — saved E11 placement reassessment",
        "",
        report["limitation"],
        "",
        "Same saved images, prompts, targets and frozen RT-DETR for all four methods. Confidence≥0.30. Guided teacher=original oracle (five nudges). Rates are mean±sample std across three seeds, 64 rows/seed, 192 images/method. Centers use clipped detector boxes, inclusive target boundaries.",
        "",
        "| Method | IoU≥0.30 | Center inside | IoU≥0.50 | Mean maximum IoU |",
        "|---|---|---|---|---|",
    ]
    for method in METHODS:
        stats = report["methods"][method]["statistics"]
        cells = []
        for metric in (*METRICS, "max_target_iou"):
            stat = stats[metric]
            cells.append(
                f"{stat['mean']:.6f} ± {stat['std']:.6f}"
                if stat["std"] is not None
                else f"{stat['mean']:.6f}"
            )
        lines.append(
            "| "
            + ("guided teacher" if method == "oracle" else method)
            + " | "
            + " | ".join(cells)
            + " |"
        )
    lines += ["", "## Paired learned minus scalar", ""]
    for metric in METRICS:
        stat = report["paired_learned_minus_scalar"][metric]["statistics"]
        lines.append(
            f"- {metric}: {stat['mean']:.6f} ± {stat['std']:.6f} (per-seed paired difference)."
        )
    lines += [
        "",
        "## Existing quality and MSE (unchanged original E11 report)",
        "",
        "| Method | MSE | Pooled CLIP ratio | KID excess |",
        "|---|---|---|---|",
    ]
    for method in METHODS:
        m = inventory["original_methods"][method]
        lines.append(
            f"| {method} | {m.get('mse')} | {m['clip_ratio']} | {m['kid_excess']} |"
        )
    lines += [
        "",
        f"Original calibration: {json.dumps(inventory['calibration'], sort_keys=True)}",
        "",
        "## Decision (post-hoc compatibility proposal only)",
        "",
        "```json",
        json.dumps(
            dict(gates=report["gates"], metric_gates=report["metric_gates"]), indent=2
        ),
        "```",
        "",
        f"Strict IoU≥0.50 disagreements with originals: {report['strict_disagreements']}. Every mismatch is listed in report.json.",
        f"Compatibility proposal eligible: {report['compatibility_proposal_eligible']}.",
        "",
        "Per-seed Wilson95 intervals, paired transitions, full method-minus-unguided comparisons, original quality/MSE and provenance are in report.json and inventory.json. All requested images remain in denominators. No confirmation/test data or generative/quality models were run.",
    ]
    if report["compatibility_proposal_eligible"]:
        lines += [
            "",
            "## Proposed small compatibility test — requires separate approval/spec",
            "",
            "Use the first eight fixed E11 development rows, existing fresh TDM9601 and GAD9601 checkpoints, paired noise, and no retraining/tuning. Before generation validate checkpoint/source provenance and whether the fresh students expose compatible latent states at teacher timesteps674→449. Check timestep/shape/dtype conventions, zero-correction equivalence and finite outputs. Compare unchanged response correction with scalar and uncorrected student, reporting both placement metrics plus original quality diagnostics and all extra teacher/nudge/response compute. Teacher response predictions may not transfer to student trajectories; abort on interface mismatch. This is a diagnostic proposal, not full integration or original E11 confirmation; no compatibility images were generated.",
        ]
    else:
        lines += [
            "",
            "The joint rule fails; no student compatibility test is proposed or executed. Failed flags above identify the blocker. Do not reinterpret a single favorable metric as a pass.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def execute(
    inventory: dict[str, Any],
    output: Path,
    metadata: dict[str, Any],
    factory: Callable[[dict[str, Any]], Callable[[np.ndarray], dict[str, Any]]],
) -> None:
    """Persist terminal provenance for initialization, inference and integrity failures."""
    run_path = output / ("run-" + metadata["job_id"] + ".json")
    metadata["status"] = "running"
    _atomic_json(metadata, run_path)
    start = time.monotonic()
    try:
        validate_inventory(inventory)
        records = run_units(inventory, output, factory(inventory))
        validate_inventory(inventory)
        report = summarize(inventory, records)
        write_report(output, report, inventory)
        metadata["status"] = report["status"]
        if report["status"] != "completed":
            raise RuntimeError(
                "incomplete detector scoring; failures preserved, no automatic retry"
            )
    except BaseException as exc:
        metadata.update(
            status="failed",
            error=dict(type=type(exc).__name__, message=str(exc)[:1000]),
        )
        raise
    finally:
        metadata.update(end=now(), runtime_seconds=time.monotonic() - start)
        _atomic_json(metadata, run_path)
    _atomic_json(
        dict(
            inventory_sha256=digest(output / "inventory.json"),
            report_sha256=digest(output / "report.json"),
            report_md_sha256=digest(output / "report.md"),
            run=metadata,
            sources_unchanged=True,
            model_calls="frozen RT-DETR only",
        ),
        output / "manifest.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument(
        "--original",
        type=Path,
        default=Path("results/E11-pixart-window-response-policy-fix"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/A8-e11-placement-reassessment/final"),
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.original, args.output)
        return
    inventory = read(args.output / "inventory.json")
    if not os.environ.get("JOB_ID") or int(os.environ.get("NSLOTS", "0")) != 2:
        raise ValueError(
            "real detector inference requires approved two-core SCC batch allocation"
        )
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one allocated CUDA GPU required")
    versions = {
        name: importlib.metadata.version(name) for name in inventory["versions"]
    }
    if versions != inventory["versions"]:
        raise ValueError("original E11 library versions changed")
    np.random.seed(9203)
    torch.manual_seed(9203)
    torch.cuda.manual_seed_all(9203)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    metadata = dict(
        job_id=os.environ["JOB_ID"],
        start=now(),
        host=platform.node(),
        gpu=torch.cuda.get_device_name(),
        versions=versions,
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        git_dirty=bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], text=True
            ).strip()
        ),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        deterministic=True,
        seed=9203,
        requested=dict(
            cores=2, gpu=1, gpu_memory="48G", host_memory="16G", walltime="1h"
        ),
    )
    execute(inventory, args.output, metadata, Detector)


if __name__ == "__main__":
    main()
