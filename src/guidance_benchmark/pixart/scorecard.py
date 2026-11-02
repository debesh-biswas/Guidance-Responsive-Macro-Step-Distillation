"""A9 saved-only common-reference FID/KID and four-cutoff placement scorecard."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import logging
from datetime import datetime, timezone
import os
import platform
import importlib.metadata
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.core.execution_budget import validate_execution_budget
from guidance_benchmark.core.relocation import RootMapping, resolve_reference
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.metrics import kid, mean_std, wilson
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.student.metrics import (
    frechet_distance,
    placement_metrics,
)

CUTOFFS = (("iou_050", 0.50), ("iou_030", 0.30), ("iou_020", 0.20), ("iou_015", 0.15))
SEEDS = (9203, 9209, 9221)
MODEL_SEEDS = (9601, 9613, 9623)
SPEC = Path("analysis/A9-pixart-placement-quality-scorecard/spec.md")
LABELS = {
    "e11_unguided": "E11 unguided teacher",
    "e11_scalar": "E11 scalar",
    "e11_learned": "E11 learned response",
    "e11_oracle": "E11 guided teacher (five nudges)",
    "e12_original": "E12 original-caption teacher",
    "e12_spatial": "E12 spatial-caption teacher",
    "e12_original_guided": "E12 original-caption guided teacher",
    "e12_spatial_guided": "E12 spatial-caption guided teacher",
    "e12_tdm": "E12 fresh TDM student",
    "e12_gad": "E12 fresh GAD student",
}


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def geometry(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int],
    label: int,
    target: list[float],
    saved: dict[str, Any],
) -> dict[str, Any]:
    actual = placement_metrics(boxes, scores, labels, label, target)
    expected = {
        "csr": "placement_iou_050",
        "placement_iou_050": "placement_iou_050",
        "placement_iou_030": "placement_iou_030",
        "placement_center": "placement_center",
    }
    for old, new in expected.items():
        if old in saved and bool(saved[old]) != actual[new]:
            raise ValueError("frozen placement concordance failure: " + old)
    if "max_target_iou" in saved and not math.isclose(
        saved["max_target_iou"], actual["max_target_iou"], abs_tol=1e-12, rel_tol=1e-12
    ):
        raise ValueError("frozen maximum-IoU concordance failure")
    return dict(
        valid=True, max_iou=actual["max_target_iou"], center=actual["placement_center"]
    )


def placement(records: list[dict[str, Any]], requested: int) -> dict[str, Any]:
    if requested < 1 or len(records) > requested:
        raise ValueError("invalid fixed placement denominator")
    for row in records:
        if not math.isfinite(row["max_iou"]) or not 0 <= row["max_iou"] <= 1:
            raise ValueError("finite bounded saved IoU required")
    out: dict[str, Any] = dict(
        requested=requested,
        scored=len(records),
        failures=requested - sum(bool(r["valid"]) for r in records),
    )
    for name, cutoff in CUTOFFS:
        count = sum(bool(r["valid"]) and r["max_iou"] >= cutoff for r in records)
        out[name] = dict(
            successes=count, rate=count / requested, wilson95=wilson(count, requested)
        )
    count = sum(bool(r["valid"]) and bool(r["center"]) for r in records)
    out["center"] = dict(
        successes=count, rate=count / requested, wilson95=wilson(count, requested)
    )
    out["mean_max_iou"] = (
        sum(r["max_iou"] if r["valid"] else 0.0 for r in records) / requested
    )
    if any(
        out[a]["successes"] > out[b]["successes"]
        for (a, _), (b, _) in zip(CUTOFFS, CUTOFFS[1:])
    ):
        raise ValueError("nonmonotone placement rates")
    return out


def distribution(
    features: np.ndarray | None,
    reference: np.ndarray | None,
    baseline: np.ndarray | None,
    requested: int,
) -> dict[str, Any]:
    arrays = (features, reference, baseline)
    if any(
        a is None or a.ndim != 2 or len(a) != requested or not np.isfinite(a).all()
        for a in arrays
    ):
        return dict(
            available=False,
            reason="incomplete/nonfinite saved feature group; no filtering or model call",
            fid=None,
            kid=None,
            kid_excess=None,
        )
    assert features is not None and reference is not None and baseline is not None
    if features.shape != reference.shape or baseline.shape != reference.shape:
        return dict(
            available=False,
            reason="saved feature shapes differ",
            fid=None,
            kid=None,
            kid_excess=None,
        )
    value = kid(features, reference)
    return dict(
        available=True,
        feature_dimension=features.shape[1],
        n=requested,
        fid=frechet_distance(features, reference),
        kid=value,
        kid_excess=value - kid(baseline, reference),
    )


def aggregate(groups: list[dict[str, Any]]) -> dict[str, Any]:
    if not groups or len({g["seed"] for g in groups}) != len(groups):
        raise ValueError("nonempty unique seed groups required")
    n = sum(g["placement"]["requested"] for g in groups)
    statistics = {}
    pooled = {}
    for name in [*(name for name, _ in CUTOFFS), "center"]:
        statistics[name] = mean_std([g["placement"][name]["rate"] for g in groups])
        successes = sum(g["placement"][name]["successes"] for g in groups)
        pooled[name] = dict(
            successes=successes,
            requested=n,
            rate=successes / n,
            wilson95=wilson(successes, n),
        )
    statistics["mean_max_iou"] = mean_std(
        [g["placement"]["mean_max_iou"] for g in groups]
    )
    available = all(g["quality"]["available"] for g in groups)
    for name in ("fid", "kid", "kid_excess"):
        statistics[name] = (
            mean_std([g["quality"][name] for g in groups]) if available else None
        )
    return dict(
        requested=n,
        scored=sum(g["placement"]["scored"] for g in groups),
        failures=sum(g["placement"]["failures"] for g in groups),
        all_quality_available=available,
        statistics=statistics,
        pooled=pooled,
        per_seed=groups,
    )


class Inputs:
    """Authenticate original commit pointers before reading saved feature arrays."""

    def __init__(self) -> None:
        self.feature_errors: dict[str, str] = {}
        self.files: dict[str, str] = {}
        self.cache: dict[
            tuple[str, str], tuple[dict[str, Any], dict[str, Any], np.ndarray | None]
        ] = {}

    def checked(self, path: Path, expected: str | None = None) -> Path:
        path = path.resolve()
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError("saved input integrity mismatch: " + str(path))
        if str(path) in self.files and self.files[str(path)] != actual:
            raise ValueError("input changed during collection")
        self.files[str(path)] = actual
        return path

    def json(self, path: Path, expected: str | None = None) -> Any:
        return read(self.checked(path, expected))

    def unit(
        self, store: Store, key: str, anchors: dict[str, str], base: Path
    ) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
        identity = (str(store.root), key)
        if identity in self.cache:
            return self.cache[identity]
        for stage in ("generated", "scored"):
            pointer = store.path(key, f".{stage}.commit.json")
            anchor = anchors[str(pointer.relative_to(base))]
            self.checked(pointer, anchor)
        generated = store.load(key, "generated")
        scored = store.load(key, "scored")
        if generated is None or scored is None:
            raise ValueError("missing committed saved unit: " + key)
        # Store.load has authenticated every payload hash; retain them for final
        # before/after checking without another redundant read at this boundary.
        for stage in ("generated", "scored"):
            for suffix, expected in read(
                store.path(key, f".{stage}.commit.json")
            ).items():
                name = str(store.path(key, suffix).resolve())
                if name in self.files and self.files[name] != expected:
                    raise ValueError("conflicting source hash")
                self.files[name] = expected
        feature = None
        if scored["valid"]:
            try:
                with np.load(
                    store.path(key, ".features.npz"), allow_pickle=False
                ) as saved:
                    feature = saved["feature"].copy()
                if feature.shape != (2048,) or not np.isfinite(feature).all():
                    raise ValueError("invalid saved Inception avgpool2048 feature")
            except (ValueError, KeyError, OSError) as exc:
                self.feature_errors[str(store.path(key, ".features.npz"))] = str(exc)
                feature = None
        value = (generated, scored, feature)
        self.cache[identity] = value
        return value

    def verify(self) -> None:
        for name, expected in self.files.items():
            if digest(Path(name)) != expected:
                raise ValueError("input changed after analysis: " + name)


def evaluator_hash(value: dict[str, Any]) -> str:
    matches = [
        sha
        for name, sha in value["source"].items()
        if name.endswith("/layout/backends.py")
    ]
    if len(matches) != 1:
        raise ValueError("ambiguous frozen evaluator source")
    return matches[0]


def context(e11: Path, e12: Path, a8: Path) -> dict[str, Any]:
    inputs = Inputs()
    e11 = e11.resolve()
    e12 = e12.resolve()
    a8 = a8.resolve()
    public_a8 = inputs.json(
        Path("analysis/A8-e11-placement-reassessment/manifest.json")
    )
    inv = inputs.json(a8 / "inventory.json", public_a8["source_inventory_sha256"])
    inputs.checked(a8 / "report.json", public_a8["source_report_sha256"])
    public_gallery = inputs.json(
        Path("analysis/A8-e11-placement-reassessment/manual-review.json")
    )
    gallery = inputs.json(
        Path(public_gallery["full_manifest_path"]),
        public_gallery["full_manifest_sha256"],
    )
    old_e11 = Path(inv["original_root"])
    e11_anchors = {
        str(Path(name).relative_to(old_e11)): sha
        for name, sha in inv["sources"].items()
        if Path(name).is_relative_to(old_e11)
    }
    e11_fp = inputs.json(
        e11 / "images/fingerprint.json", e11_anchors["images/fingerprint.json"]
    )
    e11_store = Store(e11 / "images", e11_fp)
    old_e11_report = inputs.json(e11 / "report.json", e11_anchors["report.json"])
    public_e12 = inputs.json(
        Path("experiments/E12-pixart-student-baselines/final-report/manifest.json")
    )
    mapping = [RootMapping(Path(public_e12["full_runtime_manifest"]).parents[1], e12)]
    published_manifest = inputs.json(
        resolve_reference(public_e12["full_runtime_manifest"], mapping),
        public_e12["full_runtime_manifest_sha256"],
    )
    e12_anchors = published_manifest["input_hashes"]
    prepared = inputs.json(e12 / "prepared.json", e12_anchors["prepared.json"])
    teacher_fp = inputs.json(
        e12 / "teacher/fingerprint.json", e12_anchors["teacher/fingerprint.json"]
    )
    if teacher_fp != prepared["fingerprint"]:
        raise ValueError("E12 prepared/teacher fingerprint mismatch")
    evaluator = prepared["evaluator"]
    compatible = not (
        e11_fp["assets"]["inception_sha256"] != evaluator["inception_sha256"]
        or evaluator_hash(e11_fp["assets"]) != evaluator_hash(evaluator)
        or e11_fp["assets"]["versions"] != evaluator["versions"]
    )
    for name in ("detector", "clip"):
        if e11_fp["assets"]["model_sha256"][name] != evaluator["model_sha256"][name]:
            raise ValueError("frozen evaluators differ")
    manifest = inputs.json(
        Path("experiments/E11-pixart-window-response/prompt-manifest.json")
    )
    data = inputs.checked(
        Path("data/e11-pixart-prompts/development.jsonl"),
        manifest["output_sha256"]["development"],
    )
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    if len(rows) != 64 or len({r["image_id"] for r in rows}) != 64:
        raise ValueError("exact64 development rows required")
    if teacher_fp["config"]["seeds"] != list(MODEL_SEEDS) or teacher_fp["config"][
        "development_seeds"
    ] != list(SEEDS):
        raise ValueError("seed mapping differs")
    teacher = Store(e12 / "teacher", teacher_fp)
    students = {}
    for seed in MODEL_SEEDS:
        for arm in ("tdm", "gad"):
            relative = Path("student-images") / str(seed) / arm
            fp = inputs.json(
                e12 / relative / "fingerprint.json",
                e12_anchors[str(relative / "fingerprint.json")],
            )
            if {
                k: v for k, v in fp.items() if k != "model_pointer_sha256"
            } != teacher_fp:
                raise ValueError("student fingerprint differs")
            students[seed, arm] = Store(e12 / relative, fp)
    originals = {}
    for name in ("report.json", "teacher-report.json"):
        originals[name] = inputs.json(
            Path("experiments/E12-pixart-student-baselines/final-report") / name,
            public_e12["output_sha256"][name],
        )
    return dict(
        inputs=inputs,
        compatible=compatible,
        rows=rows,
        e11=e11,
        e12=e12,
        a8=a8,
        inv=inv,
        e11_anchors=e11_anchors,
        e12_anchors=e12_anchors,
        e11_store=e11_store,
        teacher=teacher,
        students=students,
        gallery=gallery,
        e11_report=old_e11_report,
        e12_reports=originals,
        extractor=dict(
            inception_sha256=evaluator["inception_sha256"],
            source_sha256=evaluator_hash(evaluator),
            versions=evaluator["versions"],
        ),
    )


def collect(ctx: dict[str, Any]) -> dict[str, Any]:
    inputs: Inputs = ctx["inputs"]
    rows = ctx["rows"]
    groups = {method: {} for method in LABELS}
    refs = {}
    baseline = {}
    a8_index = {u["key"]: u for u in ctx["inv"]["units"]}
    for base_seed in SEEDS:
        ref_features = []
        original_features = []
        for row in rows:
            for method, destination in (
                ("reference", ref_features),
                ("original", original_features),
            ):
                key = f"{base_seed}/{row['image_id']}/{method}"
                gen, score, feature = inputs.unit(
                    ctx["teacher"], key, ctx["e12_anchors"], ctx["e12"]
                )
                if gen["row"] != row:
                    raise ValueError("E12 reference row/prompt/target mismatch")
                destination.append(feature if gen["valid"] and score["valid"] else None)
        refs[base_seed] = (
            np.stack(ref_features) if all(x is not None for x in ref_features) else None
        )
        baseline[base_seed] = (
            np.stack(original_features)
            if all(x is not None for x in original_features)
            else None
        )
        paired_noise: dict[int, str] = {}
        for identifier in LABELS:
            metrics = []
            features = []
            experiment, method = identifier.split("_", 1)
            for row in rows:
                if experiment == "e11":
                    short = f"{base_seed}/{row['image_id']}/{method}"
                    gen, score, feature = inputs.unit(
                        ctx["e11_store"],
                        "development/" + short,
                        ctx["e11_anchors"],
                        ctx["e11"],
                    )
                    if (
                        gen.get("base_seed") != base_seed
                        or gen.get("model_seed")
                        != (9403, 9413, 9419)[SEEDS.index(base_seed)]
                    ):
                        raise ValueError("E11 model/base seed mapping mismatch")
                    unit = a8_index[short]
                    p = ctx["a8"] / "scores" / (short + ".json")
                    pointer = p.with_suffix(".commit.json")
                    record = inputs.json(
                        p, ctx["gallery"]["source_records"]["scores/" + short + ".json"]
                    )
                    pointer_value = inputs.json(
                        pointer,
                        ctx["gallery"]["source_records"][
                            "scores/" + short + ".commit.json"
                        ],
                    )
                    if pointer_value != dict(
                        sha256=digest(p),
                        fingerprint=ctx["inv"]["fingerprint"],
                        input_sha256=fingerprint(unit),
                    ):
                        raise ValueError("A8 detector score fingerprint/input mismatch")
                    if (
                        record["target"] != row["box_xyxy_512"]
                        or unit["prompt"] != row["prompt"]
                        or gen["pair_collection"]["row"] != row
                    ):
                        raise ValueError("E11 row/prompt/target mismatch")
                    valid = (
                        gen["valid"]
                        and score["valid"]
                        and record["status"] == "completed"
                    )
                    if bool(record["original_csr"]) != bool(score["csr"]):
                        raise ValueError("A8 original label mismatch")
                    detection = record["detections"]
                    saved = dict(record, csr=record["original_csr"])
                    noise = gen["pair_collection"]["initial_noise_sha256"]
                    label = unit["target_label"]
                    boxes, scores, labels = (
                        (detection[k] for k in ("boxes", "scores", "labels"))
                        if detection
                        else ([], [], [])
                    )
                else:
                    store = (
                        ctx["students"][MODEL_SEEDS[SEEDS.index(base_seed)], method]
                        if method in ("tdm", "gad")
                        else ctx["teacher"]
                    )
                    gen, score, feature = inputs.unit(
                        store,
                        f"{base_seed}/{row['image_id']}/{method}",
                        ctx["e12_anchors"],
                        ctx["e12"],
                    )
                    if (
                        gen["row"] != row
                        or gen["conditioning_row"]["box_xyxy_512"]
                        != row["box_xyxy_512"]
                    ):
                        raise ValueError("E12 row/target mismatch")
                    if (
                        not method.startswith("spatial")
                        and gen["conditioning_row"] != row
                    ):
                        raise ValueError("unexpected changed original prompt")
                    valid = gen["valid"] and score["valid"]
                    saved = score
                    noise = gen.get("initial_noise_sha256")
                    boxes = score.get("detector_boxes_xyxy_512", [])
                    scores = score.get("detector_scores", [])
                    labels = score.get("detector_labels", [])
                    label = score.get("target_detector_label", -1)
                if valid:
                    if (
                        row["image_id"] in paired_noise
                        and paired_noise[row["image_id"]] != noise
                    ):
                        raise ValueError("unpaired initial noise across methods")
                    paired_noise[row["image_id"]] = noise
                    record_geometry = geometry(
                        boxes, scores, labels, label, row["box_xyxy_512"], saved
                    )
                else:
                    record_geometry = dict(valid=False, max_iou=0.0, center=False)
                metrics.append(dict(record_geometry, image_id=row["image_id"]))
                features.append(feature if valid else None)
            groups[identifier][base_seed] = dict(
                records=metrics,
                features=np.stack(features)
                if all(x is not None for x in features)
                else None,
            )
    return dict(groups=groups, references=refs, baseline=baseline)


def original_method(ctx: dict[str, Any], identifier: str) -> dict[str, Any]:
    experiment, method = identifier.split("_", 1)
    if experiment == "e11":
        return ctx["e11_report"]["methods"][method]
    return ctx["e12_reports"][
        "report.json" if method in ("tdm", "gad") else "teacher-report.json"
    ]["methods"][method]


def runtime_environment() -> dict[str, Any]:
    """Record the numerical runtime, separately from historical feature extraction."""
    import torch

    return dict(
        python=platform.python_version(),
        versions={
            name: importlib.metadata.version(name) for name in ("numpy", "torch")
        },
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        thread_environment={
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "OMP_THREAD_LIMIT",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    )


def run(ctx: dict[str, Any], output: Path) -> dict[str, Any]:
    data = collect(ctx)
    inputs: Inputs = ctx["inputs"]
    code = {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("src/guidance_benchmark/core/execution_budget.py"),
            SPEC,
            Path("src/guidance_benchmark/pixart/student/metrics.py"),
            Path("src/guidance_benchmark/pixart/layout/metrics.py"),
        )
    }
    runtime = runtime_environment()
    identity = fingerprint(
        dict(
            inputs=inputs.files,
            runtime=runtime,
            code=code,
            cutoffs=CUTOFFS,
            reference="E12 independent-noise teacher",
            seeds=SEEDS,
        )
    )
    inventory = dict(
        fingerprint=identity,
        runtime=runtime,
        compatible=ctx.get("compatible", True),
        feature_errors=inputs.feature_errors,
        inputs=inputs.files,
        code=code,
        extractor=ctx["extractor"],
        methods=LABELS,
        seeds=list(SEEDS),
        rows=64,
    )
    path = output / "input-manifest.json"
    if path.exists() and read(path) != inventory:
        raise ValueError("analysis resume input/code/config mismatch")
    _atomic_json(inventory, path)
    methods = {}
    progress = 0
    for identifier, label in LABELS.items():
        groups = []
        old = original_method(ctx, identifier)
        for seed in SEEDS:
            path = output / "groups" / (identifier + f"-{seed}.json")
            pointer = path.with_suffix(".commit.json")
            if pointer.exists():
                if read(pointer) != dict(
                    sha256=digest(path),
                    fingerprint=identity,
                    method=identifier,
                    seed=seed,
                ):
                    raise ValueError("cached scorecard group integrity mismatch")
                group = read(path)
                if group.get("method") != identifier or group.get("seed") != seed:
                    raise ValueError("cached method/seed identity mismatch")
            else:
                value = data["groups"][identifier][seed]
                group = dict(
                    method=identifier,
                    seed=seed,
                    placement=placement(value["records"], 64),
                    quality=distribution(
                        value["features"],
                        data["references"][seed],
                        data["baseline"][seed],
                        64,
                    ),
                )
                if identifier.startswith("e11_") and not ctx.get("compatible", True):
                    group["quality"] = dict(
                        available=False,
                        reason="E11/E12 saved-feature extractors incompatible",
                        fid=None,
                        kid=None,
                        kid_excess=None,
                    )
                if not group["quality"]["available"]:
                    group["quality"]["feature_errors"] = inputs.feature_errors
                if identifier.startswith("e12_") and group["quality"]["available"]:
                    canonical = next(r for r in old["per_seed"] if r["seed"] == seed)
                    for new, previous in (
                        ("fid", "fid_teacher_reference"),
                        ("kid", "kid_teacher_reference"),
                        ("kid_excess", "kid_excess"),
                    ):
                        if not math.isclose(
                            group["quality"][new],
                            canonical[previous],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        ):
                            raise ValueError(
                                "E12 original distribution concordance failure: "
                                + identifier
                                + "/"
                                + new
                            )
                _atomic_json(group, path)
                _atomic_json(
                    dict(
                        sha256=digest(path),
                        fingerprint=identity,
                        method=identifier,
                        seed=seed,
                    ),
                    pointer,
                )
            groups.append(group)
            progress += 1
            _atomic_json(
                dict(
                    completed_groups=progress,
                    total_groups=len(LABELS) * len(SEEDS),
                    method=identifier,
                    seed=seed,
                ),
                output / "progress.json",
            )
        methods[identifier] = dict(
            label=label, **aggregate(groups), original_quality_result=old
        )
    inputs.verify()
    report = dict(
        status="completed"
        if all(m["all_quality_available"] for m in methods.values())
        else "partial",
        fingerprint=identity,
        reference="E12 original-caption independent-noise teacher; same64 rows/base seed for every method",
        methods=methods,
        cutoffs=[x for _, x in CUTOFFS],
        seeds=list(SEEDS),
        feature_dimension=2048,
        original_outcomes=dict(
            e11=ctx["e11_report"]["status"],
            e12=ctx["e12_reports"]["report.json"]["status"],
        ),
        original_gates_unchanged=True,
        diagnostic_only=True,
        real_model_calls=0,
        limitation="Teacher-reference torchvision ImageNet-Inception feature distances, not canonical real-image FID or individual realism.64images/seed,3seeds; descriptive uncertainty only. Original quality/gates unchanged.",
    )
    _atomic_json(report, output / "report.json")
    write_report(report, output / "report.md")
    return report


def write_report(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# A9 — placement and distribution-quality scorecard",
        "",
        report["limitation"],
        "",
        "All cutoffs refer to IoU, not the proportion of images. Correct-category detector confidence remains≥0.30. Values are mean±sample std over three seeds;192 requested images/method. All failures remain in placement denominators.",
        "",
        "| Method | IoU≥0.50 (%) | IoU≥0.30 (%) | IoU≥0.20 (%) | IoU≥0.15 (%) | Center (%) | Teacher-FID | Teacher-KID |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for value in report["methods"].values():
        cells = []
        for name in [*(n for n, _ in CUTOFFS), "center", "fid", "kid"]:
            stat = value["statistics"][name]
            if stat is None:
                cells.append("Unavailable")
                continue
            scale = 100 if name.startswith("iou_") or name == "center" else 1
            digits = 6 if name == "kid" else 3
            cells.append(
                f"{scale * stat['mean']:.{digits}f} ± {scale * stat['std']:.{digits}f}"
            )
        lines.append("| " + value["label"] + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Reference: " + report["reference"] + ".",
        "",
        "FID and KID use exactly the same saved feature reference for every row. Lower means closer to that teacher distribution. Negative unbiased KID estimates are valid. These metrics do not independently prove image realism, sensible rectangles or undistorted object proportions.",
        "",
        "E11 uses teacher continuation; E12 students use four sampling steps. This is not a matched-compute comparison or evidence of response integration into students.",
        "",
        "All10methods are retained with separate run lineages; visually/byte-identical teacher samples across experiments are not independent evidence. No checkpoint, sampler or example was selected by these new cutoffs.",
        "",
        "The official E11 IoU≥0.50 rule and original failed E11 outcome remain unchanged. Existing E12 baseline-quality eligibility is preserved. No new FID/KID pass threshold, winner, confirmation or integration decision is introduced; user manual review and a separately registered future decision remain necessary.",
        "",
        "Per-seed values/Wilson95 intervals,pooled counts,KID excess,feature compatibility,original quality results andinput hashes are in report.json/input-manifest.json. No model/detector inference,training,sampling,downloads or official/confirmation archive was used.",
    ]
    path.write_text("\n".join(lines) + "\n")


def validate_output(output: Path, sources: list[Path]) -> None:
    target = output.resolve()
    for source in sources:
        original = source.resolve()
        if (
            target == original
            or original in target.parents
            or target in original.parents
        ):
            raise ValueError(
                "analysis output must be separate from immutable originals"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "run"))
    parser.add_argument(
        "--e11",
        type=Path,
        default=Path("results/E11-pixart-window-response-policy-fix"),
    )
    parser.add_argument(
        "--e12", type=Path, default=Path("results/E12-pixart-student-baselines")
    )
    parser.add_argument(
        "--a8", type=Path, default=Path("results/A8-e11-placement-reassessment/final")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/A9-pixart-placement-quality-scorecard"),
    )
    parser.add_argument("--expected-commit")
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    if args.action == "inspect":
        ctx = context(args.e11, args.e12, args.a8)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("a9.inspect").info(
            json.dumps(
                dict(
                    methods=LABELS,
                    rows=len(ctx["rows"]),
                    extractor=ctx["extractor"],
                    metadata_anchors=len(ctx["inputs"].files),
                ),
                indent=2,
            )
        )
        return
    validate_output(args.output, [args.e11, args.e12, args.a8])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if not os.environ.get("JOB_ID") or args.expected_commit != commit or dirty:
        raise ValueError(
            "formal scorecard requires an immutable approved CPU execution"
        )
    environment = runtime_environment()
    initial_affinity = sorted(os.sched_getaffinity(0))
    resources = validate_execution_budget(
        args.desktop,
        int(os.environ.get("NSLOTS", "0")),
        initial_affinity,
        environment["torch_threads"],
        environment["torch_interop_threads"],
        "analysis",
    )
    metadata = dict(
        execution_type=resources["execution_type"],
        resources=resources,
        job_id=os.environ["JOB_ID"],
        project=os.environ.get("VERIFY_PROJECT"),
        commit=commit,
        tracked_dirty=False,
        host=platform.node(),
        runtime=runtime_environment(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        gpus=0,
        real_model_calls=0,
        status="running",
        start=datetime.now(timezone.utc).isoformat(),
    )
    _atomic_json(metadata, args.output / "run.json")
    started = time.monotonic()
    try:
        ctx = context(args.e11, args.e12, args.a8)
        result = run(ctx, args.output)
        if (
            sorted(os.sched_getaffinity(0)) != initial_affinity
            or runtime_environment() != environment
        ):
            raise ValueError("analysis CPU budget changed during execution")
        metadata["status"] = result["status"]
    except BaseException as exc:
        metadata.update(
            status="failed",
            error=dict(type=type(exc).__name__, message=str(exc)[:2000]),
        )
        raise
    finally:
        metadata.update(
            end=datetime.now(timezone.utc).isoformat(),
            runtime_seconds=time.monotonic() - started,
        )
        _atomic_json(metadata, args.output / "run.json")
    _atomic_json(
        dict(
            report_sha256=digest(args.output / "report.json"),
            report_md_sha256=digest(args.output / "report.md"),
            input_manifest_sha256=digest(args.output / "input-manifest.json"),
            run=metadata,
            original_inputs_unchanged=True,
        ),
        args.output / "manifest.json",
    )
    if result["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
