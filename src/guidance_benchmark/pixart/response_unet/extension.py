"""E19 addendum: matched TDM/GAD grid from a finished, frozen E19 replicate.

Reads the replicate's frozen report, selected `tdm_unet` weights and dev pairs
(read only, fingerprint-checked); writes only under its own extension root.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import mean_std
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.protocol import noise_seed as development_noise_seed
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.student.controls import collect_units, report_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap, per_image_iou
from guidance_benchmark.pixart.student_response import formal

METHODS = ("gad_plain", "gad_scalar", "gad_unet", "gad_transport_oracle", "tdm_box_nudge")
CONTRASTS = (
    ("gad_unet", "gad_scalar"),
    ("gad_unet", "gad_box_nudge"),
    ("tdm_unet", "tdm_box_nudge"),
    ("tdm_box_nudge", "gad_box_nudge"),
    ("gad_plain", "tdm_plain"),
)


def frozen_e19(e19_root: Path, fingerprint: dict[str, Any], device: str) -> tuple[dict[str, Any], Any]:
    report = Store(e19_root, fingerprint).frozen("replicate-report")
    if report is None or report.get("status") != "replicate_completed":
        raise ValueError("completed frozen E19 replicate report required")
    best = Artifacts(e19_root / "training" / "tdm_unet", fingerprint).read("best", "pt")
    if best is None or best["epoch"] != report["training"]["tdm_unet"]["selected_epoch"]:
        raise ValueError("E19 selected tdm_unet checkpoint does not match its report")
    return report, core.load_model(best["model"], best["config"]["width"], device)


def tdm_development(e19_root: Path, fingerprint: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    store = Artifacts(e19_root / "pairs", fingerprint)
    pairs = {}
    for row in rows:
        value = store.read(f"development/{row['image_id']}/0", "npz")
        if value is None:
            raise ValueError("E19 development pair missing: " + str(row["image_id"]))
        pair = {k: value[k] for k in core.KEEP}
        pair["record"] = json.loads(value["_metadata"].tobytes())
        if pair["record"]["row"] != row:
            raise ValueError("E19 development pair row mismatch")
        pairs[str(row["image_id"])] = pair
    return pairs


def gad_development(store: Artifacts, backend: Any, rows: list[dict[str, Any]], seed_base: int, tdm: dict[str, dict[str, Any]], stop: Callable[[], bool]) -> dict[str, dict[str, Any]]:
    """Teacher r* from GAD's own s674; same initial noise as the TDM dev pair."""
    pairs = {}
    for row in rows:
        if stop():
            raise InterruptedError("committed GAD pairs ready for resume")
        seed = development_noise_seed("development", seed_base, row)
        name = f"development/{row['image_id']}"
        value = store.read(name, "npz")
        if value is None:
            values, record = backend.collect_gad_pair(row, seed)
            record.update(row=row, seed=seed)
            value = {k: np.asarray(values[k], dtype=np.float32) for k in core.KEEP}
            value["_metadata"] = np.frombuffer(json.dumps(record, sort_keys=True, default=str).encode(), dtype=np.uint8)
            store.write(name, "npz", value)
        pair = {k: value[k] for k in core.KEEP}
        pair["record"] = json.loads(value["_metadata"].tobytes())
        if pair["record"]["row"] != row or pair["record"]["seed"] != seed:
            raise ValueError("GAD pair row/seed mismatch")
        if pair["record"]["initial_noise_sha256"] != tdm[str(row["image_id"])]["record"]["initial_noise_sha256"]:
            raise ValueError("GAD and TDM development pairs must share initial noise")
        pairs[str(row["image_id"])] = pair
    return pairs


def generator(method: str, backend: Any, pairs: dict[str, dict[str, Any]], correct: Callable[..., np.ndarray]) -> Callable[..., Any]:
    """Like E19's generator, but every live s674 is checked against its own student's pair."""

    def generate(row: dict[str, Any], seed: int, guided: bool, trace: bool) -> tuple[np.ndarray, dict[str, Any]]:
        if guided or trace:
            raise ValueError("student methods are never routed as guided teacher arms")
        pair = pairs.get(str(row["image_id"]))
        if pair is None:
            raise AlgorithmFailure("development_pair_unavailable")
        if pair["record"]["seed"] != seed:
            raise ValueError("development pair noise differs from evaluation noise")
        pixels, meta, live = backend.run_method(row, seed, method, correct, pair)
        if meta["initial_noise_sha256"] != pair["record"]["initial_noise_sha256"]:
            raise ValueError("live initial noise differs from cached pair")
        meta["state_check"] = assert_same(torch.from_numpy(live["state"]), torch.from_numpy(pair["state"]), "E19_extension_live_state674")
        if "correction" in live:
            meta["response_relative_mse"] = core.fit_metrics([live["correction"]], [pair["response"]])["relative_mse"]
        meta["method"] = method
        return pixels, meta

    return generate


def execute_extension(
    root: Path, cfg: dict[str, Any], index: int, rows: dict[str, list[dict[str, Any]]], fingerprint: dict[str, Any],
    backend: Any, evaluate: Callable[..., Any], secondary: Callable[..., float], device: str, stop: Callable[[], bool],
    e19_root: Path, e19_fingerprint: dict[str, Any], e14_teacher: Store,
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]
    report, model = frozen_e19(e19_root, e19_fingerprint, device)
    alpha = report["scalar_alpha_from_e14"]
    tdm = tdm_development(e19_root, e19_fingerprint, development)
    gad = gad_development(Artifacts(root / "gad_pairs", fingerprint), backend, development, rep["development_noise_seed"], tdm, stop)
    correct = core.make_corrector(alpha, {"tdm_unet": model}, report["statistics"], device)
    student = Store(root / "student", dict(fingerprint, scope="student"))
    for method in METHODS:
        pairs = gad if method.startswith("gad_") else tdm
        collect_units(student, development, seeds, (method,), generator(method, backend, pairs, correct), evaluate, secondary, stop)
    validate_store(root / "student", student.fingerprint, development, seeds, METHODS)
    formal.check_teacher_pairing(student, e14_teacher, development, seeds[0], METHODS)
    backend.validate_frozen()
    result = report_units(student, development, seeds, METHODS, e14_teacher)
    for method in METHODS:
        record = result["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = formal.cutoff_rates(student, development, seeds[0], method, cfg["iou_cutoffs"])
        record["per_image_iou"] = per_image_iou(student, development, seeds[0], method)
    out = dict(
        status="extension_completed", replicate=index, methods=result["methods"], metric_protocol=result["metric_protocol"],
        e19_fingerprint=e19_fingerprint, scalar_alpha_from_e14=alpha,
        gad_oracle_response_norm=float(np.mean([np.linalg.norm(p["response"]) for p in gad.values()])),
        row_ids=[r["image_id"] for r in development],
        scope="descriptive addendum; the primary E19 decision is unchanged",
    )
    Store(root, fingerprint).freeze("extension-report", out)
    return out


def aggregate_grid(main: list[dict[str, Any]], extension: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Descriptive 2-student grid over replicates; contrasts are not gates."""
    if len(main) != len(extension) or [r["replicate"] for r in main] != [r["replicate"] for r in extension]:
        raise ValueError("main and extension reports must cover the same replicates")
    if any(m["row_ids"] != e["row_ids"] for m, e in zip(main, extension)):
        raise ValueError("main and extension must share development rows")
    merged = [dict(m["methods"], **e["methods"]) for m, e in zip(main, extension)]
    teacher_clip = sum(r["teacher"]["original"]["per_seed"][0]["clip"] for r in main)

    def success(method: str) -> np.ndarray:
        return np.array([[v >= 0.5 for v in r[method]["per_seed"][0]["per_image_iou"]] for r in merged], dtype=float)

    summary = {}
    for method in merged[0]:
        per = [r[method]["per_seed"][0] for r in merged]
        row: dict[str, Any] = {f"iou_{c:.2f}": mean_std([p["iou_cutoffs"][f"iou_{c:.2f}"]["rate"] for p in per]) for c in cfg["iou_cutoffs"]}
        for field in ("placement_center", "clip", "kid_excess", "fid_teacher_reference", "generation_seconds_mean"):
            values = [p.get(field) for p in per]
            row[field] = mean_std(values) if all(v is not None for v in values) else None
        row["pooled_iou_050"] = float(success(method).mean())
        row["pooled_clip_ratio"] = sum(p["clip"] for p in per) / teacher_clip if teacher_clip > 0 else None
        row["complete"] = all(r[method]["complete"] for r in merged)
        summary[method] = row
    contrasts = {f"{a}-vs-{b}": paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"]) for a, b in CONTRASTS}
    return dict(summary=summary, contrasts=contrasts, replicates=[r["replicate"] for r in main], scope="descriptive addendum; not a gate")
