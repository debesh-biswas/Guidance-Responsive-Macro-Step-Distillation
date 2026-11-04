"""E18 orchestration: costate targets, adapter, methods, report and decision.

Backend-agnostic like E14: the GPU backend and CPU test fakes expose
`costate_target`, `run_method` and `validate_frozen`. E14 pair caches and the
E14 teacher store are read only; every E18 write goes under the E18 root.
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
from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response.protocol import inputs
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.student.controls import (
    collect_units,
    key,
    report_units,
    validate_store,
)
from guidance_benchmark.pixart.student_response import formal
from guidance_benchmark.pixart.student_response.core import fit

UNIT = Path("experiments/E18-learned-costate-push")
PUSH_METHODS = ("tdm_local_push", "tdm_costate", "tdm_costate_learned")


def config() -> dict[str, Any]:
    cfg = formal.load(UNIT / "config.json")
    methods = cfg["student_methods"]
    if any(m.endswith("guided") for m in methods) or not set(PUSH_METHODS) <= set(methods):
        raise ValueError("E18 method names invalid")
    return cfg


def replicate_config(cfg: dict[str, Any], index: int) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    if rep["index"] != index:
        raise ValueError("replicate index mismatch")
    return dict(
        unit="E18",
        replicate=index,
        adapter_seed=rep["adapter_seed"],
        **{k: cfg[k] for k in ("channels", "blocks", "epochs", "batch", "lr", "weight_decay", "clip")},
    )


def unit_direction(value: np.ndarray) -> np.ndarray:
    """Unit-RMS direction; a zero vector stays zero (no guidance signal)."""
    value = np.asarray(value, dtype=np.float32)
    rms = float(np.sqrt(np.mean(value.astype(np.float64) ** 2)))
    if not np.isfinite(rms):
        raise AlgorithmFailure("nonfinite_push_direction")
    return np.zeros_like(value) if rms <= 1e-12 else (value / (rms + 1e-8)).astype(np.float32)


def push(state: np.ndarray, direction: np.ndarray, eta: float) -> np.ndarray:
    """Same size rule as the teacher nudge: η · rms(state) · unit direction."""
    scale = max(float(np.sqrt(np.mean(np.asarray(state, dtype=np.float64) ** 2))), 1e-3)
    return (eta * scale * unit_direction(direction)).astype(np.float32)


class _NoNewPairs:
    """E14 pairs are frozen inputs: a missing pair is an error, never recollected."""

    def collect_student(self, row: dict[str, Any], seed: int) -> Any:
        raise ValueError("E14 pair cache missing for image " + str(row["image_id"]))


def read_e14_pairs(store: Artifacts, rows: dict[str, list[dict[str, Any]]], rep: dict[str, Any], stop: Callable[[], bool]) -> Any:
    groups, development, errors = formal.collect_pairs(store, _NoNewPairs(), rows, rep, stop)
    if errors:
        raise ValueError("E14 pair cache has failures: " + json.dumps(errors))
    return groups, development


def collect_targets(
    store: Artifacts,
    backend: Any,
    groups: dict[str, list[dict[str, Any]]],
    stop: Callable[[], bool],
    progress: Callable[[dict[str, Any]], None] = lambda value: None,
) -> dict[str, dict[str, Any]]:
    """Atomic per-row costate directions from the cached E14 s674."""
    targets: dict[str, dict[str, Any]] = {}
    total = sum(len(v) for v in groups.values())
    done = 0
    for phase in ("train", "development"):
        for pair in groups[phase]:
            if stop():
                raise InterruptedError("committed costate targets ready for resume")
            row = pair["record"]["row"]
            name = f"{phase}/{row['image_id']}"
            value = store.read(name, "npz")
            if value is None:
                direction, record = backend.costate_target(row, pair["state"])
                record.update(row=row, phase=phase)
                value = dict(
                    direction=unit_direction(direction),
                    _metadata=np.frombuffer(json.dumps(record, sort_keys=True).encode(), dtype=np.uint8),
                )
                store.write(name, "npz", value)
            record = json.loads(value["_metadata"].tobytes())
            if record["row"] != row or record["phase"] != phase:
                raise ValueError("costate target row/phase mismatch: " + name)
            targets[name] = dict(direction=value["direction"], record=record)
            done += 1
            progress(dict(stage="costate_targets", completed=done, requested=total))
    return targets


def training_pairs(groups: dict[str, list[dict[str, Any]]], targets: dict[str, dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    return [
        dict(state=p["state"], delta=p["delta"], response=targets[f"{phase}/{p['record']['row']['image_id']}"]["direction"])
        for p in groups[phase]
    ]


def load_model(state: dict[str, Any], rcfg: dict[str, Any], device: str) -> ResponseNet:
    model = ResponseNet(rcfg["channels"], rcfg["blocks"]).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def learned_direction(model: ResponseNet, state: np.ndarray, delta: np.ndarray, device: str) -> np.ndarray:
    x = torch.from_numpy(inputs(dict(state=state, delta=delta))).unsqueeze(0).to(device)
    with torch.no_grad():
        return unit_direction(model(x)[0].float().cpu().numpy())


def make_corrector(alpha: float, model: ResponseNet, device: str) -> Callable[..., np.ndarray]:
    """E14 methods return a t=449 correction; push methods return a 674 direction."""

    def correct(method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any]) -> np.ndarray:
        if method == "tdm_plain":
            return np.zeros_like(state)
        if method == "tdm_scalar":
            return alpha * delta
        if method == "tdm_transport_oracle":
            return pair["response"]
        if method == "tdm_local_push":
            return unit_direction(delta)
        if method == "tdm_costate_learned":
            return learned_direction(model, state, delta, device)
        raise ValueError("no registered corrector for " + method)

    return correct


def method_generator(method: str, backend: Any, pairs: dict[str, dict[str, Any]], correct: Callable[..., np.ndarray], eta: float) -> Callable[..., Any]:
    def generate(row: dict[str, Any], seed: int, guided: bool, trace: bool) -> tuple[np.ndarray, dict[str, Any]]:
        if guided or trace:
            raise ValueError("student methods are never routed as guided teacher arms")
        pair = pairs.get(str(row["image_id"]))
        if pair is None:
            raise AlgorithmFailure("development_pair_unavailable")
        if pair["record"]["seed"] != seed:
            raise ValueError("development pair noise differs from evaluation noise")
        pixels, meta, live = backend.run_method(row, seed, method, correct, pair, eta)
        if meta["initial_noise_sha256"] != pair["record"]["initial_noise_sha256"]:
            raise ValueError("live initial noise differs from cached E14 pair")
        if method.startswith("tdm_"):
            meta["state_check"] = assert_same(torch.from_numpy(live["state"]), torch.from_numpy(pair["state"]), "E18_live_state674")
        meta["method"] = method
        return pixels, meta

    return generate


def per_image_iou(store: Store, rows: list[dict[str, Any]], seed: int, method: str) -> list[float]:
    """Invalid or missing images count as IoU 0 (a placement failure)."""
    values = []
    for r in rows:
        s = store.load(key(seed, r, method), "scored")
        values.append(float(s["max_target_iou"]) if s and s.get("valid") else 0.0)
    return values


def execute_replicate(
    root: Path,
    cfg: dict[str, Any],
    index: int,
    rows: dict[str, list[dict[str, Any]]],
    fingerprint: dict[str, Any],
    backend: Any,
    evaluate: Callable[..., Any],
    secondary: Callable[..., float],
    device: str,
    stop: Callable[[], bool],
    e14_pairs: Artifacts,
    e14_teacher: Store,
    alpha: float,
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    rcfg = replicate_config(cfg, index)
    methods = tuple(cfg["student_methods"])
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]

    def progress(value: dict[str, Any]) -> None:
        from guidance_benchmark.core.io import _atomic_json

        _atomic_json(value, root / "progress.json")

    groups, dev_pairs = read_e14_pairs(e14_pairs, rows, rep, stop)
    targets = collect_targets(Artifacts(root / "costate", fingerprint), backend, groups, stop, progress)
    train = training_pairs(groups, targets, "train")
    dev = training_pairs(groups, targets, "development")
    full = fit(Artifacts(root / "training", fingerprint), rcfg, train, dev, device, stop=stop)
    if full["epoch"] != rcfg["epochs"]:
        raise ValueError("exact final epoch required")
    model = load_model(full["model"], rcfg, device)
    cosines = [
        float(np.mean(learned_direction(model, p["state"], p["delta"], device) * p["response"]))
        for p in dev
    ]
    correct = make_corrector(alpha, model, device)

    student = Store(root / "student", dict(fingerprint, scope="student"))
    for i, method in enumerate(methods):
        collect_units(student, development, seeds, (method,), method_generator(method, backend, dev_pairs, correct, cfg["push_eta"]), evaluate, secondary, stop)
        progress(dict(stage="methods", completed=i + 1, requested=len(methods)))
    validate_store(root / "student", student.fingerprint, development, seeds, methods)
    formal.check_teacher_pairing(student, e14_teacher, development, seeds[0], methods)
    backend.validate_frozen()
    report = report_units(student, development, seeds, methods, e14_teacher)
    teacher = report_units(e14_teacher, development, seeds, tuple(cfg["teacher_methods"]), e14_teacher)
    for method in methods:
        record = report["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = formal.cutoff_rates(student, development, seeds[0], method, cfg["iou_cutoffs"])
        record["per_image_iou"] = per_image_iou(student, development, seeds[0], method)
    result = dict(
        status="replicate_completed",
        replicate=index,
        seeds=rep,
        methods=report["methods"],
        teacher=teacher["methods"],
        metric_protocol=report["metric_protocol"],
        scalar_alpha_from_e14=alpha,
        training_history=full["history"],
        learned_vs_exact_cosine_dev=dict(mean=float(np.mean(cosines)), values=cosines),
        row_ids=[r["image_id"] for r in development],
        frozen_base_parameters_checked=True,
        scope="exploratory development signal; never a confirmed pass",
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int, seed: int) -> dict[str, float]:
    """a, b: replicates × rows success (0/1); resample rows, keep replicates paired."""
    diff = (a - b).mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, diff.size, size=(resamples, diff.size))
    stats = diff[draws].mean(axis=1)
    return dict(
        difference=float(diff.mean()),
        lower95=float(np.quantile(stats, 0.025)),
        upper95=float(np.quantile(stats, 0.975)),
    )


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E18 rule over the three replicate reports."""
    methods = cfg["student_methods"]
    complete = len(reports) == len(cfg["replicates"]) and all(
        r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in methods)
        for r in reports
    )
    if not complete:
        return dict(outcome="incomplete", gates=dict(complete=False), summary={})
    if len({tuple(r["row_ids"]) for r in reports}) != 1:
        raise ValueError("replicates must share development rows")

    def per(m: str, field: str) -> list[Any]:
        return [r["methods"][m]["per_seed"][0].get(field) for r in reports]

    def success(m: str, cutoff: float = 0.5) -> np.ndarray:
        return np.array([[v >= cutoff for v in r["methods"][m]["per_seed"][0]["per_image_iou"]] for r in reports], dtype=float)

    teacher_clip = sum(r["teacher"]["original"]["per_seed"][0]["clip"] for r in reports)
    summary: dict[str, Any] = {}
    for m in methods:
        row: dict[str, Any] = {}
        for field in ("csr", "placement_iou_030", "placement_center", "clip", "kid_excess", "fid_teacher_reference", "kid_teacher_reference", "generation_seconds_mean"):
            values = per(m, field)
            row[field] = mean_std(values) if all(v is not None for v in values) else None
        for c in cfg["iou_cutoffs"]:
            k = f"iou_{c:.2f}"
            row[k] = mean_std([r["methods"][m]["per_seed"][0]["iou_cutoffs"][k]["rate"] for r in reports])
        row["pooled_iou_050"] = float(success(m).mean())
        row["pooled_clip_ratio"] = sum(per(m, "clip")) / teacher_clip if teacher_clip > 0 else None
        summary[m] = row
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    comparisons = {
        "learned_vs_scalar": boot("tdm_costate_learned", "tdm_scalar"),
        "learned_vs_gad": boot("tdm_costate_learned", "gad_box_nudge"),
        "exact_vs_scalar": boot("tdm_costate", "tdm_scalar"),
        "exact_vs_local": boot("tdm_costate", "tdm_local_push"),
    }
    L = summary["tdm_costate_learned"]
    gates = dict(
        complete=True,
        above_scalar=comparisons["learned_vs_scalar"]["lower95"] > 0,
        at_least_gad=L["pooled_iou_050"] >= summary["gad_box_nudge"]["pooled_iou_050"],
        clip_quality=L["pooled_clip_ratio"] is not None and L["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
        kid_quality=L["kid_excess"] is not None and L["kid_excess"]["mean"] <= cfg["kid_allowance"],
    )
    outcome = "positive_exploratory_signal" if all(gates.values()) else "negative"
    return dict(
        outcome=outcome,
        gates=gates,
        comparisons=comparisons,
        learned_vs_exact_cosine_dev=mean_std([r["learned_vs_exact_cosine_dev"]["mean"] for r in reports]),
        summary=summary,
        scope="exploratory development signal only; confirmation/test data closed",
    )
