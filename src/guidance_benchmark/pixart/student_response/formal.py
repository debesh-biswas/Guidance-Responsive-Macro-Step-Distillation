"""E14 formal student-state response adapter: one replicate per SCC allocation.

Orchestration here is backend-agnostic: the real GPU backend (`FormalBackend`)
and CPU test fakes expose the same three calls (`collect_student`,
`run_method`, `control`). All units are atomic and resumable; nothing is
selected by images or development metrics.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import mean_std, wilson
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.model import ResponseNet
from guidance_benchmark.pixart.response.protocol import (
    inputs,
    scalar_fit,
    noise_seed as development_noise_seed,
)
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.student.controls import (
    collect_units,
    report_units,
    validate_store,
)
from guidance_benchmark.pixart.student_response.core import fit

UNIT = Path("experiments/E14-student-response-training")


def load(path: Path, expected: str | None = None) -> Any:
    if expected is not None and digest(path) != expected:
        raise ValueError("input integrity mismatch: " + str(path))
    return json.loads(path.read_text())


def config() -> dict[str, Any]:
    cfg = load(UNIT / "config.json")
    if any(m.endswith("guided") for m in cfg["student_methods"]):
        raise ValueError("student method names must not end in 'guided'")
    if cfg["response_methods"] != cfg["student_methods"][:5]:
        raise ValueError("response methods must be the first five student methods")
    return cfg


def replicate_config(cfg: dict[str, Any], index: int) -> dict[str, Any]:
    """Exact dict passed to `fit`; its equality is checked on every resume."""
    rep = cfg["replicates"][index]
    if rep["index"] != index:
        raise ValueError("replicate index mismatch")
    return dict(
        unit="E14",
        replicate=index,
        adapter_seed=rep["adapter_seed"],
        **{
            k: cfg[k]
            for k in (
                "channels",
                "blocks",
                "epochs",
                "batch",
                "lr",
                "weight_decay",
                "clip",
            )
        },
    )


def train_noise_seed(base: int, row: dict[str, Any]) -> int:
    value = f"E14|train|{base}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def pair_key(phase: str, row: dict[str, Any]) -> str:
    return f"{phase}/{row['image_id']}"


def collect_pairs(
    store: Artifacts,
    backend: Any,
    rows: dict[str, list[dict[str, Any]]],
    rep: dict[str, Any],
    stop: Callable[[], bool],
    progress: Callable[[dict[str, Any]], None] = lambda value: None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Atomic per-pair cache. Failures are recorded, never silently dropped."""
    groups: dict[str, list[dict[str, Any]]] = {"train": [], "development": []}
    development: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    requested = sum(len(v) for v in rows.values())
    done = 0
    for phase in ("train", "development"):
        for row in rows[phase]:
            if stop():
                raise InterruptedError("committed pairs ready for resume")
            key = pair_key(phase, row)
            seed = (
                train_noise_seed(rep["train_noise_seed"], row)
                if phase == "train"
                else development_noise_seed(
                    "development", rep["development_noise_seed"], row
                )
            )
            try:
                value = store.read(key, "npz")
                if value is None:
                    value, record = backend.collect_student(row, seed)
                    record.update(row=row, phase=phase, seed=seed)
                    value["_metadata"] = np.frombuffer(
                        json.dumps(record, sort_keys=True).encode(), dtype=np.uint8
                    )
                    store.write(key, "npz", value)
                record = json.loads(value["_metadata"].tobytes())
                if record["row"] != row or record["phase"] != phase or record["seed"] != seed:
                    raise ValueError("pair row/phase/seed mismatch: " + key)
                value = {k: v for k, v in value.items() if k != "_metadata"}
                value["record"] = record
                groups[phase].append(value)
                if phase == "development":
                    development[str(row["image_id"])] = value
            except AlgorithmFailure as exc:
                errors.append(dict(phase=phase, image_id=row["image_id"], error=str(exc)))
            done += 1
            progress(dict(stage="pairs", completed=done, requested=requested, errors=errors))
    return groups, development, errors


def train_adapter(
    root: Path,
    fingerprint: dict[str, Any],
    rcfg: dict[str, Any],
    train: list[dict[str, Any]],
    development: list[dict[str, Any]],
    device: str,
    stop: Callable[[], bool],
) -> dict[str, Any]:
    """Exact final epoch; per-epoch checkpoints resume with validated config/history."""
    full = fit(Artifacts(root / "training", fingerprint), rcfg, train, development, device, stop=stop)
    if full["epoch"] != rcfg["epochs"]:
        raise ValueError("exact final epoch required")
    return full


def load_model(state: dict[str, Any], rcfg: dict[str, Any], device: str) -> ResponseNet:
    model = ResponseNet(rcfg["channels"], rcfg["blocks"]).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def make_corrector(
    alpha: float,
    learned: ResponseNet,
    device: str,
) -> Callable[[str, np.ndarray, np.ndarray, dict[str, Any]], np.ndarray]:
    """Correction added at t=449 from live [s674, δ674]; oracle uses cached r*."""

    def correct(
        method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any]
    ) -> np.ndarray:
        if method == "tdm_plain":
            return np.zeros_like(state)
        if method == "tdm_identity":
            return delta
        if method == "tdm_scalar":
            return alpha * delta
        if method == "tdm_transport_oracle":
            return pair["response"]
        if method == "tdm_learned":
            x = torch.from_numpy(inputs(dict(state=state, delta=delta))).unsqueeze(0)
            with torch.no_grad():
                return learned(x.to(device))[0].float().cpu().numpy()
        raise ValueError("no registered correction for " + method)

    return correct


def method_generator(
    method: str,
    backend: Any,
    pairs: dict[str, dict[str, Any]],
    correct: Callable[..., np.ndarray],
    response_methods: tuple[str, ...],
) -> Callable[..., tuple[np.ndarray, dict[str, Any]]]:
    def generate(
        row: dict[str, Any], seed: int, guided: bool, trace: bool
    ) -> tuple[np.ndarray, dict[str, Any]]:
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
        if method.startswith("tdm_"):
            # Deterministic forwards: the live s674 must be the cached pair state.
            meta["state_check"] = assert_same(
                torch.from_numpy(live["state"]),
                torch.from_numpy(pair["state"]),
                "E14_live_state674",
            )
        if "delta" in live and method.startswith("tdm_"):
            error = np.abs(live["delta"] - pair["delta"])
            meta["delta_check"] = dict(
                max_abs_error=float(error.max()),
                rms_error=float(np.sqrt(np.mean(error**2))),
            )
        if method in response_methods:
            meta["response_mse"] = float(np.mean((live["correction"] - pair["response"]) ** 2))
        meta["method"] = method
        return pixels, meta

    return generate


def check_teacher_pairing(
    student: Store, teacher: Store, rows: list[dict[str, Any]], seed: int, methods: tuple[str, ...]
) -> None:
    """Every valid student image must share initial noise with teacher `original`."""
    from guidance_benchmark.pixart.student.controls import key

    for r in rows:
        ref = teacher.load(key(seed, r, "original"), "generated")
        for m in methods:
            meta = student.load(key(seed, r, m), "generated")
            if ref and ref["valid"] and meta and meta["valid"] and meta["initial_noise_sha256"] != ref["initial_noise_sha256"]:
                raise ValueError("student/teacher noise pairing changed: " + key(seed, r, m))


def cutoff_rates(store: Store, rows: list[dict[str, Any]], seed: int, method: str, cutoffs: list[float]) -> dict[str, Any]:
    from guidance_benchmark.pixart.student.controls import key

    scores = [store.load(key(seed, r, method), "scored") for r in rows]
    count = len(rows)
    result = {}
    for c in cutoffs:
        hits = sum(bool(s and s.get("valid") and float(s.get("max_target_iou", 0.0)) >= c) for s in scores)
        result[f"iou_{c:.2f}"] = dict(rate=hits / count, hits=hits, count=count, wilson95=wilson(hits, count))
    return result


def response_summary(store: Store, rows: list[dict[str, Any]], seed: int, method: str) -> dict[str, Any]:
    from guidance_benchmark.pixart.student.controls import key

    values = []
    for r in rows:
        meta = store.load(key(seed, r, method), "generated")
        if meta and meta.get("valid") and "response_mse" in meta:
            values.append(meta["response_mse"])
    return dict(
        mean=float(np.mean(values)) if len(values) == len(rows) else None,
        count=len(values),
        requested=len(rows),
    )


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
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    rcfg = replicate_config(cfg, index)
    methods = tuple(cfg["student_methods"])
    teacher_methods = tuple(cfg["teacher_methods"])
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]

    def progress(value: dict[str, Any]) -> None:
        _atomic_json(value, root / "progress.json")

    teacher_store = Store(root / "teacher", dict(fingerprint, scope="teacher"))
    collect_units(teacher_store, development, seeds, teacher_methods, backend.control, evaluate, secondary, stop)
    progress(dict(stage="teacher", completed=len(development) * len(teacher_methods)))

    pair_store = Artifacts(root / "pairs", fingerprint)
    groups, dev_pairs, pair_errors = collect_pairs(pair_store, backend, rows, rep, stop, progress)
    if not groups["train"] or not groups["development"]:
        raise ValueError("no usable training or development pairs: " + json.dumps(pair_errors))
    alpha = scalar_fit(groups["train"])
    full = train_adapter(root, fingerprint, rcfg, groups["train"], groups["development"], device, stop)
    learned = load_model(full["model"], rcfg, device)
    correct = make_corrector(alpha, learned, device)

    student_store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in methods:
        collect_units(
            student_store,
            development,
            seeds,
            (method,),
            method_generator(method, backend, dev_pairs, correct, tuple(cfg["response_methods"])),
            evaluate,
            secondary,
            stop,
        )
        progress(dict(stage="methods", completed=methods.index(method) + 1, requested=len(methods)))
    validate_store(root / "student", student_store.fingerprint, development, seeds, methods)
    validate_store(root / "teacher", teacher_store.fingerprint, development, seeds, teacher_methods)
    check_teacher_pairing(student_store, teacher_store, development, seeds[0], methods)
    backend.validate_frozen()
    report = report_units(student_store, development, seeds, methods, teacher_store)
    teacher_report = report_units(teacher_store, development, seeds, teacher_methods, teacher_store)
    for method in methods:
        record = report["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = cutoff_rates(student_store, development, seeds[0], method, cfg["iou_cutoffs"])
        if method in cfg["response_methods"]:
            record["response_mse"] = response_summary(student_store, development, seeds[0], method)
    result = dict(
        status="replicate_completed",
        replicate=index,
        seeds=rep,
        methods=report["methods"],
        teacher=teacher_report["methods"],
        metric_protocol=report["metric_protocol"],
        scalar_alpha=alpha,
        training_history=full["history"],
        pair_counts=dict(train=len(groups["train"]), development=len(groups["development"])),
        pair_errors=pair_errors,
        frozen_base_parameters_checked=True,
        scope="exploratory development signal; never a confirmed response pass",
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E14 decision rule over the three replicate reports."""
    methods = cfg["student_methods"]
    complete = len(reports) == len(cfg["replicates"]) and all(
        r.get("status") == "replicate_completed"
        and all(r["methods"][m]["complete"] for m in methods)
        for r in reports
    )

    def per(method: str, field: str) -> list[Any]:
        return [r["methods"][method]["per_seed"][0].get(field) for r in reports]

    def mse(method: str) -> list[Any]:
        return [r["methods"][method]["per_seed"][0]["response_mse"]["mean"] for r in reports]

    summary: dict[str, Any] = {}
    if complete:
        for m in methods:
            row = {}
            for field in ("csr", "placement_iou_030", "placement_center", "clip", "kid_excess", "fid_teacher_reference", "kid_teacher_reference", "generation_seconds_mean"):
                values = per(m, field)
                row[field] = mean_std(values) if all(v is not None for v in values) else None
            for c in cfg["iou_cutoffs"]:
                k = f"iou_{c:.2f}"
                row[k] = mean_std([r["methods"][m]["per_seed"][0]["iou_cutoffs"][k]["rate"] for r in reports])
            if m in cfg["response_methods"]:
                row["response_mse"] = mean_std(mse(m))
            teacher_clip = sum(r["teacher"]["original"]["per_seed"][0]["clip"] for r in reports)
            row["pooled_clip_ratio"] = sum(per(m, "clip")) / teacher_clip if teacher_clip > 0 else None
            summary[m] = row
    gates: dict[str, Any] = dict(complete=complete)
    if complete:
        L, S = summary["tdm_learned"], summary["tdm_scalar"]
        gates.update(
            mse_below_scalar=L["response_mse"]["mean"] < S["response_mse"]["mean"],
            csr_above_scalar=L["csr"]["mean"] > S["csr"]["mean"],
            clip_quality=L["pooled_clip_ratio"] is not None and L["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
            kid_quality=L["kid_excess"] is not None and L["kid_excess"]["mean"] <= cfg["kid_allowance"],
        )
        headroom = summary["tdm_transport_oracle"]["csr"]["mean"] > summary["tdm_plain"]["csr"]["mean"]
        positive = all(gates[g] for g in ("mse_below_scalar", "csr_above_scalar", "clip_quality", "kid_quality"))
        outcome = "positive_exploratory_signal" if positive else (
            "negative" if headroom else "negative_no_demonstrated_headroom"
        )
        gates["oracle_headroom"] = headroom
    else:
        outcome = "incomplete"
    return dict(
        outcome=outcome,
        gates=gates,
        summary=summary,
        scope="exploratory development signal only; never a confirmed response pass; E11 remains failed",
    )
