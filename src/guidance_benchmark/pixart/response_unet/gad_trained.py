"""E20: the E19 layout U-Net trained on the GAD student's own pairs.

Same rows, seeds, model and training as E19; only the student differs. The
E19 TDM-trained U-Net and E19 extension GAD dev pairs are read only.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.protocol import scalar_fit
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.extension import frozen_e19, generator
from guidance_benchmark.pixart.student.controls import collect_units, report_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap, per_image_iou
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E20-gad-trained-response-adapter")
METHODS = ("gad_plain", "gad_box_nudge", "gad_scalar_own", "gad_unet_own", "gad_unet_transfer", "gad_transport_oracle")
CONTRASTS = (("gad_unet_own", "gad_scalar_own"), ("gad_unet_own", "gad_unet_transfer"))


class GadPairs:
    """Backend view whose `collect_pair` returns GAD-student pairs."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def collect_pair(self, row: dict[str, Any], seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        return self.backend.collect_gad_pair(row, seed)


def check_against_e19(development: list[dict[str, Any]], store: Artifacts) -> int:
    """Recollected GAD dev pairs must equal the E19 extension's (same GPU type, deterministic)."""
    for pair in development:
        image_id = pair["record"]["row"]["image_id"]
        old = store.read(f"development/{image_id}", "npz")
        if old is None:
            raise ValueError(f"E19 extension GAD pair missing: {image_id}")
        for k in ("state", "response"):
            assert_same(torch.from_numpy(pair[k]), torch.from_numpy(old[k]), f"E20_dev_{k}_vs_E19_extension")
    return len(development)


def make_corrector(alpha: float, own: Any, own_stats: dict[str, float], transfer: Any, transfer_stats: dict[str, float], device: str) -> Callable[..., np.ndarray]:
    """Each U-Net uses the normalisation statistics of the pairs it was trained on."""

    def correct(method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any], row: dict[str, Any] | None = None, attention: np.ndarray | None = None) -> np.ndarray:
        if method == "gad_plain":
            return np.zeros_like(state)
        if method == "gad_scalar_own":
            return alpha * delta
        if method == "gad_transport_oracle":
            return pair["response"]
        if method in ("gad_unet_own", "gad_unet_transfer"):
            if row is None or attention is None:
                raise ValueError("U-Net correction needs the row and live attention")
            model, stats = (own, own_stats) if method == "gad_unet_own" else (transfer, transfer_stats)
            return core.predict(model, state, delta, attention, row, stats, True, device)
        raise ValueError("no registered corrector for " + method)

    return correct


def execute(
    root: Path, cfg: dict[str, Any], index: int, rows: dict[str, list[dict[str, Any]]], fingerprint: dict[str, Any],
    backend: Any, evaluate: Callable[..., Any], secondary: Callable[..., float], device: str, stop: Callable[[], bool],
    e19_root: Path, e19_fingerprint: dict[str, Any], e19x_root: Path, e19x_fingerprint: dict[str, Any], e14_teacher: Store,
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]

    def progress(value: dict[str, Any]) -> None:
        _atomic_json(value, root / "progress.json")

    groups, errors = core.collect_pairs(Artifacts(root / "pairs", fingerprint), GadPairs(backend), core.plan(rows, rep, cfg), stop, progress)
    if errors:
        _atomic_json(errors, root / "pair-errors.json")
    if not groups["train"] or not groups["validation"] or len(groups["development"]) != len(development):
        raise ValueError("insufficient pairs: " + json.dumps(errors)[:2000])
    checked = check_against_e19(groups["development"], Artifacts(e19x_root / "gad_pairs", e19x_fingerprint))
    alpha = scalar_fit(groups["train"])
    stats = core.statistics(groups["train"])
    x, y = core.tensors(groups["train"], stats, True, device)
    vx, vy = core.tensors(groups["validation"], stats, True, device)
    tcfg = dict(core.train_config(cfg, index, True), unit="E20")
    full = core.train(Artifacts(root / "training" / "gad_unet_own", fingerprint), tcfg, x, y, vx, vy, device, stop)
    del x, y, vx, vy
    own = core.load_model(full["model"], cfg["width"], device)
    e19_report, transfer = frozen_e19(e19_root, e19_fingerprint, device)
    correct = make_corrector(alpha, own, stats, transfer, e19_report["statistics"], device)
    fit = {}
    for split in ("validation", "development"):
        pairs = groups[split]
        targets = [p["response"] for p in pairs]
        ask = lambda m: [correct(m, p["state"], p["delta"], p, p["record"]["row"], p["attention"]) for p in pairs]
        fit[split] = {m: core.fit_metrics(ask(m), targets) for m in ("gad_scalar_own", "gad_unet_own", "gad_unet_transfer")}
    _atomic_json(dict(fit=fit, alpha=alpha, selected_epoch=full["epoch"]), root / "fit.json")
    dev_pairs = {str(p["record"]["row"]["image_id"]): p for p in groups["development"]}
    student = Store(root / "student", dict(fingerprint, scope="student"))
    for i, method in enumerate(METHODS):
        collect_units(student, development, seeds, (method,), generator(method, backend, dev_pairs, correct), evaluate, secondary, stop)
        progress(dict(stage="methods", completed=i + 1, requested=len(METHODS)))
    validate_store(root / "student", student.fingerprint, development, seeds, METHODS)
    formal.check_teacher_pairing(student, e14_teacher, development, seeds[0], METHODS)
    backend.validate_frozen()
    report = report_units(student, development, seeds, METHODS, e14_teacher)
    teacher = report_units(e14_teacher, development, seeds, tuple(cfg["teacher_methods"]), e14_teacher)
    for method in METHODS:
        record = report["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = formal.cutoff_rates(student, development, seeds[0], method, cfg["iou_cutoffs"])
        record["per_image_iou"] = per_image_iou(student, development, seeds[0], method)
    result = dict(
        status="replicate_completed", replicate=index, seeds=rep, methods=report["methods"], teacher=teacher["methods"],
        metric_protocol=report["metric_protocol"], gad_alpha=alpha, fit=fit,
        training=dict(selected_epoch=full["epoch"], history=full["history"]), statistics=stats,
        development_pairs_checked=checked, pair_errors=errors, pair_counts={k: len(v) for k, v in groups.items()},
        row_ids=[r["image_id"] for r in development], scope="exploratory development signal; never a confirmed pass",
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E20 rule over the three replicate reports."""
    complete = len(reports) == len(cfg["replicates"]) and all(
        r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in METHODS) for r in reports
    )
    if not complete:
        return dict(outcome="incomplete", gates=dict(complete=False), summary={})
    if len({tuple(r["row_ids"]) for r in reports}) != 1:
        raise ValueError("replicates must share development rows")
    summary, success = core.summarize(reports, METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    primary = boot("gad_unet_own", "gad_box_nudge")
    U = summary["gad_unet_own"]
    gates = dict(
        complete=True,
        above_gad_nudge=primary["lower95"] > 0,
        clip_quality=U["pooled_clip_ratio"] is not None and U["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
        kid_quality=U["kid_excess"] is not None and U["kid_excess"]["mean"] <= cfg["kid_allowance"],
    )
    return dict(
        outcome="positive_exploratory_signal" if all(gates.values()) else "negative",
        gates=gates, primary=primary, secondary={f"{a}-{b}": boot(a, b) for a, b in CONTRASTS},
        gad_alpha=[r["gad_alpha"] for r in reports], selected_epochs=[r["training"]["selected_epoch"] for r in reports],
        summary=summary, scope="exploratory development signal only; confirmation/test data closed",
    )
