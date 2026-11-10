"""E21: the E19 U-Net with student-side attention and nudge inputs (TDM).

E19 pairs (s674, teacher δ674, r*) are read only. The student's attention
and δ674 are computed per pair with the student in place of the teacher; the
box-energy rule, layers and η are unchanged.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, nudge
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.backend import LayoutBackend
from guidance_benchmark.pixart.student.controls import collect_units, report_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap, per_image_iou
from guidance_benchmark.pixart.student_response import formal

UNIT = Path("experiments/E21-teacher-free-response-inputs")
# method -> (attention source, nudge source)
VARIANTS = {
    "tdm_unet_student_attn": ("student", "teacher"),
    "tdm_unet_student_nudge": ("student", "student"),
    "tdm_unet_no_nudge": ("student", "none"),
}
LIVE = (*VARIANTS, "tdm_student_box_nudge")
E19_METHODS = ("tdm_plain", "tdm_scalar", "tdm_unet")
PRIMARY = ("tdm_unet_student_nudge", "tdm_unet_no_nudge")


class StudentInputs(LayoutBackend):
    """Routes `attention_map` / `first_nudge` to the student for the current method."""

    sources = ("teacher", "teacher")

    def _student(self, fn: Callable[..., Any], *args: Any) -> Any:
        teacher, self.model = self.model, self.student
        try:
            return fn(*args)
        finally:
            self.model = teacher

    def attention_map(self, row: dict[str, Any], state: torch.Tensor) -> np.ndarray:
        if self.sources[0] == "student":
            return self._student(super().attention_map, row, state)
        return super().attention_map(row, state)

    def student_nudge(self, row: dict[str, Any], state: torch.Tensor) -> torch.Tensor:
        _, objective, _, _ = self._student(self.functions, row)  # closures bind the student
        updated, _ = self._student(nudge, state, lambda v: objective(v, 674), 0.06)
        return (updated.float() - state.float()).half()

    def first_nudge(self, row: dict[str, Any], state: torch.Tensor) -> torch.Tensor:
        if self.sources[1] == "none":
            return torch.zeros_like(state)
        if self.sources[1] == "student":
            return self.student_nudge(row, state)
        return super().first_nudge(row, state)

    def run_method(self, row: dict[str, Any], seed: int, method: str, correct: Any, pair: dict[str, Any]) -> Any:
        self.sources = ("student", "student") if method == "tdm_student_box_nudge" else VARIANTS[method]
        try:
            return super().run_method(row, seed, "tdm_box_nudge" if method == "tdm_student_box_nudge" else method, correct, pair)
        finally:
            self.sources = ("teacher", "teacher")

    def student_inputs(self, row: dict[str, Any], state: np.ndarray) -> dict[str, np.ndarray]:
        x = torch.from_numpy(state).unsqueeze(0).cuda().half()
        self.sources = ("student", "student")
        try:
            return dict(attention=self.attention_map(row, x), delta=self.student_nudge(row, x)[0].float().cpu().numpy())
        finally:
            self.sources = ("teacher", "teacher")


class _ReadOnly:
    def collect_pair(self, row: dict[str, Any], seed: int) -> Any:
        raise AlgorithmFailure("pair_not_in_e19")


def with_student_inputs(store: Artifacts, backend: Any, groups: dict[str, list[dict[str, Any]]], stop: Callable[[], bool]) -> None:
    """Adds `student_attention` and `student_delta` to every pair (atomic per-pair cache)."""
    for split, pairs in groups.items():
        for p in pairs:
            if stop():
                raise InterruptedError("committed student inputs ready for resume")
            row = p["record"]["row"]
            name = f"{split}/{row['image_id']}/{p['record'].get('k', 0)}"
            value = store.read(name, "npz")
            if value is None:
                value = {k: np.asarray(v, np.float32) for k, v in backend.student_inputs(row, p["state"]).items()}
                store.write(name, "npz", value)
            p["student_attention"], p["student_delta"] = value["attention"], value["delta"]


def variant_pairs(pairs: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    _, source = VARIANTS[method]
    out = []
    for p in pairs:
        q = dict(p, attention=p["student_attention"])
        q["delta"] = {"teacher": p["delta"], "student": p["student_delta"], "none": np.zeros_like(p["delta"])}[source]
        out.append(q)
    return out


def make_corrector(models: dict[str, Any], stats: dict[str, dict[str, float]], device: str) -> Callable[..., np.ndarray]:
    def correct(method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any], row: dict[str, Any] | None = None, attention: np.ndarray | None = None) -> np.ndarray:
        if method not in VARIANTS:
            raise ValueError("no registered corrector for " + method)
        if row is None or attention is None:
            raise ValueError("U-Net correction needs the row and live attention")
        return core.predict(models[method], state, delta, attention, row, stats[method], True, device)

    return correct


def execute(
    root: Path, cfg: dict[str, Any], index: int, rows: dict[str, list[dict[str, Any]]], fingerprint: dict[str, Any],
    backend: Any, evaluate: Callable[..., Any], secondary: Callable[..., float], device: str, stop: Callable[[], bool],
    e19_root: Path, e19_fingerprint: dict[str, Any], e14_teacher: Store,
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]
    e19 = Store(e19_root, e19_fingerprint).frozen("replicate-report")
    if e19 is None or e19.get("status") != "replicate_completed":
        raise ValueError("completed frozen E19 replicate report required")

    def progress(value: dict[str, Any]) -> None:
        _atomic_json(value, root / "progress.json")

    groups, errors = core.collect_pairs(Artifacts(e19_root / "pairs", e19_fingerprint), _ReadOnly(), core.plan(rows, rep, cfg), stop)
    ids = lambda es: sorted((e["split"], e["image_id"], e["k"]) for e in es)
    if ids(errors) != ids(e19["pair_errors"]):  # only E19's own recorded failures may be missing
        raise ValueError("E19 pair store differs from its report")
    with_student_inputs(Artifacts(root / "student_inputs", fingerprint), backend, groups, stop)
    progress(dict(stage="student_inputs", completed=sum(len(v) for v in groups.values())))
    models, stats, training = {}, {}, {}
    for method in VARIANTS:
        train = variant_pairs(groups["train"], method)
        stats[method] = core.statistics(train)
        x, y = core.tensors(train, stats[method], True, device)
        vx, vy = core.tensors(variant_pairs(groups["validation"], method), stats[method], True, device)
        tcfg = dict(core.train_config(cfg, index, True), unit="E21", variant=method)
        full = core.train(Artifacts(root / "training" / method, fingerprint), tcfg, x, y, vx, vy, device, stop)
        del x, y, vx, vy
        models[method] = core.load_model(full["model"], cfg["width"], device)
        training[method] = dict(selected_epoch=full["epoch"], history=full["history"])
        progress(dict(stage="training", method=method, selected_epoch=full["epoch"]))
    correct = make_corrector(models, stats, device)
    fit = {}
    for split in ("validation", "development"):
        fit[split] = {}
        for m in VARIANTS:
            pairs = variant_pairs(groups[split], m)
            fit[split][m] = core.fit_metrics([correct(m, p["state"], p["delta"], p, p["record"]["row"], p["attention"]) for p in pairs], [p["response"] for p in pairs])
    _atomic_json(dict(fit=fit, training={m: t["selected_epoch"] for m, t in training.items()}), root / "fit.json")
    dev_pairs = {str(p["record"]["row"]["image_id"]): p for p in groups["development"]}
    student = Store(root / "student", dict(fingerprint, scope="student"))
    for i, method in enumerate(LIVE):
        collect_units(student, development, seeds, (method,), core.method_generator(method, backend, dev_pairs, correct), evaluate, secondary, stop)
        progress(dict(stage="methods", completed=i + 1, requested=len(LIVE)))
    validate_store(root / "student", student.fingerprint, development, seeds, LIVE)
    formal.check_teacher_pairing(student, e14_teacher, development, seeds[0], LIVE)
    backend.validate_frozen()
    report = report_units(student, development, seeds, LIVE, e14_teacher)
    for method in LIVE:
        record = report["methods"][method]["per_seed"][0]
        record["iou_cutoffs"] = formal.cutoff_rates(student, development, seeds[0], method, cfg["iou_cutoffs"])
        record["per_image_iou"] = per_image_iou(student, development, seeds[0], method)
    if e19["row_ids"] != [r["image_id"] for r in development]:
        raise ValueError("E19 development rows differ")
    methods = dict(report["methods"], **{m: e19["methods"][m] for m in E19_METHODS})
    result = dict(
        status="replicate_completed", replicate=index, seeds=rep, methods=methods, teacher=e19["teacher"],
        metric_protocol=report["metric_protocol"], fit=fit, training=training, statistics=stats,
        pair_counts={k: len(v) for k, v in groups.items()}, row_ids=e19["row_ids"],
        e19_methods_read_only=list(E19_METHODS), scope="exploratory development signal; never a confirmed pass",
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E21 rule: A and B each against E19's tdm_scalar."""
    methods = (*LIVE, *E19_METHODS)
    complete = len(reports) == len(cfg["replicates"]) and all(
        r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in methods) for r in reports
    )
    if not complete:
        return dict(outcome="incomplete", outcomes={}, summary={})
    if len({tuple(r["row_ids"]) for r in reports}) != 1:
        raise ValueError("replicates must share development rows")
    summary, success = core.summarize(reports, methods, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    outcomes = {}
    for m in PRIMARY:
        s, vs = summary[m], boot(m, "tdm_scalar")
        gates = dict(
            above_scalar=vs["lower95"] > 0,
            clip_quality=s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
            kid_quality=s["kid_excess"] is not None and s["kid_excess"]["mean"] <= cfg["kid_allowance"],
        )
        outcomes[m] = dict(outcome="positive_exploratory_signal" if all(gates.values()) else "negative", gates=gates, vs_scalar=vs)
    secondary = {f"{m}-tdm_unet": boot(m, "tdm_unet") for m in VARIANTS}
    secondary["tdm_unet_student_nudge-tdm_student_box_nudge"] = boot("tdm_unet_student_nudge", "tdm_student_box_nudge")
    return dict(
        outcome={m: o["outcome"] for m, o in outcomes.items()}, outcomes=outcomes, secondary=secondary, summary=summary,
        selected_epochs={m: [r["training"][m]["selected_epoch"] for r in reports] for m in VARIANTS},
        scope="exploratory: two primary tests, no multiplicity correction; dev prompts reused since E14",
    )
