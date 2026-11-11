"""E19 orchestration: data, features, training, fit metrics, images, decision.

Backend-agnostic: the GPU backend and CPU test fakes expose `collect_pair`,
`run_method` and `validate_frozen`. E14's teacher store and dev pair cache are
read only; every E19 write goes under the E19 root.
"""

from __future__ import annotations
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.core.io import _atomic_json
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, box_mask
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.storage import Artifacts
from guidance_benchmark.pixart.response.trajectory import assert_same
from guidance_benchmark.pixart.response.protocol import noise_seed as development_noise_seed
from guidance_benchmark.pixart.response_unet.model import LayoutUNet
from guidance_benchmark.pixart.student.controls import collect_units, report_units, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap, per_image_iou
from guidance_benchmark.pixart.student_response import formal
from guidance_benchmark.pixart.student_response.core import rng, set_rng

UNIT = Path("experiments/E19-layout-aware-response-adapter")
TRAINED = {"tdm_unet": True, "tdm_unet_no_layout": False}  # trained model -> uses layout inputs
# Image methods that call a U-Net: method -> uses layout inputs. gad_unet is the
# addendum transfer test: the TDM-trained model applied to live GAD inputs.
UNET_METHODS = {**TRAINED, "gad_unet": True, "gad_unet_own": True, "gad_unet_transfer": True}  # E20 adds the last two
UNET_METHODS.update(tdm_unet_student_attn=True, tdm_unet_student_nudge=True, tdm_unet_no_nudge=True)  # E21
MODEL_OF = {"tdm_unet": "tdm_unet", "tdm_unet_no_layout": "tdm_unet_no_layout", "gad_unet": "tdm_unet"}
KEEP = ("state", "delta", "response", "attention")


def config() -> dict[str, Any]:
    cfg = formal.load(UNIT / "config.json")
    if any(m.endswith("guided") for m in cfg["student_methods"]) or not set(TRAINED) <= set(cfg["student_methods"]):
        raise ValueError("E19 method names invalid")
    return cfg


def train_config(cfg: dict[str, Any], index: int, layout: bool) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    if rep["index"] != index:
        raise ValueError("replicate index mismatch")
    return dict(
        unit="E19", replicate=index, layout=layout, adapter_seed=rep["adapter_seed"],
        **{k: cfg[k] for k in ("width", "epochs", "batch", "lr", "weight_decay", "clip")},
    )


def train_seed(base: int, k: int, row: dict[str, Any]) -> int:
    value = f"E19|train|{base}|{k}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 2**63


def plan(rows: dict[str, list[dict[str, Any]]], rep: dict[str, Any], cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any], int, int]]:
    """(split, row, k, seed) in fixed order; validation = every Nth train row."""
    items = []
    for i, row in enumerate(rows["train"]):
        split = "validation" if i % cfg["validation_every"] == 0 else "train"
        for k in range(cfg["noise_per_train_row"]):
            items.append((split, row, k, train_seed(rep["train_noise_seed"], k, row)))
    for row in rows["development"]:
        items.append(("development", row, 0, development_noise_seed("development", rep["development_noise_seed"], row)))
    return items


def collect_pairs(store: Artifacts, backend: Any, items: list[tuple[str, dict[str, Any], int, int]], stop: Callable[[], bool], progress: Callable[[dict[str, Any]], None] = lambda v: None) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Atomic per-pair cache; failures are recorded, never silently dropped."""
    groups: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "development": []}
    errors = []
    for n, (split, row, k, seed) in enumerate(items):
        if stop():
            raise InterruptedError("committed pairs ready for resume")
        name = f"{split}/{row['image_id']}/{k}"
        try:
            value = store.read(name, "npz")
            if value is None:
                values, record = backend.collect_pair(row, seed)
                record.update(row=row, split=split, k=k, seed=seed)
                value = {key: np.asarray(values[key], dtype=np.float32) for key in KEEP}
                value["_metadata"] = np.frombuffer(json.dumps(record, sort_keys=True, default=str).encode(), dtype=np.uint8)
                store.write(name, "npz", value)
            record = json.loads(value["_metadata"].tobytes())
            if record["row"] != row or record["split"] != split or record["seed"] != seed:
                raise ValueError("pair row/split/seed mismatch: " + name)
            pair = {key: value[key] for key in KEEP}
            pair["record"] = record
            groups[split].append(pair)
        except AlgorithmFailure as exc:
            errors.append(dict(split=split, image_id=row["image_id"], k=k, error=str(exc)))
        progress(dict(stage="pairs", completed=n + 1, requested=len(items), errors=len(errors)))
    return groups, errors


def check_development(groups: dict[str, list[dict[str, Any]]], e14: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Recollected dev pairs must reproduce E14's cached state and response."""
    worst = 0.0
    for pair in groups["development"]:
        old = e14[str(pair["record"]["row"]["image_id"])]
        if pair["record"]["initial_noise_sha256"] != old["record"]["initial_noise_sha256"]:
            raise ValueError("development noise differs from E14")
        assert_same(torch.from_numpy(pair["state"]), torch.from_numpy(old["state"]), "E19_dev_state_vs_E14")
        err = float(np.sqrt(np.mean((pair["response"] - old["response"]) ** 2)) / max(np.sqrt(np.mean(old["response"] ** 2)), 1e-6))
        if not err <= 1e-2:
            raise ValueError("development response differs from E14 cache")
        worst = max(worst, err)
    return dict(pairs=len(groups["development"]), max_relative_rms_response_difference=worst)


def box64(row: dict[str, Any]) -> np.ndarray:
    return box_mask(row["box_xyxy_512"], grid=64).numpy().reshape(64, 64).astype(np.float32)


def statistics(train: list[dict[str, Any]]) -> dict[str, float]:
    rms = lambda key: float(np.sqrt(np.mean([np.mean(np.asarray(p[key], dtype=np.float64) ** 2) for p in train])))
    return {key: max(rms(key), 1e-8) for key in KEEP}


def features(state: np.ndarray, delta: np.ndarray, attention: np.ndarray, row: dict[str, Any], stats: dict[str, float], layout: bool) -> np.ndarray:
    """10×64×64: normalised s674, δ674, box mask, attention (zeros without layout)."""
    if state.shape != (4, 64, 64) or delta.shape != state.shape or attention.shape != (64, 64):
        raise ValueError("4×64×64 state/delta and 64×64 attention required")
    box = box64(row) if layout else np.zeros((64, 64), np.float32)
    att = attention / stats["attention"] if layout else np.zeros((64, 64), np.float32)
    x = np.concatenate([state / stats["state"], delta / stats["delta"], box[None], att[None]]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite adapter features")
    return x


def tensors(pairs: list[dict[str, Any]], stats: dict[str, float], layout: bool, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not pairs:
        raise ValueError("nonempty pairs required")
    x = np.stack([features(p["state"], p["delta"], p["attention"], p["record"]["row"], stats, layout) for p in pairs])
    y = np.stack([p["response"] / stats["response"] for p in pairs]).astype(np.float32)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def train(store: Artifacts, tcfg: dict[str, Any], x: torch.Tensor, y: torch.Tensor, vx: torch.Tensor, vy: torch.Tensor, device: str, stop: Callable[[], bool]) -> dict[str, Any]:
    """Atomic `latest` checkpoint every epoch (validated resume) and `best` weights.

    Only two checkpoints are kept, so storage does not grow with epochs. The
    returned epoch is the lowest validation MSE (ties: earliest), matching `best`.
    """
    seed = tcfg["adapter_seed"] + (0 if tcfg["layout"] else 1)
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)
    model = LayoutUNet(tcfg["width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps = math.ceil(len(x) / tcfg["batch"]) * tcfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    history: list[dict[str, Any]] = []
    latest = store.read("latest", "pt")
    if latest is not None:
        if latest["config"] != tcfg or latest["epoch"] != len(latest["history"]):
            raise ValueError("resume config/history mismatch")
        history = latest["history"]
        model.load_state_dict(latest["model"], strict=True)
        opt.load_state_dict(latest["optimizer"])
        sched.load_state_dict(latest["scheduler"])
        set_rng(latest["rng"], device)
    for epoch in range(len(history) + 1, tcfg["epochs"] + 1):
        if stop():
            raise InterruptedError("checkpoint ready before next epoch")
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        model.train()
        total = 0.0
        for idx in order.split(tcfg["batch"]):
            idx = idx.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (model(x[idx]) - y[idx]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            val = float(sum(float((model(vx[i:i + 64]) - vy[i:i + 64]).square().sum()) for i in range(0, len(vx), 64)) / vy.numel())
        if not math.isfinite(val):
            raise ValueError("nonfinite validation loss")
        improved = not history or val < min(h["validation_mse"] for h in history)
        history.append(dict(epoch=epoch, train_mse=total / len(x), validation_mse=val))
        if improved:
            store.write("best", "pt", dict(epoch=epoch, config=tcfg, model=model.state_dict()))
        store.write("latest", "pt", dict(
            epoch=epoch, config=tcfg, model=model.state_dict(), optimizer=opt.state_dict(),
            scheduler=sched.state_dict(), rng=rng(device), history=history,
        ))
    if len(history) != tcfg["epochs"]:
        raise ValueError("training did not reach the registered epoch count")
    best = min(history, key=lambda h: (h["validation_mse"], h["epoch"]))["epoch"]
    chosen = store.read("best", "pt")
    if chosen is None or chosen["epoch"] != best or chosen["config"] != tcfg:
        raise ValueError("best checkpoint does not match the validation history")
    return dict(epoch=best, model=chosen["model"], history=history)


def load_model(state: dict[str, Any], width: int, device: str) -> LayoutUNet:
    model = LayoutUNet(width).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def predict(model: LayoutUNet, state: np.ndarray, delta: np.ndarray, attention: np.ndarray, row: dict[str, Any], stats: dict[str, float], layout: bool, device: str) -> np.ndarray:
    x = torch.from_numpy(features(state, delta, attention, row, stats, layout)).unsqueeze(0).to(device)
    with torch.no_grad():
        return (model(x)[0].float().cpu().numpy() * stats["response"]).astype(np.float32)


def fit_metrics(predictions: list[np.ndarray], targets: list[np.ndarray]) -> dict[str, float]:
    rel, cos, ratio = [], [], []
    for p, t in zip(predictions, targets):
        p, t = p.astype(np.float64).ravel(), t.astype(np.float64).ravel()
        nt, np_ = np.linalg.norm(t), np.linalg.norm(p)
        rel.append(float(np.sum((p - t) ** 2) / max(nt**2, 1e-12)))
        cos.append(float(p @ t / max(nt * np_, 1e-12)))
        ratio.append(float(np_ / max(nt, 1e-12)))
    return dict(relative_mse=float(np.mean(rel)), cosine=float(np.mean(cos)), norm_ratio=float(np.mean(ratio)), count=len(rel))


def evaluate_fit(groups: dict[str, list[dict[str, Any]]], models: dict[str, LayoutUNet], stats: dict[str, float], alpha: float, device: str) -> dict[str, Any]:
    result = {}
    for split in ("validation", "development"):
        pairs = groups[split]
        targets = [p["response"] for p in pairs]
        row = dict(
            scalar=fit_metrics([alpha * p["delta"] for p in pairs], targets),
            identity=fit_metrics([p["delta"] for p in pairs], targets),
        )
        for method, layout in TRAINED.items():
            row[method] = fit_metrics([predict(models[method], p["state"], p["delta"], p["attention"], p["record"]["row"], stats, layout, device) for p in pairs], targets)
        result[split] = row
    return result


def make_corrector(alpha: float, models: dict[str, LayoutUNet], stats: dict[str, float], device: str) -> Callable[..., np.ndarray]:
    """t=449 corrections; U-Net methods also receive the row and live attention."""

    def correct(method: str, state: np.ndarray, delta: np.ndarray, pair: dict[str, Any], row: dict[str, Any] | None = None, attention: np.ndarray | None = None) -> np.ndarray:
        if method in ("tdm_plain", "gad_plain"):
            return np.zeros_like(state)
        if method in ("tdm_scalar", "gad_scalar"):
            return alpha * delta
        if method in ("tdm_transport_oracle", "gad_transport_oracle"):
            return pair["response"]
        if method in UNET_METHODS:
            if row is None or attention is None:
                raise ValueError("U-Net correction needs the row and live attention")
            return predict(models[MODEL_OF[method]], state, delta, attention, row, stats, UNET_METHODS[method], device)
        raise ValueError("no registered corrector for " + method)

    return correct


def method_generator(method: str, backend: Any, pairs: dict[str, dict[str, Any]], correct: Callable[..., np.ndarray]) -> Callable[..., Any]:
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
        if method.startswith("tdm_"):
            meta["state_check"] = assert_same(torch.from_numpy(live["state"]), torch.from_numpy(pair["state"]), "E19_live_state674")
        if "correction" in live:
            meta["response_relative_mse"] = fit_metrics([live["correction"]], [pair["response"]])["relative_mse"]
        meta["method"] = method
        return pixels, meta

    return generate


def execute_replicate(
    root: Path, cfg: dict[str, Any], index: int, rows: dict[str, list[dict[str, Any]]], fingerprint: dict[str, Any],
    backend: Any, evaluate: Callable[..., Any], secondary: Callable[..., float], device: str, stop: Callable[[], bool],
    e14_development: dict[str, dict[str, Any]], e14_teacher: Store, alpha: float,
) -> dict[str, Any]:
    rep = cfg["replicates"][index]
    methods = tuple(cfg["student_methods"])
    seeds = [rep["development_noise_seed"]]
    development = rows["development"]

    def progress(value: dict[str, Any]) -> None:
        _atomic_json(value, root / "progress.json")

    groups, errors = collect_pairs(Artifacts(root / "pairs", fingerprint), backend, plan(rows, rep, cfg), stop, progress)
    if errors:
        _atomic_json(errors, root / "pair-errors.json")
    if not groups["train"] or not groups["validation"] or len(groups["development"]) != len(development):
        raise ValueError("insufficient pairs: " + json.dumps(errors)[:2000])
    dev_check = check_development(groups, e14_development)
    stats = statistics(groups["train"])
    x, y = tensors(groups["train"], stats, True, device)
    vx, vy = tensors(groups["validation"], stats, True, device)
    models, training = {}, {}
    for method, layout in TRAINED.items():
        if not layout:
            x[:, 8:] = 0
            vx[:, 8:] = 0
        tcfg = train_config(cfg, index, layout)
        full = train(Artifacts(root / "training" / method, fingerprint), tcfg, x, y, vx, vy, device, stop)
        models[method] = load_model(full["model"], cfg["width"], device)
        training[method] = dict(selected_epoch=full["epoch"], history=full["history"])
        progress(dict(stage="training", method=method, selected_epoch=full["epoch"]))
    del x, y, vx, vy
    fit = evaluate_fit(groups, models, stats, alpha, device)
    _atomic_json(dict(fit=fit, training=training, statistics=stats), root / "fit.json")
    dev_pairs = {str(p["record"]["row"]["image_id"]): p for p in groups["development"]}
    correct = make_corrector(alpha, models, stats, device)
    student = Store(root / "student", dict(fingerprint, scope="student"))
    for i, method in enumerate(methods):
        collect_units(student, development, seeds, (method,), method_generator(method, backend, dev_pairs, correct), evaluate, secondary, stop)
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
        status="replicate_completed", replicate=index, seeds=rep, methods=report["methods"], teacher=teacher["methods"],
        metric_protocol=report["metric_protocol"], scalar_alpha_from_e14=alpha, fit=fit, training=training,
        statistics=stats, development_check=dev_check, pair_errors=errors,
        pair_counts={k: len(v) for k, v in groups.items()}, row_ids=[r["image_id"] for r in development],
        frozen_base_parameters_checked=True, scope="exploratory development signal; never a confirmed pass",
    )
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


def summarize(reports: list[dict[str, Any]], methods: Any, cfg: dict[str, Any]) -> tuple[dict[str, Any], Callable[[str], np.ndarray]]:
    """Per-method mean±std over replicates, and a replicates × rows IoU≥0.50 success getter."""
    from guidance_benchmark.pixart.layout.metrics import mean_std

    def per(m: str, field: str) -> list[Any]:
        return [r["methods"][m]["per_seed"][0].get(field) for r in reports]

    def success(m: str) -> np.ndarray:
        return np.array([[v >= 0.5 for v in r["methods"][m]["per_seed"][0]["per_image_iou"]] for r in reports], dtype=float)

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
    return summary, success


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E19 rule over the three replicate reports."""
    methods = cfg["student_methods"]
    complete = len(reports) == len(cfg["replicates"]) and all(
        r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in methods) for r in reports
    )
    if not complete:
        return dict(outcome="incomplete", gates=dict(complete=False), summary={})
    if len({tuple(r["row_ids"]) for r in reports}) != 1:
        raise ValueError("replicates must share development rows")
    from guidance_benchmark.pixart.layout.metrics import mean_std

    summary, success = summarize(reports, methods, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    comparisons = {
        "unet_vs_scalar": boot("tdm_unet", "tdm_scalar"),
        "unet_vs_gad": boot("tdm_unet", "gad_box_nudge"),
        "unet_vs_no_layout": boot("tdm_unet", "tdm_unet_no_layout"),
    }
    U = summary["tdm_unet"]
    gates = dict(
        complete=True,
        above_scalar=comparisons["unet_vs_scalar"]["lower95"] > 0,
        at_least_gad=U["pooled_iou_050"] >= summary["gad_box_nudge"]["pooled_iou_050"],
        clip_quality=U["pooled_clip_ratio"] is not None and U["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
        kid_quality=U["kid_excess"] is not None and U["kid_excess"]["mean"] <= cfg["kid_allowance"],
    )
    fit = {split: {m: mean_std([r["fit"][split][m]["cosine"] for r in reports]) for m in ("scalar", *TRAINED)} for split in ("validation", "development")}
    return dict(
        outcome="positive_exploratory_signal" if all(gates.values()) else "negative",
        gates=gates, comparisons=comparisons, fit_cosine=fit, summary=summary,
        scope="exploratory development signal only; confirmation/test data closed",
    )
