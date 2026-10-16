"""Registered E5 training and fresh confirmation for a fixed hidden guidance policy."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

from guidance_benchmark.core.source_paths import source_path

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from guidance_benchmark.core.io import (
    _atomic_json,
    _atomic_npz,
    _atomic_text,
    file_sha256,
)
from guidance_benchmark.disk.control import window_boundaries
from guidance_benchmark.disk.data import save_target_archive
from guidance_benchmark.disk.evaluation import evaluate_predictions
from guidance_benchmark.disk.guidance import position_loss
from guidance_benchmark.disk.response import (
    load_response,
    predict_response,
    train_structure_aware_response,
)
from guidance_benchmark.disk.teacher import load_teacher
from guidance_benchmark.core.devices import select_device

LOGGER = logging.getLogger(__name__)
METHODS = ("unguided", "identity", "scalar", "learned", "oracle")
METRICS = (
    "response_mse_to_oracle",
    "constraint_satisfaction_rate",
    "valid_image_rate",
    "position_error_valid_mean",
    "disk_iou_valid_mean",
    "radius_valid_mean",
    "main_component_fraction_mean",
)


@dataclass(frozen=True)
class WindowConfig:
    """Resolved E5 protocol; small overrides are reserved for synthetic tests."""

    steps: int = 50
    total_strength: float = 1600.0
    loss_weights: tuple[float, ...] = (0.0, 0.1, 0.3, 1.0)
    epochs: int = 20
    batch_size: int = 128
    base_channels: int = 32
    learning_rate: float = 0.001
    train_limit: int | None = None
    development_count: int = 200
    train_seed: int = 101
    development_seed: int = 103
    model_seed: int = 41
    confirmation_count: int = 1000
    target_seed: int = 9909
    confirmation_seeds: tuple[int, ...] = (83, 89, 97)

    def validate(self) -> None:
        window_boundaries("long", self.steps)
        if (
            min(
                self.epochs,
                self.batch_size,
                self.development_count,
                self.confirmation_count,
                self.base_channels,
            )
            < 1
        ):
            raise ValueError("counts, epochs, and channels must be positive")
        if self.train_limit is not None and self.train_limit < 1:
            raise ValueError("train_limit must be positive")
        if not self.loss_weights or any(
            not np.isfinite(w) or w < 0 for w in self.loss_weights
        ):
            raise ValueError("loss weights must be finite and nonnegative")
        if not np.isfinite(self.total_strength) or self.total_strength <= 0:
            raise ValueError("total strength must be positive and finite")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        if not self.confirmation_seeds or len(set(self.confirmation_seeds)) != len(
            self.confirmation_seeds
        ):
            raise ValueError("confirmation seeds must be distinct and nonempty")


def event(status: str, **details: object) -> None:
    LOGGER.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": status,
                **details,
            },
            allow_nan=False,
        )
    )


def window_pairs(
    model: nn.Module,
    *,
    targets: torch.Tensor,
    steps: int,
    intervention_time: float,
    guidance_strength: float,
    device: torch.device,
    seed: int,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Paired trajectories; input delta is the first impulse, never accumulated change.

    `guidance_strength` is the total window strength. Both paths share noise
    and the prefix; all subsequent guided impulses affect only the target.
    """
    boundaries = window_boundaries("long", steps)
    if intervention_time != 0.16 or batch_size < 1:
        raise ValueError("E5 requires intervention time 0.16 and positive batch size")
    if targets.ndim != 2 or targets.shape[1] != 2 or len(targets) < 1:
        raise ValueError("targets must have nonempty shape (N, 2)")
    noise = torch.randn(
        (len(targets), 1, 32, 32), generator=torch.Generator().manual_seed(seed)
    )
    return _pairs_from_noise(
        model, targets, noise, boundaries, steps, guidance_strength, device, batch_size
    )


def _pairs_from_noise(
    model: nn.Module,
    targets: torch.Tensor,
    noise: torch.Tensor,
    boundaries: tuple[int, ...],
    steps: int,
    total_strength: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    model.eval()
    step_size = 1.0 / steps
    output: dict[str, list[torch.Tensor]] = {
        name: [] for name in ("state", "delta", "unguided", "guided", "response")
    }
    for start in range(0, len(targets), batch_size):
        unguided = noise[start : start + batch_size].to(device)
        guided = unguided.clone()
        batch_targets = targets[start : start + batch_size].to(
            device=device, dtype=guided.dtype
        )
        for index in range(steps):
            times = torch.full((len(guided),), (index + 0.5) * step_size, device=device)
            with torch.no_grad():
                unguided = unguided + step_size * model(unguided, times)
                guided = guided + step_size * model(guided, times)
            boundary = index + 1
            if boundary in boundaries:
                state = guided.detach().requires_grad_(True)
                tau = boundary / steps
                time = torch.full((len(state),), tau, device=device)
                clean = state + (1 - tau) * model(state, time)
                loss = position_loss(clean, batch_targets) * len(state)
                (gradient,) = torch.autograd.grad(loss, state)
                change = -(total_strength / len(boundaries)) * gradient
                if boundary == boundaries[0]:
                    output["state"].append(state[:, 0].detach().cpu().clone())
                    output["delta"].append(change[:, 0].detach().cpu())
                guided = (state + change).detach()
        output["unguided"].append(unguided[:, 0].detach().cpu())
        output["guided"].append(guided[:, 0].detach().cpu())
        output["response"].append((guided - unguided)[:, 0].detach().cpu())
    return {name: torch.cat(values) for name, values in output.items()}


class PairCache:
    """Atomic batch cache with input/configuration and file-integrity validation."""

    def __init__(
        self,
        root: Path,
        provenance: dict[str, object],
        ids_by_seed: dict[int, np.ndarray],
    ) -> None:
        self.root = root
        self.provenance = provenance
        self.ids_by_seed = ids_by_seed

    def __call__(
        self,
        model: nn.Module,
        *,
        targets: torch.Tensor,
        steps: int,
        intervention_time: float,
        guidance_strength: float,
        device: torch.device,
        seed: int,
        batch_size: int = 128,
    ) -> dict[str, torch.Tensor]:
        if intervention_time != 0.16:
            raise ValueError("E5 input time must be 0.16")
        boundaries = window_boundaries("long", steps)
        values = targets.detach().cpu().numpy()
        ids = self.ids_by_seed[seed]
        if len(ids) != len(values) or len(values) < 1:
            raise ValueError("pair target/ID count mismatch or empty input")
        config = json.loads(
            json.dumps(
                {
                    "provenance": self.provenance,
                    "seed": seed,
                    "steps": steps,
                    "time": intervention_time,
                    "total_strength": guidance_strength,
                    "batch_size": batch_size,
                    "count": len(values),
                    "targets_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                    "ids_sha256": hashlib.sha256(ids.astype("U").tobytes()).hexdigest(),
                }
            )
        )
        root = self.root / f"seed-{seed}"
        path = root / "manifest.json"
        manifest = {"config": config, "completed": {}}
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest["config"] != config:
                raise ValueError("pair cache configuration/input hash mismatch")
        _atomic_json(manifest, path)
        noise = torch.randn(
            (len(targets), 1, 32, 32), generator=torch.Generator().manual_seed(seed)
        )
        collected: dict[str, list[torch.Tensor]] = {}
        for start in range(0, len(targets), batch_size):
            end = min(start + batch_size, len(targets))
            unit = root / f"batch-{start:06d}.npz"
            key = str(start)
            if key in manifest["completed"]:
                if not unit.exists() or file_sha256(unit) != manifest["completed"][key]:
                    raise ValueError("pair cache artifact hash mismatch")
                with np.load(unit, allow_pickle=False) as saved:
                    if not np.array_equal(
                        saved["targets"], values[start:end]
                    ) or not np.array_equal(saved["sample_ids"], ids[start:end]):
                        raise ValueError("cached target/ID mismatch")
                    pairs = {
                        name: torch.from_numpy(saved[name].copy())
                        for name in ("state", "delta", "unguided", "guided", "response")
                    }
                event("pair_batch_reused", seed=seed, start=start, end=end)
            else:
                event("pair_batch_started", seed=seed, start=start, end=end)
                try:
                    pairs = _pairs_from_noise(
                        model,
                        targets[start:end],
                        noise[start:end],
                        boundaries,
                        steps,
                        guidance_strength,
                        device,
                        batch_size,
                    )
                    _atomic_npz(
                        unit,
                        targets=values[start:end],
                        sample_ids=ids[start:end],
                        **{name: value.numpy() for name, value in pairs.items()},
                    )
                    manifest["completed"][key] = file_sha256(unit)
                    _atomic_json(manifest, path)
                    event("pair_batch_completed", seed=seed, start=start, end=end)
                except Exception as error:
                    event(
                        "pair_batch_failed",
                        seed=seed,
                        start=start,
                        error_type=type(error).__name__,
                    )
                    raise
            for name, value in pairs.items():
                if (
                    value.shape != (end - start, 32, 32)
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(
                        "cached pair has invalid shape or nonfinite values"
                    )
                collected.setdefault(name, []).append(value)
        return {name: torch.cat(values) for name, values in collected.items()}


def confirmation_targets(
    path: Path, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create atomically or validate full deterministic contents, including coordinates."""
    expected = (
        np.random.default_rng(seed)
        .uniform(0.25, 0.75, size=(count, 2))
        .astype(np.float32)
    )
    ids = np.array([f"e5-confirmation-{index:06d}" for index in range(count)])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".pending.npz")
        save_target_archive(temporary, count=count, seed=seed, prefix="e5-confirmation")
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as archive:
        if (
            str(archive["split"]) != "e5-confirmation"
            or int(archive["seed"]) != seed
            or not np.array_equal(archive["targets"], expected)
            or not np.array_equal(archive["sample_ids"], ids)
        ):
            raise ValueError(
                "E5 confirmation archive differs from its deterministic protocol"
            )
    return expected, ids


def decision_rule(
    aggregate: dict[str, dict[str, dict[str, float | None]]],
) -> dict[str, bool]:
    learned, scalar = aggregate["learned"], aggregate["scalar"]
    mse_l, mse_s = learned[METRICS[0]]["mean"], scalar[METRICS[0]]["mean"]
    csr_l, csr_s = learned[METRICS[1]]["mean"], scalar[METRICS[1]]["mean"]
    val_l, val_s = learned[METRICS[2]]["mean"], scalar[METRICS[2]]["mean"]
    if any(
        v is None or not np.isfinite(v)
        for v in (mse_l, mse_s, csr_l, csr_s, val_l, val_s)
    ):
        raise ValueError("primary confirmation metrics must be finite")
    result = {
        "response_mse_below_scalar": mse_l < mse_s,
        "csr_above_scalar": csr_l > csr_s,
        "validity_within_scalar_margin": val_l >= val_s - 0.02,
    }
    return result | {"passed": all(result.values())}


def evaluate_seed(
    pairs: dict[str, torch.Tensor],
    model: nn.Module,
    scalar: float,
    targets: np.ndarray,
    ids: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    corrections = {
        "unguided": torch.zeros_like(pairs["response"]),
        "identity": pairs["delta"],
        "scalar": scalar * pairs["delta"],
        "learned": predict_response(
            model, pairs["state"], pairs["delta"], 0.16, device, batch_size
        ),
        "oracle": pairs["response"],
    }
    methods: dict[str, object] = {}
    arrays = {"targets": targets, "sample_ids": ids}
    flags: dict[str, np.ndarray] = {}
    for name, correction in corrections.items():
        output = pairs["unguided"] + correction
        evaluated = evaluate_predictions(output.clamp(0, 1).numpy(), targets, ids)
        samples = evaluated["samples"]
        flags[name] = np.array([sample["valid"] for sample in samples], dtype=bool)
        arrays[name] = output.numpy()
        arrays[name + "_valid"] = flags[name]
        arrays[name + "_per_sample_json"] = np.array(
            [json.dumps(s, allow_nan=False) for s in samples]
        )
        evaluated["main_component_fraction_mean"] = float(
            np.mean([s["main_component_fraction"] for s in samples])
        )
        evaluated.pop("samples")
        evaluated["response_mse_to_oracle"] = float(
            torch.mean((correction - pairs["response"]) ** 2)
        )
        methods[name] = evaluated
    s, learned_rms = flags["scalar"], flags["learned"]
    transitions = {
        "both_valid": int((s & learned_rms).sum()),
        "scalar_valid_learned_invalid": int((s & ~learned_rms).sum()),
        "scalar_invalid_learned_valid": int((~s & learned_rms).sum()),
        "both_invalid": int((~s & ~learned_rms).sum()),
    }
    return {"methods": methods, "paired_validity": transitions}, arrays


def aggregate_runs(
    runs: list[dict[str, object]],
) -> dict[str, dict[str, dict[str, float | None]]]:
    aggregate = {}
    for method in METHODS:
        aggregate[method] = {}
        for metric in METRICS:
            values = [run["methods"][method][metric] for run in runs]
            finite = [float(v) for v in values if v is not None and np.isfinite(v)]
            aggregate[method][metric] = (
                {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
                if finite
                else {"mean": None, "std": None}
            )
    return aggregate


def render_summary(report: dict[str, object]) -> str:
    text = [
        "# E5: Hidden-Window Oracle-State Response",
        "",
        f"Status: **{report['status']}**.",
        "",
        f"Selected: `{report.get('selected')}`.",
        "",
    ]
    if "aggregate" in report:
        text += ["| Method | Response MSE | CSR | Validity |", "|---|---|---|---|"]
        for method in METHODS:
            cells = []
            for metric in METRICS[:3]:
                value = report["aggregate"][method][metric]
                cells.append(f"{value['mean']:.6f} ± {value['std']:.6f}")
            text.append(f"| {method} | " + " | ".join(cells) + " |")
        text += ["", f"Decision: `{report['decision_rule']}`."]
    text += [
        "",
        "Input: true state and first impulse at 0.16; target: full 15-boundary",
        "window response. No future guided states or gradients enter the learner.",
        "This is a fixed-policy response experiment; no inference speedup is claimed.",
        "All candidate histories and per-seed metrics remain in the report.",
        "",
    ]
    return "\n".join(text)


def run_window_response(
    *,
    data_dir: Path,
    teacher_checkpoint: Path,
    teacher_report: Path,
    results_dir: Path,
    checkpoint: Path,
    recovery_checkpoint: Path,
    targets_path: Path,
    report_path: Path,
    figure_path: Path,
    summary_path: Path,
    spec_path: Path,
    device_name: str = "cuda",
    config: WindowConfig = WindowConfig(),
    require_clean: bool = False,
) -> dict[str, object]:
    """Train fixed candidates, freeze selection, and confirm once with validated recovery."""
    if require_clean:
        reject_closed_run("exp/E5-final")
    from guidance_benchmark.core.runtime import _run_context
    from guidance_benchmark.core.plotting import _save_grid

    config.validate()
    device = select_device(device_name)
    context = _run_context(device)
    if require_clean and context.get("git_dirty") is not False:
        raise ValueError("formal E5 execution requires a clean Git worktree")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    context["determinism"] = {
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "remaining_nondeterminism": "cross-device/library floating-point differences",
    }
    started = datetime.now(timezone.utc).isoformat()
    teacher_hash = file_sha256(teacher_checkpoint)
    if teacher_hash != json.loads(teacher_report.read_text()).get("checkpoint_sha256"):
        raise ValueError("teacher checkpoint hash differs from E1 training report")
    provenance = {
        "config": json.loads(json.dumps(asdict(config))),
        "teacher_sha256": teacher_hash,
        "teacher_report_sha256": file_sha256(teacher_report),
        "spec_sha256": file_sha256(spec_path),
        "source_sha256": {
            name: file_sha256(source_path(name))
            for name in (
                "window_response",
                "response",
                "teacher",
                "guidance",
                "control",
                "evaluation",
                "data",
                "cli",
                "calibration",
            )
        },
        "train_sha256": file_sha256(data_dir / "train.npz"),
        "validation_sha256": file_sha256(data_dir / "validation_targets.npz"),
        "dataset_manifest_sha256": file_sha256(data_dir / "manifest.json"),
        "library_versions": {
            name: context[name]
            for name in ("python_version", "torch_version", "numpy_version")
        },
    }
    with np.load(data_dir / "train.npz", allow_pickle=False) as archive:
        train_ids = archive["sample_ids"][: config.train_limit].copy()
    with np.load(data_dir / "validation_targets.npz", allow_pickle=False) as archive:
        if str(archive["split"]) != "validation" or config.development_count > min(
            200, len(archive["targets"])
        ):
            raise ValueError("E5 development is confined to validation rows 0--199")
        development_ids = archive["sample_ids"][: config.development_count].copy()
    ids_by_seed = {
        config.train_seed: train_ids,
        config.development_seed: development_ids,
    }
    if config.train_seed == config.development_seed:
        raise ValueError("training and development noise seeds must differ")
    cache = PairCache(results_dir / "pairs", provenance, ids_by_seed)
    training_path = results_dir / "training.json"
    selection_path = results_dir / "selection.json"
    attempt = context | {"started_at": started}
    run_manifest_path = results_dir / "run.json"
    manifest = {"provenance": provenance, "attempts": []}
    if run_manifest_path.exists():
        manifest = json.loads(run_manifest_path.read_text())
        if manifest["provenance"] != provenance:
            raise ValueError("E5 source/spec/input/configuration differs from recovery")
    manifest["attempts"].append(attempt)
    _atomic_json(manifest, run_manifest_path)
    if training_path.exists():
        training = json.loads(training_path.read_text())
        if training["provenance"] != provenance:
            raise ValueError("training report provenance mismatch")
    else:
        metadata = train_structure_aware_response(
            data_dir,
            teacher_checkpoint,
            checkpoint,
            loss_weights=config.loss_weights,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            base_channels=config.base_channels,
            train_limit=config.train_limit,
            development_count=config.development_count,
            steps=config.steps,
            intervention_time=0.16,
            guidance_strength=config.total_strength,
            train_seed=config.train_seed,
            development_seed=config.development_seed,
            seed=config.model_seed,
            device_name=device_name,
            recovery_checkpoint_path=recovery_checkpoint,
            pair_provider=cache,
            recovery_provenance=provenance,
            epoch_callback=lambda metrics: event(
                "epoch_checkpoint_completed", **metrics
            ),
        )
        training = attempt | {
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            **metadata,
            "checkpoint_sha256": file_sha256(checkpoint)
            if metadata["selected"]
            else None,
        }
        _atomic_json(training, training_path)
    report = attempt | {
        "provenance": provenance,
        "training": training,
        "selected": training["selected"],
        "attempts": manifest["attempts"],
    }
    if training["selected"] is None:
        report["status"] = "development_no_eligible_checkpoint"
    else:
        if (
            not checkpoint.exists()
            or file_sha256(checkpoint) != training["checkpoint_sha256"]
        ):
            raise ValueError("selected response checkpoint hash mismatch")
        selection = {
            "provenance": provenance,
            "selected": training["selected"],
            "checkpoint_sha256": training["checkpoint_sha256"],
            "training_report_sha256": file_sha256(training_path),
        }
        if (
            selection_path.exists()
            and json.loads(selection_path.read_text()) != selection
        ):
            raise ValueError("frozen selection differs from recovery")
        _atomic_json(selection, selection_path)
        targets, ids = confirmation_targets(
            targets_path, config.confirmation_count, config.target_seed
        )
        report["confirmation_targets_sha256"] = file_sha256(targets_path)
        report["selection_sha256"] = file_sha256(selection_path)
        teacher, _ = load_teacher(teacher_checkpoint, device)
        model, metadata = load_response(checkpoint, device)
        if (
            metadata["selected"] != training["selected"]
            or metadata["intervention_time"] != 0.16
            or metadata["guidance_strength"] != config.total_strength
        ):
            raise ValueError("response model selection/time mismatch")
        scalar = float(metadata["fitted_scalar"])
        confirmation_cache = PairCache(
            results_dir / "confirmation-pairs",
            provenance,
            {seed: ids for seed in config.confirmation_seeds},
        )
        runs = []
        first_outputs = None
        for seed in config.confirmation_seeds:
            pairs = confirmation_cache(
                teacher,
                targets=torch.from_numpy(targets),
                steps=config.steps,
                intervention_time=0.16,
                guidance_strength=config.total_strength,
                device=device,
                seed=seed,
                batch_size=config.batch_size,
            )
            unit_path = results_dir / f"confirmation-seed-{seed}.npz"
            result_path = results_dir / f"confirmation-seed-{seed}.json"
            unit_config = {
                "selection_sha256": report["selection_sha256"],
                "targets_sha256": report["confirmation_targets_sha256"],
                "seed": seed,
            }
            if result_path.exists():
                saved = json.loads(result_path.read_text())
                if (
                    saved["config"] != unit_config
                    or not unit_path.exists()
                    or file_sha256(unit_path) != saved["artifact_sha256"]
                ):
                    raise ValueError("confirmation unit integrity mismatch")
                run = saved["run"]
            else:
                run, arrays = evaluate_seed(
                    pairs, model, scalar, targets, ids, device, config.batch_size
                )
                run["seed"] = seed
                _atomic_npz(unit_path, **arrays)
                _atomic_json(
                    {
                        "config": unit_config,
                        "artifact_sha256": file_sha256(unit_path),
                        "run": run,
                    },
                    result_path,
                )
            runs.append(run)
            if first_outputs is None:
                with np.load(unit_path, allow_pickle=False) as archive:
                    first_outputs = {name: archive[name][:6].copy() for name in METHODS}
            event("confirmation_seed_completed", seed=seed)
        aggregate = aggregate_runs(runs)
        rule = decision_rule(aggregate)
        report.update(
            {
                "status": "passed" if rule["passed"] else "failed_confirmation",
                "runs": runs,
                "aggregate": aggregate,
                "decision_rule": rule,
                "fitted_scalar": scalar,
                "teacher_work_per_pair": {
                    "sampling_forward": 100,
                    "guidance_forward": 15,
                    "guidance_backward": 15,
                },
            }
        )
        count = min(6, config.confirmation_count)
        images = np.stack(
            [
                [first_outputs[name][index].clip(0, 1) for name in METHODS]
                for index in range(count)
            ]
        ).reshape(-1, 32, 32)
        _save_grid(
            images,
            figure_path,
            [name for _ in range(count) for name in METHODS],
            np.repeat(targets[:count], len(METHODS), axis=0),
        )
    report["ended_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(report, report_path)
    _atomic_text(render_summary(report), summary_path)
    event("e5_completed", outcome=report["status"], selected=report["selected"])
    return report


def main() -> None:
    """Fixed formal protocol; expose paths/device only to prevent accidental tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data", type=Path, default=Path("data/benchmark"))
    args = parser.parse_args()
    reject_closed_run("exp/E5-final")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_window_response(
        data_dir=args.data,
        teacher_checkpoint=Path("artifacts/e1-teacher.pt"),
        teacher_report=Path("reports/e1-teacher-training.json"),
        results_dir=Path("results/E5-window-response"),
        checkpoint=Path("artifacts/e5-window-response.pt"),
        recovery_checkpoint=Path("artifacts/e5-window-recovery.pt"),
        targets_path=args.data / "e5_confirmation_targets.npz",
        report_path=Path("reports/e5-window-response.json"),
        figure_path=Path("reports/e5-window-response.png"),
        summary_path=Path("reports/e5-window-response-summary.md"),
        spec_path=Path("experiments/E5-window-response/spec.md"),
        device_name=args.device,
        require_clean=True,
    )


if __name__ == "__main__":
    main()
