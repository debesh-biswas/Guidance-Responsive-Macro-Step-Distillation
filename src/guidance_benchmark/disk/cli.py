"""Command-line interface for benchmark generation and evaluation."""

from __future__ import annotations

from guidance_benchmark.core.runtime import _run_context
from guidance_benchmark.core.plotting import _save_grid
from guidance_benchmark.core.io import _sha256

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from guidance_benchmark.disk.data import DEFAULT_SIZES, save_benchmark
from guidance_benchmark.disk.evaluation import evaluate_predictions, summarize_samples


def _generate(args: argparse.Namespace) -> None:
    sizes = {"train": 32, "validation": 8, "test": 8} if args.small else DEFAULT_SIZES
    save_benchmark(args.output, sizes=sizes)


def _evaluate(args: argparse.Namespace) -> None:
    with np.load(args.predictions) as predictions, np.load(args.targets) as targets:
        prediction_ids = predictions["sample_ids"]
        target_ids = targets["sample_ids"]
        if not np.array_equal(prediction_ids, target_ids):
            raise ValueError("prediction and target sample_ids must match in order")
        report = evaluate_predictions(
            predictions["images"], targets["targets"], prediction_ids
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _preview(args: argparse.Namespace) -> None:
    if args.count < 1:
        raise ValueError("preview count must be positive")
    with np.load(args.data / f"{args.split}.npz") as split:
        images = split["images"][: args.count]
        centers = split["centers"][: args.count]
    _save_grid(
        images,
        args.output,
        [f"({center[0]:.2f}, {center[1]:.2f})" for center in centers],
    )


def _train_teacher(args: argparse.Namespace) -> None:
    from guidance_benchmark.core.devices import select_device
    from guidance_benchmark.disk.teacher import train_teacher

    started = datetime.now(timezone.utc)
    device = select_device(args.device)
    print(f"training teacher on {device}")
    history = train_teacher(
        args.data,
        args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device_name=args.device,
        base_channels=args.base_channels,
        limit=args.limit,
        seed=args.seed,
        progress=True,
    )
    manifest = args.data / "manifest.json"
    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "dataset_manifest_sha256": _sha256(manifest) if manifest.exists() else None,
        "resolved_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "base_channels": args.base_channels,
            "limit": args.limit,
            "seed": args.seed,
        },
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"saved checkpoint to {args.checkpoint}")


def _sample_teacher(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.teacher import load_teacher, sample_flow
    from guidance_benchmark.core.devices import select_device

    device = select_device(args.device)
    model, metadata = load_teacher(args.checkpoint, device)
    images = sample_flow(
        model,
        count=args.count,
        steps=args.steps,
        device=device,
        seed=args.seed,
    ).numpy()
    sample_ids = np.array(
        [f"teacher-{args.seed}-{index:06d}" for index in range(args.count)]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        images=images,
        sample_ids=sample_ids,
        seed=np.array(args.seed),
        steps=np.array(args.steps),
    )
    report = summarize_samples(images) | {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "steps": args.steps,
        "seed": args.seed,
        "training_epochs": len(metadata["history"]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _save_grid(images[:16], args.preview)
    print(f"valid image rate: {report['valid_image_rate']:.3f}")
    print(f"saved samples to {args.output}")


def _train_response(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.response import load_response, train_response
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    device = select_device(args.device)
    print(f"training response model on {device}")
    history = train_response(
        args.data,
        args.teacher_checkpoint,
        args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        base_channels=args.base_channels,
        train_limit=args.train_limit,
        development_count=args.development_count,
        steps=args.steps,
        intervention_time=args.intervention_time,
        guidance_strength=args.guidance_strength,
        train_seed=args.train_seed,
        development_seed=args.development_seed,
        seed=args.seed,
        device_name=args.device,
        progress=True,
    )
    _, metadata = load_response(args.checkpoint, device)
    manifest = args.data / "manifest.json"
    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": _sha256(args.teacher_checkpoint),
        "response_checkpoint": str(args.checkpoint),
        "response_checkpoint_sha256": _sha256(args.checkpoint),
        "dataset_manifest_sha256": _sha256(manifest) if manifest.exists() else None,
        "resolved_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "base_channels": args.base_channels,
            "train_limit": args.train_limit,
            "development_count": args.development_count,
            "steps": args.steps,
            "intervention_time": args.intervention_time,
            "guidance_strength": args.guidance_strength,
            "train_seed": args.train_seed,
            "development_seed": args.development_seed,
            "seed": args.seed,
        },
        "best_epoch": metadata["best_epoch"],
        "fitted_scalar": metadata["fitted_scalar"],
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"saved checkpoint to {args.checkpoint}")


def _guide_teacher(args: argparse.Namespace) -> None:
    import torch

    from guidance_benchmark.disk.teacher import (
        load_teacher,
        teacher_intervention_responses,
    )
    from guidance_benchmark.core.devices import select_device

    with np.load(args.targets) as target_file:
        targets = target_file["targets"][: args.count]
        sample_ids = target_file["sample_ids"][: args.count]
    if len(targets) != args.count:
        raise ValueError("target file contains fewer rows than requested")

    device = select_device(args.device)
    model, _ = load_teacher(args.checkpoint, device)
    result = teacher_intervention_responses(
        model,
        targets=torch.from_numpy(targets),
        steps=args.steps,
        intervention_time=args.intervention_time,
        guidance_strength=args.guidance_strength,
        device=device,
        seed=args.seed,
    )
    unguided_images = result["unguided"].clamp(0, 1).numpy()
    guided_images = result["guided"].clamp(0, 1).numpy()
    unguided_report = evaluate_predictions(unguided_images, targets, sample_ids)
    guided_report = evaluate_predictions(guided_images, targets, sample_ids)
    report = {
        "count": args.count,
        "device": str(device),
        "steps": args.steps,
        "seed": args.seed,
        "intervention_time": args.intervention_time,
        "guidance_strength": args.guidance_strength,
        "constraint_satisfaction_change": (
            guided_report["constraint_satisfaction_rate"]
            - unguided_report["constraint_satisfaction_rate"]
        ),
        "valid_image_rate_change": guided_report["valid_image_rate"]
        - unguided_report["valid_image_rate"],
        "unguided": unguided_report,
        "guided": guided_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        unguided_images=unguided_images,
        guided_images=guided_images,
        targets=targets,
        sample_ids=sample_ids,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    preview_count = min(8, args.count)
    comparison = np.stack(
        (unguided_images[:preview_count], guided_images[:preview_count]), axis=1
    )
    titles = [
        label
        for index in range(preview_count)
        for label in (f"U {index}", f"G {index}")
    ]
    points = np.repeat(targets[:preview_count], 2, axis=0)
    _save_grid(comparison.reshape(-1, 32, 32), args.preview, titles, points)
    print(
        f"CSR: {unguided_report['constraint_satisfaction_rate']:.3f} -> "
        f"{guided_report['constraint_satisfaction_rate']:.3f}; "
        f"validity: {unguided_report['valid_image_rate']:.3f} -> "
        f"{guided_report['valid_image_rate']:.3f}"
    )


def _compare_responses(args: argparse.Namespace) -> None:
    import torch

    from guidance_benchmark.disk.response import load_response, predict_response
    from guidance_benchmark.disk.teacher import (
        fit_scalar_response,
        load_teacher,
        teacher_intervention_responses,
    )
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    with np.load(args.targets) as target_file:
        all_targets = target_file["targets"]
        all_ids = target_file["sample_ids"]
    if args.target_offset < args.calibration_count:
        raise ValueError(
            "target_offset must keep evaluation targets disjoint from calibration targets"
        )
    if args.target_offset + args.count > len(all_targets):
        raise ValueError("target file contains fewer rows than requested")

    device = select_device(args.device)
    model, _ = load_teacher(args.checkpoint, device)
    response_model = None
    if args.response_checkpoint:
        response_model, response_metadata = load_response(
            args.response_checkpoint, device
        )
        if response_metadata["intervention_time"] != args.intervention_time:
            raise ValueError(
                "response checkpoint intervention time does not match evaluation"
            )
        if response_metadata["guidance_strength"] != args.guidance_strength:
            raise ValueError(
                "response checkpoint guidance strength does not match evaluation"
            )
        scalar = float(response_metadata["fitted_scalar"])
        calibration_response_mse = response_metadata["training_response_mse"]
        scalar_fit_source = "response training split"
    else:
        calibration = teacher_intervention_responses(
            model,
            targets=torch.from_numpy(all_targets[: args.calibration_count]),
            steps=args.steps,
            intervention_time=args.intervention_time,
            guidance_strength=args.guidance_strength,
            device=device,
            seed=args.calibration_seed,
        )
        scalar = fit_scalar_response(calibration["delta"], calibration["response"])
        calibration_response_mse = {
            "identity": float(
                torch.mean((calibration["delta"] - calibration["response"]) ** 2)
            ),
            "scalar": float(
                torch.mean(
                    (scalar * calibration["delta"] - calibration["response"]) ** 2
                )
            ),
        }
        scalar_fit_source = "target calibration rows"
    targets = all_targets[args.target_offset : args.target_offset + args.count]
    sample_ids = all_ids[args.target_offset : args.target_offset + args.count]
    runs: list[dict[str, object]] = []
    for seed in args.seeds:
        result = teacher_intervention_responses(
            model,
            targets=torch.from_numpy(targets),
            steps=args.steps,
            intervention_time=args.intervention_time,
            guidance_strength=args.guidance_strength,
            device=device,
            seed=seed,
        )
        outputs = {
            "unguided": result["unguided"],
            "identity": result["unguided"] + result["delta"],
            "scalar": result["unguided"] + scalar * result["delta"],
            "oracle": result["guided"],
        }
        if response_model is not None:
            outputs["learned"] = result["unguided"] + predict_response(
                response_model,
                result["state"],
                result["delta"],
                args.intervention_time,
                device,
            )
        method_reports: dict[str, object] = {}
        for name, output in outputs.items():
            evaluated = evaluate_predictions(
                output.clamp(0, 1).numpy(), targets, sample_ids
            )
            evaluated.pop("samples")
            predicted_response = output - result["unguided"]
            evaluated["response_mse_to_oracle"] = float(
                torch.mean((predicted_response - result["response"]) ** 2)
            )
            method_reports[name] = evaluated
        runs.append({"seed": seed, "methods": method_reports})

    metrics = (
        "constraint_satisfaction_rate",
        "valid_image_rate",
        "position_error_valid_mean",
        "response_mse_to_oracle",
    )
    methods = tuple(outputs)
    aggregate: dict[str, dict[str, dict[str, float | None]]] = {}
    for method in methods:
        aggregate[method] = {}
        for metric in metrics:
            values = [run["methods"][method][metric] for run in runs]
            finite_values = [float(value) for value in values if value is not None]
            aggregate[method][metric] = (
                {
                    "mean": float(np.mean(finite_values)),
                    "std": float(np.std(finite_values)),
                }
                if finite_values
                else {"mean": None, "std": None}
            )

    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "response_checkpoint": str(args.response_checkpoint)
        if args.response_checkpoint
        else None,
        "response_checkpoint_sha256": _sha256(args.response_checkpoint)
        if args.response_checkpoint
        else None,
        "targets_sha256": _sha256(args.targets),
        "dataset_manifest_sha256": (
            _sha256(args.targets.parent / "manifest.json")
            if (args.targets.parent / "manifest.json").exists()
            else None
        ),
        "device": str(device),
        "steps": args.steps,
        "intervention_time": args.intervention_time,
        "guidance_strength": args.guidance_strength,
        "calibration_seed": args.calibration_seed,
        "calibration_count": args.calibration_count,
        "evaluation_target_offset": args.target_offset,
        "evaluation_count_per_seed": args.count,
        "evaluation_seeds": args.seeds,
        "fitted_scalar": scalar,
        "scalar_fit_source": scalar_fit_source,
        "calibration_response_mse": calibration_response_mse,
        "aggregate": aggregate,
        "runs": runs,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    preview_count = min(4, args.count)
    names = methods
    images = np.stack(
        [
            [outputs[name][index].clamp(0, 1).numpy() for name in names]
            for index in range(preview_count)
        ]
    ).reshape(-1, 32, 32)
    titles = [name[0].upper() for _ in range(preview_count) for name in names]
    points = np.repeat(targets[:preview_count], len(names), axis=0)
    _save_grid(images, args.preview, titles, points)
    print(f"fitted scalar: {scalar:.4f}")
    for method in methods:
        csr = aggregate[method]["constraint_satisfaction_rate"]
        validity = aggregate[method]["valid_image_rate"]
        print(
            f"{method:8s} CSR={csr['mean']:.3f}±{csr['std']:.3f} "
            f"valid={validity['mean']:.3f}±{validity['std']:.3f}"
        )


def _save_validity_figure(
    report: dict[str, object],
    rows: list[dict[str, object]],
    images: dict[tuple[int, str, str], np.ndarray],
    output: Path,
    *,
    candidate_method: str = "learned",
) -> None:
    from guidance_benchmark.disk.analysis import (
        FAILURE_FLAGS,
        select_representative_keys,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(14, 9))
    grid = figure.add_gridspec(3, 4, height_ratios=(1.2, 1, 1))

    validity = figure.add_subplot(grid[0, 0])
    methods = ("scalar", candidate_method, "oracle")
    validity.bar(
        methods,
        [report["aggregate"][method]["valid_image_rate"]["mean"] for method in methods],
    )
    validity.set_ylim(0, 1)
    validity.set_title("Valid-image rate")

    transitions = figure.add_subplot(grid[0, 1])
    transition_values = report["paired_validity_transitions"]
    abbreviation = candidate_method[0].upper()
    transition_labels = (
        "both valid",
        f"S valid / {abbreviation} invalid",
        f"S invalid / {abbreviation} valid",
        "both invalid",
    )
    transitions.barh(transition_labels, list(transition_values.values()))
    transitions.set_title("Paired scalar/learned validity")

    failures = figure.add_subplot(grid[0, 2:])
    rates = report["primary_cohort"]["failure_flag_rates"]
    failures.bar(
        [flag.replace("_", "\n") for flag in FAILURE_FLAGS],
        [rates[flag] for flag in FAILURE_FLAGS],
    )
    failures.axhline(0.5, color="black", linestyle="--", linewidth=1)
    failures.set_ylim(0, 1)
    failures.set_title(f"Flags in scalar-valid / {candidate_method}-invalid cohort")

    representatives = select_representative_keys(
        rows, limit=4, candidate_method=candidate_method
    )
    row_index = {
        (int(row["seed"]), str(row["sample_id"]), str(row["method"])): row
        for row in rows
    }
    for column in range(4):
        for row_number, method in enumerate(("scalar", candidate_method), start=1):
            axis = figure.add_subplot(grid[row_number, column])
            if column >= len(representatives):
                axis.axis("off")
                continue
            seed, sample_id = representatives[column]
            axis.imshow(images[(seed, sample_id, method)], cmap="gray", vmin=0, vmax=1)
            diagnostic = row_index[(seed, sample_id, method)]
            axis.scatter(
                diagnostic["target_x"] * 31,
                diagnostic["target_y"] * 31,
                marker="x",
                color="red",
                s=30,
            )
            axis.set_title(f"{method} | s={seed}\n{sample_id}", fontsize=8)
            axis.axis("off")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _analyze_e1_validity(args: argparse.Namespace) -> None:
    import torch

    from guidance_benchmark.disk.analysis import (
        diagnose_method,
        render_summary_markdown,
        summarize_diagnostics,
        write_diagnostics_csv,
        write_json,
    )
    from guidance_benchmark.disk.response import load_response, predict_response
    from guidance_benchmark.disk.teacher import (
        load_teacher,
        teacher_intervention_responses,
    )
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    with np.load(args.targets) as target_file:
        all_targets = target_file["targets"]
        all_ids = target_file["sample_ids"]
    if args.target_offset + args.count > len(all_targets):
        raise ValueError("target file contains fewer rows than requested")
    targets = all_targets[args.target_offset : args.target_offset + args.count]
    sample_ids = all_ids[args.target_offset : args.target_offset + args.count]

    device = select_device(args.device)
    teacher, _ = load_teacher(args.teacher_checkpoint, device)
    response_model, response_metadata = load_response(args.response_checkpoint, device)
    if response_metadata["intervention_time"] != args.intervention_time:
        raise ValueError(
            "response checkpoint intervention time does not match analysis"
        )
    if response_metadata["guidance_strength"] != args.guidance_strength:
        raise ValueError(
            "response checkpoint guidance strength does not match analysis"
        )
    scalar = float(response_metadata["fitted_scalar"])

    rows: list[dict[str, object]] = []
    images: dict[tuple[int, str, str], np.ndarray] = {}
    for seed in args.seeds:
        result = teacher_intervention_responses(
            teacher,
            targets=torch.from_numpy(targets),
            steps=args.steps,
            intervention_time=args.intervention_time,
            guidance_strength=args.guidance_strength,
            device=device,
            seed=seed,
        )
        learned = predict_response(
            response_model,
            result["state"],
            result["delta"],
            args.intervention_time,
            device,
        )
        corrections = {
            "scalar": scalar * result["delta"],
            "learned": learned,
            "oracle": result["response"],
        }
        for method, correction in corrections.items():
            raw = result["unguided"] + correction
            rows.extend(
                diagnose_method(
                    raw.numpy(),
                    correction.numpy(),
                    result["response"].numpy(),
                    result["delta"].numpy(),
                    targets,
                    sample_ids,
                    seed=seed,
                    method=method,
                )
            )
            clamped = raw.clamp(0, 1).numpy()
            for sample_id, image in zip(sample_ids, clamped):
                images[(seed, str(sample_id), method)] = image

    method_order = {"scalar": 0, "learned": 1, "oracle": 2}
    rows.sort(
        key=lambda row: (
            int(row["seed"]),
            str(row["sample_id"]),
            method_order[str(row["method"])],
        )
    )
    analysis = summarize_diagnostics(rows)

    reproduction: dict[str, object] | None = None
    if args.reference_report:
        reference = json.loads(args.reference_report.read_text())
        comparisons: dict[str, float] = {}
        for method in ("scalar", "learned", "oracle"):
            for metric in (
                "valid_image_rate",
                "constraint_satisfaction_rate",
                "position_error_valid_mean",
                "response_mse_to_oracle",
            ):
                observed = analysis["aggregate"][method][metric]["mean"]
                expected = reference["aggregate"][method][metric]["mean"]
                if observed is None or expected is None:
                    difference = (
                        0.0 if observed is None and expected is None else float("inf")
                    )
                else:
                    difference = abs(float(observed) - float(expected))
                comparisons[f"{method}.{metric}"] = difference
        maximum = max(comparisons.values(), default=0.0)
        reproduction = {
            "reference_report": str(args.reference_report),
            "reference_report_sha256": _sha256(args.reference_report),
            "absolute_differences": comparisons,
            "maximum_absolute_difference": maximum,
            "tolerance": args.reproduction_tolerance,
            "passed": maximum <= args.reproduction_tolerance,
        }
        if not reproduction["passed"]:
            raise RuntimeError(
                "A1 replay does not reproduce the registered E1 aggregate"
            )

    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": _sha256(args.teacher_checkpoint),
        "response_checkpoint": str(args.response_checkpoint),
        "response_checkpoint_sha256": _sha256(args.response_checkpoint),
        "targets": str(args.targets),
        "targets_sha256": _sha256(args.targets),
        "dataset_manifest_sha256": _sha256(args.targets.parent / "manifest.json"),
        "resolved_config": {
            "target_offset": args.target_offset,
            "count": args.count,
            "seeds": args.seeds,
            "steps": args.steps,
            "intervention_time": args.intervention_time,
            "guidance_strength": args.guidance_strength,
            "fitted_scalar": scalar,
        },
        "reference_reproduction": reproduction,
        **analysis,
    }
    write_diagnostics_csv(rows, args.csv)
    write_json(report, args.report)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(render_summary_markdown(report))
    _save_validity_figure(report, rows, images, args.figure)
    print(
        f"A1 cohort={report['primary_cohort']['count']} "
        f"dominant={report['dominant_mechanisms']} "
        f"follow-up={report['recommended_follow_up']}"
    )


def _summarize_a1_validity(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.analysis import render_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_summary_markdown(report))


def _analyze_e2_validity(args: argparse.Namespace) -> None:
    import torch

    from guidance_benchmark.disk.analysis import (
        diagnose_method,
        render_a3_summary_markdown,
        summarize_diagnostics,
        write_diagnostics_csv,
        write_json,
    )
    from guidance_benchmark.disk.response import load_response, predict_response
    from guidance_benchmark.disk.teacher import (
        load_teacher,
        teacher_intervention_responses,
    )
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    training_report = json.loads(args.training_report.read_text())
    reference = json.loads(args.reference_report.read_text())
    if training_report["selected"] is None:
        raise ValueError("E2 has no selected structured checkpoint")
    if _sha256(args.teacher_checkpoint) != training_report["teacher_checkpoint_sha256"]:
        raise ValueError("teacher checkpoint hash does not match E2 training")
    if (
        _sha256(args.response_checkpoint)
        != training_report["response_checkpoint_sha256"]
    ):
        raise ValueError("structured checkpoint hash does not match E2 training")

    with np.load(args.targets) as target_file:
        all_targets = target_file["targets"]
        all_ids = target_file["sample_ids"]
        target_seed = int(target_file["seed"])
    if target_seed != args.target_seed:
        raise ValueError("confirmation target seed does not match analysis")
    if args.count > len(all_targets):
        raise ValueError("target file contains fewer rows than requested")
    targets = all_targets[: args.count]
    sample_ids = all_ids[: args.count]

    device = select_device(args.device)
    teacher, _ = load_teacher(args.teacher_checkpoint, device)
    response_model, response_metadata = load_response(args.response_checkpoint, device)
    if response_metadata.get("selected") != training_report["selected"]:
        raise ValueError("structured checkpoint selection does not match E2 training")
    if response_metadata["intervention_time"] != args.intervention_time:
        raise ValueError(
            "response checkpoint intervention time does not match analysis"
        )
    if response_metadata["guidance_strength"] != args.guidance_strength:
        raise ValueError(
            "response checkpoint guidance strength does not match analysis"
        )
    scalar = float(response_metadata["fitted_scalar"])

    rows: list[dict[str, object]] = []
    images: dict[tuple[int, str, str], np.ndarray] = {}
    for seed in args.seeds:
        result = teacher_intervention_responses(
            teacher,
            targets=torch.from_numpy(targets),
            steps=args.steps,
            intervention_time=args.intervention_time,
            guidance_strength=args.guidance_strength,
            device=device,
            seed=seed,
        )
        structured = predict_response(
            response_model,
            result["state"],
            result["delta"],
            args.intervention_time,
            device,
        )
        corrections = {
            "scalar": scalar * result["delta"],
            "structured": structured,
            "oracle": result["response"],
        }
        for method, correction in corrections.items():
            raw = result["unguided"] + correction
            rows.extend(
                diagnose_method(
                    raw.numpy(),
                    correction.numpy(),
                    result["response"].numpy(),
                    result["delta"].numpy(),
                    targets,
                    sample_ids,
                    seed=seed,
                    method=method,
                )
            )
            clamped = raw.clamp(0, 1).numpy()
            for sample_id, image in zip(sample_ids, clamped):
                images[(seed, str(sample_id), method)] = image

    method_order = {"scalar": 0, "structured": 1, "oracle": 2}
    rows.sort(
        key=lambda row: (
            int(row["seed"]),
            str(row["sample_id"]),
            method_order[str(row["method"])],
        )
    )
    analysis = summarize_diagnostics(rows, candidate_method="structured")

    comparisons: dict[str, float] = {}
    for method in ("scalar", "structured", "oracle"):
        for metric in (
            "valid_image_rate",
            "constraint_satisfaction_rate",
            "position_error_valid_mean",
            "response_mse_to_oracle",
        ):
            observed = analysis["aggregate"][method][metric]["mean"]
            expected = reference["aggregate"][method][metric]["mean"]
            if observed is None or expected is None:
                difference = (
                    0.0 if observed is None and expected is None else float("inf")
                )
            else:
                difference = abs(float(observed) - float(expected))
            comparisons[f"{method}.{metric}"] = difference
    expected_cohort = sum(
        int(run["paired_validity"]["scalar_valid_structured_invalid"])
        for run in reference["runs"]
    )
    comparisons["primary_cohort.count"] = abs(
        int(analysis["primary_cohort"]["count"]) - expected_cohort
    )
    maximum = max(comparisons.values(), default=0.0)
    reproduction = {
        "reference_report": str(args.reference_report),
        "reference_report_sha256": _sha256(args.reference_report),
        "absolute_differences": comparisons,
        "expected_primary_cohort_count": expected_cohort,
        "maximum_absolute_difference": maximum,
        "tolerance": args.reproduction_tolerance,
        "passed": maximum <= args.reproduction_tolerance,
    }
    if not reproduction["passed"]:
        raise RuntimeError("A3 replay does not reproduce the registered E2 aggregate")

    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": _sha256(args.teacher_checkpoint),
        "response_checkpoint": str(args.response_checkpoint),
        "response_checkpoint_sha256": _sha256(args.response_checkpoint),
        "training_report": str(args.training_report),
        "training_report_sha256": _sha256(args.training_report),
        "targets": str(args.targets),
        "targets_sha256": _sha256(args.targets),
        "dataset_manifest_sha256": _sha256(args.targets.parent / "manifest.json"),
        "resolved_config": {
            "count": args.count,
            "target_seed": args.target_seed,
            "seeds": args.seeds,
            "steps": args.steps,
            "intervention_time": args.intervention_time,
            "guidance_strength": args.guidance_strength,
            "fitted_scalar": scalar,
        },
        "reference_reproduction": reproduction,
        **analysis,
    }
    write_diagnostics_csv(rows, args.csv)
    write_json(report, args.report)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(render_a3_summary_markdown(report))
    _save_validity_figure(
        report,
        rows,
        images,
        args.figure,
        candidate_method="structured",
    )
    print(
        f"A3 cohort={report['primary_cohort']['count']} "
        f"dominant={report['dominant_mechanisms']} "
        f"follow-up={report['recommended_follow_up']}"
    )


def _summarize_a3_validity(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.analysis import render_a3_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_a3_summary_markdown(report))


def _generate_e2_confirmation(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.data import save_target_archive

    save_target_archive(
        args.output, count=args.count, seed=args.seed, prefix="confirmation"
    )
    print(f"saved {args.count} confirmation targets to {args.output}")


def _train_structured_response(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.response import train_structure_aware_response
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    teacher_report = json.loads(args.teacher_report.read_text())
    expected_teacher_hash = teacher_report["checkpoint_sha256"]
    actual_teacher_hash = _sha256(args.teacher_checkpoint)
    if actual_teacher_hash != expected_teacher_hash:
        raise ValueError(
            "teacher checkpoint hash does not match the E1 training report"
        )
    device = select_device(args.device)
    print(f"training structure-aware response candidates on {device}")
    metadata = train_structure_aware_response(
        args.data,
        args.teacher_checkpoint,
        args.checkpoint,
        loss_weights=tuple(args.loss_weights),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        base_channels=args.base_channels,
        train_limit=args.train_limit,
        development_count=args.development_count,
        steps=args.steps,
        intervention_time=args.intervention_time,
        guidance_strength=args.guidance_strength,
        train_seed=args.train_seed,
        development_seed=args.development_seed,
        seed=args.seed,
        device_name=args.device,
        progress=True,
        recovery_checkpoint_path=args.recovery_checkpoint,
    )
    manifest = args.data / "manifest.json"
    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": actual_teacher_hash,
        "teacher_report_sha256": _sha256(args.teacher_report),
        "response_checkpoint": str(args.checkpoint) if metadata["selected"] else None,
        "response_checkpoint_sha256": (
            _sha256(args.checkpoint) if metadata["selected"] else None
        ),
        "recovery_checkpoint": str(args.recovery_checkpoint),
        "recovery_checkpoint_sha256": _sha256(args.recovery_checkpoint),
        "dataset_manifest_sha256": _sha256(manifest),
        "resolved_config": {
            "loss_weights": args.loss_weights,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "base_channels": args.base_channels,
            "train_limit": args.train_limit,
            "development_count": args.development_count,
            "steps": args.steps,
            "intervention_time": args.intervention_time,
            "guidance_strength": args.guidance_strength,
            "train_seed": args.train_seed,
            "development_seed": args.development_seed,
            "seed": args.seed,
            "recovery_checkpoint": str(args.recovery_checkpoint),
        },
        **metadata,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if metadata["selected"]:
        print(f"selected {metadata['selected']}; saved checkpoint to {args.checkpoint}")
    else:
        print("no development-eligible checkpoint; confirmation must remain unopened")


def _confirm_e2(args: argparse.Namespace) -> None:
    import torch

    from guidance_benchmark.disk.response import load_response, predict_response
    from guidance_benchmark.disk.teacher import (
        load_teacher,
        teacher_intervention_responses,
    )
    from guidance_benchmark.core.devices import select_device

    started = datetime.now(timezone.utc)
    training_report = json.loads(args.training_report.read_text())
    if training_report["selected"] is None:
        raise ValueError("E2 has no development-eligible checkpoint")
    if _sha256(args.teacher_checkpoint) != training_report["teacher_checkpoint_sha256"]:
        raise ValueError("teacher checkpoint hash does not match structured training")
    if (
        _sha256(args.structured_checkpoint)
        != training_report["response_checkpoint_sha256"]
    ):
        raise ValueError(
            "structured checkpoint hash does not match its training report"
        )
    e1_report = json.loads(args.e1_report.read_text())
    if _sha256(args.e1_checkpoint) != e1_report["response_checkpoint_sha256"]:
        raise ValueError("E1 checkpoint hash does not match the E1 training report")
    with np.load(args.targets) as target_file:
        targets = target_file["targets"]
        sample_ids = target_file["sample_ids"]
        target_seed = int(target_file["seed"])
        target_split = str(target_file["split"])
    if (
        len(targets) != args.count
        or target_seed != args.target_seed
        or target_split != "confirmation"
    ):
        raise ValueError(
            "confirmation target archive does not match the registered protocol"
        )
    expected_ids = np.array(
        [f"confirmation-{index:06d}" for index in range(args.count)]
    )
    if not np.array_equal(sample_ids, expected_ids):
        raise ValueError("confirmation sample IDs do not match the registered protocol")

    device = select_device(args.device)
    teacher, _ = load_teacher(args.teacher_checkpoint, device)
    structured_model, structured_metadata = load_response(
        args.structured_checkpoint, device
    )
    e1_model, e1_metadata = load_response(args.e1_checkpoint, device)
    if structured_metadata.get("selected") != training_report["selected"]:
        raise ValueError(
            "structured checkpoint selection does not match its training report"
        )
    for metadata in (structured_metadata, e1_metadata):
        if metadata["intervention_time"] != args.intervention_time:
            raise ValueError(
                "response checkpoint intervention time does not match confirmation"
            )
        if metadata["guidance_strength"] != args.guidance_strength:
            raise ValueError(
                "response checkpoint guidance strength does not match confirmation"
            )
    scalar = float(structured_metadata["fitted_scalar"])
    runs: list[dict[str, object]] = []
    preview_outputs: dict[str, torch.Tensor] = {}
    for seed in args.seeds:
        result = teacher_intervention_responses(
            teacher,
            targets=torch.from_numpy(targets),
            steps=args.steps,
            intervention_time=args.intervention_time,
            guidance_strength=args.guidance_strength,
            device=device,
            seed=seed,
        )
        corrections = {
            "unguided": torch.zeros_like(result["response"]),
            "identity": result["delta"],
            "scalar": scalar * result["delta"],
            "e1_learned": predict_response(
                e1_model,
                result["state"],
                result["delta"],
                args.intervention_time,
                device,
            ),
            "structured": predict_response(
                structured_model,
                result["state"],
                result["delta"],
                args.intervention_time,
                device,
            ),
            "oracle": result["response"],
        }
        method_reports: dict[str, object] = {}
        validity: dict[str, list[bool]] = {}
        outputs: dict[str, torch.Tensor] = {}
        for method, correction in corrections.items():
            output = result["unguided"] + correction
            outputs[method] = output
            evaluated = evaluate_predictions(
                output.clamp(0, 1).numpy(), targets, sample_ids
            )
            validity[method] = [
                bool(sample["valid"]) for sample in evaluated["samples"]
            ]
            evaluated["main_component_fraction_mean"] = float(
                np.mean(
                    [
                        sample["main_component_fraction"]
                        for sample in evaluated["samples"]
                    ]
                )
            )
            evaluated.pop("samples")
            evaluated["response_mse_to_oracle"] = float(
                torch.mean((correction - result["response"]) ** 2)
            )
            method_reports[method] = evaluated
        transitions = {
            "both_valid": 0,
            "scalar_valid_structured_invalid": 0,
            "scalar_invalid_structured_valid": 0,
            "both_invalid": 0,
        }
        for scalar_valid, structured_valid in zip(
            validity["scalar"], validity["structured"]
        ):
            if scalar_valid and structured_valid:
                transitions["both_valid"] += 1
            elif scalar_valid:
                transitions["scalar_valid_structured_invalid"] += 1
            elif structured_valid:
                transitions["scalar_invalid_structured_valid"] += 1
            else:
                transitions["both_invalid"] += 1
        runs.append(
            {"seed": seed, "methods": method_reports, "paired_validity": transitions}
        )
        preview_outputs = outputs

    metrics = (
        "constraint_satisfaction_rate",
        "valid_image_rate",
        "position_error_valid_mean",
        "response_mse_to_oracle",
        "disk_iou_valid_mean",
        "radius_valid_mean",
        "main_component_fraction_mean",
    )
    methods = tuple(preview_outputs)
    aggregate: dict[str, dict[str, dict[str, float | None]]] = {}
    for method in methods:
        aggregate[method] = {}
        for metric in metrics:
            values = [run["methods"][method][metric] for run in runs]
            finite = [float(value) for value in values if value is not None]
            aggregate[method][metric] = (
                {"mean": float(np.mean(finite)), "std": float(np.std(finite))}
                if finite
                else {"mean": None, "std": None}
            )
    decision = {
        "response_mse_below_scalar": (
            aggregate["structured"]["response_mse_to_oracle"]["mean"]
            < aggregate["scalar"]["response_mse_to_oracle"]["mean"]
        ),
        "csr_above_scalar": (
            aggregate["structured"]["constraint_satisfaction_rate"]["mean"]
            > aggregate["scalar"]["constraint_satisfaction_rate"]["mean"]
        ),
        "validity_within_scalar_margin": (
            aggregate["structured"]["valid_image_rate"]["mean"]
            >= aggregate["scalar"]["valid_image_rate"]["mean"] - 0.02
        ),
        "validity_above_e1_learned": (
            aggregate["structured"]["valid_image_rate"]["mean"]
            > aggregate["e1_learned"]["valid_image_rate"]["mean"]
        ),
    }
    decision["passed"] = all(decision.values())
    report = _run_context(device) | {
        "started_at": started.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "teacher_checkpoint": str(args.teacher_checkpoint),
        "teacher_checkpoint_sha256": _sha256(args.teacher_checkpoint),
        "e1_checkpoint": str(args.e1_checkpoint),
        "e1_checkpoint_sha256": _sha256(args.e1_checkpoint),
        "e1_report_sha256": _sha256(args.e1_report),
        "structured_checkpoint": str(args.structured_checkpoint),
        "structured_checkpoint_sha256": _sha256(args.structured_checkpoint),
        "training_report_sha256": _sha256(args.training_report),
        "confirmation_targets": str(args.targets),
        "confirmation_targets_sha256": _sha256(args.targets),
        "target_seed": target_seed,
        "evaluation_seeds": args.seeds,
        "steps": args.steps,
        "intervention_time": args.intervention_time,
        "guidance_strength": args.guidance_strength,
        "fitted_scalar": scalar,
        "selected": training_report["selected"],
        "runs": runs,
        "aggregate": aggregate,
        "decision_rule": decision,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    names = methods
    preview_count = min(4, args.count)
    images = np.stack(
        [
            [preview_outputs[name][index].clamp(0, 1).numpy() for name in names]
            for index in range(preview_count)
        ]
    ).reshape(-1, 32, 32)
    titles = [name for _ in range(preview_count) for name in names]
    points = np.repeat(targets[:preview_count], len(names), axis=0)
    _save_grid(images, args.preview, titles, points)
    print(f"E2 pass={decision['passed']} selected={training_report['selected']}")


def _summarize_e2(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.analysis import render_e2_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_e2_summary_markdown(report))


def _calibrate_teacher_guidance(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.calibration import run_calibration
    from guidance_benchmark.core.devices import select_device

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = select_device(args.device)
    report = run_calibration(
        teacher_checkpoint=args.teacher_checkpoint,
        teacher_report=args.teacher_report,
        development_targets=args.development_targets,
        confirmation_targets=args.confirmation_targets,
        results_dir=args.results_dir,
        report_path=args.report,
        figure_path=args.figure,
        summary_path=args.summary,
        spec_path=args.spec,
        run_context=_run_context(device),
        device=device,
        strengths=tuple(args.strengths),
        intervention_times=tuple(args.intervention_times),
        development_count=args.development_count,
        development_seeds=tuple(args.development_seeds),
        confirmation_count=args.confirmation_count,
        confirmation_target_seed=args.confirmation_target_seed,
        confirmation_seeds=tuple(args.confirmation_seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        reference_strength=args.reference_strength,
        reference_time=args.reference_time,
    )
    print(
        f"E3 status={report['status']} selected="
        f"{None if report['selected'] is None else report['selected']['setting_id']}"
    )


def _summarize_e3(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.calibration import render_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_summary_markdown(report))


def _run_e4_headroom(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.headroom import run_headroom
    from guidance_benchmark.core.devices import select_device

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device = select_device(args.device)
    report = run_headroom(
        teacher_checkpoint=args.teacher_checkpoint,
        teacher_report=args.teacher_report,
        development_targets=args.development_targets,
        confirmation_targets=args.confirmation_targets,
        results_dir=args.results_dir,
        report_path=args.report,
        figure_path=args.figure,
        summary_path=args.summary,
        spec_path=args.spec,
        run_context=_run_context(device),
        device=device,
        windows=tuple(args.windows),
        total_strengths=tuple(args.total_strengths),
        slide_times=tuple(args.slide_times),
        slide_fractions=tuple(args.slide_fractions),
        development_count=args.development_count,
        development_seeds=tuple(args.development_seeds),
        confirmation_count=args.confirmation_count,
        confirmation_target_seed=args.confirmation_target_seed,
        confirmation_seeds=tuple(args.confirmation_seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        reference_strength=args.reference_strength,
    )
    print(f"E4 status={report['status']}")


def _summarize_e4(args: argparse.Namespace) -> None:
    from guidance_benchmark.disk.headroom import render_e4_summary_markdown

    report = json.loads(args.report.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_e4_summary_markdown(report))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gr-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="generate deterministic benchmark files"
    )
    generate.add_argument("--output", type=Path, default=Path("data/benchmark"))
    generate.add_argument(
        "--small", action="store_true", help="generate tiny smoke-test splits"
    )
    generate.set_defaults(handler=_generate)

    preview = commands.add_parser("preview", help="preview train or validation images")
    preview.add_argument("--data", type=Path, default=Path("data/benchmark"))
    preview.add_argument(
        "--split", choices=("train", "validation"), default="validation"
    )
    preview.add_argument("--count", type=int, default=8)
    preview.add_argument("--output", type=Path, default=Path("reports/preview.png"))
    preview.set_defaults(handler=_preview)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate prediction images against targets"
    )
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--targets", type=Path, required=True)
    evaluate.add_argument(
        "--output", type=Path, default=Path("reports/evaluation.json")
    )
    evaluate.set_defaults(handler=_evaluate)

    train = commands.add_parser(
        "train-teacher", help="train the toy rectified-flow teacher"
    )
    train.add_argument("--data", type=Path, default=Path("data/benchmark"))
    train.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    train.add_argument(
        "--report", type=Path, default=Path("reports/teacher_training.json")
    )
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--base-channels", type=int, default=32)
    train.add_argument("--limit", type=int)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    train.set_defaults(handler=_train_teacher)

    sample = commands.add_parser(
        "sample-teacher", help="sample and summarize a trained teacher"
    )
    sample.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    sample.add_argument(
        "--output", type=Path, default=Path("artifacts/teacher_samples.npz")
    )
    sample.add_argument(
        "--report", type=Path, default=Path("reports/teacher_samples.json")
    )
    sample.add_argument(
        "--preview", type=Path, default=Path("reports/teacher_samples.png")
    )
    sample.add_argument("--count", type=int, default=256)
    sample.add_argument("--steps", type=int, default=50)
    sample.add_argument("--seed", type=int, default=23)
    sample.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    sample.set_defaults(handler=_sample_teacher)

    guide = commands.add_parser(
        "guide-teacher", help="compare paired unguided and internally guided samples"
    )
    guide.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    guide.add_argument(
        "--targets", type=Path, default=Path("data/benchmark/validation_targets.npz")
    )
    guide.add_argument(
        "--output", type=Path, default=Path("artifacts/teacher_guidance.npz")
    )
    guide.add_argument(
        "--report", type=Path, default=Path("reports/teacher_guidance.json")
    )
    guide.add_argument(
        "--preview", type=Path, default=Path("reports/teacher_guidance.png")
    )
    guide.add_argument("--count", type=int, default=256)
    guide.add_argument("--steps", type=int, default=50)
    guide.add_argument("--intervention-time", type=float, default=0.5)
    guide.add_argument("--guidance-strength", type=float, default=200.0)
    guide.add_argument("--seed", type=int, default=23)
    guide.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    guide.set_defaults(handler=_guide_teacher)

    compare = commands.add_parser(
        "compare-responses",
        help="compare identity and fitted-scalar response baselines",
    )
    compare.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/teacher.pt")
    )
    compare.add_argument("--response-checkpoint", type=Path)
    compare.add_argument(
        "--targets", type=Path, default=Path("data/benchmark/validation_targets.npz")
    )
    compare.add_argument(
        "--report", type=Path, default=Path("reports/response_baselines.json")
    )
    compare.add_argument(
        "--preview", type=Path, default=Path("reports/response_baselines.png")
    )
    compare.add_argument("--calibration-count", type=int, default=128)
    compare.add_argument("--calibration-seed", type=int, default=23)
    compare.add_argument("--target-offset", type=int, default=128)
    compare.add_argument("--count", type=int, default=128)
    compare.add_argument("--steps", type=int, default=50)
    compare.add_argument("--intervention-time", type=float, default=0.5)
    compare.add_argument("--guidance-strength", type=float, default=200.0)
    compare.add_argument("--seeds", type=int, nargs="+", default=[29, 31, 37])
    compare.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    compare.set_defaults(handler=_compare_responses)

    response = commands.add_parser(
        "train-response", help="train the oracle-state response model"
    )
    response.add_argument("--data", type=Path, default=Path("data/benchmark"))
    response.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/teacher.pt")
    )
    response.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/response.pt")
    )
    response.add_argument(
        "--report", type=Path, default=Path("reports/response_training.json")
    )
    response.add_argument("--epochs", type=int, default=20)
    response.add_argument("--batch-size", type=int, default=128)
    response.add_argument("--learning-rate", type=float, default=1e-3)
    response.add_argument("--base-channels", type=int, default=32)
    response.add_argument("--train-limit", type=int)
    response.add_argument("--development-count", type=int, default=200)
    response.add_argument("--steps", type=int, default=50)
    response.add_argument("--intervention-time", type=float, default=0.5)
    response.add_argument("--guidance-strength", type=float, default=200.0)
    response.add_argument("--train-seed", type=int, default=101)
    response.add_argument("--development-seed", type=int, default=103)
    response.add_argument("--seed", type=int, default=41)
    response.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    response.set_defaults(handler=_train_response)

    analyze = commands.add_parser(
        "analyze-e1-validity", help="diagnose the E1 learned-response validity deficit"
    )
    analyze.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    analyze.add_argument(
        "--response-checkpoint", type=Path, default=Path("artifacts/e1-response.pt")
    )
    analyze.add_argument(
        "--targets", type=Path, default=Path("data/benchmark/validation_targets.npz")
    )
    analyze.add_argument(
        "--reference-report", type=Path, default=Path("reports/e1-oracle-response.json")
    )
    analyze.add_argument(
        "--csv",
        type=Path,
        default=Path("results/A1-e1-validity-analysis/per-sample.csv"),
    )
    analyze.add_argument(
        "--report", type=Path, default=Path("reports/a1-e1-validity.json")
    )
    analyze.add_argument(
        "--figure", type=Path, default=Path("reports/a1-e1-validity.png")
    )
    analyze.add_argument(
        "--summary", type=Path, default=Path("reports/a1-e1-validity-summary.md")
    )
    analyze.add_argument("--target-offset", type=int, default=200)
    analyze.add_argument("--count", type=int, default=800)
    analyze.add_argument("--steps", type=int, default=50)
    analyze.add_argument("--intervention-time", type=float, default=0.5)
    analyze.add_argument("--guidance-strength", type=float, default=200.0)
    analyze.add_argument("--seeds", type=int, nargs="+", default=[29, 31, 37])
    analyze.add_argument("--reproduction-tolerance", type=float, default=1e-6)
    analyze.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    analyze.set_defaults(handler=_analyze_e1_validity)

    summarize = commands.add_parser(
        "summarize-a1-validity", help="render the committed A1 summary"
    )
    summarize.add_argument(
        "--report", type=Path, default=Path("reports/a1-e1-validity.json")
    )
    summarize.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/A1-e1-validity-analysis/summary.md"),
    )
    summarize.set_defaults(handler=_summarize_a1_validity)

    analyze_e2 = commands.add_parser(
        "analyze-e2-validity",
        help="diagnose the residual E2 structured-response validity deficit",
    )
    analyze_e2.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    analyze_e2.add_argument(
        "--response-checkpoint",
        type=Path,
        default=Path("artifacts/e2-structured-response.pt"),
    )
    analyze_e2.add_argument(
        "--training-report",
        type=Path,
        default=Path("reports/e2-structured-training.json"),
    )
    analyze_e2.add_argument(
        "--targets",
        type=Path,
        default=Path("data/benchmark/e2_confirmation_targets.npz"),
    )
    analyze_e2.add_argument(
        "--reference-report",
        type=Path,
        default=Path("reports/e2-structure-aware-confirmation.json"),
    )
    analyze_e2.add_argument(
        "--csv",
        type=Path,
        default=Path("results/A3-e2-validity-analysis/per-sample.csv"),
    )
    analyze_e2.add_argument(
        "--report", type=Path, default=Path("reports/a3-e2-validity.json")
    )
    analyze_e2.add_argument(
        "--figure", type=Path, default=Path("reports/a3-e2-validity.png")
    )
    analyze_e2.add_argument(
        "--summary", type=Path, default=Path("reports/a3-e2-validity-summary.md")
    )
    analyze_e2.add_argument("--count", type=int, default=1000)
    analyze_e2.add_argument("--target-seed", type=int, default=6606)
    analyze_e2.add_argument("--steps", type=int, default=50)
    analyze_e2.add_argument("--intervention-time", type=float, default=0.5)
    analyze_e2.add_argument("--guidance-strength", type=float, default=200.0)
    analyze_e2.add_argument("--seeds", type=int, nargs="+", default=[43, 47, 53])
    analyze_e2.add_argument("--reproduction-tolerance", type=float, default=1e-6)
    analyze_e2.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    analyze_e2.set_defaults(handler=_analyze_e2_validity)

    summarize_a3 = commands.add_parser(
        "summarize-a3-validity", help="render the committed A3 summary"
    )
    summarize_a3.add_argument(
        "--report", type=Path, default=Path("reports/a3-e2-validity.json")
    )
    summarize_a3.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/A3-e2-validity-analysis/summary.md"),
    )
    summarize_a3.set_defaults(handler=_summarize_a3_validity)

    confirmation = commands.add_parser(
        "generate-e2-confirmation",
        help="generate the registered fresh E2 confirmation targets",
    )
    confirmation.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark/e2_confirmation_targets.npz"),
    )
    confirmation.add_argument("--count", type=int, default=1000)
    confirmation.add_argument("--seed", type=int, default=6606)
    confirmation.set_defaults(handler=_generate_e2_confirmation)

    structured = commands.add_parser(
        "train-structured-response",
        help="train and select registered E2 response candidates",
    )
    structured.add_argument("--data", type=Path, default=Path("data/benchmark"))
    structured.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    structured.add_argument(
        "--teacher-report", type=Path, default=Path("reports/e1-teacher-training.json")
    )
    structured.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/e2-structured-response.pt")
    )
    structured.add_argument(
        "--recovery-checkpoint",
        type=Path,
        default=Path("artifacts/e2-structured-recovery.pt"),
    )
    structured.add_argument(
        "--report", type=Path, default=Path("reports/e2-structured-training.json")
    )
    structured.add_argument(
        "--loss-weights", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1]
    )
    structured.add_argument("--epochs", type=int, default=20)
    structured.add_argument("--batch-size", type=int, default=128)
    structured.add_argument("--learning-rate", type=float, default=0.001)
    structured.add_argument("--base-channels", type=int, default=32)
    structured.add_argument("--train-limit", type=int)
    structured.add_argument("--development-count", type=int, default=200)
    structured.add_argument("--steps", type=int, default=50)
    structured.add_argument("--intervention-time", type=float, default=0.5)
    structured.add_argument("--guidance-strength", type=float, default=200.0)
    structured.add_argument("--train-seed", type=int, default=101)
    structured.add_argument("--development-seed", type=int, default=103)
    structured.add_argument("--seed", type=int, default=41)
    structured.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    structured.set_defaults(handler=_train_structured_response)

    confirm = commands.add_parser(
        "confirm-e2", help="run the one-time registered E2 confirmation"
    )
    confirm.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    confirm.add_argument(
        "--e1-checkpoint", type=Path, default=Path("artifacts/e1-response.pt")
    )
    confirm.add_argument(
        "--e1-report", type=Path, default=Path("reports/e1-response-training.json")
    )
    confirm.add_argument(
        "--structured-checkpoint",
        type=Path,
        default=Path("artifacts/e2-structured-response.pt"),
    )
    confirm.add_argument(
        "--training-report",
        type=Path,
        default=Path("reports/e2-structured-training.json"),
    )
    confirm.add_argument(
        "--targets",
        type=Path,
        default=Path("data/benchmark/e2_confirmation_targets.npz"),
    )
    confirm.add_argument(
        "--report",
        type=Path,
        default=Path("reports/e2-structure-aware-confirmation.json"),
    )
    confirm.add_argument(
        "--preview",
        type=Path,
        default=Path("reports/e2-structure-aware-confirmation.png"),
    )
    confirm.add_argument("--count", type=int, default=1000)
    confirm.add_argument("--target-seed", type=int, default=6606)
    confirm.add_argument("--steps", type=int, default=50)
    confirm.add_argument("--intervention-time", type=float, default=0.5)
    confirm.add_argument("--guidance-strength", type=float, default=200.0)
    confirm.add_argument("--seeds", type=int, nargs="+", default=[43, 47, 53])
    confirm.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    confirm.set_defaults(handler=_confirm_e2)

    summarize_e2 = commands.add_parser(
        "summarize-e2", help="render the committed E2 summary"
    )
    summarize_e2.add_argument(
        "--report",
        type=Path,
        default=Path("reports/e2-structure-aware-confirmation.json"),
    )
    summarize_e2.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E2-structure-aware-response/summary.md"),
    )
    summarize_e2.set_defaults(handler=_summarize_e2)

    calibrate = commands.add_parser(
        "calibrate-teacher-guidance",
        help="run or resume the registered E3 teacher-guidance calibration",
    )
    calibrate.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    calibrate.add_argument(
        "--teacher-report", type=Path, default=Path("reports/e1-teacher-training.json")
    )
    calibrate.add_argument(
        "--development-targets",
        type=Path,
        default=Path("data/benchmark/validation_targets.npz"),
    )
    calibrate.add_argument(
        "--confirmation-targets",
        type=Path,
        default=Path("data/benchmark/e3_confirmation_targets.npz"),
    )
    calibrate.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/E3-teacher-guidance-calibration"),
    )
    calibrate.add_argument(
        "--report",
        type=Path,
        default=Path("reports/e3-teacher-guidance-calibration.json"),
    )
    calibrate.add_argument(
        "--figure",
        type=Path,
        default=Path("reports/e3-teacher-guidance-calibration.png"),
    )
    calibrate.add_argument(
        "--summary",
        type=Path,
        default=Path("reports/e3-teacher-guidance-calibration-summary.md"),
    )
    calibrate.add_argument(
        "--spec",
        type=Path,
        default=Path("experiments/E3-teacher-guidance-calibration/spec.md"),
    )
    calibrate.add_argument(
        "--strengths", type=float, nargs="+", default=[50, 100, 200, 400, 800]
    )
    calibrate.add_argument(
        "--intervention-times", type=float, nargs="+", default=[0.3, 0.5, 0.7]
    )
    calibrate.add_argument("--development-count", type=int, default=200)
    calibrate.add_argument(
        "--development-seeds", type=int, nargs="+", default=[103, 107, 109]
    )
    calibrate.add_argument("--confirmation-count", type=int, default=1000)
    calibrate.add_argument("--confirmation-target-seed", type=int, default=7707)
    calibrate.add_argument(
        "--confirmation-seeds", type=int, nargs="+", default=[59, 61, 67]
    )
    calibrate.add_argument("--steps", type=int, default=50)
    calibrate.add_argument("--batch-size", type=int, default=128)
    calibrate.add_argument("--reference-strength", type=float, default=200.0)
    calibrate.add_argument("--reference-time", type=float, default=0.5)
    calibrate.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    calibrate.set_defaults(handler=_calibrate_teacher_guidance)

    summarize_e3 = commands.add_parser(
        "summarize-e3", help="render the committed E3 calibration summary"
    )
    summarize_e3.add_argument(
        "--report",
        type=Path,
        default=Path("reports/e3-teacher-guidance-calibration.json"),
    )
    summarize_e3.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E3-teacher-guidance-calibration/summary.md"),
    )
    summarize_e3.set_defaults(handler=_summarize_e3)

    headroom = commands.add_parser(
        "run-e4-headroom",
        help="run or resume the registered E4 teacher control-headroom study",
    )
    headroom.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("artifacts/e1-teacher.pt")
    )
    headroom.add_argument(
        "--teacher-report", type=Path, default=Path("reports/e1-teacher-training.json")
    )
    headroom.add_argument(
        "--development-targets",
        type=Path,
        default=Path("data/benchmark/validation_targets.npz"),
    )
    headroom.add_argument(
        "--confirmation-targets",
        type=Path,
        default=Path("data/benchmark/e4_confirmation_targets.npz"),
    )
    headroom.add_argument(
        "--results-dir", type=Path, default=Path("results/E4-teacher-control-headroom")
    )
    headroom.add_argument(
        "--report", type=Path, default=Path("reports/e4-teacher-control-headroom.json")
    )
    headroom.add_argument(
        "--figure", type=Path, default=Path("reports/e4-teacher-control-headroom.png")
    )
    headroom.add_argument(
        "--summary",
        type=Path,
        default=Path("reports/e4-teacher-control-headroom-summary.md"),
    )
    headroom.add_argument(
        "--spec",
        type=Path,
        default=Path("experiments/E4-teacher-control-headroom/spec.md"),
    )
    headroom.add_argument(
        "--windows", nargs="+", default=["single", "short", "long", "all"]
    )
    headroom.add_argument(
        "--total-strengths", type=float, nargs="+", default=[100, 200, 400, 800, 1600]
    )
    headroom.add_argument(
        "--slide-times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5]
    )
    headroom.add_argument(
        "--slide-fractions", type=float, nargs="+", default=[0.5, 0.75, 1.0]
    )
    headroom.add_argument("--development-count", type=int, default=200)
    headroom.add_argument(
        "--development-seeds", type=int, nargs="+", default=[103, 107, 109]
    )
    headroom.add_argument("--confirmation-count", type=int, default=1000)
    headroom.add_argument("--confirmation-target-seed", type=int, default=8808)
    headroom.add_argument(
        "--confirmation-seeds", type=int, nargs="+", default=[71, 73, 79]
    )
    headroom.add_argument("--steps", type=int, default=50)
    headroom.add_argument("--batch-size", type=int, default=128)
    headroom.add_argument("--reference-strength", type=float, default=100.0)
    headroom.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    headroom.set_defaults(handler=_run_e4_headroom)

    summarize_e4 = commands.add_parser(
        "summarize-e4", help="render the committed E4 headroom summary"
    )
    summarize_e4.add_argument(
        "--report", type=Path, default=Path("reports/e4-teacher-control-headroom.json")
    )
    summarize_e4.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/E4-teacher-control-headroom/summary.md"),
    )
    summarize_e4.set_defaults(handler=_summarize_e4)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    # Registered historical paths belong to their immutable run tags. Generic
    # temporary fixtures and reusable commands still work in the modern layout.
    from guidance_benchmark.core.historical import reject_closed_run

    registered = {
        "calibrate-teacher-guidance": (
            "spec",
            "experiments/E3-teacher-guidance-calibration/spec.md",
            "exp/E3-final",
        ),
        "run-e4-headroom": (
            "spec",
            "experiments/E4-teacher-control-headroom/spec.md",
            "exp/E4-final",
        ),
        "confirm-e2": (
            "targets",
            "data/benchmark/e2_confirmation_targets.npz",
            "exp/E2-final",
        ),
        "generate-e2-confirmation": (
            "output",
            "data/benchmark/e2_confirmation_targets.npz",
            "exp/E2-final",
        ),
    }
    if args.command in registered:
        field, path, tag = registered[args.command]
        if Path(getattr(args, field)).resolve() == Path(path).resolve():
            reject_closed_run(tag)
    if not args.command.startswith("summarize"):
        for value in vars(args).values():
            if (
                isinstance(value, Path)
                and value.parent.resolve() == Path("artifacts").resolve()
            ):
                if value.name.startswith(("e1-", "e2-")):
                    reject_closed_run(
                        "exp/E2-final"
                        if value.name.startswith("e2-")
                        else "exp/E1-final"
                    )
    args.handler(args)


if __name__ == "__main__":
    main()
