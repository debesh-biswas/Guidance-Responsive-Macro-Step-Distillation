"""Command-line interface for benchmark generation and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import DEFAULT_SIZES, save_benchmark
from .evaluation import evaluate_predictions, summarize_samples


def _generate(args: argparse.Namespace) -> None:
    sizes = {"train": 32, "validation": 8, "test": 8} if args.small else DEFAULT_SIZES
    save_benchmark(args.output, sizes=sizes)


def _evaluate(args: argparse.Namespace) -> None:
    with np.load(args.predictions) as predictions, np.load(args.targets) as targets:
        prediction_ids = predictions["sample_ids"]
        target_ids = targets["sample_ids"]
        if not np.array_equal(prediction_ids, target_ids):
            raise ValueError("prediction and target sample_ids must match in order")
        report = evaluate_predictions(predictions["images"], targets["targets"], prediction_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _preview(args: argparse.Namespace) -> None:
    if args.count < 1:
        raise ValueError("preview count must be positive")
    with np.load(args.data / f"{args.split}.npz") as split:
        images = split["images"][: args.count]
        centers = split["centers"][: args.count]
    _save_grid(images, args.output, [f"({center[0]:.2f}, {center[1]:.2f})" for center in centers])


def _save_grid(
    images: np.ndarray,
    output: Path,
    titles: list[str] | None = None,
    points: np.ndarray | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = min(4, len(images))
    rows = (len(images) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(2 * columns, 2 * rows))
    for index, (axis, image) in enumerate(zip(axes.flat, images)):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        if titles:
            axis.set_title(titles[index])
        if points is not None:
            axis.scatter(points[index, 0] * 31, points[index, 1] * 31, marker="x", color="red", s=35)
        axis.axis("off")
    for axis in axes.flat[len(images) :]:
        axis.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _train_teacher(args: argparse.Namespace) -> None:
    from .teacher import select_device, train_teacher

    device = select_device(args.device)
    print(f"training teacher on {device}")
    train_teacher(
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
    print(f"saved checkpoint to {args.checkpoint}")


def _sample_teacher(args: argparse.Namespace) -> None:
    from .teacher import load_teacher, sample_flow, select_device

    device = select_device(args.device)
    model, metadata = load_teacher(args.checkpoint, device)
    images = sample_flow(
        model,
        count=args.count,
        steps=args.steps,
        device=device,
        seed=args.seed,
    ).numpy()
    sample_ids = np.array([f"teacher-{args.seed}-{index:06d}" for index in range(args.count)])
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
    if args.preview:
        _save_grid(images[:16], args.preview)
    print(f"valid image rate: {report['valid_image_rate']:.3f}")
    print(f"saved samples to {args.output}")


def _guide_teacher(args: argparse.Namespace) -> None:
    import torch

    from .teacher import load_teacher, sample_flow_with_intervention, select_device

    with np.load(args.targets) as target_file:
        targets = target_file["targets"][: args.count]
        sample_ids = target_file["sample_ids"][: args.count]
    if len(targets) != args.count:
        raise ValueError("target file contains fewer rows than requested")

    device = select_device(args.device)
    model, _ = load_teacher(args.checkpoint, device)
    unguided, guided = sample_flow_with_intervention(
        model,
        targets=torch.from_numpy(targets),
        steps=args.steps,
        intervention_time=args.intervention_time,
        guidance_strength=args.guidance_strength,
        device=device,
        seed=args.seed,
    )
    unguided_images = unguided.numpy()
    guided_images = guided.numpy()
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
        "valid_image_rate_change": guided_report["valid_image_rate"] - unguided_report["valid_image_rate"],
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
    if args.preview:
        preview_count = min(8, args.count)
        comparison = np.stack((unguided_images[:preview_count], guided_images[:preview_count]), axis=1)
        titles = [label for index in range(preview_count) for label in (f"U {index}", f"G {index}")]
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

    from .teacher import fit_scalar_response, load_teacher, select_device, teacher_intervention_responses

    with np.load(args.targets) as target_file:
        all_targets = target_file["targets"]
        all_ids = target_file["sample_ids"]
    if args.target_offset < args.calibration_count:
        raise ValueError("target_offset must keep evaluation targets disjoint from calibration targets")
    if args.target_offset + args.count > len(all_targets):
        raise ValueError("target file contains fewer rows than requested")

    device = select_device(args.device)
    model, _ = load_teacher(args.checkpoint, device)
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
    targets = all_targets[args.target_offset : args.target_offset + args.count]
    sample_ids = all_ids[args.target_offset : args.target_offset + args.count]
    runs: list[dict[str, object]] = []
    preview_methods: dict[str, np.ndarray] | None = None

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
        method_reports: dict[str, object] = {}
        for name, output in outputs.items():
            evaluated = evaluate_predictions(output.clamp(0, 1).numpy(), targets, sample_ids)
            evaluated.pop("samples")
            predicted_response = output - result["unguided"]
            evaluated["response_mse_to_oracle"] = float(
                torch.mean((predicted_response - result["response"]) ** 2)
            )
            method_reports[name] = evaluated
        runs.append({"seed": seed, "methods": method_reports})
        if preview_methods is None:
            preview_methods = {name: output.clamp(0, 1).numpy() for name, output in outputs.items()}

    metrics = (
        "constraint_satisfaction_rate",
        "valid_image_rate",
        "position_error_valid_mean",
        "response_mse_to_oracle",
    )
    aggregate: dict[str, dict[str, dict[str, float | None]]] = {}
    for method in ("unguided", "identity", "scalar", "oracle"):
        aggregate[method] = {}
        for metric in metrics:
            values = [run["methods"][method][metric] for run in runs]
            finite_values = [float(value) for value in values if value is not None]
            aggregate[method][metric] = (
                {"mean": float(np.mean(finite_values)), "std": float(np.std(finite_values))}
                if finite_values
                else {"mean": None, "std": None}
            )

    report = {
        "checkpoint": str(args.checkpoint),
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
        "calibration_response_mse": {
            "identity": float(torch.mean((calibration["delta"] - calibration["response"]) ** 2)),
            "scalar": float(torch.mean((scalar * calibration["delta"] - calibration["response"]) ** 2)),
        },
        "aggregate": aggregate,
        "runs": runs,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.preview and preview_methods:
        preview_count = min(4, args.count)
        names = ("unguided", "identity", "scalar", "oracle")
        images = np.stack(
            [[preview_methods[name][index] for name in names] for index in range(preview_count)]
        ).reshape(-1, 32, 32)
        titles = [name[0].upper() for _ in range(preview_count) for name in names]
        points = np.repeat(targets[:preview_count], len(names), axis=0)
        _save_grid(images, args.preview, titles, points)
    print(f"fitted scalar: {scalar:.4f}")
    for method in ("unguided", "identity", "scalar", "oracle"):
        csr = aggregate[method]["constraint_satisfaction_rate"]
        validity = aggregate[method]["valid_image_rate"]
        print(
            f"{method:8s} CSR={csr['mean']:.3f}±{csr['std']:.3f} "
            f"valid={validity['mean']:.3f}±{validity['std']:.3f}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gr-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate deterministic benchmark files")
    generate.add_argument("--output", type=Path, default=Path("data/benchmark"))
    generate.add_argument("--small", action="store_true", help="generate tiny smoke-test splits")
    generate.set_defaults(handler=_generate)

    preview = commands.add_parser("preview", help="preview train or validation images")
    preview.add_argument("--data", type=Path, default=Path("data/benchmark"))
    preview.add_argument("--split", choices=("train", "validation"), default="validation")
    preview.add_argument("--count", type=int, default=8)
    preview.add_argument("--output", type=Path, default=Path("reports/preview.png"))
    preview.set_defaults(handler=_preview)

    evaluate = commands.add_parser("evaluate", help="evaluate prediction images against targets")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--targets", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    evaluate.set_defaults(handler=_evaluate)

    train = commands.add_parser("train-teacher", help="train the toy rectified-flow teacher")
    train.add_argument("--data", type=Path, default=Path("data/benchmark"))
    train.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--base-channels", type=int, default=32)
    train.add_argument("--limit", type=int)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    train.set_defaults(handler=_train_teacher)

    sample = commands.add_parser("sample-teacher", help="sample and summarize a trained teacher")
    sample.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    sample.add_argument("--output", type=Path, default=Path("artifacts/teacher_samples.npz"))
    sample.add_argument("--report", type=Path, default=Path("reports/teacher_samples.json"))
    sample.add_argument("--preview", type=Path, default=Path("reports/teacher_samples.png"))
    sample.add_argument("--count", type=int, default=256)
    sample.add_argument("--steps", type=int, default=50)
    sample.add_argument("--seed", type=int, default=23)
    sample.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    sample.set_defaults(handler=_sample_teacher)

    guide = commands.add_parser("guide-teacher", help="compare paired unguided and internally guided samples")
    guide.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    guide.add_argument("--targets", type=Path, default=Path("data/benchmark/validation_targets.npz"))
    guide.add_argument("--output", type=Path, default=Path("artifacts/teacher_guidance.npz"))
    guide.add_argument("--report", type=Path, default=Path("reports/teacher_guidance.json"))
    guide.add_argument("--preview", type=Path, default=Path("reports/teacher_guidance.png"))
    guide.add_argument("--count", type=int, default=256)
    guide.add_argument("--steps", type=int, default=50)
    guide.add_argument("--intervention-time", type=float, default=0.5)
    guide.add_argument("--guidance-strength", type=float, default=200.0)
    guide.add_argument("--seed", type=int, default=23)
    guide.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    guide.set_defaults(handler=_guide_teacher)

    compare = commands.add_parser("compare-responses", help="compare identity and fitted-scalar response baselines")
    compare.add_argument("--checkpoint", type=Path, default=Path("artifacts/teacher.pt"))
    compare.add_argument("--targets", type=Path, default=Path("data/benchmark/validation_targets.npz"))
    compare.add_argument("--report", type=Path, default=Path("reports/response_baselines.json"))
    compare.add_argument("--preview", type=Path, default=Path("reports/response_baselines.png"))
    compare.add_argument("--calibration-count", type=int, default=128)
    compare.add_argument("--calibration-seed", type=int, default=23)
    compare.add_argument("--target-offset", type=int, default=128)
    compare.add_argument("--count", type=int, default=128)
    compare.add_argument("--steps", type=int, default=50)
    compare.add_argument("--intervention-time", type=float, default=0.5)
    compare.add_argument("--guidance-strength", type=float, default=200.0)
    compare.add_argument("--seeds", type=int, nargs="+", default=[29, 31, 37])
    compare.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    compare.set_defaults(handler=_compare_responses)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
