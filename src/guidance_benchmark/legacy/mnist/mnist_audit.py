"""A5: audit saved MNIST quality components and real-data pixel acceptance."""

from __future__ import annotations

from guidance_benchmark.core.historical import reject_closed_run

from guidance_benchmark.core.source_paths import source_path

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from guidance_benchmark.core.io import _atomic_json, _atomic_npz, _atomic_text
from guidance_benchmark.core.statistics import _wilson_interval
from guidance_benchmark.legacy.mnist.mnist import (
    balanced_targets,
    bank_indices,
    image_tensor,
    manifold_membership,
    neighbor_radii,
    pixel_features,
)
from guidance_benchmark.legacy.mnist.mnist_data import file_hash
from guidance_benchmark.core.devices import select_device

LOGGER = logging.getLogger(__name__)


def event(status: str, **details: object) -> None:
    LOGGER.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": status,
                **details,
            }
        )
    )


def components(
    confidence: np.ndarray, membership: np.ndarray, finite: np.ndarray, threshold: float
) -> dict[str, object]:
    if (
        confidence.ndim != 1
        or membership.shape != confidence.shape
        or finite.shape != confidence.shape
        or not len(confidence)
    ):
        raise ValueError("component arrays must be aligned and nonempty")
    confident = (confidence >= threshold) & finite
    member = membership & finite
    categories = {
        "both_pass": int((confident & member).sum()),
        "confidence_only_reject": int((~confident & member & finite).sum()),
        "manifold_only_reject": int((confident & ~member & finite).sum()),
        "both_reject": int((~confident & ~member & finite).sum()),
        "nonfinite": int((~finite).sum()),
    }
    return {
        "count": len(confidence),
        "confidence_pass": float(confident.mean()),
        "membership_pass": float(member.mean()),
        "joint_quality": float((confident & member).mean()),
        "categories": categories,
        "confidence_quantiles": np.quantile(
            confidence[finite], [0.05, 0.5, 0.95]
        ).tolist()
        if finite.any()
        else None,
    }


def real_quality_bounds(
    membership: float, accuracy: float, gate: float = 0.80
) -> dict[str, object]:
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in (membership, accuracy, gate)):
        raise ValueError("bounds require finite rates")
    confidence_lower = 0.95 * accuracy
    lower = max(0.0, membership + confidence_lower - 1)
    interpretation = (
        "real_pixel_rejection_exceeds_quality_allowance"
        if membership < gate
        else "real_proxy_lower_bound_meets_gate"
        if lower >= gate - 1e-12
        else "real_joint_quality_undetermined"
    )
    return {
        "confidence_lower_bound": confidence_lower,
        "joint_lower_bound": lower,
        "joint_upper_bound": membership,
        "interpretation": interpretation,
    }


def inspect_saved(
    e6: dict[str, object], root: Path
) -> tuple[dict[str, object], dict[str, str]]:
    state = json.loads((root / "run.json").read_text())
    if state["provenance"] != e6["provenance"]:
        raise ValueError("E6 recovery/report provenance mismatch")
    threshold = e6["confidence_threshold"]
    results, hashes = {}, {}
    for family, arms in e6["development"].items():
        results[family] = {}
        for name, arm in arms.items():
            per_seed = []
            for seed_index, seed in enumerate(arm["seeds"]):
                key = f"development-{family}-{name}-{seed}"
                path = root / "units" / (key + ".npz")
                record_path = path.with_suffix(".json")
                if file_hash(record_path) != state["completed"][key]:
                    raise ValueError("E6 saved JSON integrity mismatch")
                unit = json.loads(record_path.read_text())
                if (
                    file_hash(path) != unit["artifact_sha256"]
                    or unit["metrics"] != arm["per_seed"][seed_index]
                ):
                    raise ValueError("E6 saved artifact/report mismatch")
                if (
                    unit["config"]["phase"] != "development"
                    or unit["config"]["seed"] != seed
                    or unit["config"]["family"] != family
                    or unit["config"]["tau"] != arm["tau"]
                    or unit["config"]["strength"] != arm["strength"]
                ):
                    raise ValueError("E6 saved arm configuration mismatch")
                if (
                    unit["config"]["model_hashes"] != e6["model_hashes"]
                    or unit["config"]["threshold"] != threshold
                    or unit["config"]["count"]
                    != e6["provenance"]["config"]["development_count"]
                ):
                    raise ValueError("E6 saved model/threshold/count mismatch")
                hashes[str(path)] = file_hash(path)
                hashes[str(record_path)] = file_hash(record_path)
                with np.load(path, allow_pickle=False) as saved:
                    count = unit["config"]["count"]
                    expected_ids = np.array(
                        [f"e6-development-{i:06d}" for i in range(count)]
                    )
                    if not np.array_equal(saved["sample_ids"], expected_ids) or saved[
                        "raw_images"
                    ].shape != (count, 32, 32):
                        raise ValueError("E6 saved sample IDs/shape mismatch")
                    if not np.array_equal(
                        saved["targets"], balanced_targets(count, 1201)
                    ):
                        raise ValueError("E6 saved targets differ from registration")
                    finite = np.isfinite(saved["raw_images"]).all(axis=(1, 2))
                    confidence, member = saved["confidence"], saved["in_pixel_manifold"]
                    quality = finite & member & (confidence >= threshold)
                    success = quality & (saved["evaluator_class"] == saved["targets"])
                    if not np.array_equal(
                        quality, saved["quality_proxy"]
                    ) or not np.array_equal(success, saved["success_proxy"]):
                        raise ValueError("E6 saved quality/CSR flags disagree")
                    if (
                        abs(
                            float(quality.mean())
                            - unit["metrics"]["quality_proxy_rate"]
                        )
                        > 1e-6
                        or abs(float(success.mean()) - unit["metrics"]["CSR_proxy"])
                        > 1e-6
                    ):
                        raise ValueError("E6 saved metrics do not reproduce report")
                    result = components(confidence, member, finite, threshold)
                per_seed.append({"seed": seed, **result})
            results[family][name] = {
                "per_seed": per_seed,
                "aggregate": {
                    metric: {
                        "mean": float(np.mean([r[metric] for r in per_seed])),
                        "std": float(np.std([r[metric] for r in per_seed])),
                    }
                    for metric in (
                        "confidence_pass",
                        "membership_pass",
                        "joint_quality",
                    )
                },
            }
    return results, hashes


def real_membership(
    raw: np.ndarray,
    original_ids: np.ndarray,
    reference: torch.Tensor,
    radii: torch.Tensor,
    *,
    root: Path,
    config: dict[str, object],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    path = root / "real-recovery.json"
    state = {"config": config, "completed": {}}
    if path.exists():
        state = json.loads(path.read_text())
        if state["config"] != config:
            raise ValueError("real-membership recovery configuration mismatch")
    _atomic_json(state, path)
    memberships, nearest = [], []
    for start in range(0, len(raw), batch_size):
        end = min(start + batch_size, len(raw))
        unit = root / f"real-{start:06d}.npz"
        if str(start) in state["completed"]:
            if not unit.exists() or file_hash(unit) != state["completed"][str(start)]:
                raise ValueError("real-membership cache integrity mismatch")
            with np.load(unit, allow_pickle=False) as saved:
                if not np.array_equal(saved["original_ids"], original_ids[start:end]):
                    raise ValueError("real-membership cache ID mismatch")
                member, distance = saved["membership"].copy(), saved["nearest"].copy()
            event("real_batch_reused", start=start, end=end)
        else:
            event("real_batch_started", start=start, end=end)
            features = pixel_features(
                image_tensor(raw[start:end], device, teacher=False)[:, 0]
            )
            member = manifold_membership(features, reference, radii).cpu().numpy()
            distance = torch.cdist(features, reference).min(1).values.cpu().numpy()
            _atomic_npz(
                unit,
                original_ids=original_ids[start:end],
                membership=member,
                nearest=distance,
            )
            state["completed"][str(start)] = file_hash(unit)
            _atomic_json(state, path)
            event("real_batch_checkpointed", start=start, end=end)
        if (
            member.shape != (end - start,)
            or distance.shape != member.shape
            or member.dtype != np.bool_
        ):
            raise ValueError("real-membership cache shape/type mismatch")
        memberships.append(member)
        nearest.append(distance)
    return np.concatenate(memberships), np.concatenate(nearest)


def render(report: dict[str, object]) -> str:
    real = report["real_development"]
    lines = [
        "# A5: MNIST Quality-Proxy Audit",
        "",
        f"Outcome: **{report['bounds']['interpretation']}**.",
        "",
        f"Real pixel membership: {real['membership_rate']:.6f}; Wilson 95%: `{real['wilson_95']}`.",
        f"Real joint-quality bound: [{report['bounds']['joint_lower_bound']:.6f}, {report['bounds']['joint_upper_bound']:.6f}].",
        "Real confidence scores were not saved; the bound uses calibration, without assuming independence.",
        "",
        "| Family/arm | Confidence pass | Pixel membership | Joint quality |",
        "|---|---|---|---|",
    ]
    for family, arms in report["saved_components"].items():
        for name, arm in arms.items():
            cells = [
                f"{arm['aggregate'][metric]['mean']:.6f} ± {arm['aggregate'][metric]['std']:.6f}"
                for metric in ("confidence_pass", "membership_pass", "joint_quality")
            ]
            lines.append(f"| {family}/{name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "All saved arms/seeds and disjoint rejection counts are in the report.",
        "E6 remains negative. No model calls, new sampling, training or threshold changes.",
        "Neither real confirmation nor official/disk test archives were opened.",
        "",
    ]
    return "\n".join(lines)


def audit(
    *,
    e6_path: Path,
    e6_root: Path,
    data_root: Path,
    output_root: Path,
    spec: Path,
    device_name: str = "cuda",
    require_clean: bool = False,
    report_root: Path = Path("reports"),
) -> dict[str, object]:
    if require_clean:
        reject_closed_run("analysis/A5-final")
    from guidance_benchmark.core.runtime import _run_context

    device = select_device(device_name)
    context = json.loads(json.dumps(_run_context(device)))
    context["loaded_modules"] = os.environ.get("LOADEDMODULES", "")
    context["resources"] = {
        "gpu_count": 1,
        "cores": 4,
        "host_memory_gb": 16,
        "walltime_seconds": 900,
    }
    if require_clean and context["git_dirty"] is not False:
        raise ValueError("formal A5 requires a clean Git worktree")
    started = datetime.now(timezone.utc).isoformat()
    e6 = json.loads(e6_path.read_text())
    if e6["status"] != "development_no_eligible_teacher_guidance":
        raise ValueError("A5 requires E6's frozen negative development result")
    for name in ("mnist", "mnist_data"):
        if file_hash(source_path(name)) != e6["provenance"]["sources"][name]:
            raise ValueError("quality helper source differs from the E6 definition")
    manifest_path = data_root / "manifest.json"
    if file_hash(manifest_path) != e6["provenance"]["manifest_sha256"]:
        raise ValueError("MNIST dataset manifest differs from E6")
    manifest = json.loads(manifest_path.read_text())
    arrays = {}
    input_hashes = {
        str(e6_path): file_hash(e6_path),
        str(manifest_path): file_hash(manifest_path),
    }
    for split in ("train", "development"):
        path = data_root / (split + ".npz")
        digest = file_hash(path)
        if (
            digest != e6["provenance"]["split_sha256"][split]
            or digest != manifest["split_sha256"][split]
        ):
            raise ValueError("MNIST input partition integrity mismatch")
        input_hashes[str(path)] = digest
        with np.load(path, allow_pickle=False) as saved:
            arrays[split] = {
                name: saved[name].copy()
                for name in ("images", "labels", "original_indices")
            }
    training, development = arrays["train"], arrays["development"]
    local_ids = bank_indices(
        np.arange(len(training["images"])),
        training["labels"],
        e6["provenance"]["config"]["reference_per_class"],
    )
    if not np.array_equal(
        training["original_indices"][local_ids], e6["reference_indices"]
    ):
        raise ValueError("real reference IDs differ from E6")
    source_hashes = {
        name: file_hash(source_path(name))
        for name in (
            "mnist_audit",
            "mnist",
            "mnist_data",
            "calibration",
            "cli",
            "evaluation",
        )
    }
    config = {
        "input_sha256": input_hashes,
        "source_sha256": source_hashes,
        "spec_sha256": file_hash(spec),
        "k": 3,
        "batch_size": 128,
        "device": str(device),
        "software": {
            name: context[name]
            for name in ("python_version", "torch_version", "numpy_version")
        },
    }
    reference = pixel_features(
        image_tensor(training["images"][local_ids], device, teacher=False)[:, 0]
    )
    radii = neighbor_radii(reference)
    members, nearest = real_membership(
        development["images"],
        development["original_indices"],
        reference,
        radii,
        root=output_root,
        config=config,
        device=device,
    )
    components_by_arm, unit_hashes = inspect_saved(e6, e6_root)
    accuracy = e6["models"]["evaluator"]["selected_metrics"]["validation_accuracy"]
    accuracy = round(accuracy * len(members)) / len(members)
    rate = float(members.mean())
    report = context | {
        "started_at": started,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "source_e6_job": e6["scheduler_job_id"],
        "source_e6_commit": e6["git_commit"],
        "saved_unit_sha256": unit_hashes,
        "saved_components": components_by_arm,
        "real_development": {
            "count": len(members),
            "membership_rate": rate,
            "wilson_95": _wilson_interval(int(members.sum()), len(members)),
            "per_digit": {
                str(digit): float(members[development["labels"] == digit].mean())
                for digit in range(10)
            },
            "radius_quantiles": torch.quantile(
                radii, torch.tensor([0.05, 0.5, 0.95], device=device)
            )
            .cpu()
            .tolist(),
            "nearest_distance_quantiles": np.quantile(
                nearest, [0.05, 0.5, 0.95]
            ).tolist(),
        },
        "bounds": real_quality_bounds(rate, accuracy),
        "e6_status_unchanged": e6["status"],
    }
    _atomic_json(report, report_root / "a5-mnist-quality-proxy-audit.json")
    _atomic_text(
        render(report), report_root / "a5-mnist-quality-proxy-audit-summary.md"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4), facecolor="white")
    labels = ["Real development", "Flow unguided", "Diffusion unguided"]
    values = [rate] + [
        components_by_arm[name]["unguided"]["aggregate"]["membership_pass"]["mean"]
        for name in ("flow", "diffusion")
    ]
    axis.bar(labels, values, color=["#777777", "#2866ad", "#d48232"])
    axis.axhline(
        0.8, color="red", linestyle="--", label="E6 quality floor (joint proxy)"
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Pixel-manifold membership rate")
    axis.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(
        report_root / "a5-mnist-quality-proxy-audit.png", dpi=300, facecolor="white"
    )
    plt.close(figure)
    event("a5_completed", interpretation=report["bounds"]["interpretation"])
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    reject_closed_run("analysis/A5-final")
    audit(
        e6_path=Path("reports/e6-mnist-teacher-calibration.json"),
        e6_root=Path("results/E6-mnist-teacher-calibration"),
        data_root=Path("data/mnist"),
        output_root=Path("results/A5-mnist-quality-proxy-audit"),
        spec=Path("analysis/A5-mnist-quality-proxy-audit/spec.md"),
        device_name=args.device,
        require_clean=True,
    )


if __name__ == "__main__":
    main()
