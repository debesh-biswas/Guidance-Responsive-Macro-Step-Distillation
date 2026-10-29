"""Fixed final-checkpoint development evaluation; no best-image/epoch selection."""

from __future__ import annotations
import gc
from functools import partial
import hashlib
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from guidance_benchmark.pixart.layout.backends import (
    ExternalEvaluator,
    reference_sampler,
)
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response.protocol import calibration
from guidance_benchmark.pixart.student.controls import (
    TeacherGenerator,
    TEACHER_METHODS,
    collect_units,
    report_units,
    validate_store,
    budget_stop,
)
from guidance_benchmark.pixart.student.protocol import config, spatial_row, demo_rows
from guidance_benchmark.pixart.student.runtime import StudentCheckpoint, GracefulStop
from guidance_benchmark.pixart.student.reporting import assert_report_equivalent
from guidance_benchmark.pixart.student.metrics import (
    PlacementEvaluator,
    PLACEMENT_FIELDS,
    DISTRIBUTION_FIELDS,
    METRIC_PROTOCOL,
)


def rows() -> list[dict[str, Any]]:
    result = [
        json.loads(line)
        for line in Path("data/e11-pixart-prompts/development.jsonl")
        .read_text()
        .splitlines()
    ]
    if len(result) != config()["development_count"]:
        raise ValueError("development count changed")
    return result


def clip_condition(
    evaluator: ExternalEvaluator, image: np.ndarray, row: dict[str, Any]
) -> float:
    from PIL import Image

    text = evaluator.clip_processor(
        text=[row["prompt"]],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to("cuda")
    visual = evaluator.clip_processor(
        images=Image.fromarray(image), return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        a = evaluator.clip.get_text_features(**text)
        b = evaluator.clip.get_image_features(**visual)
        return float(
            (
                (a / a.norm(dim=-1, keepdim=True)) * (b / b.norm(dim=-1, keepdim=True))
            ).sum()
        )


def teacher(root: Path, prepared: dict[str, Any]) -> dict[str, Any]:
    development = rows()
    cfg = config()
    store = Store(root / "teacher", prepared["fingerprint"])
    cached = store.frozen("report")
    if cached is not None:
        return validated_teacher(root, prepared, development)
    if budget_stop():
        raise GracefulStop("allocation deadline before teacher setup")
    started = time.perf_counter()
    backend = TeacherGenerator(
        prepared["models"]["teacher"],
        development
        + [spatial_row(r) for r in development]
        + demo_rows(development)
        + [spatial_row(r) for r in demo_rows(development)],
    )
    evaluator = PlacementEvaluator(prepared["evaluator"])
    setup = time.perf_counter() - started
    try:
        demo = Store(
            root / "demo", dict(prepared["fingerprint"], scope="E12-qualitative-demo")
        )
        collect_units(
            demo,
            demo_rows(development),
            [9803],
            TEACHER_METHODS,
            backend.control,
            evaluator.evaluate,
            partial(clip_condition, evaluator),
        )
        collect_units(
            store,
            development,
            cfg["development_seeds"],
            TEACHER_METHODS,
            backend.control,
            evaluator.evaluate,
            partial(clip_condition, evaluator),
        )
        report = report_units(
            store, development, cfg["development_seeds"], TEACHER_METHODS, store
        )
        store.freeze("setup", dict(seconds=setup, text_preparation_included=True))
        store.freeze("report", report)
        return report
    finally:
        del backend, evaluator
        gc.collect()
        torch.cuda.empty_cache()


class FreshStudent(TeacherGenerator):
    def __init__(
        self,
        teacher_path: str,
        development: list[dict[str, Any]],
        checkpoint: dict[str, Any],
    ) -> None:
        super().__init__(teacher_path, development)
        self.model.load_state_dict(checkpoint["models"]["unet"], strict=True)
        self.model.eval().requires_grad_(False)

    def control(
        self, row: dict[str, Any], seed: int, guided: bool, trace: bool
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if guided or trace:
            raise ValueError("no guided student is registered in E12")
        text = self.text[row["prompt"], row["category"]]
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        embed = text["embeddings"].cuda()
        mask = text["mask"].cuda()
        noise = torch.randn(
            (1, 4, 64, 64),
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device="cuda",
            dtype=torch.float16,
        )
        torch.cuda.synchronize()
        denoise = time.perf_counter()
        retrieval = denoise - started
        with torch.no_grad():
            latent = reference_sampler()(
                self.model,
                self.scheduler,
                noise,
                noise,
                embed,
                mask,
                steps=4,
                total_steps=900,
            )
            torch.cuda.synchronize()
            denoise_seconds = time.perf_counter() - denoise
            decode_start = time.perf_counter()
            image = self.vae.decode(
                latent / self.vae.config.scaling_factor, return_dict=False
            )[0]
            if not torch.isfinite(image).all():
                from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure

                raise AlgorithmFailure("nonfinite_student_image")
            pixels = (
                ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        torch.cuda.synchronize()
        return pixels, dict(
            valid=True,
            initial_noise_sha256=hashlib.sha256(
                noise.cpu().numpy().tobytes()
            ).hexdigest(),
            end_to_end_seconds=time.perf_counter() - started,
            denoise_seconds=denoise_seconds,
            retrieval_seconds=retrieval,
            decode_seconds=time.perf_counter() - decode_start,
            trace_overhead_seconds=0.0,
            forwards=4,
            backwards=0,
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            _latent=latent[0].float().cpu().numpy(),
        )


def final_checkpoint(
    root: Path,
    prepared: dict[str, Any],
    arm: str,
    seed: int,
    *,
    metadata_only: bool = False,
) -> tuple[dict[str, Any], str]:
    cfg = config()
    directory = root / "training" / str(seed) / arm
    fp = json.loads((directory / "resolved.json").read_text())
    expected = dict(
        prepared["fingerprint"],
        seed=seed,
        arm=arm,
        iterations=cfg["iterations"],
        checkpoint_interval=cfg["checkpoint_interval"],
        soft_stop_seconds=cfg["soft_stop_seconds"],
    )
    if fp != expected:
        raise ValueError("evaluation checkpoint config changed")
    checkpoint = StudentCheckpoint(directory, fp)
    state = (
        checkpoint.latest(metadata_only=True) if metadata_only else checkpoint.latest()
    )
    if state is None or state["step"] != cfg["iterations"]:
        raise ValueError("exact final checkpoint required")
    from guidance_benchmark.pixart.annotations import digest

    model_hash = digest(directory / "latest.json")
    if metadata_only:
        outcome = json.loads((directory / "outcome.json").read_text())
        if (
            outcome.get("status") != "completed"
            or outcome.get("attempted_iterations") != cfg["iterations"]
            or outcome.get("latest_sha256") != model_hash
            or outcome.get("fingerprint_sha256") != digest(directory / "resolved.json")
        ):
            raise ValueError("final checkpoint completion provenance mismatch")
    return state, model_hash


def validated_teacher(
    root: Path, prepared: dict[str, Any], development: list[dict[str, Any]]
) -> dict[str, Any]:
    cfg = config()
    store = validate_store(
        root / "teacher",
        prepared["fingerprint"],
        development,
        cfg["development_seeds"],
        TEACHER_METHODS,
    )
    validate_store(
        root / "demo",
        dict(prepared["fingerprint"], scope="E12-qualitative-demo"),
        demo_rows(development),
        [9803],
        TEACHER_METHODS,
    )
    report = report_units(
        store, development, cfg["development_seeds"], TEACHER_METHODS, store
    )
    canonical = store.frozen("report")
    assert_report_equivalent(canonical, report, "teacher")
    return canonical


def validated_student(
    root: Path,
    prepared: dict[str, Any],
    arm: str,
    seed: int,
    development: list[dict[str, Any]],
    *,
    metadata_only: bool = False,
) -> dict[str, Any]:
    state, model_hash = final_checkpoint(
        root, prepared, arm, seed, metadata_only=metadata_only
    )
    del state
    generation_seed = config()["development_seeds"][config()["seeds"].index(seed)]
    ledger = validate_store(
        root / "student-images" / str(seed) / arm,
        dict(prepared["fingerprint"], model_pointer_sha256=model_hash),
        development,
        [generation_seed],
        (arm,),
    )
    reference = validate_store(
        root / "teacher",
        prepared["fingerprint"],
        development,
        config()["development_seeds"],
        TEACHER_METHODS,
    )
    report = report_units(ledger, development, [generation_seed], (arm,), reference)
    canonical = ledger.frozen("report")
    assert_report_equivalent(canonical, report, "student")
    return canonical


def student(
    root: Path, prepared: dict[str, Any], arm: str, seed: int
) -> dict[str, Any]:
    cfg = config()
    state, model_hash = final_checkpoint(root, prepared, arm, seed)
    ledger = Store(
        root / "student-images" / str(seed) / arm,
        dict(prepared["fingerprint"], model_pointer_sha256=model_hash),
    )
    development = rows()
    generation_seed = cfg["development_seeds"][cfg["seeds"].index(seed)]
    reference = Store(root / "teacher", prepared["fingerprint"])
    if reference.frozen("report") is None:
        raise ValueError(
            "committed teacher controls required before student evaluation"
        )
    cached = ledger.frozen("report")
    if cached is not None:
        return validated_student(root, prepared, arm, seed, development)
    if budget_stop():
        raise GracefulStop("allocation deadline before student evaluation setup")
    start = time.perf_counter()
    backend = FreshStudent(prepared["models"]["teacher"], development, state)
    del state
    evaluator = PlacementEvaluator(prepared["evaluator"])
    setup = time.perf_counter() - start
    try:
        collect_units(
            ledger,
            development,
            [generation_seed],
            (arm,),
            backend.control,
            evaluator.evaluate,
            partial(clip_condition, evaluator),
        )
        report = report_units(ledger, development, [generation_seed], (arm,), reference)
        ledger.freeze("setup", dict(seconds=setup, checkpoint_loading_included=True))
        ledger.freeze("report", report)
        return report
    finally:
        del backend, evaluator
        gc.collect()
        torch.cuda.empty_cache()


def aggregate(
    root: Path,
    prepared: dict[str, Any],
    *,
    metadata_only: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    from guidance_benchmark.core.io import _atomic_json
    from guidance_benchmark.pixart.layout.metrics import mean_std

    result = {}
    cfg = config()
    thresholds = calibration()
    development = rows()
    try:
        reference = validated_teacher(root, prepared, development)
        reference_error = None
    except (ValueError, OSError, KeyError) as exc:
        reference = None
        reference_error = str(exc)
    for arm in cfg["arms"]:
        per = []
        for seed in cfg["seeds"]:
            try:
                if reference_error:
                    raise ValueError("teacher prerequisite: " + reference_error)
                report = validated_student(
                    root, prepared, arm, seed, development, metadata_only=metadata_only
                )
                item = dict(
                    report["methods"][arm]["per_seed"][0],
                    model_seed=seed,
                    status="validated",
                )
            except (ValueError, OSError, KeyError) as exc:
                item = dict(
                    model_seed=seed,
                    seed=cfg["development_seeds"][cfg["seeds"].index(seed)],
                    status="incomplete",
                    error=str(exc),
                    complete=False,
                    csr=None,
                    clip=None,
                    kid_excess=None,
                    generation_seconds_mean=None,
                    clip_ratio=None,
                    **{
                        field: None
                        for field in (*PLACEMENT_FIELDS, *DISTRIBUTION_FIELDS)
                    },
                )
            per.append(item)
        complete = len(per) == len(cfg["seeds"]) and all(r["complete"] for r in per)
        stats = {
            metric: mean_std([r[metric] for r in per])
            if complete and all(r[metric] is not None for r in per)
            else None
            for metric in (
                "csr",
                "clip",
                "kid_excess",
                "generation_seconds_mean",
                "clip_ratio",
                *PLACEMENT_FIELDS,
                *DISTRIBUTION_FIELDS,
            )
        }
        # Mean seed ratios are descriptive; eligibility uses pooled caption CLIP.
        baseline = reference["methods"]["original"]["per_seed"] if reference else []
        denominator = (
            sum(r["clip"] for r in baseline)
            if len(baseline) == 3 and all(r["clip"] is not None for r in baseline)
            else 0.0
        )
        pooled = (
            sum(r["clip"] for r in per) / denominator
            if complete and denominator > 0
            else None
        )
        eligible = bool(
            complete
            and pooled is not None
            and pooled >= 0.95
            and stats["kid_excess"] is not None
            and stats["kid_excess"]["mean"] <= thresholds["kid_allowance"]
        )
        result[arm] = dict(
            complete=complete,
            eligible_baseline=eligible,
            pooled_clip_ratio=pooled,
            per_seed=per,
            statistics=stats,
        )
    report = dict(
        metric_protocol=dict(METRIC_PROTOCOL),
        status="completed"
        if all(v["complete"] for v in result.values())
        else "incomplete",
        methods=result,
        scientific_scope="Independent baseline evidence; no ours-equipped student,confirmation or acceleration claim.",
    )
    _atomic_json(
        report, output_path if output_path is not None else root / "report.json"
    )
    return report
