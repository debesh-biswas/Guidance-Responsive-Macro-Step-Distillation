"""Paired teacher caption/box controls with fixed-order images and failure isolation."""

from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from PIL import Image
from guidance_benchmark.core.io import _atomic_npz
from guidance_benchmark.pixart.annotations import digest
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure, sample_path
from guidance_benchmark.pixart.layout.protocol import arm_named
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.layout.metrics import kid, mean_std, wilson
from guidance_benchmark.pixart.response.backend import WindowGenerator
from guidance_benchmark.pixart.response.protocol import noise_seed
from guidance_benchmark.pixart.student.protocol import spatial_row, config
from guidance_benchmark.pixart.student.runtime import GracefulStop, stopping
from guidance_benchmark.pixart.student.metrics import (
    frechet_distance,
    METRIC_PROTOCOL,
    PLACEMENT_FIELDS,
    DISTRIBUTION_FIELDS,
)

TEACHER_METHODS = (
    "original",
    "spatial",
    "original_guided",
    "spatial_guided",
    "reference",
)


def key(seed: int, row: dict[str, Any], method: str) -> str:
    return f"{seed}/{row['image_id']}/{method}"


def budget_stop() -> bool:
    started = float(os.environ.get("E12_JOB_MONOTONIC", str(time.monotonic())))
    return stopping() or time.monotonic() - started >= config()["soft_stop_seconds"]


def validate_store(
    root: Path,
    fingerprint: dict[str, Any],
    rows: list[dict[str, Any]],
    seeds: list[int],
    methods: tuple[str, ...],
) -> Store:
    """Read-only readiness: never adopt an artifact's self-declared identity."""
    path = root / "fingerprint.json"
    if not path.is_file() or json.loads(path.read_text()) != fingerprint:
        raise ValueError("missing or stale evaluation fingerprint")
    store = Store(root, fingerprint)
    for seed in seeds:
        for index, row in enumerate(rows):
            paired = None
            for method in methods:
                name = key(seed, row, method)
                generated = store.load(name, "generated")
                scored = store.load(name, "scored")
                if generated is None or scored is None:
                    raise ValueError("incomplete committed evaluation: " + name)
                trace = generated.get("trace")
                if (
                    generated["valid"]
                    and method.endswith("guided")
                    and index < 3
                    and seed == seeds[0]
                    and not trace
                ):
                    raise ValueError("required saved nudge trace missing")
                if trace and (
                    not Path(trace["path"]).is_file()
                    or digest(Path(trace["path"])) != trace["sha256"]
                ):
                    raise ValueError("missing or changed nudge trace")
                if generated["valid"] and method != "reference":
                    actual = generated["initial_noise_sha256"]
                    if paired is not None and paired != actual:
                        raise ValueError("evaluation noise pairing changed")
                    paired = actual
                if scored["valid"]:
                    store.feature(name)
    return store


def collect_units(
    store: Store,
    rows: list[dict[str, Any]],
    seeds: list[int],
    methods: tuple[str, ...],
    generate: Callable[..., Any],
    evaluate: Callable[..., Any],
    secondary: Callable[..., float],
    stop: Callable[[], bool] = budget_stop,
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    for seed_index, base_seed in enumerate(seeds):
        for index, row in enumerate(rows):
            paired_hash = None
            for method in methods:
                if stop():
                    raise GracefulStop("committed evaluation units ready for resume")
                name = key(base_seed, row, method)
                changed = spatial_row(row) if method.startswith("spatial") else row
                seed = noise_seed(
                    "development",
                    base_seed + (1000000 if method == "reference" else 0),
                    row,
                )
                generated = store.load(name, "generated")
                if generated is None:
                    try:
                        image, meta = generate(
                            changed,
                            seed,
                            method.endswith("guided"),
                            index < 3 and seed_index == 0 and method.endswith("guided"),
                        )
                        traces = meta.pop("_trace", None)
                        if traces:
                            path = store.path(name, ".nudges.npz")
                            _atomic_npz(path, **traces)
                            meta["trace"] = dict(path=str(path), sha256=digest(path))
                        meta.update(
                            valid=bool(meta.get("valid", True))
                            and not (
                                method.endswith("guided")
                                and meta.get("token_invalid", False)
                            ),
                            row=row,
                            conditioning_row=changed,
                            noise_seed=seed,
                            method=method,
                        )
                    except AlgorithmFailure as exc:
                        image = None
                        meta = dict(
                            valid=False,
                            row=row,
                            conditioning_row=changed,
                            noise_seed=seed,
                            method=method,
                            error=str(exc),
                            recoverable=False,
                        )
                    store.generated(name, image, meta)
                    generated = store.load(name, "generated")
                if (
                    generated.get("trace")
                    and digest(Path(generated["trace"]["path"]))
                    != generated["trace"]["sha256"]
                ):
                    raise ValueError("nudge trace integrity mismatch")
                if generated["valid"] and method != "reference":
                    actual = generated["initial_noise_sha256"]
                    if paired_hash is not None and actual != paired_hash:
                        raise ValueError("caption/box arms do not share noise")
                    paired_hash = actual
                if stop():
                    raise GracefulStop("generation committed before evaluation stop")
                if store.load(name, "scored") is None:
                    evaluation_start = clock()
                    if generated["valid"]:
                        image = np.asarray(
                            Image.open(store.path(name, ".png")).convert("RGB")
                        )
                        try:
                            score, feature = evaluate(image, row)
                            conditioning = secondary(image, changed)
                            if (
                                not isinstance(score.get("csr"), (bool, np.bool_))
                                or not np.isfinite(
                                    [score.get("clip", np.nan), conditioning]
                                ).all()
                                or abs(score["clip"]) > 1.000001
                                or abs(conditioning) > 1.000001
                                or not np.isfinite(feature).all()
                            ):
                                raise AlgorithmFailure("invalid_evaluator_output")
                            score.update(valid=True, conditioning_clip=conditioning)
                        except AlgorithmFailure as exc:
                            score, feature = (
                                dict(
                                    valid=False,
                                    csr=False,
                                    clip=None,
                                    conditioning_clip=None,
                                    error=str(exc),
                                ),
                                None,
                            )
                    else:
                        score, feature = (
                            dict(
                                valid=False,
                                csr=False,
                                clip=None,
                                conditioning_clip=None,
                            ),
                            None,
                        )
                    score["evaluation_seconds"] = clock() - evaluation_start
                    store.scored(name, score, feature)


def report_units(
    store: Store,
    rows: list[dict[str, Any]],
    seeds: list[int],
    methods: tuple[str, ...],
    teacher: Store,
) -> dict[str, Any]:
    result = {}
    for method in methods:
        per = []
        for seed in seeds:
            scores = [store.load(key(seed, r, method), "scored") for r in rows]
            valid = [s for s in scores if s and s["valid"]]
            complete = len(valid) == len(rows)
            ref = [teacher.load(key(seed, r, "reference"), "scored") for r in rows]
            baseline = [teacher.load(key(seed, r, "original"), "scored") for r in rows]
            ref_complete = all(s and s["valid"] for s in ref + baseline)
            count = len(rows)
            csr = sum(bool(s and s.get("csr")) for s in scores) / count
            record = dict(
                seed=seed,
                requested=count,
                failures=count - len(valid),
                complete=complete,
                csr=csr,
                csr_wilson95=wilson(round(csr * count), count),
                clip=float(np.mean([s["clip"] for s in valid])) if complete else None,
                conditioning_clip=float(
                    np.mean([s["conditioning_clip"] for s in valid])
                )
                if complete
                else None,
            )
            for field, source in (
                ("placement_iou_030", "placement_iou_030"),
                ("placement_center", "placement_center"),
                ("mean_max_target_iou", "max_target_iou"),
            ):
                measured = all(s is not None for s in scores) and all(
                    source in s for s in valid
                )
                value = (
                    sum(float(s[source]) for s in valid) / count if measured else None
                )
                record[field] = value
                if field != "mean_max_target_iou":
                    record[field + "_wilson95"] = (
                        wilson(round(value * count), count)
                        if value is not None
                        else None
                    )
            if complete and ref_complete:
                a = np.stack([store.feature(key(seed, r, method)) for r in rows])
                b = np.stack([teacher.feature(key(seed, r, "reference")) for r in rows])
                c = np.stack([teacher.feature(key(seed, r, "original")) for r in rows])
                record["kid_excess"] = kid(a, b) - kid(c, b)
                record["kid_teacher_reference"] = kid(a, b)
                record["fid_teacher_reference"] = frechet_distance(a, b)
                record["distribution_feature_dimension"] = a.shape[1]
                teacher_clip = float(np.mean([s["clip"] for s in baseline]))
                record["clip_ratio"] = (
                    record["clip"] / teacher_clip if teacher_clip > 0 else None
                )
                original = [
                    teacher.load(key(seed, r, "original"), "scored") for r in rows
                ]
                record["paired_csr_transitions"] = {
                    str(i) + str(j): sum(
                        bool(a0["csr"]) == bool(i) and bool(a1["csr"]) == bool(j)
                        for a0, a1 in zip(original, scores)
                    )
                    for i in (0, 1)
                    for j in (0, 1)
                }
            else:
                record.update(kid_excess=None, clip_ratio=None)
                record.update({field: None for field in DISTRIBUTION_FIELDS})
            original_csr = sum(bool(s and s.get("csr")) for s in baseline) / count
            record["paired_csr_difference"] = csr - original_csr
            timing = {}
            for field in (
                "retrieval_seconds",
                "denoise_seconds",
                "decode_seconds",
                "end_to_end_seconds",
                "trace_overhead_seconds",
            ):
                values = [
                    store.load(key(seed, r, method), "generated").get(field)
                    for r in rows
                ]
                timing[field] = dict(
                    cold_first=values[0],
                    remaining_mean=float(np.mean(values[1:]))
                    if len(values) > 1 and all(v is not None for v in values[1:])
                    else None,
                )
            evaluation_times = [s.get("evaluation_seconds") for s in scores if s]
            timing["evaluation_seconds"] = dict(
                cold_first=evaluation_times[0] if evaluation_times else None,
                remaining_mean=float(np.mean(evaluation_times[1:]))
                if len(evaluation_times) > 1
                and all(v is not None for v in evaluation_times[1:])
                else None,
            )
            record["timing"] = timing
            times = [
                store.load(key(seed, r, method), "generated").get("end_to_end_seconds")
                for r in rows
            ]
            record["generation_seconds_mean"] = (
                float(np.mean(times)) if all(t is not None for t in times) else None
            )
            per.append(record)
        stats = {}
        for metric in (
            "csr",
            "clip",
            "conditioning_clip",
            "kid_excess",
            "clip_ratio",
            "generation_seconds_mean",
            "paired_csr_difference",
            *PLACEMENT_FIELDS,
            *DISTRIBUTION_FIELDS,
        ):
            values = [r[metric] for r in per]
            stats[metric] = (
                mean_std(values) if all(v is not None for v in values) else None
            )
        result[method] = dict(
            complete=all(r["complete"] for r in per), per_seed=per, statistics=stats
        )
    paired_differences = {}
    for left, right in (
        ("spatial", "original"),
        ("original_guided", "original"),
        ("spatial_guided", "spatial"),
        ("spatial_guided", "original_guided"),
    ):
        if left in result and right in result:
            values = [
                a["csr"] - b["csr"]
                for a, b in zip(result[left]["per_seed"], result[right]["per_seed"])
            ]
            paired_differences[left + "_minus_" + right] = dict(
                per_seed=[
                    dict(seed=seed, difference=value)
                    for seed, value in zip(seeds, values)
                ],
                statistics=mean_std(values),
            )
    return dict(
        metric_protocol=dict(METRIC_PROTOCOL),
        paired_csr_differences=paired_differences,
        status="completed"
        if all(r["complete"] for r in result.values())
        else "incomplete",
        methods=result,
        limitation="Development controls only; no matched-quality speedup or response-transfer claim.",
    )


class TeacherGenerator(WindowGenerator):
    def control(
        self, row: dict[str, Any], seed: int, guided: bool, trace: bool
    ) -> tuple[np.ndarray, dict[str, Any]]:
        arm = arm_named("window-1-0.30" if guided else "unguided")
        validation = None
        text = self.text[row["prompt"], row["category"]]
        if not self.zero_checked and text["tokens"]:
            _, check = self.generate(row, seed, arm_named("unguided"))
            validation = check.get("zero_guidance_validation")
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            if text["tokens"]:
                predict, objective, conditional, unconditional = self.functions(row)
            elif guided:
                raise ValueError("token_invalid")
            else:
                empty = self.text["", ""]
                embed, mask = text["embeddings"].cuda(), text["mask"].cuda()
                ue, um = empty["embeddings"].cuda(), empty["mask"].cuda()

                def predict_one(
                    x: torch.Tensor, t: int, emb: Any, am: Any
                ) -> torch.Tensor:
                    return self.model(
                        x,
                        timestep=torch.full((1,), t, device=x.device, dtype=torch.long),
                        encoder_hidden_states=emb,
                        encoder_attention_mask=am,
                        added_cond_kwargs={"resolution": None, "aspect_ratio": None},
                        return_dict=False,
                    )[0].chunk(2, dim=1)[0]

                def conditional(
                    x: torch.Tensor, t: int, observe: bool
                ) -> tuple[Any, Any]:
                    return predict_one(x, t, embed, mask), None

                def unconditional(x: torch.Tensor, t: int) -> torch.Tensor:
                    return predict_one(x, t, ue, um)

                def objective(x: torch.Tensor, t: int) -> torch.Tensor:
                    return x.sum() * 0
        except ValueError as exc:
            if str(exc) == "token_invalid":
                raise AlgorithmFailure("token_invalid") from exc
            raise
        before = {}
        traces = {}
        trace_overhead = 0.0

        def observed_objective(x: torch.Tensor, t: int) -> torch.Tensor:
            nonlocal trace_overhead
            if trace:
                at = time.perf_counter()
                before[t] = x.detach().float().cpu().numpy().copy()
                trace_overhead += time.perf_counter() - at
            return objective(x, t)

        def observed_conditional(
            x: torch.Tensor, t: int, observe: bool
        ) -> tuple[Any, Any]:
            nonlocal trace_overhead
            if observe and trace:
                at = time.perf_counter()
                after = x.detach().float().cpu().numpy().copy()
                traces[f"before_{t}"] = before[t]
                traces[f"after_{t}"] = after
                traces[f"delta_{t}"] = after - before[t]
                trace_overhead += time.perf_counter() - at
            return conditional(x, t, observe)

        noise = torch.randn(
            (1, 4, 64, 64),
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device="cuda",
            dtype=torch.float16,
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        retrieval = start - started
        latent, metadata = sample_path(
            noise,
            self.scheduler,
            observed_conditional,
            unconditional,
            observed_objective,
            arm.times,
            arm.local_strength,
        )
        torch.cuda.synchronize()
        denoise = time.perf_counter() - start
        decode_start = time.perf_counter()
        with torch.no_grad():
            image = self.vae.decode(
                latent / self.vae.config.scaling_factor, return_dict=False
            )[0]
            if not torch.isfinite(image).all():
                raise AlgorithmFailure("nonfinite_decoded_image")
            pixels = (
                ((image[0].float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        torch.cuda.synchronize()
        metadata.update(
            valid=True,
            denoise_seconds=denoise,
            end_to_end_seconds=time.perf_counter() - started,
            retrieval_seconds=retrieval,
            decode_seconds=time.perf_counter() - decode_start,
            trace_overhead_seconds=trace_overhead,
            trace_overhead_included=trace,
            token_indices=list(text["tokens"]),
            ids_equal=text["ids_equal"],
            truncated=text["truncated"],
            token_invalid=not bool(text["tokens"]),
            zero_guidance_validation=validation,
            initial_noise_sha256=hashlib.sha256(
                noise.cpu().numpy().tobytes()
            ).hexdigest(),
            _trace=traces,
            _latent=latent[0].float().cpu().numpy(),
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
        )
        return pixels, metadata
