"""Frozen E10 arms, phases, seeds and boundary validation."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import islice
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STRENGTHS = (0.01, 0.03, 0.10, 0.30)
SINGLES = (809, 584, 359, 134)
WINDOWS = tuple(tuple(899 - 225 * i - 45 * j for j in range(5)) for i in range(4))
DEV_SEEDS = (5161, 5167, 5171)
CONF_SEEDS = (8111, 8117, 8123)
SELECTION_SHA = "b3af36fe446db8f0a7e655eb259e3f8dbe48613f5ead6522891fa6264ab5bea0"
SPEC = Path("experiments/E10-pixart-layout-headroom/spec.md")
LABELS = Path("experiments/E10-pixart-layout-headroom/detector-label-map.json")
EVALUATORS = {
    "detector": dict(
        repo="PekingU/rtdetr_r50vd", revision="df939e661d8c52e80608d1ec566561aabd25a4e7"
    ),
    "clip": dict(
        repo="openai/clip-vit-base-patch32",
        revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    ),
}


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    interval: int
    strength: float
    times: tuple[int, ...]

    @property
    def local_strength(self) -> float:
        return self.strength / len(self.times) if self.times else 0.0

    def record(self) -> dict[str, Any]:
        value = asdict(self)
        value["times"] = list(self.times)
        return value


def arms() -> tuple[Arm, ...]:
    result = [Arm("unguided", "unguided", -1, 0.0, ())]
    for family in ("single", "window"):
        for i in range(4):
            for eta in STRENGTHS:
                result.append(
                    Arm(
                        f"{family}-{i}-{eta:.2f}",
                        family,
                        i,
                        eta,
                        (SINGLES[i],) if family == "single" else WINDOWS[i],
                    )
                )
    return tuple(result)


def arm_named(name: str) -> Arm:
    for arm in arms():
        if arm.name == name:
            return arm
    raise ValueError("unregistered arm: " + name)


def noise_seed(phase: str, seed: int, row: dict[str, Any]) -> int:
    text = f"E10|{phase}|{seed}|{row['image_id']}|{row['caption_id']}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**63)


def token_indices(
    prompt: str,
    category: str,
    offsets: list[tuple[int, int]],
    special: list[int],
    ids_equal: bool,
    truncated: bool,
) -> tuple[int, ...]:
    import re
    from guidance_benchmark.pixart.annotations import normalize

    if not ids_equal or not prompt.strip() or not category.strip():
        return ()
    match = re.search(
        r"(?<!\w)" + re.escape(normalize(category).casefold()) + r"(?!\w)",
        normalize(prompt).casefold(),
    )
    if match is None or truncated:
        return ()
    start, end = match.span()
    # Case folding may expand a character (e.g. İ/ß); offsets remain in the
    # normalized original string, so map folded spans back before token overlap.
    mapping = [i for i, c in enumerate(normalize(prompt)) for _ in c.casefold()]
    start, end = mapping[start], mapping[end - 1] + 1
    indices = tuple(
        i
        for i, ((a, b), s) in enumerate(zip(offsets, special))
        if not s and b > a and a < end and b > start
    )
    if (
        not indices
        or min(offsets[i][0] for i in indices) > start
        or max(offsets[i][1] for i in indices) < end
    ):
        return ()
    covered = {j for i in indices for j in range(*offsets[i])}
    if any(
        j not in covered and not normalize(prompt)[j].isspace()
        for j in range(start, end)
    ):
        return ()
    return indices


def load_rows(
    data: Path, phase: str, confirmation_authorized: bool = False
) -> list[dict[str, Any]]:
    from guidance_benchmark.pixart.annotations import digest

    if phase not in ("calibration", "selection", "confirmation"):
        raise ValueError("unknown phase")
    if phase == "confirmation" and not confirmation_authorized:
        raise PermissionError(
            "confirmation requires a passing immutable selection and explicit authorization"
        )
    manifest = json.loads((data / "manifest.json").read_text())
    frozen_manifest = json.loads(
        Path("experiments/M2-pixart-gad-setup/prompt-manifest.json").read_text()
    )
    if manifest != frozen_manifest:
        raise ValueError("frozen selection/confirmation manifest changed")
    name = "confirmation.jsonl" if phase == "confirmation" else "selection.jsonl"
    path = data / name
    expected = manifest["output_sha256"][name]
    if name == "selection.jsonl" and expected != SELECTION_SHA:
        raise ValueError("frozen selection manifest changed")
    if digest(path) != expected:
        raise ValueError("prompt integrity mismatch")
    required = 128 if phase == "confirmation" else 96
    with path.open() as stream:
        rows = [json.loads(line) for line in islice(stream, required)]
    if len(rows) < required:
        raise ValueError("incomplete frozen prompt file")
    for row in rows[:required]:
        validate_row(row)
    if phase == "calibration":
        return rows[:32]
    if phase == "selection":
        return rows[32:96]
    return rows[:128]


def validate_row(row: dict[str, Any]) -> None:
    """Validate untrusted JSON at the frozen prompt boundary, without model calls."""
    from guidance_benchmark.pixart.annotations import normalize, matches

    for field in ("image_id", "caption_id", "category_id"):
        if type(row.get(field)) is not int or row[field] < 0:
            raise ValueError("invalid prompt identifier: " + field)
    for field in ("prompt", "category"):
        if (
            not isinstance(row.get(field), str)
            or not row[field]
            or normalize(row[field]) != row[field]
        ):
            raise ValueError("invalid normalized prompt/category")
    if not matches(row["prompt"], row["category"]):
        raise ValueError("category phrase absent from frozen prompt")
    labels = json.loads(LABELS.read_text())["rows"]
    if (row["category_id"], row["category"]) not in {
        (r["coco_category_id"], r["coco_name"]) for r in labels
    }:
        raise ValueError("unregistered category")
    box = row.get("box_xyxy_512")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 512
            for v in box
        )
        or box[2] <= box[0]
        or box[3] <= box[1]
    ):
        raise ValueError("invalid target xyxy box")


def resolved_config() -> dict[str, Any]:
    """JSON-native effective policy, persisted alongside source and input hashes."""
    return dict(
        unit="E10",
        teacher=dict(
            total_steps=900,
            steps=20,
            times=list(range(899, -1, -45)),
            cfg=4.5,
            batch=1,
            dtype="float16",
            image_size=512,
            latent_shape=[1, 4, 64, 64],
            token_length=120,
        ),
        grid=[a.record() for a in arms()],
        guidance=dict(
            blocks=28,
            heads=16,
            query_grid=32,
            reductions_dtype="float32",
            state_rms_floor=1e-3,
            normalization_epsilon=1e-8,
            zero_gradient_rms=1e-12,
            window_divisor=5,
            update="registered RMS-normalized gradient descent before ordinary conditional/unconditional evaluation",
        ),
        phases=dict(
            calibration=dict(
                file="selection.jsonl", rows=[0, 32], seeds=list(DEV_SEEDS)
            ),
            selection=dict(
                file="selection.jsonl", rows=[32, 96], seeds=list(DEV_SEEDS)
            ),
            confirmation=dict(
                file="confirmation.jsonl",
                rows=[0, 128],
                seeds=list(CONF_SEEDS),
                requires_separate_approval=True,
            ),
            reference_seed_offset=1000000,
        ),
        evaluation=dict(
            dtype="float32",
            detector_score=0.30,
            box_iou=0.50,
            clip_text_length=77,
            clip_score="normalized cosine",
            kid_feature_dim=2048,
            kernel_degree=3,
            kid_accumulation_dtype="float64",
            feature_model="torchvision Inception_V3_Weights.IMAGENET1K_V1 avgpool before dropout/fc; transform_input=True",
        ),
        calibration=dict(
            jpeg_quality=95,
            mirror=True,
            instability_ceiling=0.10,
            gain_floor=0.10,
            gain_instability_multiplier=2,
            bootstrap_seed=6211,
            bootstrap_replicates=1000,
            bootstrap_sample_size=64,
            kid_std_multiplier=3,
            ddof=1,
        ),
        gates=dict(
            csr_floor=0.30,
            clip_ratio_floor=0.95,
            csr_gain="max(0.10,2e)",
            kid_excess="<=3*s_null",
            complete_finite_required=True,
        ),
        selection=dict(
            family_priority=["single", "window"],
            tie_tolerance=1e-12,
            ties=[
                "higher CSR",
                "higher CLIP ratio",
                "lower KID excess",
                "fewer backwards",
                "lower end-to-end latency",
                "smaller strength",
                "lower interval",
            ],
        ),
        recovery=dict(
            unit="one generated/scored image",
            hash_validation=True,
            automatic_grid_changes=False,
            zero_guidance_atol=1e-4,
            zero_guidance_rtol=1e-3,
        ),
    )
