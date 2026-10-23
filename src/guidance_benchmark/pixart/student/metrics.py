"""E12-only placement extension and explicitly teacher-relative feature distances."""

from __future__ import annotations

from typing import Any
import numpy as np

from guidance_benchmark.pixart.layout.backends import ExternalEvaluator
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import iou

METRIC_PROTOCOL = dict(
    placement_primary="correct category, confidence>=0.30, IoU>=0.30",
    placement_center="correct category, confidence>=0.30, clipped box center in target (inclusive)",
    placement_comparison="original csr: correct category, confidence>=0.30, IoU>=0.50",
    reference="independent-noise teacher",
    feature_extractor="frozen torchvision Inception-v3 ImageNet avgpool2048; same preprocessing as E10 KID",
    fid_definition="FP64 empirical Gaussian Frechet distance; unbiased covariance, low-rank SVD",
    scope="teacher-relative distribution comparison; not real-image realism or canonical published FID",
    uncertainty="per-seed distances and mean/sample std; small development sample, descriptive only",
)
PLACEMENT_FIELDS = ("placement_iou_030", "placement_center", "mean_max_target_iou")
DISTRIBUTION_FIELDS = ("fid_teacher_reference", "kid_teacher_reference")


def placement_metrics(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int],
    target_label: int,
    target: list[float],
) -> dict[str, Any]:
    if not len(boxes) == len(scores) == len(labels):
        raise ValueError("detection lengths differ")
    t = np.asarray(target, dtype=np.float64)
    if (
        t.shape != (4,)
        or not np.isfinite(t).all()
        or np.any(t < 0)
        or np.any(t > 512)
        or np.any(t[2:] <= t[:2])
    ):
        raise ValueError("finite positive target rectangle required")
    overlaps = []
    center = False
    for box, confidence, label in zip(boxes, scores, labels):
        b = np.asarray(box, dtype=np.float64)
        if b.shape != (4,) or not np.isfinite(b).all() or not np.isfinite(confidence):
            raise ValueError("nonfinite detector output")
        if not 0 <= confidence <= 1:
            raise ValueError("invalid detector confidence")
        b = np.clip(b, 0, 512)
        if label != target_label or confidence < 0.30 or np.any(b[2:] <= b[:2]):
            continue
        overlaps.append(iou(b.tolist(), t.tolist()))
        middle = (b[:2] + b[2:]) / 2
        center = center or bool(np.all(middle >= t[:2]) and np.all(middle <= t[2:]))
    best = max(overlaps, default=0.0)
    return dict(
        placement_iou_030=bool(best >= 0.30),
        placement_iou_050=bool(best >= 0.50),
        placement_center=center,
        max_target_iou=float(best),
    )


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Gaussian feature distance via a sample-sized SVD, valid for singular covariances.

    For centered factors A/sqrt(n-1),B/sqrt(m-1),the covariance square-root
    trace equals the nuclear norm of A @ B.T. No new model or library is used.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or x.shape[1] < 1
        or min(len(x), len(y)) < 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "finite matching feature matrices with at least two observations required"
        )
    a = x.mean(axis=0)
    b = y.mean(axis=0)
    xc = (x - a) / np.sqrt(len(x) - 1)
    yc = (y - b) / np.sqrt(len(y) - 1)
    positive = float(np.square(a - b).sum() + np.square(xc).sum() + np.square(yc).sum())
    cross = xc @ yc.T
    if not np.isfinite(positive) or not np.isfinite(cross).all():
        raise ValueError("nonfinite covariance arithmetic")
    value = positive - 2 * float(np.linalg.svd(cross, compute_uv=False).sum())
    if not np.isfinite(value) or value < -1e-10 * max(1.0, positive):
        raise ValueError("invalid Gaussian feature distance")
    return max(0.0, value)


class DetectionRecorder:
    """Record the existing postprocessing return without another detector call."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.latest: list[dict[str, Any]] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.processor(*args, **kwargs)

    def post_process_object_detection(self, *args: Any, **kwargs: Any) -> Any:
        self.latest = self.processor.post_process_object_detection(*args, **kwargs)
        return self.latest


class PlacementEvaluator(ExternalEvaluator):
    """Retain frozen evaluator outputs and add only registered E12 diagnostics."""

    def __init__(self, checked: dict[str, Any]) -> None:
        super().__init__(checked)
        self.detector_processor = DetectionRecorder(self.detector_processor)

    def evaluate(
        self, image: np.ndarray, row: dict[str, Any]
    ) -> tuple[dict[str, Any], np.ndarray]:
        self.detector_processor.latest = None
        score, feature = super().evaluate(image, row)
        if (
            not self.detector_processor.latest
            or len(self.detector_processor.latest) != 1
        ):
            raise AlgorithmFailure("missing_detector_record")
        detection = self.detector_processor.latest[0]
        boxes = detection["boxes"].cpu().tolist()
        confidences = detection["scores"].cpu().tolist()
        labels = detection["labels"].cpu().tolist()
        target = self.mapping[row["category_id"]]
        try:
            placement = placement_metrics(
                boxes, confidences, labels, target, row["box_xyxy_512"]
            )
        except ValueError as exc:
            raise AlgorithmFailure("invalid_detector_record: " + str(exc)) from exc
        if (
            not isinstance(score["csr"], (bool, int, np.bool_, np.integer))
            or score["csr"] not in (0, 1)
            or bool(score["csr"]) != placement["placement_iou_050"]
        ):
            raise AlgorithmFailure("frozen_placement_disagreement")
        # Frozen detection_csr returns int0/1; the E12 score boundary requires bool.
        score = dict(
            score,
            csr=bool(score["csr"]),
            **placement,
            detector_boxes_xyxy_512=boxes,
            detector_scores=confidences,
            detector_labels=labels,
            target_detector_label=int(target),
        )
        return score, feature
