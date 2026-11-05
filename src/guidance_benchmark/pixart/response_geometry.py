"""Finite-directional frozen-tail metrics and local objective-conflict diagnosis."""

from __future__ import annotations
from typing import Any, Callable
import math
import numpy as np
import torch


def fractional_mask(
    box: list[float], height: int, width: int, device: Any = "cpu"
) -> torch.Tensor:
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("finite xyxy rectangle required")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 512 and height > 0 and width > 0):
        raise ValueError("nonempty in-image rectangle required")
    x = torch.arange(width, device=device, dtype=torch.float32) * 512 / width
    y = torch.arange(height, device=device, dtype=torch.float32) * 512 / height
    wx = (
        torch.minimum(x + 512 / width, torch.tensor(x1, device=device))
        - torch.maximum(x, torch.tensor(x0, device=device))
    ).clamp_min(0) / (512 / width)
    wy = (
        torch.minimum(y + 512 / height, torch.tensor(y1, device=device))
        - torch.maximum(y, torch.tensor(y0, device=device))
    ).clamp_min(0) / (512 / height)
    return (wy[:, None] * wx[None, :])[None, None]


def _finite(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[0] != 1 or not torch.isfinite(x).all():
        raise ValueError("finite one-case BCHW tensor required")
    return x.float()


@torch.no_grad()
def geometry(
    corrections: dict[str, torch.Tensor],
    reference: torch.Tensor,
    tail: Callable[[torch.Tensor], torch.Tensor],
    box: list[float],
    steps: tuple[float, float] = (0.125, 0.0625),
) -> dict[str, dict[str, Any]]:
    ref = _finite(reference)
    baseline = _finite(tail(ref))
    mask = fractional_mask(box, *baseline.shape[-2:], device=baseline.device)
    result = {}
    for name, value in corrections.items():
        v = _finite(value)
        if v.shape != ref.shape:
            raise ValueError("correction shape mismatch")
        error = v - ref
        actual = _finite(tail(v)) - baseline
        derivatives = [
            (_finite(tail(ref + h * error)) - _finite(tail(ref - h * error))) / (2 * h)
            for h in steps
        ]
        lin = derivatives[-1]

        def norm(z: torch.Tensor) -> float:
            return float(z.double().square().sum().sqrt())

        endpoint = float(error.square().mean())
        full = float(actual.square().mean())
        weighted = float(
            (actual.square() * mask).sum() / (mask.sum() * actual.shape[1])
        )
        stability = norm(derivatives[0] - lin) / max(norm(lin), 1e-12)
        result[name] = dict(
            endpoint_mse=endpoint,
            tail_mse=full,
            target_tail_mse=weighted,
            amplification=full / endpoint if endpoint > 1e-12 else None,
            fd_change_ratio=stability,
            fd_reliable=stability <= 0.25,
            taylor_residual=norm(actual - lin) / max(norm(actual), 1e-12),
        )
    return result


def gradient_conflict(
    losses: dict[str, torch.Tensor],
    correction: torch.Tensor,
    weights: dict[str, float],
    scale: float = 128.0,
) -> dict[str, Any]:
    names = ["response", "final", "box"]
    grads = {}
    for i, k in enumerate(names):
        loss = losses[k]
        if not loss.requires_grad or not torch.isfinite(loss):
            raise ValueError("missing/nonfinite objective gradient")
        g = (
            torch.autograd.grad(loss * scale, correction, retain_graph=i < 2)[0].float()
            / scale
        )
        if not torch.isfinite(g).all():
            raise ValueError("nonfinite objective gradient")
        grads[k] = g.double().flatten()
    norms = {k: float(v.norm()) for k, v in grads.items()}
    cos = {}
    for i, k in enumerate(names):
        for j in names[i + 1 :]:
            denom = norms[k] * norms[j]
            cos[k + "_" + j] = (
                float(torch.dot(grads[k], grads[j])) / denom if denom > 1e-24 else None
            )
    combined = (
        grads["response"]
        + weights["final"] * grads["final"]
        + weights["box"] * grads["box"]
    )
    dot = float(torch.dot(grads["box"], combined))
    cn = float(combined.norm())
    defined = norms["box"] > 1e-12 and cn > 1e-12
    return dict(
        norms=norms,
        cosines=cos,
        combined_norm=cn,
        box_combined_dot=dot,
        box_combined_cosine=dot / (norms["box"] * cn) if defined else None,
        box_conflict=(dot < 0 if defined else None),
        losses={k: float(v.detach()) for k, v in losses.items()},
    )


def spearman(a: list[float], b: list[float]) -> float | None:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("finite paired observations required")
    if len(x) < 3:
        return None

    def rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v), dtype=float)
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and v[order[j]] == v[order[i]]:
                j += 1
            r[order[i:j]] = (i + j - 1) / 2
            i = j
        return r - r.mean()

    rx, ry = rank(x), rank(y)
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(rx @ ry / den) if den > 0 else None


def _stats(values: list[Any]) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    if any(not math.isfinite(float(v)) for v in present):
        raise ValueError("nonfinite diagnostic summary value")
    return dict(
        n=len(present),
        undefined=len(values) - len(present),
        mean=float(np.mean(present)) if present else None,
        std=float(np.std(present, ddof=1)) if len(present) > 1 else None,
    )


def summarize(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    good = [r for r in records if r["status"] == "complete"]
    reps = []
    expected = len(cfg["replicates"]) * (
        cfg["development_rows"] + 2 * cfg["training_conflict_rows"]
    )
    identities = [
        (r["phase"], r["replicate"], r["image_id"], r.get("snapshot")) for r in records
    ]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate diagnostic case")
    complete = len(good) == expected and len(records) == expected
    geometry_votes = 0
    conflict_votes = 0
    reliable_all = True
    for rep in cfg["replicates"]:
        rows = [r for r in good if r["replicate"] == rep and r["phase"] == "geometry"]
        conflicts = [
            r for r in good if r["replicate"] == rep and r["phase"] == "conflict"
        ]
        if len(rows) != cfg["development_rows"] or any(
            len([r for r in conflicts if r["snapshot"] == s])
            != cfg["training_conflict_rows"]
            for s in ["warm", "joint"]
        ):
            complete = False
        comparisons = {}
        methods = {}
        for method in ["tdm_scalar", "tdm_residual_mse", "tdm_residual_joint"]:
            values = [r["methods"][method] for r in rows]
            methods[method] = {}
            for key in [
                "endpoint_mse",
                "tail_mse",
                "target_tail_mse",
                "amplification",
                "fd_change_ratio",
                "taylor_residual",
                "saved_iou",
                "saved_clip",
                "saved_detection_count",
            ]:
                methods[method][key] = _stats([r.get(key) for r in values])
            methods[method]["fd_probe_groups"] = {}
            for label, is_reliable in [("reliable", True), ("unreliable", False)]:
                group = [
                    r
                    for r in rows
                    if bool(r["methods"][method]["fd_reliable"]) == is_reliable
                ]
                methods[method]["fd_probe_groups"][label] = dict(
                    count=len(group),
                    image_ids=[r["image_id"] for r in group],
                    statistics={
                        k: _stats([r["methods"][method].get(k) for r in group])
                        for k in [
                            "tail_mse",
                            "target_tail_mse",
                            "fd_change_ratio",
                            "taylor_residual",
                        ]
                    },
                )
            if method == "tdm_scalar":
                continue
            gain = [
                r["methods"]["tdm_scalar"]["endpoint_mse"]
                - r["methods"][method]["endpoint_mse"]
                for r in rows
            ]
            tailgain = [
                r["methods"]["tdm_scalar"]["target_tail_mse"]
                - r["methods"][method]["target_tail_mse"]
                for r in rows
            ]
            iougain = [
                r["methods"][method]["saved_iou"]
                - r["methods"]["tdm_scalar"]["saved_iou"]
                for r in rows
            ]
            a, b = spearman(gain, iougain), spearman(tailgain, iougain)
            reliable = sum(
                bool(
                    r["methods"][method]["fd_reliable"]
                    and r["methods"]["tdm_scalar"]["fd_reliable"]
                )
                for r in rows
            ) / max(len(rows), 1)
            comparisons[method] = dict(
                n=len(rows),
                input_gain_iou_spearman=a,
                target_tail_gain_iou_spearman=b,
                difference=b - a if a is not None and b is not None else None,
                fd_reliable_fraction=reliable,
                input_better_tail_worse=sum(
                    x > 0 and y < 0 for x, y in zip(gain, tailgain)
                ),
                input_better_iou_worse=sum(
                    x > 0 and y < 0 for x, y in zip(gain, iougain)
                ),
            )
            if method == "tdm_residual_mse":
                geometry_votes += int(a is not None and b is not None and b > a)
                reliable_all = reliable_all and reliable >= 0.9
        snapshots = {}
        for snapshot in ["warm", "joint"]:
            c = [r["metrics"] for r in conflicts if r["snapshot"] == snapshot]
            defined = [r for r in c if r["box_conflict"] is not None]
            bad = sum(r["box_conflict"] for r in defined)
            frac = bad / len(defined) if defined else None
            snapshots[snapshot] = dict(
                requested=cfg["training_conflict_rows"],
                completed=len(c),
                defined=len(defined),
                negative_box_derivative=bad,
                fraction=frac,
            )
            stats = {}
            for field in ["norms", "cosines", "losses"]:
                names = sorted({k for row in c for k in row.get(field, {})})
                for name in names:
                    stats[field + "." + name] = _stats(
                        [row.get(field, {}).get(name) for row in c]
                    )
            for name in ["combined_norm", "box_combined_dot", "box_combined_cosine"]:
                stats[name] = _stats([row.get(name) for row in c])
            snapshots[snapshot]["statistics"] = stats
            if snapshot == "joint":
                conflict_votes += int(
                    frac is not None and frac >= cfg["gradient_conflict_fraction"]
                )
        reps.append(
            dict(
                replicate=rep,
                methods=methods,
                comparisons=comparisons,
                gradient_conflicts=snapshots,
            )
        )
    geom = complete and geometry_votes >= 2 and reliable_all
    conflict = complete and conflict_votes >= 2
    return dict(
        unit="E17",
        complete=complete,
        requested=expected,
        completed=len(good),
        failures=[r for r in records if r["status"] != "complete"],
        geometry_consistent=geom,
        gradient_conflict_consistent=conflict,
        outcome=(
            "incomplete"
            if not complete
            else (
                "consistent_with_both"
                if geom and conflict
                else (
                    "geometry_consistent"
                    if geom
                    else "gradient_conflict_consistent" if conflict else "inconclusive"
                )
            )
        ),
        replicates=reps,
        limitations=(
            "Exploratory associations and local correction-gradient conflicts; "
            "latent-region metrics and attention are proxies, not causal proof, "
            "actual object geometry or finite optimizer-step guarantees."
        ),
    )


def render(report: dict[str, Any]) -> str:
    lines = [
        "# E17 frozen student mechanism diagnosis",
        "",
        "Outcome: **"
        + report["outcome"]
        + "**. Complete "
        + str(report["completed"])
        + "/"
        + str(report["requested"])
        + ".",
        "",
        (
            "|Replicate|Method|Input MSE|Final latent MSE|"
            "Target-region final MSE|Saved IoU|"
        ),
        "|---|---|---:|---:|---:|---:|",
    ]
    for rep in report["replicates"]:
        for method, metrics in rep["methods"].items():
            vals = [
                metrics[k]["mean"]
                for k in ["endpoint_mse", "tail_mse", "target_tail_mse", "saved_iou"]
            ]
            lines.append(
                "|"
                + str(rep["replicate"])
                + "|"
                + method
                + "|"
                + "|".join("—" if x is None else f"{x:.6g}" for x in vals)
                + "|"
            )
    lines += [
        "",
        "## Ranking associations",
        "",
        (
            "|Replicate|Method|Input-error gain / IoU rho|"
            "Target-tail gain / IoU rho|FD reliable fraction|"
        ),
        "|---|---|---:|---:|---:|",
    ]
    for rep in report["replicates"]:
        for method, c in rep["comparisons"].items():
            vals = [
                c["input_gain_iou_spearman"],
                c["target_tail_gain_iou_spearman"],
                c["fd_reliable_fraction"],
            ]
            lines.append(
                "|"
                + str(rep["replicate"])
                + "|"
                + method
                + "|"
                + "|".join("undefined" if x is None else f"{x:.6g}" for x in vals)
                + "|"
            )
    lines += [
        "",
        "## Local objective conflict",
        "",
        "|Replicate|Snapshot|Defined|Negative box derivatives|Fraction|",
        "|---|---|---:|---:|---:|",
    ]
    for rep in report["replicates"]:
        for snap, c in rep["gradient_conflicts"].items():
            lines.append(
                f"|{rep['replicate']}|{snap}|{c['defined']}|{c['negative_box_derivative']}|{c['fraction']}|"
            )
    lines += [
        "",
        report["limitations"],
        "",
        (
            "No training, decoded images, detector calls, confirmation/test access "
            "or evaluator changes. Original E16 outputs remain unchanged. "
            "A supported flag motivates a separately registered intervention; "
            "an inconclusive result does not prove the mechanism absent."
        ),
        "",
    ]
    return "\n".join(lines)
