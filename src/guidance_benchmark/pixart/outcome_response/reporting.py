"""E16 outcome-first decision; latent MSE stays a supporting metric."""

from __future__ import annotations
import math
from typing import Any
from guidance_benchmark.pixart.layout.metrics import mean_std

METHODS = ("tdm_scalar", "tdm_residual_mse", "tdm_residual_joint")


def decide(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    present = len(reports) == 3 and sorted(r["replicate"] for r in reports) == [0, 1, 2]
    images = present and all(
        r["status"] == "replicate_completed"
        and all(r["methods"][m]["complete"] for m in METHODS)
        for r in reports
    )
    updates = present and all(
        r["training_updates"][arm] == 64 for r in reports for arm in ("mse", "joint")
    )
    summary = {}
    if images:
        fields = (
            "csr",
            "clip",
            "kid_excess",
            "placement_iou_030",
            "placement_center",
            "mean_max_target_iou",
            "fid_teacher_reference",
            "generation_seconds_mean",
        )
        for method in METHODS:
            rows = [r["methods"][method]["per_seed"][0] for r in reports]
            record = {
                k: (
                    mean_std([v[k] for v in rows])
                    if all(v.get(k) is not None and math.isfinite(v[k]) for v in rows)
                    else None
                )
                for k in fields
            }
            record["response_mse"] = mean_std([v["response_mse"]["mean"] for v in rows])
            for c in cfg["iou_cutoffs"]:
                key = f"iou_{c:.2f}"
                record[key] = mean_std([v["iou_cutoffs"][key]["rate"] for v in rows])
            den = sum(r["teacher_clip"] for r in reports)
            record["pooled_clip_ratio"] = (
                sum(v["clip"] for v in rows) / den if den > 0 else None
            )
            summary[method] = record
    gates = dict(
        complete=bool(images and updates), all_fine_updates_applied=bool(updates)
    )
    if images:
        joint, scalar, control = (
            summary[k] for k in ("tdm_residual_joint", "tdm_scalar", "tdm_residual_mse")
        )
        gates.update(
            csr_above_scalar=joint["csr"]["mean"] > scalar["csr"]["mean"],
            csr_above_mse_control=joint["csr"]["mean"] > control["csr"]["mean"],
            clip_quality=joint["pooled_clip_ratio"] is not None
            and joint["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
            kid_quality=joint["kid_excess"] is not None
            and joint["kid_excess"]["mean"] <= cfg["kid_allowance"],
        )
    outcome = (
        "incomplete"
        if not gates["complete"]
        else "positive_exploratory_signal" if all(gates.values()) else "negative"
    )
    return dict(
        outcome=outcome,
        gates=gates,
        summary=summary,
        reported_replicates=len(reports),
        scope="Exploratory development only; E11/E14 negative remain; no confirmation/test opened",
    )


def render(value: dict[str, Any]) -> str:
    lines = [
        "# E16 outcome-trained residual",
        "",
        "Outcome: **"
        + value["outcome"]
        + "**. Fixed scalar baseline and matched MSE-only residual control; final placement is primary. No teacher/student training or retrospective gate changes.",
        "",
        "|Method|IoU≥.50|IoU≥.30|IoU≥.20|IoU≥.15|Center|Response MSE|FID teacher-ref|KID excess|s/image|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in value["summary"].items():
        cells = []
        for field in (
            "iou_0.50",
            "iou_0.30",
            "iou_0.20",
            "iou_0.15",
            "placement_center",
            "response_mse",
            "fid_teacher_reference",
            "kid_excess",
            "generation_seconds_mean",
        ):
            item = row[field]
            cells.append(
                "unavailable"
                if item is None
                else f'{item["mean"]:.5f} ± {item["std"]:.5f}'
            )
        lines.append("|" + name + "|" + "|".join(cells) + "|")
    lines += [
        "",
        "Mean±sample std over the three replicates. FID/KID are descriptive against unguided teacher references,not per-image realism measures. The training attention/latent losses are proxies; independent frozen detector and quality gates decide success. Endpoint MSE is secondary. All seeds and failures remain in the per-replicate reports. No matched-cost or confirmed response claim.",
        "",
        "Gates: " + str(value["gates"]),
    ]
    return "\n".join(lines) + "\n"
