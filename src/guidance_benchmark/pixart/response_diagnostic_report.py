"""Deterministic E15 summaries; replicate uncertainty, never pseudo-replicate cases."""

from __future__ import annotations
import math
import statistics as st
from typing import Any, Callable


def stats(values: list[float | None]) -> dict[str, Any]:
    good = [v for v in values if v is not None and math.isfinite(v)]
    return dict(
        mean=st.mean(good) if good else None,
        std=st.stdev(good) if len(good) > 1 else None,
        defined=len(good),
        requested=len(values),
    )


def correlate(a: list[float | None], b: list[float | None]) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    am, bm = st.mean(x for x, _ in pairs), st.mean(y for _, y in pairs)
    den = math.sqrt(
        sum((x - am) ** 2 for x, _ in pairs) * sum((y - bm) ** 2 for _, y in pairs)
    )
    return sum((x - am) * (y - bm) for x, y in pairs) / den if den else None


def summarize(records: list[dict[str, Any]], requested: int) -> dict[str, Any]:
    complete = [r for r in records if r["status"] == "complete"]
    reps = []
    for i in sorted({r["replicate"] for r in records}):
        rs = [r for r in complete if r["replicate"] == i]
        if not rs:
            reps.append(
                dict(index=i, completed=0, methods={}, ablations={}, associations={})
            )
            continue
        methods = {
            name: {
                metric: stats([r["methods"][name][metric] for r in rs])
                for metric in rs[0]["methods"][name]
            }
            for name in rs[0]["methods"]
        }
        ablations = {
            name: {
                metric: stats([r["ablations"][name][metric] for r in rs])
                for metric in rs[0]["ablations"][name]
            }
            for name in rs[0]["ablations"]
        }
        iou_changes = [
            r["saved"]["tdm_learned"]["iou"] - r["saved"]["tdm_scalar"]["iou"]
            for r in rs
        ]
        associations = {
            metric: correlate([r["methods"]["normal"][metric] for r in rs], iou_changes)
            for metric in ("norm_ratio", "cosine", "box_mse", "mse")
        }
        associations["mse_gain"] = correlate(
            [r["methods"]["scalar"]["mse"] - r["methods"]["normal"]["mse"] for r in rs],
            iou_changes,
        )
        reps.append(
            dict(
                index=i,
                completed=len(rs),
                methods=methods,
                ablations=ablations,
                associations=associations,
                replay_max_abs_difference=max(
                    r["replay"]["abs_difference"] for r in rs
                ),
                base_offset={
                    key: stats([r["base_offset"][key] for r in rs])
                    for key in rs[0]["base_offset"]
                },
                shuffle_degenerate=sum(r["shuffle_degenerate"] for r in rs),
            )
        )
    populated = [r for r in reps if r["completed"]]
    aggregate = (
        {
            name: {
                metric: stats([r["methods"][name][metric]["mean"] for r in populated])
                for metric in populated[0]["methods"][name]
            }
            for name in populated[0]["methods"]
        }
        if populated
        else {}
    )
    conditions = (
        {
            name: {
                metric: stats([r["ablations"][name][metric]["mean"] for r in populated])
                for metric in populated[0]["ablations"][name]
            }
            for name in populated[0]["ablations"]
        }
        if populated
        else {}
    )

    def consistent(predicate: Callable[[dict[str, Any]], bool | None]) -> str:
        if len(reps) != 3 or any(r["completed"] != 64 for r in reps):
            return "unavailable/incomplete"
        values = [predicate(r) for r in reps]
        if any(v is None for v in values):
            return "unavailable/undefined"
        return (
            "supported_all_three"
            if all(values)
            else "not_supported_all_three" if not any(values) else "mixed"
        )

    def under(r: dict[str, Any]) -> bool | None:
        a = r["methods"]["normal"]["norm_ratio"]["mean"]
        b = r["methods"]["normal"]["projection_gain"]["mean"]
        return a < 1 and b < 1 if a is not None and b is not None else None

    def versus(r: dict[str, Any], metric: str, greater: bool) -> bool | None:
        a = r["methods"]["normal"][metric]["mean"]
        b = r["methods"]["scalar"][metric]["mean"]
        return (
            (a > b if greater else a < b) if a is not None and b is not None else None
        )

    signals = dict(
        under_magnitude=consistent(under),
        direction_deficit_vs_scalar=consistent(lambda r: versus(r, "cosine", False)),
        target_box_error_deficit_vs_scalar=consistent(
            lambda r: versus(r, "box_mse", True)
        ),
        nudge_benefit=consistent(
            lambda r: all(
                r["ablations"][c]["mse_penalty"]["mean"] > 0
                for c in ("zero_delta", "shuffled_delta")
            )
        ),
    )
    return dict(
        status=(
            "complete"
            if len(records) == requested and len(complete) == requested
            else "incomplete"
        ),
        completed=len(complete),
        requested=requested,
        failures=[r for r in records if r["status"] != "complete"],
        replicates=reps,
        aggregate=aggregate,
        ablations=conditions,
        signals=signals,
        case_statistics_not_independent_replicates=True,
        placement_or_quality_claim=False,
    )


def number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.5f}"


def render(report: dict[str, Any]) -> str:
    lines = [
        "# E15 — frozen response diagnostic",
        "",
        f'Status: **{report["status"]}**; {report["completed"]}/{report["requested"]} cases. No training or new generated images. Teacher/student generators,decoder and detector never loaded. Original E14 remains negative.',
        "",
        "## Strength, direction and error",
        "",
        "|Method|Norm ratio|Cosine direction|Projection gain|Global MSE|Target-box MSE|Background MSE|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["aggregate"].items():
        cells = []
        for key in (
            "norm_ratio",
            "cosine",
            "projection_gain",
            "mse",
            "box_mse",
            "background_mse",
        ):
            v = metrics[key]
            cells.append(number(v["mean"]) + " ± " + number(v["std"]))
        lines.append("|" + name + "|" + "|".join(cells) + "|")
    lines += [
        "",
        "Values are mean±sample std of the three replicate means. Full per-replicate means,defined denominators and normalized region errors are in report.json. A target-box latent mask is a spatial proxy,not object segmentation. Undefined ratios stay null.",
        "",
        "## Does changing the nudge change the prediction?",
        "",
        "|Condition|MSE penalty versus normal|Relative output change|",
        "|---|---:|---:|",
    ]
    for name, metrics in report["ablations"].items():
        lines.append(
            "|"
            + name
            + "|"
            + "|".join(
                number(metrics[k]["mean"]) + " ± " + number(metrics[k]["std"])
                for k in ("mse_penalty", "output_change_ratio")
            )
            + "|"
        )
    lines += [
        "",
        "Positive MSE penalty means the original nudge helps this frozen adapter on these cached cases. Zero/shuffled inputs are interventions on adapter inputs,including out-of-distribution inputs; they do not by themselves prove semantic understanding or complete nudge independence. No ablated image placement was measured.",
        "",
        "## Per-replicate checks and associations",
        "",
        "|Replicate|Cases|Max replay MSE discrepancy|Correlation(norm ratio,IoU change)|Correlation(cosine,IoU change)|Correlation(MSE gain,IoU change)|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["replicates"]:
        lines.append(
            f'|{r["index"]+1}|{r["completed"]}|{number(r.get("replay_max_abs_difference"))}|{number(r["associations"].get("norm_ratio"))}|{number(r["associations"].get("cosine"))}|'
        )
    lines += ["", "## Fixed descriptive signals", ""] + [
        f"- {key}: {value}" for key, value in report["signals"].items()
    ]
    lines += [
        "",
        "These describe evidence against the registered diagnostic hypotheses; they do not promote a response pass or prove a remedy. Small target errors,mean effects and correlations cannot establish the final-image cause. The same64 prompts repeat across three model/noise replicates;192 cases are not192 independent model fits. Preserve every failure and original gates.",
        "",
        "## Provenance and next step",
        "",
        "Case JSON/NPZ outputs persist normal,zero and fixed norm-matched cyclic shuffled corrections with hash-committed resume. Source manifests bind final epoch30 adapters,development pairs and saved scalar/learned detector results. No training pairs,confirmation or test archives are read. Replay comparison uses frozen atol1e-5/rtol1e-3. Register any follow-up architecture,conditioning,loss or scaling change separately; no automated tuning.",
    ]
    return "\n".join(lines) + "\n"
