"""Deterministic, saved-JSON-only E14 diagnosis; never imports model libraries."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import statistics as st
from pathlib import Path
from typing import Any

UNIT = Path(__file__).resolve().parent
METHODS = (
    "tdm_plain",
    "tdm_identity",
    "tdm_scalar",
    "tdm_learned",
    "tdm_transport_oracle",
    "gad_box_nudge",
)
CUTS = (0.50, 0.30, 0.20, 0.15)


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corr(x: list[float], y: list[float]) -> float | None:
    a, b = st.mean(x), st.mean(y)
    top = sum((u - a) * (v - b) for u, v in zip(x, y))
    bottom = math.sqrt(sum((v - a) ** 2 for v in x) * sum((v - b) ** 2 for v in y))
    return top / bottom if bottom else None


def compute(root: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}

    def read(rel: str, expected: str | None = None) -> Any:
        p = root / rel
        h = digest(p)
        if expected is not None and h != expected:
            raise ValueError("source hash mismatch: " + rel)
        hashes[rel] = h
        return json.loads(p.read_text())

    account = read(
        "experiments/E14-student-response-training/final-report/accounting.json"
    )
    agg = read(
        "experiments/E14-student-response-training/final-report/aggregate-report.json",
        account["aggregate_report_sha256"],
    )
    all_cases = []
    reps = []
    teacher_values = {m: [] for m in ("original", "original_guided")}
    for index in range(3):
        base = f"results/E14-student-response-training/replicate-{index}"
        rep = read(
            base + "/replicate-report.json",
            account["jobs"][str(index)]["report_sha256"],
        )
        assert rep["status"] == "replicate_completed" and rep["replicate"] == index
        seeds = rep["seeds"]
        seed = seeds["development_noise_seed"]
        rows = [
            json.loads(line)
            for line in (root / base / "data/development.jsonl")
            .read_text()
            .splitlines()
            if line.strip()
        ]
        assert len(rows) == 64
        cfg = read("experiments/E13-student-response-pilot/prompt-manifest.json")
        assert (
            digest(root / base / "data/development.jsonl")
            == cfg["output_sha256"]["development"]
        )
        hashes[base + "/data/development.jsonl"] = digest(
            root / base / "data/development.jsonl"
        )
        cases = []
        for row in rows:
            values = {}
            noise = set()
            for m in (*METHODS, "original", "original_guided"):
                scope = "student" if m in METHODS else "teacher"
                prefix = f'{base}/{scope}/units/{seed}/{row["image_id"]}/{m}'
                gp = read(prefix + ".generated.commit.json")
                assert set(gp) == {".png", ".latent.npz", ".generated.json"}
                g = read(prefix + ".generated.json", gp[".generated.json"])
                sp = read(prefix + ".scored.commit.json")
                assert set(sp) == {
                    ".generated.commit.json",
                    ".features.npz",
                    ".scored.json",
                }
                assert (
                    sp[".generated.commit.json"]
                    == hashes[prefix + ".generated.commit.json"]
                )
                s = read(prefix + ".scored.json", sp[".scored.json"])
                assert (
                    g["valid"]
                    and s["valid"]
                    and g["row"] == row
                    and g["conditioning_row"] == row
                )
                assert g["method"] == m
                noise.add((g["initial_noise_sha256"], g["noise_seed"]))
                assert (
                    bool(s["csr"])
                    == bool(s["placement_iou_050"])
                    == (s["max_target_iou"] >= 0.5)
                )
                eligible = any(
                    c >= 0.30 and label == s["target_detector_label"]
                    for c, label in zip(s["detector_scores"], s["detector_labels"])
                )
                values[m] = dict(
                    iou=s["max_target_iou"],
                    center=s["placement_center"],
                    eligible=eligible,
                    mse=g.get("response_mse"),
                    seconds=g["end_to_end_seconds"],
                    nudge_seconds=g.get("teacher_nudge_seconds"),
                    adapter_seconds=g.get("adapter_seconds"),
                    state_error=g.get("state_check", {}).get("max_abs_error"),
                    delta_error=g.get("delta_check", {}).get("max_abs_error"),
                )
            assert len(noise) == 1
            x0, y0, x1, y1 = row["box_xyxy_512"]
            area = (x1 - x0) * (y1 - y0) / (512**2)
            cases.append(
                dict(
                    replicate=index,
                    id=row["image_id"],
                    category=row["category"],
                    area=area,
                    methods=values,
                )
            )
        hist = rep["training_history"]
        assert len(hist) == 30 and hist[-1]["epoch"] == 30
        learned_values = [c["methods"]["tdm_learned"] for c in cases]
        s = [c["methods"]["tdm_scalar"] for c in cases]
        gains = [b["mse"] - a["mse"] for a, b in zip(learned_values, s)]
        changes = [a["iou"] - b["iou"] for a, b in zip(learned_values, s)]
        pair = {}
        for name, selector in [
            (f"iou_{cut:.2f}", lambda v, c=cut: v["iou"] >= c) for cut in CUTS
        ] + [("center", lambda v: bool(v["center"]))]:
            pair[name] = dict(
                learned_only=sum(
                    selector(a) and not selector(b) for a, b in zip(learned_values, s)
                ),
                scalar_only=sum(
                    selector(b) and not selector(a) for a, b in zip(learned_values, s)
                ),
                both=sum(
                    selector(a) and selector(b) for a, b in zip(learned_values, s)
                ),
                neither=sum(
                    not selector(a) and not selector(b)
                    for a, b in zip(learned_values, s)
                ),
            )
        reps.append(
            dict(
                index=index,
                seeds=seeds,
                alpha=rep["scalar_alpha"],
                history=hist,
                final_dev_minus_online_train_mse=hist[-1]["dev_mse"]
                - hist[-1]["train_mse"],
                relative_dev_gain_20_to_30=1
                - hist[-1]["dev_mse"] / hist[19]["dev_mse"],
                paired=pair,
                mean_iou_difference=st.mean(changes),
                mse_lower_count=sum(g > 0 for g in gains),
                mse_lower_iou_worse=sum(
                    g > 0 and c < 0 for g, c in zip(gains, changes)
                ),
                mse_gain_iou_change_pearson=corr(gains, changes),
            )
        )
        for m in teacher_values:
            teacher_values[m].append(rep["teacher"][m]["per_seed"][0])
        all_cases.extend(cases)

    def group(cases: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            m: dict(
                count=len(cases),
                iou50=sum(c["methods"][m]["iou"] >= 0.5 for c in cases),
                mean_iou=st.mean(c["methods"][m]["iou"] for c in cases),
            )
            for m in METHODS
        }

    grouped = {
        cat: group([c for c in all_cases if c["category"] == cat])
        for cat in sorted({c["category"] for c in all_cases})
    }
    sizes = {
        label: group([c for c in all_cases if lo <= c["area"] < hi])
        for label, lo, hi in [
            ("under10percent", 0, 0.1),
            ("10to30percent", 0.1, 0.3),
            ("atleast30percent", 0.3, 1.01),
        ]
    }
    diagnosis = {}
    for m in (*METHODS, "original", "original_guided"):
        vs = [c["methods"][m] for c in all_cases]
        fails = [v for v in vs if v["iou"] < 0.5]
        diagnosis[m] = dict(
            count=len(vs),
            mean_iou=st.mean(v["iou"] for v in vs),
            failed_iou50=len(fails),
            fail_no_qualified_target=sum(not v["eligible"] for v in fails),
            fail_qualified_but_low_iou=sum(v["eligible"] for v in fails),
            mean_seconds=st.mean(v["seconds"] for v in vs),
        )
        if m in METHODS:
            for name in (
                "nudge_seconds",
                "adapter_seconds",
                "state_error",
                "delta_error",
            ):
                vals = [v[name] for v in vs if v[name] is not None]
                diagnosis[m][name + "_mean"] = st.mean(vals) if vals else None
                diagnosis[m][name + "_max"] = max(vals) if vals else None
    teacher = {
        m: {
            metric: dict(
                mean=st.mean(r[metric] for r in rs), std=st.stdev(r[metric] for r in rs)
            )
            for metric in (
                "csr",
                "placement_iou_030",
                "placement_center",
                "fid_teacher_reference",
                "kid_excess",
                "clip",
            )
        }
        for m, rs in teacher_values.items()
    }
    # Detect source mutation before reporting; never load arrays, checkpoints or images.
    assert all(digest(root / p) == h for p, h in hashes.items())
    return dict(
        original_outcome=agg["outcome"],
        gates=agg["gates"],
        summary=agg["summary"],
        teacher=teacher,
        replicates=reps,
        failure_breakdown=diagnosis,
        by_category=grouped,
        by_target_area=sizes,
        source_hashes=hashes,
        source_inputs_unchanged=True,
        model_calls=0,
        arrays_loaded=0,
    )


def render(d: dict[str, Any]) -> str:
    lines = [
        "# A11: Why E14 predicts response better but places objects worse",
        "",
        "Saved-only development diagnosis. Three independent model/adapter replicates, the same 64 prompts per replicate. Pooled counts describe 192 paired cases; they are not 192 independent training runs. Original E14 remains **"
        + d["original_outcome"]
        + "**. No model inference, array/checkpoint loading, new images, confirmation/test access or threshold changes.",
        "",
        "## Which teacher is shown?",
        "",
        "Both A10 rows share the SAME frozen PixArt-XL-2-512 teacher (revision50f702106901db6d0f8b67eb88e814c56ded2692). Its 20-step unguided and five-nudge outputs are repeated references. The rightmost images differ: independently trained fresh E12 GAD student plus direct nudge versus fresh E12 TDM student plus our response adapter. Both students were initialized from that teacher and trained for 2,000 attempted updates; only the adapter trains in E14. GAD here is our controlled box-nudge variant, not the published initial-noise layout benchmark.",
        "",
        "## All methods, generated from saved aggregate",
        "",
        "|Method|IoU≥.50|IoU≥.30|IoU≥.20|IoU≥.15|Center|Response MSE|FID vs teacher reference|KID excess|s/image|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in d["summary"].items():
        cells = [m]
        for key in (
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
            v = r.get(key)
            cells.append(f'{v["mean"]:.4f} ± {v["std"]:.4f}' if v else "—")
        lines.append("|" + "|".join(cells) + "|")
    lines += [
        "",
        "Mean±sample std over three replicates. Oracle time excludes required teacher rollouts and is not a deployable cost. FID uses 64 generated images per replicate against independent-noise teacher features, not real COCO images; it is descriptive and insufficient to establish realism. Frozen CLIP/KID gates pass; this does not establish acceptable appearance for every image. The reference is unguided: feature distances can reflect intended layout/content changes as well as defects. The oracle has the strongest student placement yet the highest FID here; this does not identify whether the distance comes from valid control or degraded realism. Human quality ratings remain necessary for that distinction. Lower cutoffs and center were already registered, not selected after inspecting examples.",
        "",
        "## Teacher references",
        "",
        "|Arm|IoU≥.50|IoU≥.30|Center|",
        "|---|---:|---:|---:|",
    ]
    for m, r in d["teacher"].items():
        lines.append(
            "|"
            + m
            + "|"
            + "|".join(
                f'{r[k]["mean"]:.4f} ± {r[k]["std"]:.4f}'
                for k in ("csr", "placement_iou_030", "placement_center")
            )
            + "|"
        )
    lines += [
        "",
        "## Training curves and paired response/placement",
        "",
        "|Replicate|Scalar α|Online train MSE epoch1→30|Dev MSE epoch1→30|Dev MSE gain20→30|Final dev−online train|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in d["replicates"]:
        a, b = r["history"][0], r["history"][-1]
        lines.append(
            f'|{r["index"]+1}|{r["alpha"]:.4f}|{a["train_mse"]:.5f}→{b["train_mse"]:.5f}|{a["dev_mse"]:.5f}→{b["dev_mse"]:.5f}|{100*r["relative_dev_gain_20_to_30"]:.2f}%|{r["final_dev_minus_online_train_mse"]:.5f}|'
        )
    lines += [
        "",
        "|Replicate|Lower learned MSE /64|Lower MSE AND worse IoU|Mean learned−scalar IoU|Correlation(MSE gain,IoU change)|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in d["replicates"]:
        lines.append(
            f'|{r["index"]+1}|{r["mse_lower_count"]}|{r["mse_lower_iou_worse"]}|{r["mean_iou_difference"]:.5f}|{r["mse_gain_iou_change_pearson"]:.4f}|'
        )
    lines += [
        "",
        "|Replicate|Criterion|Learned-only PASS|Scalar-only PASS|Both PASS|Neither PASS|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in d["replicates"]:
        for name, p in r["paired"].items():
            lines.append(
                f'|{r["index"]+1}|{name}|{p["learned_only"]}|{p["scalar_only"]}|{p["both"]}|{p["neither"]}|'
            )
    lines += [
        "",
        "## Detection versus overlap failures (all 192 cases)",
        "",
        "|Method|Fail IoU.50|No qualified target detection|Qualified target but IoU too low|Mean continuous IoU|",
        "|---|---:|---:|---:|---:|",
    ]
    for m, r in d["failure_breakdown"].items():
        lines.append(
            f'|{m}|{r["failed_iou50"]}|{r["fail_no_qualified_target"]}|{r["fail_qualified_but_low_iou"]}|{r["mean_iou"]:.4f}|'
        )
    lines += [
        "",
        "## Target-size and runtime checks",
        "",
        "|Target box area|Cases (64 prompts ×3)|Scalar IoU.50 hits|Learned hits|Oracle hits|",
        "|---|---:|---:|---:|---:|",
    ]
    for label, values in d["by_target_area"].items():
        lines.append(
            f'|{label}|{values["tdm_scalar"]["count"]}|{values["tdm_scalar"]["iou50"]}|{values["tdm_learned"]["iou50"]}|{values["tdm_transport_oracle"]["iou50"]}|'
        )
    v = d["failure_breakdown"]["tdm_learned"]
    lines += [
        "",
        f'Learned method mean time: {1000*v["mean_seconds"]:.2f} ms/image; teacher first nudge {1000*v["nudge_seconds_mean"]:.2f} ms; adapter {1000*v["adapter_seconds_mean"]:.2f} ms. Nudge accounts for {100*v["nudge_seconds_mean"]/v["mean_seconds"]:.1f}% of observed total. This is measured overhead, not a speed claim.',
        "",
        f'Live versus cached TDM state max absolute error: {v["state_error_max"]:.7f}; first-nudge max absolute difference: {v["delta_error_max"]:.7f}. The cached pair keeps a float difference while the live path rounds its difference to FP16. This observed discrepancy is not evidence that it causes the placement gap; a new controlled check would be needed.',
        "",
    ]
    lines += [
        "",
        "A qualified target is the saved correct detector category with confidence≥.30. A missed detection can reflect generation or detector limitations; it does not prove the object is absent. Full category and target-size breakdowns, epoch histories, state/nudge checks and runtime component means are in diagnosis.json. The bins were declared in A11 before this analysis, not in the E14 run protocol. They are descriptive, not subgroup selection rules.",
        "",
        "## Interpretation grounded in code",
        "",
        "1. The target is guided_teacher449(s674)−unguided_teacher449(s674). Training optimizes uniform latent MSE only. The deployment adds the prediction to student449(s674) and finishes with the student. The exact-response oracle succeeds substantially better, so transport is possible, but a lower average tensor error need not preserve the placement-relevant directions after the nonlinear remaining steps. This objective/outcome mismatch is observed; its internal cause is unproven.",
        "",
        "2. Even the oracle endpoint equals guided_teacher449 + (student449−unguided_teacher449). It is not exactly the teacher guided endpoint. This baseline offset is a mechanistic risk, not established as the dominant failure; the strong oracle limits that explanation.",
        "",
        "3. ResponseNet has 115,236 parameters, a 32-channel convolutional trunk with 6 residual blocks, no spatial attention/downsampling, and no explicit prompt, category, box mask or endpoint input. Its 14 stride-1 3×3 convolutions have a nominal 29×29 convolutional receptive field on a 64×64 latent; GroupNorm does share global statistics, so this is not a strict 29×29 dependency bound. A five-step feedback policy depends on prompt/target and changing future states. Whether [state,first nudge] contains sufficient information is untested. More capacity alone cannot guarantee recovery of missing conditioning.",
        "",
        "4. The adapter is trained on 512 fixed pairs per replicate, one noise per prompt. Extra epochs reuse those pairs. The training curves quantify optimization progress. Training MSE is the average collected during optimizer updates across each epoch; development MSE is evaluated afterward on the final epoch checkpoint. Their subtraction is not a same-checkpoint generalization gap and does not establish overfitting or underfitting. Neither curve proves that more epochs will improve placement. There is no saved per-epoch placement curve.",
        "",
        "5. The learned branch predicts the full response from a zero-initialized output; scalar is separately fitted. There is no scalar-residual skip connection. A train-fitted scalar plus a zero-initialized residual is a clean small follow-up, but it does not mathematically guarantee placement retention.",
        "",
        "6. Same-TDM learned versus scalar is the strongest current controlled comparison. GAD+nudge versus TDM+adapter also changes the backbone training and nudge insertion, so E14 cannot isolate those effects. Direct-nudge TDM and plain GAD were explicitly deferred. GAD+nudge uses a live teacher gradient, as do our nonplain methods; no teacher-free inference or matched-cost superiority is established.",
        "",
        "## Ordered recommendations; no new experiment run",
        "",
        "1. Preserve the negative result and frozen thresholds. Use the all-case gallery for a blinded human placement/realism rubric, alongside continuous IoU and center, rather than choosing thresholds from attractive examples. Teacher-reference FID/KID remain population descriptors, not per-image quality tests.",
        "",
        "2. First register a bounded saved-array diagnostic: correction norm/direction versus oracle, projection along the target response, object-region versus background residual, and student449−teacher449 base offset. E14 did not persist live predicted correction arrays, so some require adapter inference on cached states; label that as a new bounded evaluation and budget it separately. Do not claim saved-only access can reconstruct them.",
        "",
        "3. If the diagnosis supports response shrinkage/misdirection, test scalar+learned residual against the current full-response adapter under identical data, architecture and compute. Separately ablate prompt/box conditioning or a multiscale trunk to test missing context/global geometry. Do not change all of them together.",
        "",
        "4. If better response MSE still fails to improve placement, pre-register a deployment-aware loss through the frozen student continuation (with a differentiable layout/semantic surrogate and latent/quality regularization). This costs more and can overfit the guidance proxy; frozen detector/human checks must stay independent. It must be compared against the same-TDM scalar baseline.",
        "",
        "5. Add direct-nudge TDM and plain GAD under the same prompts/boxes/noise before attributing a GAD-versus-ours effect. Select only on allowed development data; any later confirmation needs separate authorization. Do not launch larger student training, an epoch sweep or adapter-strength sweep merely because the final gate failed.",
        "",
        "## References and limitations",
        "",
        "- E14 spec/config and committed final-report aggregate/accounting; E12 spec establishes common frozen teacher and fresh independent students. Source JSON hashes accompany this report.",
        "- Code: response/model.py, response/protocol.py, student_response/core.py, backend.py and formal.py. No code bug causing the placement gap has been established. Live state and first-nudge numerical checks are descriptive in diagnosis.json.",
        "- GAD primary paper: https://arxiv.org/html/2606.01651 (§4 sensitivity matching, §5.3 initial-noise layout control); official code https://github.com/Hannah1102/GAD. Our direct teacher-nudge comparison is a different protocol.",
        "- Only three model replicates and 64 development prompts; no confirmation opened. No claim of statistical significance, dataset generality, acceptable human realism, novelty, publication readiness or speed superiority.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    d = compute(a.source.resolve())
    hashes = d.pop("source_hashes")
    source_text = json.dumps(hashes, indent=2) + "\n"
    source_manifest = (
        a.source.resolve() / "results/A11-e14-response-diagnosis/source-manifest.json"
    )
    if a.check:
        if source_manifest.read_text() != source_text:
            raise ValueError("source manifest reproduction mismatch")
    else:
        source_manifest.parent.mkdir(parents=True, exist_ok=True)
        source_manifest.write_text(source_text)
    d["source_manifest"] = str(source_manifest)
    d["source_manifest_sha256"] = hashlib.sha256(source_text.encode()).hexdigest()
    d["source_file_count"] = len(hashes)
    d["analysis_script_sha256"] = digest(Path(__file__))
    d["analysis_spec_sha256"] = digest(UNIT / "spec.md")
    text = json.dumps(d, indent=2, allow_nan=False) + "\n"
    report = render(d)
    for name, value in [("diagnosis.json", text), ("report.md", report)]:
        target = UNIT / name
        if a.check:
            if target.read_text() != value:
                raise ValueError("reproduction mismatch: " + name)
        else:
            target.write_text(value)
    print(
        json.dumps(
            dict(
                status="verified" if a.check else "generated",
                cases=192,
                model_calls=0,
                arrays_loaded=0,
            )
        )
    )


if __name__ == "__main__":
    main()
