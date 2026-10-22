"""Build an offline PixArt explainer from existing development PNGs only."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNIT = Path("experiments/E11-pixart-window-response")
E10 = Path("results/E10-pixart-layout-headroom/units/selection")
E11 = Path("results/E11-pixart-window-response-policy-fix")
E12 = Path("results/E12-pixart-student-baselines")
E12_UNIT = Path("experiments/E12-pixart-student-baselines")
M2 = Path("results/M2-pixart-gad-setup-tracker-fix/samples")
ALLOWED = {
    ".png",
    ".latent.npz",
    ".generated.json",
    ".features.npz",
    ".scored.json",
    ".generated.commit.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def source(manifest: dict[str, str], path: Path) -> None:
    if "confirmation" in path.parts or path.name == "confirmation.jsonl":
        raise PermissionError("viewer is development/selection-only")
    manifest[str(path)] = sha(path)


def committed(
    stem: Path, stage: str, manifest: dict[str, str]
) -> dict[str, Any] | None:
    pointer = Path(str(stem) + f".{stage}.commit.json")
    if not pointer.exists():
        return None
    record = read_json(pointer)
    for suffix, expected in record.items():
        if suffix not in ALLOWED:
            raise ValueError("unsafe saved-unit suffix")
        path = Path(str(stem) + suffix)
        source(manifest, path)
        if manifest[str(path)] != expected:
            raise ValueError("saved-unit hash mismatch: " + str(path))
    source(manifest, pointer)
    return read_json(Path(str(stem) + f".{stage}.json"))


def png_url(path: Path, manifest: dict[str, str]) -> str:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("existing PNG required")
    source(manifest, path)
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def saved(stem: Path, manifest: dict[str, str]) -> dict[str, Any]:
    generated = committed(stem, "generated", manifest)
    if generated is None or not generated.get("valid", False):
        return dict(
            available=False,
            failed=generated is not None,
            reason=generated.get("error", "Saved generation failed")
            if generated
            else "No committed output saved at this index",
            path=str(stem),
        )
    score = committed(stem, "scored", manifest)
    return dict(
        available=True,
        image=png_url(Path(str(stem) + ".png"), manifest),
        score=score,
        path=str(stem) + ".png",
        metadata=generated,
    )


def nudge_caption(method: str, row: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Describe saved interventions, not a physical pixel displacement."""
    if method in ("unguided", "original", "spatial", "tdm", "gad"):
        return "No box nudge — the prompt conditions generation normally."
    if method == "identity":
        return "One direct endpoint addition of the first perturbation; no five-step feedback is executed."
    if method == "scalar":
        return "One fitted-scalar endpoint correction from the first perturbation; no five-step feedback is executed."
    records = metadata.get("pair_collection", metadata).get("interventions", [])
    times = ", ".join(str(r["time"]) for r in records)
    if method == "learned":
        return "One learned endpoint correction, not five executed nudges. R uses the true teacher state and first perturbation to predict the five-nudge policy's effect."
    if not records:
        return "Box-nudge diagnostics were not saved for this output."
    return f"{len(records)} automatic gradient nudges encourage {row['category']}-token attention into the red rectangle during generation (times {times})."


def e10_examples(count: int, manifest: dict[str, str]) -> list[dict[str, Any]]:
    result = []
    for index in range(count):
        base = E10 / "unguided/5161" / f"{index:04d}"
        no = saved(base, manifest)
        if not no["available"]:
            result.append(dict(index=index, unavailable=True, reason=no["reason"]))
            continue
        guided = saved(E10 / "window-1-0.30/5161" / f"{index:04d}", manifest)
        meta = no["metadata"]
        for name, output in (("unguided", no), ("oracle", guided)):
            output["nudge"] = nudge_caption(
                name, meta["row"], output.get("metadata", {})
            )
        if (
            guided["available"]
            and guided["metadata"]["initial_noise_sha256"]
            != meta["initial_noise_sha256"]
        ):
            raise ValueError("E10 initial noise is not paired")
        result.append(
            dict(
                index=index,
                row=meta["row"],
                base_seed=5161,
                noise_seed=meta["seed"],
                noise_hash=meta["initial_noise_sha256"],
                outputs=dict(unguided=no, oracle=guided),
            )
        )
    return result


def e11_examples(count: int, manifest: dict[str, str]) -> list[dict[str, Any]]:
    path = Path("data/e11-pixart-prompts/development.jsonl")
    source(manifest, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()][:count]
    result = []
    for index, row in enumerate(rows):
        directory = E11 / "images/units/development/9203" / str(row["image_id"])
        outputs = {
            name: saved(directory / name, manifest)
            for name in ("unguided", "oracle", "learned", "identity", "scalar")
        }
        for name, output in outputs.items():
            output["nudge"] = nudge_caption(name, row, output.get("metadata", {}))
        available = [o for o in outputs.values() if o["available"]]
        if not available:
            result.append(
                dict(
                    index=index,
                    row=row,
                    unavailable=True,
                    reason="No saved outputs for this fixed development index",
                )
            )
            continue
        pair = available[0]["metadata"]["pair_collection"]
        hashes = {
            o["metadata"]["pair_collection"]["initial_noise_sha256"] for o in available
        }
        if len(hashes) != 1:
            raise ValueError("E11 initial noise is not paired")
        result.append(
            dict(
                index=index,
                row=row,
                base_seed=9203,
                noise_seed=pair["noise_seed"],
                noise_hash=pair["initial_noise_sha256"],
                outputs=outputs,
            )
        )
    return result


def gad_examples(count: int, manifest: dict[str, str]) -> list[dict[str, Any]]:
    result = []
    for index in range(count):
        outputs = {}
        configs = []
        for role in ("teacher", "gad"):
            path = M2 / role / f"{index:03d}.png"
            metadata = path.with_suffix(".json")
            if not path.exists() or not metadata.exists():
                outputs[role] = dict(
                    available=False, reason="No saved M2 sample", path=str(path)
                )
                continue
            source(manifest, metadata)
            record = read_json(metadata)
            if sha(path) != record["sha256"]:
                raise ValueError("M2 image integrity mismatch")
            config = record["config"]
            if config["role"] != role or (
                role == "gad" and config["checkpoint"] is not None
            ):
                raise ValueError(
                    "expected released GAD checkpoint, not smoke-trained model"
                )
            configs.append(config)
            outputs[role] = dict(
                available=True,
                image=png_url(path, manifest),
                path=str(path),
                steps=config["steps"],
                cfg=config["cfg"],
                model=config["model_revisions"][role],
            )
        if not configs:
            result.append(
                dict(index=index, unavailable=True, reason="No M2 comparison saved")
            )
            continue
        if any(
            c["prompt"] != configs[0]["prompt"] or c["seed"] != configs[0]["seed"]
            for c in configs
        ):
            raise ValueError("M2 teacher/GAD prompt or seed differs")
        result.append(
            dict(
                index=index,
                row=configs[0]["prompt"],
                noise_seed=configs[0]["seed"],
                outputs=outputs,
            )
        )
    return result


def development_rows(manifest: dict[str, str]) -> list[dict[str, Any]]:
    path = Path("data/e11-pixart-prompts/development.jsonl")
    source(manifest, path)
    return [json.loads(line) for line in path.read_text().splitlines()]


def trace_views(
    output: dict[str, Any], manifest: dict[str, str]
) -> list[dict[str, Any]]:
    """Plot saved applied latent deltas only; never decode or run a model."""
    import numpy as np
    from PIL import Image

    trace = output.get("metadata", {}).get("trace")
    if not trace:
        return []
    path = Path(trace["path"])
    source(manifest, path)
    if manifest[str(path)] != trace["sha256"]:
        raise ValueError("saved nudge archive integrity mismatch")
    times = (674, 629, 584, 539, 494)
    with np.load(path, allow_pickle=False) as values:
        arrays = [values[f"delta_{t}"].astype(np.float32) for t in times]
    if any(a.shape != (1, 4, 64, 64) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("unexpected saved nudge shape/value")
    maps = [np.sqrt(np.mean(a[0] ** 2, axis=0)) for a in arrays]
    upper = max(float(a.max()) for a in maps)
    result = []
    for t, heat in zip(times, maps):
        scale = heat / upper if upper else heat
        rgb = (
            np.stack([255 - 130 * scale, 255 - 185 * scale, 255 - 60 * scale], axis=-1)
            .round()
            .astype(np.uint8)
        )
        buffer = io.BytesIO()
        Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST).save(
            buffer, format="PNG"
        )
        result.append(
            dict(
                time=t,
                image="data:image/png;base64,"
                + base64.b64encode(buffer.getvalue()).decode("ascii"),
                max_shared=upper,
                applied_rms=float(np.sqrt(np.mean(arrays[len(result)] ** 2))),
            )
        )
    return result


def e12_examples(count: int, manifest: dict[str, str]) -> list[dict[str, Any]]:
    result = []
    for index, row in enumerate(development_rows(manifest)[: min(count, 3)]):
        category = row["category"]
        outputs = {
            name: saved(E12 / "demo/units/9803" / str(row["image_id"]) / name, manifest)
            for name in ("original", "spatial", "original_guided", "spatial_guided")
        }
        hashes = {
            o["metadata"]["initial_noise_sha256"]
            for o in outputs.values()
            if o["available"]
        }
        if len(hashes) > 1:
            raise ValueError("E12 demo outputs do not share noise")
        neutral = f"A photo of a {category}."
        prompted = f"A {category} on the left, leaving room for text."
        for name, output in outputs.items():
            expected = prompted if name.startswith("spatial") else neutral
            if (
                output["available"]
                and output["metadata"]["conditioning_row"]["prompt"] != expected
            ):
                raise ValueError("saved demo conditioning caption differs")
        result.append(
            dict(
                index=index,
                category=category,
                row=row,
                neutral=neutral,
                prompted=prompted,
                box=[16, 128, 240, 432],
                base_seed=9803,
                outputs=outputs,
                traces=trace_views(outputs["spatial_guided"], manifest),
            )
        )
    return result


def queue_status(manifest: dict[str, str]) -> dict[str, Any]:
    path = E12_UNIT / "queue.json"
    if not path.exists():
        return dict(jobs=[], status="not submitted")
    source(manifest, path)
    queue = read_json(path)
    jobs = []
    for role, job in queue["jobs"].items():
        record = dict(role=role, job_id=job["job_id"], status=job["status"])
        outcome = E12 / "jobs" / (job["job_id"] + ".json")
        if outcome.exists():
            source(manifest, outcome)
            observed = read_json(outcome)
            if observed.get("job_id") != job["job_id"]:
                raise ValueError("job outcome identity mismatch")
            record.update(
                status=observed["status"],
                gpu=observed.get("gpu"),
                elapsed_seconds=observed.get("elapsed_seconds"),
            )
        jobs.append(record)
    return dict(
        jobs=jobs,
        execution_commit=queue["execution_commit"],
        status="saved records at build time; not live scheduler polling",
    )


def fresh_students(count: int, manifest: dict[str, str]) -> list[dict[str, Any]]:
    result = []
    for row in development_rows(manifest)[:count]:
        outputs = {
            arm: saved(
                E12
                / "student-images/9601"
                / arm
                / "units/9203"
                / str(row["image_id"])
                / arm,
                manifest,
            )
            for arm in ("tdm", "gad")
        }
        result.append(
            dict(row=row, outputs=outputs, model_seed=9601, generation_seed=9203)
        )
    return result


def discussion_examples(manifest: dict[str, str]) -> list[dict[str, Any]]:
    """User-selected discussion cases; retain saved CSR and target rectangles."""
    choices = [
        (
            64495,
            "PARKING METER — Scalar versus learned response",
            ("scalar", "learned"),
            "They look similarly placed. Is IoU the right measure? Should we report continuous IoU, multiple thresholds, object-center placement or containment?",
        ),
        (
            567825,
            "SANDWICH — Unguided, learned response and guided teacher",
            ("unguided", "learned", "oracle"),
            "The filling appears inside the region in all three. Should success mean the object’s center is inside, the whole object fits, or its bounding box matches the rectangle?",
        ),
        (
            561366,
            "KEYBOARD — Learned response versus guided teacher",
            ("learned", "oracle"),
            "The guided teacher passes placement but looks distorted. How should we evaluate realism, proportions and whether the target rectangle is sensible? Should overall success require both placement and acceptable quality?",
        ),
    ]
    rows = {r["image_id"]: r for r in development_rows(manifest)}
    labels = dict(
        scalar="Scalar",
        learned="Learned response",
        unguided="Unguided",
        oracle="Guided teacher",
    )
    result = []
    for image_id, title, methods, question in choices:
        row = rows[image_id]
        outputs = []
        for method in methods:
            output = saved(
                E11 / "images/units/development/9203" / str(image_id) / method, manifest
            )
            if not output["available"]:
                raise ValueError(
                    "missing saved discussion image: " + str(image_id) + "/" + method
                )
            recorded = output["metadata"].get("pair_collection", {}).get("row", {})
            if any(
                recorded.get(k) != row[k]
                for k in ("image_id", "prompt", "box_xyxy_512")
            ):
                raise ValueError(
                    "discussion target/prompt does not match saved development record"
                )
            score = output.get("score")
            if (
                not score
                or not score.get("valid")
                or type(score.get("csr")) not in (int, bool)
                or score["csr"] not in (0, 1)
            ):
                raise ValueError("missing valid recorded placement result")
            outputs.append(
                dict(
                    method=method,
                    label=labels[method],
                    placement="PASS" if score["csr"] else "FAIL",
                    output=output,
                )
            )
        result.append(dict(title=title, row=row, question=question, outputs=outputs))
    return result


def script_json(value: Any) -> str:
    """Escape HTML and preserve 64-bit noise seeds beyond JavaScript precision."""

    def safe(item: Any) -> Any:
        if isinstance(item, int) and abs(item) > 2**53 - 1:
            return str(item)
        if isinstance(item, dict):
            return {k: safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        return item

    return json.dumps(safe(value), ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )


def build(output: Path, count: int = 3) -> dict[str, Any]:
    if not 1 <= count <= 8:
        raise ValueError("count must be1..8; fixed indices only")
    manifest: dict[str, str] = {}
    data = dict(
        e11=e11_examples(count, manifest),
        e10=e10_examples(min(count, 3), manifest),
        demo=e12_examples(count, manifest),
        students=fresh_students(min(count, 3), manifest),
        queue=queue_status(manifest),
        discussion=discussion_examples(manifest),
    )
    architecture = E12_UNIT / "config.json"
    source(manifest, architecture)
    data["architecture"] = {
        k: read_json(architecture)[k]
        for k in ("parameter_count", "teacher_steps", "student_steps")
    }
    for name in (
        "src/guidance_benchmark/pixart/layout/backends.py",
        "src/guidance_benchmark/pixart/layout/metrics.py",
        "src/guidance_benchmark/pixart/student/evaluate.py",
    ):
        source(manifest, Path(name))
    summary = Path("experiments/E11-pixart-window-response/summary.json")
    source(manifest, summary)
    data["summary"] = read_json(summary)
    data["build"] = dict(
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        built_utc=datetime.now(timezone.utc).isoformat(),
        selection=f"Galleries: first {count} indices in frozen file order, first generation seed; no quality filtering. Discussion: user-selected IDs64495/567825/561366,not a representative summary.",
        latest_job="E12 jobs recorded below; E11 completed8213632",
        scheduler_status_checked=False,
    )
    template = UNIT / "explainer.html"
    page = template.read_text().replace("/*__DATA__*/", script_json(data))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page)
    source(manifest, template)
    source(manifest, Path(__file__))
    metadata = dict(
        **data["build"],
        source_sha256=manifest,
        output=str(output),
        output_sha256=sha(output),
        real_models_called=False,
        scheduler_queried=False,
        protected_archives_read=False,
        source_revision_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        derived_input_views="Saved RGB PNGs plus deterministic RMS maps of saved latent deltas,when present; no decoded intermediate RGB",
        groups={
            name: len(data[name])
            for name in ("e11", "e10", "demo", "students", "discussion")
        },
    )
    output.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    archive = output.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(output, output.name)
        bundle.write(
            output.with_suffix(".manifest.json"),
            output.with_suffix(".manifest.json").name,
        )
        bundle.writestr(
            "README.txt",
            "Open pixart-explainer.html in a browser. Everything is embedded. Saved outputs only; pending jobs are labeled. No internet or models required.\n",
        )
    temporary.replace(archive)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/E11-explainer/pixart-explainer.html"),
    )
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    build(args.output, args.count)


if __name__ == "__main__":
    main()
