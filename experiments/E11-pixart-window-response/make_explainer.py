"""Build an offline PixArt explainer from existing development PNGs/arrays only."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNIT = Path("experiments/E11-pixart-window-response")
E10 = Path("results/E10-pixart-layout-headroom/units/selection")
E11 = Path("results/E11-pixart-window-response-policy-fix")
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
            reason="No committed successful output saved at this index",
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


def latent_views(path: Path, manifest: dict[str, str]) -> dict[str, str] | None:
    """Render one saved latent channel, never decode or regenerate an image."""
    import numpy as np
    from PIL import Image

    pointer = path.with_suffix(".commit.json")
    if not path.exists() or not pointer.exists():
        return None
    source(manifest, pointer)
    source(manifest, path)
    if read_json(pointer)["sha256"] != manifest[str(path)]:
        raise ValueError("saved pair integrity mismatch")
    with np.load(path, allow_pickle=False) as pair:
        state, delta = pair["state"], pair["delta"]
        if (
            state.shape != (4, 64, 64)
            or delta.shape != state.shape
            or not np.isfinite([state, delta]).all()
        ):
            raise ValueError("invalid saved latent input")
        planes = dict(before=state[0], after=(state + delta)[0])
    result = {}
    for label, plane in planes.items():
        pixels = np.rint((np.clip(plane, -3, 3) + 3) / 6 * 255).astype("uint8")
        out = io.BytesIO()
        Image.fromarray(pixels).save(out, format="PNG")
        result[label] = "data:image/png;base64," + base64.b64encode(
            out.getvalue()
        ).decode("ascii")
    return result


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
                latent=latent_views(
                    E11 / "artifacts/pairs/development/9203" / f"{row['image_id']}.npz",
                    manifest,
                ),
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
        e10=e10_examples(count, manifest),
        e11=e11_examples(count, manifest),
        gad=gad_examples(count, manifest),
    )
    data["build"] = dict(
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        built_utc=datetime.now(timezone.utc).isoformat(),
        selection=f"First {count} indices in frozen file order, first generation seed; no filtering by quality or success",
        latest_job="8213632",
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
        derived_input_views="Saved E11 latent channel0 before/after first applied delta, fixed [-3,3] grayscale; not VAE-decoded images",
        groups={name: len(data[name]) for name in ("e10", "e11", "gad")},
    )
    output.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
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
