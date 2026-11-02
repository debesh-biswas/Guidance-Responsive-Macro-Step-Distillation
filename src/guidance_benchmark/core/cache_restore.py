"""One-file-at-a-time restoration of explicitly pinned public cache artifacts.

No tensors/models are loaded. Hugging Face handles resumable partial transfers;
each completed file is authenticated before atomic progress is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from guidance_benchmark.core.cpu_budget import configure_cpu_budget
from guidance_benchmark.core.relocation import atomic_bytes, sha256


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def snapshot_file(cache: Path, model: dict[str, Any], item: dict[str, Any]) -> Path:
    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["repo"]
    ) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
        raise ValueError("explicit repository and immutable revision required")
    name = Path(item["name"])
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError("unsafe cache filename")
    return (
        cache
        / "hub"
        / ("models--" + model["repo"].replace("/", "--"))
        / "snapshots"
        / model["revision"]
        / name
    )


def verify_file(path: Path, item: dict[str, Any]) -> dict[str, Any]:
    size = path.stat().st_size
    if item.get("bytes") is not None and size != item["bytes"]:
        raise ValueError("cache file size mismatch: " + path.name)
    if not item.get("sha256") and not item.get("git_blob_sha1"):
        raise ValueError("file requires an original SHA256 or pinned Git object hash")
    strong = hashlib.sha256()
    git = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            strong.update(chunk)
            if item.get("git_blob_sha1"):
                git.update(chunk)
    if item.get("sha256") and strong.hexdigest() != item["sha256"]:
        raise ValueError("cache SHA256 mismatch: " + path.name)
    if item.get("git_blob_sha1") and git.hexdigest() != item["git_blob_sha1"]:
        raise ValueError("cache pinned Git object mismatch: " + path.name)
    return dict(
        bytes=size,
        sha256=strong.hexdigest(),
        git_object_verified=bool(item.get("git_blob_sha1")),
    )


def fetch_inception(
    cache: Path,
    metadata: dict[str, Any],
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Path:
    relative = Path(metadata["relative"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe Inception cache path")
    target = cache / relative
    if target.is_file():
        verify_file(target, metadata)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    count = 0
    with opener(metadata["url"], timeout=60) as response, partial.open("wb") as output:
        if response.headers.get_content_type() not in (
            "application/octet-stream",
            "binary/octet-stream",
            "application/x-www-form-urlencoded",
        ):
            raise ValueError("unexpected Inception content type")
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > metadata["max_bytes"]:
                raise ValueError("Inception download exceeds registered byte ceiling")
            output.write(chunk)
    verify_file(partial, metadata)
    partial.replace(target)
    return target


def restore(
    plan: dict[str, Any],
    cache: Path,
    progress: Path,
    fetch: Callable[[dict[str, Any], dict[str, Any], Path], Path],
) -> dict[str, Any]:
    cache = cache.resolve()
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    code_sha = sha256(Path(__file__))
    if progress.exists():
        saved = json.loads(progress.read_text())
        if (
            saved["plan_sha256"] != signature
            or saved["restore_code_sha256"] != code_sha
            or saved["cache"] != str(cache)
        ):
            raise ValueError("restoration resume plan/code/cache mismatch")
    else:
        saved = dict(
            plan_sha256=signature,
            restore_code_sha256=code_sha,
            cache=str(cache),
            verified={},
            first_start=now(),
        )
    saved.update(
        status="running",
        start=now(),
        end=None,
        error=None,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        host=platform.node(),
        model_calls=0,
    )
    jobs = [(model, item) for model in plan["models"] for item in model["files"]]
    jobs.sort(key=lambda pair: (pair[1]["bytes"], pair[0]["role"], pair[1]["name"]))
    saved["total_files"] = len(jobs) + int("inception" in plan)

    def persist() -> None:
        saved["updated_at"] = now()
        atomic_bytes(progress, (json.dumps(saved, indent=2) + "\n").encode())

    persist()
    try:
        for model, item in jobs:
            expected = snapshot_file(cache, model, item)
            key = str(expected.relative_to(cache))
            saved.update(
                active_file=key,
                active_expected_bytes=item["bytes"],
                phase="download_or_verify",
            )
            saved["verified"].pop(key, None)
            persist()
            if not expected.is_file():
                actual = fetch(model, item, cache)
                if actual != expected:
                    raise ValueError("download returned an unexpected snapshot path")
            if not expected.resolve().is_relative_to(cache):
                raise ValueError("download escaped selected cache root")
            saved["phase"] = "verifying_full_hash"
            persist()
            saved["verified"][key] = verify_file(expected, item)
            persist()
        if "inception" in plan:
            item = plan["inception"]
            saved.update(active_file=item["relative"], phase="download_or_verify")
            persist()
            target = fetch_inception(cache, item)
            saved["verified"][item["relative"]] = verify_file(target, item)
        saved.update(status="completed", active_file=None, phase="complete", end=now())
    except BaseException as exc:
        saved.update(
            status="failed",
            end=now(),
            error=dict(type=type(exc).__name__, message=str(exc)[:1500]),
        )
        raise
    finally:
        persist()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("docs/operations/cache-restoration-plan.json")
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--progress",
        type=Path,
        default=Path("results/CHORE1-project-relocation/cache-restore-progress.json"),
    )
    args = parser.parse_args()
    configure_cpu_budget(1)
    for name, value in dict(
        HF_HOME=str(args.cache.resolve()),
        HF_HUB_CACHE=str(args.cache.resolve() / "hub"),
        HF_HUB_DISABLE_XET="1",
        HF_HUB_ENABLE_HF_TRANSFER="0",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="0",
        HF_HUB_DOWNLOAD_TIMEOUT="60",
    ).items():
        os.environ[name] = value
    plan = json.loads(args.plan.read_text())
    for name, expected in plan.get("source_sha256", {}).items():
        if sha256(Path(name)) != expected:
            raise ValueError("original cache provenance changed: " + name)
    available = os.statvfs(args.cache.parent)
    if available.f_bavail * available.f_frsize < plan.get("huggingface_bytes", 0) * 1.1:
        raise ValueError(
            "insufficient free filesystem space for registered restoration"
        )
    from huggingface_hub import hf_hub_download

    def fetch(model: dict[str, Any], item: dict[str, Any], cache: Path) -> Path:
        return Path(
            hf_hub_download(
                repo_id=model["repo"],
                filename=item["name"],
                revision=model["revision"],
                cache_dir=cache / "hub",
                token=False,
                local_files_only=False,
                etag_timeout=30,
            )
        )

    result = restore(plan, args.cache, args.progress, fetch)
    result.update(
        python=sys.version.split()[0],
        huggingface_hub=importlib.metadata.version("huggingface_hub"),
    )
    atomic_bytes(args.progress, (json.dumps(result, indent=2) + "\n").encode())
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("cache_restore").info(
        json.dumps(
            dict(
                status=result["status"],
                files=len(result["verified"]),
                cache=result["cache"],
                model_calls=0,
            )
        )
    )


if __name__ == "__main__":
    main()
