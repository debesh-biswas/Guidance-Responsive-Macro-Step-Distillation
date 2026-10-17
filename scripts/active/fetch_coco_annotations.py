"""Fetch only the official COCO2017 annotation bundle and extract three JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

# Official COCO bucket via path-style HTTPS; the custom host's TLS certificate
# does not cover images.cocodataset.org. Never disable certificate validation.
URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
NAMES = ("captions_train2017.json", "captions_val2017.json", "instances_val2017.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("data/coco2017-annotations")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "annotations_trainval2017.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".tmp")
        with (
            urllib.request.urlopen(URL, timeout=90) as source,
            temporary.open("wb") as target,
        ):
            size = 0
            if source.headers.get_content_type() not in (
                "application/zip",
                "application/octet-stream",
            ):
                raise ValueError("expected annotation ZIP content type")
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                size += len(chunk)
                if size > 1024**3:
                    raise ValueError("annotation archive exceeds declared limit")
                target.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("invalid annotation ZIP")
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as source:
        for name in NAMES:
            target = args.output / name
            if target.exists():
                continue
            info = source.getinfo("annotations/" + name)
            if info.file_size > 256 * 1024**2:
                raise ValueError("unexpected annotation member size")
            temporary = target.with_suffix(".tmp")
            with source.open(info) as member, temporary.open("wb") as output:
                shutil.copyfileobj(member, output)
            temporary.replace(target)
    value = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    (args.output / "download.json").write_text(
        json.dumps(
            dict(
                url=URL,
                sha256=value.hexdigest(),
                members=NAMES,
                images_downloaded=False,
                publisher_checksum_available=False,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
