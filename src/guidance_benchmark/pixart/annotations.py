"""Deterministic COCO annotation-only prompt preparation; never loads images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

POLICY = dict(
    seed=20261017,
    selection_count=256,
    confirmation_count=256,
    min_area=0.05,
    max_area=0.50,
    size=512,
    matching="NFKC casefold exact whole-token category phrase; no stemming/synonyms",
    partition="one record per image; deterministic caption/category IDs; shuffle image IDs",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def matches(caption: str, category: str) -> bool:
    phrase = re.escape(normalize(category).casefold())
    return bool(
        re.search(r"(?<!\w)" + phrase + r"(?!\w)", normalize(caption).casefold())
    )


def rescale(box: list[float], width: float, height: float) -> list[float]:
    if len(box) != 4 or not all(math.isfinite(v) for v in [*box, width, height]):
        raise ValueError("finite xywh box and image size required")
    x, y, w, h = box
    if (
        min(width, height, w, h) <= 0
        or x < 0
        or y < 0
        or x + w > width
        or y + h > height
    ):
        raise ValueError("box must be positive and entirely inside image")
    return [
        512 * x / width,
        512 * y / height,
        512 * (x + w) / width,
        512 * (y + h) / height,
    ]


def records(
    train: dict[str, Any],
    captions: dict[str, Any],
    instances: dict[str, Any],
    policy: dict[str, Any] = POLICY,
) -> dict[str, list[dict[str, Any]]]:
    for label, rows in (
        ("category", instances["categories"]),
        ("image", instances["images"]),
        ("object", instances["annotations"]),
        ("validation caption", captions["annotations"]),
    ):
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("duplicate " + label + " ID")
    categories = {row["id"]: normalize(row["name"]) for row in instances["categories"]}
    images = {row["id"]: row for row in instances["images"]}
    training = sorted(
        train["annotations"], key=lambda row: (row["image_id"], row["id"])
    )
    if len({row["id"] for row in training}) != len(training):
        raise ValueError("duplicate training caption ID")
    if not training or any(not normalize(row["caption"]) for row in training):
        raise ValueError("nonempty training captions required")
    if {row["image_id"] for row in training} & set(images):
        raise ValueError("train/validation image overlap")
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_caption: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in instances["annotations"]:
        if row["image_id"] not in images or row["category_id"] not in categories:
            raise ValueError("unresolved object/image/category ID")
        by_image[row["image_id"]].append(row)
    for row in captions["annotations"]:
        if row["image_id"] not in images:
            raise ValueError("unresolved caption image ID")
        by_caption[row["image_id"]].append(row)
    eligible = []
    for image_id, image in sorted(images.items()):
        counts = Counter(row["category_id"] for row in by_image[image_id])
        candidates = []
        for caption in sorted(by_caption[image_id], key=lambda row: row["id"]):
            text = normalize(caption["caption"])
            for obj in sorted(
                by_image[image_id], key=lambda row: (row["category_id"], row["id"])
            ):
                category = categories[obj["category_id"]]
                if (
                    counts[obj["category_id"]] != 1
                    or obj.get("iscrowd", 0)
                    or not matches(text, category)
                ):
                    continue
                try:
                    box = rescale(obj["bbox"], image["width"], image["height"])
                except ValueError:
                    continue
                area = (
                    obj["bbox"][2] * obj["bbox"][3] / (image["width"] * image["height"])
                )
                if not policy["min_area"] <= area <= policy["max_area"]:
                    continue
                candidates.append(
                    dict(
                        prompt=text,
                        image_id=image_id,
                        caption_id=caption["id"],
                        category_id=obj["category_id"],
                        category=category,
                        annotation_id=obj["id"],
                        box_xyxy_512=box,
                    )
                )
        if candidates:
            eligible.append(candidates[0])
    random.Random(policy["seed"]).shuffle(eligible)
    a, b = policy["selection_count"], policy["confirmation_count"]
    if min(a, b) < 1 or len(eligible) < a + b:
        raise ValueError(f"need {a + b} eligible images, found {len(eligible)}")
    return dict(
        train_prompt=[
            dict(
                prompt=normalize(row["caption"]),
                image_id=row["image_id"],
                caption_id=row["id"],
            )
            for row in training
        ],
        selection=eligible[:a],
        confirmation=eligible[a : a + b],
    )


def prepare(source: Path, output: Path) -> dict[str, Any]:
    names = [
        "captions_train2017.json",
        "captions_val2017.json",
        "instances_val2017.json",
    ]
    inputs = {name: json.loads((source / name).read_text()) for name in names}
    groups = records(*(inputs[name] for name in names))
    blobs = {
        name + ".jsonl": "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
        ).encode()
        for name, rows in groups.items()
    }
    manifest = dict(
        policy=POLICY,
        source_sha256={name: digest(source / name) for name in names},
        output_sha256={
            name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()
        },
        counts={name: len(rows) for name, rows in groups.items()},
        source="https://cocodataset.org/#download",
        license="CC BY 4.0 annotations; no images",
    )
    if (output / "manifest.json").exists():
        if json.loads((output / "manifest.json").read_text()) != manifest:
            raise ValueError("frozen preparation differs; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        path = output / name
        if path.exists() and path.read_bytes() != blob:
            raise ValueError("existing prompt artifact differs")
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(blob)
            temporary.replace(path)
    path = output / "manifest.json"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/coco2017-prompts"))
    args = parser.parse_args()
    prepare(args.annotations, args.output)


if __name__ == "__main__":
    main()
