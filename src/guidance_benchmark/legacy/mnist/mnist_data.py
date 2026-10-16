"""Train-only MNIST ingestion; never fetch or open official test files."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import struct
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
TRAIN_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
}
MAX_DOWNLOAD = 16 * 1024 * 1024


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_idx(compressed: bytes, *, images: bool, count: int = 60000) -> np.ndarray:
    """Bound decompression and validate the exact IDX payload before array creation."""
    header_size = 16 if images else 8
    payload_size = count * 28 * 28 if images else count
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as source:
        raw = source.read(header_size + payload_size + 1)
    if len(raw) != header_size + payload_size:
        raise ValueError("wrong or oversized IDX payload length")
    if images:
        if struct.unpack(">IIII", raw[:16]) != (2051, count, 28, 28):
            raise ValueError("wrong image IDX magic, count, or dimensions")
        return np.frombuffer(raw[16:], dtype=np.uint8).reshape(count, 28, 28).copy()
    if struct.unpack(">II", raw[:8]) != (2049, count):
        raise ValueError("wrong label IDX magic or count")
    labels = np.frombuffer(raw[8:], dtype=np.uint8).copy()
    if np.any(labels > 9):
        raise ValueError("MNIST labels must be 0--9")
    return labels


def fetch_train_file(
    filename: str, destination: Path, *, opener=urlopen, sleeper=time.sleep
) -> None:
    """Allow only the two training resources, with bounded retry and checksum validation."""
    if filename not in TRAIN_FILES:
        raise ValueError("only official MNIST training resources are allowed")
    expected = TRAIN_FILES[filename]
    if destination.exists():
        if hashlib.md5(destination.read_bytes()).hexdigest() != expected:
            raise ValueError("cached MNIST training resource checksum mismatch")
        return
    for attempt in range(3):
        try:
            with opener(MIRROR + filename, timeout=30) as response:
                kind = response.headers.get(
                    "Content-Type", "application/octet-stream"
                ).split(";")[0]
                if kind not in {
                    "application/octet-stream",
                    "application/gzip",
                    "application/x-gzip",
                    "binary/octet-stream",
                }:
                    raise ValueError("unexpected MNIST download content type")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) > MAX_DOWNLOAD:
                    raise ValueError("oversized MNIST download")
                payload = response.read(MAX_DOWNLOAD + 1)
            if (
                len(payload) > MAX_DOWNLOAD
                or hashlib.md5(payload).hexdigest() != expected
            ):
                raise ValueError("oversized or corrupt MNIST training download")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            return
        except ValueError:
            raise
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            sleeper(2**attempt)


def split_indices(
    count: int = 60000,
    seed: int = 2026,
    train_count: int = 50000,
    development_count: int = 5000,
) -> dict[str, np.ndarray]:
    if min(train_count, development_count, count - train_count - development_count) < 1:
        raise ValueError("all three training-derived partitions must be nonempty")
    order = np.random.default_rng(seed).permutation(count)
    return {
        "train": order[:train_count],
        "development": order[train_count : train_count + development_count],
        "confirmation": order[train_count + development_count :],
    }


def prepare(root: Path) -> dict[str, object]:
    files = {name: root / "raw" / name for name in TRAIN_FILES}
    for name, path in files.items():
        fetch_train_file(name, path)
    images = parse_idx(files["train-images-idx3-ubyte.gz"].read_bytes(), images=True)
    labels = parse_idx(files["train-labels-idx1-ubyte.gz"].read_bytes(), images=False)
    partitions = split_indices()
    archive = root / "training-source.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as existing:
            if not np.array_equal(existing["images"], images) or not np.array_equal(
                existing["labels"], labels
            ):
                raise ValueError(
                    "prepared MNIST archive differs from upstream training data"
                )
    else:
        temporary = archive.with_suffix(".tmp")
        with temporary.open("wb") as output:
            np.savez_compressed(output, images=images, labels=labels)
        temporary.replace(archive)
    split_hashes = {}
    for name, indices in partitions.items():
        path = root / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                if (
                    not np.array_equal(existing["images"], images[indices])
                    or not np.array_equal(existing["labels"], labels[indices])
                    or not np.array_equal(existing["original_indices"], indices)
                ):
                    raise ValueError(
                        "prepared MNIST partition differs from fixed source/split"
                    )
        else:
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as output:
                np.savez_compressed(
                    output,
                    images=images[indices],
                    labels=labels[indices],
                    original_indices=indices,
                )
            temporary.replace(path)
        split_hashes[name] = file_hash(path)
    manifest = {
        "dataset": "MNIST official training set",
        "authors": "Yann LeCun, Corinna Cortes, Christopher J. C. Burges",
        "publisher": "https://yann.lecun.org/exdb/mnist/",
        "license": "not explicitly specified on publisher page; no raw redistribution in git",
        "mirror": MIRROR,
        "source_md5": TRAIN_FILES,
        "source_sha256": {name: file_hash(path) for name, path in files.items()},
        "archive_sha256": file_hash(archive),
        "count": len(images),
        "split_seed": 2026,
        "split_sha256": split_hashes,
        "indices": {name: values.tolist() for name, values in partitions.items()},
        "preprocessing": "uint8 28x28; pad two black pixels to 32x32; teacher [-1,1], classifier [0,1]",
        "official_test_downloaded": False,
    }
    path = root / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        legacy = {
            key: value for key, value in manifest.items() if key != "split_sha256"
        }
        if previous not in (manifest, legacy):
            raise ValueError("MNIST manifest differs from fixed data provenance")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/mnist"))
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
