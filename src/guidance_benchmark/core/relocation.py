"""Explicit root mapping and reversible repair of generated runtime plumbing.

Original scientific records are never rewritten. No model/tensor payload loader
is used here; reference checks operate on file metadata and streaming SHA256.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RootMapping:
    old: Path
    new: Path

    def __post_init__(self) -> None:
        if (
            not self.old.is_absolute()
            or not self.new.is_absolute()
            or ".." in self.old.parts + self.new.parts
        ):
            raise ValueError("root mappings require absolute traversal-free paths")

    def resolve(self, name: str) -> Path:
        path = Path(name)
        if ".." in path.parts:
            raise ValueError("path traversal is not a relocation")
        try:
            return self.new / path.relative_to(self.old)
        except ValueError:
            return path


def resolve_reference(name: str, mappings: list[RootMapping]) -> Path:
    """Apply at most one explicit mapping, with specific roots first."""
    for mapping in sorted(mappings, key=lambda m: len(m.old.parts), reverse=True):
        value = mapping.resolve(name)
        if value != Path(name):
            return value
    return Path(name)


def verify_reference(
    name: str,
    expected: str | None,
    mappings: list[RootMapping],
    max_hash_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    path = resolve_reference(name, mappings)
    result: dict[str, Any] = dict(original=name, resolved=str(path))
    if path.suffix.lower() in (".npz", ".pt", ".pth", ".bin", ".safetensors") and (
        "test" in path.stem.lower()
        or any("confirmation" in p.lower() for p in path.parts)
    ):
        return dict(result, status="protected_archive_not_read")
    try:
        info = path.stat()
        if not path.is_file():
            return dict(result, status="not_file")
        result["bytes"] = info.st_size
        if not os.access(path, os.R_OK):
            return dict(result, status="unreadable")
        if info.st_size > max_hash_bytes and path.suffix.lower() in (
            ".pt",
            ".pth",
            ".safetensors",
            ".bin",
        ):
            return dict(result, status="readable_large_unhashed")
        if expected is None:
            return dict(result, status="readable_unhashed")
        actual = sha256(path)
        return dict(
            result,
            actual_sha256=actual,
            status="verified" if actual == expected else "hash_mismatch",
        )
    except OSError as exc:
        return dict(result, status=type(exc).__name__)


def plan_repairs(root: Path, old: Path) -> list[dict[str, Any]]:
    root = root.resolve()
    mapping = RootMapping(old, root)
    candidates = []
    for environment in (".venv", ".venv-t2i"):
        candidates.extend((root / environment / "bin").glob("*"))
        for package in (root / environment / "lib").glob("python*/site-packages"):
            candidates.extend(package.glob("*.pth"))
            candidates.extend(package.glob("__editable__*finder.py"))
    changes = []
    for path in sorted(set(candidates)):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            continue
        try:
            before = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if "\x00" in before or str(old) not in before:
            continue
        after = re.sub(
            re.escape(str(old)) + r"(?=/|$|[\s'\"])", lambda match: str(root), before
        )
        if after == before:
            continue
        changes.append(
            dict(
                path=str(path.relative_to(root)),
                kind="text",
                before_sha256=sha256(path),
                after=after,
                mode=path.stat().st_mode & 0o777,
            )
        )
    for checkout in sorted((root / ".worktrees").glob("*")):
        if not checkout.is_dir():
            continue
        for path in sorted(checkout.iterdir()):
            if not path.is_symlink():
                continue
            target = os.readlink(path)
            after = mapping.resolve(target)
            if str(after) != target:
                changes.append(
                    dict(
                        path=str(path.relative_to(root)),
                        kind="symlink",
                        before=target,
                        after=str(after),
                    )
                )
    return changes


def atomic_bytes(path: Path, value: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".relocation-", delete=False
    ) as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.chmod(mode)
    temporary.replace(path)


def apply_repairs(root: Path, changes: list[dict[str, Any]], backup: Path) -> None:
    """Reject stale plans before mutations; keep every preimage and link target."""
    root = root.resolve()
    for change in changes:
        relative = Path(change["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("repair outside repository")
        path = root / relative
        if not path.parent.resolve().is_relative_to(root):
            raise ValueError("repair parent outside repository")
        if change["kind"] == "text":
            if path.is_symlink() or sha256(path) != change["before_sha256"]:
                raise ValueError("repair source changed: " + str(relative))
        elif change["kind"] == "symlink":
            if not path.is_symlink() or os.readlink(path) != change["before"]:
                raise ValueError("repair link changed: " + str(relative))
        else:
            raise ValueError("unknown repair kind")
    backup.mkdir(parents=True, exist_ok=True)
    ledger = backup / "repairs.json"
    entries = json.loads(ledger.read_text()) if ledger.exists() else []
    if not isinstance(entries, list) or any(
        not isinstance(e, dict) or not isinstance(e.get("path"), str) for e in entries
    ):
        raise ValueError("invalid existing repair history")
    for change in changes:
        path = root / change["path"]
        if change["kind"] == "text":
            saved = backup / "files" / change["path"]
            if saved.exists() and sha256(saved) != change["before_sha256"]:
                raise ValueError("backup already contains different preimage")
            if not saved.exists():
                atomic_bytes(saved, path.read_bytes(), change["mode"])
        entries.append(
            {k: v for k, v in change.items() if k != "after"}
            | dict(
                after=change["after"]
                if change["kind"] == "symlink"
                else "backed-up text repair"
            )
        )
        atomic_bytes(
            backup / "repairs.json", (json.dumps(entries, indent=2) + "\n").encode()
        )
        if change["kind"] == "text":
            atomic_bytes(path, change["after"].encode(), change["mode"])
        else:
            temporary = path.with_name(path.name + ".relocation-new")
            if temporary.exists() or temporary.is_symlink():
                raise ValueError("unexpected temporary symlink")
            temporary.symlink_to(change["after"], target_is_directory=True)
            temporary.replace(path)
