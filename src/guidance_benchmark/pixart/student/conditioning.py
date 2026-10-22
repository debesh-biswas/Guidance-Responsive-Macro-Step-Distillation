"""Single-writer, transactionally published T5 rows with bounded read memory."""

from __future__ import annotations
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from guidance_benchmark.pixart.runtime import CachedEncoder


class ConditioningStore:
    def __init__(
        self,
        path: Path,
        fingerprint: dict[str, Any],
        shape: tuple[int, int] = (120, 4096),
        readonly: bool = False,
    ) -> None:
        self.readonly, self.shape = readonly, shape
        if readonly:
            self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path)
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)"
            )
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS embeddings(key TEXT PRIMARY KEY,value BLOB NOT NULL,sha256 TEXT NOT NULL)"
            )
        self.db.execute("PRAGMA cache_size=-16384")
        expected = json.dumps(
            dict(fingerprint=fingerprint, shape=list(shape), dtype="float16"),
            sort_keys=True,
        )
        row = self.db.execute(
            "SELECT value FROM metadata WHERE key='fingerprint'"
        ).fetchone()
        if row is None and not readonly:
            self.db.execute(
                "INSERT INTO metadata VALUES (?,?)", ("fingerprint", expected)
            )
            self.db.commit()
        elif row is None or row[0] != expected:
            self.db.close()
            raise ValueError("conditioning fingerprint mismatch")

    def __enter__(self) -> ConditioningStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.db.close()

    def contains(self, key: str) -> bool:
        return (
            self.db.execute("SELECT 1 FROM embeddings WHERE key=?", (key,)).fetchone()
            is not None
        )

    def put(self, key: str, value: np.ndarray) -> None:
        if self.readonly:
            raise ValueError("read-only conditioning store")
        if (
            value.shape != self.shape
            or value.dtype != np.float16
            or not np.isfinite(value).all()
        ):
            raise ValueError("finite registered FP16 embedding required")
        blob = np.ascontiguousarray(value).tobytes()
        sha = hashlib.sha256(blob).hexdigest()
        prior = self.db.execute(
            "SELECT sha256 FROM embeddings WHERE key=?", (key,)
        ).fetchone()
        if prior and prior[0] != sha:
            raise ValueError("refuse to change committed conditioning")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO embeddings VALUES (?,?,?)", (key, blob, sha)
            )

    def get(self, key: str) -> np.ndarray:
        row = self.db.execute(
            "SELECT value,sha256 FROM embeddings WHERE key=?", (key,)
        ).fetchone()
        if row is None or hashlib.sha256(row[0]).hexdigest() != row[1]:
            raise ValueError("missing/corrupt conditioning row")
        value = np.frombuffer(row[0], dtype=np.float16)
        if value.size != int(np.prod(self.shape)):
            raise ValueError("conditioning shape mismatch")
        return value.reshape(self.shape).copy()

    def root_hash(self) -> tuple[int, str]:
        sha = hashlib.sha256()
        count = 0
        for key, digest in self.db.execute(
            "SELECT key,sha256 FROM embeddings ORDER BY key"
        ):
            sha.update((key + ":" + digest + "\n").encode())
            count += 1
        return count, sha.hexdigest()

    def mark_complete(self, count: int) -> None:
        if self.readonly:
            raise ValueError("read-only conditioning store")
        actual, root = self.root_hash()
        if count != actual or not count:
            raise ValueError("invalid conditioning completion count")
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO metadata VALUES (?,?)",
                ("complete", json.dumps(dict(count=count, root=root))),
            )

    def require_complete(self) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT value FROM metadata WHERE key='complete'"
        ).fetchone()
        if not row:
            raise ValueError("conditioning incomplete")
        value = json.loads(row[0])
        count, root = self.root_hash()
        if value != dict(count=count, root=root):
            raise ValueError("conditioning completion integrity mismatch")
        return value


class DiskEncoder(nn.Module):
    """Load at most one minibatch; never retain a full-caption embedding dictionary."""

    def __init__(self, store: ConditioningStore) -> None:
        super().__init__()
        self.store = store
        self.device = torch.device("cpu")

    def to(self, device: Any, *args: Any, **kwargs: Any) -> DiskEncoder:
        self.device = torch.device(device)
        return self

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor]:
        rows = [
            torch.from_numpy(self.store.get(CachedEncoder.key(ids, mask)))
            for ids, mask in zip(input_ids, attention_mask)
        ]
        return (torch.stack(rows).to(self.device),)
