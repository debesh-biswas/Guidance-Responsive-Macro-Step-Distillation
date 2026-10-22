from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np


class ConditioningTests(unittest.TestCase):
    def test_atomic_cache_resume_integrity_and_readonly(self) -> None:
        m = importlib.import_module("guidance_benchmark.pixart.student.conditioning")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            fp = dict(unit="fixture")
            with m.ConditioningStore(path, fp, shape=(2, 3)) as store:
                with self.assertRaises(ValueError):
                    store.require_complete()
                store.put("one", np.ones((2, 3), dtype=np.float16))
                with self.assertRaises(ValueError):
                    store.put("two", np.ones((3, 2), dtype=np.float16))
            with self.assertRaises(ValueError):
                m.ConditioningStore(path, dict(unit="wrong"), shape=(2, 3))
            with m.ConditioningStore(path, fp, shape=(2, 3)) as store:
                np.testing.assert_array_equal(store.get("one"), np.ones((2, 3)))
                store.mark_complete(1)
                store.require_complete()
            with m.ConditioningStore(path, fp, shape=(2, 3), readonly=True) as store:
                store.require_complete()
                with self.assertRaises(ValueError):
                    store.put("two", np.ones((2, 3), dtype=np.float16))
            import sqlite3

            with sqlite3.connect(path) as db:
                db.execute(
                    "UPDATE embeddings SET value=? WHERE key='one'", (bytes(12),)
                )
            with m.ConditioningStore(path, fp, shape=(2, 3), readonly=True) as store:
                with self.assertRaises(ValueError):
                    store.get("one")
