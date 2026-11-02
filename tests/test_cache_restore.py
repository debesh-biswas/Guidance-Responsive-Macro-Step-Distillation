"""Static small-file cache restoration tests; no network or model libraries."""

from __future__ import annotations
import hashlib
import importlib
import tempfile
import unittest
from pathlib import Path


class CacheRestoreTests(unittest.TestCase):
    def test_restore_resume_hash_validation_and_plan_mismatch(self) -> None:
        m = importlib.import_module("guidance_benchmark.core.cache_restore")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            output = root / "progress.json"
            body = b"original fixture"
            item = dict(
                name="config.json",
                bytes=len(body),
                sha256=hashlib.sha256(body).hexdigest(),
                git_blob_sha1=None,
            )
            model = dict(
                role="fixture", repo="owner/model", revision="a" * 40, files=[item]
            )
            plan = dict(models=[model])
            calls = []

            def fetch(model: dict, item: dict, cache: Path) -> Path:
                calls.append(1)
                p = m.snapshot_file(cache, model, item)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(body)
                return p

            result = m.restore(plan, cache, output, fetch)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(calls), 1)
            m.restore(plan, cache, output, fetch)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(ValueError):
                m.restore(dict(plan, changed=True), cache, output, fetch)
            path = m.snapshot_file(cache, model, item)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                m.restore(plan, cache, output, fetch)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_git_object_verification_and_unsafe_paths(self) -> None:
        m = importlib.import_module("guidance_benchmark.core.cache_restore")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "config.json"
            body = b"{}"
            p.write_bytes(body)
            git = hashlib.sha1(b"blob 2\0" + body).hexdigest()
            result = m.verify_file(p, dict(bytes=2, sha256=None, git_blob_sha1=git))
            self.assertEqual(result["sha256"], hashlib.sha256(body).hexdigest())
            with self.assertRaises(ValueError):
                m.verify_file(p, dict(bytes=2, sha256=None, git_blob_sha1="0" * 40))
            with self.assertRaises(ValueError):
                m.snapshot_file(
                    root,
                    dict(repo="owner/model", revision="a" * 40),
                    dict(name="../outside"),
                )

    def test_network_failure_preserves_per_file_progress(self) -> None:
        m = importlib.import_module("guidance_benchmark.core.cache_restore")
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = b"{}"
            item = dict(
                name="config.json",
                bytes=2,
                sha256=hashlib.sha256(body).hexdigest(),
                git_blob_sha1=None,
            )
            model = dict(
                role="fixture",
                repo="owner/model",
                revision="a" * 40,
                files=[item, dict(item, name="other.json")],
            )
            plan = dict(models=[model])
            calls = []

            def fetch(model: dict, item: dict, cache: Path) -> Path:
                calls.append(item["name"])
                if item["name"] == "other.json":
                    raise OSError("injected offline")
                p = m.snapshot_file(cache, model, item)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(body)
                return p

            with self.assertRaises(OSError):
                m.restore(plan, root / "cache", root / "progress.json", fetch)
            saved = json.loads((root / "progress.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(len(saved["verified"]), 1)
            self.assertEqual(saved["error"]["type"], "OSError")

    def test_inception_download_is_streamed_atomic_and_hash_verified(self) -> None:
        m = importlib.import_module("guidance_benchmark.core.cache_restore")
        import io
        from email.message import Message

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = b"frozen weights"
            metadata = dict(
                relative="e10/weights.pth",
                url="https://fixture.invalid/weights",
                max_bytes=100,
                sha256=hashlib.sha256(body).hexdigest(),
            )

            def opener(*args: object, **kwargs: object) -> io.BytesIO:
                response = io.BytesIO(body)
                response.headers = Message()
                response.headers["Content-Type"] = "application/octet-stream"
                return response

            path = m.fetch_inception(root, metadata, opener=opener)
            self.assertEqual(path.read_bytes(), body)
            self.assertFalse(path.with_suffix(".pth.part").exists())
            bad = dict(metadata, relative="e10/bad.pth", sha256="0" * 64)
            with self.assertRaises(ValueError):
                m.fetch_inception(root, bad, opener=opener)
            self.assertTrue((root / "e10/bad.pth.part").is_file())
