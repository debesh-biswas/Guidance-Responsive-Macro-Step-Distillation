"""Relocation uses static files only; no datasets or model weights."""

from __future__ import annotations
import importlib
import tempfile
import unittest
from pathlib import Path


class RelocationTests(unittest.TestCase):
    def test_prefix_mapping_is_explicit_and_cannot_escape(self) -> None:
        m = importlib.import_module("guidance_benchmark.core.relocation")
        mapping = m.RootMapping(Path("/old/repo"), Path("/new/repo"))
        self.assertEqual(
            mapping.resolve("/old/repo/results/a.json"),
            Path("/new/repo/results/a.json"),
        )
        self.assertEqual(
            mapping.resolve("/old/repository/a"), Path("/old/repository/a")
        )
        with self.assertRaises(ValueError):
            mapping.resolve("/old/repo/../outside")

    def test_environment_and_runtime_links_repair_with_backups_and_no_source_edit(
        self,
    ) -> None:
        m = importlib.import_module("guidance_benchmark.core.relocation")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            root.mkdir()
            old = Path(tmp) / "old"
            binary = root / ".venv/bin/tool"
            binary.parent.mkdir(parents=True)
            binary.write_text(
                f"#!{old}/.venv/bin/python\n# unrelated {old}-other/path\npass\n"
            )
            binary.chmod(0o755)
            activate = binary.parent / "activate"
            activate.write_text(f"VIRTUAL_ENV={old}/.venv\n")
            pth = root / ".venv/lib/python3.12/site-packages/local.pth"
            pth.parent.mkdir(parents=True)
            pth.write_text(str(old / "src") + "\n")
            data = root / "data"
            data.mkdir()
            wt = root / ".worktrees/frozen"
            wt.mkdir(parents=True)
            (wt / "data").symlink_to(old / "data")
            scientific = root / "results/report.json"
            scientific.parent.mkdir()
            scientific.write_text('{"path":"' + str(old) + '"}')
            before = scientific.read_bytes()
            plan = m.plan_repairs(root, old)
            self.assertEqual(len(plan), 4)
            m.apply_repairs(root, plan, root / "results/backup")
            self.assertIn(str(root), binary.read_text())
            self.assertIn(str(old) + "-other/path", binary.read_text())
            self.assertEqual(binary.stat().st_mode & 0o777, 0o755)
            self.assertEqual((wt / "data").resolve(), data)
            self.assertEqual(scientific.read_bytes(), before)
            self.assertEqual(m.plan_repairs(root, old), [])
            self.assertTrue((root / "results/backup/files/.venv/bin/tool").is_file())

    def test_repair_rejects_changed_plan_and_verifier_preserves_original_metadata(
        self,
    ) -> None:
        m = importlib.import_module("guidance_benchmark.core.relocation")
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            root.mkdir()
            old = Path(tmp) / "old"
            p = root / ".venv/bin/activate"
            p.parent.mkdir(parents=True)
            p.write_text(str(old))
            plan = m.plan_repairs(root, old)
            p.write_text("changed")
            with self.assertRaises(ValueError):
                m.apply_repairs(root, plan, root / "backup")
            artifact = root / "result.json"
            artifact.write_text("{}")
            expected = hashlib.sha256(artifact.read_bytes()).hexdigest()
            check = m.verify_reference(
                str(old / "result.json"), expected, [m.RootMapping(old, root)]
            )
            self.assertEqual(check["status"], "verified")
            artifact.write_text("changed")
            self.assertEqual(
                m.verify_reference(
                    str(old / "result.json"), expected, [m.RootMapping(old, root)]
                )["status"],
                "hash_mismatch",
            )
            forbidden = root / "test.npz"
            forbidden.write_bytes(b"do not read")
            self.assertEqual(
                m.verify_reference(
                    str(old / "test.npz"), "unused", [m.RootMapping(old, root)]
                )["status"],
                "protected_archive_not_read",
            )

    def test_only_large_tensor_files_skip_hashing_not_gallery_archives(self) -> None:
        import hashlib

        m = importlib.import_module("guidance_benchmark.core.relocation")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for suffix in (".zip", ".pt"):
                p = base / ("output" + suffix)
                p.write_bytes(b"abcdef")
            sha = hashlib.sha256(b"abcdef").hexdigest()
            self.assertEqual(
                m.verify_reference(str(base / "output.zip"), sha, [], max_hash_bytes=4)[
                    "status"
                ],
                "verified",
            )
            self.assertEqual(
                m.verify_reference(str(base / "output.pt"), sha, [], max_hash_bytes=4)[
                    "status"
                ],
                "readable_large_unhashed",
            )

    def test_multiple_repair_batches_preserve_all_previous_link_preimages(self) -> None:
        import json

        m = importlib.import_module("guidance_benchmark.core.relocation")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            old = Path(tmp) / "old"
            for name in ("a", "b"):
                directory = root / ".worktrees" / name
                directory.mkdir(parents=True)
                (directory / "data").symlink_to(old / "data")
            changes = m.plan_repairs(root, old)
            backup = root / "backups"
            self.assertEqual(len(changes), 2)
            m.apply_repairs(root, changes[:1], backup)
            m.apply_repairs(root, changes[1:], backup)
            history = json.loads((backup / "repairs.json").read_text())
            self.assertEqual(len(history), 2)
            self.assertEqual({h["path"] for h in history}, {c["path"] for c in changes})
            self.assertTrue(all(h["before"] == str(old / "data") for h in history))
