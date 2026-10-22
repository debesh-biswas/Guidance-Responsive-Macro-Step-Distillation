"""Read-only artifact integrity and prompt escaping; no model/data dependencies."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

viewer = importlib.import_module(
    "experiments.E11-pixart-window-response.make_explainer"
)


class ExplainerTests(unittest.TestCase):
    def test_script_data_cannot_close_its_html_container(self) -> None:
        value = dict(prompt='</script><script>alert("x")</script> café')
        encoded = viewer.script_json(value)
        self.assertNotIn("<", encoded)
        self.assertEqual(json.loads(encoded), value)

    def test_large_noise_seeds_remain_exact_in_browser_data(self) -> None:
        value = dict(noise_seed=641599165579473480, base_seed=5161)
        decoded = json.loads(viewer.script_json(value))
        self.assertEqual(decoded["noise_seed"], "641599165579473480")
        self.assertEqual(decoded["base_seed"], 5161)

    def test_committed_unit_rejects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "output"
            metadata = Path(str(stem) + ".generated.json")
            metadata.write_text('{"valid": true}')
            pointer = Path(str(stem) + ".generated.commit.json")
            pointer.write_text(
                json.dumps(
                    {
                        ".generated.json": hashlib.sha256(
                            metadata.read_bytes()
                        ).hexdigest()
                    }
                )
            )
            self.assertTrue(viewer.committed(stem, "generated", {})["valid"])
            metadata.write_text('{"valid": false}')
            with self.assertRaises(ValueError):
                viewer.committed(stem, "generated", {})

    def test_pointer_cannot_request_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "output"
            Path(str(stem) + ".generated.commit.json").write_text(
                '{"/../../secret": "fake"}'
            )
            with self.assertRaises(ValueError):
                viewer.committed(stem, "generated", {})

    def test_protected_paths_and_invalid_count_rejected_before_reads(self) -> None:
        for path in (
            Path("/does/not/exist/confirmation/data.png"),
            Path("/does/not/exist/confirmation.jsonl"),
        ):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                viewer.source({}, path)
        for count in (0, 9):
            with self.subTest(count=count), self.assertRaises(ValueError):
                viewer.build(Path("/does/not/exist/out.html"), count)

    def test_bad_png_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "not-an-image.png"
            path.write_bytes(b"not png")
            with self.assertRaises(ValueError):
                viewer.png_url(path, {})
