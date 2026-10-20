from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from guidance_benchmark.pixart.layout.assets import label_map
from guidance_benchmark.pixart.layout.protocol import (
    LABELS,
    token_indices,
    validate_row,
)
from guidance_benchmark.pixart.layout.run import formal


class BoundaryTests(unittest.TestCase):
    def test_category_label_mapping_exact_and_rejection(self) -> None:
        rows = json.loads(LABELS.read_text())["rows"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "id2label": {
                    str(r["detector_label_id"]): r["detector_name"] for r in rows
                }
            }
            path = root / "config.json"
            path.write_text(json.dumps(config))
            expected = json.loads(LABELS.read_text())["detector_config_sha256"]
            with patch(
                "guidance_benchmark.pixart.layout.assets.digest", return_value=expected
            ):
                mapping = label_map(root)
                self.assertEqual(len(mapping), 80)
                self.assertEqual(mapping[4], 3)
                self.assertEqual(mapping[70], 61)
                config["id2label"]["0"] = "wrong"
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    label_map(root)
            with self.assertRaises(ValueError):
                label_map(root)

    def test_unicode_offsets_and_invalid_rows(self) -> None:
        self.assertEqual(
            token_indices(
                "İ a cat", "cat", [(0, 1), (2, 3), (4, 7)], [0, 0, 0], True, False
            ),
            (2,),
        )
        row = dict(
            image_id=1,
            caption_id=2,
            category_id=17,
            category="cat",
            prompt="A cat.",
            box_xyxy_512=[0, 0, 256, 256],
        )
        validate_row(row)
        for field, value in [
            ("image_id", True),
            ("category_id", 999),
            ("box_xyxy_512", [0, 0, 600, 600]),
            ("prompt", "A dog."),
        ]:
            with self.assertRaises(ValueError):
                validate_row(dict(row, **{field: value}))

    def test_formal_job_and_confirmation_fences(self) -> None:
        args = argparse.Namespace(action="run", root=Path("/never"))
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(PermissionError):
                formal(args)
        args.action = "confirm"
        args.approval_ref = ""
        args.selection_sha256 = ""
        with patch.dict("os.environ", {"JOB_ID": "fixture"}, clear=True):
            with self.assertRaises(PermissionError):
                formal(args)

    def test_run_root_lease_prevents_overlapping_writers(self) -> None:
        import fcntl

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(action="run", root=root)
            with (
                patch.dict("os.environ", {"JOB_ID": "fixture"}, clear=True),
                patch("guidance_benchmark.pixart.layout.run._formal") as backend,
            ):
                with (root / "runner.lock").open("a") as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaisesRegex(ValueError, "another process"):
                        formal(args)
                    backend.assert_not_called()
                formal(args)
                backend.assert_called_once_with(args)
