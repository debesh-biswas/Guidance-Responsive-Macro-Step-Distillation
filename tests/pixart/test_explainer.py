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

    def test_narrative_has_ordered_method_to_state_flow(self) -> None:
        template = (viewer.UNIT / "explainer.html").read_text()
        ids = [
            'id="method"',
            'id="comparison"',
            'id="teacher"',
            'id="students"',
            'id="nudges"',
            'id="state"',
        ]
        offsets = [template.index(value) for value in ids]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn("Not implemented", template)
        self.assertNotIn('role="tab"', template)

    def test_fresh_demo_pending_keeps_exact_inputs_and_no_substitute_image(
        self,
    ) -> None:
        from unittest.mock import patch

        row = dict(prompt="Old caption", category="sandwich", image_id=1)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(viewer, "E12", Path(tmp)),
            patch.object(viewer, "development_rows", return_value=[row]),
        ):
            demo = viewer.e12_examples(3, {})[0]
            self.assertEqual(
                demo["prompted"], "A sandwich on the left, leaving room for text."
            )
            self.assertEqual(demo["neutral"], "A photo of a sandwich.")
            self.assertTrue(all(not o["available"] for o in demo["outputs"].values()))
            self.assertEqual(demo["traces"], [])

    def test_saved_trace_maps_are_derived_without_models_and_hash_checked(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.nudges.npz"
            np.savez(
                path,
                **{
                    f"delta_{t}": np.ones((1, 4, 64, 64), np.float32) * i
                    for i, t in enumerate((674, 629, 584, 539, 494))
                },
            )
            output = dict(
                metadata=dict(trace=dict(path=str(path), sha256=viewer.sha(path)))
            )
            images = viewer.trace_views(output, {})
            self.assertEqual([v["time"] for v in images], [674, 629, 584, 539, 494])
            self.assertEqual(images[-1]["applied_rms"], 4)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                viewer.trace_views(output, {})

    def test_card_nudge_descriptions_distinguish_actual_policy_and_response(
        self,
    ) -> None:
        row = dict(category="cat")
        meta = dict(interventions=[dict(time=t) for t in (674, 629, 584, 539, 494)])
        self.assertIn("No box nudge", viewer.nudge_caption("unguided", row, meta))
        guided = viewer.nudge_caption("oracle", row, meta)
        self.assertIn("cat", guided)
        self.assertIn("674, 629, 584, 539, 494", guided)
        self.assertIn("red rectangle", guided)
        learned = viewer.nudge_caption("learned", row, dict(pair_collection=meta))
        self.assertIn("endpoint correction", learned)
        for method in ("identity", "scalar"):
            self.assertIn("endpoint", viewer.nudge_caption(method, row, meta))
        self.assertIn("not five", learned)

    def test_completed_gallery_is_visible_and_every_card_has_nudge_label(self) -> None:
        page = (viewer.UNIT / "explainer.html").read_text()
        self.assertIn('id="completed-gallery"', page)
        self.assertIn('id="extra-gallery"', page)
        self.assertIn("'Nudge'", page)
        self.assertNotIn("function existing(i)", page)

    def test_architectures_and_presentation_controls_preserve_read_all(self) -> None:
        page = (viewer.UNIT / "explainer.html").read_text()
        for text in (
            'id="architectures"',
            "Teacher architecture",
            "Student architecture",
            "T5 text encoder",
            "PixArt transformer",
            "VAE decoder",
            'id="slide-next"',
            'id="slide-prev"',
            'id="read-all"',
            "ArrowRight",
        ):
            self.assertIn(text, page)
        self.assertIn("No inference CFG", page)

    def test_cat_scene_nudge_uses_the_registered_target_category(self) -> None:
        note = viewer.nudge_caption(
            "oracle",
            dict(category="carrot", prompt="A cat with a carrot."),
            dict(interventions=[dict(time=674)]),
        )
        self.assertIn("carrot-token", note)
        self.assertNotIn("cat-token", note)

    def test_discussion_rejects_unrecorded_scores_and_wrong_target_rectangle(
        self,
    ) -> None:
        from unittest.mock import patch

        row = dict(
            image_id=64495,
            category="parking meter",
            prompt="A parking meter next to a parking lot",
            box_xyxy_512=[10, 20, 90, 100],
        )
        for wrong_box in (False, True):
            metadata_row = dict(row, box_xyxy_512=[0, 0, 1, 1]) if wrong_box else row
            saved = dict(
                available=True,
                score=dict(valid=True, csr=1 if wrong_box else None),
                metadata=dict(pair_collection=dict(row=metadata_row)),
            )
            with (
                self.subTest(wrong_box=wrong_box),
                patch.object(viewer, "development_rows", return_value=[row]),
                patch.object(viewer, "saved", return_value=saved),
            ):
                with self.assertRaises(ValueError):
                    viewer.discussion_examples({})
