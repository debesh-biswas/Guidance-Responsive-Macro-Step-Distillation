"""Saved-image comparison provenance and HTML escaping fixtures; no models."""

from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path


class RowComparisonTests(unittest.TestCase):
    def test_pairing_rejects_prompt_box_and_noise_changes(self) -> None:
        from guidance_benchmark.pixart.row_comparison import validate_pairing

        row = dict(prompt="A bird", image_id=7, box_xyxy_512=[0, 0, 256, 256])
        records = {
            name: dict(
                row=row,
                conditioning_row=row,
                initial_noise_sha256="a" * 64,
                noise_seed=29,
            )
            for name in (
                "original",
                "original_guided",
                "tdm_scalar",
                "tdm_learned",
                "gad_box_nudge",
            )
        }
        validate_pairing(row, records)
        records["gad_box_nudge"] = dict(
            records["gad_box_nudge"], initial_noise_sha256="b" * 64
        )
        with self.assertRaisesRegex(ValueError, "noise"):
            validate_pairing(row, records)
        records["gad_box_nudge"] = dict(
            records["original"], row=dict(row, prompt="Changed")
        )
        with self.assertRaisesRegex(ValueError, "row"):
            validate_pairing(row, records)

    def test_source_hashes_detect_tampering_and_no_original_overwrite(self) -> None:
        from guidance_benchmark.pixart.row_comparison import Sources, validate_output

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "source.json"
            p.write_text("{}")
            inputs = Sources()
            inputs.json(p)
            p.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "changed"):
                inputs.verify()
            with self.assertRaises(ValueError):
                validate_output(root / "source" / "index.html", root / "source")
            validate_output(root / "separate" / "index.html", root / "source")

    def test_embedded_data_cannot_end_script_and_mapping_has_no_fake_gad_arm(
        self,
    ) -> None:
        from guidance_benchmark.pixart.row_comparison import render_html, DISPLAY

        text = render_html(
            dict(prompt="</script><script>alert(1)</script>"),
            '<script id="data" type="application/json">__DATA_JSON__</script>',
        )
        self.assertEqual(text.count("</script>"), 1)
        encoded = text.split(">", 1)[1].rsplit("<", 1)[0]
        self.assertEqual(
            json.loads(encoded)["prompt"], "</script><script>alert(1)</script>"
        )
        self.assertEqual(DISPLAY["gad_output"], ("student", "gad_box_nudge"))
        self.assertNotIn("gad_scalar", DISPLAY)
        self.assertEqual(DISPLAY["ours_output"], ("student", "tdm_learned"))

    def test_saved_unit_requires_complete_commits_and_method_identity(self) -> None:
        from guidance_benchmark.pixart.row_comparison import Sources, saved_unit, sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "student/units/29/7"
            base.mkdir(parents=True)
            method = "tdm_learned"

            def write(suffix: str, value: object) -> None:
                (base / (method + suffix)).write_text(json.dumps(value))

            output = root / "out/index.html"
            write(".generated.commit.json", {".png": "a" * 64})
            with self.assertRaisesRegex(ValueError, "payload"):
                saved_unit(Sources(), root, "student", 29, 7, method, output)
            payloads = (
                (".png", "fixture"),
                (".latent.npz", "fixture"),
                (".generated.json", {"method": "tdm_scalar", "valid": True}),
                (".features.npz", "fixture"),
                (".scored.json", {}),
            )
            for suffix, value in payloads:
                write(suffix, value)
            generated = {
                suffix: sha(base / (method + suffix))
                for suffix in (".png", ".latent.npz", ".generated.json")
            }
            write(".generated.commit.json", generated)
            scored = {
                suffix: sha(base / (method + suffix))
                for suffix in (
                    ".generated.commit.json",
                    ".features.npz",
                    ".scored.json",
                )
            }
            write(".scored.commit.json", scored)
            with self.assertRaisesRegex(ValueError, "method identity"):
                saved_unit(Sources(), root, "student", 29, 7, method, output)
