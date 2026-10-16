import json
import unittest
from dataclasses import asdict
import numpy as np
from guidance_benchmark.disk.headroom import (
    Arm,
    boundary_index,
    centroid_bias,
    classify_outcome,
    distance_closed,
    finite_or_none,
    select_arm,
    work_per_sample,
)
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from guidance_benchmark.disk.headroom import render_e4_summary_markdown, run_headroom
from tests.disk.test_control import tiny_teacher
from guidance_benchmark.cli import main


def candidate(
    arm: Arm, csr: float, validity: float, backward: int = 0, forward: int = 51
):
    return {
        "arm_id": arm.arm_id,
        "arm": asdict(arm),
        "group": arm.group,
        "work_per_sample": {"forward": forward, "backward": backward},
        "metrics": {
            "constraint_satisfaction_rate": {"mean": csr, "std": 0.0},
            "valid_image_rate": {"mean": validity, "std": 0.0},
        },
    }


class ArmTests(unittest.TestCase):
    def test_ids_groups_and_work(self):
        guidance = Arm("guidance", window="short", total_strength=100.0)
        slide = Arm("slide", slide_time=0.3, slide_fraction=0.75)
        self.assertEqual(guidance.arm_id, "guidance-short-s100")
        self.assertEqual(slide.arm_id, "slide-t0p3-f0p75")
        self.assertEqual((guidance.group, slide.group), ("short", "slide"))
        self.assertEqual(
            work_per_sample(guidance, 50, 4), {"forward": 55, "backward": 5}
        )
        self.assertEqual(work_per_sample(slide, 50, 4), {"forward": 51, "backward": 0})
        self.assertEqual(
            work_per_sample(Arm("unguided"), 50, 4), {"forward": 54, "backward": 0}
        )

    def test_boundary_index_requires_interior_alignment(self):
        self.assertEqual(boundary_index(0.3, 50), 15)
        for bad in (0.31, 0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "interior sampling boundary"):
                boundary_index(bad, 50)


class SelectionTests(unittest.TestCase):
    def test_validity_floor_is_inclusive_and_ties_prefer_less_work(self):
        cheap = Arm("guidance", window="single", total_strength=200.0)
        costly = Arm("guidance", window="single", total_strength=100.0)
        below = Arm("guidance", window="single", total_strength=400.0)
        selected, annotated = select_arm(
            [
                candidate(costly, 0.6, 0.90, backward=5),
                candidate(cheap, 0.6, 0.90, backward=1),
                candidate(below, 0.9, 0.8999),
            ]
        )
        self.assertEqual(selected["arm_id"], cheap.arm_id)
        self.assertFalse(
            next(a for a in annotated if a["arm_id"] == below.arm_id)["eligible"]
        )

    def test_strength_then_time_break_remaining_ties(self):
        late = Arm("slide", slide_time=0.5, slide_fraction=0.5)
        early = Arm("slide", slide_time=0.1, slide_fraction=0.5)
        selected, _ = select_arm(
            [candidate(late, 0.3, 0.95), candidate(early, 0.3, 0.95)]
        )
        self.assertEqual(selected["arm_id"], early.arm_id)

    def test_nonfinite_or_empty_selects_nothing(self):
        arm = Arm("slide", slide_time=0.3, slide_fraction=1.0)
        self.assertIsNone(select_arm([candidate(arm, float("nan"), 0.95)])[0])
        self.assertIsNone(select_arm([])[0])


class DiagnosticTests(unittest.TestCase):
    def test_distance_closed_uses_jointly_valid_pairs(self):
        ids = np.array(["a", "b", "c"])
        unguided = {
            "sample_ids": ids,
            "valid": np.array([1, 1, 0], bool),
            "position_error": np.array([0.2, 0.4, np.nan]),
        }
        arm = {
            "sample_ids": ids,
            "valid": np.array([1, 1, 1], bool),
            "position_error": np.array([0.1, 0.1, 0.0]),
        }
        result = distance_closed([arm], [unguided])
        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["fraction"], 1 - 0.2 / 0.6)
        with self.assertRaisesRegex(ValueError, "different sample IDs"):
            distance_closed(
                [arm | {"sample_ids": np.array(["x", "b", "c"])}], [unguided]
            )

    def test_centroid_bias_recovers_shrinkage_slope(self):
        final = np.array([[0.3, 0.7], [0.6, 0.4], [0.7, 0.6], [0.4, 0.3]])
        probe = 0.5 + 0.5 * (final - 0.5)
        unit = {
            "valid": np.ones(4, bool),
            "center": final,
            "probe_centroids": probe[:, None, :],
        }
        (row,) = centroid_bias([unit], (0.3,))
        self.assertAlmostEqual(row["slope"], 0.5)
        self.assertEqual(row["count"], 4)

    def test_nonfinite_summary_values_become_null(self):
        cleaned = finite_or_none(
            {"a": float("inf"), "b": [1.0, float("nan")], "c": "x", "d": 2}
        )
        self.assertEqual(cleaned, {"a": None, "b": [1.0, None], "c": "x", "d": 2})
        json.dumps(cleaned, allow_nan=False)


class OutcomeTests(unittest.TestCase):
    def _arms(self, *items):
        return {c["arm_id"]: c for c in items}

    def test_exact_bar_passes_and_slide_counts_as_hidden(self):
        slide = Arm("slide", slide_time=0.2, slide_fraction=1.0)
        result = classify_outcome(self._arms(candidate(slide, 0.50, 0.90)))
        self.assertEqual(result["outcome"], "hidden_intervention_viable")
        self.assertTrue(result["slide_viable"])

    def test_smallest_hidden_window_and_full_only(self):
        single = Arm("guidance", window="single", total_strength=100.0)
        long = Arm("guidance", window="long", total_strength=800.0)
        full = Arm("guidance", window="all", total_strength=800.0)
        both = classify_outcome(
            self._arms(
                candidate(long, 0.6, 0.95),
                candidate(single, 0.55, 0.92),
                candidate(full, 0.9, 0.95),
            )
        )
        self.assertEqual(both["smallest_hidden_window"], "single")
        only_full = classify_outcome(
            self._arms(candidate(single, 0.07, 0.97), candidate(full, 0.9, 0.95))
        )
        self.assertEqual(only_full["outcome"], "full_guidance_only")
        nothing = classify_outcome(self._arms(candidate(full, 0.49, 0.99)))
        self.assertEqual(nothing["outcome"], "no_useful_control")


def arguments(root: Path, fixture: dict[str, Path]) -> dict[str, object]:
    return {
        "teacher_checkpoint": fixture["checkpoint"],
        "teacher_report": fixture["teacher_report"],
        "development_targets": fixture["data"] / "validation_targets.npz",
        "confirmation_targets": root / "confirmation.npz",
        "results_dir": root / "results",
        "report_path": root / "report.json",
        "figure_path": root / "figure.png",
        "summary_path": root / "summary.md",
        "spec_path": fixture["spec"],
        "run_context": {"git_commit": "test", "git_dirty": False},
        "device": torch.device("cpu"),
        "windows": ("single", "all"),
        "total_strengths": (1.0,),
        "slide_times": (0.3,),
        "slide_fractions": (1.0,),
        "development_count": 2,
        "development_seeds": (3,),
        "confirmation_count": 2,
        "confirmation_target_seed": 8808,
        "confirmation_seeds": (5,),
        "steps": 50,
        "batch_size": 2,
        "reference_strength": 1.0,
    }


class RunTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.fixture = tiny_teacher(self.root)
        self.arguments = arguments(self.root, self.fixture)

    def tearDown(self):
        self._directory.cleanup()

    def test_no_eligible_arm_stops_before_confirmation(self):
        def reject(*args, **kwargs):
            raise AssertionError("confirmation must remain untouched")

        report = run_headroom(
            **self.arguments, minimum_validity=1.01, target_generator=reject
        )
        self.assertEqual(report["status"], "development_no_eligible_arm")
        self.assertFalse((self.root / "confirmation.npz").exists())
        self.assertTrue((self.root / "figure.png").exists())
        self.assertIn("not created", (self.root / "summary.md").read_text())

    def test_confirmation_is_resumable_and_hash_guarded(self):
        report = run_headroom(**self.arguments, minimum_validity=0.0)
        resumed = run_headroom(**self.arguments, minimum_validity=0.0)
        self.assertIn(
            report["status"],
            {"hidden_intervention_viable", "full_guidance_only", "no_useful_control"},
        )
        self.assertEqual(resumed["outcome"], report["outcome"])
        self.assertEqual(
            (self.root / "summary.md").read_text(), render_e4_summary_markdown(resumed)
        )
        with np.load(self.root / "confirmation.npz", allow_pickle=False) as archive:
            self.assertEqual(str(archive["split"]), "e4-confirmation")
        self.assertEqual(len(report["centroid_bias"]["development"]), 1)
        unit = sorted(
            (self.root / "results" / "units").glob("development__unguided__*.npz")
        )[0]
        with np.load(unit, allow_pickle=False) as archive:
            self.assertEqual(archive["probe_centroids"].shape, (2, 1, 2))
        unit.write_bytes(unit.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            run_headroom(**self.arguments, minimum_validity=0.0)

    def test_confirmation_deduplicates_reference(self):
        report = run_headroom(**self.arguments, minimum_validity=0.0)
        arm_ids = list(report["confirmation"]["arms"])
        self.assertEqual(len(arm_ids), len(set(arm_ids)))
        self.assertIn("guidance-single-s1", arm_ids)
        units = [
            p.name
            for p in (self.root / "results" / "units").glob("confirmation__*.npz")
        ]
        self.assertEqual(len(units), len(set(units)))

    def test_unaligned_grid_fails_before_execution(self):
        with patch(
            "guidance_benchmark.disk.headroom.load_teacher",
            side_effect=AssertionError("too late"),
        ):
            with self.assertRaisesRegex(ValueError, "interior sampling boundary"):
                run_headroom(**(self.arguments | {"slide_times": (0.31,)}))
            with self.assertRaisesRegex(ValueError, "no sampling boundary"):
                run_headroom(**(self.arguments | {"steps": 2}))
        self.assertFalse((self.root / "results").exists())

    def test_development_partition_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "development partition"):
            run_headroom(**(self.arguments | {"development_count": 5}))


class CliTests(unittest.TestCase):
    def test_cli_runs_and_summary_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = tiny_teacher(root)
            runtime_summary = root / "runtime-summary.md"
            main(
                [
                    "run-e4-headroom",
                    "--teacher-checkpoint",
                    str(fixture["checkpoint"]),
                    "--teacher-report",
                    str(fixture["teacher_report"]),
                    "--development-targets",
                    str(fixture["data"] / "validation_targets.npz"),
                    "--confirmation-targets",
                    str(root / "confirmation.npz"),
                    "--results-dir",
                    str(root / "results"),
                    "--report",
                    str(root / "report.json"),
                    "--figure",
                    str(root / "figure.png"),
                    "--summary",
                    str(runtime_summary),
                    "--spec",
                    str(fixture["spec"]),
                    "--windows",
                    "single",
                    "all",
                    "--total-strengths",
                    "1",
                    "--slide-times",
                    "0.3",
                    "--slide-fractions",
                    "1",
                    "--development-count",
                    "2",
                    "--development-seeds",
                    "3",
                    "--confirmation-count",
                    "2",
                    "--confirmation-seeds",
                    "5",
                    "--batch-size",
                    "2",
                    "--reference-strength",
                    "1",
                    "--device",
                    "cpu",
                ]
            )
            generated = root / "generated.md"
            main(
                [
                    "summarize-e4",
                    "--report",
                    str(root / "report.json"),
                    "--output",
                    str(generated),
                ]
            )
            self.assertEqual(generated.read_text(), runtime_summary.read_text())


class ReviewFixTests(unittest.TestCase):
    def test_run_context_records_host_and_scheduler_slots(self):
        from guidance_benchmark.core.runtime import _run_context

        with patch.dict("os.environ", {"NSLOTS": "4", "QUEUE": "gpu-q"}):
            context = _run_context("cpu")
        self.assertTrue(context["hostname"])
        self.assertEqual(context["scheduler_slots"], "4")
        self.assertEqual(context["scheduler_queue"], "gpu-q")

    def test_windows_keep_registered_boundaries_at_other_step_counts(self):
        from guidance_benchmark.disk.control import window_boundaries

        self.assertEqual(len(window_boundaries("short", 100)), 5)
        self.assertEqual(len(window_boundaries("all", 100)), 49)
        with self.assertRaisesRegex(ValueError, "no sampling boundary"):
            window_boundaries("short", 20)

    def test_existing_confirmation_archive_must_match_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = tiny_teacher(root)
            args = arguments(root, fixture)
            from guidance_benchmark.disk.data import save_target_archive

            save_target_archive(
                root / "confirmation.npz", count=2, seed=8808, prefix="e4-confirmation"
            )
            with np.load(root / "confirmation.npz") as archive:
                tampered = {name: archive[name] for name in archive.files}
            tampered["targets"] = tampered["targets"] + 0.01
            np.savez_compressed(root / "confirmation.npz", **tampered)
            with self.assertRaisesRegex(
                ValueError, "do not match a fresh regeneration"
            ):
                run_headroom(**args, minimum_validity=0.0)
            self.assertEqual(
                sorted(p.name for p in root.glob("confirmation*")), ["confirmation.npz"]
            )
