from __future__ import annotations
import importlib
import unittest


class QueueTests(unittest.TestCase):
    def test_finite_serial_graph_has_every_seed_arm_and_dependencies(self) -> None:
        q = importlib.import_module("guidance_benchmark.pixart.student.queue")
        jobs = q.plan_jobs()
        by = {j.role: j for j in jobs}
        formal = [j for j in jobs if j.action == "train" and not j.continuation]
        self.assertEqual(
            {(j.seed, j.arm) for j in formal},
            {(s, a) for s in (9601, 9613, 9623) for a in ("tdm", "gad")},
        )
        self.assertEqual(len([j for j in jobs if j.action == "train"]), 12)
        seen = set()
        for index, j in enumerate(jobs):
            self.assertTrue(set(j.dependencies) <= seen)
            self.assertEqual(j.cores, 8 if j.gpu else 2)
            self.assertEqual(
                j.ordering_dependencies, (jobs[index - 1].role,) if index else ()
            )
            seen.add(j.role)
        self.assertEqual(
            by["train-9601-tdm"].dependencies, ("prepare-continue", "controls-continue")
        )
        self.assertEqual(
            by["train-9613-tdm"].dependencies, ("train-9601-tdm-continue",)
        )
        self.assertFalse(by["presentation-teacher"].gpu)
        self.assertFalse(by["report"].gpu)
        self.assertEqual(len(by["report"].dependencies), 2)
        # Scientific prerequisites stay separate from the full allocation chain.
        gpu_roles = {j.role for j in jobs if j.gpu}
        prefix = {"prepare", "prepare-continue", "controls", "controls-continue"}
        self.assertEqual(
            gpu_roles - prefix, {j.role for j in jobs if j.action == "train"}
        )

    def test_sge_ordering_holds_do_not_become_scientific_predecessors(self) -> None:
        from unittest.mock import patch
        from types import SimpleNamespace
        from pathlib import Path

        q = importlib.import_module("guidance_benchmark.pixart.student.queue")
        job = q.Job("train", "train")
        with patch.object(
            q.subprocess, "run", return_value=SimpleNamespace(stdout="123\n")
        ) as run:
            q.SGE("cs505am").submit(
                job, Path("run.sh"), {"E12_PREDECESSOR": "11"}, ["11", "22"]
            )
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("-hold_jid") + 1], "11,22")
        self.assertIn("E12_PREDECESSOR=11", args)
        self.assertNotIn("E12_PREDECESSOR=11:22", args)

    def test_project_is_explicit_validated_and_passed_to_sge(self) -> None:
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        q = importlib.import_module("guidance_benchmark.pixart.student.queue")
        with patch.object(
            q.subprocess, "run", return_value=SimpleNamespace(stdout="123\n")
        ) as run:
            q.SGE("cs599bg").submit(q.Job("report", "report"), Path("run.sh"), {}, [])
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("-P") + 1], "cs599bg")
        with self.assertRaises(TypeError):
            q.SGE()
        for invalid in ("", "bad project", "x;echo", "-option"):
            with self.assertRaises(ValueError):
                q.SGE(invalid)

    def test_project_mismatch_rejects_partial_registry_before_scheduler_calls(
        self,
    ) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        q = importlib.import_module("guidance_benchmark.pixart.student.queue")

        class Scheduler:
            project = "cs599bg"

            def active_ids(self, identifiers: list[str]) -> set[str]:
                raise AssertionError("must not inspect scheduler")

            def submit(self, *args: object) -> str:
                raise AssertionError("must not submit")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unit = root / "unit"
            unit.mkdir()
            original = dict(
                execution_commit="commit",
                execution_repo=str(root),
                output_root=str(root / "out"),
                jobs={},
                scheduler_project="cs505am",
            )
            path = unit / "queue.json"
            path.write_text(json.dumps(original))

            def git(args: list[str], **kwargs: object) -> str:
                return "commit\n" if "rev-parse" in args else ""

            with (
                patch.object(q, "UNIT", unit),
                patch.object(q.subprocess, "check_output", side_effect=git),
            ):
                with self.assertRaisesRegex(ValueError, "project"):
                    q.enqueue(root, root, root, root / "out", Scheduler())
            self.assertEqual(json.loads(path.read_text()), original)
