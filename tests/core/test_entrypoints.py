"""Offline import and argument-parser coverage, including closed legacy commands."""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import io
import os
import pkgutil
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import guidance_benchmark


class EntryPointTests(unittest.TestCase):
    def test_every_package_module_imports(self) -> None:
        names = sorted(
            info.name
            for info in pkgutil.walk_packages(
                guidance_benchmark.__path__, guidance_benchmark.__name__ + "."
            )
        )
        self.assertTrue(any("legacy.mnist.capacity_extension" in n for n in names))
        for name in names:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_every_subcommand_and_module_entrypoint_help(self) -> None:
        from guidance_benchmark.cli import main
        from guidance_benchmark.disk.cli import _parser

        parser = _parser()
        commands = next(
            action.choices
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        for command in commands:
            with (
                self.subTest(command=command),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaises(SystemExit) as stop:
                    main([command, "--help"])
                self.assertEqual(stop.exception.code, 0)
                self.assertIn("usage:", output.getvalue())
        package = Path(next(iter(guidance_benchmark.__path__)))
        for path in sorted(package.rglob("*.py")):
            tree = ast.parse(path.read_text())
            if not any(
                isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)
                for node in tree.body
            ):
                continue
            name = "guidance_benchmark." + ".".join(
                path.relative_to(package).with_suffix("").parts
            )
            with (
                self.subTest(module=name),
                patch.object(sys, "argv", [name, "--help"]),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as stop:
                    runpy.run_module(name, run_name="__main__", alter_sys=True)
                self.assertEqual(stop.exception.code, 0)
                self.assertIn("usage:", output.getvalue())
        for name in (
            "experiments.E9-mnist-150-epochs.parent_preflight",
            "experiments.E9-mnist-150-epochs.estimate",
        ):
            with (
                self.subTest(helper=name),
                patch.object(sys, "argv", [name, "--help"]),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                with self.assertRaises(SystemExit) as stop:
                    runpy.run_module(name, run_name="__main__", alter_sys=True)
                self.assertEqual(stop.exception.code, 0)
                self.assertIn("usage:", output.getvalue())
        # Closed execution must stop before an archive/model could be opened.
        closed = {
            "guidance_benchmark.legacy.mnist.mnist": "exp/E6-final",
            "guidance_benchmark.legacy.mnist.mnist_duration": "exp/E7-final",
            "guidance_benchmark.legacy.mnist.mnist_audit": "analysis/A5-final",
            "guidance_benchmark.legacy.mnist.capacity_experiment": "exp/E8-final",
            "guidance_benchmark.legacy.mnist.capacity_extension": "exp/E9-final",
            "guidance_benchmark.disk.window_response": "exp/E5-final",
            "guidance_benchmark.disk.saved_validity": "analysis/A4-final",
            "guidance_benchmark.legacy.mnist.mnist_saved_diagnosis": "analysis/A6-final",
            "guidance_benchmark.legacy.mnist.guidance_saved_diagnosis": "analysis/A7-final",
        }
        for name, tag in closed.items():
            with (
                self.subTest(closed=name),
                patch.object(sys, "argv", [name]),
                patch.dict(os.environ, {"JOB_ID": "synthetic"}),
                patch("numpy.load", side_effect=AssertionError("archive opened")),
                patch("torch.load", side_effect=AssertionError("weights opened")),
            ):
                with self.assertRaisesRegex(ValueError, tag):
                    importlib.import_module(name).main()
        for command, tag in (
            ("run-e4-headroom", "exp/E4-final"),
            ("calibrate-teacher-guidance", "exp/E3-final"),
        ):
            with (
                self.subTest(closed_cli=command),
                self.assertRaisesRegex(ValueError, tag),
            ):
                main([command])
        # All archived scheduler entrypoints stop before environment activation/input access.
        for script in Path("scripts/legacy").glob("run_*.sh"):
            text = script.read_text()
            self.assertIn("git checkout ", text)
            self.assertLess(text.index("exit 2"), text.index("source .venv"))
