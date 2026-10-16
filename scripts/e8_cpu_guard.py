"""Apply CPU limits before importing NumPy/PyTorch; launch one task at a time."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import unittest
from pathlib import Path

from guidance_benchmark.core.cpu_budget import configure_cpu_budget


def main() -> None:
    # Match `python -m unittest` import semantics for existing tests.test_* imports.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, default=2)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--module")
    action.add_argument("--tests", action="store_true")
    action.add_argument("--probe", action="store_true")
    args, remaining = parser.parse_known_args()
    budget = configure_cpu_budget(args.cores)
    import torch

    torch.set_num_threads(budget["cores"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if args.probe:
        budget.update(
            torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(),
        )
        print(json.dumps(budget))
    elif args.tests:
        if remaining:
            parser.error("test runner accepts no additional arguments")
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    else:
        sys.argv = [args.module] + (
            [*remaining[1:]] if remaining[:1] == ["--"] else remaining
        )
        runpy.run_module(args.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
