"""Inventory tracked historical paths/imports without reading ignored runtime data."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

BASE = "repo/pre-layout"
ROOTS = (
    "src/guidance_benchmark",
    "scripts",
    "tests",
    "tasks",
    "docs",
    "experiments",
    "analysis",
)
LEGACY = {
    "mnist",
    "mnist_data",
    "mnist_duration",
    "mnist_audit",
    "mnist_saved_diagnosis",
    "guidance_saved_diagnosis",
    "capacity_unet",
    "capacity_training",
    "capacity_experiment",
    "capacity_extension",
    "capacity_smoke",
}
MIXED = {"teacher", "response", "evaluation", "calibration", "cli"}


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    files = (
        git("ls-tree", "-r", "--name-only", BASE, "--", *ROOTS).decode().splitlines()
    )
    raw = {p: git("show", BASE + ":" + p) for p in files}
    texts = {p: data.decode() for p, data in raw.items() if Path(p).suffix != ".png"}
    modules = {
        p: "guidance_benchmark." + Path(p).stem
        for p in files
        if p.startswith("src/") and p.endswith(".py")
    }
    # unittest historically imports flat test helpers both with and without
    # the tests package prefix; include both spellings as static edges.
    import_names = {path: {name} for path, name in modules.items()}
    for path in files:
        if path.endswith(".py") and not path.startswith("src/"):
            import_names[path] = {str(Path(path).with_suffix("")).replace("/", ".")}
            if path.startswith("tests/"):
                import_names[path].add(Path(path).stem)
    imports: dict[str, set[str]] = {p: set() for p in files}
    refs: dict[str, set[str]] = {p: set() for p in files}
    for path, text in texts.items():
        if path.endswith(".py"):
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.ImportFrom):
                    name = ("guidance_benchmark." if node.level else "") + (
                        node.module or ""
                    )
                    imports[path].update(
                        p
                        for p, names in import_names.items()
                        if name in names
                        or any(name + "." + item.name in names for item in node.names)
                    )
                elif isinstance(node, ast.Import):
                    imports[path].update(
                        p
                        for p, names in import_names.items()
                        if any(item.name in names for item in node.names)
                    )
        for other in files:
            if other != path and (
                other in text or other in modules and modules[other] in text
            ):
                refs[path].add(other)
    code = {p for p in files if p.endswith((".py", ".sh"))}
    graph = {p: imports[p] | {q for q in refs[p] if q in code} for p in code}

    def closure(path: str) -> set[str]:
        seen: set[str] = set()
        pending = [path]
        while pending:
            current = pending.pop()
            for other in graph.get(current, set()) - seen:
                seen.add(other)
                pending.append(other)
        return seen

    closures = {p: closure(p) for p in code}
    rows = []
    for path in files:
        stem = Path(path).stem
        if path.startswith("src/"):
            category = (
                "mnist-legacy"
                if stem in LEGACY
                else "core"
                if stem in MIXED | {"cpu_budget", "__init__"}
                else "disk"
            )
            reason = (
                "Shared exports extracted; remainder assigned to disk"
                if stem in MIXED
                else "Import consumers and entrypoint roots in the accompanying graph"
            )
        elif path.startswith(("analysis/", "experiments/")):
            category = (
                "mnist-legacy" if re.search(r"/(?:E[6-9]|A[5-7])-", path) else "disk"
            )
            reason = "Historical record for this experiment/analysis, retained in place"
        elif path.startswith(("scripts/run_", "tests/")):
            category = (
                "mnist-legacy"
                if stem.removeprefix("test_") in LEGACY
                or re.search(r"run_(?:e[6-9]|a5)_", stem)
                or stem
                in {
                    "test_capacity_teacher",
                    "test_mnist_audit",
                    "test_guidance_saved_diagnosis",
                }
                else "core"
                if stem == "test_cpu_budget"
                else "disk"
            )
            reason = "Script entrypoint or directly imported test modules"
        else:
            category, reason = (
                "core",
                "Cross-track policy/planning/documentation; executable guard enforces repository-wide limits",
            )
        uses = [
            q
            for q in files
            if q.startswith(("experiments/", "analysis/")) and path in refs[q]
        ]
        jobs = [q for q in code if q.startswith("scripts/run_") and path in closures[q]]
        rows.append(
            {
                "path": path,
                "classification": category,
                "reason": reason,
                "imports_it": [q for q in files if path in imports[q]],
                "literal_references": [q for q in files if path in refs[q]],
                "experiment_analysis_links": uses,
                "job_scripts": sorted(jobs),
                "path_or_provenance_mentions": [q for q in files if path in refs[q]],
                "sha256": hashlib.sha256(raw[path]).hexdigest(),
            }
        )
    out = Path("docs/housekeeping")
    payload = {
        "base_commit": git("rev-parse", BASE + "^{commit}").decode().strip(),
        "method": "AST import edges, literal references, and transitive code-only job reachability. CLI dispatch reachability conservatively includes all handler imports. Unreferenced docs and package entrypoints are roots, not presumed dead.",
        "files": rows,
    }
    (out / "inventory-before.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Pre-move inventory",
        "",
        payload["method"],
        "",
        "Mixed original modules are classified core, with shared exports extracted and disk algorithms moved to disk; see layout-review.md. JSON preserves separate exact import edges and literal mentions.",
        "",
        "| File | Class | Imports it | Experiments/analyses directly referencing it | Job scripts (conservative) | Literal path/provenance mentions |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["path"]),
                    str(row["classification"]),
                    *[
                        "<br>".join(row[key]) or "—"
                        for key in (
                            "imports_it",
                            "experiment_analysis_links",
                            "job_scripts",
                            "path_or_provenance_mentions",
                        )
                    ],
                ]
            )
            + " |"
        )
    (out / "inventory-before.md").write_text("\n".join(lines) + "\n")
    (out / "tree-before.txt").write_text("\n".join(files) + "\n")
    sensitive = []
    pattern = re.compile(
        r'source_hash|source_sha|frozen_paths|verify_legacy|fingerprint|with_name|__file__|source[s"\x27:]|protected|sha256|file_hash|resume|"(?:src|scripts|tests|docs|experiments)/',
        re.I,
    )
    for path, text in texts.items():
        for index, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                sensitive.append({"path": path, "line": index, "text": line.strip()})
    (out / "path-pin-audit.json").write_text(
        json.dumps(
            {"base_commit": payload["base_commit"], "matches": sensitive}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
