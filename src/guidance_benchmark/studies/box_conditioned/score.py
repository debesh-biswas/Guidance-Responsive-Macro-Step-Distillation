"""STUDY1 scoring of pre-generated images with the project's frozen evaluator (`.venv-t2i`).

Also writes the rows file the FLUX generator reads (`rows` command), so both
stages use exactly the same prompts and boxes.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
from guidance_benchmark.studies.box_conditioned import data


def write_rows(path: Path, limit: int) -> int:
    rows = data.study_rows(data.eligible())
    data.check_confirmation(rows)
    if len(rows) != 813:
        raise ValueError(f"expected 813 study rows, got {len(rows)}")
    rows = rows[:limit] if limit else rows
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return len(rows)


def score(root: Path, rows_path: Path) -> dict[str, int]:
    from PIL import Image
    from guidance_benchmark.pixart.layout.assets import cache_path, preflight
    from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
    from guidance_benchmark.pixart.student.metrics import PlacementEvaluator

    rows = {r["image_id"]: r for r in (json.loads(l) for l in rows_path.read_text().splitlines())}
    evaluator = PlacementEvaluator(preflight(cache_path(), Path("data/coco2017-prompts")))
    counts = {}
    for run_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        n = 0
        for meta_path in sorted(run_dir.glob("*.meta")):
            image_id = int(meta_path.stem)
            out = run_dir / f"{image_id}.json"
            if not out.exists():
                image = np.asarray(Image.open(run_dir / f"{image_id}.png").convert("RGB"))
                if image.shape != (512, 512, 3):
                    raise ValueError("scored images must be 512x512")
                try:
                    result, feature = evaluator.evaluate(image, rows[image_id])
                except AlgorithmFailure as exc:
                    result, feature = dict(valid=False, error=str(exc)), np.full(2048, np.nan, dtype=np.float32)
                np.save(open(str(out.with_suffix(".npy")) + ".tmp", "wb"), feature.astype(np.float32))
                os.replace(str(out.with_suffix(".npy")) + ".tmp", out.with_suffix(".npy"))
                record = dict(row=rows[image_id], score=result, meta=json.loads(meta_path.read_text()))
                out.with_suffix(".json.tmp").write_text(json.dumps(record, default=float))
                os.replace(out.with_suffix(".json.tmp"), out)
            n += 1
        counts[run_dir.name] = n
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "rows":
        print(json.dumps(dict(rows=write_rows(args.output, args.limit))))
    else:
        print(json.dumps(dict(scored=score(args.root, args.rows))))


if __name__ == "__main__":
    main()
