"""A24: pooled realism gap (kid_ci point and interval) from stored features, for methods stored on the E38 rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guidance_benchmark.pixart.kid_ci import SEEDS, excess_draws, interval

E38 = Path("results/E38-clean-background-large-confirmation")
STORES = {  # method -> unit results directory holding it on the E38 rows (student store unless noted)
    "teacher_fenced": "E42-fenced-teacher", "teacher_anchored": "E43-anchored-teacher", "combo_early_n2_e030_p075": "E44-early-nudges-push-only",
    "teacher_runa_fenced": "E46-run-a-evaluation", "teacher_runa_anchored": "E46-run-a-evaluation", "runa_push_p075": "E46-run-a-evaluation",
    "runa_push_p075_anchor": "E47-run-a-student-variants", "runa_push_p075_nolate": "E47-run-a-student-variants",
    "teacher_runb_box": "E48-run-b-completion", "combo_full_n2_e030_p075_rboth_a224": "E48-run-b-completion",
    "combo_late_n2_e030_p075_rmask": "E48-run-b-completion",
    **{m: "E54-background-kept-teachers" for m in ("teacher_runa_box_anchor", "teacher_runb_box_anchor", "teacher_dsg_w1_g010_anchor",
                                                  "teacher_dsg_w0_g005_anchor", "teacher_runa_matched")},
    **{m: "E56-ladder-run-b" for m in ("ladB_2b", "ladB_3a", "ladB_3b", "ladB_3c", "ladB_4b", "ladB_4c", "ladB_5a", "ladB_5b", "ladB_5c",
                                        "ladB_7_self", "ladB_7_2a", "ladB_7_2b", "ladB_7_3a", "ladB_7_3c", "ladB_7_4a", "ladB_7_4c", "ladB_7_5a", "ladB_7_5c")},
    **{m: "E57-ladder-run-a" for m in ("ladA_2b", "ladA_3b", "ladA_3c", "ladA_4a", "ladA_4b", "ladA_4c", "ladA_5a", "ladA_5b", "ladA_5c", "ladA_6",
                                        "ladA_7_2a", "ladA_7_2b", "ladA_7_3c", "ladA_7_4a", "ladA_7_4c", "ladA_7_5a", "ladA_7_5c", "ladA_7_6")},
    **{m: "E58-whole-image-push" for m in ("ladB_2c", "ladA_2c")},
    "combo_full_n2_e030_p075_rboth": "E55-copy-schedule-check", "combo_full_n2_e030_p075_rboth_c449": "E55-copy-schedule-check",
    "combo_full_n0_e030_p075": "E50-run-b-push-only",  # window A push only (paper ablation)
    # E60: each shifted window's learned-push students and its teacher, one folder per window
    **{m: f"E60-shifted-window-students/{w}" for w, a in (("B", 2), ("C", 3), ("D", 4), ("E", 5))
       for m in (f"win{w}_runa_push_p075", f"win{w}_runa_push_p075_nolate", f"teacher_box_s{a}_{a + 4}")},
    # E61: window ladders (the window-F ladder rows with each window's own network)
    **{f"win{w}_{m}": f"E61-window-ladders/{w}" for w in ("B", "C", "D", "E")
       for m in ("ladA_3b", "ladA_3c", "ladA_4a", "ladA_4b", "ladA_4c", "ladA_5a", "ladA_5b", "ladA_5c", "ladA_6",
                 "ladA_7_2a", "ladA_7_3c", "ladA_7_4a", "ladA_7_4c", "ladA_7_5a", "ladA_7_5c", "ladA_7_6", "ladA_7_3a")},
}
A24_METHODS = tuple(m for m, u in STORES.items() if u not in ("E54-background-kept-teachers", "E55-copy-schedule-check", "E56-ladder-run-b",
                                                              "E57-ladder-run-a", "E58-whole-image-push") and not u.startswith(("E60-", "E61-")) and u != "E50-run-b-push-only")  # the A24 report's rows (default)
CHECK = ("tdm_plain", "tdm_m1_s899-674-449_n2_e060", "combo_full_n2_e030_p075_rmask", "original_guided")


def row_ids(rep: int, shard: int) -> list[int]:
    return json.loads((E38 / f"confirm-replicate-{rep}/shard-{shard}/replicate-report.json").read_text())["row_ids"]


def feature_path(method: str, rep: int, shard: int, image_id: int) -> Path:
    if method in ("reference", "original", "original_guided"):
        return E38 / f"confirm-replicate-{rep}/shard-{shard}/teacher/units/{SEEDS[rep]}/{image_id}/{method}.features.npz"
    root = E38 if method in CHECK else Path("results") / STORES[method]
    return root / f"confirm-replicate-{rep}/shard-{shard}/student/units/{SEEDS[rep]}/{image_id}/{method}.features.npz"


def features(methods: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {m: [] for m in (*methods, "reference", "original")}
    for rep in range(3):
        for m in out:
            out[m].append(np.stack([np.load(feature_path(m, rep, k, i))["feature"] for k in range(4) for i in row_ids(rep, k)]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/A24-pooled-realism/report.json"))
    ap.add_argument("--methods", nargs="*", help="these stored methods (default: the A24 rows)")
    a = ap.parse_args()
    target = json.loads((E38 / "kid-ci/report.json").read_text())["kid"]
    check = excess_draws(features(CHECK), CHECK, 1, 19)["point"]
    gaps = {m: abs(check[m] - target[m]["point"]) for m in CHECK}
    if max(gaps.values()) > 1e-6:
        raise SystemExit(f"validation failed: {gaps}")
    methods = tuple(a.methods or A24_METHODS)
    res = excess_draws(features(methods), methods, a.resamples, 19)
    out: dict[str, Any] = dict(validation_gaps=gaps, resamples=a.resamples, kid={})
    for m in methods:
        lo, hi = interval(res["draws"][m])
        out["kid"][m] = dict(point=res["point"][m], lower95=lo, upper95=hi)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({m: round(v["point"] * 1e3, 2) for m, v in out["kid"].items()}))


if __name__ == "__main__":
    main()
