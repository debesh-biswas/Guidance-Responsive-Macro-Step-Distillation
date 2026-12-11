"""E61 follow-up: write region files for rows whose edit region was never saved, so their seams can be measured.

Rows without nudges before the push mark their edit region at the guidance point, before the push and before any
nudge there, so they share one region with their ladder siblings. Checked on window D: winD_ladA_3b/3c/4a/4b/4c and
7_2a..7_4c are byte-identical in regions61.npz. Sources:
  windows B-E, push only / + nudges right after the push (E60)  <- E61 winW_ladA_4a region, same shard and ids
  window A, push only (E50, no nudges)                          <- A29 region of combo_late_n2_e030_p075_rmask
Then run guidance_benchmark.pixart.seams with --store/--regions (see scripts/e61_seams_missing.sh)."""
from pathlib import Path

import numpy as np

R = Path("results")


def jobs():
    for w in "BCDE":
        for rep in range(3):
            for sh in range(4):
                yield (R / f"E61-window-ladders/{w}/confirm-replicate-{rep}/shard-{sh}/regions61.npz", f"win{w}_ladA_4a",
                       R / f"E60-shifted-window-students/{w}/confirm-replicate-{rep}/shard-{sh}/regions60.npz",
                       (f"win{w}_runa_push_p075_nolate", f"win{w}_runa_push_p075"))
    for rep in range(3):
        for sh in range(4):
            yield (R / f"A29-all-seams/confirm-replicate-{rep}/shard-{sh}/regions29.npz", "combo_late_n2_e030_p075_rmask",
                   R / f"E50-run-b-push-only/confirm-replicate-{rep}/shard-{sh}/regions50.npz", ("combo_full_n0_e030_p075",))


def main() -> None:
    n = 0
    for src, key, dst, names in jobs():
        if not src.exists() or not dst.parent.exists():
            raise SystemExit(f"missing {src if not src.exists() else dst.parent}")
        z = np.load(src, allow_pickle=True)
        reg = z[key]
        assert reg.ndim == 3 and np.isfinite(reg).all() and reg.shape[0] == len(z["ids"]), (src, reg.shape)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, ids=z["ids"], **{m: reg for m in names})
        tmp.rename(dst)
        n += 1
    print("regions written", n)


if __name__ == "__main__":
    main()
