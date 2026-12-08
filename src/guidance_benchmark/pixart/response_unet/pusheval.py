"""E28/E29/E30 generation and registered decisions for the learned push.

Network methods are teacher-free at generation (student nudges/attention only);
`oracle_ds`, `b_mask`, `mask2` and `net1_exact2` use the teacher and are references.
"""

from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from guidance_benchmark.pixart.layout.guidance import AlgorithmFailure
from guidance_benchmark.pixart.layout.metrics import kid
from guidance_benchmark.pixart.layout.storage import Store
from guidance_benchmark.pixart.response_unet import core
from guidance_benchmark.pixart.response_unet.anchored import masked_features, png, scene_score
from guidance_benchmark.pixart.response_unet.fresh import _sync, score
from guidance_benchmark.pixart.response_unet.oracle import WINDOW1
from guidance_benchmark.pixart.response_unet.pushdata import PushDataBackend
from guidance_benchmark.pixart.response_unet.pushnet import FIRST, SECOND, direction_target, load_model, predict, reconstruct, size_of
from guidance_benchmark.pixart.student.controls import collect_units, key, validate_store
from guidance_benchmark.pixart.student_costate.core import paired_bootstrap
from guidance_benchmark.pixart.student_response import formal

M1 = "tdm_m1_s899-674-449_n2_e060"
CTL = "ctl_mask_e120"
E28_UNIT, E29_UNIT, E30_UNIT = (Path(f"experiments/{n}") for n in ("E28-first-push-network", "E29-second-push-network", "E30-learned-push-fresh-confirmation"))
E28_MODELS, E29_MODELS = Path("results/E28-first-push-network/models"), Path("results/E29-second-push-network/models")
E31_MODELS = Path("results/E31-larger-push-network/models")
E31_METHODS = ("tdm_plain", M1, "b_mask", CTL, "net_e28", "net_base_all", "net_big_4k", "net_big_all")
E32_METHODS = ("tdm_plain", M1, "net_big_all", "combo_late", "combo_full")
E33_MODELS = Path("results/E33-outcome-trained-push/models")
E33_METHODS = ("tdm_plain", M1, "net_big_all", "net_outcome")
M1_LATE = dict(steps=(674, 449), eta=0.06, variant="none")  # M1's nudges (2 per step) at 674 and 449
E34_UNIT = Path("experiments/E34-softened-combination")


def combo_name(structure: str, n: int, eta: float, scale: float) -> str:
    return f"combo_{structure}_n{n}_e{round(eta * 1000):03d}_p{round(scale * 100):03d}"


def parse_combo(method: str) -> dict[str, Any]:
    """E32 names map to (structure, n=2, η=0.06, scale=1.0); E34 names carry all four factors."""
    import re

    if method in ("combo_late", "combo_full"):
        return dict(structure=method[6:], n=2, eta=0.06, scale=1.0, region="none", student="tdm")
    m = re.fullmatch(r"combo_(late|full|early)_n(\d)_e(\d+)_p(\d+)(?:_r(mask|anchor|both))?(_sgad)?", method)
    if not m:
        raise ValueError("unregistered combination: " + method)
    return dict(structure=m[1], n=int(m[2]), eta=int(m[3]) / 1000, scale=int(m[4]) / 100, region=m[5] or "none",
                student="gad" if m[6] else "tdm")


E34_GRID = tuple(combo_name(st, n, e, sc) for st in ("late", "full") for n in (1, 2) for e in (0.03, 0.06) for sc in (0.75, 1.0))
E34_METHODS = ("tdm_plain", M1, *E34_GRID)
E35_UNIT = Path("experiments/E35-background-protected-combination")
E35_BASES = ("combo_late_n2_e030_p100", "combo_full_n2_e030_p075", "combo_late_n2_e030_p075")
E38_CANDIDATES = ("combo_full_n2_e030_p075", "combo_full_n2_e030_p075_rmask", "combo_full_n2_e030_p075_rboth",
                  "combo_late_n2_e030_p075", "combo_late_n2_e030_p075_rmask")
E38_NEW = E38_CANDIDATES[1:]
E39_METHOD = "combo_full_n2_e030_p075_rmask"
E39_LADDER = (M1, "tdm_m1_s899-674-449_n3_e060", "tdm_m1_s899-674-449_n4_e060")
E39_ABLATIONS = ("combo_full_n0_e030_p075", "combo_full_n2_e030_p000_rmask", "combo_full_n2_e030_p075")
E39_BASELINES = ("b_dsg_g010", "tdm_m2_lr020_k10")
E39_GAD = ("gad_plain", "gad_m1_e060", E39_METHOD + "_sgad")
E39A_METHODS = ("tdm_plain", *E39_LADDER, E39_METHOD, *E39_ABLATIONS, *E39_BASELINES, *E39_GAD)
E39B_METHODS = ("tdm_plain", M1, E39_METHOD)
E40_LADDER = (M1, "tdm_m1_s899-674-449_n3_e040", "tdm_m1_s899-674-449_n3_e060",
              "tdm_m1_s899-674-449_n4_e030", "tdm_m1_s899-674-449_n4_e045", "tdm_m1_s899-674-449_n4_e060")
E40_METHODS = ("tdm_plain", *E40_LADDER, E39_METHOD)
TEACHER_MATCHED = "teacher_matched"
TEACHER_FENCED = "teacher_fenced"
E44_VARIANT = "combo_early_n2_e030_p075"  # 899 nudges + push, no later nudges
TEACHER_ANCHORED = "teacher_anchored"
TEACHER_RUNA_FENCED = "teacher_runa_fenced"  # E46: run-A timing (steps 6-10), fenced, matched to the run-A student
TEACHER_RUNA_ANCHORED = "teacher_runa_anchored"  # E46: as above, background anchored to an unguided teacher run
RUNA_STUDENT = "runa_push_p075"  # E46: plain steps 1-2, run-A push x0.75 at 449, 2 fenced half nudges, steps 3-4
E45_MODELS = Path("results/E45-run-a-push/models")
E52_MODELS = Path("results/E52-sphere-runb-push/models")
E53_MODELS = Path("results/E53-sphere-runa-push/models")
E60_MODELS = Path("results/E60-shifted-window-students/models")  # one folder per shifted window (B-E), big_all_s0..2 inside
# E60: per shifted window, its learned push with and without the two fenced half nudges (the run-A student recipe), and its teacher
E60_METHODS = {w: (f"win{w}_runa_push_p075", f"win{w}_runa_push_p075_nolate", f"teacher_box_s{a}_{a + 4}")
               for w, a in (("B", 2), ("C", 3), ("D", 4), ("E", 5))}
E52_METHODS = tuple("sphb_" + m for m in ("combo_full_n2_e030_p075_rmask", "combo_full_n2_e030_p075_rboth_a224", "combo_early_n2_e030_p075",
                                          "combo_late_n2_e030_p075_rmask", "combo_full_n0_e030_p075"))  # run-B student recipe, E52 network
E53_METHODS = tuple("spha_" + m for m in ("runa_push_p075", "runa_push_p075_anchor", "runa_push_p075_nolate"))  # run-A recipe, E53 network
E46_METHODS = (RUNA_STUDENT, TEACHER_RUNA_FENCED, TEACHER_RUNA_ANCHORED)
RUNA_ANCHOR, RUNA_NOLATE = RUNA_STUDENT + "_anchor", RUNA_STUDENT + "_nolate"  # E47 variants
E47_METHODS = (RUNA_ANCHOR, RUNA_NOLATE)
TEACHER_RUNB_BOX = "teacher_runb_box"  # E48: E10 arm window-0-0.30 (nudges before steps 1-5, whole image)
RUNB_ANCHOR = "combo_full_n2_e030_p075_rboth_a224"  # E48: rboth + anchoring before the 224 step
RUNB_LATE = "combo_late_n2_e030_p075_rmask"  # E48: no 899 nudges
E48_METHODS = (TEACHER_RUNB_BOX, RUNB_ANCHOR, RUNB_LATE)
E49_SKIP = {RUNB_ANCHOR + "_no674": (674,), RUNB_ANCHOR + "_no449": (449,), RUNB_ANCHOR + "_nolate": (674, 449)}  # E49: nudge sets dropped
E49_METHODS = tuple(E49_SKIP)
RUNB_PUSH_ONLY = "combo_full_n0_e030_p075"
# E55: background-copy schedule for the run-B full method (copies before steps 2 and 3; before step 3 only)
E55_COPY = {"combo_full_n2_e030_p075_rboth": (674, 449), "combo_full_n2_e030_p075_rboth_c449": (449,)}
E55_METHODS = tuple(E55_COPY)
# E56: run-B ablation-ladder rows -> (combination recipe, nudge sets dropped, background copied before). G = after step 1.
E56_ROWS = {
    "ladB_2b": ("combo_late_n2_e060_p000", (449,), ()),          # 2 full whole-image nudges at G, no push
    "ladB_3a": ("combo_late_n2_e030_p075_rmask", (449,), ()),
    "ladB_3b": ("combo_late_n2_e030_p075", (449,), ()),
    "ladB_3c": ("combo_late_n2_e060_p075_rmask", (449,), ()),
    "ladB_4b": ("combo_late_n2_e030_p075", (), ()),
    "ladB_4c": ("combo_late_n2_e060_p075_rmask", (), ()),
    "ladB_5a": ("combo_full_n2_e030_p075_rmask", (449,), ()),
    "ladB_5b": ("combo_full_n2_e030_p075", (449,), ()),
    "ladB_5c": ("combo_full_n2_e060_p075_rmask", (449,), ()),
    # level 7: one background copy, one step after G (before step 3)
    "ladB_7_self": ("combo_full_n2_e060_p000_ranchor", (), (449,)),  # standard self-guidance + region after step 1
    "ladB_7_2a": ("combo_late_n0_e030_p075_ranchor", (), (449,)),
    "ladB_7_2b": ("combo_late_n2_e060_p000_ranchor", (449,), (449,)),
    "ladB_7_3a": ("combo_late_n2_e030_p075_rboth", (449,), (449,)),
    "ladB_7_3c": ("combo_late_n2_e060_p075_rboth", (449,), (449,)),
    "ladB_7_4a": ("combo_late_n2_e030_p075_rboth", (), (449,)),
    "ladB_7_4c": ("combo_late_n2_e060_p075_rboth", (), (449,)),
    "ladB_7_5a": ("combo_full_n2_e030_p075_rboth", (449,), (449,)),
    "ladB_7_5c": ("combo_full_n2_e060_p075_rboth", (449,), (449,)),
}
E56_METHODS = tuple(E56_ROWS)
# E57: run-A ablation-ladder rows -> run_runa_student arguments. G = after step 2; level 7 copies once, before step 4.
_H, _F = 0.03, 0.06
E57_ROWS = {
    "ladA_2b": dict(push_scale=0.0, g=(2, _F, False)),
    "ladA_3b": dict(g=(2, _H, False)),
    "ladA_3c": dict(g=(2, _F, True)),
    "ladA_4a": dict(g=(2, _H, True), after=(2, _H, True)),
    "ladA_4b": dict(g=(2, _H, False), after=(2, _H, False)),
    "ladA_4c": dict(g=(2, _F, True), after=(2, _F, True)),
    "ladA_5a": dict(pre=(2, _H), g=(2, _H, True)),
    "ladA_5b": dict(pre=(2, _H), g=(2, _H, False)),
    "ladA_5c": dict(pre=(2, _F), g=(2, _F, True)),
    "ladA_6": dict(pre=(2, _H), g=(2, _H, True), after=(2, _H, True)),
    "ladA_7_2a": dict(g=None, anchor=True, copy_at=(224,)),
    "ladA_7_2b": dict(push_scale=0.0, g=(2, _F, False), anchor=True, copy_at=(224,)),
    "ladA_7_3c": dict(g=(2, _F, True), anchor=True, copy_at=(224,)),
    "ladA_7_4a": dict(g=(2, _H, True), after=(2, _H, True), anchor=True, copy_at=(224,)),
    "ladA_7_4c": dict(g=(2, _F, True), after=(2, _F, True), anchor=True, copy_at=(224,)),
    "ladA_7_5a": dict(pre=(2, _H), g=(2, _H, True), anchor=True, copy_at=(224,)),
    "ladA_7_5c": dict(pre=(2, _F), g=(2, _F, True), anchor=True, copy_at=(224,)),
    "ladA_7_6": dict(pre=(2, _H), g=(2, _H, True), after=(2, _H, True), anchor=True, copy_at=(224,)),
}
E57_METHODS = tuple(E57_ROWS)
# E61: the window-F ladder rows run with a shifted window's own push network (prefix winW_). Rows without a push
# (2-ii, 7·2-ii) do not depend on the network, so they are shared with window F and not rerun.
LAD_SHARED = ("ladA_2b", "ladA_7_2b")
LAD_EXTRA = {"ladA_7_3a": dict(anchor=True, copy_at=(224,))}  # 3-i with one background copy (window F has it from E47)
E61_METHODS = {w: tuple(f"win{w}_{m}" for m in (*E57_ROWS, *LAD_EXTRA) if m not in LAD_SHARED) for w in ("B", "C", "D", "E")}
# E58: learned push trained on the whole image (no edit region), both runs
E58_MODELS = Path("results/E58-whole-image-push/models")
E58_METHODS = ("ladB_2c", "ladA_2c")
SPHERE_WINDOWS = {"w0": (899, 854, 809, 764, 719), "w1": (674, 629, 584, 539, 494),
                  "w01": (899, 854, 809, 764, 719, 674, 629, 584, 539, 494)}  # E51: teacher steps 1-5, 6-10, 1-10
E51_TEST = ("teacher_dsg_w1_g010", "teacher_dsg_w0_g005")  # E51 stage 1b (user override): spherical run A / run B
E51_METHODS = tuple(f"teacher_dsg_{w}_g{g:03d}" for w in SPHERE_WINDOWS for g in (5, 10, 20)) + (TEACHER_RUNB_BOX,)
# E59: box-guidance teacher on shifted windows (one 0.06 whole-image nudge before each teacher step a..a+4)
E59_METHODS = tuple(f"teacher_box_s{a}_{a + 4}" for a in (2, 3, 4, 5)) + (TEACHER_RUNB_BOX,)


def box_window(method: str) -> tuple[int, ...]:
    """'teacher_box_s3_7' -> the timesteps of teacher steps 3..7 (step k is t = 899 - 45 (k - 1))."""
    a, b = (int(v) for v in method[len("teacher_box_s"):].split("_"))
    if not (1 <= a <= b <= 20):
        raise ValueError("unregistered teacher window: " + method)
    return tuple(899 - 45 * (k - 1) for k in range(a, b + 1))
# E54: the plain-guided teachers with their background kept -> (guided steps, box nudge strength, spherical rate)
E54_ANCHOR = {"teacher_runa_box_anchor": (SPHERE_WINDOWS["w1"], 0.06, 0.0), "teacher_runb_box_anchor": (SPHERE_WINDOWS["w0"], 0.06, 0.0),
              "teacher_dsg_w1_g010_anchor": (SPHERE_WINDOWS["w1"], 0.0, 0.10), "teacher_dsg_w0_g005_anchor": (SPHERE_WINDOWS["w0"], 0.0, 0.05)}
TEACHER_RUNA_MATCHED = "teacher_runa_matched"  # E54: run-A matched teacher, steps 6-10 nudges on the whole image
E54_METHODS = (*E54_ANCHOR, TEACHER_RUNA_MATCHED)


def sphere_params(method: str) -> tuple[tuple[int, ...], float]:
    """E51: 'teacher_dsg_w1_g010' -> (window times, guidance rate 0.10)."""
    _, _, w, g = method.split("_")
    if w not in SPHERE_WINDOWS or not g.startswith("g"):
        raise ValueError("unregistered sphere teacher: " + method)
    return SPHERE_WINDOWS[w], int(g[1:]) / 100  # E50: no nudges anywhere, learned push only
ANCHOR_LAST = 224  # E43: background copied from the unguided teacher for every state at noise level >= this
MATCHED_PUSH_ETA = 0.06 * 0.75  # push target strength per window-0 step x the method's push scale
E35_GRID = tuple(b + ("" if r == "none" else "_r" + r) for b in E35_BASES for r in ("none", "mask", "anchor", "both"))
E28_METHODS = ("tdm_plain", M1, "b_mask", CTL, "oracle_ds", "net_full", "net_q", "net_h", "abl_none", "abl_n899", "abl_n674")
E29_METHODS = ("tdm_plain", M1, "b_mask", CTL, "mask2", "net1", "net1_exact2", "net12")
NET = {"net_q": ("net_q", "both"), "net_h": ("net_h", "both"), "abl_none": ("abl_none", "none"), "abl_n899": ("abl_n899", "n899"), "abl_n674": ("abl_n674", "n674")}


def config(unit: Path) -> dict[str, Any]:
    return formal.load(unit / "config.json")


def heldout_loss(path: Path) -> float:
    return float(json.loads((path / "train.json").read_text())["best_heldout_loss"])


def frozen_first(models: Path = E28_MODELS) -> str:
    """E29's first network: the full-data primary seed with the lowest held-out E28 loss (no dev data)."""
    return min((f"net_full_s{s}" for s in (0, 1, 2)), key=lambda n: heldout_loss(models / n))


class PushEvalBackend(PushDataBackend):
    models: dict[str, Any]
    replicate: int = 0

    def push_model(self, root: Path, name: str, kind: dict[str, Any]) -> tuple[Any, dict[str, float]]:
        # Not `model`: LayoutBackend.model is the frozen teacher transformer.
        k = str(root / name)
        if k not in self.models:
            m, scales, _ = load_model(root / name, kind)
            self.models[k] = (m, scales)
        return self.models[k]

    def first_push(self, row: dict[str, Any], inp: dict[str, torch.Tensor], name: str, variant: str) -> torch.Tensor:
        m, scales = self.push_model(E28_MODELS, name, FIRST)
        return predict(m, scales, FIRST, variant, inp, self.text[row["prompt"], row["category"]])

    def nudge_n(self, row: dict[str, Any], x: torch.Tensor, t: int, n: int, eta: float, count: dict[str, int]) -> torch.Tensor:
        from guidance_benchmark.pixart.response_unet.wall import constrained_update

        for _ in range(n):
            x = constrained_update(x, self.grad(row, x, t, self.student)[1], eta, "none")
            count["student_forwards"] += 1
            count["student_backwards"] += 1
        return x

    def run_combo(self, row: dict[str, Any], seed: int, method: str, count: dict[str, int]) -> torch.Tensor:
        if parse_combo(method)["student"] == "gad":
            # E39 transfer test: every student call (push inputs, nudges, steps) uses the frozen GAD student.
            tdm = self.student
            self.student = self.gad
            try:
                return self._run_combo(row, seed, method, count)
            finally:
                self.student = tdm
        return self._run_combo(row, seed, method, count)

    def _run_combo(self, row: dict[str, Any], seed: int, method: str, count: dict[str, int], anchor224: bool = False, skip: tuple[int, ...] = (),
                   copy_at: tuple[int, ...] = (674, 449)) -> torch.Tensor:
        """E32/E34/E35: E31 push (× scale) at 674 plus n M1-style nudges (η) before 674 and 449; `full` also nudges at 899 first.

        E35 region options use the edit region M of the pushed path: `mask` multiplies each 674/449 nudge's change by M;
        `anchor` replaces the latent outside M by the plain student path (same noise) before the 674 and 449 steps.
        E44 `early`: the 899 nudges and the push (already limited to M by `predict`), then plain student steps with no further nudges.
        """
        p = parse_combo(method)
        masked, anchored = p["region"] in ("mask", "both"), p["region"] in ("anchor", "both")
        z = self.noise(seed)
        self._frame("before", "Start (noise)", 899, z)
        if p["structure"] in ("full", "early"):
            z = self.nudge_n(row, z, 899, p["n"], p["eta"], count)
            if p["n"] > 0:
                self._frame("half", "2 half nudges, whole image", 899, z)
        inp = self.inputs674(row, z)
        M = inp["M"] if masked or anchored else None
        self._frame("step", "Step 1", 674, inp["x674"])
        self._frame("region", "Mark edit region", 674, inp["x674"], region=inp.get("M"))
        m, scales = self.sphere_network(E52_MODELS, FIRST) if getattr(self, "sphere_net", None) == "b" else self.push_model(E31_MODELS, f"big_all_s{self.replicate}", FIRST)
        push = predict(m, scales, FIRST, "both", inp, self.text[row["prompt"], row["category"]])
        if p["structure"] == "early":
            x = (inp["x674"] + p["scale"] * push).to(torch.float16)  # predict() already restricts the push to M
            self._frame("push", "Learned push", 674, x, region=inp.get("M"))
            for k, t in ((2, 674), (3, 449)):
                x = self.student_step(row, x, t, self.student, count)
                self._frame("step", f"Step {k}", t - 225, x)
            return self.student_step(row, x, 224, self.student, count)
        x = (inp["x674"] + p["scale"] * push).to(torch.float16)
        self._frame("push", "Learned push", 674, x, region=inp.get("M"))
        plain = None
        if anchored:
            plain = inp["x674"].to(torch.float16) if p["structure"] == "late" else self.student_step(row, self.noise(seed), 899, self.student, count)
        for k, t in ((2, 674), (3, 449)):
            if t in skip:  # E49: this nudge set is dropped; the background copy below still applies
                y = x
            else:
                y = self.nudge_n(row, x, t, p["n"], p["eta"], count)
                if masked:
                    y = (x.float() + M * (y.float() - x.float())).to(torch.float16)
                if p["n"] > 0:
                    self._frame("half_fenced" if masked else "half", "2 half nudges, region only" if masked else "2 half nudges, whole image", t, y, region=M)
            if anchored:
                if t in copy_at:  # E55: the copy can be skipped at a step; the plain path still advances
                    y = (M * y.float() + (1 - M) * plain.float()).to(torch.float16)
                    self._frame("anchor", "Background copied back", t, y, region=M)
                if t == 674:
                    plain = self.student_step(row, plain, 674, self.student, count)
            x = self.student_step(row, y, t, self.student, count)
            self._frame("step", f"Step {k}", t - 225, x)
        if anchor224:  # E48: also before the last step, with the plain path advanced to 224
            plain = self.student_step(row, plain, 449, self.student, count)
            x = (M * x.float() + (1 - M) * plain.float()).to(torch.float16)
            self._frame("anchor", "Background copied back", 224, x, region=M)
        return self.student_step(row, x, 224, self.student, count)

    def run_teacher_runb_box(self, row: dict[str, Any], seed: int, count: dict[str, int], times: tuple[int, ...] | None = None) -> torch.Tensor:
        """E48: the teacher with run-B box guidance alone (E10 arm window-0-0.30): one 0.06 nudge before each of steps 1-5.
        E59: `times` = another window (shifted teacher steps), same nudge."""
        from guidance_benchmark.pixart.layout.guidance import sample_path
        from guidance_benchmark.pixart.response_unet.oracle import WINDOW0

        times = WINDOW0 if times is None else times
        _, objective, conditional, unconditional = self.functions(row)
        clean, meta = sample_path(self.noise(seed), self.scheduler, conditional, unconditional, objective, times, 0.06)
        count["teacher_forwards"] += 2 * 20 + len(times)
        if not torch.isfinite(clean).all():
            raise AlgorithmFailure("nonfinite_sample")
        return clean

    def run_teacher_matched(self, row: dict[str, Any], seed: int, count: dict[str, int], fence_all: bool = False, anchor: bool = False) -> torch.Tensor:
        """E41: the 20-step teacher (CFG 4.5) given the E38 method's guidance at the same trajectory points.

        899: 2 self-guidance nudges (0.03), then the window-0 nudge; window 0: one nudge per step at 0.06 x 0.75;
        674 and 449: 2 nudges each (0.03) limited to M = edit_region(teacher attention at 674, box), computed once at 674.
        E42 (fence_all): M comes from an unguided teacher pre-pass 899->674 after the 899 nudges, and the window-0 nudges are fenced too.
        E43 (anchor, implies fence_all): an unguided teacher run from the same noise goes alongside; after each step whose
        new state has noise level >= ANCHOR_LAST, the state outside M is replaced by that run's state (x = u + M (x - u)).
        The last steps run free so the seam at the region edge is harmonised.
        """
        from guidance_benchmark.pixart.layout.guidance import box_mask, nudge
        from guidance_benchmark.pixart.response_unet.anchored import edit_region
        from guidance_benchmark.pixart.response_unet.oracle import WINDOW0

        predict, objective, _, _ = self.functions(row)
        x = self.noise(seed)
        a = self.scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
        sg = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
        M = None

        def guided(x: torch.Tensor, t: int, eta: float, region: torch.Tensor | None) -> torch.Tensor:
            y, info = nudge(x, lambda v: objective(v, t), eta)
            count["teacher_forwards"] += 1
            count["teacher_backwards"] = count.get("teacher_backwards", 0) + info["backwards"]
            return y if region is None else (x.float() + region * (y.float() - x.float())).to(x.dtype)

        def region_from_prepass(x: torch.Tensor) -> torch.Tensor:
            y = x
            with torch.no_grad():
                for t in WINDOW0:
                    eps = predict(y, t)
                    clean = (y - sg[t] * eps) / a[t]
                    y = self.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=y.device, dtype=torch.long)).to(y.dtype)
                    count["teacher_forwards"] += 2
            box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
            return torch.from_numpy(edit_region(self.attention_map(row, y), box64)).to(x.device)[None, None]

        fence_all = fence_all or anchor
        u = x.clone() if anchor else None  # unguided teacher state, same noise, no nudges
        self._frame("before", "Start (noise)", 899, x, model="teacher")
        for n, t in enumerate(range(899, -1, -45), 1):
            if t == 899:
                for _ in range(2):
                    x = guided(x, t, 0.03, None)
                self._frame("half", "2 half nudges, whole image", t, x, model="teacher")
                if fence_all:
                    M = region_from_prepass(x)
                    self._frame("region", "Mark edit region", t, x, region=M, model="teacher")
            if t in WINDOW0:
                x = guided(x, t, MATCHED_PUSH_ETA, M if fence_all else None)
                self._frame("nudge_fenced" if fence_all else "nudge", "Nudge, region only" if fence_all else "Guidance nudge", t, x, region=M, model="teacher")
            if t == 674 and not fence_all:
                box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
                M = torch.from_numpy(edit_region(self.attention_map(row, x), box64)).to(x.device)[None, None]
                self._frame("region", "Mark edit region", t, x, region=M, model="teacher")
            if t in (674, 449):
                for _ in range(2):
                    x = guided(x, t, 0.03, M)
                self._frame("half_fenced", "2 half nudges, region only", t, x, region=M, model="teacher")
            with torch.no_grad():
                eps = predict(x, t)
                clean = (x - sg[t] * eps) / a[t]
                if t - 45 >= 0:
                    x = self.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
                if u is not None and t - 45 >= ANCHOR_LAST:
                    eu = predict(u, t)
                    cu = (u - sg[t] * eu) / a[t]
                    u = self.scheduler.add_noise(cu, eu, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
                    count["teacher_forwards"] += 2
                    x = (u.float() + M * (x.float() - u.float())).to(x.dtype)
                    self._frame("step", f"Step {n}, background kept", t, clean=(cu.float() + M * (clean.float() - cu.float())).to(clean.dtype), region=M, model="teacher")
                else:
                    self._frame("step", f"Step {n}", t, clean=clean, region=M, model="teacher")
            count["teacher_forwards"] += 2
            if not torch.isfinite(clean).all():
                raise AlgorithmFailure("nonfinite_sample")
        return clean

    def sphere_network(self, root: Path, kind: dict[str, Any]) -> tuple[Any, dict[str, float]]:
        """E52/E53: this replicate's spherical-teacher push; refuses a network that fails the E45 continue rule."""
        key = str(root / f"big_all_s{self.replicate}")
        if key not in self.models:
            m, scales, meta = load_model(root / f"big_all_s{self.replicate}", kind)
            fit = meta["fit"]
            if not fit["net_cosine"]["mean"] > fit["scalar_nudge_cosine"]["mean"]:
                raise AlgorithmFailure("sphere_continue_rule_failed")
            self.models[key] = (m, scales)
        return self.models[key]

    def runa_network(self) -> tuple[Any, dict[str, float]]:
        if getattr(self, "window_net", None):  # E60: the shifted window's own push network (same continue rule)
            return self.sphere_network(E60_MODELS / self.window_net, SECOND)
        if getattr(self, "sphere_net", None) == "a":
            return self.sphere_network(E53_MODELS, SECOND)
        """E45 run-A push for this replicate; refuses a network that fails the E45 continue rule."""
        name = f"big_all_s{self.replicate}"
        key = str(E45_MODELS / name)
        if key not in self.models:
            m, scales, meta = load_model(E45_MODELS / name, SECOND)
            fit = meta["fit"]
            if not fit["net_cosine"]["mean"] > fit["scalar_nudge_cosine"]["mean"]:
                raise AlgorithmFailure("e45_continue_rule_failed")
            self.models[key] = (m, scales)
        return self.models[key]

    def run_runa_student(self, row: dict[str, Any], seed: int, count: dict[str, int], late: bool = True, anchor: bool = False,
                         pre: tuple[int, float] | None = None, g: Any = "default", after: tuple[int, float, bool] | None = None,
                         push_scale: float = 0.75, copy_at: tuple[int, ...] = (449, 224)) -> torch.Tensor:
        """E46 `runa_push_p075`: plain 899 and 674 steps; run-A push x0.75 at 449; 2 half nudges fenced once per pair; 449 and 224 steps.
        E47: late=False drops the half nudges; anchor=True copies the plain path outside M before the 449 and 224 steps.
        E57 (ablation ladder; the defaults reproduce E46/E47 exactly): `pre` = (n, eta) whole-image nudges before step 2;
        `g` = (n, eta, region_only) nudges at the guidance point after the push (None: none); `after` = (n, eta, region_only)
        nudges before step 4; `push_scale` 0 = no push; `copy_at` = levels before whose step the background is copied
        (only with anchor). With `pre`, the plain path is the plain student from the same noise, not the pushed path's step-2 state."""
        if g == "default":
            g = (2, 0.03, True) if late else None
        x = self.noise(seed)
        self._frame("before", "Start (noise)", 899, x)
        for k, t in ((1, 899), (2, 674)):
            if t == 674 and pre:
                x = self.nudge_n(row, x, 674, pre[0], pre[1], count)
                self._frame("half" if pre[1] < 0.05 else "full", "2 half nudges, whole image" if pre[1] < 0.05 else "2 full nudges, whole image", 674, x)
            x = self.student_step(row, x, t, self.student, count)
            self._frame("step", f"Step {k}", t - 225, x)
        inp = self.inputs449(row, x)
        self._frame("region", "Mark edit region", 449, inp["x449"], region=inp["M"])
        count["student_backwards"] += 1
        x = inp["x449"].to(torch.float16)
        if push_scale:
            m, scales = self.runa_network()
            push = predict(m, scales, SECOND, "both", inp, self.text[row["prompt"], row["category"]])
            x = (inp["x449"] + push_scale * push).to(torch.float16)
            self._frame("push", "Learned push", 449, x, region=inp["M"])
        M = inp["M"]

        def nudges(x: torch.Tensor, t: int, spec: tuple[int, float, bool]) -> torch.Tensor:
            y = self.nudge_n(row, x, t, spec[0], spec[1], count)
            if spec[2]:
                y = (x.float() + M * (y.float() - x.float())).to(torch.float16)
            half = spec[1] < 0.05
            self._frame(("half" if half else "full") + ("_fenced" if spec[2] else ""),
                        f"2 {'half' if half else 'full'} nudges, {'region only' if spec[2] else 'whole image'}", t, y, region=M)
            return y

        if g:
            x = nudges(x, 449, g)
        if pre and anchor:
            plain = self.noise(seed)
            for t in (899, 674):
                plain = self.student_step(row, plain, t, self.student, count)
        else:
            plain = inp["x449"].to(torch.float16)
        for t in (449, 224):
            if t == 224 and after:
                x = nudges(x, 224, after)
            if anchor:
                if t in copy_at:
                    x = (plain.float() + M * (x.float() - plain.float())).to(torch.float16)
                    if t == 224 or pre:  # at 449 the copy changes nothing unless the background was changed before G
                        self._frame("anchor", "Background copied back", t, x, region=M)
                if t == 449:
                    plain = self.student_step(row, plain, 449, self.student, count)
            x = self.student_step(row, x, t, self.student, count)
            if t == 449:
                self._frame("step", "Step 3", 224, x)
        return x

    def run_whole_push(self, row: dict[str, Any], seed: int, count: dict[str, int], run: str) -> torch.Tensor:
        """E58 2c: the learned push trained with the edit region set to the whole image, added (x0.75) after step 1 (run B)
        or step 2 (run A) with no edit region, then the remaining plain student steps."""
        text = self.text[row["prompt"], row["category"]]
        z = self.noise(seed)
        self._frame("before", "Start (noise)", 899, z)
        if run == "B":
            inp = self.inputs674(row, z)
            kind, key, t0, rest = FIRST, "x674", 674, (674, 449, 224)
        else:
            x = z
            for t in (899, 674):
                x = self.student_step(row, x, t, self.student, count)
            inp = self.inputs449(row, x)
            kind, key, t0, rest = SECOND, "x449", 449, (449, 224)
        count["student_backwards"] += 1
        whole = dict(inp, M=torch.ones_like(inp["M"]))
        m, scales = self.push_model(E58_MODELS, f"whole_{run.lower()}_s{self.replicate}", kind)
        x = (inp[key] + 0.75 * predict(m, scales, kind, "both", whole, text)).to(torch.float16)
        self._frame("push", "Learned push, whole image", t0, x)
        return self.finish(row, x, rest, count)

    def region_at(self, row: dict[str, Any], state: torch.Tensor, t: int) -> torch.Tensor:
        """Project edit region of the teacher's object attention at noise level t, plus the box (1x1x64x64)."""
        from guidance_benchmark.pixart.layout.guidance import box_mask
        from guidance_benchmark.pixart.response_unet.anchored import edit_region

        box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
        return torch.from_numpy(edit_region(self.attention_map(row, state, t), box64)).to(state.device)[None, None]

    def run_teacher_plain_anchor(self, row: dict[str, Any], seed: int, count: dict[str, int], times: tuple[int, ...],
                                 eta: float = 0.0, gr: float = 0.0, anchor: bool = True) -> torch.Tensor:
        """E54: a plain-guided teacher (one whole-image box nudge of strength eta before each step in `times`, as
        `sample_path`; or the spherical constraint at rate gr, as `run_teacher_sphere`) with its background kept.

        The unguided teacher from the same noise is run first. M = edit region of its object attention at the level just
        after the guided steps (674 for steps 1-5, 449 for steps 6-10), as the E42/E43 and E46 look-aheads. After each
        guided-path step whose new noise level is >= ANCHOR_LAST, the state outside M is copied from the unguided path;
        the last steps run free (E43 rule). anchor=False gives exactly the plain-guided teacher (tested)."""
        from guidance_benchmark.pixart.layout.guidance import nudge
        from guidance_benchmark.pixart.response_unet.wall import dsg_renoise

        _, objective, conditional, unconditional = self.functions(row)
        z = self.noise(seed)
        a = self.scheduler.alphas_cumprod.sqrt().to(z.device).float()
        s = (1 - self.scheduler.alphas_cumprod).sqrt().to(z.device).float()

        def step(x: torch.Tensor, t: int, g: torch.Tensor | None, active: bool) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                cond, _ = conditional(x, t, active)
                eps = unconditional(x, t)
                eps = eps + 4.5 * (cond - eps)
                clean = (x - s[t].to(x.dtype) * eps) / a[t].to(x.dtype)
                count["teacher_forwards"] += 2
                if t - 45 < 0:
                    return clean, clean
                if g is None:
                    return self.scheduler.add_noise(clean, eps, torch.full((len(x),), t - 45, device=x.device, dtype=torch.long)).to(x.dtype), clean
                return dsg_renoise(clean, eps, g, a[t - 45], s[t - 45], gr).to(x.dtype), clean

        M, plain = None, {}
        self._frame("before", "Start (noise)", 899, z, model="teacher")
        if anchor:
            u, t_region = z.clone(), times[-1] - 45
            plain[899] = u
            for t in range(899, ANCHOR_LAST, -45):
                u, _ = step(u, t, None, False)
                plain[t - 45] = u
            M = self.region_at(row, plain[t_region], t_region)
            self._frame("region", "Mark edit region (unguided look-ahead)", t_region, z, region=M, model="teacher")
        x, clean = z.clone(), z
        for n, t in enumerate(range(899, -1, -45), 1):
            g = None
            if t in times and eta > 0:
                x, info = nudge(x, lambda v: objective(v, t), eta)
                count["teacher_forwards"] += 1
                count["teacher_backwards"] = count.get("teacher_backwards", 0) + info["backwards"]
            if t in times and gr > 0:
                with torch.enable_grad():
                    v = x.detach().requires_grad_(True)
                    g = torch.autograd.grad(objective(v, t), v)[0].float()
                count["teacher_forwards"] += 1
            x, clean = step(x, t, g, t in times and eta > 0)
            if M is not None and t - 45 >= ANCHOR_LAST:
                u = plain[t - 45]
                x = (u.float() + M * (x.float() - u.float())).to(x.dtype)
                self._frame("step", f"Step {n}, background kept", t, clean=clean, region=M, model="teacher")
            else:
                self._frame("step", f"Step {n}", t, clean=clean, region=M, model="teacher")
            if not torch.isfinite(clean).all():
                raise AlgorithmFailure("nonfinite_sample")
        return clean

    def run_teacher_runa(self, row: dict[str, Any], seed: int, count: dict[str, int], anchor: bool = False, fence: bool = True) -> torch.Tensor:
        """E46 run-A matched teacher: steps 1-5 unguided; at 674 M from an unguided look-ahead to 449 (teacher attention at 449);
        one nudge (0.045) before each of steps 6-10 and 2 half nudges (0.03) at 449, all kept inside M.
        anchor: an unguided teacher run from the 674 state goes alongside, and the state outside M is copied from it
        after every step whose new noise level is >= ANCHOR_LAST.
        E54 fence=False (as E41 for run B): the steps 6-10 nudges act on the whole image; M is marked at 449 from the
        teacher's own attention, and only the 2 half nudges there are kept inside it."""
        if anchor and not fence:
            raise ValueError("the anchored run-A teacher is fenced")
        from guidance_benchmark.pixart.layout.guidance import box_mask, nudge
        from guidance_benchmark.pixart.response_unet.anchored import edit_region
        from guidance_benchmark.pixart.response_unet.oracle import WINDOW1

        predict_t, objective, _, _ = self.functions(row)
        x = self.noise(seed)
        a = self.scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
        sg = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
        M, u = None, None

        def step(v: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
            eps = predict_t(v, t)
            clean = (v - sg[t] * eps) / a[t]
            nxt = self.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=v.device, dtype=torch.long)).to(v.dtype) if t - 45 >= 0 else clean
            count["teacher_forwards"] += 2
            return nxt, clean

        def fenced(v: torch.Tensor, t: int, eta: float) -> torch.Tensor:
            y, info = nudge(v, lambda w: objective(w, t), eta)
            count["teacher_forwards"] += 1
            count["teacher_backwards"] = count.get("teacher_backwards", 0) + info["backwards"]
            return y if M is None else (v.float() + M * (y.float() - v.float())).to(v.dtype)

        clean = None
        self._frame("before", "Start (noise)", 899, x, model="teacher")
        for n, t in enumerate(range(899, -1, -45), 1):
            if t == 674 and fence:
                y = x
                with torch.no_grad():
                    for tp in WINDOW1:
                        y, _ = step(y, tp)
                box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
                M = torch.from_numpy(edit_region(self.attention_map(row, y, 449), box64)).to(x.device)[None, None]
                self._frame("region", "Mark edit region", t, x, region=M, model="teacher")
                if anchor:
                    u = x.clone()
            if t in WINDOW1:
                x = fenced(x, t, MATCHED_PUSH_ETA)
                self._frame("nudge_fenced" if fence else "nudge", "Nudge, region only" if fence else "Guidance nudge", t, x, region=M, model="teacher")
            if t == 449:
                if not fence:
                    M = self.region_at(row, x, 449)
                    self._frame("region", "Mark edit region", t, x, region=M, model="teacher")
                for _ in range(2):
                    x = fenced(x, t, 0.03)
                self._frame("half_fenced", "2 half nudges, region only", t, x, region=M, model="teacher")
            with torch.no_grad():
                x, clean = step(x, t)
                if u is not None and t - 45 >= ANCHOR_LAST:
                    u, cu = step(u, t)
                    x = (u.float() + M * (x.float() - u.float())).to(x.dtype)
                    self._frame("step", f"Step {n}, background kept", t, clean=(cu.float() + M * (clean.float() - cu.float())).to(clean.dtype), region=M, model="teacher")
                else:
                    self._frame("step", f"Step {n}", t, clean=clean, region=M, model="teacher")
            if not torch.isfinite(clean).all():
                raise AlgorithmFailure("nonfinite_sample")
        return clean

    def _frame(self, kind: str, label: str, t: int, x: torch.Tensor | None = None, clean: torch.Tensor | None = None,
               region: torch.Tensor | None = None, model: str = "student") -> None:
        """A23: optional animation hook; does nothing unless `frame_hook` is set (generation is unchanged)."""
        hook = getattr(self, "frame_hook", None)
        if hook is not None:
            hook(kind, label, t, x, clean, region, model)

    def run_teacher_sphere(self, row: dict[str, Any], seed: int, count: dict[str, int], times: tuple[int, ...], gr: float) -> torch.Tensor:
        """E51: the 20-step teacher (classifier-free guidance 4.5) whose re-noise direction at the window steps is bent
        toward the box-energy gradient and kept on its sphere (DSG Eqs. 14-15, `wall.dsg_renoise`). gr = 0 is the
        unguided teacher exactly."""
        from guidance_benchmark.pixart.response_unet.wall import dsg_renoise

        predict, objective, conditional, unconditional = self.functions(row)
        x = self.noise(seed)
        a = self.scheduler.alphas_cumprod.sqrt().to(x.device).float()
        s = (1 - self.scheduler.alphas_cumprod).sqrt().to(x.device).float()
        clean = x
        self._frame("before", "Start (noise)", 899, x, model="teacher")
        for t in range(899, -1, -45):
            g = None
            if gr > 0 and t in times:
                with torch.enable_grad():
                    v = x.detach().requires_grad_(True)
                    g = torch.autograd.grad(objective(v, t), v)[0].float()
                count["teacher_forwards"] += 1
            with torch.no_grad():
                cond, _ = conditional(x, t, False)
                uncond = unconditional(x, t)
                eps = uncond + 4.5 * (cond - uncond)
                clean = (x - s[t].to(x.dtype) * eps) / a[t].to(x.dtype)
                count["teacher_forwards"] += 2
                self._frame("step" if g is None else "sphere", f"Teacher step {(899 - t) // 45 + 1}", t, x, clean=clean, model="teacher")
                if t - 45 >= 0:
                    if g is None:
                        x = self.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
                    else:
                        x = dsg_renoise(clean, eps, g, a[t - 45], s[t - 45], gr).to(x.dtype)
        return clean

    def run_push(self, row: dict[str, Any], seed: int, method: str, count: dict[str, int]) -> torch.Tensor:
        if method[:3] == "win" and method[3:4] in ("B", "C", "D", "E") and method[4:5] == "_":  # E60: run-A recipe, shifted-window network
            self.window_net = method[3]
            try:
                return self.run_push(row, seed, method[5:], count)
            finally:
                self.window_net = None
        if method.startswith(("sphb_", "spha_")):  # E52/E53: same student recipe, spherical-teacher push network
            self.sphere_net = method[3]
            try:
                return self.run_push(row, seed, method[5:], count)
            finally:
                self.sphere_net = None
        if method in (RUNA_STUDENT, RUNA_ANCHOR, RUNA_NOLATE):
            return self.run_runa_student(row, seed, count, late=method != RUNA_NOLATE, anchor=method == RUNA_ANCHOR)
        if method in E54_ANCHOR:  # before the teacher_dsg_ prefix: these names carry an _anchor suffix
            times, eta, gr = E54_ANCHOR[method]
            return self.run_teacher_plain_anchor(row, seed, count, times, eta=eta, gr=gr)
        if method == TEACHER_RUNA_MATCHED:
            return self.run_teacher_runa(row, seed, count, fence=False)
        if method.startswith("teacher_box_s"):
            return self.run_teacher_runb_box(row, seed, count, times=box_window(method))
        if method.startswith("teacher_dsg_"):
            return self.run_teacher_sphere(row, seed, count, *sphere_params(method))
        if method in (TEACHER_RUNA_FENCED, TEACHER_RUNA_ANCHORED):
            return self.run_teacher_runa(row, seed, count, anchor=method == TEACHER_RUNA_ANCHORED)
        if method == TEACHER_RUNB_BOX:
            return self.run_teacher_runb_box(row, seed, count)
        if method in E56_ROWS:
            recipe, skip, copy = E56_ROWS[method]
            return self._run_combo(row, seed, recipe, count, skip=skip, copy_at=copy or (674, 449))
        if method in E57_ROWS or method in LAD_EXTRA:
            return self.run_runa_student(row, seed, count, **{**E57_ROWS, **LAD_EXTRA}[method])
        if method in E58_METHODS:
            return self.run_whole_push(row, seed, count, run=method[3])
        if method in E55_COPY and method != "combo_full_n2_e030_p075_rboth":
            return self._run_combo(row, seed, "combo_full_n2_e030_p075_rboth", count, copy_at=E55_COPY[method])
        if method == RUNB_ANCHOR:
            return self._run_combo(row, seed, "combo_full_n2_e030_p075_rboth", count, anchor224=True)
        if method in E49_SKIP:
            return self._run_combo(row, seed, "combo_full_n2_e030_p075_rboth", count, anchor224=True, skip=E49_SKIP[method])
        if method in (TEACHER_MATCHED, TEACHER_FENCED, TEACHER_ANCHORED):
            return self.run_teacher_matched(row, seed, count, fence_all=method == TEACHER_FENCED, anchor=method == TEACHER_ANCHORED)
        if method.startswith("combo_"):
            return self.run_combo(row, seed, method, count)
        z = self.noise(seed)
        inp = self.inputs674(row, z)
        count["student_backwards"] += 2
        if method == "oracle_ds":
            d = self.d_for(row, seed)
            delta = reconstruct(direction_target(d, inp["M"]), size_of(d, inp["M"]), inp["M"])
        elif method == "net_full":
            delta = self.first_push(row, inp, f"net_full_s{self.replicate}", "both")
        elif method in NET:
            delta = self.first_push(row, inp, NET[method][0] + "_s0", NET[method][1])
        elif method == "net_e28":
            delta = self.first_push(row, inp, f"net_full_s{self.replicate}", "both")
        elif method == "net_outcome":
            m, scales = self.push_model(E33_MODELS / f"outcome_s{self.replicate}", "best", FIRST)
            delta = predict(m, scales, FIRST, "both", inp, self.text[row["prompt"], row["category"]])
        elif method in ("net_base_all", "net_big_4k", "net_big_all"):
            name = {"net_base_all": "base_all_s0", "net_big_4k": "big_4k_s0", "net_big_all": f"big_all_s{self.replicate}"}[method]
            m, scales = self.push_model(E31_MODELS, name, FIRST)
            delta = predict(m, scales, FIRST, "both", inp, self.text[row["prompt"], row["category"]])
        elif method in ("net1", "net1_exact2", "net12"):
            delta = self.first_push(row, inp, frozen_first(), "both")
        else:
            raise ValueError("unregistered push method: " + method)
        xc = (inp["x674"] + delta).to(torch.float16)
        if method not in ("net1_exact2", "net12"):
            return self.finish(row, xc, (674, 449, 224), count)
        x449 = self.student_step(row, xc, 674, self.student, count)
        i449 = self.inputs449(row, x449)
        count["student_backwards"] += 1
        if method == "net1_exact2":
            d2 = self.teacher_pair(row, xc, WINDOW1, (row["image_id"], seed, "u449"))[0]
            delta2 = i449["M"] * d2
        else:
            m2, scales2 = self.push_model(E29_MODELS, f"net2_s{self.replicate}", SECOND)
            delta2 = predict(m2, scales2, SECOND, "both", i449, self.text[row["prompt"], row["category"]])
        return self.finish(row, (i449["x449"] + delta2).to(torch.float16), (449, 224), count)

    def generate_push(self, row: dict[str, Any], seed: int, method: str) -> tuple[np.ndarray, dict[str, Any]]:
        if not self.text[row["prompt"], row["category"]]["tokens"]:
            raise AlgorithmFailure("token_invalid")
        if method in ("tdm_plain", M1) or method.startswith(("b_dsg_", "gad_plain", "gad_m1_e")):
            return self.generate_e23(row, seed, method)
        if method.startswith(("tdm_m1_", "tdm_m2_")):  # E39 M1 ladder and initial-noise optimization (E22 code paths)
            from guidance_benchmark.pixart.response_unet.fresh import k_plan

            kmax, ks = k_plan((method,))
            return self.generate_e22(row, seed, method, None, None, 0.0, kmax, ks)
        if method in ("b_mask", CTL):
            return self.generate_e25(row, seed, method)
        if method == "mask2":
            return self.generate_e27(row, seed, method)
        z = self.noise(seed)
        count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
        _sync()
        start = time.perf_counter()
        pixels = self.decode(self.run_push(row, seed, method, count))
        _sync()
        self.validate_frozen()
        self.extra_cache.clear()
        return pixels, dict(count, end_to_end_seconds=time.perf_counter() - start, valid=True,
                            initial_noise_sha256=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())


def execute(root: Path, cfg: dict[str, Any], index: int, rows: list[dict[str, Any]], fingerprint: dict[str, Any], backend: Any,
            evaluate: Any, secondary: Any, stop: Callable[[], bool], seed: int, dev_bases: list[int], teacher: Store,
            featurize: Callable[[np.ndarray], np.ndarray], methods: tuple[str, ...], scene: bool = True) -> dict[str, Any]:
    backend.own_base, backend.dev_bases, backend.replicate, backend.models = seed, list(dev_bases), index, {}
    store = Store(root / "student", dict(fingerprint, scope="student"))
    for method in methods:
        gen = lambda row, s, guided, trace, m=method: backend.generate_push(row, s, m)
        collect_units(store, rows, [seed], (method,), gen, evaluate, secondary, stop)
    validate_store(root / "student", store.fingerprint, rows, [seed], methods)
    formal.check_teacher_pairing(store, teacher, rows, seed, methods)
    report = score(store, rows, seed, methods, teacher, cfg)
    ref, orig = masked_features(teacher, rows, seed, "reference", featurize), masked_features(teacher, rows, seed, "original", featurize)
    base = kid(orig, ref)
    for m in methods:
        mk = kid(masked_features(store, rows, seed, m, featurize), ref) - base
        S = None
        if scene and "tdm_plain" in methods:
            S = float(np.mean([scene_score(png(store.path(key(seed, r, m), ".png")), png(store.path(key(seed, r, "tdm_plain"), ".png")),
                                           backend.region(r, seed)["M"], r["box_xyxy_512"])["S"] for r in rows]))
        report[m]["per_seed"][0].update(masked_kid_excess=mk, scene_S=S)
    result = dict(status="replicate_completed", replicate=index, methods=report,
                  teacher=score(teacher, rows, seed, tuple(cfg["teacher_methods"]), teacher, cfg),
                  row_ids=[r["image_id"] for r in rows], method_list=list(methods))
    Store(root, fingerprint).freeze("replicate-report", result)
    return result


# ---------- decisions ----------

def _summary(reports: list[dict[str, Any]], methods: tuple[str, ...], cfg: dict[str, Any]) -> tuple[dict[str, Any], Callable[..., Any]]:
    summary, success = core.summarize(reports, methods, cfg)
    for m in methods:
        summary[m]["masked_kid_excess"] = float(np.mean([r["methods"][m]["per_seed"][0]["masked_kid_excess"] for r in reports]))
        vals = [r["methods"][m]["per_seed"][0].get("scene_S") for r in reports]
        summary[m]["scene_S"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return summary, success


def quality(s: dict[str, Any], cfg: dict[str, Any]) -> dict[str, bool]:
    return dict(clip=s["pooled_clip_ratio"] is not None and s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
                kid=s["kid_excess"] is not None and s["kid_excess"]["mean"] <= cfg["kid_allowance"],
                masked_kid=s["masked_kid_excess"] <= cfg["masked_kid_allowance"])


def _complete(reports: list[dict[str, Any]], methods: tuple[str, ...]) -> bool:
    return len(reports) == 3 and all(r.get("status") == "replicate_completed" and all(r["methods"][m]["complete"] for m in methods) for r in reports)


def decide28(reports: list[dict[str, Any]], cfg: dict[str, Any], fits: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, E28_METHODS):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, E28_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    iou = lambda m: summary[m]["pooled_iou_050"]
    q = {m: quality(summary[m], cfg) for m in E28_METHODS}

    def continue_rule(m: str) -> dict[str, Any]:
        vc = boot(m, CTL)
        checks = dict(beats_control=vc["lower95"] > 0, iou=iou(m) >= cfg["continue_iou"], quality=all(q[m].values()))
        return dict(passes=all(checks.values()), checks=checks, vs_control=vc)

    rule = continue_rule("net_full")
    flat = (iou("net_full") - iou("net_q") < cfg["flat_gain"]) and (iou("net_full") < iou(CTL) + cfg["flat_margin"])
    comparisons = {m: dict(vs_m1=boot(m, M1), vs_b_mask=boot(m, "b_mask"), vs_control=boot(m, CTL), quality=q[m])
                   for m in E28_METHODS if m not in ("tdm_plain", M1)}
    return dict(outcome="continue_to_stage3" if rule["passes"] and not flat else "stop_negative", continue_rule=rule, flat_curve=flat,
                curve={m: iou(m) for m in ("net_q", "net_h", "net_full")}, abl_none_rule=continue_rule("abl_none"),
                net_vs_oracle_ds=boot("net_full", "oracle_ds"), comparisons=comparisons, fits=fits, summary=summary)


def decide29(reports: list[dict[str, Any]], cfg: dict[str, Any], fits: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, E29_METHODS):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, E29_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    q = {m: quality(summary[m], cfg) for m in E29_METHODS}
    ok = lambda m: boot(m, M1)["lower95"] > 0 and all(q[m].values())
    selected = "net12" if ok("net12") else "net1" if ok("net1") else None
    comparisons = {m: dict(vs_m1=boot(m, M1), vs_b_mask=boot(m, "b_mask"), vs_control=boot(m, CTL), quality=q[m])
                   for m in E29_METHODS if m not in ("tdm_plain", M1)}
    return dict(outcome=f"proceed_with_{selected}" if selected else "stop_negative", selected=selected, comparisons=comparisons,
                first_network=frozen_first(), fits=fits, summary=summary)


def decide31(reports: list[dict[str, Any]], cfg: dict[str, Any], fits: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, E31_METHODS):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, E31_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    q = {m: quality(summary[m], cfg) for m in E31_METHODS}
    vs_m1 = boot("net_big_all", M1)
    ok = vs_m1["lower95"] > 0 and all(q["net_big_all"].values())
    comparisons = {m: dict(vs_m1=boot(m, M1), vs_b_mask=boot(m, "b_mask"), vs_control=boot(m, CTL), vs_e28=boot(m, "net_e28"), quality=q[m])
                   for m in E31_METHODS if m not in ("tdm_plain", M1)}
    return dict(outcome="success_continue_e29" if ok else "stop_negative", primary_vs_m1=vs_m1, primary_quality=q["net_big_all"],
                levers=dict(data=boot("net_base_all", "net_e28"), capacity=boot("net_big_4k", "net_e28"), both=boot("net_big_all", "net_e28")),
                comparisons=comparisons, fits=fits, summary=summary)


def decide32(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, E32_METHODS):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, E32_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    rows = {}
    for m in ("combo_late", "combo_full", "net_big_all"):
        q = quality(summary[m], cfg)
        vs = boot(m, M1)
        rows[m] = dict(beats_m1=bool(vs["lower95"] > 0 and all(q.values())), vs_m1=vs, vs_net=boot(m, "net_big_all"), quality=q)
    return dict(outcome={m: v["beats_m1"] for m, v in rows.items() if m != "net_big_all"}, methods=rows, summary=summary,
                scope="dev 64 × 3; two combinations, no multiplicity correction")


def decide33(reports: list[dict[str, Any]], cfg: dict[str, Any], train_reports: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, E33_METHODS):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, E33_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    q = quality(summary["net_outcome"], cfg)
    vs = boot("net_outcome", M1)
    return dict(outcome="success" if vs["lower95"] > 0 and all(q.values()) else "stop_negative", vs_m1=vs, quality=q,
                vs_net_big_all=boot("net_outcome", "net_big_all"), net_big_all_vs_m1=boot("net_big_all", M1),
                training=train_reports, summary=summary)


def select34(reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E34 rule: best pooled IoU≥0.5 among quality-passing configurations; ties → fewer nudges, then late."""
    if not _complete(reports, E34_METHODS):
        return dict(outcome="incomplete", selected=None)
    summary, success = _summary(reports, E34_METHODS, cfg)
    boot = lambda a, b: paired_bootstrap(success(a), success(b), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    rows = {}
    for m in E34_GRID:
        q = quality(summary[m], cfg)
        rows[m] = dict(iou=summary[m]["pooled_iou_050"], passes=all(q.values()), quality=q, vs_m1=boot(m, M1),
                       clip=summary[m]["pooled_clip_ratio"], kid=summary[m]["kid_excess"]["mean"], masked_kid=summary[m]["masked_kid_excess"])
    passing = [m for m in E34_GRID if rows[m]["passes"]]
    cost = lambda m: (parse_combo(m)["n"], parse_combo(m)["structure"] == "full")
    selected = max(passing, key=lambda m: (rows[m]["iou"], tuple(-c for c in cost(m)))) if passing else None
    return dict(outcome="selected" if selected else "stop_negative_no_quality_passing_config", selected=selected,
                configs=rows, m1_iou=summary[M1]["pooled_iou_050"], summary=summary, scope="dev tuning (64 × 3); selection is not a result")


def select35(reports: list[dict[str, Any]], e22_reports: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E35 Stage 1 rule on the E22 fresh rows (tuning): margins on every limit, beat E22 M1, best IoU; ties → lower masked KID."""
    if not _complete(reports, E35_GRID):
        return dict(outcome="incomplete", selected=None)
    for r, e in zip(reports, e22_reports):
        if r["row_ids"] != e["row_ids"]:
            raise ValueError("E35 tuning rows must match E22 fresh rows")
    summary, success = _summary(reports, E35_GRID, cfg)
    m1 = np.array([[v >= 0.5 for v in e["methods"][M1]["per_seed"][0]["per_image_iou"]] for e in e22_reports], dtype=float)
    mg = cfg["selection_margin"]
    rows = {}
    for m in E35_GRID:
        s = summary[m]
        vs = paired_bootstrap(success(m), m1, cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
        checks = dict(clip=s["pooled_clip_ratio"] >= cfg["selection_clip_minimum"], kid=s["kid_excess"]["mean"] <= mg * cfg["kid_allowance"],
                      masked_kid=s["masked_kid_excess"] <= mg * cfg["masked_kid_allowance"], beats_m1=vs["lower95"] > 0)
        rows[m] = dict(iou=s["pooled_iou_050"], eligible=all(checks.values()), checks=checks, vs_m1=vs, clip=s["pooled_clip_ratio"],
                       kid=s["kid_excess"]["mean"], masked_kid=s["masked_kid_excess"])
    eligible = [m for m in E35_GRID if rows[m]["eligible"]]
    selected = max(eligible, key=lambda m: (rows[m]["iou"], -rows[m]["masked_kid"])) if eligible else None
    return dict(outcome="selected" if selected else "stop_negative_no_eligible_config", selected=selected, configs=rows,
                m1_iou=float(m1.mean()), summary=summary, scope="tuning on E22 fresh rows (256 × 3); selection is not a result")


def decide35(reports: list[dict[str, Any]], method: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E35 Stage 2 rule: selected − M1 (same run, new rows) lower95 > 0 and the project quality limits."""
    methods = ("tdm_plain", M1, method)
    if not _complete(reports, methods):
        return dict(outcome="incomplete")
    summary, success = _summary(reports, methods, cfg)
    vs = paired_bootstrap(success(method), success(M1), cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    q = quality(summary[method], cfg)
    return dict(outcome="confirmed" if vs["lower95"] > 0 and all(q.values()) else "not_confirmed", vs_m1=vs, quality=q,
                m1_quality=quality(summary[M1], cfg), selected=method, summary=summary)


def decide36(confirm: dict[str, Any], ci: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E36 rule (fixed in the A15 spec): placement and CLIP/KID as E35, plus masked-KID non-inferiority to M1 by kid_ci."""
    method = cfg["method"]
    if confirm.get("selected") != method or "vs_m1" not in confirm:
        return dict(outcome="incomplete")
    if not ci.get("pipeline_valid"):
        return dict(outcome="invalid", reason="kid_ci pipeline checks failed", ci_checks={k: ci.get(k) for k in ("pipeline_max_cosine_gap", "masked_kid_reproduction_gap")})
    s = confirm["summary"][method]
    masked_vs = ci["masked_kid"][method]["vs_m1"]
    checks = dict(placement=confirm["vs_m1"]["lower95"] > 0, clip=s["pooled_clip_ratio"] >= cfg["clip_ratio_minimum"],
                  kid=s["kid_excess"]["mean"] <= cfg["kid_allowance"], background=masked_vs["upper95"] <= cfg["masked_kid_noninferiority_margin"])
    return dict(outcome="confirmed" if all(checks.values()) else "not_confirmed", checks=checks, method=method,
                placement_vs_m1=confirm["vs_m1"], masked_kid_vs_m1=masked_vs, kid_vs_m1=ci["kid"][method]["vs_m1"],
                pooled_iou_050={m: confirm["summary"][m]["pooled_iou_050"] for m in confirm["summary"]})


def select38(sets: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E38 Stage 1 rule over the 4 used row sets (tuning).

    Each set: reports = {method: [3 replicate reports holding it]}, m1_reports = [3 reports holding M1 per-image IoU],
    m1_masked = M1 masked KID (replicate mean). All report row orders within a set must agree.
    """
    for st in sets:
        ids = [r.get("row_ids") for r in st["m1_reports"]]
        for m in E38_CANDIDATES:
            if [r.get("row_ids") for r in st["reports"][m]] != ids:
                raise ValueError(f"E38 set {st['name']}: rows of {m} differ from M1's")
            if not _complete(st["reports"][m], (m,)):
                return dict(outcome="incomplete", selected=None)
    m1 = np.concatenate([np.array([[v >= 0.5 for v in r["methods"][M1]["per_seed"][0]["per_image_iou"]] for r in st["m1_reports"]], dtype=float)
                         for st in sets], axis=1)
    rows: dict[str, Any] = {}
    for m in E38_CANDIDATES:
        per_set, succ = [], []
        for st in sets:
            summary, success = _summary(st["reports"][m], (m,), cfg)
            sm = summary[m]
            per_set.append(dict(set=st["name"], iou=sm["pooled_iou_050"], clip=sm["pooled_clip_ratio"], kid=sm["kid_excess"]["mean"],
                                masked_kid=sm["masked_kid_excess"], m1_masked_kid=st["m1_masked"], delta_mask=sm["masked_kid_excess"] - st["m1_masked"]))
            succ.append(success(m))
        a = np.concatenate(succ, axis=1)
        vs = paired_bootstrap(a, m1, cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
        clip, kidv = float(np.mean([x["clip"] for x in per_set])), float(np.mean([x["kid"] for x in per_set]))
        dmask = float(np.mean([x["delta_mask"] for x in per_set]))
        checks = dict(clip=clip >= cfg["selection_clip_minimum"], kid=kidv <= cfg["selection_margin"] * cfg["kid_allowance"],
                      beats_m1=vs["lower95"] > 0, not_dirtier=dmask <= 0)
        rows[m] = dict(iou=float(a.mean()), vs_m1=vs, clip=clip, kid=kidv, delta_mask=dmask, eligible=all(checks.values()),
                       clearly_cleaner=all(checks.values()) and dmask <= cfg["clearly_cleaner_delta"], checks=checks, per_set=per_set)
    clean = [m for m in E38_CANDIDATES if rows[m]["clearly_cleaner"]]
    eligible = [m for m in E38_CANDIDATES if rows[m]["eligible"]]
    if clean:
        selected = max(clean, key=lambda m: (rows[m]["iou"], -rows[m]["delta_mask"]))
    elif eligible:
        selected = min(eligible, key=lambda m: rows[m]["delta_mask"])
    else:
        selected = None
    return dict(outcome="selected" if selected else "stop_negative_no_eligible_candidate", selected=selected,
                via="clearly_cleaner" if clean else "lowest_delta_mask" if eligible else None, candidates=rows,
                m1_iou=float(m1.mean()), scope="tuning on 1,024 used rows (4 sets × 256 × 3); selection is not a result")


def decide38(shards: list[list[dict[str, Any]]], ci: dict[str, Any], method: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E38 Stage 2 rule on the pooled 1,024 rows. shards[k] = the 3 replicate reports of shard k."""
    if len(shards) != cfg["confirm_shards"] or not all(_complete(sh, ("tdm_plain", M1, method)) for sh in shards):
        return dict(outcome="incomplete")
    if not ci.get("pipeline_valid"):
        return dict(outcome="invalid", reason="kid_ci pipeline checks failed",
                    ci_checks={k: ci.get(k) for k in ("pipeline_max_cosine_gap", "shard_masked_kid_reproduction_gap")})
    succ = {m: np.concatenate([_summary(sh, (m,), cfg)[1](m) for sh in shards], axis=1) for m in ("tdm_plain", M1, method)}
    vs = paired_bootstrap(succ[method], succ[M1], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    clip = {m: float(np.mean([_summary(sh, (m,), cfg)[0][m]["pooled_clip_ratio"] for sh in shards])) for m in ("tdm_plain", M1, method)}
    kid_point = ci["kid"][method]["point"]
    masked_vs = ci["masked_kid"][method]["vs_m1"]
    checks = dict(placement=vs["lower95"] > 0, clip=clip[method] >= cfg["clip_ratio_minimum"], kid=kid_point <= cfg["kid_allowance"],
                  background=masked_vs["upper95"] <= cfg["masked_kid_noninferiority_margin"])
    return dict(outcome="confirmed" if all(checks.values()) else "not_confirmed", checks=checks, method=method,
                placement_vs_m1=vs, pooled_iou_050={m: float(a.mean()) for m, a in succ.items()}, pooled_clip_ratio=clip,
                kid={m: ci["kid"][m] for m in ci["kid"]}, masked_kid={m: ci["masked_kid"][m] for m in ci["masked_kid"]}, masked_kid_vs_m1=masked_vs)


def decide39a(shards: list[list[dict[str, Any]]], ci: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E39 Part A checks (items 1-3) on the pooled 1,024 rows; shards[k] = the 3 replicate reports of shard k."""
    if len(shards) != cfg["a_shards"] or not all(_complete(sh, E39A_METHODS) for sh in shards):
        return dict(outcome="incomplete")
    if not ci.get("pipeline_valid"):
        return dict(outcome="invalid", reason="kid_ci pipeline checks failed")
    succ = {m: np.concatenate([_summary(sh, (m,), cfg)[1](m) for sh in shards], axis=1) for m in E39A_METHODS}
    summ = [_summary(sh, E39A_METHODS, cfg)[0] for sh in shards]
    mean = lambda m, f: float(np.mean([s[m][f] if not isinstance(s[m][f], dict) else s[m][f]["mean"] for s in summ]))
    latency = {m: mean(m, "generation_seconds_mean") for m in E39A_METHODS}
    boot = lambda a, b: paired_bootstrap(succ[a], succ[b], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    me = E39_METHOD
    slower = [v for v in E39_LADDER if latency[v] >= latency[me]]
    vs_ladder = {v: boot(me, v) for v in E39_LADDER}
    quality = dict(clip=mean(me, "pooled_clip_ratio") >= cfg["clip_ratio_minimum"], kid=ci["kid"][me]["point"] <= cfg["kid_allowance"],
                   background=ci["masked_kid"][me]["vs_m1"]["upper95"] <= cfg["masked_kid_noninferiority_margin"])
    if not slower:
        item1 = "matched_latency_not_reached"
    else:
        item1 = "matched_latency_confirmed" if all(vs_ladder[v]["lower95"] > 0 for v in slower) and all(quality.values()) else "not_confirmed"
    ablations = {a: dict(vs_method=boot(me, a), ablation_supported=boot(me, a)["lower95"] > 0) for a in E39_ABLATIONS}
    baselines = {b: dict(vs_method=boot(me, b), method_better=boot(me, b)["lower95"] > 0) for b in E39_BASELINES}
    gad = boot(E39_GAD[2], "gad_m1_e060")
    per = {m: dict(pooled_iou_050=float(succ[m].mean()), seconds=latency[m], pooled_clip_ratio=mean(m, "pooled_clip_ratio"),
                   kid_excess=mean(m, "kid_excess"), masked_kid_excess=mean(m, "masked_kid_excess")) for m in E39A_METHODS}
    return dict(outcome=item1, item1=dict(outcome=item1, method_seconds=latency[me], slower_variants=slower, vs_ladder=vs_ladder,
                                          quality=quality, masked_kid_vs=ci.get("masked_kid_vs", {})),
                item2=ablations, item3=dict(baselines=baselines, gad=dict(vs_gad_m1=gad, transfers_to_gad=gad["lower95"] > 0)),
                per_method=per, kid=ci["kid"], masked_kid=ci["masked_kid"])


def decide40(shards: list[list[dict[str, Any]]], ci: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Registered E40 rule: method passes the E36 quality rule and beats every quality-passing M1 variant at >= its latency."""
    if len(shards) != cfg["shards"] or not all(_complete(sh, E40_METHODS) for sh in shards):
        return dict(outcome="incomplete")
    if not ci.get("pipeline_valid"):
        return dict(outcome="invalid", reason="kid_ci pipeline checks failed")
    me = E39_METHOD
    succ = {m: np.concatenate([_summary(sh, (m,), cfg)[1](m) for sh in shards], axis=1) for m in E40_METHODS}
    summ = [_summary(sh, E40_METHODS, cfg)[0] for sh in shards]
    mean = lambda m, f: float(np.mean([s[m][f]["mean"] if isinstance(s[m][f], dict) else s[m][f] for s in summ]))
    latency = {m: mean(m, "generation_seconds_mean") for m in E40_METHODS}
    clip = {m: mean(m, "pooled_clip_ratio") for m in E40_METHODS}
    boot = lambda a, b: paired_bootstrap(succ[a], succ[b], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    method_quality = dict(clip=clip[me] >= cfg["clip_ratio_minimum"], kid=ci["kid"][me]["point"] <= cfg["kid_allowance"],
                          background=ci["masked_kid"][me]["vs_m1"]["upper95"] <= cfg["masked_kid_noninferiority_margin"])
    variants = {}
    for v in E40_LADDER:
        q = dict(clip=clip[v] >= cfg["clip_ratio_minimum"], kid=ci["kid"][v]["point"] <= cfg["kid_allowance"],
                 masked_kid=ci["masked_kid"][v]["point"] <= cfg["masked_kid_allowance"])
        vs = boot(me, v)
        variants[v] = dict(seconds=latency[v], pooled_iou_050=float(succ[v].mean()), clip=clip[v], kid=ci["kid"][v]["point"],
                           masked_kid=ci["masked_kid"][v]["point"], passes_quality=all(q.values()), quality=q,
                           at_least_as_slow=latency[v] >= latency[me], competitor=all(q.values()) and latency[v] >= latency[me],
                           method_vs=vs, method_beats=vs["lower95"] > 0, masked_kid_vs_method=ci.get("masked_kid_vs", {}).get(v))
    competitors = [v for v in E40_LADDER if variants[v]["competitor"]]
    ok = all(method_quality.values()) and all(variants[v]["method_beats"] for v in competitors)
    return dict(outcome="confirmed" if ok else "not_confirmed", competitors=competitors,
                note=None if competitors else "no M1 variant at >= equal latency passes quality",
                method=dict(seconds=latency[me], pooled_iou_050=float(succ[me].mean()), clip=clip[me], kid=ci["kid"][me]["point"],
                            masked_kid=ci["masked_kid"][me]["point"], quality=method_quality, masked_kid_vs_m1=ci["masked_kid"][me]["vs_m1"]),
                variants=variants, plain=dict(pooled_iou_050=float(succ["tdm_plain"].mean()), seconds=latency["tdm_plain"]))


def decide41(matched: list[list[dict[str, Any]]], method: list[list[dict[str, Any]]], cfg: dict[str, Any], tm: str = TEACHER_MATCHED) -> dict[str, Any]:
    """E41/E42/E43 descriptive comparison on the pooled E38 rows; matched[k] / method[k] = the 3 replicate reports of shard k."""
    me = E39_METHOD
    if len(matched) != len(method) or not all(_complete(a, (tm,)) and _complete(b, (me,)) for a, b in zip(matched, method)):
        return dict(outcome="incomplete")
    for a, b in zip(matched, method):
        if [r["row_ids"] for r in a] != [r["row_ids"] for r in b]:
            raise ValueError("E41 rows must match the E38 rows")
    succ = {tm: np.concatenate([_summary(a, (tm,), cfg)[1](tm) for a in matched], axis=1),
            me: np.concatenate([_summary(b, (me,), cfg)[1](me) for b in method], axis=1)}
    vs = paired_bootstrap(succ[tm], succ[me], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])

    def shard_mean(group: list[list[dict[str, Any]]], m: str) -> dict[str, float]:
        rows = [r["methods"][m]["per_seed"][0] for sh in group for r in sh]
        teacher_clip = [r["teacher"]["original"]["per_seed"][0]["clip"] for sh in group for r in sh]
        return dict(pooled_iou_050=float(succ[m].mean()), clip_ratio=float(sum(x["clip"] for x in rows) / sum(teacher_clip)),
                    kid_excess=float(np.mean([x["kid_excess"] for x in rows])), masked_kid_excess=float(np.mean([x["masked_kid_excess"] for x in rows])),
                    seconds=float(np.mean([x["generation_seconds_mean"] for x in rows])))

    reading = "teacher_better" if vs["lower95"] > 0 else "student_exceeds" if vs["upper95"] < 0 else "student_matches"
    return dict(outcome=reading, matched_minus_method=vs, teacher_matched=shard_mean(matched, tm), method=shard_mean(method, me),
                note="quality values are per-shard means computed identically for both (not the pooled kid_ci values)")


def decide30(reports: list[dict[str, Any]], e22_reports: list[dict[str, Any]], method: str, cfg: dict[str, Any]) -> dict[str, Any]:
    if not _complete(reports, (method,)):
        return dict(outcome="incomplete")
    for r, e in zip(reports, e22_reports):
        if r["row_ids"] != e["row_ids"]:
            raise ValueError("E30 rows must match E22 fresh rows")
    summary, success = _summary(reports, (method,), cfg)
    m1 = np.array([[v >= 0.5 for v in e["methods"][M1]["per_seed"][0]["per_image_iou"]] for e in e22_reports], dtype=float)
    vs = paired_bootstrap(success(method), m1, cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    q = quality(summary[method], cfg)
    return dict(outcome="confirmed" if vs["lower95"] > 0 and all(q.values()) else "not_confirmed", vs_m1=vs, quality=q,
                m1_pooled_iou_050=float(m1.mean()), summary=summary)
