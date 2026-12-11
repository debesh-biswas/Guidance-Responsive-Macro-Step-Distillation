"""A16: step-by-step traces of how each method generates an image (visualisation only, no claims).

Every frame is the decoded clean estimate x0 at that moment. Nudges, half-strength nudges and the learned push
each get a frame after they are applied, plus a change map (RMS latent change per position, 32 x 32) showing which
part of the image they touched. Each traced generation is checked against the project generator for the same row
and noise; the check result is stored with the trace.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROWS = (541911, 529649, 400554)  # E38 qualitative-slide rows: polar bear, cat, truck
METHODS = ("teacher_unguided", "teacher_guided", "teacher_matched", "teacher_fenced", "student_unguided", "student_self_guidance", "ours")
TEACHER_STEPS = tuple(range(899, -1, -45))
STUDENT_STEPS = (899, 674, 449, 224)
WINDOW0 = (899, 854, 809, 764, 719)
RUNB_ARM = "window-0-0.30"  # A28: run-B box teacher (= pusheval.run_teacher_runb_box)
TABLE_ARM = "window-1-0.30"  # A18: the guided teacher in the results table (E10 best one-stretch setting)


def change_map(before: torch.Tensor, after: torch.Tensor) -> list[list[float]]:
    """RMS change over latent channels, average-pooled to 32 x 32."""
    d = (after.float() - before.float()).square().mean(1, keepdim=True).sqrt()
    return F.avg_pool2d(d, 2)[0, 0].cpu().numpy().round(5).tolist()


def grid32(m: torch.Tensor) -> list[list[float]]:
    return F.avg_pool2d(m.float(), 2)[0, 0].cpu().numpy().round(4).tolist()


class Recorder:
    """Collects frames for one (row, method) trace; images are written to disk, metadata kept for trace.json."""

    def __init__(self, out: Path, decode: Callable[[torch.Tensor], np.ndarray]) -> None:
        self.out, self.decode, self.frames = out, decode, []
        out.mkdir(parents=True, exist_ok=True)

    def add(self, kind: str, label: str, step: int, clean: torch.Tensor, change: list | None = None, region: list | None = None) -> None:
        i = len(self.frames)
        Image.fromarray(self.decode(clean.to(torch.float16))).save(self.out / f"{i:02d}.png")
        self.frames.append(dict(index=i, kind=kind, label=label, step=step, file=f"{i:02d}.png", change=change, region=region))


def teacher_trace(be: Any, row: dict[str, Any], seed: int, rec: Recorder, guided: bool, arm_name: str = TABLE_ARM, arm: Any = None) -> torch.Tensor:
    from guidance_benchmark.pixart.layout.guidance import nudge

    from guidance_benchmark.pixart.layout.protocol import arm_named

    arm = arm_named(arm_name) if arm is None else arm
    predict, objective, _, _ = be.functions(row)
    a = be.scheduler.alphas_cumprod.sqrt().to("cuda")
    s = (1 - be.scheduler.alphas_cumprod).sqrt().to("cuda")
    x = be.noise(seed)
    a, s = a.to(x.dtype), s.to(x.dtype)
    clean = None
    for n, t in enumerate(TEACHER_STEPS):
        if guided and t in arm.times:
            with torch.no_grad():
                eps = predict(x, t)
            rec.add("before", f"Teacher step {n + 1} of 20: before the nudge", t, (x - s[t] * eps) / a[t])
            y, _ = nudge(x, lambda v: objective(v, t), arm.local_strength)
            with torch.no_grad():
                eps = predict(y, t)
            rec.add("nudge", f"Teacher step {n + 1}: box-guidance nudge applied (whole image)", t, (y - s[t] * eps) / a[t], change_map(x, y))
            x = y
        with torch.no_grad():
            eps = predict(x, t)
            clean = (x - s[t] * eps) / a[t]
            if t - 45 >= 0:
                x = be.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
        rec.add("step", f"Teacher step {n + 1} of 20", t, clean)
    return clean


def matched_teacher_trace(be: Any, row: dict[str, Any], seed: int, rec: Recorder, fence_all: bool = False) -> torch.Tensor:
    """Frame-by-frame copy of PushEvalBackend.run_teacher_matched: E41 (unfenced main guidance) or, with fence_all,
    E42 (edit region from an unguided pre-pass to 674 after the 899 nudges; every later nudge fenced to it)."""
    from guidance_benchmark.pixart.layout.guidance import box_mask, nudge
    from guidance_benchmark.pixart.response_unet.anchored import edit_region
    from guidance_benchmark.pixart.response_unet.pusheval import MATCHED_PUSH_ETA

    predict, objective, _, _ = be.functions(row)
    x = be.noise(seed)
    a = be.scheduler.alphas_cumprod.sqrt().to(x.device).to(x.dtype)
    sg = (1 - be.scheduler.alphas_cumprod).sqrt().to(x.device).to(x.dtype)
    M = None

    def clean_of(v: torch.Tensor, t: int) -> torch.Tensor:
        with torch.no_grad():
            return (v - sg[t] * predict(v, t)) / a[t]

    def guided(x: torch.Tensor, t: int, eta: float, region: torch.Tensor | None, label: str, kind: str) -> torch.Tensor:
        y, _ = nudge(x, lambda v: objective(v, t), eta)
        y = y if region is None else (x.float() + region * (y.float() - x.float())).to(x.dtype)
        rec.add(kind, label, t, clean_of(y, t), change_map(x, y), None if region is None else grid32(region))
        return y

    clean = None
    for n, t in enumerate(TEACHER_STEPS):
        if t == 899:
            rec.add("before", "Teacher start: its first guess from pure noise", t, clean_of(x, t))
            for k in range(2):
                x = guided(x, t, 0.03, None, f"Half-strength nudge {k + 1} of 2 (whole image)", "half")
            if fence_all:
                y = x
                with torch.no_grad():
                    for tp in WINDOW0:
                        ep = predict(y, tp)
                        y = be.scheduler.add_noise((y - sg[tp] * ep) / a[tp], ep, torch.full((1,), tp - 45, device=y.device, dtype=torch.long)).to(y.dtype)
                box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
                M = torch.from_numpy(edit_region(be.attention_map(row, y), box64)).to(x.device)[None, None]
                rec.add("region", "Edit region marked from an unguided look-ahead to step 6", t, clean_of(x, t), region=grid32(M))
        if t in WINDOW0:
            if fence_all:
                x = guided(x, t, MATCHED_PUSH_ETA, M, f"Teacher step {n + 1}: the guidance our push copies, at 75% strength, edit region only", "nudge_fenced")
            else:
                x = guided(x, t, MATCHED_PUSH_ETA, None, f"Teacher step {n + 1}: the guidance our push copies, at 75% strength (whole image)", "nudge")
        if t == 674 and not fence_all:
            box64 = box_mask(row["box_xyxy_512"], grid=64).reshape(64, 64).numpy()
            M = torch.from_numpy(edit_region(be.attention_map(row, x), box64)).to(x.device)[None, None]
            rec.add("region", "Edit region marked from the teacher's attention", t, clean_of(x, t), region=grid32(M))
        if t in (674, 449):
            for k in range(2):
                x = guided(x, t, 0.03, M, f"Half-strength nudge {k + 1} of 2, edit region only", "half_fenced")
        with torch.no_grad():
            eps = predict(x, t)
            clean = (x - sg[t] * eps) / a[t]
            if t - 45 >= 0:
                x = be.scheduler.add_noise(clean, eps, torch.full((1,), t - 45, device=x.device, dtype=torch.long)).to(x.dtype)
        rec.add("step", f"Teacher step {n + 1} of 20", t, clean)
    return clean


def student_clean(be: Any, row: dict[str, Any], x: torch.Tensor, t: int) -> torch.Tensor:
    a, s = be.coefficients(x.device)
    with torch.no_grad():
        eps = be.forward(row, x, t, False)[0]
    return (x.float() - s[t] * eps.float()) / a[t]


def student_trace(be: Any, row: dict[str, Any], seed: int, rec: Recorder, mode: str) -> torch.Tensor:
    """mode: unguided | self (2 x eta 0.06 at 899/674/449, whole image) | ours (E38 method)."""
    from guidance_benchmark.pixart.response_unet import pusheval
    from guidance_benchmark.pixart.response_unet.pushnet import FIRST, predict
    from guidance_benchmark.pixart.response_unet.wall import constrained_update

    def nudge(x: torch.Tensor, t: int, eta: float) -> torch.Tensor:
        return constrained_update(x, be.grad(row, x, t, be.student)[1], eta, "none")

    count = dict(student_forwards=0, student_backwards=0, teacher_forwards=0)
    x = be.noise(seed)
    names = {899: "first", 674: "second", 449: "third", 224: "fourth"}
    if mode == "ours":
        rec.add("before", "Start: the student's first guess from pure noise", 899, student_clean(be, row, x, 899))
        for k in range(2):
            y = nudge(x, 899, 0.03)
            rec.add("half", f"Half-strength nudge {k + 1} of 2 (whole image)", 899, student_clean(be, row, y, 899), change_map(x, y))
            x = y
        inp = be.inputs674(row, x)
        x674 = inp["x674"].to(torch.float16)
        M = inp["M"]
        rec.add("step", "After the student's first step", 674, student_clean(be, row, x674, 674))
        rec.add("region", "Edit region marked: the box plus where the object word is attended", 674, student_clean(be, row, x674, 674), region=grid32(M))
        m, scales = be.push_model(pusheval.E31_MODELS, f"big_all_s{be.replicate}", FIRST)
        push = predict(m, scales, FIRST, "both", inp, be.text[row["prompt"], row["category"]])
        x = (inp["x674"] + 0.75 * push).to(torch.float16)
        rec.add("push", "Learned push added (75% strength, inside the edit region)", 674, student_clean(be, row, x, 674), change_map(x674, x), grid32(M))
        for t in (674, 449):
            # As in PushEvalBackend._run_combo: both nudges are taken in sequence, then their combined change is kept
            # only inside the edit region (one fence per pair).
            y = x
            for _ in range(2):
                y = nudge(y, t, 0.03)
            y = (x.float() + M * (y.float() - x.float())).to(torch.float16)
            rec.add("half_fenced", "2 half-strength nudges, change kept only inside the edit region", t, student_clean(be, row, y, t), change_map(x, y), grid32(M))
            x = y
            x = be.student_step(row, x, t, be.student, count)
            nxt = STUDENT_STEPS[STUDENT_STEPS.index(t) + 1]
            rec.add("step", f"After the student's {names[t]} step", nxt, student_clean(be, row, x, nxt))
        final = be.student_step(row, x, 224, be.student, count)
        rec.add("final", "Final image", 0, final)
        return final
    for t in STUDENT_STEPS:
        rec.add("before", f"Before the student's {names[t]} step", t, student_clean(be, row, x, t))
        if mode == "self" and t != 224:
            for k in range(2):
                y = nudge(x, t, 0.06)
                rec.add("full", f"Full-strength nudge {k + 1} of 2 (whole image)", t, student_clean(be, row, y, t), change_map(x, y))
                x = y
        x = be.student_step(row, x, t, be.student, count)
    rec.add("final", "Final image", 0, x)
    return x


def reference_pixels(be: Any, row: dict[str, Any], seed: int, method: str) -> np.ndarray:
    """The project generator's image for the same row and noise (fidelity check)."""
    from guidance_benchmark.pixart.layout.guidance import sample_path

    if method in ("teacher_matched", "teacher_fenced"):
        return be.decode(be.run_teacher_matched(row, seed, dict(student_forwards=0, student_backwards=0, teacher_forwards=0), fence_all=method == "teacher_fenced"))
    if method.startswith("teacher"):
        predict, objective, conditional, unconditional = be.functions(row)
        from guidance_benchmark.pixart.layout.protocol import arm_named

        arm = arm_named({"teacher_guided": TABLE_ARM, "teacher_runb_box": RUNB_ARM}.get(method, "unguided"))
        clean, _ = sample_path(be.noise(seed), be.scheduler, conditional, unconditional, objective, arm.times, arm.local_strength)
        return be.decode(clean)
    name = {"student_unguided": "tdm_plain", "student_self_guidance": "tdm_m1_s899-674-449_n2_e060", "ours": "combo_full_n2_e030_p075_rmask"}[method]
    return be.generate_push(row, seed, name)[0]


def run(root: Path, be: Any, rows: list[dict[str, Any]], base_seed: int, methods: tuple[str, ...] = METHODS) -> dict[str, Any]:
    from guidance_benchmark.pixart.response.protocol import noise_seed

    out: dict[str, Any] = dict(status="replicate_completed", rows=[], checks={})
    for row in rows:
        seed = noise_seed("development", base_seed, row)
        entry = dict(image_id=row["image_id"], prompt=row["prompt"], category=row["category"], box=row["box_xyxy_512"], methods={})
        for method in methods:
            rec = Recorder(root / str(row["image_id"]) / method, be.decode)
            if method == "teacher_runb_box":
                final = teacher_trace(be, row, seed, rec, guided=True, arm_name=RUNB_ARM)
            elif method in ("teacher_matched", "teacher_fenced"):
                final = matched_teacher_trace(be, row, seed, rec, fence_all=method == "teacher_fenced")
            elif method.startswith("teacher"):
                final = teacher_trace(be, row, seed, rec, guided=method == "teacher_guided")
            else:
                final = student_trace(be, row, seed, rec, {"student_unguided": "unguided", "student_self_guidance": "self", "ours": "ours"}[method])
            traced = be.decode(final.to(torch.float16))
            ref = reference_pixels(be, row, seed, method)
            diff = float(np.abs(traced.astype(np.float32) - ref.astype(np.float32)).mean())
            out["checks"][f"{row['image_id']}/{method}"] = dict(mean_abs_pixel_difference=diff, matches=diff <= 1.0)
            entry["methods"][method] = rec.frames
        out["rows"].append(entry)
    out["all_match"] = all(v["matches"] for v in out["checks"].values())
    (root / "trace.json").write_text(json.dumps(out))
    return out


A23_METHODS = ("teacher_runa_fenced", "teacher_runa_anchored", "teacher_anchored", "runa_push_p075", "runa_push_p075_anchor",
               "runa_push_p075_nolate", "combo_full_n2_e030_p075_rboth_a224", "combo_early_n2_e030_p075", "combo_late_n2_e030_p075_rmask")
A30_ROWS = (541911, 558436)  # A30: the deck's two animation prompts (polar bear, fire hydrant)
A30_METHODS = ("teacher_dsg_w1_g010", "teacher_dsg_w0_g005", "spha_runa_push_p075", "spha_runa_push_p075_anchor", "spha_runa_push_p075_nolate",
               "sphb_combo_full_n2_e030_p075_rmask", "sphb_combo_full_n2_e030_p075_rboth_a224", "sphb_combo_early_n2_e030_p075",
               "sphb_combo_late_n2_e030_p075_rmask", "sphb_combo_full_n0_e030_p075")
A27_ROWS = (558436,)  # fire hydrant: first of the 8 random A-vs-B grid prompts (seed 7), where run A duplicates the object
A27_METHODS = ("runa_push_p075", "runa_push_p075_anchor", "runa_push_p075_nolate", "combo_full_n2_e030_p075_rmask",
               "combo_full_n2_e030_p075_rboth_a224", "combo_early_n2_e030_p075", "combo_late_n2_e030_p075_rmask", "combo_full_n0_e030_p075")
NUDGE_KINDS = ("half", "half_fenced", "nudge", "nudge_fenced", "push", "anchor")


def hooked_trace(be: Any, row: dict[str, Any], seed: int, method: str, rec: Recorder) -> torch.Tensor:
    """A23: record frames through the generator's own `_frame` hook; returns the final clean latent."""
    predict = be.functions(row)[0] if method.startswith("teacher") else None
    prev: dict[str, Any] = dict(x=None)

    def hook(kind: str, label: str, t: int, x: Any, clean: Any, region: Any, model: str) -> None:
        if clean is None:
            if model == "student":
                clean = student_clean(be, row, x.to(torch.float16), t)  # some states are kept in float32 (e.g. x449)
            else:
                ac = be.scheduler.alphas_cumprod.to(x.device)
                xh = x.to(torch.float16)
                with torch.no_grad():
                    clean = (xh - (1 - ac[t]).sqrt().to(xh.dtype) * predict(xh, t)) / ac[t].sqrt().to(xh.dtype)
        change = change_map(prev["x"], x) if kind in NUDGE_KINDS and x is not None and prev["x"] is not None else None
        prev["x"] = x
        rec.add(kind, label, t, clean, change, grid32(region) if region is not None else None)

    be.frame_hook = hook
    try:
        out = be.run_push(row, seed, method, dict(student_forwards=0, student_backwards=0, teacher_forwards=0))
    finally:
        be.frame_hook = None
    if not method.startswith("teacher"):
        rec.add("final", "Step 4", 0, out)
    return out


def run23(root: Path, be: Any, rows: list[dict[str, Any]], base_seed: int, methods: tuple[str, ...] = A23_METHODS) -> dict[str, Any]:
    from guidance_benchmark.pixart.response.protocol import noise_seed

    out: dict[str, Any] = dict(status="replicate_completed", rows=[], checks={})
    for row in rows:
        seed = noise_seed("development", base_seed, row)
        entry = dict(image_id=row["image_id"], prompt=row["prompt"], category=row["category"], box=row["box_xyxy_512"], methods={})
        for method in methods:
            rec = Recorder(root / str(row["image_id"]) / method, be.decode)
            final = hooked_trace(be, row, seed, method, rec)
            traced = be.decode(final.to(torch.float16))
            ref = be.decode(be.run_push(row, seed, method, dict(student_forwards=0, student_backwards=0, teacher_forwards=0)).to(torch.float16))
            diff = float(np.abs(traced.astype(np.float32) - ref.astype(np.float32)).mean())
            out["checks"][f"{row['image_id']}/{method}"] = dict(mean_abs_pixel_difference=diff, matches=diff <= 1.0)
            entry["methods"][method] = rec.frames
        out["rows"].append(entry)
    out["all_match"] = all(v["matches"] for v in out["checks"].values())
    (root / "trace.json").write_text(json.dumps(out))
    return out


A28_TRACE = ("teacher_unguided", "teacher_guided", "teacher_runb_box", "teacher_fenced", "student_unguided", "student_self_guidance")
A28_HOOKED = ("teacher_runa_fenced", "teacher_runa_anchored", "teacher_anchored")


def run28(root: Path, be: Any, rows: list[dict[str, Any]], base_seed: int) -> dict[str, Any]:
    """A28: the teacher-slide and baseline traces for the A27 row (A16-style and A23-style methods, merged)."""
    a = run(root, be, rows, base_seed, A28_TRACE)
    b = run23(root, be, rows, base_seed, A28_HOOKED)
    for ra, rb in zip(a["rows"], b["rows"]):
        ra["methods"].update(rb["methods"])
    out = dict(status="replicate_completed", rows=a["rows"], checks={**a["checks"], **b["checks"]})
    out["all_match"] = all(v["matches"] for v in out["checks"].values())
    (root / "trace.json").write_text(json.dumps(out))
    return out


# A31: generation strips for the paper. Main window D; window comparison A-F. Rows: a fixed-seed draw of test prompts.
A31_SEED, A31_COUNT = 31, 8
A31_WINDOWS = {"A": (1, 5), "B": (2, 6), "C": (3, 7), "D": (4, 8), "E": (5, 9), "F": (6, 10)}
# our method per window: (full method, full method + background copied back), as in the paper tables
A31_OURS = {"A": ("combo_full_n2_e030_p075_rmask", "combo_full_n2_e030_p075_rboth_c449"), "F": ("ladA_6", "ladA_7_6"),
            **{w: (f"win{w}_ladA_6", f"win{w}_ladA_7_6") for w in "BCDE"}}
A31_PUSH_ONLY = "winD_runa_push_p075_nolate"  # window D: learned push only, no nudges
A31_BASELINES = ("teacher_unguided", "student_unguided", "student_self_guidance")


def a31_rows(image_ids: Any) -> list[int]:
    """The A31 candidate rows: A31_COUNT test prompts drawn with a fixed seed (registered before the run)."""
    import random

    return sorted(random.Random(A31_SEED).sample(sorted(image_ids), A31_COUNT))


def window_arm(w: str) -> Any:
    """Teacher box guidance in window w: 0.30 spread over its 5 steps (0.06 per step), as `run_teacher_runb_box`."""
    from guidance_benchmark.pixart.layout.protocol import Arm
    from guidance_benchmark.pixart.response_unet.pusheval import box_window

    a, b = A31_WINDOWS[w]
    return Arm(f"box-s{a}-{b}", "window", -1, 0.30, box_window(f"teacher_box_s{a}_{b}"))


def a31_hooked() -> tuple[str, ...]:
    return (A31_PUSH_ONLY, *(m for w in "ABCDEF" for m in A31_OURS[w]))


# A32 (user, 2026-12-11): the deck's two busier examples, chosen by hand (not drawn), plus every window-D ablation row
A32_ROWS = (558436, 541911)  # fire hydrant (A27), polar bear (A16)


def a32_ladder() -> tuple[str, ...]:
    """Window D ablation rows not already in `a31_hooked`: the E61 ladder, push + nudges right after, and no push."""
    from guidance_benchmark.pixart.response_unet import pusheval

    have = set(a31_hooked())
    return tuple(m for m in (*pusheval.E61_METHODS["D"], "winD_runa_push_p075", "ladA_2b") if m not in have)


def run31(root: Path, be: Any, rows: list[dict[str, Any]], base_seed: int, extra: tuple[str, ...] = ()) -> dict[str, Any]:
    """A31: baselines (A16 tracer), the guided teacher in every window, and the hooked student methods; each traced
    final image is checked against an untraced run of the same method, row and noise (mean pixel difference <= 1)."""
    from guidance_benchmark.pixart.response.protocol import noise_seed

    a = run(root, be, rows, base_seed, A31_BASELINES)
    b = run23(root, be, rows, base_seed, a31_hooked() + tuple(extra))
    out = dict(status="replicate_completed", rows=a["rows"], checks={**a["checks"], **b["checks"]})
    for ra, rb in zip(out["rows"], b["rows"]):
        ra["methods"].update(rb["methods"])
    for ra, row in zip(out["rows"], rows):
        seed = noise_seed("development", base_seed, row)
        for w, (lo, hi) in A31_WINDOWS.items():
            method = f"teacher_window_{w}"
            rec = Recorder(root / str(row["image_id"]) / method, be.decode)
            final = teacher_trace(be, row, seed, rec, guided=True, arm=window_arm(w))
            traced = be.decode(final.to(torch.float16))
            ref = be.decode(be.run_push(row, seed, f"teacher_box_s{lo}_{hi}", dict(student_forwards=0, student_backwards=0, teacher_forwards=0)).to(torch.float16))
            diff = float(np.abs(traced.astype(np.float32) - ref.astype(np.float32)).mean())
            out["checks"][f"{row['image_id']}/{method}"] = dict(mean_abs_pixel_difference=diff, matches=diff <= 1.0)
            ra["methods"][method] = rec.frames
    out["all_match"] = all(v["matches"] for v in out["checks"].values())
    (root / "trace.json").write_text(json.dumps(out))
    return out
