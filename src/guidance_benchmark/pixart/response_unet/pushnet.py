"""E28/E29 PushNet: predicts a masked teacher push (direction field + size) from student-side inputs.

Image inputs (64×64, RMS-normalized per channel) + T5 token cross-attention at the 8×8
bottleneck + FiLM from the object-token embedding. Targets (fixed by the E28 spec):
s = sqrt(Σ(M⊙d)² / (4ΣM)); T = avgpool2(M⊙d)/s. Reconstruction: U = M⊙up(P), rescaled to
unit RMS inside M; Δ = ŝ·U. Selection uses held-out training-pool prompts only.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FIRST = dict(fields=("x674", "clean", "nudge899", "nudge674", "attention", "box", "M"), nudges=("nudge899", "nudge674"))
SECOND = dict(fields=("x449", "clean", "nudge449", "attention", "box", "M"), nudges=("nudge449",))
CHANNELS = {"x674": 4, "x449": 4, "clean": 4, "nudge899": 4, "nudge674": 4, "nudge449": 4, "attention": 1, "box": 1, "M": 1}
VARIANTS = {"both": None, "none": (), "n899": ("nudge899",), "n674": ("nudge674",)}
WIDTHS = {"base": dict(width=(64, 128, 256, 256), attn_blocks=2), "big": dict(width=(128, 256, 512, 512), attn_blocks=4)}


# ---------- targets and reconstruction (pure) ----------

def size_of(d: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """d: (B,4,64,64); M: (B,1,64,64) → (B,)."""
    return ((M * d).square().sum((1, 2, 3)) / (4 * M.sum((1, 2, 3))).clamp_min(1e-8)).sqrt()


def direction_target(d: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(M * d, 2) / size_of(d, M).clamp_min(1e-8)[:, None, None, None]


def reconstruct(P: torch.Tensor, size: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    U = M * F.interpolate(P, scale_factor=2, mode="nearest")
    norm = (U.square().sum((1, 2, 3)) / (4 * M.sum((1, 2, 3))).clamp_min(1e-8)).sqrt().clamp_min(1e-8)
    return U / norm[:, None, None, None] * size[:, None, None, None]


def masked_cosine(P: torch.Tensor, T: torch.Tensor, M32: torch.Tensor) -> torch.Tensor:
    a, b = (P * M32).flatten(1), (T * M32).flatten(1)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


def explained(delta: torch.Tensor, d: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    return 1 - (M * (delta - d)).square().sum((1, 2, 3)) / (M * d).square().sum((1, 2, 3)).clamp_min(1e-12)


# ---------- model ----------

class Block(nn.Module):
    def __init__(self, cin: int, cout: int, text: int) -> None:
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.film = nn.Linear(text, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x)))
        scale, shift = self.film(obj).chunk(2, dim=1)
        h = self.n2(self.c2(h)) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.silu(h) + self.skip(x)


class PushNet(nn.Module):
    def __init__(self, in_channels: int, text_dim: int = 4096, width: tuple[int, ...] = (64, 128, 256, 256), heads: int = 8, attn_blocks: int = 2) -> None:
        super().__init__()
        w = width
        self.inp = nn.Conv2d(in_channels, w[0], 3, padding=1)
        self.enc = nn.ModuleList([Block(w[0], w[0], text_dim), Block(w[0], w[1], text_dim), Block(w[1], w[2], text_dim), Block(w[2], w[3], text_dim)])
        self.down = nn.ModuleList([nn.Conv2d(w[i], w[i], 3, stride=2, padding=1) for i in range(3)])
        self.tproj = nn.Linear(text_dim, w[3])
        self.attn = nn.ModuleList([nn.MultiheadAttention(w[3], heads, batch_first=True) for _ in range(attn_blocks)])
        self.anorm = nn.ModuleList([nn.LayerNorm(w[3]) for _ in range(attn_blocks)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[3], w[2], 2, stride=2), nn.ConvTranspose2d(w[2], w[1], 2, stride=2)])
        self.dec = nn.ModuleList([Block(2 * w[2], w[2], text_dim), Block(2 * w[1], w[1], text_dim)])
        self.head = nn.Conv2d(w[1], 4, 3, padding=1)
        self.size = nn.Sequential(nn.Linear(w[3] + text_dim, 256), nn.SiLU(), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor, text: torch.Tensor, text_mask: torch.Tensor, obj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h, obj)
            if i < 3:
                skips.append(h)
                h = self.down[i](h)
        b, c, hh, ww = h.shape
        q = h.flatten(2).transpose(1, 2)
        kv = self.tproj(text)
        for attn, norm in zip(self.attn, self.anorm):
            q = q + attn(norm(q), kv, kv, key_padding_mask=~text_mask.bool())[0]
        h = q.transpose(1, 2).reshape(b, c, hh, ww)
        pooled = h.mean((2, 3))
        for up, blk, skip in zip(self.up, self.dec, (skips[2], skips[1])):
            h = blk(torch.cat([up(h), skip], 1), obj)
        return self.head(h), self.size(torch.cat([pooled, obj], 1)).squeeze(1)


# ---------- data ----------

def load_examples(roots: list[Path], kind: dict[str, Any], target: str = "d") -> dict[str, Any]:
    """Flatten per-prompt files into examples; text kept per prompt (indexed). `target`: the file key of the push target (E60: d_B ... d_E)."""
    fields = kind["fields"]
    images, d, meta, pidx, idx = {f: [] for f in fields}, [], [], [], []
    text, tmask, obj_tokens = [], [], []
    for root in roots:
        for f in sorted((root / "prompts").glob("*.npz")):
            z = np.load(f)
            p = len(text)
            text.append(z["text"])
            tmask.append(z["text_mask"])
            obj_tokens.append(z["object_tokens"])
            for e in range(len(z[target])):
                for k in fields:
                    a = z[k][e]
                    images[k].append(a if a.ndim == 3 else a[None])
                d.append(z[target][e])
                meta.append(z["meta"][e])
                pidx.append(p)
                idx.append(int(z["index"]))
    return dict(images={k: np.stack(v) for k, v in images.items()}, d=np.stack(d), meta=np.stack(meta), prompt=np.array(pidx),
                index=np.array(idx), text=np.stack(text), text_mask=np.stack(tmask), object_tokens=np.stack(obj_tokens))


def whole_image(data: dict[str, Any]) -> dict[str, Any]:
    """E58: the edit region becomes the whole image, so the target, loss and reconstruction cover every pixel
    (the region input channel is all ones, as it is at generation). Same examples as the E31/E45 networks."""
    images = dict(data["images"], M=np.ones_like(data["images"]["M"]))
    return dict(data, images=images)


def object_embedding(text: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    w = tokens.float()
    return (text.float() * w[:, :, None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)


def assemble(data: dict[str, Any], rows: np.ndarray, kind: dict[str, Any], variant: str, scales: dict[str, float], device: str) -> tuple[torch.Tensor, ...]:
    keep = VARIANTS[variant]
    chans = []
    for f in kind["fields"]:
        a = torch.from_numpy(data["images"][f][rows].astype(np.float32)).to(device) / scales[f]
        if f in kind["nudges"] and keep is not None and f not in keep:
            a = torch.zeros_like(a)
        chans.append(a)
    p = data["prompt"][rows]
    text = torch.from_numpy(data["text"][p].astype(np.float32)).to(device)
    tmask = torch.from_numpy(data["text_mask"][p]).to(device)
    obj = object_embedding(text, torch.from_numpy(data["object_tokens"][p]).to(device))
    d = torch.from_numpy(data["d"][rows].astype(np.float32)).to(device)
    M = torch.from_numpy(data["images"]["M"][rows].astype(np.float32)).to(device)
    return torch.cat(chans, 1), text, tmask, obj, d, M


def channel_scales(data: dict[str, Any], rows: np.ndarray, kind: dict[str, Any]) -> dict[str, float]:
    return {f: float(np.sqrt(np.mean(np.square(data["images"][f][rows].astype(np.float32)))) + 1e-6) for f in kind["fields"]}


def loss_terms(model: PushNet, batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, text, tmask, obj, d, M = batch
    P, logs = model(x, text, tmask, obj)
    T, s = direction_target(d, M), size_of(d, M)
    cos = masked_cosine(P, T, F.avg_pool2d(M, 2))
    return (1 - cos).mean() + (logs - s.clamp_min(1e-8).log()).square().mean(), cos, logs


# ---------- training ----------

def split(data: dict[str, Any], n_pool: int, fraction: float, heldout_range: list[int] | None = None, train_max: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Held-out = last 10% of the pool (E28) or a fixed index range (E31); `train_max` limits training prompts to index < train_max."""
    from guidance_benchmark.pixart.response_unet.pushdata import held_out

    if heldout_range:
        held = np.array([heldout_range[0] <= int(i) <= heldout_range[1] for i in data["index"]])
    else:
        held = np.array([held_out(int(i), n_pool) for i in data["index"]])
    train_prompts = sorted({int(i) for i, h in zip(data["index"], held) if not h and (train_max is None or int(i) < train_max)})
    keep = set(train_prompts[: int(round(len(train_prompts) * fraction))])
    train = np.array([i for i, (pi, h) in enumerate(zip(data["index"], held)) if not h and int(pi) in keep])
    return train, np.where(held)[0]


def train(data: dict[str, Any], kind: dict[str, Any], variant: str, fraction: float, seed: int, n_pool: int, cfg: dict[str, Any], device: str = "cuda",
          width: str = "base", train_max: int | None = None) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, ho = split(data, n_pool, fraction, cfg.get("heldout_range"), train_max)
    scales = channel_scales(data, tr, kind)
    model = PushNet(sum(CHANNELS[f] for f in kind["fields"]), **WIDTHS[width]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    best, best_state, history, bad = float("inf"), None, [], 0
    for epoch in range(cfg["max_epochs"]):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), cfg["batch"]):
            loss = loss_terms(model, assemble(data, order[i:i + cfg["batch"]], kind, variant, scales, device))[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
        held = evaluate_loss(model, data, ho, kind, variant, scales, cfg["batch"], device)
        history.append(held)
        if held < best:
            best, best_state, bad = held, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return dict(model=model, scales=scales, history=history, best_epoch=int(np.argmin(history)), best_heldout_loss=best,
                train_examples=len(tr), heldout_examples=len(ho))


@torch.no_grad()
def evaluate_loss(model: PushNet, data: dict[str, Any], rows: np.ndarray, kind: dict[str, Any], variant: str, scales: dict[str, float], batch: int, device: str) -> float:
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(rows), batch):
        r = rows[i:i + batch]
        total += float(loss_terms(model, assemble(data, r, kind, variant, scales, device))[0]) * len(r)
        n += len(r)
    return total / max(n, 1)


@torch.no_grad()
def fit_check(model: PushNet, data: dict[str, Any], kind: dict[str, Any], variant: str, scales: dict[str, float], n_pool: int, alpha: float, batch: int = 64, device: str = "cuda",
              heldout_range: list[int] | None = None) -> dict[str, Any]:
    """Held-out cosine / explained energy / size ratio for the network and reference predictors."""
    _, ho = split(data, n_pool, 1.0, heldout_range)
    model.eval()
    out: dict[str, list[float]] = {f"{p}_{m}": [] for p in ("net", "zero", "scalar_nudge", "other_noise") for m in ("cosine", "explained", "size_ratio")}
    partner = other_noise_partner(data)
    nudge = kind["nudges"][0]
    for i in range(0, len(ho), batch):
        r = ho[i:i + batch]
        x, text, tmask, obj, d, M = assemble(data, r, kind, variant, scales, device)
        P, logs = model(x, text, tmask, obj)
        s, T, M32 = size_of(d, M), direction_target(d, M), F.avg_pool2d(M, 2)
        delta = reconstruct(P, logs.exp(), M)
        g = torch.from_numpy(data["images"][nudge][r].astype(np.float32)).to(device) * alpha * M
        preds = dict(net=(P, delta), zero=(torch.zeros_like(T), torch.zeros_like(d)), scalar_nudge=(F.avg_pool2d(g, 2), g))
        po = np.array([partner.get(int(j), -1) for j in r])
        has = po >= 0
        for name, (dirn, dl) in preds.items():
            out[f"{name}_cosine"] += masked_cosine(dirn, T, M32).tolist()
            out[f"{name}_explained"] += explained(dl, d, M).tolist()
            out[f"{name}_size_ratio"] += (size_of(dl, M) / s.clamp_min(1e-8)).tolist()
        if has.any():
            do = torch.from_numpy(data["d"][po[has]].astype(np.float32)).to(device)
            dd, MM = d[torch.from_numpy(has).to(device)], M[torch.from_numpy(has).to(device)]
            out["other_noise_cosine"] += masked_cosine(direction_target(do, MM), direction_target(dd, MM), F.avg_pool2d(MM, 2)).tolist()
            out["other_noise_explained"] += explained(MM * do, dd, MM).tolist()
            out["other_noise_size_ratio"] += (size_of(do, MM) / size_of(dd, MM).clamp_min(1e-8)).tolist()
    return {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v)) if v else None for k, v in out.items()}


def other_noise_partner(data: dict[str, Any]) -> dict[int, int]:
    """Example → example with the same prompt and box type but the other noise."""
    key = {}
    for e, (p, m) in enumerate(zip(data["prompt"], data["meta"])):
        key[(int(p), int(m[1]), int(m[0]))] = e
    return {e: key[(int(p), int(m[1]), 1 - int(m[0]))] for e, (p, m) in enumerate(zip(data["prompt"], data["meta"])) if (int(p), int(m[1]), 1 - int(m[0])) in key}


def fit_alpha(data: dict[str, Any], rows: np.ndarray, kind: dict[str, Any]) -> float:
    g = data["images"][kind["nudges"][0]][rows].astype(np.float32)
    M = data["images"]["M"][rows].astype(np.float32)
    d = data["d"][rows].astype(np.float32)
    num, den = float((M * g * M * d).sum()), float(np.square(M * g).sum())
    return num / max(den, 1e-12)


def save(path: Path, result: dict[str, Any], meta: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=result["model"].state_dict(), scales=result["scales"], meta=meta), path / "model.pt")
    (path / "train.json").write_text(json.dumps(dict({k: v for k, v in result.items() if k != "model"}, **meta), indent=2))


def load_model(path: Path, kind: dict[str, Any], device: str = "cuda") -> tuple[PushNet, dict[str, float], dict[str, Any]]:
    blob = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
    model = PushNet(sum(CHANNELS[f] for f in kind["fields"]), **WIDTHS[blob["meta"].get("width", "base")])
    model.load_state_dict(blob["state"])
    return model.to(device).eval(), blob["scales"], blob["meta"]


@torch.no_grad()
def predict(model: PushNet, scales: dict[str, float], kind: dict[str, Any], variant: str, inputs: dict[str, torch.Tensor], text: dict[str, Any], device: str = "cuda") -> torch.Tensor:
    """Generation-time push Δ (1,4,64,64) from live student inputs (each (1,C,64,64))."""
    keep = VARIANTS[variant]
    chans = []
    for f in kind["fields"]:
        a = inputs[f].float().to(device) / scales[f]
        if f in kind["nudges"] and keep is not None and f not in keep:
            a = torch.zeros_like(a)
        chans.append(a)
    emb = text["embeddings"].float().to(device)
    mask = text["mask"].to(device)
    tok = torch.zeros((1, emb.shape[1]), device=device)
    tok[0, list(text["tokens"])] = 1
    P, logs = model(torch.cat(chans, 1), emb, mask, object_embedding(emb, tok))
    return reconstruct(P, logs.exp(), inputs["M"].float().to(device))


def parse_runs(text: str) -> list[tuple[str, ...]]:
    """'+'-separated name:fraction:seed:variant[:width:data] entries (width base|big, data all|4k; default base, all).
    Commas are rejected: SGE `qsub -v` splits on them."""
    if "," in text:
        raise ValueError("use '+' between runs; qsub -v truncates comma lists")
    runs = []
    for spec in (x for x in text.split("+") if x):
        r = spec.split(":")
        if len(r) == 4:
            r += ["base", "all"]
        if len(r) != 6 or r[3] not in VARIANTS or r[4] not in WIDTHS or r[5] not in ("all", "4k"):
            raise ValueError("bad run list: " + text)
        runs.append(tuple(r))
    if not runs:
        raise ValueError("bad run list: " + text)
    return runs


def main() -> None:
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("first", "second"), required=True)
    ap.add_argument("--runs", required=True, help="'+'-separated list of name:fraction:seed:variant (qsub -v splits on commas)")
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--unit", choices=("e28", "e29", "e31", "e45", "e52", "e53", "e58", "e60"), default=None, help="default: e28 for first, e29 for second")
    ap.add_argument("--window", choices=("B", "C", "D", "E"), default=None, help="E60: which shifted teacher window's target to train on")
    args = ap.parse_args()
    from guidance_benchmark.pixart.response_unet import pushdata
    from guidance_benchmark.pixart.student_response.formal import load

    unit_tag = args.unit or ("e28" if args.stage == "first" else "e29")
    unit = Path({"e28": "experiments/E28-first-push-network", "e29": "experiments/E29-second-push-network", "e31": "experiments/E31-larger-push-network",
                 "e45": "experiments/E45-run-a-push", "e52": "experiments/E52-sphere-runb-push",
                 "e53": "experiments/E53-sphere-runa-push", "e58": "experiments/E58-whole-image-push", "e60": "experiments/E60-shifted-window-students"}[unit_tag])
    approval = load(unit / "approval.json")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if commit != args.expected_commit or approval.get("status") != f"approved_{unit.name[:3].lower()}" or "train" not in approval.get("modes", []):
        raise PermissionError("approved immutable checkout and training approval required")
    cfg = load(unit / "config.json")
    kind = FIRST if args.stage == "first" else SECOND
    root = pushdata.OUT if args.stage == "first" else pushdata.OUT2
    roots = [root / f"shard-{k}" for k in range(6)]
    if unit_tag == "e45":
        if args.stage != "second":
            raise ValueError("E45 trains the run-A (second-stage) push")
        roots = [pushdata.OUT45 / f"shard-{k}" for k in range(cfg["data_shards"])]
    if unit_tag in ("e52", "e53"):
        if args.stage != ("first" if unit_tag == "e52" else "second"):
            raise ValueError("E52 trains a first-stage push, E53 a second-stage (run-A) push")
        roots = [(pushdata.OUT52 if unit_tag == "e52" else pushdata.OUT53) / f"shard-{k}" for k in range(cfg["data_shards"])]
    if unit_tag in ("e31", "e58") and args.stage == "first":
        roots += [pushdata.OUT / f"ext-shard-{k}" for k in range(cfg["ext_shards"])]
    if unit_tag == "e58" and args.stage == "second":
        roots = [pushdata.OUT45 / f"shard-{k}" for k in range(cfg["data_shards"])]
    target, out = "d", Path(f"results/{unit.name}/models")
    if unit_tag == "e60":
        if args.stage != "second" or args.window is None:
            raise ValueError("E60 trains a second-stage (449) push for one window: --stage second --window B|C|D|E")
        roots = [pushdata.OUT60 / f"shard-{k}" for k in range(cfg["data_shards"])]
        target, out = "d_" + args.window, out / args.window
    elif args.window is not None:
        raise ValueError("--window is only for E60")
    data = load_examples(roots, kind, target)
    if unit_tag == "e58":
        data = whole_image(data)
    for name, fraction, seed, variant, width, scope in parse_runs(args.runs):
        if (out / name / "model.pt").exists():
            continue
        t0 = time.perf_counter()
        train_max = cfg.get("m3_prompts") if scope == "4k" else None
        result = train(data, kind, variant, float(fraction), int(seed), cfg["n_pool"], cfg, width=width, train_max=train_max)
        tr, _ = split(data, cfg["n_pool"], float(fraction), cfg.get("heldout_range"), train_max)
        alpha = fit_alpha(data, tr, kind)
        meta = dict(name=name, fraction=float(fraction), seed=int(seed), variant=variant, width=width, data=scope, stage=args.stage, unit=unit_tag,
                    commit=commit, job_id=os.environ.get("JOB_ID"), seconds=time.perf_counter() - t0, alpha=alpha)
        meta["fit"] = fit_check(result["model"], data, kind, variant, result["scales"], cfg["n_pool"], alpha, heldout_range=cfg.get("heldout_range"))
        save(out / name, result, meta)


if __name__ == "__main__":
    main()
