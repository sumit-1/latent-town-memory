"""Control evaluation on a checkpoint (after Balestriero & LeCun's protocol).

Prediction loss per horizon k for:
  model          - the trained model
  zero           - predict 0 (= the episode-mean target, since targets are episode-centred)
  copy           - predict the current frame's target tokens (no dynamics, no memory)
  shuffled_mem   - model, but memory comes from a *different* episode (same frame/action input
                   to the predictor). If this is no worse than `model`, memory is unused.
  fresh_mem      - model, but memory is rebuilt from the current frame only (one recurrent step
                   from the initial slots). If no worse than `model`, recurrence is unused.
Also memory spread (share of variance that differs between memory tokens; 0 = all identical).

Usage: python -m tools.controls slot_v1 [n_eps]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from models.world import WorldModel

DEV = "cuda"


@torch.no_grad()
def run(name, n_eps=16):
    ck = torch.load(f"runs/{name}/ckpt.pt", map_location=DEV, weights_only=False)
    kind = ck["args"]["kind"]
    m = WorldModel(kind, target=ck["args"].get("target", "latent"),
                   horizons=tuple(int(k) for k in ck["args"].get("horizons", "1,2,4,8,16").split(","))).to(DEV).eval()
    m.load_state_dict(ck["model"])
    eps = list(np.load("runs/eval_cache_T200_n48.npz", allow_pickle=True)["eps"])[:n_eps]
    res = {}
    for i in range(0, n_eps, 8):
        batch = eps[i:i + 8]
        frames = torch.from_numpy(np.stack([e["frames"] for e in batch])).to(DEV)
        pa = torch.from_numpy(np.stack([e["prev_action"] for e in batch]).astype(np.int64)).to(DEV)
        act = torch.from_numpy(np.stack([e["action"] for e in batch]).astype(np.int64)).to(DEV)
        B, T = frames.shape[:2]
        with torch.autocast("cuda", torch.bfloat16):
            z = m.targets(frames).float()
            mem_all = m.core.rollout(frames, pa)  # (B,T,M,D)
            if kind == "slot":
                tok = m.core.enc(frames.flatten(0, 1)).view(B, T, 64, -1)
                init = m.core.initial(B * T)
                fresh = m.core.step(init, tok.flatten(0, 1), pa.flatten()).view(B, T, *mem_all.shape[2:])
        ts = torch.arange(4, T - max(m.horizons), 6, device=DEV)
        n = len(ts)
        mem = mem_all[:, ts].float()
        M, D = mem.shape[-2:]
        mem_f = mem.reshape(B * n, M, D)
        with torch.autocast("cuda", torch.bfloat16):
            cur_tok = m.core.enc(frames[:, ts].flatten(0, 1)).float()
        variants = {"model": mem_f, "shuffled_mem": mem.roll(1, 0).reshape(B * n, M, D)}
        if kind == "slot":
            variants["fresh_mem"] = fresh[:, ts].float().reshape(B * n, M, D)
        spread = ((mem_f - mem_f.mean(1, keepdim=True)).pow(2).mean() / mem_f.pow(2).mean()).item()
        res.setdefault("mem_spread", []).append(spread)
        for hid, k in enumerate(m.horizons, start=1):
            idx = ts[:, None] + torch.arange(k, device=DEV)
            acts = act[:, idx].reshape(B * n, k)
            tgt = z[:, ts + k].reshape(B * n, 64, -1)
            res.setdefault(("zero", k), []).append(F.smooth_l1_loss(torch.zeros_like(tgt), tgt).item())
            res.setdefault(("copy", k), []).append(F.smooth_l1_loss(z[:, ts].reshape(B * n, 64, -1), tgt).item())
            for vname, mv in variants.items():
                with torch.autocast("cuda", torch.bfloat16):
                    cc = z[:, ts].reshape(B * n, 64, -1) if m.target != "latent" else None
                    p = m.pred(mv, torch.full((B * n,), hid, device=DEV), acts, None, cur_tok, cc).float()
                res.setdefault((vname, k), []).append(F.smooth_l1_loss(p, tgt).item())
    rows = sorted({r for r, _ in (k for k in res if isinstance(k, tuple))},
                  key=["model", "zero", "copy", "shuffled_mem", "fresh_mem"].index)
    ks = m.horizons
    print(f"\n{name} @ step {ck['step']}   memory spread {np.mean(res['mem_spread']):.3f}")
    print(f"{'':14s}" + "".join(f"{'k=' + str(k):>8s}" for k in ks))
    out = {"run": name, "step": ck["step"], "mem_spread": float(np.mean(res["mem_spread"]))}
    for r in rows:
        vals = [float(np.mean(res[(r, k)])) for k in ks]
        out[r] = dict(zip(map(str, ks), vals))
        print(f"{r:14s}" + "".join(f"{v:8.3f}" for v in vals))
    with open(f"runs/{name}/controls.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    return out


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
