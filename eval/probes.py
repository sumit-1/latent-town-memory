"""Phase 2: frozen-model probes. "Did 3D emerge?"

Freeze the world model, roll out its memory on fresh training episodes, train small
attentive probes to convergence, test on the held-out eval set (unseen layouts + held-out
colour/object combos). Engine state is used only here, as probe labels.

Probes
  pose   : agent position (forward/right of the start pose, metres) + heading change
  count  : number of distinct objects seen so far
  object : for a seen object named by (type, colour), its CURRENT egocentric position
           (forward/right of the agent), reported by how long since it was last visible:
           in view / out of view < 50 steps / out of view >= 50 steps

Each metric is compared with a chance baseline that always guesses the training-set mean.

Usage: python -m eval.probes slot_v5 [--n_train 300]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.stream import generate_episode
from env.world import COLORS, ProcWorld, direction8
from models.world import WorldModel
from train.phase1_world import probe_targets

DEV = "cuda"
STRIDE = 4  # probe every 4th step


@torch.no_grad()
def memories(model, eps, bs=8, features="memory"):
    """Memory tokens at every STRIDE-th step: (n_eps, T/STRIDE, M, D) fp16 on CPU.
    features="encoder": the current frame's encoder tokens instead (probe sanity check)."""
    out = []
    for i in range(0, len(eps), bs):
        b = eps[i:i + bs]
        fr = torch.from_numpy(np.stack([e["frames"] for e in b])).to(DEV)
        pa = torch.from_numpy(np.stack([e["prev_action"] for e in b]).astype(np.int64)).to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            if features == "encoder":
                f = fr[:, ::STRIDE]
                m = model.core.enc(f.flatten(0, 1)).view(f.shape[0], f.shape[1], 64, -1)
            else:
                m = model.core.rollout(fr, pa)[:, ::STRIDE]
        out.append(m.half().cpu())
    return torch.cat(out)


def object_samples(eps):
    """(ep, t_idx, type, colour, fwd, right, bucket) for every seen object at every probed step."""
    rows = []
    for ei, e in enumerate(eps):
        vis = e["visible"]
        for ti, t in enumerate(range(0, len(vis), STRIDE)):
            seen = vis[: t + 1].any(0)
            for i in np.flatnonzero(seen):
                last = t - int(np.argmax(vis[: t + 1, i][::-1]))
                gap = t - last
                x, z, d = e["agent"][t]
                v = e["obj_pos"][t, i] - np.array([x, z])
                fwd = v[0] * math.cos(d) - v[1] * math.sin(d)
                right = v[0] * math.sin(d) + v[1] * math.cos(d)
                b = 0 if gap == 0 else (1 if gap < 50 else 2)
                rows.append((ei, ti, e["obj_type"][i], e["obj_color"][i], fwd, right, b))
    return np.array(rows, np.float32)


class Probe(nn.Module):
    def __init__(self, d, n_out, n_q=4, cond=False):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_q, d) * 0.02)
        self.cond = cond
        if cond:
            self.ty, self.co = nn.Embedding(3, d), nn.Embedding(len(COLORS), d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(n_q * d, 256), nn.GELU(), nn.Linear(256, n_out))

    def forward(self, mem, ty=None, co=None):
        q = self.q.expand(len(mem), -1, -1)
        if self.cond:
            q = q + (self.ty(ty) + self.co(co))[:, None]
        m = self.ln(mem.float())
        x, _ = self.attn(q, m, m, need_weights=False)
        return self.head(x.flatten(1))


def fit(probe, get_batch, n, iters=3000, bs=256):
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    rng = np.random.default_rng(0)
    for it in range(iters):
        idx = rng.integers(0, n, bs)
        x, y, extra = get_batch(idx)
        loss = F.smooth_l1_loss(probe(x, *extra), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return probe


@torch.no_grad()
def predict(probe, get_batch, n, bs=1024):
    out = []
    for i in range(0, n, bs):
        x, _, extra = get_batch(np.arange(i, min(i + bs, n)))
        out.append(probe(x, *extra).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--features", default="memory", choices=["memory", "encoder"])
    a = ap.parse_args()
    ck = torch.load(f"runs/{a.run}/ckpt.pt", map_location=DEV, weights_only=False)
    model = WorldModel(ck["args"]["kind"], target=ck["args"].get("target", "pixels"),
                       horizons=tuple(int(k) for k in ck["args"].get("horizons", "1,2,4,8,16").split(","))).to(DEV).eval()
    model.load_state_dict(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)

    cache = f"runs/probe_train_cache_n{a.n_train}.npz"
    if os.path.exists(cache):
        tr_eps = list(np.load(cache, allow_pickle=True)["eps"])
    else:
        print(f"generating {a.n_train} training episodes (cached for later runs)...", flush=True)
        env = ProcWorld(split="train")
        tr_eps = [generate_episode(s, 200, "train", env) for s in range(5_000_000, 5_000_000 + a.n_train)]
        np.savez(cache, eps=np.array(tr_eps, dtype=object))
    print(f"[{a.run} @ step {ck['step']}] probing", flush=True)
    ev_eps = list(np.load("runs/eval_cache_T200_n48.npz", allow_pickle=True)["eps"])
    print("rolling out memory...", flush=True)
    M = {"train": memories(model, tr_eps, features=a.features), "eval": memories(model, ev_eps, features=a.features)}
    E = {"train": tr_eps, "eval": ev_eps}
    nT = M["train"].shape[1]
    ts = np.arange(0, 200, STRIDE)
    d = M["train"].shape[-1]
    res = {"run": a.run, "step": ck["step"], "features": a.features}

    # ---------------- pose + count
    Y = {s: torch.from_numpy(np.stack([probe_targets(e["agent"], e["visible"], ts) for e in E[s]])) for s in E}
    Mf = {s: M[s].flatten(0, 1) for s in M}
    Yf = {s: Y[s].flatten(0, 1) for s in Y}
    tt = {s: np.tile(ts, len(E[s])) for s in E}
    mu = Yf["train"].mean(0)

    def gb(split):
        return lambda idx: (Mf[split][idx].to(DEV), Yf[split][idx].to(DEV), ())
    probe = fit(Probe(d, 5).to(DEV), gb("train"), len(Yf["train"]), a.iters)
    P = predict(probe, gb("eval"), len(Yf["eval"]))
    Ye = Yf["eval"].numpy()
    for name, m in (("t<50", tt["eval"] < 50), ("t>=150", tt["eval"] >= 150)):
        pe = np.linalg.norm(P[m, :2] - Ye[m, :2], axis=1).mean()
        pe0 = np.linalg.norm(mu[:2].numpy() - Ye[m, :2], axis=1).mean()
        dh = np.arctan2(P[m, 2], P[m, 3]) - np.arctan2(Ye[m, 2], Ye[m, 3])
        he = np.degrees(np.abs(np.arctan2(np.sin(dh), np.cos(dh)))).mean()
        dh0 = np.arctan2(mu[2], mu[3]).item() - np.arctan2(Ye[m, 2], Ye[m, 3])
        he0 = np.degrees(np.abs(np.arctan2(np.sin(dh0), np.cos(dh0)))).mean()
        ce = np.abs(P[m, 4] - Ye[m, 4]).mean()
        ce0 = np.abs(mu[4].item() - Ye[m, 4]).mean()
        res[f"pose[{name}]"] = dict(pos_err_m=float(pe), chance=float(pe0), head_err_deg=float(he),
                                    head_chance=float(he0), count_err=float(ce), count_chance=float(ce0))

    # ---------------- object location by visibility
    S = {s: object_samples(E[s]) for s in E}
    Ymu = S["train"][:, 4:6].mean(0)

    def gbo(split):
        s = S[split]
        def f(idx):
            r = s[idx]
            mem = M[split][r[:, 0].astype(int), r[:, 1].astype(int)].to(DEV)
            y = torch.from_numpy(r[:, 4:6]).to(DEV)
            return mem, y, (torch.from_numpy(r[:, 2]).long().to(DEV), torch.from_numpy(r[:, 3]).long().to(DEV))
        return f
    oprobe = fit(Probe(d, 2, cond=True).to(DEV), gbo("train"), len(S["train"]), a.iters)
    P = predict(oprobe, gbo("eval"), len(S["eval"]))
    se = S["eval"]
    for b, name in enumerate(["in_view", "out<50", "out>=50"]):
        m = se[:, 6] == b
        if not m.any():
            continue
        err = np.linalg.norm(P[m] - se[m, 4:6], axis=1).mean()
        err0 = np.linalg.norm(Ymu - se[m, 4:6], axis=1).mean()
        acc = np.mean([direction8(*p) == direction8(*y) for p, y in zip(P[m], se[m, 4:6])])
        res[f"object[{name}]"] = dict(n=int(m.sum()), pos_err_m=float(err), chance=float(err0), dir8_acc=float(acc),
                                      dir8_chance=1 / 8)

    print(json.dumps(res, indent=1))
    with open(f"runs/{a.run}/probes.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
