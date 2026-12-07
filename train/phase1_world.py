"""Phase 1: self-supervised world model (vision only) + online probes for monitoring.

Losses (no engine state used):
  * action-conditioned multi-horizon latent prediction, k in {1,2,4,8,16}: from memory at t
    and actions a_t..a_{t+k-1}, predict EMA-target tokens of frame t+k. Long horizons with
    turning force recall of out-of-view content (the revisit pressure).
  * start-view recall: from memory at t, predict target tokens of frame 0.

Monitoring only (detached, never trains the world model): attentive probes from memory to
  pose relative to start (dx, dz, heading) and number of objects seen so far.

Usage:  python -m train.phase1_world --kind slot --steps 2500 --name slot_v0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data.stream import StreamPool, generate_episode
from models.world import WorldModel, cosine_ema

DEV = "cuda"


# ----------------------------------------------------------------------------- probes
def probe_targets(ep_agent, ep_vis, ts):
    """Pose of the agent at t in the start frame + #objects seen up to t. Engine state: probes only."""
    x0, z0, h0 = ep_agent[0]
    out = []
    seen_cum = np.maximum.accumulate(ep_vis, axis=0).sum(1)
    for t in ts:
        x, z, h = ep_agent[t]
        dx, dz = x - x0, z - z0
        f = dx * math.cos(h0) - dz * math.sin(h0)
        r = dx * math.sin(h0) + dz * math.cos(h0)
        dh = h - h0
        out.append([f, r, math.sin(dh), math.cos(dh), seen_cum[t]])
    return np.array(out, np.float32)


class AttnProbe(nn.Module):
    def __init__(self, d=256, n_out=5, n_q=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_q, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(n_q * d, n_out)

    def forward(self, mem, block=None):
        m = self.ln(mem)
        x, _ = self.attn(self.q.expand(len(m), -1, -1), m, m, key_padding_mask=block, need_weights=False)
        return self.head(x.flatten(1))


def probe_metrics(pred, tgt):
    pos_err = torch.linalg.norm(pred[:, :2] - tgt[:, :2], dim=1)
    h_err = torch.rad2deg(torch.abs(torch.atan2(
        torch.sin(torch.atan2(pred[:, 2], pred[:, 3]) - torch.atan2(tgt[:, 2], tgt[:, 3])),
        torch.cos(torch.atan2(pred[:, 2], pred[:, 3]) - torch.atan2(tgt[:, 2], tgt[:, 3])))))
    cnt_err = torch.abs(pred[:, 4] - tgt[:, 4])
    return pos_err, h_err, cnt_err


# ----------------------------------------------------------------------------- data
def to_batch(eps):
    frames = torch.from_numpy(np.stack([e["frames"] for e in eps])).to(DEV, non_blocking=True)
    prev_a = torch.from_numpy(np.stack([e["prev_action"] for e in eps]).astype(np.int64)).to(DEV)
    act = torch.from_numpy(np.stack([e["action"] for e in eps]).astype(np.int64)).to(DEV)
    return frames, prev_a, act


def sample_ts(B, T, n, max_k, rng):
    return torch.from_numpy(np.stack([np.sort(rng.choice(T - max_k, n, replace=False)) for _ in range(B)])).to(DEV)


# ----------------------------------------------------------------------------- losses
def svreg(x, n_dirs=64, floor=1.0):
    """Sliced variance floor (Ren et al.): along random unit directions u, the std of x.u
    over the sample axis (dim -2) must stay >= floor. x: (..., N, D)."""
    u = F.normalize(torch.randn(x.shape[-1], n_dirs, device=x.device), dim=0)
    std = (x.float() @ u).std(dim=-2)
    return F.relu(floor - std).pow(2).mean()


def spread_of(mem):
    """Share of memory variance that differs between memory tokens (0 = all identical)."""
    m = mem.float()
    return (m - m.mean(1, keepdim=True)).pow(2).mean() / m.pow(2).mean()


REG = {"var_global": 0.1, "var_spatial": 0.1, "slot_div": 1.0, "slot_floor": 0.1}


# ----------------------------------------------------------------------------- object recall (aux)
OBJ_SCALE = 4.0  # metres -> target units
POLAR = False    # aux target as bearing unit vector + log distance (town: landmarks 10-70 m away)


def obj_targets(eps, ts, J, rng):
    """For each query step (row b*n+j), up to J objects already seen by t: (row, type, colour,
    fwd/S, right/S, bucket) with the object's CURRENT egocentric position. bucket 0 in view,
    1 out of view < 50 steps, 2 out of view >= 50. Engine state = supervision for this aux loss."""
    rows = []
    n = ts.shape[1]
    for bi, (e, tt) in enumerate(zip(eps, ts.cpu().numpy())):
        vis = e["visible"]
        Tn, No = vis.shape
        idx = np.where(vis, np.arange(Tn)[:, None], -1)
        last = np.maximum.accumulate(idx, axis=0)  # last visible step (or -1)
        for j, t in enumerate(tt):
            cand = np.flatnonzero(last[t] >= 0)
            if not len(cand):
                continue
            x, z, d = e["agent"][t]
            c, sn = math.cos(d), math.sin(d)
            for i in rng.choice(cand, min(J, len(cand)), replace=False):
                v = e["obj_pos"][t, i] - np.array([x, z])
                gap = t - last[t, i]
                rows.append((bi * n + j, e["obj_type"][i], e["obj_color"][i],
                             (v[0] * c - v[1] * sn) / OBJ_SCALE, (v[0] * sn + v[1] * c) / OBJ_SCALE,
                             0 if gap == 0 else (1 if gap < 50 else 2)))
    return np.array(rows, np.float32).reshape(-1, 6)


class ObjHead(nn.Module):
    """Query memory with (type, colour) -> current egocentric position of that object."""

    def __init__(self, d=256, n_q=4, n_types=3, n_colors=6, n_out=2):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_q, d) * 0.02)
        self.ty, self.co = nn.Embedding(n_types, d), nn.Embedding(n_colors, d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(n_q * d, 256), nn.GELU(), nn.Linear(256, n_out))

    def forward(self, mem, ty, co, block=None):
        q = self.q.expand(len(mem), -1, -1) + (self.ty(ty) + self.co(co))[:, None]
        m = self.ln(mem.float())
        x, _ = self.attn(q, m, m, key_padding_mask=block, need_weights=False)
        return self.head(x.flatten(1))


def obj_loss(head, mem_f, blk_f, rows):
    r = torch.from_numpy(rows).to(DEV)
    ri = r[:, 0].long()
    pred = head(mem_f[ri], r[:, 1].long(), r[:, 2].long(), blk_f[ri] if blk_f is not None else None).float()
    tgt = r[:, 3:5]
    if POLAR:
        d = tgt.norm(dim=1).clamp_min(1e-3)
        loss = F.smooth_l1_loss(pred[:, :2], tgt / d[:, None]) + F.smooth_l1_loss(pred[:, 2], torch.log(d * OBJ_SCALE))
        pos = F.normalize(pred[:, :2], dim=1) * torch.exp(pred[:, 2].clamp(-3, 6))[:, None] / OBJ_SCALE
    else:
        loss, pos = F.smooth_l1_loss(pred, tgt), pred
    err = torch.linalg.norm(pos - tgt, dim=1) * OBJ_SCALE
    return loss, err, r[:, 5], _dir8(pos) == _dir8(tgt)


def _dir8(v):
    """(fwd, right) -> 8-way egocentric sector, same convention as env.world.direction8."""
    ang = torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])) % 360
    return (((ang + 22.5) % 360) // 45).long()


def world_loss(model, frames, prev_a, act, ts, tgt):
    """Returns total loss, per-horizon losses, memory tokens at ts (for probes), mem key block."""
    B, n = ts.shape
    mem, block = model.core(frames, prev_a, ts)
    M, D = mem.shape[-2:]
    mem_f = mem.reshape(B * n, M, D)
    blk_f = block.reshape(B * n, M) if block is not None else None
    bi = torch.arange(B, device=DEV)[:, None].expand(B, n)
    # online tokens of the current frame -> residual "copy" path of the predictor
    cur = frames[bi, ts].flatten(0, 1)
    cur_tok = checkpoint(model.core.enc, cur, use_reentrant=False) if torch.is_grad_enabled() else model.core.enc(cur)
    losses = {}
    total = 0.0
    Dt = tgt.shape[-1]
    # copy path: the current frame in target space (pixels: it is just the current observation)
    cur_copy = tgt[bi, ts].reshape(B * n, 64, Dt).float() if model.target != "latent" else None
    for hid, k in enumerate(model.horizons, start=1):
        aidx = ts[..., None] + torch.arange(k, device=DEV)  # (B,n,k)
        acts = act[bi[..., None].expand_as(aidx), aidx].reshape(B * n, k)
        target = tgt[bi, ts + k].reshape(B * n, 64, Dt)
        pred = model.pred(mem_f, torch.full((B * n,), hid, device=DEV), acts, blk_f, cur_tok, cur_copy)
        l = F.smooth_l1_loss(pred.float(), target.float())
        losses[f"k{k}"] = l
        total = total + l
    # start-view recall
    target0 = tgt[:, 0][:, None].expand(B, n, 64, Dt).reshape(B * n, 64, Dt)
    pred0 = model.pred(mem_f, torch.zeros(B * n, dtype=torch.long, device=DEV),
                       torch.zeros(B * n, 0, dtype=torch.long, device=DEV), blk_f, cur_tok, cur_copy)
    losses["start"] = F.smooth_l1_loss(pred0.float(), target0.float())
    total = total + losses["start"]
    total = total / (len(model.horizons) + 1)
    # anti-collapse: features must vary across frames (global) and across patches within a frame
    # (spatial), and memory tokens must not all become the same vector
    # (SVReg only matters for learned latent targets; pixel targets cannot collapse)
    if model.target == "latent":
        losses["reg_var_global"] = svreg(cur_tok.reshape(-1, D))
        losses["reg_var_spatial"] = svreg(cur_tok)
        total = total + REG["var_global"] * losses["reg_var_global"] + REG["var_spatial"] * losses["reg_var_spatial"]
    losses["reg_slot_div"] = F.relu(REG["slot_floor"] - spread_of(mem_f))
    total = total + REG["slot_div"] * losses["reg_slot_div"]
    world_loss.cur_tok, world_loss.cur_copy = cur_tok, cur_copy
    return total, losses, mem_f, blk_f, pred.detach()


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, probe, eval_eps, horizons, obj_head=None):
    model.eval()
    obj_err = {0: [], 1: [], 2: []}
    obj_dir = {0: [], 1: [], 2: []}
    rng = np.random.default_rng(123)
    agg = {}
    buckets = {"t<50": [], "50-150": [], "t>=150": []}
    for i in range(0, len(eval_eps), 8):
        eps = eval_eps[i:i + 8]
        frames, prev_a, act = to_batch(eps)
        B, T = frames.shape[:2]
        ts = torch.from_numpy(np.tile(np.arange(4, T - max(horizons), 12), (B, 1))).to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            tgt = model.targets(frames)
            _, losses, mem_f, blk_f, _ = world_loss(model, frames, prev_a, act, ts, tgt)
            pp = probe(mem_f.float(), blk_f).float()
        for k, v in losses.items():
            agg.setdefault(k, []).append(v.item())
        # controls: copy-current-frame baseline, and the model with memory from another episode
        n = ts.shape[1]
        bi = torch.arange(B, device=DEV)[:, None].expand(B, n)
        with torch.autocast("cuda", torch.bfloat16):
            for k in (1, 4, 16):
                tgt_k = tgt[bi, ts + k].float()
                agg.setdefault(f"copy_k{k}", []).append(F.smooth_l1_loss(tgt[bi, ts].float(), tgt_k).item())
            hid = model.horizons.index(16) + 1
            aidx = ts[..., None] + torch.arange(16, device=DEV)
            acts = act[bi[..., None].expand_as(aidx), aidx].reshape(B * n, 16)
            shuf = mem_f.view(B, n, *mem_f.shape[1:]).roll(1, 0).reshape(mem_f.shape)
            sblk = blk_f.view(B, n, -1).roll(1, 0).reshape(blk_f.shape) if blk_f is not None else None
            p = model.pred(shuf, torch.full((B * n,), hid, device=DEV), acts, sblk, world_loss.cur_tok,
                           world_loss.cur_copy).float()
            agg.setdefault("shuffled_mem_k16", []).append(
                F.smooth_l1_loss(p, tgt[bi, ts + 16].float().reshape(B * n, 64, -1)).item())
        if obj_head is not None:
            rows = obj_targets(eps, ts, 8, rng)
            if len(rows):
                with torch.autocast("cuda", torch.bfloat16):
                    _, err, bk, dok = obj_loss(obj_head, mem_f, blk_f, rows)
                for b in obj_err:
                    if (bk == b).any():
                        obj_err[b].append(err[bk == b].cpu().numpy())
                        obj_dir[b].append(dok[bk == b].float().cpu().numpy())
        pt = torch.from_numpy(np.concatenate([probe_targets(e["agent"], e["visible"], t.cpu().numpy())
                                              for e, t in zip(eps, ts)])).to(DEV)
        pe, he, ce = probe_metrics(pp, pt)
        tf = ts.flatten()
        for name, m in (("t<50", tf < 50), ("50-150", (tf >= 50) & (tf < 150)), ("t>=150", tf >= 150)):
            if m.any():
                buckets[name].append(torch.stack([pe[m].mean(), he[m].mean(), ce[m].mean()]).cpu().numpy())
    model.train()
    out = {f"eval/loss_{k}": float(np.mean(v)) for k, v in agg.items()}
    for name, rows in buckets.items():
        if not rows:  # long horizons leave no query steps late in the episode
            continue
        r = np.mean(rows, 0)
        out[f"eval/pos_err_m[{name}]"], out[f"eval/head_err_deg[{name}]"], out[f"eval/count_err[{name}]"] = map(float, r)
    for b, name in enumerate(["in_view", "out<50", "out>=50"]):
        if obj_err[b]:
            out[f"eval/obj_err_m[{name}]"] = float(np.concatenate(obj_err[b]).mean())
            out[f"eval/obj_dir8[{name}]"] = float(np.concatenate(obj_dir[b]).mean())
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="slot", choices=["slot", "nomem", "full"])
    ap.add_argument("--target", default="pixels", choices=["pixels", "pixels_full", "latent"])
    ap.add_argument("--horizons", default="1,2,4,8,16", help="prediction horizons k, comma-separated")
    ap.add_argument("--name", default=None)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--n_t", type=int, default=24, help="query steps per episode")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--buffer", type=int, default=400)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--n_eval", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux_obj", type=float, default=0.0, help="weight of the object-recall aux loss (0 = off)")
    ap.add_argument("--aux_pose", type=float, default=0.0,
                    help="weight of a self-pose aux loss (displacement + heading change since window start), "
                         "trained INTO memory (the probe stays detached as an independent readout)")
    ap.add_argument("--init", default=None, help="run name to initialise the world model from")
    ap.add_argument("--data", default="miniworld", choices=["miniworld", "town"],
                    help="town = pre-generated Godot town episodes (runs/town_data), landmarks as objects")
    ap.add_argument("--obj_scale", type=float, default=4.0, help="metres per aux-target unit (town: 16)")
    ap.add_argument("--obj_polar", action="store_true", help="aux target = bearing unit vector + log distance")
    ap.add_argument("--town_seeds", default="1000:1400", help="town: training seed range lo:hi")
    ap.add_argument("--town_stream", type=int, default=0, help="town: keep only the N most recent towns (0 = all)")
    args = ap.parse_args()
    global OBJ_SCALE, POLAR
    OBJ_SCALE, POLAR = args.obj_scale, args.obj_polar
    name = args.name or f"{args.kind}_v0"
    run = os.path.join("runs", name)
    os.makedirs(run, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run, "config.json"), "w"), indent=1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = WorldModel(args.kind, target=args.target,
                       horizons=tuple(int(k) for k in args.horizons.split(","))).to(DEV)
    if args.init:
        model.load_state_dict(torch.load(f"runs/{args.init}/ckpt.pt", map_location=DEV, weights_only=False)["model"])
        print(f"[{name}] initialised from {args.init}", flush=True)
    probe = AttnProbe().to(DEV)
    n_out = 3 if args.obj_polar else 2
    obj_head = ((ObjHead(n_types=8, n_colors=1, n_out=n_out) if args.data == "town" else ObjHead(n_out=n_out)).to(DEV)
                if args.aux_obj > 0 else None)
    if args.init and obj_head is not None:          # reuse the init run's recall head when shapes match
        oh = torch.load(f"runs/{args.init}/ckpt.pt", map_location=DEV, weights_only=False).get("obj_head")
        try:
            if oh:
                obj_head.load_state_dict(oh); print(f"[{name}] obj_head initialised from {args.init}", flush=True)
        except RuntimeError:
            print(f"[{name}] obj_head shape differs from {args.init}: fresh head", flush=True)
    pose_head = AttnProbe(n_out=4).to(DEV) if args.aux_pose > 0 else None
    if args.init and pose_head is not None:
        ph = torch.load(f"runs/{args.init}/ckpt.pt", map_location=DEV, weights_only=False).get("pose_head")
        if ph:
            pose_head.load_state_dict(ph); print(f"[{name}] pose_head initialised from {args.init}", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{name}] trainable params: {n_params / 1e6:.1f}M", flush=True)
    train_params = [p for p in model.parameters() if p.requires_grad] + (list(obj_head.parameters()) if obj_head else [])         + (list(pose_head.parameters()) if pose_head else [])
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.05)
    popt = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1))))

    # fixed held-out eval set: unseen layouts + held-out colour/object combos
    eval_path = os.path.join("runs", f"eval_cache_T{args.T}_n{args.n_eval}.npz")
    if args.data == "town":
        from data.town_stream import TownPool, town_eval_set
        eval_eps = town_eval_set(args.n_eval, args.T)
    elif os.path.exists(eval_path):
        eval_eps = list(np.load(eval_path, allow_pickle=True)["eps"])
    else:
        print("building eval set...", flush=True)
        eval_eps = [generate_episode(10_000 + i, args.T, "eval") for i in range(args.n_eval)]
        np.savez(eval_path, eps=np.array(eval_eps, dtype=object))

    pool = (TownPool(args.T, seeds=tuple(map(int, args.town_seeds.split(":"))), seed=args.seed,
                     max_eps=args.town_stream, refresh_every=200 if args.town_stream else 500) if args.data == "town"
            else StreamPool(n_workers=args.workers, T=args.T, base_seed=args.seed * 1_000_003))
    buffer = [pool.get() for _ in range(args.batch * 2)]
    log = open(os.path.join(run, "metrics.jsonl"), "a")
    t0 = time.time()
    frames_seen = 0
    max_k = max(model.horizons)
    for step in range(args.steps + 1):
        t_step = time.time()
        # refresh replay buffer (each episode reused ~2x on average)
        while not pool.q.empty() and len(buffer) < args.buffer * 2:
            buffer.append(pool.get())
        for _ in range(args.batch // 2):
            buffer.append(pool.get())
        if len(buffer) > args.buffer:
            buffer = buffer[-args.buffer:]
        eps = random.Random(step).sample(buffer, args.batch)
        frames, prev_a, act = to_batch(eps)
        ts = sample_ts(args.batch, args.T, args.n_t, max_k, rng)
        t_data = time.time() - t_step

        with torch.autocast("cuda", torch.bfloat16):
            tgt = model.targets(frames)
            loss, losses, mem_f, blk_f, pred = world_loss(model, frames, prev_a, act, ts, tgt)
            if obj_head is not None:
                rows = obj_targets(eps, ts, 4, rng)
                if len(rows):
                    lo = obj_loss(obj_head, mem_f, blk_f, rows)[0]
                    losses["aux_obj"] = lo
                    loss = loss + args.aux_obj * lo
            if pose_head is not None:
                ptg = torch.from_numpy(np.concatenate([probe_targets(e["agent"], e["visible"], t.cpu().numpy())
                                                       for e, t in zip(eps, ts)])).to(DEV)[:, :4]
                ptg = torch.cat([ptg[:, :2] / OBJ_SCALE, ptg[:, 2:]], 1)
                lp = F.smooth_l1_loss(pose_head(mem_f.float(), blk_f).float(), ptg)
                losses["aux_pose"] = lp
                loss = loss + args.aux_pose * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        model.ema_update(cosine_ema(step, args.steps))

        # online probe on detached memory
        pt = torch.from_numpy(np.concatenate([probe_targets(e["agent"], e["visible"], t.cpu().numpy())
                                              for e, t in zip(eps, ts)])).to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            pp = probe(mem_f.detach().float(), blk_f).float()
        ploss = F.smooth_l1_loss(pp, pt)
        popt.zero_grad(set_to_none=True)
        ploss.backward()
        popt.step()

        frames_seen += args.batch * args.T
        if step % 10 == 0:
            with torch.no_grad():
                m = mem_f.detach().float()
                # share of memory variance that differs between tokens: ->0 means all slots identical
                spread = ((m - m.mean(1, keepdim=True)).pow(2).mean() / m.pow(2).mean()).item()
                pred_std = pred.float().std(0).mean().item()  # ~0 => predictor collapsed
            row = {"step": step, "frames": frames_seen, "time_min": (time.time() - t0) / 60,
                   "train/loss": loss.item(), **{f"train/loss_{k}": v.item() for k, v in losses.items()},
                   "train/probe_loss": ploss.item(), "train/grad_norm": gn.item(), "lr": sched.get_last_lr()[0],
                   "health/mem_spread": spread, "time/data_s": t_data, "time/step_s": time.time() - t_step, "health/pred_std": pred_std,
                   "health/vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "fps": frames_seen / (time.time() - t0)}
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 50 == 0:
                print(f"[{name}] step {step} loss {loss.item():.4f} k1 {losses['k1'].item():.4f} "
                      f"k16 {losses['k16'].item():.4f} start {losses['start'].item():.4f} "
                      f"probe {ploss.item():.3f} spread {spread:.3f} fps {row['fps']:.0f} data {t_data:.1f}s "
                      f"vram {row['health/vram_gb']:.1f}G", flush=True)
        if step % args.eval_every == 0:
            ev = evaluate(model, probe, eval_eps, model.horizons, obj_head)
            ev |= {"step": step, "frames": frames_seen, "time_min": (time.time() - t0) / 60}
            log.write(json.dumps(ev) + "\n"); log.flush()
            print(f"[{name}] EVAL step {step}: " + " ".join(f"{k.split('/')[1]}={v:.3f}" for k, v in ev.items()
                                                           if k.startswith("eval/")), flush=True)
            torch.save({"model": model.state_dict(), "probe": probe.state_dict(), "step": step, "args": vars(args),
                        "obj_head": obj_head.state_dict() if obj_head else None,
                        "pose_head": pose_head.state_dict() if pose_head else None},
                       os.path.join(run, "ckpt.pt"))
    pool.close()


if __name__ == "__main__":
    main()
