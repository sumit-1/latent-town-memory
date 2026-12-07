"""Phase 4: objective following ("go to the bakery") by behaviour cloning on the world model's memory.

Policy = NavHead: the town_v3 landmark-recall head (ObjHead: learned queries + landmark embedding attending
over the 64 memory slots) with a new 4-way output (0 left, 1 right, 2 forward, 3 STOP) and the previous
action as extra input. It starts from a head that already knows where remembered landmarks are relative to
the agent; BC teaches it to turn that into steering + stopping.

The world model runs frozen by default (memory from a no-grad rollout over the whole episode: exploration +
goals). Controls:
    --nomem     memory reset every step (the policy sees only the current frame through the same core)
Closed loop (Godot, held-out seeds 9100+): tools/gen_nav_data.generate with a driver; the expert labels
every step, so the same run doubles as DAgger data (--dagger N appends N closed-loop episodes per round).

    python -m train.phase4_nav --name nav_v0 --world town_v3 --steps 3000
    python -m train.phase4_nav --eval nav_v0 --n_towns 50
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.town_stream import LANDMARKS, MW_NOOP, NOOP
from models.world import WorldModel
from train.phase1_world import ObjHead

DEV = "cuda"
N_ACT = 4
STOP = 3


class NavHead(ObjHead):
    def __init__(self, d=256):
        super().__init__(n_types=8, n_colors=1, n_out=N_ACT)
        self.prev = nn.Embedding(8, d)               # previous action (MiniWorld ids, 6 = noop)

    def forward(self, mem, goal, prev_a):
        q = self.q.expand(len(mem), -1, -1) + (self.ty(goal) + self.prev(prev_a))[:, None]
        m = self.ln(mem.float())
        x, _ = self.attn(q, m, m, need_weights=False)
        return self.head(x.flatten(1))


def load_world(name):
    ck = torch.load(f"runs/{name}/ckpt.pt", map_location=DEV, weights_only=False)
    a = ck["args"]
    w = WorldModel(a["kind"], target=a.get("target", "pixels"),
                   horizons=tuple(int(k) for k in a["horizons"].split(","))).to(DEV).eval()
    w.load_state_dict(ck["model"])
    for p in w.parameters():
        p.requires_grad_(False)
    return w, ck


def mw_prev(prev):
    p = np.asarray(prev, np.int64).copy()
    p[p == NOOP] = MW_NOOP
    return p


@torch.no_grad()
def rollout(world, frames, prev, nomem=False):
    """frames (T,64,64,3) uint8, prev (T,) MiniWorld ids -> memory (T,K,D) bf16."""
    fr = torch.from_numpy(frames).to(DEV)[None]
    pa = torch.from_numpy(prev).to(DEV)[None]
    with torch.autocast("cuda", torch.bfloat16):
        if not nomem:
            return world.core.rollout(fr, pa)[0].to(torch.bfloat16)
        tok = world.core.enc(fr[0])
        s0 = world.core.initial(len(tok))
        return world.core.step(s0, tok, pa[0]).to(torch.bfloat16)


class Driver:
    """Closed-loop policy: keeps the world memory up to date frame by frame."""

    def __init__(self, world, head, nomem=False, greedy=True):
        self.world, self.head, self.nomem, self.greedy = world, head, nomem, greedy
        self.s = world.core.initial(1)
        self.prev = MW_NOOP

    @torch.no_grad()
    def observe(self, frame, prev_action):
        self.prev = MW_NOOP if prev_action == NOOP else int(prev_action)
        with torch.autocast("cuda", torch.bfloat16):
            tok = self.world.core.enc(torch.from_numpy(frame).to(DEV)[None])
            s = self.world.core.initial(1) if self.nomem else self.s
            self.s = self.world.core.step(s, tok, torch.tensor([self.prev], device=DEV))

    @torch.no_grad()
    def act(self, lm_name):
        with torch.autocast("cuda", torch.bfloat16):
            lg = self.head(self.s, torch.tensor([LANDMARKS.index(lm_name)], device=DEV),
                           torch.tensor([self.prev], device=DEV)).float()[0]
        if self.greedy:
            return int(lg.argmax())
        return int(torch.multinomial(F.softmax(lg, 0), 1))


def closed_loop(world, head, seeds, port, nomem=False, save_dir=None):
    from env.godot_client import GodotTown
    from tools.gen_nav_data import generate
    env = GodotTown(port=port)
    res = []
    try:
        for s in seeds:
            d = Driver(world, head, nomem)
            ep = generate(env, s, driver=d)
            g = ep["goals"]
            res.append(dict(seed=s, n=len(g), ok=[int(x) for x in g[:, 4]], steps=[int(x) for x in g[:, 2] - g[:, 1]],
                            vis0=[int(x) for x in g[:, 3]], goals=[ep["lm_types"][i] for i in g[:, 0]]))
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                np.savez_compressed(f"{save_dir}/nav_{s}.npz", **{k: v for k, v in ep.items() if k not in ("lm_types", "world")},
                                    lm_types=np.array(ep["lm_types"]), world=json.dumps(ep["world"]))
    finally:
        env.close()
    first = [r["ok"][0] for r in res if r["n"]]
    two = [int(len(r["ok"]) >= 2 and r["ok"][0] and r["ok"][1]) for r in res if r["n"]]
    allg = [o for r in res for o in r["ok"]]
    hid = [o for r in res for o, v in zip(r["ok"], r["vis0"]) if not v]
    return dict(goal1=float(np.mean(first)), two_step=float(np.mean(two)), per_goal=float(np.mean(allg)),
                hidden_goal=float(np.mean(hid)) if hid else float("nan"), n=len(first)), res


def load_eps(files):
    from tools.gen_nav_data import load_nav
    out = []
    for f in files:
        try:
            out.append(load_nav(f))
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="nav_v0")
    ap.add_argument("--world", default="town_v3")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=6, help="episodes per step")
    ap.add_argument("--per_ep", type=int, default=48, help="labelled steps sampled per episode")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stop_w", type=float, default=5.0, help="class weight of STOP (1 label per goal)")
    ap.add_argument("--nomem", action="store_true")
    ap.add_argument("--data", default="runs/nav_data")
    ap.add_argument("--init", default=None, help="nav run to continue from (e.g. for DAgger rounds)")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval", default=None, help="only run closed-loop eval of this nav run")
    ap.add_argument("--n_towns", type=int, default=30)
    ap.add_argument("--port", type=int, default=11045)
    ap.add_argument("--save_eps", default=None, help="eval: save closed-loop episodes here (DAgger data)")
    ap.add_argument("--seed_base", type=int, default=9100)
    a = ap.parse_args()

    if a.eval:
        ck = torch.load(f"runs/{a.eval}/nav.pt", map_location=DEV, weights_only=False)
        world, _ = load_world(ck["args"]["world"])
        head = NavHead().to(DEV).eval()
        head.load_state_dict(ck["head"])
        t0 = time.time()
        summ, res = closed_loop(world, head, range(a.seed_base, a.seed_base + a.n_towns), a.port,
                                nomem=ck["args"]["nomem"], save_dir=a.save_eps)
        print(f"[{a.eval}] CLOSED-LOOP {summ}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        json.dump(dict(summary=summ, episodes=res), open(f"runs/{a.eval}/closed_loop_{a.seed_base}.json", "w"), indent=1)
        return

    run = f"runs/{a.name}"
    os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(f"{run}/config.json", "w"), indent=1)
    world, wck = load_world(a.world)
    head = NavHead().to(DEV)
    if a.init:
        head.load_state_dict(torch.load(f"runs/{a.init}/nav.pt", map_location=DEV, weights_only=False)["head"])
        print(f"[{a.name}] head from {a.init}", flush=True)
    elif wck.get("obj_head"):                       # everything except the output layer + prev-action embedding
        sd = {k: v for k, v in wck["obj_head"].items() if not k.startswith("head.2")}
        print(f"[{a.name}] init from {a.world} obj_head: missing {head.load_state_dict(sd, strict=False).missing_keys}",
              flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))))
    cw = torch.tensor([1.0, 1.0, 1.0, a.stop_w], device=DEV)

    files = sorted(glob.glob(f"{a.data}/nav_*.npz")) + sorted(glob.glob(f"{a.data}_dagger*/nav_*.npz"))
    eps = load_eps(files)
    rng = np.random.default_rng(0)
    rng.shuffle(eps)
    nv = min(40, len(eps) // 5)
    val, train = eps[:nv], eps[nv:]
    print(f"[{a.name}] {len(train)} train / {len(val)} val episodes, world={a.world} nomem={a.nomem}", flush=True)

    def batch_loss(ep_list, n_per):
        mems, goals, prevs, ys = [], [], [], []
        for ep in ep_list:
            prev = mw_prev(ep["prev_action"])
            idx = np.flatnonzero((ep["label"] >= 0) & (ep["goal"] >= 0))
            if not len(idx):
                continue
            stops = idx[ep["label"][idx] == STOP]
            pick = rng.choice(idx, min(n_per, len(idx)), replace=False)
            pick = np.unique(np.concatenate([pick, stops]))        # always include the (rare) STOP frames
            last = int(pick.max()) + 1
            mem = rollout(world, ep["frames"][:last], prev[:last], a.nomem)
            mems.append(mem[pick])
            goals.append(torch.tensor([LANDMARKS.index(ep["lm_types"][g]) for g in ep["goal"][pick]]))
            prevs.append(torch.from_numpy(prev[pick]))
            ys.append(torch.from_numpy(ep["label"][pick]))
        m = torch.cat(mems)
        g, p, y = (torch.cat(x).to(DEV) for x in (goals, prevs, ys))
        with torch.autocast("cuda", torch.bfloat16):
            lg = head(m, g, p).float()
        return F.cross_entropy(lg, y, weight=cw), lg.argmax(1), y

    log = open(f"{run}/metrics.jsonl", "a")
    t0 = time.time()
    for step in range(a.steps + 1):
        head.train()
        loss, _, _ = batch_loss(random.Random(step).sample(train, a.batch), a.per_ep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            row = {"step": step, "train/loss": loss.item(), "time_min": (time.time() - t0) / 60}
            if step % 250 == 0:
                head.eval()
                with torch.no_grad():
                    accs, stop_rec, stop_prec, vl = [], [], [], []
                    for i in range(0, len(val), 4):
                        l, pr, y = batch_loss(val[i:i + 4], 10_000)
                        vl.append(l.item()); accs.append((pr == y).float().mean().item())
                        stop_rec.append(((pr == STOP) & (y == STOP)).sum().item() / max(1, (y == STOP).sum().item()))
                        stop_prec.append(((pr == STOP) & (y == STOP)).sum().item() / max(1, (pr == STOP).sum().item()))
                row |= {"val/loss": float(np.mean(vl)), "val/acc": float(np.mean(accs)),
                        "val/stop_recall": float(np.mean(stop_rec)), "val/stop_precision": float(np.mean(stop_prec))}
                print(f"[{a.name}] step {step} loss {loss.item():.3f} | val loss {row['val/loss']:.3f} "
                      f"acc {row['val/acc']:.3f} stop R/P {row['val/stop_recall']:.2f}/{row['val/stop_precision']:.2f} "
                      f"{row['time_min']:.1f}min", flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
        if step % a.eval_every == 0 and step > 0 or step == a.steps:
            torch.save({"head": head.state_dict(), "step": step, "args": vars(a)}, f"{run}/nav.pt")


if __name__ == "__main__":
    main()
