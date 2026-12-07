"""Preview a procedural Godot town: top-down map + first-person frames from a street walk.
Usage: python -m tools.town_preview [seed ...]"""
import math
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from env.godot_client import GodotTown

LM_COL = {"church": "#cfcfc8", "tavern": "#6b3f1e", "bakery": "#db9a4a", "blacksmith": "#3a3a3e",
          "townhall": "#e6dfc6", "mill": "#e8e4da", "market": "#c43b3b", "well": "#888888", "house": "#b9a98a"}


def street_walk(env, world, st, n, rng):
    """Follow the road graph: pick a neighbouring node, turn toward it, walk; repeat."""
    nodes = np.array(world["nodes"])
    nbr = {i: [] for i in range(len(nodes))}
    for a, b, _ in world["edges"]:
        nbr[a].append(b); nbr[b].append(a)
    cur = int(np.argmin(np.linalg.norm(nodes - [st["x"], st["z"]], axis=1)))
    tgt = cur
    frames, states = [], []
    for _ in range(n):
        p = np.array([st["x"], st["z"]])
        if np.linalg.norm(nodes[tgt] - p) < 1.0:
            opts = [k for k in nbr[tgt] if k != cur] or nbr[tgt]   # no immediate U-turns
            cur, tgt = tgt, int(rng.choice(opts))
        d = nodes[tgt] - p
        want = math.atan2(-d[0], -d[1])                       # camera looks along -z
        err = (want - st["yaw"] + math.pi) % (2 * math.pi) - math.pi
        a = 0 if err > 0.15 else (1 if err < -0.15 else 2)
        img, st = env.step(a)
        if st["blocked"]:
            img, st = env.step(int(rng.integers(0, 2)))
        frames.append(img); states.append(st)
    return frames, states


def draw_map(ax, w, states=None):
    H = w["half"]
    rv = np.array(w["river"])
    ax.fill_betweenx(rv[:, 1], rv[:, 0] - w["river_w"] / 2, rv[:, 0] + w["river_w"] / 2, color="#3a6fb0")
    nodes = np.array(w["nodes"])
    for a, b, c in w["edges"]:
        ax.plot(*nodes[[a, b]].T, color="#a89c84", lw=3, zorder=1)
    for br in w["bridges"]:
        ax.add_patch(plt.Rectangle((br["x"] - 5.5, br["z"] - 1.9), 11, 3.8, color="#77736b", zorder=2))
    for b in w["buildings"]:
        c, s = math.cos(b["rot"]), math.sin(b["rot"])
        loc = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [b["w"] / 2, b["d"] / 2]
        pts = np.stack([b["x"] + loc[:, 0] * c + loc[:, 1] * s, b["z"] - loc[:, 0] * s + loc[:, 1] * c], 1)
        ax.add_patch(Polygon(pts, closed=True, fc=LM_COL.get(b["type"], "#999"), ec="k", lw=0.5, zorder=3))
        if b["type"] != "house":
            ax.text(b["x"], b["z"], b["type"], fontsize=7, ha="center", va="center", zorder=5,
                    bbox=dict(fc="white", alpha=0.7, lw=0, pad=0.5))
    for p in w["props"]:
        if p["type"] == "tree":
            ax.plot(p["x"], p["z"], "o", color="#2f6b2a", ms=4, zorder=2)
    if states:
        xy = np.array([[s["x"], s["z"]] for s in states])
        ax.scatter(xy[:, 0], xy[:, 1], c=np.arange(len(xy)), cmap="plasma", s=3, zorder=6)
    ax.set_xlim(-H, H); ax.set_ylim(H, -H); ax.set_aspect("equal"); ax.set_facecolor("#9fbf7f")


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [1]
    env = GodotTown()
    rng = np.random.default_rng(0)
    for seed in seeds:
        img, st, w = env.reset(seed)
        t0 = time.time()
        frames, states = street_walk(env, w, st, 400, rng)
        fps = len(frames) / (time.time() - t0)
        n_cross = sum(1 for a, b in zip(states, states[1:]) if a["side"] != b["side"])
        fig = plt.figure(figsize=(17, 8.5))
        gs = fig.add_gridspec(3, 7, width_ratios=[1, 1, 1, 1, 1.2, 1.2, 1.2])
        for k, t in enumerate(np.linspace(0, len(frames) - 1, 12).astype(int)):
            ax = fig.add_subplot(gs[k // 4, k % 4]); ax.imshow(frames[t]); ax.axis("off")
            s = states[t]
            ax.set_title(f"t={t} {'E' if s['side'] > 0 else 'W'} bank{' BRIDGE' if s['on_bridge'] else ''}", fontsize=8)
        draw_map(fig.add_subplot(gs[:, 4:]), w, states)
        lm = sorted({b["type"] for b in w["buildings"]} - {"house"})
        fig.suptitle(f"town seed {seed}: {len(w['buildings'])} buildings, landmarks {lm}, "
                     f"{len(w['bridges'])} bridges; walk crossed the river {n_cross}x; {fps:.0f} steps/s")
        fig.tight_layout()
        fig.savefig(f"runs/town_seed{seed}.png", dpi=85)
        print(f"seed {seed}: {len(w['buildings'])} buildings, landmarks {lm}, bridges {len(w['bridges'])}, crossings {n_cross}, {fps:.0f} steps/s", flush=True)
    env.close()
