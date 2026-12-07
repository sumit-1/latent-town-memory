"""Contact sheet for one episode: first-person frames + top-down map + sample Q&A."""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from data.qa import SPLITS, make_questions
from data.stream import generate_episode
from env.world import ACTION_NAMES, COLORS, OBJ_TYPES

MPL_COLORS = {"red": "#e24b4a", "green": "#3b9e2a", "blue": "#2f6fdb", "purple": "#7b3fc4",
              "yellow": "#e3c11b", "grey": "#777777"}
MARKERS = {"box": "s", "ball": "o", "key": "^"}


def draw(ep: dict, out: str, n_frames: int = 16, seed: int = 0):
    T = len(ep["frames"])
    steps = np.linspace(0, T - 1, n_frames).astype(int)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(4, 8, width_ratios=[1] * 4 + [1.2] * 4)
    for k, t in enumerate(steps):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        ax.imshow(ep["frames"][t])
        vis = [f"{COLORS[ep['obj_color'][i]][:3]} {OBJ_TYPES[ep['obj_type'][i]]}"
               for i in np.flatnonzero(ep["visible"][t])]
        ax.set_title(f"t={t} {ACTION_NAMES[ep['action'][t]]}", fontsize=8)
        ax.set_xlabel(", ".join(vis) or "-", fontsize=6)
        ax.set_xticks([]), ax.set_yticks([])

    ax = fig.add_subplot(gs[:3, 4:])
    for poly in ep["rooms"]:
        ax.add_patch(Polygon(poly, closed=True, fc="#f3f1ea", ec="#444", lw=1))
    a = ep["agent"]
    ax.plot(a[:, 0], a[:, 1], "-", c="#999", lw=1)
    ax.scatter(a[:, 0], a[:, 1], c=np.arange(T), cmap="viridis", s=6, zorder=3)
    ax.plot(a[0, 0], a[0, 1], "k*", ms=14, label="start")
    for i in range(len(ep["obj_type"])):
        p = ep["obj_pos"][-1, i]
        seen = ep["visible"][:, i].any()
        ax.scatter(*p, marker=MARKERS[OBJ_TYPES[ep["obj_type"][i]]], s=140,
                   c=MPL_COLORS[COLORS[ep["obj_color"][i]]], edgecolors="k" if seen else "none",
                   linewidths=2, alpha=1 if seen else 0.35, zorder=4)
    ax.set_aspect("equal"), ax.invert_yaxis()
    ax.set_title(f"top-down (seed {ep['seed']}, {ep['n_rooms']} rooms) - path colour = time, "
                 f"faded = never seen", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)

    qs = make_questions(ep, np.random.default_rng(seed), n=8)
    ax = fig.add_subplot(gs[3, 4:])
    ax.axis("off")
    ax.text(0, 1, "\n".join(f"t={q['t']:3d} [{SPLITS[q['split']]:>7s}]  {q['q']}  ->  {q['a']}" for q in qs),
            va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    out = sys.argv[2] if len(sys.argv) > 2 else f"runs/m0/episode_{seed}.png"
    draw(generate_episode(seed, 200), out)
    print(out)
