"""Generate one town episode and show frames labelled with visible landmarks + the map + timeline."""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.town_stream import generate_town_episode
from env.godot_client import GodotTown
from tools.town_preview import draw_map

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
env = GodotTown()
t0 = time.time()
ep = generate_town_episode(env, seed, T)
dt = time.time() - t0
env.close()
vis, names = ep["lm_visible"], ep["lm_types"]
cross = int((np.diff(ep["side"]) != 0).sum())
print(f"seed {seed}: {T} steps in {dt:.1f}s ({T / dt:.0f}/s); river crossings {cross}; "
      f"bridge steps {ep['on_bridge'].sum()}; landmark seen-fraction: " +
      ", ".join(f"{n} {vis[:, k].mean():.0%}" for k, n in enumerate(names)), flush=True)
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(4, 7, width_ratios=[1] * 4 + [1.3] * 3, height_ratios=[1, 1, 1, 0.8])
for k, t in enumerate(np.linspace(0, T - 1, 12).astype(int)):
    ax = fig.add_subplot(gs[k // 4, k % 4]); ax.imshow(ep["frames"][t]); ax.set_xticks([]); ax.set_yticks([])
    seen = [names[j] for j in np.flatnonzero(vis[t])]
    ax.set_title(f"t={t} {'E' if ep['side'][t] > 0 else 'W'}{' BRIDGE' if ep['on_bridge'][t] else ''}", fontsize=8)
    ax.set_xlabel(", ".join(seen) or "-", fontsize=7)
draw_map(fig.add_subplot(gs[:3, 4:]), ep["world"], [dict(x=a[0], z=a[1]) for a in ep["agent"]])
ax = fig.add_subplot(gs[3, :])
ax.imshow(vis.T, aspect="auto", cmap="Greens", interpolation="nearest")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
for t in np.flatnonzero(np.diff(ep["side"]) != 0):
    ax.axvline(t, color="#3a6fb0", lw=1.5)
ax.set_xlabel("step (green = landmark in view, blue line = river crossing)")
fig.tight_layout(); fig.savefig(f"runs/town_episode_seed{seed}.png", dpi=80)
