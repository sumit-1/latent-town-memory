"""Pre-generate Godot town episodes to runs/town_data/ep_<seed>.npz (one Godot instance).

    python -m tools.gen_town_data --seeds 1000:1400 --port 11030
Train towns use seeds 1000+, held-out test towns 9000+ (never trained on).
Backs off while the GPU is hot (reads the last line of runs/thermal.log).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from data.town_stream import generate_town_episode
from env.godot_client import GodotTown

OUT = Path("runs/town_data")


def gpu_temp() -> int:
    try:
        line = Path("runs/thermal.log").read_text().strip().splitlines()[-1]
        return int(re.search(r"temp=(\d+)C", line).group(1))
    except Exception:
        return 0


def load_episode(path) -> dict:
    z = np.load(path, allow_pickle=False)
    ep = {k: z[k] for k in z.files if k not in ("lm_types", "world")}
    ep["lm_types"] = [str(x) for x in z["lm_types"]]
    ep["world"] = json.loads(str(z["world"]))
    ep["seed"] = int(ep["seed"])
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1000:1400")
    ap.add_argument("--port", type=int, default=11030)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--hot", type=int, default=83)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    OUT.mkdir(parents=True, exist_ok=True)
    env = GodotTown(port=a.port)
    t0, done = time.time(), 0
    try:
        for s in range(lo, hi):
            f = OUT / f"ep_{s}.npz"
            if f.exists():
                continue
            while gpu_temp() >= a.hot:
                time.sleep(20)
            try:
                ep = generate_town_episode(env, s, T=a.T)
            except (TimeoutError, ConnectionError, OSError) as e:   # Godot hung: restart it, skip seed
                print(f"seed {s}: {type(e).__name__}, restarting Godot", flush=True)
                try:
                    env.close()
                except Exception:
                    pass
                time.sleep(5)
                env = GodotTown(port=a.port)
                continue
            np.savez_compressed(f.with_suffix(".tmp.npz"), frames=ep["frames"], action=ep["action"],
                                prev_action=ep["prev_action"], agent=ep["agent"], side=ep["side"],
                                on_bridge=ep["on_bridge"], lm_visible=ep["lm_visible"], lm_pos=ep["lm_pos"],
                                lm_types=np.array(ep["lm_types"]), world=json.dumps(ep["world"]),
                                seed=np.int64(s))
            f.with_suffix(".tmp.npz").replace(f)
            done += 1
            if done % 10 == 0:
                print(f"{done} eps ({s}) {(time.time() - t0) / done:.1f}s/ep temp {gpu_temp()}C", flush=True)
    finally:
        env.close()
    print(f"done {done} eps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
