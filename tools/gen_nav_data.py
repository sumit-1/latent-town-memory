"""Phase 4 data: explore a town, then follow a chain of "go to the {landmark}" goals (expert = road-graph route).

    python -m tools.gen_nav_data --seeds 20000:22000 --port 11040          # training towns
    python -m tools.gen_nav_data --seeds 9100:9150 --port 11040            # held-out (eval uses Godot online anyway)

Episode layout:  [0, E) explorer walk (same policy as Phase 1/3 data)  ->  goal 1  ->  goal 2  ->  goal 3
Each goal is a landmark that was seen within SEEN_M during the walk so far; preferably out of view and > 20 m
away when the instruction is given, so reaching it needs memory. The expert routes over the street graph to
the node nearest the landmark, turns to face it, then emits STOP. DART-style noise: with prob NOISE the
executed action is a random turn, but the label stays the expert's (teaches recovery).

Saved per episode (runs/nav_data/nav_<seed>.npz):
  frames (T,64,64,3), action (T,) executed (0 L, 1 R, 2 F; STOP isn't executed), prev_action (T,) (NOOP=4 at 0),
  agent (T,3) Godot x,z,yaw, lm_visible (T,n_lm), lm_pos, lm_types, world,
  goal (T,) landmark index or -1 while exploring, label (T,) expert action (0 L,1 R,2 F,3 STOP) or -1,
  goals (G,4) [lm index, t_start, t_end, visible at start]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from data.town_qa import SEEN_M, river_side
from data.town_stream import NOOP, TownExplorer, Vis, _graph, _steer, route
from env.godot_client import GodotTown
from tools.gen_town_data import gpu_temp

OUT = Path("runs/nav_data")
STOP = 3
NOISE = 0.1


def goal_node(nodes, lm_xy):
    return int(np.argmin(np.linalg.norm(nodes - lm_xy, axis=1)))


def success_radius(nodes, lm_xy):
    """Reached = within (distance of the nearest street node to the landmark) + 5 m of the landmark centre."""
    return float(np.linalg.norm(nodes[goal_node(nodes, lm_xy)] - lm_xy)) + 5.0


class Expert:
    """Route over the street graph to the node nearest the landmark, face it, STOP."""

    def __init__(self, world, lm_xy):
        self.nodes, self.nbr = _graph(world)
        self.vis = Vis(world)
        self.vis.hw, self.vis.hd = self.vis.hw + 0.6, self.vis.hd + 0.6     # agent body margin
        self.vis.h = np.full_like(self.vis.h, 99.0)                         # any footprint blocks
        self.world = world
        # drop street edges that a building footprint sits on (the generator occasionally overlaps them)
        self.nbr_ok = {u: [(v, w, c) for v, w, c in vs
                           if c or not self.vis._blocked(self.nodes[u], self.nodes[v], 1.6, [])]
                       for u, vs in self.nbr.items()}
        self.lm = np.asarray(lm_xy)
        self.g = goal_node(self.nodes, self.lm)
        self.r = success_radius(self.nodes, self.lm)
        self.plan = None

    def replan(self, p):
        side = river_side(self.world, p[0], p[1])
        cur = None
        for k in np.argsort(np.linalg.norm(self.nodes - p, axis=1))[:8]:   # nearest node we can walk straight to
            if river_side(self.world, *self.nodes[k]) == side and not self.vis._blocked(p, self.nodes[k], 1.6, []):
                cur = int(k); break
        if cur is None:
            cur = int(np.argmin(np.linalg.norm(self.nodes - p, axis=1)))
        try:
            path = route(self.nodes, self.nbr_ok, cur, self.g)
        except KeyError:                           # unreachable without the blocked edges
            path = route(self.nodes, self.nbr, cur, self.g)
        pts = [self.nodes[k] for k in path]
        # skip the first node if we're already past it towards the second
        if len(pts) > 1 and np.linalg.norm(pts[1] - p) < np.linalg.norm(pts[1] - pts[0]):
            pts = pts[1:]
        dense = pts[:1]                              # a waypoint every ~3 m keeps the agent on the street line
        for q in pts[1:]:                            # (and lined up with bridge decks)
            n = max(1, int(np.linalg.norm(q - dense[-1]) // 3))
            dense += [dense[-1] + (q - dense[-1]) * (i / n) for i in range(1, n + 1)]
        self.plan = dense

    def act(self, st):
        p = np.array([st["x"], st["z"]])
        if np.linalg.norm(self.lm - p) < self.r - 2.0:   # close enough (goal node may be unreachable)
            self.plan = []
        elif self.plan is None:
            self.replan(p)
        while self.plan and np.linalg.norm(self.plan[0] - p) < 1.0:
            self.plan.pop(0)
        if self.plan:
            return _steer(st, self.plan[0])
        a = _steer(st, self.lm, tol=0.25)         # at the goal node: face the landmark, then stop
        return STOP if a == 2 else a


def generate(env, seed, explore=300, n_goals=3, max_goal_steps=700, driver=None):
    """driver (optional): object with observe(frame64, prev_action) called on every recorded frame and
    act(landmark_name) -> 0 L / 1 R / 2 F / 3 STOP used during goals instead of the expert. The expert still
    labels every step (closed-loop eval + DAgger data). Goal ends on the driver's STOP: ok iff within radius."""
    rng = np.random.default_rng(seed)
    img, st, world = env.reset(seed)
    vis = Vis(world)
    lm_xy = vis.xz[vis.lm]
    ex = TownExplorer(world, rng)
    nodes, _ = _graph(world)
    fr, act, agent, lmv, goal, label = [], [], [], [], [], []
    goals = []
    strong = np.zeros(len(vis.lm), bool)

    def record(a_exec, g, lab):
        fr.append(img.reshape(64, 2, 64, 2, 3).mean((1, 3)).astype(np.uint8))
        if driver is not None:
            driver.observe(fr[-1], act[-1] if act else NOOP)
        agent.append((st["x"], st["z"], st["yaw"]))
        v = vis.visible(st["x"], st["z"], st["yaw"])
        lmv.append(v)
        act.append(a_exec); goal.append(g); label.append(lab)
        return v

    stuck = 0
    for t in range(explore):
        a = ex.act(st)
        if st.get("blocked"):
            stuck += 1
            if stuck > 3:
                a, ex.plan, stuck = int(rng.integers(0, 2)), [], 0
        else:
            stuck = 0
        a = 2 if a == NOOP else a
        v = record(a, -1, -1)
        strong |= v & (np.linalg.norm(lm_xy - [st["x"], st["z"]], axis=1) < SEEN_M)
        img, st = env.step(a)

    prev_goal = -1
    n_unstick = 0

    def unstick_seq():                              # alternate: back off + turn / turn ~90 deg + walk
        nonlocal n_unstick
        n_unstick += 1
        turn = int(rng.integers(0, 2))
        return [3, 3, 3, turn, turn, turn] if n_unstick % 2 else [turn] * 6 + [2, 2, 2, 2]

    if st.get("blocked"):                           # don't start a goal wedged against a wall
        for a in unstick_seq():
            record(a, -1, -1)
            img, st = env.step(a)
    for _ in range(n_goals):
        p = np.array([st["x"], st["z"]])
        cand = [i for i in np.flatnonzero(strong) if i != prev_goal
                and np.linalg.norm(lm_xy[i] - p) > success_radius(nodes, lm_xy[i]) + 3]
        if not cand:
            break
        v_now = vis.visible(st["x"], st["z"], st["yaw"])
        far_hidden = [i for i in cand if not v_now[i] and np.linalg.norm(lm_xy[i] - p) > 20]
        gi = int(rng.choice(far_hidden if far_hidden and rng.random() < 0.8 else cand))
        exp = Expert(world, lm_xy[gi])
        t_start, ok, forced = len(act), False, []
        for k in range(max_goal_steps):
            if forced:                              # unstick manoeuvre: not a training label
                a, lab = forced.pop(0), -1
                if not forced:
                    exp.plan = None
            else:
                lab = exp.act(st)
                a = lab if driver is None else driver.act(vis.types[vis.lm[gi]])
                if a == STOP:
                    record(NOOP, gi, lab)           # STOP frame: nothing executed
                    ok = bool(np.linalg.norm(lm_xy[gi] - [st["x"], st["z"]]) < exp.r)
                    break
                if driver is None and rng.random() < NOISE:
                    a = int(rng.integers(0, 2))     # a single noisy turn: the plan still holds
                if st.get("blocked"):
                    stuck += 1
                    if stuck > 2:                   # wedged on a building: unstick, then replan
                        forced, stuck = unstick_seq(), 0
                        a, lab = forced.pop(0), -1
                else:
                    stuck = 0
            v = record(a, gi, lab)
            strong |= v & (np.linalg.norm(lm_xy - [st["x"], st["z"]], axis=1) < SEEN_M)
            img, st = env.step(a)
        goals.append((gi, t_start, len(act), int(v_now[gi]), int(ok)))
        if not ok:
            break
        prev_goal = gi
        # one fresh frame after STOP: the next goal's first frame is the current view
    T = len(act)
    action = np.array(act, np.int64)
    prev = np.full(T, NOOP, np.int64)
    prev[1:] = action[:-1]
    return dict(frames=np.stack(fr), action=action, prev_action=prev, agent=np.array(agent, np.float32),
                lm_visible=np.array(lmv), lm_pos=lm_xy.astype(np.float32), lm_types=[vis.types[i] for i in vis.lm],
                world=world, goal=np.array(goal, np.int64), label=np.array(label, np.int64),
                goals=np.array(goals, np.int64).reshape(-1, 5), seed=seed)


def load_nav(path):
    z = np.load(path, allow_pickle=False)
    ep = {k: z[k] for k in z.files if k not in ("lm_types", "world")}
    ep["lm_types"] = [str(x) for x in z["lm_types"]]
    ep["world"] = json.loads(str(z["world"]))
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="20000:22000")
    ap.add_argument("--port", type=int, default=11040)
    ap.add_argument("--hot", type=int, default=83)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    OUT.mkdir(parents=True, exist_ok=True)
    env = GodotTown(port=a.port)
    t0, done, nsucc = time.time(), 0, 0
    try:
        for s in range(lo, hi):
            f = OUT / f"nav_{s}.npz"
            if f.exists():
                continue
            while gpu_temp() >= a.hot:
                time.sleep(20)
            try:
                ep = generate(env, s)
            except (TimeoutError, ConnectionError, OSError) as e:
                print(f"seed {s}: {type(e).__name__}, restarting Godot", flush=True)
                try:
                    env.close()
                except Exception:
                    pass
                time.sleep(5)
                env = GodotTown(port=a.port)
                continue
            if not len(ep["goals"]):
                continue
            np.savez_compressed(f.with_suffix(".tmp.npz"), **{k: v for k, v in ep.items() if k not in ("lm_types", "world")},
                                lm_types=np.array(ep["lm_types"]), world=json.dumps(ep["world"]))
            f.with_suffix(".tmp.npz").replace(f)
            done += 1
            nsucc += int(ep["goals"][:, 4].sum())
            if done % 10 == 0:
                print(f"{done} eps ({s}) {(time.time() - t0) / done:.1f}s/ep, expert goals reached {nsucc}, "
                      f"T {len(ep['action'])} temp {gpu_temp()}C", flush=True)
    finally:
        env.close()
    print(f"done {done} eps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
