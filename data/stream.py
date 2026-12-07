"""Episode stream generation: (frame, action, engine_state) per step.

Exploration mixes A* navigation to random points / objects, look-around spins,
momentum random walks and return-to-start trips, so revisits and long gaps
happen naturally. Engine state is kept for Q&A and probes only.
"""
from __future__ import annotations

import math

import numpy as np

from env.planner import Planner, steer, turn_toward_heading
from env.world import BACK, COLORS, FORWARD, NOOP, OBJ_TYPES, TURN_LEFT, TURN_RIGHT, ProcWorld


class Explorer:
    MODES = ["navigate", "goto_object", "spin", "wander", "return"]

    def __init__(self, env: ProcWorld, planner: Planner, rng: np.random.Generator, start):
        self.env, self.pl, self.rng = env, planner, rng
        self.start = start  # (x, z, heading)
        self.queue: list = []
        self.mode = None
        self.path = None
        self.target_heading = None
        self.stuck = 0
        self.last_fwd_pos = None

    def _pick_mode(self, t):
        p = np.array([0.50, 0.20, 0.05, 0.10, 0.15 if t > 30 else 0.0])
        self.mode = self.MODES[self.rng.choice(len(p), p=p / p.sum())]
        e, rng = self.env, self.rng
        self.path, self.target_heading, self.queue = None, None, []
        if self.mode == "navigate":
            self.pl.refresh_obstacles()
            goal = self.pl.random_free_point(rng, e.agent.pos[[0, 2]])
            self.path = self.pl.astar(e.agent.pos[[0, 2]], goal) if goal is not None else None
        elif self.mode == "goto_object":
            i = int(rng.integers(len(e.objs)))
            self.pl.refresh_obstacles(ignore={i})
            self.path = self.pl.astar(e.agent.pos[[0, 2]], e.objs[i].pos[[0, 2]])
            if self.path:
                self.path = self.path[:-max(1, int(1.0 / 0.2))]  # stop ~1m short
        elif self.mode == "return":
            self.pl.refresh_obstacles()
            self.path = self.pl.astar(e.agent.pos[[0, 2]], np.array(self.start[:2]))
            self.target_heading = self.start[2]
        elif self.mode == "spin":
            a = TURN_LEFT if rng.random() < 0.5 else TURN_RIGHT
            self.queue = [a] * int(rng.integers(18, 32))
        elif self.mode == "wander":
            n = int(rng.integers(10, 30))
            a = FORWARD
            for _ in range(n):
                if rng.random() < 0.3:
                    a = rng.choice([FORWARD, FORWARD, TURN_LEFT, TURN_RIGHT, BACK])
                self.queue.append(int(a))
        if self.mode in ("navigate", "goto_object", "return") and not self.path:
            self.mode, self.queue = "spin", [TURN_LEFT] * 12

    def act(self, t) -> int:
        e = self.env
        pos = e.agent.pos[[0, 2]].copy()
        if self.mode is None:
            self._pick_mode(t)
        if self.queue:
            return self.queue.pop(0)
        if self.path:
            # stuck = forward moves that went nowhere (turning doesn't count)
            if self.last_fwd_pos is not None:
                self.stuck = self.stuck + 1 if np.linalg.norm(pos - self.last_fwd_pos) < 1e-3 else 0
            self.last_fwd_pos = None
            while len(self.path) > 1 and np.linalg.norm(self.path[0] - pos) < 0.35:
                self.path.pop(0)
            if self.stuck > 3 or (len(self.path) == 1 and np.linalg.norm(self.path[0] - pos) < 0.3):
                self.path, self.stuck = None, 0
            else:
                look = self.path[min(4, len(self.path) - 1)]
                a = steer(e, look)
                if a == FORWARD:
                    self.last_fwd_pos = pos
                return a
        if self.target_heading is not None:
            a = turn_toward_heading(e, self.target_heading)
            if a is not None:
                return a
        self.mode = None
        return self.act(t)


def generate_episode(seed: int, T: int = 200, split: str = "train", env: ProcWorld | None = None) -> dict:
    rng = np.random.default_rng(seed + (1 << 40 if split == "eval" else 0))
    if env is None or env.split != split:
        env = ProcWorld(split=split)
    obs, _ = env.reset(seed=int(rng.integers(2**31)))
    planner = Planner(env)
    start = (float(env.agent.pos[0]), float(env.agent.pos[2]), float(env.agent.dir))
    ex = Explorer(env, planner, rng, start)

    N = len(env.objs)
    frames = np.zeros((T, *obs.shape), np.uint8)
    prev_action = np.full(T, NOOP, np.int8)
    action = np.zeros(T, np.int8)
    agent = np.zeros((T, 3), np.float32)
    obj_pos = np.zeros((T, N, 2), np.float32)
    visible = np.zeros((T, N), bool)
    carrying = np.full(T, -1, np.int8)
    mode = np.zeros(T, np.int8)
    agent_room = np.zeros(T, np.int8)
    obj_room = np.zeros((T, N), np.int8)

    for t in range(T):
        frames[t] = obs
        s = env.state()
        agent[t], obj_pos[t], visible[t], carrying[t] = s["agent"], s["obj_pos"], s["visible"], s["carrying"]
        agent_room[t], obj_room[t] = s["agent_room"], s["obj_room"]
        a = ex.act(t)
        mode[t] = Explorer.MODES.index(ex.mode) if ex.mode else 0
        action[t] = a
        if t + 1 < T:
            prev_action[t + 1] = a
        obs, *_ = env.step(a)

    d = np.hypot(agent[:, 0] - start[0], agent[:, 1] - start[1])
    h = np.abs((agent[:, 2] - start[2] + math.pi) % (2 * math.pi) - math.pi)
    return {
        "frames": frames, "prev_action": prev_action, "action": action,
        "agent": agent, "obj_pos": obj_pos, "visible": visible, "carrying": carrying,
        "mode": mode, "agent_room": agent_room, "obj_room": obj_room, "at_start": (d < 0.6) & (h < math.radians(20)),
        "obj_type": np.array([OBJ_TYPES.index(o.type) for o in env.obj_info], np.int8),
        "obj_color": np.array([COLORS.index(o.color) for o in env.obj_info], np.int8),
        "rooms": [r.outline[:, [0, 2]].astype(np.float32) for r in env.rooms],
        "bounds": np.array([env.min_x, env.max_x, env.min_z, env.max_z], np.float32),
        "n_rooms": len(env.main_rooms), "seed": seed, "split": split,
    }


class StreamPool:
    """Background worker processes that keep producing episodes into a queue."""

    def __init__(self, n_workers: int = 12, T: int = 200, split: str = "train", base_seed: int = 0,
                 max_queue: int = 256):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=max_queue)
        self.procs = []
        for w in range(n_workers):
            seeds = range(base_seed + w, 10**12, n_workers)
            p = ctx.Process(target=_worker_loop, args=(seeds, T, split, self.q), daemon=True)
            p.start()
            self.procs.append(p)

    def get(self):
        return self.q.get()

    def close(self):
        for p in self.procs:
            p.terminate()


def _worker_loop(seeds, T, split, q):
    env = ProcWorld(split=split)
    for s in seeds:
        q.put(generate_episode(s, T, split, env))
