"""Town episodes from the Godot world: explorer policy, landmark visibility, events.

An episode is a T-step first-person walk through one procedural town (godot_town/main.gd):
  frames      (T, S, S, 3) uint8   downsampled from the 128 px render
  action      (T,)  action taken at t (0 left, 1 right, 2 fwd, 3 back)
  prev_action (T,)  action that led to frame t (NOOP=4 at t=0)
  agent       (T, 3) x, z, yaw
  side        (T,)  +1 east / -1 west of the river      on_bridge (T,) bool
  lm_visible  (T, n_lm) bool, landmark in view with line of sight (2.5D occlusion test)
  lm_types    list of landmark names, lm_pos (n_lm, 2), world dict (full town description)
Engine state is only used for labels / evaluation, never as model input.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from env.godot_client import GodotTown

NOOP = 4
HFOV = math.radians(75.0)      # Godot fov=75 (vertical); the viewport is square so horizontal = vertical
VIS_RANGE = 70.0
EYE = 1.6
ROOF = {"church": 17.0, "townhall": 13.5, "tavern": 8.4, "market": 2.6, "well": 2.9}  # top heights


class Vis:
    """Landmark visibility with 2.5D occlusion by building footprints."""

    def __init__(self, world):
        b = world["buildings"]
        self.types = [x["type"] for x in b]
        self.xz = np.array([[x["x"], x["z"]] for x in b])
        self.rot = np.array([x["rot"] for x in b])
        self.hw = np.array([x["w"] / 2 for x in b])
        self.hd = np.array([x["d"] / 2 for x in b])
        self.h = np.array([ROOF.get(x["type"], x["h"] + 2.0) for x in b])   # eaves + roof
        self.lm = [i for i, t in enumerate(self.types) if t != "house"]

    def _blocked(self, p, q, hq, skip):
        """Does segment eye(p, EYE) -> (q, hq) pass through any other building below its roof?"""
        d = q - p
        c, s = np.cos(self.rot), np.sin(self.rot)
        # into each rect's local frame (inverse of Godot's y-rotation)
        def loc(v, o):
            dx, dz = v[0] - o[:, 0], v[1] - o[:, 1]
            return c * dx - s * dz, s * dx + c * dz
        px, pz = loc(p, self.xz)
        dx, dz = c * d[0] - s * d[1], s * d[0] + c * d[1]
        t0, t1 = np.zeros(len(px)), np.ones(len(px))
        for pp, dd, h in ((px, dx, self.hw), (pz, dz, self.hd)):   # Liang-Barsky slab clipping
            with np.errstate(divide="ignore", invalid="ignore"):
                ta, tb = (-h - pp) / dd, (h - pp) / dd
            lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
            par = np.abs(dd) < 1e-9
            lo = np.where(par, np.where(np.abs(pp) <= h, -np.inf, np.inf), lo)
            hi = np.where(par, np.where(np.abs(pp) <= h, np.inf, -np.inf), hi)
            t0, t1 = np.maximum(t0, lo), np.minimum(t1, hi)
        hit = t0 < t1
        hit[skip] = False
        if not hit.any():
            return False
        line_h = EYE + t0 * (hq - EYE)              # height of the sight line where it enters the rect
        return bool((hit & (self.h > line_h)).any())

    def visible(self, x, z, yaw):
        p = np.array([x, z])
        fwd = np.array([-math.sin(yaw), -math.cos(yaw)])
        out = np.zeros(len(self.lm), bool)
        for k, i in enumerate(self.lm):
            c, s = math.cos(self.rot[i]), math.sin(self.rot[i])
            pts = [(self.xz[i], self.h[i])]
            for lx, lz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                ox, oz = lx * self.hw[i] * 0.8, lz * self.hd[i] * 0.8
                pts.append((self.xz[i] + [ox * c + oz * s, -ox * s + oz * c], self.h[i] * 0.5))
            for q, hq in pts:
                v = q - p
                dist = np.linalg.norm(v)
                if dist > VIS_RANGE or dist < 0.5:
                    continue
                if abs(math.atan2(fwd[0] * v[1] - fwd[1] * v[0], fwd @ v)) > HFOV / 2:
                    continue
                if not self._blocked(p, q, hq, i):
                    out[k] = True
                    break
        return out


def _graph(world):
    nodes = np.array(world["nodes"])
    nbr = {i: [] for i in range(len(nodes))}
    for a, b, cross in world["edges"]:
        w = float(np.linalg.norm(nodes[a] - nodes[b]))
        nbr[a].append((b, w, cross)); nbr[b].append((a, w, cross))
    return nodes, nbr


def route(nodes, nbr, s, g):
    dist, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == g:
            break
        if d > dist[u]:
            continue
        for v, w, _ in nbr[u]:
            if d + w < dist.get(v, 1e18):
                dist[v], prev[v] = d + w, u
                heapq.heappush(pq, (d + w, v))
    path = [g]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return path[::-1]


class TownExplorer:
    """Routes between street nodes (often across bridges), detours to look at landmarks,
    occasional look-around spins."""

    def __init__(self, world, rng):
        self.nodes, self.nbr = _graph(world)
        self.rng = rng
        self.lm = [(b["type"], np.array([b["x"], b["z"]])) for b in world["buildings"] if b["type"] != "house"]
        self.plan, self.look, self.spin = [], None, 0

    def _new_plan(self, p):
        cur = int(np.argmin(np.linalg.norm(self.nodes - p, axis=1)))
        if self.rng.random() < 0.35:                      # visit a landmark: go to its nearest node, then look at it
            _, q = self.lm[self.rng.integers(len(self.lm))]
            goal = int(np.argmin(np.linalg.norm(self.nodes - q, axis=1)))
            self.look = q
        else:
            goal = int(self.rng.integers(len(self.nodes)))
            self.look = None
        if goal == cur:
            goal = self.nbr[cur][0][0]
        self.plan = [self.nodes[k] for k in route(self.nodes, self.nbr, cur, goal)[1:]]

    def act(self, st):
        p = np.array([st["x"], st["z"]])
        if self.spin > 0:
            self.spin -= 1
            return 0
        if not self.plan:
            if self.look is not None:                     # face the landmark for a few steps
                tgt, self.look = self.look, None
                self.plan = [("face", tgt, 6)]
            else:
                if self.rng.random() < 0.15:
                    self.spin = 24                        # 24 x 15 deg = full turn
                self._new_plan(p)
                return self.act(st)
        head = self.plan[0]
        if isinstance(head, tuple):                       # ("face", target, n)
            _, tgt, n = head
            a = _steer(st, tgt, tol=0.2)
            if a == 2:
                self.plan[0] = ("face", tgt, n - 1)
                if n <= 1:
                    self.plan.pop(0)
                return 0 if n % 2 else 1             # small left/right glances while looking
            return a
        if np.linalg.norm(head - p) < 1.0:
            self.plan.pop(0)
            return self.act(st)
        return _steer(st, head)


def _steer(st, tgt, tol=0.15):
    d = np.asarray(tgt) - [st["x"], st["z"]]
    want = math.atan2(-d[0], -d[1])
    err = (want - st["yaw"] + math.pi) % (2 * math.pi) - math.pi
    return 0 if err > tol else (1 if err < -tol else 2)


def generate_town_episode(env: GodotTown, seed: int, T: int = 1000, out_size: int = 64) -> dict:
    rng = np.random.default_rng(seed)
    img, st, world = env.reset(seed)
    vis = Vis(world)
    ex = TownExplorer(world, rng)
    f = env.size // out_size
    frames = np.zeros((T, out_size, out_size, 3), np.uint8)
    action = np.zeros(T, np.int64)
    prev_action = np.full(T, NOOP, np.int64)
    agent = np.zeros((T, 3), np.float32)
    side = np.zeros(T, np.int8)
    on_bridge = np.zeros(T, bool)
    lm_visible = np.zeros((T, len(vis.lm)), bool)
    stuck = 0
    for t in range(T):
        frames[t] = img.reshape(out_size, f, out_size, f, 3).mean((1, 3)).astype(np.uint8) if f > 1 else img
        agent[t] = (st["x"], st["z"], st["yaw"])
        side[t], on_bridge[t] = st["side"], st["on_bridge"]
        lm_visible[t] = vis.visible(st["x"], st["z"], st["yaw"])
        a = ex.act(st)
        if st.get("blocked"):
            stuck += 1
            if stuck > 3:                              # unstick: turn and re-plan
                a, ex.plan, stuck = int(rng.integers(0, 2)), [], 0
        else:
            stuck = 0
        a = 2 if a == NOOP else a
        action[t] = a
        if t + 1 < T:
            prev_action[t + 1] = a
        img, st = env.step(a)
    return dict(frames=frames, action=action, prev_action=prev_action, agent=agent, side=side,
                on_bridge=on_bridge, lm_visible=lm_visible, lm_types=[vis.types[i] for i in vis.lm],
                lm_pos=vis.xz[vis.lm].astype(np.float32), world=world, seed=seed)


# ----------------------------------------------------------------------------- training adapter
LANDMARKS = ["church", "tavern", "bakery", "blacksmith", "townhall", "mill", "market", "well"]
MW_NOOP = 6   # MiniWorld noop token; town actions 0-3 already match MiniWorld ids


def town_window(ep: dict, t0: int, T: int) -> dict:
    """Slice of a town episode in the MiniWorld episode format train/phase1_world.py expects.
    Heading converted so MiniWorld's fwd=(cos d, -sin d) equals Godot's (-sin yaw, -cos yaw).
    Landmarks play the role of objects: type = LANDMARKS index, colour 0, static position."""
    sl = slice(t0, t0 + T)
    agent = ep["agent"][sl].copy()
    agent[:, 2] = agent[:, 2] + math.pi / 2
    prev = ep["prev_action"][sl].astype(np.int64).copy()
    prev[prev == NOOP] = MW_NOOP
    prev[0] = MW_NOOP                                         # memory starts empty at the window start
    n = len(ep["lm_types"])
    return dict(frames=ep["frames"][sl], action=ep["action"][sl].astype(np.int64), prev_action=prev,
                agent=agent, visible=ep["lm_visible"][sl],
                obj_pos=np.broadcast_to(ep["lm_pos"][None], (T, n, 2)).astype(np.float32),
                obj_type=np.array([LANDMARKS.index(t) for t in ep["lm_types"]]),
                obj_color=np.zeros(n, np.int64), side=ep["side"][sl], seed=ep["seed"], t0=t0,
                # raw town fields for data/town_qa.py (Godot yaw convention)
                agent_godot=ep["agent"][sl], lm_visible=ep["lm_visible"][sl], lm_types=ep["lm_types"],
                lm_pos=ep["lm_pos"], on_bridge=ep["on_bridge"][sl], world=ep["world"])


class TownPool:
    """Drop-in for data.stream.StreamPool: random T-step windows from pre-generated town episodes
    (runs/town_data, written by tools/gen_town_data.py). Reloads the file list so episodes still
    being generated join the pool."""

    class _Q:
        @staticmethod
        def empty():
            return True

    def __init__(self, T: int, seeds=(1000, 1400), seed: int = 0, root: str = "runs/town_data",
                 cross_frac: float = 0.0, qa: bool = False, max_eps: int = 0, refresh_every: int = 500):
        """max_eps > 0: streaming mode. Keep only the max_eps most recently generated towns in the pool
        (older ones are evicted for good), refreshing every refresh_every samples. With generators
        running alongside training, each town is used a few times and never again, like MiniWorld."""
        self.qa, self.max_eps, self.refresh_every = qa, max_eps, refresh_every
        from pathlib import Path
        self.T, self.seeds, self.root, self.cross_frac = T, seeds, Path(root), cross_frac
        self.rng = np.random.default_rng(seed)
        self.eps, self.loaded, self.q, self.n_get = [], set(), self._Q(), 0
        self._refresh()

    def _refresh(self):
        from tools.gen_town_data import load_episode
        files = []
        for f in self.root.glob("ep_*.npz"):
            s = int(f.stem.split("_")[1]) if f.stem.split("_")[1].isdigit() else -1
            if self.seeds[0] <= s < self.seeds[1] and s not in self.loaded and not 9000 <= s < 9100:  # held-out
                files.append((f.stat().st_mtime, s, f))
        files.sort()
        if self.max_eps:
            files = files[-self.max_eps:]
        for _, s, f in files:
            try:
                self.eps.append(load_episode(f)); self.loaded.add(s)
            except Exception:          # file still being written
                pass
        if self.max_eps and len(self.eps) > self.max_eps:
            self.eps = self.eps[-self.max_eps:]
        if not self.eps:
            raise RuntimeError(f"no town episodes in {self.root} for seeds {self.seeds}")

    def get(self):
        self.n_get += 1
        if self.n_get % self.refresh_every == 0:
            self._refresh()
        ep = self.eps[self.rng.integers(len(self.eps))]
        w = town_window(ep, _pick_t0(ep, self.T, self.rng, self.cross_frac), self.T)
        return qa_view(w) if self.qa else w

    def close(self):
        pass


def qa_view(w):
    """Q&A runs: 'visible' (inventory aux targets) uses the same strict 'seen' as data/town_qa.py."""
    from data.town_qa import precompute
    precompute(w)
    w["visible"] = w["_strong"]
    return w


def _pick_t0(ep, T, rng, cross_frac):
    """Random window start; with prob. cross_frac one whose middle (20..T-20) contains a river crossing."""
    n = len(ep["frames"])
    if cross_frac > 0 and rng.random() < cross_frac:
        ch = np.flatnonzero(ep["side"][1:] != ep["side"][:-1]) + 1
        ok = [c for c in ch if c - (T - 20) >= 0 or c >= 20]
        if len(ok):
            c = int(ok[rng.integers(len(ok))])
            lo, hi = max(0, c - (T - 20)), min(n - T, c - 20)
            if lo <= hi:
                return int(rng.integers(lo, hi + 1))
    return int(rng.integers(0, n - T + 1))


def town_eval_set(n: int, T: int, root: str = "runs/town_data", cross_frac: float = 0.0,
                  qa: bool = False, base: int = 9000) -> list[dict]:
    """Held-out towns (seeds 9000+). cross_frac=0: the first T steps of each (world-model eval);
    otherwise a fixed, seeded window choice biased towards river crossings (QA eval)."""
    from tools.gen_town_data import load_episode
    rng = np.random.default_rng(31337)
    out = []
    for i in range(n):
        ep = load_episode(f"{root}/ep_{base + i}.npz")
        w = town_window(ep, _pick_t0(ep, T, rng, cross_frac) if cross_frac else 0, T)
        out.append(qa_view(w) if qa else w)
    return out
