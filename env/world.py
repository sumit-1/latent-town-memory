"""Procedural first-person 3D world built on MiniWorld.

1-4 connected rooms, 3-10 objects (box / ball / key x 6 colours), random textures,
lighting and FOV jitter. Exposes engine state (pose, object positions, visibility)
for question generation and evaluation only; never a training input.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from miniworld.entity import COLOR_NAMES, Ball, Box, Key
from miniworld.miniworld import MiniWorldEnv

OBJ_TYPES = ["box", "ball", "key"]
COLORS = list(COLOR_NAMES)  # blue green grey purple red yellow
# Colour x type combos never shown in training: an eval-only generalisation test.
HELDOUT_COMBOS = {("ball", "purple"), ("key", "green"), ("box", "yellow")}

WALL_TEX = ["brick_wall", "concrete", "drywall", "stucco", "wood_planks", "marble", "cinder_blocks", "wood"]
FLOOR_TEX = ["floor_tiles_bw", "asphalt", "wood", "concrete_tiles", "marble", "cardboard", "grass"]
CEIL_TEX = ["concrete_tiles", "ceiling_tiles", "ceiling_tile_noborder", "wood"]

# Actions (MiniWorld ids 0-5). NOOP is only used as "previous action" at t=0.
TURN_LEFT, TURN_RIGHT, FORWARD, BACK, PICKUP, DROP = range(6)
N_ACTIONS = 6
NOOP = 6
ACTION_NAMES = ["left", "right", "forward", "back", "pickup", "drop", "noop"]

DIRECTIONS_8 = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]


@dataclass
class ObjInfo:
    type: str
    color: str


class ProcWorld(MiniWorldEnv):
    def __init__(self, split: str = "train", obs_size: int = 64, max_rooms: int = 4,
                 min_objs: int = 3, max_objs: int = 10, **kw):
        assert split in ("train", "eval")
        self.split = split
        self.max_rooms = max_rooms
        self.min_objs, self.max_objs = min_objs, max_objs
        self.objs: list = []
        self.obj_info: list[ObjInfo] = []
        self.main_rooms: list = []
        super().__init__(max_episode_steps=10**9, obs_width=obs_size, obs_height=obs_size,
                         domain_rand=True, **kw)

    # ------------------------------------------------------------------ layout
    def _gen_world(self):
        rng = self.np_random
        n_rooms = int(rng.integers(1, self.max_rooms + 1))
        widths = rng.uniform(4.5, 8.0, size=2)
        heights = rng.uniform(4.5, 8.0, size=2)
        gap = 1.0

        # random connected subset of the 2x2 grid
        cells = [(int(rng.integers(2)), int(rng.integers(2)))]
        while len(cells) < n_rooms:
            i, j = cells[int(rng.integers(len(cells)))]
            nb = [(i ^ 1, j), (i, j ^ 1)]
            c = nb[int(rng.integers(2))]
            if c not in cells:
                cells.append(c)

        def extent(idx, sizes):
            lo = sum(sizes[:idx]) + gap * idx
            return lo, lo + sizes[idx]

        rooms = {}
        for (i, j) in cells:
            x0, x1 = extent(i, widths)
            z0, z1 = extent(j, heights)
            rooms[(i, j)] = self.add_rect_room(
                min_x=x0, max_x=x1, min_z=z0, max_z=z1,
                wall_tex=WALL_TEX[rng.integers(len(WALL_TEX))],
                floor_tex=FLOOR_TEX[rng.integers(len(FLOOR_TEX))],
                ceil_tex=CEIL_TEX[rng.integers(len(CEIL_TEX))],
            )
        self.main_rooms = list(rooms.values())

        # spanning tree over adjacent cells (+ optional loop) -> doorways
        pairs = [(a, b) for a in cells for b in cells if a < b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
        rng.shuffle(pairs)
        parent = {c: c for c in cells}

        def find(c):
            while parent[c] != c:
                c = parent[c]
            return c

        edges = []
        for a, b in pairs:
            if find(a) != find(b):
                parent[find(a)] = find(b)
                edges.append((a, b))
            elif rng.random() < 0.5:
                edges.append((a, b))
        for a, b in edges:
            ra, rb = rooms[a], rooms[b]
            door = rng.uniform(1.8, 2.6)
            if a[0] != b[0]:  # side by side in x -> door spans z
                lo, hi = max(ra.min_z, rb.min_z), min(ra.max_z, rb.max_z)
                s = rng.uniform(lo + 0.3, hi - door - 0.3)
                self.connect_rooms(ra, rb, min_z=s, max_z=s + door, max_y=2.2)
            else:
                lo, hi = max(ra.min_x, rb.min_x), min(ra.max_x, rb.max_x)
                s = rng.uniform(lo + 0.3, hi - door - 0.3)
                self.connect_rooms(ra, rb, min_x=s, max_x=s + door, max_y=2.2)

        # objects
        area = sum(r.area for r in self.main_rooms)
        cap = max(self.min_objs, int(area / 6))  # avoid unnavigable clutter
        n_objs = min(int(rng.integers(self.min_objs, self.max_objs + 1)), cap)
        self.objs, self.obj_info = [], []
        for _ in range(n_objs):
            if self.split == "eval" and rng.random() < 0.3:
                t, c = sorted(HELDOUT_COMBOS)[rng.integers(len(HELDOUT_COMBOS))]
            else:
                while True:
                    t = OBJ_TYPES[rng.integers(3)]
                    c = COLORS[rng.integers(len(COLORS))]
                    if self.split == "eval" or (t, c) not in HELDOUT_COMBOS:
                        break
            ent = {"box": lambda: Box(color=c, size=float(rng.uniform(0.6, 1.0))),
                   "ball": lambda: Ball(color=c, size=float(rng.uniform(0.5, 0.8))),
                   "key": lambda: Key(color=c)}[t]()
            room = self.main_rooms[rng.integers(len(self.main_rooms))]
            self.place_entity(ent, room=room)
            self.objs.append(ent)
            self.obj_info.append(ObjInfo(t, c))

        self.place_agent(room=self.main_rooms[rng.integers(len(self.main_rooms))])

    # ------------------------------------------------------------- engine state
    @property
    def hfov(self) -> float:
        # square frame -> horizontal fov == vertical fov
        return math.radians(self.agent.cam_fov_y)

    def ego(self, pos) -> tuple[float, float, float]:
        """(forward, right, distance) of a world point in the agent frame."""
        d = self.agent.dir
        v = np.asarray(pos)[[0, 2]] - self.agent.pos[[0, 2]]
        fwd = v[0] * math.cos(d) - v[1] * math.sin(d)
        right = v[0] * math.sin(d) + v[1] * math.cos(d)
        return fwd, right, float(np.hypot(*v))

    def _line_of_sight(self, p, q) -> bool:
        """True if the 2D segment p->q crosses no wall segment."""
        a = self.wall_segs[:, 0][:, [0, 2]]
        b = self.wall_segs[:, 1][:, [0, 2]]
        p, q = np.asarray(p, float), np.asarray(q, float)
        r, s = q - p, b - a
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((a[:, 0] - p[0]) * s[:, 1] - (a[:, 1] - p[1]) * s[:, 0]) / den
            u = ((a[:, 0] - p[0]) * r[1] - (a[:, 1] - p[1]) * r[0]) / den
        hit = (np.abs(den) > 1e-9) & (t > 1e-4) & (t < 1 - 1e-4) & (u >= 0) & (u <= 1)
        return not hit.any()

    def visible(self) -> np.ndarray:
        """Per-object visibility: inside horizontal FOV and not behind a wall."""
        out = np.zeros(len(self.objs), bool)
        half = self.hfov / 2
        ap = self.agent.pos[[0, 2]]
        for i, o in enumerate(self.objs):
            if o is self.agent.carrying:
                continue
            fwd, right, dist = self.ego(o.pos)
            if fwd <= 0.05:
                continue
            ang = math.atan2(right, fwd)
            margin = math.atan2(o.radius, max(dist, 1e-3))
            if abs(ang) > half + margin or dist > 25:
                continue
            out[i] = self._line_of_sight(ap, o.pos[[0, 2]])
        return out

    def room_of(self, pos) -> int:
        """Index of the main room containing pos, or -1 (doorway)."""
        p = np.array([pos[0], 0, pos[-1]])
        for k, r in enumerate(self.main_rooms):
            if r.point_inside(p):
                return k
        return -1

    def state(self) -> dict:
        return {
            "agent": np.array([self.agent.pos[0], self.agent.pos[2], self.agent.dir], np.float32),
            "obj_pos": np.array([o.pos[[0, 2]] for o in self.objs], np.float32),
            "visible": self.visible(),
            "agent_room": self.room_of(self.agent.pos),
            "obj_room": np.array([self.room_of(o.pos) for o in self.objs], np.int8),
            "carrying": next((i for i, o in enumerate(self.objs) if o is self.agent.carrying), -1),
        }


def direction8(fwd: float, right: float) -> int:
    ang = math.degrees(math.atan2(right, fwd)) % 360  # 0 = front, 90 = right
    return int(((ang + 22.5) % 360) // 45)
