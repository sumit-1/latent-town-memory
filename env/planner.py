"""Oracle navigation: occupancy grid + A* + a turn-then-move controller.

Uses privileged engine state (walls, object positions). It only generates
exploration streams and expert demonstrations; the learned model never sees it.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import FORWARD, TURN_LEFT, TURN_RIGHT, ProcWorld

RES = 0.2  # grid cell size (world units)


def _seg_dist(pts, segs):
    """Distance from each point (P,2) to the nearest segment (S,2,2)."""
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - closest, axis=-1).min(1)


class Planner:
    def __init__(self, env: ProcWorld, clearance: float = 0.45):
        self.env = env
        e = env
        self.x0, self.z0 = e.min_x, e.min_z
        self.W = int(math.ceil((e.max_x - e.min_x) / RES)) + 1
        self.H = int(math.ceil((e.max_z - e.min_z) / RES)) + 1
        xs = self.x0 + np.arange(self.W) * RES
        zs = self.z0 + np.arange(self.H) * RES
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        self._gx, self._gz = gx, gz
        pts = np.stack([gx.ravel(), gz.ravel()], 1)
        inside = np.zeros(len(pts), bool)
        for r in e.rooms:
            inside |= _inside_poly(pts, r.outline[:, [0, 2]])
        segs = e.wall_segs[:, :, [0, 2]]
        free = inside & (_seg_dist(pts, segs) > clearance)
        self.static_free = free.reshape(self.W, self.H)
        self.free = self.static_free.copy()

    def refresh_obstacles(self, ignore: set[int] = frozenset()):
        """Mark objects (except `ignore` indices and carried ones) as blocked."""
        self.free = self.static_free.copy()
        e = self.env
        for i, o in enumerate(e.objs):
            if i in ignore or o is e.agent.carrying:
                continue
            r = o.radius + e.agent.radius
            self.free &= (self._gx - o.pos[0]) ** 2 + (self._gz - o.pos[2]) ** 2 > r * r

    def cell(self, p):
        return (int(np.clip(round((p[0] - self.x0) / RES), 0, self.W - 1)),
                int(np.clip(round((p[1] - self.z0) / RES), 0, self.H - 1)))

    def world(self, c):
        return np.array([self.x0 + c[0] * RES, self.z0 + c[1] * RES])

    def nearest_free(self, c):
        if self.free[c]:
            return c
        idx = np.argwhere(self.free)
        if len(idx) == 0:
            return c
        k = np.argmin(((idx - np.array(c)) ** 2).sum(1))
        return tuple(idx[k])

    def reachable(self, start) -> np.ndarray:
        """Boolean grid of free cells connected (4-neighbour) to `start`."""
        s = self.nearest_free(self.cell(start))
        seen = np.zeros_like(self.free)
        seen[s] = True
        frontier = [s]
        while frontier:
            nxt = []
            for i, j in frontier:
                for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= n[0] < self.W and 0 <= n[1] < self.H and self.free[n] and not seen[n]:
                        seen[n] = True
                        nxt.append(n)
            frontier = nxt
        return seen

    def random_free_point(self, rng, start=None):
        idx = np.argwhere(self.reachable(start) if start is not None else self.free)
        if len(idx) == 0:
            return None
        return self.world(tuple(idx[rng.integers(len(idx))]))

    def astar(self, start, goal):
        s, g = self.nearest_free(self.cell(start)), self.nearest_free(self.cell(goal))
        openq = [(0.0, s)]
        came = {s: None}
        cost = {s: 0.0}
        nbrs = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
                (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            for di, dj, w in nbrs:
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < self.W and 0 <= n[1] < self.H) or not self.free[n]:
                    continue
                if di and dj and not (self.free[c[0] + di, c[1]] and self.free[c[0], c[1] + dj]):
                    continue
                nc = cost[c] + w
                if nc < cost.get(n, 1e18):
                    cost[n] = nc
                    came[n] = c
                    heapq.heappush(openq, (nc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
        if g not in came:
            return None
        path, c = [], g
        while c is not None:
            path.append(self.world(c))
            c = came[c]
        return path[::-1]


def _inside_poly(pts, poly):
    """Vectorised point-in-convex-polygon (MiniWorld rooms are convex, CCW from top)."""
    inside = np.ones(len(pts), bool)
    n = len(poly)
    signs = []
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        signs.append((b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0]))
    signs = np.stack(signs, 1)
    return inside & ((signs >= -1e-6).all(1) | (signs <= 1e-6).all(1))


def steer(env: ProcWorld, target, tol_deg: float = 12.0) -> int:
    """One controller step toward a 2D target: turn until roughly facing it, then move."""
    fwd, right, _ = env.ego(np.array([target[0], 0, target[1]]))
    err = math.degrees(math.atan2(right, fwd))
    if err > tol_deg:
        return TURN_RIGHT
    if err < -tol_deg:
        return TURN_LEFT
    return FORWARD


def turn_toward_heading(env: ProcWorld, heading: float, tol_deg: float = 10.0):
    """Action to rotate toward an absolute heading, or None when aligned."""
    err = math.degrees((heading - env.agent.dir + math.pi) % (2 * math.pi) - math.pi)
    if abs(err) <= tol_deg:
        return None
    return TURN_LEFT if err > 0 else TURN_RIGHT  # turn_left increases dir
