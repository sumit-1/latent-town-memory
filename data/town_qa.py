"""Templated Q&A for Godot town episodes (data/town_stream.py).

Each question is asked at step t and only uses what happened up to t.
Every item carries a split like data/qa.py:
    0 = target in view now, 1 = last seen < 50 steps ago, 2 = last seen >= 50 steps ago
(for river questions the gap is measured from the most recent crossing / start).

Question types
    crossed      Have we crossed the river?                         yes / no
    crossings    How many times have we crossed the river?          0..10
    seen         Have we passed the {lm}?                           yes / no
    direction    Which way is the {lm}?                             8 egocentric dirs / not seen
    distance     How far away is the {lm}?                          near / medium / far / not seen
    side         Is the {lm} on our side of the river?              yes / no / not seen
    order        Which did we see first: the {a} or the {b}?        first / second
    bridge_order Did we see the {lm} before or after we first crossed the river?   before / after
"""
from __future__ import annotations

import math

import numpy as np

DIRECTIONS_8 = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]


def direction8(fwd: float, right: float) -> int:          # same convention as env/world.py
    ang = math.degrees(math.atan2(right, fwd)) % 360
    return int(((ang + 22.5) % 360) // 45)

LANDMARKS = ["church", "tavern", "bakery", "blacksmith", "townhall", "mill", "market", "well"]
LM_TEXT = {"townhall": "town hall"}
DIST_BINS = [("near", 15.0), ("medium", 40.0), ("far", 1e9)]
# For Q&A a landmark counts as "seen" only once it was visible within SEEN_M metres. Corner glimpses
# from 40-70 m are 1-2 px at 64 px: whether it was "seen" is barely knowable, and such labels taught
# tqa_v0 to answer "not seen" about landmarks in plain view. Landmarks only ever glimpsed from beyond
# SEEN_M are left out of seen / not-seen questions (neither a clean positive nor a clean negative).
SEEN_M = 35.0

ANSWERS = (["yes", "no", "not seen", "first", "second", "before", "after"]
           + DIRECTIONS_8 + [b for b, _ in DIST_BINS] + [str(i) for i in range(11)])
A2I = {a: i for i, a in enumerate(ANSWERS)}

TEMPLATES = {
    "crossed": ["Have we crossed the river?", "Did we go over the river at any point?",
                "Have we been to the other side of the river?"],
    "crossings": ["How many times have we crossed the river?", "How many river crossings so far?"],
    "seen": ["Have we passed the {lm}?", "Did you see the {lm}?", "Have we come across the {lm}?"],
    "direction": ["Which way is the {lm}?", "Where is the {lm} relative to you?",
                  "Point me to the {lm}."],
    "distance": ["How far away is the {lm}?", "Is the {lm} near or far?"],
    "side": ["Is the {lm} on our side of the river?", "Are we on the same bank as the {lm}?"],
    "order": ["Which did we see first: the {a} or the {b}?", "Did we pass the {a} or the {b} earlier?"],
    "bridge_order": ["Did we see the {lm} before or after we first crossed the river?",
                     "Was the {lm} before or after the first river crossing?"],
}
QTYPES = list(TEMPLATES)
# Extra training phrasings (--para in train/phase3_qa.py). tools/lang_check.py keeps its own held-out set
# of phrasings that appears in neither list, so paraphrase robustness is measured on unseen wording.
PARA_TRAIN = {
    "crossed": ["Have we gone over the river yet?", "Did our walk take us across the river?",
                "Were we ever on a bridge over the river?", "Has our route crossed the river?",
                "So far, have we crossed to the far bank?", "Did we make it across the river?"],
    "crossings": ["How many times did we go over the river?", "How many bridge crossings have we made?",
                  "Number of times we crossed the river?", "How many times have we been across the river so far?",
                  "Tell me how many river crossings we've made."],
    "seen": ["Did we go by the {lm}?", "Have we seen the {lm} on this walk?", "Was the {lm} somewhere along our way?",
             "Did the {lm} come into view at any point?", "Have I walked past the {lm}?", "Did we notice the {lm}?"],
    "direction": ["Where is the {lm} from here?", "In what direction is the {lm}?", "Which direction to the {lm}?",
                  "Where's the {lm} compared to where I'm facing?", "Show me the way to the {lm}.",
                  "Which way should I look to see the {lm}?"],
    "distance": ["How close is the {lm}?", "Is the {lm} close or far away?", "How far is it to the {lm}?",
                 "How near are we to the {lm}?", "Is the {lm} nearby?", "What's the distance to the {lm}?"],
    "side": ["Is the {lm} on this side of the river?", "Is the {lm} on our bank of the river?",
             "Are we on the {lm}'s side of the river?", "Same side of the river as the {lm}?",
             "Is the {lm} on the same riverbank as us?"],
    "order": ["Which did we see earlier, the {a} or the {b}?", "First seen: the {a} or the {b}?",
              "Did the {a} or the {b} come first on our walk?", "Which appeared first: the {a} or the {b}?",
              "Of the {a} and the {b}, which did we pass first?"],
    "bridge_order": ["Did we pass the {lm} before or after crossing the river the first time?",
                     "Before or after our first river crossing, when did we see the {lm}?",
                     "Was the {lm} seen before or after we first went over the river?",
                     "Did the {lm} come before or after the first bridge crossing?"],
}
SPLITS = ["in_view", "out<50", "out>=50"]
# down-sample majority answers so "always say yes" doesn't pay (measured on 3 x 1000-step episodes:
# crossed was 88% yes, bridge_order 85% after, side 66% yes)
DROP = {("crossed", "yes"): 0.75, ("bridge_order", "after"): 0.75, ("side", "yes"): 0.4}
# 200-step training windows (half of them sampled to contain a crossing) are the opposite way round:
# crossed 92% "no", crossings 79% "0", bridge_order 83% "before" before balancing
DROP_SHORT = {("crossed", "no"): 0.6, ("crossings", "0"): 0.6, ("bridge_order", "before"): 0.7,
              ("seen", "yes"): 0.3}


def _txt(lm):
    return LM_TEXT.get(lm, lm)


def _split(gap: int) -> int:
    return 0 if gap == 0 else (1 if gap < 50 else 2)


def river_side(world, x, z):
    rv = np.asarray(world["river"])
    return np.where(np.asarray(x) > np.interp(z, rv[:, 1], rv[:, 0]), 1, -1)


def ego(agent_t, q):
    """(forward, right) metres of point q from the agent at (x, z, yaw); Godot: fwd=(-sin,-cos), right=(cos,-sin)."""
    x, z, yaw = agent_t
    vx, vz = q[0] - x, q[1] - z
    return (-math.sin(yaw) * vx - math.cos(yaw) * vz, math.cos(yaw) * vx - math.sin(yaw) * vz)


def precompute(ep):
    side = ep["side"].astype(int)
    cross = np.zeros(len(side), int)
    cross[1:] = np.cumsum(side[1:] != side[:-1])
    ep["_cross"] = cross                                   # crossings completed by step t
    ep["_lm_side"] = river_side(ep["world"], ep["lm_pos"][:, 0], ep["lm_pos"][:, 1])
    d = np.linalg.norm(ep["lm_pos"][None] - ep["agent"][:, None, :2], axis=2)
    ep["_strong"] = ep["lm_visible"] & (d < SEEN_M)
    return ep


def make_questions(ep: dict, rng: np.random.Generator, n: int = 16, t_min: int = 20,
                   qtypes=None, para: float = 0.0) -> list[dict]:
    """para: probability of rewording each question with a PARA_TRAIN phrasing."""
    if "_cross" not in ep:
        precompute(ep)
    qtypes = qtypes or QTYPES
    T = len(ep["frames"])
    # measured balance: 200-step windows need DROP_SHORT, 500-step windows are balanced as is
    # (every type's majority <= 62%), 1000-step episodes need DROP
    drop = DROP_SHORT if T <= 300 else ({} if T <= 700 else DROP)
    out, tries = [], 0
    while len(out) < n and tries < n * 30:
        tries += 1
        t = int(rng.integers(t_min, T))
        q = _one(ep, t, qtypes[rng.integers(len(qtypes))], rng)
        if q is not None and rng.random() >= drop.get((q["qtype"], q["a"]), 0.0):
            q["t"] = t
            if para and rng.random() < para:
                tm = PARA_TRAIN[q["qtype"]][rng.integers(len(PARA_TRAIN[q["qtype"]]))]
                q["q"] = tm.format(lm=q.get("_lm", ""), a=q.get("_a", ""), b=q.get("_b", ""))
            out.append(q)
    return out


def _one(ep, t, qtype, rng):
    vis = ep["_strong"][: t + 1]
    seen = vis.any(0)
    glimpsed = ep["lm_visible"][: t + 1].any(0) & ~seen      # ambiguous: excluded below
    last = np.where(seen, t - np.argmax(vis[::-1], 0), -1)
    first = np.where(seen, np.argmax(vis, 0), -1)
    names = ep["lm_types"]
    n_lm = len(names)
    tmpl = TEMPLATES[qtype][rng.integers(len(TEMPLATES[qtype]))]
    cross = ep["_cross"]

    if qtype in ("crossed", "crossings"):
        c = int(cross[t])
        ch = np.flatnonzero(np.diff(cross[: t + 1]))
        gap = t - (int(ch[-1]) + 1) if len(ch) else t
        a = ("yes" if c else "no") if qtype == "crossed" else str(min(c, 10))
        return dict(qtype=qtype, q=tmpl, a=a, split=_split(gap))

    if qtype == "order":
        idx = np.flatnonzero(seen)
        if len(idx) < 2:
            return None
        i, j = rng.choice(idx, 2, replace=False)
        if first[i] == first[j]:
            return None
        return dict(qtype=qtype, q=tmpl.format(a=_txt(names[i]), b=_txt(names[j])), _a=_txt(names[i]), _b=_txt(names[j]),
                    a="first" if first[i] < first[j] else "second", split=_split(t - max(first[i], first[j])))

    # single-landmark questions; ~20% negatives (asked about an unseen landmark) where "not seen" is valid
    unseen = np.flatnonzero(~seen & ~glimpsed)
    neg_ok = qtype in ("seen", "direction", "distance", "side")
    if neg_ok and len(unseen) and (rng.random() < (0.4 if qtype == "seen" else 0.2) or not seen.any()):
        i = int(rng.choice(unseen))
        a = "no" if qtype == "seen" else "not seen"
        return dict(qtype=qtype, q=tmpl.format(lm=_txt(names[i])), _lm=_txt(names[i]), a=a, split=2, neg=True)
    idx = np.flatnonzero(seen)
    if not len(idx):
        return None
    i = int(rng.choice(idx))
    split = _split(t - int(last[i]))
    q = tmpl.format(lm=_txt(names[i]))
    p = ep["lm_pos"][i]
    out = _single(ep, t, qtype, q, i, p, split, cross, vis)
    if out is not None:
        out["_lm"] = _txt(names[i])
    return out


def _single(ep, t, qtype, q, i, p, split, cross, vis):
    if qtype == "seen":
        return dict(qtype=qtype, q=q, a="yes", split=split)
    if qtype == "direction":
        f, r = ego(ep.get("agent_godot", ep["agent"])[t], p)
        return dict(qtype=qtype, q=q, a=DIRECTIONS_8[direction8(f, r)], split=split)
    if qtype == "distance":
        d = float(np.hypot(*(p - ep["agent"][t, :2])))   # x, z identical in both conventions
        return dict(qtype=qtype, q=q, a=next(b for b, hi in DIST_BINS if d < hi), split=split)
    if qtype == "side":
        if ep["on_bridge"][t]:
            return None
        return dict(qtype=qtype, q=q, a="yes" if ep["_lm_side"][i] == ep["side"][t] else "no", split=split)
    if qtype == "bridge_order":
        ch = np.flatnonzero(np.diff(cross[: t + 1]))
        if not len(ch):
            return None
        tc = int(ch[0]) + 1
        # ambiguous if the landmark was seen both before and after the crossing
        before, after = vis[:tc, i].any(), vis[tc:, i].any()
        if before == after:
            return None
        return dict(qtype=qtype, q=q, a="before" if before else "after", split=split)
    raise ValueError(qtype)
