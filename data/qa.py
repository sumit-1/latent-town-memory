"""Templated Q&A from engine state.

Each question is asked at a step t and may only use what happened up to t.
Every item carries a visibility split:
    0 = target in view now, 1 = out of view < 50 steps, 2 = out of view >= 50 steps
(for count / order questions the split uses the *oldest* relevant sighting).

Answers come from a small closed vocabulary, so a cheap classification head can
measure memory before the LLM is involved; the text form feeds the LLM later.
"""
from __future__ import annotations

import math

import numpy as np

from env.world import COLORS, DIRECTIONS_8, OBJ_TYPES, direction8

# Perceptually near colours (CIELAB dE76 < 50 on MiniWorld's palette: only blue-purple, dE ~45).
# A person asked about a "blue key" who only saw a purple one would point at the purple one, so
# near-colour matches are treated as acceptable / preferred answers rather than "not seen".
NEAR_DE = 50.0


def _lab(rgb):
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ rgb / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _near_table():
    from miniworld.entity import COLORS as RGB
    L = [_lab(np.asarray(RGB[c], float)) for c in COLORS]
    return {(i, j) for i in range(len(COLORS)) for j in range(len(COLORS))
            if i != j and np.linalg.norm(L[i] - L[j]) < NEAR_DE}


NEAR = _near_table()  # set of (colour_idx, colour_idx) pairs, symmetric

QTYPES = ["identify", "exists", "direction", "count", "same_room", "order"]
SPLITS = ["in_view", "out<50", "out>=50"]
ANSWERS = (COLORS + OBJ_TYPES + ["yes", "no"] + DIRECTIONS_8
           + [str(i) for i in range(11)] + ["first", "second", "not seen"])
A2I = {a: i for i, a in enumerate(ANSWERS)}

TEMPLATES = {
    "identify": ["What colour was the {type}?", "What colour is the {type} you saw?",
                 "Tell me the colour of the {type}."],
    "exists": ["Have you seen a {color} {type}?", "Did you come across a {color} {type}?",
               "Was there a {color} {type} anywhere you've been?"],
    "direction": ["Where is the {color} {type} relative to you?", "Which direction is the {color} {type}?",
                  "If you had to point at the {color} {type}, which way?"],
    "count": ["How many {types} have you seen so far?", "Count the {types} you've seen.",
              "How many {types} have you come across?"],
    "same_room": ["Is the {color} {type} in the same room as you?", "Are you in the room with the {color} {type}?"],
    "order": ["Which did you see first: the {a} or the {b}?", "Did you spot the {a} or the {b} earlier?"],
}


def _name(ep, i):
    return f"{COLORS[ep['obj_color'][i]]} {OBJ_TYPES[ep['obj_type'][i]]}"


def _split(gap: int) -> int:
    return 0 if gap == 0 else (1 if gap < 50 else 2)


def make_questions(ep: dict, rng: np.random.Generator, n: int = 8, t_min: int = 20) -> list[dict]:
    T = len(ep["frames"])
    vis = ep["visible"]
    out, tries = [], 0
    while len(out) < n and tries < n * 20:
        tries += 1
        t = int(rng.integers(t_min, T))
        q = _one(ep, vis, t, QTYPES[rng.integers(len(QTYPES))], rng)
        if q is not None:
            q["t"] = t
            out.append(q)
    return out


def _answer_about(ep, t, qtype, i):
    if qtype == "direction":
        x, z, d = ep["agent"][t]
        v = ep["obj_pos"][t, i] - np.array([x, z])
        fwd = v[0] * math.cos(d) - v[1] * math.sin(d)
        right = v[0] * math.sin(d) + v[1] * math.cos(d)
        return DIRECTIONS_8[direction8(fwd, right)]
    ar, orr = int(ep["agent_room"][t]), int(ep["obj_room"][t, i])
    if ar < 0:
        return None
    return "yes" if ar == orr else "no"


def _one(ep, vis, t, qtype, rng):
    seen_upto = vis[: t + 1]
    seen = seen_upto.any(0)
    if not seen.any():
        return None
    last = np.where(seen, t - np.argmax(seen_upto[::-1], 0), -1)  # last step visible
    first = np.where(seen, np.argmax(seen_upto, 0), -1)
    combos = [(int(ep["obj_type"][i]), int(ep["obj_color"][i])) for i in range(len(seen))]
    seen_idx = np.flatnonzero(seen)

    def unique_seen():
        # seen objects whose (type,colour) is unique in the level
        return [i for i in seen_idx if combos.count(combos[i]) == 1]

    tmpl = TEMPLATES[qtype][rng.integers(len(TEMPLATES[qtype]))]

    if qtype == "identify":
        # type must be unique in the whole level, so "the {type}" is unambiguous
        cands = [i for i in seen_idx if (ep["obj_type"] == ep["obj_type"][i]).sum() == 1]
        if not cands:
            return None
        i = cands[rng.integers(len(cands))]
        co = int(ep["obj_color"][i])
        return dict(qtype=qtype, q=tmpl.format(type=OBJ_TYPES[ep["obj_type"][i]]),
                    a=COLORS[co], split=_split(t - last[i]), target=[int(i)],
                    alt=[COLORS[j] for (k, j) in NEAR if k == co])

    if qtype == "exists":
        if rng.random() < 0.5:
            i = seen_idx[rng.integers(len(seen_idx))]
            ty, co = combos[i]
            return dict(qtype=qtype, q=tmpl.format(color=COLORS[co], type=OBJ_TYPES[ty]), a="yes",
                        split=_split(t - last[i]), target=[int(i)])
        seen_combos = {combos[i] for i in seen_idx}
        while True:
            ty, co = int(rng.integers(3)), int(rng.integers(len(COLORS)))
            if (ty, co) not in seen_combos:
                break
        # negatives: split by how long since *anything* was last seen is meaningless; use the
        # oldest sighting so "no" isn't trivially answerable from the current frame
        near_seen = any(combos[i][0] == ty and (co, combos[i][1]) in NEAR for i in seen_idx)
        return dict(qtype=qtype, q=tmpl.format(color=COLORS[co], type=OBJ_TYPES[ty]), a="no",
                    split=_split(t - int(last[seen_idx].min())), target=[],
                    alt=["yes"] if near_seen else [])

    if qtype in ("direction", "same_room") and rng.random() < 0.2:
        # negatives: ask about something not seen yet (absent, or present but not yet seen) so the
        # model learns to say "not seen" instead of hallucinating a direction
        seen_combos = {combos[i] for i in seen_idx}
        while True:
            ty, co = int(rng.integers(3)), int(rng.integers(len(COLORS)))
            if (ty, co) not in seen_combos:
                break
        near = [i for i in unique_seen() if combos[i][0] == ty and (co, combos[i][1]) in NEAR]
        if len(near) == 1:  # a same-type object of a perceptually near colour was seen: answer about it
            i = near[0]
            a = _answer_about(ep, t, qtype, i)
            if a is None:
                return None
            return dict(qtype=qtype, q=tmpl.format(color=COLORS[co], type=OBJ_TYPES[ty]), a=a,
                        split=_split(t - last[i]), target=[int(i)], near=True)
        return dict(qtype=qtype, q=tmpl.format(color=COLORS[co], type=OBJ_TYPES[ty]), a="not seen",
                    split=_split(t - int(last[seen_idx].min())), target=[])

    if qtype in ("direction", "same_room"):
        cands = unique_seen()
        if not cands:
            return None
        i = cands[rng.integers(len(cands))]
        ty, co = combos[i]
        a = _answer_about(ep, t, qtype, i)
        if a is None:
            return None
        return dict(qtype=qtype, q=tmpl.format(color=COLORS[co], type=OBJ_TYPES[ty]), a=a,
                    split=_split(t - last[i]), target=[int(i)])

    if qtype == "count":
        ty = int(rng.integers(3))
        idx = [i for i in seen_idx if ep["obj_type"][i] == ty]
        oldest = int(last[idx].min()) if idx else int(last[seen_idx].min())
        plural = {"box": "boxes", "ball": "balls", "key": "keys"}[OBJ_TYPES[ty]]
        return dict(qtype=qtype, q=tmpl.format(types=plural), a=str(len(idx)),
                    split=_split(t - oldest), target=[int(i) for i in idx])

    if qtype == "order":
        cands = unique_seen()
        if len(cands) < 2:
            return None
        i, j = rng.choice(cands, 2, replace=False)
        if first[i] == first[j]:
            return None
        a = "first" if first[i] < first[j] else "second"
        return dict(qtype=qtype, q=tmpl.format(a=_name(ep, i), b=_name(ep, j)), a=a,
                    split=_split(t - int(max(first[i], first[j]))), target=[int(i), int(j)])
    return None
