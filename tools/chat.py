"""Talk to the agent about a world it explored.

Generates a fresh held-out episode (unseen layout), saves a contact sheet of what the agent saw
plus the top-down map, runs the world model's memory over the walk, then answers your questions
from memory alone (the LLM never sees frames, only the 64 memory tokens at the chosen step).

Usage:
  python -m tools.chat --qa qa_v2 --seed 3                 # interactive
  python -m tools.chat --qa qa_v2 --seed 3 --ask "Where is the red key relative to you?"
In the prompt:  "@120 question"  asks at step 120 (default: the last step).  "quit" exits.
After each answer the true answer is shown when the question matches a known template.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.stream import generate_episode
from env.world import COLORS, DIRECTIONS_8, OBJ_TYPES, direction8
from models.world import WorldModel
from train.phase3_qa import LLM, Bridge, Prompter, generate, rollout_mem
from tools.viz_episode import draw

DEV = "cuda"


def truth(ep, t, q):
    """Ground truth for direction / exists / count style questions (best effort, for display)."""
    ql = q.lower()
    vis = ep["visible"][: t + 1].any(0)
    names = [(COLORS[ep["obj_color"][i]], OBJ_TYPES[ep["obj_type"][i]]) for i in range(len(vis))]
    for i, (c, ty) in enumerate(names):
        if f"{c} {ty}" in ql:
            if not vis[i]:
                return "not seen yet" if "where" in ql or "direction" in ql else "no"
            if "where" in ql or "direction" in ql or "point" in ql:
                x, z, d = ep["agent"][t]
                v = ep["obj_pos"][t, i] - np.array([x, z])
                f = v[0] * math.cos(d) - v[1] * math.sin(d)
                r = v[0] * math.sin(d) + v[1] * math.cos(d)
                return f"{DIRECTIONS_8[direction8(f, r)]} ({math.hypot(f, r):.1f} m)"
            if "room" in ql:
                return "yes" if ep["agent_room"][t] == ep["obj_room"][t, i] else "no"
            return "yes"
    for c in COLORS:
        for ty in OBJ_TYPES:
            if f"{c} {ty}" in ql:  # named object is not in this world at all
                return "no" if ("seen" in ql or "come across" in ql or "anywhere" in ql) else "not seen"
    for ty, pl in (("box", "boxes"), ("ball", "balls"), ("key", "keys")):
        if pl in ql and ("how many" in ql or "count" in ql):
            return str(sum(1 for i, (c, y) in enumerate(names) if y == ty and vis[i]))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="qa_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--ask", action="append", default=None)
    a = ap.parse_args()

    ck = torch.load(f"runs/{a.qa}/ckpt.pt", map_location=DEV, weights_only=False)
    world = WorldModel(ck["args"]["kind"], target=ck["args"].get("target", "pixels"),
                       horizons=tuple(int(k) for k in ck["args"]["horizons"].split(","))).to(DEV).eval()
    world.load_state_dict(ck["model"])
    tok = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, use_kernels=False).to(DEV)
    llm = PeftModel.from_pretrained(llm, f"runs/{a.qa}/lora").eval()
    bridge = Bridge(d_llm=llm.config.hidden_size).to(DEV).eval()
    bridge.load_state_dict(torch.load(f"runs/{a.qa}/bridge.pt", map_location=DEV)["bridge"])
    prompter = Prompter(tok)

    print(f"exploring a new (held-out) world, seed {a.seed}...", flush=True)
    ep = generate_episode(50_000 + a.seed, a.T, "eval")
    os.makedirs("runs/chat", exist_ok=True)
    sheet = f"runs/chat/world_seed{a.seed}.png"
    draw(ep, sheet)
    mem = rollout_mem(world, [ep])[0]  # (T, M, D)
    objs = ", ".join(f"{COLORS[c]} {OBJ_TYPES[t]}" for t, c in zip(ep["obj_type"], ep["obj_color"]))
    print(f"walk saved to {sheet}\n(objects in this world, hidden from the model: {objs})\n", flush=True)

    def answer(line):
        t = a.T - 1
        if line.startswith("@"):
            s, _, line = line[1:].partition(" ")
            t = max(0, min(a.T - 1, int(s)))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            pm = bridge(mem[t][None])
            out = generate(llm, prompter, pm, [{"q": line.strip(), "a": None}], max_new=6)[0]
        tr = truth(ep, t, line)
        print(f"[step {t}] agent: {out.strip()}" + (f"    (truth: {tr})" if tr else ""), flush=True)

    if a.ask:
        for q in a.ask:
            answer(q)
        return
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            break
        if line.lower() in ("quit", "exit", "q"):
            break
        if line:
            answer(line)


if __name__ == "__main__":
    main()
