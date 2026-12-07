"""Talk to the agent about a town it walked through.

Takes a held-out town (seed 9000+, never trained on) from runs/town_data, picks a window of the walk
(by default one that crosses the river), saves a contact sheet + map of what the agent saw, runs the
world model's memory over the walk, then answers questions from memory alone (the LLM never sees frames).

Usage:
  python -m tools.town_chat --qa tqa_v0 --town 3                    # interactive
  python -m tools.town_chat --qa tqa_v0 --town 3 --ask "Have we crossed the river?" --ask "Which way is the bakery?"
In the prompt: "@120 question" asks at step 120 of the window (default: the last step). "quit" exits.
The true answer is shown next to each reply when the question names a known pattern.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.town_qa import DIRECTIONS_8, DIST_BINS, LM_TEXT, direction8, ego, precompute, river_side
from data.town_stream import _pick_t0, town_window
from models.world import WorldModel
from tools.gen_town_data import load_episode
from tools.town_preview import draw_map
from train.phase3_qa import LLM, SYSTEM_TOWN, system_for, Bridge, Prompter, generate, rollout_mem

DEV = "cuda"


def truth(ep, t, q):
    ql = q.lower().replace("town hall", "townhall")
    cross = int(ep["_cross"][t])
    if "river" in ql and ("how many" in ql or "times" in ql):
        return str(cross)
    if "river" in ql and "before or after" not in ql and ("crossed" in ql or "cross" in ql or "other side" in ql) and "side of the river?" not in ql:
        return "yes" if cross else "no"
    names = [n for n in ep["lm_types"] if n in ql]
    strong = ep["_strong"][: t + 1]
    first = {n: (int(np.argmax(strong[:, i])) if strong[:, i].any() else None) for i, n in enumerate(ep["lm_types"])}
    if len(names) == 2 and ("first" in ql or "earlier" in ql):
        a_, b_ = sorted(names, key=lambda n: ql.index(n))
        if first[a_] is None or first[b_] is None:
            return "(one of them not seen)"
        return "first" if first[a_] < first[b_] else "second"
    if names and "before or after" in ql:
        ch = np.flatnonzero(np.diff(ep["_cross"][: t + 1]))
        i = ep["lm_types"].index(names[0])
        if not len(ch) or first[names[0]] is None:
            return "(no crossing / not seen)"
        tc = int(ch[0]) + 1
        bef, aft = strong[:tc, i].any(), strong[tc:, i].any()
        return "before" if bef and not aft else ("after" if aft and not bef else "(both)")
    for i, name in enumerate(ep["lm_types"]):
        if name not in ql:
            continue
        seen = strong[:, i].any()                       # same 35 m rule the model was trained on
        glimpsed = ep["lm_visible"][: t + 1, i].any() and not seen
        if "passed" in ql or "did you see" in ql or "come across" in ql:
            return "yes" if seen else ("(only glimpsed from afar)" if glimpsed else "no")
        if not seen:
            return "(only glimpsed from afar)" if glimpsed else "not seen"
        p = ep["lm_pos"][i]
        f, r = ego(ep["agent_godot"][t], p)
        d = float(np.hypot(f, r))
        if "far" in ql or "near" in ql:
            return f"{next(b for b, hi in DIST_BINS if d < hi)} ({d:.0f} m)"
        if "side" in ql or "bank" in ql:
            return "yes" if river_side(ep["world"], p[0], p[1]) == ep["side"][t] else "no"
        return f"{DIRECTIONS_8[direction8(f, r)]} ({d:.0f} m)"
    return None


def sheet(ep, path):
    T = len(ep["frames"])
    fig = plt.figure(figsize=(15, 6.5))
    idx = np.linspace(0, T - 1, 10).astype(int)
    for k, t in enumerate(idx):
        ax = fig.add_subplot(2, 7, (k // 5) * 7 + k % 5 + 1)
        ax.imshow(ep["frames"][t]); ax.set_xticks([]); ax.set_yticks([])
        seen = [LM_TEXT.get(n, n) for n, v in zip(ep["lm_types"], ep["lm_visible"][t]) if v]
        ax.set_title(f"t={t}" + (" BRIDGE" if ep["on_bridge"][t] else ""), fontsize=8)
        ax.set_xlabel(", ".join(seen) or "-", fontsize=7)
    ax = fig.add_subplot(1, 7, (6, 7))
    draw_map(ax, ep["world"])
    a = ep["agent_godot"]
    ax.plot(a[:, 0], a[:, 1], color="#c2185b", lw=2)
    ax.plot(a[0, 0], a[0, 1], "o", color="#c2185b"); ax.plot(a[-1, 0], a[-1, 1], "*", ms=14, color="#c2185b")
    ax.set_title("walk (o start, * now)", fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="tqa_v0")
    ap.add_argument("--town", type=int, default=0, help="held-out town index 0-49 (seed 9000+i)")
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--no_cross", action="store_true", help="don't bias the window towards a river crossing")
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
    prompter = Prompter(tok, system_for(torch.load(f"runs/{a.qa}/bridge.pt", map_location="cpu")["args"]))

    full = load_episode(f"runs/town_data/ep_{9000 + a.town}.npz")
    rng = np.random.default_rng(a.town)
    ep = precompute(town_window(full, _pick_t0(full, a.T, rng, 0.0 if a.no_cross else 1.0), a.T))
    os.makedirs("runs/chat", exist_ok=True)
    path = f"runs/chat/town{a.town}.png"
    sheet(ep, path)
    mem = rollout_mem(world, [ep])[0]
    seen = [LM_TEXT.get(n, n) for n, v in zip(ep["lm_types"], ep["lm_visible"].any(0)) if v]
    print(f"held-out town {a.town}: walk saved to {path}\n(river crossings in this walk: {int(ep['_cross'][-1])}; "
          f"landmarks it saw: {', '.join(seen) or 'none'}; hidden from the model)\n", flush=True)

    def answer(line):
        t = a.T - 1
        if line.startswith("@"):
            s, _, line = line[1:].partition(" ")
            t = max(0, min(a.T - 1, int(s)))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out = generate(llm, prompter, bridge(mem[t][None]), [{"q": line.strip(), "a": None}], max_new=6)[0]
        tr = truth(ep, t, line)
        print(f"[step {t}] you: {line.strip()}\n          agent: {out.strip()}" + (f"    (truth: {tr})" if tr else ""),
              flush=True)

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
