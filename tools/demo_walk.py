"""Demo animation: an agent walks a held-out town; we watch what it sees, where its memory thinks it is,
and what it answers about the walk.

Panels:  first-person view (64 px, upscaled)  |  town map: true path vs. path read from memory
         (pose head on the memory, relative to the start pose)  |  live Q&A from memory with truth.

    python -m tools.demo_walk --qa tqa_v6 --town 3 --out runs/demo/walk_town3.gif
    python -m tools.demo_walk --qa tqa_v4/step900 --world town_v3 --town 3     # pose from another world ckpt
Writes a GIF (Pillow; no ffmpeg needed).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.town_qa import LM_TEXT, precompute
from data.town_stream import _pick_t0, town_window
from models.world import WorldModel
from tools.gen_town_data import load_episode
from tools.town_chat import truth
from tools.town_preview import draw_map
from train.phase1_world import AttnProbe
from train.phase3_qa import LLM, Bridge, Prompter, generate, rollout_mem, system_for

DEV = "cuda"


def video_writer(path, fps=12):
    """.mp4 via the ffmpeg bundled with imageio-ffmpeg (no system install), anything else -> GIF."""
    if path.endswith(".mp4"):
        import imageio_ffmpeg
        from matplotlib.animation import FFMpegWriter
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        return FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    return PillowWriter(fps=fps)
SCALE = 16.0   # pose head metres per unit (obj_scale of the town runs)


def load_world(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    w = WorldModel(ck["args"]["kind"], target=ck["args"].get("target", "pixels"),
                   horizons=tuple(int(k) for k in ck["args"]["horizons"].split(","))).to(DEV).eval()
    w.load_state_dict(ck["model"])
    ph = None
    if ck.get("pose_head"):
        ph = AttnProbe(n_out=4).to(DEV).eval()
        ph.load_state_dict(ck["pose_head"])
    return w, ph


def questions_for(ep):
    """A few questions per checkpoint, about landmarks this walk actually saw (plus one it didn't)."""
    seen = [n for n, v in zip(ep["lm_types"], ep["_strong"].any(0)) if v]
    unseen = [n for n, v in zip(ep["lm_types"], ep["lm_visible"].any(0)) if not v]
    txt = lambda n: LM_TEXT.get(n, n)
    qs = ["Have we crossed the river?", "How many times have we crossed the river?"]
    for n in seen[:2]:
        qs += [f"Which way is the {txt(n)}?", f"How far away is the {txt(n)}?"]
    if len(seen) >= 3:
        qs.append(f"Have we passed the {txt(seen[2])}?")
    if unseen:
        qs.append(f"Have we passed the {txt(unseen[0])}?")
    if len(seen) >= 2:
        qs.append(f"Which did we see first: the {txt(seen[0])} or the {txt(seen[1])}?")
    return qs


def last_eval(run, step=None, key="eval/model/ALL/in_view"):
    rows = [json.loads(l) for l in open(f"runs/{run}/metrics.jsonl") if key in l]
    rows = [r for r in rows if key in r]
    if step is not None:
        rows = [r for r in rows if r.get("step") == step] or rows
    return rows[-1]


def results_text(a):
    run, _, st = a.qa.partition("/")
    ev = last_eval(run, int(st[4:]) if st.startswith("step") else None)
    m = [ev[f"eval/model/ALL/{s}"] for s in ("in_view", "out<50", "out>=50")]
    sh = [ev[f"eval/shuffled/ALL/{s}"] for s in ("in_view", "out<50", "out>=50")]
    k = "eval/head_err_deg[t>=150]"
    p1, p0 = last_eval(a.pose_run, key=k), last_eval(a.pose_base, key=k)
    return [
        ("Answers about the walk, in towns never seen in training",
         f"{np.mean(m):.0%} correct from memory   vs   {np.mean(sh):.0%} with another walk's memory swapped in"),
        ("…even for things last seen 50+ steps ago",
         f"{m[2]:.0%} correct   (in view now {m[0]:.0%}, seen < 50 steps ago {m[1]:.0%})"),
        ("Where am I? (read out of memory, after 150+ steps)",
         f"heading error {p0[k]:.0f}° → {p1[k]:.0f}°,  position error {p0['eval/pos_err_m[t>=150]']:.0f} m → "
         f"{p1['eval/pos_err_m[t>=150]']:.0f} m   after adding a self-pose training signal"),
        ("Data & compute", "~10,000 procedurally generated Godot towns; test towns never used in training; one 12 GB laptop GPU"),
        ("Honest limits", a.limits),
    ]


def slide_intro(ax, town, label):
    ax.text(0.5, 0.78, f"Town #{town}: procedurally generated", ha="center", fontsize=26, weight="bold")
    ax.text(0.5, 0.64, "The AI has never seen this town before — it was held out of all training.",
            ha="center", fontsize=16)
    ax.text(0.5, 0.50, "It walks 500 steps seeing only 64×64-pixel frames.\n"
            "Every answer comes from its compact memory of the walk — the language model never sees an image.",
            ha="center", fontsize=13, color="#333", linespacing=1.6)
    if label:
        ax.text(0.5, 0.30, f"(shown: {label})", ha="center", fontsize=11, color="#777")


def slide_arch(ax):
    from matplotlib.patches import FancyBboxPatch

    def box(x, y, w, h, title, sub, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=col, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=8.5, color="#222", linespacing=1.3)

    def arrow(x0, y0, x1, y1, txt=""):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333"))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.025, txt, ha="center", fontsize=8, color="#555")

    ax.text(0.5, 0.94, "TL;DR — how it works", ha="center", fontsize=22, weight="bold")
    box(0.02, 0.55, 0.13, 0.2, "Eyes", "64×64 frame\n+ last action", "#e3f2fd")
    box(0.21, 0.55, 0.17, 0.2, "World model", "JEPA-style slot memory\n64 slots, fixed size\n(any walk length)", "#c8e6c9")
    box(0.44, 0.55, 0.13, 0.2, "Bridge", "small MLP:\nmemory → 64\nLLM tokens", "#fff9c4")
    box(0.63, 0.55, 0.17, 0.2, "Qwen2.5-0.5B", "language model\n+ LoRA adapter", "#f8bbd0")
    box(0.86, 0.55, 0.12, 0.2, "Answer", "\"back-right\"\n\"yes\", \"2\" …", "#eeeeee")
    arrow(0.15, 0.65, 0.21, 0.65)
    ax.text(0.18, 0.52, "every step", ha="center", fontsize=8, color="#555")
    arrow(0.38, 0.65, 0.44, 0.65)
    arrow(0.57, 0.65, 0.63, 0.65)
    arrow(0.80, 0.65, 0.86, 0.65)
    ax.text(0.715, 0.80, "question in English", ha="center", fontsize=9, color="#555")
    arrow(0.715, 0.79, 0.715, 0.75)
    box(0.13, 0.15, 0.33, 0.25, "How the memory learns (no labels)",
        "predict the next 1–64 frames from memory\n+ recall where landmarks are\n+ keep track of own position & heading",
        "#f1f8e9")
    arrow(0.295, 0.40, 0.295, 0.55)
    box(0.54, 0.15, 0.33, 0.25, "How it learns to talk",
        "auto-generated questions from the game state\n(\"did we cross the river?\" …)\ntrain only bridge + LoRA (+ gentle world tuning)",
        "#fce4ec")
    arrow(0.705, 0.40, 0.705, 0.55)


def slide_results(ax, rows):
    ax.text(0.5, 0.93, "TL;DR — results", ha="center", fontsize=22, weight="bold")
    for k, (h, v) in enumerate(rows):
        y = 0.80 - k * 0.155
        ax.text(0.06, y, h, fontsize=13, weight="bold", va="top")
        ax.text(0.08, y - 0.058, v, fontsize=12, va="top", color="#1a237e" if k < 3 else "#333", wrap=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="tqa_v6")
    ap.add_argument("--world", default=None, help="world ckpt dir for the pose read-out (default: the QA run's)")
    ap.add_argument("--town", type=int, default=3)
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--every", type=int, default=3, help="animation frame every N steps")
    ap.add_argument("--ask_every", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="", help="caption, e.g. 'best of 24 held-out towns'")
    ap.add_argument("--pose_run", default="town_v3", help="world run whose eval metrics go on the results slide")
    ap.add_argument("--pose_base", default="town_v2", help="earlier world run for the before/after comparison")
    ap.add_argument("--limits", default="Weak spots: counting more than one crossing, landmarks seen only from far away; "
                    "language fine-tune narrowed general chat (fix in progress).")
    ap.add_argument("--no_slides", action="store_true")
    a = ap.parse_args()
    out = a.out or f"runs/demo/walk_town{a.town}.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    world, _ = load_world(f"runs/{a.qa}/ckpt.pt")
    pw, pose_head = load_world(f"runs/{a.world}/ckpt.pt") if a.world else (world, load_world(f"runs/{a.qa}/ckpt.pt")[1])
    tok = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, use_kernels=False).to(DEV)
    llm = PeftModel.from_pretrained(llm, f"runs/{a.qa}/lora").eval()
    bck = torch.load(f"runs/{a.qa}/bridge.pt", map_location=DEV)
    bridge = Bridge(d_llm=llm.config.hidden_size).to(DEV).eval()
    bridge.load_state_dict(bck["bridge"])
    pr = Prompter(tok, system_for(bck["args"]))

    full = load_episode(f"runs/town_data/ep_{9000 + a.town}.npz")
    ep = precompute(town_window(full, _pick_t0(full, a.T, np.random.default_rng(a.town), 1.0), a.T))
    mem = rollout_mem(world, [ep])[0]
    pmem = mem if pw is world else rollout_mem(pw, [ep])[0]

    # memory's belief of its own pose -> world coordinates (relative to the known start pose)
    est = None
    if pose_head is not None:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            p = torch.cat([pose_head(pmem[i:i + 100].float(), None).float() for i in range(0, a.T, 100)]).cpu().numpy()
        x0, z0, h0 = ep["agent"][0]                       # MiniWorld heading convention (see probe_targets)
        f, r = p[:, 0] * SCALE, p[:, 1] * SCALE
        c, s = math.cos(h0), math.sin(h0)
        est = np.stack([x0 + c * f + s * r, z0 - s * f + c * r], 1)

    # Q&A at checkpoints
    qs = questions_for(ep)
    qa_log = {}
    for t in range(a.ask_every - 1, a.T, a.ask_every):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            ans = generate(llm, pr, bridge(mem[t][None].expand(len(qs), -1, -1)), [{"q": q, "a": None} for q in qs], max_new=6)
        rows = []
        for q, x in zip(qs, ans):
            tr = truth(ep, t, q) or "?"
            if tr.startswith("("):                       # no well-defined answer yet at this step: don't ask
                continue
            ok = x.strip().lower() == tr.split(" (")[0].lower()
            rows.append((q, x.strip(), tr, ok))
        qa_log[t] = rows
        print(f"t={t}: " + " | ".join(f"{q[:28]} -> {x} ({tr})" for q, x, tr, _ in rows), flush=True)

    fig = plt.figure(figsize=(14, 5.2))
    axv = fig.add_axes([0.01, 0.12, 0.27, 0.76]); axm = fig.add_axes([0.30, 0.05, 0.30, 0.9]); axt = fig.add_axes([0.62, 0.02, 0.37, 0.89])
    draw_map(axm, ep["world"])
    g = ep["agent_godot"]
    tl, = axm.plot([], [], color="#c2185b", lw=2, label="true path")
    el, = axm.plot([], [], color="#1e88e5", lw=1.5, ls="--", label="memory's estimate")
    dot, = axm.plot([], [], "o", color="#c2185b", ms=7)
    edot, = axm.plot([], [], "o", color="#1e88e5", ms=6)
    axm.legend(loc="lower left", fontsize=7)
    img = axv.imshow(ep["frames"][0], interpolation="nearest")
    axv.set_xticks([]); axv.set_yticks([])
    axt.axis("off")
    title = fig.text(0.01, 0.955, "", fontsize=11, weight="bold")
    sub = fig.text(0.99, 0.955, "procedurally generated town · first time the AI sees it", ha="right",
                   fontsize=9, style="italic", color="#555")
    ovl = fig.add_axes([0, 0, 1, 1], zorder=20)
    rows = results_text(a) if not a.no_slides else []
    FPS = 12
    n_walk = a.T // a.every
    n_intro, n_slide = (0, 0) if a.no_slides else (4 * FPS, 8 * FPS)

    def show_slide(kind):
        ovl.clear(); ovl.set_visible(True); ovl.set_xlim(0, 1); ovl.set_ylim(0, 1); ovl.axis("off")
        ovl.add_patch(plt.Rectangle((0, 0), 1, 1, color="white", zorder=-1))
        if kind == "intro":
            slide_intro(ovl, a.town, a.label)
        elif kind == "arch":
            slide_arch(ovl)
        else:
            slide_results(ovl, rows)

    def draw(i):
        if i < n_intro:
            return show_slide("intro") or []
        i -= n_intro
        if i >= n_walk:
            return show_slide("arch" if i - n_walk < n_slide else "results") or []
        ovl.set_visible(False)
        t = min(i * a.every, a.T - 1)
        img.set_data(ep["frames"][t])
        tl.set_data(g[: t + 1, 0], g[: t + 1, 1]); dot.set_data([g[t, 0]], [g[t, 1]])
        if est is not None:
            el.set_data(est[: t + 1, 0], est[: t + 1, 1]); edot.set_data([est[t, 0]], [est[t, 1]])
        vis = [LM_TEXT.get(n, n) for n, v in zip(ep["lm_types"], ep["lm_visible"][t]) if v]
        axv.set_title(f"agent's view  t={t}" + ("  (on bridge)" if ep["on_bridge"][t] else ""), fontsize=9)
        axv.set_xlabel("in view: " + (", ".join(vis) or "-"), fontsize=8)
        axt.clear(); axt.axis("off")
        last = max([k for k in qa_log if k <= t], default=None)
        if last is None:
            axt.text(0, 0.95, "Questions start at step %d…" % (a.ask_every - 1), fontsize=10, va="top")
        else:
            axt.text(0, 0.99, f"Asked at step {last} — answered from memory only", fontsize=10, va="top", weight="bold")
            for k, (q, x, tr, ok) in enumerate(qa_log[last]):
                y = 0.91 - k * 0.105
                axt.text(0, y, q, fontsize=9, va="top")
                axt.text(0.03, y - 0.042, f"→ {x}", fontsize=9, va="top", color="#2e7d32" if ok else "#c62828", weight="bold")
                axt.text(0.45, y - 0.042, f"(truth: {tr})", fontsize=8, va="top", color="#555")
        title.set_text(f"Held-out town {a.town}" + (f" ({a.label})" if a.label else "")
                       + f" — river crossings so far: {int(ep['_cross'][t])}")
        return []

    n = n_intro + n_walk + 2 * n_slide
    FuncAnimation(fig, draw, frames=n).save(out, writer=video_writer(out, fps=FPS), dpi=72 if out.endswith(".gif") else 110)
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
