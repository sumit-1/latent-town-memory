"""Progress dashboard across runs: curves + automatically detected events.

Events flagged:
  * transition  - an eval metric improves >= 25% within 3 evals after a plateau
                  (<5% change over the previous 4 evals): grokking-like jumps
  * collapse    - memory spread < 0.02 or predictor output std < 0.05
  * spike       - train loss > 1.5x its trailing median
Writes runs/report.png and runs/report.md.

Usage: python -m tools.report [run names...]   (default: every run with metrics)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOWER_IS_BETTER = True


def load(run):
    rows = [json.loads(l) for l in open(os.path.join("runs", run, "metrics.jsonl"))]
    train = [r for r in rows if "train/loss" in r]
    ev = [r for r in rows if any(k.startswith("eval/") for k in r)]
    return train, derive(ev)


def derive(ev):
    for r in ev:
        if "eval/loss_copy_k16" in r:
            r["eval/gain_k16"] = 100 * (1 - r["eval/loss_k16"] / r["eval/loss_copy_k16"])
        if "eval/loss_shuffled_mem_k16" in r:
            r["eval/memuse_k16"] = 100 * (r["eval/loss_shuffled_mem_k16"] / r["eval/loss_k16"] - 1)
    return ev


def series(rows, key):
    xs = np.array([r["frames"] / 1e6 for r in rows if key in r])
    ys = np.array([r[key] for r in rows if key in r])
    return xs, ys


def detect(run, train, ev):
    events = []
    for key in sorted({k for r in ev for k in r if k.startswith("eval/") and "reg_" not in k}):
        x, y = series(ev, key)
        if len(y) == 0 or np.abs(y).max() < 1e-3:  # near-zero metrics: relative changes are noise
            continue
        for i in range(5, len(y)):
            prev = y[i - 5:i - 1]
            plateau = (prev.max() - prev.min()) / max(abs(prev.mean()), 1e-9) < 0.05
            for j in range(i, min(i + 3, len(y))):
                if plateau and y[j] <= 0.75 * y[i - 1]:
                    events.append((x[j], "transition", f"{key}: {y[i - 1]:.3f} -> {y[j]:.3f} after plateau"))
                    break
    x, sp = series(train, "health/mem_spread")
    _, ps = series(train, "health/pred_std")
    for xi, a, b in zip(x, sp, ps):
        if a < 0.02 or b < 0.05:
            events.append((xi, "collapse", f"spread={a:.3f} pred_std={b:.3f}"))
            break
    x, lo = series(train, "train/loss")
    for i in range(20, len(lo)):
        if lo[i] > 1.5 * np.median(lo[i - 20:i]):
            events.append((x[i], "spike", f"train loss {lo[i]:.3f} vs median {np.median(lo[i - 20:i]):.3f}"))
    return [(run, *e) for e in events]


def main(runs):
    runs = runs or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob("runs/*/metrics.jsonl"))
    data = {r: load(r) for r in runs}
    panels = [
        ("eval/gain_k16", "k=16: % better than copy-current-frame", "eval"),
        ("eval/memuse_k16", "k=16: % worse with another episode's memory", "eval"),
        ("eval/loss_k1", "eval: predict next step (k=1)", "eval"),
        ("eval/loss_k16", "eval: predict 16 steps ahead", "eval"),
        ("eval/loss_start", "eval: recall start view", "eval"),
        ("eval/pos_err_m[t>=150]", "probe: position error, m (t>=150)", "eval"),
        ("eval/head_err_deg[t>=150]", "probe: heading error, deg (t>=150)", "eval"),
        ("eval/count_err[t>=150]", "probe: objects-seen count error (t>=150)", "eval"),
        ("health/mem_spread", "health: memory spread (0 = collapsed)", "train"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    events = []
    for (key, title, src), ax in zip(panels, axes.flat):
        for r, (train, ev) in data.items():
            x, y = series(train if src == "train" else ev, key)
            if len(x) == 0:
                continue
            if src == "train" and len(y) > 15:
                y = np.convolve(y, np.ones(9) / 9, mode="same")[4:-4]
                x = x[4:-4]
            ax.plot(x, y, label=r, lw=1.6, marker="o" if src == "eval" else None, ms=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("frames seen (M)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(fontsize=8)
    for r, (train, ev) in data.items():
        events += detect(r, train, ev)
    for run, x, kind, msg in events:
        for ax in axes.flat:
            ax.axvline(x, color={"transition": "#2a9d4b", "collapse": "#d62828", "spike": "#f4a261"}[kind],
                       alpha=0.25, lw=1)
    fig.suptitle("Phase 1 world-model progress  (green line = grokking-like transition, red = collapse, "
                 "orange = loss spike)", fontsize=11)
    fig.tight_layout()
    fig.savefig("runs/report.png", dpi=85)

    lines = ["# Phase 1 progress", ""]
    lines.append("| run | frames (M) | hours | train loss | k=16 eval | start-view eval | pos err t>=150 (m) | "
                 "heading err t>=150 | count err t>=150 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r, (train, ev) in data.items():
        if not train:
            continue
        t, e = train[-1], (ev[-1] if ev else {})
        g = lambda k: f"{e[k]:.3f}" if k in e else "-"
        lines.append(f"| {r} | {t['frames'] / 1e6:.2f} | {t['time_min'] / 60:.2f} | {t['train/loss']:.4f} | "
                     f"{g('eval/loss_k16')} | {g('eval/loss_start')} | {g('eval/pos_err_m[t>=150]')} | "
                     f"{g('eval/head_err_deg[t>=150]')} | {g('eval/count_err[t>=150]')} |")
    lines += ["", "## Events", ""]
    lines += [f"- **{kind}** in `{run}` at {x:.2f}M frames: {msg}" for run, x, kind, msg in events] or ["- none yet"]
    open("runs/report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
