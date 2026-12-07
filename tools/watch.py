"""Print one compact line per new eval row (and any crash) across runs; for log monitoring."""
import json
import os
import sys
import time

runs = sys.argv[1:]
seen = {r: (len(open(f'runs/{r}/metrics.jsonl').read().splitlines()) if os.path.exists(f'runs/{r}/metrics.jsonl') else 0) for r in runs}  # only new rows
while True:
    for r in runs:
        p = f"runs/{r}/metrics.jsonl"
        if os.path.exists(p):
            rows = open(p).read().splitlines()
            for line in rows[seen[r]:]:
                d = json.loads(line)
                if "eval/loss_k16" in d:
                    g = 100 * (1 - d["eval/loss_k16"] / d["eval/loss_copy_k16"])
                    mu = 100 * (d["eval/loss_shuffled_mem_k16"] / d["eval/loss_k16"] - 1)
                    print(f"[{r}] step {d['step']} | k16 {d['eval/loss_k16']:.4f} vs copy {d['eval/loss_copy_k16']:.4f} "
                          f"({g:+.1f}%) | memory use {mu:+.1f}% | pos err 50-150 {d.get('eval/pos_err_m[50-150]', float('nan')):.2f}m "
                          f"| k_max {d.get('eval/loss_k64', float('nan')):.4f}"
                          + ("" if "eval/obj_err_m[in_view]" not in d else
                             " | obj err in/out<50/out>=50 " + "/".join(f"{d.get(f'eval/obj_err_m[{b}]', float('nan')):.2f}"
                                                                        for b in ("in_view", "out<50", "out>=50")) + "m"),
                          flush=True)
                elif d.get("step", 1) % 150 == 0 and "health/mem_spread" in d:
                    print(f"[{r}] step {d['step']} spread {d['health/mem_spread']:.3f} fps {d['fps']:.0f}", flush=True)
            seen[r] = len(rows)
        err = f"runs/{r}/stderr.log"
        if os.path.exists(err):
            txt = open(err, errors="ignore").read()
            if "Traceback" in txt and not seen.get(r + "_err"):
                print(f"[{r}] CRASH: " + txt.strip().splitlines()[-1], flush=True)
                seen[r + "_err"] = 1
    time.sleep(20)
