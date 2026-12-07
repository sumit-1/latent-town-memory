"""Language robustness check for a Phase-3 QA run.

1. Paraphrase robustness: held-out town questions asked with the training templates vs. new phrasings
   never seen in training (same answer space), exact-match accuracy per question type.
2. General English: open questions answered with the LoRA adapter on vs. off (same memory prefix).

    python -m tools.lang_check --qa tqa_v4/step900 --n_eps 16
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.town_qa import LANDMARKS, LM_TEXT, make_questions
from data.town_stream import town_eval_set
from models.world import WorldModel
from train.phase3_qa import LLM, SYSTEM_TOWN, system_for, Bridge, Prompter, generate, rollout_mem

DEV = "cuda"
PARA = {   # new phrasings, not in data/town_qa.TEMPLATES
    "crossed": ["Did we cross the river at some point?", "Has the river been crossed yet?"],
    "crossings": ["How often did we go across the river?", "Count the river crossings so far."],
    "seen": ["Have you spotted the {lm} yet?", "Did we walk past the {lm}?"],
    "direction": ["In which direction is the {lm} from here?", "Which way would I turn to face the {lm}?"],
    "distance": ["How close are we to the {lm}?", "What's the distance to the {lm}: near, medium or far?"],
    "side": ["Is the {lm} on the same side of the river as us?", "Are we and the {lm} on the same bank?"],
    "order": ["Which came first, the {a} or the {b}?", "Between the {a} and the {b}, which did we encounter earlier?"],
    "bridge_order": ["Was the {lm} seen before we first crossed the river, or after?",
                     "Relative to our first river crossing, did we see the {lm} before or after?"],
}
GENERAL = ["What is the capital of France?", "Write one sentence about rain.", "What is 7 times 8?",
           "Translate 'good morning' into Spanish.", "Who wrote Romeo and Juliet?",
           "Give me two tips for staying focused."]
NAMES = sorted([LM_TEXT.get(n, n) for n in LANDMARKS], key=len, reverse=True)


def paraphrase(q, rng):
    lms = sorted(((q["q"].find(n), n) for n in NAMES if n in q["q"]), key=lambda x: x[0])
    lms = [n for _, n in lms]
    t = PARA[q["qtype"]][rng.integers(2)]
    return t.format(lm=lms[0] if lms else "", a=lms[0] if lms else "", b=lms[1] if len(lms) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="tqa_v4/step900")
    ap.add_argument("--n_eps", type=int, default=16)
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
    pr = Prompter(tok, system_for(torch.load(f"runs/{a.qa}/bridge.pt", map_location="cpu")["args"]))

    eps = town_eval_set(48, 500, cross_frac=0.5, qa=True)[: a.n_eps]
    erng, prng = np.random.default_rng(999), np.random.default_rng(5)
    res = {}
    first_mem = None
    for i in range(0, len(eps), 4):
        batch = eps[i:i + 4]
        mem = rollout_mem(world, batch)
        for b, ep in enumerate(batch):
            qs = make_questions(ep, erng, n=64)
            if first_mem is None:
                first_mem = mem[b, -1]
            for j in range(0, len(qs), 64):
                chunk = qs[j:j + 64]
                para = [dict(q, q=paraphrase(q, prng)) for q in chunk]
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    pm = bridge(torch.stack([mem[b, q["t"]] for q in chunk]))
                    a1 = generate(llm, pr, pm, [dict(q, a=None) for q in chunk], max_new=6)
                    a2 = generate(llm, pr, pm, [dict(q, a=None) for q in para], max_new=6)
                for q, x1, x2 in zip(chunk, a1, a2):
                    r = res.setdefault(q["qtype"], [[], [], []])
                    r[0].append(x1.strip().lower() == q["a"]); r[1].append(x2.strip().lower() == q["a"])
                    if not x2.strip().lower() in {q["a"]} and len(r[2]) < 2:
                        r[2].append(f"{para[chunk.index(q)]['q']!r} -> {x2.strip()!r} (truth {q['a']})")
    print(f"\n=== paraphrase robustness ({a.qa}, {a.n_eps} held-out towns) ===")
    print(f"{'type':13s} template  paraphrase   n")
    t1 = t2 = n = 0
    for qt, (r1, r2, ex) in res.items():
        print(f"{qt:13s} {np.mean(r1):.2f}      {np.mean(r2):.2f}      {len(r1)}")
        t1 += sum(r1); t2 += sum(r2); n += len(r1)
    print(f"{'ALL':13s} {t1 / n:.2f}      {t2 / n:.2f}      {n}")
    print("\nexample paraphrase misses:")
    for qt, (_, _, ex) in res.items():
        for e in ex[:1]:
            print(f"  [{qt}] {e}")

    print("\n=== general English (memory prefix present) ===")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        pm = bridge(first_mem[None]).expand(len(GENERAL), -1, -1)
        on = generate(llm, pr, pm, [{"q": q, "a": None} for q in GENERAL], max_new=40)
        with llm.disable_adapter():
            off = generate(llm, pr, pm, [{"q": q, "a": None} for q in GENERAL], max_new=40)
        base_pr = Prompter(tok)   # plain chat, no memory: base model only
    for q, x, y in zip(GENERAL, on, off):
        print(f"Q: {q}\n  LoRA on : {x.strip()!r}\n  LoRA off: {y.strip()!r}")


if __name__ == "__main__":
    main()
