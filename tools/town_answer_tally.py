"""What the town Q&A model actually answers, per question type and split (incl. negatives).
Usage: python -m tools.town_answer_tally <qa_run>"""
import sys, collections

import numpy as np, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.town_qa import make_questions
from data.town_stream import town_eval_set
from models.world import WorldModel
from train.phase3_qa import LLM, SYSTEM_TOWN, Bridge, Prompter, generate, rollout_mem, norm
DEV = "cuda"; run = sys.argv[1]
ck = torch.load(f"runs/{run}/ckpt.pt", map_location=DEV, weights_only=False)
world = WorldModel(ck["args"]["kind"], target=ck["args"]["target"], horizons=tuple(int(k) for k in ck["args"]["horizons"].split(","))).to(DEV).eval()
world.load_state_dict(ck["model"])
tok = AutoTokenizer.from_pretrained(LLM)
llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, use_kernels=False).to(DEV)
llm = PeftModel.from_pretrained(llm, f"runs/{run}/lora").eval()
br = Bridge(d_llm=llm.config.hidden_size).to(DEV).eval()
br.load_state_dict(torch.load(f"runs/{run}/bridge.pt", map_location=DEV)["bridge"])
pr = Prompter(tok, SYSTEM_TOWN)
eps = town_eval_set(48, 200, cross_frac=0.5, qa=True)
rng = np.random.default_rng(999)
said = collections.defaultdict(collections.Counter); acc = collections.defaultdict(list)
for i in range(0, 48, 8):
    b = eps[i:i+8]; mem = rollout_mem(world, b)
    qs, ms = [], []
    for k, e in enumerate(b):
        for q in make_questions(e, rng, n=96, qtypes=["direction", "distance", "side", "seen"]):
            qs.append(q); ms.append(mem[k, q["t"]])
    for j in range(0, len(qs), 128):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            ans = generate(llm, pr, br(torch.stack(ms[j:j+128])), qs[j:j+128])
        for q, a in zip(qs[j:j+128], ans):
            kind = "neg" if q.get("neg") else ["in_view", "out<50", "out>=50"][q["split"]]
            said[(q["qtype"], kind)][a.strip()] += 1
            acc[(q["qtype"], kind)].append(norm(a) == norm(q["a"]))
for k in sorted(said):
    n = sum(said[k].values()); ns = said[k].get("not seen", 0) + said[k].get("no", 0) * (k[0] == "seen")
    print(f"{k[0]:9s} {k[1]:8s} n={n:3d} acc {np.mean(acc[k]):.2f}  refuses {said[k].get('not seen',0)/n:.0%}  top {said[k].most_common(3)}")
