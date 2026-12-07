"""Accuracy on 'not seen' negatives and near-colour substitutions vs ordinary direction/same_room questions."""
import sys, collections
import numpy as np, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from data.qa import make_questions
from models.world import WorldModel
from train.phase3_qa import LLM, Bridge, Prompter, generate, rollout_mem, norm
DEV = "cuda"
run = sys.argv[1]
ck = torch.load(f"runs/{run}/ckpt.pt", map_location=DEV, weights_only=False)
world = WorldModel(ck["args"]["kind"], target=ck["args"]["target"],
                   horizons=tuple(int(k) for k in ck["args"]["horizons"].split(","))).to(DEV).eval()
world.load_state_dict(ck["model"])
tok = AutoTokenizer.from_pretrained(LLM)
llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, use_kernels=False).to(DEV)
llm = PeftModel.from_pretrained(llm, f"runs/{run}/lora").eval()
br = Bridge(d_llm=llm.config.hidden_size).to(DEV).eval()
br.load_state_dict(torch.load(f"runs/{run}/bridge.pt", map_location=DEV)["bridge"])
pr = Prompter(tok)
eps = list(np.load("runs/eval_cache_T200_n48.npz", allow_pickle=True)["eps"])
rng = np.random.default_rng(4242)
res = collections.defaultdict(list)
said = collections.Counter()
for i in range(0, 48, 8):
    b = eps[i:i + 8]
    mem = rollout_mem(world, b)
    qs, ms = [], []
    for k, e in enumerate(b):
        for q in make_questions(e, rng, n=120):
            if q["qtype"] in ("direction", "same_room"):
                qs.append(q); ms.append(mem[k, q["t"]])
    for j in range(0, len(qs), 128):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            ans = generate(llm, pr, br(torch.stack(ms[j:j + 128])), qs[j:j + 128])
        for q, a in zip(qs[j:j + 128], ans):
            kind = "not seen" if q["a"] == "not seen" else ("near-colour" if q.get("near") else "ordinary")
            res[(q["qtype"], kind)].append(norm(a) == norm(q["a"]))
            if kind == "ordinary":
                said[norm(a) == "notseen"] += 1
for k in sorted(res):
    print(f"{k[0]:10} {k[1]:12} acc {np.mean(res[k]):.2f}  (n={len(res[k])})")
print(f"false 'not seen' on ordinary questions: {said[True] / max(1, sum(said.values())):.1%}")
