"""Phase 3: language grounding. A frozen world model's memory -> projector -> Qwen2.5-0.5B (LoRA).

At a step t of an episode, the 64 memory tokens are projected into the LLM's embedding space and
placed inside the user turn; the LLM answers a templated question in words (data/qa.py). Only the
projector and the LoRA adapters train. Loss is on the answer tokens only.

Eval (held-out layouts + held-out colour/object combos): exact-match accuracy by question type x
visibility split, with two controls:
  * shuffled : memory from a different eval episode (what the LLM gets from priors/question alone)
  * majority : most common training answer for that question type

Usage: python -m train.phase3_qa --world slot_v7 --name qa_v0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.qa import QTYPES, SPLITS, make_questions
from data.stream import StreamPool
from models.world import WorldModel

DEV = "cuda"
LLM = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = ("You are an agent exploring a 3D world of rooms and objects. The <memory> block is your own "
          "memory of everything you have seen and done so far. Answer with a single word or number.")
SYSTEM_TOWN = ("You are an agent walking through a medieval town with a river. The <memory> block is your own "
               "memory of everything you have seen and done so far. Answer with a single word or number.")
SYSTEM_TOWN2 = ("You are an agent walking through a medieval town with a river. The <memory> block is your own "
                "memory of everything you have seen and done so far. If the question is about your walk or the "
                "town, answer with a single word or number from memory. Otherwise answer normally and helpfully.")


def system_for(run_args: dict):
    """System prompt a QA run was trained with (tools use this so prompts always match training)."""
    if run_args.get("data") != "town":
        return None
    return SYSTEM_TOWN2 if run_args.get("system") == "town2" else SYSTEM_TOWN


class Bridge(nn.Module):
    """World-model memory tokens (M, d_w) -> LLM embeddings (M, d_llm)."""

    def __init__(self, d_w=256, d_llm=896, n_tok=64):
        super().__init__()
        self.ln = nn.LayerNorm(d_w)
        self.mlp = nn.Sequential(nn.Linear(d_w, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_llm))

    def forward(self, mem):
        return self.mlp(self.ln(mem.float())) + self.pos


class InvHead(nn.Module):
    """Episodic inventory from memory: for every (type, colour) combo -> [seen-so-far logit,
    first-seen time / 200]. Combo query = type emb + colour emb, so held-out combos stay compositional."""

    def __init__(self, d=256, n_types=3, n_colors=6):
        super().__init__()
        self.ty, self.co = nn.Embedding(n_types, d), nn.Embedding(n_colors, d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 2))
        self.n_types, self.n_colors = n_types, n_colors

    def forward(self, mem):
        t = torch.arange(self.n_types, device=mem.device).repeat_interleave(self.n_colors)
        c = torch.arange(self.n_colors, device=mem.device).repeat(self.n_types)
        q = (self.ty(t) + self.co(c))[None].expand(len(mem), -1, -1)
        m = self.ln(mem.float())
        x, _ = self.attn(q, m, m, need_weights=False)
        return self.head(x + q)  # (N, 18, 2)


def inv_targets(ep, t, n_colors=6, n_types=3):
    """(18,) seen-by-t, (18,) first-seen step / 200 (0 if unseen). Engine state = aux supervision."""
    vis = ep["visible"][: t + 1]
    seen = np.zeros(n_types * n_colors, np.float32)
    first = np.zeros(n_types * n_colors, np.float32)
    for i in np.flatnonzero(vis.any(0)):
        k = int(ep["obj_type"][i]) * n_colors + int(ep["obj_color"][i])
        f = int(np.argmax(vis[:, i])) / len(ep["frames"])
        first[k] = f if not seen[k] else min(first[k], f)
        seen[k] = 1
    return seen, first


def norm(s):
    return re.sub(r"[^a-z0-9<>=]", "", s.lower())


class Prompter:
    def __init__(self, tok, system=None):
        self.tok = tok
        msgs = [{"role": "system", "content": system or SYSTEM}, {"role": "user", "content": "<memory>@@MEM@@</memory>\n@@Q@@"}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.pre, rest = text.split("@@MEM@@")
        self.mid, self.post = rest.split("@@Q@@")
        self.pre_ids = tok(self.pre, add_special_tokens=False).input_ids
        self.end_ids = tok("<|im_end|>", add_special_tokens=False).input_ids

    def pieces(self, q, a=None):
        """token ids: prefix (before memory), suffix (after memory, through the assistant header), answer."""
        suf = self.tok(self.mid + q + self.post, add_special_tokens=False).input_ids
        ans = self.tok(a, add_special_tokens=False).input_ids + self.end_ids if a is not None else []
        return self.pre_ids, suf, ans


def build_batch(llm, prompter, mems, qs, with_answer=True, left_pad=False):
    """mems (N, M, d_llm) projected memory; qs list of question dicts. Returns embeds, mask, labels."""
    emb = llm.get_input_embeddings()
    seqs, labs = [], []
    for m, q in zip(mems, qs):
        pre, suf, ans = prompter.pieces(q["q"], q["a"] if with_answer else None)
        ids_pre = torch.tensor(pre, device=DEV)
        ids_rest = torch.tensor(suf + ans, device=DEV)
        e = torch.cat([emb(ids_pre), m.to(emb.weight.dtype), emb(ids_rest)])
        lab = torch.full((len(e),), -100, dtype=torch.long, device=DEV)
        if ans:
            lab[-len(ans):] = torch.tensor(ans, device=DEV)
        seqs.append(e)
        labs.append(lab)
    L = max(len(s) for s in seqs)
    D = seqs[0].shape[-1]
    E = torch.zeros(len(seqs), L, D, dtype=seqs[0].dtype, device=DEV)
    M = torch.zeros(len(seqs), L, dtype=torch.long, device=DEV)
    Y = torch.full((len(seqs), L), -100, dtype=torch.long, device=DEV)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        sl = slice(L - len(s), L) if left_pad else slice(0, len(s))
        E[i, sl], M[i, sl], Y[i, sl] = s, 1, l
    return E, M, Y


@torch.no_grad()
def generate(llm, prompter, mems, qs, max_new=4):
    E, M, _ = build_batch(llm, prompter, mems, qs, with_answer=False, left_pad=True)
    emb = llm.get_input_embeddings()
    out = [[] for _ in qs]
    done = torch.zeros(len(qs), dtype=torch.bool, device=DEV)
    end = prompter.end_ids[0]
    for _ in range(max_new):
        h = llm.base_model.model.model(inputs_embeds=E, attention_mask=M).last_hidden_state[:, -1]
        logits = llm.base_model.model.lm_head(h)
        nxt = logits.argmax(-1)
        for i, t in enumerate(nxt.tolist()):
            if not done[i] and t != end:
                out[i].append(t)
        done |= nxt == end
        if done.all():
            break
        E = torch.cat([E, emb(nxt)[:, None]], 1)
        M = torch.cat([M, torch.ones(len(qs), 1, dtype=M.dtype, device=DEV)], 1)
    return [prompter.tok.decode(o) for o in out]


@torch.no_grad()
def rollout_mem(world, eps):
    fr = torch.from_numpy(np.stack([e["frames"] for e in eps])).to(DEV)
    pa = torch.from_numpy(np.stack([e["prev_action"] for e in eps]).astype(np.int64)).to(DEV)
    with torch.autocast("cuda", torch.bfloat16):
        return world.core.rollout(fr, pa)  # (B, T, M, D)


@torch.no_grad()
def evaluate(world, bridge, llm, prompter, eval_eps, eval_qs, majority):
    llm.eval()
    res = {}
    for i in range(0, len(eval_eps), 8):
        eps = eval_eps[i:i + 8]
        mem = rollout_mem(world, eps)
        # shuffled control: same step, memory of the next episode in the batch
        for cond, shift in (("model", 0), ("shuffled", 1)):
            mems, qs = [], []
            for b in range(len(eps)):
                for q in eval_qs[i + b]:
                    mems.append(mem[(b + shift) % len(eps), q["t"]])
                    qs.append(q)
            for j in range(0, len(qs), 128):
                with torch.autocast("cuda", torch.bfloat16):
                    pm = bridge(torch.stack(mems[j:j + 128]))
                    ans = generate(llm, prompter, pm, qs[j:j + 128])
                for q, a in zip(qs[j:j + 128], ans):
                    ok = norm(a) == norm(q["a"])
                    res.setdefault((cond, q["qtype"], q["split"]), []).append(ok)
                    # lenient: perceptually near colour accepted (identify colour, exists "yes")
                    okl = ok or norm(a) in {norm(x) for x in q.get("alt", [])}
                    res.setdefault((cond + "_lenient", q["qtype"], q["split"]), []).append(okl)
                    if cond == "model":
                        res.setdefault(("majority", q["qtype"], q["split"]), []).append(
                            norm(majority.get(q["qtype"], "")) == norm(q["a"]))
    llm.train()
    out = {}
    for (cond, qt, sp), v in res.items():
        out[f"eval/{cond}/{qt}/{SPLITS[sp]}"] = float(np.mean(v))
    for cond in ("model", "shuffled", "majority", "model_lenient", "shuffled_lenient"):
        for sp in range(3):
            v = [x for (c, _, s), xs in res.items() if c == cond and s == sp for x in xs]
            if v:
                out[f"eval/{cond}/ALL/{SPLITS[sp]}"] = float(np.mean(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="slot_v7")
    ap.add_argument("--name", default="qa_v0")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eps_per_step", type=int, default=8)
    ap.add_argument("--q_per_ep", type=int, default=16)
    ap.add_argument("--para", type=float, default=0.0, help="town: prob. of rewording a question (PARA_TRAIN)")
    ap.add_argument("--replay", type=float, default=0.0,
                    help="weight of general-English self-distillation replay (base model's own answers, adapter off)")
    ap.add_argument("--system", default="town", choices=["town", "town2"],
                    help="town2: one-word answers only for walk/town questions, normal answers otherwise")
    ap.add_argument("--replay_n", type=int, default=8, help="replay prompts per step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr_bridge", type=float, default=5e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=300)
    ap.add_argument("--eval_q", type=int, default=96, help="questions per eval episode")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world_lr", type=float, default=0.0, help=">0: also fine-tune the world model (stage 2)")
    ap.add_argument("--aux_inv", type=float, default=0.0, help="weight of the inventory aux loss (needs --world_lr)")
    ap.add_argument("--init_qa", default=None, help="qa run to initialise bridge + LoRA from")
    ap.add_argument("--data", default="miniworld", choices=["miniworld", "town"])
    ap.add_argument("--town_seeds", default="1000:1400", help="training town seed range lo:hi")
    ap.add_argument("--T", type=int, default=200, help="window length (town only; MiniWorld episodes are 200)")
    ap.add_argument("--world_aux", type=float, default=0.0,
                    help="keep the world model's own losses (pixel prediction + landmark/object recall) on during "
                         "joint training, at this weight (anti-forgetting; needs --world_lr)")
    ap.add_argument("--town_stream", type=int, default=0,
                    help="town: >0 = streaming pool of the N most recent towns (run tools.gen_town_data alongside)")
    ap.add_argument("--train_eval", type=int, default=0,
                    help="town: also evaluate on this many TRAINING towns (memorisation gap)")
    a = ap.parse_args()
    run = os.path.join("runs", a.name)
    os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run, "config.json"), "w"), indent=1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ck = torch.load(f"runs/{a.world}/ckpt.pt", map_location=DEV, weights_only=False)
    world = WorldModel(ck["args"]["kind"], target=ck["args"].get("target", "pixels"),
                       horizons=tuple(int(k) for k in ck["args"]["horizons"].split(","))).to(DEV).eval()
    world.load_state_dict(ck["model"])
    for p in world.parameters():
        p.requires_grad_(a.world_lr > 0)

    tok = AutoTokenizer.from_pretrained(LLM)
    llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, use_kernels=False).to(DEV)
    llm.gradient_checkpointing_enable()
    llm.enable_input_require_grads()
    if a.init_qa:
        llm = PeftModel.from_pretrained(llm, f"runs/{a.init_qa}/lora", is_trainable=True)
    else:
        llm = get_peft_model(llm, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    llm.train()  # from_pretrained returns eval mode, which silently disables gradient checkpointing
    bridge = Bridge(d_llm=llm.config.hidden_size).to(DEV)
    if a.init_qa:
        bridge.load_state_dict(torch.load(f"runs/{a.init_qa}/bridge.pt", map_location=DEV)["bridge"])
    prompter = Prompter(tok, system_for(vars(a)))
    groups = [{"params": [p for p in llm.parameters() if p.requires_grad], "lr": a.lr},
              {"params": bridge.parameters(), "lr": a.lr_bridge}]
    if a.world_lr > 0:
        groups.append({"params": [p for p in world.parameters() if p.requires_grad], "lr": a.world_lr})
    town = a.data == "town"
    if town:   # swap in the town question generator; module-level names are used by evaluate()
        global QTYPES, SPLITS, make_questions
        from data.town_qa import QTYPES, SPLITS, make_questions
        from data.town_stream import TownPool, town_eval_set
    inv_nt, inv_nc = (8, 1) if town else (3, 6)
    inv = InvHead(n_types=inv_nt, n_colors=inv_nc).to(DEV) if a.aux_inv > 0 else None
    if inv is not None:
        groups.append({"params": inv.parameters(), "lr": a.lr_bridge})
    wa_head = wa_pose = None
    if a.world_aux > 0:
        import train.phase1_world as P1
        P1.OBJ_SCALE = ck["args"].get("obj_scale", 4.0)
        P1.POLAR = ck["args"].get("obj_polar", False)
        n_out = 3 if P1.POLAR else 2
        wa_head = (P1.ObjHead(n_types=8, n_colors=1, n_out=n_out) if town else P1.ObjHead(n_out=n_out)).to(DEV)
        if ck.get("obj_head"):
            wa_head.load_state_dict(ck["obj_head"])
        groups.append({"params": wa_head.parameters(), "lr": a.lr_bridge})
        if ck.get("pose_head"):                       # keep the world model's path integration (town_v3+)
            wa_pose = P1.AttnProbe(n_out=4).to(DEV)
            wa_pose.load_state_dict(ck["pose_head"])
            groups.append({"params": wa_pose.parameters(), "lr": a.lr_bridge})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))))

    tlo, thi = map(int, a.town_seeds.split(":"))
    eval_eps = (town_eval_set(48, a.T, cross_frac=0.5, qa=True) if town
                else list(np.load("runs/eval_cache_T200_n48.npz", allow_pickle=True)["eps"]))
    erng = np.random.default_rng(999)
    eval_qs = [make_questions(e, erng, n=a.eval_q) for e in eval_eps]
    if town and a.train_eval:
        tr_eps = town_eval_set(a.train_eval, a.T, cross_frac=0.5, qa=True, base=tlo)
        tr_qs = [make_questions(e, erng, n=a.eval_q) for e in tr_eps]
    pool = (TownPool(a.T, seeds=(tlo, thi), seed=7_000_003 + a.seed, cross_frac=0.5, qa=True,
                     max_eps=a.town_stream, refresh_every=40 if a.town_stream else 500) if town
            else StreamPool(n_workers=a.workers, T=200, base_seed=7_000_003 + a.seed))
    buffer = [pool.get() for _ in range(32)]
    replay = []
    if a.replay > 0:
        # targets = the plain base model's answers: adapter disabled, no memory block, Qwen's default chat prompt
        from data.general_prompts import general_prompts
        gp = general_prompts()
        llm.eval()
        tok.padding_side = "left"
        with torch.no_grad(), llm.disable_adapter():
            for j in range(0, len(gp), 16):
                texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                 add_generation_prompt=True) for q in gp[j:j + 16]]
                enc = tok(texts, return_tensors="pt", padding=True).to(DEV)
                out = llm.generate(**enc, max_new_tokens=64, do_sample=False)
                for q, o in zip(gp[j:j + 16], out[:, enc.input_ids.shape[1]:]):
                    t = tok.decode(o, skip_special_tokens=True).strip()
                    if (o == tok.eos_token_id).sum() == 0 and (o == prompter.end_ids[0]).sum() == 0 and ". " in t:
                        t = t[: t.rindex(". ") + 1]          # cut off at 64 tokens: end on a full sentence
                    if t:
                        replay.append({"q": q, "a": t})
        llm.train()
        json.dump(replay, open(os.path.join(run, "replay.json"), "w"), indent=1)
        print(f"[{a.name}] replay: {len(replay)} general prompts with base-model answers", flush=True)
    majority_count = {}
    log = open(os.path.join(run, "metrics.jsonl"), "a")
    t0 = time.time()
    print(f"[{a.name}] world={a.world} llm={LLM} trainable="
          f"{sum(p.numel() for p in llm.parameters() if p.requires_grad) / 1e6:.1f}M LoRA + "
          f"{sum(p.numel() for p in bridge.parameters()) / 1e6:.1f}M bridge", flush=True)
    for step in range(a.steps + 1):
        while not pool.q.empty():
            buffer.append(pool.get())
        buffer = buffer[-200:]
        eps = random.Random(step).sample(buffer, a.eps_per_step)
        ep_qs = [make_questions(e, rng, n=a.q_per_ep, **({"para": a.para} if town and a.para else {})) for e in eps]
        if a.world_lr > 0:
            # memory only at the asked steps, with BPTT through the world model (checkpointed)
            world.train()
            ts_l = [[q["t"] for q in qq] or [0] for qq in ep_qs]
            n = max(len(t) for t in ts_l)
            ts = torch.tensor([t + [t[-1]] * (n - len(t)) for t in ts_l], device=DEV)
            fr = torch.from_numpy(np.stack([e["frames"] for e in eps])).to(DEV)
            pa = torch.from_numpy(np.stack([e["prev_action"] for e in eps]).astype(np.int64)).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                mem_at, _ = world.core(fr, pa, ts)
            get = lambda b, j, t: mem_at[b, j]
        else:
            mem = rollout_mem(world, eps)
            get = lambda b, j, t: mem[b, t]
        mems, qs = [], []
        for b, qq in enumerate(ep_qs):
            for j, q in enumerate(qq):
                mems.append(get(b, j, q["t"]))
                qs.append(q)
                majority_count.setdefault(q["qtype"], {}).setdefault(q["a"], 0)
                majority_count[q["qtype"]][q["a"]] += 1
        with torch.autocast("cuda", torch.bfloat16):
            E, M, Y = build_batch(llm, prompter, bridge(torch.stack(mems)), qs)
            # hidden states only; the 151k-way LM head runs just where an answer token is predicted
            h = llm.base_model.model.model(inputs_embeds=E, attention_mask=M).last_hidden_state
            sel = Y[:, 1:] != -100
            logits = llm.base_model.model.lm_head(h[:, :-1][sel])
        loss = F.cross_entropy(logits.float(), Y[:, 1:][sel])
        rp_loss = None
        if replay:
            rq = random.Random(10_000 + step).sample(replay, a.replay_n)
            ri = torch.randint(len(mems), (len(rq),)).tolist()
            with torch.autocast("cuda", torch.bfloat16):
                E2, M2, Y2 = build_batch(llm, prompter, bridge(torch.stack([mems[k] for k in ri])), rq)
                h2 = llm.base_model.model.model(inputs_embeds=E2, attention_mask=M2).last_hidden_state
                sel2 = Y2[:, 1:] != -100
                lg2 = llm.base_model.model.lm_head(h2[:, :-1][sel2])
            rp_loss = F.cross_entropy(lg2.float(), Y2[:, 1:][sel2])
            loss = loss + a.replay * rp_loss
        inv_loss = None
        wa_loss = None
        if wa_head is not None:
            # world model's own objectives on separate query steps (horizons need t + 64 < T)
            ts_w = P1.sample_ts(len(eps), fr.shape[1], 8, max(world.horizons), rng)
            act = torch.from_numpy(np.stack([e["action"] for e in eps]).astype(np.int64)).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                wl, _, mf, bf, _ = P1.world_loss(world, fr, pa, act, ts_w, world.targets(fr))
                rows = P1.obj_targets(eps, ts_w, 4, rng)
                ol = P1.obj_loss(wa_head, mf, bf, rows)[0] if len(rows) else torch.zeros((), device=DEV)
            wa_loss = wl.float() + ol.float()
            if wa_pose is not None:
                ptg = torch.from_numpy(np.concatenate([P1.probe_targets(e["agent"], e["visible"], t.cpu().numpy())
                                                       for e, t in zip(eps, ts_w)])).to(DEV)[:, :4]
                ptg = torch.cat([ptg[:, :2] / P1.OBJ_SCALE, ptg[:, 2:]], 1)
                with torch.autocast("cuda", torch.bfloat16):
                    pp = wa_pose(mf.float(), bf).float()
                wa_loss = wa_loss + F.smooth_l1_loss(pp, ptg)
            loss = loss + a.world_aux * wa_loss
        if inv is not None:
            tg = [inv_targets(e, int(t), inv_nc, inv_nt) for e, tt in zip(eps, ts.tolist()) for t in tt]
            seen_t = torch.from_numpy(np.stack([g[0] for g in tg])).to(DEV)
            first_t = torch.from_numpy(np.stack([g[1] for g in tg])).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                o = inv(mem_at.flatten(0, 1)).float()
            inv_loss = F.binary_cross_entropy_with_logits(o[..., 0], seen_t) +                 (F.smooth_l1_loss(o[..., 1], first_t, reduction="none") * seen_t).sum() / seen_t.sum().clamp(min=1) * 10
            loss = loss + a.aux_inv * inv_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0:
            row = {"step": step, "train/loss": loss.item(), "train/inv_loss": inv_loss.item() if inv_loss is not None else None,
                   "train/world_aux": wa_loss.item() if wa_loss is not None else None,
                   "train/replay": rp_loss.item() if rp_loss is not None else None, "time_min": (time.time() - t0) / 60,
                   "vram_gb": torch.cuda.max_memory_allocated() / 2**30}
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 100 == 0:
                print(f"[{a.name}] step {step} loss {loss.item():.4f} vram {row['vram_gb']:.1f}G "
                      f"{row['time_min']:.1f}min", flush=True)
        if step % a.eval_every == 0 and step > 0 or step == a.steps:
            majority = {qt: max(c, key=c.get) for qt, c in majority_count.items()}
            world.eval()
            ev = evaluate(world, bridge, llm, prompter, eval_eps, eval_qs, majority) | {"step": step}
            if town and a.train_eval:
                tv = evaluate(world, bridge, llm, prompter, tr_eps, tr_qs, majority)
                ev |= {k.replace("eval/", "eval_train/"): v for k, v in tv.items() if "/model/" in k}
                print(f"[{a.name}] TRAIN-TOWN step {step}: model " + "/".join(
                    f"{tv.get(f'eval/model/ALL/{s}', float('nan')):.2f}" for s in SPLITS), flush=True)
            log.write(json.dumps(ev) + "\n"); log.flush()
            print(f"[{a.name}] EVAL step {step}: " + " | ".join(
                f"{c} " + "/".join(f"{ev.get(f'eval/{c}/ALL/{s}', float('nan')):.2f}" for s in SPLITS)
                for c in ("model", "shuffled", "majority")), flush=True)
            torch.save({"bridge": bridge.state_dict(), "step": step, "args": vars(a)}, os.path.join(run, "bridge.pt"))
            if a.world_lr > 0:
                torch.save(ck | {"model": world.state_dict(), "step": ck["step"], "qa_step": step}
                           | ({"obj_head": wa_head.state_dict()} if wa_head is not None else {})
                           | ({"pose_head": wa_pose.state_dict()} if wa_pose is not None else {}),
                           os.path.join(run, "ckpt.pt"))  # same format as phase-1 ckpts -> eval.probes works
            llm.save_pretrained(os.path.join(run, "lora"))
            snap = os.path.join(run, f"step{step}")     # keep every eval's weights: pick the best later
            os.makedirs(snap, exist_ok=True)
            for f in ("bridge.pt", "ckpt.pt"):
                if os.path.exists(os.path.join(run, f)):
                    shutil.copy2(os.path.join(run, f), snap)
            shutil.copytree(os.path.join(run, "lora"), os.path.join(snap, "lora"), dirs_exist_ok=True)
    pool.close()


if __name__ == "__main__":
    main()
