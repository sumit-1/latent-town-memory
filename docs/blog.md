# 04. A Town It Has Never Seen: Building a Latent World Memory for a 0.5B LLM on a Laptop GPU

**Models:** a ~10.5M-parameter recurrent slot-memory world model (trained from scratch) + Qwen2.5-0.5B-Instruct (LoRA)
**Hardware:** one RTX 5070 Ti *Laptop* GPU, 12 GB VRAM, which overheats if you let it
**Worlds:** procedural MiniWorld rooms, then ~10,000 procedurally generated medieval towns in Godot 4.6
**Date:** December 2026
**Code:** [github.com/sumit-1/latent-town-memory](https://github.com/sumit-1/latent-town-memory)

---

## Table of Contents

- [TL;DR](#tldr)
- [Results at a Glance](#results-at-a-glance)
- [Part 1: The Question](#part-1-the-question)
- [Part 2: The Rig (and Why It Has a Thermal Guard)](#part-2-the-rig-and-why-it-has-a-thermal-guard)
- [Part 3: The World Model](#part-3-the-world-model)
- [Part 4: Five Ways to Collapse a Memory](#part-4-five-ways-to-collapse-a-memory)
- [Part 5: Memory That Remembers Things](#part-5-memory-that-remembers-things)
- [Part 6: Giving the Memory a Voice](#part-6-giving-the-memory-a-voice)
- [Part 7: Moving to Town](#part-7-moving-to-town)
- [Part 8: Transfer Fails, Polar Coordinates Help, and a Strategy Switch](#part-8-transfer-fails-polar-coordinates-help-and-a-strategy-switch)
- [Part 9: Town Q&A, or How the Model Learned to Shrug](#part-9-town-qa-or-how-the-model-learned-to-shrug)
- [Part 10: Longer Walks](#part-10-longer-walks)
- [Part 11: Path Integration Does Not Emerge. Ask for It.](#part-11-path-integration-does-not-emerge-ask-for-it)
- [Part 12: Does Qwen Still Speak English?](#part-12-does-qwen-still-speak-english)
- [Part 13: Go to the Bakery](#part-13-go-to-the-bakery)
- [Part 14: Demos](#part-14-demos)
- [Part 15: Lessons](#part-15-lessons)
- [Status and Open Items](#status-and-open-items)
- [References and What We Borrowed](#references-and-what-we-borrowed)
- [Appendix A: Reproduction Commands](#appendix-a-reproduction-commands)
- [Appendix B: Hyperparameters and Data Specs](#appendix-b-hyperparameters-and-data-specs)
- [Appendix C: Question Generator Spec](#appendix-c-question-generator-spec)
- [Appendix D: Metrics and Controls](#appendix-d-metrics-and-controls)
- [Appendix E: Operational Checklist](#appendix-e-operational-checklist)
- [Appendix F: File Map](#appendix-f-file-map)

---

## TL;DR

- An agent sees only 64×64 first-person frames and its own actions. A small recurrent model compresses everything it has seen into **64 fixed memory slots** (256-d each). Those 64 vectors are projected into **Qwen2.5-0.5B**'s embedding space, and the LLM answers questions about the walk: *"Which way is the bakery?"*, *"How many times did we cross the river?"*, *"Did we see the church before or after the bridge?"*. The LLM never sees a frame.
- The world model started life as a JEPA (predict EMA latents of future frames) and **collapsed five different ways**. The real bug was not the objective: an **unbounded recurrent state** (|s| went 15 → 1277 in 60 steps). A GRU-bounded state fixed it.
- **Pixel prediction alone builds a memory that remembers nothing useful.** The encoder localises visible objects (42% 8-way direction accuracy). The memory, trained only on future frames, throws that away (27%). A small auxiliary recall loss ("where is the red key now?") lifts object recall to 56/42/39% (in view / out of view <50 steps / ≥50 steps, chance 12.5%). It also makes the agent's own **position** decodable, which was never supervised.
- In the Godot town, the same memory **does not transfer** (memory use 2%). Metric regression of landmark positions stays flat. **Polar targets** (bearing unit vector + log distance) learn, and around step 900 the recall head undergoes a visible **strategy switch** from "recognise what is in view" to "read a persistent map".
- Town Q&A hit two silent failures. (1) **Bad labels:** "seen" counted 1–2 px glimpses at 70 m, so the model learned to hedge "not seen". (2) **Memorising towns:** 400, then 1,400, fixed towns still got memorised. The fix was **streaming freshly generated towns** during training, after which the train-town vs held-out gap is ~0.
- Path integration **does not emerge** on 500-step walks: heading error grows 29° → 69°. One direct self-pose auxiliary loss cut late-walk heading error **7.3×** (69° → 9.5°) and position error 4.2× (39.6 → 9.5 m) in 1,500 steps, at no cost to prediction.
- The LoRA **destroyed general English**: "What is the capital of France?" → "right". Paraphrase robustness was fine (.71 template vs .68 unseen phrasings). The fix: a paraphrase pool, self-distillation replay of the base model's own answers, and a "town questions only" system prompt (run in progress).
- Navigation ("go to the tavern") uses behaviour cloning from a street-graph expert. Getting the **expert** to 100% took six bug fixes. Closed-loop results are pending.

---

## Results at a Glance

All numbers are on **held-out** worlds the model has never seen, split by how long ago the target was last visible.

| Stage | Metric | in view | out of view < 50 steps | out of view ≥ 50 steps | Control |
|---|---|---|---|---|---|
| MiniWorld world model (v7) | object 8-way direction (frozen probe) | **56%** | **42%** | **39%** | chance 12.5%; no-aux v6: 27/13/14% |
| MiniWorld Q&A (qa_v2) | exact-match, 6 question types | **.60** | **.53** | **.47** | shuffled memory .29/.32/.37 |
| Town world model (town_v1) | landmark 8-way bearing | **55.2%** | **42.1%** | **36.3%** | chance 12.5% |
| Town world model (town_v3, 500-step walks) | landmark bearing | **55.5%** | **50.0%** | **49.5%** | chance 12.5% |
| Town world model (town_v3) | own heading error at t ≥ 150 | | | **9.5°** | town_v2 (no pose aux): 69° |
| Town Q&A (tqa_v4, 500-step walks) | exact-match, 8 question types | **.66** | **.74** | **.68** | shuffled .31/.40/.45; majority .61/.55/.40 |
| Town Q&A (tqa_v5 @ step 600) | same | .59 | **.71** | **.71** | shuffled .27/.38/.49; majority .52/.51/.44 |
| Memorisation check (tqa_v4) | train towns vs held-out | .64 vs .66 | .71 vs .74 | .63 vs .68 | gap ≈ 0 with streaming |
| Language robustness (tqa_v4) | template vs unseen paraphrase | | .71 vs .68 overall | | |
| Navigation expert | goals reached, 50 towns | | 143/143 | | |

---

## Part 1: The Question

### 1.1 What we wanted

An agent that:

1. sees only first-person frames and its own actions: no depth, no poses, no maps;
2. builds its **own** memory of a 3D world, in latent space, at a constant cost per step;
3. can be **asked questions about that world in language**, including about things that are out of view or were seen long ago;
4. can later **follow instructions** ("go to the bakery").

The long-term demo is a person and the model dropped into a game together, talking about what is in it.

### 1.2 Design rules

These were fixed up front, and they shaped every later decision.

- **Memory is architectural, not retrieval.** A fixed set of 64 recurrent slots, updated every step. No RAG, no growing context, no frame buffer. Memory cost per step is O(1).
- **3D understanding has to emerge** from the training objective. Engine state (true positions) is used only for (a) evaluation probes and (b) auxiliary losses, and every auxiliary loss is stated explicitly.
- **Out-of-view and long-ago questions are the real test.** Anything in view could be answered by a captioner. Every metric is split three ways:
  - *in view*: the target is visible right now;
  - *out < 50*: out of view, last seen less than 50 steps ago;
  - *out ≥ 50*: out of view, last seen 50 or more steps ago.
- **Held-out everything.** Held-out layouts, held-out towns, and (in MiniWorld) held-out colour × type combinations: a purple ball, green key and yellow box never appear in training.
- **Never judge on raw loss.** Every number is reported next to a control (Part 1.3).

### 1.3 Controls

These follow the evaluation protocol of [Balestriero & LeCun, *Counterfactual World Models: JEPAs That Reason About "What If"*, arXiv:2611.24778](https://arxiv.org/abs/2611.24778): a world model is only judged against a copy baseline and a shuffled control. See [References](#references-and-what-we-borrowed) for exactly what was borrowed.

| Control | What it answers |
|---|---|
| **copy** | Does the predictor beat "the future frame equals the current frame"? |
| **shuffled memory** | Same model, but given memory from a *different* episode. If accuracy does not drop, the model is answering from the question alone. |
| **fresh memory** | Same model with no history. |
| **majority answer** | Always answer the most common answer for that question type. |
| **frozen probes** | Small attentive probes on frozen memory: can pose, object count and object positions be decoded at all? |
| **train-town eval** (later) | Accuracy on towns seen in training vs held-out towns. This measures memorisation. |

The shuffled-memory control turned out to be the most important number in the project. Several times a model looked fine on accuracy and was answering from priors.

---

## Part 2: The Rig (and Why It Has a Thermal Guard)

| Item | Value |
|---|---|
| GPU | RTX 5070 Ti Laptop, 12 GB VRAM (sm_120) |
| CPU / RAM | Core Ultra 9 275HX (24 cores), 64 GB |
| Software | Python 3.12 (uv venv), torch 2.14.1+cu130, MiniWorld 2.1.0, transformers + peft, Godot 4.6 |
| LLM | Qwen2.5-0.5B-Instruct |

This GPU can overheat badly enough to shut the machine down, so the operating rules matter as much as the code:

- **Thermal guard** (`tools/thermal_guard.py`) polls `nvidia-smi`. It pauses training at ≥ 85 °C, resumes at ≤ 72 °C, and kills the job at ≥ 92 °C. It logs to `runs/thermal.log`. Typical peaks were 73–82 °C. The data generator has its own back-off at 83 °C.
- **One GPU job at a time.** Two concurrent training runs overflowed VRAM into shared system memory: 93 s per step.
- **Detached launches.** Training runs are started with PowerShell `Start-Process` and chained by small queue scripts (`runs/queue_*.ps1`) that wait on PIDs. Never redirect with `1>` in Windows PowerShell 5.1, which writes UTF-16 logs.
- **Kill the whole process tree.** Orphaned data workers blocked the queue. Killing a Godot generator's Python parent does **not** close its Godot window, which keeps rendering and heating the GPU. At one point two orphaned Godot windows had been rendering for hours.
- **Gradient checkpointing per time step** (encoder included) makes full backprop through time over 1,000 steps fit in 3.4 GB.

---

## Part 3: The World Model

### 3.1 Architecture

```mermaid
flowchart LR
    F["frame t<br/>64×64 RGB"] --> E["PatchEncoder<br/>ViT, 8×8 patches<br/>64 tokens, d=256, depth 6"]
    A["action t"] --> W
    E --> W["SlotCore write<br/>cross-attn (competitive)"]
    S0["slots s(t-1)<br/>64 × 256"] --> R["slot self-attn<br/>(read-only)"]
    R --> W
    W --> G["GRU(u, s)"]
    S0 --> G
    G --> S1["slots s(t)"]
    S1 --> P["Predictor<br/>frames t+k, k∈{1,4,16,32,64}<br/>+ recall start view"]
    S1 --> H["aux heads<br/>(landmark recall, self-pose,<br/>inventory)"]
    S1 --> B["Bridge MLP → Qwen"]
```

One recurrent step, as pseudo-code:

```
h   = SelfAttn(LN(s) + slot_id)                 # slots talk to each other; output does NOT feed back into s
ctx = LN(cat[frame_tokens, action_emb]) + pos   # position-aware write keys
u   = CrossAttn(query=LN(h), kv=ctx)            # softmax over SLOTS (competitive, Slot-Attention style)
s'  = GRU(u + mix(h), s)                        # bounded state update
```

Predictor: a 3-layer decoder. Its queries are the current frame's tokens plus a horizon embedding. It attends to the memory and to the planned actions a_t .. a_{t+k-1}. The output is a **gated residual**:

```
pred_{t+k} = current_frame + gate * delta       # gate initialised to 0.1
```

The gated residual design comes from [Ren, Wang, Hoang, Kuang & LeCun, *The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, arXiv:2611.35007](https://arxiv.org/abs/2611.35007): the copy is built in, so capacity goes to what changes.

The objective is action-conditioned multi-horizon prediction of future frames (k = 1, 4, 16, 32, 64), plus "recall the start view" (predict the frame from step 0), plus a slot-diversity hinge. Total: **~10.5M parameters**.

### 3.2 Is this a JEPA?

It started as one, and the journey away from it is Part 4. Today it is better described as **JEPA-inspired**:

| | I-JEPA / V-JEPA | This model |
|---|---|---|
| Prediction target | EMA-encoder latents of masked patches / future frames | **Raw future pixels** (64×64), 1–64 steps ahead |
| Action conditioning | none (V-JEPA 2-AC adds it) | yes: every step and every predicted horizon |
| Memory | none; context is the visible clip | **64 recurrent slots, fixed size, carried over 1,000 steps** |
| Collapse prevention | EMA target + predictor asymmetry | fixed pixel targets + **bounded GRU state** + slot-diversity hinge |
| Extra supervision | none (pure self-supervised) | privileged aux heads: landmark recall, self-pose, inventory |
| Downstream use | frozen features + probes | memory tokens → LLM soft prompt; jointly fine-tuned |

What it keeps from JEPA: **prediction is the training signal for an abstract state**, and the state, not the pixels, is what everything downstream reads. What it gave up: predicting in latent space. In this setting, latent targets were dominated by episode appearance and collapsed (Part 4).

---

## Part 4: Five Ways to Collapse a Memory

MiniWorld setup: 1–4 rooms on a 2×2 grid, doors 1.8–2.6 m wide, random textures, 3–10 objects (box / ball / key × 6 colours), 64×64 RGB, 200-step episodes. Every episode is a freshly generated layout, so rote memorisation is impossible.

| Version | Change | What happened |
|---|---|---|
| v0 | JEPA: predict EMA-latent tokens of future frames | Targets were dominated by episode appearance (textures). Predicting the *episode mean* beat copying at k=16. All 64 slots collapsed to one vector (spread 0.002–0.008, even with per-slot IDs). |
| v1 | Centre the latent targets | Sat at the "predict zero" baseline. |
| v2 | Competitive slot write (softmax over slots, Slot-Attention style) + gated residual predictor (Ren et al.) | Memory use became non-zero (+4% at step 450), then features drifted toward temporal invariance and spatial uniformity. |
| v3 | SVReg (sliced variance floor, Ren et al.) on encoder features | Online encoder diverged from its EMA target, which broke the copy path (−4% vs copy). |
| v4 | Fixed **pixel targets** (16×16), copy path = current pixels | Still collapsed. Spread 0.000. |

### 4.1 The actual bug

v4 removed every moving part from the target and still collapsed, which ruled out the objective. Logging the state norm over time showed the cause:

```
|s| at step 0:   15
|s| at step 60:  1277
```

The self-attention residual was added back into the recurrent state. The state norm grew without bound and swamped every write, so all slots converged to the same direction. Four versions of objective engineering had been treating a dynamics bug.

**Fix (v5):** the self-attention output feeds only the GRU *input*; the state itself is updated only by the GRU, so it stays bounded. Writes became position-aware.

> **Lesson:** whenever the recurrence changes, log |s| and the slot spread over time at the start of the run. Each silent failure here cost a multi-hour run.

---

## Part 5: Memory That Remembers Things

### 5.1 v5: the first working memory

| (eval, 2400 steps) | slot_v5 | no-memory baseline |
|---|---|---|
| k=16 error vs copy | 53.3% better | 50.4% better |
| start-view recall loss | **0.063** | 0.184 (3× worse) |

Frozen probes on held-out layouts:

| Probe | slot_v5 | no-memory | chance |
|---|---|---|---|
| Heading error, t<50 | **67°** | 84° | 85° |
| Position error, t<50 | 1.89 m | 2.44 m | 1.47 m |
| Object direction, in view | 26% | **46%** | 12.5% |
| Object direction, out ≥ 50 | 11% | 16% | 12.5% |

Heading is now integrated from actions. Position and out-of-view objects are at chance. At 16×16 an object is about one pixel, so the loss ignores it.

### 5.2 v6: full resolution, and the key diagnostic

Targets went to full 64×64 with horizons up to 64. Prediction was 44.5% better than copy at k=16, memory use 29.6%, no collapse. Object recall stayed at chance, though. The question was whether the probe was broken or the memory was empty. The probe was run on the **encoder's tokens for the current frame**:

| Probe (held-out) | v6 memory | v6 encoder (current frame only) | chance |
|---|---|---|---|
| Heading error, t<50 | **60°** | 81° | 85° |
| Object direction, in view | 27% | **42%** | 12.5% |
| Object direction, out ≥ 50 | 14% | 14% | 12.5% |

**The encoder sees the objects. The memory throws them away.** Full-frame pixel loss never rewards *keeping* a few small object pixels around. Missing action conditioning was ruled out (the predictor already gets the planned actions).

Side finding: probes trained on 300 episodes overfit. Pose decoded from encoder features, which carry no pose information, came out *worse* than chance. Report the chance baseline next to every probe.

### 5.3 v7: an object-recall auxiliary loss

Fine-tune from v6 with an auxiliary head (`--aux_obj 0.5`). The head is queried with (type embedding + colour embedding) and attends over the memory slots. It must output that object's **current egocentric position**, for up to 4 previously seen objects per query step. Engine positions are the supervision. **Agent pose is deliberately not supervised**, so the pose probe remains an emergence test.

| Probe (held-out) | v5 | v6 | **v7** | chance |
|---|---|---|---|---|
| Heading error, t<50 | 67° | 60° | **36°** | 85° |
| Own position error, t<50 (*never supervised*) | 1.89 m | 1.80 m | **1.24 m** | 1.47 m |
| Objects-seen count error | 1.57 | 1.57 | **1.26** | 2.25 |
| Object direction, in view | 26% | 27% | **56%** | 12.5% |
| Object direction, out < 50 | 12% | 13% | **42%** | 12.5% |
| Object direction, out ≥ 50 | 11% | 14% | **39%** | 12.5% |

![Probe comparison v5 → v7](figures/probe_compare.png)

- **Own position beats chance for the first time, without supervision.** To track where objects are relative to yourself, you have to track your own motion.
- **Compositional generalisation:** recall on held-out colour × type combos matched seen combos (1.95 / 2.40 / 4.50 m vs 2.17 / 2.48 / 4.19 m).
- **Pixel prediction also improved** (47.5% better than copy, memory use 31.9%), so the aux task helped prediction rather than competing with it.
- **Still weak:** late-episode position (t ≥ 150) is worse than chance (3.87 m vs 3.37 m). This is uncorrected path-integration drift. It comes back in Part 11.

The caveat matters: object positions are now supervised, so object-probe gains are partly expected. The evidence against overfitting is that they hold on held-out layouts and combos, and that unsupervised quantities (pose, heading) improved too.

---

## Part 6: Giving the Memory a Voice

### 6.1 Bridge

```mermaid
flowchart LR
    M["64 memory slots<br/>64 × 256"] --> L["LayerNorm → Linear(256→896)<br/>→ GELU → Linear(896→896)<br/>+ learned position emb"]
    L --> T["64 soft tokens<br/>64 × 896"]
    T --> Q["Qwen2.5-0.5B-Instruct<br/>LoRA r=16 on all attn + MLP proj"]
    Q --> Ans["answer"]
```

The 64 soft tokens are placed inside the user turn, between `<memory>` and `</memory>` text markers, followed by the question. The system prompt:

> You are an agent walking through a medieval town with a river. The <memory> block is your own memory of everything you have seen and done so far. Answer with a single word or number.

Trainable parameters: **8.8M LoRA + 1.1M bridge**. Loss is cross-entropy on the answer tokens only. Each step uses 8 episodes × 16 questions, and questions at step t only use information up to t.

### 6.2 Engineering traps

| Symptom | Cause | Fix |
|---|---|---|
| 10 GB for logits | full-vocab LM head over every position | apply the LM head only at answer positions |
| crash on load (Windows) | this `transformers` version auto-loads hub kernels that need Triton | `from_pretrained(..., use_kernels=False)` |
| 32 GB, spilling into system RAM | `from_pretrained` returns eval mode, which silently disables gradient checkpointing | call `llm.train()`; back to 4.4 GB |

### 6.3 MiniWorld Q&A runs

Six question types: identify / exists / direction / count / same_room / order. Overall accuracy (in view / out < 50 / out ≥ 50):

| Run | Change | Model | Shuffled | Majority |
|---|---|---|---|---|
| qa_v0 | frozen v7 memory; only bridge + LoRA train | .44/.46/.45 | .32/.34/.38 | .58/.40/.28 |
| qa_v1 | + unfreeze world model at lr 3e-5 | .50/.44/.43 | .31/.32/.37 | .57/.36/.29 |
| qa_v2 | + inventory aux loss | **.60/.53/.47** | .29/.32/.37 | .46/.38/.36 |
| qa_v3 | + "not seen" negatives, near-colour labels | .58/.53/.44 | .28/.31/.35 | .36/.40/.42 |

What each step taught:

- **qa_v0 (frozen memory):** plateau at ~.45. Only direction and same_room used memory. *exists* scored the same with real and shuffled memory. The frozen memory did not contain "which objects have I seen, and when", because the Phase-1 aux loss only ever asked "where is the object you saw?". **A frozen memory only stores what its pretraining rewarded.**
- **qa_v1 (unfreeze the world model):** direction for objects out of view ≥ 50 steps rose .28 → .39 within 300 steps. Frozen probes afterwards showed the **geometry was preserved** (heading 38°, position 1.15 m, object direction 54/41/38%).
- **qa_v2 (inventory aux):** a head predicts, for all 18 type × colour combos, "seen yet?" and "first-seen time". Its loss sat at the base rate until ~step 300, then *exists* started using memory at 600 and *identify* at 900. Direction at out ≥ 50 reached **.48 vs .13 shuffled**. After two stages of language fine-tuning, own-position probe error was **0.96 m** (better than v7's 1.24 m).
- **Unsolved:** *count* and *order* never beat shuffled in MiniWorld. Order answers were constant (exactly .50).

### 6.4 Hallucination, negatives, and colour closeness

In a chat demo, asked about a red key that did not exist, the model said "front-right". Training had never contained an unanswerable question. qa_v3 added "not seen" negatives (~20% of direction / same_room questions):

| | direction | same_room |
|---|---|---|
| "not seen" correctly refused (before qa_v3: 0%) | .46 | .43 |
| ordinary questions | .47 | .64 |
| false "not seen" on ordinary questions | 15.2% | |

Refusal works but is not calibrated, and plateaued from step 600.

On colour closeness: if asked about an unseen purple key and a blue key was seen, answering about the blue key is arguably right. Near colours were defined as CIELAB ΔE76 < 50. In MiniWorld's palette only **blue–purple** qualifies (ΔE ≈ 45; every other pair ≥ 66). Training labels substitute the near-colour object when exactly one exists. Evaluation reports a *strict* and a *lenient* score. They differ by .01–.04, because near-colour cases are rare.

---

## Part 7: Moving to Town

### 7.1 Why a town

The target was a richer world the user owns. Godot was chosen, and the world is a **procedural medieval town**. Navigating a town is like driving between addresses, and it gives natural questions: *did we cross the river? how many times? which side is the tavern on?*

### 7.2 Godot as a training environment

- **Godot's `--headless` mode does not render.** The game runs windowed and frames come from a fixed-size `SubViewport`. Windows enforced a minimum window width (176 px) that corrupted the byte stream before this change.
- A TCP server takes `reset <seed>` and `step <action>` and returns JSON state plus an RGB frame. `reset` returns the full world description: river polyline, road graph (with river-crossing flags), bridges, buildings (type, pose, size, height), props.
- Throughput: ~400–450 frames/s at 128×128 from one instance, while another job trains on the same GPU.
- The first launch of a fresh project needs an asset import (~60 s).

### 7.3 Depth cues

Early flat-shaded frames were equally sharp at every distance, and even a human struggled to judge range. With the Forward+ renderer, these were added:

- procedural sky and a sun with shadows, direction randomised per town;
- exponential fog with aerial perspective (density 0.008);
- SSAO contact shadows;
- triplanar, mipmapped noise textures on grass and roads, so the texture gradient gets finer with distance;
- mild far depth-of-field (from 45 m, amount 0.015).

First pass was too strong (fog 0.025, DoF 0.04 washed everything out). The filmic tonemapper bleached colours, so the linear one is used.

![Godot depth cues](figures/godot_depth_cues.png)

### 7.4 Town generator

- **Area** 124 × 124 m. **River** `x = r_x + A·sin(f·z + φ)`, 6 m wide, stone banks.
- **Streets:** 4 north–south (2 per bank), 4–5 east–west with jittered nodes. At least one, typically 2–4, crosses the river on a raised stone bridge (the camera rises 0.5 m on a bridge).
- **Lots** along every street, 7–9.5 m apart, rejected if they overlap water, roads or other buildings; ~15% left as gardens. 55–65 buildings per town.
- **Eight landmarks, exactly once per town,** each with a distinct silhouette: church (tower + spire), tavern (dark timber, yellow sign, barrels), bakery (ochre, oven dome), blacksmith (forge glow), town hall (clock tower), mill (on the bank, water wheel), market (4 coloured stalls), well (roofed).
- Houses in 4 wall × 3 roof palettes, lamp posts every 12 m and 40 trees as familiar-size cues, oriented-rectangle collision.
- Actions: one step = 0.5 m forward/back or a 15° turn.

![An example town](figures/town_seed2.png)

### 7.5 Scale

Measured on 30 held-out towns:

| Window | path length | net displacement | crosses river | landmarks glimpsed |
|---|---|---|---|---|
| 200 steps | 74 m | 42 m | 43% of windows | 4.4 of 8 |
| 1000 steps | 414 m | | | 8 of 8 |

A 200-step window (the MiniWorld episode length) covers about a third of a town. This matters in Part 10.

### 7.6 Episodes, visibility, questions

- **Explorer policy:** 35% of plans route (Dijkstra on the street graph) to a landmark's nearest node and face it with small glances; otherwise to a random node. 15% chance of a 360° spin between plans. Unstick after 3 blocked steps.
- **Visibility (2.5D):** a landmark is visible if its top point or any footprint corner (at half height) is within a 75° FOV and 70 m, and the sight line does not pass through another building's footprint below its roof height (Liang–Barsky slab test on oriented rectangles).
- **Sanity check:** egocentric direction of visible landmarks over 3,000 steps was front 513 / front-right 205 / front-left 141 / left 7 / right 5. That confirms Godot, the visibility code and the QA generator agree on yaw conventions.
- **Eight question types** (Appendix C): crossed, crossings, seen, direction (8-way), distance (near < 15 m / medium < 40 m / far), side of river, order (which of two first), bridge_order (before/after the first crossing). The answer vocabulary is 32 tokens.
- **Answer balancing:** raw majority answers were up to 88% ("crossed: yes"), so answers are down-sampled per type until every type's majority is ≤ ~60%.

---

## Part 8: Transfer Fails, Polar Coordinates Help, and a Strategy Switch

### 8.1 town_v0: the MiniWorld memory does not transfer

Initialised from v7 (indoor), trained on 400 pre-generated towns, 200-step windows, landmarks used as "objects":

| Step | k16 model | copy | shuffled memory | landmark error in / <50 / ≥50 (m) |
|---|---|---|---|---|
| 0 | .286 | .302 | .292 | ~30 (head untrained) |
| 300 | .179 | .302 | .180 | 27.6 / 28.9 / 36.4 |
| 600 | .172 | .302 | .173 | 25.7 / 29.4 / 37.6 |
| *chance* (mean offset) | | | | 28.0 / 30.1 / 41.2 |

Two diagnoses:

1. **The predictor learned town statistics (43% better than copy) but memory is unused (model = shuffled).** The explorer mostly walks forward along streets, so the next 16–64 frames rarely show anything seen earlier. Unlike rooms, the pixel loss gives almost no pressure to remember.
2. **Metric landmark regression is too hard.** An in-view landmark is on average 30 m away (indoor objects were 2–4 m), a few pixels at 64 px. A metres loss is dominated by distance error and stays flat.

### 8.2 town_v1: polar targets

Change: `--obj_polar`. The aux target becomes a **bearing unit vector + log distance**, aux weight 0.5 → 1.0, and a new metric `obj_dir8` (8-way bearing accuracy, chance 12.5%).

| Step | in view | out < 50 | out ≥ 50 |
|---|---|---|---|
| 300 | 28.3% | 14.7% | 11.7% |
| 600 | 42.0% | 18.0% | 12.3% |
| **900** | **31.3%** | **30.0%** | **25.7%** |
| 1200 | 46.7% | 32.6% | 21.8% |
| 1800 | 51.7% | 35.8% | 29.1% |
| 3000 (final) | **55.2%** | **42.1%** | **36.3%** |

(~1000 rows per bucket, SE ≈ 1.5%.)

![town_v1 progress](figures/town_v1_progress.png)

### 8.3 What happened at step 900

In-view accuracy *dropped* 11 points while out-of-view jumped 12–13 points, and the three buckets converged. Recall stopped depending on whether the landmark was currently visible. The reading: the head stopped relying on in-view appearance and started reading a **persistent landmark representation** in memory. In-view paid for it temporarily and recovered past its old peak by step 1200.

Is this grokking? **No.** The training aux loss fell smoothly (per 100 steps: .44 .40 .39 .35 .33 .31 .28 .27 .24), there was no memorisation plateau followed by delayed generalisation, and eval was on held-out towns throughout. It looks more like an **emergent strategy switch**, closer to induction-head formation than grokking: a smooth loss with a qualitative change of mechanism underneath.

Caveat: evals were 300 steps apart and the checkpoint was overwritten each time, so the sharpness of the switch is unresolved. Keep checkpoints every 100 steps if you want to study this.

Final town_v1 pose probes (never supervised): position 2.9 m and heading 15.9° at t < 50 (from 7.8 m at step 0). Memory use in the pixel loss stayed small (k16 .141 vs shuffled .144): **landmark memory comes almost entirely from the aux task**, the same lesson as v7.

---

## Part 9: Town Q&A, or How the Model Learned to Shrug

Initialised from town_v1 (world) and qa_v3 (bridge + LoRA, so formats like "not seen" carry over). World model fine-tuned at lr 2e-5, inventory aux 0.5 over the 8 landmarks. 200-step windows, half sampled to contain a river crossing.

### 9.1 tqa_v0: mixed, then worse

| Split | step 300 | step 600 | shuffled @600 | majority |
|---|---|---|---|---|
| in view | .51 | **.39** | .25 | .36 |
| out < 50 | .60 | .57 | .40 | .45 |
| out ≥ 50 | .45 | .56 | .49 | .44 |

In-view direction fell .44 → .26. An answer tally explained why:

| Question | split | said "not seen" |
|---|---|---|
| direction | landmark **in view** | 49% |
| distance | landmark in view | 44% |
| side | landmark in view | 48% |
| direction | true negatives | 74% |

The model barely told seen from unseen landmarks, and hedged.

### 9.2 Silent failure #1: the label

The 2.5D visibility test counted a landmark as visible when any footprint corner was in line of sight up to 70 m, which can be a **1–2 pixel glimpse**. On the eval windows, 27% of "seen" landmark-windows were only ever glimpsed from beyond 35 m. For those, "have we seen it?" is not knowable from pixels, so the optimal policy under cross-entropy is to hedge.

**Fix:** `SEEN_M = 35`. For Q&A, *seen* means visible within 35 m. Landmarks only glimpsed from farther get no seen / not-seen / direction questions at all. The inventory aux uses the same definition. The world model's recall aux keeps the loose definition: it asks *where* a landmark is, not whether it counts as seen.

tqa_v1 (strict labels) at step 300: the memory gap (model − shuffled) roughly **doubled**, from .18/.17/.07 to .33/.26/.13.

### 9.3 Silent failure #2: memorising towns

| Steps | train Q&A loss | inventory aux loss |
|---|---|---|
| 0–99 | 1.22 | 1.06 |
| 300–399 | .34 | .15 |
| 600–699 | .13 | .02 |

Train answers near-perfect, held-out ~50%. Only 400 training towns: by step 600 each town had been seen ~12 times, enough to learn each town's *look → layout* mapping ("this palette of houses means the bakery is on the east bank"). MiniWorld never had this, because every episode was a new world.

Generating 1,000 more towns (1,400 total) did not fix it, it only delayed it:

| tqa_v2 | held-out @300 | held-out @600 | train towns @600 | gap @600 |
|---|---|---|---|---|
| in view | .55 | .46 | .62 | .16 |
| out < 50 | .68 | .64 | .74 | .10 |
| out ≥ 50 | .64 | .68 | .71 | .03 |

### 9.4 Fix: stream fresh towns

Generators run **alongside training** (~7–9 s per 1000-step town). `TownPool(max_eps=300)` keeps only the 300 most recently generated towns, refreshes every 40 samples, and evicts old towns for good. Each town is used a few times and never again, so memorising a town no longer pays. Held-out towns (seeds 9000–9099) are hard-excluded from the pool.

| tqa_v3 @300 | held-out | shuffled | "train" towns | gap |
|---|---|---|---|---|
| in view | .45 | .14 | .52 | .07 |
| out < 50 | .63 | .33 | .62 | −.01 |
| out ≥ 50 | .68 | .52 | .69 | .01 |

Memorisation gone. But held-out stopped improving too (.45/.65/.69 at step 600): **with memorisation removed, the ceiling is what the 200-step memory contains.**

Throughput note: two generators slowed training from 11 to 22 minutes per 100 steps and pushed the GPU to 82 °C, while producing towns faster than needed (~2 uses per town). One generator gives ~3–4 uses per town, which is fresh enough. After ~1,800 streamed towns Godot stopped answering; the generator now catches timeouts, restarts Godot, and skips that seed.

### 9.5 Staged or joint training?

This came up as a design question. The evidence on both sides:

- **For staging:** the answer loss is sparse (1–2 tokens per question) compared with dense frame prediction; it invites shortcuts (memorisation, hedging); and the LLM in the loop makes a step ~3× slower.
- **Against pure separation:** frozen memory (qa_v0) only answered what pretraining had rewarded storing; pixel loss alone left memory unused (v5/v6, town_v0); joint fine-tuning helped (qa_v1 direction .13 → .39 at out ≥ 50) and preserved the probes.

Conclusion: **staged pretraining steered by recall aux tasks, then joint fine-tuning with the world model's own losses kept on.** That last part was missing, and became `--world_aux` (Part 10).

---

## Part 10: Longer Walks

### 10.1 town_v2: 500-step windows

Batch 6 × 500 steps uses only 3.4 GB thanks to per-step checkpointing. First, town_v1 weights were evaluated on 500-step windows they had never been trained on:

| | 200-step eval (town_v1 final) | 500-step eval, no further training |
|---|---|---|
| landmark bearing, in view | 55.2% | 49.7% |
| out < 50 | 42.1% | 44.4% |
| out ≥ 50 (now gaps up to ~450 steps) | 36.3% | 38.7% |

**The memory extrapolates to 2.5× its training length without collapsing.** This is the bounded GRU state from Part 4 paying off again.

After 2,000 steps at T=500:

| | step 0 | step 2000 |
|---|---|---|
| landmark bearing in / <50 / ≥50 | 49.7 / 44.4 / 38.7% | **51.7 / 49.9 / 51.5%** |
| error (m) | 20.5 / 21.7 / 34.2 | 18.4 / 19.4 / 26.7 |
| own position error t<50 / 50–150 / ≥150 | | 4.7 / 16.6 / **39.6 m** |
| own heading error | | 29° / 51° / **69°** |

![town_v2 progress](figures/town_v2_progress.png)

Recall is now **independent of how long ago the landmark was seen**. But the agent's sense of its own heading **drifts** badly over a long walk. Hold that thought.

### 10.2 tqa_v4: Q&A on 500-step walks, with `--world_aux`

New in this run:

- `--T 500`, 6 episodes per step (VRAM);
- `--world_aux 0.2`: during joint training, the world model's own losses (pixel prediction at all horizons + start view + landmark recall) stay on as an anti-forgetting regulariser, computed on 8 separate query steps per episode;
- answer-balancing tables chosen by window length (at 500 steps, no down-sampling is needed: every type's majority ≤ 62%).

| tqa_v4 | step 300 | step 600 | step 900 | step 1200 | shuffled | majority | train towns |
|---|---|---|---|---|---|---|---|
| in view | .65 | .64 | .66 | .66 | .31 | .61 | .64 |
| out < 50 | .71 | .74 | .74 | .74 | .40 | .55 | .71 |
| out ≥ 50 | .63 | .68 | .68 | .68 | .45 | .40 | .63 |

Per type at step 900 (in / <50 / ≥50):

| type | accuracy |
|---|---|
| crossed | 1.00 / .92 / .74 |
| crossings | .60 / .71 / .64 |
| seen | .79 / .82 / .81 |
| direction (chance .125) | .46 / .52 / .61 |
| distance | .67 / .71 / .70 |
| side | .66 / .75 / .63 |
| order | .25 / .79 / .65 |
| bridge_order | .90 / .80 / .56 |

The best margins over controls so far, no memorisation gap, and a **plateau by step 600**: train loss kept falling (.28 → .06) with no held-out gain. The language side had extracted what this memory holds. Direction stuck around .5 and counting around .65 pointed at the world model's heading drift.

---

## Part 11: Path Integration Does Not Emerge. Ask for It.

### 11.1 town_v3: a self-pose auxiliary loss

Until now the pose probe was **detached**: a diagnostic only. Nothing asked the memory to keep track of where the agent is relative to the window start. town_v3 adds `--aux_pose 1.0`: a small attentive head with 4 outputs, trained with gradient **into** memory:

```python
# targets relative to window start: forward/right displacement (m), sin/cos of heading change
ptg = probe_targets(agent, visible, t)[:, :4]
ptg = torch.cat([ptg[:, :2] / 16.0, ptg[:, 2:]], 1)          # metres / OBJ_SCALE
loss += 1.0 * F.smooth_l1_loss(pose_head(memory, block), ptg)
```

The original detached probe stays as an independent readout for evaluation. Init from town_v2, T=500, batch 6, 1,500 steps, lr 1e-4.

| (held-out, pose probe) | position t<50 / 50–150 / ≥150 | heading t<50 / 50–150 / ≥150 | landmark dir8 |
|---|---|---|---|
| town_v2 final | 4.7 / 16.6 / 39.6 m | 29 / 51 / 69° | 51.7 / 49.9 / 51.5% |
| town_v3 @500 | 6.3 / 12.8 / 29.7 m | 17 / 35 / 64° | **48.1 / 42.2 / 36.2%** (dip) |
| town_v3 @750 | 3.0 / 7.0 / 15.5 m | 6 / 17 / 23° | 53.7 / 46.0 / 42.7% |
| town_v3 @1250 | 1.8 / 4.0 / 10.0 m | 4.7 / 7.4 / 11.2° | 56.7 / 49.9 / 48.7% |
| **town_v3 final** | **1.8 / 4.0 / 9.5 m** | **3.4 / 6.5 / 9.5°** | **55.5 / 50.0 / 49.5%** |

![town_v3 progress](figures/town_v3_progress.png)

- Late-walk heading error **7.3× lower**, position **4.2× lower**.
- Pixel losses unchanged (k16 .127 vs copy .292).
- Landmark recall dipped at step 500 (the pose loss competing for capacity, or the lr re-warmup disturbing the recall head), then fully recovered.

> **Lesson:** under pixel + landmark losses, the memory did *not* learn to integrate its own motion over long walks, even though that information is necessary for good landmark recall. One direct target fixed it in ~750 steps at no cost.

### 11.2 tqa_v5: Q&A on the better memory

Same recipe as tqa_v4, world = town_v3, bridge + LoRA from tqa_v4/step900, 900 steps. `world_aux` now includes the pose loss, so the joint fine-tune cannot quietly erase path integration.

| tqa_v5 | step 300 | step 600 | shuffled @600 | majority | tqa_v4 best |
|---|---|---|---|---|---|
| in view | .60 | .59 | .27 | .52 | .66 |
| out < 50 | .68 | .71 | .38 | .51 | .74 |
| out ≥ 50 | .68 | **.71** | .49 | .44 | .68 |

Per type at step 600 (in / <50 / ≥50): crossed 1.00/.86/.82, crossings .40/.68/.71, seen .68/.83/.79, **direction .42/.46/.62**, distance .58/.66/.68, side .64/.74/.65, order .75/.75/.64, bridge_order .77/.82/.70.

The long-gap split is the best of the project (.71), with long-gap crossings and bridge_order up. But **direction did not move** despite a 7× better heading in the memory. Both the pose probe and the landmark head read heading well from this memory, so the remaining bottleneck for direction is the **language read-out**, not the memory. (The bridge and LoRA were trained on town_v2's memory and are still re-adapting; step 900 is pending.)

---

## Part 12: Does Qwen Still Speak English?

### 12.1 The honest status

Questions came from ~20 fixed templates (2–3 per type), and answers are single words. The plan's "paraphrase with an LLM" step was never done. So two things were measured (`tools/lang_check.py`, tqa_v4/step900, 16 held-out towns, 1,024 questions):

**Paraphrase robustness:** the same questions, reworded with phrasings never seen in training.

| type | template | unseen paraphrase |
|---|---|---|
| crossed | .84 | .83 |
| crossings | .75 | .76 |
| seen | .78 | .78 |
| direction | .64 | .62 |
| side | .62 | .63 |
| order | .72 | .71 |
| distance | .65 | **.51** |
| **all** | **.71** | **.68** |

The memory → answer mapping mostly transfers to new wording. It is not keyed on exact sentences. The one weak case is distance ("How close are we to the mill?" inverts the polarity of "how far").

**General English, with the adapter on vs off** (same memory prefix):

| Prompt | LoRA on | LoRA off |
|---|---|---|
| What is the capital of France? | right | Paris |
| What is 7 times 8? | front-right | 56 |
| Give me two tips for staying focused. | yes | (two sensible tips) |

The base weights are intact (LoRA only), but the adapter has collapsed **every** input onto the 32-token answer vocabulary.

### 12.2 The fix (tqa_v6, queued)

1. **Paraphrase pool:** `PARA_TRAIN`, 4–6 extra phrasings per type; `--para 0.5` rewords half the training questions. The eval phrasings in `lang_check.PARA` stay disjoint.
2. **Self-distillation replay:** 148 general prompts (`data/general_prompts.py`, disjoint from the eval prompts). Targets are the **plain base model's** answers: adapter disabled, **no memory**, Qwen's default chat template, greedy, ≤ 64 tokens trimmed to the last full sentence. Each step mixes 8 replay prompts (with memory prefixes from the batch) into the loss at weight 1.0. The adapter learns to leave non-memory questions alone.
3. **System prompt `town2`:** "If the question is about your walk or the town, answer with a single word or number from memory. Otherwise answer normally and helpfully."

A trap on the way: the first replay targets were generated **with** the town system prompt and a memory prefix. They were bad ("How many days are in a leap year?" → "365" is fine, but "boiling point of water?" → "0"). The "single word" instruction and the unfamiliar memory tokens confuse a 0.5B model. **Distillation targets must come from the clean base model.**

All tools read the system prompt through one function (`system_for(run_args)`), so evaluation prompts always match training.

---

## Part 13: Go to the Bakery

### 13.1 Task

Each episode: a 300-step explorer walk (the same policy as all town data), then a chain of up to 3 instructions "go to the {landmark}". Goals are landmarks seen within 35 m during the walk. **80% are out of view and > 20 m away** when the instruction is given, so the policy must use memory. Success = STOP within (street-node-to-landmark distance + 5 m) of the landmark.

### 13.2 The expert was the hard part

The expert routes on the street graph to the node nearest the landmark, faces it, and STOPs. Each failure was found by plotting failed episodes on the town map:

| Expert success | Failure | Fix |
|---|---|---|
| 93% | agent wedged on building corners; random-turn unstick not enough | back-off + turn manoeuvre (unlabelled) |
| 90% | replanning to the *euclidean*-nearest node went through buildings or across the river | nearest **reachable** node: same river side, no footprint on the straight line, among the 8 nearest |
| 91% | the generator sometimes places a building on a street edge | drop building-blocked edges from the graph (fall back to the full graph if disconnected) |
| — | long routes hit the 400-step budget; diagonal approaches clipped bridge railings; the explorer could leave the agent wedged before goal 1 | 700-step budget; waypoints every 3 m along streets; alternating unstick manoeuvres; unstick before the first goal |
| **100%** | | **143/143 goals in 50 towns, mean 139 steps per goal** |

Footprints are inflated by 0.6 m for straight-line blocking tests, and "close enough" is distance < r − 2.

**DART-style noise:** 10% of steps execute a random turn while the label stays the expert's action. This teaches recovery from states the expert would never visit.

### 13.3 Policy

```mermaid
flowchart LR
    Mem["memory slots<br/>(town_v3, frozen)"] --> NH
    G["goal landmark<br/>embedding"] --> NH["NavHead<br/>= landmark-recall head<br/>(queries attend over memory)"]
    P["previous action<br/>embedding"] --> NH
    NH --> O["L / R / F / STOP"]
```

The NavHead is initialised from town_v3's landmark-recall head (which already knows how to find a landmark in memory) with a new 4-way output and a previous-action embedding. World model frozen. Behaviour cloning on 2,000 training towns (seeds 20000–21999), 48 labelled steps sampled per episode (STOP frames always included), STOP class weight 5.

**Control:** `--nomem` resets memory every step, so the policy sees only the current frame.

**Closed-loop eval** runs in Godot on 50 held-out towns (seeds 9100–9149) through a driver hook in the same generator. The expert keeps labelling during eval, so eval episodes double as **DAgger** data. Metrics: goal-1 success, two-step success, per-goal success, and success on goals that were hidden at instruction time.

Results are pending (the queue runs after tqa_v5).

---

## Part 14: Demos

`tools/demo_walk.py` renders an MP4 (bundled ffmpeg via `imageio-ffmpeg`, nothing system-wide) with three panels:

- the 64 px first-person view;
- the town map with the **true path** and the **memory's own pose estimate** (pose head on memory, mapped to world coordinates from the known start pose);
- Q&A from memory every 100 steps, with the ground truth next to each answer. Questions with no defined answer at that moment are skipped.

It opens with an intro card (procedurally generated town, first time the AI sees it) and ends with TL;DR slides (architecture, how each part learns, results pulled from the run logs, limits).

![Demo walk](../demos/walk_town8.gif)

**On picking the demo town:** a "training town for more correct answers" would not help. With streaming, train towns score the same as held-out towns (.64/.71/.63 vs .66/.74/.68), and it would undercut the "never seen this town" claim. Instead, the demo question set was scored on 24 held-out towns: **median 70%**, best 88% (town 7, 1 crossing), town 8 86% (2 crossings, more interesting). Town 8 is shown and labelled "best of 24 held-out towns".

---

## Part 15: Lessons

1. **Check the dynamics before the objective.** Four "objective" fixes for a collapse that was an unbounded recurrent state. Log |s| and slot spread over time from step 0.
2. **Prediction losses do not reward remembering small things.** Probe the *encoder* as well as the memory: if the encoder sees it and the memory does not, the loss is the problem.
3. **A small recall aux task is worth more than any architecture tweak.** It also improved unsupervised quantities (own position) and pixel prediction.
4. **Regress in the right coordinates.** Metric positions of far landmarks did not learn; bearing + log distance did.
5. **Watch for strategy switches.** Recall reorganised from "what is in view" to "what is in memory" at step 900, with a temporary in-view dip. Do not kill a run on that dip. Keep frequent checkpoints.
6. **Labels must be knowable from the input.** A "seen" label that included 1-px glimpses taught the model to hedge.
7. **A fixed set of procedural worlds is still a fixed set.** 400 and 1,400 towns were memorised. Streaming fresh worlds removed the gap completely. Always log a train-world eval next to held-out.
8. **Joint fine-tuning helps, but keep the world model's own losses on.** Frozen memory only contains what pretraining rewarded.
9. **Long-horizon path integration does not come for free.** It needed a direct target, and then it was cheap.
10. **Measure language retention explicitly.** A LoRA trained on single-word answers will answer "right" to "capital of France?". Paraphrase robustness and general-English retention should be standard metrics.
11. **Debug the expert before training the student.** Plot every failure on a map.
12. **Thermals are a first-class engineering constraint** on a laptop: guard, one job at a time, kill orphaned renderers.

---

## Status and Open Items

| Item | Status |
|---|---|
| tqa_v5 (Q&A on town_v3 memory) | step 600 reported; step 900 pending |
| nav_v0 / nav_nomem + closed-loop eval on 50 held-out towns | queued after tqa_v5 |
| tqa_v6 (paraphrase pool + replay + town2 prompt) + lang_check | queued after navigation |
| final videos (tqa_v6 walk, closed-loop navigation) | after the above |
| unsolved | count/order in MiniWorld; direction read-out stuck ~.5 in town; "not seen" calibration; 64 px resolution (distant landmarks are a few pixels) |

---

## References and What We Borrowed

Two papers shaped this project directly. Here is exactly what was taken from each, and what was not.

| Source | Borrowed | Where it lives here | Not used |
|---|---|---|---|
| [Balestriero & LeCun, *Counterfactual World Models: JEPAs That Reason About "What If"*, arXiv:2611.24778](https://arxiv.org/abs/2611.24778) | The evaluation stance: never judge a world model on raw loss, always next to a **copy baseline** (their "factual copying") and a **shuffled control** (their shuffled-outcome control). Here the shuffle becomes *shuffled memory*: the same model given another episode's memory. | Part 1.3, and every results table (copy / shuffled columns) | The paper's actual method, **residual reuse** for counterfactual outcomes (z_cf = z_next + μ(z, a′) − μ(z, a)), and its theory. Counterfactual "what if I had turned left?" questions remain a possible future question type. |
| [Ren, Wang, Hoang, Kuang & LeCun, *The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, arXiv:2611.35007](https://arxiv.org/abs/2611.35007) | The **gated residual predictor** (prediction = current state + gate × learned change, gate initialised to 0.1), kept in every model since v2. The **sliced variance floor (SVReg)**, tried in v3 and dropped (Part 4). | `models/world.py` (Predictor), `train/phase1_world.py` (`svreg`) | The slowness term ("Slow SVReg") and slow slots: not implemented. |

Other ideas are standard and credited by name in the text: Slot Attention's competitive (softmax-over-slots) write, LLaVA / BLIP-2-style staged vision–language training, DART noise injection and DAgger for imitation learning, LoRA, and I-JEPA / V-JEPA as the starting point. The town, the world model's memory design (bounded GRU slots), the auxiliary recall / pose / inventory losses, the question generator and the navigation expert were built for this project.

```bibtex
@misc{balestriero2026cwm,
  title         = {Counterfactual World Models: JEPAs That Reason About ``What If''},
  author        = {Balestriero, Randall and LeCun, Yann},
  year          = {2026},
  eprint        = {2611.24778},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
@misc{ren2026contentgeometry,
  title         = {The Content--Geometry Tradeoff in World Models: When JEPA Learns Latent Maps},
  author        = {Ren and Wang and Hoang and Kuang and LeCun, Yann},
  year          = {2026},
  eprint        = {2611.35007},
  archivePrefix = {arXiv}
}
```

(Author first names for the second entry are not recorded here; check the paper before citing formally.)

---

## Appendix A: Reproduction Commands

All commands run from the repo root on Windows with the project venv (`.venv\Scripts\python.exe`, written below as `python`). Set `GODOT_BIN` to the Godot 4.6 executable. Start the thermal guard first and keep it running.

```powershell
python -m tools.thermal_guard
```

### A.1 MiniWorld Phase 1 (world model)

```powershell
# v5: first working memory (16x16 targets)
# defaults: --target pixels (16x16), --horizons 1,2,4,8,16, batch 16
python -m train.phase1_world --kind slot --name slot_v5 --steps 2500
python -m train.phase1_world --kind nomem --name nomem_v5 --steps 2500
# v6: full-resolution targets, long horizons
python -m train.phase1_world --kind slot --name slot_v6 --target pixels_full --horizons 1,4,16,32,64 --steps 2500
# v7: object-recall aux
python -m train.phase1_world --kind slot --name slot_v7 --target pixels_full --horizons 1,4,16,32,64 --steps 1500 --lr 2e-4 --aux_obj 0.5 --init slot_v6
# frozen probes (add --features encoder for the encoder diagnostic)
python -m eval.probes slot_v7 --n_train 300 --iters 2500
```

### A.2 MiniWorld Phase 3 (language)

```powershell
python -m train.phase3_qa --world slot_v7 --name qa_v0 --steps 3000                                   # stopped at 900 (plateau)
python -m train.phase3_qa --world slot_v7 --name qa_v1 --init_qa qa_v0 --world_lr 3e-5 --steps 2000   # stopped at 900
python -m train.phase3_qa --world qa_v1 --name qa_v2 --init_qa qa_v1 --world_lr 3e-5 --aux_inv 0.5 --steps 1500
python -m train.phase3_qa --world qa_v2 --name qa_v3 --init_qa qa_v2 --world_lr 2e-5 --aux_inv 0.5 --steps 1500
python -m tools.chat --qa qa_v2 --seed 7
```

### A.3 Town data

```powershell
# pre-generated towns: train 1000-2399, held-out 9000-9049 (and 9050-9099 reserved)
python -m tools.gen_town_data --seeds 1000:2400 --port 11035
python -m tools.gen_town_data --seeds 9000:9050 --port 11035
# streaming generator, run alongside a training job
python -m tools.gen_town_data --seeds 50000:1000000 --port 11036
```

### A.4 Town world model

```powershell
python -m train.phase1_world --data town --name town_v0 --init slot_v7 --kind slot --target pixels_full --horizons 1,4,16,32,64 --T 200 --steps 3000 --lr 2e-4 --aux_obj 0.5 --obj_scale 16 --eval_every 300 --n_eval 48
# town_v1: init from town_v0 step-600 checkpoint (ckpt_step600.pt), polar targets
python -m train.phase1_world --data town --name town_v1 --init town_v0 --kind slot --target pixels_full --horizons 1,4,16,32,64 --T 200 --steps 3000 --lr 2e-4 --aux_obj 1.0 --obj_polar --obj_scale 16 --eval_every 300 --n_eval 48
python -m train.phase1_world --data town --name town_v2 --init town_v1 --kind slot --target pixels_full --horizons 1,4,16,32,64 --T 500 --batch 6 --steps 2000 --lr 1e-4 --aux_obj 1.0 --obj_polar --obj_scale 16 --eval_every 250 --n_eval 24 --town_seeds 1000:1000000 --town_stream 800
python -m train.phase1_world --data town --name town_v3 --init town_v2 --kind slot --target pixels_full --horizons 1,4,16,32,64 --T 500 --batch 6 --steps 1500 --lr 1e-4 --aux_obj 1.0 --aux_pose 1.0 --obj_polar --obj_scale 16 --eval_every 250 --n_eval 24 --town_seeds 1000:1000000 --town_stream 800
```

### A.5 Town Q&A

```powershell
python -m train.phase3_qa --data town --world town_v1 --name tqa_v0 --init_qa qa_v3 --world_lr 2e-5 --aux_inv 0.5 --steps 1500
python -m train.phase3_qa --data town --world tqa_v0 --name tqa_v1 --init_qa tqa_v0 --world_lr 2e-5 --aux_inv 0.5 --steps 1200       # after SEEN_M=35 fix; world/LoRA/bridge = tqa_v0's step-600 checkpoint
python -m train.phase3_qa --data town --world tqa_v1 --name tqa_v2 --init_qa tqa_v1 --world_lr 2e-5 --aux_inv 0.5 --steps 1500 --town_seeds 1000:2400 --train_eval 24
python -m train.phase3_qa --data town --world tqa_v2/step600 --name tqa_v3 --init_qa tqa_v2/step600 --world_lr 2e-5 --aux_inv 0.5 --steps 1500 --town_seeds 2400:1000000 --town_stream 300 --train_eval 24
python -m train.phase3_qa --data town --world town_v2 --name tqa_v4 --init_qa tqa_v3/step600 --T 500 --eps_per_step 6 --world_lr 2e-5 --aux_inv 0.5 --world_aux 0.2 --steps 1200 --town_seeds 2400:1000000 --town_stream 300 --train_eval 16
python -m train.phase3_qa --data town --world town_v3 --name tqa_v5 --init_qa tqa_v4/step900 --T 500 --eps_per_step 6 --world_lr 2e-5 --aux_inv 0.5 --world_aux 0.2 --steps 900 --town_seeds 2400:1000000 --town_stream 300 --train_eval 16
python -m train.phase3_qa --data town --world tqa_v5 --name tqa_v6 --init_qa tqa_v5 --T 500 --eps_per_step 6 --world_lr 2e-5 --aux_inv 0.5 --world_aux 0.2 --steps 900 --town_seeds 2400:1000000 --town_stream 300 --train_eval 16 --para 0.5 --replay 1.0 --system town2
python -m tools.lang_check --qa tqa_v6 --n_eps 16
python -m tools.town_chat --qa tqa_v4/step900 --town 3
```

The streaming runs (`--town_stream`) need the streaming generator (A.3) running. Each eval snapshots bridge + LoRA + world into `runs/<run>/step<N>/`, which is what `tqa_v2/step600`-style names refer to.

### A.6 Navigation

```powershell
python -m tools.gen_nav_data --seeds 20000:22000          # expert episodes -> runs/nav_data/nav_<seed>.npz
python -m train.phase4_nav --name nav_v0 --world town_v3 --steps 3000
python -m train.phase4_nav --name nav_nomem --world town_v3 --steps 3000 --nomem
python -m train.phase4_nav --eval nav_v0 --n_towns 50 --port 11045 --seed_base 9100 --save_eps runs/dagger_r1
python -m train.phase4_nav --eval nav_nomem --n_towns 50 --port 11045 --seed_base 9100
```

### A.7 Demos

```powershell
python -m tools.demo_walk --qa tqa_v4/step900 --town 8 --pose_run town_v3 --label "best of 24 held-out towns"
```

---

## Appendix B: Hyperparameters and Data Specs

### B.1 World model

| Item | Value |
|---|---|
| Input | 64×64 RGB |
| Encoder | ViT, 8×8 patches → 64 tokens, d=256, depth 6 |
| Memory | 64 slots × 256, GRU-bounded, competitive cross-attn write, slot IDs |
| Predictor | 3-layer decoder, gated residual (gate init 0.1), horizons 1,4,16,32,64 + start view |
| Targets | `pixels_full` (64×64, per-patch 192 dims) |
| Params | ~10.5M |
| MiniWorld training | batch 16, 24 query steps per episode, lr 3e-4 (v7 fine-tune 2e-4), 200-step episodes |
| Town training | T=200 batch 16 (v0/v1), T=500 batch 6 (v2/v3); lr 2e-4 → 1e-4 |
| Landmark recall aux | queries + type/colour embeddings attend over memory; polar target (bearing unit vector + log distance); `obj_scale` 16 m; weight 1.0 |
| Self-pose aux | AttnProbe, 4 outputs (fwd/16, right/16, sin Δh, cos Δh) vs window start; smooth-L1; weight 1.0 |
| VRAM | 3.4 GB at batch 6 × 500 steps (per-step gradient checkpointing) |

### B.2 Language

| Item | Value |
|---|---|
| LLM | Qwen2.5-0.5B-Instruct, bf16, `use_kernels=False` |
| LoRA | r=16 on all attention and MLP projections (8.8M) |
| Bridge | LN → Linear(256,896) → GELU → Linear(896,896) + position emb (1.1M) |
| lr | LoRA 2e-4, bridge 5e-4, world 2e-5 (town) / 3e-5 (MiniWorld) |
| Batch | 8 episodes × 16 questions (T=200); 6 episodes (T=500) |
| Aux | inventory 0.5 (seen + first-seen time per landmark/combo); `world_aux` 0.2 (pixels + recall + pose) |
| Eval | 96 questions per episode, 48 held-out towns (T=200) or 24 (T=500) |
| Replay (tqa_v6) | 8 prompts/step, weight 1.0, targets from base model without adapter/memory, ≤ 64 tokens |

### B.3 Town data

| Item | Value |
|---|---|
| Training towns | seeds 1000–2399 (fixed), then streaming from 2400+ and 50000+ |
| Held-out towns | 9000–9099 (Q&A / world model), 9100–9149 (navigation); hard-excluded from all pools |
| Episode | 1000 steps, ~4 MB, ~7–9.5 s per town with one Godot instance |
| Streaming pool | 300 most recent towns (Q&A), 800 (world model) |
| Action | 0.5 m step or 15° turn |
| Nav data | 2000 towns (20000–21999), 300-step explore + up to 3 goals, 700-step budget/goal, DART noise 10% |

---

## Appendix C: Question Generator Spec

| Type | Example template | Answers | Split by |
|---|---|---|---|
| crossed | "Have we crossed the river?" | yes / no | time since last crossing |
| crossings | "How many times have we crossed the river?" | 0–10 | time since last crossing |
| seen | "Have we passed the {lm}?" | yes / no | time since landmark last seen |
| direction | "Which way is the {lm}?" | 8 egocentric directions / not seen | same |
| distance | "How far away is the {lm}?" | near (<15 m) / medium (<40 m) / far / not seen | same |
| side | "Is the {lm} on our side of the river?" | yes / no / not seen | same |
| order | "Which did we see first: the {a} or the {b}?" | first / second | same |
| bridge_order | "Did we see the {lm} before or after we first crossed the river?" | before / after | same |

Rules:

- A question at step t uses only steps ≤ t.
- **seen** = visible within **35 m** (`SEEN_M`). Landmarks only glimpsed from farther get no seen/direction questions.
- Single-landmark questions include negatives about unseen landmarks ("not seen" / "no").
- Answer down-sampling tables are chosen by window length: ≤ 300 steps `DROP_SHORT`, ≤ 700 none, else `DROP`.
- In half the 200-step windows the window is sampled to contain a crossing (`cross_frac 0.5`).
- `PARA_TRAIN` holds 4–6 extra phrasings per type for training; `tools/lang_check.PARA` holds disjoint eval phrasings.

---

## Appendix D: Metrics and Controls

- **k16 error:** mean pixel loss at horizon 16. Reported against *copy* (current frame) and *shuffled memory*.
- **Memory use:** relative increase in loss when memory is replaced by another episode's.
- **obj_dir8:** 8-way bearing accuracy of the recall head for a landmark/object, chance 12.5%, bucketed in view / out < 50 / out ≥ 50.
- **Pose probe:** detached attentive probe on memory; position error (m) and heading error (°), bucketed by time since window start (t < 50 / 50–150 / ≥ 150). Chance = always predict the training mean.
- **QA accuracy:** exact match after lowercasing and stripping. *Lenient* (MiniWorld) also accepts near-colour answers.
- **Shuffled memory:** memory tokens from another eval episode.
- **Majority:** most common answer per question type in the training stream.
- **Train-town eval:** the same eval on towns from the training pool (memorisation gap = train − held-out).
- **Navigation:** goal-1 success, two-step success (goals 1 and 2), per-goal success, success on goals hidden at instruction time; success = STOP within (node-to-landmark distance + 5 m).

---

## Appendix E: Operational Checklist

- Start `tools.thermal_guard` before any GPU job. Never run two GPU jobs at once.
- Launch long jobs detached and chain them with PID-waiting queue scripts.
- After stopping a generator, kill its Godot child too. Check for orphaned Godot windows regularly.
- Godot: windowed mode (headless does not render), fixed-size `SubViewport`, allow ~60 s for first import.
- Load Qwen with `use_kernels=False` on Windows, and call `llm.train()` after `from_pretrained` or gradient checkpointing is silently off.
- Snapshot checkpoints at every eval (`runs/<run>/step<N>/`); the best checkpoint is rarely the last.
- Use `PYTHONIOENCODING=utf-8` on Windows if logs print non-ASCII.

---

## Appendix F: File Map

| Path | What |
|---|---|
| `models/world.py` | encoder, SlotCore, predictor, baselines, WorldModel |
| `train/phase1_world.py` | world-model training, controls, recall / pose aux |
| `train/phase3_qa.py` | bridge + LoRA, inventory aux, world_aux, replay, QA eval with controls |
| `train/phase4_nav.py` | NavHead, behaviour cloning, closed-loop eval |
| `eval/probes.py` | frozen probes (pose / count / object location) |
| `env/world.py`, `env/planner.py` | procedural MiniWorld env, A* planner |
| `env/godot_client.py` | TCP client for the Godot town |
| `godot_town/` | Godot 4.6 project: town generator + server |
| `data/stream.py`, `data/qa.py` | MiniWorld explorer + Q&A |
| `data/town_stream.py`, `data/town_qa.py` | town explorer, visibility, windows, TownPool; town Q&A |
| `data/general_prompts.py` | replay prompts for language retention |
| `tools/gen_town_data.py`, `tools/gen_nav_data.py` | town and navigation data generation |
| `tools/lang_check.py` | paraphrase robustness + general English check |
| `tools/demo_walk.py`, `tools/town_chat.py`, `tools/chat.py` | demos |
| `tools/thermal_guard.py` | GPU thermal guard |
| `docs/JOURNAL.md` | the full chronological log every number here comes from |
