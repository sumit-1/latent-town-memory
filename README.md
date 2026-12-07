# latent-town-memory

**An embodied agent that walks through procedurally generated 3D towns, keeps a fixed-size learned memory of
what it has seen, and answers questions about its walk in English through a small LLM. Phase 4 (in progress)
uses the same memory to follow instructions like "go to the bakery".**

Everything runs on one 12 GB laptop GPU. Every number below is measured on towns the model never saw in
training.

<p align="center">
  <a href="demos/walk_town8_preview.mp4"><img src="demos/walk_town8.gif" alt="Agent walking a never-seen procedurally generated town; map with true path vs. the memory's own position estimate; questions answered from memory" width="100%"></a>
</p>

*Town #8 is procedurally generated, and this is the first time the AI has seen it. It was held out of all
training, and it is the best of 24 held-out towns on these questions; the median town gets 70%.*
- **Left:** what the agent sees (64×64 px).
- **Middle:** its true path (red) against where its memory thinks it is (blue).
- **Right:** questions answered from memory alone, checked against the truth.

Click the animation for the full video with the architecture and results slides.

| | |
|---|---|
| ![town](docs/figures/town3.png) | Example: a 500-step walk through held-out town 3. Ten of the 64×64 frames the agent saw, plus the town map with its path. The agent is then asked "Have we crossed the river?", "Which way is the bakery?", "Which did we see first: the tavern or the bakery?"… and answers from memory alone. **The language model never sees an image.** |

**Demo videos:** [`demos/walk_town8_preview.mp4`](demos/walk_town8_preview.mp4) shows the first-person view, the true
path against the memory's own position estimate, live answers checked against the truth, and TL;DR slides.

---

## How it works

```mermaid
flowchart LR
    F["64x64 frame<br/>+ last action"] -->|every step| W["World model<br/>slot memory: 64 x 256<br/>(fixed size, any walk length)"]
    W --> B["Bridge<br/>MLP: 64 memory slots<br/>-> 64 LLM tokens"]
    B --> Q["Qwen2.5-0.5B-Instruct<br/>+ LoRA"]
    T["question in English"] --> Q
    Q --> A["answer<br/>'back-right', 'yes', '2'"]
    W --> P["Predictor<br/>future frames k = 1..64"]
    W --> H["aux heads<br/>landmark recall, self-pose"]
    W --> N["Nav head (Phase 4)<br/>left / right / forward / stop"]
```

1. **World model (Phase 1)** ([`models/world.py`](models/world.py), [`train/phase1_world.py`](train/phase1_world.py)).
   A ViT patch encoder turns each frame into 64 tokens. A recurrent **slot memory** (64 slots × 256) writes
   them in every step:
   - slots talk through self-attention;
   - they compete to absorb the frame tokens (Slot-Attention-style softmax over slots);
   - each slot is updated by a GRU, so the state stays bounded.

   The memory is trained to predict future frames 1, 4, 16, 32 and 64 steps ahead given the planned actions,
   and to recall the starting view. Two small auxiliary heads ask the memory to also recall where landmarks
   are and where the agent itself is.
2. **Probes (Phase 2)** ([`eval/probes.py`](eval/probes.py)). Frozen read-outs check what the memory holds: own pose,
   landmark direction and distance. Each is compared with a no-memory model and with "memory from another
   walk".
3. **Language (Phase 3)** ([`train/phase3_qa.py`](train/phase3_qa.py), [`data/town_qa.py`](data/town_qa.py)). An MLP bridge maps the
   64 memory slots to 64 soft tokens placed in Qwen's prompt. The training data is 8 question types
   generated from the game state, each scored by how long ago the target was seen: in view / < 50 steps /
   ≥ 50 steps. Only the bridge and a LoRA adapter train, plus a gentle fine-tune of the world model with its
   own losses kept on.
4. **Objective following (Phase 4, in progress)** ([`train/phase4_nav.py`](train/phase4_nav.py), [`tools/gen_nav_data.py`](tools/gen_nav_data.py)).
   - The agent explores, then gets "go to the {landmark}" for landmarks seen earlier, usually now out of view.
   - A street-graph expert gives the demonstrations.
   - A navigation head on the memory learns them by behaviour cloning.
   - It is tested in closed loop in Godot against a no-memory policy.

### The world

The towns ([`godot_town/main.gd`](godot_town/main.gd), Godot 4.6) are 124 m × 124 m and procedurally generated
from a seed. Each has:
- a winding river 6 m wide with 2–4 bridges;
- a street grid;
- 55–65 buildings, 8 of them landmarks: church, tavern, bakery, blacksmith, town hall, mill, market, well;
- trees and lamps.

Python drives the game over a socket ([`env/godot_client.py`](env/godot_client.py)). Each step is 0.5 m forward or back, or a
15° turn, and returns a 128 px frame that is downsampled to 64 px. Seeds 9000–9099 are held out for
testing and never used in training. Training towns are generated alongside training, so the models can't
memorise town layouts. An earlier version with a fixed set of 400–1400 towns did memorise them.

---

## How this differs from JEPA

The project **started** as a JEPA. It is now best described as a *JEPA-inspired, action-conditioned, recurrent
slot-memory world model with pixel targets*.

| | JEPA (I-JEPA, V-JEPA) | This project |
|---|---|---|
| **What is predicted** | Embeddings of masked or future parts, made by an EMA "target encoder". The loss is in representation space; no pixels. | **Future pixels** (64×64, per patch) 1–64 steps ahead, plus a recall of the starting view. |
| **Context** | A window of visible patches or frames, re-encoded each time. | A **recurrent memory of fixed size** (64 slots). The past is compressed step by step and frames are discarded. Cost per step stays constant however long the walk. |
| **Actions** | Not used (V-JEPA 2-AC adds action conditioning for robot planning). | Every step writes the action taken, and the predictor gets the planned action sequence. |
| **Anti-collapse** | EMA target encoder + stop-gradient (other variants use variance/covariance regularisers). | Fixed pixel targets can't collapse. A bounded GRU state plus a slot-diversity floor keep the memory from collapsing. |
| **Extra supervision** | None (self-supervised). | Two small auxiliary heads use game state: landmark recall and the agent's own position and heading. **Not purely self-supervised.** |
| **Who reads the representation** | Linear or attentive probes, downstream heads. | An LLM (via a bridge), a navigation head, and frozen probes. |

**Why it moved away from latent targets.** These are the measured runs v0–v4 in
[`docs/JOURNAL.md`](docs/JOURNAL.md#v0v4-getting-the-memory-to-not-collapse).
- **v0** predicted the EMA-encoder latents of future frames, JEPA-style. The targets were dominated by each
  episode's overall appearance, and predicting the episode-mean latent beat any use of memory. All 64 slots
  collapsed to one vector.
- **Centring the targets (v1), variance regularisation (v3) and pixel targets (v4)** didn't fix it alone.
  The real bug was an unbounded recurrent state: its norm grew from 15 to 1277 in 60 steps.
- **v5** bounded the state with a GRU. Fixed pixel targets plus a "copy the current frame" residual then gave
  a stable signal, and that is the design kept.
- **Lesson:** pixel prediction alone stores the gist of the scene but not small far-away objects, or even
  the agent's own position. Small targeted auxiliary losses fixed that (see results).

---

## Results (held-out towns)

**Memory: where am I?** This is a frozen read-out of the agent's own position and heading from memory, late in a
500-step walk (t ≥ 150).

| world model | heading error | position error |
|---|---|---|
| `town_v2` (frames + landmark recall) | 69° | 39.6 m |
| `town_v3` (+ self-pose loss) | **9.5°** | **9.5 m** |

Frame prediction was unchanged (k = 16 loss 0.127 against 0.292 for copying the current frame).
Landmark direction from memory (8-way, chance 12.5%): about 50–56%. Figure: [`docs/figures/town_v3_progress.png`](docs/figures/town_v3_progress.png).

**Questions about the walk** (`tqa_v4` final, 48 held-out towns, exact-match accuracy):

| | target in view | last seen < 50 steps ago | last seen ≥ 50 steps ago |
|---|---|---|---|
| **model** | **.66** | **.74** | **.68** |
| memory swapped with another walk's | .31 | .40 | .45 |
| most common answer per type | .61 | .55 | .40 |
| same model on *training* towns | .64 | .71 | .63 |

- Per type:
  - "Which way is the X?" (8-way, chance 12.5%): **.47 / .54 / .62**, against **.10 / .06 / .25** with swapped
    memory. This is the clearest evidence the answers come from memory.
  - "Have we passed the X?" .75 / .82 / .80.
  - "Have we crossed the river?" 1.00 / .92 / .75.
- Training towns score no better than unseen ones, so the model isn't memorising towns. That was a real
  problem earlier, fixed by streaming fresh towns.
- **Language robustness** ([`tools/lang_check.py`](tools/lang_check.py)):
  - New phrasings never seen in training: .68 against .71 for the training templates.
  - The LoRA adapter, though, **narrowed general chat**: "What is the capital of France?" → "right".
  - The fix (`tqa_v6`: paraphrase training, self-distillation replay of the base model's own answers, a
    prompt that separates walk questions from general ones) is in progress.

**Navigation** (Phase 4): the expert reaches 143/143 goals in 50 towns. Learned-policy results are pending.

The full history, including every run, control, failure and decision, is in **[`docs/JOURNAL.md`](docs/JOURNAL.md)**.
The original plan is in [`docs/PLAN.md`](docs/PLAN.md). An earlier MiniWorld phase (rooms and coloured objects) is
documented in the journal and [`docs/miniworld_phase1_report.md`](docs/miniworld_phase1_report.md).

---

## Repository layout

```
models/world.py         patch encoder, slot memory (SlotCore), no-memory / full-context baselines, predictor
train/phase1_world.py   world model training (+ landmark-recall and self-pose aux heads), probes, controls
train/phase3_qa.py      memory -> bridge -> Qwen QA training, controls, paraphrase + replay options
train/phase4_nav.py     navigation head: behaviour cloning, closed-loop eval in Godot
data/town_stream.py     town episodes: explorer policy, 2.5D landmark visibility, streaming pool
data/town_qa.py         question generator (8 types, visibility-split, answer balancing, paraphrases)
data/general_prompts.py general prompts for language replay
env/godot_client.py     socket client for the Godot frame server        godot_town/  the Godot project
tools/                  data generation, chat demo, demo videos, language check, thermal guard, plots
eval/probes.py          frozen probes
docs/                   JOURNAL (full lab notebook), PLAN, figures       demos/  videos
```

## Setup

- **Python 3.12** with a CUDA build of PyTorch, then `pip install -r requirements.txt`.
- **Godot 4.6**. Set `GODOT_BIN` to its executable. Python starts it headless-ish (128 px window) on a local port.
- Qwen2.5-0.5B-Instruct downloads from Hugging Face on first use.

**Laptop tip:** `python -m tools.thermal_guard` watches the GPU temperature. The data generators back off when it
runs hot. Run one GPU job at a time.

## Reproduce (main recipe)

```bash
# town episodes (train seeds 1000+, held-out 9000-9099); keep one generator running during training
python -m tools.gen_town_data --seeds 1000:3000 --port 11030

# Phase 1: world model (chain: MiniWorld slot_v7 -> town_v0 -> v1 -> v2 -> v3, see JOURNAL for every config)
python -m train.phase1_world --data town --name town_v3 --init town_v2 --kind slot --target pixels_full \
  --horizons 1,4,16,32,64 --T 500 --batch 6 --steps 1500 --lr 1e-4 --aux_obj 1.0 --aux_pose 1.0 \
  --obj_polar --obj_scale 16 --eval_every 250 --n_eval 24 --town_seeds 1000:1000000 --town_stream 800

# Phase 3: language (streams fresh towns; --world_aux keeps the world model's own losses on)
python -m train.phase3_qa --data town --world town_v3 --name tqa_v5 --init_qa tqa_v4 --T 500 \
  --eps_per_step 6 --world_lr 2e-5 --aux_inv 0.5 --world_aux 0.2 --steps 900 \
  --town_seeds 2400:1000000 --town_stream 300 --train_eval 16
#   + language fix: --para 0.5 --replay 1.0 --system town2

# Phase 4: navigation
python -m tools.gen_nav_data --seeds 20000:22000 --port 11040
python -m train.phase4_nav --name nav_v0 --world town_v3 --steps 3000
python -m train.phase4_nav --eval nav_v0 --n_towns 50          # closed loop on held-out towns
```

## Demos

```bash
python -m tools.town_chat --qa tqa_v4 --town 3                      # talk to the agent about a held-out walk
python -m tools.demo_walk --qa tqa_v4 --world town_v3 --town 8      # video: view | map + memory's pose | Q&A | slides
python -m tools.lang_check --qa tqa_v4                              # paraphrase robustness + general English
```

Checkpoints and data (about 50 GB) are not in this repository.

## References

- [Balestriero & LeCun, *Counterfactual World Models: JEPAs That Reason About "What If"*, arXiv:2611.24778](https://arxiv.org/abs/2611.24778). **Borrowed:** the evaluation protocol: report every result next to a copy baseline and a shuffled control (here, shuffled memory). Its residual-reuse counterfactual method is not used.
- [Ren, Wang, Hoang, Kuang & LeCun, *The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, arXiv:2611.35007](https://arxiv.org/abs/2611.35007). **Borrowed:** the gated residual predictor (current state + gate × change, gate init 0.1), used in every model since v2; the sliced variance floor (SVReg), tried in v3 and dropped. The slowness term is not used.

Also builds on I-JEPA / V-JEPA (starting point), Slot Attention (competitive slot write), LoRA, LLaVA / BLIP-2-style staged training, and DART / DAgger (navigation).

## Status

- **Done:** world model with working memory; probes; language QA on held-out towns; self-pose fix.
- **In progress:** language fix (`tqa_v6`), navigation (`nav_v0` plus the no-memory control), final demo videos.
- **Known limits:**
  - counting beyond one river crossing;
  - landmarks seen only from far away;
  - direction answers (~.5–.6) lag behind what the memory itself encodes;
  - general chat with the adapter on (being fixed).
