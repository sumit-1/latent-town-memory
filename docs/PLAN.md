# 3D Attempt: Latent World Memory for an Embodied LLM

## 1. Idea

An LLM agent that follows objectives inside a 3D game using only a stream of first-person frames plus its own actions.

- **No explicit 3D input.** No depth maps, poses or point clouds are fed in. The model builds its own 3D understanding in latent space.
- **No harness or RAG doing the work.** Memory is part of the architecture, not an external store.
- **Foveated memory.** What's in view or recently seen is sharp. What's old or out of view is compressed (blurry) but not gone.
- **Bounded memory.** Memory cost is constant per step, so the KV cache doesn't grow with episode length.
- **3D has to emerge.** The training objectives force 3D understanding and memory, because predicting the stream well is impossible without them.

### Target capabilities (test run)

| Capability | Example question / task |
|---|---|
| Identify artifacts | "What objects are in this room?" "What colour was the key?" |
| Direction | "Where is the red ball relative to you?" → behind-left |
| Counting | "How many boxes have you seen so far?" (some out of view) |
| Object permanence | "Is the ball still behind the pillar?" |
| Objective following | "Pick up the blue key, then go back to the start." |

The hard cases, and the real test, are questions about things **out of view or seen long ago**.

---

## 2. Architecture (v0, small)

```
frame_t (64x64 RGB) ──► Patch encoder (small ViT, 8x8 patches → 64 tokens)
action_{t-1}        ──► Action embedding
                              │
                              ▼
          ┌──────── Memory core (recurrent, fixed size) ────────┐
          │ K = 64 latent slots                                  │
          │ WRITE: slots cross-attend to frame + action tokens   │
          │        gated update (GRU-style) → frame discarded    │
          │ SELF:  1-2 self-attention layers among slots         │
          └──────────────────────────────────────────────────────┘
                              │ slots_t
          ┌───────────────────┼─────────────────────┐
          ▼                   ▼                     ▼
   World-model head      Policy head          Language bridge
   (predict next latent) (next action)        (slots → LLM prefix)
```

### Key choices

- **No RoPE or temporal position on vision.** Time is carried by recurrence. Inside a frame, only a learned 2D patch embedding is used.
- **Fixed K slots.** Memory is O(K) whatever the episode length. Blur emerges because K slots can't hold everything at full detail: the model has to learn what to compress.
- **Optional v1, explicit blur.** Later, add slot merge/split driven by gate activity. Not needed for the first test.
- **LLM.** A small open model (~0.5B, e.g. Qwen2.5-0.5B / SmolLM2-class), frozen with LoRA. Slots are projected into K prefix tokens. The LLM never sees raw frames.

### Baselines (essential, or results mean nothing)

1. **No memory.** Current frame only. This sets the floor.
2. **Full context.** A transformer over all past frame tokens, with the KV cache growing. This is the upper bound for accuracy, and it shows the memory cost being avoided.
3. **Slot memory (ours).** Goal: close to (2) in accuracy at the cost of (1).

---

## 3. Environment and data

### Option A: MiniWorld (recommended for v0)

- Lightweight, gym-compatible, pure Python first-person 3D, with procedural rooms and objects (boxes, balls, keys) and colours.
- Fast enough to generate data on the fly. No asset work needed.

### Option B: custom engine (v1)

- Godot or my own engine, run headless and exporting `(frame, action, engine_state)` streams.
- Move here once v0 shows signal and I want richer scenes.

### Generator spec

- Procedural layouts: 1–4 connected rooms and 3–10 objects, with random colours, textures, lighting and FOV jitter.
- Agent movement: a random-exploration policy plus an oracle planner (A*) for goal-directed episodes.
- Episode length: 200 steps in v0, extending to 1000+ later.
- Logged per step: frame, action, **and engine state (pose, object positions, visibility)**. Engine state is used **only** for generating questions and for evaluation probes, never as a training input or a direct target for the world model.
- Generate on the fly with worker processes plus a replay buffer, rather than storing raw frames on disk. (10M frames at 64x64x3 is ~120 GB.)

---

## 4. Training phases

### Phase 1: World model (self-supervised, vision only)

The data is exploration streams. Losses:

| Loss | What it forces |
|---|---|
| **Action-conditioned next-latent prediction** (JEPA-style, EMA target encoder) | Ego-motion and local 3D |
| **Revisit prediction:** on returning to a place seen N steps ago, predict its latent *before* seeing it | Long-term spatial memory |
| **Occlusion / permanence:** predict re-emerging objects | Object permanence |
| **Return-to-start:** after a random walk, predict the view at the start pose | Path integration, a consistent map |

Curriculum for N (the revisit gap): 10 → 50 → 200 → episode length.

### Phase 2: Probe (no training of the model)

Freeze the model. Train linear probes from the slots to:

- agent pose (x, z, heading)
- object positions and the count seen so far

**This is the "did 3D emerge?" check.** If probes can't decode pose and positions, stop and fix Phase 1 before touching language.

### Phase 3: Language grounding

- Generate templated Q&A from engine state, then paraphrase it with an LLM for variety.
- Question types: identify / direction / count / permanence / "what did you see before X".
- Split every question by **visibility: in view / out of view < 50 steps / out of view > 50 steps.**
- Train only the projector plus LoRA, with the world model frozen at first and unfrozen later at a low learning rate.

### Phase 4: Objective following

- Behaviour cloning from oracle trajectories with text instructions ("go to the blue key").
- Multi-step objectives: "get key → open door → return to start".
- Optional: an RL fine-tune (PPO) on success reward.

---

## 5. Evaluation

| Metric | Target for "it works" |
|---|---|
| Pose probe error | Clearly better than the no-memory baseline |
| QA accuracy, out of view > 50 steps | ≥ 70% of the full-context baseline |
| Counting accuracy (including out of view) | Beats no-memory by a wide margin |
| Direction accuracy (8-way) | > 60% for out-of-view objects |
| Objective success rate | > 50% on 2-step objectives in unseen layouts |
| Memory per step | Constant (verify flat VRAM over 1000 steps) |

All evaluation runs on **held-out layouts and colour/object combinations**, so nothing is memorised from the generator.

---

## 6. Test-run plan (first milestones)

| # | Milestone | Done when |
|---|---|---|
| M0 | Env + generator | MiniWorld streams with logged engine state; Q&A generator produces all 5 question types |
| M1 | Baselines train | No-memory and full-context world models run end to end |
| M2 | Slot memory trains | Losses fall; VRAM flat over long episodes |
| M3 | Probe check | Pose and object positions decodable from slots beyond baseline |
| M4 | Language QA | Accuracy table by question type × visibility split |
| M5 | Objective following | Success rate on 1- and 2-step objectives |

**Kill / pivot criteria:** if M3 fails after trying a stronger revisit loss and a longer curriculum, the slot design isn't learning a map. Next options: a Titans/TTT-style weight memory, or an SSM backbone.

---

## 7. Compute assumption

Sized for a single consumer GPU (~24 GB). Encoder plus memory core is about 20–50M params; the LLM is ~0.5B with LoRA. Phase 1 is the expensive part and should be hours to a few days, not weeks, at 64x64. If VRAM is tight, drop to K = 32 slots and 48x48 frames.

---

## 8. Risks

- **Pixel shortcuts.** The model predicts the next frame by shifting patches, with no 3D. Mitigation: long-gap revisit and return-to-start losses.
- **Slot collapse.** All slots end up encoding the current frame. Mitigation: revisit loss, and a diversity regulariser on slots.
- **Generator overfitting.** Mitigation: heavy randomisation and held-out layouts.
- **Language shortcutting.** The LLM answers from priors ("probably 3 boxes"). Mitigation: balanced answer distributions, and a no-memory baseline for comparison.
- **Sim-to-real gap.** Out of scope for the test run. Later: real egocentric video with the same objectives minus actions.

---

## 9. Proposed folder layout

```
3d attempt/
├── PLAN.md
├── env/          # MiniWorld wrappers, procedural layouts, oracle planner
├── data/         # stream generator, Q&A generator, replay buffer
├── models/       # encoder, slot memory core, heads, LLM bridge
├── train/        # phase1_world.py, phase3_qa.py, phase4_policy.py
├── eval/         # probes, QA eval by split, objective success
└── runs/         # logs, checkpoints (gitignored)
```
