# Project journal: latent world memory for an embodied LLM

A running record of what was built, tried, measured and decided. It is written for the later
writeup: every number below comes from the run logs in `runs/` (metrics.jsonl / probes.jsonl)
unless marked *approx.*. The original design is in `PLAN.md`.

Last updated: 2026-12-06 (qa_v2 at step 1200; qa_v3 queued).

---

## 1. Goal

An agent that sees only first-person frames and its own actions, builds its own memory of a 3D
world in latent space (no depth, poses or maps fed in), and can then be asked questions about
that world in language. That includes things that are out of view or were seen long ago. Later
it should also follow instructions ("go to the blue key"), and then run in richer games (ViZDoom,
then the user's own Godot world). The long-term demo: the user and the model are dropped into a
game together and talk about what is in it.

Design principles (from PLAN.md):
- **Memory is architectural.** It is a fixed set of 64 recurrent slots, not RAG or a growing
  context, so memory cost per step is constant.
- **3D understanding has to emerge** from the training objective. Engine state (true positions)
  is used only for evaluation probes and, where stated explicitly, as auxiliary supervision.
- **Out-of-view and long-ago questions are the real test.** Every metric is split by visibility:
  *in view*, *out of view < 50 steps*, and *out of view ≥ 50 steps*.
- **Everything is evaluated on held-out layouts** and on held-out colour/type combinations
  (purple ball, green key, yellow box are never shown in training).

---

## 2. Hardware and setup

| Item | Value |
|---|---|
| GPU | RTX 5070 Ti Laptop, 12 GB VRAM (sm_120). It overheats and can shut the system down, so a thermal guard is required |
| CPU / RAM | Core Ultra 9 275HX (24 cores), 64 GB |
| Software | Python 3.12 venv (uv), torch 2.14.1+cu130, MiniWorld 2.1.0, transformers + peft, matplotlib |
| LLM | Qwen2.5-0.5B-Instruct (local HF cache) |
| Also available | Godot 4.6 (its headless mode does not render, so it is not usable for training yet) |

Operating rules that came out of incidents:
- **One GPU job at a time.** Two concurrent training runs overflowed VRAM into shared memory,
  at 93 s/step.
- **Thermal guard** (`tools/thermal_guard.py`): pauses training at ≥ 85 °C, resumes at ≤ 72 °C,
  kills at ≥ 92 °C, and logs to `runs/thermal.log`. Training ran at 73–81 °C peak throughout,
  with no pauses.
- **Launch training detached** with PowerShell `Start-Process`, since background shells die with
  the session. Never redirect with `1>` in PowerShell, which writes UTF-16 logs.
- **Kill the whole process tree** when stopping a run by hand. Orphaned data workers otherwise
  block the job queue.
- **Gradient checkpointing per step** (the encoder included) makes full BPTT over 1000 steps fit
  in 3.4 GB.

---

## 3. Environment and data

- **World** (`env/world.py`): a procedural MiniWorld environment. It has 1–4 rooms on a 2×2
  grid, connected by doors 1.8–2.6 m wide, with random textures and domain randomisation. Each
  world holds 3–10 objects (box / ball / key × 6 colours), with the count capped by floor area.
  Observations are 64×64 RGB. Actions are turn left/right (up to about 20°), forward/back (up to
  about 0.17 m), plus others; step sizes are randomised per episode.
- **No rote memorisation is possible:** every episode is a freshly generated layout.
- **Exploration policy** (`data/stream.py`, `env/planner.py`): an oracle A* planner plus an
  Explorer with mixed modes (navigate 50 %, go-to-object 20 %, spin, wander, return-to-start).
  It has stuck detection and reachable-only goals.
- **Episodes** are 200 steps. They are streamed by a multi-process `StreamPool` into a replay
  buffer.
- **Q&A** (`data/qa.py`): templated questions from engine state, of six types (identify / exists
  / direction / count / same_room / order). Each has three phrasings and a visibility split.
  From 2026-12-06, "not seen" negatives were added for direction / same_room questions.
- **Eval set:** 48 fixed held-out episodes (`runs/eval_cache_T200_n48.npz`).
- **Probe training set:** 300 fixed train-split episodes (`runs/probe_train_cache_n300.npz`).

---

## 4. Model

About 10.5 M trainable parameters for the world model:

```
frame (64x64) -> PatchEncoder (ViT, 8x8 patches -> 64 tokens, d=256, depth 6)
              -> SlotCore: 64 memory slots, recurrent, BOUNDED state
                   h  = SelfAttn(LN(s) + slot_id)              (slots talk, read-only)
                   ctx= LN(cat[tokens, action]) + position emb (position-aware write)
                   u  = CrossAttn(LN(h), ctx) + mix(h)
                   s' = GRU(u, s)                               (bounded state)
              -> Predictor (3-layer decoder): queries = current-frame tokens + horizon emb,
                   attends to memory + planned actions a_t..a_{t+k-1}
                   pred = copy(current frame) + gate * delta    (gated residual, gate init 0.1)
```

- **Training objective (Phase 1):** action-conditioned multi-horizon prediction of future frames
  (k = 1, 4, 16, 32, 64), plus "recall the start view", plus a slot-diversity hinge.
- **Baselines:** `nomem`, where memory = the current frame tokens only, and `full`, a
  full-context core.
- **Language bridge (Phase 3):** the 64 memory tokens (256-d) go through an MLP projector to
  Qwen's 896-d embeddings and are placed inside the user turn. Qwen gets LoRA r=16 on all
  attention and MLP projections. That is 8.8 M LoRA + 1.1 M bridge parameters to train.

---

## 5. Evaluation protocol

Following the counterfactual-world-model protocol of Balestriero & LeCun, the model is never
judged on raw loss. It is judged against controls:

- **copy:** predict "the future frame equals the current frame". Reported as % better than copy.
- **shuffled memory:** the same model, given memory from a different episode. "Memory use" is
  how much worse it gets.
- **fresh memory:** the model with no history.
- **Frozen probes** (`eval/probes.py`): small attentive probes trained on frozen memory from 300
  train episodes, then tested on the 48 held-out episodes. They read out:
  - pose: position relative to start, and heading change,
  - number of objects seen,
  - each seen object's current egocentric position. This is bucketed by visibility, and reported
    as direction accuracy over 8 directions (chance 12.5 %) plus error in metres.
  Chance for the regression probes = always predicting the training-set mean.
- **QA eval (Phase 3):** exact-match accuracy per question type × visibility split, against
  (a) the same model with shuffled memory and (b) the majority answer per question type.

---

## 6. Chronological log: Phase 1 (world model)

### v0–v4: getting the memory to not collapse

| Version | Change | What happened |
|---|---|---|
| v0 | JEPA: predict EMA-latent tokens of future frames | Targets were dominated by episode appearance (textures). Predicting the episode mean beat copying at k=16, and copying gave about 0.010 loss at k=1. All 64 slots collapsed to one vector, with spread about 0.002–0.008 even with per-slot IDs. |
| v1 | Centred latent targets | Did not help; the model sat at the "predict zero" baseline. |
| v2 | Competitive slot write (softmax over slots, Slot-Attention style) + gated residual predictor (copy + 0.1·delta, from Ren et al.'s content–geometry tradeoff) | Memory use became non-zero (+4 % at step 450), then features drifted toward temporal invariance and spatial uniformity. |
| v3 | SVReg (sliced variance floor) on encoder features | The online encoder diverged from its EMA target, which broke the copy path (−4 % vs copy). |
| v4 | Switch to fixed **pixel targets** (16×16 future frames), copy path = current pixels | Still collapsed (spread 0.000). |

**Root cause, found at v4:** the self-attention residual fed back into the recurrent state, so
the state norm grew without bound (|s| went from 15 to 1277 over 60 steps) and swamped every
write. The fix in v5 was a bounded GRU state, with self-attention feeding only the GRU input,
plus position-aware writes.
*Lesson:* check |s| and slot spread over time whenever the recurrence changes. Each silent
failure here cost a multi-hour run.

### v5: first working memory (16×16 pixel targets, horizons 1–16)

| (eval, 2400 steps) | slot_v5 | nomem_v5 |
|---|---|---|
| k=16 error vs copy | 53.3 % better | 50.4 % better |
| start-view recall loss | **0.063** | 0.184 (3× worse) |
| memory spread | 0.19 | (n/a) |

Fresh-memory control: history cut k16 error from 0.108 to 0.091 (16 %, *approx.*).

Frozen probes (held-out):

| Probe | slot_v5 | nomem_v5 | chance |
|---|---|---|---|
| Heading error t<50 | **67°** | 84° | 85° |
| Position error t<50 | 1.89 m | 2.44 m | 1.47 m |
| Object direction, in view | 26 % | **46 %** | 12.5 % |
| Object direction, out of view ≥ 50 | 11 % | 16 % | 12.5 % |

This was the first geometric signal: heading is integrated from actions. Position and
out-of-view objects stayed at chance.
*Diagnosis:* at 16×16 an object is about 1 pixel, so the loss ignores it.

### v6: full-resolution targets, horizons up to 64

Change: `--target pixels_full` (64×64 targets) and horizons 1, 4, 16, 32, 64. Final at 2400
steps: 44.5 % better than copy at k=16, memory use 29.6 %, spread 0.35. No collapse at any
point.

| Probe (held-out) | slot_v6 memory | slot_v6 **encoder** (current frame) | chance |
|---|---|---|---|
| Heading error t<50 | **60°** | 81° | 85° |
| Position error t<50 | 1.80 m | 2.58 m | 1.47 m |
| Object direction, in view | 27 % | **42 %** | 12.5 % |
| Object direction, out of view ≥ 50 | 14 % | 14 % | 12.5 % |

**Key diagnostic.** I ran the same probe on the encoder's tokens for the current frame. The
encoder localises visible objects (42 %), but the memory throws that away (27 %). So the probe
works and the encoder sees objects, but full-frame pixel loss never rewards *keeping* small
objects in memory.
I also checked that the predictor already receives the planned actions, so missing action
conditioning was ruled out.
Also noted: probes trained on 300 episodes overfit. Pose read from encoder features (which carry
no pose) came out *worse* than chance.

`nomem_v6` was cancelled. It could not answer the open question, and v5 had already shown the
no-memory baseline is at chance on pose.

### v7: object-recall auxiliary loss (the breakthrough)

Change: fine-tune from v6 with an auxiliary head (`--aux_obj 0.5`). Queried with (type, colour),
the head must output that object's *current* egocentric position, for up to 4 previously seen
objects per query step. Engine positions are used here as supervision.
**Agent pose was deliberately left unsupervised**, so the pose probe stays an emergence test.
1500 steps at lr 2e-4.

In-training object recall error (held-out):

| Step | in view | out < 50 | out ≥ 50 |
|---|---|---|---|
| untrained head | 3.85 m | 3.81 m | 6.51 m |
| 450 | 2.58 | 3.61 | 5.91 |
| 900 | 2.16 | 2.59 | 4.64 |
| 1500 | **1.94** | **2.39** | **4.08** |

Pixel prediction also improved, to 47.5 % better than copy, with memory use 31.9 % and spread
0.48. So the auxiliary task helped prediction rather than competing with it.

Frozen probes, v5 → v6 → v7 (held-out layouts; chart in `runs/probe_compare.png`):

| Probe | v5 | v6 | **v7** | chance |
|---|---|---|---|---|
| Heading error t<50 | 67° | 60° | **36°** | 85° |
| Own position error t<50 (never supervised) | 1.89 m | 1.80 m | **1.24 m** | 1.47 m |
| Objects-seen count error t<50 | 1.57 | 1.57 | **1.26** | 2.25 |
| Object direction, in view | 26 % | 27 % | **56 %** | 12.5 % |
| Object direction, out of view < 50 | 12 % | 13 % | **42 %** | 12.5 % |
| Object direction, out of view ≥ 50 | 11 % | 14 % | **39 %** | 12.5 % |

- **Position beats chance for the first time, without being supervised.** Tracking where objects
  are relative to yourself forces tracking your own motion.
- **Compositional generalisation.** Object recall on held-out colour/type combos matches seen
  combos. In view / out < 50 / out ≥ 50: held-out 1.95 / 2.40 / 4.50 m, seen 2.17 / 2.48 /
  4.19 m.
- **Still weak:** late-episode position (t ≥ 150) is worse than chance (3.87 m vs 3.37 m).
  Path-integration drift is not corrected; there is no loop closure.
- **Caveat for the writeup:** object positions are now supervised, so object-probe gains are
  partly expected. The evidence that this is not overfitting is that they hold on held-out
  layouts and combos, and that the unsupervised pose and heading improved too.

---

## 7. Chronological log: Phase 3 (language grounding)

Setup: `train/phase3_qa.py`. Each step uses 8 episodes × 16 questions. The loss is cross-entropy
on the answer tokens only. Evaluation uses held-out episodes, with shuffled-memory and
majority-answer controls.

Engineering fixes along the way:
- Computing full-vocabulary logits over every position needed 10 GB, so the LM head is now
  applied only at answer positions.
- This `transformers` version auto-loads hub kernels that need Triton, which is unavailable on
  Windows, so models load with `use_kernels=False`.
- `from_pretrained` returns eval mode, which silently disabled gradient checkpointing and used
  32 GB, spilling to system RAM. Fixed with `llm.train()`; it now uses 4.4 GB.

Overall accuracy by split (in view / out < 50 / out ≥ 50):

| Run | Change | Step | Model | Shuffled memory | Majority |
|---|---|---|---|---|---|
| qa_v0 | frozen slot_v7 memory; only bridge + LoRA train | 900 | .44/.46/.45 | .32/.34/.38 | .58/.40/.28 |
| qa_v1 | + unfreeze world model at lr 3e-5 (init from qa_v0) | 900 | .50/.44/.43 | .31/.32/.37 | .57/.36/.29 |
| qa_v2 | + inventory aux loss (init from qa_v1) | 1200 | **.59/.52/.48** | .28/.31/.39 | .46/.38/.36 |

(qa_v0 / qa_v1 used 24 eval questions per episode, qa_v2 used 96, so cell-level noise differs.
The majority row shifts in qa_v2 because majority answers are recomputed from that run's
training stream.)

By question type, model / shuffled. Of these, direction is the most important.

| Question | qa_v0 @900: out<50 · out≥50 | qa_v1 @900: out<50 · out≥50 | qa_v2 @1200: in · out<50 · out≥50 |
|---|---|---|---|
| direction | .25/.12* · .28/.12* | .40/.10 · .39/.13 | .63/.12 · .50/.09 · **.48/.13** |
| same_room | .78/.60* · .68/.35* | .67/.56 · .78/.64 | .76/.46 · .74/.49 · .78/.49 |
| exists | .50/.50* · .76/.76* (memory unused) | .49/.38 · .48/.42 | .72/.29 · .66/.47 · .65/.52 |
| identify | .14/.04* · .24/.19* | .24/.07 · .22/.18 | .28/.06 · .32/.03 · .29/.16 |
| count | ≈ shuffled | ≈ shuffled | ≈ shuffled (.16/.23 at ≥ 50) |
| order | ≈ shuffled | ≈ shuffled | ≈ shuffled (.48/.52 at ≥ 50) |

\* qa_v0 per-type numbers are from step 600.

What each step taught:
- **qa_v0 (frozen memory):** a plateau at about 0.45. Only direction and same_room used memory.
  Exists and order scored the same with real and shuffled memory, so the LLM answered them from
  the question alone. The frozen memory simply did not contain "which objects have I seen,
  when". The phase-1 aux loss only ever asked "where is the object you saw?". Stopped early at
  step 900 on the plateau.
- **qa_v1 (unfreeze the world model):** direction for objects out of view ≥ 50 steps rose from
  .28 to .39 within 300 steps. Frozen probes after fine-tuning show **the geometry is
  preserved**: heading 38°, position t<50 1.15 m, count 1.08, object direction 54/41/38 %. Two
  of those improved slightly over v7. Stopped early at step 900 on the plateau.
- **qa_v2 (inventory aux loss):** a head on memory predicts, for all 18 type × colour combos,
  "seen yet?" and "first-seen time". Combo queries are built as type embedding + colour
  embedding, so held-out combos stay compositional. Until about step 300 its loss stayed near
  the base rate, i.e. no signal. From step 600, exists clearly uses memory, and identify follows
  at step 900. Direction out of view ≥ 50 reached **.48 vs .13 shuffled**.
- **Still open:** *count* and *order* do not use memory yet. Order answers are constant (exactly
  .50); count is at the shuffled level.

**qa_v2 final (step 1500)**, model / shuffled:

Overall (in view / out < 50 / out ≥ 50): model .60 / .53 / .47, shuffled .29 / .32 / .37,
majority .46 / .38 / .36.

| Question | in view | out < 50 | out ≥ 50 |
|---|---|---|---|
| direction | .67/.13 | .51/.09 | .44/.12 |
| same_room | .75/.47 | .77/.51 | .75/.45 |
| exists | .73/.30 | .66/.47 | .64/.50 |
| identify | .30/.06 | .31/.08 | .29/.04 |
| count | .41/.39 | .31/.28 | .15/.22 |
| order | n=2 | .50/.46 | .50/.53 |

Four of six question types use memory in every visibility split; count and order do not.

Frozen probes after qa_v2 (held-out layouts). Geometry is preserved, and own position improved
further:

| Probe | slot_v7 | qa_v1 | qa_v2 | chance |
|---|---|---|---|---|
| Heading error t<50 | 36° | 38° | 37° | 85° |
| Own position error t<50 | 1.24 m | 1.15 m | **0.96 m** | 1.47 m |
| Count error t<50 | 1.26 | 1.08 | 1.29 | 2.25 |
| Object direction, in view / out < 50 / out ≥ 50 | 56/42/39 % | 54/41/38 % | 55/40/38 % | 12.5 % |

**qa_v3 at step 300** (init qa_v2, with "not seen" negatives and near-colour labels).

Overall, strict / lenient / shuffled:

| Split | strict | lenient | shuffled |
|---|---|---|---|
| in view | .56 | .57 | .31 |
| out < 50 | .50 | .51 | .30 |
| out ≥ 50 | .42 | .43 | .34 |

The dip compared with qa_v2 comes mostly from the new negatives. About 20 % of direction /
same_room questions now ask about unseen objects, and most land in the out ≥ 50 split.
Strict and lenient are nearly identical, because blue/purple confusions are rare.

Scored separately with `tools/neg_check.py` (direction / same_room only):

| Kind | direction | same_room |
|---|---|---|
| ordinary | .41 (n=817) | .63 (n=733) |
| "not seen" (correctly refuses) | .40 (n=205) | .31 (n=230) |
| near-colour substitution | .33 (n=12) | .40 (n=10) |

- **"Not seen":** before qa_v3 the model never said "not seen" (it always made up a direction).
  It now correctly refuses 31–40 % of the time.
- **Cost:** 14.8 % false "not seen" on ordinary questions, so the refusal is not yet calibrated.
- The near-colour sets are too small to judge.

**qa_v3 at step 600.**

Overall, strict / shuffled:

| Split | strict | shuffled |
|---|---|---|
| in view | .53 | .27 |
| out < 50 | .50 | .30 |
| out ≥ 50 | .42 | .35 |

`neg_check`:

| Kind | direction | same_room |
|---|---|---|
| "not seen", correctly refused | .49 (was .40) | .41 (was .31) |
| ordinary | .41 (flat) | .64 (flat) |

False "not seen" on ordinary questions is 15.3%, flat. Refusal is improving without hurting
ordinary answers, but it is still not calibrated.

**qa_v3 at step 900.**

| Split | strict | shuffled | majority |
|---|---|---|---|
| in view | .56 | .25 | .35 |
| out < 50 | .52 | .30 | .39 |
| out ≥ 50 | .42 | .34 | .42 |

- Step 1200: .55 / .52 / .43 (shuffled .27 / .30 / .35). This is the plateau.
- Out-of-view < 50 reached its best so far at step 900.

**qa_v3 final (step 1500).** Overall .58 / .53 / .44 vs shuffled .28 / .31 / .35 and
majority .36 / .40 / .42.

Per type, model vs shuffled (lenient):

| Type | in view | out < 50 | out ≥ 50 |
|---|---|---|---|
| direction | .60 vs .14 | .49 vs .17 | .43 vs .17 |
| same_room | .75 vs .35 | .69 vs .36 | .51 vs .29 |
| exists | .69 vs .37 | .71 vs .47 | .61 vs .50 |
| identify | .29 vs .13 | .36 vs .12 | .13 vs .01 |

- Count (.44 / .35 / .16) and order (.67 / .48 / .52) still match shuffled: unsolved.
- Lenient scoring adds only .01–.04, and only on identify (blue/purple confusions).

`neg_check` (final):

| Kind | direction | same_room |
|---|---|---|
| "not seen" correctly refused | .46 | .43 |
| ordinary | .47 | .64 |

- False "not seen" on ordinary questions: 15.2%.
- Near-colour items are too rare to read (n = 12 and 10).

**Conclusion:**
- Negatives taught the model to refuse about 45% of the time where it previously always
  made up an answer (0%).
- Overall accuracy did not drop: .58 / .53 / .44 vs qa_v2's .60 / .53 / .47, with a harder
  question mix that includes negatives.
- Refusal is not yet calibrated: it plateaued from step 600 on.
- The likely limit is that memory does not cleanly encode "never saw X" for combos it never saw
  (the inventory aux loss covers only seen/unseen per combo at the sampled step).
- Left as is: the project focus moves to the town.

**qa_v3 frozen probes (step 1500):**
- Pose at t < 50:
  - position .97 m vs 1.47 chance,
  - heading 34° vs 85°,
  - count 1.18 vs 2.25.
- Pose at t ≥ 150: position 3.91 m vs 3.37 chance (still drifts), heading 88° vs 92°.
- Object direction: 58% / 46% / 39% (chance 12.5%); position error 2.1 / 2.6 / 4.3 m vs
  3.7 / 3.8 / 6.4 m chance.
- This equals or beats v7 (56 / 42 / 39%, heading 36°, position 1.24 m). Two stages of language
  fine-tuning did not erode the geometric memory: they slightly improved it.

- Out-of-view ≥ 50 sits on its plateau, still equal to the majority baseline overall, because the
  type mix there is dominated by types that don't use memory yet.

### Chat demo (`tools/chat.py`)

The agent explores a new held-out world for 200 steps. The user then asks questions, which are
answered from the 64 memory tokens alone (the LLM never sees frames), with the ground truth
shown next to each answer. First test (qa_v2 @ step 600, seed 3, contact sheet in
`runs/chat/world_seed3.png`):

- 6 of 9 exactly right: exists ×2, same_room, count of balls, two directions.
- 1 off by one direction notch.
- 2 wrong: the green key's direction, and the key count.
- It defaults to "front-right" when unsure.
- **Hallucination:** asked about a red key that does not exist, it answered "front-right".
  Training never contained unanswerable questions, which led to the "not seen" negatives added
  for qa_v3.

---

### Decision (2026-12-06): perceptual colour closeness

The user's point: colours have closeness (e.g. red ≈ maroon). If you ask about an object you
haven't seen, and the agent instead answers about a same-type object in a *near* colour, that is
acceptable and probably preferred, compared with a flat "not seen".

Implemented in `data/qa.py` and `train/phase3_qa.py`:
- **Near colours:** CIELAB ΔE76 < 50 between MiniWorld's palette colours. In that palette only
  **blue–purple** qualifies (ΔE ≈ 45). Every other pair is ≥ 66 (green–yellow) and mostly 100+.
- **Training labels:** for a direction / same_room question about an unseen combo, if exactly
  one same-type object of a near colour was seen, the answer is that object's direction or room.
  Otherwise the answer is "not seen".
- **Evaluation:** strict accuracy is kept, and a **lenient** score is added. It also accepts a
  near-colour answer to *identify* (e.g. "blue" for a purple key) and "yes" to *exists* when only
  a near-colour same-type object was seen.
- **Effect on question mix** (sample of 1840 questions): 10 near-colour substitutions, 97 "not
  seen", 89 with a lenient alternative.
- **Implication:** the held-out purple ball is near blue, so held-out-combo results should be
  read with the lenient score alongside the strict one.
- **Follow-up:** add near-colour pairs to the palette (maroon/red, orange/yellow, teal/green) to
  study colour closeness properly, with held-out shades.

## 7b. Direction change (2026-12-06): a procedural medieval town in Godot

The user picked Godot as the target world (over a driving simulator). Navigating a town is
analogous to driving between addresses. The plan: places such as a bakery or tavern, and
questions like "did we cross the bridge / river?".

**Feasibility spike (done):**
- `godot_town/` (Godot 4.6 project) builds a seeded town: grass, a river, two bridges with roads
  across, two roads along the river, and 14 buildings typed bakery / tavern / church / blacksmith
  / market / house by colour and height, with prism roofs.
- It runs a TCP server: `reset <seed>` and `step <action>` return a JSON state plus a 128×128 RGB
  frame.
- The state includes position, yaw, river side (east/west), on_bridge, and the building list.
- `env/godot_client.py` is the Python client.
- **Throughput:** 446 frames/s from one instance at 128×128, while qa_v3 trained on the same
  GPU. That is enough for training: the trainer consumes about 800 frames/s, so 2 instances
  suffice.

Gotchas:
- Godot's `--headless` mode does not render, so the game runs windowed. Frames come from a
  fixed-size `SubViewport`, because Windows enforced a minimum window width (176 px) and
  corrupted the byte stream.
- The first launch of a new project needs an asset import. Allow about 60 s, or run once
  beforehand.

**Depth cues (2026-12-06):**

The user noted that the flat-shaded frames are all equally sharp, so even a person struggles to
judge distance. Added, with the renderer switched to Forward+:
- procedural sky, and a sun with shadows whose direction is randomised per town,
- exponential fog with aerial perspective (density 0.008), so distant things fade toward the
  horizon,
- SSAO contact shadows,
- seamless noise textures on grass and roads (triplanar, mipmapped). The texture gradient gets
  finer with distance.
- mild far depth-of-field: blur from 45 m, amount 0.015.

Tuning notes:
- The first pass was too strong (fog 0.025, DOF 0.04): washed out, and mid-distance buildings
  went soft.
- The filmic tonemapper bleached colours, so the linear tonemapper is used.

Throughput is still about 400 frames/s at 128 px, with qa_v3 sharing the GPU.
Figure: `runs/godot_depth_cues.png`.
Remaining depth cues to add come with the generator: a dense town gives occlusion and
parallax, and repeated familiar-size objects (doors, fences, lamp posts, people) give scale.

**Town generator v1 (2026-12-06)**

Files: `godot_town/main.gd`, preview tool `tools/town_preview.py`.

World:
- **Area:** 124 × 124 m.
- **River:** meandering, `x = r_x + A sin(f z + φ)`, 6 m wide, with stone banks.
- **Streets:** a grid of 4 north–south streets (2 per bank) and 4–5 east–west streets with
  jittered nodes. At least one east–west street crosses the river, typically 2–4.
- **Bridges:** each river crossing gets a raised stone bridge (deck, parapets, arch). The camera
  rises 0.5 m on a bridge.
- **Lots:** placed along every street, both sides, facing the street, 7–9.5 m apart, rejected if
  they overlap water, roads or other buildings. About 15 % are left empty as gardens.
- **Landmarks,** each exactly once per town (so "where is the tavern?" is unambiguous), each
  with a distinct silhouette:

  | Landmark | Look |
  |---|---|
  | church | stone nave, tall tower, spire |
  | tavern | two storeys, dark timber, hanging yellow sign, barrels |
  | bakery | ochre, chimney, clay oven dome |
  | blacksmith | dark stone, lean-to with anvil and glowing forge |
  | town hall | large, clock tower |
  | mill | on the river bank, water wheel |
  | market | plaza with 4 coloured stalls |
  | well | roofed |

- **Houses:** 1–2 storeys, 4 wall and 3 roof palettes, door and windows.
- **Props for scale:** lamp posts every 12 m along streets, 40 trees.
- **Collision:** oriented-rectangle footprints for buildings and stalls, circles for the well
  and trees, water except on bridges, and the town bounds.

Protocol:
- `reset` returns the full world description: river polyline, road graph (nodes and edges with a
  river-crossing flag), bridges, buildings (type, pose, size, height) and props. This feeds the
  Q&A generator and an A* navigation oracle.
- `step` returns x, z, yaw, river side, on_bridge and blocked.

Checks:
- Seeds 1 and 2 have 59 and 54 buildings, all 8 landmarks, and 2 and 4 bridges.
- A 400-step street walk (graph-following, no U-turns) is never blocked.
- The seed-2 walk crosses the river once.
- 165–280 steps/s with qa_v3 sharing the GPU.

Figures: `runs/town_seed1.png`, `runs/town_seed2.png`.

**Plan for the town world:**
1. **Generator:**
   - road graph with junctions, and a river spline with bridges where roads cross it,
   - districts and town walls/gates,
   - landmark buildings with distinctive silhouettes (church spire, tavern sign, mill, well,
     market stalls),
   - collision, so the agent cannot walk through water,
   - all geometry original, made from primitives or CC0 assets.
2. **Events and Q&A from engine state:**
   - "did we cross a bridge / the river?", "how many times?",
   - "which side of the river are we on?",
   - "where is the tavern from here?",
   - "did we pass the church before or after the bridge?",
   - "which building is next to the bakery?".
3. **Navigation (Phase 4 in the town):** "go to the bakery". Oracle = A* on the road graph,
   then behaviour cloning, as in the MiniWorld plan.
4. **Scale issues to expect:**
   - Towns are far larger than rooms, so episodes must be 1000+ steps.
   - Path-integration drift (already visible at t ≥ 150 in MiniWorld) becomes central.
     Landmarks and loop closure are needed.
   - 128 px resolution, at least, so signs and shapes are readable.

### Town data pipeline (2026-12-06, built while qa_v3 trains)

**Episodes (`data/town_stream.py`):**
- `TownExplorer` policy:
  - 35% of plans route (Dijkstra on the road graph) to a random landmark's nearest street node,
    then face the landmark for a few steps with small glances.
  - Otherwise it routes to a random node.
  - 15% chance of a full 360° spin between plans.
  - It unsticks after 3 blocked steps.
- `Vis` visibility labels (2.5D):
  - A landmark counts as visible if its top point or any of 4 footprint corners (at half
    height) is within 75° FOV and 70 m, and the sight line is not blocked.
  - Blocking means the line passes through another building's footprint below that
    building's roof height (Liang–Barsky slab test on oriented rectangles).
  - Landmark top heights: church 17 m, town hall 13.5 m, tavern 8.4 m.
- Speed: 1000-step episode in 6.3 s (158 steps/s) while sharing the GPU with qa_v3.

**Checks:**
- `runs/town_episode_seed3.png`: frames, map with path, visibility timeline with crossings.
  - Visibility labels agree with the frames.
  - Rarely-seen landmarks (church 4%, well 0%) come from the route staying mostly on the east
    bank, not from a visibility bug.
- Egocentric direction of *visible* landmarks (3 episodes, 1000 steps each):
  front 513, front-right 205, front-left 141, left 7, right 5.
  - This confirms the yaw/forward/right conventions agree between Godot, `Vis` and the QA
    generator.
  - The few left/right cases are footprint corners at the FOV edge.
- Seeds 100–102: 4, 6 and 3 river crossings; 7, 6 and 8 of 8 landmarks seen.

**Questions (`data/town_qa.py`):**
- Each question is asked at step t and uses only steps up to t.
- Split by time since the target was last seen (river questions: since the last crossing).
- Eight question types:
  - crossed river (yes/no),
  - number of crossings,
  - passed landmark (yes/no),
  - egocentric 8-way direction to landmark,
  - distance bin (near <15 m / medium <40 m / far),
  - landmark on our side of the river,
  - which of two landmarks was seen first,
  - landmark seen before or after the first crossing.
- Single-landmark questions include negatives about unseen landmarks, answered "not seen" (or
  "no" for the passed-landmark question).
- Answer balance: the raw majority answers were crossed 88% yes, bridge_order 85% after,
  side 66% yes. These are now down-sampled (`DROP`).
  - After balancing, majority shares are crossed 69%, seen 65%, every other type ≤ 51%, so
    "always the majority answer" is a weak baseline.
- Answer vocabulary: 32 tokens (yes/no/not seen, first/second, before/after, 8 directions,
  3 distance bins, 0–10).
- The town code no longer imports MiniWorld (direction helper inlined).

**Training adapter and first town run (queued 08:50):**
- `tools/gen_town_data.py` pre-generates episodes to `runs/town_data/ep_<seed>.npz`.
  - 400 training towns (seeds 1000–1399) and 50 held-out towns (seeds 9000–9049).
  - Each episode is 1000 steps; ~4 MB and ~9.5 s per episode with one Godot instance.
  - Thermal back-off: it pauses at ≥ 83 °C.
- `town_window` in `data/town_stream.py` turns a slice of a town episode into the MiniWorld
  episode format, so the existing world-model trainer, object-recall aux loss and pose probes
  run unchanged:
  - Landmarks act as objects: type = one of 8 landmarks, colour fixed, static position.
  - Heading converted with `d = yaw + π/2`.
  - Action ids already match MiniWorld's; noop is remapped.
  - CPU check: landmarks labelled in view have egocentric forward > 0 in 99% of rows.
- `train/phase1_world.py --data town --obj_scale 16`: `TownPool` samples random 200-step windows
  from the episodes in RAM; the eval set is the first 200 steps of 48 held-out towns.
- `town_v0` is queued after qa_v3, its probes and the data generation:
  - init from slot_v7, pixels_full targets, horizons 1–64,
  - aux_obj 0.5 (landmark recall), 3000 steps.
  - Question: does the MiniWorld-trained memory transfer to an outdoor town with 40–70 m sight
    lines? The landmark-error buckets (in view / out < 50 / out ≥ 50) against copy and shuffled
    controls will show it.

**town_v0 step 0 (indoor slot_v7 weights, no town training yet; 48 held-out towns):**

| k16 prediction error | value |
|---|---|
| model | .286 |
| copy current frame | .302 (model 5% better) |
| shuffled memory | .292 |

- The indoor model's memory barely helps in the town: model vs shuffled memory differs by 2%,
  against 29.6% memory use indoors.
- Landmark-recall head is untrained (~30 m error); pose probes 7.8 m / 77° at t < 50.
- This is the transfer baseline the town training must beat.
- Run health: memory spread .44, 843 frames/s, 7.8 GB VRAM.

**town_v0 steps 300 and 600, then stopped:**

| Step | k16 model | copy | shuffled memory | landmark error in / < 50 / ≥ 50 (m) |
|---|---|---|---|---|
| 300 | .179 | .302 | .180 | 27.6 / 28.9 / 36.4 |
| 600 | .172 | .302 | .173 | 25.7 / 29.4 / 37.6 |

- Chance for landmark recall (always predict the mean egocentric offset): 28.0 / 30.1 / 41.2 m.
  Predicting zero gives 32.6 / 28.9 / 38.5 m.
- Diagnosis 1: the predictor learned the town's statistics (the model beats copy by 43%), but
  memory is unused (model = shuffled).
  - The explorer mostly walks forward along streets, so the next 16–64 frames rarely show
    anything seen earlier. Unlike MiniWorld rooms, the pixel loss gives almost no pressure to
    remember.
  - As with v7, the auxiliary task has to supply that pressure.
- Diagnosis 2: metric landmark recall is too hard as a regression.
  - A landmark labelled in view is on average 30 m ahead (indoor objects were 2–4 m away), only
    a few pixels at 64 px.
  - A position error in metres is dominated by distance error, so the loss stays flat.
- Change → **town_v1** (init town_v0 @ step 600, saved as `ckpt_step600.pt`):
  - `--obj_polar`: the aux target becomes a bearing unit vector plus log distance;
  - aux weight 0.5 → 1.0;
  - new metric `obj_dir8` (8-way bearing accuracy, chance 12.5%), comparable to the frozen
    probes.

**town_v1 step 300:**
- Landmark bearing accuracy: 28.3% in view / 14.7% out < 50 / 11.7% out ≥ 50 (chance 12.5%).
- Aux loss 0.49 → 0.37 and still falling: the polar target is learnable where the metric one was
  flat.
- k16: .168 vs shuffled .170, so memory is still barely used.
- Reference: in-view landmarks lie front / front-right / front-left 59 / 24 / 16% of the time.
  A head that knew a landmark was in view would get ~59% by always saying "front". The head must
  infer from memory whether the queried landmark is in view at all.
- Continuing; the decision point is step 900.

**town_v1 step 600:**
- Landmark bearing accuracy 42.0% / 18.0% / 12.3% (step 300: 28.3 / 14.7 / 11.7; chance 12.5%).
- In-view recognition is climbing fast. Out < 50 is starting to rise, so memory is beginning to
  hold landmarks after they leave view. Out ≥ 50 is still at chance.
- k16 .166 = shuffled .166 (pixel loss still ignores memory).
- Pose probe at t < 50: 4.7 m (step 300: 8.2 m).

**town_v1 step 900: a strategy shift.**

| Step | in view | out < 50 | out ≥ 50 |
|---|---|---|---|
| 600 | 42.0% | 18.0% | 12.3% |
| 900 | 31.3% | **30.0%** | **25.7%** |

Landmark bearing accuracy, chance 12.5%; ~1000 rows per bucket, SE ≈ 1.5%.

- The three buckets converged: recall no longer depends on whether the landmark is currently
  visible.
- Reading: the head stopped relying on in-view appearance and started reading a persistent
  landmark representation in memory (map-like). In-view accuracy temporarily paid for it.
- Pose probes: heading 25° at t < 50 (was 39°); position at 50–150 is 17.5 m (was 19.2).
- k16 .160 vs shuffled .162: the first (small) gap, so memory is starting to help prediction.
- **Is this grokking? No.**
  - Train aux loss fell smoothly (per 100 steps: .44 .40 .39 .35 .33 .31 .28 .27 .24). There was
    no memorisation plateau followed by delayed generalisation, and eval is on held-out towns
    throughout.
  - Better described as an emergent strategy switch / phase transition, like induction-head
    formation: smooth loss, qualitative change in the mechanism.
  - Caveat: evals are 300 steps apart and the checkpoint is overwritten each time, so the
    switch's sharpness is unresolved. Future runs should keep checkpoints every 100 steps.
- Decision: no from-scratch control yet (the run is clearly improving). Continue to step 1200
  and check whether in-view recovers while out-of-view holds.

**town_v1 step 1200: the switch is confirmed.**
- Landmark bearing accuracy 46.7% / 32.6% / 21.8%. In view recovered past its step-600 peak
  (42.0%) while out < 50 kept rising; out ≥ 50 is at 1.7× chance.
- The step-900 dip was the cost of reorganising, not a collapse.
- Landmark position error 21.6 / 26.8 / 38.3 m, now below the mean-offset chance (28.0 / 30.1 /
  41.2) in every bucket.
- k16 .155 vs shuffled .157; heading 24° at t < 50, 48° at 50–150.

**town_v1 step 1500:**
- Landmark bearing accuracy 49.3% / 35.6% / 27.4%.
- Error 20.5 / 25.9 / 38.8 m; k16 .150 vs shuffled .153; position at 50–150 is 16.6 m.
- Steady gains on in-view and out < 50.

**Town Q&A stage prepared (`tqa_v0`, queued after town_v1):**
- `train/phase3_qa.py --data town`:
  - questions come from `data/town_qa.py`, on 200-step windows (`TownPool`);
  - the system prompt describes the town;
  - the inventory aux loss covers the 8 landmarks (seen + first-seen time);
  - the eval set is 48 held-out towns.
- 200-step windows rarely contain a river crossing: 92% of "have we crossed?" answers were "no".
  Fixes:
  - half of the windows are sampled so that a crossing falls inside them (`cross_frac 0.5`);
  - a separate down-sampling table for short windows (`DROP_SHORT`).
  - Result: 30/48 eval windows contain a crossing, and every type's majority answer is ≤ 56%
    (bridge_order 68%, n = 78).
- Run config:
  - world = town_v1, LoRA and bridge initialised from qa_v3, so answer formats such as
    "not seen" carry over;
  - world_lr 2e-5, aux_inv 0.5, 1500 steps;
  - controls: shuffled memory and the majority answer per type.

**town_v1 step 1800:**
- Landmark bearing accuracy 51.7% / 35.8% / 29.1%.
- Heading 16.9° at t < 50 and 39° at 50–150 (best so far); position at 50–150 is 13.2 m (was 19).
- k16 .147 vs shuffled .151: the memory gap is widening.

**town_v1 step 2100:**
- Landmark bearing accuracy 47.3% / 38.7% / 30.7%.
- Error 21.3 / 26.0 / 34.8 m; position at t < 50 is 3.7 m.

**town_v1 step 2400:**
- Landmark bearing accuracy 56.0% / 41.7% / 32.7%.
- Error 17.4 / 24.4 / 35.1 m; position at t < 50 is 3.0 m; k16 .141 vs shuffled .145.

**town_v1 step 2700:**
- Landmark bearing accuracy 55.6% / 44.5% / 36.9%.
- Error 17.9 / 23.6 / 33.0 m; heading at 50–150 is 33° (best); position at 50–150 is 12.1 m.

**town_v1 final (step 3000):**
- Landmark bearing accuracy 55.2% / 42.1% / 36.3% (chance 12.5%).
- Error 17.9 / 24.1 / 33.5 m vs mean-offset chance 28.0 / 30.1 / 41.2 m.
- Pose probes (never supervised): position 2.9 m and heading 15.9° at t < 50; 11.4 m and 38° at
  50–150.
- k16 .141 vs shuffled .144 vs copy .302.

| | step 0 | step 3000 |
|---|---|---|
| landmark bearing | ≈ chance | 4.4× / 3.4× / 2.9× chance |
| pose position at t < 50 | 7.8 m | 2.9 m |

- The pixel loss still makes little use of memory in the town (2% gap). Landmark memory comes
  almost entirely from the aux task, the same lesson as v7.
- The strategy switch (step 900) and its recovery (step 1200) are visible in the eval history.

**tqa_v0 step 300 (town Q&A).**

Overall model / shuffled / majority:

| Split | model | shuffled | majority |
|---|---|---|---|
| in view | .51 | .33 | .36 |
| out < 50 | .60 | .48 | .45 |
| out ≥ 50 | .45 | .42 | .44 |

Using memory already (model vs shuffled):
- direction .44 / .27 / .28 vs .21 / .08 / .17;
- distance in view .49 vs .16;
- crossed out < 50 .91 vs .80; crossings out < 50 .88 vs .79;
- side out < 50 .59 vs .42.

Not yet: seen (≈ shuffled), order, bridge_order (small n), and anything at out ≥ 50.

- The river splits mean time since the last crossing, so in-view (gap 0) has a tiny n.

**Town chat demo (`tools/town_chat.py`, built while tqa_v0 trains):**
- Takes a held-out town (seeds 9000+) and a 200-step window of the walk, by default one that
  crosses the river.
- Saves a contact sheet + map (`runs/chat/town<i>.png`), then answers typed questions from the
  memory tokens alone.
- Shows the true answer next to each reply: crossed / how many times / passed / which way /
  how far / same side.

**tqa_v0 step 600: mixed.**

Overall model / shuffled / majority:

| Split | model | shuffled | majority |
|---|---|---|---|
| in view | .39 | .25 | .36 |
| out < 50 | .57 | .40 | .45 |
| out ≥ 50 | .56 | .49 | .44 |

- Gains: out ≥ 50 for crossed (.64 vs .55), crossings (.63 vs .52), bridge_order (.62 vs .42)
  and order (.63 vs .55).
- Losses vs step 300: direction in view .44 → .26 (shuffled .10); distance in view .49 → .38.
- Direction out ≥ 50 (.50) ≈ the majority answer "not seen" (.53). Suspicion: the model drifts
  toward "not seen" (negatives are all labelled split 2), at the expense of in-view direction.
- In-view n ≈ 70–100 per type (SE ≈ 5%), so the drop is real but noisy.
- Decision: continue to step 900. If in-view direction keeps falling, lower the negative rate
  or give negatives their own split.

**Diagnosis of tqa_v0 and the fix → tqa_v1.**

Answer tally at step 600 (`tools/town_answer_tally.py` on the 48 eval windows):

| Question | split | "not seen" said | accuracy |
|---|---|---|---|
| direction | landmark in view | 49% | .29 |
| distance | landmark in view | 44% | |
| side | landmark in view | 48% | |
| direction | true negatives | 74% | |
| distance | true negatives | 63% | |
| side | true negatives | 72% | |
| "have we passed X?" | in view | | .54 (≈ chance) |

- The model barely discriminates seen from unseen landmarks.
- Root cause: label definition. The 2.5D visibility test marks a landmark visible when any
  footprint corner is in line of sight up to 70 m, i.e. a 1–2 px glimpse. On the eval windows,
  57 of 212 seen landmark-windows (27%) were only ever glimpsed from beyond 35 m.
  - For those, "have we seen it?" is not knowable from pixels, so the model learned to hedge
    with "not seen".
- Fix (`SEEN_M = 35` in `data/town_qa.py`):
  - For Q&A, "seen" = visible within 35 m.
  - Landmarks only glimpsed from farther away get no seen / not-seen / direction questions.
  - The inventory aux targets use the same definition (`qa_view`).
  - Balance afterwards: every type's majority ≤ 58%; "not seen" is 31% of direction answers.
- tqa_v0 stopped at ~step 700. **tqa_v1** inits world + LoRA + bridge from tqa_v0 @ step 600,
  1200 steps, same lr / aux.
- tqa_v1 evals use the new question set, so they are not directly comparable with tqa_v0's.
- The world-model aux (landmark recall) still uses the loose visibility. That is fine there:
  it asks where a landmark is, not whether it counts as seen.

**Second diagnosis of tqa_v0: memorising the training towns.**

| Steps | train Q&A loss | inventory aux loss |
|---|---|---|
| 0–99 | 1.22 | 1.06 |
| 100–199 | .72 | .66 |
| 200–299 | .54 | .34 |
| 300–399 | .34 | .15 |
| 400–499 | .22 | .06 |
| 500–599 | .16 | .03 |
| 600–699 | .13 | .02 |

Held-out eval over the same period: step 300 .51 / .60 / .45, step 600 .39 / .57 / .56.

- Train answers near-perfect vs ~50% on held-out towns: a large generalisation gap.
- Cause: only 400 training towns. By step 600, 8 windows/step × 600 steps = 4800 windows, about
  12 windows per town, so the model can memorise each town's layout from its look (which bank
  the bakery is on, etc.).
  - MiniWorld never had this, because every episode was a freshly generated world.
  - On unfamiliar towns the memorising model hedges, which fits the "not seen" over-use found
    above. The lax "seen" labels and memorisation probably compound.
- Not grokking: memorisation is the first half of the grokking setup, but with 400 towns and no
  strong regulariser a delayed generalisation is not expected and was not seen.
- Action: generating 1000 more training towns (seeds 1400–2399, ~3 h in the background,
  thermal back-off on).
  - Next town Q&A run: 1400 towns, plus a train-town eval next to held-out so the gap is logged.
- tqa_v1 keeps running to isolate the label fix, but it will show the same memorisation trend.

**tqa_v1 step 300 (strict "seen" labels).**

| Split | model | shuffled | majority |
|---|---|---|---|
| in view | .50 | .17 | .39 |
| out < 50 | .63 | .37 | .48 |
| out ≥ 50 | .65 | .52 | .47 |

- The memory gap (model − shuffled) roughly doubled vs tqa_v0: .33 / .26 / .13 vs .18 / .17 / .07.
- Per type, model vs shuffled:
  - direction .35 / .40 / .59 vs .04 / .03 / .43;
  - distance .57 / .58 / .65 vs .16 / .15 / .43;
  - crossed out < 50 .94 vs .83; order out ≥ 50 .65 vs .43.
- Still weak:
  - "seen" for in-view landmarks is .54: it still says "no" about landmarks within 35 m and in
    view in 46% of cases;
  - side in view .49, below the majority answer (.86).

**tqa_v1 step 600.**

| Split | model | shuffled | majority |
|---|---|---|---|
| in view | .48 | .14 | .39 |
| out < 50 | .64 | .33 | .48 |
| out ≥ 50 | .67 | .52 | .47 |

- Stable vs step 300, even though train loss fell to .05 (memorising). Held-out has not degraded
  yet, unlike tqa_v0, so the label fix removed the hedging collapse.
- Queued **tqa_v2**:
  - init from tqa_v1 (world + LoRA + bridge);
  - 1400 training towns (seeds 1000–2399);
  - `--train_eval 24`: train-town eval logged next to held-out to measure the memorisation gap;
  - 1500 steps;
  - starts after tqa_v1 finishes and the extra towns are generated.

**tqa_v1 step 900:** model .48 / .65 / .67 vs shuffled .15 / .34 / .54 vs majority .39 / .48 / .47.
Plateaued: flat since step 300. The 1000 extra towns are ready (1450 episodes total, 5.2 GB),
and tqa_v2 starts after tqa_v1.

**tqa_v1 stopped at step ~1100; tqa_v2 started from tqa_v1 @ step 900.**
- Held-out was flat since step 300 (.50 / .63 / .65 → .48 / .65 / .67) while train loss kept
  falling (.20 → .05 → .02): the extra steps only added memorisation.
- The step-900 checkpoint is as good on held-out and less memorised, so it is the better init.
- tqa_v2 first crashed on startup: the seed range was parsed after the train-eval block. Fixed
  and relaunched.

**tqa_v2 step 300 (1400 training towns).**

| Split | held-out | shuffled | majority | train towns | tqa_v1 @ 900 held-out |
|---|---|---|---|---|---|
| in view | .55 | .26 | .39 | .65 | .48 |
| out < 50 | .68 | .38 | .48 | .74 | .65 |
| out ≥ 50 | .64 | .51 | .48 | .66 | .67 |

- Held-out improved on in view (+.07) and out < 50 (+.03).
- Memorisation gap (train − held-out): .10 / .06 / .02.
  - Caveat: the train-town eval uses seeds 1000–1023, which tqa_v1 had already memorised, so
    this gap partly reflects tqa_v1's memorisation.
- Step-0 train loss 2.03 vs tqa_v1's final ~.02: the first batch, mostly unseen towns, exposed
  the memorisation directly.

**tqa_v2 step 600: memorisation again, even with 1400 towns → switch to streaming fresh towns.**

| Split | held-out @ 300 | held-out @ 600 | train towns @ 600 | gap @ 600 |
|---|---|---|---|---|
| in view | .55 | .46 | .62 | .16 |
| out < 50 | .68 | .64 | .74 | .10 |
| out ≥ 50 | .64 | .68 | .71 | .03 |

- Held-out shuffled @ 600: .18 / .32 / .53.
- With any fixed town set, the model eventually learns each town's look-to-layout mapping.
  MiniWorld never allowed this because every episode was a new world.
- Fix (**tqa_v3**):
  - two Godot generators run alongside training (seeds 2400+ and 50000+, ~7–9 s per 1000-step
    town each);
  - `TownPool(max_eps=300)` keeps only the 300 most recently generated towns, refreshing every
    40 samples;
  - each town is used a few times and then evicted for good, so memorising a town no longer
    pays.
- Also new: every eval snapshots bridge + LoRA + world into `runs/<run>/step<N>/`.
  - tqa_v2's best checkpoint (step 300) had been overwritten; step 600 was saved by hand.
- tqa_v2 stopped at ~step 650. tqa_v3 inits from tqa_v2/step600, 1500 steps, `--train_eval 24`
  (on the first streamed towns, which are evicted early). It starts once 100 fresh towns exist.

**Window length vs town size (measured on 30 held-out towns, 120 windows):**
- The town is 124 × 124 m, with a 6 m river, 2–4 bridges and 55–65 buildings (8 landmarks).
  One step is 0.5 m or a 15° turn.
- A 200-step window walks 74 m (net displacement 42 m), crosses the river in 43% of windows and
  glimpses 4.4 of 8 landmarks.
- A full 1000-step episode walks 414 m and glimpses all 8 landmarks.
- Training windows of 200 steps (memory reset at each window start) therefore cover only about
  a third of a town.
- Plan after tqa_v3:
  - world model on 500-step windows (batch 8 to fit 12 GB), then 1000;
  - town Q&A on 500–1000 step windows, so "how many crossings / before or after the bridge"
    span the whole walk;
  - watch long-gap landmark recall, the place where drift shows.

**tqa_v3 throughput fix:**
- With two generators, training slowed to 22 min per 100 steps (from 11) and the GPU reached
  82 °C. Two generators made ~460 towns per 800 training windows (~2 uses per town), more than
  needed. Stopped one: one generator still gives ~3–4 uses per town, so towns stay fresh.
- Found two orphaned Godot windows still rendering:
  - one left over from an early generator test, running for hours;
  - one left by the killed generator.
  - Killing a generator's Python process does not close its Godot child. Kill orphaned Godot
    processes too.

**tqa_v3 step 300 (streaming fresh towns).**

| Split | held-out | shuffled | majority | "train" towns (seen early, then evicted) |
|---|---|---|---|---|
| in view | .45 | .14 | .39 | .52 |
| out < 50 | .63 | .33 | .48 | .62 |
| out ≥ 50 | .68 | .52 | .48 | .69 |

- Memorisation gap .07 / −.01 / .01 vs tqa_v2's .16 / .10 / .03: streaming works.
- Held-out has not improved over the init (tqa_v2 @ 600: .46 / .64 / .68).
- Without memorisation, the remaining ceiling looks like memory content rather than language.
  The world model's own landmark bearing in view is 55% (town_v1), while Q&A direction in view
  is .33–.44.
- Continue to step 900 to see whether held-out climbs now that memorising is no longer possible.

**Queued town_v2 (world model, 500-step windows) after tqa_v3:**
- init town_v1 (world + landmark-recall head, which is now reused when shapes match);
- T = 500, batch 6 (VRAM), 2000 steps, lr 1e-4, polar aux 1.0;
- streaming pool of the 800 most recent towns, with the generator kept running;
- eval on 24 held-out towns (first 500 steps).
- Goal: landmark memory and pose over walks covering ~185 m, i.e. most of the town.
- Batch 6 at T = 500 is untested for VRAM; if it OOMs, drop to batch 4.

**Design question (from the user): train the world model separately, then the bridge?**

Evidence for staging:
- The answer loss is sparse (one or two answer tokens per question) compared with dense frame
  prediction.
- The answer loss invites shortcuts: memorising towns, hedging with "not seen".
- It is standard practice (LLaVA / BLIP-2 style).
- Compute: the LLM in the loop makes a step about 3× slower on 12 GB.

Evidence against pure separation:
- Frozen memory (qa_v0) only answered what pretraining had rewarded storing; count and order
  equalled the shuffled control.
- Pixel loss alone left memory unused (v5/v6, town_v0). Recall aux tasks (v7, town_v1) were
  needed, i.e. the downstream needs pushed into pretraining.
- Joint fine-tuning helped: qa_v1 out-of-view direction .13 → .39, and the probes were preserved.

Conclusion: staged pretraining, steered by recall aux tasks, then joint fine-tuning with the world
model's own losses kept on.
- Gap found: phase-3 joint training currently drops the world model's pixel and landmark-recall
  losses, keeping only inventory aux.
- TODO for the next Q&A run: add them back at a small weight, as an anti-forgetting regulariser.

**tqa_v3 step 600, then stopped.**
- Held-out .45 / .65 / .69 (step 300: .45 / .63 / .68); shuffled .18 / .34 / .53.
- "Train" towns .56 / .65 / .70.
- Flat: with memorisation removed, language training adds nothing more.
- Conclusion: the town Q&A ceiling (~.45 in view, .65 / .69 out of view) is set by the content of
  the 200-step memory.
- Stopped at ~step 650 (snapshots step300 and step600 kept). town_v2 (500-step world model)
  started.

**town_v2 step 0: town_v1 weights evaluated on 500-step windows (never trained beyond 200).**

| | 200-step eval (town_v1 final) | 500-step eval |
|---|---|---|
| landmark bearing, in view | 55.2% | 49.7% |
| out < 50 | 42.1% | 44.4% |
| out ≥ 50 | 36.3% | 38.7% |

- Out ≥ 50 now includes gaps of up to ~450 steps.
- The memory extrapolates to 2.5× the training length without collapsing.
- The bounded-GRU slot state pays off here: no blow-up over 500 steps (spread .49).
- k16 .133 vs shuffled .135 vs copy .292.
- VRAM only 3.4 GB at batch 6 × 500.
- Pose probes at step 0 are untrained (online probe), so they are not meaningful yet.

**Implemented `--world_aux` in `train/phase3_qa.py` (TODO from the staged-vs-joint discussion):**
- During joint Q&A training, the world model's own objectives stay on at weight `world_aux`:
  pixel prediction at horizons 1–64 plus start view, and landmark/object recall with the head
  loaded from the world checkpoint.
- They run on 8 separate query steps per episode.
- The recall head is saved back into `ckpt.pt`.
- Untested on GPU yet (town_v2 is training); will be used in the next town Q&A run on top of
  town_v2.

**town_v2 steps 250 / 500 (500-step windows).**

| Step | bearing in view | out < 50 | out ≥ 50 | error in / < 50 / ≥ 50 (m) |
|---|---|---|---|---|
| 0 | 49.7% | 44.4% | 38.7% | 20.5 / 21.7 / 34.2 |
| 250 | 47.9% | 42.3% | 41.9% | 22.7 / 22.4 / 31.9 |
| 500 | 46.6% | 45.8% | 44.4% | 22.2 / 21.7 / 30.9 |

- Long-gap recall rises steadily (out ≥ 50 now covers gaps up to ~450 steps). In view drifts
  down slightly, as at town_v1's strategy switch.
- The three buckets are converging: recall becomes independent of time since last seen.
- k16 .134 vs shuffled .136.

**Generator hang:**
- After ~1800 streamed towns, Godot stopped answering and the client timed out (TimeoutError
  in recv), so the generator died. Training kept going on the last 800 towns.
- `tools/gen_town_data.py` now catches timeouts and connection errors, restarts Godot and skips
  that seed.
- Relaunched (port 11035); it resumed at seed 4200.

**town_v2 step 750:**
- Landmark bearing 49.5% / 48.3% / 41.9%.
- Error 20.7 / 20.3 / 32.5 m.
- Heading 24.6° at t < 50 and 58° at 50–150; position at t ≥ 150 is 41 m (was 52 at step 0).

**town_v2 step 1000:**
- Landmark bearing 47.3% / 42.9% / 47.0%.
- Plateauing around 47–50 / 45–48 / 42–44 with 24-town noise. The online pose probes are noisy
  (heading at t < 50 swings 25–46° between evals).

**Queued tqa_v4 (town Q&A on 500-step windows) after town_v2:**
- world = town_v2; LoRA and bridge from tqa_v3/step600.
- `--T 500` (new phase3 arg); 6 episodes per step (VRAM).
- world_lr 2e-5, aux_inv 0.5, `--world_aux 0.2` (first use of the anti-forgetting world losses).
- Streaming fresh towns (pool 300), train-town eval on 16 towns, 1200 steps.
- Answer balance at 500-step windows was measured under each down-sampling table. With no
  down-sampling every type's majority is ≤ 62% (crossed 56%, bridge_order 57%); the 200-step
  table over-corrected (crossed 74% yes). So `make_questions` now picks the table by window
  length: ≤ 300 DROP_SHORT, ≤ 700 none, else DROP.

**town_v2 step 1250:**
- Landmark bearing 50.7% / 48.1% / 46.8%.
- Error 18.6 / 19.4 / 29.0 m.
- Position at t ≥ 150 is 39.4 m (step 0: 52.5); k16 .129 vs shuffled .131.

**town_v2 step 1500:**
- Landmark bearing 51.3% / 49.7% / 51.5%.
- Error 18.8 / 20.2 / 26.5 m.
- Heading 24.7° at t < 50 and 69.5° at t ≥ 150.

**town_v2 step 1750:**
- Landmark bearing 51.5% / 49.5% / 51.8%.
- Error 18.6 / 19.6 / 26.6 m.
- Heading 20.4° at t < 50 and 44° at 50–150.

**town_v2 final (step 2000), 500-step walks on 24 held-out towns.**

| | step 0 (town_v1 weights) | step 2000 |
|---|---|---|
| landmark bearing, in view | 49.7% | 51.7% |
| out < 50 | 44.4% | 49.9% |
| out ≥ 50 (gaps up to ~450 steps) | 38.7% | 51.5% |
| error in / < 50 / ≥ 50 (m) | 20.5 / 21.7 / 34.2 | 18.4 / 19.4 / 26.7 |

- Recall is now independent of how long ago the landmark was seen.
- Pose (never supervised): position 4.7 m at t < 50, 16.6 m at 50–150, 39.6 m at t ≥ 150
  (step 0: 52.5); heading 29° / 51° / 69°.
  - Heading still drifts on long walks, even though landmark memory holds.
- k16 .127 vs shuffled .130 vs copy .292.
- Figure: `runs/town_v2_progress.png`.

**tqa_v4 step 300 (500-step walks, town_v2 memory, world_aux on).**

| Split | held-out | shuffled | majority | train towns |
|---|---|---|---|---|
| in view | .65 | .33 | .61 | .53 |
| out < 50 | .71 | .40 | .55 | .67 |
| out ≥ 50 | .63 | .45 | .41 | .59 |

- Train towns are not higher than held-out: no memorisation.
- Best margins over the controls so far:
  - direction .45 / .45 / .54 vs shuffled .04 / .06 / .24 (tqa_v3: .33 / .40 / .53);
  - distance .62 / .70 / .64;
  - seen .72 / .80 / .77;
  - side .72 / .74 / .56 vs shuffled .45 / .38 / .39;
  - crossed out < 50 .90.
- The in-view majority baseline is high (.61) because at 500 steps "seen" and "side" in view are
  mostly "yes". The model is below the majority there (seen .72 vs 1.00, side .72 vs .87): it
  still under-says "yes" for landmarks in view.

## 8. Lessons (for the writeup)

1. **Bounded recurrent state is non-negotiable.** An unbounded residual in the recurrence caused
   every slot collapse in v0–v4.
2. **Latent targets are dominated by appearance.** Predicting EMA latents rewarded memorising
   episode texture. Fixed pixel targets plus a copy residual gave a stable signal.
3. **Prediction loss alone did not produce allocentric object memory.** Full-frame pixel loss
   barely weights small objects. The encoder probe vs memory probe comparison is the diagnostic
   that showed this (42 % vs 27 %).
4. **A small, targeted auxiliary loss unlocks geometry that was not supervised.** Object-recall
   supervision made *own position* decodable above chance, with no pose labels.
5. **Memory content is the bottleneck for language, not the LLM.** With frozen memory, question
   types whose information was not in memory were answered from priors (identical to shuffled).
   Unfreezing the memory and adding a matching auxiliary task fixed them one by one.
6. **Always report against controls.** Several apparent wins vanished against copy or shuffled
   memory, e.g. qa_v0 "exists", and the in-view majority baseline.
7. **Probes on small data overfit.** Encoder-pose came out worse than chance. Probe results need
   a sanity check on features known to lack the information.

---

## 9. Current status (2026-12-06)

- `qa_v2` finished (see section 7).
- Town data pipeline ready: explorer, visibility labels, question generator, all checked.
- `qa_v3` is training (step 800/1500 at 08:45). Its setup: init from qa_v2, with "not seen" negatives, near-colour labels, strict and
  lenient scoring, and the inventory aux loss. World lr 2e-5, 1500 steps, then probes. Its eval
  question mix differs from qa_v2's, because it now includes negatives and near-colour items.

## 10. Next steps (planned)

1. **qa_v3:** check that "not seen" stops the hallucination and that the other types do not
   regress.
2. **Count and order:**
   - If inventory supervision is not enough, change the memory architecture: add a small
     episodic store of "first sighting" entries, written when an object enters view. The
     fixed-slot GRU is good at *where things are now* and poor at *a log of events*.
   - Alternatively, add a counting / ordering auxiliary loss.
3. **Late-episode drift:** position is worse than chance at t ≥ 150. Options are a loop-closure
   style objective (predict revisited views) or longer horizons.
4. **Higher resolution** (96–128 px): distant objects are 2–3 px at 64×64.
5. **Phase 4, objective following:** behaviour cloning from the oracle planner with text goals,
   then multi-step goals and optionally PPO.
6. **Port to ViZDoom, then Godot** for the "talk about the game together" demo.

---

## 11. Reproduction

```powershell
# Phase 1 (world model)
.venv\Scripts\python.exe -m train.phase1_world --kind slot --name slot_v6 --target pixels_full --horizons 1,4,16,32,64 --steps 2500
.venv\Scripts\python.exe -m train.phase1_world --kind slot --name slot_v7 --target pixels_full --horizons 1,4,16,32,64 --steps 1500 --lr 2e-4 --aux_obj 0.5 --init slot_v6
# Frozen probes (memory, or --features encoder for the sanity check)
.venv\Scripts\python.exe -m eval.probes slot_v7 --n_train 300 --iters 2500
# Phase 3 (language)
.venv\Scripts\python.exe -m train.phase3_qa --world slot_v7 --name qa_v0 --steps 3000
.venv\Scripts\python.exe -m train.phase3_qa --world slot_v7 --name qa_v1 --init_qa qa_v0 --world_lr 3e-5 --steps 2000
.venv\Scripts\python.exe -m train.phase3_qa --world qa_v1 --name qa_v2 --init_qa qa_v1 --world_lr 3e-5 --aux_inv 0.5 --steps 1500
# Chat demo
.venv\Scripts\python.exe -m tools.chat --qa qa_v2 --seed 7
# Monitoring
.venv\Scripts\python.exe -m tools.thermal_guard
.venv\Scripts\python.exe -m tools.report slot_v5 slot_v6 slot_v7
```

Note: qa_v0 and qa_v1 were stopped manually at step 900 on a plateau. Their checkpoints are from
that step.

## 12. File map

| Path | What |
|---|---|
| `PLAN.md` | original design |
| `env/world.py`, `env/planner.py` | procedural MiniWorld env, A* planner |
| `data/stream.py`, `data/qa.py` | explorer policy + episode streaming; templated Q&A |
| `models/world.py` | encoder, SlotCore, baselines, gated predictor, WorldModel |
| `train/phase1_world.py` | world-model training, controls, object-recall aux |
| `train/phase3_qa.py` | LLM bridge + LoRA, inventory aux, QA eval with controls |
| `eval/probes.py` | frozen probes (pose / count / object location by visibility) |
| `tools/` | chat demo, thermal guard, dashboards (report, probe charts), watchers, controls |
| `runs/<run>/` | config.json, metrics.jsonl, probes.jsonl, checkpoints, logs |
| `runs/probe_compare.png`, `runs/report.png` | figures |

Figures for the writeup: `runs/probe_compare.png` (probes v5→v7), `runs/report.png` (Phase-1
curves), and `runs/chat/world_seed3.png` (an example world, the agent's view, and its Q&A).

### Town chat demo (tqa_v4/step300, held-out town 3, T=500 window with 2 crossings)
Tool: `python -m tools.town_chat --qa tqa_v4/step300 --town 3 --T 500 --ask ...` (truth checker fixed: order /
before-after questions are now matched before the river/landmark rules, and "seen" uses the same 35 m rule as training).
At step 499: crossed river yes ✓; crossings 1 ✗ (truth 2); bakery direction front-left (truth front, 25 m, adjacent bin);
bakery distance medium ✓; bakery same side yes ✓; church passed no ✗; church direction back-left ✗ (truth front-right 39 m);
mill passed no ✓; tavern-vs-bakery first → second ✓. At step 250: crossed no ✓; bakery back-right (truth right, 6 m, adjacent);
tavern passed no ✓. Both before/after-crossing probes were ambiguous here (landmark seen on both sides) so not scored.
Score ~8/12 clean, 2 adjacent-direction misses. Weak spots match eval: counting (>1 crossing), far landmarks (church ~35 m).

### tqa_v4 eval step 600 (held-out towns, T=500, world_aux on)
model .64/.74/.68 | shuffled .31/.40/.44 | majority .61/.55/.40 | train towns .66/.70/.63.
vs step 300 (.65/.71/.63): out<50 +3, out>=50 +5 — the long-gap memory questions are still improving. Train-town gap ~0
(held-out ≥ train), so no memorisation with streaming towns. Gap over shuffled-memory control: +33/+34/+24 points.
Per-type (in_view/out<50/out>=50): crossed 1.00/.95/.75, crossings .60/.78/.62, seen .74/.81/.83, direction .42/.50/.60
(chance 12.5%), distance .65/.67/.72, side .67/.74/.61, order .50/.78/.68, bridge_order .87/.70/.51.
Weakest: in-view direction (.42) and order (.50), and bridge_order after a long gap (.51, near chance).

### tqa_v4 eval step 900
model .66/.74/.68 | shuffled .31/.42/.45 | majority .61/.55/.40 | train towns .62/.72/.64. Plateau vs step 600 (.64/.74/.68); train loss fell .20->.10 without held-out gain, but no memorisation gap either (streaming).
Per-type (in/out<50/out>=50):
    ALL 0.66 0.74 0.68
    bridge_order 0.90 0.80 0.56
    crossed 1.00 0.92 0.74
    crossings 0.60 0.71 0.64
    direction 0.46 0.52 0.61
    distance 0.67 0.71 0.70
    order 0.25 0.79 0.65
    seen 0.79 0.82 0.81
    side 0.66 0.75 0.63

### tqa_v4 final (step 1200)
held-out .66/.74/.68 | shuffled .31/.40/.45 | majority .61/.55/.40 | train towns .64/.71/.63.
Curve on held-out: s300 .65/.71/.63 → s600 .64/.74/.68 → s900 .66/.74/.68 → s1200 .66/.74/.68. Train loss .28 → .06.
Conclusion: QA plateaued by step 600; extra steps only lower train loss (no held-out gain, no memorisation gap).
The language side has extracted what this memory holds. The ceiling now comes from the world model (heading/position
drift on long walks: town_v2 heading error 29/51/69° by time bucket), which hurts direction (~.5) and counting.
Best checkpoint: runs/tqa_v4 (final) ≈ step900. Stream generator stopped (9149 town files on disk, 182 GB free).

**Decision:** next run targets the world model's path integration, not more QA training: add a self-pose auxiliary
loss (predict displacement + heading change since window start from memory) to Phase 1, fine-tune from town_v2,
then re-probe dir8/pose and re-run QA with the same recipe.

### town_v3 — self-pose auxiliary loss (launched after tqa_v4)
Why: QA plateau is set by the world model's path integration (heading error grows 29°→69° over a 500-step walk),
which caps direction (~.5) and counting answers. The pose probe so far was detached (diagnostic only), so nothing
asked memory to keep track of where the agent is relative to the window start.
Change: `--aux_pose 1.0` adds a pose head (AttnProbe, 4 outputs: forward/right displacement /16 m, sin/cos heading
change) trained with gradient into memory. The original detached probe stays as an independent readout for eval.
Also: TownPool now hard-excludes held-out seeds 9000-9099 (previously only excluded by file age in streaming mode).
Config: init town_v2, T=500, batch 6, 1500 steps, lr 1e-4, aux_obj 1.0 (polar), 800 most recent towns
(generated during tqa_v4, unseen by the world model), generator off. Eval every 250 on the 24 held-out towns.
Success criterion: pose/heading error at t>=150 well below town_v2 (39.6 m / 69°) and obj dir8 up, without k-loss regressing.

### town_v3 eval step 500 (pose probe, held-out; t<50 / 50-150 / t>=150)
position 6.3 / 12.8 / 29.7 m, heading 17 / 35 / 64°.  town_v2 at step 500: 7.3/21.4/47.2 m, 46/71/73°;
town_v2 FINAL (step 2000): 4.7/16.6/39.6 m, 29/51/69°. → after 500 steps town_v3 already beats town_v2's final
on mid/late position (-23%/-25%) and heading (early -40%, mid -31%). k-losses unchanged (k16 .129).
BUT landmark recall regressed: obj dir8 .481/.422/.362 (town_v2 final .517/.499/.515), long-gap err 36.2 m (was 26.7).
Possible causes: pose loss competes for memory capacity, or the lr re-warmup disturbed the obj head. Watching 750/1000;
if dir8 doesn't recover, retry with --aux_pose 0.3.

### town_v3 eval step 750 — path integration largely solved
pose probe (t<50 / 50-150 / t>=150): position 3.0 / 7.0 / 15.5 m, heading 6 / 17 / 23°.
vs town_v2 final 4.7/16.6/39.6 m, 29/51/69° → late-walk heading error cut 3x, position 2.6x. k16 .128 (unchanged).
Landmark recall recovering: dir8 .537/.460/.427 (step 500: .481/.422/.362; town_v2 final .517/.499/.515);
long-gap err 32.1 m (was 36.2). In-view already above town_v2. Continue to 1500; QA rerun on town_v3 next.

### tqa_v5 queued (starts when town_v3 exits)
QA on the town_v3 world model, same recipe as tqa_v4 (T=500, world_lr 2e-5, world_aux 0.2, aux_inv 0.5,
streaming 300 most recent towns with a fresh generator, seeds 50000+) but 900 steps (tqa_v4 plateaued by 600),
init bridge/LoRA from tqa_v4/step900. world_aux now also includes the pose loss (pose_head from the world ckpt),
so the joint fine-tune can't quietly erase path integration. Question: do direction (~.5) and crossings (~.65) improve?
obj at step 1000 obj_err_m[in_view]=17.283 obj_dir8[in_view]=0.563 obj_err_m[out<50]=20.190 obj_dir8[out<50]=0.483 obj_err_m[out>=50]=29.397 obj_dir8[out>=50]=0.471
town_v3 step 1000 pose: 3.5/6.6/16.3 m, heading 6/12/21 deg.
town_v3 step 1250: pose 1.8/4.0/10.0 m, heading 4.7/7.4/11.2 deg (town_v2 final 29/51/69). obj dir8 .567/.499/.487, err 16.4/19.0/28.3 m — in_view and out<50 now >= town_v2 final; long-gap .487 vs .515.

### town_v3 FINAL (step 1500)
pose (t<50 / 50-150 / t>=150): position 1.8 / 4.0 / 9.5 m, heading 3.4 / 6.5 / 9.5°
(town_v2 final 4.7/16.6/39.6 m, 29/51/69° → late-walk heading 7.3x, position 4.2x better).
Landmark dir8 .555/.500/.495, err 16.9/19.2/27.5 m (town_v2 .517/.499/.515, 18.4/19.4/26.7) — on par.
Pixel losses unchanged (k16 .127 vs copy .292). Figure: runs/town_v3_progress.png.
Lesson: the memory did not do path integration by itself under pixel + landmark losses; a direct self-pose
target fixed it within ~750 steps at no cost to prediction. The temporary landmark dip (step 500) recovered.

## Phase 4 — objective following (navigation), started
Decision (user): include navigation before concluding.
**Task.** Each episode: 300-step explorer walk (same policy as all town data), then a chain of up to 3
instructions "go to the {landmark}". Goals are landmarks seen within 35 m during the walk; 80% are chosen out of
view and > 20 m away when the instruction is given, so the policy must use memory. Success = STOP within
(street-node-to-landmark distance + 5 m) of the landmark. Two-step success = goals 1 and 2 both reached.
**Expert** (tools/gen_nav_data.py): street-graph route to the node nearest the landmark, face it, STOP.
Debugging the expert (each found by plotting failures on the town map):
  1. 93% → agent wedged on buildings; random-turn unstick not enough → back-off/turn manoeuvre (unlabelled).
  2. replanning to the euclidean-nearest node went through buildings/river → nearest *reachable* node
     (same river side, no footprint on the straight line).
  3. the town generator sometimes puts a building on a street edge → such edges dropped from the graph.
  4. long routes hit the 400-step budget; diagonal approach hit bridge railings; explorer left agent wedged
     → 700-step budget, waypoints every 3 m along streets, alternate unstick manoeuvres, unstick before goal 1.
  After fixes: 143/143 goals reached in 50 towns, mean 139 steps per goal.
DART-style noise: 10% random turns executed, label = expert action (teaches recovery).
**Policy** (train/phase4_nav.py): NavHead = town_v3's landmark-recall head (queries + landmark embedding attending
over memory slots) with a new 4-way output (L/R/F/STOP) + previous-action embedding. World model frozen.
Behaviour cloning, STOP class weight 5. Control: --nomem (memory reset every step = current frame only).
Closed-loop eval in Godot on held-out seeds 9100-9149 via a driver hook in the same generator (the expert keeps
labelling, so eval episodes double as DAgger data). A low-level unstick reflex applies to policy and expert alike.
Data: 2000 training towns (seeds 20000-21999) generating at ~4 s/town alongside tqa_v5.
Queue (runs/queue_nav.ps1): after tqa_v5 → nav_v0 (3000 steps) → nav_nomem → closed-loop evals (50 towns each).

### tqa_v5 eval step 300 (QA on town_v3 memory)
held-out .60/.68/.68 | shuffled .30/.37/.48 | train towns .60/.65/.64 (no memorisation gap).
vs tqa_v4 step 900 (.66/.74/.68): in-view and out<50 lower so far; direction .46/.45/.57 — no gain yet despite
7x better heading in the pose probe. The bridge/LoRA were trained on town_v2 memory and are re-adapting to the
changed memory; judge at 600/900. If direction stays ~.5, the bottleneck is the language read-out of direction,
not the memory (the pose probe and landmark head both read heading well).

### Language check (user question: is the question language varied enough? does Qwen forget English?)
Honest status: questions come from ~20 fixed templates (2-3 per type), answers are single words; the plan's
"paraphrase with an LLM" step was never done. Measured with tools/lang_check.py on tqa_v4/step900, 16 held-out towns:
* Paraphrase robustness (new phrasings never seen in training, 1024 questions): template .71 vs paraphrase .68.
  Most types hold (order .72/.71, crossings .75/.76, seen .78/.78, crossed .84/.83, side .62/.63, direction .64/.62);
  distance drops .65 -> .51 ("How close are we to the mill?"). One format leak: a before/after question answered "first".
  => the memory→answer mapping mostly transfers to new wording; it isn't keyed on exact sentences.
* General English is destroyed with the adapter on: "capital of France?" -> "right"; "7 times 8?" -> "front-right";
  "two tips for focus" -> "yes". With the adapter disabled, same model + same memory prefix: "Paris", "56", sensible tips.
  The base weights are intact (LoRA only); the adapter has collapsed every input onto the QA answer vocabulary.
Fix planned for the final QA run (tqa_v6): (1) paraphrase pool per type (train on many phrasings; keep a
held-out phrasing set for eval); (2) self-distillation replay: general prompts answered by the base model
(adapter off) mixed into each batch, so the adapter learns to leave non-memory questions alone; (3) report
both paraphrase accuracy and general-English retention as standard metrics.
tqa_v6 implementation (queued after the nav runs):
* data/town_qa.PARA_TRAIN: 4-6 extra phrasings per type (--para 0.5 = half of training questions reworded);
  tools/lang_check.PARA stays disjoint as the held-out phrasing test.
* data/general_prompts.py: 148 general prompts (41 facts/tasks + topic x task grid), disjoint from lang_check.GENERAL.
* --replay 1.0: 8 replay prompts per step, memory prefix from the batch, target = plain base model answer
  (adapter off, NO memory, Qwen default chat prompt, greedy, ≤64 tokens trimmed to a full sentence).
  First attempt took targets with the town prompt + memory prefix: answers were bad ("leap year: 365",
  "boiling point: 0") because the prompt says "single word or number" and the memory tokens (tqa_v4 bridge on
  town_v3 memory) confuse the 0.5B model — so targets must come from the clean base model.
* --system town2: "walk/town questions → one word from memory; otherwise answer normally and helpfully".
  Tools read the run's system prompt via train.phase3_qa.system_for(args) so prompts always match training.
Config: --world tqa_v5 --init_qa tqa_v5, 900 steps, otherwise as tqa_v5. Then tools/lang_check runs on it.

### Demo tooling
User approved installing tools: `uv pip install imageio imageio-ffmpeg` into .venv (bundled ffmpeg, nothing system-wide).
tools/demo_walk.py → MP4 (or GIF): first-person view | town map with true path vs the memory's own pose
estimate (pose head on memory, mapped to world coords from the known start pose) | Q&A from memory every 100 steps
with truth. Preview runs/demo/walk_town3_preview.mp4 (tqa_v4/step900 answers, town_v3 pose): the memory's path
estimate tracks the true path through two river crossings; at step 399 6/8 answers right (misses: church "not seen"
though passed earlier at ~60 m; mill "yes" though never seen). Final videos will use tqa_v6 + nav closed-loop runs.
Demo video choices (user requests): user asked for a video with more correct answers, suggesting a training town.
Declined: with streaming towns there is no memorisation (tqa_v4 train-town .64/.71/.63 vs held-out .66/.74/.68), so
a training town wouldn't look better and would undercut the "never seen this town" claim. Instead scored the demo
question set on 24 held-out towns (tqa_v4/step900): median 70%, best town 7 88% (1 crossing), town 8 86% (2 crossings)
→ town 8 shown, labelled "best of 24 held-out towns". Questions with no defined answer at a checkpoint are not asked.
Video now has: intro card (procedurally generated, first time the AI sees this town), on-screen reminder, and
TL;DR slides at the end (architecture: frames → JEPA-style slot memory → bridge MLP → Qwen2.5-0.5B+LoRA; how
each part learns; results pulled from the run logs; honest limits). Architecture slide says "JEPA-style" because
the world model predicts future pixel frames (not a pure latent-space JEPA) since v4.

### Repository
User asked for a shareable repo. Created `latent-town-memory/` (a git repo inside the project, branch main, first
commit 42ef51c): code, docs (PLAN, JOURNAL, MiniWorld report), figures, demo videos; no data or checkpoints
(runs/ is ~49 GB). README explains the architecture, results with controls, setup/reproduce commands, and how the
model differs from JEPA (started as JEPA in v0; now action-conditioned recurrent slot memory with pixel targets +
privileged aux heads). The copy is produced by `python -m tools.export_repo` (copying, not moving, so running
jobs keep their paths); machine paths in env/godot_client.py become GODOT_BIN + a relative project path.
Re-run the exporter and commit inside the repo after new results (tqa_v6, nav, final videos).
Pushed to https://github.com/sumit-1/latent-town-memory (public, user's request). Commit author switched to the GitHub no-reply address before pushing (repo-local git config) so the personal email isn't published.

### tqa_v5 eval step 600
held-out .59/.71/.71 | shuffled .27/.38/.49 | majority .52/.51/.44 | train towns .58/.65/.64.
vs tqa_v4 final (.66/.74/.68): long-gap split now best ever (.71); in-view lower. Per type (in/out<50/out>=50):
crossed 1.00/.86/.82, crossings .40/.68/.71, seen .68/.83/.79, direction .42/.46/.62, distance .58/.66/.68,
side .64/.74/.65, order .75/.75/.64, bridge_order .77/.82/.70. Direction still ~.5 despite the 7x better pose
memory → the direction bottleneck is the language read-out, not memory. Long-gap crossings/bridge_order improved.

### Blog post
Wrote docs/blog_tokenshark.md (user's blog, tokenshark.ai): a reproduction-grade writeup of everything so far.
Published locally into the website repo as D:\main\tokenshark-website\docs\research\04_latent_town_memory_walkthrough.md (+ 04_latent_town_memory/ assets), registered in zensical.toml nav, research index, homepage, articles index and sidebar. Built cleanly; not deployed.

### Attribution (user request: did we borrow from the LeCun papers?)
Yes, from two papers the user shared on 2026-12-05:
* Balestriero & LeCun, Counterfactual World Models (arXiv:2611.24778): the evaluation protocol (copy baseline
  = their "factual copying", shuffled control → our shuffled memory). Residual reuse itself was not used.
* Ren, Wang, Hoang, Kuang & LeCun, Content–Geometry Tradeoff (arXiv:2611.35007): gated residual predictor
  (gate init 0.1, in every model since v2) and SVReg (v3, dropped). Slowness term / slow slots not used.
Added a "References and What We Borrowed" section (+ BibTeX) to the blog (both copies) and the repo README;
in-text citations at the controls, predictor and v2/v3 rows. Also fixed a stale `--T 500` in the README's town_chat command.
