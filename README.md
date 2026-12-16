# EchoMario

[![tests](https://github.com/fekoester/EchoMario/actions/workflows/tests.yml/badge.svg)](https://github.com/fekoester/EchoMario/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Gymnasium](https://img.shields.io/badge/env-Gymnasium-0081a5.svg)](#earlier-work)
[![PyTorch](https://img.shields.io/badge/PyTorch-world%20model-ee4c2c.svg)](scripts/smw_obj_model.py)

**A Super Mario World player that imagines the future with a learned world model and gets better by learning from
its own attempts.**

EchoMario started as a test of frozen reservoirs (echo state networks) as controllers. It became a research codebase
for playing the real Super Mario World (SNES) on levels the agent has never seen. The current best player does
model-predictive control inside a learned, object-centric world model. It:

1. reads the game's objects and terrain from RAM;
2. imagines 128 button plans 4 seconds ahead with a transformer world model;
3. plays the first button of the best plan, and plans again 0.13 s later;
4. treats things it has (almost) never seen as dangerous;
5. after each attempt at a level, fine-tunes the world model on its own play.

https://github.com/user-attachments/assets/c0a76d96-6d95-4b99-b0b3-11b539a647dd

<p align="center"><em>1-min teaser: YoshiIsland1, a level it never trained on, at attempt 6 after learning from its own
attempts. <a href="https://github.com/fekoester/EchoMario/releases/download/v0.4.0/echomario_brain_view.mp4">Full video</a> (4 min, 1080p): attempt 1 vs attempt 6 on
YoshiIsland1 (0.82, died -> goal) and VanillaDome5 (0.30, stalled -> goal). The dashboard shows the game with the
imagined future (dots: green -> red with the predicted risk of death), the model's input, the transformer's neuron
activity and attention, the 128 imagined plans, the buttons pressed and the learning curve.</em></p>

## Results

Everything below is on fold 0. The world model and the player are trained on 48 levels. Scores are mean progress
(furthest x as a fraction of the level; 1.0 = goal) on the other **16 held-out levels × 2 start points**: 32 episodes
that no model ever trained on. One play of the same player varies by up to ~0.05, so smaller differences are noise.
Every number comes from [docs/world_model.md](docs/world_model.md), which writes up each experiment.

| player | held-out progress | goals / 32 |
|---|---|---|
| imitation students (ridge, CNN, transformer, PPO fine-tuned) | 0.13 - 0.19 | |
| world model = fixed random reservoir + linear readout (resF) | 0.112 | |
| **world-model player**, greedy (ospF / ospFR) | 0.378 / 0.384 | |
| + "unknown = dangerous" (same batch: greedy 0.324, 24 deaths) | 0.346, 17 deaths | 2 |
| **+ learning from its own attempts, attempt 6** | **0.444** (attempt 1: 0.270) | 5 |
| + learning from its own attempts, attempt 7 | 0.426, 7 deaths | **7** |
| upper bound: the same planner with the real game as its model (oracle MPC) | 0.590 | |

**Learning from its own attempts** (`scripts/dev/wm/attempts.sh`). After every attempt at the 16 held-out levels, the
player's own recordings of them (what it did and what really happened) are added to the world model's training data
for one short fine-tune. It never sees a teacher's play of these levels, only its own, like a human retrying a level.
A control arm gets exactly the same fine-tunes without its own recordings:

| attempt | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| learns from its own play (seed 0) | 0.270 | 0.373 | 0.398 | 0.405 | 0.347 | **0.444** | 0.426 | 0.419 |
| learns from its own play (seed 1) | 0.306 | 0.381 | 0.355 | 0.388 | **0.439** | 0.410 | 0.398 | |
| control: same training, no own play (seed 0 / 1) | 0.299 / 0.282 | 0.285 / 0.308 | 0.271 / 0.282 | 0.261 / 0.284 | | | | |

- **It beats the control:** at attempt 4, the learning arm is ahead of the control by +0.145 (se 0.049) on seed 0 and
  by +0.104 (se 0.048) on seed 1.
- **Most of the gain comes early:** the first 2-3 attempts give most of it, then progress levels off around
  0.42-0.44.
- **It learns where new things killed it:** the levels it masters are the ones where it first died at something it
  had never seen (YoshiIsland1 0.01 -> 0.95, VanillaDome5 0.06 -> 0.95, ChocolateIsland3 0.14 -> 0.62).
- **It cannot learn what it never reaches:** on six levels it stalls at the same spot in every attempt without
  dying (L0F, L49, L5A, LEC, DonutPlains3, Bridges1). It never gets past the obstacle, so it never sees what is behind
  it.

### What limits the world model

These findings led to the design above.

- **The planning scheme is sound.** With the real game as its model, the same planner reaches 0.590. An
  AlphaZero-style teacher with a learned proposal network reaches 0.847 on all 64 levels
  ([oracle3](docs/world_model.md#alphazero-style-teacher-oracle3-2026-12-1213)).
- **The gap is the model's judgement of death, not its physics.** A hybrid test let the real game judge parts of the
  same candidate plans:
  - real death verdicts with the model's ground estimate close 75 % of the gap to the oracle;
  - real ground with the model's death verdicts close only 47 %;
  - the plans the player picks have a predicted death risk of 0.10 but really die 45 % of the time.
- **Optimizer's curse.** The planner picks the plan the model is most optimistic about, so it finds the model's
  mistakes. Better imagination (rollout training, more inputs, more data) made the model measurably better without
  improving play.
- **New things kill.** Held-out levels end where objects or tiles appear that are rare in training, and the model
  renames or deletes objects it does not know. Marking them as dangerous helps a little; learning them from its own
  attempts helps a lot.

## How it works

```text
 emulator RAM ──► objects (12 sprites, 10 shots, 20 cluster sprites, 4 blocks: type, position, speed, timers)
                  terrain (22 x 28 Map16 tiles around Mario), Mario's state, frame counter
        │
        ▼
 object world model (scripts/smw_obj_model.py, "sparse": 6-layer transformer, d 256, 5.3 M weights)
   tokens: one per present object + Mario + button + 4 spawn tokens; the terrain = 42 patch tokens every layer
   attends to. Predicts one decision ahead (a button held 4 steps = 0.13 s): alive / dead / goal, Mario's move
   and state, every object's next type, position and speed, new objects.
        │  fed back into itself 30 times
        ▼
 planner (scripts/smw_wm_play.py, ObjPlanner)
   candidates: 128 plans of 30 decisions (the previous plan shifted, 8 mutations of it, every button held,
     sticky random plans), all imagined in one batch on the GPU
   value = ground x survival - 20 x P(dead) + 5 x P(goal), ground capped at 27 tiles
   unknown territory: each imagined decision near a rare object type adds P(dead) 0.5, near a rare tile 0.2
        │
        ▼
 first button of the best plan ──► emulator (scripts/smw_wm_env_server.py) ──► plan again
        │
        └─ after each attempt: record own play (chosen plan + 7 random plans every 2nd decision, real outcomes);
           fine-tune the world model on training data + all own recordings; what it met >= 300 frames counts as known
```

The world model is trained on 13.1 M transitions recorded along an A* teacher's runs on the training levels. At every
2nd decision, 8 plans of 30 decisions are played from the same state in a copy of the game and their real outcomes
recorded (`scripts/smw_wm_collect.py --objects`). Training combines one-step prediction with a short imagined rollout
(`--rollout 1`), so the model learns to continue from its own predictions.

## Getting started

The scripts use two Python environments: `.venv` for the emulator (stable-retro, CPU) and a separate one with a GPU
build of PyTorch. One environment with both works too.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[smw,viz,dev]"                 # emulator, video, tests
pip install torch                               # GPU build for your card (CUDA or ROCm)
```

**ROM.** No ROM, save state or game footage is in this repository. You need a dump of a Super Mario World cartridge
you own: the headerless US ROM, SHA-1 `6b47bb75d16514b6a476aa0c73a683a2a4c18765`. To strip a 512-byte copier header
from a `.smc`: `tail -c 524288 game.smc > smw.sfc`.

```bash
python -m stable_retro.import <dir containing smw.sfc>
pytest tests/test_smw.py                        # skipped when the ROM is missing
```

The 64 levels, their start points and the 4 level folds come from the A* teacher's runs (`runs/smw/astar_v4_dev`:
`scripts/smw_astar_collect.sh`, then `scripts/smw_astar_dataset.py`; see [docs/real_mario.md](docs/real_mario.md)).
Every player and recorder below reads the environment config from `runs/smw/astar_v4_dev/results.json`.

**Packed runs (on the author's machine).** To save disk space, each run folder is stored as a zstd archive:
`runs/smw/<name>.tar.zst` for the folders inside `runs/smw/`, `runs/<name>.tar.zst` for the other folders of `runs/`.
Unpack one in place, e.g. `tar -I zstd -xf runs/smw/astar_v4_dev.tar.zst -C runs/smw`.

### Play with the pretrained player

The [v0.4.0 release](https://github.com/fekoester/EchoMario/releases/tag/v0.4.0) has the world models, the
unknown-territory tables and the video:

| file | what |
|---|---|
| `ospFR.npz` | world model for fold 0, trained on the 48 training levels (attempt 1) |
| `Lft5.npz` | the same after 5 fine-tunes on its own attempts at the 16 held-out levels (attempt 6, 0.444) |
| `unk_base.npz`, `unk_after5.npz` | rare object types and tiles, before learning and after 5 attempts (`--unk-luts`) |
| `echomario_brain_view.mp4`, `echomario_teaser.mp4` | the full video (4 min) and a 1-min teaser |
| `attempts_results.tar.gz` | per-episode results of every attempt of both seeds and the control, with the run logs |

```bash
# one GPU process plans, 15 emulator processes play; results -> <weights>.<tag>.play.json
PYTHONPATH=scripts python scripts/smw_wm_play.py ospFR.npz --obj --workers 15 --plans 128 --cem 0 --mutations 8 \
    --parts test --gain-cap 27 --compile --wide-terrain --unk-p 0.5 --unk-tile 0.2 --unk-luts unk_base.npz --tag a1
```

Useful options:
- `--record-test runs/own/r1` records the attempt for learning;
- `--only-levels YoshiIsland1` plays a single level.

### The brain-view video

```bash
# 1. play one level and keep what the model sees, its activity and its imagined futures (GPU)
PYTHONPATH=scripts:scripts/dev/wm python scripts/dev/wm/brain_record.py Lft5.npz --unk-luts unk_after5.npz \
    --attempt 6 --level VanillaDome5 --noop 0 --out runs/smw/videos/brain/VanillaDome5_0_a6.pkl
# 2. replay it in the emulator and draw the dashboard (several recordings -> one video with title cards)
PYTHONPATH=scripts:scripts/dev/wm:src python scripts/dev/wm/brain_video.py \
    runs/smw/videos/brain/VanillaDome5_0_a1.pkl runs/smw/videos/brain/VanillaDome5_0_a6.pkl \
    --out runs/smw/videos/brain/VanillaDome5.mp4
```

Videos are made from the ROM, so keep them out of git.

### Reproduce from scratch

Run every command from the repository root with `PYTHONPATH=scripts`. GPU steps use the GPU environment, emulator
steps `.venv`. The measured times are on one Ryzen 7 5800X3D + one Radeon RX 7800 XT.

| step | command |
|---|---|
| A* teacher runs, levels and folds | `scripts/smw_astar_collect.sh N`, then `scripts/smw_astar_dataset.py` ([docs/real_mario.md](docs/real_mario.md)) |
| world-model recordings (13.1 M transitions) | `scripts/dev/wm/collect_misc.sh HH:MM WORKERS` -> `runs/smw/obj_misc/train`; the held-out test set with `--part test` |
| world model ospF (3 epochs) | `scripts/dev/wm/frame_train.sh ospF` |
| rollout fine-tune ospFR (50 min) | `scripts/dev/wm/frame_train.sh ospFR --init runs/smw/obj_f0/models/ospF.npz --rollout 1 --epochs 1 --lr 1e-4` |
| planner rules + attempts with learning, both arms, 4 attempts (~7 h) | `scripts/dev/wm/attempts.sh`; report: `scripts/dev/wm/attempts_report.py --per-level` |
| more attempts / another seed | `R=runs/smw/attempts_s1 SEED=1 SKIP_A=1 ROUNDS=8 ARMS=L scripts/dev/wm/attempts.sh` |
| hybrid diagnosis: model vs real judgement (3.2 h) | `scripts/dev/wm/hybrid_play.sh`; report: `scripts/dev/wm/hybrid_report.py` |
| oracle MPC upper bound | `scripts/dev/wm/oracle_mpc.py --plans 24 --parts test` |
| unknown-territory tables for `--unk-luts` | `scripts/dev/wm/export_unk_luts.py --out unk_base.npz [--own DIRS]` |

[docs/world_model.md](docs/world_model.md) gives the command behind every number in it. The training data (RAM-derived
recordings, no images) and all models of this work are backed up in a private data repository.

## Repository layout

```text
scripts/smw_objects.py          objects, terrain and Mario's state from SMW's RAM
scripts/smw_wm_collect.py       world-model recordings (branched plans with real outcomes)
scripts/smw_obj_model.py        object world model (sparse transformer; also the reservoir variant)
scripts/smw_obj_train.py        its trainer (one-step + rollout losses, held-out probe, live progress)
scripts/smw_wm_play.py          model-predictive control player, unknown territory, recording own attempts
scripts/smw_wm_env_server.py    emulator worker for the player
scripts/dev/wm/                 experiments: attempts, hybrid diagnosis, oracle / AZ teacher, death audits, videos
src/echomario/envs/smw_env.py   Super Mario World environment (stable-retro), levels, actions
src/echomario/                  toy platformer, reservoir, PPO, imitation (earlier work)
docs/world_model.md             lab notebook of the world-model work, with all results
docs/real_mario.md              SMW setup, RAM, teachers, reservoir and imitation students on the real game
```

## Earlier work

- **Frozen reservoirs on a toy platformer (0.1-0.3).** This part has:
  - an original procedural platformer (no Nintendo assets);
  - reservoir, GRU, CNN and linear agents on one PPO loop;
  - ridge-regression readouts trained by imitation with DAgger.

  A 3000-neuron frozen reservoir finishes 55 % of unseen gaps levels, where a linear readout of the current frame
  finishes none. See [docs/imitation.md](docs/imitation.md) and the `v0.3-reservoir-imitation` branch. The toy
  environment still works: `gym.make("EchoMario/ToyPlatformer-v0")` after `import echomario`.

  <p align="center">
    <img src="docs/media/imitation_dagger.png" width="640" alt="DAgger curves: finished test levels and mean progress per DAgger iteration">
    <br>
    <em>Imitation with DAgger on the toy platformer: share of unseen test levels finished (left) and mean progress
    (right) per DAgger iteration. Green: 3000-neuron reservoir on the gaps stage. Blue and red: linear readouts of
    the current frame.</em>
  </p>

- **The first real-SMW reservoir agent** has its own repository and paper:
  [fekoester/mario-reservoir](https://github.com/fekoester/mario-reservoir).
- **Students on the real game** (ridge, CNN, transformer, DAgger, PPO) reach 0.13-0.19 on held-out levels, and 0.59
  with an emulator lookahead. Planning inside a learned model is this repository's answer to "lookahead without the
  emulator": see [docs/real_mario.md](docs/real_mario.md) and [docs/world_model.md](docs/world_model.md).

## Notes

- **GPU:** developed on AMD (ROCm). For RDNA1 cards (gfx1010), see [docs/gpu.md](docs/gpu.md); do not set
  `HSA_OVERRIDE_GFX_VERSION` there.
- **Tests:** `pytest -q` runs the toy-platformer, reservoir, PPO and imitation tests (CI: Python 3.10, 3.12, 3.13).
  The SMW tests need the ROM.
- **Legal:** see [docs/legal.md](docs/legal.md). No ROMs, save states, Nintendo assets or game footage are committed.

## Related projects

- [Project write-up](https://fekoester.github.io/projects/echomario/): the world model, the planner, the optimizer's
  curse and the learning-from-attempts results in one article, with the math.
- [mario-reservoir](https://github.com/fekoester/mario-reservoir): reservoir agents that play Super Mario World (SNES)
  in the stable-retro emulator.
- [AERes](https://github.com/fekoester/AERes): attention-enhanced reservoir computing library
  ([arXiv:2312.16503](https://arxiv.org/abs/2312.16503)).
- [ASAERC](https://github.com/fekoester/ASAERC): adaptive-sensing readouts for a 2D PDE reservoir.
- [MC_calc](https://github.com/fekoester/MC_calc): nonlinear memory capacity of a reservoir from its recorded states.

## Licence

MIT, see [LICENSE](LICENSE).
