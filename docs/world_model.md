# A learned world model for real SMW (2026-12-06/07)

Students that imitate a teacher (ridge, CNN, transformer, PPO fine-tuned) reach 0.13-0.19 progress on the 16 held-out
levels of fold 0; the same student with an emulator lookahead (its top buttons played out in a copy of the game) reaches
0.59. The lookahead cannot be used by a standalone player (it needs save / load of the emulator), so the idea here is to
**learn the simulator** and plan inside the learned model: the model imagines the future, the real game is only played.

Everything below is fold 0 (48 training levels, 16 held-out levels), progress = furthest x as a fraction of the level.
"Wide" tests use 16 start delays per held-out level (256 runs), others 2 (32 runs); differences under ~0.03 (wide) or
~0.06 (32 runs) are noise.

## Data

`scripts/smw_wm_collect.py` (CPU, `.venv`): along A* teacher runs (with short student detours), every 2nd decision
8 plans of 30 decisions (4 steps each = 4 s) are played from the same state in a copy of the game and their real
outcomes recorded: status per decision (alive / dead / goal-or-door), ground gained, Mario's dx / dy, and 8 future
frames (decisions 1, 2, 3, 4, 6, 8, 12, 16). Frames are stored losslessly packed (13-bit cell pattern, int8 sprite
speeds, 19 scalars; ~1.9 KB per frame).

| Set | What | Branch points |
|---|---|---|
| `wm_f0/train`, `test` | A* runs + detours, training / held-out levels | 50.5k / 10.1k |
| `op1`, `op2` | on-policy: the world-model planner plays training levels, its chosen plan + 7 random plans are branched | ~24k / ~23k |
| `mut/train` | mutated training levels (`--mutate`: pits, walls, steps, enemies cut into the level), lookahead driver | ~68k (547 files) |

The held-out levels are never mutated and never played for data (`--mutate` refuses `--part test`).

## Model

`scripts/smw_world_model.py`: 30 context frames (one token each: small CNN over the 22 x 28 grid + scalars) and 30
action tokens (button + time slot) in one transformer (d 256, 6 layers). Context tokens see only the context, so the
context is computed once for all plans from the same state; action token k sees the context and actions 1..k. Heads:
status (3 classes per decision), motion (gain, dx, dy), and a frame decoder (token + newest context frame, small conv
U-Net) for the stored future frames. Trainer `scripts/smw_wm_train.py` (GPU, `~/venvs/rocm`): all data preallocated on
the GPU (sprite speeds in pinned CPU memory), ~5-6 batches/s of 32 branch points x 8 plans.

## Planner

`scripts/smw_wm_play.py` (GPU process) + `scripts/smw_wm_env_server.py` (emulator processes, `.venv`): model-predictive
control. Every decision: candidates = previous best plan shifted + mutations of it + every button held + sticky random
plans (256), optionally CEM rounds; value = (1 - P(dead)) x ground - 20 x P(dead) + 5 x P(goal) at decision 30; play
the first button, re-plan. Options: ensembles (`a.npz,b.npz`, `--risk`), the imitation student as a prior on the first
button (`--student`, `--prior W`: + W x (q - max q) tiles), stall mode (`--stall-steps`, `--stall-death-cost`,
`--stall-noise`).

## Results

Offline, held-out levels (`test:` line of the trainer; Brier score of P(dead) by decision 8 / 30, plan = the plan the
model picks among the 8 recorded ones, how often it really dies; random 0.564, best of 8 0.143):

| Model | Data | Brier@8 | Brier@30 | Picked plan dies |
|---|---|---|---|---|
| wm1 | train | - | - | 0.31 |
| wm_op2 | wm1 fine-tuned on + op1 + op2 | 0.139 | 0.243 | 0.398 |
| base (from scratch, 6 ep) | train + op1 + op2 | 0.125 | 0.193 | 0.323 |
| spatial (+ 42 patch tokens) | same | 0.131 | 0.197 | 0.336 |
| reg (dropout 0.1, wd 0.05) | same | 0.127 | 0.197 | 0.326 |
| wmall_s0 (3 of 5 epochs, killed) | + mutated levels | 0.115 | 0.197 | 0.338 |
| wmall3 (3 epochs) | + mutated levels | 0.122 | 0.209 | 0.328 |

**Predicting only the changes** (`scripts/dev/wm/change_test.sh`, all data, 3 epochs each; 98-99% of cells stay the
same once the view is shifted with Mario, so a plain frame loss mostly rewards copying):

| Variant | Brier@8 | Brier@30 | frame@1 / @8 | changed cells @1 / @8 | Picked plan dies |
|---|---|---|---|---|---|
| A: plain frame loss | **0.116** | **0.184** | 0.855 / 0.692 | 0.404 / 0.365 | 0.327 |
| B: changed cells weighted x31 (`--change-w 30`) | 0.120 | 0.189 | 0.823 / 0.670 | 0.531 / 0.435 | 0.334 |
| C: B + decoder starts from the shifted old frame (`--align-base`) | 0.117 | 0.191 | **0.941 / 0.887** | **0.636 / 0.635** | 0.333 |

Change-based decoding makes the imagined frames much better (C gets 64% of the changing cells right 8 decisions ahead,
A 37%) but the death prediction does not improve at all: the frame decoder is not where the danger judgement comes
from, so better pictures do not make a better planner. Wide play (held-out 256 runs / training 96 runs):

| Player | Held-out | Died | Training |
|---|---|---|---|
| A alone / prior 15 | 0.083 / 0.174 | 0.58 / 0.95 | 0.151 / 0.302 |
| C alone / prior 15 | 0.092 / 0.174 | 0.62 / 0.97 | 0.168 / 0.297 |

A and C (all data, best offline Brier so far) play *worse* alone than the earlier models (0.15): more cautious, they
die less but get stuck; with the prior they equal the others. A small gain in average Brier does not carry over to play.

On known levels (validation) the same models reach Brier@30 ~0.095: the gap is generalisation to new levels.
Fine-tuning round after round overfits (held-out metrics peak after ~2 epochs); training from scratch on all data is
better. Architecture and regularisation make no difference; data does.

Play (wide, held-out 256 runs / training 96 runs):

| Player | Held-out | Died | Training |
|---|---|---|---|
| Student alone (r4ei2fast, per-step) | 0.175 | | 0.328 |
| wm_op2 alone | 0.153 | 0.71 | 0.230 |
| wm_op2 + student prior 4 / 8 / 15 | 0.184 / 0.168 / 0.195 | 0.90-0.97 | 0.281 / 0.317 / 0.344 |
| base alone / prior 15 | 0.153 / 0.176 | 0.82 / 0.94 | 0.238 / 0.283 |
| base, stall mode, alone / prior 15 | 0.153 / 0.182 | | 0.272 / 0.307 |
| ensemble base + spatial, alone / prior 15 | 0.126 / 0.188 | | 0.224 / 0.300 |
| wmall3 (+ mutated levels), alone / prior 15 | 0.150 / 0.163 | 0.86 / 0.98 | 0.245 / 0.290 |
| **Oracle: same planner, real game as model** (24 plans, 32 runs) | **0.590** (22% goals) | 0.09 | |
| Emulator lookahead (student top 10, 120 steps) | 0.589 | | 0.715 |

The world model alone avoids death better than the student (71-82% vs 96% of runs end in death) but gets stuck
(28% of runs end after 300 steps without progress); the student prior trades that caution for progress. Nothing
beats ~0.19 on held-out levels yet.

## Object-centric world model (owm1, 2026-12-07)

`scripts/smw_objects.py` reads every object from RAM (Mario's state; 12 sprite slots with type, status, the game's
property bytes, position, speed; projectiles, Boo rings, bounce blocks; terrain as Map16 tile ids);
`scripts/smw_obj_model.py` makes each a token and predicts the change over one decision; rollouts feed the predictions
back in (terrain = start view shifted). Data `runs/smw/obj_f0` (5h collection, 8.6M training transitions); owm1:
d 256, 6 layers, 3 epochs, batch 512 (2.9 h).

All held-out levels (`scripts/dev/wm/obj_eval.sh`, 17.3k branch points; the trainer's own test line in this run
covered only Bridges1, fixed since):

| Model | Brier@8 | Brier@30 | Picked plan dies (random / best) |
|---|---|---|---|
| grid A (all data) | **0.116** | **0.184** | **0.327** (0.564 / 0.143) |
| owm1, imagined 30 decisions | 0.126 | 0.281 | 0.465 (0.552 / 0.131) |
| owm1_R (owm1 + 1 epoch rollout training) | **0.105** | 0.214 | 0.394 (0.552 / 0.131) |

One decision ahead it is accurate (status 98%, Mario's movement 2.2 px, sprites 6 px off), 8 ahead close to the grid
model, but its own predictions fed back for 30 decisions drift (Brier@30 0.28): errors compound.

**Rollout training** (`--rollout 1 --init owm1.npz`, `scripts/dev/wm/rollout_ft.sh`): a pool of 512 plans is rolled
forward on the model's own predictions (as the planner does); each imagined step is trained against the real next
decision, with Mario / sprite movement targets measured from the imagined positions (so drift is corrected), one
rollout batch per teacher batch, lr 1e-4, 2.2 h. At the start the death loss on imagined states was 0.14 vs 0.005 on
real ones. Result: Brier@8 0.126 -> 0.105 (better than the grid model), Brier@30 0.281 -> 0.214, picked plan dies
0.465 -> 0.394. The control with the same number of updates and no rollouts (owm1_C, 2 epochs) stays at owm1's level
(0.129 / 0.284 / 0.469): the gain comes from the rollouts, not from more training.

**More rollout training does not help** (owm1_R2, `scripts/dev/wm/rollout_more.sh`: from owm1_R, constant lr 5e-5,
16k fixed held-out plans scored every quarter epoch, `owm1_R2_curve.png`): held-out Brier@30 0.216 at the start,
then 0.222 / 0.230 / 0.222 / 0.218, training-level (val) Brier@30 0.115 -> 0.122; training losses flat (imagined-state
status loss 0.060 vs 0.009 on real states). Stopped after one epoch without gain.

**Play noise is as large as the effect.** The same owm1_R weights played again (owm1_R2_best = owm1_R, max weight difference 0): 0.265 instead of 0.176; only 2 of 32 episodes identical, mean |difference| per episode 0.099 (owm1 vs owm1_R: 0.135). Candidate plans are random and episodes are batched in a varying order, and one different choice changes the whole run (YoshiIsland1 0.09 -> 0.62, LE7 0.46 -> 0.92). So single 32-episode play tests cannot tell these models apart; comparisons need repeated runs. First run: owm1_R 0.176 vs owm1 0.253; paired difference
-0.077 (se 0.038), worse on 17, better on 8. It dies earlier (YoshiIsland1 0.68 -> 0.09, DonutPlains3, L16, Bridges2,
LE7 start 0 from a finish to 0.46), better on ChocolateIsland3 (0.43 -> 0.62) and L54. Better imagined Brier and
better choice among the recorded plans again did not mean better play: the planner's candidates (mutations of its own
best plan) are not the recorded plans, and it may find the new model's errors.

**Diagnosis, step 1** (`scripts/dev/wm/obj_gain_check.py`, 24 held-out files, 42k recorded plans, the planner's value
(1 - pd) * gain - 20 * pd on each branch point's 8 plans):

| Model | predicted gain (real 6.1 tiles) | gain bias (survivors) | Brier@30 | value-picked plan dies (real gain) |
|---|---|---|---|---|
| owm1 | 6.8 | -1.1 | 0.278 | 0.481 (8.5) |
| owm1_R | 10.0 | +1.0 | 0.206 | **0.362 (11.9)** |
| owm1_C | 6.8 | -1.2 | 0.279 | 0.473 (8.7) |
| best real plan of 8 | | | | 0.148 (14.7) |

On recorded plans owm1_R is better in everything, including the planner's own value. But in play the chosen plans'
predicted gains were 40-45 tiles for owm1_R (owm1 20-30), while no recorded 30-decision plan gains more than ~26.4
tiles (full run): the planner picks plans whose imagined run is impossible, i.e. it exploits the model's errors on its
own candidates (mutations of its best plan, constant buttons), which recorded random plans don't show.

**Diagnosis, step 2: the planner picks the model's mistakes** (`scripts/dev/wm/audit_play.sh`: held-out play with
`--audit`, every chosen plan also played out in a copy of the real game; `audit_report.py`):

| Chosen plans | owm1 (2926) | owm1_R (1904) |
|---|---|---|
| predicted P(dead) / real | 0.021 / **0.507** | 0.177 / **0.560** |
| predicted / real ground (tiles) | 19.0 / 9.7 | 21.3 / 9.2 |
| predicted ground impossible (> 27 tiles) | 22% | 39% |
| really deadly chosen plans predicted P(dead) < 0.2 | 97% | 59% |
| last 8 decisions before a death: predicted P(dead) / real | 0.18 / 0.90 | 0.28 / 0.94 |

On random recorded plans the same models are calibrated (owm1: mean P(dead) 0.597 vs real 0.577). Among the 128
candidates the planner takes the one with the best predicted value, i.e. the one the model is most wrong about
(optimiser's curse / model exploitation): half of the chosen plans really die while the model says 2%, and their
predicted ground is twice the real one. This, not the average accuracy, is the gap to the oracle planner (0.590).
It also explains why offline Brier on recorded plans does not predict play. owm1_R is less overconfident but still
far off. The audit numbers (thousands of chosen plans) are a much steadier measure than play progress.

Play, all runs so far (held-out, 32 episodes each): owm1 0.253, 0.265 (mean 0.259); owm1_R 0.176, 0.265, 0.206 (mean
0.216); paired per episode owm1_R - owm1 = -0.044 (se 0.028): not significant.

Fix candidates: train on the planner's own chosen plans with their real outcomes (on-policy data: exactly the
distribution where the model fails), pessimism (ensemble disagreement as a penalty), a cap on imagined ground.

**On-policy fine-tuning (owm1_P, 2026-12-08): no effect.** owm1 played training levels for 4.7 h
(`scripts/dev/wm/onpolicy_obj.sh`, plain + mutated levels) and recorded every 2nd decision its chosen plan + 7 sticky
plans with objects: 307 files, 2.9M object frames. Its chosen plans there: predicted P(dead) 0.02 vs real 0.41
(plain) / 0.53 (mutated). owm1 fine-tuned 2 epochs on old + on-policy data:

| | owm1 | owm1_P |
|---|---|---|
| training-level val Brier@30 | 0.206 | 0.19 |
| held-out Brier@30 (all plans) | 0.281 | 0.288 (best probe 0.277) |
| audit, chosen plans: predicted / real P(dead) | 0.021 / 0.507 | 0.020 / 0.559 |
| audit, chosen plans: predicted / real gain (tiles) | 19.0 / 9.7 | 19.7 / 10.9 |
| held-out play | 0.253, 0.265, 0.276 | 0.233 (audit run) |

Only 1 in 8 recorded plans is a chosen one, and the planner re-optimises against the new model: it again finds the
plans the model is wrong about. More data of this kind does not close the gap; the planner itself has to distrust
the model (ensemble disagreement as a penalty, a cap on imagined gain).

**Cautious planner (2026-12-08).** `smw_wm_play.py --obj` takes several comma-separated models: each imagines every
plan, the value uses P(dead) mean + risk * std and ground mean - risk * std over the models, and `--gain-cap` caps
imagined ground (real ground over 30 decisions is at most ~27 tiles). Offline (`scripts/dev/wm/cautious_check.py`,
42k recorded held-out plans, value picks 1 of 8 per branch point; real: random plan dies 0.577, best plan 0.148):

| Planner value | picked plan dies | real gain |
|---|---|---|
| owm1 | 0.481 | 8.5 |
| owm1_R | **0.362** | **11.9** |
| owm1 + owm1_R, risk 0 / 1 / 4 | 0.411 / 0.445 / 0.420 | 9.8 / 8.3 / 8.8 |
| owm1 + R + P + C, risk 0 / 1 / 4 | 0.427 / 0.455 / 0.354 | 9.0 / 7.6 / 10.1 |
| gain cap 27 (any of the above) | +0.003 to +0.007 | about the same |

The ensemble members are fine-tunes of owm1, so their disagreement is small and noisy; only risk 4 helps. With 8 random
candidates the cap has nothing to do. The exploitation happens when the planner searches 128 plans, so the audited
plays decide (`scripts/dev/wm/cautious_play.sh`: owm1 + cap 27, owm1_R + cap 27, 4-model ensemble risk 4 + cap 27).

Audited held-out plays (32 episodes each):

| Planner | prog | chosen plans: predicted / real P(dead) | predicted / real gain |
|---|---|---|---|
| owm1 | 0.253, 0.265, 0.276 | 0.021 / 0.507 | 19.0 / 9.7 |
| owm1 + gain cap 27 | 0.247 | 0.024 / 0.529 | 20.4 / 11.8 |
| owm1_R | 0.176, 0.265, 0.206 | 0.177 / 0.560 | 21.3 / 9.2 |
| owm1_R + gain cap 27 | 0.252 | 0.160 / 0.524 | 20.0 / 9.5 |
| owm1 + R + P + C, risk 4, cap 27 | 0.210 (died 0.62) | 0.035 / **0.303** | 9.1 / 6.2 |
| **owm1 + owm2 + owm3 (independent), risk 1, cap 27** | **0.331** (died 0.66) | 0.027 / 0.379 | 13.8 / 8.9 |
| owm1 + owm2 + owm3, risk 2, cap 27 | 0.307 (died 0.66) | 0.050 / 0.366 | 12.6 / 8.1 |

The fine-tune ensemble at risk 4 is much more careful: its chosen plans really die 30% instead of 51%, episodes die 62% instead of ~85%, impossible predicted gains drop from 22% to 5%. But it is too timid: real gain per plan 6.2 instead of 9.7 tiles, more episodes run out of time, progress 0.210 vs 0.265 (paired -0.055, se 0.033). The gain cap changes nothing: the chosen plans' death is still predicted near 0. The blind spot is P(dead), not the
ground. The three owm1_P runs (audit, p2, p3) were identical episode for episode, while owm1's runs differ: repeat
runs are not always independent samples, so the source of the run-to-run variation is still open.

The independent ensemble (owm2, owm3: below) is the first planner that plays better than owm1: risk 1 gives 0.331
(paired vs owm1 +0.067, se 0.039; 4 of the 32 episodes reach the goal: goal 0.062) with chosen plans dying 38% instead
of 51% while still moving 8.9 tiles per plan. Single runs; repeats and risk 0.5 / 4 are running
(`ens3_r1b`, `ens3_r05`, `ens3_r4`). The death prediction of chosen plans is still far off (0.03 vs 0.38): the gain
comes from avoiding plans the models disagree on, not from seeing the danger.

Independent ensemble members (`scripts/dev/wm/train_seeds.sh`): owm2 and owm3 from scratch with other seeds (other
initial weights and another random 5M-frame subset; `smw_obj_train.py --seed` now also picks the data subset),
2 epochs each; then the offline ensemble check and an audited play with the best independent ensemble.


### Speed of the object-WM planner and the sparse model (2026-12-08)

Imagining 128 plans x 30 decisions per episode, one model, clean GPU (RX 7800 XT), ms per episode-decision
(`scripts/dev/wm/bench_sparse.py`: wall vs GPU-kernel time, kernels and syncs per step, top kernels):

| Version | 1 episode | 8 episodes | 32 episodes |
|---|---|---|---|
| original (slot model, math attention, casts every step) | 511 | 566 | |
| slot model + flash attention + pure fp16 | 244 | 203 | 190 |
| sparse model, packed tokens, eager | 210 | 78 | 80 |
| sparse, packed, `torch.compile` | 69 | 54 | 58 |
| **+ own Triton attention kernel, terrain once per distinct view** | **68** | **33.6** | **35.7** |

- Flash attention: PyTorch on ROCm used the math fallback for RDNA3 (60% of GPU time); `scripts/rocm_fast.py` sets
  `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` before torch is imported. Statistically identical (40k held-out plans).
- Pure fp16 weights in the planner (`--fp32` for the old path, bit-identical), one autocast region per rollout.
- Sparse model (`--arch sparse`): only ~3 of the 46 object slots are occupied on average; tokens are Mario, the
  button, the present objects and 4 spawn tokens, packed without padding (norms, projections and MLP only on real
  tokens, attention on a masked per-row grid). The terrain is a fixed reference: its LayerNorm affine is folded into
  every layer's key/value weights, so all layers' terrain keys/values are one matrix product. Per-plan object budgets
  fixed per rollout (no GPU->CPU sync per step); a rollout whose imagined spawns overflow is redone exactly.
- `--compile`: `torch.compile` of one rollout step (dynamic shapes; compiled kernels cached on disk).
- Tried and dropped: HIP graph capture (segfaults), prefix sharing of plans (13%), split attention (slower compiled).
- Own attention kernel (`scripts/obj_attn_kernel.py`, Triton, planner only): one program per (plan, head) reads
  queries/keys/values straight from the packed tokens and the terrain keys/values of the plan's view by index; one
  fp32 softmax over both. Terrain views deduplicated by a 64-bit hash of the tiles (from 512 plans per batch; ~220
  distinct views among 1024 plans after 6 imagined steps). A plan's heads run adjacently (1.57 -> 0.86 ms per call).
  Custom op, so torch.compile keeps it opaque. Used from 256 plans per batch. Statistics on 42k held-out plans
  unchanged (Brier@30 0.2710 fp32 reference, 0.2720 compiled + kernel).
- Now at 32 episodes: token matrix products ~50% of GPU time (real work), gathers 13%, the kernel 13%. Further gains
  need fewer tokens (e.g. Mario + button as one token, one spawn token instead of 4, smaller object budget margin).

Sparse vs slot model on all held-out plans (same seed / data / epochs as owm2; trains 6.4-6.9k transitions/s vs 2.4k):

| | Brier@8 | Brier@30 | Mario move err | sprite move err | picked plan dies |
|---|---|---|---|---|---|
| owm1 (slot, 9M frames, 3 epochs) | 0.126 | 0.281 | 2.2 px | 6.0 px | 0.465 |
| owm2 (slot, 5M, 2 epochs) | 0.129 | 0.285 | 2.6 px | 6.6 px | 0.457 |
| osp2 (sparse, 5M, 2 epochs, 42 min) | 0.132 | **0.278** | 2.6 px | 7.1 px | 0.459 |

**Play** (owm1, MPC with 128 plans, 8 mutations, no CEM, no student prior; `owm1.std.play.json`):

| Model | Held-out prog | died | Training-level prog |
|---|---|---|---|
| grid A alone | 0.083 | 0.58 | 0.151 |
| grid A + student prior 15 | 0.174 | 0.945 | 0.302 |
| **owm1 alone** | **0.253** | 0.906 | **0.454** (2 goals) |
| owm1_R alone (2 runs of the same weights) | 0.176 / 0.265 | 0.906 / 0.844 | |
| oracle (real game as model) | 0.590 | | |

The object model plays best of all world models so far without any prior, although its offline Brier@30 was worse
than the grid model's: offline averages again do not predict play.

### Imagination drift and missing inputs (2026-12-09/10): ospA, ospB

**Drift** (`scripts/dev/wm/arch_diag.py`): one step is accurate (~2 px), but imagined rollouts drift: osp1's Mario was
33 px off after 8 decisions (~1 s) and 106 px after 30, mostly vertically, with heavy tails (median 6 px after 4
decisions, worst 10% 45 px). Sparse and slot models are equal on every one-step split. What reduced it:

| Change | Effect |
|---|---|
| Mario's in-tile position from his summed movement in rollouts (`SNAP_SUB`, no retraining) | osp1 drift @30 119 -> 106 px; planner check Brier@30 0.275 -> 0.269, picked plan dies 46.4 -> 45.5% |
| Mario movement / state losses x10 (`--w-move 10 --w-mcont 10`; a 2 px error cost ~0.002 before) | median Mario drift @8 -1/3 (quick runs, 2 seeds); sprite weights x10 worse |
| All 15.9M training transitions instead of 8.6M (compact frames: int16 positions + uint8, -35% memory, on the GPU) | ospA (with x10): median drift @8 15.6 -> 4.8 px, @30 66 -> 36; Brier@8/30 0.122/0.279 -> 0.105/0.255 |
| Previous button as input (`--prev-act`): a jump needs a fresh B press (on the ground with B: 99.2% jump after a decision without B, 4.4% after one with B) | ospB: picked plan dies 42.4 -> 39.4% (full held-out), median drift @8 4.8 -> 3.7 px |
| 2 more epochs on the same data (ospA2) | nothing (converged) |
| Wide terrain (`--wide-terrain`: 32 x 72 maps stitched from all recorded frames of a branch, 99.98% consistent; RAM read in play) | training on it: no gain in quick runs; at inference it helps a little (drift @30 -3%) |

**Input audits** (held-out / train recordings, no model): `input_audit.py` (previous button, terrain window: tiles near
Mario unknown in 27% of plans after 30 decisions, despawns at a fixed distance behind Mario, timers only `> 0`),
`determinism_audit.py` (Mario's movement is determined by the inputs: identical inputs differ > 2 px in 0.6% of
cases), `sprite_determinism.py` / `sprite_misc_pairs.py` (sprites are not: 18% of identical recorded sprite states
move differently; the frame counter $14 and some per-sprite RAM tables explain about a quarter of it; recorded since
2026-12-10 in `sprites_misc` / `misc`, inputs `--frame-input` / `--spr-misc`). `drift_breakdown.py`: the worst 10%
of rollouts come from sprites near Mario (60% of the tail), Mario leaving the start window (25%), water (median 28 px:
a systematic +0.56 px per decision bias while swimming) and climbing (rare, 120 px).

**Play** (held-out, 32 levels, planner passes the previous button, wide RAM terrain, compiled, gain cap 27):

| Planner | Runs | Mean | vs owm1 (paired) |
|---|---|---|---|
| owm1 | 0.253 / 0.265 / 0.276 | 0.265 | |
| slot ensemble owm1-3, risk 1 | 0.331 / 0.342 | 0.337 | +0.072 (se 0.034) |
| **ospB alone** | 0.342 / 0.372 | **0.357** | +0.092 (se 0.037), better on 17 / worse on 7 |
| **ospA + ospB, risk 1** | 0.366 | **0.366** | +0.101 (se 0.046); goal 6.2%, chosen plans die 38% |
| ospA + ospB + ospB2 (seed 1), risk 1 | 0.304 | 0.304 | +0.039 (se 0.032); chosen plans die only 32% but gain 9.7 tiles: too timid |

**More inputs tested (quick runs, 2 seeds each):**

| Input | Result |
|---|---|
| frame counter $14 (`--frame-input`, recordings with the extra RAM fields; +8 per imagined decision) | **drift @30 -15% for Mario (132.8/132.5 -> 113.8/112.3 px) and sprites (237/239 -> 203/204)**: adopted |
| 22 per-sprite RAM tables (`--spr-misc`, held constant in rollouts) | sprite drift worse (stale in imagination) |
| level-wide flags: water level, layer 2 (`--level-flags`) | overall worse; swimming better on one seed only: not adopted |
| sprite timer values (`--timer-vals`) | mixed on one seed |

The frame counter needs recordings that contain it: `scripts/dev/wm/collect_misc.sh` -> `runs/smw/obj_misc`
(13.1M transitions recorded 2026-12-10); a full model on them: `scripts/dev/wm/frame_train.sh` (ospF).

**Same-data test at full scale** (`scripts/dev/wm/frame_ctrl.sh`: ospF vs ospF0 = identical recordings, seed, split
and settings, only without the frame counter; 3 epochs, ~80 min each):

| | ospF0 (without) | ospF (frame counter) |
|---|---|---|
| Mario drift @16 / @30 (40 new held-out files) | 46.9 / 84.6 px | **42.5 / 82.6** |
| Sprite drift @16 / @30 | 116.4 / 171.3 px | **104.9 / 158.5** |
| Training probes: picked plan dies | **36.4%** | 44.3% |
| Play (held-out, 2 runs) | 0.363 / 0.350 = 0.357 | 0.398 / 0.348 = **0.373** |
| Play vs owm1 (paired) | +0.092 (se 0.037) | +0.108 (se 0.036) |
| Goals reached (of 32 runs) | 1 / 1 (YoshiIsland1) | **4 / 4** (YoshiIsland1, VanillaDome5, LE7: 3 of the 16 levels) |

The frame counter makes the imagination 5-10% more accurate at full scale; in play it is +0.016, within noise.
ospF has the best mean play so far (0.373).

**Contacts with sprites in one step** (`scripts/dev/wm/interaction_audit.py`, all 54 held-out obj_misc files, 400k
transitions; tags from what really happened during the decision): contacts are rare and mostly right. Stomps are 0.2%
of the decisions (Mario's y error 4.2 px vs 0.7 px with no sprite near; the upward bounce is real in 68%, predicted in
76%; the stomped sprite's new status is right in 53%), deaths 2.7% (mean P(dead) 0.77 on the real death steps), kicks /
carries 0.4%, hits that do not kill ~0. Sprites within 48 px (29% of the decisions) make 43% of Mario's summed
one-step error (0.7 / 1.6 px x / y vs 0.4 / 0.7 px clear), and the near sprites' own one-step error is 5.2 px, twice
Mario's. ospF and ospF0 are equal. So the 60% of the drift tail with sprites near is not a missed contact rule in one
step but sprite motion that compounds over the rollout (sprite drift @30 158 px vs Mario 83 px).

**Where ospF dies in play** (`trace` of both runs: P(dead) of the chosen plan over the last 8 decisions): 21-22 of 32
runs die, the oracle 3 of 32. Deaths come at the same spots in both runs (LE8 at 0.34-0.36, LEC 0.20, Bridges1 0.07,
L4B 0.07, L16 0.16, ChocolateIsland2), so they are systematic. Two kinds: (a) the chosen plan's P(dead) jumps from ~0
to ~1 three decisions before the death and stays there (every candidate dies: the danger was seen too late, e.g.
Bridges1, LE8, LEC, ChocolateIsland2); (b) it stays below 0.2 until the death (the death is not imagined at all, e.g.
Bridges1 run 2, L4B, L54, L0F). Mean P(dead) 8..1 decisions before death: 0.03 0.00 0.05 0.04 0.14 0.32 0.42 0.62;
in 86% of deaths it was below 0.3 four decisions (~0.5 s) before. Progress (furthest x) rather than deaths is the
score, so a more careful planner only counts if it also gets further.

**Death-spot audit** (2026-12-10; `smw_wm_play.py --save-deaths` keeps the emulator state, objects and chosen plan of
the last 12 decisions of every death; `scripts/dev/wm/death_play.sh`, then `death_real.py`: 128 candidate plans built
like the planner's played in the real game from 12 ... 1 decisions before each death; `death_model.py`: the same plans
imagined by the model). ospF, 4 held-out plays (0.398, 0.348, 0.376, 0.390: mean 0.378), 43 deaths (23 with a sprite
within 32 px at the death, 20 pits / other):

| Decisions before death | 12 | 10 | 8 | 6 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|---|
| Avoidable (a candidate survives 30 decisions) | 90% | 90% | 83% | 79% | 56% | 49% | 30% | 16% |
| Candidates that survive | 23% | 20% | 16% | 13% | 10% | 7% | 3% | 3% |
| Model's pick dies (avoidable spots) | 100% | 95% | 89% | 82% | 88% | 95% | 100% | 100% |
| Model P(dead): dying / surviving plans | 0.49 / 0.29 | 0.46 / 0.26 | 0.52 / 0.29 | 0.55 / 0.31 | 0.67 / 0.32 | 0.74 / 0.32 | 0.77 / 0.39 | 0.83 / 0.52 |
| AUC (dying vs surviving, 0.5 = blind) | 0.60 | 0.58 | 0.62 | 0.65 | 0.65 | 0.70 | 0.72 | 0.49 |
| Chosen plan: model P(dead) / really dies | 0.07 / 90% | 0.03 / 93% | 0.02 / 93% | 0.02 / 86% | 0.09 / 95% | 0.36 / 98% | 0.48 / 100% | 0.69 / 100% |

Nearly every death was avoidable 1.5 s before (LEC is the exception: no candidate survives even 12 decisions
before), but the model barely tells the dying plans from the surviving ones (AUC 0.6), and the planner picks exactly
the plans the model wrongly believes safe (P(dead) 0.02-0.07, real 90%). Along the chosen plan from 12 decisions
before, imagined Mario is 19 px off after 4 decisions and 29 px after 8, the sprite nearest to him 36 / 72 px, and
the imagined P(dead) per decision stays ~0 up to the real death.

**Why imagined sprites are wrong** (2026-12-10):
- Frozen inputs (`sprite_stale.py`): in rollouts the sprites' blocked bits, state byte and timers are held at their
  start values (25% of the state bytes really change within 8 decisions). Writing the real values in at every step
  lowers sprite drift only ~8% (113.8 -> 105.5 px after 16 decisions): a minor cause.
- One step is already wrong (`sprite_onestep.py`, 898k held-out sprite steps): a sprite's own movement per decision
  is 5.2 px off, no better than "keeps its current speed" (5.0 px; next x speed 2.76 vs 0.59 off). Line-guided
  platforms, chainsaws and ropes (0x63-0x65), Boo Blocks (0xAF), Rip Van Fish (0x3D) are the worst: e.g. 0x64 barely
  moves (0.45 px) but is predicted 5.7 px off.
- Unknown types: on held-out files of the training levels the sprite one-step error is 2.4 px, on the held-out
  levels 7.4 px. 11.6% of the held-out levels' sprite frames have types never seen in training (0xBF Mega Mole,
  0x64 rope, 0xAF Boo Block, 0xAE Fishin' Boo, 0x52 ghost-house hole) and 13.5% types seen < 0.1% of the time
  (0x65 chainsaw, 0x3D Rip Van Fish). Their type embeddings are untrained, and in rollouts they even turn into known
  types.
- `--own-motion` (sprite head predicts corrections: next speed = speed + output, own movement = speed x 8 frames +
  output, relative movement = own - Mario's predicted movement): quick runs (100 files, 2 seeds) own error 6.2 ->
  5.8 / 6.7 -> 6.0 px, x speed error halved (4.0 -> 1.9), still worse than "keeps its speed".
- `--type-drop 0.1`: an "unknown type" embedding, used for types seen < 2000 times and for 10% of the sprites in
  training; in rollouts an unseen type keeps its number (`type_sweep.sh`; fair baselines on the same files:
  `base_sweep.sh`, the morning frame_s* runs had a smaller obj_misc).

Quick runs on identical files (seed 0 / seed 1):

| | baseline | own motion + unknown type |
|---|---|---|
| sprite own movement, one step (held-out) | 6.56 / 6.91 px | **5.34 / 5.17 px** |
| next x speed error | 3.71 / 4.39 | **1.17 / 1.63** |
| sprite drift @8 / @30 | 86 / 245, 86 / 251 px | 82 / 236, 87 / 245 px |
| Mario drift @8 | 44.5 / 41.6 px | 44.7 / 51.5 px |
| death spots: AUC 12 decisions before | 0.60 / 0.63 | 0.64 / 0.59 |

(unknown type alone, seed 0: one step 5.82 px, Mario drift @30 130 vs 140 px, AUC 0.67.) One step gets 20-25%
better, the imagination over many decisions hardly changes, and neither does the judgement at the real death spots:
the drift is compounding (the model is trained on real states only, never on its own imagined ones), not one-step
accuracy. (The full-scale ospOT run, `chain_ot.sh`, was stopped at 25%: the quick runs already answer it.)

**Property-byte embedding** (`--prop-embed`, Felix's idea: a shared part per kind of sprite + small per-type
corrections; identity = MLP of the 6 property bytes + a zero-initialised per-type embedding with weight decay 0.1,
dropped like `--type-drop`; `prop_sweep.sh`, with `--own-motion --type-drop 0.1`). Sprite own movement, one step,
seed 0 / 1 (px):

| | baseline | unknown type | property embedding | "keeps its speed" |
|---|---|---|---|---|
| unseen types (BF 64 AF AE 52; 9% of held-out sprite steps) | 10.5 / 11.6 | **5.2 / 4.2** | 5.6 / 5.4 | 1.7 |
| rare (65 chainsaw, 3D Rip Van Fish; 12%) | 12.5 / 12.6 | 11.9 / 10.1 | **10.4 / 9.9** | 10.6 |
| common (79%) | 5.0 / 5.3 | 4.1 / 4.3 | 4.4 / 4.3 | 4.4 |
| Mario drift @30 | 140 / 131 | 140 / 153 | 159 / 163 | |
| death spots AUC (12 before) | 0.60 / 0.63 | 0.64 / 0.59 | 0.58 / 0.63 | |

Both halve the error on unseen types and are equal within noise; unseen types are still far worse than "keeps its
speed". Long rollouts and the death judgement do not move; Mario's drift @30 is worse in all runs with
`--own-motion` (unknown type alone: 130 px, the best).

**Training on imagined states works** (`--rollout 1`: one imagined-rollout batch per real batch, a pool of plans
imagined with the model's own predictions, every imagined step trained against what really happened;
`roll_sweep.sh`, same files as the fb_s* baselines, seed 0 / 1):

| | baseline | `--rollout 1` |
|---|---|---|
| Mario drift @16 / @30 | 88 / 140, 75 / 131 px | **56 / 80, 59 / 83 px** |
| sprite drift @30 | 245 / 251 px | **163 / 177 px** |
| held-out Brier@30, picked plan dies (trainer probe) | 0.271 / 0.260, 49.2% / 48.6% | **0.228 / 0.229, 39.8% / 42.4%** |
| death spots: AUC 12 / 10 decisions before | 0.60 / 0.63, 0.52 / 0.62 | **0.68 / 0.68, 0.64 / 0.71** |
| death spots: model's pick dies, 12 / 8 before | 83 / 77%, 75 / 71% | **75 / 74%, 75 / 66%** |
| Mario one step | 2.0-3.0 px | 2.4-4.0 px |

The first change that moves the judgement at the real death spots: long-range drift -40%, one step slightly worse.
Full scale: `scripts/dev/wm/chain_roll.sh` (ospFR = ospF fine-tuned 1 epoch with `--rollout 1`, plays + death audit;
then ospR from scratch with `--rollout 1`, plays).

**ospFR at full scale** (ospF fine-tuned 1 epoch with `--rollout 1`, lr 1e-4, 50 min): held-out probe Brier@8 / @30
0.095 / 0.238 -> **0.086 / 0.194** (best of all models), picked plan dies 44.3 -> 39.4%, Mario drift @30 86 -> 59
px, sprites 158 -> 131 px (`arch_diag` on 40 files: Mario @30 78.5 -> 56.9, sprites 157 -> 135). But play does not
move: 0.399 / 0.368 (mean 0.384, goals 4 / 3) vs ospF 0.378 (4 runs); paired +0.006 (se 0.020), better on 9 of 32
episodes, worse on 9. Death audit (12 / 8 / 4 decisions before):

| | ospF on ospF's deaths | ospFR on ospF's deaths | ospF on ospFR's deaths | ospFR on ospFR's deaths |
|---|---|---|---|---|
| AUC dying vs surviving | 0.60 / 0.62 / 0.65 | 0.65 / 0.65 / 0.68 | 0.60 / 0.68 / 0.69 | 0.68 / 0.73 / 0.75 |
| model's pick dies | 100 / 89 / 88% | 89 / 83 / 83% | 90 / 70 / 76% | 81 / 78 / 81% |
| chosen plan P(dead) | 0.07 / 0.02 / 0.09 | 0.43 / 0.40 / 0.57 | | 0.17 / 0.11 / 0.30 |

The ranking is better, but the plan with the best value is still mostly a fatal one the model misjudges (optimizer's
curse: the plans that promise the most ground are the risky ones). Next: selection rules tested offline on the
death spots, where the real outcome of every candidate is known.

**Selection rules offline** (`scripts/dev/wm/select_check.py`: A = 67 / 62 avoidable death spots of ospF and ospFR, 12 /
8 decisions before, 128 candidates with real outcomes; B = 4000 recorded held-out branch points, 8 plans each, random
plan dies 52%, best 14%):

| rule | A: pick dies @12 / @8 | B: pick dies | B: real gain | B: value (gain alive, -20 dead) |
|---|---|---|---|---|
| ospF, now (death cost 20) | 96 / 81% | 40% | 9.4 | -0.94 |
| **ospFR, now** | 85 / 81% | **35%** | **10.0** | **+0.92** |
| ospFR, death cost 60 | 76 / 77% | 36% | 9.2 | 0.00 |
| ospFR, most ground among P(dead) < 0.3 | 78 / 74% | 36% | 9.7 | +0.43 |
| ospFR, safest | 67 / 66% | 36% | 8.3 | -0.88 |
| ensemble ospF + ospFR, mean / risk 1 / risk 2 | 88-78% | 36-40% | 9.5-8.4 | +0.26 / -1.12 / -1.85 |
| oracle | | 14% | | 10.25 |

ospFR is clearly the better planner model in ordinary situations, and the current rule is the best: more caution
saves Mario at the death spots but loses more ground elsewhere; ensembles lose too. That play does not move
(+0.006, se 0.020 over 2 runs) points to the few spots per level that end every run (Bridges1 0.07, LEC 0.20, LE8
0.35, L49, L5A, L0F, L4B: the same in every run of every model), not to average decisions.

**ospR: rollout training from scratch** (ospF's recipe + `--rollout 1`, 3 epochs, 152 min). Held-out probes per half
epoch, Brier@30: 0.231, 0.209, 0.207, **0.199** (2 epochs), 0.205, 0.202; picked plan dies 47 -> 35-38%; Mario drift
@30 141 -> 62 px; training-level Brier keeps falling (0.084) while held-out stalls after 2 epochs. Offline about equal
to ospFR (0.194, 39.4%, 59 px). Play is worse: 0.310 / 0.325 = **0.317** (goals 1 / 1, died 18 / 18 of 32) vs ospF
0.378, paired -0.061 (se 0.034). Mostly one spot: all 4 ospR episodes of VanillaDome5 stall alive at 0.23 until the
no-progress limit (it imagines 10-20 tiles of gain there and gets none; ospF / ospFR pass it, 0.84 / 0.75), and
YoshiIsland1 from start 20 dies early (0.17). Death audit: on ospF's deaths AUC 0.61 / 0.66 / 0.69, pick dies 83 / 77
/ 79%; on its own deaths pick dies 86 / 86 / 81%, its chosen fatal plans P(dead) 0.15-0.30.

| model | held-out Brier@30 | picked dies (probe) | Mario drift @30 | play (runs) |
|---|---|---|---|---|
| ospF | 0.238 | 44.3% | 86 px | 0.378 (4) |
| ospFR (ospF + 1 epoch rollout) | **0.194** | 39.4% | **59 px** | **0.384** (2) |
| ospR (rollout from scratch, 3 epochs) | 0.202 | 38.0% | 62 px | 0.317 (2) |

Rollout training makes the imagination clearly better, but not the play: as with owm1 in November, offline accuracy
does not predict play. Play is decided at a few spots per level (death spots, and now a stall spot), where a model's
systematic error there matters more than its average.

**Killer spots, what the model imagines vs reality** (2026-12-10; `spot_model.py`: at every ospFR death spot, 12 and
8 decisions before, the planner's pick and the best real survivor among the 128 candidates, imagined decision by
decision; `spot_real.py`: both replayed in the real game, compared, one picture per spot in
`runs/smw/obj_f0/deaths_fr/pics_spots_ospFR/`, ROM-derived, not in git). 62 picks die, at decision 9 (median); the model
gives them P(dead) 0.01 summed up to the real death and imagines 20-29 tiles of ground where they get 3-13; imagined
and real Mario are > 16 px apart by decision 5 (median), often jumping to > 48 px in one decision (a real fall the
imagination does not follow). Causes at the death: enemies 27 (mostly the types new to the model: 0x65 chainsaw and
0x63 line platforms at Bridges1, 0xBF Mega Mole at L16, 0x3D Rip Van Fish at L54), pits / other 35. Several real
survivors get P(dead) ~1.0 (Bridges1, L4B, L0F): the model misreads these situations both ways. The terrain does not
change under Mario at any spot (`terrain_change.py`: 0.0% of the cells within 12 decisions), and the wide map is
aligned with the training window.

**LE8: an unseen tile read as ground.** LE8's killer spot (every run of every model dies at 0.35): the "staircase" and
lower "platform" after the ledge are tile 0x029 (a line, probably a platform's guide track), which never occurs in
the training maps; real Mario falls through it, the model imagines landing on it. 201 of 514 tile ids occur < 200
times in the training maps and keep untrained random embeddings (`fix_unseen_tiles.py`: replace them by the mean of the
well-seen ids of their 16-id range; in SMW a tile's behaviour follows its number range). ospFRt (= ospFR patched, no
training) at LE8, 12 decisions before: picks imagine 3-7 tiles instead of 26-27 (no more jump onto the phantom
ground), the best real survivor ranks 1st-2nd instead of 74th; 8 before (lost) P(dead) 0.19-0.46 instead of
0.04-0.13. Bridges1 is unchanged (its deaths are the rare chainsaw / line-platform sprites).
In play ospFRt is not better: 0.360 / 0.331 = 0.345 (goals 3 / 2) vs ospFR 0.384, paired -0.038 (se 0.032). LE8
still ends at 0.28-0.36 (3 deaths, 1 stall: it no longer jumps onto the phantom ground but finds no way across);
YoshiIsland1 (0.95 -> 0.52) and VanillaDome5 (0.75 -> 0.63) lose (201 replaced rows change other levels too). Not
adopted.

**Where the oracle passes and we do not** (oracle = the same planner with the real game as model,
`runs/smw/wm_f0/oracle_p24.json`, per start; ours = ospFR): ChocolateIsland2 1.00 / 1.00 vs 0.12-0.29 (pits), Bridges1
0.75 / 0.70 vs 0.06 (chainsaws 0x65, line platforms 0x63), LE8 0.86 + goal (both starts) vs 0.35 (line track tile
0x029, the way across is presumably the line platform), VanillaDome5 0.95 + goal vs 0.75-0.84, L5A 0.30 vs 0.03, L49
0.23 vs 0.01, Bridges2 0.26 vs 0.18. LEC: the oracle dies too (0.24-0.30). So the gap to the oracle sits at a handful
of spots and is the model's, not the planner's; two of the largest (Bridges1, LE8) are line-guided sprites (0x62-0x67:
rare or unseen in training) moving along track tiles the model does not know.

**Sprite types at the death spots** (`scripts/dev/wm/rare_sprites.py`: sprites within 64 px of Mario at the last saved
decision of all 4 death-spot folders; coverage in 85M training sprite frames of obj_misc + obj_f0): most are types the
training levels never or barely contain. Never: 0x2B (15 spots, Bridges2 / L49), 0x48 (11, L0F), 0x52 (6,
ChocolateIsland2), 0xBF (6, L16), 0x9A (6), 0xC0, 0x46. One training level only: 0x63 (14 spots, Bridges1; only L50,
0.33%), 0x3D (14, L54; only Forest2, 0.007%), 0x65 (7, Bridges1; only L50, 0.03%). More data from the training
levels cannot teach the never-seen ones; only what carries over (the property bytes) can.

**Tile classes and sprite property base as add-ons** (2026-12-10): `--tile-class` (a cell = embedding of the tile's
measured game behaviour, `src/echomario/envs/smw_tiles.py`: empty / solid / platform / slope / water / climb / hazard /
coin, + the id embedding as a correction; ids seen < 200 times get none; 10% of cells drop it in training) and
`--prop-add` (sprite identity = type embedding, dropped for types seen < 2000 times and for 10% in training, + an MLP of
the property bytes whose last layer starts at zero). Both start as no-ops, so they can be added to ospFR with
`--init` and fine-tuned. Running: `chain_tc.sh` (ospFRc = ospFR + tile classes, control ospFR2 = the same fine-tuning
without), then `chain_tp.sh` (ospFRcp = both); each 1 epoch `--rollout 1`, 2 plays, death audit, killer spots.

**ospFRc (tile classes)**: held-out probe Brier@30 0.187 (half epoch) / 0.190, picked plan dies 36.5-36.9% (ospFR
0.194, 39.4%). Death audit on ospFR's deaths (12 / 10 / 8 / 6 before): AUC **0.74 / 0.78 / 0.77 / 0.78** (ospFR 0.68 /
- / 0.73 / -), pick dies 68 / 82 / 74 / 81% (ospFR 81 / - / 78 / -); at LE8 12 before its pick holds back and survives
on 2 of 3 spots (ospFR 0 of 3). Play 0.379 / 0.306 = 0.343 (goals 3 / 1), paired -0.041 (se 0.034) vs ospFR: LE8
still dies at 0.35 in all 4 episodes, Bridges1 0.07-0.09, ChocolateIsland2 0.26. Its own deaths: AUC 0.67-0.72, pick
dies 82-88%.

**Why holding back does not pass LE8** (`spot_search.py`: from the saved state 12 decisions before a death, plans that
wait w decisions and then act, real game, horizon w + 30): LE8 - only acting at once survives (10%, 2.5 tiles), any
waiting dies; Bridges1 - survivors only when acting within ~4 decisions; ChocolateIsland2 - 40-58% survive whatever
the wait, up to 29 tiles (passable; the model misjudges it). **Auto-scroll**: the camera relative to Mario (recorded,
`misc` cam_dx, not a model input) is ~ -108 px in normal levels, but -8 to -20 px in LEC and L5A: Mario is pinned at
the screen's left edge by an auto-scrolling screen, so waiting or going back is fatal there, and the model cannot see
it (LEC: every plan dies 12 decisions before; L5A: oracle 0.30, ours 0.03). Next candidate input: the camera offset,
with its movement predicted in rollouts.
`--cam-input` (2026-12-10): the camera relative to Mario as input to the Mario token and its change as an output,
updated in rollouts (zero-initialised, also an add-on to ospFR). Only 1.3% of the training frames have Mario near the
left screen edge (DonutPlains2 7.5%, mostly not auto-scroll), so there is little to learn it from yet. Queued:
ospFRx = ospFR + tile classes + property base + camera (`chain_tp.sh`).

**The killer spots, one by one** (2026-12-10; pictures, real-game searches, sprite types and camera):

| level (oracle vs ours) | what kills Mario | new to the model? |
|---|---|---|
| Bridges1 (0.72 vs 0.06) | line-guided chainsaws 0x65 and platforms 0x63; the pick falls through the bridge, the surviving path is rated P(dead) 0.99 | 0x63 / 0x65 only on training level L50 |
| ChocolateIsland2 (1.00 vs 0.12-0.29) | Mario walks into sprite 0x52 (a moving hole in the floor) and falls; 40-58% of plans survive by jumping it | 0x52 never in training |
| LE8 (0.86 + goal vs 0.35) | tile 0x029 (a line) imagined as ground; from 12 decisions before only acting at once survives | 0x029 never in training |
| LEC (0.27 vs 0.21), L5A (0.30 vs 0.03) | auto-scroll: the screen pins Mario left, waiting kills | camera not an input; auto-scroll rare in training |
| L49, Bridges2 | 0x2B, 0x9A | never in training |
| L0F | 0x48, 0x46, 0xC0 | never in training |
| L16 | 0xBF (Mega Mole) | never in training |
| L54 | 0x3D (Rip Van Fish) | only Forest2, 0.007% |

The held-out levels end where an object appears that the 48 training levels do not have. The property-byte, tile-class
and camera add-ons give the model what the game says about such objects; whatever the game does not encode in those
bytes (how a chainsaw follows its track, that a moving hole is a hole) cannot be learned from the training levels.
An idea for that: adapt the model during the episode on its own observed transitions (the sprite is usually seen
moving for a while before Mario reaches it).

**The game's whole sprite catalogue as training data** (2026-12-11). `scripts/dev/wm/sprite_probe.py`: every sprite number
0x00-0xC8 spawned like the mutation's enemies next to Mario in YoshiIsland2 and watched for 2 s: 177 of 201 stay alive
(92 move, 55 hurt Mario; `runs/smw/sprite_probe.json`), including nearly all held-out killers (0x2B, 0x48, 0x52, 0xBF,
0x9A, 0xC0, 0x46, 0x3D, 0x63, 0x64, 0xAF; not the chainsaw 0x65, which needs its track). The level mutation
(`smw_env.mutate_level`) can now draw its spawned sprites from that list (minus goal tape, boss scenes, message box,
spotlight, light switch: 169 numbers) with 3x the spawns: `scripts/dev/wm/collect_rand.sh` (CPU only: student +
emulator lookahead drive, objects + extra RAM fields) -> `runs/smw/obj_rand`. This is domain randomisation over the
game's own assets, not a choice of the held-out levels' sprites; the held-out levels stay unseen. Then
`chain_rand.sh`: ospFRxr = ospFRx fine-tuned on obj_rand + obj_misc (sized like obj_misc), plays, death audit.
(Stopped 00:30 for the history model; 21 randomized files recorded so far, kept.)

**History as input** (2026-12-11; Felix: the object model saw one time point only). Until now each state was a single
decision's RAM snapshot (speeds are the game's own values, so kinematics needed no history), but sprites move
differently from identical-looking states 18% of the time, and an unknown object's behaviour can only be read from
what it has been doing. `--hist K`: every sprite token gets its own slot's last K decisions (while it holds the same
type: position, speed, status, displacement until now), the Mario token Mario's last K speeds and ground / air / swim
/ climb flags; recordings give it from the 30 context frames before each branch plus the plan's own frames
(`load(hist=K)`, `tr['hist']`), the planner from the episode's previous decisions, rollouts roll it forward with the
imagined states. Running: `chain_hist.sh` (ospH = ospF's recipe + `--hist 8` + `--rollout 1`, from scratch, 3 epochs;
baseline ospR = the same without history), live view `scripts/dev/wm/progress_view.py ospH`.

**Speed** (`--profile 40`, 40 files, batch 512, with `--rollout 1`): the history costs +7% (208 -> 222 ms per batch),
but the imagined-rollout half of every step ran uncompiled with a GPU->CPU sync: now it goes through the same compiled
loss step (batch-local frames, sparse layout), `step_state` is compiled, and finished pool rows restart by a mask
instead of `end.any()`: **222 -> 113 ms per batch** (GPU busy 47% -> 76%, 3238 -> 2062 kernels), same losses. Also fixed:
`tile_lookup` had lost its `@torch.compiler.disable` (placed above the new `tile_classes` on 12-10), which made the
ospFRc / ospFR2 fine-tunes run at half speed.

**ospH during training** (probes every half epoch; checkpoints played while training continues, `ckpt_play.sh`):
@0.5 Brier@30 0.198 (ospR @0.5: 0.231), picked plan dies 37.0%, Mario drift @30 69 px; @1.0 0.209; @1.5 0.195. The @0.5
weights played once: **0.256** (0 goals, 27 of 32 died; ospF 0.378), with many early deaths (31% of episodes die within
100 steps, ospF / ospFR / ospR 12-19%). Death audit of the same weights on ospFR's deaths: AUC 0.71 / 0.63 / 0.73 at 12
/ 8 / 4 decisions before (ospR 0.66 / 0.69 / 0.74), so no collapse without history (the saved ring has none 12
before). `--hist-pad` (missing history at an episode's start = copies of the earliest frame): 0.258, early deaths 31
-> 22%: the empty start history explains at most a small part; single episodes swing by up to 0.6 between the two runs.

**Play-state benchmark** (2026-12-11; offline metrics have not predicted play, play is noisy): plays save snapshots
(`--save-snaps`: every 25th decision, at most 20 per episode, with 8 decisions of history; `death_play.sh` does it for
every play now, `runs/smw/obj_f0/snaps`, ROM-derived), `snap_real.py` plays 128 candidates (10 held buttons + sticky
random plans) from each in the real game, `snap_model.py` scores each model's pick among the same plans exactly as
the planner would: pick dies, real value (ground - 20 if dead, the planner's trade-off), regret to the best plan,
quality ((pick - mean) / (best - mean): 1 = best, 0 = random), AUC. ~1000 snapshots from 4 plays: a less noisy number
in the states play actually reaches.

**Memory incident 02:35**: available memory fell to 5 GB. Besides our jobs two foreign processes (`tools/make_voices_cb.py`,
~5 GB each, not ours, left alone) held 10 GB. Stopped the randomized collection, then the epoch-2 checkpoint play
whose planner process had grown to 8.9 GB (+0.6 GB / min) - the first play of a new model while torch.compile builds
its graphs. Tests (4-7 min each): ospF play 2.25 GB, ospH checkpoint 2.52 GB, with `--audit` + death / snapshot saving
3.34 GB, all flat: no leak in the play code. `death_play.sh` now starts its next play only with >= 16 GB available.

**ospH final** (3 epochs, 159 min): held-out probe Brier@30 0.188 (best, epoch 2) / 0.192 (final), picked plan dies
36.1-36.5%, Mario drift @30 57.5 px (ospR 63, ospFR 59), training-level Brier 0.077 (overfitting starts after 2 epochs).
Checkpoint plays (1 run each): @0.5 weights 0.256, @2.0 weights **0.303** (0 goals, 24 died; early deaths back to 12%).

**Play-state benchmark, first set** (145 states from the ospH @2.0 play; on average 50% of 128 candidates die, 5% of
the states are lost, 8% safe):

| model | pick dies | real value | quality (se ~0.045) | AUC | play (runs) |
|---|---|---|---|---|---|
| ospF | 47.6% | 2.68 | 0.331 | 0.714 | 0.378 (4) |
| ospFR | 41.4% | 3.59 | 0.390 | 0.759 | 0.384 (2) |
| ospR | 33.8% | **5.00** | **0.448** | 0.764 | 0.317 (2) |
| ospFRc | 39.3% | 4.66 | 0.433 | 0.760 | 0.343 (2) |
| ospFR2 | 40.7% | 4.21 | 0.411 | 0.758 | 0.355 (2) |
| ospH @2.0 | 40.7% | 2.64 | 0.337 | 0.753 | 0.303 (1) |
| ospH | **33.1%** | 4.79 | 0.416 | **0.769** | |

In the states play reaches, judged by the real game, the rollout-trained models decide clearly better than ospF, and
ospR (worst play score) decides best. Either the play differences are mostly noise (ospR vs ospF ~1.8 se), or play
turns on a few rare states (ospR stalled at VanillaDome5 in all 4 runs) that a 30-decision candidate set does not
capture.

Drift with history (`arch_diag --hist 8`, 40 held-out files), ospR vs ospH: Mario @8 / @30 21.8 / 58.2 vs 21.1 / 56.1 px,
sprites @8 / @30 57.9 / 138.8 vs 55.7 / 132.0 px, one-step sprite error near / far 5.60 / 6.53 vs 5.54 / 6.52 px: the
history changes the imagination only by ~5%.

**ospH play** (2 runs): 0.320 / 0.388 = 0.354 (goals 1 / 2). Death audit on ospFR's deaths AUC 0.67 / 0.71 / 0.69 (12 / 8 /
4 before; ospR-like). **Why better decisions do not give more progress: stalls.** Over all play runs: the run means of
one model scatter by only 0.01-0.05 (sd), so ospF's lead over ospR is real. How episodes end:

| model (runs) | progress | goal | died | stalled (alive, 300 steps without progress) | progress of stalled episodes |
|---|---|---|---|---|---|
| ospF (4) | 0.378 | 9.4% | 67% | 23% | 0.66 |
| ospFR (2) | 0.384 | 10.9% | 64% | 25% | 0.44 |
| ospR (2) | 0.317 | 3.1% | 56% | **41%** | 0.37 |
| ospFRt (2) | 0.345 | 7.8% | 63% | 30% | 0.43 |
| ospFRc (2) | 0.342 | 6.2% | 69% | 25% | 0.37 |
| ospFR2 (2) | 0.355 | 9.4% | 61% | 30% | 0.34 |
| ospH (2) | 0.354 | 4.7% | 64% | 31% | 0.42 |

The rollout-trained models die less and later (died episodes end at 0.25-0.28 vs ospF 0.20) but stall more and
reach fewer goals: their better-calibrated (higher) P(dead) makes the planner wait where ospF goes. The decision
benchmark judges single 30-decision choices and cannot see that. Test: stall mode (`--stall-steps 100
--stall-death-cost 5`), `stall_test.sh`.

ospH over 4 runs: 0.320 / 0.388 / 0.364 / 0.351 = **0.356** (sd 0.028; goals 1-2, stalled 7-10 of 32 per run). Stall mode
(death cost 20 -> 5 after 100 stalled steps), first run: 0.358, still 12 stalls: **the stalls are not caution.** The
plays' traces (P(dead), imagined gain of the last 8 chosen plans) in stalled episodes:

| model | stalled episodes | imagined gain (tiles) | share > 5 tiles | P(dead) |
|---|---|---|---|---|
| ospF | 30 | 4.5 | 24% | 0.01 |
| ospFR | 16 | 6.7 | 42% | 0.05 |
| ospR | 26 | 9.3 | 56% | 0.06 |
| ospH | 37 | 7.5 | 58% | 0.05 |

Where they are stuck, the rollout-trained models imagine 7.5-9 tiles of safe progress that does not happen (walking
through an obstacle, up an edge they cannot climb); ospF more often sees that it is stuck. A progress misprediction at
a few spots (Bridges2, DonutPlains3, L16, L4B, L5A, LE7, VanillaDome5), not over-caution. Next test
(`stall_test2.sh`): stall mode with exploration (random +-8 tiles on plan values after 60 steps without progress).

Stall tests (2 runs each): death cost 20 -> 5 after 100 stalled steps: ospH 0.358 / 0.369 = 0.364 (normal 0.356), ospR
0.304 / 0.363 = 0.334 (normal 0.317; stalls 13 -> 6-9 per run, more deaths): within noise. With exploration (+-8 tiles
random on plan values after 60 stalled steps, death cost 10): ospH 0.349 / 0.313 = 0.331, stalls 6-7 but deaths 23-26:
stalls turn into deaths. Planner tricks do not fix the stall spots: the model does not know which maneuver works there.

**Can the stall spots be escaped at all?** (play-state benchmark, 1727 + 146 snapshots, real outcomes of 128 plans
each; the last two snapshots of every stalled episode = 160 stall states): the best surviving plan gains a median of
**0.2 tiles** there (elsewhere 17.6), more than 5 tiles is possible in only 34% of them (elsewhere 83%). Per level:
DonutPlains3 0.0, LE7 0.1, L16 0.1, Bridges2 0.1, L4B 1.1 tiles - no plan of 30 decisions (held buttons, sticky random)
gets past; the oracle with the real game stalls there too (DonutPlains3 0.73, L16 0.24). Escapable: Bridges1 21.1,
L5A 15.1, VanillaDome5 18.4, YoshiIsland1 18.2 tiles - there the stall is the model's error. So part of the stall gap
is planner-limited (the candidate set has no plan that passes), part is the model.

**ospHr** (ospH fine-tuned 1 epoch on `runs/smw/obj_mix`: 155 randomized-sprite recordings + 298 obj_misc files):
best probes of all models (Brier@8 / @30 **0.101 / 0.181**, Mario / sprite drift @30 56.5 / **121.1** px), play 0.329 /
0.304 = **0.317** (goals 0 / 1, died 17 / 18, stalled 15 / 14). Per level vs ospF (4 runs): it turns deaths into stalls
at L0F, L16, L4B, LE8 (same progress) and loses at VanillaDome5 (ospF 0.84 with 6 goals in 8 episodes, ospHr 0.52, 0
goals), YoshiIsland1, ChocolateIsland3, ChocolateIsland2. VanillaDome5 in detail (`stall_spot.py`, a snapshot at
decision 487, 46% of 128 plans die): ospF tells dying from surviving plans (mean P(dead) 0.68 / 0.39) and picks a safe
plan; ospH (0.59 / 0.51) and ospHr (0.70 / 0.46) give the best real plan P(dead) ~0.5 and pick plans that die. The
level is full of Bullet Bills (0x1C) flying straight that every model imagines sinking - yet on held-out data in
general the rollout-trained models predict Bullet Bills better (`type_drift.py 1C`: own-position error after 8
decisions ospF 24.0, ospR 17.5, ospH 15.9, ospHr 12.8 px; other sprites 11.3 / 10.9 / 9.9 / 9.4).

**VanillaDome5, the spot each model stalls at** (all plays): ospF 6 goals in 8, ospFR / ospFR2 2 goals in 4 each, ospH 3
in 8 (dies at 0.27-0.30 otherwise), ospHr stalls at **0.52 in all 4**, ospR stalls at 0.23 in all 4: each model has its
own fixed failure spot. At ospHr's (snapshot at decision 437; 34% of 128 plans die, 7% survive with > 5 tiles; all
models separate dying from surviving plans well there, P(dead) ~0.8 vs ~0.1): the only plan that gets far (#121, 17.6
tiles) jumps and gets a big bounce next to the vertically moving sprite 0x4F, carrying Mario over a pit. ospF imagines
it (P(dead) 0.14) and picks it; ospFR / ospH / ospHr imagine Mario falling into the pit (P(dead) 0.96 / 0.96 / 0.55)
and pick a plan that really dies. Not a general weakness: in one step all models predict the stomp bounce equally
(`interaction_audit.py`: 76 / 73 / 77% for ospF / ospFR / ospR, real 68%). Play over 16 held-out levels is decided by
a few such level-specific maneuvers, and which model happens to imagine a given one right varies from model to
model regardless of its average accuracy: a level-sample problem of the evaluation, not run-to-run noise.

**Play-state benchmark, full set** (2345 states from all plays of 12-11 with a choice; on average 46-49% of the 128
candidates die, 4% lost, ~8% safe):

| model | pick dies | real value | quality | AUC | play |
|---|---|---|---|---|---|
| ospF | 47.1% | 2.23 | 0.177 | 0.705 | 0.378 (4) |
| ospFR | 42.7% | 2.78 | 0.283 | 0.752 | 0.384 (2) |
| ospR | 36.7% | 2.84 | 0.298 | 0.736 | 0.317 (2) |
| ospH | 36.5% | 2.84 | 0.300 | 0.762 | 0.356 (4) |
| ospHr | **33.8%** | **3.29** | **0.310** | **0.772** | 0.317 (2) |

Over thousands of real play states the order is the reverse of play: ospHr decides best (its pick dies 34% vs ospF's
47%) and plays worst with ospR. The play score over 16 levels measures a few level-specific maneuvers, not decision
quality.

**Ensemble of models with different failure spots** (ospF + ospFR + ospH, mean P(dead) and gain, risk 0): 0.357 /
0.370 = **0.363** (goals 1 / 3, died 19 / 20, stalled 12 / 9); VanillaDome5 2 goals in 4. In the range of its members,
no gain.

**What gets past the planner-limited stall spots** (`stall_search.py`: 124 stall states where no candidate gains > 2
tiles; 32 real-game plans per family; share of states with a surviving plan > 5 tiles): sticky 30 decisions (the
planner's kind) 0%; sticky 60 decisions 6% (L4B 31%); first left 9% (ChocolateIsland3 50%, L4B 35%); up / down held
first 7% (L5A 50%: a pipe or door); timed run-jumps 8% (L4B 38%); jump-heavy 6%. DonutPlains3, LE7, L16, Bridges2: 0% for
every family (the oracle stalls there too). Better candidates could open L4B (longer plans), L5A (up / down) and
ChocolateIsland3 (left) - three levels.

**Structured candidates** (`--struct-cands`: 16 of the 128 candidates go left first or hold up / down first) with ospF:
0.360 / 0.369 = 0.365 (normal 0.378); L5A still 0.03 (the up / down plans are there, but the model does not imagine
what a pipe or door does, so it does not pick them), L4B 0.07-0.09 (would need longer plans), ChocolateIsland3 now
stalls at its end (1.00, no goal) instead of dying. No gain.

**Pipes and doors** (Felix, 12-11): on these 16 held-out levels the oracle passes a room (pipe / door) only in L54
(1 room in both runs, then the goal); L5A is auto-scroll, not a pipe (no candidate there reaches an exit). Our models
already foresee exits (`exit_check.py`, held-out recorded plans: P(goal or exit by 30) 0.33-0.38 for plans that really
end in one vs 0.001-0.003; AUC 0.76-0.92) but are underconfident for pipe / door entries (P ~0.24, AUC 0.82-0.90), and
the planner values an exit at only 5 tiles x P. Goal / exit bonus 25 instead of 5 (ospF, 2 runs): 0.376 / 0.389 =
0.383 (normal 0.378), goals 4 / 4, 2 rooms per run (normally ~0.5); L54 0.39 / 1.00 / 0.74 / 0.82 (normally 0.37 on
average): the pipe is taken. Data for confidence: `--updown-plans` (two of the 8 branch plans hold up / down for 1-6
decisions first; `collect_updown.sh` -> runs/smw/obj_updown), then `chain_updown.sh` (ospFRu).
ospFRu (ospFR + 1 epoch `--rollout 1` on `runs/smw/obj_umix`: 232 up/down recordings + 144 obj_misc files; control
ospFR2 = the same on obj_misc): probe Brier@30 0.191 (ospFR2 0.193), picked plan dies 36.2% (37.6%). `exit_check.py`:
pipe / door exits still P 0.21 (ospFR2 0.25; only 55 such held-out plans), all exits AUC 0.833 (0.809). Play (normal
bonus 5): 0.375 / 0.369 = **0.372** (ospFR2 0.355, ospFR 0.384), goals 2 / 4, **3 / 6 rooms** per run (ospFR ~0-1),
L54 0.40 / 0.82 / 1.00 / 1.00 (ospFR 0.51 on average): the model takes pipes and doors more often.
ospFRu + exit bonus 25: 0.372 / 0.375 = 0.374 (goals 2 / 4, 2 rooms per run; L54 0.81 / 0.82 / 0.14 / 1.00).

| pipes / doors | play (2 runs) | rooms per run | L54 (4 episodes) |
|---|---|---|---|
| ospF (bonus 5, 4 runs) | 0.378 | ~0.5 | 0.37 mean |
| ospF + bonus 25 | 0.383 | 2 | 0.39 / 1.00 / 0.74 / 0.82 |
| ospFRu (up/down data, bonus 5) | 0.372 | 3-6 | 0.40 / 0.82 / 1.00 / 1.00 |
| ospFRu + bonus 25 | 0.374 | 2 | 0.81 / 0.82 / 0.14 / 1.00 |

Pipes and doors work now (L54, the only held-out level where the oracle uses a room, goes from ~0.4 to 0.8-1.0), but
one level is ~0.02 of the 32-episode mean, inside the noise; the overall play stays at ~0.37-0.38.

**More held-out levels** (2026-12-11; the 16-level play score cannot show model differences): the 64 levels are split
into 4 folds of 16. `collect_fold0t.sh` records extra teacher runs on fold 0's held-out levels (`runs/smw/obj_misc_t`,
never used for a fold-0 model) as training data for the other folds; `build_fold.py k` links every recording into
`runs/smw/obj_fold<k>` (train = levels not in fold k: 48 levels, ~300 files; test = fold k's); `chain_folds.sh` trains
per fold recipe A (= ospF's) and B (= A + 1 epoch `--rollout 1`, like ospFR) and plays each twice on its held-out
levels; `fold_compare.py` compares A and B over all 64 levels (fold 0: ospF / ospFR, 4 runs each).
Each fold is capped at 355 random files (~13M transitions, 8.6 GB on the GPU, like fold 0); uncapped fold 1 would be
18.6M / 12.1 GB and not fit next to the plays. `obj_misc_t`: 188 extra recordings of fold 0's levels.

| fold | A (ospF recipe) | B (A + 1 epoch rollout) |
|---|---|---|
| 0 (4 runs each) | 0.378 | 0.375 |
| 1 | **0.590** | 0.511 |
| 2 | **0.328** | 0.300 |
| 3 | **0.414** (64% died) | 0.362 (78% died) |
| all 64 levels | **0.427** | 0.387 |

All 64 held-out levels: A 0.427, B 0.387, **B - A = -0.040 (se 0.014, ~3 se)**, B better on 12 levels, worse on 29,
equal on 23; A is better in every fold. The folds differ a lot in difficulty (fold 1 0.59, fold 2 0.33), so fold 0's
16 levels alone said little. Rollout fine-tuning, better on every offline metric (Brier, drift, play-state benchmark),
plays worse; recipe A (`ospF`) stays the reference. The 4-fold score (2 runs per fold, se ~0.014 on a difference) is
the play metric for model changes from now on.

**Recipes C and D on all 4 folds (2026-12-12, `chain_cd.sh`).** C = A + `--hist 8` (history input, `ospFh_f<k>`);
D = A + the obj_updown recordings of the levels outside fold k (`build_updown_fold.py`, ~60% of D's data) at A's
frame budget (`--extra ... --max-frames`, `ospFu_f<k>`). 3 epochs each, 2 plays per fold.

| fold | A | C (+ history) | D (+ up/down plans) | oracle |
|---|---|---|---|---|
| 0 | **0.378** | 0.351 | 0.338 | 0.590 |
| 1 | **0.590** | 0.585 | 0.552 | 0.865 |
| 2 | 0.328 | 0.330 | 0.332 | 0.684 |
| 3 | **0.414** | 0.335 | 0.381 | 0.794 |
| all 64 levels | **0.427** | 0.400 | 0.401 | 0.733 |

C - A = -0.027 (se 0.015; better on 14 levels, worse on 25, equal on 25); D - A = -0.027 (se 0.018; 16 / 26 / 22).
Neither recipe plays better than A, and neither touches the gap to the oracle (0.43 vs 0.73). After B, C and D, three
changes that improve the model offline all play slightly worse on 64 levels: the gap is not closed by more or
different training data or inputs for the same model and planner. A stays the reference.

**Speed and memory (2026-12-12, branch speed-data, merged).** Measured alone on the GPU (fold-1 recipe-A data,
13.1M transitions, `scripts/dev/speed/bench_train.sh`, `--profile -N` = wall ms per batch without the profiler):
training is GPU-kernel bound at ~44 ms per batch of 512 (attention backward 13%, GEMMs, the terrain conv's unfold
backward; no single hotspot), plays at ~703 of 706 s on the GPU (`bench_play.sh`, ospF_f1 on fold 1: 12 min per run).

| change | result |
|---|---|
| object frames stored as occupied slots only (`SparsePacked`, int32 indices; `--dense-frames` = old) | identical batches, GPU peak 9.9 -> 4.1 GB, same speed (44.5 vs 44.1 ms) |
| batch prepared one step ahead (layout sizes read without a full sync) | ~1% (45.1 -> 44.5 ms) |
| batch 1024 / 2048 | same time per transition (85 ms / 1024) |
| `split_attention` instead of SDPA | 47.7 vs 46.3 ms: no gain |
| two plays in one 16-worker process (`--tag a,b`) | 1649 s vs 2 x 721 s and lower scores: dropped |

The slowdowns seen in earlier timings (60-69 ms) came from other jobs on the machine; in the chains, trainings ran at
74-80 ms per batch because the plays shared the GPU. A recipe on 4 folds costs ~4 x 56 min of training + 8 x 12 min
of plays of GPU time; the remaining lever is the protocol (e.g. fine-tuning from the fold's A model), not the kernels.

**Fine-tune protocol test (2026-12-12, `chain_ft.sh`, stopped after fold 1).** T = the fold's A model + 1 more epoch
(lr 1e-4) on A's own data, U = the same on D's data. The extra epoch alone makes play worse: A - T **+0.056** (se
0.023, 32 levels of folds 0-1, A better on 13, worse on 4), while the held-out Brier@30 barely moves (fold 1: 0.2557 ->
0.2446 at half an epoch -> 0.2584). B - T +0.015 (se 0.022). U - T on fold 0 +0.032 (se 0.020, 16 levels), the
opposite sign of D - A there (-0.040). A cheap fine-tune is no stand-in for a recipe trained from scratch, and nothing
so far plays clearly better than A, so the chain was stopped.

**What kills Mario on all 64 held-out levels** (2026-12-12, `scripts/dev/wm/death_causes.py`: the last saved decision
of every death of recipe A's 2 plays per fold, put into the first matching class; "new" = the type / tile id occurs
on fewer than 2 of the fold's 48 training levels or in < 2000 frames; the oracle gap of each level split equally over
its deaths):

| class | deaths | share of the gap to the oracle (0.305) | base rate in held-out frames |
|---|---|---|---|
| new sprite / extended / cluster object within 64 px | 89 (60%) | **49%** (0.149) | 24-30% |
| new tile id in Mario's window | 19 (13%) | 11% | 14-32% |
| auto-scroll (camera pins Mario left) | 4 (3%) | 0% | |
| known sprite within 64 px | 20 (13%) | 18% | 9-13% |
| pit / fall with nothing new around | 17 (11%) | 8% | |
| levels without a death (stall, time-out: L59, DonutPlains4) | | 14% | |

New objects are twice as frequent at the deaths as in ordinary held-out frames (60% vs 24-30%); new tiles are not
enriched (LE8's 0x029 is the exception). The largest gaps: ChocolateIsland1 (0x6F, 1 training level), L1C (0x1F,
none), Forest5 (0x4B none, 0x13/0x14/0x1E one level), LF1 (0xB3, 0xBC none), Bridges1 (0x63/0x65 one level),
YoshiIsland4 (0x5D, 0xA4 none), L54 (0x3D one level). Known content (known sprites and pits) accounts for only ~26%
of the gap. So the held-out play is limited by sprite types the model has never (or once) seen, which no recipe on the
same 48 levels can teach. A clearly better agent has to learn the new objects: from their property bytes (tried as
`--prop-add`, no play gain), or from experience in the held-out level itself (online adaptation during play: the
episodes and deaths there are training data for the next attempt).

**Online adaptation: design (2026-12-12).** The agent may play each held-out level several times and learn from its
own attempts there, as a human does with a level they haven't seen. Earlier on-policy fine-tuning (owm1_P, 12-08)
recorded play on *training* levels and did not help; here the recordings come from the held-out levels, so they contain
the new objects and the deaths they cause.

1. *Gate: is having seen the levels worth anything?* (`chain_ceiling.sh`, running on folds 0-1.) L = the fold's A +
   1 epoch at lr 1e-4 on A's data plus the teacher recordings of the 16 held-out levels; control T = the same
   fine-tune without them (chain_ft.sh, plays exist). The teacher data covers the whole level including the routes
   past every killer spot, so L - T is an upper bound for learning from one's own attempts. Go on only if L - T is
   clearly positive (well above the ~0.02 se).
2. *Own attempts* (to build if the gate passes): `smw_wm_play.py --record` on the held-out levels from their starts
   (today it records only on training levels): the chosen plan + 7 sticky branches every 2nd decision, real
   outcomes from the emulator. Round r: play the fold's 16 levels x 2 starts with recording, then fine-tune the
   current model on A's data + all held-out recordings of rounds <= r (deaths over-sampled), then the next round
   plays with the new model. 3 rounds per fold; ~40 min per round (play 15 min, short fine-tune ~25 min).
3. *Measure:* play progress per round. The control is the same rounds with the same fine-tune but without the
   held-out recordings (separates "learned the level" from "extra fine-tuning", which alone costs 0.056 (T)).
   Also: at the saved death spots, does the model's P(dead) for the fatal plan rise after a round (death audit tools)?

**What the think videos showed (2026-12-12, Felix; checked with `scripts/dev/wm/think_check.py` and replays):**
- *Imagined sprite boxes "one box to the left":* not a bug in the model. The first videos drew where the model imagines
  each sprite 4 decisions (0.5 s) ahead, so moving enemies had their box ahead of them. Measured against the real
  game (same slot, VanillaDome5): the imagined position is off by 1-2 px median one decision ahead and 2.5 px four
  decisions ahead on known levels. `think_video.py` now shows the imagined position for each frame's own time (lerp
  of consecutive one-decision predictions): the boxes sit on the sprites.
- *"Only some objects boxed":* the model keeps 99% of the real sprite slots with the right type on known levels
  (VanillaDome5: 1912 real, 1895 imagined, 1849 same type). Not boxed: doors, pipes, blocks and coins (terrain tiles,
  the model sees them as tile ids: a door is Map16 0x01F/0x020), extended and cluster objects (bubbles, fireballs,
  not drawn yet). Unknown types are renamed: ChocolateIsland2's moving hole 0x52 (never in training) is imagined as
  0xC7 / 0x49 / 0x6C, i.e. as something else with other dynamics (the "new sprite" death cause).
- *Stuck in water (L54 goal room):* Mario falls into the water pit left of the goal ledge and stays there until the
  time runs out (progress 0.82). Pressing jump at the surface only swims; leaving the water needs **UP + jump**
  (tested in the real game: UP+B leaps out, RIGHT+UP+B lands on the ledge). The action set has no UP+jump, so neither
  the model nor the oracle can ever leave such a pit: a missing action, not a model error. None of 120 random
  candidates gets out; the model also predicts 5-7 tiles of ground for plans that really stay or die there.
- *Doors never taken:* (1) the candidates can hardly contain "walk to the door, then up": `sticky()` puts up / down
  only as a plan's first button (15% x 2/10 = 3% of plans), `mutate()` draws only the 8 movement buttons; (2) the
  value gives an exit only the goal bonus (+5) against up to 27 tiles of ground, so a door wins only when nothing
  else moves right; (3) the episode score freezes at room 0's progress after a room change (1.0 only with the goal),
  and ChocolateIsland2's "oracle 1.00" is Mario at the room's end wall, not a finished level: its way on is the door
  6 tiles back, behind a gap that kills a plain walk left. All of this holds for the oracle too: its 0.733 is the
  ceiling of this action set and candidate scheme, not of the game.

**The oracle, audited (2026-12-12; Felix: the oracle must be able to do everything that matters in SMW).** The old
oracle (`oracle_mpc.py`, oracle_p24) on the 128 held-out episodes: goal in 30, died in 9, step limit in 2 and
**stuck in 87** (300 steps without new x end an episode). What limited it, and what `scripts/dev/wm/oracle2.py` changes:

| limit of the old oracle | oracle2 |
|---|---|
| 10 buttons: no UP+jump (water pits are a trap), no running left, no spin jump, no Y alone (grab / throw / fireball) | 19 (`FULL_ACTION_NAMES` in smw_env.py: + UP+B, RIGHT+UP+B, LEFT+UP+B, LEFT+run, LEFT+run+B, A, RIGHT+A, RIGHT+run+A, Y); exit detection: any button with UP |
| up / down only as a plan's first button (3% of plans), mutations only the 8 movement buttons | mutations and sticky segments draw any button (rare ones at weight 0.15 vs 1) |
| a door is reached only by chance | stall mode: door plans to every door tile within 12 columns (walk / run / jump / running jump for k decisions, stop, hold up) and 'move k, then down' plans for pipes |
| an exit is worth +5, less than any run to the right | +5 normally, +30 in stall mode (taking every exit at once sends Mario into bonus rooms) |
| when stuck it keeps trying the same | stall mode (120 steps without new x): +0.5 per tile a surviving plan takes Mario away, noise 2 tiles |
| episode ends after 300 steps without new x | 900 steps; step limit 7200 (the level timer kills Mario first) |
| 24 candidates | 40 (19 are the held buttons) + door plans |

Capability tests from recorded situations (`--from-rec`): the L54 water pit - solved (leaps out with UP+B, goal in
29 steps); ChocolateIsland2's end wall with the door behind a hole - only one kind of plan works there (running jump
left for 5 decisions, then UP; found by brute force), the door plans now include it.

Limits that remain (by design or not yet addressed): decisions every 8 frames (no faster taps); the horizon is 4 s,
so manoeuvres longer than that are found only through stall mode; progress is room 0's x, so a vertical climb or a
level that goes left only scores through the goal; P-switches, keys / keyholes, Yoshi and carrying an item across a
room are possible with these buttons but nothing in the value asks for them.

The world model's input, for the same question (`smw_objects.extract`): all 12 sprite slots (type, status, position,
speed, 9 property bytes + 22 more with `--spr-misc`), 10 extended, 20 cluster and 4 bounce objects, the 22 x 28 tile
window and the 32 x 72 map (layer 2 tiles merged when interactive), Mario's 24 state flags. Missing: shooters and
generators (Bullet Bill cannons, fish generators: they spawn sprites the model cannot foresee), the camera / auto-
scroll (only with `--cam-input`), rising water (layer 3 tides), the P-switch and on/off states, minor extended
objects (cosmetic). The ghost-house hole (0x52) is in the input as a sprite (the floor tiles under it stay solid), but
no training level has it, so the model has no idea what it does.


### Summary of 2026-12-10/11

- Death audit, killer spots, play-state benchmark: the held-out levels end where objects appear that the training
  levels lack (new sprite types, an unseen tile, auto-scroll), and at stall spots that no 30-decision plan escapes.
- Training on imagined states (`--rollout 1`), tile classes, history (`--hist 8`), randomized sprites: every one makes
  the imagination measurably better (Brier@30 0.238 -> 0.181, sprite drift @30 158 -> 121 px) and the decisions in
  real play states better (play-state benchmark), and none raises play: the better models die less but stall more
  and reach fewer goals; the whole play gap is a handful of levels (VanillaDome5, YoshiIsland1, LE7, ChocolateIsland2/3).
- Planner-side fixes (death cost, risk, ensembles incl. a plain mean of 3 models, stall mode with or without
  exploration, structured left-first / up-down-first candidates) do not help.
- Play-state benchmark over 2345 real play states: decision quality improves steadily with every model change
  (ospF 0.177 -> ospHr 0.310; picked plan dies 47% -> 34%), in the reverse order of the play scores: the 16-level play
  score is decided by a few level-specific maneuvers (VanillaDome5 bounce, pipes at L5A, ...) and by stall spots no
  30-decision plan passes (DonutPlains3, LE7, L16, Bridges2; the oracle stalls there too).
- Best play still ospFR 0.384 (2 runs) / ospF 0.378 (4 runs); oracle 0.590.
- Infrastructure: 2x faster rollout training, `progress_view.py`, checkpoint plays, play-state benchmark
  (`--save-snaps`, `snap_real.py`, `snap_model.py`), death audits, `stall_spot.py`, `type_drift.py`.

### AlphaZero-style teacher (oracle3, 2026-12-12/13)

`scripts/dev/wm/oracle3.py`: oracle2's search (the real game as the model, 19 buttons, door plans) plus 12 closed-loop
proposals from a policy network (`az_net.py`) trained on the search's own results (soft target over the best real
value per first button; `az_train.py`, each version from scratch with early stopping). The teacher may learn all 64
levels (the student never trains on held-out data). Self-play in segments from points on A* runs
(`R=runs/smw/az_all ALL=1 scripts/dev/wm/az_run.sh`, report `az_report.py runs/smw/az_all`); 64 fixed eval segments,
gain over the search without network (v0, 27.1 tiles per segment):

| version | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| gain vs v0 (tiles / segment) | +3.9 (0.9) | +5.3 (1.5) | +5.8 (1.3) | +5.6 (1.5) |

Plateau after v3, run stopped. **Full levels** (`oracle3.py --full runs/smw/az_all/full_v3.json --policy runs/smw/az_all/policy/v3.pt --workers 15`: all 64
levels x starts 0 / 20, 7200 steps, stagnation 900, through exits; 6.7 h on 15 workers;
`az_full_compare.py runs/smw/az_all/full_v3.json --per-level`), progress = room 0's x (1.0 only with the goal):

| v3 vs | pairs | v3 | other | diff (se) | better / worse | goals v3 / other | died v3 / other |
|---|---|---|---|---|---|---|---|
| oracle2 (20 levels) | 40 | 0.772 | 0.760 | +0.013 (0.034) | 4 / 5 | 0.42 / 0.42 | 0.07 / 0.05 |
| old oracle | 128 | 0.847 | 0.733 | +0.114 (0.021) | 42 / 7 | 0.50 / 0.23 | 0.05 / 0.07 |
| A* (start 0) | 64 | 0.847 | 0.739 | +0.107 (0.033) | 16 / 5 | 0.50 / 0.19 | 0.06 / 0.17 |

The network's gain within segments does not carry over to whole levels against oracle2: both stop at the same stall
spots (Bridges2, L0F, LE3, ...); single levels differ (L49 0.97 vs 0.23, L11 1.00 vs 0.51; L5A 0.31 vs 0.94). v3 is
the best teacher overall (goal in half the episodes, 5% deaths). Every decision of every episode is saved
(`runs/smw/az_all/full/v3/*.npz`: scene, all candidates' first buttons / sources / real outcomes / values / buttons,
chosen plan), so episodes replay exactly.

### Reservoir imaginator (resF, 2026-12-13)

ospF's pipeline with the transformer replaced by a fixed random reservoir (4096 units, density 0.01, spectral radius
0.9, leak 0.5, 3 ticks on the decision's input; random tile / type embeddings) and a linear readout fitted by ridge
regression in one pass over the same 13.1M transitions (`scripts/dev/wm/res_train.py`, `arch='reservoir'` in
`smw_obj_model.py`; the planner loads it unchanged). Penalty per output group chosen by direct validation predictions;
Mario's move target clamped to +-4 tiles (teleports; ospF uses smooth L1); small objects' moves = training mean
(no penalty beat the mean). Validation R^2: Mario move 0.80, next Mario state 0.62, sprite present / type / status /
facing 0.88-0.90, sprite own move 0.62, speed 0.64, status 0.18.

| | Mario move err | sprite move err | dead@8 AUC (Brier) | Mario drift @8 / @30 | fold-0 play (2 runs) | died |
|---|---|---|---|---|---|---|
| resF (reservoir) | 7.9 px | 11.3 px | 0.745 (0.187) | 82 / 219 px | 0.112 | 98% |
| ospF (transformer) | 1.6 px | 6.2 px | 0.885 (0.105) | 22 / 83 px | 0.378 (4 runs) | 67% |

R - A = -0.266 (se 0.083), R better on 1 level, worse on 11. A linear readout of a random reservoir does not capture
SMW's one-decision physics well enough to plan with (Mario's move error 5x the transformer's); the imagination
drifts within a few decisions and the planner walks into deaths it does not foresee. Reproduce:
`res_train.py --tag resF` (80 min, GPU, sums saved: `--solve-only` re-solves in 1 min), then
`scripts/dev/wm/res_play.sh`.

### World-model data from the AZ teacher (2026-12-13)

Question: does the imagination judge danger better if it trains on the AZ search's candidates (similar plans from the
same state, some dying, some not: near misses) instead of random plans? `scripts/dev/wm/az_wm_collect.py` replays
the 92 full v3 episodes on fold 0's 48 training levels (held-out levels never replayed; replay exact: Mario mismatch
0, candidates' recorded deaths agree 100% with the search) and branches every 2nd decision into 8 plans x 30
decisions, twice from the same states: **R** = teacher's continuation + 7 sticky random plans (3.55M transitions),
**T** = teacher's continuation + 7 search candidates (up to 3 dying with the highest value, up to 3 best survivors,
rest random; 3.90M transitions, 19 buttons). Quick-run recipe (100 obj_misc files, 1 epoch, `--n-act 19`), C = base
only; held-out test probe and death audit on ospF's fold-0 deaths (`scripts/dev/wm/az_ab_sweep.sh`, mean of seeds
0 / 1):

| | dead@8 AUC (Brier) | dead@30 AUC (Brier) | picked plan dies | Mario drift @30 | audit AUC 8 / 6 / 4 before |
|---|---|---|---|---|---|
| C (base) | 0.832 (0.143) | 0.678 (0.271) | 0.490 | 138 px | 0.59 / 0.54 / 0.61 |
| R (+random) | 0.863 (0.116) | 0.725 (0.235) | 0.455 | 95 px | 0.64 / 0.60 / 0.64 |
| T (+teacher) | 0.866 (0.118) | 0.719 (0.243) | 0.438 | 97 px | 0.62 / 0.57 / 0.63 |
| C2 (base, 2 epochs = R / T steps) | 0.845 (0.135) | 0.702 (0.258) | 0.450 | 103 px | 0.59 / 0.58 / 0.66 |

T = R within seed noise (seeds differ by up to 0.04 in picked-plan deaths): the search's near misses do not teach
the danger judgement more than random plans from the same states. Against the equal-steps control C2
(`scripts/dev/wm/az_ab_control.sh`), about half of
R / T's gain over C is just more training steps; the extra data along the teacher's paths still helps the probe a
little (dead@30 AUC +0.02, Brier -0.02) but not the picked plan (0.45 in C2, R and T). The death audit stays weak in all arms
(AUC about 0.6 four to eight decisions before a death; the picked plan still dies in about 80% of these spots).

### Hybrid diagnosis: which part of the judgement loses the game? (2026-12-13)

Better imagination (rollout training, history, tile classes ...) never raised play. `smw_wm_play.py --hybrid 32`
(`scripts/dev/wm/hybrid_play.sh`, report `scripts/dev/wm/hybrid_report.py`): the emulator process draws the planner's
32 candidates per decision and plays every one in the real game; ospFR judges the same candidates; each mode mixes the
two. Fold 0, 16 held-out levels x starts 0 / 20, one run per mode (3.2 h on 15 workers):

| mode | progress | goals | died | vs M (se) | share of the gap M -> O |
|---|---|---|---|---|---|
| M model only | 0.311 | 3% | 72% | | |
| O real game only (oracle) | 0.644 | 28% | 9% | +0.333 (0.056) | 100% |
| H1 real death / goal, model ground | **0.560** | 9% | 9% | +0.249 (0.054) | **75%** |
| H2 model death / goal, real ground | 0.468 | 16% | 44% | +0.157 (0.055) | 47% |
| H3 model's top 4, real game picks | 0.374 | 19% | 50% | +0.063 (0.052) | 19% |
| H4 real game only near a rare object / tile | 0.456 | 16% | 44% | +0.145 (0.053) | 44% |

Per decision, on the M episodes (3712 decisions; every candidate's real outcome logged):
- The chosen plan: model P(dead) 0.095, real 0.447; model ground 16.9, real 11.1 tiles. A surviving candidate existed in
  95% of the decisions; the real best of the 32 dies in 5%.
- Optimizer's curse vs number of candidates (random subsets, the model picks): k = 1 / 4 / 8 / 32: real dead 0.53 /
  0.45 / 0.42 / 0.45, model P(dead) 0.43 / 0.18 / 0.13 / 0.10. Beyond 8 candidates the search only makes the model more
  confident, not the pick safer.
- The danger ranking within a state is not blind (AUC 0.75, dying vs surviving candidates of the same decision; novel
  0.73, familiar 0.76); it fails at the top, where the plans promise the most ground.
- Novel decisions (a rare object / tile near Mario, 35%) carry 36% of the lost value; familiar ones 64%.
- Selection rules offline (expected real outcome of the pick): greedy dies 44.7%; softmax alone does not help
  (43-44%); "safe" (only plans with P(dead) <= the lowest + 0.1) 38.7% greedy, 35-38% with softmax T 2-8; a
  decision-wide novelty penalty changes nothing (it shifts all plans alike).

The death judgement is the main loss (75% of the gap with a perfect one and the model's own ground), about half of
which happens near things the model has not seen. The fix has to make the plan-level danger judgement better at the
top of the ranking (plan-specific caution near unknown things, safe choice, learning from own attempts:
`scripts/dev/wm/attempts.sh`).

**Unknown territory, stochastic choice (2026-12-13/14, Felix; `scripts/dev/wm/attempts.sh` phase A).** Planner
options: `--unk-p 0.5 --unk-tile 0.2` (every imagined decision with an object of a type rare in training within 24 px
of Mario, or a rare tile id around him, adds that death probability: "never seen = dangerous by default"; the rare
objects of the real start state are tracked through the rollout by slot and by start position, since the model
deletes or renames objects it does not know), `--safe 0.1 --temp 4` (only plans with P(dead) <= the lowest + 0.1,
sampled ~ exp(value / 4)). ospFR, 128 candidates, fold 0, one run each (two chains ran the same plays side by side
by mistake; each line is one complete run):

| rule | progress | goals | died |
|---|---|---|---|
| A0 greedy (as before) | 0.324 | 1 | 24 / 32 |
| A1 unknown territory | **0.346** | 2 | **17 / 32** |
| A2 safe softmax | 0.244 | 0 | 21 / 32 |
| A3 both | 0.170 | 1 | 14 / 32 |

The hazard saves Mario at the new objects (7 fewer deaths) without costing progress; the safe softmax trades deaths
for standing still (A3: 17 of 32 episodes end without progress), which the per-decision offline test could not see.
Phase B (attempts with learning) runs with A1.

**Several attempts with learning (2026-12-14, `attempts.sh` phase B).** Rule A1, 4 attempts per held-out episode.
Arm L records every attempt (the chosen plan + 7 sticky plans every 2nd decision, real outcomes), then fine-tunes on
80 base files + all its own recordings so far (1 epoch, `--rollout 1`, lr 1e-4) and counts the object types it met
>= 300 frames as known (no hazard). Arm C (control) gets the same fine-tunes on the base files only. The player never
sees teacher data of the held-out levels, only its own play. Paired per (level, start), 32 episodes:

| attempt | L progress | goals | died | C progress | goals | died | L vs C | probe dead@30 AUC / Brier (L, C) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.270 | 0 | 18 | 0.299 | 2 | 15 | -0.029 (0.045) | 0.772 / 0.177 (same model) |
| 2 | 0.373 | 2 | 16 | 0.285 | 1 | 14 | +0.088 (0.043) | 0.810 / 0.145 vs 0.788 / 0.164 |
| 3 | 0.398 | 3 | 12 | 0.271 | 2 | 16 | +0.128 (0.050) | 0.816 / 0.139 vs 0.772 / 0.177 |
| 4 | **0.405** | **6** | 15 | 0.261 | 2 | 16 | **+0.145 (0.049, 18+/6-)** | 0.835 / 0.124 vs 0.777 / 0.176 |

L gains +0.136 (se 0.050, 20+/5-) from attempt 1 to 4, C loses -0.038 (0.030): the gain comes from the own recordings,
not from the extra training. Run-to-run noise with the same model and rule (A1, L1, C1): differences up to 0.076
(se ~0.04). L4 = 0.405 is the best the world-model player has reached on fold 0 (before 0.378-0.384), 6 goals its
most. The probe (held-out teacher test set, which L never trains on) improves too: the own attempts teach the model
the new levels' objects in general, not only the plans it tried. Per level the gains sit where the player first died
at new things: ChocolateIsland3 (0.14/0.29 -> 0.62/0.99), VanillaDome5 start 0 (0.06 -> 0.95), YoshiIsland1 start 20
(0.01 -> 0.95), L54 start 0 (0.31 -> 0.81), LE8 (+0.08..0.15); levels it already cleared or never passes (L0F, L49,
L5A, LEC, the Bridges) stay. Attempt-to-attempt the progress per episode still jumps (e.g. Bridges1 0.20 -> 0.04):
one attempt is a noisy measure.

**More attempts (2026-12-14, Felix: how far does it go?).** L continued with the same loop to 8 attempts (fine-tunes
Lft4-Lft7 on base + all own recordings so far):

| attempt | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| progress | 0.270 | 0.373 | 0.398 | 0.405 | 0.347 | **0.444** | 0.426 | 0.419 |
| goals | 0 | 2 | 3 | 6 | 4 | 5 | **7** | 5 |
| died | 18 | 16 | 12 | 15 | 13 | 11 | **7** | 12 |
| vs attempt 1 | | +0.103 | +0.129 | +0.136 | +0.078 | +0.174 | +0.156 | +0.150 (19+/3-) |
| probe dead@30 Brier after the fine-tune before | 0.177 | 0.145 | 0.139 | 0.124 | 0.120 | 0.123 | 0.131 | 0.132 |

Most of the gain comes in the first 2-3 attempts; after that it levels off around 0.42-0.44 (attempt 5 is a dip of one
noisy play). The held-out teacher probe improves until fine-tune 4 and then slowly worsens while the play stays at its
best: the model specialises on what its own play meets. The levels split in three groups:
- learned in 2-3 attempts and kept: YoshiIsland1 (0.62/0.01 -> 0.95/0.95), VanillaDome5 (-> 0.91-0.95), L54, LE7,
  ChocolateIsland3 start 0 (0.14 -> 0.62);
- slow climbers: LE8 (0.28 -> 0.43-0.45), ChocolateIsland2 (0.07 -> 0.25-0.71), Bridges2 start 20 (0.09 -> 0.26);
- stuck at exactly the same spot in every attempt, mostly without dying (stalls): L0F (0.03), L49 (0.01), L5A (0.03),
  LEC (0.20), DonutPlains3 (0.73), Bridges1. Learning from its own attempts cannot help here: the player never gets
  past the obstacle, so it never sees what is behind it. These need exploration (or the obstacle is something the
  planner's 30-decision plans cannot solve, e.g. a door / key / climbing).

**Replication with fine-tune seed 1 (2026-12-14, `runs/smw/attempts_s1`).** L: 0.306 / 0.381 / 0.355 / 0.388 /
0.439 / 0.410 / 0.398 (attempts 1-7; L5: 6 goals, 7 deaths); control C: 0.282 / 0.308 / 0.282 / 0.284. L4 vs C4
+0.104 (se 0.048), L5 vs L1 +0.134 (0.043, 19+/6-); the control stays flat as in seed 0. Same picture: a jump in
the first attempts, then around 0.40-0.44.

### Brain-view video (2026-12-14)

`scripts/dev/wm/brain_record.py` plays one level with the best player (ospFR, or a fine-tuned model after its own
attempts, with the unknown-territory hazard) and keeps per decision:
- the model's input: objects with type, position and the "unknown" flag; the 22 x 28 terrain window;
- the transformer's activity: every token's hidden state after each of the 6 layers, and the Mario token's attention
  (captured with forward hooks and an explicit attention computation on the batch-1 path);
- the chosen plan's and the alternatives' imagined futures, with P(dead) including the hazard;
- all 128 candidates' values.

`scripts/dev/wm/brain_video.py` replays the episodes in the emulator and draws a 1920 x 1080 dashboard in the
think-video style:
- **game:** the imagined future, the alternatives, the imagined enemies, unknown objects marked "?", and attention
  lines to the objects;
- **input:** a minimap of the tile classes, shaded by attention to the terrain patches;
- **neurons:** the Mario token after each layer, and every token after the last layer, each neuron as a z-score over
  the episode;
- **imagination:** the plan's buttons, the risk curve and the candidate scatter;
- **below the game:** a SNES controller and the learning curve over attempts.

Example (fold 0 held-out):

| level, start | attempt 1 (ospFR) | attempt 6 (Lft5, fine-tuned on its own attempts 1-5) |
|---|---|---|
| YoshiIsland1, 20 | 0.82, died | 0.95, goal |
| VanillaDome5, 0 | 0.30, stalled | 0.95, goal |
| ChocolateIsland3, 20 | 0.14, stalled | 0.62, stalled |

## Diagnosis

- **The planning scheme is sound.** With the real game as the model (`scripts/dev/wm/oracle_mpc.py`) the same MPC
  reaches 0.590, as good as the emulator lookahead. Stall exploration does not raise it (0.581): the remaining stuck
  spots (Bridges2, L16, L5A, L49, L0F) need maneuvers that no 4-s plan from the candidate set finds.
- **The model's danger judgement on new levels is the gap** (0.15 vs 0.59). `scripts/dev/wm/diag_test.py`: on held-out
  levels deaths within the next 1-2 / 3-8 decisions are foreseen only 33-49% of the time (known levels ~69%); the
  worst levels have mechanics rare in training (slopes in ChocolateIsland3, water in L4B, many harmful enemies in
  DonutPlains3).
- **Danger is recognised too late.** Death traces of the model alone on held-out levels (`trace` in the play json):
  the chosen plan's P(dead) is ~0.15 until 4 decisions before the death, then 0.27, 0.41, 0.49, 0.50; 72% of deaths
  had P(dead) < 0.3 four decisions (~0.5 s) before, when an escape was still possible.
- **What is around Mario when a near death is missed** (`scripts/dev/wm/miss_context.py`, base model, held-out: 3638
  branch points with a missed death within 8 decisions vs 1112 with only foreseen ones; channel present in the 9 x 9
  cells around Mario): hazards (spikes, lava) are near in 39% of foreseen deaths but only 6% of missed ones (the model
  knows them); stompable enemies are 1.8x and solid ground 1.3x as common in misses as in foreseen deaths; slopes and
  water are not over-represented. The misses are about enemies and their interaction with Mario and the terrain on new
  levels, not about unknown object types.
- **Random errors are not the problem, systematic ones are.** The oracle planner with death verdicts flipped at random
  (a dying plan judged alive with p = 0.5, a living plan judged dead with p = 0.3, independently per plan) still reaches
  0.540 (died 56%); with p = 0.2 / 0.1 0.494 (32 runs each, so both within noise of the perfect 0.590). The world model's errors are correlated: it misjudges a whole situation, so every candidate is
  wrong the same way and the planner cannot average it out. Even blindness per situation is survivable if it is
  random in time: with every dying plan judged alive in a random half of the decisions (`--blind 0.5`; 27 of 32 runs
  finished before earlyoom stopped the run) the oracle planner still reaches 0.466 (perfect: 0.539 on the same runs),
  dying in 48% of runs, because it re-plans at the next decision and sees the danger then. The world model's blindness
  persists over the whole approach to a danger (the death traces above), which is what defeats re-planning.
- **Mutated levels are new to the model** (wm_op2 on them: Brier 0.13 vs 0.10 on known levels; near deaths caught
  33-54%) and training on them improves the near-term danger prediction on held-out levels (Brier@8 0.125 -> 0.115).

## Memory

The sprite speeds (2 bytes per cell) used to be held dense in pinned host memory: 16-18 GB for all data, which filled
RAM and swap (and earlyoom killed the long runs). Only ~0.6% of cells move (~4 per frame), so `to_gpu` now keeps them
sparse on the GPU (frame offsets, cell, speeds; `gather_vel` rebuilds the dense input per batch, identical values).
All data (230k branch points, 13.5M frames): host memory 2.6 GB instead of 21-27 GB, 11.7 GB on the GPU, same speed
(~9 batches/s). The trainer also sets glibc's mmap / trim threshold to 128 KB (heap fragmentation from per-batch
buffers grew the process ~2 MB/s).

## How to reproduce

```
scripts/dev/wm/collect_f0.sh END_TRAIN END_TEST          # A* branch data (train / test)
scripts/dev/wm/onpolicy_rounds.sh                        # on-policy rounds (op1, op2)
.venv/bin/python scripts/smw_wm_collect.py --fold 0 --part train --mutate --out runs/smw/wm_f0/mut --workers 14 --until HH:MM
PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/smw_wm_train.py --data runs/smw/wm_f0 \
    --extra runs/smw/wm_f0/op1 runs/smw/wm_f0/op2 runs/smw/wm_f0/mut/train --epochs 5 --out runs/smw/wm_f0/final --tag wmall_s0
PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/dev/wm/diag_test.py WEIGHTS.npz
WM=WEIGHTS.npz scripts/dev/wm/wide_prior.sh 0 15          # wide play tests, no prior / prior 15
PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/oracle_mpc.py --plans 24 --parts test   # upper bound
```

Always start GPU Python with `env -u HSA_OVERRIDE_GFX_VERSION`. Data and models are backed up in the private
EchoMario-data repo (`runs/smw/wm_f0`).
