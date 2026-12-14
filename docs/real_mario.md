# Real Super Mario World (SNES)

Can the frozen reservoir play the real game, not just the toy platformer? This page covers
running Super Mario World in an emulator, turning it into input for the reservoir, a look-ahead
teacher built on emulator save-states, and what a reservoir student learned.

## Setup

No ROM is included or downloaded. You need a dump of a cartridge you own.

```bash
pip install -e ".[smw]"                     # stable-retro (emulator + game integrations)
# headerless US ROM, SHA-1 6b47bb75d16514b6a476aa0c73a683a2a4c18765.
# A .smc with a 512-byte copier header: tail -c 524288 game.smc > smw.sfc
python -m stable_retro.import <dir containing smw.sfc>
pytest tests/test_smw.py                    # skipped when the ROM is missing
```

stable-retro ships save-states at the start of 25 levels. The 19 horizontal, non-water levels
are used: 13 for training (`TRAIN_LEVELS`) and 6 held out (`TEST_LEVELS`) in
`src/echomario/envs/smw_env.py`.

## From the game to reservoir input

`SMWEnv` reads the game's RAM after every step (2 frames, 30 decisions per second):

- **Tile grid around Mario** (16 rows × 20 columns of 16-pixel tiles, Mario's feet at row 10,
  column 4) from the level's Map16 tile table (`$7EC800`/`$7FC800`, screen-major layout). Tiles map
  to channels using vanilla SMW tile behaviour. 0x100–0x110 are ledges you can stand on and jump
  through from below (*platform*). 0x111–0x1FF are blocks, pipes and slopes (*solid*). 0x2B–0x2D
  are coins.
- **Sprites** from the 12 sprite slots (status `$14C8`, number `$9E`, position `$E4/$14E0`,
  `$D8/$14D4`). Power-ups count as *item*, everything else (except Yoshi and the goal tape) as
  *enemy*.
- **Four scalars**: horizontal and vertical speed, on ground, powered up. 1604 inputs in total,
  laid out like the toy platformer's screen, so the reservoir's local receptive fields work unchanged.

Progress is Mario's x position (`$94`). Death is the death animation (`$71 == 9`) or falling
below the level. The goal is the end-of-level timer (`$1493`). Message boxes (`$1426`) freeze the
game until a button is pressed, so the env closes them itself.

Things that cost time to find:
- stable-retro's `get_ram()` puts the 8 KB `$0000` mirror and 2 KB SRAM before the 128 KB WRAM, so
  WRAM starts at offset 10240.
- Only one emulator per process: training workers use `maxtasksperchild=1`, and `close()` must drop
  every reference to the emulator.
- Restoring a save-state blanks the frame buffer until the next frame. The video grabs the screen
  before the teacher plans.

## The teacher

`SMWPlanner` (`src/echomario/experts/smw_planner.py`) saves the emulator state, tries each of 6
first actions for 4 steps, then 5 continuation macros for 30 steps: run, hop (press jump,
release, press again; SMW only starts a jump on a fresh press), long jump, wait-then-hop and
run-up (back up, then run and jump for wide gaps). It picks the action with the best continuation.
The score is pixels of new progress, −2000 for death, −300 for losing a power-up and +3000 for
the goal. A plan that ends falling below its start height with no ground in view counts as death.
Without that check the teacher happily ran into pits whose bottom was beyond the look-ahead.

It plays at about 3 game steps per second per CPU core (≈600 emulated frames per decision).

| level | teacher | hold run | bunny-hop |
|---|---:|---:|---:|
| Yoshi's Island 1 | finished | 2 % | 62 % |
| Yoshi's Island 2 | finished | 26 % | finished |
| Donut Plains 1 | finished | 8 % | 28 % |
| Forest of Illusion 1 | finished | 4 % | 8 % |
| Donut Plains 5 | 68 % | 6 % | 14 % |
| Yoshi's Island 4 | 60 % | 13 % | 28 % |
| Donut Plains 4 | 48 % | 6 % | 9 % |
| Vanilla Dome 1 | 14 % (stuck at a wall of blocks) | 4 % | 4 % |
| Yoshi's Island 3 | 9 % (moving platforms) | 7 % | 8 % |

Its limits are those of a 1-second look-ahead with fixed macros. Moving platforms, walls of
turn blocks and anything needing a detour defeat it. Letting rollouts run on until Mario lands
(`settle_steps`) made it twice as slow and no better, so that option is off.

## The student

`scripts/smw_imitation.py` uses the same recipe as on the toy game:
- A frozen 3000-neuron reservoir with local receptive fields and multi-timescale leaks.
- A ridge-regression readout on the teacher's q targets (`q_clip` 32 pixels).
- DAgger rounds.

The student decides every 4 steps and holds its choice, like the teacher. Switching every step
cut jumps short, because SMW's jump height depends on how long the button is held.

**DAgger rescues.** In plain DAgger the student dies early on most levels, so each round adds
labels only from the first tenth of every level (~500 new samples per round). With `--rescues N`,
a student death in a labelled episode rewinds 2 s using a save-state (reservoir state included).
The teacher then drives for 80 steps and hands control back. One episode now covers most of
the level.

### Results (7 training levels, 7 held-out levels, best of 8 DAgger rounds)

Mean progress (fraction of the level) on the training levels and on held-out levels:

| | training levels | held-out levels | levels finished |
|---|---:|---:|---:|
| teacher (look-ahead planner) | ~0.80 | – | 4 of 7 training |
| reservoir student, plain DAgger (3 rounds) | 0.28 | 0.09 | Yoshi's Island 2 |
| reservoir student, DAgger with rescues (best round) | 0.40 | 0.09 | Yoshi's Island 2 |
| same, taller 22 × 24 view (see below) | **0.48** | 0.09 | Yoshi's Island 2 |
| bunny-hop (constant run + jump) | 0.35 | 0.12 | Yoshi's Island 2 |
| hold right + run | 0.09 | 0.08 | none |

Per training level (student with rescues vs bunny-hop): Yoshi's Island 1 0.63 / 0.62,
Yoshi's Island 2 finished / finished, Donut Plains 1 0.32 / 0.28, Forest of Illusion 1 0.08 / 0.08,
Donut Plains 5 0.36 / 0.14, Yoshi's Island 4 0.20 / 0.28, Donut Plains 4 0.26 / 0.09.

What this says:

- **The reservoir does play the real game**, from RAM-derived tiles, with only a linear readout
  trained and no reward. It runs, times jumps over gaps and enemies, and finishes Yoshi's Island 2.
- **But on real SMW it is only a little better than the bunny-hop floor**, and only on levels it
  was trained on. It clearly beats bunny-hopping on Donut Plains 4 and 5, ties on the rest, and does
  not transfer to unseen levels. On the toy game the same recipe reached 55 % of unseen levels
  against a 40 % floor.
- **Data, not just the readout, was the first bottleneck.** Plain DAgger plateaued at 0.28 because
  the student never got deep into a level. Rescues tripled the labels per round (16k after 8 rounds
  vs ~4k) and lifted training progress. The agreement with the teacher's choice stays near 0.45,
  and progress moves up and down between rounds by ±0.1 (7 levels, one episode each).
- **The teacher is the second bottleneck.** It finishes 4 of the 14 levels it was run on. Its
  1-second look-ahead cannot plan around moving platforms or walls of turn blocks.

**A taller view helps.** In a high jump Mario rises out of the 16-row window and the reservoir
loses sight of the ground it has to land on. With a 22 × 24 window (12 rows above the feet, 6
columns behind; `--grid 22,24,12,6`, 2644 inputs) and everything else unchanged:

| | best round | mean of last 3 rounds | held-out |
|---|---:|---:|---:|
| 16 × 20 window, rescues | 0.40 | 0.32 | 0.09 |
| 22 × 24 window, rescues | **0.48** | **0.44** | 0.09 |

Per training level in the best round: Yoshi's Island 1 0.43, Yoshi's Island 2 finished, Donut Plains 1
0.60, Forest of Illusion 1 0.30, Donut Plains 5 0.31, Yoshi's Island 4 0.61, Donut Plains 4 0.17.
That is now clearly above bunny-hopping (0.35) on the training levels. Held-out levels do not move:
the student learns these levels, not yet the game.

## Version 2: corrected input, better teacher, a cleaner test

The results above use observation v1 and teacher v1. Checking them turned up enough problems that the setup
was rebuilt (`--obs v2 --teacher v2`); v1 stays available so the runs above reproduce.

**Observation v2** (`SMWEnv(obs='v2')`, 22 × 28 window, 9259 inputs):
- Tiles are classed by their *measured* behaviour. `scripts/smw_tile_probe.py` wrote each of the 512 Map16
  tiles into a running level next to Mario and read the game's own flags (`src/echomario/envs/smw_tiles.py`).
  The v1 rule (0x111 and up = solid) was wrong for 2689 cells of the 24 levels: 1070 passable cells shown as
  walls, 774 water cells missing, 637 lava/muncher cells shown as ground, 128 slopes shown as walls, 76 coins.
- Water on an interactive layer 2 (Yoshi's Island 4) and level-wide water (Forest 2) are read too: the water
  channel matches the game's in-water flag in 99.6 % (YI4) and 98.2 % (VD2) of frames.
- 15 channels: solid, ledge, slope, water, climbable, deadly (incl. the void below the level), coin, stompable
  enemy, harmful enemy (incl. cluster sprites such as Boo rings), platform sprite, item (incl. carryable
  sprites), projectile, goal tape, sprite x / y speed. Sprites cover their hitbox from the ROM's clipping table.
- 19 numbers of Mario's state (speed, on ground, position inside his tile, power-up, swimming, climbing,
  ducking, spin jump, carrying, star, invulnerable, Yoshi, facing, P-meter, standing on a sprite).

**Teacher v2**: v1's 1-second scores plus a 3-second safety check that vetoes an action when every 3-second
plan from it dies. Ranking actions by 3-second scores directly made the teacher procrastinate. Its pit check
looks straight down to the level bottom (`SMWEnv.ground_below`); v1 looked into the student's observation
window, so the teacher's decisions depended on the window size. A patience rule stops it from waiting forever.
Alone on 7 levels it finishes 5 (v1: 4).

**Speed**: `scripts/build_snes_core.sh` builds stable-retro's snes9x with a switch to skip drawing; rollouts
are 1.55× faster with identical RAM, and macros share their common prefixes: 1.65× per teacher decision.

**Replay logs**: `--save-data` stores every labelled episode as actions plus rewinds; any observation
encoding is rebuilt from them without the teacher (`replay_observations`, verified bit-exact).

**A/B/C split** (`--split-file`, `runs/smw/make_split.py`): all 24 levels, sorted by bunny-hop progress and
dealt into three equally hard groups. A (9 levels) trained in full; B (7) first half trained, second half tested
from a mid-level state the teacher reached (`scripts/smw_midpoints.py`); C (8) never seen.

### Results (6 DAgger rounds, 20 k labels, 3 start delays per level)

| | best round | final round | bunny-hop |
|---|---:|---:|---:|
| A: full levels, trained | 0.29 ± 0.06 | 0.22 ± 0.05 | 0.22 |
| B: first halves, trained | 0.20 ± 0.03 | 0.18 ± 0.04 | 0.17 |
| B: second halves, not trained | 0.20 ± 0.02 | 0.21 ± 0.04 | 0.20 |
| C: unseen levels | 0.09 ± 0.01 | 0.08 ± 0.01 | 0.13 |

The student is at best a little above bunny-hopping on what it was trained on, at the bunny-hop level on the
untrained second halves, and below it on unseen levels: it learns these levels, not the game.

**Which reservoir generalizes?** `scripts/smw_cv_lab.py` fits readouts on 3 of 4 folds of levels and scores the
held-out levels against the teacher's labels (quality of the chosen action on the 0..1 target scale).

| features | held-out | fitted levels |
|---|---:|---:|
| constant action (bias only) | 0.823 | 0.823 |
| reservoir 500 / 1000 / 3000 / 6000 | 0.839–0.840 | 0.843–0.851 |
| reservoir + raw input | 0.839 | 0.855 |
| raw input, no reservoir | 0.836 | 0.871 |

Every configuration gains under 0.02 over a constant action on held-out levels, and the best regularization is
very strong. Size, seeds and raw input change nothing there. More capacity fits the training levels better
without carrying over, so the limit is 16 training levels for a linear readout, not the reservoir.

## Version 3: more levels, honest labels, teacher v3 (2026-11-22)

**More levels.** `scripts/smw_level_catalog.py` loads every level number through the RAM override
(`$0109` + game mode `0x0F`) and keeps the distinct layouts: 40 new playable levels (`L01` … `LFF`, states in
`~/.cache/echomario/levelstates`, not in git). `SMWEnv` also builds variants (`Level#m<seed>`: pits, block walls
and extra enemies cut into flat ground).

**The teacher's "deadly" labels were half wrong.** `scripts/smw_label_check.py` / `smw_relabel_deadly.py`
retry every deadly (moment, button) with 100 random sticky button sequences for 3 s: 45 % of v2's 15,818 deadly
labels are survivable. The fixed macros missed the escape, so "deadly" partly meant "this level confused the
search". With corrected labels, predicting danger on unseen levels improves (AUC: local features 0.60 → 0.72,
reservoir ridge 0.53 → 0.61, MLP 0.61 → 0.69; within levels 0.72–0.83 → 0.84–0.90).

**Teacher v3** (`teacher_config('v3')`): v2 plus (1) the random rescue search for every action scored deadly
(it corrects the scores only; the teacher acts on rescued actions only when nothing else survives), and
(2) plan follow-through: after 3 decisions without progress it keeps executing its last plan, which stops v2's
endless idling ("wait, then back up" always outscored "back up now"). On 93 levels both played: mean progress
0.56 → 0.62. Data: `runs/smw/v3_all`, 64 levels + 48 variants, 24 k moments (`scripts/smw_collect.py`).

**Offline transfer appears** (`scripts/smw_scaling.py`, 4 folds of 16 held-out levels, variants with their
level; q = teacher rating of the chosen button):

| training levels | constant button | reservoir ridge | gain |
|---:|---:|---:|---:|
| 1 | 0.765 | 0.738 | −0.027 |
| 4 | 0.744 | 0.799 | +0.055 |
| 16 | 0.757 | 0.826 | +0.069 |
| 48 | 0.759 | 0.846 | +0.087 |

Positive in every fold at 48 levels (+0.066 to +0.106; v2 data, 12 levels: +0.014). The MLP overfits (final
+0.017). Numbers after the variant replay fix (see the DAgger section; before: +0.072 at 48 levels).

**…but not in play** (`scripts/smw_closed_loop.py`: the 48-level ridge student plays the 16 held-out levels
alone, 2 start delays):

| policy | mean progress | died |
|---|---:|---:|
| ridge student (alpha 10 / alpha 1) | 0.171 / 0.175 | 72 % / 70 % |
| constant button (4-step cadence) | 0.185 | 70 % |
| bunny-hop | 0.239 | 87 % |

Behavioural cloning on the teacher's states does not carry over to the student's own states: one wrong
decision puts it where no label exists. The next step is DAgger with teacher v3 on many levels.

**The reservoir as a critic**: a second readout fitted to the teacher's raw scores per action explains 44 % of
their variance (state value: 50 %); the raw input explains 60 % (67 %). With the rich v2 input the random
3000-neuron projection loses information. Memory settings barely matter.

## DAgger with teacher v3, and why the student still dies (2026-11-23)

`scripts/smw_dagger.py`: level fold 0 of the scaling / closed-loop tests (16 unseen levels, 2 start delays);
the student trains on the other 48 base levels and their variants (84 episodes per round). Round 0 is the
offline student (teacher data only); each round the student plays every training level while teacher v3
labels every decision (teacher share 0.3 in round 1, then 0; up to 3 rescue rewinds after a death; random start
delay 0..40), and the ridge readout is refitted on all labels. Alpha is chosen each round by closed-loop
progress on the training levels; the unseen levels never choose anything. About 3 h per round on 7 cores.

| round | labels | alpha | unseen levels: progress | died | training levels: progress | died |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (offline) | 18 963 | 0.01 | 0.132 ± 0.021 | 94 % | 0.209 | 86 % |
| 1 | 34 049 | 0.001 | 0.169 ± 0.035 | 91 % | 0.228 | 95 % |
| 2 | 48 189 | 0.001 | 0.137 ± 0.022 | 94 % | 0.233 | 86 % |
| 3 | 61 886 | 0.001 | 0.156 ± 0.028 | 91 % | 0.237 | 83 % |
| 4 | 75 782 | 0.001 | 0.153 ± 0.031 | 91 % | 0.256 | 87 % |

Fold 0 references (`smw_closed_loop.py`): constant button 0.134, bunny-hop **0.217**. (Round 1 was collected
by an alpha-10 student; at alpha 10 the readout barely reacts to new labels: only 6 of 84 training levels
changed, so alpha selection was added and the run restarted from round 1's data.)

DAgger runs as intended (collection progress 0.41-0.45 with rescues, 14-15 k new labels per round), but the
student improves only slowly even on the levels it is labelled on (0.209 -> 0.256 after 4 rounds, 57 k DAgger
labels, ~9 h) and stays flat and below bunny-hop on unseen levels (0.15 ± 0.03 from round 1 on; the best
unseen number in the per-alpha log, 0.191, is a different alpha and was not selected). Per-round results:
`runs/smw/dagger_v3_f0_results.json`.

**Why** (`scripts/smw_dagger_probes.py`, `smw_label_duplicates.py`, `smw_label_noise.py`):

- *Critical states decide.* In ~10 % of decisions one button is deadly and another is safe. There the student
  picks a deadly one 12-20 % of the time; over ~150 decisions per level that is almost always a death.
- *Not capacity.* An MLP readout fits the labels far better (q 0.978 vs 0.885) and plays no better (training
  levels 0.236, unseen 0.143). Weighting critical states 10-50x drives the in-sample unsafe rate to 2-4 %
  without changing play.
- *Not the reservoir.* On new states of the same training levels (round 2, trained on everything before), every
  learner picks a deadly button on 27-35 % of critical states, the same as the safest single button (30.5 %):
  ridge or MLP, on reservoir features or on the raw tile input, weighted or not. Safety does not generalize
  beyond the exact states that were labelled.
- *The labels at borderline states are partly random.* Decisions with exactly identical input on the same level
  (`smw_label_duplicates.py`) disagree on whether a button is deadly in 20 % of button verdicts (47 % of
  repeated critical observations; mostly Mario standing still, consecutive decisions of one episode). Replaying
  both copies (`smw_label_ram_diff.py`, every replayed input checked against the stored one) shows the same
  moment with almost identical RAM, and fresh planners give both copies the same verdict (1 % differ,
  `smw_label_rescore.py`). The same state rescored with another rescue seed differs in 8.5 % of verdicts here
  (2-3 % on random critical states, `smw_label_noise.py`). So the disagreement is the teacher's random rescue
  search (and its internal history during collection), not hidden game state.

**A replay bug, found on the way:** `attach_streams` (smw_readout_lab.py) did not pass `mutate` to the replay, so
the 48 variant episodes of `v3_all` (~11 k of 24 k moments) were replayed on the unmodified base level: their
input streams and reservoir features did not match their labels (83 % of their feature rows changed after the
fix; base levels unchanged). Live DAgger labels (rounds 1+) were not affected; the offline data of round 0
and the training data of every round, the v3 scaling and closed-loop results above, and the first version of
the label checks were. Fixed in fdbefbe; the label checks above are on the fixed data, the scaling and
closed-loop tables of Version 3 are corrected (offline gain +0.087 instead of +0.072; play unchanged).

So more DAgger labels do not teach safety on new states, and the teacher's own verdicts at borderline states
are noisy. Candidate next steps: make the teacher's verdicts consistent (rescue search seeded by the state, or
more rollouts), and rerun DAgger on the fixed features.

## A* teacher (2026-11-23)

`src/echomario/experts/smw_astar.py`, teacher names `astar` / `astar-div` (smw_imitation.py, smw_collect.py,
smw_dagger.py). A deterministic search replaces v3's fixed macros and random rescue rollouts: every button
(held 4 steps, the decision cadence) is scored by the best plan found within 88 steps, searching sequences of
4-step segments of any of the 8 buttons over emulator save-states.

- value: progress beyond Mario's x now (not the episode's furthest x, so the scores depend on the state),
  goal bonus, hurt penalty, plus 0.1 x mean progress over the plan (no procrastination); dying or ending in
  a pit is deadly.
- A* bound from Mario's speed and P-meter (measured: +0.375 px/step², run 4.6 px/step, P-speed 6.1 px/step
  after ~28 steps at run speed); children are emulated lazily; coarse duplicates are merged.
- verdicts depth first (deadly = no surviving plan in 400 steps of search), then best-first for the values of
  the buttons within 32 px of the best (q targets clip there anyway).
- stall mode: when nothing gains 16 px, progress is measured beyond the stall x and the search is breadth
  first over distinct Mario states with 240 steps; finds run-ups (Forest3's ledge at x 306).
- the plan behind the executed button is replayed at the next decision; if it survives, its first button
  cannot be deadly (a found escape is not lost).
- `astar-div` picks randomly among buttons within 4 px of the best when it drives (diverse trajectories);
  the labels do not depend on that choice.

Checks (scratch scripts, 4 levels): label quality does not depend on the search budget: 1000, 2000 and 4000
emulator steps give exactly the q targets and deadly verdicts of 8000 (80 states, 25 with deadly buttons). The
first version planned in 6-step segments (not aligned with the 4-step decisions) and walked into states where
every button was deadly; aligned segments and plan replay fixed that.

| level | v3 | A* | A* s / decision |
|---|---:|---:|---:|
| YoshiIsland2 | 0.95 goal | 0.95 goal | 3.6 |
| DonutPlains1 | 0.95 goal | 0.86 (lower path ends at a 7-tile wall, the way back is longer than 8 s) | 8.3 |
| Forest3 | 0.33 | 0.33 | 11.3 |
| VanillaDome1 | 0.14 | 0.14 | 12.5 |

Most of the cost is in hopeless stalls (8000 steps per decision, then 2000 after two failures) until the
stagnation limit ends the episode; outside stalls a decision costs 2-4 s on one core (v3 ~5 s).

Teacher-only data with the A* teacher on the 112 specs of `v3_all` (resumable, low priority):

```bash
scripts/smw_astar_collect.sh 2      # start / resume with 2 workers -> runs/smw/astar_all
scripts/smw_astar_collect.sh stop
```

**First 25 of 112 specs (stopped for a shutdown, 2026-11-23):** the A* teacher is *worse* than v3 on the
full set. Mean progress 0.485 vs 0.647; better on 2 levels (ChocolateIsland3 1.00 vs 0.63, YoshiIsland3),
worse on 11, equal on the rest. Big losses: Forest1 0.12 vs goal, ChocolateIsland1 0.10 vs 0.84,
Forest5 0.28 vs goal, VanillaDome3 0.36 vs 1.00, ChocolateIsland2 0.46 vs 1.00, VanillaDome5 0.59 vs goal,
VanillaDome4 0.07 vs 0.25. Per level list: `runs/smw/astar_vs_v3_partial.txt`. Next step: look at where
A* gets stuck on those levels (`scripts/dev/astar/astar_diag.py`); likely the 8 s horizon / stall search is
too short for obstacles v3's long random rollouts get past. Don't build A* features or run DAgger with it
until it is at least on par with v3. The collection resumes with `scripts/smw_astar_collect.sh N`
(the 25 finished episodes are kept).

Diagnostic scripts used while building the teacher are in `scripts/dev/astar/` (budget check, per-level
diagnosis, smoke test, profiler, emulator speed and Mario acceleration measurements).

### Why A* lost, and fixes (2026-11-24 to 2026-12-03)

Replaying the lost episodes (`scripts/dev/astar/replay_end.py`, `probe_state.py`, `why_ground.py`):

1. **False "safe" over pits** (Forest1, VanillaDome3). The pit check counts any ground in a 3-tile column
   under Mario, so the far wall of a pit counted as ground and plans ending mid-air over a pit were safe.
   Bigger budgets did not help (40 000 steps: every plan ended in the pit). Fix: a plan that ends in mid-air
   is played on with a few held buttons until Mario lands; doomed if all die (`_land`).
2. **Dishonest "deadly" verdicts.** Depth-first verdicts only vary the last segments of a doomed line, so
   stopping before the pit was never tried. Fix: before calling a button deadly, hold one button after it
   (stop, brake, bunny-hop, run) to the horizon; and while every button looks deadly, search on up to 12 000
   steps (`panic_budget`).
3. **Stall mode accepted lines that are alive only for the moment** (running into a pit at full speed).
   Fix: such a line must survive 48 more steps with some held button (`_survives`).
4. **Walls that need a run-up at the right time** (Forest5 x 1410: back off, run, jump onto a ledge, but an
   enemy on the ledge must have moved first). Breadth-first stall search merges states regardless of time,
   so "wait, then go" was pruned. Fix: stall mode first tries run-up moves (wait w, back off k, run r, hold
   jump j, run or hop on), then seeded random sticky rollouts (like v3's rescue rollouts, but deterministic
   for a given state), and keeps the remembered plan when it is better than the new search. At the
   Forest5 wall this now finds the way (wait, then run up) where nothing did before.
5. **The low route** (ChocolateIsland1, like DonutPlains1): every plan ends at the same wall at x~515, so
   all buttons tie and astar-div picks randomly (dithering, Mario loses speed). The high route needs a
   P-speed run and a precise jump; plain search finds it only with ~40 000 steps (8 000 with 4 buttons
   after the first segment). Not solved.

Full-level results, one run per level (progress; v3 in brackets):

| config | Forest1 (0.95) | VanillaDome3 (1.00) | Forest5 (0.95) | ChocolateIsland1 (0.84) | ChocolateIsland2 (1.00) |
|---|---:|---:|---:|---:|---:|
| before (collection) | 0.12 | 0.36 | 0.28 | 0.10 | 0.46 |
| fixes 1-2 (8 buttons, deterministic) | **0.92** | 0.46 | 0.28 | 0.10 | |
| + 4 buttons after the first segment | 0.12 | **1.00** | 0.06 | 0.32 | **1.00** |
| + 4 buttons + height preference 0.25 | 0.53 | 1.00 | 0.28 | 0.10 | |
| fixes 1-3 (default at 770626b) | | | 0.28 | 0.10 | |

Single runs are noisy (a different choice early changes the whole run), so no config is clearly best yet.

**2026-12-03, more fixes** (found by replaying the recorded actions: `replay_eval.py` shows how an eval
episode ended, `follow.py` lets a fresh teacher play on from a recorded step):

6. **A wall ahead** (CI1 low route, Forest5): the best plan reaches its furthest x early and waits there.
   When the best plan stops gaining 16+ steps before the horizon, a stall-mode search (long horizon,
   run-ups, approach lines: run to the wall, then try the jump at every segment around the stop) looks for
   a way past and raises the buttons that lead past it (`_ahead`, `ahead_budget`).
7. **Receding horizon drops a working plan** (CI2 x 850): from x 561 the search found a way through, but
   one decision later the re-search (1500 steps) missed it and took a slow line that bumps into the wall.
   Fix: every decision, replay the remembered plan and keep it when the search valued that button lower
   (`keep_plan`, before only when the button looked deadly).
8. **A kept plan that ends in front of a pit at full speed** (VD3): a remembered plan shorter than the
   horizon was judged where it ends (on the ground: safe). Now it is played on with one held button (stop,
   back off, hop, run), for at most one normal horizon (88 steps) past its end (`extend_plan`). Without the
   cap, in stall mode (horizon 240) the extension ran into the next obstacle and rejected plans that were
   fine: CI1 stuck at x 1858.
9. **Ties: button rank, not the remembered plan** (`follow_ties`, off): following the plan on ties fixed a
   held-jump livelock on VD3, but `extend_plan` fixes it too, and following ties cost CI1 0.85 -> 0.38.

Single runs are chaotic (a few frames earlier and an enemy is elsewhere), so from G on every level is played
3 times, the start delayed by 0, 3 and 6 idle steps (`--reps 0,1,2`). Mean progress of the 3 runs (E: one
run; bold: better than v3 by >0.02):

| level | v3 | E: fixes 1-4 | G: + 6, 7 | H: + 8, 9 on, no cap | **K: + 8 capped, 9 off** |
|---|---:|---:|---:|---:|---:|
| Bridges1 | 0.229 | 0.318 | **0.515** | **0.723** | **0.723** |
| ChocolateIsland1 | 0.839 | 0.492 | 0.849 | 0.379 | 0.852 |
| ChocolateIsland2 | 1.000 | 0.265 | 1.000 | 1.000 | 1.000 |
| DonutPlains1 | 0.951 | 0.384 | 0.952 | 0.952 | 0.951 |
| DonutPlains4 | 0.477 | 0.213 | 0.496 | 0.479 | 0.456 |
| DonutPlains5 | 0.946 | 0.461 | 0.951 | 0.952 | 0.951 |
| Forest1 | 0.951 | 0.951 | 0.933 | 0.951 | 0.939 |
| Forest3 | 0.329 | 0.329 | 0.329 | 0.329 | 0.329 |
| Forest4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Forest5 | 0.952 | 0.278 | 0.951 | 0.951 | 0.951 |
| VanillaDome3 | 1.000 | 1.000 | 0.867 | 1.000 | 1.000 |
| VanillaDome4 | 0.252 | 0.440 | 0.195 | 0.141 | 0.126 |
| VanillaDome5 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 |
| YoshiIsland2 | 0.951 | 0.952 | 0.952 | 0.952 | 0.952 |
| **mean** | **0.773** | 0.574 | 0.782 | 0.768 | **0.799** |

Split of H on the 4 levels where G and H differ (3 runs each; Bridges1, CI1, VD3, VD4): G 0.634,
I (extend only, no cap) 0.634, J (ties only) 0.577, H 0.554. K (the defaults since 2026-12-03) is the
best so far and beats v3 on these 14 levels. Still weak: VD4 (0.08-0.69 between runs, v3 0.25; A* dies
there), DP4 (= v3), Forest3 (= v3, both stuck at the same place).

Time per decision: 1.8-6.6 s in K (8 workers). Results: `runs/smw/astar_eval/*.json`
(G and later also hold every action and score, for `replay_eval.py`); harness:

```bash
PYTHONPATH=scripts .venv/bin/python scripts/dev/astar/astar_eval.py --levels Forest1,Forest5,... \
    --config '{}' --workers 4 --out runs/smw/astar_eval/E.json     # config: AStarConfig fields as JSON
```

Opt-in options under test: `deep_children` (buttons after the first segment), `height_w` (prefer landing
higher), `pmeter_bucket` (P-meter in the duplicate key; no effect).

### Wider check, horizon traps, doors and pipes (2026-12-03 to 12-04)

**Wider check (W).** K on the other 50 levels (one run each): 0.654 vs v3 0.657, so the gain on the 14
hard levels does not carry over. Of the 92 K/W runs only 42 finish (>= 0.95).

10. **Horizon traps** (`leaf_check`, `survive_land`; L13, L50, L51): a plan reaches the horizon alive, but
    every held button dies 23-49 steps later. A leaf that would become the best must now also survive on
    (`_survives`: hold the last button, idle, left, run+jump or run until Mario stands, up to 2x48
    steps). L: hard 0.763 (K 0.799), wide 0.676 (W 0.654). Ablation on the levels that moved
    (M_both / M_landonly / M_leafonly): no clear winner; kept on.
11. **Sinking platforms** (Bridges1): no held button survives, so the trap check called everything
    deadly. `_survives` also tries hop patterns, which must be whole segments (run+jump, run+jump, run;
    jump, jump, idle), otherwise the search cannot play what the check accepted (`survive_hops`).
12. **Stagnation counter** (env): reset on any new furthest x (was +1 px; swimming at 1 px per step counted
    as stuck).
13. **Doors and pipes** (`updown`, env `exit`): buttons 8 `up` and 9 `down` (teacher only; the first 8
    are unchanged). The env ends the episode with `exit` when Mario's animation ($71) is a pipe (05, 06,
    07) or door (0D), or the game leaves level mode ($0100 != 0x14) while up is pressed (a door switches
    at once). Leaving level mode otherwise is `left_level` (L01 and LE2 drop to the map while Mario runs
    on flat ground) and counts as dead for the search.

    *Rerun N* valued an exit like the goal everywhere: hard 0.622 (K 0.799), wide 0.672. Doors at the
    end of a room were taken (L1C 0.65 -> 1.00, L11, L4B), but the teacher dove into mid-level
    bonus-room pipes (CI1 at 0.34, DP5 at 0.18, YI2, Forest5, VD5, L19), which end the run, and the 10
    buttons thinned the search (DP1 died at 0.39 in all 3 runs, K: goal).

    Fix (`stall_exits`): up/down and exits only when stuck (stall mode). Outside it an exit counts as
    dead and up/down are not searched (score = -death_penalty). When stuck: (1) the normal guided search
    with up/down and exits on (L14's door); (2) if it finds none, a walking probe: walk left or right one
    segment at a time and press up or down for 3 segments at every stop (L0F, DP3: the pipe or door is
    behind Mario, and the guided search prefers the right); (3) only then the breadth-first stall
    search. Smoke tests O/P/Q: DP1, YI2, CI1, DP5 reach the goal again; exits taken in LF0, L14, L0F,
    DP3, L1C, L01; L4A still stuck.

14. *Rerun R* (stall_exits, 14 hard levels x 3 runs + 50 others): progress hard 0.731 (v3 0.773),
    others 0.725 (v3 0.657). Finished (goal reached): hard 12 of 42 runs (v3 15), others 7 of 50 (v3 4;
    A* only: L22, L4C, L51, LE8; v3 only: L19). DonutPlains5 now leaves at 0.18 through a pipe in all runs.

15. *Through doors and pipes* (`env.through_exits`, `astar_eval.py --through-exits`): `step()` plays the
    room change and the episode goes on in the next room (`info['room']`), 3600 steps; the teacher starts a
    fresh plan there (`new_room()`); the score is finished (goal) or not. Smoke test S: DonutPlains5 now
    finishes through 2 rooms, but most runs get stuck in the next room: ghost houses (Forest4, CI2: the way
    on is not to the right), the Bowser fight (LF0), x-only progress and the 300-step stagnation rule.
    Full rerun T (all 64 levels) running.

## Students on A* data (2026-12-04)

`scripts/smw_astar_dataset.py` turns recorded A* runs (actions + the scores of all 10 buttons at every
decision) into training logs: the emulator replay rebuilds every observation and finds the decision steps
(a room change ends a decision early); 92 runs of R / S replay exactly (0 mismatches): 20,909 decisions on
64 levels (`runs/smw/astar_v4_dev`, not committed; rebuild with the converter). The student now has 10
buttons (up, down) and plays through doors (`job(..., through_exits=True)`).

`scripts/smw_student_v4.py` (prep / ridge / closed): 4 level folds; ridge readout on the 3000-neuron
reservoir (alpha by inner folds); a small CNN (`smw_cnn.py`: tile grids of the decision step and 4 and 8
steps before, 3 conv layers, Mario's state values; trained on the GPU by `smw_cnn_train.py`, fp32 because
bf16 convolutions are 3x slower on the RX 7800 XT). Offline on held-out levels (quality = mean q target of
the chosen button, 1 = as good as the teacher's best; deadly = share of choices the teacher found deadly):

| student | quality | deadly |
|---|---|---|
| best constant button (right+run) | 0.59 | 0.19 |
| reservoir 3000 + ridge | 0.71 | 0.11 |
| CNN (4 sizes / regularisations tried, all 0.68-0.69) | 0.69 | 0.12 |

Closed loop (each student alone on its held-out levels, start delays 0 and 20, through doors):

| policy | progress | goal | died |
|---|---|---|---|
| bunny-hop | 0.239 | 0.02 | 0.86 |
| CNN | 0.186 | 0 | 0.75 |
| reservoir + ridge | 0.184 | 0 | 0.77 |
| constant right+run | 0.183 | 0 | 0.72 |

The same as with v3 data: the offline gain does not carry into play. Ridge plays exactly like the
constant button on 124 of 128 (level, start) pairs; on the training levels too (0.204 vs 0.203). Checked:
the live observations and features equal the replayed ones to 1e-7, so it is not a pipeline bug; the
students press right+run on every step because at the first critical moment (YoshiIsland2 step 48: the
teacher jumps) the readout still prefers running, and then Mario dies.

Capacity test: a CNN trained on all decisions without regularisation (training quality 0.993) playing
its own training levels from the teacher's start leaves the teacher's path after 0-200 steps (ties
between equally scored buttons, or a near-equal button) and dies: mean progress 0.28 vs the teacher's
0.74, 0 goals vs 12. A student that copies the teacher's choices at the teacher's states is not enough:
one slightly different button leads to states the teacher never visited, and the student cannot recover
there. More teacher runs of the same kind will not fix this; the student needs labels on the states it
reaches itself (DAgger with the A* teacher, or noise injected while the teacher drives).

`eval_video.py` replays a recorded eval run as an mp4 with the score of every button
(`scripts/dev/astar/eval_video.py runs/smw/astar_eval/K_capped.json DonutPlains1 out.mp4 [rep]`);
`--frames DIR` in `astar_eval.py` saves a picture of where each exit leads (not committed: game images).

## Videos

```bash
python scripts/smw_video.py --teacher --level YoshiIsland2 --out outputs/smw_teacher.mp4   # writes .actions.json
python scripts/smw_video.py --run runs/smw/rescue_tall --level DonutPlains1 --out outputs/smw_student.mp4
```

Each video shows the game, the tile grid the reservoir reads, all reservoir neurons as a heat map,
a 5-second trace of the 48 neurons with the largest readout weights, and the readout's score for
every button combination.
