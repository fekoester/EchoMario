"""
A* teacher for Super Mario World: a deterministic best-first search over emulator save-states.

Teacher v3 scores every button with a handful of fixed macros plus a random rescue search. Its verdicts at
borderline states are partly random (the same state rescored with another seed flips 2-8 % of the deadly/safe
verdicts; identical inputs within an episode disagree in 20 %), and the fixed macros miss many escapes.

This teacher scores each first button (held ``seg`` steps, the decision cadence) by the best plan found
within ``horizon`` steps, searching over sequences of ``seg``-step segments of any button. The segments are
aligned with the decisions, so a plan found at one decision is still a plan at the next one.

- value of a plan: progress beyond Mario's current x at the horizon (or the goal bonus), minus penalties for
  being hurt, plus ``earliness`` x the mean progress over the plan's segments (progress now beats the same
  progress later: no procrastination). A plan that dies, or ends falling into a pit, is deadly.
- A* bound: the furthest Mario could get from his current x and speed, accelerating at most ``acc`` px per
  step per step up to run speed (``v_run``), and up to P-speed (``vmax``) only once the P-meter could be full
  (measured on flat ground: +0.375 px/step per step, 4.6 and 6.1 px/step, P-meter +4 per step at run speed);
  the same bound for the earliness term. Nodes are simulated lazily: a child is emulated only when it is
  popped, so a straight run costs one segment per level of the tree.
- phase 1, verdicts: each button is searched depth first (deepest node, then best bound, then button prior)
  until a plan reaches the horizon alive (safe) or ``verdict_steps`` are spent / its tree is exhausted
  (deadly).
- phase 2, values: the node with the highest bound is expanded among the buttons that could still matter
  (bound above their best plan and within ``q_clip`` of the best button), until no bound exceeds what has
  been found or the step budget is spent.
- duplicates: a node in the same coarse state as an earlier one of the same first button (Mario's 8-px cell,
  speed bucket, ground flag, power, time bucket of 16 steps) with at least as much progress is dropped. This
  keeps the tree from exploding where nothing makes progress, so detours can be found.
- stalls: when no button gains ``stall_px`` within the horizon (a wall, a ledge or gap that needs a run-up),
  the teacher enters stall mode until Mario gets ``stall_px`` past the stall x (or ``stall_decisions`` pass):
  progress is then measured beyond the stall x (so backing up for a run-up is not undone by "run right
  again"), and the search is breadth first over distinct coarse Mario states (time ignored) with
  ``long_horizon`` and ``long_budget``, which finds run-ups and detours. Scores in stall mode depend on the
  stall x, i.e. on the obstacle Mario is trying to pass.
- memory: the plan behind the executed button is kept; at the next decision it is replayed (deterministic
  emulator), and if it still survives, its first button cannot be scored deadly. A found escape is not lost
  to a search that misses it the second time. (This is the only history the scores depend on; it can only
  turn a wrong "deadly" verdict into a correct "safe" one.)

Only the choice of the action to execute may be randomized among buttons within ``drive_tolerance`` px of the
best (diverse trajectories); the labels (scores) do not depend on it.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from echomario.envs.smw_env import ACTION_NAMES, ALL_ACTION_NAMES, SMWEnv
from echomario.experts.smw_planner import SMWPlanner, SMWPlannerConfig

A = {n: i for i, n in enumerate(ALL_ACTION_NAMES)}  # the first 8 = ACTION_NAMES (teacher v3, student)
PROBES = ('idle', 'left', 'right_run_jump', 'right_run')  # verdict fallback: hold one button to the horizon
# hop on (jump 2 segments, release 1): sinking platforms (Bridges1) need it, no held button survives there.
# Whole segments, so the search can play what the survival test / plan replay assume.
HOPS = (('right_run_jump', 'right_run_jump', 'right_run'), ('jump', 'jump', 'idle'))


def _runups() -> list[list[int]]:
    """Stall-mode moves for walls and ledges: wait w segments (an enemy or platform may need to move), back off
    k (left), run r, hold run+jump j, then run on or keep hopping (what is on the ledge may need another jump)."""
    rr, J, L, idle = A['right_run'], A['right_run_jump'], A['left'], A['idle']
    out = []
    for w in (0, 4, 8, 12):
        for k in (0, 3, 6, 9):
            for r in sorted({k // 2, k}):
                for j in (3, 6):
                    for tail in ([rr] * 12, [J, J, J, rr] * 3):
                        out.append([idle] * w + [L] * k + [rr] * r + [J] * j + tail)
    return out


PRIOR = ('right_run', 'right_run_jump', 'right_jump', 'right', 'idle', 'jump', 'left', 'left_jump')
PRIOR_UPDOWN = PRIOR + ('up', 'down')  # doors, vines (up); pipes (down)


@dataclass
class AStarConfig:
    seg: int = 4  # = the decision cadence (plan_every)
    horizon: int = 88
    vmax: float = 6.25  # px per step (2 frames): P-speed is ~3 px per frame
    v_run: float = 4.75  # run speed without a full P-meter
    acc: float = 0.45  # px per step per step (measured 0.375)
    p_rate: float = 4.5  # P-meter per step at run speed (measured 4; full at 112)
    earliness: float = 0.1
    eps: float = 4.0  # stop expanding a button when no bound beats its best plan by more than this
    q_clip: float = 32.0  # buttons further than this behind the best get a zero target anyway
    budget_steps: int = 1500  # emulator steps per decision (phase 1 may use more)
    verdict_steps: int = 400  # per button in phase 1
    panic_budget: int = 12000  # while every button looks deadly, keep searching up to this many steps
    stall_px: float = 16.0
    long_horizon: int = 240
    long_budget: int = 8000
    stall_decisions: int = 60
    stall_retry_budget: int = 2000  # after a stall search found no way past, the next ones search less
    time_bucket: int = 16
    death_penalty: float = 2000.0
    hurt_penalty: float = 300.0
    goal_bonus: float = 3000.0
    drive_tolerance: float = 0.0  # when driving, pick randomly among buttons this close to the best
    deep_children: tuple[str, ...] | None = None  # buttons tried after the first segment (None: all eight)
    pmeter_bucket: int = 1000  # P-meter (0..112) resolution of the duplicate key (1000: ignored)
    settle_steps: int = 48  # a plan that ends in mid-air is played on until Mario lands (or dies)
    runups: bool = True  # stall mode tries the run-up moves before the breadth-first search
    stall_rollouts: int = 3000  # then random sticky rollouts for up to this many steps
    stickiness: float = 0.75  # chance a rollout keeps its button for the next segment
    blocked_margin: int = 16  # the best plan stopped gaining this many steps before the horizon: a wall ahead
    ahead_budget: int = 4000  # then a stall-mode search for a way past that wall (0: off)
    height_w: float = 0.0  # value per px of height where the plan lands (prefer the high route)
    height_slack: float = 64.0  # optimistic extra height in the bound
    keep_plan: bool = True  # every decision, replay the remembered plan and keep it if the search found worse
    extend_plan: bool = True  # a remembered plan shorter than the horizon is played on to it (else judged at its end)
    leaf_check: bool = True  # a plan that reaches the horizon alive must also survive on (_survives), else it counts as dead
    survive_land: bool = True
    updown: bool = True  # up and down buttons (8, 9): doors, pipes, vines; leaving through one counts as reaching a goal
    stall_exits: bool = True  # up/down and exits only in stall mode (else everywhere, where bonus-room pipes ended the run)
    survive_hops: bool = True  # _survives also tries hopping (sinking platforms, Bridges1: no held button survives)  # _survives: still in the air after settle_steps -> play on until Mario lands (up to 2x)
    follow_ties: bool = False  # among tied buttons, prefer the remembered plan's next one (else the button rank; on: CI1 worse, VD3 livelock fixed by extend_plan anyway)
    seed: int = 0


RUNUPS = _runups()
STICKY = [A[n] for n in ('right_run', 'right_run_jump', 'left', 'idle', 'right_jump', 'jump', 'left_jump')]
STICKY_UPDOWN = STICKY + [A['up'], A['down']]


class _Node:
    __slots__ = ('state', 't', 'gain', 'gsum', 'pen', 'x', 'v', 'pm', 'parent', 'a', 'hy', 'tg')

    def __init__(self, state, t, gain, gsum, pen, x=0.0, v=0.0, pm=0, parent=None, a=-1, hy=0.0):
        self.state, self.t, self.gain, self.gsum, self.pen = state, t, gain, gsum, pen
        self.x, self.v, self.pm, self.parent, self.a = x, v, pm, parent, a
        self.hy = hy  # height above the start (px, + = higher); at a leaf: where Mario lands
        self.tg = parent.tg if parent is not None and gain <= parent.gain else t  # when the progress was reached

    def actions(self) -> list[int]:
        out, n = [], self
        while n is not None and n.a >= 0:
            out.append(n.a)
            n = n.parent
        return out[::-1]


class _Entry:
    """A child not emulated yet (lazy expansion); sits in both the depth-first and the best-first heap."""
    __slots__ = ('node', 'a', 'done')

    def __init__(self, node: _Node, a: int):
        self.node, self.a, self.done = node, a, False


class SMWAStar:
    def __init__(self, cfg: AStarConfig | None = None):
        self.cfg = cfg or AStarConfig()
        prior = PRIOR_UPDOWN if self.cfg.updown else PRIOR
        self.n_out = len(ALL_ACTION_NAMES) if self.cfg.updown else len(ACTION_NAMES)
        self.sticky = STICKY_UPDOWN if self.cfg.updown else STICKY
        self._hops = [tuple(A[n] for n in h) for h in HOPS] if self.cfg.survive_hops else []
        self._probes = [(A[n],) for n in PROBES] + self._hops  # held buttons, then hop patterns (per segment)
        self._first_all = [A[n] for n in prior]
        self._children_all = [A[n] for n in (self.cfg.deep_children or prior)]
        self._first_base = [A[n] for n in PRIOR]
        self._children_base = [A[n] for n in (self.cfg.deep_children or PRIOR)]
        self.rank = {A[n]: i for i, n in enumerate(prior)}
        self._set_mode(False)
        self._pit = SMWPlanner(SMWPlannerConfig(ground_check='column'))  # for its pit-doom check
        self._rng = np.random.default_rng(self.cfg.seed)
        self.rollout_steps = 0
        self.last_stats: dict = {}
        self._paths: dict[int, list[int]] = {}  # best plan per first button (last decision)
        self._plan: list[int] = []  # rest of the plan behind the executed button
        self.rescued = self.rescue_tried = self.followed = 0  # rescued: deadly verdicts overturned by memory
        self._stall_x: int | None = None
        self._ahead_used: set[int] = set()  # buttons whose value came from the search past a wall ahead
        self._plan_ahead = False
        self.ahead_decisions = 0
        self._stall_n = 0
        self._stall_fails = 0
        self.stall_decisions = 0
        self.exit_decisions = 0  # stall decisions where the guided search found a door / pipe

    def _set_mode(self, stall: bool) -> None:
        """Buttons and exits for the next search. With stall_exits, up/down are searched and a door or pipe
        counts as a goal only in stall mode (no progress to the right): mid-level bonus-room pipes otherwise
        ended the run (rerun N); elsewhere an exit counts as dead."""
        on = stall or not self.cfg.stall_exits
        self.first = self._first_all if on else self._first_base
        self.children = self._children_all if on else self._children_base
        self._exits_on = on and self.cfg.updown

    def _bad_end(self, info: dict) -> bool:
        """A terminal step that counts as dead: died, left the level otherwise, or an exit outside stall mode."""
        return bool(info['died'] or info.get('left_level') or (info.get('exit') and not self._exits_on))

    def new_room(self) -> None:
        """Mario went through a door or pipe (env.through_exits): forget the plan and the stall state."""
        self._plan, self._paths, self._plan_ahead = [], {}, False
        self._stall_x, self._stall_n, self._stall_fails = None, 0, 0

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ search
    def _reach(self, n: _Node, rem: int) -> np.ndarray:
        """Upper bound of Mario's x - root x after 1..rem more steps."""
        c = self.cfg
        k = np.arange(1, rem + 1, dtype=np.float64)
        v0 = max(0.0, n.v)
        if v0 >= c.v_run or n.pm >= 112:
            k_full = 0.0 if n.pm >= 112 or v0 > c.v_run + 0.5 else max(0.0, (112 - n.pm) / c.p_rate)
        else:
            k_full = (c.v_run - v0) / c.acc + (112 - n.pm) / c.p_rate
        cap = np.where(k >= k_full, c.vmax, c.v_run)
        v = np.minimum(cap, v0 + c.acc * k)
        return n.x + np.cumsum(v)

    def _bound(self, n: _Node, H: int) -> float:
        c = self.cfg
        rem = max(0, H - n.t)
        if rem == 0:
            return self._leaf_value(n, False, H)
        g = np.maximum(n.gain, self._reach(n, rem))
        ends = np.arange(c.seg, rem + 1, c.seg)  # future segment ends (t is a multiple of seg)
        early = n.gsum + g[ends - 1].sum()
        return float(g[-1]) + c.earliness * early / (H // c.seg) - n.pen + c.height_w * (n.hy + c.height_slack)

    def _leaf_value(self, n: _Node, goal: bool, H: int) -> float:
        c = self.cfg
        r = max(0, H - n.t) // c.seg  # an early goal keeps its progress for the rest of the plan
        return (n.gain + (c.goal_bonus if goal else 0.0) + c.earliness * (n.gsum + r * n.gain) / (H // c.seg) - n.pen
                + c.height_w * n.hy)

    def _simulate(self, env: SMWEnv, parent: _Node, a: int, root_x: int, start_y: int, H: int):
        """Plays ``a`` for one segment from the parent; returns (node, status) with status 'open', 'dead',
        'goal' or 'leaf' (reached the horizon alive)."""
        c = self.cfg
        env.set_sim_state(parent.state)
        pen = parent.pen
        for _ in range(c.seg):
            env.emulate(a)
            _, _, terminated, _, info = env._after_step(compute_obs=False)
            self.rollout_steps += 1
            self._steps += 1
            if info['hurt']:
                pen += c.hurt_penalty
            if terminated:
                gain = float(env.track.max_x - root_x)
                return _Node(None, parent.t + c.seg, gain, parent.gsum + gain, pen, parent=parent, a=a), \
                    ('dead' if self._bad_end(info) else 'goal')
        gain = float(env.track.max_x - root_x)
        t = parent.t + c.seg
        w = env._wram()
        m = env.mario(w)
        node = _Node(env.get_sim_state(), t, gain, parent.gsum + gain, pen, float(m['x'] - root_x), m['vx'] / 8.0,
                     int(w[0x13E4]), parent, a, float(start_y - m['y']))
        if t >= H:
            doomed, land_y = self._land(env, start_y, a)
            node.hy = float(start_y - land_y)
            return node, ('dead' if doomed else 'leaf')
        return node, 'open'

    def _doomed(self, env: SMWEnv, start_y: int, last: int) -> bool:
        return self._land(env, start_y, last)[0]

    def _survives(self, env: SMWEnv, last: int) -> bool:
        """Stall mode keeps the furthest node that is alive before the horizon. Alive is not enough (Mario
        may be running into a pit at full speed): some held button must survive ``settle_steps`` more steps.
        Leaves the emulator in an undefined state."""
        c = self.cfg
        n_max = 2 * c.settle_steps if c.survive_land else c.settle_steps
        base = env.get_sim_state()
        conts = [(b,) for b in dict.fromkeys((last, A['idle'], A['left'], A['right_run_jump'], A['right_run']))]
        conts += self._hops
        for cont in conts:
            env.set_sim_state(base)
            for k in range(n_max):
                env.emulate(cont[(k // c.seg) % len(cont)])
                _, _, terminated, _, info = env._after_step(compute_obs=False)
                self.rollout_steps += 1
                self._steps += 1
                if terminated or (k + 1 >= c.settle_steps and env.mario()['on_ground']):
                    break  # alive after settle_steps is not enough while still falling (L50: into a pit after 47)
            if not terminated or not self._bad_end(info):
                return True
        return False

    def _trap(self, env: SMWEnv, node: _Node) -> bool:
        """A plan that reaches the horizon alive, but every held button dies soon after (L13: on the ground,
        dead 23 steps later whatever Mario does). Leaves the emulator in an undefined state."""
        if not self.cfg.leaf_check or node.state is None:
            return False
        env.set_sim_state(node.state)
        return not self._survives(env, node.a)

    def _land(self, env: SMWEnv, start_y: int, last: int) -> tuple[bool, int]:
        """Does a plan that ends here in mid-air die, and where does it land? Plays on with a few buttons (the
        last one first) until Mario lands; doomed if every continuation dies. The static tile check (any ground
        in a 3-tile column below Mario) counted the far wall of a pit as ground. Leaves the emulator in an
        undefined state."""
        c = self.cfg
        y0 = env.mario()['y']
        if env.mario()['on_ground']:
            return False, y0
        base = env.get_sim_state()
        for cont in dict.fromkeys((last, A['right_run'], A['left'], A['idle'], A['right_run_jump'])):
            env.set_sim_state(base)
            for _ in range(c.settle_steps):
                env.emulate(cont)
                _, _, terminated, _, info = env._after_step(compute_obs=False)
                self.rollout_steps += 1
                self._steps += 1
                if terminated:
                    if not self._bad_end(info):
                        return False, y0
                    break
                m = env.mario()
                if m['on_ground']:
                    return False, m['y']
            else:  # still in the air: fall back to the static check
                if not self._pit._doomed(env, start_y):
                    return False, env.mario()['y']
        return True, y0

    def _key(self, env: SMWEnv, b: int, t: int, bfs: bool) -> tuple:
        w = env._wram()
        m = env.mario(w)
        return (b, -1 if bfs else t // self.cfg.time_bucket, m['x'] >> 3, m['y'] >> 3, m['vx'] // 6, m['vy'] // 12,
                m['on_ground'], m['power'], int(w[0x13E4]) // self.cfg.pmeter_bucket)

    def _search(self, env: SMWEnv, root: _Node, root_x: int, start_y: int, H: int, budget: int, bfs: bool = False,
                approach: bool = False):
        c = self.cfg
        self._steps = 0
        best_ok = {b: -np.inf for b in self.first}  # best plan that survives
        best_node: dict[int, _Node] = {}
        best_dead = {b: -np.inf for b in self.first}
        deep: dict[int, list] = {b: [] for b in self.first}  # phase 1: deepest first
        heaps: dict[int, list] = {b: [] for b in self.first}  # phase 2: best bound first
        seen: dict[tuple, float] = {}
        counter = 0

        wide: list = []  # stall mode: breadth first over all buttons
        best_open: dict[int, tuple[float, _Node]] = {}  # stall mode: furthest surviving node (horizon not reached)

        def push(b: int, node: _Node):
            nonlocal counter
            if bfs:
                for a in self.children:
                    heapq.heappush(wide, (node.t, self.rank[b], self.rank[a], counter, _Entry(node, a), b))
                    counter += 1
                return
            f = self._bound(node, H)
            for a in self.children:  # lazy: children are emulated when popped
                e = _Entry(node, a)
                heapq.heappush(deep[b], (-node.t, -f, self.rank[a], counter, e))
                heapq.heappush(heaps[b], (-f, -node.t, self.rank[a], counter, e))
                counter += 1

        def clean(h: list) -> list:
            while h and h[0][-1].done:
                heapq.heappop(h)
            return h

        def settle(b: int, node: _Node, status: str) -> None:
            if status == 'open':
                k = self._key(env, b, node.t, bfs)
                if seen.get(k, -np.inf) >= node.gain:
                    return
                seen[k] = node.gain
                if bfs and node.gain > best_open.get(b, (-np.inf, None))[0] and self._survives(env, node.a):
                    best_open[b] = (node.gain, node)
                push(b, node)
            elif status == 'dead':
                best_dead[b] = max(best_dead[b], node.gain - c.death_penalty)
            else:
                v = self._leaf_value(node, status == 'goal', H)
                if v > best_ok[b]:
                    if status == 'leaf' and self._trap(env, node):  # checked only when it would be the best
                        best_dead[b] = max(best_dead[b], node.gain - c.death_penalty)
                        return
                    best_ok[b], best_node[b] = v, node

        def pop(h: list, b: int) -> None:
            e = heapq.heappop(h)[-1]
            e.done = True
            child, status = self._simulate(env, e.node, e.a, root_x, start_y, H)
            settle(b, child, status)

        first_node: dict[int, _Node] = {}
        for b in self.first:
            child, status = self._simulate(env, root, b, root_x, start_y, H)
            settle(b, child, status)
            if status == 'open':
                first_node[b] = child
        memo: dict[tuple, tuple] = {}  # (first button, actions...) -> simulated child: shared prefixes play once

        def found() -> bool:
            return max((g for g, _ in best_open.values()), default=-np.inf) >= c.stall_px

        def line(seq: list[int], start: _Node = root, prefix: tuple = ()) -> None:
            """Plays a fixed line (after ``prefix``, already played to ``start``) until it passes the stall x
            alive, dies or reaches the horizon."""
            b = (prefix + tuple(seq))[0]
            node = start
            for i, a in enumerate(seq):
                key = prefix + tuple(seq[:i + 1])
                if key not in memo:
                    memo[key] = self._simulate(env, node, a, root_x, start_y, H)
                child, status = memo[key]
                if status in ('goal', 'leaf'):
                    settle(b, child, status)
                    return
                if status == 'dead':
                    return
                node = child
                if child.gain >= c.stall_px:
                    if child.gain > best_open.get(b, (-np.inf, None))[0] and self._survives(env, a):
                        best_open[b] = (child.gain, child)
                    return

        rr, J = A['right_run'], A['right_run_jump']
        if bfs and approach:  # wall ahead: run up to it, then try the jump at every segment around the stop
            nodes, node = [root], root
            for i in range(H // c.seg):
                key = (rr,) * (i + 1)
                if key not in memo:
                    memo[key] = self._simulate(env, node, rr, root_x, start_y, H)
                node, status = memo[key]
                if status != 'open':
                    break
                nodes.append(node)
            xs = [n.x for n in nodes]
            r_w = next((i for i in range(len(xs) - 2) if xs[i + 2] <= xs[i] + 1), len(xs) - 1)
            # around the stop and up to 14 segments after it (something at the wall may have to move first)
            for r in range(max(0, r_w - 6), min(len(nodes) - 1, r_w + 14) + 1):
                for j in (4, 6, 8):
                    if found() or self._steps >= 0.6 * budget:
                        break
                    line([J] * j + [rr] * 8, nodes[r], (rr,) * r)
        if bfs and c.runups:  # stall mode, first: run-up moves (wait, back off, run, jump, run on)
            for seq in RUNUPS:
                if found():
                    break
                if len(seq) * c.seg > H or self._steps >= 0.6 * budget:
                    continue
                line(seq)
        if bfs and c.stall_rollouts and max((g for g, _ in best_open.values()), default=-np.inf) < c.stall_px:
            # stall mode, second: random sticky rollouts (what lets teacher v3 get past walls), seeded by the
            # game state so the same state gets the same labels
            rng = np.random.default_rng(abs(hash((root_x, start_y, int(root.x), round(root.v, 2), root.pm))) % 2**32)
            stop = self._steps + c.stall_rollouts
            while self._steps < stop:
                b = self.first[int(rng.integers(len(self.first)))]
                node, a = root, b
                for _ in range(H // c.seg):
                    child, status = self._simulate(env, node, a, root_x, start_y, H)
                    if status in ('goal', 'leaf'):
                        settle(b, child, status)
                        break
                    if status == 'dead':
                        break
                    node = child
                    if child.gain >= c.stall_px:
                        if child.gain > best_open.get(b, (-np.inf, None))[0] and self._survives(env, a):
                            best_open[b] = (child.gain, child)
                        break
                    if rng.random() > c.stickiness:
                        a = int(rng.choice(self.sticky))
        if bfs:  # stall mode: breadth first; stop a while after the first way past the stall x
            found_at = None
            while wide and self._steps < budget and (found_at is None or self._steps < 1.5 * found_at):
                *_, e, b = heapq.heappop(wide)
                child, status = self._simulate(env, e.node, e.a, root_x, start_y, H)
                settle(b, child, status)
                if found_at is None and max(max(best_ok.values()), max((g for g, _ in best_open.values()), default=0)) >= c.stall_px:
                    found_at = self._steps
            out = np.full(self.n_out, -np.inf, np.float64)
            paths = {}
            for b in self.first:
                if best_ok[b] > -np.inf:
                    out[b], paths[b] = best_ok[b], best_node[b].actions()
                elif b in best_open:
                    out[b], paths[b] = self._leaf_value(best_open[b][1], False, H), best_open[b][1].actions()
                else:
                    out[b] = best_dead[b] if best_dead[b] > -np.inf else -c.death_penalty
            return out, paths, {'steps': self._steps, 'verdict_steps': self._steps, 'proved': not wide, 'horizon': H}
        for b in self.first:  # phase 1: a verdict for every button
            s0 = self._steps
            while clean(deep[b]) and best_ok[b] == -np.inf and self._steps - s0 < c.verdict_steps:
                pop(deep[b], b)
            # Depth first only varies the last segments of a doomed line. Before calling the button deadly,
            # hold one button after it to the horizon: brake, stop, bunny-hop, run.
            for cont in self._probes:
                if best_ok[b] > -np.inf or b not in first_node:
                    break
                node = first_node[b]
                i = 0
                while True:
                    child, status = self._simulate(env, node, cont[i % len(cont)], root_x, start_y, H)
                    i += 1
                    settle(b, child, status)
                    if status != 'open':
                        break
                    node = child
        phase1 = self._steps
        proved = False  # phase 2 ran out of nodes worth expanding (not out of budget)
        while self._steps < budget or (self._steps < c.panic_budget and max(best_ok.values()) == -np.inf):
            # phase 2: values of the buttons that matter, best bound first (longer while nothing survives)
            top = max(best_ok.values())
            cand = None
            for b in self.first:
                if not clean(heaps[b]):
                    continue
                f = -heaps[b][0][0]
                if f > best_ok[b] + c.eps and f > top - c.q_clip and (cand is None or f > cand[0]):
                    cand = (f, b)
            if cand is None:
                proved = True
                break
            pop(heaps[cand[1]], cand[1])
        out = np.full(self.n_out, -np.inf, np.float64)
        for b in self.first:
            out[b] = best_ok[b] if best_ok[b] > -np.inf else (best_dead[b] if best_dead[b] > -np.inf else -c.death_penalty)
        paths = {b: n.actions() for b, n in best_node.items()}
        stats = {'steps': self._steps, 'verdict_steps': phase1, 'proved': proved, 'horizon': H}
        if best_node:
            top = max(best_node, key=lambda b_: best_ok[b_])
            stats['best_gain'], stats['best_tg'] = best_node[top].gain, best_node[top].tg
        return out, paths, stats

    def _replay_plan(self, env: SMWEnv, root: _Node, root_x: int, start_y: int, H: int) -> float | None:
        """Value of the remembered plan from this state (``None`` if it dies or ends in a pit)."""
        node = root
        for a in self._plan:
            node, status = self._simulate(env, node, a, root_x, start_y, H)
            if status == 'dead' or (status == 'leaf' and self._trap(env, node)):
                return None
            if status in ('goal', 'leaf'):
                return self._leaf_value(node, status == 'goal', H)
        if node.t <= 0:
            return None
        if not self.cfg.extend_plan:
            node = _Node(node.state, H, node.gain, node.gsum + node.gain * ((H - node.t) // self.cfg.seg), node.pen,
                         hy=node.hy)
            env.set_sim_state(node.state)  # judge it where it ends
            return None if self._doomed(env, start_y, self._plan[-1]) else self._leaf_value(node, False, H)
        # a plan shorter than the horizon: play it on to the horizon holding one button (stop, back off, hop,
        # run); judging it where it ends let a plan end on the ground at full speed in front of a pit
        # (VanillaDome3)
        # At most one normal horizon past the plan's end: in stall mode (240 steps) holding one button that long
        # dies almost always, while the stall search's own lines only have to survive settle_steps.
        t_stop = min(H, node.t + self.cfg.horizon)
        best = None
        for cont in self._probes:
            n, status, i = node, 'open', 0
            while n.t < t_stop:
                n, status = self._simulate(env, n, cont[i % len(cont)], root_x, start_y, H)
                i += 1
                if status != 'open':
                    break
            if status == 'dead' or (status == 'leaf' and self._trap(env, n)):
                continue
            if status == 'open':  # survived to t_stop: value it as staying where it is until the horizon
                n = _Node(n.state, H, n.gain, n.gsum + n.gain * ((H - n.t) // self.cfg.seg), n.pen, hy=n.hy)
            v = self._leaf_value(n, status == 'goal', H)
            best = v if best is None else max(best, v)
        return best

    def scores(self, env: SMWEnv) -> np.ndarray:
        c = self.cfg
        rendering = env.rendering
        env.set_render(False)
        orig = env.get_sim_state()
        m = env.mario()
        root_x, start_y = m['x'], m['y']
        vx, pm = m['vx'] / 8.0, int(env._wram()[0x13E4])
        if self._stall_x is not None:
            self._stall_n += 1
            if root_x >= self._stall_x + c.stall_px or self._stall_n > c.stall_decisions:
                self._stall_x = None
        steps, ref = 0, root_x
        self._ahead_used: set[int] = set()
        if self._stall_x is None:
            self._set_mode(False)
            env.track.max_x = root_x  # progress from Mario's x now: the scores depend on the game state only
            root = _Node(env.get_sim_state(), 0, 0.0, 0.0, 0.0, 0.0, vx, pm)
            out, paths, stats = self._search(env, root, root_x, start_y, c.horizon, c.budget_steps)
            steps = stats['steps']
            if out.max() > -c.death_penalty / 2 and out.max() < c.stall_px:
                self._stall_x, self._stall_n, self._stall_fails = root_x, 0, 0
            elif (c.ahead_budget and out.max() < c.goal_bonus / 2 and stats.get('best_gain', 0) >= c.stall_px
                  and stats.get('best_tg', c.horizon) <= c.horizon - c.blocked_margin):
                steps += self._ahead(env, orig, out, paths, root_x, start_y, vx, pm, int(stats['best_gain']))
        exit_found = False
        if self._stall_x is not None and c.updown and c.stall_exits:
            # stuck: first the normal (guided) search with up/down and exits on; the breadth-first stall
            # search below is too shallow to walk to a door and press up (L14, L0F)
            self._set_mode(True)
            env.set_sim_state(orig)
            env.track.max_x = root_x
            xroot = _Node(env.get_sim_state(), 0, 0.0, 0.0, 0.0, 0.0, vx, pm)
            xout, xpaths, xstats = self._search(env, xroot, root_x, start_y, c.horizon, c.budget_steps)
            steps += xstats['steps']
            if xout.max() < c.goal_bonus / 2:
                steps += self._exit_probe(env, xroot, root_x, start_y, xout, xpaths)
            if xout.max() >= c.goal_bonus / 2:
                exit_found, out, paths, stats, root, ref = True, xout, xpaths, xstats, xroot, root_x
                self.exit_decisions += 1
        if self._stall_x is not None and not exit_found:  # progress beyond the stall x, breadth first, longer horizon
            self._set_mode(True)
            ref = self._stall_x
            env.set_sim_state(orig)
            env.track.max_x = max(root_x, ref)
            root = _Node(env.get_sim_state(), 0, float(max(root_x, ref) - ref), 0.0, 0.0, float(root_x - ref), vx, pm)
            budget = c.long_budget if self._stall_fails < 2 else c.stall_retry_budget
            out, paths, stats = self._search(env, root, ref, start_y, c.long_horizon, budget, bfs=True)
            steps += stats['steps']
        if self._stall_x is not None:
            self.stall_decisions += 1
            self._stall_fails = 0 if out.max() >= c.stall_px else self._stall_fails + 1
        stalled = self._stall_x is not None
        if self._plan and (out[self._plan[0]] <= -c.death_penalty / 2 or stalled or c.keep_plan):
            # the remembered plan: a rescue when the search calls its button deadly; in stall mode (incomplete
            # search) also whenever it is better than what the search found this time
            v = self._replay_plan(env, root, ref, start_y, stats['horizon'])
            if v is not None and v > out[self._plan[0]]:
                out[self._plan[0]] = v
                paths[self._plan[0]] = list(self._plan)
                self.rescued += 1
        if not stalled and -c.death_penalty / 2 < out.max() < c.stall_px:
            # the search called every button deadly and only the remembered plan survives, without progress
            # (Forest5: pressed against a wall): look for a way past from the next decision on
            self._stall_x, self._stall_n, self._stall_fails = root_x, 0, 0
        out[~np.isfinite(out)] = -c.death_penalty  # up/down outside stall mode: not searched
        self._paths = paths
        self.last_stats = {**stats, 'steps': steps}
        env.set_sim_state(orig)
        env.set_render(rendering)
        return out

    def _exit_probe(self, env, root, root_x, start_y, out, paths) -> int:
        """Stuck, and the guided search found no door or pipe (it prefers the right; L0F: the way on is a pipe
        behind Mario). Walk left or right (no run) one segment at a time and press up or down for 3 segments
        at every stop. Raises the walking button in ``out``/``paths`` in place; returns the emulator steps."""
        c = self.cfg
        self._steps = 0
        H = c.long_horizon
        for d in (A['left'], A['right']):
            node, prefix = root, []
            for _ in range(c.horizon // c.seg):
                for btn in (A['up'], A['down']):
                    n, status = node, 'open'
                    for _ in range(3):
                        n, status = self._simulate(env, n, btn, root_x, start_y, H)
                        if status != 'open':
                            break
                    if status == 'goal':
                        b = prefix[0] if prefix else btn
                        v = self._leaf_value(n, True, c.horizon) - len(prefix)  # nearer exits first
                        if v > out[b]:
                            out[b], paths[b] = v, prefix + [btn] * 3
                        break
                else:
                    node, status = self._simulate(env, node, d, root_x, start_y, H)
                    prefix.append(d)
                    if status != 'open':
                        break
                    continue
                break
        return self._steps

    def _ahead(self, env, orig, out, paths, root_x, start_y, vx, pm, gain) -> int:
        """Every good plan reaches its furthest point early and waits there: a wall ahead (e.g. the low route
        of ChocolateIsland1, where the high route needs a run-up and a precise jump). Search for a way past
        that wall like stall mode (long horizon, run-ups, sticky rollouts, breadth first) and raise the
        buttons that lead past it. Changes ``out`` and ``paths`` in place; returns the emulator steps used."""
        c = self.cfg
        wall = root_x + gain
        env.set_sim_state(orig)
        env.track.max_x = wall
        root = _Node(env.get_sim_state(), 0, 0.0, 0.0, 0.0, float(root_x - wall), vx, pm)
        aout, apaths, astats = self._search(env, root, wall, start_y, c.long_horizon, c.ahead_budget, bfs=True,
                                            approach=True)
        steps = astats['steps']
        if self._plan and self._plan_ahead:  # the remembered way past the wall
            v = self._replay_plan(env, root, wall, start_y, c.long_horizon)
            if v is not None and v > aout[self._plan[0]]:
                aout[self._plan[0]], apaths[self._plan[0]] = v, list(self._plan)
        for b in range(len(out)):
            if aout[b] >= c.stall_px and aout[b] + gain > out[b]:
                out[b], paths[b] = aout[b] + gain, apaths[b]
                self._ahead_used.add(b)
        if self._ahead_used:
            self.ahead_decisions += 1
        return steps

    def choose(self, scores: np.ndarray) -> int:
        best = scores.max()
        tol = max(1e-6, self.cfg.drive_tolerance)
        cands = [a for a in range(len(scores)) if scores[a] >= best - tol]
        if self.cfg.drive_tolerance > 0 and len(cands) > 1:
            a = int(cands[self._rng.integers(len(cands))])
        elif self.cfg.follow_ties and self._plan and self._plan[0] in cands:
            # a tie with the remembered plan: follow it (the button rank would hold jump on the ground forever
            # when releasing it first ties with jumping later)
            a = self._plan[0]
        else:
            a = min(cands, key=lambda a_: self.rank.get(a_, 99))
        self._plan = self._paths.get(a, [a])[1:]
        self._plan_ahead = a in self._ahead_used
        return a

    def act(self, env: SMWEnv) -> int:
        return self.choose(self.scores(env))


def astar_config(name: str) -> AStarConfig:
    """'astar': deterministic choice; 'astar-div': random choice among buttons within 4 px of the best."""
    if name == 'astar':
        return AStarConfig()
    if name == 'astar-div':
        return AStarConfig(drive_tolerance=4.0)
    raise ValueError(name)
