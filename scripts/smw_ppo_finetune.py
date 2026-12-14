#!/usr/bin/env python
"""PPO fine-tuning of the imitation transformer (smw_transformer.py) with the game's own reward.

Start: a trained student (e.g. the transformer DAgger model 4). Policy = softmax(student values / --tau); a new
value head reads the same last-token features. Reward = the env's reward (x progress / 16 per step, -20 death,
+50 goal) times 0.1, summed over the 4 steps of a decision. Envs: --envs processes, each plays random training
levels of the fold (random start delay 0..40, through doors / pipes, 3600 steps); the policy runs batched on the GPU
at every decision (every 4 steps; the context = the last 30 decision observations, as in training).

Loss: PPO clip + value + entropy bonus + --kl * KL(policy || frozen imitation student), so the policy only moves
away from the student where the reward says so. The first --value-warmup updates train only the value head.

Checkpoints in the trainer's format (<out>/ppo_u<update>_fold<k>.npz, readable by smw_transformer_eval.py /
smw_lookahead.py; the value head is dropped). Log: one line per update (mean progress of finished training
episodes, deaths, goals, losses, KL, steps/s).

    PYTHONPATH=scripts ~/venvs/rocm/bin/python scripts/smw_ppo_finetune.py \
        --init runs/smw/dagger_tf_f0/models/r4_fold0.npz --envs 6 --out runs/smw/ppo_f0 --until 11:00
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from smw_transformer import OBS, TemporalTransformer  # noqa: E402
from torch import nn  # noqa: E402

DECIDE = 4


# env workers: smw_env_server.py, one process each (project venv), connected over a local socket


# ----------------------------------------------------------------------------------------------- model
class ActorCritic(nn.Module):
    def __init__(self, kw: dict, tau: float):
        super().__init__()
        self.net = TemporalTransformer(**kw)
        self.value = nn.Sequential(nn.LayerNorm(kw['d']), nn.Linear(kw['d'], 256), nn.GELU(), nn.Linear(256, 1))
        self.tau = tau

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.net
        b, t, _ = x.shape
        z = n.enc(x.reshape(b * t, -1)).reshape(b, t, -1) + n.pos[None, :t]
        h = n.tf(z)[:, -1]
        return n.head(h) / self.tau, self.value(h.detach() if self.freeze_trunk_for_value else h)[:, 0]

    freeze_trunk_for_value = True  # the value loss does not reshape the student's features


def load_student(path: str) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=True)
    return json.loads(str(z['kw'])), {n[2:]: torch.from_numpy(z[n]) for n in z.files if n.startswith('w:')}


def save_policy(model: ActorCritic, kw: dict, path: Path) -> None:
    state = {k: v.detach().float().cpu().numpy() for k, v in model.net.state_dict().items()}
    np.savez(path, kw=json.dumps(kw), **{f'w:{k}': v for k, v in state.items()})


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--init', required=True, help='trained transformer student (.npz)')
    p.add_argument('--base', default='runs/smw/astar_v4_dev')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--out', default='runs/smw/ppo_f0')
    p.add_argument('--envs', type=int, default=6)
    p.add_argument('--steps', type=int, default=128, help='decisions per env and update')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--minibatch', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-5, help='policy learning rate (value head: 10x)')
    p.add_argument('--tau', type=float, default=0.05, help='softmax temperature on the student values')
    p.add_argument('--clip', type=float, default=0.1)
    p.add_argument('--kl', type=float, default=0.05, help='weight of KL(policy || imitation student)')
    p.add_argument('--ent', type=float, default=0.002)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--value-warmup', type=int, default=20)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--max-steps', type=int, default=3600)
    p.add_argument('--until', default='', help='stop at this local time (HH:MM)')
    p.add_argument('--env-python', default='.venv/bin/python', help='python with stable_retro + echomario')
    a = p.parse_args()
    dev = 'cuda'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(a.base)
    m = np.load(base / 'student' / 'meta.npz')
    levels = sorted({str(lv) for lv, f in zip(m['levels'], m['fold']) if int(f) != a.fold})
    stop_at = None
    if a.until:
        now = dt.datetime.now()
        hh, mm = map(int, a.until.split(':'))
        stop_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if stop_at <= now:
            stop_at += dt.timedelta(days=1)

    kw, state = load_student(a.init)
    model = ActorCritic(kw, a.tau).to(dev)
    model.net.load_state_dict(state)
    ref = TemporalTransformer(**kw).to(dev)
    ref.load_state_dict(state)
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam([{'params': model.net.parameters(), 'lr': a.lr},
                            {'params': model.value.parameters(), 'lr': 10 * a.lr}], eps=1e-5)
    ctx = kw['ctx']

    # the env workers run in the project venv (emulator, echomario: smw_env_server.py); this process in the GPU venv
    key = os.urandom(16)
    listener = Listener(('127.0.0.1', 0), authkey=key, backlog=64)  # default 1 can lose a connecting worker
    port = listener.address[1]
    env = {k: v for k, v in os.environ.items() if k != 'HSA_OVERRIDE_GFX_VERSION'}
    env['PYTHONPATH'] = 'scripts'
    procs = [subprocess.Popen([a.env_python, '-W', 'ignore', 'scripts/smw_env_server.py', str(port), key.hex(),
                               str(base / 'results.json'), ','.join(levels),
                               str(7919 * (i + 1) + int(time.time()) % 1000), str(a.max_steps)], env=env)
             for i in range(a.envs)]
    pipes = [listener.accept() for _ in procs]
    hist = [deque([c.recv()] * ctx, maxlen=ctx) for c in pipes]  # decision observations, oldest first

    N, T = a.envs, a.steps
    X = torch.zeros((T, N, ctx, OBS), dtype=torch.float16, device=dev)
    A = torch.zeros((T, N), dtype=torch.long, device=dev)
    LP = torch.zeros((T, N), device=dev)
    V = torch.zeros((T + 1, N), device=dev)
    R = torch.zeros((T, N), device=dev)
    D = torch.zeros((T, N), device=dev)
    finished: deque = deque(maxlen=200)
    log_path = out / 'log.jsonl'
    t0, steps_total, update = time.time(), 0, 0
    print(f'PPO from {a.init}: {len(levels)} training levels, {N} envs x {T} decisions per update, '
          f'tau {a.tau}, kl {a.kl}, lr {a.lr}', flush=True)
    save_policy(model, kw, out / f'ppo_u0_fold{a.fold}.npz')
    while stop_at is None or dt.datetime.now() < stop_at:
        update += 1
        tu = time.time()
        t_env = 0.0
        model.eval()
        for t in range(T):
            x = torch.from_numpy(np.stack([np.stack(h) for h in hist])).to(dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                logits, v = model(x)
            dist = torch.distributions.Categorical(logits=logits.float())
            act = dist.sample()
            X[t], A[t], LP[t], V[t] = x, act, dist.log_prob(act), v.float()
            for c, ai in zip(pipes, act.tolist()):
                c.send(ai)
            te_ = time.time()
            for i, c in enumerate(pipes):
                obs, r, done, end = c.recv()
                R[t, i], D[t, i] = r, float(done)
                if done:
                    hist[i] = deque([obs] * ctx, maxlen=ctx)
                    finished.append(end)
                else:
                    hist[i].append(obs)
            t_env += time.time() - te_
        x = torch.from_numpy(np.stack([np.stack(h) for h in hist])).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            V[T] = model(x)[1].float()
        steps_total += T * N * DECIDE
        # GAE; an episode end (death, goal, timeout or stall) is treated as terminal
        adv = torch.zeros((T, N), device=dev)
        last = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nonterm = 1.0 - D[t]
            delta = R[t] + a.gamma * V[t + 1] * nonterm - V[t]
            last = delta + a.gamma * a.lam * nonterm * last
            adv[t] = last
        ret = adv + V[:T]
        bx, ba, blp, badv, bret = X.reshape(T * N, ctx, OBS), A.reshape(-1), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        t_roll = time.time() - tu
        model.train()
        warm = update <= a.value_warmup
        stats = {'pg': 0.0, 'v': 0.0, 'kl_ref': 0.0, 'ent': 0.0, 'clipfrac': 0.0}
        nb = 0
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=dev)
            for s in range(0, T * N, a.minibatch):
                idx = perm[s:s + a.minibatch]
                with torch.autocast('cuda', dtype=torch.float16):
                    logits, v = model(bx[idx])
                    with torch.no_grad():
                        ref_logits = ref(bx[idx]) / a.tau
                logp_all = torch.log_softmax(logits.float(), -1)
                ref_logp = torch.log_softmax(ref_logits.float(), -1)
                lp = logp_all.gather(1, ba[idx, None])[:, 0]
                ratio = torch.exp(lp - blp[idx])
                pg = -torch.min(ratio * badv[idx], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * badv[idx]).mean()
                p_all = logp_all.exp()
                kl_ref = (p_all * (logp_all - ref_logp)).sum(-1).mean()
                ent = -(p_all * logp_all).sum(-1).mean()
                vloss = 0.5 * ((v.float() - bret[idx]) ** 2).mean()
                loss = vloss if warm else pg + vloss + a.kl * kl_ref - a.ent * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                stats['pg'] += float(pg)
                stats['v'] += float(vloss)
                stats['kl_ref'] += float(kl_ref)
                stats['ent'] += float(ent)
                stats['clipfrac'] += float(((ratio - 1).abs() > a.clip).float().mean())
                nb += 1
        stats = {k: round(v / nb, 4) for k, v in stats.items()}
        recent = list(finished)[-60:]
        rec = {'update': update, 'time': time.strftime('%H:%M'), 'steps': steps_total, 'warmup': warm,
               'episodes': len(finished),
               'progress': round(float(np.mean([e['progress'] for e in recent])), 3) if recent else None,
               'died': round(float(np.mean([e['died'] for e in recent])), 3) if recent else None,
               'goal': round(float(np.mean([e['goal'] for e in recent])), 3) if recent else None,
               'reward_per_dec': round(float(R.mean()), 4), 'sec': round(time.time() - tu, 1),
               'sec_rollout': round(t_roll, 1), 'sec_env_wait': round(t_env, 1), **stats}
        with open(log_path, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f"{rec['time']} u{update:4d} {'(value warm-up) ' if warm else ''}{steps_total / 1e6:6.2f} M steps | "
              f"last 60 episodes: prog {rec['progress']} died {rec['died']} goal {rec['goal']} | reward/dec "
              f"{rec['reward_per_dec']:.3f} | v {stats['v']:.3f} kl {stats['kl_ref']:.3f} ent {stats['ent']:.2f} "
              f"clip {stats['clipfrac']:.2f} | {rec['sec']} s/update (rollout {rec['sec_rollout']}, env wait "
              f"{rec['sec_env_wait']}), {steps_total / (time.time() - t0):.0f} steps/s",
              flush=True)
        if update % a.save_every == 0:
            save_policy(model, kw, out / f'ppo_u{update}_fold{a.fold}.npz')
    save_policy(model, kw, out / f'ppo_u{update}_fold{a.fold}.npz')
    for c in pipes:
        c.send(None)
    print('STOPPED', flush=True)


if __name__ == '__main__':
    main()
