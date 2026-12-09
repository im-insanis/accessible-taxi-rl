"""Train a DQN-family agent for Formulation B (priority control every `window` minutes).

Examples:
  python scripts/train_control.py --name ddqn --double 1 --lam 0 --seed 0
  python scripts/train_control.py --name fair --double 1 --lam 2 --seed 0
Saves models/B_<name>_s<seed>.pt (best validation checkpoint) and logs/B_<name>_s<seed>.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

from atrl.control import N_ACT, S_DIM, PriorityControlEnv
from atrl.data import PROCESSED, ROOT
from atrl.dqn import DQNAgent, DQNConfig
from atrl.evaluate import objective
from atrl.sim import TravelModel, load_days

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--double", type=int, default=1)
ap.add_argument("--dueling", type=int, default=0)
ap.add_argument("--lam", type=float, default=0.0)
ap.add_argument("--tau", type=float, default=60.0)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.993, help="per minute (0.993^15 = 0.90 per window)")
ap.add_argument("--window", type=float, default=15.0)
ap.add_argument("--episodes", type=int, default=300)
ap.add_argument("--eps_start", type=float, default=1.0)
ap.add_argument("--eps_end", type=float, default=0.05)
ap.add_argument("--nstep", type=int, default=1, help="n-step return length (windows)")
ap.add_argument("--eval_every", type=int, default=25)
ap.add_argument("--n_val", type=int, default=10)
args = ap.parse_args()

torch.set_num_threads(1)
split = json.loads((PROCESSED / "split.json").read_text())
alpha = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]
val_dates = split["val"][:: max(1, len(split["val"]) // args.n_val)][: args.n_val]
days = load_days(set(split["train"]) | set(val_dates))
tm = TravelModel()

cfg = DQNConfig(double=bool(args.double), dueling=bool(args.dueling), gamma=args.gamma, lr=args.lr,
                hidden=64, batch=64, buffer=100_000, train_every=1, target_every=500,
                eps_start=args.eps_start, eps_end=args.eps_end,
                g_dim=S_DIM, c_dim=N_ACT, k=N_ACT)
agent = DQNAgent(cfg, seed=args.seed)
rng = np.random.default_rng(args.seed)
tag = f"B_{args.name}_s{args.seed}"
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)


def make_env(ds, seed):
    return PriorityControlEnv(days[ds], tm, alpha=alpha, tau=args.tau, lam=args.lam, seed=seed,
                              window=args.window)


def run(ds, seed, greedy):
    env = make_env(ds, seed)
    s = env.reset()
    ret, losses, acts = 0.0, [], []
    pending = []          # (s, a, r, dt) awaiting their n-step return

    def flush(s_next, done):
        # n-step transition for the oldest pending entry:
        # R = r_0 + g^dt0 r_1 + ... ;  stored dt = total elapsed minutes, so the target
        # discount gamma**dt bootstraps from s_next correctly (SMDP n-step).
        s0, a0 = pending[0][0], pending[0][1]
        R, elapsed = 0.0, 0.0
        for (_, _, r_k, dt_k) in pending:
            R += (cfg.gamma ** elapsed) * r_k
            elapsed += dt_k
        agent.buf.add(s0, a0, R, elapsed, s_next, done)
        pending.pop(0)

    while s is not None:
        a = agent.act(s, greedy=greedy)
        s2, r, dt, done = env.step(a)
        if not greedy:
            pending.append((s, a, r, dt))
            if len(pending) == args.nstep:
                flush(s2, done)
            if done:
                while pending:
                    flush(None, True)
            if len(agent.buf) >= 5 * cfg.batch and len(agent.buf) % cfg.train_every == 0:
                losses.append(agent.update())
        s, ret = s2, ret + r
        acts.append(a)
    w = env.waits()
    return dict(ret=ret, mean_wait=float(w.mean()), p95_wait=float(np.percentile(w, 95)),
                objective=objective(w, args.lam, args.tau), mean_action=float(np.mean(acts)),
                loss=float(np.mean(losses)) if losses else np.nan)


log, best, t0 = [], np.inf, time.time()
for ep in range(args.episodes):
    agent.eps = args.eps_start + min(1.0, ep / (0.5 * args.episodes)) * (args.eps_end - args.eps_start)
    ds = str(rng.choice(split["train"]))
    rec = dict(episode=ep, date=ds, eps=agent.eps, **run(ds, args.seed * 100_000 + ep, greedy=False))
    if (ep + 1) % args.eval_every == 0 or ep == args.episodes - 1:
        res = [run(d, 999 + k, greedy=True) for k, d in enumerate(val_dates)]
        for key in ("objective", "mean_wait", "p95_wait", "mean_action"):
            rec[f"val_{key}"] = float(np.mean([r[key] for r in res]))
        if rec["val_objective"] < best:
            best = rec["val_objective"]
            agent.save(ROOT / "models" / f"{tag}.pt",
                       meta=dict(vars(args), alpha=alpha, episode=ep, val_objective=best, formulation="B"))
        print(f"[{tag}] ep {ep+1} val_obj {rec['val_objective']:.2f} val_wait {rec['val_mean_wait']:.2f} "
              f"val_p95 {rec['val_p95_wait']:.1f} best {best:.2f} ({time.time()-t0:.0f}s)", flush=True)
    log.append(rec)
pd.DataFrame(log).to_csv(ROOT / "logs" / f"{tag}.csv", index=False)
print(f"[{tag}] done in {time.time()-t0:.0f}s, best val objective {best:.2f}")
