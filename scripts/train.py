"""Train a DQN-family dispatch agent.

Examples:
  python scripts/train.py --name ddqn_fair --double 1 --lam 2 --seed 0
  python scripts/train.py --name dqn --double 0 --lam 0 --seed 0
Saves models/<name>_s<seed>.pt (best validation checkpoint) and logs/<name>_s<seed>.csv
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

from atrl.data import PROCESSED, ROOT
from atrl.dqn import DQNAgent, DQNConfig
from atrl.evaluate import evaluate, objective
from atrl.policies import nearest
from atrl.sim import DispatchEnv, TravelModel, load_days

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--double", type=int, default=1)
ap.add_argument("--lam", type=float, default=0.0, help="fairness penalty weight")
ap.add_argument("--tau", type=float, default=60.0, help="long-wait threshold (min)")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.98, help="discount per simulated minute")
ap.add_argument("--dueling", type=int, default=0)
ap.add_argument("--eps_start", type=float, default=0.2)
ap.add_argument("--eps_end", type=float, default=0.02)
ap.add_argument("--episodes", type=int, default=60)
ap.add_argument("--warm", type=int, default=3, help="warm-start days collected with Nearest + eps")
ap.add_argument("--eval_every", type=int, default=10)
ap.add_argument("--n_val", type=int, default=8)
args = ap.parse_args()

torch.set_num_threads(1)
split = json.loads((PROCESSED / "split.json").read_text())
alpha = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]
val_dates = split["val"][:: max(1, len(split["val"]) // args.n_val)][: args.n_val]
days = load_days(set(split["train"]) | set(val_dates))
val_days = {d: days[d] for d in val_dates}
train_dates = split["train"]
tm = TravelModel()

cfg = DQNConfig(double=bool(args.double), gamma=args.gamma, lr=args.lr, dueling=bool(args.dueling),
                eps_start=args.eps_start, eps_end=args.eps_end)
agent = DQNAgent(cfg, seed=args.seed)
rng = np.random.default_rng(args.seed)
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)
tag = f"{args.name}_s{args.seed}"


def run_day(ds, ep, behaviour):
    env = DispatchEnv(days[ds], tm, alpha=alpha, tau=args.tau, lam=args.lam, seed=args.seed * 100_000 + ep)
    obs = env.reset()
    steps, ret, losses = 0, 0.0, []
    while obs is not None:
        a = behaviour(env, obs)
        obs2, r, dt, done = env.step(a)
        agent.buf.add(obs, a, r, dt, obs2, done)
        obs, ret, steps = obs2, ret + r, steps + 1
        if len(agent.buf) >= 10 * cfg.batch and steps % cfg.train_every == 0:
            losses.append(agent.update())
    w = env.waits()
    return dict(ret=ret, steps=steps, mean_wait=float(w.mean()), p95_wait=float(np.percentile(w, 95)),
                objective=objective(w, args.lam, args.tau), loss=float(np.mean(losses)) if losses else np.nan)


def eps_nearest(env, obs):
    if agent.rng.random() < agent.eps:
        return int(agent.rng.choice(np.flatnonzero(obs[2])))
    return nearest(env, obs)


log, best = [], np.inf
t0 = time.time()
for w in range(args.warm):
    agent.eps = cfg.eps_start
    run_day(str(rng.choice(train_dates)), 50_000 + w, eps_nearest)

for ep in range(args.episodes):
    frac = min(1.0, ep / (0.6 * args.episodes))
    agent.eps = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
    ds = str(rng.choice(train_dates))
    rec = dict(episode=ep, date=ds, eps=agent.eps, **run_day(ds, ep, lambda env, obs: agent.act(obs)))
    if (ep + 1) % args.eval_every == 0 or ep == args.episodes - 1:
        res = evaluate(lambda env, obs: agent.act(obs, greedy=True), val_days, tm, alpha,
                       seed=999, tau=args.tau, lam=args.lam)
        rec["val_objective"] = float(np.mean([r["objective"] for r in res]))
        rec["val_mean_wait"] = float(np.mean([r["mean_wait"] for r in res]))
        rec["val_p95_wait"] = float(np.mean([r["p95_wait"] for r in res]))
        if rec["val_objective"] < best:
            best = rec["val_objective"]
            agent.save(ROOT / "models" / f"{tag}.pt", meta=dict(vars(args), alpha=alpha, episode=ep,
                                                                  val_objective=best))
        print(f"[{tag}] ep {ep+1}/{args.episodes} train_wait {rec['mean_wait']:.1f} "
              f"val_obj {rec['val_objective']:.2f} val_wait {rec['val_mean_wait']:.1f} "
              f"best {best:.2f} ({time.time()-t0:.0f}s)", flush=True)
    log.append(rec)
    pd.DataFrame(log).to_csv(ROOT / "logs" / f"{tag}.csv", index=False)
print(f"[{tag}] done in {time.time()-t0:.0f}s, best val objective {best:.2f}")
