"""Run heuristics and trained models on a set of days (used for the final test evaluation)."""
import numpy as np
import torch

from .control import BETAS, PriorityControlEnv, score_action
from .dqn import DQNAgent
from .evaluate import objective
from .policies import HEURISTICS
from .sim import DispatchEnv


def _finish(env, policy_name, seed, lam, tau, extra=None):
    m = env.metrics()
    w = env.waits()
    # reporting objectives use a fixed tau = 60 so that models trained with other tau stay comparable
    m.update(policy=policy_name, seed=seed, objective_l0=objective(w, 0, 60.0),
             objective_l2=objective(w, 2.0, 60.0), train_tau=tau, train_lam=lam)
    if extra:
        m.update(extra)
    return m


def eval_heuristic(name, days, travel, alpha, seed, tau=60.0):
    pol = HEURISTICS[name]
    out = []
    for k, (ds, day) in enumerate(sorted(days.items())):
        env = DispatchEnv(day, travel, alpha=alpha, tau=tau, seed=seed * 10_000 + k)
        obs = env.reset()
        while obs is not None:
            obs, *_ = env.step(pol(env, obs))
        out.append(_finish(env, name, seed, 0, tau))
    return out


def eval_static_beta(beta, days, travel, alpha, seed, tau=60.0):
    out = []
    for k, (ds, day) in enumerate(sorted(days.items())):
        env = DispatchEnv(day, travel, alpha=alpha, tau=tau, seed=seed * 10_000 + k)
        obs = env.reset()
        while obs is not None:
            obs, *_ = env.step(score_action(env, beta))
        out.append(_finish(env, f"Static β={beta}", seed, 0, tau))
    return out


def eval_model(path, label, days, travel, alpha, seed):
    """Greedy evaluation of a saved agent (Formulation A or B, read from checkpoint meta)."""
    torch.set_num_threads(1)
    agent, meta = DQNAgent.load(path)
    tau, lam = meta.get("tau", 60.0), meta.get("lam", 0.0)
    out = []
    for k, (ds, day) in enumerate(sorted(days.items())):
        if meta.get("formulation") == "B":
            env = PriorityControlEnv(day, travel, alpha=alpha, tau=tau, lam=lam, seed=seed * 10_000 + k,
                                     window=meta.get("window", 15.0))
            s, acts = env.reset(), []
            while s is not None:
                a = agent.act(s, greedy=True)
                acts.append(BETAS[a])
                s, *_ = env.step(a)
            out.append(_finish(env.base, label, seed, lam, tau,
                               {"mean_beta": float(np.mean(env.betas_used)) if env.betas_used else 0.0}))
        else:
            env = DispatchEnv(day, travel, alpha=alpha, tau=tau, lam=lam, seed=seed * 10_000 + k)
            obs = env.reset()
            while obs is not None:
                obs, *_ = env.step(agent.act(obs, greedy=True))
            out.append(_finish(env, label, seed, lam, tau))
    return out
