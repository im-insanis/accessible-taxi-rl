"""Shared evaluation helpers."""
import numpy as np

from .sim import DispatchEnv


def objective(waits, lam, tau):
    """Per-request cost the agent minimises: wait + lam * max(0, wait - tau)."""
    return float(np.mean(waits + lam * np.clip(waits - tau, 0, None)))


def evaluate(policy, days, travel, alpha, seed=0, tau=60.0, lam=0.0, keep_waits=False):
    """policy(env, obs) -> action. Returns list of per-day metric dicts."""
    out = []
    for k, (ds, day) in enumerate(sorted(days.items())):
        env = DispatchEnv(day, travel, alpha=alpha, tau=tau, lam=lam, seed=seed * 10_000 + k)
        obs = env.reset()
        while obs is not None:
            obs, _, _, _ = env.step(policy(env, obs))
        m = env.metrics()
        m["objective"] = objective(env.waits(), lam, tau)
        if keep_waits:
            m["_waits"] = env.waits()
            m["_gu"] = day.gu
        out.append(m)
    return out
