"""Sanity tests for the simulator. Usage: python scripts/test_sim.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from atrl.policies import HEURISTICS, make_random, run_episode
from atrl.sim import DispatchEnv, TravelModel, load_days

days = load_days({"2025-03-12", "2025-03-15"})   # a Wednesday and a Saturday
tm = TravelModel()

for ds, day in days.items():
    for name, pol in list(HEURISTICS.items()) + [("Random", make_random(0))]:
        for lam in (0.0, 2.0):
            env = DispatchEnv(day, tm, alpha=1.0, tau=60, lam=lam, seed=0, cost_scale=1.0)
            t = time.perf_counter()
            obs = env.reset()
            pre = env._cost(-np.inf, env.t)          # cost before the first decision
            total = 0.0
            while obs is not None:
                obs, r, dt, done = env.step(pol(env, obs))
                total += r
            el = time.perf_counter() - t
            w = env.waits()
            assert np.isfinite(w).all(), "unserved requests"
            assert (w >= env.approach - 1e-9).all(), "wait shorter than approach"
            expect = w.sum() + lam * np.clip(w - 60, 0, None).sum()
            assert abs((-total + pre) - expect) < 1e-6 * expect, (total, pre, expect)
            if lam == 0:
                m = env.metrics()
                print(f"{ds} {name:12s} n={m['n']} dec={env.n_decisions} mean={m['mean_wait']:.1f} "
                      f"p95={m['p95_wait']:.1f} >60={m['share_over_60']*100:.1f}% "
                      f"app={m['mean_approach']:.1f} real_mean={np.mean(day.real_wait):.1f} {el:.2f}s")

# ---- Formulation B: window rewards must add up to the same objective ----------
from atrl.control import BETAS, PriorityControlEnv

for ds, day in days.items():
    for lam in (0.0, 2.0):
        for a in range(len(BETAS)):
            env = PriorityControlEnv(day, tm, alpha=1.0, tau=60, lam=lam, seed=0, cost_scale=1.0)
            s, total, n = env.reset(), 0.0, 0
            while s is not None:
                s, r, dt, done = env.step(a)
                total += r; n += 1
            w = env.waits()
            expect = w.sum() + lam * np.clip(w - 60, 0, None).sum()
            assert abs(-total - expect) < 1e-6 * expect, (ds, lam, a, -total, expect)
            if a == 0 and lam == 0:   # beta = 0 must reproduce Nearest exactly
                ref = DispatchEnv(day, tm, alpha=1.0, seed=0)
                run_episode(ref, HEURISTICS["Nearest"])
                assert np.allclose(ref.waits(), w), "beta=0 differs from Nearest"
    print(f"{ds} formulation B ok ({n} windows)")
print("all tests passed")
