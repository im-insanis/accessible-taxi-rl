"""Heuristic dispatch baselines. Each picks an index into env.cand.

Note: with vehicle-centric decisions (a freed vehicle picks a request),
"FCFS" and "Longest Waiting First" select the same request (the one that
arrived earliest has waited longest), so they are one baseline here.
"""
import numpy as np


def fcfs(env, obs):
    """Serve the request that has waited longest (= arrived first)."""
    return int(np.argmax(env.cand_wait))


def nearest(env, obs):
    """Serve the request with the shortest empty-vehicle approach time."""
    return int(np.argmin(env.cand_app))


def make_threshold(tau_h=60.0):
    """Nearest, unless someone has waited more than tau_h minutes -> serve the longest waiter."""
    def threshold(env, obs):
        if env.cand_wait.max() > tau_h:
            return int(np.argmax(env.cand_wait))
        return int(np.argmin(env.cand_app))
    threshold.__name__ = f"threshold{int(tau_h)}"
    return threshold


def make_random(seed=0):
    rng = np.random.default_rng(seed)

    def random_policy(env, obs):
        return int(rng.integers(len(env.cand)))
    return random_policy


HEURISTICS = {"FCFS": fcfs, "Nearest": nearest, "Threshold60": make_threshold(60.0)}


def run_episode(env, policy):
    """Run one day with a policy f(env, obs) -> action. Returns (metrics, total_reward)."""
    obs = env.reset()
    total = 0.0
    while obs is not None:
        obs, r, dt, done = env.step(policy(env, obs))
        total += r
    return env.metrics(), total
