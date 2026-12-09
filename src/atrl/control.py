"""Formulation B: RL sets the city-wide dispatch priority every `window` minutes.

Every idle vehicle serves  argmin_j ( approach_j - beta * wait_j )  over its
candidate requests. beta = 0 is Nearest; larger beta favours long waiters.
At each window boundary the agent picks beta from BETAS (the action).

State  (S_DIM features, measured at the window start):
  time of day (sin, cos), weekend flag, queue length, mean / max / share>tau of
  current waits, vehicles on duty, scheduled change of on-duty vehicles in the
  next 30 min, arrivals in the last 30 min, idle vehicles, previous beta.
Reward = -(cost accrued during the window) / cost_scale, with the same cost
  1 + lam * 1[wait > tau]  per waiting request-minute as in Formulation A.
Discount between windows = gamma ** window (gamma is per minute).

The DQN implementation is shared with Formulation A: each action is fed to the
shared scorer as a one-hot "candidate" feature vector, so Q(s, a) = f([s, onehot(a)]).
"""
import datetime as dt
import math

import numpy as np

from .sim import SLOT_MIN, DispatchEnv

BETAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
N_ACT = len(BETAS)
S_DIM = 12
ACTION_FEATS = np.eye(N_ACT, dtype=np.float32)
ACTION_MASK = np.ones(N_ACT, dtype=bool)


def score_action(env, beta):
    return int(np.argmin(env.cand_app - beta * env.cand_wait))


class PriorityControlEnv:
    def __init__(self, day, travel, alpha=1.0, tau=60.0, lam=0.0, seed=0, window=15.0,
                 cost_scale=1000.0):
        self.day, self.window, self.cost_scale = day, window, cost_scale
        self.tau, self.lam = tau, lam
        self.base = DispatchEnv(day, travel, alpha=alpha, tau=tau, lam=lam, seed=seed, cost_scale=1.0)
        self.weekend = float(dt.date.fromisoformat(day.date).weekday() >= 5)

    def reset(self):
        self.obs_b = self.base.reset()
        self.tw = 0.0
        self.prev_beta = 0.0
        self.betas_used = []
        return self._state()

    def _state(self):
        b, d, tw = self.base, self.day, self.tw
        q = np.asarray([i for i in b.queue if d.act[i] <= tw], dtype=int)
        wait = tw - d.act[q] if len(q) else np.zeros(1)
        k = min(int(tw // SLOT_MIN), 47)
        k2 = min(k + 1, 47)
        n_on = sum(b.on_duty)
        recent = np.count_nonzero((d.act > tw - 30) & (d.act <= tw))
        s = np.array([
            math.sin(2 * math.pi * tw / 1440), math.cos(2 * math.pi * tw / 1440), self.weekend,
            len(q) / 50, wait.mean() / 60, wait.max() / 60, (wait > self.tau).mean(),
            n_on / 300, (b._target(k2) - b._target(k)) / 50, recent / 50,
            len(b.idle) / 20, self.prev_beta,
        ], dtype=np.float32)
        return s, ACTION_FEATS, ACTION_MASK

    def step(self, action):
        beta = BETAS[action]
        self.prev_beta = beta
        t_end = self.tw + self.window
        b = self.base
        while self.obs_b is not None and b.t < t_end:
            self.obs_b, _, _, _ = b.step(score_action(b, beta))
            self.betas_used.append(beta)
        done = self.obs_b is None
        cost = b._cost(self.tw, np.inf if done else t_end)
        self.tw = t_end
        r = -cost / self.cost_scale
        return (None if done else self._state()), r, self.window, done

    def metrics(self):
        return self.base.metrics()

    def waits(self):
        return self.base.waits()
