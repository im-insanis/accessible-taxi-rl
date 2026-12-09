"""Discrete-event simulator of one day of wheelchair-van (특장차) dispatch.

Real data replayed (per request): activation time, origin/destination dong
centroid, observed ride duration (pickup -> dropoff).
Modelled (assumptions, see README):
  - empty-vehicle travel time = a_h + b_h * centroid distance  (fitted on train months)
  - vehicles on duty in each 30-min slot = ceil(alpha * observed max concurrent busy vans)
  - new vehicles appear at origins of nearby-in-time requests (depots are unknown)
  - no cancellations (completed trips only)

Decision epoch: a vehicle is idle while at least one request is waiting.
The agent picks one of up to K candidate requests for that vehicle.
When a request arrives while vehicles are idle, every policy sends the
nearest idle vehicle (no contention, so no decision is needed).

Cost (to be minimised) accrues continuously for every request not yet picked up:
    d(cost)/dt = 1 + lam * 1[waited > tau]
so the episode cost equals  sum_i  wait_i + lam * max(0, wait_i - tau).
Reward of a step = -(cost accrued until the next decision) / cost_scale.
"""
import heapq
import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import PROCESSED

K = 8            # candidate requests per decision
N_NEAR = 4       # candidates chosen by proximity
N_OLD = 4        # candidates chosen by waiting time
G_DIM = 8        # global feature size
C_DIM = 8        # per-candidate feature size

ARRIVAL, FREE, SHIFT = 0, 1, 2
SLOT_MIN = 30


class TravelModel:
    """Empty-vehicle travel minutes from straight-line centroid distance (km)."""

    def __init__(self, path=PROCESSED / "travel_model.json"):
        m = json.loads(path.read_text())
        self.a = np.array([m[str(h)]["a"] for h in range(24)])
        self.b = np.array([m[str(h)]["b"] for h in range(24)])

    def minutes(self, t, dist):
        h = int(t // 60) % 24
        return self.a[h] + self.b[h] * dist


@dataclass
class Day:
    date: str
    act: np.ndarray      # activation time, minutes since midnight
    ox: np.ndarray
    oy: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    ride: np.ndarray     # observed ride minutes
    gu: np.ndarray       # origin gu code (for regional fairness metrics)
    real_wait: np.ndarray
    is_resv: np.ndarray
    busy: np.ndarray     # 48 slots: observed max concurrent busy vans

    @property
    def n(self):
        return len(self.act)


GU_NAMES: list = []


def load_days(dates=None) -> dict:
    req = pd.read_pickle(PROCESSED / "requests.pkl")
    supply = pd.read_pickle(PROCESSED / "supply.pkl")
    gu_codes, gu_names = pd.factorize(req.o_gu, sort=True)
    GU_NAMES[:] = list(gu_names)
    req["gu_code"] = gu_codes
    days = {}
    for date, g in req.groupby("date"):
        ds = str(date.date())
        if dates is not None and ds not in dates:
            continue
        t0 = date
        act = (g.t_active - t0).dt.total_seconds().to_numpy() / 60
        busy = supply[ds].to_numpy() if ds in supply.index.strftime("%Y-%m-%d") else np.ones(48)
        days[ds] = Day(ds, act, g.ox.to_numpy(), g.oy.to_numpy(), g.dx.to_numpy(), g.dy.to_numpy(),
                       g.ride_min.to_numpy(), g.gu_code.to_numpy(), g.real_wait.to_numpy(),
                       g.is_resv.to_numpy(), busy[:48])
    return days


class DispatchEnv:
    def __init__(self, day: Day, travel: TravelModel, alpha=1.0, tau=60.0, lam=0.0,
                 seed=0, cost_scale=600.0):
        self.day, self.travel = day, travel
        self.alpha, self.tau, self.lam = alpha, tau, lam
        self.cost_scale = cost_scale
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ setup
    def reset(self):
        d = self.day
        self.t = 0.0
        self.pick = np.full(d.n, np.inf)         # pickup time (inf = not assigned yet)
        self.approach = np.full(d.n, np.nan)
        self.queue: list = []                    # waiting request ids, in arrival order
        self.vx: list = []
        self.vy: list = []
        self.on_duty: list = []
        self.leaving: list = []                  # will go off duty when current trip ends
        self.idle: set = set()
        self.pending: list = []                  # idle vehicles that need a decision
        self.events: list = []
        self._seq = 0
        for i in range(d.n):
            self._push(d.act[i], ARRIVAL, i)
        for k in range(48):
            self._push(k * SLOT_MIN, SHIFT, k)
        self.arrivals_left = d.n
        self.n_decisions = 0
        return self._advance()

    def _push(self, t, kind, payload):
        heapq.heappush(self.events, (t, kind, self._seq, payload))
        self._seq += 1

    # ------------------------------------------------------------ mechanics
    def _target(self, k):
        return max(1, math.ceil(self.alpha * self.day.busy[k]))

    def _spawn_position(self):
        d = self.day
        near = np.flatnonzero(np.abs(d.act - self.t) <= 60)
        j = self.rng.choice(near) if len(near) else self.rng.integers(d.n)
        return d.ox[j], d.oy[j]

    def _assign(self, v, i):
        d = self.day
        dist = math.hypot(self.vx[v] - d.ox[i], self.vy[v] - d.oy[i])
        app = self.travel.minutes(self.t, dist)
        self.approach[i] = app
        self.pick[i] = self.t + app
        self.idle.discard(v)
        self.vx[v], self.vy[v] = d.dx[i], d.dy[i]   # position once the trip ends
        self._push(self.pick[i] + d.ride[i], FREE, v)

    def _vehicle_available(self, v):
        if self.queue:
            self.pending.append(v)
        else:
            self.idle.add(v)

    def _shift(self, k):
        target = self._target(k)
        active = sum(1 for v in range(len(self.on_duty)) if self.on_duty[v] and not self.leaving[v])
        if active < target:
            need = target - active
            for v in range(len(self.on_duty)):          # cancel pending departures first
                if need and self.leaving[v]:
                    self.leaving[v] = False
                    need -= 1
            for _ in range(need):
                x, y = self._spawn_position()
                self.vx.append(x); self.vy.append(y)
                self.on_duty.append(True); self.leaving.append(False)
                self._vehicle_available(len(self.vx) - 1)
        elif active > target:
            extra = active - target
            for v in list(self.idle):
                if extra == 0:
                    break
                self.idle.discard(v); self.on_duty[v] = False; extra -= 1
            for v in range(len(self.on_duty)):
                if extra == 0:
                    break
                if self.on_duty[v] and not self.leaving[v] and v not in self.idle:
                    self.leaving[v] = True; extra -= 1

    def _advance(self):
        """Run events until a decision is needed. Returns obs or None when finished."""
        d = self.day
        while True:
            while self.pending:
                if self.queue:
                    self.cur_v = self.pending[0]
                    return self._observe()
                self.idle.add(self.pending.pop(0))
            if not self.events or (not self.queue and self.arrivals_left == 0):
                return None
            t, kind, _, x = heapq.heappop(self.events)
            self.t = t
            if kind == ARRIVAL:
                self.arrivals_left -= 1
                if self.idle:
                    ids = np.fromiter(self.idle, int)
                    dist = np.hypot(np.take(self.vx, ids) - d.ox[x], np.take(self.vy, ids) - d.oy[x])
                    self._assign(int(ids[np.argmin(dist)]), x)
                else:
                    self.queue.append(x)
            elif kind == FREE:
                if self.leaving[x]:
                    self.leaving[x] = False; self.on_duty[x] = False
                else:
                    self._vehicle_available(x)
            else:
                self._shift(x)

    # --------------------------------------------------------- observation
    def _observe(self):
        d, v = self.day, self.cur_v
        q = np.asarray(self.queue)
        dist = np.hypot(self.vx[v] - d.ox[q], self.vy[v] - d.oy[q])
        h = int(self.t // 60) % 24
        app = self.travel.a[h] + self.travel.b[h] * dist
        wait = self.t - d.act[q]
        order_near = np.argsort(app, kind="stable")
        chosen = list(dict.fromkeys(list(order_near[:N_NEAR]) + list(range(min(N_OLD, len(q))))))
        for j in order_near[N_NEAR:]:
            if len(chosen) >= K:
                break
            if j not in chosen:
                chosen.append(int(j))
        chosen = np.asarray(chosen[:K])
        m = len(chosen)
        self.cand = q[chosen]
        self.cand_app = app[chosen]
        self.cand_wait = wait[chosen]

        ride_est = self.travel.a[h] + self.travel.b[h] * np.hypot(d.ox[self.cand] - d.dx[self.cand],
                                                                   d.oy[self.cand] - d.dy[self.cand])
        cx, cy = d.ox[self.cand][:, None], d.oy[self.cand][:, None]
        density = (np.hypot(cx - d.ox[q][None, :], cy - d.oy[q][None, :]) < 3.0).sum(1)
        rank_near = np.argsort(np.argsort(self.cand_app)) / K
        rank_wait = np.argsort(np.argsort(-self.cand_wait)) / K
        c = np.zeros((K, C_DIM), dtype=np.float32)
        c[:m] = np.stack([
            self.cand_app / 30,
            self.cand_wait / 60,
            (self.cand_wait + self.cand_app) / 60,
            ((self.cand_wait + self.cand_app) > self.tau).astype(float),
            ride_est / 60,
            density / 10,
            rank_near,
            rank_wait,
        ], 1)
        mask = np.zeros(K, dtype=bool)
        mask[:m] = True
        n_on = sum(1 for v2 in range(len(self.on_duty)) if self.on_duty[v2])
        g = np.array([
            math.sin(2 * math.pi * self.t / 1440), math.cos(2 * math.pi * self.t / 1440),
            len(q) / 50, wait.mean() / 60, wait.max() / 60, (wait > self.tau).mean(),
            n_on / 300, len(self.pending) / 10,
        ], dtype=np.float32)
        return g, c, mask

    # ----------------------------------------------------------------- step
    def _cost(self, t0, t1):
        d = self.day
        start = np.maximum(t0, d.act)
        end = np.minimum(t1, self.pick)
        base = np.clip(end - start, 0, None).sum()
        if self.lam == 0:
            return base
        over = np.clip(end - np.maximum(start, d.act + self.tau), 0, None).sum()
        return base + self.lam * over

    def step(self, action: int):
        v = self.pending.pop(0)
        i = int(self.cand[action])
        self.queue.remove(i)
        self._assign(v, i)
        self.n_decisions += 1
        t0 = self.t
        obs = self._advance()
        t1 = self.t if obs is not None else np.inf
        # after the last decision, charge everything still outstanding (t1 = inf)
        r = -self._cost(t0, t1) / self.cost_scale
        dt = (t1 - t0) if obs is not None else 0.0
        return obs, r, dt, obs is None

    # -------------------------------------------------------------- metrics
    def metrics(self):
        d = self.day
        w = self.pick - d.act
        out = {
            "date": d.date, "n": d.n, "unserved": int(np.isinf(w).sum()),
            "mean_wait": float(np.mean(w)), "p50_wait": float(np.percentile(w, 50)),
            "p90_wait": float(np.percentile(w, 90)), "p95_wait": float(np.percentile(w, 95)),
            "max_wait": float(np.max(w)),
            "share_over_60": float((w > 60).mean()), "share_over_90": float((w > 90).mean()),
            "mean_approach": float(np.nanmean(self.approach)),
            "excess_over_60": float(np.clip(w - 60, 0, None).mean()),
        }
        gm = pd.Series(w).groupby(d.gu).mean()
        gm = gm[pd.Series(d.gu).value_counts().reindex(gm.index) >= 30]   # skip tiny areas
        out["gu_worst_mean"] = float(gm.max())
        out["gu_gap"] = float(gm.max() - gm.min())
        out["gu_cv"] = float(gm.std() / gm.mean())
        return out

    def waits(self):
        return self.pick - self.day.act
