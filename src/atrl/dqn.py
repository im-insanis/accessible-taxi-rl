"""DQN / Double DQN for candidate-selection dispatch (implemented from scratch).

Q-network: one shared MLP scores each candidate request,
    Q(s, a_j) = f([global features g, candidate features c_j]),
so the same weights apply to all K candidate slots and invalid slots are masked.

Semi-Markov discounting: decisions are irregularly spaced in time, so the
discount between consecutive decisions is gamma ** (elapsed minutes).
    DQN target:        y = r + gamma^dt * max_a' Q_target(s', a')
    Double DQN target: y = r + gamma^dt * Q_target(s', argmax_a' Q_online(s', a'))
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .sim import C_DIM, G_DIM, K


@dataclass
class DQNConfig:
    double: bool = True
    gamma: float = 0.98          # per simulated minute
    lr: float = 3e-4
    hidden: int = 128
    batch: int = 256
    buffer: int = 300_000
    train_every: int = 4         # env steps per gradient step
    target_every: int = 2_000    # gradient steps per hard target update
    eps_start: float = 0.2
    eps_end: float = 0.02
    grad_clip: float = 10.0
    dueling: bool = False
    g_dim: int = G_DIM           # state (global) feature size
    c_dim: int = C_DIM           # per-action feature size
    k: int = K                   # number of action slots


class QNet(nn.Module):
    """Shared candidate scorer. With dueling=True:
    Q(s, a_j) = V(g) + A(g, c_j) - mean_valid_k A(g, c_k),
    which separates the large state-dependent value (how congested the city is)
    from the small differences between candidate requests."""

    def __init__(self, g_dim, c_dim, hidden=128, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.f = nn.Sequential(
            nn.Linear(g_dim + c_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        if dueling:
            self.v = nn.Sequential(nn.Linear(g_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, g, c, mask):
        # g: (B, G), c: (B, K, C), mask: (B, K) bool  ->  Q: (B, K), invalid = -inf
        x = torch.cat([g.unsqueeze(1).expand(-1, c.shape[1], -1), c], dim=-1)
        q = self.f(x).squeeze(-1)
        if self.dueling:
            mf = mask.float()
            a_mean = (q * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
            q = self.v(g) + q - a_mean
        return q.masked_fill(~mask, float("-inf"))


class Replay:
    """Fixed-size circular buffer stored as numpy arrays."""

    def __init__(self, size, g_dim, k, c_dim):
        self.size, self.i, self.full = size, 0, False
        self.g = np.zeros((size, g_dim), np.float32)
        self.c = np.zeros((size, k, c_dim), np.float32)
        self.m = np.zeros((size, k), bool)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.dt = np.zeros(size, np.float32)
        self.g2 = np.zeros((size, g_dim), np.float32)
        self.c2 = np.zeros((size, k, c_dim), np.float32)
        self.m2 = np.zeros((size, k), bool)
        self.done = np.zeros(size, np.float32)

    def add(self, s, a, r, dt, s2, done):
        j = self.i
        self.g[j], self.c[j], self.m[j] = s
        self.a[j], self.r[j], self.dt[j], self.done[j] = a, r, dt, float(done)
        if s2 is not None:
            self.g2[j], self.c2[j], self.m2[j] = s2
        else:                                   # terminal: next state unused, keep one valid slot
            self.g2[j], self.c2[j] = 0, 0
            self.m2[j] = False
            self.m2[j, 0] = True
        self.i = (j + 1) % self.size
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.size if self.full else self.i

    def sample(self, n, rng):
        idx = rng.integers(len(self), size=n)
        t = lambda x: torch.from_numpy(x[idx])
        return (t(self.g), t(self.c), t(self.m), t(self.a), t(self.r), t(self.dt),
                t(self.g2), t(self.c2), t(self.m2), t(self.done))


class DQNAgent:
    def __init__(self, cfg: DQNConfig, seed=0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q = QNet(cfg.g_dim, cfg.c_dim, cfg.hidden, cfg.dueling)
        self.q_tgt = QNet(cfg.g_dim, cfg.c_dim, cfg.hidden, cfg.dueling)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buf = Replay(cfg.buffer, cfg.g_dim, cfg.k, cfg.c_dim)
        self.n_updates = 0
        self.eps = cfg.eps_start

    @torch.no_grad()
    def act(self, obs, greedy=False):
        g, c, m = obs
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.choice(np.flatnonzero(m)))
        q = self.q(torch.from_numpy(g)[None], torch.from_numpy(c)[None], torch.from_numpy(m)[None])
        return int(q.argmax(1).item())

    def update(self):
        cfg = self.cfg
        g, c, m, a, r, dt, g2, c2, m2, done = self.buf.sample(cfg.batch, self.rng)
        q = self.q(g, c, m).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            q_next_tgt = self.q_tgt(g2, c2, m2)
            if cfg.double:
                a2 = self.q(g2, c2, m2).argmax(1, keepdim=True)
                q_next = q_next_tgt.gather(1, a2).squeeze(1)
            else:
                q_next = q_next_tgt.max(1).values
            q_next = torch.where(done > 0, torch.zeros_like(q_next), q_next)
            y = r + (cfg.gamma ** dt) * q_next
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), cfg.grad_clip)
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % cfg.target_every == 0:
            self.q_tgt.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path, meta=None):
        torch.save({"state_dict": self.q.state_dict(), "cfg": self.cfg.__dict__, "meta": meta or {}}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        agent = cls(DQNConfig(**ck["cfg"]))
        agent.q.load_state_dict(ck["state_dict"])
        agent.eps = 0.0
        return agent, ck.get("meta", {})
