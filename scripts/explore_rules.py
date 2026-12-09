"""Diagnostics on validation days:
 (1) how much does epsilon-random exploration on top of Nearest hurt?
 (2) score rule  argmin(approach - beta * wait): does any beta beat Nearest (beta=0)?
Writes results/rule_exploration.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import PROCESSED, ROOT
from atrl.evaluate import evaluate
from atrl.sim import TravelModel, load_days

split = json.loads((PROCESSED / "split.json").read_text())
alpha = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]
val = split["val"][::7][:8]
days = load_days(set(val))
tm = TravelModel()


def eps_nearest(eps, seed=0):
    rng = np.random.default_rng(seed)
    def pol(env, obs):
        if rng.random() < eps:
            return int(rng.integers(len(env.cand)))
        return int(np.argmin(env.cand_app))
    return pol


def score_rule(beta):
    return lambda env, obs: int(np.argmin(env.cand_app - beta * env.cand_wait))


rows = []
for eps in (0.0, 0.01, 0.02, 0.05, 0.1):
    for r in evaluate(eps_nearest(eps), days, tm, alpha):
        rows.append(dict(kind="eps_nearest", param=eps, **r))
for beta in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    for r in evaluate(score_rule(beta), days, tm, alpha):
        rows.append(dict(kind="score_rule", param=beta, **r))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "rule_exploration.csv", index=False)
print(df.groupby(["kind", "param"])[["mean_wait", "p95_wait", "max_wait", "share_over_60", "excess_over_60",
                                     "mean_approach", "gu_worst_mean"]].mean().round(2).to_string())
