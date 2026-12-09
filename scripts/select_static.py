"""Choose the best static beta on the validation months (all 61 days, 2 seeds) for each objective.
Writes results/static_selection.csv and results/static_val.csv
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from atrl.control import BETAS
from atrl.data import PROCESSED, ROOT

_ctx = {}


def _init():
    from atrl.sim import TravelModel, load_days
    split = json.loads((PROCESSED / "split.json").read_text())
    _ctx.update(days=load_days(set(split["val"])), tm=TravelModel(),
                alpha=json.loads((PROCESSED / "calibration.json").read_text())["alpha"])


def _job(job):
    from atrl.policy_eval import eval_static_beta
    beta, seed = job
    rows = eval_static_beta(beta, _ctx["days"], _ctx["tm"], _ctx["alpha"], seed + 100)
    for r in rows:
        r["policy"] = "Nearest" if beta == 0 else f"Static β={beta}"
    return rows


if __name__ == "__main__":
    with Pool(6, initializer=_init) as pool:
        rows = [r for res in pool.map(_job, [(b, s) for b in BETAS for s in range(2)]) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "static_val.csv", index=False)
    g = df.groupby("policy")[["objective_l0", "objective_l2", "mean_wait", "p95_wait"]].mean()
    print(g.round(2))
    sel = pd.DataFrame([
        {"objective": "λ=0 (평균 대기)", "policy": g.objective_l0.idxmin(), "val": g.objective_l0.min()},
        {"objective": "λ=2 (형평성)", "policy": g.objective_l2.idxmin(), "val": g.objective_l2.min()},
    ])
    sel.to_csv(ROOT / "results" / "static_selection.csv", index=False)
    print(sel)
