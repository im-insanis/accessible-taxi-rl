"""Static-beta rules on exactly the validation days/seeds used by train_control.py.
Usage: python scripts/static_beta_val.py [n_val] [lam] [tau]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from atrl.control import BETAS, PriorityControlEnv
from atrl.data import PROCESSED
from atrl.evaluate import objective
from atrl.sim import TravelModel, load_days

n_val = int(sys.argv[1]) if len(sys.argv) > 1 else 10
lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
tau = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
split = json.loads((PROCESSED / "split.json").read_text())
alpha = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]
val_dates = split["val"][:: max(1, len(split["val"]) // n_val)][:n_val]
days = load_days(set(val_dates))
tm = TravelModel()
for a, beta in enumerate(BETAS):
    obj, mw, p95 = [], [], []
    for k, d in enumerate(val_dates):
        env = PriorityControlEnv(days[d], tm, alpha=alpha, tau=tau, lam=lam, seed=999 + k)
        s = env.reset()
        while s is not None:
            s, *_ = env.step(a)
        w = env.waits()
        obj.append(objective(w, lam, tau)); mw.append(w.mean()); p95.append(np.percentile(w, 95))
    print(f"lam={lam} beta={beta:<5} val_obj {np.mean(obj):.2f} mean {np.mean(mw):.2f} p95 {np.mean(p95):.1f}")
