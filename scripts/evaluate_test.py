"""Final evaluation on the held-out test months (Nov-Dec 2025).

Heuristics and static-beta rules: 5 simulation seeds.
Trained models: one checkpoint per training seed, evaluated with the same seed index,
so every policy has 5 runs over the same 61 days and the same per-day seeds.

Usage:
  python scripts/evaluate_test.py --model "DDQN (B)=models/B_main_ddqn_s*.pt" --model ...
Writes results/test_eval.csv (one row per policy x seed x day)
"""
import argparse
import glob
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from atrl.control import BETAS
from atrl.data import PROCESSED, ROOT

SEEDS = range(5)
_ctx = {}


def _init(split_name):
    from atrl.sim import TravelModel, load_days
    split = json.loads((PROCESSED / "split.json").read_text())
    _ctx["days"] = load_days(set(split[split_name]))
    _ctx["tm"] = TravelModel()
    _ctx["alpha"] = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]


def _job(job):
    from atrl import policy_eval as pe
    kind, arg, label, seed = job
    d, tm, a = _ctx["days"], _ctx["tm"], _ctx["alpha"]
    if kind == "heur":
        return pe.eval_heuristic(arg, d, tm, a, seed)
    if kind == "beta":
        return pe.eval_static_beta(arg, d, tm, a, seed)
    return pe.eval_model(arg, label, d, tm, a, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help='"label=glob" of checkpoints (one per seed)')
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/test_eval.csv")
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    jobs = []
    if not args.skip_baselines:
        jobs += [("heur", h, h, s) for h in ("FCFS", "Nearest", "Threshold60") for s in SEEDS]
        jobs += [("beta", b, None, s) for b in BETAS[1:] for s in SEEDS]
    for spec in args.model:
        label, pattern = spec.rsplit("=", 1)      # labels may contain '=' (e.g. λ=2); paths do not
        for path in sorted(glob.glob(str(ROOT / pattern))):
            seed = int(re.search(r"_s(\d+)\.pt$", path).group(1))
            jobs.append(("model", path, label, seed))
    print(f"{len(jobs)} jobs", flush=True)
    with Pool(args.workers, initializer=_init, initargs=(args.split,)) as pool:
        rows = [r for res in pool.imap_unordered(_job, jobs) for r in res]
    df = pd.DataFrame(rows)
    out = ROOT / args.out
    if args.skip_baselines and out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.policy.isin(df.policy.unique())], df])
    df.to_csv(out, index=False)
    print(df.groupby("policy")[["mean_wait", "p95_wait", "share_over_60", "objective_l2"]].mean().round(2))
