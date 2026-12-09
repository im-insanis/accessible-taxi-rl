"""Upper bound (hindsight oracle) for Formulation B on the test months.

Formulation B can only choose beta over time. How much could ANY algorithm that controls
beta gain over the best fixed beta? We answer with two hindsight oracles that see the
outcome of each test day before choosing (no real policy can do this):

  day oracle   : for each (seed, day) the best of the 6 betas, fixed over that day
                 (exact; from simulation of all 6 betas)
  block oracle : for each (seed, day) a beta per time block (00-07, 07-12, 12-18, 18-24 h),
                 found by greedy coordinate search (2 passes) started at the day oracle.
                 The search is approximate, so the true block optimum can be a bit lower,
                 but it still sees the day's outcome in advance.

Both are done separately for the two objectives: lambda=0 (mean wait) and lambda=2 (tau=60).
Same per-day seeds as evaluate_test.py, so all comparisons are paired.

Writes results/oracle_block.csv (one row per seed x day) and results/oracle_bound.md.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy import stats

from atrl.control import BETAS, score_action
from atrl.data import PROCESSED, ROOT

SEEDS = range(5)
BLOCKS = (0, 7 * 60, 12 * 60, 18 * 60)          # block start, minutes since midnight
TARGETS = {"l0": "objective_l0", "l2": "objective_l2"}
_ctx = {}


def _init():
    from atrl.sim import TravelModel, load_days
    split = json.loads((PROCESSED / "split.json").read_text())
    days = load_days(set(split["test"]))
    _ctx["days"] = sorted(days.items())
    _ctx["tm"] = TravelModel()
    _ctx["alpha"] = json.loads((PROCESSED / "calibration.json").read_text())["alpha"]


def simulate(day, seed_k, sched):
    """sched: tuple of beta per block."""
    from atrl.evaluate import objective
    from atrl.sim import DispatchEnv
    env = DispatchEnv(day, _ctx["tm"], alpha=_ctx["alpha"], tau=60.0, seed=seed_k)
    obs = env.reset()
    while obs is not None:
        b = sched[int(np.searchsorted(BLOCKS, env.t, side="right")) - 1]
        obs, *_ = env.step(score_action(env, b))
    m = env.metrics()
    w = env.waits()
    return {"mean_wait": m["mean_wait"], "p95_wait": m["p95_wait"], "share_over_60": m["share_over_60"],
            "objective_l0": objective(w, 0, 60.0), "objective_l2": objective(w, 2.0, 60.0)}


def _job(job):
    seed, k = job
    ds, day = _ctx["days"][k]
    seed_k = seed * 10_000 + k
    cache = {}

    def run(s):
        if s not in cache:
            cache[s] = simulate(day, seed_k, s)
        return cache[s]

    nb = len(BLOCKS)
    row = {"date": ds, "seed": seed}
    for b in BETAS:
        r = run((b,) * nb)
        for t, col in TARGETS.items():
            row[f"static_{b}_{t}"] = r[col]
    for t, col in TARGETS.items():
        # day oracle
        best_b = min(BETAS, key=lambda b: run((b,) * nb)[col])
        sched = (best_b,) * nb
        row[f"day_beta_{t}"] = best_b
        for key, v in run(sched).items():
            row[f"day_{t}_{key}"] = v
        # block oracle: greedy coordinate search
        for _ in range(2):
            for i in range(nb):
                cands = [sched[:i] + (b,) + sched[i + 1:] for b in BETAS]
                sched = min(cands, key=lambda s: run(s)[col])
        row[f"block_sched_{t}"] = "/".join(str(b) for b in sched)
        for key, v in run(sched).items():
            row[f"block_{t}_{key}"] = v
    row["n_sims"] = len(cache)
    return row


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def report(df):
    ev = pd.read_csv(ROOT / "results/test_eval.csv")
    rl = {"l0": ["DQN", "Double DQN"], "l2": ["Fair DDQN (λ=2)"]}
    fixed = {"l0": 0.1, "l2": 0.2}               # selected on validation months (select_static.py)
    name = {"l0": "λ=0 목적함수 = 평균 대기(분)", "l2": "λ=2 목적함수 (대기 + 2·60분 초과분, 분)"}
    col = {"l0": "objective_l0", "l2": "objective_l2"}

    lines = ["# 정식화 B의 성능 상한 (사후 오라클, 테스트 61일 × 5 seeds)", "",
             "정식화 B의 RL은 시간에 따라 β만 바꿀 수 있다. 그날 결과를 **미리 알고** β를 고르는 오라클은",
             "어떤 실제 정책보다도 좋거나 같으므로, 오라클과 고정 규칙의 차이가 이 구조에서 어떤 RL 기법이든",
             "얻을 수 있는 이득의 상한이다 (시뮬레이션 결과).", "",
             "- 하루 오라클: (seed, 날짜)마다 6개 β 중 그날 가장 좋았던 β를 하루 내내 사용 (정확)",
             "- 시간대 오라클: 00–07 / 07–12 / 12–18 / 18–24시 구간마다 β를 따로 선택, 탐욕적 좌표 탐색 2회 (근사).",
             "  실제 최적은 이보다 약간 더 낮을 수 있음",
             "- 오라클은 6개 결과 중 최솟값을 고르므로 우연히 좋았던 결과도 함께 고른다 → 상한이 낙관적으로 커지는 방향의 편향",
             "- 고정 규칙: 검증기간(9–10월)에 선택한 β (λ=0 → 0.1, λ=2 → 0.2)", "",
             "값은 seed 평균 ± 95% CI (t, df=4). 차이는 같은 (seed, 날짜)끼리 쌍대 비교.", ""]
    csv_rows = []
    for t in ("l0", "l2"):
        fb = fixed[t]
        per = {
            f"고정 β={fb}": df[f"static_{fb}_{t}"],
            "Nearest (β=0)": df[f"static_0.0_{t}"],
            "하루 오라클": df[f"day_{t}_{col[t]}"],
            "시간대 오라클": df[f"block_{t}_{col[t]}"],
        }
        base = df.set_index(["seed", "date"])[f"static_{fb}_{t}"]
        lines += [f"## {name[t]}", "", "| 정책 | 값 | 고정 β={} 대비 차이 |".format(fb), "|---|---|---|"]
        for lab, s in per.items():
            s2 = pd.Series(s.values, index=base.index)
            m, h = ci(s2.groupby(level=0).mean())
            dm, dh = ci((s2 - base).groupby(level=0).mean())
            lines.append(f"| {lab} | {m:.2f} ± {h:.2f} | {dm:+.2f} ± {dh:.2f} |")
            csv_rows.append({"objective": t, "policy": lab, "value": m, "ci": h, "diff_vs_fixed": dm, "diff_ci": dh})
        for p in rl[t]:
            a = ev[ev.policy == p].set_index(["seed", "date"])[col[t]]
            a = a.reindex(base.index)
            m, h = ci(a.groupby(level=0).mean())
            dm, dh = ci((a - base).groupby(level=0).mean())
            lines.append(f"| {p} (학습된 RL) | {m:.2f} ± {h:.2f} | {dm:+.2f} ± {dh:.2f} |")
            csv_rows.append({"objective": t, "policy": p, "value": m, "ci": h, "diff_vs_fixed": dm, "diff_ci": dh})
        # how often each beta is the day-oracle choice
        share = df[f"day_beta_{t}"].value_counts(normalize=True).reindex(BETAS, fill_value=0)
        lines += ["", "하루 오라클이 고른 β의 비율: " + ", ".join(f"β={b}: {v:.0%}" for b, v in share.items()), ""]
        sched = df[f"block_sched_{t}"].str.split("/", expand=True).astype(float)
        sched.columns = ["00–07", "07–12", "12–18", "18–24"]
        lines += ["시간대 오라클의 구간별 평균 β: " + ", ".join(f"{c} {v:.2f}" for c, v in sched.mean().items()), ""]
    # sanity: static rows reproduce test_eval.csv
    chk = []
    for b, pol in [(0.0, "Nearest"), (0.1, "Static β=0.1"), (0.2, "Static β=0.2")]:
        a = ev[ev.policy == pol].set_index(["seed", "date"])["objective_l2"]
        s = df.set_index(["seed", "date"])[f"static_{b}_l2"]
        chk.append(float((a.reindex(s.index) - s).abs().max()))
    lines += [f"검산: 이 스크립트의 고정 β 결과와 results/test_eval.csv의 최대 차이 = {max(chk):.2e}", ""]
    (ROOT / "results/oracle_bound.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(ROOT / "results/oracle_bound.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results/oracle_block.csv"
    if not args.report_only:
        _init()
        jobs = [(s, k) for s in SEEDS for k in range(len(_ctx["days"]))]
        print(f"{len(jobs)} jobs", flush=True)
        rows = []
        with Pool(args.workers, initializer=_init) as pool:
            for i, r in enumerate(pool.imap_unordered(_job, jobs)):
                rows.append(r)
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(jobs)}", flush=True)
        pd.DataFrame(rows).sort_values(["seed", "date"]).to_csv(out, index=False)
    report(pd.read_csv(out))
