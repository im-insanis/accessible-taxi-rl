"""Summaries, confidence intervals and figures from results/test_eval.csv.

CI: each policy has 5 runs (seeds). For each run, metrics are averaged over the
61 test days; the 95% CI uses the t-distribution over the 5 run means (df=4).
Paired differences: (policy - reference) per (seed, day), averaged per seed, then t-CI.
Writes results/summary.md, results/summary.csv, figures/*.png
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy import stats

from atrl.data import ROOT
from atrl.plotstyle import INK, INK2, NEUTRAL, SERIES, setup

plt = setup()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
df_all = pd.read_csv(ROOT / "results" / "test_eval.csv")
RL_MAIN = ["DQN", "Double DQN", "Fair DDQN (λ=2)"]
df = df_all[~df_all.policy.str.startswith("HP ")]          # hyper-parameter variants: plot_hparam.py

METRICS = {
    "mean_wait": "평균 대기(분)", "p95_wait": "P95 대기(분)", "max_wait": "최대 대기(분)",
    "share_over_60": "60분 초과 비율", "excess_over_60": "60분 초과분 평균(분)",
    "gu_worst_mean": "최악 자치구 평균(분)", "gu_cv": "자치구 간 CV", "mean_approach": "빈차 접근(분)",
    "objective_l2": "형평성 목적함수(λ=2)",
}


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2:
        return m, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, h


per_seed = df.groupby(["policy", "seed"])[list(METRICS)].mean()
rows = []
for pol, g in per_seed.groupby(level=0):
    r = {"policy": pol, "n_seeds": len(g)}
    for k in METRICS:
        r[k], r[k + "_ci"] = ci(g[k])
    rows.append(r)
summ = pd.DataFrame(rows).set_index("policy")
summ.to_csv(ROOT / "results" / "summary.csv")


def paired(policy, ref, metric):
    a = df[df.policy == policy].set_index(["seed", "date"])[metric]
    b = df[df.policy == ref].set_index(["seed", "date"])[metric]
    d = (a - b).dropna()
    return ci(d.groupby(level=0).mean())


def order_key(p):
    fixed = ["FCFS", "Threshold60", "Nearest"]
    if p in fixed:
        return (0, fixed.index(p), p)
    if p.startswith("Static"):
        return (1, float(p.split("=")[1]), p)
    return (2, 0, p)


pols = sorted(summ.index, key=order_key)
lines = ["# 테스트 기간 결과 (2025-11-01 ~ 12-31, 61일 × 5 seeds)\n",
         "평균 ± 95% 신뢰구간 (seed 간 t-분포, df=4)\n"]
show = ["mean_wait", "p95_wait", "max_wait", "share_over_60", "excess_over_60", "gu_worst_mean", "mean_approach",
        "objective_l2"]
lines.append("| 정책 | " + " | ".join(METRICS[k] for k in show) + " |")
lines.append("|---" * (len(show) + 1) + "|")
for p in pols:
    cells = []
    for k in show:
        m, h = summ.loc[p, k], summ.loc[p, k + "_ci"]
        if k == "share_over_60":
            cells.append(f"{m*100:.1f}% ± {h*100:.1f}")
        else:
            cells.append(f"{m:.1f} ± {h:.1f}" if m < 1000 else f"{m:.0f} ± {h:.0f}")
    lines.append(f"| {p} | " + " | ".join(cells) + " |")

# best static beta chosen on the VALIDATION set (written by select_static.py)
sel_path = ROOT / "results" / "static_selection.csv"
refs = ["Nearest"]
if sel_path.exists():
    sel = pd.read_csv(sel_path)
    for _, r in sel.iterrows():
        refs.append(r.policy)
        lines.append(f"\n- 검증기간 기준 최적 고정 규칙 ({r.objective}): **{r.policy}**")
lines.append("\n## 쌍대 차이 (정책 − 기준), 평균 ± 95% CI\n")
for ref in dict.fromkeys(refs):
    lines.append(f"### 기준: {ref}\n")
    lines.append("| 정책 | Δ평균 대기 | ΔP95 | Δ60분 초과분 | Δ목적함수(λ=2) |\n|---|---|---|---|---|")
    for p in pols:
        if p == ref or p in ("FCFS", "Threshold60"):
            continue
        c = [paired(p, ref, k) for k in ("mean_wait", "p95_wait", "excess_over_60", "objective_l2")]
        lines.append(f"| {p} | " + " | ".join(f"{m:+.2f} ± {h:.2f}" for m, h in c) + " |")
    lines.append("")
(ROOT / "results" / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# ------------------------------------------------------------------ figures
# 1) efficiency-fairness trade-off: static-beta frontier (gray) + RL methods (colored)
fig, ax = plt.subplots(figsize=(7.2, 4.8))
static = [p for p in pols if p.startswith("Static") or p == "Nearest"]
sx = [summ.loc[p, "mean_wait"] for p in static]
sy = [summ.loc[p, "p95_wait"] for p in static]
ax.plot(sx, sy, "-o", color=NEUTRAL, ms=6, lw=1.5, zorder=2, label="고정 규칙 (β = 0 … 0.5)")
for p, x, y in zip(static, sx, sy):
    b = "0 (Nearest)" if p == "Nearest" else p.split("=")[1]
    ax.annotate(f"β={b}", (x, y), textcoords="offset points", xytext=(9, 0), ha="left", va="center", fontsize=8, color=INK2)
rl = [p for p in RL_MAIN if p in summ.index]
for j, p in enumerate(rl):
    ax.errorbar(summ.loc[p, "mean_wait"], summ.loc[p, "p95_wait"],
                xerr=summ.loc[p, "mean_wait_ci"], yerr=summ.loc[p, "p95_wait_ci"],
                fmt="o", ms=8, color=SERIES[j], mec="white", mew=1.5, capsize=3, lw=1.5, zorder=3, label=p)
ax.set(xlabel="평균 대기시간 (분, 낮을수록 효율적)", ylabel="P95 대기시간 (분, 낮을수록 형평)",
       title="효율–형평 트레이드오프 (테스트 61일, 95% CI)")
ax.legend(loc="upper right")
fig.savefig(FIG / "tradeoff.png")

# 2) key metrics bars for main policies
main = [p for p in ["Nearest"] + [r for r in refs[1:]] + rl if p in summ.index]
main = list(dict.fromkeys(main))
keys = ["mean_wait", "p95_wait", "excess_over_60", "gu_worst_mean"]
fig, axs = plt.subplots(1, len(keys), figsize=(14, 0.55 * len(main) + 1.6), sharey=True)
ypos = np.arange(len(main))[::-1]
for ax, k in zip(axs, keys):
    for y, p in zip(ypos, main):
        ax.errorbar(summ.loc[p, k], y, xerr=summ.loc[p, k + "_ci"], fmt="o", ms=7, color=SERIES[0],
                    mec="white", mew=1.2, capsize=3, lw=1.5)
        ax.annotate(f"{summ.loc[p, k]:.1f}", (summ.loc[p, k], y), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color=INK2)
    ax.set_yticks(ypos, main, fontsize=9)
    ax.set_title(METRICS[k], fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.25, y=0.15)
fig.suptitle("주요 정책 비교 (점 = 5 seed 평균, 막대 = 95% CI)", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "main_bars.png")
print("figures written")
