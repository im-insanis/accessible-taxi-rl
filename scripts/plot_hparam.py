"""Hyper-parameter sensitivity on the test period -> figures/hparam.png, results/hparam.md"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy import stats

from atrl.data import ROOT
from atrl.plotstyle import INK2, NEUTRAL, SERIES, setup

plt = setup()
df = pd.read_csv(ROOT / "results" / "test_eval.csv")
per_seed = df.groupby(["policy", "seed"])[["mean_wait", "p95_wait", "share_over_60", "excess_over_60",
                                          "objective_l2"]].mean()


def ci(p, k):
    x = per_seed.loc[p, k].to_numpy()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), h, len(x)


LAM = [("Double DQN", 0), ("HP λ=0.5", 0.5), ("HP λ=1", 1), ("Fair DDQN (λ=2)", 2), ("HP λ=5", 5)]
L0 = [("Double DQN", "기본 (lr 3e-4, 15분, 1-step)"), ("HP lr=1e-3", "학습률 1e-3"), ("HP window=30", "결정 간격 30분"),
      ("HP n-step=4", "4-step return"), ("HP Dueling", "Dueling 구조")]
TAU = [("HP τ=45", "τ=45분"), ("Fair DDQN (λ=2)", "τ=60분 (기본)"), ("HP τ=90", "τ=90분")]

lines = ["# 하이퍼파라미터 민감도 (테스트 61일, 평균 ± 95% CI, n = seed 수)\n",
         "| 설정 | n | 평균 대기 | P95 | 60분 초과분 평균 | 목적함수(λ=2) |", "|---|---|---|---|---|---|"]
for group in (LAM, L0, TAU):
    for p, *_ in group:
        if p in per_seed.index.get_level_values(0):
            c = [ci(p, k) for k in ("mean_wait", "p95_wait", "excess_over_60", "objective_l2")]
            lines.append(f"| {p} | {c[0][2]} | " + " | ".join(f"{m:.2f} ± {h:.2f}" for m, h, _ in c) + " |")
(ROOT / "results" / "hparam.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.2), gridspec_kw=dict(width_ratios=[1.3, 1, 0.9]))
# (a) lambda on the static frontier
ax = axs[0]
static = ["Nearest"] + [f"Static β={b}" for b in (0.05, 0.1, 0.2, 0.3, 0.5)]
sx = [ci(p, "mean_wait")[0] for p in static]
sy = [ci(p, "p95_wait")[0] for p in static]
ax.plot(sx, sy, "-o", color=NEUTRAL, ms=5, lw=1.5, label="고정 규칙 β=0…0.5")
for p, x, y in zip(static, sx, sy):
    ax.annotate("β=" + ("0" if p == "Nearest" else p.split("=")[1]), (x, y), xytext=(-6, 0), ha="right",
                va="center", textcoords="offset points", fontsize=8, color=INK2)
pts = [(p, lam) for p, lam in LAM if p in per_seed.index.get_level_values(0)]
xs = [ci(p, "mean_wait") for p, _ in pts]
ys = [ci(p, "p95_wait") for p, _ in pts]
ax.plot([x[0] for x in xs], [y[0] for y in ys], "-", color=SERIES[0], lw=1, alpha=0.6)
for (p, lam), x, y in zip(pts, xs, ys):
    ax.errorbar(x[0], y[0], xerr=x[1], yerr=y[1], fmt="o", ms=7, color=SERIES[0], mec="white", mew=1.2,
                capsize=3, lw=1.2)
    ax.annotate(f"λ={lam}", (x[0], y[0]), xytext=(8, 6), textcoords="offset points", fontsize=9, color=SERIES[0],
                fontweight="bold")
ax.set(xlabel="평균 대기 (분)", ylabel="P95 대기 (분)", title="(a) 형평성 가중치 λ (Double DQN, τ=60)")
ax.legend(loc="upper right", fontsize=8)


def dots(ax, items, key, title, xlabel):
    items = [(p, lab) for p, lab in items if p in per_seed.index.get_level_values(0)]
    for y, (p, lab) in enumerate(items[::-1]):
        m, h, n = ci(p, key)
        ax.errorbar(m, y, xerr=h, fmt="o", ms=7, color=SERIES[0], mec="white", mew=1.2, capsize=3, lw=1.2)
        ax.annotate(f"{m:.1f}", (m, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                    color=INK2)
    ax.set_yticks(range(len(items)), [f"{lab} (n={ci(p, key)[2]})" for p, lab in items[::-1]], fontsize=8)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.2, x=0.3)


dots(axs[1], L0, "mean_wait", "(b) λ=0 설정 변형", "평균 대기 (분)")
ref = ci("Static β=0.1", "mean_wait")[0]
axs[1].axvline(ref, color=NEUTRAL, ls="--", lw=1)
axs[1].annotate("최적 고정 β=0.1", (ref, axs[1].get_ylim()[1]), fontsize=7, color=INK2, ha="left", va="top")
dots(axs[2], TAU, "p95_wait", "(c) 장시간 대기 기준 τ (λ=2)", "P95 대기 (분)")
fig.suptitle("하이퍼파라미터 민감도 — 시뮬레이션, 테스트 61일, 점=seed 평균, 막대=95% CI", fontsize=11)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "hparam.png")
