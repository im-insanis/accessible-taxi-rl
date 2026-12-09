"""Step 5: calibrate effective fleet ratio alpha on training days, validate on validation days.

The real dispatch rule is unknown. Nearest is used as the reference policy because
its simulated approach times match the observed assign->pickup times.
alpha is chosen on (every 2nd) training day to match the real mean wait, then the
simulator is checked on the validation months (Sep-Oct), never on test months.
Writes results/sim_validation.md, results/sim_validation.csv, figures/sim_validation.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atrl.data import PROCESSED, ROOT
from atrl.policies import HEURISTICS, run_episode
from atrl.sim import DispatchEnv, TravelModel, load_days

split = json.loads((PROCESSED / "split.json").read_text())
days = load_days(set(split["train"]) | set(split["val"]))
tm = TravelModel()
calib_days = split["train"][::2]
out = []
p = out.append

# ---- 1. calibrate alpha --------------------------------------------------
rows = []
for alpha in (0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 1.00):
    for ds in calib_days:
        env = DispatchEnv(days[ds], tm, alpha=alpha, seed=0)
        m, _ = run_episode(env, HEURISTICS["Nearest"])
        rows.append(dict(alpha=alpha, date=ds, sim=m["mean_wait"], real=float(np.mean(days[ds].real_wait))))
cal = pd.DataFrame(rows)
summ = cal.groupby("alpha").apply(lambda g: pd.Series({
    "sim_mean": g.sim.mean(), "real_mean": g.real.mean(),
    "bias": (g.sim - g.real).mean(), "daily_mae": (g.sim - g.real).abs().mean(),
    "daily_median_ae": (g.sim - g.real).abs().median(), "daily_corr": g.sim.corr(g.real)}),
    include_groups=False)
alpha_star = float(summ.daily_median_ae.idxmin())
p("# 시뮬레이션 보정 및 검증\n")
p(f"## 1. 실효 차량 비율 α 보정 (학습기간 {len(calib_days)}일, Nearest)\n")
p("```\n" + summ.round(3).to_string() + "\n```\n")
p(f"선택된 α* = {alpha_star} (일별 절대오차 중앙값 최소)\n")

# ---- 2. validate on validation months -------------------------------------
recs, hourly = [], []
for ds in split["val"]:
    day = days[ds]
    env = DispatchEnv(day, tm, alpha=alpha_star, seed=0)
    m, _ = run_episode(env, HEURISTICS["Nearest"])
    w_sim = env.waits()
    recs.append(dict(date=ds, n=day.n, sim_mean=m["mean_wait"], real_mean=day.real_wait.mean(),
                     sim_p90=np.percentile(w_sim, 90), real_p90=np.percentile(day.real_wait, 90),
                     sim_over60=(w_sim > 60).mean(), real_over60=(day.real_wait > 60).mean(),
                     sim_app=np.nanmedian(env.approach)))
    hr = (day.act // 60).astype(int).clip(0, 23)
    hourly.append(pd.DataFrame({"hour": hr, "sim": w_sim, "real": day.real_wait}))
val = pd.DataFrame(recs)
hourly = pd.concat(hourly).groupby("hour").mean()

req = pd.read_pickle(PROCESSED / "requests.pkl")
real_app = req.loc[req.date.dt.strftime("%Y-%m-%d").isin(split["val"]), "real_approach"].dropna()

p(f"## 2. 검증기간 (9~10월, {len(val)}일, α*={alpha_star})\n")
p("| 지표 | 시뮬레이션 | 실제 데이터 |\n|---|---|---|")
p(f"| 평균 대기(분) | {val.sim_mean.mean():.1f} | {val.real_mean.mean():.1f} |")
p(f"| P90 대기(분, 일평균) | {val.sim_p90.mean():.1f} | {val.real_p90.mean():.1f} |")
p(f"| 60분 초과 비율 | {val.sim_over60.mean()*100:.1f}% | {val.real_over60.mean()*100:.1f}% |")
p(f"| 빈차 접근시간 중앙값(분) | {val.sim_app.mean():.1f} | {real_app.median():.1f} (배차→승차) |")
p(f"\n- 일별 평균대기 상관: {val.sim_mean.corr(val.real_mean):.3f}, 일별 MAE {(val.sim_mean-val.real_mean).abs().mean():.1f}분")
p(f"- 시간대별 평균대기 상관: {hourly.sim.corr(hourly.real):.3f}, MAE {(hourly.sim-hourly.real).abs().mean():.1f}분\n")
p("### 시간대별 평균 대기 (분)\n```\n" + hourly.round(1).T.to_string() + "\n```\n")

# other policies at alpha* for reference
p("## 3. α*에서 베이스라인 비교 (검증기간, 참고용)\n")
ref = []
for name, pol in HEURISTICS.items():
    for ds in split["val"]:
        m, _ = run_episode(DispatchEnv(days[ds], tm, alpha=alpha_star, seed=0), pol)
        ref.append(dict(policy=name, **m))
ref = pd.DataFrame(ref)
p("```\n" + ref.groupby("policy")[["mean_wait", "p95_wait", "share_over_60", "mean_approach", "gu_worst_mean"]]
  .mean().round(3).to_string() + "\n```\n")

(ROOT / "results" / "sim_validation.md").write_text("\n".join(out), encoding="utf-8")
cal.to_csv(ROOT / "results" / "sim_calibration.csv", index=False)
val.to_csv(ROOT / "results" / "sim_validation.csv", index=False)
json.dump({"alpha": alpha_star}, open(PROCESSED / "calibration.json", "w"))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
s = summ.reset_index()
ax[0].plot(s.alpha, s.sim_mean, "o-", label="simulated (Nearest)")
ax[0].axhline(s.real_mean.iloc[0], color="k", ls="--", label="real data")
ax[0].axvline(alpha_star, color="gray", ls=":")
ax[0].set(xlabel="effective fleet ratio α", ylabel="mean wait (min)", title="Calibration (train days)")
ax[0].legend()
ax[1].scatter(val.real_mean, val.sim_mean, s=14)
lim = [min(val.real_mean.min(), val.sim_mean.min()) - 2, max(val.real_mean.max(), val.sim_mean.max()) + 2]
ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set(xlabel="real daily mean wait (min)", ylabel="simulated (min)", title="Validation days (Sep–Oct)")
ax[2].plot(hourly.index, hourly.real, "k-o", ms=3, label="real data")
ax[2].plot(hourly.index, hourly.sim, "-o", ms=3, label="simulated")
ax[2].set(xlabel="hour of activation", ylabel="mean wait (min)", title="Hourly profile (validation)")
ax[2].legend()
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "sim_validation.png", dpi=150)
print("alpha*", alpha_star)
