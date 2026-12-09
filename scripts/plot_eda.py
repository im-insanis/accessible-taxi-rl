"""EDA figures from REAL data only (특장차 completed trips, 2025) -> figures/eda_*.png"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import PROCESSED, ROOT, load_hourly
from atrl.plotstyle import INK2, NEUTRAL, SERIES, setup

plt = setup()
FIG = ROOT / "figures"
req = pd.read_pickle(PROCESSED / "requests.pkl")
req["hour"] = req.t_active.dt.hour
imm = req[~req.is_resv]

fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
# (a) demand by hour, weekday vs weekend
wk = req.t_active.dt.day_of_week >= 5
ndays_wd, ndays_we = req[~wk].date.nunique(), req[wk].date.nunique()
h_wd = req[~wk].groupby("hour").size() / ndays_wd
h_we = req[wk].groupby("hour").size() / ndays_we
axs[0].plot(h_wd.index, h_wd.values, "-o", ms=4, color=SERIES[0], label="평일")
axs[0].plot(h_we.index, h_we.values, "-o", ms=4, color=SERIES[1], label="토·일")
axs[0].set(xlabel="시간대 (탑승 가능 시각)", ylabel="일평균 호출 수", title="(a) 시간대별 수요", xticks=range(0, 24, 3))
axs[0].legend()

# (b) mean wait by hour: our reconstruction vs official file
off = load_hourly("wait").groupby("hour").value.mean()
mine = imm.groupby(imm.t_request.dt.hour).real_wait.mean()
axs[1].plot(off.index, off.values, "-o", ms=4, color=NEUTRAL, label="공식 시간대별 대기시간평균")
axs[1].plot(mine.index, mine.values, "-o", ms=4, color=SERIES[0], label="탑승내역 재구성 (즉시호출, 특장차)")
axs[1].set(xlabel="시간대 (접수 시각)", ylabel="평균 대기 (분)", title="(b) 대기시간 정의 검증", xticks=range(0, 24, 3))
axs[1].legend(fontsize=8)

# (c) distribution of waits
w = req.real_wait.clip(0, 240)
axs[2].hist(w, bins=np.arange(0, 241, 5), color=SERIES[0], edgecolor="white", linewidth=0.6)
axs[2].axvline(60, color=INK2, ls="--", lw=1)
share = (req.real_wait > 60).mean()
axs[2].annotate(f"60분 초과 {share*100:.1f}%", (62, axs[2].get_ylim()[1] * 0.85), fontsize=9, color=INK2)
axs[2].set(xlabel="대기시간 (분, 240분에서 절단)", ylabel="운행 수", title="(c) 대기시간 분포")
fig.suptitle("실제 데이터: 2025년 서울 장애인콜택시 특장차 완료 운행 1,167,494건", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "eda_overview.png")

# regional disparity (real)
g = req.groupby("o_gu").real_wait.agg(["mean", "size"])
g = g[g["size"] >= 1000].sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 6.5))
ax.barh(g.index, g["mean"], color=SERIES[0], height=0.7, edgecolor="white", linewidth=1)
for y, v in enumerate(g["mean"]):
    ax.annotate(f"{v:.0f}", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
ax.set(xlabel="평균 대기 (분)", title="실제 데이터: 출발 자치구별 평균 대기 (운행 1,000건 이상)")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "eda_by_gu.png")
print(f"gu range {g['mean'].min():.1f} - {g['mean'].max():.1f}; over60 {share:.3f}; mean {req.real_wait.mean():.1f}")
