"""Step 2: structure, missing values, and wait-time definition check.

Writes results/eda_structure.md (aggregates only, no individual records).
Usage: python scripts/eda_structure.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import ROOT, load_hourly, load_trips

out = []
p = out.append


def table(s, n=30):
    p("```\n" + s.head(n).to_string() + "\n```\n")


df = load_trips()
n = len(df)
p(f"# 탑승내역 구조 분석\n\n- 행 수: {n:,}\n- 기간(접수일시): {df.t_request.min()} ~ {df.t_request.max()}\n")

p("## 결측 비율 (%)")
table((df.isna().mean() * 100).round(2))

completed = df.t_pickup.notna() & df.t_dropoff.notna()
cancelled = df.t_cancel.notna()
p("## 상태 분류")
p(f"- 승차+하차 있음(완료): {completed.sum():,} ({completed.mean()*100:.1f}%)")
p(f"- 취소일시 있음: {cancelled.sum():,} ({cancelled.mean()*100:.1f}%)")
p(f"- 완료 & 취소 동시: {(completed & cancelled).sum():,}")
p(f"- 완료도 취소도 아님: {(~completed & ~cancelled).sum():,}")
p(f"- 취소 중 배차 이후 취소: {(cancelled & df.t_assign.notna()).sum():,}\n")

lead = (df.t_scheduled - df.t_request).dt.total_seconds() / 60
p("## 예정일시 - 접수일시 (분) → 즉시/예약 구분 근거")
table(lead.describe(percentiles=[.1, .25, .5, .75, .9, .95, .99]))
for th in (1, 5, 30, 60):
    p(f"- lead > {th}분: {(lead > th).mean()*100:.1f}%")
p("")

for col in ("vehicle_type", "disability_type", "purpose"):
    p(f"## {col} 분포")
    table(df[col].value_counts(dropna=False))
p("## 출발구 분포")
table(df.o_gu.value_counts(dropna=False), 40)

c = df[completed].copy()
mins = lambda a, b: (c[a] - c[b]).dt.total_seconds() / 60
c["w_assign"] = mins("t_assign", "t_request")
c["w_pickup"] = mins("t_pickup", "t_request")
c["w_pickup_sched"] = (c.t_pickup - c[["t_request", "t_scheduled"]].max(axis=1)).dt.total_seconds() / 60
c["approach"] = mins("t_pickup", "t_assign")
c["ride"] = mins("t_dropoff", "t_pickup")
c["immediate"] = lead[completed] <= 1
p("## 완료 건 시간 간격 (분)")
table(c[["w_assign", "w_pickup", "w_pickup_sched", "approach", "ride"]]
      .describe(percentiles=[.01, .05, .25, .5, .75, .9, .95, .99]).T.round(1))
p("## 이상치")
for k in ("w_assign", "approach", "ride"):
    p(f"- {k} < 0: {(c[k] < 0).sum():,}")
p(f"- 승차거리 0 이하(완료건): {(c.distance_m <= 0).sum():,}")
spd = c.distance_m / 1000 / (c.ride / 60)
p(f"- 운행 평균속도 km/h 중앙값: {spd[(c.ride > 1)].median():.1f}\n")

# ---- official hourly wait definition check -------------------------------
hw = load_hourly("wait")
hr = load_hourly("rides")
p("## 공식 시간대별 데이터 요약")
p(f"- 대기시간: {len(hw):,}행, {hw.date.min().date()}~{hw.date.max().date()}, 평균 {hw.value.mean():.1f}")
p(f"- 탑승건수: {len(hr):,}행, 일평균 {hr.groupby('date').value.sum().mean():.0f}건\n")

cands = {}
for key, tcol in (("접수시각 기준", "t_request"), ("승차시각 기준", "t_pickup"), ("배차시각 기준", "t_assign")):
    g = c.assign(date=c[tcol].dt.normalize(), hour=c[tcol].dt.hour)
    cnt = g.groupby(["date", "hour"]).size().rename("mine")
    m = hr.set_index(["date", "hour"]).value.rename("official").to_frame().join(cnt, how="left").fillna(0)
    cands[key] = m
    p(f"- 탑승건수 일치도[{key}]: 상관 {m.corr().iloc[0,1]:.4f}, "
      f"총합 공식 {m.official.sum():,.0f} vs 산출 {m.mine.sum():,.0f}, 정확일치 {(m.official==m.mine).mean()*100:.1f}%")
p("")

p("## 공식 '대기시간평균' 정의 역산 (date×hour 셀 단위)")
rows = []
for wname in ("w_assign", "w_pickup", "w_pickup_sched"):
    for subset_name, sub in (("전체", c), ("즉시호출", c[c.immediate]), ("예약", c[~c.immediate])):
        for key, tcol in (("접수시각", "t_request"), ("승차시각", "t_pickup"), ("배차시각", "t_assign")):
            g = sub.assign(date=sub[tcol].dt.normalize(), hour=sub[tcol].dt.hour)
            mine = g.groupby(["date", "hour"])[wname].mean().rename("mine")
            m = hw.set_index(["date", "hour"]).value.rename("official").to_frame().join(mine, how="inner").dropna()
            rows.append(dict(wait=wname, subset=subset_name, groupby=key,
                             corr=m.corr().iloc[0, 1], mae=(m.official - m.mine).abs().mean(),
                             exact_round=(m.official == m.mine.round()).mean() * 100,
                             exact_floor=(m.official == np.floor(m.mine)).mean() * 100))
res = pd.DataFrame(rows).sort_values("mae")
table(res.round(3), 30)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "eda_structure.md").write_text("\n".join(out), encoding="utf-8")
print("written results/eda_structure.md")
