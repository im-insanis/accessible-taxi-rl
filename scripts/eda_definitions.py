"""Step 2b: pin down the official wait definition and estimate fleet size.

Fleet size is not in the trip data (no vehicle ID). A lower bound on vehicles
in service at time t is the number of trips whose vehicle is committed at t:
  completed trips: [t_assign, t_dropoff]
  cancelled after assignment: [t_assign, t_cancel]
Writes results/eda_definitions.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import ROOT, load_hourly, load_trips

out = []
p = out.append
df = load_trips()
hw = load_hourly("wait").set_index(["date", "hour"]).value.rename("official")
hr = load_hourly("rides").set_index(["date", "hour"]).value.rename("official")

lead = (df.t_scheduled - df.t_request).dt.total_seconds() / 60
done = df.t_pickup.notna() & df.t_dropoff.notna()


def compare(sub, wait, label):
    g = pd.DataFrame({"date": sub.t_request.dt.normalize(), "hour": sub.t_request.dt.hour, "w": wait})
    mine = g.groupby(["date", "hour"]).w.mean().rename("mine")
    m = hw.to_frame().join(mine, how="inner").dropna()
    d = m.official - m.mine
    return dict(variant=label, n=len(sub), corr=round(m.corr().iloc[0, 1], 4), mae=round(d.abs().mean(), 3),
                bias=round(d.mean(), 3), exact_round=round((m.official == m.mine.round()).mean() * 100, 1),
                within1=round((d.abs() <= 1).mean() * 100, 1))


rows = []
for th in (0, 1, 5, 30):
    imm = done & (lead <= th)
    s = df[imm]
    w = (s.t_pickup - s[["t_request", "t_scheduled"]].max(axis=1)).dt.total_seconds() / 60
    rows.append(compare(s, w, f"즉시(lead<={th}) pickup-max(req,sched)"))
    w2 = (s.t_pickup - s.t_request).dt.total_seconds() / 60
    rows.append(compare(s, w2, f"즉시(lead<={th}) pickup-request"))
    rows.append(compare(s, np.floor(w), f"즉시(lead<={th}) floor(pickup-max)"))
    for vt in s.vehicle_type.unique():
        sv = s[s.vehicle_type == vt]
        wv = (sv.t_pickup - sv[["t_request", "t_scheduled"]].max(axis=1)).dt.total_seconds() / 60
        rows.append(compare(sv, wv, f"즉시(lead<={th}) {vt}만"))
# all completed, wait measured from scheduled time
s = df[done]
w = (s.t_pickup - s[["t_request", "t_scheduled"]].max(axis=1)).dt.total_seconds() / 60
rows.append(compare(s, w.clip(lower=0), "전체 pickup-max(req,sched) clip0"))
res = pd.DataFrame(rows).sort_values("mae")
p("# 정의 검증 및 차량 규모 추정\n\n## 공식 대기시간평균 재현 변형 비교 (접수시각 date×hour)")
p("```\n" + res.to_string(index=False) + "\n```\n")

# purpose labels containing '예약' vs lead
p("## 이용목적 '예약*' 라벨과 lead 관계")
is_resv_label = df.purpose.str.contains("예약")
p("```\n" + pd.crosstab(is_resv_label, lead > 1, margins=True).to_string() + "\n```\n")

# ride count reconciliation
p("## 탑승건수 재현 (접수시각 기준)")
for label, mask in (("완료", done), ("승차일시 있음", df.t_pickup.notna()), ("배차일시 있음", df.t_assign.notna())):
    s = df[mask]
    cnt = s.groupby([s.t_request.dt.normalize().rename("date"), s.t_request.dt.hour.rename("hour")]).size().rename("mine")
    m = hr.to_frame().join(cnt, how="left").fillna(0)
    p(f"- {label}: 총합 {m.mine.sum():,.0f} / 공식 {m.official.sum():,.0f}, 정확일치 {(m.official == m.mine).mean()*100:.1f}%, |차|<=2 {((m.official-m.mine).abs()<=2).mean()*100:.1f}%")
p("")

# ---- fleet lower bound via concurrency -----------------------------------
p("## 동시 운행 차량 수 하한 (차량구분별, 5분 해상도)")
end = df.t_dropoff.where(done, df.t_cancel.where(df.t_cancel.notna() & df.t_assign.notna()))
iv = pd.DataFrame({"s": df.t_assign, "e": end, "vt": df.vehicle_type}).dropna()
iv = iv[iv.e >= iv.s]
summ = []
for vt, g in iv.groupby("vt"):
    ev = pd.concat([pd.Series(1, index=g.s.values), pd.Series(-1, index=g.e.values)]).sort_index()
    conc = ev.cumsum()
    grid = conc.resample("5min").max().ffill()
    grid = grid["2025-01-01":"2025-12-31"]
    daily_peak = grid.resample("D").max()
    by_hour = grid.groupby(grid.index.hour).mean()
    summ.append((vt, daily_peak, by_hour))
    p(f"### {vt}\n- 일별 최대 동시운행: 평균 {daily_peak.mean():.0f}, 중앙값 {daily_peak.median():.0f}, 최소 {daily_peak.min():.0f}, 최대 {daily_peak.max():.0f}")
    dow = daily_peak.groupby(daily_peak.index.dayofweek).mean().round(0)
    p(f"- 요일별(월=0) 평균 일최대: {dow.to_dict()}")
    p("- 시간대별 평균 동시운행: " + ", ".join(f"{h}시 {v:.0f}" for h, v in by_hour.items()) + "\n")

# demand by vehicle type and hour, served share
p("## 차량구분 × 장애유형 상위 (완료건, 행 비율 %)")
ct = pd.crosstab(df[done].disability_type, df[done].vehicle_type, normalize="index").mul(100).round(1)
top = df[done].disability_type.value_counts().index[:10]
p("```\n" + ct.loc[top].to_string() + "\n```\n")

# daily request volume
d = df[df.t_request >= "2025-01-01"].groupby(df.t_request.dt.normalize()).size()
p(f"## 일별 접수 건수: 평균 {d.mean():.0f}, 최소 {d.min()} ({d.idxmin().date()}), 최대 {d.max()} ({d.idxmax().date()})")
dw = d.groupby(d.index.dayofweek).mean().round(0)
p(f"- 요일별 평균: {dw.to_dict()}")
canc = df.t_cancel.notna()
p(f"- 취소율: 배차전 취소 {(canc & df.t_assign.isna()).mean()*100:.1f}%, 배차후 취소 {(canc & df.t_assign.notna()).mean()*100:.1f}%")
w_unassigned = ((df.t_cancel - df.t_request).dt.total_seconds() / 60)[canc & df.t_assign.isna()]
p(f"- 배차 전 취소까지 걸린 시간(분): 중앙값 {w_unassigned.median():.1f}, 75% {w_unassigned.quantile(.75):.1f}, 90% {w_unassigned.quantile(.9):.1f}")

(ROOT / "results" / "eda_definitions.md").write_text("\n".join(out), encoding="utf-8")
print("written results/eda_definitions.md")
