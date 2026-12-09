"""Check dong-name matching and calibrate travel time vs centroid distance.

Writes results/geo_check.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import ROOT, load_trips
from atrl.geo import locate

out = []
p = out.append
df = load_trips()
o = locate(df.o_gu, df.o_dong)
d = locate(df.d_gu, df.d_dong)
p("# 행정동 매칭 및 이동시간 보정\n")
for name, x in (("출발지", o), ("목적지", d)):
    vc = x.level.value_counts(normalize=True).mul(100).round(2)
    p(f"- {name} 매칭 수준(건수 비율 %): {vc.to_dict()}")
um = pd.concat([df.loc[o.level != "dong", ["o_gu", "o_dong"]].set_axis(["gu", "dong"], axis=1),
                df.loc[d.level != "dong", ["d_gu", "d_dong"]].set_axis(["gu", "dong"], axis=1)])
p("\n## 동 단위 미매칭 상위 40 (건수)\n```\n" + um.value_counts().head(40).to_string() + "\n```\n")

done = df.t_pickup.notna() & df.t_dropoff.notna()
c = df[done].copy()
c["dist_c"] = np.hypot(o.x[done] - d.x[done], o.y[done] - d.y[done])
c["ride"] = (c.t_dropoff - c.t_pickup).dt.total_seconds() / 60
c["route_km"] = c.distance_m / 1000
ok = (o.level[done] == "dong") & (d.level[done] == "dong") & (c.route_km > 0) & c.ride.between(1, 240)
c = c[ok]
p(f"- 보정용 완료건(양끝 동 매칭, 거리>0, 1~240분): {len(c):,}")
p(f"- 실제 경로거리/중심점 직선거리 비 (중앙값, 직선>1km): {(c.route_km / c.dist_c)[c.dist_c > 1].median():.2f}")
c["hour"] = c.t_pickup.dt.hour
c["bin"] = pd.cut(c.dist_c, [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 60])
p("\n## 운행시간(분) 중앙값: 직선거리 구간 × 시간대\n```")
piv = c.pivot_table(index="bin", columns=pd.cut(c.hour, [-1, 6, 9, 16, 19, 23]), values="ride", aggfunc="median", observed=True)
p(piv.round(1).to_string() + "\n```\n")
# Simple model: ride = a_h + b_h * dist_c, robust via median regression on bins
p("## 시간대별 선형 보정 ride ≈ a + b·dist (분, km) — 최소제곱, 1~30km")
fit = []
for h, g in c[c.dist_c.between(0.3, 30)].groupby("hour"):
    b, a = np.polyfit(g.dist_c, g.ride, 1)
    res = g.ride - (a + b * g.dist_c)
    fit.append(dict(hour=h, a=a, b=b, n=len(g), mae=res.abs().mean(), med_abs=res.abs().median()))
fit = pd.DataFrame(fit)
p("```\n" + fit.round(2).to_string(index=False) + "\n```")
(ROOT / "results" / "geo_check.md").write_text("\n".join(out), encoding="utf-8")
