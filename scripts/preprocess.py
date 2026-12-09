"""Build simulator inputs from the raw trip data.

Outputs (data/processed/, git-ignored except small json):
  requests.pkl      one row per completed wheelchair-van (특장차) trip
  supply.pkl        per day x 30-min slot: max concurrent busy vans (fleet lower bound)
  travel_model.json per-hour linear model  minutes = a_h + b_h * centroid_km
  split.json        train / validation / test dates

Design notes (see README "Assumptions"):
- Scope: 특장차 subsystem only (81% of trips, 24h service). 임차택시 is a separate
  fleet with its own eligibility and daytime-only hours.
- Demand: completed trips only. Cancelled requests have no observed pickup/ride,
  so they are excluded from the main experiments.
- A request becomes active at max(접수일시, 예정일시): reservations are not
  dispatchable before their scheduled time. Wait = pickup - activation, which is
  the definition that best reproduced the official hourly average wait (EDA).
- Ride duration (pickup -> dropoff) is taken from the data, not simulated.
- Travel model is fitted on training months only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from atrl.data import PROCESSED, load_trips
from atrl.geo import locate

PROCESSED.mkdir(parents=True, exist_ok=True)
SLOT = "30min"

df = load_trips()
van = df[df.vehicle_type == "특장차"]
done = van[van.t_pickup.notna() & van.t_dropoff.notna()].copy()
log = [f"특장차 rows {len(van):,}, completed {len(done):,}"]

o = locate(done.o_gu, done.o_dong)
d = locate(done.d_gu, done.d_dong)
done["ox"], done["oy"], done["o_level"] = o.x, o.y, o.level
done["dx"], done["dy"] = d.x, d.y
done["t_active"] = done[["t_request", "t_scheduled"]].max(axis=1)
done["is_resv"] = (done.t_scheduled - done.t_request).dt.total_seconds() > 60
done["ride_min"] = (done.t_dropoff - done.t_pickup).dt.total_seconds() / 60
done["real_wait"] = (done.t_pickup - done.t_active).dt.total_seconds() / 60
done["real_approach"] = (done.t_pickup - done.t_assign).dt.total_seconds() / 60
done["date"] = done.t_active.dt.normalize()

ok = (done.ox.notna() & done.dx.notna() & done.ride_min.between(1, 360)
      & done.date.between("2025-01-01", "2025-12-31"))
log.append(f"dropped (no location / ride outside 1-360 min / outside 2025): {(~ok).sum():,}")
done = done[ok]

dates = pd.Series(sorted(done.date.unique()))
split = {
    "train": [str(x.date()) for x in dates if x.month <= 8],
    "val": [str(x.date()) for x in dates if x.month in (9, 10)],
    "test": [str(x.date()) for x in dates if x.month >= 11],
}
log.append({k: len(v) for k, v in split.items()})

# ---- travel model on training months ---------------------------------------
tr = done[done.t_active.dt.month <= 8]
tr = tr[(tr.o_level == "dong") & tr.ride_min.between(1, 240)]
dist = np.hypot(tr.ox - tr.dx, tr.oy - tr.dy)
model = {}
for h in range(24):
    m = (tr.t_pickup.dt.hour == h) & dist.between(0.3, 30)
    b, a = np.polyfit(dist[m], tr.ride_min[m], 1)
    model[h] = {"a": round(float(a), 4), "b": round(float(b), 4), "n": int(m.sum())}
(PROCESSED / "travel_model.json").write_text(json.dumps(model, indent=1))

# ---- supply: concurrent busy vans [assign, dropoff] of completed trips ------
iv = done[["t_assign", "t_dropoff"]].dropna()
iv = iv[iv.t_dropoff >= iv.t_assign]
ev = pd.concat([pd.Series(1, index=iv.t_assign.values), pd.Series(-1, index=iv.t_dropoff.values)]).sort_index()
conc = ev.groupby(level=0).sum().cumsum()
grid = conc.resample("1min").last().ffill()
supply = grid.resample(SLOT).max()["2025-01-01":"2025-12-31 23:59"].astype(int).rename("busy_max")
supply.to_pickle(PROCESSED / "supply.pkl")

keep = ["date", "t_active", "t_request", "is_resv", "ox", "oy", "dx", "dy", "o_gu", "d_gu",
        "ride_min", "real_wait", "real_approach"]
done[keep].sort_values("t_active").reset_index(drop=True).to_pickle(PROCESSED / "requests.pkl")
(PROCESSED / "split.json").write_text(json.dumps(split))
log.append(f"saved requests {len(done):,}; supply slots {len(supply):,}")
print("\n".join(map(str, log)))
