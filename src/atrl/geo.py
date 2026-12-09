"""Administrative-dong centroids and name matching.

Source: vuski/admdongkor HangJeongDong_ver20250701.geojson (행정동 경계, 2025-07-01).
Centroids are area-weighted polygon centroids projected to a local km grid.
Names in the trip data (e.g. '성산제2동', '상계6.7동') are normalised to match
the boundary file ('성산2동', '상계6·7동'). Unmatched dongs fall back to the
centroid of their gu / city.
"""
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import ROOT

GEOJSON = ROOT / "data" / "external" / "HangJeongDong_ver20250701.geojson"
LAT0, LON0 = 37.5665, 126.9780  # Seoul City Hall
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(LAT0))


def norm_dong(s: str) -> str:
    s = s.replace("·", ".").replace(",", ".").replace(" ", "")
    s = re.sub(r"제(\d)", r"\1", s)
    return s


def norm_gu(s: str) -> str:
    return s.replace(" ", "")


def _ring_centroid(ring):
    x, y = np.asarray(ring)[:, 0], np.asarray(ring)[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = a.sum() / 2
    if abs(area) < 1e-15:
        return x.mean(), y.mean(), 0.0
    cx = ((x[:-1] + x[1:]) * a).sum() / (6 * area)
    cy = ((y[:-1] + y[1:]) * a).sum() / (6 * area)
    return cx, cy, abs(area)


@lru_cache(maxsize=1)
def dong_table() -> pd.DataFrame:
    """One row per dong in Seoul / Gyeonggi / Incheon with km coordinates."""
    gj = json.loads(GEOJSON.read_text(encoding="utf-8"))
    rows = []
    for f in gj["features"]:
        nm = f["properties"]["adm_nm"]
        parts = nm.split(" ")
        if parts[0] not in ("서울특별시", "경기도", "인천광역시"):
            continue
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        cs = [_ring_centroid(p[0]) for p in polys]
        w = np.array([c[2] for c in cs]) + 1e-18
        lon = np.average([c[0] for c in cs], weights=w)
        lat = np.average([c[1] for c in cs], weights=w)
        rows.append(dict(sido=parts[0], gu=norm_gu("".join(parts[1:-1])), dong=norm_dong(parts[-1]),
                         lon=lon, lat=lat, area=w.sum()))
    t = pd.DataFrame(rows)
    t["x"] = (t.lon - LON0) * KM_PER_DEG_LON
    t["y"] = (t.lat - LAT0) * KM_PER_DEG_LAT
    return t


def locate(gu: pd.Series, dong: pd.Series) -> pd.DataFrame:
    """Return x, y (km) and match level ('dong' | 'gu' | 'none') for each (gu, dong)."""
    t = dong_table()
    by_dong = t.drop_duplicates(["gu", "dong"]).set_index(["gu", "dong"])[["x", "y"]]
    wx, wy = t.x * t.area, t.y * t.area
    sums = pd.DataFrame({"gu": t.gu, "wx": wx, "wy": wy, "a": t.area}).groupby("gu").sum()
    by_gu = pd.DataFrame({"x": sums.wx / sums.a, "y": sums.wy / sums.a})
    key = pd.DataFrame({"gu": gu.fillna("").astype(str).map(norm_gu),
                        "dong": dong.fillna("").astype(str).map(norm_dong)})
    uniq = key.drop_duplicates()
    m = uniq.join(by_dong, on=["gu", "dong"])
    m["level"] = np.where(m.x.notna(), "dong", "none")
    # renamed/split dongs (e.g. 홍제3동, 상일동): average of same-gu dongs sharing the name stem
    stem = lambda s: re.sub(r"[\d.]*(동|가동|본동)$", "", s)
    t_stem = t.assign(stem=t.dong.map(stem)).groupby(["gu", "stem"])[["x", "y"]].mean()
    miss = m.x.isna()
    s = m.loc[miss, ["gu"]].assign(stem=m.loc[miss, "dong"].map(stem)).join(t_stem, on=["gu", "stem"])
    m.loc[miss, ["x", "y"]] = s[["x", "y"]].values
    m.loc[miss & m.x.notna(), "level"] = "dong_stem"
    miss = m.x.isna()
    g = m.loc[miss, ["gu"]].join(by_gu, on="gu")
    m.loc[miss, ["x", "y"]] = g[["x", "y"]].values
    m.loc[miss & m.x.notna(), "level"] = "gu"
    return key.merge(m, on=["gu", "dong"], how="left")[["x", "y", "level"]].set_index(gu.index)
