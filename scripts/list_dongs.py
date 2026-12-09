"""List unique (gu, dong) names used in the trip data -> results/dong_names.txt"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from atrl.data import ROOT, RAW

df = pd.read_csv(RAW / "trips_2025.csv", encoding="utf-8-sig", usecols=["출발구", "출발동", "목적구", "목적동"], dtype=str)
o = df.groupby(["출발구", "출발동"]).size().rename_axis(["gu", "dong"])
d = df.groupby(["목적구", "목적동"]).size().rename_axis(["gu", "dong"])
allp = o.add(d, fill_value=0).sort_values(ascending=False)
lines = [f"unique origin pairs {len(o)}, dest pairs {len(d)}, union {len(allp)}"]
lines += [f"{g}\t{n}\t{int(c)}" for (g, n), c in allp.items()]
(ROOT / "results" / "dong_names.txt").write_text("\n".join(lines), encoding="utf-8")
