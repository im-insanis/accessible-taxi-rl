"""Loading and normalising the raw data.go.kr CSV files."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Korean column -> English name
TRIP_COLS = {
    "접수일시": "t_request",
    "예정일시": "t_scheduled",
    "배차일시": "t_assign",
    "승차일시": "t_pickup",
    "하차일시": "t_dropoff",
    "취소일시": "t_cancel",
    "출발구": "o_gu",
    "출발동": "o_dong",
    "목적구": "d_gu",
    "목적동": "d_dong",
    "이용목적": "purpose",
    "요금": "fare",
    "승차거리": "distance_m",
    "차량구분": "vehicle_type",
    "장애유형": "disability_type",
}
TIME_COLS = ["t_request", "t_scheduled", "t_assign", "t_pickup", "t_dropoff", "t_cancel"]


def load_trips(path: Path = RAW / "trips_2025.csv") -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df = df.rename(columns=TRIP_COLS)
    for c in TIME_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ("fare", "distance_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_hourly(kind: str) -> pd.DataFrame:
    """kind: 'wait' (대기시간평균, minutes) or 'rides' (탑승건수)."""
    f = RAW / f"hourly_{kind}_2025.csv"
    df = pd.read_csv(f, encoding="utf-8-sig")
    df.columns = ["facility", "date", "hour", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["hour"] = pd.to_datetime(df["hour"], format="%H:%M:%S").dt.hour
    return df.drop(columns="facility")
