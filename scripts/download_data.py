"""Download the official Seoul accessible-taxi datasets from data.go.kr.

Follows the same request sequence as the portal's own download button:
  1. POST /tcs/dss/selectFileDataDownload.do  -> atchFileId, fileDetailSn
  2. POST /cmm/cmm/check-limit.json            -> rate-limit check
  3. GET  /cmm/cmm/fileDownload.do             -> CSV bytes
If the portal asks for a CAPTCHA, the script stops and asks for a manual download.

Raw files go to data/raw/ (git-ignored; do not publish raw trip records).
Usage: python scripts/download_data.py
"""
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

BASE = "https://www.data.go.kr"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    # key: (publicDataPk, publicDataDetailPk, description)
    "trips_2025": ("15115859", "uddi:b62eae21-671e-4d40-9a87-cd6e65ad72f4",
                   "장애인콜택시 탑승내역 (2025)"),
    "hourly_wait_2025": ("15147613", "uddi:286038fc-d486-4532-aab5-cda9d4563bc1",
                         "장애인콜택시 시간대별 대기시간 (2025)"),
    "hourly_rides_2025": ("15147614", "uddi:43b2d688-26a7-4165-9bf4-a43fbeddfadb",
                          "장애인콜택시 시간대별 탑승건수 (2025)"),
}


def fetch(session: requests.Session, key: str, pk: str, detail_pk: str) -> Path | None:
    referer = f"{BASE}/data/{pk}/fileData.do"
    session.get(referer, timeout=60)
    r = session.post(f"{BASE}/tcs/dss/selectFileDataDownload.do", timeout=60,
                     headers={"Referer": referer, "X-Requested-With": "XMLHttpRequest"},
                     data={"publicDataDetailPk": detail_pk, "publicDataPk": pk,
                           "atchFileId": "", "fileDetailSn": "1", "publicDataTyCode": "PR0051"})
    r.raise_for_status()
    info = json.loads(r.text)
    if not info.get("status"):
        print(f"[{key}] portal refused: {info.get('error')}")
        return None
    atch, sn = info["atchFileId"], info["fileDetailSn"]
    name = info["dataSetFileDetailInfo"].get("dataNm") or key

    lim = session.post(f"{BASE}/cmm/cmm/check-limit.json", timeout=60,
                       headers={"Referer": referer, "X-Requested-With": "XMLHttpRequest"},
                       data={"atchFileId": atch, "fileDetailSn": sn})
    if lim.status_code == 403 or lim.json().get("needCaptcha"):
        print(f"[{key}] CAPTCHA required -> download manually from {referer} into {RAW}")
        return None

    url = f"{BASE}/cmm/cmm/fileDownload.do?atchFileId={atch}&fileDetailSn={sn}&dataNm={quote(name)}"
    out = RAW / f"{key}.csv"
    with session.get(url, headers={"Referer": referer}, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(out, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    print(f"[{key}] {name} -> {out} ({out.stat().st_size/1e6:.1f} MB)")
    return out


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (research data download script)"
    ok = 0
    for key, (pk, dpk, desc) in DATASETS.items():
        print(f"== {desc}")
        try:
            ok += fetch(s, key, pk, dpk) is not None
        except Exception as e:  # report and continue with the next dataset
            print(f"[{key}] failed: {e}")
        time.sleep(2)
    return 0 if ok == len(DATASETS) else 1


if __name__ == "__main__":
    sys.exit(main())
