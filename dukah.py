"""20.12: Dukascopy — годинні свічки помісячними файлами (швидко, ~85 запитів на 7 років). Режим dukah:probe."""
import json
import lzma
import struct
import time

import numpy as np
import pandas as pd
import requests

S = requests.Session()
CAND = ["XAGUSD", "XPTUSD", "XPDUSD", "LIGHTCMDUSD", "BRENTCMDUSD", "GASCMDUSD", "COPPERCMDUSD", "USSC2000IDXUSD", "JPNIDXJPY",
        "USA30IDXUSD", "AAPLUSUSD", "NVDAUSUSD", "TSLAUSUSD", "AMDUSUSD", "GOOGLUSUSD", "MSFTUSUSD", "AMZNUSUSD", "METAUSUSD",
        "COINUSUSD", "MSTRUSUSD", "XAUUSD", "USATECHIDXUSD", "SOYBEANCMDUSX", "COCOACMDUSD", "SUGARCMDUSD", "COFFEECMDUSX",
        "CHIIDXUSD", "HKGIDXHKD", "GBRIDXGBP", "EUSIDXEUR"]


def _month(sym, y, m):
    url = f"https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m - 1:02d}/BID_candles_hour_1.bi5"
    wait = 2.0
    for _ in range(10):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 404:
                return None, 404
            if r.status_code == 200:
                if not r.content:
                    return None, 200
                raw = lzma.decompress(r.content)
                n = len(raw) // 24
                return np.array(struct.unpack(">" + "iiiiif" * n, raw[:n * 24]), dtype=float).reshape(n, 6), 200
            if r.status_code == 429:
                time.sleep(wait); wait = min(wait * 2, 60); continue
            return None, r.status_code
        except Exception:
            time.sleep(wait)
    return None, -1


def load_h1(sym, point, frm="2019-10", to=None):
    to = to or pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    parts = []
    for p in pd.period_range(frm, to, freq="M"):
        a, st = _month(sym, p.year, p.month)
        if a is None or not len(a):
            continue
        a = a[a[:, 5] > 0]
        t0 = pd.Timestamp(year=p.year, month=p.month, day=1, tz="UTC")
        idx = t0 + pd.to_timedelta(a[:, 0], unit="s")
        parts.append(pd.DataFrame({"open": a[:, 1] * point, "close": a[:, 2] * point, "low": a[:, 3] * point,
                                   "high": a[:, 4] * point, "volume": a[:, 5]}, index=idx))
    if not parts:
        return None
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated()]


def run(arg=""):
    for sym in CAND:
        out = {"sym": sym}
        for y, m in ((2019, 11), (2026, 11)):
            a, st = _month(sym, y, m)
            out[f"{y}"] = [st, 0 if a is None else len(a), None if a is None or not len(a) else float(a[len(a) // 2, 2])]
        print("PR", json.dumps(out), flush=True)
