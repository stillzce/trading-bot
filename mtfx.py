"""Бектест MTF v2 на не-крипті: золото, індекси, валюти. Хвилинки з Dukascopy (безкоштовний архів).
Режим: mtfx:SYM:YEAR, SYM — назва в Dukascopy (XAUUSD, EURUSD, GBPUSD, USA500IDXUSD, USATECHIDXUSD).
Витрати (спред + комісія) задаються на інструмент у частках ціни за вхід+вихід."""
import lzma
import time
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import mtfv2

COST = {"EURUSD": 0.0001, "GBPUSD": 0.00015, "XAUUSD": 0.0003, "USA500IDXUSD": 0.0002, "USATECHIDXUSD": 0.0002}
POINT = {"AUDUSD": 1e-5, "NZDUSD": 1e-5, "EURUSD": 1e-5, "GBPUSD": 1e-5, "XAUUSD": 1e-3, "USA500IDXUSD": 1e-3, "USATECHIDXUSD": 1e-3,
         "USDJPY": 1e-3, "DEUIDXEUR": 1e-3, "JPNIDXJPY": 1e-3, "LIGHTCMDUSD": 1e-3}
S = requests.Session()


def _day(sym, d):
    """Один день хвилинок. Dukascopy обмежує частоту (429) — чекаємо і повторюємо."""
    url = f"https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5"
    wait = 2.0
    for _ in range(12):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                if not r.content:
                    return None
                raw = lzma.decompress(r.content)
                n = len(raw) // 24
                arr = np.array(struct.unpack(">" + "iiiiif" * n, raw[:n * 24]), dtype=float).reshape(n, 6)
                return d, arr
            if r.status_code == 429:
                time.sleep(wait)
                wait = min(wait * 2, 60)
                continue
        except Exception:
            time.sleep(wait)
    print("DUKA-MISS", url, flush=True)
    return None


def load(sym, frm, to, now):
    import os
    cf = f"duka_cache/{sym}.pkl"
    if os.path.exists(cf):
        cached = pd.read_pickle(cf)
        last = cached.index[-1].normalize() - pd.Timedelta(days=1)
        if cached.index[0] <= frm + pd.Timedelta(days=4) and last >= min(to, now).normalize() - pd.Timedelta(days=1):
            print("DUKA кеш", sym, len(cached), flush=True)
            return cached[(cached.index >= frm) & (cached.index < to)], None, None
        if cached.index[0] <= frm + pd.Timedelta(days=4):
            new, _, _ = _load_net(sym, last, to, now)
            full = pd.concat([cached[cached.index < last], new])
            full = full[~full.index.duplicated()].sort_index()
            full.to_pickle(cf)
            return full[(full.index >= frm) & (full.index < to)], None, None
    m1, _, _ = _load_net(sym, frm, to, now)
    os.makedirs("duka_cache", exist_ok=True)
    m1.to_pickle(cf)
    return m1, None, None


def _load_net(sym, frm, to, now):
    days = pd.date_range(frm.normalize(), min(to, now).normalize(), freq="D")
    days = [d for d in days if d.weekday() != 5]  # субота — ринок закритий
    with ThreadPoolExecutor(3) as ex:
        res = [x for x in ex.map(lambda d: _day(sym, d), days) if x]
    p = POINT.get(sym, 1e-5)
    parts = []
    for d, a in res:
        a = a[a[:, 5] > 0]  # хвилини без торгів (вихідні, ніч) — викидаємо
        if not len(a):
            continue
        idx = d + pd.to_timedelta(a[:, 0], unit="s")
        parts.append(pd.DataFrame({"open": a[:, 1] * p, "close": a[:, 2] * p, "low": a[:, 3] * p,
                                   "high": a[:, 4] * p, "volume": a[:, 5]}, index=idx))
    if not parts:
        d = days[len(days) // 2]
        url = f"https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5"
        try:
            r = S.get(url, timeout=30)
            print("DUKA-DEBUG", url, r.status_code, len(r.content), r.content[:40], flush=True)
            raw = lzma.decompress(r.content)
            print("DUKA-DEBUG raw", len(raw), raw[:48], flush=True)
        except Exception as e:
            print("DUKA-DEBUG помилка", repr(e), flush=True)
        raise SystemExit("немає даних")
    m1 = pd.concat(parts).sort_index()
    m1 = m1[~m1.index.duplicated()]
    m1.index = m1.index.tz_convert("UTC") if m1.index.tz else m1.index.tz_localize("UTC")
    print("DUKA", sym, len(res), "днів", len(m1), "хвилин", m1.index[0], m1.index[-1], flush=True)
    return m1, None, None


def run(arg):
    """mtfx:SYM — качає всю історію один раз (2019-12 … зараз) і ганяє рушій по роках 2020…2026."""
    sym = arg.split(":")[0]
    years = [int(arg.split(":")[1])] if ":" in arg and arg.split(":")[1].isdigit() else list(range(2020, 2027))
    now = pd.Timestamp.now(tz="UTC")
    full, _, _ = load(sym, pd.Timestamp(f"{years[0] - 1}-12-01", tz="UTC"), pd.Timestamp(f"{years[-1] + 1}-02-01", tz="UTC"), now)
    d1 = full.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    mtfv2.load = lambda s, frm, to, now: (full[(full.index >= frm) & (full.index < to)], None, None)
    mtfv2.daily = lambda s, now: d1
    mtfv2.FEE = COST.get(sym, 0.0002)
    for y in years:
        mtfv2.run(f"{sym}:{y}")
