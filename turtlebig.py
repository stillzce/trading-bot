"""Етап 1: перевірка Turtle-правил H1/H4 на ~27 монетах (архів Binance, з 2020) + золото (OKX).
Режим turtlebig:TF (60 або 240).
1) Зафіксовані правила, знайдені раніше на 12 активах OKX → результат по роках і монетах (переважно нові дані).
2) Повна сітка: підбір на 2020–2023, перевірка на 2024–22.11.2026, тест — тиждень з 23.11."""
import io
import itertools
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import turtleopt as TO
from bt7 import session_table_crypto

WEEK = pd.Timestamp("2026-11-23", tz="UTC")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
START = pd.Timestamp("2020-01-01", tz="UTC")
COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "LINK", "AVAX", "LTC", "DOT", "TRX", "BCH", "ETC",
         "XLM", "ATOM", "NEAR", "FIL", "UNI", "AAVE", "SUI", "APT", "ARB", "OP", "INJ", "HBAR", "ALGO"]
URL = "https://data.binance.vision/data/futures/um"

FIXED = {
    240: [dict(en=55, ex=10, sl=1.5, exit="tp2", disp=1.0, sess=1, vol=1.5, trend=1, ctx="проти"),
          dict(en=55, ex=10, sl=1.5, exit="tp2", disp=1.0, sess=1, vol=0, trend=1, ctx="проти"),
          dict(en=55, ex=10, sl=1.5, exit="tp2", disp=0, sess=1, vol=0, trend=1, ctx="проти")],
    60: [dict(en=55, ex=20, sl=3.0, exit="ch", disp=1.0, sess=1, vol=1.5, trend=1, ctx="проти"),
         dict(en=20, ex=10, sl=3.0, exit="half", disp=1.0, sess=1, vol=0, trend=1, ctx="проти"),
         dict(en=55, ex=10, sl=3.0, exit="half", disp=1.0, sess=1, vol=1.5, trend=1, ctx="проти")],
}


def _get(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0]).decode()
            rows = [l.split(",") for l in raw.strip().splitlines()]
            if rows and not rows[0][0].isdigit():
                rows = rows[1:]
            return rows
        except Exception:
            continue
    return None


def binance_1h(coin, now):
    sym = coin + "USDT"
    urls = []
    m = START
    last_month = now.to_period("M").to_timestamp().tz_localize("UTC")
    while m < last_month:
        urls.append(f"{URL}/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip")
        m += pd.DateOffset(months=1)
    d = last_month
    while d < now.floor("D"):
        urls.append(f"{URL}/daily/klines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip")
        d += pd.Timedelta(days=1)
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(_get, urls))
    rows = [r for p in parts if p for r in p]
    if not rows:
        return None
    df = pd.DataFrame([(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in rows],
                      columns=["t", "open", "high", "low", "close", "volume"])
    df["t"] = pd.to_datetime(np.where(df["t"] > 1e14, df["t"] // 1000, df["t"]), unit="ms", utc=True)
    return df.set_index("t").sort_index().loc[lambda x: ~x.index.duplicated()]


def to4h(h1):
    return h1.resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


def st(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0, "R": 0.0, "PF": 0, "win%": 0, "avg": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "avg": round(float(R.mean()), 3), "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "DD": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


def equity(trs, risk=0.01):
    eq, peak, dd = 1.0, 1.0, 0.0
    for _, R in sorted(trs):
        eq *= 1 + risk * R
        peak = max(peak, eq); dd = max(dd, 1 - eq / peak)
    return round((eq - 1) * 100, 1), round(dd * 100, 1)


def run(src, tf):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    Ds = {}
    for coin in COINS + ["XAU"]:
        try:
            if coin == "XAU":
                os.environ["OKX_MAX_PAGES"] = "800"
                h1 = okx.bars("XAU-USDT-SWAP", "1H", START).astype(float)
            else:
                h1 = binance_1h(coin, now)
        except Exception as e:
            print("skip", coin, e, flush=True)
            continue
        if h1 is None or len(h1) < 2000:
            print("skip", coin, None if h1 is None else len(h1), flush=True)
            continue
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        df = h1 if tf == 60 else to4h(h1)
        if tf == 240:
            df = df[df.index + pd.Timedelta(hours=4) <= now.floor("min")]
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        Ds[coin] = TO.Data(df, lambda d: bm.get(d))
        print("DATA", coin, tf, len(df), df.index[0], "→", df.index[-1], flush=True)

    def trades(P):
        out = []
        for coin, D in Ds.items():
            out += [(pd.Timestamp(x[0]), x[2], coin) for x in TO.sim(D, P, START, now)]
        return out

    # 1) зафіксовані правила
    for P in FIXED[tf]:
        tr = trades(P)
        years = {}
        for y in range(2020, 2027):
            sub = [x for x in tr if x[0].year == y]
            years[y] = {**st([x[1] for x in sub]), "eq1%": equity([(x[0], x[1]) for x in sub])}
        by = {c: st([x[1] for x in tr if x[2] == c]) for c in Ds}
        months = max(1, (now - START).days / 30.4)
        print("FIXED", json.dumps({"tf": tf, "P": P, "all": st([x[1] for x in tr]),
                                   "eq1%_all": equity([(x[0], x[1]) for x in tr]),
                                   "per_month": round(len(tr) / months, 1),
                                   "years": years, "coins": {c: (v["n"], v["R"], v["PF"]) for c, v in by.items()},
                                   "coins_pos": sum(1 for v in by.values() if v["R"] > 0), "coins_n": len(by),
                                   "week": st([x[1] for x in tr if x[0] >= WEEK])}, ensure_ascii=False), flush=True)

    # 2) повна сітка: A = 2020–2023, B = 2024–22.11.2026, C = тиждень
    keys = list(TO.GRID)
    res = []
    for vals in itertools.product(*TO.GRID.values()):
        P = dict(zip(keys, vals))
        if P["ex"] >= P["en"]:
            continue
        tr = trades(P)
        A = [x[1] for x in tr if x[0] < SPLIT]; B = [x[1] for x in tr if SPLIT <= x[0] < WEEK]; C = [x[1] for x in tr if x[0] >= WEEK]
        res.append((P, st(A), st(B), st(C)))
    nmin = {60: 300, 240: 120}[tf]
    good = [r for r in res if r[1]["n"] >= nmin and r[2]["n"] >= nmin // 2 and r[1]["PF"] >= 1.15 and r[2]["PF"] >= 1.15]
    good.sort(key=lambda r: (min(r[1]["PF"], r[2]["PF"]), r[1]["R"] + r[2]["R"]), reverse=True)
    print("GRID", json.dumps({"tf": tf, "combos": len(res), "A_pos": sum(1 for r in res if r[1]["R"] > 0 and r[1]["n"] >= nmin),
                              "robust": len(good)}), flush=True)
    for P, a, b, c in good[:10]:
        tr = trades(P)
        by = {}
        for coin in Ds:
            by[coin] = round(sum(x[1] for x in tr if x[2] == coin and x[0] >= SPLIT), 1)
        yrs = {y: round(sum(x[1] for x in tr if x[0].year == y), 1) for y in range(2020, 2027)}
        print("TOP", json.dumps({"tf": tf, "P": P, "A": a, "B": b, "C": c, "years": yrs,
                                 "eqB": equity([(x[0], x[1]) for x in tr if SPLIT <= x[0] < WEEK]),
                                 "coinsB_pos": sum(1 for v in by.values() if v > 0), "coinsB": by}, ensure_ascii=False), flush=True)
