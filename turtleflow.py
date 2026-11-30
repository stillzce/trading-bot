"""Turtle H4 + дані біржі (Binance USDT-M): дельта (taker buy/sell), фандинг, відкритий інтерес, лонг/шорт топ-трейдерів.
Режим turtleflow. Зафіксовані правила Turtle H4 → для кожної угоди ознаки потоку на свічці пробою →
пороги підбираються на навчальному періоді, перевіряються на тестовому."""
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import turtleopt as TO
from bt7 import session_table_crypto
from turtlebig import COINS, START, WEEK

URL = "https://data.binance.vision/data/futures/um"
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
RULES = {
    "TH4 (основний)": dict(en=55, ex=10, sl=1.5, exit="tp2", disp=1.0, sess=1, vol=1.5, trend=1, ctx="проти"),
    "TH4 без фільтрів свічки": dict(en=55, ex=10, sl=1.5, exit="tp2", disp=0, sess=1, vol=0, trend=1, ctx="проти"),
}
S = requests.Session()


def get_rows(url):
    for _ in range(3):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0]).decode()
            rows = [l.split(",") for l in raw.strip().splitlines()]
            if rows and rows[0] and not rows[0][0][:1].isdigit():
                rows = rows[1:]
            return rows
        except Exception:
            continue
    return None


def fl(x):
    x = (x or "").strip().strip('"')
    try:
        return float(x)
    except ValueError:
        return float("nan")


def months(a, b):
    m = a.to_period("M").to_timestamp().tz_localize("UTC")
    out = []
    while m < b:
        out.append(m)
        m += pd.DateOffset(months=1)
    return out


def load_coin(coin, now):
    sym = coin + "USDT"
    last_full = now.to_period("M").to_timestamp().tz_localize("UTC")
    urls = [f"{URL}/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months(START, last_full)]
    d = last_full
    while d < now.floor("D"):
        urls.append(f"{URL}/daily/klines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip")
        d += pd.Timedelta(days=1)
    furls = [f"{URL}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip" for m in months(START, last_full)]
    days = pd.date_range(pd.Timestamp("2021-12-01", tz="UTC"), now.floor("D") - pd.Timedelta(days=1), freq="D")
    murls = [f"{URL}/daily/metrics/{sym}/{sym}-metrics-{x:%Y-%m-%d}.zip" for x in days]
    with ThreadPoolExecutor(32) as ex:
        k = list(ex.map(get_rows, urls))
        f = list(ex.map(get_rows, furls))
        m = list(ex.map(get_rows, murls))
    rows = [r for p in k if p for r in p]
    if not rows:
        return None
    h1 = pd.DataFrame([(int(fl(r[0])), fl(r[1]), fl(r[2]), fl(r[3]), fl(r[4]), fl(r[7]), fl(r[10]))
                       for r in rows], columns=["t", "open", "high", "low", "close", "volume", "tbq"])
    h1["t"] = pd.to_datetime(np.where(h1["t"] > 1e14, h1["t"] // 1000, h1["t"]), unit="ms", utc=True)
    h1 = h1.set_index("t").sort_index()
    h1 = h1[~h1.index.duplicated()]
    fr = [r for p in f if p for r in p]
    fund = pd.Series([fl(r[2]) for r in fr], index=pd.to_datetime([int(fl(r[0])) for r in fr], unit="ms", utc=True)).sort_index() \
        if fr else pd.Series(dtype=float)
    mr = [r for p in m if p for r in p]
    met = None
    if mr:
        met = pd.DataFrame([(r[0].strip('"'), fl(r[2]), fl(r[5]), fl(r[6]), fl(r[7]))
                            for r in mr if len(r) >= 8],
                           columns=["t", "oi", "top_ls", "ls", "taker_ls"])
        met["t"] = pd.to_datetime(met["t"], utc=True, errors="coerce")
        met = met.dropna(subset=["t"])
        met = met.set_index("t").sort_index()
        met = met[~met.index.duplicated()]
    return h1, fund, met, sum(1 for p in m if p), len(murls)


def to4h(h1):
    return h1.resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "tbq": "sum"}).dropna()


def asof(series, t):
    if series is None or len(series) == 0:
        return np.nan
    k = series.index.searchsorted(t, side="right") - 1
    return float(series.iloc[k]) if k >= 0 else np.nan


def feats(h4, i, side, fund, met):
    t_close = h4.index[i] + pd.Timedelta(hours=4)
    v, tb = h4["volume"].to_numpy(), h4["tbq"].to_numpy()
    imb = (2 * tb - v) / np.where(v == 0, np.nan, v)
    out = {"delta_bar": imb[i] * side,
           "delta_24h": np.nansum((2 * tb[i - 5:i + 1] - v[i - 5:i + 1])) / np.nansum(v[i - 5:i + 1]) * side,
           "delta_prev": np.nansum((2 * tb[i - 6:i] - v[i - 6:i])) / np.nansum(v[i - 6:i]) * side,
           "funding": asof(fund, t_close) * side * 1e4,
           "funding_avg3d": (fund[(fund.index <= t_close) & (fund.index > t_close - pd.Timedelta(days=3))].mean() * side * 1e4)
           if len(fund) else np.nan}
    if met is not None and len(met):
        oi = met["oi"]
        o_now, o_bar, o_24 = asof(oi, t_close), asof(oi, h4.index[i]), asof(oi, t_close - pd.Timedelta(hours=24))
        out.update({"oi_bar%": (o_now / o_bar - 1) * 100 if o_bar else np.nan,
                    "oi_24h%": (o_now / o_24 - 1) * 100 if o_24 else np.nan,
                    "top_ls": np.log(asof(met["top_ls"], t_close)) * side,
                    "ls": np.log(asof(met["ls"], t_close)) * side,
                    "taker_ls": np.log(asof(met["taker_ls"], t_close)) * side})
    return out


def st(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0}
    w = R[R > 0]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "avg": round(float(R.mean()), 3), "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99}


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    rows = {k: [] for k in RULES}
    for coin in COINS:
        try:
            res = load_coin(coin, now)
        except Exception as e:
            print("skip", coin, e, flush=True)
            continue
        if res is None:
            print("skip", coin, flush=True)
            continue
        h1, fund, met, mgot, mall = res
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        h4 = to4h(h1)
        h4 = h4[h4.index + pd.Timedelta(hours=4) <= now.floor("min")]
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        D = TO.Data(h4[["open", "high", "low", "close", "volume"]], lambda d: bm.get(d))
        pos = {t: k for k, t in enumerate(h4.index)}
        print("DATA", coin, len(h4), "funding", len(fund), "metrics days", mgot, "/", mall,
              met.index[0] if met is not None and len(met) else None, flush=True)
        for name, P in RULES.items():
            for t, side, R in TO.sim(D, P, START, now):
                i = pos[pd.Timestamp(t)]
                rows[name].append({"coin": coin, "t": t, "side": side, "R": R, **feats(h4, i, side, fund, met)})
    for name, rs in rows.items():
        df = pd.DataFrame(rs)
        df["t"] = pd.to_datetime(df["t"])
        df = df[df["t"] < WEEK]
        for rr in df.to_dict("records"):
            print("ROW", json.dumps({"rule": name, **{k: (str(v) if k == "t" else (None if isinstance(v, float) and np.isnan(v) else v)) for k, v in rr.items()}},
                                    ensure_ascii=False, default=float), flush=True)
        tr, te = df["t"] < SPLIT, df["t"] >= SPLIT
        print("BASE", json.dumps({"rule": name, "all": st(df.R), "train": st(df.R[tr]), "test": st(df.R[te]),
                                  "with_metrics": int(df["oi_bar%"].notna().sum()) if "oi_bar%" in df else 0},
                                 ensure_ascii=False), flush=True)
        feats_ = [c for c in df.columns if c not in ("coin", "t", "side", "R")]
        for f in feats_:
            x = df[f]
            ok = x.notna()
            # для метрик (є з 12.2021) навчання 2022–2023
            trm = tr & ok & (df["t"] >= pd.Timestamp("2022-01-01", tz="UTC")) if f in ("oi_bar%", "oi_24h%", "top_ls", "ls", "taker_ls") else tr & ok
            if trm.sum() < 60:
                continue
            q1, q2 = np.nanquantile(x[trm], [1 / 3, 2 / 3])
            out = {"rule": name, "f": f, "q": [round(q1, 4), round(q2, 4)]}
            for lab, m in (("low", x <= q1), ("mid", (x > q1) & (x <= q2)), ("high", x > q2)):
                out[lab] = {"train": st(df.R[trm & m]), "test": st(df.R[te & ok & m])}
            print("FEAT", json.dumps(out, ensure_ascii=False), flush=True)
    df.to_csv("out_flow.csv", index=False)
