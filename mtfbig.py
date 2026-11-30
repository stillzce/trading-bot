"""Бектест ЖИВОЇ MTF-системи (як на демо OKX) на хвилинках Binance за один рік. Режим mtfbig:SYM:YEAR.
Налаштування як у живому боті: рушій Engine(1.5, fvg, trig, MIN_BASE=3m, FRESH=1, RELAX_TF=15m),
окремий рушій для реверсних виходів, вхід лише в бік денного контексту, стоп під дном, вихід — реверс із базою ≥ бази входу,
або стоп, або 10 днів. Комісія 0.1% від обсягу в R. Розігрів — місяць до року."""
import json
import time
import numpy as np
import pandas as pd
import mtf
from bt4 import resample
from bt7 import session_table_crypto, FEE
from turtlebig import _get, URL
from concurrent.futures import ThreadPoolExecutor


def binance_1m(sym, frm, to, now):
    urls = []
    m = frm
    last_full = now.to_period("M").to_timestamp().tz_localize("UTC")
    while m < min(to, last_full):
        urls.append(f"{URL}/monthly/klines/{sym}/1m/{sym}-1m-{m:%Y-%m}.zip")
        m += pd.DateOffset(months=1)
    if to > last_full:
        d = last_full
        while d < min(to, now.floor("D")):
            urls.append(f"{URL}/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip")
            d += pd.Timedelta(days=1)
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(_get, urls))
    miss = sum(1 for p in parts if not p)
    rows = [r for p in parts if p for r in p]
    df = pd.DataFrame([(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in rows],
                      columns=["t", "open", "high", "low", "close", "volume"])
    df["t"] = pd.to_datetime(np.where(df["t"] > 1e14, df["t"] // 1000, df["t"]), unit="ms", utc=True)
    df = df.set_index("t").sort_index()
    return df[~df.index.duplicated()], miss, len(urls)


def run(arg):
    sym, year = arg.split(":")
    year = int(year)
    now = pd.Timestamp.now(tz="UTC")
    y0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
    y1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    t_start = time.time()
    m1, miss, nurl = binance_1m(sym, y0 - pd.DateOffset(months=1), y1 + pd.DateOffset(months=1), now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    print("DATA", sym, year, len(m1), m1.index[0] if len(m1) else None, "→", m1.index[-1] if len(m1) else None,
          f"файлів {nurl}, без даних {miss}", flush=True)
    if len(m1) < 50000:
        print("SKIP", sym, year, flush=True)
        return
    D = mtf.prep(m1)
    h1 = resample(m1, 60)
    sess = session_table_crypto(h1)
    s_start = sess["start"].values.astype("datetime64[m]").astype(np.int64)
    bias = sess["bias"].to_numpy()
    d15 = resample(m1, 15)
    atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
    t15 = D["15m"]["t"]

    def atr_at(t):
        k = int(np.searchsorted(t15, t, side="right")) - 1
        return atr15[k] if k >= 14 else None

    def bias_at(t):
        k = int(np.searchsorted(s_start, t, side="right")) - 1
        return bias[k] if 0 <= k < len(bias) else None

    tr = mtf.run_variant(D, atr_at, bias_at, 1.5, "fvg", "base", 1, "trig", "base", 0, "3m", True, "15m", True)
    a = int(y0.value // 60_000_000_000); b = int(y1.value // 60_000_000_000)
    T1, H1_, L1_ = D["1m"]["t"], D["1m"]["h"], D["1m"]["l"]
    n = 0
    for x in tr:
        if a <= x["t0"] < b:
            n += 1
            # шлях ціни всередині угоди: макс. плюс (MFE), мінус (MAE), чи повертались у вхід після +1R
            i0 = int(np.searchsorted(T1, x["t0"], side="right")); i1 = int(np.searchsorted(T1, x["t1"], side="right"))
            sg, e, R = x["sg"], x["entry"], x["R"]
            fav = ((H1_[i0:i1] - e) if sg == 1 else (e - L1_[i0:i1])) / R
            adv = ((e - L1_[i0:i1]) if sg == 1 else (H1_[i0:i1] - e)) / R
            x["mfe"] = round(float(fav.max()), 3) if len(fav) else 0.0
            x["mae"] = round(float(adv.max()), 3) if len(adv) else 0.0
            be = None
            hit = np.flatnonzero(fav >= 1.0)
            if len(hit):
                back = np.flatnonzero(adv[hit[0] + 1:] >= 0.0)
                be = bool(len(back))
            x["back_to_entry_after_1R"] = be
            print("TR", json.dumps({"sym": sym, "t0": x["t0"], "t1": x.get("t1"), "sg": x["sg"], "base": x["base"],
                                    "ftf": x["ftf"], "r": round(x["r"], 4), "rf": round(x["r"] - FEE * x["entry"] / x["R"], 4),
                                    "how": x["how"], "risk%": round(x["R"] / x["entry"] * 100, 4),
                                    "mfe": x["mfe"], "mae": x["mae"], "be1": x["back_to_entry_after_1R"],
                                    "fee": round(FEE * x["entry"] / x["R"], 4)}), flush=True)
    print("DONE", sym, year, "угод", n, f"{time.time() - t_start:.0f} c", flush=True)
