"""Дослідження: розворот від дна/вершини WaveTrend на одному ТФ (+ фільтри), різні входи, стопи і виходи.
Режим wtx:SYM — SYM з Dukascopy (XAUUSD, EURUSD, …) або Binance (…USDT). Друкує агреговану статистику
по кожній комбінації і року (рядки WTX {...}); угоди окремо не друкує.
Сигнал LONG: WT1 перетинає WT2 знизу вгору, коли WT1 ≤ −L («зелена точка» на дні). SHORT — дзеркально."""
import json
import time

import numpy as np
import pandas as pd

import bot
from bt4 import resample

TFS = {"15m": 15, "1H": 60, "4H": 240, "1D": 1440}
HTF = {"15m": "1H", "1H": "4H", "4H": "1D", "1D": "1W"}
MAXH = {"15m": 192, "1H": 168, "4H": 120, "1D": 60}  # макс. тримання, свічок (2 дні … 2 місяці)


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def load_any(sym):
    now = pd.Timestamp.now(tz="UTC")
    import os
    frm = pd.Timestamp(os.environ.get("HIST_FROM", "2019-10-01"), tz="UTC")
    if sym.endswith("USDT"):
        import mtffeat
        m1, _, _ = mtffeat.load(sym, frm, now, now)
        cost = 0.001
    else:
        import mtfx
        m1, _, _ = mtfx.load(sym, frm, now, now)
        cost = mtfx.COST.get(sym, 0.0002)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    return m1[["open", "high", "low", "close", "volume"]], cost


def sim(sg, i0, e, stop, R, o, h, l, c, w1, w2, maxh, exitk, L):
    """Повертає R угоди (без витрат). Перевірка стопу першою (консервативно)."""
    n = len(c)
    end = min(n - 1, i0 + maxh)
    be = False
    st = stop
    half = 0.0
    for i in range(i0 + 1, end + 1):
        lo, hi = (l[i], h[i]) if sg == 1 else (-h[i], -l[i])
        stp = st * sg
        if lo <= stp:
            px = st
            r = sg * (px - e) / R
            return (0.5 * 1.0 + 0.5 * r) if half else r
        fav = (hi - e * sg) / R
        if exitk == "tp2" and fav >= 2:
            return 2.0
        if exitk == "tp3" and fav >= 3:
            return 3.0
        if exitk in ("be_opp", "half_opp") and not be and fav >= 1:
            be = True
            st = e
            if exitk == "half_opp":
                half = 1
        if exitk in ("opp", "be_opp", "half_opp"):
            # протилежна точка: WT1 перетинає WT2 у протилежний бік вище 0 (для лонга)
            if sg * w1[i] > 0 and sg * (w1[i] - w2[i]) < 0 <= sg * (w1[i - 1] - w2[i - 1]):
                r = sg * (c[i] - e) / R
                return (0.5 * 1.0 + 0.5 * r) if half else r
    r = sg * (c[end] - e) / R
    return (0.5 * 1.0 + 0.5 * r) if half else r


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    m1, cost = load_any(sym)
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    d1 = resample(m1, 1440)
    ema200d = pd.Series(ema(d1["close"].to_numpy(), 200), index=d1.index + pd.Timedelta(days=1))
    bars = {tf: resample(m1, mins) for tf, mins in TFS.items()}
    bars["1W"] = d1.resample("W-MON", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wts = {}
    for tf, dd in bars.items():
        a, b = bot.wavetrend(dd)
        wts[tf] = (a.to_numpy(), b.to_numpy())
    for tf, mins in TFS.items():
        dd = bars[tf]
        o, h, l, c = (dd[k].to_numpy() for k in ("open", "high", "low", "close"))
        w1, w2 = wts[tf]
        tclose = dd.index + pd.Timedelta(minutes=mins)
        yrs = tclose.year.to_numpy()
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        # старший ТФ: WT на момент закриття свічки (лише закриті свічки старшого ТФ)
        hb = bars[HTF[tf]]
        hmins = 10080 if HTF[tf] == "1W" else TFS[HTF[tf]]
        hclose = hb.index + pd.Timedelta(minutes=hmins)
        k = np.searchsorted(hclose.values, tclose.values, side="right") - 1
        hw = np.where(k >= 0, wts[HTF[tf]][0][np.clip(k, 0, None)], np.nan)
        kd = np.searchsorted(ema200d.index.values, tclose.values, side="right") - 1
        e200 = np.where(kd >= 0, ema200d.to_numpy()[np.clip(kd, 0, None)], np.nan)
        res = {}
        for L in (53, 60):
            for sg in (1, -1):
                x = sg * w1
                cross = (sg * (w1 - w2) > 0) & (np.r_[0, sg * (w1[:-1] - w2[:-1])] <= 0)
                sig = np.flatnonzero(cross & (x <= -L) & (np.arange(len(c)) > 220))
                for entry in ("dot", "conf"):
                    for i in sig:
                        j = i
                        if entry == "conf":
                            # підтвердження: закриття вище максимуму сигнальної свічки за 3 свічки
                            jj = [q for q in range(i + 1, min(i + 4, len(c))) if sg * c[q] > sg * (h[i] if sg == 1 else l[i])]
                            if not jj:
                                continue
                            j = jj[0]
                        e = c[j]
                        lo_ext = l[max(0, i - 10):j + 1].min() if sg == 1 else h[max(0, i - 10):j + 1].max()
                        stops = {"ext": lo_ext - sg * e * 0.0002, "atr": e - sg * 1.5 * atr[j]}
                        filt = {"none": True,
                                "trend": (sg * (c[j] - e200[j]) > 0) if not np.isnan(e200[j]) else False,
                                "anti": (sg * (c[j] - e200[j]) < 0) if not np.isnan(e200[j]) else False,
                                "htf0": (sg * hw[j] <= 0) if not np.isnan(hw[j]) else False,
                                "htf40": (sg * hw[j] <= -40) if not np.isnan(hw[j]) else False}
                        y = int(yrs[j])
                        for sk, stp in stops.items():
                            R = sg * (e - stp)
                            if not (R > e * 0.0002) or np.isnan(R):
                                continue
                            fee = cost * e / R
                            for ek in ("tp2", "tp3", "opp", "be_opp", "half_opp"):
                                r = sim(sg, j, e, stp, R, o, h, l, c, w1, w2, MAXH[tf], ek, L) - fee
                                for fk, ok in filt.items():
                                    if not ok:
                                        continue
                                    key = (L, entry, sk, ek, fk)
                                    d = res.setdefault(key, {})
                                    a = d.setdefault(y, [0, 0.0, 0, 0.0, 0.0])
                                    a[0] += 1; a[1] += float(r); a[2] += int(r > 0)
                                    if r > 0:
                                        a[3] += r
                                    else:
                                        a[4] -= r
        for (L, entry, sk, ek, fk), d in res.items():
            print("WTX", json.dumps({"sym": sym, "tf": tf, "L": int(L), "entry": entry, "stop": sk, "exit": ek, "filt": fk,
                                     "y": {str(k): [int(v[0]), round(float(v[1]), 2), int(v[2]), round(float(v[3]), 2), round(float(v[4]), 2)] for k, v in d.items()}}),
                  flush=True)
        print("TFDONE", sym, tf, f"{time.time() - t0:.0f}c", flush=True)
    print("DONE", sym, flush=True)
