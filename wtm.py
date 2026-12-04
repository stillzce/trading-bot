"""Дослідження: дно на СТАРШОМУ ТФ дає напрямок, вхід на МОЛОДШОМУ ТФ з коротким стопом, утримання до
протилежного сигналу старшого ТФ. Ідея: великий розворот (днівка/4H) + точний вхід = багато R на угоду.
Режим wtm:SYM. Друкує WTM {...} — агреговано по комбінації і року."""
import json
import time

import numpy as np
import pandas as pd

import bot
from bt4 import resample
from wtx import load_any

MIN = {"15m": 15, "1H": 60, "4H": 240, "1D": 1440, "1W": 10080}
PAIRS = [("1D", "1H"), ("1D", "15m"), ("4H", "15m"), ("1D", "4H"), ("1W", "4H"), ("4H", "1H")]


def bars_of(m1, d1, tf):
    if tf == "1W":
        return d1.resample("W-MON", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    if tf == "1D":
        return d1
    return resample(m1, MIN[tf])


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    m1, cost = load_any(sym)
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    d1 = resample(m1, 1440)
    B = {tf: bars_of(m1, d1, tf) for tf in MIN}
    W = {}
    for tf, dd in B.items():
        a, b = bot.wavetrend(dd)
        W[tf] = (a.to_numpy(), b.to_numpy())
    CT = {tf: (B[tf].index + pd.Timedelta(minutes=MIN[tf])).values for tf in MIN}  # час закриття
    for htf, ltf in PAIRS:
        hw1, hw2 = W[htf]
        lw1, lw2 = W[ltf]
        dd = B[ltf]
        h, l, c = dd["high"].to_numpy(), dd["low"].to_numpy(), dd["close"].to_numpy()
        lct = CT[ltf]
        yrs = pd.DatetimeIndex(lct).year.to_numpy()
        hct = CT[htf]
        nh = len(hct)
        res = {}
        for L in (53, 60):
            for sg in (1, -1):
                hx = sg * hw1
                hcross = (sg * (hw1 - hw2) > 0) & (np.r_[0, sg * (hw1[:-1] - hw2[:-1])] <= 0)
                setups = np.flatnonzero(hcross & (hx <= -L) & (np.arange(nh) > 60))
                # протилежний сигнал старшого ТФ: перетин униз вище 0 (для лонга)
                hopp = (sg * hw1 > 0) & (sg * (hw1 - hw2) < 0) & (np.r_[0, sg * (hw1[:-1] - hw2[:-1])] >= 0)
                opp_t = hct[np.flatnonzero(hopp)]
                lcross = (sg * (lw1 - lw2) > 0) & (np.r_[0, sg * (lw1[:-1] - lw2[:-1])] <= 0)
                for K in (3, 6):
                    for L2 in (0, 40):
                        for s in setups:
                            ts, te = hct[s], hct[min(s + K, nh - 1)]
                            i0 = int(np.searchsorted(lct, ts, side="left"))
                            i1 = int(np.searchsorted(lct, te, side="right"))
                            cand = [i for i in range(i0, min(i1, len(c))) if lcross[i] and sg * lw1[i] <= -L2]
                            if not cand:
                                continue
                            j = cand[0]
                            e = c[j]
                            ext = l[max(0, j - 10):j + 1].min() if sg == 1 else h[max(0, j - 10):j + 1].max()
                            stop = ext - sg * e * 0.0002
                            R = sg * (e - stop)
                            if not (R > e * 0.0003):
                                continue
                            fee = cost * e / R
                            k_opp = int(np.searchsorted(opp_t, lct[j], side="right"))
                            t_opp = opp_t[k_opp] if k_opp < len(opp_t) else None
                            j_opp = int(np.searchsorted(lct, t_opp, side="left")) if t_opp is not None else len(c) - 1
                            jmax = min(len(c) - 1, j + 30 * MIN[htf] // MIN[ltf])
                            y = int(yrs[j])
                            for ek in ("opp", "be_opp", "be2_opp", "tp3", "tp5", "half3_opp"):
                                st = stop
                                be = False
                                half = 0
                                r = None
                                end = min(jmax, j_opp)
                                for i in range(j + 1, end + 1):
                                    lo, hi = (l[i], h[i]) if sg == 1 else (-h[i], -l[i])
                                    if lo <= st * sg:
                                        rr = sg * (st - e) / R
                                        r = (0.5 * 3 + 0.5 * rr) if half else rr
                                        break
                                    fav = (hi - e * sg) / R
                                    if ek == "tp3" and fav >= 3:
                                        r = 3.0
                                        break
                                    if ek == "tp5" and fav >= 5:
                                        r = 5.0
                                        break
                                    if ek == "be_opp" and not be and fav >= 1:
                                        be, st = True, e
                                    if ek == "be2_opp" and not be and fav >= 2:
                                        be, st = True, e + sg * R
                                    if ek == "half3_opp" and not half and fav >= 3:
                                        half, st = 1, e
                                if r is None:
                                    rr = sg * (c[end] - e) / R
                                    r = (0.5 * 3 + 0.5 * rr) if half else rr
                                r -= fee
                                key = (L, K, L2, ek)
                                d = res.setdefault(key, {})
                                a = d.setdefault(y, [0, 0.0, 0, 0.0, 0.0])
                                a[0] += 1
                                a[1] += float(r)
                                a[2] += int(r > 0)
                                if r > 0:
                                    a[3] += float(r)
                                else:
                                    a[4] -= float(r)
        for (L, K, L2, ek), d in res.items():
            print("WTM", json.dumps({"sym": sym, "htf": htf, "ltf": ltf, "L": L, "K": K, "L2": L2, "exit": ek,
                                     "y": {str(k): [int(v[0]), round(v[1], 2), int(v[2]), round(v[3], 2), round(v[4], 2)]
                                           for k, v in d.items()}}), flush=True)
        print("PAIRDONE", sym, htf, ltf, f"{time.time() - t0:.0f}c", flush=True)
    print("DONE", sym, flush=True)
