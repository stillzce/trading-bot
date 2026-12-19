"""20.12: «Вхід за трендом тижня й дня» — окрема стратегія без WaveTrend-сигналу. Режим trendwd:SYM.
Фільтр (на закритих свічках): тижневий WaveTrend у бік угоди > 30, денний Supertrend(10,3) у бік угоди,
денна «ефективність руху» за 20 днів > er (0.25 / 0.35).
Вхід (один раз на день, угоди не накладаються на одному інструменті):
  t07 / t13 — на відкритті години 07:00 / 13:00 UTC;
  dip      — лімітка на відкат: відкриття дня − 0.25 ADR (для лонга), діє 07–20 UTC.
Стоп = k × ADR14 (k = 0.25 / 0.5), тейк 2R / 3R, вихід за часом — 5 днів (120 годин). Стоп перевіряється першим.
Витрати — mtfst2.COST (абсолютні на коло). Друк TD на кожну угоду.
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M
from mtfst6 import tfd_bars, er


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    H = m1.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    print("DATA", sym, len(H), H.index[0], H.index[-1], flush=True)
    o, h, l, c = (H[k].to_numpy() for k in ("open", "high", "low", "close"))
    idx = H.index
    dd = m1.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    ww = m1.resample("W-SUN", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    Dd, Wd = tfd_bars(dd, idx - pd.Timedelta(minutes=1), 1440), tfd_bars(ww, idx - pd.Timedelta(minutes=1), 10080)
    adr = pd.Series((dd.high - dd.low).to_numpy()).rolling(14).mean().shift(1).to_numpy()
    adr_h = pd.Series(adr, index=dd.index).reindex(idx.floor("1D")).to_numpy()
    dopen = pd.Series(dd.open.to_numpy(), index=dd.index).reindex(idx.floor("1D")).to_numpy()
    hr = idx.hour.to_numpy()
    day = idx.floor("1D").asi8
    cost = M.COST[sym]
    n = len(c)
    split_t = idx[int(n * 0.7)]
    # фільтр на кожну годину
    side_f = {}
    for thr in (0.25, 0.35):
        s = np.zeros(n, np.int8)
        for i in range(n):
            pd_, pw_ = Dd["ptr"][i], Wd["ptr"][i]
            if pd_ < 30 or pw_ < 30 or not np.isfinite(adr_h[i]):
                continue
            e_ = er(Dd["c"], pd_, 20)
            if not (e_ > thr):
                continue
            if Dd["st"][pd_] == 1 and Wd["wt"][pw_] > 30:
                s[i] = 1
            elif Dd["st"][pd_] == -1 and Wd["wt"][pw_] < -30:
                s[i] = -1
        side_f[thr] = s

    def walk(a, e, stop, tp, side):
        R = abs(e - stop)
        end = min(n - 1, a + 120)
        for k in range(a, end + 1):
            lo, hi = (l[k], h[k]) if side == 1 else (-h[k], -l[k])
            if lo <= stop * side:
                return -1.0, k
            if hi >= (e + side * tp * R) * side:
                return float(tp), k
        return (c[end] - e) * side / R, end

    for thr in (0.25, 0.35):
        S = side_f[thr]
        for ent in ("t07", "t13", "dip"):
            for kk in (0.25, 0.5):
                for tp in (2.0, 3.0):
                    busy = -1
                    last_day = None
                    i = 0
                    while i < n:
                        if i <= busy or S[i] == 0 or day[i] == last_day:
                            i += 1
                            continue
                        side = int(S[i])
                        if ent in ("t07", "t13"):
                            if hr[i] != (7 if ent == "t07" else 13):
                                i += 1
                                continue
                            a, e = i, o[i]
                        else:
                            if hr[i] < 7 or hr[i] >= 20:
                                i += 1
                                continue
                            lim = dopen[i] - side * 0.25 * adr_h[i]
                            touched = (l[i] <= lim) if side == 1 else (h[i] >= lim)
                            if not touched:
                                i += 1
                                continue
                            a = i
                            e = min(o[i], lim) if side == 1 else max(o[i], lim)
                        R = kk * adr_h[i]
                        stop = e - side * R
                        r, k = walk(a, e, stop, tp, side)
                        r -= cost / R
                        print("TD", json.dumps({"sym": sym, "thr": thr, "ent": ent, "k": kk, "tp": tp, "t": str(idx[a])[:13],
                                                "tx": str(idx[k])[:13], "s": side, "te": int(idx[a] >= split_t),
                                                "R": round(float(r), 3), "cR": round(cost / R, 3)}, separators=(",", ":")))
                        busy = k
                        last_day = day[i]
                        i += 1
