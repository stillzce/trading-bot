"""Ще дві стратегії TradingView від користувача (18.12). Режим pine2:SYM[:dump][:slipX][@YYYY-MM-DD]. Звіт — як у pine3 (AG / TD).

pvb — «Price and Volume Breakout Buy Strategy [TradeDots]»: лонг, коли close > максимум хаїв P попередніх барів, об'єм > максимум
      об'єму P попередніх барів і close > SMA(T); одна угода одночасно. Вихід — K закриттів поспіль нижче SMA(T). Шорт дзеркально.
      Розмір як у Pine: 70% рахунку. Оригінал: P = 60, T = 200, K = 5, лише лонги.
obv — «OBV Accumulation / Distribution Strategy» (SoftKill21): точки = об'єм × (close − close[1]) / (high − low), накопичена сума;
      лонг, коли сума перетнула свою EMA(N) знизу, свічка зелена і сума росте; закриття, коли сума перетнула EMA вниз, свічка
      червона, сума падає і close < low[1]. Лише лонги, 100% рахунку. Оригінал N = 20.
Об'єм: для криптовалют — справжній (Binance), для CFD — тиковий об'єм Dukascopy (кількість змін ціни).
"""
import numpy as np
import pandas as pd

import pine3
from deep import ACOST
from pine3 import summary
from wtx import load_any


def run(arg):
    parts = arg.split(":")
    sym = parts[0]
    pine3.DUMP = "dump" in parts
    slip = next((float(p[4:]) for p in parts if p.startswith("slip")), 0.0)
    import mtfx
    if sym in ("USA30IDXUSD", "XAGUSD"):
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    pct = sym.endswith("USDT")
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if m1.index[0].year < 2018 else m1.index[int(len(m1) * 0.7)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, flush=True)
    base = m1[["open", "high", "low", "close", "volume"]]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    for tf in ("15min", "1h", "4h", "1D"):
        b = base.resample(tf).agg(agg).dropna()
        b = b[b.volume > 0]
        if len(b) < 400:
            continue
        o, h, l, c, v = (b[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close", "volume"))
        idx = b.index
        cost = (np.full(len(c), 0.0008) if pct else ACOST[sym] / c) + 2 * slip / 100
        n = len(c)
        # ---------------- PVB
        for P in (20, 60, 120):
            hh = pd.Series(h).rolling(P).max().shift(1).to_numpy()
            ll = pd.Series(l).rolling(P).min().shift(1).to_numpy()
            vv = pd.Series(v).rolling(P).max().shift(1).to_numpy()
            for T in (100, 200):
                sma = pd.Series(c).rolling(T).mean().to_numpy()
                below = c < sma
                above = c > sma
                for K in (3, 5):
                    bk = pd.Series(below).rolling(K).sum().to_numpy() == K
                    ak = pd.Series(above).rolling(K).sum().to_numpy() == K
                    for mode in ("long", "short", "both"):
                        ent, sd, ret = [], [], []
                        i = T
                        while i < n - 1:
                            side = 0
                            if mode != "short" and c[i] > hh[i] and v[i] > vv[i] and c[i] > sma[i]:
                                side = 1
                            elif mode != "long" and c[i] < ll[i] and v[i] > vv[i] and c[i] < sma[i]:
                                side = -1
                            if not side:
                                i += 1
                                continue
                            j = i + 1
                            while j < n - 1 and not ((side == 1 and bk[j]) or (side == -1 and ak[j])):
                                j += 1
                            ent.append(i)
                            sd.append(side)
                            ret.append((side * (c[j] / c[i] - 1) - cost[i]) * 0.7)
                            i = j + 1
                        if len(ret) >= 10:
                            summary("pvb", f"{tf}|P{P}|T{T}|K{K}|{mode}", idx, np.array(ent), np.array(ret), np.array(sd), split_t)
        # ---------------- OBV A/D
        rng = np.where(h - l > 0, h - l, np.nan)
        pts = np.nan_to_num(v * (c - np.r_[c[0], c[:-1]]) / rng)
        allp = np.cumsum(pts)
        for N in (10, 20, 50):
            e = pd.Series(allp).ewm(span=N, adjust=False).mean().to_numpy()
            up = (allp > e) & (np.r_[False, allp[:-1] <= e[:-1]])
            dn = (allp < e) & (np.r_[False, allp[:-1] >= e[:-1]])
            rising = allp > np.r_[allp[0], allp[:-1]]
            falling = allp < np.r_[allp[0], allp[:-1]]
            lowp = np.r_[l[0], l[:-1]]
            lg = up & (c > o) & rising
            for xv in ("orig", "simple"):
                sh = dn & (c < o) & falling & (c < lowp) if xv == "orig" else dn
                ent, ret = [], []
                i = N
                while i < n - 1:
                    if not lg[i]:
                        i += 1
                        continue
                    j = i + 1
                    while j < n - 1 and not sh[j]:
                        j += 1
                    ent.append(i)
                    ret.append(c[j] / c[i] - 1 - cost[i])
                    i = j + 1
                if len(ret) >= 10:
                    summary("obv", f"{tf}|N{N}|{xv}", idx, np.array(ent), np.array(ret), np.ones(len(ret), np.int64), split_t)
