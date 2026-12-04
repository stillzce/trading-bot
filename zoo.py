"""«Зоопарк» стратегій: сотні комбінацій класичних і SMC-сигналів × ТФ × фільтри × стопи/тейки.
Режим zoo:SYM. Друкує ZOO <ключ> <по роках 2020…2026: n,sumR,wins,grossW,grossL> — агреговано, без угод.
Вхід — по закриттю сигнальної свічки. Стоп = k × ATR(14), тейк = RR × стоп або вихід за часом.
Перевірка стопу і тейку по максимуму/мінімуму наступних свічок; якщо обидва в одній свічці — рахуємо стоп."""
import json
import time

import numpy as np
import pandas as pd

from bt4 import resample
from wtx import load_any

TFS = {"5m": 5, "15m": 15, "1H": 60, "4H": 240}
MAXH = {"5m": 288, "15m": 192, "1H": 120, "4H": 60}
YEARS = list(range(2020, 2027))
KS = (1.0, 1.5, 2.0)
RRS = (1.0, 1.5, 2.0, 3.0, 0.0)  # 0 — без тейку, вихід за часом


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = rma(np.maximum(d, 0), n), rma(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + up / np.where(dn == 0, 1e-12, dn))


def xup(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a > b) & (np.r_[np.nan, a[:-1]] <= np.r_[np.nan, b[:-1]])


def supertrend(h, l, c, atr, mult):
    n = len(c)
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fu, fl = ub.copy(), lb.copy()
    d = np.ones(n)
    for i in range(1, n):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == -1 and c[i] > fu[i - 1]:
            d[i] = 1
        elif d[i - 1] == 1 and c[i] < fl[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
    return d


def first_per_day(mask, day):
    out = np.zeros_like(mask)
    seen = set()
    for i in np.flatnonzero(mask):
        if day[i] not in seen:
            seen.add(day[i])
            out[i] = True
    return out


def signals(dd, d1, tf):
    """Повертає dict name -> (long_mask, short_mask)."""
    o, h, l, c, v = (dd[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    idx = dd.index
    t_close = idx + pd.Timedelta(minutes=TFS[tf])
    S = {}
    e9, e20, e21, e50, e200 = ema(c, 9), ema(c, 20), ema(c, 21), ema(c, 50), ema(c, 200)
    for a, b, nm in ((e9, e21, "ema9x21"), (e20, e50, "ema20x50"), (e50, e200, "ema50x200")):
        S[nm] = (xup(a, b), xup(b, a))
    s20, s50 = sma(c, 20), sma(c, 50)
    S["sma20x50"] = (xup(s20, s50), xup(s50, s20))
    # відкат до EMA20/EMA50 у тренді EMA200
    for e_, nm in ((e20, "pb_ema20"), (e50, "pb_ema50")):
        S[nm] = ((l <= e_) & (c > e_) & (c > e200) & (e_ > e200), (h >= e_) & (c < e_) & (c < e200) & (e_ < e200))
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr10 = rma(tr, 10)
    for p, m in ((10, 2.0), (10, 3.0)):
        d = supertrend(h, l, c, atr10, m)
        S[f"st{p}_{m:g}"] = ((d == 1) & (np.r_[1, d[:-1]] == -1), (d == -1) & (np.r_[-1, d[:-1]] == 1))
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    S["macd"] = (xup(macd, sig), xup(sig, macd))
    S["macd_zero"] = (xup(macd, sig) & (macd < 0), xup(sig, macd) & (macd > 0))
    r2, r14 = rsi(c, 2), rsi(c, 14)
    S["rsi2_mr"] = ((r2 < 10) & (c > e200), (r2 > 90) & (c < e200))
    S["rsi14_30"] = (xup(r14, np.full(n, 30.0)), xup(np.full(n, 70.0), r14))
    mid, sd = sma(c, 20), pd.Series(c).rolling(20).std().to_numpy()
    ub, lb = mid + 2 * sd, mid - 2 * sd
    S["bb_mr"] = ((np.r_[False, c[:-1] < lb[:-1]]) & (c > lb), (np.r_[False, c[:-1] > ub[:-1]]) & (c < ub))
    S["bb_break"] = (xup(c, ub), xup(lb, c))
    atr20 = rma(tr, 20)
    kc_u, kc_l = e20 + 1.5 * atr20, e20 - 1.5 * atr20
    sq = (ub < kc_u) & (lb > kc_l)
    sq_prev = np.r_[False, sq[:-1]]
    S["squeeze"] = (sq_prev & ~sq & (c > ub), sq_prev & ~sq & (c < lb))
    for p in (20, 55):
        hh = pd.Series(h).rolling(p).max().shift(1).to_numpy()
        ll = pd.Series(l).rolling(p).min().shift(1).to_numpy()
        S[f"donch{p}"] = (xup(c, hh), xup(ll, c))
    # денний VWAP (UTC доба)
    day = idx.floor("D").asi8
    tp = (h + l + c) / 3
    vv = np.where(v > 0, v, 1.0)
    g = pd.Series(tp * vv).groupby(day).cumsum().to_numpy() / pd.Series(vv).groupby(day).cumsum().to_numpy()
    S["vwap_x"] = (xup(c, g) & (c > e200), xup(g, c) & (c < e200))
    S["vwap_pb"] = ((l <= g) & (c > g) & (np.r_[False, c[:-1] > g[:-1]]) & (c > e200),
                    (h >= g) & (c < g) & (np.r_[False, c[:-1] < g[:-1]]) & (c < e200))
    # учорашні хай/лой: «зняття ліквідності» і повернення
    pdh = pd.Series(d1["high"].to_numpy(), index=d1.index + pd.Timedelta(days=1)).reindex(idx.floor("D")).to_numpy()
    pdl = pd.Series(d1["low"].to_numpy(), index=d1.index + pd.Timedelta(days=1)).reindex(idx.floor("D")).to_numpy()
    S["sweep_pd"] = (first_per_day((l < pdl) & (c > pdl), day), first_per_day((h > pdh) & (c < pdh), day))
    S["break_pd"] = (first_per_day(xup(c, pdh), day), first_per_day(xup(pdl, c), day))
    # азійський діапазон (00–07 UTC): зняття і повернення у 07–16 UTC
    hr = idx.hour.to_numpy()
    if TFS[tf] <= 60:
        asia = pd.DataFrame({"h": h, "l": l, "d": day})[hr < 7].groupby("d").agg(ah=("h", "max"), al=("l", "min"))
        ah = pd.Series(day).map(asia["ah"]).to_numpy()
        al = pd.Series(day).map(asia["al"]).to_numpy()
        win = (hr >= 7) & (hr < 16)
        S["sweep_asia"] = (first_per_day(win & (l < al) & (c > al), day), first_per_day(win & (h > ah) & (c < ah), day))
        S["break_asia"] = (first_per_day(win & xup(c, ah), day), first_per_day(win & xup(al, c), day))
        # ORB Лондон 07–08 UTC і Нью-Йорк 13:30–14:30 UTC
        mins = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
        for nm, a0, a1, b1 in (("orb_ldn", 420, 480, 960), ("orb_ny", 810, 870, 1200)):
            rng = pd.DataFrame({"h": h, "l": l, "d": day})[(mins >= a0) & (mins + TFS[tf] <= a1)].groupby("d").agg(rh=("h", "max"), rl=("l", "min"))
            rh = pd.Series(day).map(rng["rh"]).to_numpy()
            rl = pd.Series(day).map(rng["rl"]).to_numpy()
            w2 = (mins >= a1) & (mins < b1)
            S[nm] = (first_per_day(w2 & xup(c, rh), day), first_per_day(w2 & xup(rl, c), day))
    # FVG: повернення в свіжий FVG за 20 свічок і закриття над його низом (у бік FVG), з трендом EMA200
    for side in (1, -1):
        m = np.zeros(n, bool)
        if side == 1:
            fv = np.flatnonzero(l[2:] > h[:-2]) + 2
            for i in fv:
                top, bot = l[i], h[i - 2]
                for k in range(i + 1, min(n, i + 21)):
                    if l[k] <= top:
                        if c[k] > bot and c[k] > e200[k]:
                            m[k] = True
                        break
        else:
            fv = np.flatnonzero(h[2:] < l[:-2]) + 2
            for i in fv:
                bot, top = h[i], l[i - 2]
                for k in range(i + 1, min(n, i + 21)):
                    if h[k] >= bot:
                        if c[k] < top and c[k] < e200[k]:
                            m[k] = True
                        break
        S.setdefault("fvg_retest", [None, None])[0 if side == 1 else 1] = m
    S["fvg_retest"] = tuple(S["fvg_retest"])
    # WaveTrend «зелена точка» на дні
    import bot
    w1, w2 = (x.to_numpy() for x in bot.wavetrend(dd))
    S["wt_dot"] = (xup(w1, w2) & (w1 <= -53), xup(w2, w1) & (w1 >= 53))
    S["wt_dot_tr"] = (xup(w1, w2) & (w1 <= -40) & (c > e200), xup(w2, w1) & (w1 >= 40) & (c < e200))
    # Heikin-Ashi розворот у тренді
    hac = (o + h + l + c) / 4
    hao = np.empty(n)
    hao[0] = o[0]
    for i in range(1, n):
        hao[i] = (hao[i - 1] + hac[i - 1]) / 2
    bull = hac > hao
    S["ha_flip_tr"] = (bull & ~np.r_[True, bull[:-1]] & (c > e200), ~bull & np.r_[False, bull[:-1]] & (c < e200))
    # поглинання біля EMA50 у тренді
    S["engulf_tr"] = ((c > o) & (np.r_[0, c[:-1] < o[:-1]] > 0) & (c > np.r_[0, o[:-1]]) & (o < np.r_[0, c[:-1]]) & (l <= e50) & (c > e200),
                      (c < o) & (np.r_[0, c[:-1] > o[:-1]] > 0) & (c < np.r_[0, o[:-1]]) & (o > np.r_[0, c[:-1]]) & (h >= e50) & (c < e200))
    # inside bar breakout
    ib = (np.r_[np.inf, h[:-1]] < np.r_[np.inf, np.inf, h[:-2]]) & (np.r_[-np.inf, l[:-1]] > np.r_[-np.inf, -np.inf, l[:-2]])
    S["inside_bo"] = (ib & (c > np.r_[np.inf, h[:-1]]), ib & (c < np.r_[-np.inf, l[:-1]]))
    # стохастик з перепроданості в тренді
    lo14, hi14 = pd.Series(l).rolling(14).min().to_numpy(), pd.Series(h).rolling(14).max().to_numpy()
    k = sma(100 * (c - lo14) / np.where(hi14 - lo14 == 0, np.nan, hi14 - lo14), 3)
    dk = sma(k, 3)
    S["stoch_tr"] = (xup(k, dk) & (k < 20) & (c > e200), xup(dk, k) & (k > 80) & (c < e200))
    # фільтри
    dl = d1["close"].to_numpy()
    de50 = pd.Series(ema(dl, 50), index=d1.index + pd.Timedelta(days=1))
    kd = np.searchsorted(de50.index.values, t_close.values, side="right") - 1
    dtr = np.where(kd >= 0, de50.to_numpy()[np.clip(kd, 0, None)], np.nan)
    sess = (hr >= 7) & (hr < 20)
    F = {"none": (np.ones(n, bool), np.ones(n, bool)), "tr200": (c > e200, c < e200),
         "dtr": (c > dtr, c < dtr), "sess": (sess, sess)}
    return S, F, tr


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    m1, cost = load_any(sym)
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    d1 = resample(m1, 1440)
    for tf, mins in TFS.items():
        dd = resample(m1, mins)
        h, l, c = (dd[k].to_numpy() for k in ("high", "low", "close"))
        n = len(c)
        S, F, tr = signals(dd, d1, tf)
        atr = rma(tr, 14)
        yrs = (dd.index + pd.Timedelta(minutes=mins)).year.to_numpy()
        ok_y = (yrs >= 2020)
        maxh = MAXH[tf]
        for nm, (ml, ms) in S.items():
            for side, mask in ((1, ml), (-1, ms)):
                js = np.flatnonzero(np.asarray(mask, bool) & ok_y & (np.arange(n) > 210) & (np.arange(n) < n - 2))
                if len(js) == 0:
                    continue
                # R для кожної комбінації стоп/тейк, по кожному сигналу
                R = np.zeros((len(js), len(KS), len(RRS)))
                for q, j in enumerate(js):
                    e, a = c[j], atr[j]
                    if not (a > 0):
                        R[q] = np.nan
                        continue
                    w = slice(j + 1, min(n, j + 1 + maxh))
                    if side == 1:
                        fav, adv = h[w] - e, e - l[w]
                    else:
                        fav, adv = e - l[w], h[w] - e
                    cf, ca = np.maximum.accumulate(fav), np.maximum.accumulate(adv)
                    last = side * (c[w][-1] - e)
                    for ki, kk in enumerate(KS):
                        sd = kk * a
                        si = np.searchsorted(ca, sd, side="left")
                        fee = cost * e / sd
                        for ri, rr in enumerate(RRS):
                            if rr > 0:
                                ti = np.searchsorted(cf, rr * sd, side="left")
                                if ti < si:
                                    R[q, ki, ri] = rr - fee
                                    continue
                            R[q, ki, ri] = (-1.0 if si < len(ca) else last / sd) - fee
                jy = yrs[js]
                for fk, (fl, fs) in F.items():
                    fm = (fl if side == 1 else fs)[js]
                    if fm.sum() < 20:
                        continue
                    for ki, kk in enumerate(KS):
                        for ri, rr in enumerate(RRS):
                            rv = R[fm, ki, ri]
                            yv = jy[fm]
                            good = ~np.isnan(rv)
                            rv, yv = rv[good], yv[good]
                            out = []
                            for y in YEARS:
                                x = rv[yv == y]
                                out.append([int(len(x)), round(float(x.sum()), 1), int((x > 0).sum()),
                                            round(float(x[x > 0].sum()), 1), round(float(-x[x <= 0].sum()), 1)])
                            print("ZOO", f"{sym}|{tf}|{nm}|{side}|{fk}|{kk:g}|{rr:g}", json.dumps(out, separators=(",", ":")), flush=True)
        print("TFDONE", sym, tf, f"{time.time() - t0:.0f}c", flush=True)
    print("DONE", sym, flush=True)
