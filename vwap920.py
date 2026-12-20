"""20.12 (2): VWAP + 9 EMA + 20 EMA, відкат у тренді (типовий варіант; на скрінах дані лише умови). Режим vwap920:SYM.
  Тренд: ціна (закриття) вище VWAP і EMA9 > EMA20 (шорт — дзеркально).
  Відкат: за останні 3 свічки лоу торкався EMA9.
  Вхід: свічка закрилась вище EMA9 і вище попереднього закриття, тренд виконано (вхід по закриттю).
  Стоп: мінімум 3 останніх свічок − спред.
  Вихід: ema20 — закриття нижче EMA20 (або стоп); 2R — тейк 2R (або стоп).
  Усе закривається в кінці сесії; одна угода одночасно.
  anchor = day (VWAP з 00:00 UTC, торгуємо 07–20 UTC) / ny (VWAP з 09:30 NY, торгуємо 09:30–16:00 NY). ТФ 5 і 15 хв.
  Результат у R після витрат. Контроль: випадкова свічка тієї ж сесії, випадковий бік, той самий ризик і вихід.
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M


def costf(sym, px):
    return px * 0.0012 if sym.endswith("USDT") else M.COST[sym]


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    rng = np.random.default_rng(5)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    for tf in ("5min", "15min"):
        b = m1.resample(tf).agg(agg).dropna()
        o, h, l, c, v = (b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
        v = np.where(v > 0, v, 1.0)
        idx = b.index
        ny = idx.tz_convert("America/New_York")
        n = len(c)
        split_t = idx[int(n * 0.7)]
        tp = (h + l + c) / 3
        e9, e20 = M.ema(c, 9), M.ema(c, 20)
        yr = idx.year.to_numpy()
        for anchor in ("day", "ny"):
            if anchor == "day":
                key = idx.floor("1D").asi8
                hh = idx.hour.to_numpy()
                trade = (hh >= 7) & (hh < 20)
            else:
                mn = (ny.hour * 60 + ny.minute).to_numpy()
                trade = (mn >= 570) & (mn < 960)
                key = np.where(trade, ny.normalize().asi8, -1)
            g = pd.Series(key)
            vw = pd.Series(tp * v).groupby(g).cumsum().to_numpy() / pd.Series(v).groupby(g).cumsum().to_numpy()
            newsess = np.r_[True, key[1:] != key[:-1]]
            last = np.r_[key[1:] != key[:-1], True] | np.r_[~trade[1:], True]
            sidx = np.maximum.accumulate(np.where(newsess, np.arange(n), 0))   # початок сесії
            touch_u = pd.Series((l <= e9).astype(int)).rolling(3, min_periods=1).max().to_numpy() > 0
            touch_d = pd.Series((h >= e9).astype(int)).rolling(3, min_periods=1).max().to_numpy() > 0
            lo3 = pd.Series(l).rolling(3, min_periods=1).min().to_numpy()
            hi3 = pd.Series(h).rolling(3, min_periods=1).max().to_numpy()
            for ex in ("ema20", "2R"):
                res, rnd, yrs, te = [], [], [], []

                def sim(k0, s, e, st):
                    R = abs(e - st)
                    k = k0 + 1
                    while k < n:
                        if (l[k] <= st) if s == 1 else (h[k] >= st):
                            return -1.0, k
                        if ex == "2R" and ((h[k] >= e + 2 * R) if s == 1 else (l[k] <= e - 2 * R)):
                            return 2.0, k
                        if (ex == "ema20" and (c[k] - e20[k]) * s < 0) or last[k]:
                            return (c[k] - e) * s / R, k
                        k += 1
                    return (c[n - 1] - e) * s / R, n - 1

                i = 1
                while i < n - 1:
                    if not trade[i] or last[i] or i - sidx[i] < 3:
                        i += 1
                        continue
                    side = 0
                    if c[i] > vw[i] and e9[i] > e20[i] and touch_u[i] and c[i] > e9[i] and c[i] > c[i - 1]:
                        side = 1
                    elif c[i] < vw[i] and e9[i] < e20[i] and touch_d[i] and c[i] < e9[i] and c[i] < c[i - 1]:
                        side = -1
                    if side == 0:
                        i += 1
                        continue
                    cst = costf(sym, c[i])
                    st = lo3[i] - cst if side == 1 else hi3[i] + cst
                    R = abs(c[i] - st)
                    if R <= 0:
                        i += 1
                        continue
                    r, k = sim(i, side, c[i], st)
                    res.append(r - cst / R)
                    s1 = i
                    while s1 < n - 1 and not last[s1]:
                        s1 += 1
                    s0 = sidx[i]
                    if s1 - 1 > s0 + 3:
                        kr = int(rng.integers(s0 + 3, s1))
                        sr = int(rng.choice([1, -1]))
                        Rr = R / c[i] * c[kr]
                        r2, _ = sim(kr, sr, c[kr], c[kr] - sr * Rr)
                        rnd.append(r2 - costf(sym, c[kr]) / Rr)
                    yrs.append(int(yr[i])); te.append(int(idx[i] >= split_t))
                    i = k + 1
                r = np.array(res)
                if len(r) < 10:
                    continue
                te = np.array(te); yrs = np.array(yrs)
                w, ls = r[r > 0].sum(), -r[r <= 0].sum()
                print("AG", json.dumps({"sym": sym, "tf": tf, "anchor": anchor, "ex": ex, "n": len(r),
                                        "win": round(float((r > 0).mean()), 3), "avg": round(float(r.mean()), 4),
                                        "PF": round(float(w / ls), 3) if ls > 0 else None,
                                        "tr": round(float(r[te == 0].mean()), 4), "te": round(float(r[te == 1].mean()), 4),
                                        "rnd": round(float(np.mean(rnd)), 4) if rnd else None,
                                        "yr": {str(y): round(float(r[yrs == y].mean()), 3) for y in np.unique(yrs)}},
                                       separators=(",", ":")), flush=True)
