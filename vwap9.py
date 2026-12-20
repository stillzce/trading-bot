"""20.12: VWAP + 9 EMA (інтрадей, «2 лінії, 3 правила»). Режим vwap9:SYM.
Правила з картинок:
  BUY  — EMA9 перетнула VWAP знизу вгору + свічка закрилась вище EMA9 (вхід по закриттю);
  HOLD — поки свічки закриваються вище EMA9;
  EXIT — свічка закрилась нижче EMA9 (вихід по закриттю). Шорт — дзеркально.
  CHOP — обидві лінії пласкі й постійно перетинаються → не торгуємо.
Деталі тесту:
  anchor = day (VWAP з 00:00 UTC, торгуємо 07:00–20:00 UTC) або ny (VWAP з 09:30 NY, торгуємо 09:30–16:00 NY);
  ТФ 5 хв і 15 хв; перетин дійсний, поки EMA9 по той бік VWAP, але не довше 3 свічок;
  chop = none / x3 (пропуск, якщо за останні 30 свічок було ≥ 3 перетинів EMA/VWAP) /
         slope (пропуск, якщо нахил VWAP за 10 свічок < 0,1 ATR);
  stop = none (лише правило) / atr1 (додатковий жорсткий стоп 1 ATR(14));
  усе закривається в кінці сесії; одна угода одночасно.
  Результат — у ATR(14) на момент входу, мінус витрати.
Контроль: на кожну угоду — випадкова свічка тієї ж сесії, випадковий бік, той самий вихід по EMA9.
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
    rng = np.random.default_rng(3)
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
        e9 = M.ema(c, 9)
        pc = np.r_[c[0], c[:-1]]
        A = M.rma(np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))), 14)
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
            pv = pd.Series(tp * v).groupby(g).cumsum().to_numpy()
            vv = pd.Series(v).groupby(g).cumsum().to_numpy()
            vw = pv / vv
            newsess = np.r_[True, key[1:] != key[:-1]]
            # останній бар сесії (для примусового виходу)
            last = np.r_[key[1:] != key[:-1], True] | np.r_[trade[1:] == False, True]
            # перетини EMA/VWAP усередині сесії
            dif = np.sign(e9 - vw)
            x = (dif != np.r_[0, dif[:-1]]) & ~newsess & trade
            xcnt = pd.Series(x.astype(int)).rolling(30, min_periods=1).sum().to_numpy()
            lastx = np.maximum.accumulate(np.where(x, np.arange(n), -10 ** 9))
            slope = np.abs(vw - np.r_[np.full(10, np.nan), vw[:-10]])
            for chop in ("none", "x3", "slope"):
                for stop in ("none", "atr1"):
                    res, rnd, yrs, te = [], [], [], []
                    i = 0
                    while i < n - 1:
                        if not trade[i] or last[i] or newsess[i]:
                            i += 1
                            continue
                        side = 0
                        if dif[i] > 0 and i - lastx[i] <= 3 and c[i] > e9[i]:
                            side = 1
                        elif dif[i] < 0 and i - lastx[i] <= 3 and c[i] < e9[i]:
                            side = -1
                        if side == 0 or not np.isfinite(A[i]) or A[i] <= 0:
                            i += 1
                            continue
                        if chop == "x3" and xcnt[i] >= 3:
                            i += 1
                            continue
                        if chop == "slope" and not (slope[i] >= 0.1 * A[i]):
                            i += 1
                            continue

                        def sim(k0, s, e):
                            st = e - s * A[k0] if stop == "atr1" else None
                            k = k0 + 1
                            while k < n:
                                if st is not None and (l[k] <= st if s == 1 else h[k] >= st):
                                    return (st - e) * s, k
                                if (c[k] - e9[k]) * s < 0 or last[k]:
                                    return (c[k] - e) * s, k
                                k += 1
                            return (c[n - 1] - e) * s, n - 1

                        pnl, k = sim(i, side, c[i])
                        cst = costf(sym, c[i])
                        res.append((pnl - cst) / A[i])
                        # контроль у тій же сесії
                        s0 = i
                        while s0 > 0 and not newsess[s0]:
                            s0 -= 1
                        s1 = i
                        while s1 < n - 1 and not last[s1]:
                            s1 += 1
                        if s1 - 1 > s0 + 1:
                            kr = int(rng.integers(s0 + 1, s1))
                            sr = int(rng.choice([1, -1]))
                            p2, _ = sim(kr, sr, c[kr])
                            rnd.append((p2 - costf(sym, c[kr])) / A[kr] if A[kr] > 0 else 0.0)
                        yrs.append(int(yr[i]))
                        te.append(int(idx[i] >= split_t))
                        i = k + 1
                    r = np.array(res)
                    if len(r) < 10:
                        continue
                    te = np.array(te); yrs = np.array(yrs)
                    w, ls = r[r > 0].sum(), -r[r <= 0].sum()
                    print("AG", json.dumps({"sym": sym, "tf": tf, "anchor": anchor, "chop": chop, "stop": stop, "n": len(r),
                                            "win": round(float((r > 0).mean()), 3), "avg": round(float(r.mean()), 4),
                                            "PF": round(float(w / ls), 3) if ls > 0 else None,
                                            "tr": round(float(r[te == 0].mean()), 4), "te": round(float(r[te == 1].mean()), 4),
                                            "rnd": round(float(np.mean(rnd)), 4) if rnd else None,
                                            "yr": {str(y): round(float(r[yrs == y].mean()), 3) for y in np.unique(yrs)}},
                                           separators=(",", ":")), flush=True)
