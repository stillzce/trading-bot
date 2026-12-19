"""Ідея Богдана 19.12: сигнал «дно по всіх ТФ + Supertrend» (як у mtfst), але з різним супроводом угоди.
Режим mtfst3:SYM. Для кожного сигналу і для «випадкового близнюка» (випадкова свічка того ж ТФ поруч, той самий бік,
той самий стоп у % від ціни) рахуємо R угоди (після витрат) для варіантів виходу на свічках базового ТФ:
  tp2, tp3          — фіксований тейк 2R / 3R;
  st                — вихід на закритті, коли Supertrend базового ТФ розвернувся проти;
  be_st             — після +1R стоп у беззбиток, далі як st;
  fvg               — стоп підтягується під кожен новий FVG у наш бік на базовому ТФ (низ гепу), вихід на дотику;
  be_fvg            — те саме + беззбиток після +1R;
  ch3               — трейлінг: найвищий high від входу − 3 ATR(14);
  p1_fvg / p2_fvg   — половина на +1R / +2R, решта — fvg-трейлінг (після часткового стоп у беззбиток).
Ліміт 200 свічок базового ТФ — вихід на закритті. Стоп перевіряється першим (консервативно).
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import mtfst2 as M
from wtx import load_any

VAR = ("tp2", "tp3", "st", "be_st", "fvg", "be_fvg", "ch3", "p1_fvg", "p2_fvg")


@njit(cache=True)
def exits(h, l, c, st, atr, k, e, stop0, side, maxb):
    out = np.zeros(9)
    n = len(c)
    R = (e - stop0) * side
    for v in range(9):
        stop = stop0
        be = False
        half = 0.0      # зафіксована частина (у R, вагою 0.5)
        part = False
        hh = e
        res = np.nan
        end = min(n - 1, k + maxb)
        for i in range(k + 1, end + 1):
            lo = l[i] if side == 1 else -h[i]
            hi = h[i] if side == 1 else -l[i]
            sp = stop * side
            if lo <= sp:
                px = stop
                r = (px - e) * side / R
                res = (0.5 * half + 0.5 * r) if part else r
                break
            fav = (hi - e * side) / R
            if v == 0 and fav >= 2:
                res = 2.0; break
            if v == 1 and fav >= 3:
                res = 3.0; break
            if (v == 7 and not part and fav >= 1) or (v == 8 and not part and fav >= 2):
                part = True; half = 1.0 if v == 7 else 2.0
                stop = e if (stop - e) * side < 0 else stop
            if (v == 3 or v == 5) and not be and fav >= 1:
                be = True
                if (stop - e) * side < 0:
                    stop = e
            # оновлення на закритті свічки
            if v == 2 or v == 3:
                if st[i] == -side:
                    r = (c[i] - e) * side / R
                    res = r; break
            if v == 4 or v == 5 or v == 7 or v == 8:
                if i >= 2:
                    if side == 1 and l[i] > h[i - 2]:
                        if h[i - 2] > stop:
                            stop = h[i - 2]
                    if side == -1 and h[i] < l[i - 2]:
                        if l[i - 2] < stop:
                            stop = l[i - 2]
            if v == 6:
                hh = max(hh, h[i]) if side == 1 else min(hh, l[i])
                cand = hh - side * 3 * atr[i]
                if (cand - stop) * side > 0:
                    stop = cand
        if np.isnan(res):
            r = (c[end] - e) * side / R
            res = (0.5 * half + 0.5 * r) if part else r
        out[v] = res
    return out


def run(arg):
    sym = arg.split(":")[0]
    if sym == "DEUIDXEUR":
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]].astype(np.float64)
    n = len(m1)
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    h1, l1 = m1["high"].to_numpy(), m1["low"].to_numpy()
    D = [M.tf_data(m1, tf) for tf in M.TFS]
    ar = np.arange(n)
    cbs = [(np.searchsorted(d[5], ar, side="right") - 1).astype(np.int64) for d in D]
    try:
        from numba.typed import List
    except Exception:
        List = list
    tl = lambda k: List([d[k] for d in D])
    CB = List(cbs)
    split_t = m1.index[int(n * 0.7)]
    rng = np.random.default_rng(11)
    cost = M.COST[sym]
    agg = {}
    for side in (1, -1):
        ii, jj, ee, ss, dd = M.scan(n, l1, h1, CB, tl(0), tl(1), tl(2), tl(3), tl(4), side)
        for i, j, e, s, dp in zip(ii, jj, ee, ss, dd):
            tf = M.TFS[j]
            h, l, c, wt, st, iend, atr, _ = D[j]
            k = int(cbs[j][i])
            R = abs(e - s)
            sig = exits(h, l, c, st, atr, k, e, s, side, 200) - cost / R
            # випадковий близнюк: та сама частка стопу, випадкова свічка ±2000
            lo_, hi_ = max(30, k - 2000), min(len(c) - 2, k + 2000)
            if hi_ <= lo_:
                continue
            k2 = int(rng.integers(lo_, hi_))
            e2 = c[k2]; s2 = e2 - side * (R / e) * e2
            rnd = exits(h, l, c, st, atr, k2, e2, s2, side, 200) - cost / abs(e2 - s2)
            te = int(m1.index[i] >= split_t)
            key = (tf, te)
            a = agg.setdefault(key, [[], []])
            a[0].append(sig); a[1].append(rnd)
            print("SG", json.dumps({"tf": tf, "s": side, "te": te, "dep": int(dp), "hr": int(m1.index[i].hour),
                                    "sig": [round(float(x), 3) for x in sig], "rnd": [round(float(x), 3) for x in rnd]},
                                   separators=(",", ":")))
    for (tf, te), (a, b) in sorted(agg.items()):
        a, b = np.array(a), np.array(b)
        print("AG", json.dumps({"sym": sym, "tf": tf, "te": te, "n": len(a),
                                "sig": dict(zip(VAR, [round(float(x), 3) for x in a.mean(0)])),
                                "rnd": dict(zip(VAR, [round(float(x), 3) for x in b.mean(0)]))}), flush=True)
