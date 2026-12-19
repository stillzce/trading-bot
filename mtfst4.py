"""19.12 (2): сигнал «дно по ТФ + Supertrend» — три перевірки за один прохід. Режим mtfst4:SYM.
1) FADE — після сигналу торгуємо в бік дна: ціль = дно, стоп = вхід + k·R з іншого боку (k = 1, 2, 3),
   вихід за часом через 50 або 200 свічок базового ТФ. Поруч — випадковий вхід (та сама частка стопу).
2) WAIT — чекаємо повернення ціни в нижню чверть ходу (≤ дно + 0,25R) протягом 50 свічок, далі вхід у бік сигналу:
   rc  — закриття вище high свічки, що торкнулась зони; fv — завершився FVG у бік сигналу.
   Стоп = мінімум від сигналу до входу. Супровід — 9 варіантів з mtfst3, поруч випадковий близнюк.
3) FEATURES — ознаки сигналу для пошуку «що спільного у прибуткових».
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import mtfst2 as M
from mtfst3 import exits
from wtx import load_any


@njit(cache=True)
def fade(h, l, c, k, e, tgt, side, ksl, maxb, cost):
    """side — бік СИГНАЛУ; торгуємо проти: ціль tgt (дно), стоп e + side*ksl*R. Результат у R фейду."""
    R = abs(e - tgt)
    stop = e + side * ksl * R
    Rf = ksl * R
    n = len(c)
    end = min(n - 1, k + maxb)
    for i in range(k + 1, end + 1):
        if (side == 1 and h[i] >= stop) or (side == -1 and l[i] <= stop):
            return -1.0 - cost / Rf
        if (side == 1 and l[i] <= tgt) or (side == -1 and h[i] >= tgt):
            return R / Rf - cost / Rf
    return (e - c[end]) * side / Rf - cost / Rf


@njit(cache=True)
def wait_entry(h, l, c, k, e, ext, side, mode):
    """Повертає (bar, entry, stop) або (-1, 0, 0)."""
    n = len(c)
    R = abs(e - ext)
    zone = ext + side * 0.25 * R
    t = -1
    ex = ext
    for i in range(k + 1, min(n - 1, k + 50) + 1):
        ex = min(ex, l[i]) if side == 1 else max(ex, h[i])
        if t < 0:
            if (side == 1 and l[i] <= zone) or (side == -1 and h[i] >= zone):
                t = i
            continue
        if i - t > 20:
            break
        if mode == 0:
            ok = (c[i] > h[t]) if side == 1 else (c[i] < l[t])
        else:
            ok = (l[i] > h[i - 2]) if side == 1 else (h[i] < l[i - 2])
        if ok:
            if (c[i] - ex) * side > 0:
                return i, c[i], ex
            return -1, 0.0, 0.0
    return -1, 0.0, 0.0


def run(arg):
    sym = arg.split(":")[0]
    if sym == "DEUIDXEUR":
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]].astype(np.float64)
    n = len(m1)
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    h1, l1, c1 = m1["high"].to_numpy(), m1["low"].to_numpy(), m1["close"].to_numpy()
    D = [M.tf_data(m1, tf) for tf in M.TFS]
    ar = np.arange(n)
    cbs = [(np.searchsorted(d[5], ar, side="right") - 1).astype(np.int64) for d in D]
    try:
        from numba.typed import List
    except Exception:
        List = list
    tl = lambda q: List([d[q] for d in D])
    CB = List(cbs)
    tps = np.array(M.TP)
    split_t = m1.index[int(n * 0.7)]
    rng = np.random.default_rng(17)
    cost = M.COST[sym]
    for side in (1, -1):
        ii, jj, ee, ss, dd = M.scan(n, l1, h1, CB, tl(0), tl(1), tl(2), tl(3), tl(4), side)
        for i, j, e, s, dp in zip(ii, jj, ee, ss, dd):
            tf = M.TFS[j]
            h, l, c, wt, st, iend, atr, ema200 = D[j]
            k = int(cbs[j][i])
            if k < 520 or k > len(c) - 3:
                continue
            R = abs(e - s)
            lo_, hi_ = max(520, k - 2000), min(len(c) - 2, k + 2000)
            k2 = int(rng.integers(lo_, hi_))
            e2 = c[k2]; s2 = e2 - side * (R / e) * e2
            row = {"tf": tf, "s": side, "te": int(m1.index[i] >= split_t), "t": str(m1.index[i])[:16]}
            # --- 1) FADE
            fz, fr = [], []
            for ksl in (1.0, 2.0, 3.0):
                for mb in (50, 200):
                    fz.append(round(float(fade(h, l, c, k, e, s, side, ksl, mb, cost)), 3))
                    fr.append(round(float(fade(h, l, c, k2, e2, s2, side, ksl, mb, cost)), 3))
            row["fz"], row["fzr"] = fz, fr
            # --- 2) WAIT
            for mode, nm in ((0, "rc"), (1, "fv")):
                b, we, ws = wait_entry(h, l, c, k, e, s, side, mode)
                if b < 0:
                    row[nm] = None
                    continue
                Rw = abs(we - ws)
                xs = exits(h, l, c, st, atr, int(b), we, ws, side, 200) - cost / Rw
                k3 = int(rng.integers(lo_, hi_))
                e3 = c[k3]; s3 = e3 - side * (Rw / we) * e3
                xr = exits(h, l, c, st, atr, k3, e3, s3, side, 200) - cost / abs(e3 - s3)
                row[nm] = [round(float(x), 3) for x in xs]
                row[nm + "_r"] = [round(float(x), 3) for x in xr]
            # --- 3) FEATURES + результат початкового входу
            orig = exits(h, l, c, st, atr, k, e, s, side, 200) - cost / R
            row["orig"] = [round(float(x), 3) for x in orig]
            jh = min(j + 2, len(D) - 1)
            kh = int(cbs[jh][i])
            seg = l[k - 100:k + 1] if side == 1 else h[k - 100:k + 1]
            kb = int(np.argmin(seg) if side == 1 else np.argmax(seg))
            row["f"] = {
                "dep": int(dp), "hr": int(m1.index[i].hour), "dow": int(m1.index[i].dayofweek),
                "wtmin": round(float(np.min(wt[k - 30:k + 1] * side)), 1),
                "wt_now": round(float(wt[k] * side), 1),
                "R_atr": round(float(R / atr[k]), 2),
                "body_atr": round(float((c[k] - c[k - 1]) * side / atr[k]), 2),
                "atr_reg": round(float(atr[k] / np.mean(atr[k - 500:k])), 2),
                "ema_d": round(float((c[k] - ema200[k]) * side / atr[k]), 2),
                "bars_bot": int(100 - kb),
                "wt_htf": round(float(D[jh][3][kh] * side), 1) if kh > 30 else 0.0,
                "st_htf": int(D[jh][4][kh] * side) if kh > 30 else 0,
                "mom20": round(float((c[k] - c[k - 20]) * side / atr[k]), 2),
                "cR": round(cost / R, 3),
            }
            print("SG", json.dumps(row, separators=(",", ":")))
