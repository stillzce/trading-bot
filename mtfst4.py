"""Сигнал «дно по всіх ТФ + Supertrend» (mtfst2.scan) — три нові питання (19.12):
1) fade — торгуємо ПОВЕРНЕННЯ до дна: після сигналу входимо проти нього, тейк = дно, стоп = вхід + k·R, вихід за часом;
2) rtfvg — чекаємо повернення ціни до дна (≤ 0,3R від нього), потім перший FVG у бік сигналу на базовому ТФ → вхід на
   закритті цієї свічки, стоп під найнижчою ціною від сигналу; виходи tp2 / tp3 / fvg-трейлінг; + випадковий близнюк;
3) фічі кожного сигналу (для пошуку спільного у прибуткових угодах).
Режим mtfst4:SYM. Друк SG-рядків.
"""
import json

import numpy as np
from numba import njit

import mtfst2 as M
from mtfst3 import exits
from wtx import load_any

KS = (1.0, 1.5, 2.0, 3.0)
MB = (20, 50)


@njit(cache=True)
def fade(h, l, c, k, e, ext, side, km, maxb):
    """Угода проти сигналу. side — бік СИГНАЛУ. Повертає результат у R угоди (ризик = km·R)."""
    R = (e - ext) * side
    sl = e + side * km * R
    n = len(c)
    end = min(n - 1, k + maxb)
    for i in range(k + 1, end + 1):
        if (side == 1 and h[i] >= sl) or (side == -1 and l[i] <= sl):
            return -1.0
        if (side == 1 and l[i] <= ext) or (side == -1 and h[i] >= ext):
            return 1.0 / km
    return (e - c[end]) * side / (km * R)


@njit(cache=True)
def rtfvg(h, l, c, k, e, ext, side, W):
    """Повертає (індекс входу або -1, вхід, стоп)."""
    R = (e - ext) * side
    n = len(c)
    lowest = ext
    touched = -1
    for i in range(k + 1, min(n - 1, k + W) + 1):
        if side == 1:
            lowest = min(lowest, l[i])
            if touched < 0:
                if l[i] <= ext + 0.3 * R:
                    touched = i
                elif h[i] >= e + 2 * R:
                    return -1, 0.0, 0.0
            elif l[i] > h[i - 2] and c[i] > lowest:
                return i, c[i], lowest
        else:
            lowest = max(lowest, h[i])
            if touched < 0:
                if h[i] >= ext - 0.3 * R:
                    touched = i
                elif l[i] <= e - 2 * R:
                    return -1, 0.0, 0.0
            elif h[i] < l[i - 2] and c[i] < lowest:
                return i, c[i], lowest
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
    h1, l1, c1 = (m1[k].to_numpy() for k in ("high", "low", "close"))
    D = [M.tf_data(m1, tf) for tf in M.TFS]
    ar = np.arange(n)
    cbs = [(np.searchsorted(d[5], ar, side="right") - 1).astype(np.int64) for d in D]
    try:
        from numba.typed import List
    except Exception:
        List = list
    tl = lambda k: List([d[k] for d in D])
    CB = List(cbs)
    tps = np.array(M.TP)
    split_t = m1.index[int(n * 0.7)]
    rng = np.random.default_rng(17)
    cost = M.COST[sym]
    for side in (1, -1):
        ii, jj, ee, ss, dd = M.scan(n, l1, h1, CB, tl(0), tl(1), tl(2), tl(3), tl(4), side)
        for i, j, e, s, dp in zip(ii, jj, ee, ss, dd):
            tf = M.TFS[j]
            h, l, c, wt, st, iend, atr, ema = D[j]
            k = int(cbs[j][i])
            if k < 520 or k > len(c) - 3:
                continue
            R = abs(e - s)
            # --- фічі
            w30 = wt[k - 30:k + 1]
            lowbar = int(np.argmin(l[k - 100:k + 1]) if side == 1 else np.argmax(h[k - 100:k + 1]))
            def wt_of(jj_):
                kk = cbs[jj_][i]
                return round(float(D[jj_][3][kk]) * side, 1) if kk >= 30 else None
            F = dict(sym=sym, tf=tf, s=side, te=int(m1.index[i] >= split_t), t=str(m1.index[i])[:16],
                     dep=int(dp), hr=int(m1.index[i].hour), wd=int(m1.index[i].dayofweek),
                     r_atr=round(R / atr[k], 2), vol=round(float(atr[k] / np.median(atr[k - 500:k])), 2),
                     ema_d=round(float((c[k] - ema[k]) / atr[k] * side), 2),
                     wt_e=round(float(wt[k] * side), 1), wt_min=round(float(w30.min() if side == 1 else -w30.max()), 1),
                     age=100 - lowbar, mom=round(float((c[k] - c[k - 1]) / atr[k] * side), 2),
                     wt_h1=wt_of(6), wt_h4=wt_of(8), wt_m15=wt_of(4), cR=round(cost / R, 3))
            # --- результат прямого сигналу (досяжність до стопу)
            mx, _, _, reach = M.measure(int(i), e, s, side, 200 * tf, h1, l1, n, tps)
            F["reach"] = [int(x) for x in reach]
            F["mfe"] = round(float(mx), 2)
            # --- fade
            F["fade"] = {f"{km}_{mb}": round(float(fade(h, l, c, k, e, s, side, km, mb) - cost / (km * R)), 3)
                         for km in KS for mb in MB}
            # --- повернення до дна + FVG
            ki, e2, s2 = rtfvg(h, l, c, k, e, s, side, 40)
            if ki >= 0 and (e2 - s2) * side > 0:
                r2 = abs(e2 - s2)
                F["rt"] = [round(float(x), 3) for x in exits(h, l, c, st, atr, ki, e2, s2, side, 200)[[0, 1, 4, 7]] - cost / r2]
                F["rt_r"] = round(r2 / R, 2)
                lo_, hi_ = max(30, ki - 2000), min(len(c) - 2, ki + 2000)
                k3 = int(rng.integers(lo_, hi_))
                e3 = c[k3]; s3 = e3 - side * (r2 / e2) * e3
                F["rt_rnd"] = [round(float(x), 3) for x in exits(h, l, c, st, atr, k3, e3, s3, side, 200)[[0, 1, 4, 7]] - cost / abs(e3 - s3)]
            print("SG", json.dumps(F, separators=(",", ":")))
    print("DONE", sym, flush=True)
