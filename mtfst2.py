"""Ідея Богдана 19.12: «дно по всіх ТФ + Supertrend на найстаршому ТФ з дном».
Режим mtfst2:SYM (розширений: фільтри, стоп із запасом, вхід на відкаті)[@YYYY-MM-DD].
Кожну хвилину дивимось на M1, M2, M3, M5, M15, M30, H1, H2, H4 (закриті свічки). Дно = WaveTrend (14/28) ≤ −60.
Базовий ТФ = найстарший ТФ, де з'явилось дно (якщо дно з'являється на ще старшому — база переходить туди).
Вхід лонг: на базовому ТФ Supertrend(10, 3) перевернувся вгору → купуємо на закритті цієї свічки.
Стоп = найнижча ціна від початку дна до входу. R = вхід − стоп. Вершини / шорти дзеркально.
Скасування: на базовому ТФ WT ≥ +60 (для лонга) або 100 свічок базового ТФ без розвороту.
Далі по M1 міряємо, скільки R ціна пройшла в наш бік, поки не зачепила стоп:
  cap  — до стопу, але не довше 200 свічок базового ТФ;
  st   — до першого зворотного розвороту Supertrend на базовому ТФ (або стопу, що раніше).
Друк: рядок SG на кожен сигнал (для розбору локально) і AG-підсумки.
"""
import json
import os

import numpy as np
import pandas as pd
from numba import njit

from wtx import load_any

TFS = (1, 2, 3, 5, 15, 30, 60, 120, 240)
TP = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
COST = {"EURUSD": 0.00009, "GBPUSD": 0.00013, "XAUUSD": 0.35, "USATECHIDXUSD": 2.0, "USA500IDXUSD": 0.7,
        "AUDUSD": 0.00012, "NZDUSD": 0.00015, "USDCAD": 0.00015, "DEUIDXEUR": 1.5}


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


@njit(cache=True)
def supertrend(h, l, c, atr, mult):
    n = len(c)
    st = np.ones(n, np.int8)
    hl2 = (h + l) / 2
    ub = hl2 + mult * atr
    lb = hl2 - mult * atr
    fu, fl, dr = ub[0], lb[0], 1
    for i in range(1, n):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if dr == 1 and c[i] < fl:
            dr = -1
        elif dr == -1 and c[i] > fu:
            dr = 1
        st[i] = dr
    return st


def tf_data(m1, tf):
    b = m1 if tf == 1 else m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    ap = (h + l + c) / 3
    esa = ema(ap, 14)
    d = ema(np.abs(ap - esa), 14)
    ci = np.nan_to_num((ap - esa) / np.where(d > 0, 0.015 * d, np.nan))
    wt = ema(ci, 28)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    st = supertrend(h, l, c, rma(tr, 10), 3.0)
    end_t = b.index + pd.Timedelta(minutes=tf) - pd.Timedelta(minutes=1)
    iend = m1.index.searchsorted(end_t, side="right") - 1
    return h, l, c, wt, st, iend.astype(np.int64), rma(tr, 14), ema(c, 200)


@njit(cache=True)
def scan(n, l1, h1, cbs, H, L, C, WT, ST, side):
    """cbs[j][i] — індекс останньої закритої свічки ТФ j на хвилині i (-1 якщо нема)."""
    nt = len(cbs)
    out_i = np.empty(200000, np.int64); out_j = np.empty(200000, np.int64)
    out_e = np.empty(200000); out_s = np.empty(200000)
    m = 0
    prev = np.full(nt, -1, np.int64)
    inz = np.zeros(nt, np.int64)
    out_d = np.empty(200000, np.int64)
    base = -1; ext = 0.0; armk = 0; dep = 0
    for i in range(n):
        if base >= 0:
            ext = min(ext, l1[i]) if side == 1 else max(ext, h1[i])
        for j in range(nt):
            k = cbs[j][i]
            if k == prev[j] or k < 30:
                prev[j] = k
                continue
            prev[j] = k
            w = WT[j][k] * side
            inz[j] = 1 if w <= -60.0 else 0
            if base >= 0:
                dep = max(dep, int(inz.sum()))
            if w <= -60.0:
                if j > base:
                    if base < 0:
                        ext = L[j][k] if side == 1 else H[j][k]
                    else:
                        ext = min(ext, L[j][k]) if side == 1 else max(ext, H[j][k])
                    if base < 0:
                        dep = int(inz.sum())
                    base = j; armk = k
            if base == j and k > armk:
                if w >= 60.0 or k - armk > 100:
                    base = -1
                elif ST[j][k] == side and ST[j][k - 1] == -side:
                    e = C[j][k]
                    if (e - ext) * side > 0 and m < 200000:
                        out_i[m] = i; out_j[m] = j; out_e[m] = e; out_s[m] = ext; out_d[m] = dep; m += 1
                    base = -1
    return out_i[:m], out_j[:m], out_e[:m], out_s[:m], out_d[:m]


@njit(cache=True)
def measure(i0, e, stp, side, capm, h1, l1, flip_i, tps):
    """MFE у R до стопу (cap хвилин) і до зворотного розвороту ST (flip_i), досяжність тейків до стопу."""
    n = len(h1)
    R = (e - stp) * side
    mx = 0.0; mx_st = -1.0
    reach = np.zeros(len(tps), np.int8)
    stopped = 0
    end = min(n - 1, i0 + capm)
    for i in range(i0 + 1, end + 1):
        adv = ((l1[i] - stp) * side <= 0) if side == 1 else ((h1[i] - stp) * side <= 0)
        fav = ((h1[i] - e) if side == 1 else (e - l1[i])) / R
        if adv:
            stopped = 1
            if mx_st < 0:
                mx_st = mx
            break
        if fav > mx:
            mx = fav
            for t in range(len(tps)):
                if mx >= tps[t]:
                    reach[t] = 1
        if mx_st < 0 and i >= flip_i:
            mx_st = mx
    if mx_st < 0:
        mx_st = mx
    return mx, mx_st, stopped, reach


@njit(cache=True)
def retest(i0, e, stp, side, waitm, capm, h1, l1, tps, frac):
    """Лімітка на відкаті: frac частки R назад до дна. Повертає (заповнено, MFE, reach)."""
    n = len(h1)
    R0 = (e - stp) * side
    lim = e - side * frac * R0
    reach = np.zeros(len(tps), np.int8)
    endw = min(n - 1, i0 + waitm)
    f = -1
    for i in range(i0 + 1, endw + 1):
        if (side == 1 and l1[i] <= lim) or (side == -1 and h1[i] >= lim):
            f = i
            break
        if (side == 1 and h1[i] >= e + R0 * 2) or (side == -1 and l1[i] <= e - R0 * 2):
            break  # пішло без нас
    if f < 0:
        return 0, 0.0, reach
    if (side == 1 and l1[f] <= stp) or (side == -1 and h1[f] >= stp):
        return 1, 0.0, reach
    mx, mxs, stopped, reach = measure(f, lim, stp, side, capm, h1, l1, n, tps)
    return 1, mx, reach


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
    D = [tf_data(m1, tf) for tf in TFS]
    ar = np.arange(n)
    cbs = [(np.searchsorted(d[5], ar, side="right") - 1).astype(np.int64) for d in D]
    try:
        from numba.typed import List
    except Exception:
        List = list
    tl = lambda k: List([d[k] for d in D])
    CB = List(cbs)
    tps = np.array(TP)
    rows = []
    split_t = m1.index[int(n * 0.7)]
    for side in (1, -1):
        ii, jj, ee, ss, dd = scan(n, l1, h1, CB, tl(0), tl(1), tl(2), tl(3), tl(4), side)
        for i, j, e, s, dp in zip(ii, jj, ee, ss, dd):
            tf = TFS[j]
            d = D[j]
            k = cbs[j][i]
            st = d[4]
            # перша свічка після входу, де ST розвернувся проти нас
            nxt = np.flatnonzero(st[k + 1:k + 2001] == -side)
            flip_i = int(d[5][k + 1 + nxt[0]]) if len(nxt) else n
            mx, mxs, stopped, reach = measure(int(i), e, s, side, 200 * tf, h1, l1, flip_i, tps)
            R = abs(e - s)
            atr = d[6][k]
            ext = {}
            for kb in (0.5, 1.0):
                s2 = s - side * kb * atr
                m2, _, _, rc2 = measure(int(i), e, s2, side, 200 * tf, h1, l1, flip_i, tps)
                ext[f"b{kb}"] = [int(x) for x in rc2]
                ext[f"cRb{kb}"] = round(COST[sym] / abs(e - s2), 3)
            for fr in (0.5,):
                fl, m3, rc3 = retest(int(i), e, s, side, 20 * tf, 200 * tf, h1, l1, tps, fr)
                ext["rt_f"] = int(fl); ext["rt"] = [int(x) for x in rc3]
            def side_of(jj_):
                dj = D[jj_]; kk = cbs[jj_][i]
                return int(np.sign(c1[i] - dj[7][kk]) * side) if kk >= 200 else 0
            ext.update(dep=int(dp), trb=side_of(j), trh1=side_of(6), trh4=side_of(8), hr=int(m1.index[i].hour))
            rows.append(dict(**ext, tf=tf, side=side, t=str(m1.index[i])[:16], r_bp=round(R / e * 1e4, 2), cR=round(COST[sym] / R, 3),
                             mfe=round(mx, 2), mfe_st=round(mxs, 2), stop=int(stopped), reach=[int(x) for x in reach],
                             te=int(m1.index[i] >= split_t)))
    print("NSIG", sym, len(rows), flush=True)
    for r in rows:
        print("SG", json.dumps(r, separators=(",", ":")))
    df = pd.DataFrame(rows)
    if df.empty:
        return
    for tf, g in df.groupby("tf"):
        rc = np.array(g.reach.tolist())
        p = rc.mean(0)
        ev = [round(float(np.mean(rc[:, t] * TP[t] - (1 - rc[:, t]) - g.cR)), 3) for t in range(len(TP))]
        print("AG", json.dumps(dict(sym=sym, tf=int(tf), n=len(g), mfe_mean=round(g.mfe.mean(), 2), mfe_med=round(g.mfe.median(), 2),
                                    mfe_st_mean=round(g.mfe_st.mean(), 2), mfe_st_med=round(g.mfe_st.median(), 2),
                                    cR_med=round(g.cR.median(), 3), p_tp=[round(float(x), 3) for x in p], ev=ev), ensure_ascii=False), flush=True)
