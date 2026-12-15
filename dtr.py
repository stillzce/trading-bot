"""Розбір угод однієї конфігурації (запит 15.12): кожна угода + обставини входу, щоб знайти, чим погані угоди
відрізняються від хороших. Режим dtr:SYM:tf:n1:n2:lvl:trig:stn:stm:trd:el:ss:stopk:stopv:exk:tp
(ті самі позначки, що в deep.py). Друкує TR [...] — по рядку на угоду, з ознаками на момент входу."""
import json
import time

import numpy as np
import pandas as pd

import deep
from wtx import load_any

FEAT = ["t", "side", "part", "r", "mfe", "mae", "bars", "R_atr", "hour", "dow", "atr_pct", "wt_min", "wt_entry", "zone_bars",
        "bars_since_zone", "ema200_d", "ema200_slope", "ema50_d", "htf_st", "htf_wt", "sweep50", "drop50", "body", "clpos",
        "fvg_against", "fvg_with", "pd_pos", "swept_pd", "day_move", "adx_like", "prev_r"]


def fvg_dist(h, l, i, side, atr, look=100):
    """Відстань до найближчого незаповненого FVG проти угоди (над входом для лонга) і за угоду (під входом), в ATR."""
    e = (h[i] + l[i]) / 2
    against, withd = np.nan, np.nan
    lo = max(2, i - look)
    for k in range(i, lo, -1):
        # бичачий FVG: low[k] > high[k-2]; ведмежий: high[k] < low[k-2]
        if l[k] > h[k - 2]:
            top, bot, bull = l[k], h[k - 2], True
        elif h[k] < l[k - 2]:
            top, bot, bull = l[k - 2], h[k], False
        else:
            continue
        seg_l, seg_h = l[k + 1:i + 1].min() if k < i else np.inf, h[k + 1:i + 1].max() if k < i else -np.inf
        filled = (seg_l <= bot) if bull else (seg_h >= top)
        if filled:
            continue
        if side == 1:
            if not bull and bot > e and np.isnan(against):
                against = (bot - e) / atr
            if bull and top < e and np.isnan(withd):
                withd = (e - top) / atr
        else:
            if bull and top < e and np.isnan(against):
                against = (e - top) / atr
            if not bull and bot > e and np.isnan(withd):
                withd = (bot - e) / atr
        if not np.isnan(against) and not np.isnan(withd):
            break
    return against, withd


def run(arg):
    p = arg.split(":")
    sym, tf = p[0], int(p[1])
    n1, n2, lvl = int(p[2]), int(p[3]), float(p[4])
    trig = deep.TRIG.index(p[5])
    stn, stm = int(p[6]), float(p[7])
    trdk, el, ss = p[8], int(p[9]), p[10]
    stopk = 0 if p[11] == "ext" else 1
    stopv = float(p[12])
    exk = ["tp", "wt", "st"].index(p[13])
    tp = float(p[14])
    t0 = time.time()
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]]
    cost = deep.ACOST[sym]
    b = m1 if tf == 1 else m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    o, h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    n = len(c)
    tclose = b.index + pd.Timedelta(minutes=tf)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = deep.rma_nb(tr, 14)
    w1, w2 = deep.wt_nb(h, l, c, n1, n2)
    std = deep.st_nb(h, l, c, tr, stn, stm)
    e200 = deep.ema_nb(c, 200)
    e50 = deep.ema_nb(c, 50)
    dhtf = deep.htf_st(m1, tf, tclose)
    if trdk == "ema":
        trd = np.sign(c - deep.ema_nb(c, el)).astype(np.int8)
    elif trdk == "htf":
        trd = dhtf
    else:
        trd = np.zeros(n, np.int8)
    a, z = deep.SESS[ss]
    hr = tclose.hour.to_numpy()
    sess = (hr >= a) & (hr < z)
    split = int(n * 0.7)
    # старший WT (ТФ×4), відомий після закриття
    bh = m1.resample(f"{tf * 4}min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    hw1, _ = deep.wt_nb(*(bh[k].to_numpy().astype(np.float64) for k in ("high", "low", "close")), n1, n2)
    htf_wt = pd.Series(hw1, index=bh.index + pd.Timedelta(minutes=tf * 4)).reindex(tclose, method="ffill").to_numpy()
    # денні рівні (UTC-день): PDH/PDL, відкриття дня
    day = tclose.normalize()
    dd = m1.resample("1D").agg({"open": "first", "high": "max", "low": "min"}).dropna()
    pdh = pd.Series(dd.high.shift(1).to_numpy(), index=dd.index).reindex(day).to_numpy()
    pdl = pd.Series(dd.low.shift(1).to_numpy(), index=dd.index).reindex(day).to_numpy()
    dop = pd.Series(dd.open.to_numpy(), index=dd.index).reindex(day).to_numpy()
    atr_pct = pd.Series(atr).rolling(500, min_periods=50).rank(pct=True).to_numpy()
    print("DATA", sym, tf, n, tclose[0], tclose[-1], "split", tclose[split], flush=True)
    armed, ext, done, zstart, wmin = 0, 0.0, False, 0, 0.0
    prev_r = np.nan
    cnt = 0
    for i in range(210, n - 1):
        side = 0
        if trig == 0:
            if w1[i] > w2[i] and w1[i - 1] <= w2[i - 1] and w1[i] <= -lvl:
                side, ext, zstart, wmin = 1, l[i - 9:i + 1].min(), i, w1[i - 9:i + 1].min()
            elif w1[i] < w2[i] and w1[i - 1] >= w2[i - 1] and w1[i] >= lvl:
                side, ext, zstart, wmin = -1, h[i - 9:i + 1].max(), i, w1[i - 9:i + 1].max()
        else:
            if w1[i] <= -lvl and armed != 1:
                armed, ext, done, zstart, wmin = 1, l[i], False, i, w1[i]
            elif w1[i] >= lvl and armed != -1:
                armed, ext, done, zstart, wmin = -1, h[i], False, i, w1[i]
            if armed == 0:
                continue
            if armed == 1:
                ext, wmin = min(ext, l[i]), min(wmin, w1[i])
            else:
                ext, wmin = max(ext, h[i]), max(wmin, w1[i])
            if done:
                continue
            if trig == 1:
                ok = (armed == 1 and w1[i] > -lvl and w1[i - 1] <= -lvl) or (armed == -1 and w1[i] < lvl and w1[i - 1] >= lvl)
            elif trig == 2:
                ok = std[i] == armed and std[i - 1] == -armed
            else:
                ok = (armed == 1 and c[i] > h[i - 1]) or (armed == -1 and c[i] < l[i - 1])
            if ok:
                side, done = armed, True
        if side == 0 or not sess[i] or (trd[i] != 0 and trd[i] != side):
            continue
        e = c[i]
        R = side * (e - (ext - side * stopv * atr[i])) if stopk == 0 else stopv * atr[i]
        R = max(R, 0.5 * atr[i])
        if not R > 0:
            continue
        j1 = min(n - 1, i + deep.W)
        r, closed, mfe, mae, jj = 0.0, False, 0.0, 0.0, j1
        for j in range(i + 1, j1 + 1):
            adv = (e - l[j]) if side == 1 else (h[j] - e)
            fav = (h[j] - e) if side == 1 else (e - l[j])
            mae = max(mae, adv / R)
            if adv >= R:
                r, closed, jj = -1.0, True, j
                break
            mfe = max(mfe, fav / R)
            if exk == 0:
                if fav >= tp * R:
                    r, closed, jj = tp, True, j
                    break
            elif exk == 1:
                if (side == 1 and w1[j] < w2[j] and w1[j - 1] >= w2[j - 1]) or (side == -1 and w1[j] > w2[j] and w1[j - 1] <= w2[j - 1]):
                    r, closed, jj = side * (c[j] - e) / R, True, j
                    break
            else:
                if std[j] == -side and std[j - 1] == side:
                    r, closed, jj = side * (c[j] - e) / R, True, j
                    break
        if not closed:
            r = side * (c[j1] - e) / R
        r -= cost / R
        lb = max(0, i - 50)
        hi50, lo50 = h[lb:zstart].max() if zstart > lb else h[i], l[lb:zstart].min() if zstart > lb else l[i]
        sweep = (ext < lo50) if side == 1 else (ext > hi50)
        drop = ((hi50 - ext) if side == 1 else (ext - lo50)) / atr[i]
        rng_ = max(h[i] - l[i], 1e-12)
        clpos = (c[i] - l[i]) / rng_ if side == 1 else (h[i] - c[i]) / rng_
        fa, fw = fvg_dist(h, l, i, side, atr[i])
        pdr = pdh[i] - pdl[i]
        pd_pos = ((c[i] - pdl[i]) / pdr if side == 1 else (pdh[i] - c[i]) / pdr) if pdr and pdr > 0 else np.nan
        swept_pd = bool((side == 1 and ext < pdl[i]) or (side == -1 and ext > pdh[i]))
        day_move = side * (c[i] - dop[i]) / atr[i] if not np.isnan(dop[i]) else np.nan
        eff = abs(c[i] - c[max(0, i - 20)]) / max(tr[max(0, i - 19):i + 1].sum(), 1e-12)  # ефективність руху (0 — пила, 1 — тренд)
        row = [str(tclose[i])[:16], side, 0 if i < split else 1, r, mfe, mae, jj - i, R / atr[i], int(hr[i]),
               int(tclose[i].dayofweek), atr_pct[i], side * wmin, side * w1[i], i - zstart if trig else 0,
               i - zstart, side * (c[i] - e200[i]) / atr[i], side * (e200[i] - e200[i - 20]) / atr[i],
               side * (c[i] - e50[i]) / atr[i], int(dhtf[i] * side), side * htf_wt[i], int(sweep), drop,
               abs(c[i] - o[i]) / rng_, clpos, fa, fw, pd_pos, int(swept_pd), day_move, eff, prev_r]
        prev_r = r
        print("TR " + json.dumps([x if isinstance(x, (int, str)) else (None if x is None or np.isnan(x) else round(float(x), 3)) for x in row]))
        cnt += 1
    print("TRCOLS " + json.dumps(FEAT))
    print("DONE", cnt, round(time.time() - t0), flush=True)
