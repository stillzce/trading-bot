"""Нові експерименти з VWAP (запит 17.12, після wtv/vwapx). Режим vwx:SYM.
Сесія: індекси США 09:30–15:55 NY; золото/валюти 03:00–15:55 NY. VWAP від початку сесії (тиковий об'єм), σ — об'ємне відхилення.
Час усередині сесії задаю зсувами від її початку (s0) і кінця (s1), щоб правила були однакові для всіх ринків.
Сімейства (по рядку IT на угоду, r у R після витрат):
  trendday — через 90 хв після старту: ≥ 90% хвилин над VWAP і VWAP росте → лонг до кінця сесії, стоп під VWAP (дзеркально шорт).
  pmfade   — через 270 хв і за 90 хв до кінця: ціна далі ніж kσ від VWAP → проти, ціль VWAP, стоп 1R.
  lasthr   — за 60 хв до кінця: у бік, де ціна відносно VWAP («vw») або відносно відкриття («open»), до закриття; стоп на VWAP / відкритті.
  lunchbo  — діапазон з s0+120 до s0+240 хв; перша M5 за межею до s1−60 → у бік пробою; «vw» — лише якщо пробій у бік ціни від VWAP.
  chop     — кількість перетинів VWAP (M5) за перші 150 хв: «chop» (≥ 6) → проти відходу на 1σ, до VWAP;
             «trend» (≤ 1) → перший дотик VWAP у бік тренду після 150 хв → у бік тренду, стоп 1σ, до кінця сесії.
  ovn      — сильне закриття (над VWAP і над відкриттям) → лонг з закриття до відкриття наступної сесії (дзеркально шорт). R = 0,25 денного ATR.
  pdv      — VWAP учорашньої сесії як рівень: перший дотик сьогодні з боку відкриття → відскок, стоп 0,1 ATR за рівнем, 2R / кінець.
"""
import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5})
SESS = {"USA500IDXUSD": (570, 955), "USATECHIDXUSD": (570, 955), "USA30IDXUSD": (570, 955),
        "XAUUSD": (180, 955), "EURUSD": (180, 955), "GBPUSD": (180, 955)}


def run(arg):
    sym = arg.split(":")[0]
    if sym in ("USA30IDXUSD", "DEUIDXEUR"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    v = m1["volume"].to_numpy().astype(np.float64) if "volume" in m1 else np.ones(len(c))
    v = np.where(v > 0, v, 1.0)
    n = len(c)
    split_i = int(n * 0.7)
    s0, s1 = SESS[sym]
    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    z = np.zeros(1, dtype=np.int64)
    S = []
    for a, b in zip(st, en):
        x = mm[a:b]
        i0 = a + np.searchsorted(x, s0)
        i1 = a + np.searchsorted(x, s1) - 1
        if i1 - i0 < 300 or i0 >= b or mm[i0] != s0:
            continue
        S.append((i0, i1, pd.Timestamp(dd[a])))
    rng = np.array([h[i0:i1 + 1].max() - l[i0:i1 + 1].min() for i0, i1, _ in S])
    atr = pd.Series(rng).rolling(14).mean().shift(1).to_numpy()

    def go(f, vv, d, side, ent, sp, tg, ie, p):
        e = c[ent]
        R = side * (e - sp)
        if R <= cost or not np.isfinite(R):
            return
        px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([ie]), np.zeros(1), z)[0]
        emit(f, vv, d, side, (px - cost) / R, np.nan, p)

    prev_vw = None
    for k, (i0, i1, d) in enumerate(S):
        A = atr[k]
        if not np.isfinite(A) or A <= 0:
            prev_vw = None
            continue
        p = int(i0 >= split_i)
        tp = (h[i0:i1 + 1] + l[i0:i1 + 1] + c[i0:i1 + 1]) / 3
        vv_ = v[i0:i1 + 1]
        cvol = np.cumsum(vv_)
        vw = np.cumsum(tp * vv_) / cvol
        sd = np.sqrt(np.maximum(np.cumsum(tp * tp * vv_) / cvol - vw ** 2, 0))
        cc = c[i0:i1 + 1]
        L = i1 - i0
        minA = 0.05 * A

        # trendday
        q = 90
        if q < L - 30:
            above = (cc[15:q + 1] > vw[15:q + 1]).mean()
            j = i0 + q
            for side, cond in ((1, above >= 0.9 and vw[q] > vw[30]), (-1, above <= 0.1 and vw[q] < vw[30])):
                if cond:
                    sp = vw[q] - side * minA if abs(c[j] - vw[q]) < minA else vw[q]
                    for ev, mult in (("2R", 2), ("eod", 0)):
                        e = c[j]
                        R = side * (e - sp)
                        go("trendday", ev, d, side, j, sp, e + side * mult * R if mult else 0.0, i1, p)
        # pmfade
        for tag, q in (("270", 270), ("end90", L - 90)):
            if q <= 30 or q >= L - 15:
                continue
            j = i0 + q
            for kk in (1.5, 2.0):
                dev = c[j] - vw[q]
                if sd[q] > 0 and abs(dev) > kk * sd[q] and abs(dev) > minA:
                    side = -int(np.sign(dev))
                    go("pmfade", f"{tag}|{kk}", d, side, j, c[j] - side * abs(dev), vw[q], i1, p)
        # lasthr
        q = L - 60
        j = i0 + q
        for tag, ref in (("vw", vw[q]), ("open", o[i0])):
            dev = c[j] - ref
            if abs(dev) < minA:
                continue
            side = int(np.sign(dev))
            go("lasthr", tag, d, side, j, ref, 0.0, i1, p)
        # lunchbo
        if L > 300:
            rh, rl = h[i0 + 120:i0 + 241].max(), l[i0 + 120:i0 + 241].min()
            for j in range(i0 + 244, i1 - 60, 5):
                side = 1 if c[j] > rh else (-1 if c[j] < rl else 0)
                if side:
                    sp = rl if side == 1 else rh
                    vside = side * (c[j] - vw[j - i0]) > 0
                    for ev, mult in (("2R", 2), ("eod", 0)):
                        e = c[j]
                        R = side * (e - sp)
                        tg = e + side * mult * R if mult else 0.0
                        go("lunchbo", f"any|{ev}", d, side, j, sp, tg, i1, p)
                        if vside:
                            go("lunchbo", f"vw|{ev}", d, side, j, sp, tg, i1, p)
                    break
        # chop / trend by VWAP crosses
        if L > 200:
            m5 = np.arange(4, 150, 5)
            sg = np.sign(cc[m5] - vw[m5])
            crosses = int((sg[1:] != sg[:-1]).sum())
            if crosses >= 6:
                for q in range(154, L - 30, 5):
                    dev = cc[q] - vw[q]
                    if sd[q] > 0 and abs(dev) > sd[q] and abs(dev) > minA:
                        side = -int(np.sign(dev))
                        go("chop", "chop", d, side, i0 + q, cc[q] - side * abs(dev), vw[q], i1, p)
                        break
            elif crosses <= 1:
                tside = int(np.sign(cc[149] - vw[149]))
                for q in range(154, L - 30, 5):
                    if tside * (l[i0 + q] if tside == 1 else h[i0 + q]) <= tside * vw[q]:
                        e = c[i0 + q]
                        sp = vw[q] - tside * max(sd[q], minA)
                        go("chop", "trend", d, tside, i0 + q, sp, 0.0, i1, p)
                        break
        # ovn
        if k + 1 < len(S):
            ni0 = S[k + 1][0]
            side = 1 if (c[i1] > vw[L] and c[i1] > o[i0]) else (-1 if (c[i1] < vw[L] and c[i1] < o[i0]) else 0)
            if ni0 - i1 < 60 * 24 * 4:
                R = 0.25 * A
                emit("ovn", "alllong", d, 1, ((o[ni0] - c[i1]) - cost) / R, np.nan, p)
                if side:
                    emit("ovn", "strong", d, side, (side * (o[ni0] - c[i1]) - cost) / R, np.nan, p)
        # pdv
        if prev_vw is not None:
            side = 1 if o[i0] > prev_vw else -1
            for q in range(15, L - 30):
                j = i0 + q
                if (side == 1 and l[j] <= prev_vw) or (side == -1 and h[j] >= prev_vw):
                    sp = prev_vw - side * 0.1 * A
                    e = c[j]
                    if side * (e - sp) > 0:
                        for ev, mult in (("2R", 2), ("eod", 0)):
                            R = side * (e - sp)
                            go("pdv", ev, d, side, j, sp, e + side * mult * R if mult else 0.0, i1, p)
                    break
        prev_vw = vw[L]
