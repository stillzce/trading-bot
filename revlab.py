"""Бектест «Розворот Lab» (14.12): після зони WaveTrend (14/28, ±60) чим краще ловити розворот?
Режим revlab:SYM[:днів]. Тригери входу (один на один захід у зону):
  st   — розворот Supertrend 10/3 (як зараз у боті, база);
  kin  — швидкість фільтра Калмана (α=0.25, β=0.03) змінила знак (поріг 0.02 ATR);
  brk  — гальмування: рух ще проти, але прискорення вже 3 бари в наш бік;
  cus  — CUSUM (k=0.2, h=3) перемкнув режим.
Стоп — за екстремумом від заходу в зону. Виходи: r1 — тейк 1R, r2 — тейк 2R, flip — протилежний тригер того ж методу.
Симуляція по барах ТФ, стоп першим. Витрати — mtfx.COST. Друкує RLB {...}."""
import json
import time

import numpy as np
import pandas as pd

from wtx import load_any

TFS = (5, 15, 60)
METHODS = ("st", "kin", "brk", "cus")


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def dirs(o, h, l, c, atr):
    n = len(c)
    # Supertrend 10/3
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    a10 = rma(tr, 10)
    hl2 = (h + l) / 2
    ub, lb = hl2 + 3 * a10, hl2 - 3 * a10
    st = np.ones(n, np.int8)
    fu, fl, d = ub[0], lb[0], 1
    for i in range(1, n):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if d == 1 and c[i] < fl:
            d = -1
        elif d == -1 and c[i] > fu:
            d = 1
        st[i] = d
    # Калман альфа-бета
    kin = np.ones(n, np.int8)
    acc = np.zeros(n)
    x, v, kd = c[0], 0.0, 1
    for i in range(1, n):
        xp = x + v
        r = c[i] - xp
        x = xp + 0.25 * r
        v_new = v + 0.03 * r
        acc[i] = v_new - v
        v = v_new
        thr = 0.02 * atr[i]
        if kd == -1 and v > thr:
            kd = 1
        elif kd == 1 and v < -thr:
            kd = -1
        kin[i] = kd
    # CUSUM
    cus = np.ones(n, np.int8)
    sp = sn = 0.0
    cd = 1
    for i in range(1, n):
        z = (c[i] - c[i - 1]) / atr[i] if atr[i] > 0 else 0.0
        sp = max(0.0, sp + z - 0.2)
        sn = max(0.0, sn - z - 0.2)
        if cd == -1 and sp > 3:
            cd, sp, sn = 1, 0.0, 0.0
        elif cd == 1 and sn > 3:
            cd, sp, sn = -1, 0.0, 0.0
        cus[i] = cd
    # гальмування: подія (не стан) — 3 бари прискорення в бік side при kin проти
    brk_up = np.zeros(n, bool)
    brk_dn = np.zeros(n, bool)
    for i in range(4, n):
        if kin[i] == -1 and acc[i] > 0 and acc[i - 1] > 0 and acc[i - 2] > 0 and not acc[i - 3] > 0:
            brk_up[i] = True
        if kin[i] == 1 and acc[i] < 0 and acc[i - 1] < 0 and acc[i - 2] < 0 and not acc[i - 3] < 0:
            brk_dn[i] = True
    return {"st": st, "kin": kin, "cus": cus}, brk_up, brk_dn


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 2300
    t0 = time.time()
    m1, cost = load_any(sym)
    m1 = m1[m1.index >= m1.index[-1] - pd.Timedelta(days=days)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    for tf in TFS:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        ap = (h + l + c) / 3
        es = ema(ap, 14)
        dd = ema(np.abs(ap - es), 14)
        wt = ema(np.nan_to_num((ap - es) / np.where(dd > 0, 0.015 * dd, np.nan)), 28)
        D, bu, bd = dirs(o, h, l, c, atr)
        yrs = b.index.year.to_numpy()

        # входи кожного методу: (i, side, stop)
        def entries(m):
            out = []
            armed, ext, z0 = 0, np.nan, -1
            for i in range(50, n):
                if wt[i] <= -60 and armed != 1:
                    armed, ext, z0 = 1, l[i], i
                elif wt[i] >= 60 and armed != -1:
                    armed, ext, z0 = -1, h[i], i
                if armed == 1:
                    ext = min(ext, l[i])
                elif armed == -1:
                    ext = max(ext, h[i])
                if armed == 0:
                    continue
                if m == "brk":
                    fire = bu[i] if armed == 1 else bd[i]
                else:
                    s = D[m]
                    fire = s[i] == armed and s[i - 1] == -armed
                if fire:
                    out.append((i, armed, ext - armed * 0.1 * atr[i], z0))
                    armed = 0
            return out

        E = {m: entries(m) for m in METHODS}
        # наскільки раніше / краща ціна, ніж у Supertrend, на тому ж заході в зону (порівнюємо за найближчим входом після того ж екстремуму)
        st_by_zone = {(z0, sd): (i, c[i]) for (i, sd, s, z0) in E["st"]}

        def sim(i, side, stop, ex, m):
            e = c[i]
            R = side * (e - stop)
            if not R > 0:
                return None
            opp = D[m] if m != "brk" else D["kin"]
            for j in range(i + 1, min(n, i + 2000)):
                if (side == 1 and l[j] <= stop) or (side == -1 and h[j] >= stop):
                    return -1.0
                if ex in ("r1", "r2"):
                    k = 1.0 if ex == "r1" else 2.0
                    if (side == 1 and h[j] >= e + k * R) or (side == -1 and l[j] <= e - k * R):
                        return k
                elif opp[j] == -side and opp[j - 1] == side:
                    return side * (c[j] - e) / R
            return side * (c[min(n - 1, i + 1999)] - e) / R

        out = {"sym": sym, "tf": tf}
        for m in METHODS:
            ent = E[m]
            early = []
            for (i, sd, s, z0) in ent:
                hit = st_by_zone.get((z0, sd))
                if hit and m != "st":
                    early.append(((hit[0] - i), sd * (hit[1] - c[i]) / atr[i]))
            for ex in ("r1", "r2", "flip"):
                rows = []
                for (i, sd, s, z0) in ent:
                    r = sim(i, sd, s, ex, m)
                    if r is None:
                        continue
                    R = sd * (c[i] - s)
                    rows.append((yrs[i], r - cost * c[i] / R, r))
                if not rows:
                    continue
                A = np.array([x[1] for x in rows])
                Y = np.array([x[0] for x in rows])
                w = A > 0
                out[f"{m}|{ex}"] = {"n": len(A), "win": round(float(w.mean()), 3), "PF": round(float(A[w].sum() / max(-A[~w].sum(), 1e-9)), 2),
                                    "avgR": round(float(A.mean()), 3),
                                    "PF_nofee": round(float(np.array([x[2] for x in rows])[np.array([x[2] for x in rows]) > 0].sum() /
                                                            max(-np.array([x[2] for x in rows])[np.array([x[2] for x in rows]) <= 0].sum(), 1e-9)), 2),
                                    "h1": round(float(A[Y <= 2023].sum()), 1), "h2": round(float(A[Y >= 2024].sum()), 1)}
            if early:
                E_ = np.array(early)
                out[f"{m}|early"] = {"matched": len(E_), "bars_earlier_med": float(np.median(E_[:, 0])),
                                     "price_gain_atr_med": round(float(np.median(E_[:, 1])), 2)}
        print("RLB", json.dumps(out, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
