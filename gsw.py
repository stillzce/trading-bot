"""Бектест підходу з розбору 07.12 (золото): зняття лою/хаю + повернення → підтвердження → супровід Chandelier/AVWAP.
Режим gsw:SYM[:днів]. Усе на M5 (рішення на закритті бару M5), стоп перевіряється по хвилинках першим.
Лонг (шорт дзеркально):
  1) Зняття: low бару M5 нижче мінімуму попередніх 24 барів (2 год); фіксуємо рівень і екстремум (оновлюється).
  2) Повернення: закриття M5 вище знятого рівня (не пізніше 36 барів від зняття).
  Вхід E0 — одразу на поверненні; E1 — коли після повернення Supertrend M5 (10,3) у лонг, +DI > −DI (14) і закриття
  вище AVWAP від екстремуму (до 36 барів після повернення, поки не пробито екстремум); E2 — E1 + squeeze M5
  (BB 20/2 всередині KC 20/1.5) за останні 12 барів перед зняттям/входом.
  Стоп — за екстремумом зняття − 0.1 ATR M5.
Виходи: chand — закриття M5 нижче Chandelier (макс. high 22 − 3·ATR22); avwap — закриття M5 нижче AVWAP від екстремуму;
  ch_av — що раніше; wt1 — WaveTrend M1 ≥ 60 (старий вихід); r2 — тейк 2R; half — ½ на 1R, стоп у БУ, решта chand."""
import json
import time

import numpy as np
import pandas as pd

from wtx import load_any


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 2300
    t0 = time.time()
    m1, cost = load_any(sym)
    m1 = m1[m1.index >= m1.index[-1] - pd.Timedelta(days=days)]
    if "volume" not in m1 or (m1.volume <= 0).mean() > 0.5:
        m1 = m1.assign(volume=1.0)
    H1, L1, C1 = (m1[k].to_numpy() for k in ("high", "low", "close"))
    n1 = len(C1)
    # WT M1
    ap1 = (H1 + L1 + C1) / 3
    es = ema(ap1, 10)
    dd = ema(np.abs(ap1 - es), 10)
    wt1 = ema(np.nan_to_num((ap1 - es) / np.where(dd > 0, 0.015 * dd, np.nan)), 21)

    b = m1.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    o, h, l, c, v = (b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    v = np.where(v > 0, v, 1.0)
    n = len(c)
    iend = m1.index.searchsorted(b.index + pd.Timedelta(minutes=5), side="left") - 1  # остання хвилина бару
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr14 = rma(tr, 14)
    atr22 = rma(tr, 22)
    hh22 = pd.Series(h).rolling(22).max().to_numpy()
    ll22 = pd.Series(l).rolling(22).min().to_numpy()
    chL, chS = hh22 - 3 * atr22, ll22 + 3 * atr22
    # Supertrend 10,3
    hl2 = (h + l) / 2
    a10 = rma(tr, 10)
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
    up, dn = h - np.roll(h, 1), np.roll(l, 1) - l
    pdi = rma(np.where((up > dn) & (up > 0), up, 0), 14) / np.maximum(atr14, 1e-12)
    mdi = rma(np.where((dn > up) & (dn > 0), dn, 0), 14) / np.maximum(atr14, 1e-12)
    mid = pd.Series(c).rolling(20).mean().to_numpy()
    sd = pd.Series(c).rolling(20).std().to_numpy()
    kc = ema(c, 20)
    a20 = rma(tr, 20)
    sq = (mid + 2 * sd < kc + 1.5 * a20) & (mid - 2 * sd > kc - 1.5 * a20)
    sq12 = pd.Series(sq.astype(float)).rolling(12).max().fillna(0).to_numpy() > 0
    tp = (h + l + c) / 3
    CPV = np.r_[0, np.cumsum(tp * v)]
    CV = np.r_[0, np.cumsum(v)]

    def avwap(a, i):
        return (CPV[i + 1] - CPV[a]) / (CV[i + 1] - CV[a])

    lo24 = pd.Series(l).shift(1).rolling(24).min().to_numpy()
    hi24 = pd.Series(h).shift(1).rolling(24).max().to_numpy()
    print("DATA", sym, n1, m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)

    # --- сетапи ---
    setups = []  # (side, i_reclaim, level, anchor_bar, ext, i_entry_E0, i_entry_E1, sq_flag)
    for side in (1, -1):
        i = 30
        while i < n - 1:
            swept = (l[i] < lo24[i]) if side == 1 else (h[i] > hi24[i])
            if not swept:
                i += 1
                continue
            lvl = lo24[i] if side == 1 else hi24[i]
            anc, ext = i, (l[i] if side == 1 else h[i])
            sq0 = sq12[i]
            j = i
            rec = None
            while j < min(n - 1, i + 36):
                if j > i:
                    if (side == 1 and l[j] < ext) or (side == -1 and h[j] > ext):
                        anc, ext = j, (l[j] if side == 1 else h[j])
                if (side == 1 and c[j] > lvl) or (side == -1 and c[j] < lvl):
                    rec = j
                    break
                j += 1
            if rec is None:
                i = j + 1
                continue
            e1 = None
            k = rec
            while k < min(n - 1, rec + 36):
                if (side == 1 and l[k] < ext) or (side == -1 and h[k] > ext):
                    break  # екстремум пробито — сетап зламано
                ok = st[k] == side and (pdi[k] - mdi[k]) * side > 0 and (c[k] - avwap(anc, k)) * side > 0
                if ok:
                    e1 = k
                    break
                k += 1
            setups.append((side, rec, lvl, anc, ext, rec, e1, bool(sq0 or (e1 is not None and sq12[e1]))))
            i = (e1 if e1 is not None else rec) + 1
    print("SETUPS", len(setups), f"{time.time() - t0:.0f}c", flush=True)

    def sim(side, ie, stop, anc, var):
        """ie — бар M5 входу (вхід по close). Повертає R (без витрат) і бар виходу."""
        e = c[ie]
        R = side * (e - stop)
        if R <= 0:
            return None
        j1 = int(iend[ie])
        half_done = False
        cur_stop = stop
        res_half = 0.0
        k = ie
        last = min(n - 1, ie + 3 * 288)
        while k < last:
            k += 1
            a, z = int(iend[k - 1]) + 1, int(iend[k])
            # хвилинки бару: стоп, тейк, WT M1
            for m in range(a, z + 1):
                if (side == 1 and L1[m] <= cur_stop) or (side == -1 and H1[m] >= cur_stop):
                    r = side * (cur_stop - e) / R
                    return ((res_half + r) / 2 if half_done else r), k
                if var == "r2" and ((side == 1 and H1[m] >= e + 2 * R) or (side == -1 and L1[m] <= e - 2 * R)):
                    return 2.0, k
                if var == "half" and not half_done and ((side == 1 and H1[m] >= e + R) or (side == -1 and L1[m] <= e - R)):
                    half_done, res_half, cur_stop = True, 1.0, e
                if var == "wt1" and m > j1 and wt1[m] * side >= 60:
                    return side * (C1[m] - e) / R, k
            xc = None
            if var in ("chand", "ch_av", "half"):
                if (side == 1 and c[k] < chL[k]) or (side == -1 and c[k] > chS[k]):
                    xc = c[k]
            if xc is None and var in ("avwap", "ch_av"):
                if (c[k] - avwap(anc, k)) * side < 0:
                    xc = c[k]
            if xc is not None:
                r = side * (xc - e) / R
                return ((res_half + r) / 2 if half_done else r), k
        r = side * (c[k] - e) / R
        return ((res_half + r) / 2 if half_done else r), k

    yrs = b.index.year.to_numpy()
    for ent in ("E0", "E1", "E2"):
        for var in ("chand", "avwap", "ch_av", "half", "wt1", "r2"):
            rows = []
            busy = -1
            order = sorted(setups, key=lambda x: (x[5] if ent == "E0" else (x[6] if x[6] is not None else 10 ** 9)))
            for (side, rec, lvl, anc, ext, e0, e1, sqf) in order:
                ie = e0 if ent == "E0" else e1
                if ie is None or (ent == "E2" and not sqf) or ie <= busy:
                    continue
                stop = ext - side * 0.1 * atr14[ie]
                if side * (c[ie] - stop) < 0.5 * atr14[ie]:  # мінімальний стоп 0.5 ATR M5
                    stop = c[ie] - side * 0.5 * atr14[ie]
                r = sim(side, ie, stop, anc, var)
                if r is None:
                    continue
                rr, kx = r
                busy = kx
                R = side * (c[ie] - stop)
                fee = cost * c[ie] / R
                rows.append((ie, side, rr - fee, rr, R / c[ie], kx - ie))
            if not rows:
                continue
            A = np.array([x[2] for x in rows])
            A0 = np.array([x[3] for x in rows])
            Y = yrs[[x[0] for x in rows]]
            w = A > 0
            out = {"ent": ent, "exit": var, "n": len(rows), "win": round(float(w.mean()), 3), "sumR": round(float(A.sum()), 1),
                   "avgR": round(float(A.mean()), 3), "PF": round(float(A[w].sum() / max(-A[~w].sum(), 1e-9)), 2),
                   "PF_nofee": round(float(A0[A0 > 0].sum() / max(-A0[A0 <= 0].sum(), 1e-9)), 2),
                   "stop_med%": round(float(np.median([x[4] for x in rows]) * 100), 3),
                   "hold_med_min": int(np.median([x[5] for x in rows]) * 5),
                   "longs": int(sum(1 for x in rows if x[1] == 1)),
                   "big3R": int((A >= 3).sum()),
                   "years": {int(y): [int((Y == y).sum()), round(float((A[Y == y] > 0).mean()), 2), round(float(A[Y == y].sum()), 1)]
                             for y in sorted(set(Y))}}
            print("GSW", json.dumps(out, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
