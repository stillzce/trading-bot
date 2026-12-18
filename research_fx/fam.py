"""Сімейства нових гіпотез. Кожна функція повертає список (fam, var, t_entry, side, r)."""
import numpy as np
import pandas as pd


def day_slices(D):
    """Лондонські дні: dict day -> (a, b) індекси M5."""
    ld = D.lday.to_numpy()
    brk = np.flatnonzero(ld[1:] != ld[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, D.n]
    return [(pd.Timestamp(ld[a]), a, b) for a, b in zip(st, en) if b - a > 150]


def atr_for(D, ts):
    """Денний ATR, відомий на момент ts (за попередній завершений торговий день)."""
    k = D.daily.index.searchsorted(pd.Timestamp(ts).tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7), side="right") - 1
    k = min(max(k, 0), len(D.daily) - 1)
    return D.daily["atr_prev"].iloc[k]


# ---------- 1. Часові вікна (сезонність годин), лонг/шорт, стоп k·ATR, вихід у кінці вікна
def windows(D, days):
    out = []
    for day, a, b in days:
        lm = D.lm[a:b]
        dow = day.dayofweek
        A = None
        for H in range(0, 22):
            ia = a + np.searchsorted(lm, H * 60)
            if ia >= b or D.lm[ia] != H * 60:
                continue
            if A is None:
                A = atr_for(D, D.idx[ia])
                if not A or np.isnan(A):
                    break
            for L in (1, 2, 3, 4, 6):
                if H + L > 23:
                    continue
                ib = a + np.searchsorted(lm, (H + L) * 60)
                if ib >= b:
                    continue
                for side in (1, -1):
                    for k in (0.3,):
                        r = D.trade(ia, side, k * A, ib)
                        out.append(("win", f"H{H}_L{L}_{'L' if side == 1 else 'S'}", D.idx[ia], side, r, dow))
    return out


# ---------- 2. Кінець місяця: фіксинг 16:00 London
def month_end(D, days, yf):
    out = []
    dser = pd.Series([d for d, a, b in days])
    last = dser.groupby([dser.dt.year, dser.dt.month]).max().tolist()
    lastset = set(last)
    for day, a, b in days:
        if day not in lastset:
            continue
        lm = D.lm[a:b]
        for H0, H1 in ((13, 16), (14, 16), (15, 16), (16, 18)):
            ia, ib = a + np.searchsorted(lm, H0 * 60), a + np.searchsorted(lm, H1 * 60 + 5)
            if ib >= b:
                continue
            A = atr_for(D, D.idx[ia])
            # місячна відносна дохідність S&P проти Європи (до попереднього дня)
            sig = 0
            if yf is not None:
                m0 = day.replace(day=1)
                s = yf[(yf.index < day)]
                s_m = s[s.index >= m0]
                if len(s_m) > 5:
                    base = s[s.index < m0].iloc[-1]
                    us = s_m["^GSPC"].iloc[-1] / base["^GSPC"] - 1
                    eu_col = "^FTSE" if D.sym == "GBPUSD" else "^STOXX50E"
                    eu = s_m[eu_col].iloc[-1] / base[eu_col] - 1
                    sig = 1 if us > eu else -1
            # монт-ту-дейт рух самої пари
            mtd = D.c[ia] - D.o[max(a - 1, 0)]
            for v, side in (("eqrel", sig), ("eqrel_inv", -sig), ("long", 1), ("short", -1)):
                if side == 0:
                    continue
                for k in (0.3, 0.6):
                    out.append(("mend", f"{H0}-{H1}_{v}_k{k}", D.idx[ia], side, D.trade(ia, side, k * A, ib), day.dayofweek))
    return out


# ---------- 3. Денний розворот / продовження після сильного дня, тримати N днів
def daily_mr(D):
    out = []
    dd = D.daily.copy()
    dd["ret"] = dd.c - dd.c.shift()
    dd["z"] = dd["ret"] / dd["atr"]
    d = dd.c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    dd["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    sgn = np.sign(dd["ret"])
    streak = sgn.groupby((sgn != sgn.shift()).cumsum()).cumcount() + 1
    dd["streak"] = streak * sgn
    dd["sma200"] = dd.c.rolling(200).mean()
    idx = list(dd.index)
    tday = D.tday.to_numpy()
    starts = pd.Series(np.arange(D.n)).groupby(tday).first()
    for k in range(210, len(idx) - 6):
        row = dd.iloc[k]
        nd = idx[k + 1]
        if nd not in starts.index:
            continue
        i = int(starts[nd])
        A = row.atr
        conds = []
        if row.z > 1.5: conds.append(("z15", -1))
        if row.z < -1.5: conds.append(("z15", 1))
        if row.z > 1.0: conds.append(("z10", -1))
        if row.z < -1.0: conds.append(("z10", 1))
        if row.rsi2 > 90: conds.append(("rsi90", -1))
        if row.rsi2 < 10: conds.append(("rsi90", 1))
        if row.streak >= 3: conds.append(("str3", -1))
        if row.streak <= -3: conds.append(("str3", 1))
        if row.rsi2 < 10 and row.c > row.sma200: conds.append(("rsiT", 1))
        if row.rsi2 > 90 and row.c < row.sma200: conds.append(("rsiT", -1))
        for name, side in conds:
            for N in (1, 3):
                nd2 = idx[k + 1 + N]
                if nd2 not in starts.index:
                    continue
                j = int(starts[nd2])
                for kk in (1.0, 2.0):
                    for fol in (1, -1):  # fol=-1 — продовження замість розвороту
                        s = side * fol
                        out.append(("dmr", f"{name}_{'mr' if fol == 1 else 'mo'}_N{N}_k{kk}", D.idx[i], s, D.trade(i, s, kk * A, j), nd.dayofweek))
    return out


# ---------- 4. Тренд D1: знак дохідності за L днів, тримати 5 днів, стоп k·ATR
def tsmom(D):
    out = []
    dd = D.daily
    idx = list(dd.index)
    tday = D.tday.to_numpy()
    starts = pd.Series(np.arange(D.n)).groupby(tday).first()
    for L in (20, 60, 120):
        k = 130
        while k < len(idx) - 6:
            nd = idx[k + 1]
            if nd not in starts.index:
                k += 1
                continue
            side = 1 if dd.c.iloc[k] > dd.c.iloc[k - L] else -1
            i = int(starts[nd])
            nd2 = idx[k + 6]
            j = int(starts[nd2]) if nd2 in starts.index else i + 1440
            for kk in (2.0, 3.0):
                out.append(("tsm", f"L{L}_k{kk}", D.idx[i], side, D.trade(i, side, kk * dd.atr.iloc[k], j), nd.dayofweek))
            k += 5
    return out


# ---------- 5. Розворот лондонського руху в NY
def london_rev(D, days):
    out = []
    for day, a, b in days:
        lm = D.lm[a:b]
        i7, i12 = a + np.searchsorted(lm, 7 * 60), a + np.searchsorted(lm, 12 * 60)
        if i12 >= b - 10 or i12 - i7 < 50:
            continue
        A = atr_for(D, D.idx[i12])
        if not A or np.isnan(A):
            continue
        mv = (D.o[i12] - D.o[i7]) / A
        for H1 in (16, 20):
            ib = a + np.searchsorted(lm, H1 * 60)
            if ib >= b:
                continue
            for th in (0.3, 0.6):
                if abs(mv) < th:
                    continue
                for fol, nm in ((-1, "fade"), (1, "follow")):
                    s = int(np.sign(mv)) * fol
                    for k in (0.3, 0.5):
                        out.append(("lrev", f"{nm}_th{th}_to{H1}_k{k}", D.idx[i12], s, D.trade(i12, s, k * A, ib), day.dayofweek))
    return out


# ---------- 6. Дні NFP (перша п'ятниця): напрям 08:30–08:45 NY
def nfp(D, days):
    out = []
    for day, a, b in days:
        if day.dayofweek != 4 or day.day > 7:
            continue
        nym = D.nym[a:b]
        i0 = a + np.searchsorted(nym, 8 * 60 + 30)
        for K in (15, 30, 60):
            i1 = a + np.searchsorted(nym, 8 * 60 + 30 + K)
            if i1 >= b or D.nym[i0] != 510:
                continue
            hi, lo = D.h[i0:i1].max(), D.l[i0:i1].min()
            mv = D.c[i1 - 1] - D.o[i0]
            if mv == 0:
                continue
            for to in (12 * 60, 16 * 60):
                ib = a + np.searchsorted(nym, to)
                for fol, nm in ((1, "follow"), (-1, "fade")):
                    s = int(np.sign(mv)) * fol
                    e = D.o[i1]
                    stop = (e - lo) if s == 1 else (hi - e)
                    if stop <= 0:
                        continue
                    out.append(("nfp", f"{nm}_K{K}_to{to // 60}", D.idx[i1], s, D.trade(i1, s, stop, ib), 4))
    return out


# ---------- 7. Минулий тиждень: зняття хаю/лоу і повернення (H1), ціль — середина / протилежна межа
def week_sweep(D):
    out = []
    df = pd.DataFrame({"h": D.h, "l": D.l, "c": D.c, "o": D.o}, index=D.idx)
    wk = (D.tday - pd.to_timedelta(D.tday.dayofweek, unit="D"))
    df["wk"] = wk
    W = df.groupby("wk").agg(h=("h", "max"), l=("l", "min"))
    W["ph"], W["pl"] = W.h.shift(), W.l.shift()
    H1 = df.resample("60min", label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last", "wk": "first"}).dropna()
    done = {}
    ext = {}
    for ts, r in H1.iterrows():
        w = r.wk
        if w not in W.index or np.isnan(W.at[w, "ph"]):
            continue
        ph, pl = W.at[w, "ph"], W.at[w, "pl"]
        key = (w,)
        dn = done.setdefault(w, set())
        e = ext.setdefault(w, [-1e9, 1e9])
        if r.h > ph: e[0] = max(e[0], r.h)
        if r.l < pl: e[1] = min(e[1], r.l)
        i = D.at(ts + pd.Timedelta(hours=1))
        j = i + 12 * 24 * 3  # до 3 днів
        for side, cond, stopp, tgt in ((-1, r.h > ph and r.c < ph, e[0], pl), (1, r.l < pl and r.c > pl, e[1], ph)):
            if side in dn or not cond or i >= D.n:
                continue
            dn.add(side)
            ent = D.o[i]
            sd = (ent - stopp) * side
            if sd <= 0:
                continue
            for tg, nm in ((abs(tgt - ent), "opp"), (abs(tgt - ent) / 2, "mid"), (2 * sd, "2R")):
                out.append(("wsw", nm, D.idx[i], side, D.trade(i, side, sd, j, tg), ts.dayofweek))
    return out


# ---------- 8. Стиснення волатильності: після NR4/NR7 дня — пробій вчорашнього діапазону, тримати до кінця наступного дня
def nr_break(D):
    out = []
    dd = D.daily.copy()
    rng = dd.h - dd.l
    dd["nr4"] = rng <= rng.rolling(4).min()
    dd["nr7"] = rng <= rng.rolling(7).min()
    idx = list(dd.index)
    tday = D.tday.to_numpy()
    starts = pd.Series(np.arange(D.n)).groupby(tday).first()
    ends = pd.Series(np.arange(D.n)).groupby(tday).last()
    for k in range(20, len(idx) - 3):
        row = dd.iloc[k]
        for nm in ("nr4", "nr7"):
            if not row[nm]:
                continue
            nd = idx[k + 1]
            if nd not in starts.index:
                continue
            a, b = int(starts[nd]), int(ends[nd])
            hh, ll = D.h[a:b], D.l[a:b]
            up = np.flatnonzero(hh > row.h)
            dn = np.flatnonzero(ll < row.l)
            ku = up[0] if len(up) else 10**9
            kd = dn[0] if len(dn) else 10**9
            if ku == kd == 10**9:
                continue
            side, kk = (1, ku) if ku < kd else (-1, kd)
            i = a + kk + 1
            nd2 = idx[k + 2]
            j = int(ends[nd2]) if nd2 in ends.index else b
            for sv in ("rng", "half"):
                sd = (row.h - row.l) * (1.0 if sv == "rng" else 0.5)
                for tp in (None, 2.0):
                    out.append(("nrb", f"{nm}_{sv}_{'hold' if tp is None else 'tp2'}", D.idx[min(i, D.n - 1)], side,
                                D.trade(i, side, sd, j, tp * sd if tp else None), nd.dayofweek))
    return out


# ---------- 9. Денний тренд + відкат в Азії: якщо 20-денний тренд вгору, а Азія (00–07 London) впала — лонг о 07:00, до 16:00/20:00
def trend_asia(D, days):
    out = []
    dd = D.daily
    for day, a, b in days:
        lm = D.lm[a:b]
        i7 = a + np.searchsorted(lm, 7 * 60)
        if i7 - a < 60 or i7 >= b:
            continue
        k = dd.index.searchsorted(D.tday[i7]) - 1
        if k < 25:
            continue
        tr = 1 if dd.c.iloc[k] > dd.c.iloc[k - 20] else -1
        A = dd.atr.iloc[k]
        asia = (D.o[i7] - D.o[a]) / A
        for th in (0.0, 0.2):
            if asia * tr < -th:  # Азія проти тренду
                for H1 in (16, 20):
                    ib = a + np.searchsorted(lm, H1 * 60)
                    for kk in (0.3, 0.5):
                        out.append(("tasia", f"th{th}_to{H1}_k{kk}", D.idx[i7], tr, D.trade(i7, tr, kk * A, ib), day.dayofweek))
    return out
