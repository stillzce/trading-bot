"""Глибше дослідження для золота, індексів і валют: сесійні та ICT-концепції, поведінка біля відкриття,
сезонність, режими волатильності, ліквідність тижня. Режим fxd:SYM (SYM з Dukascopy).
Друкує FXD <гіпотеза|параметри|бік> <по роках 2020…2026: n,sumR,wins,grossW,grossL>.
Усі входи/виходи симулюються по хвилинках; стоп перевіряється першим; витрати — mtfx.COST."""
import json
import time

import numpy as np
import pandas as pd

from mtfx import COST
from wtx import load_any

YEARS = list(range(2020, 2027))
IDX = ("USA500IDXUSD", "USATECHIDXUSD")


class Book:
    def __init__(self, sym, h, l, c, yrs, cost):
        self.h, self.l, self.c, self.yrs, self.cost = h, l, c, yrs, cost
        self.res = {}

    def sim(self, i, side, e, stop, tgt, j_end):
        """i — хвилина входу (вхід по ціні e у цій хвилині), стоп/ціль ціною; j_end — остання хвилина утримання."""
        R = side * (e - stop)
        if not (R > 0) or j_end <= i:
            return None
        h, l = self.h[i + 1:j_end + 1], self.l[i + 1:j_end + 1]
        if len(h) == 0:
            return None
        fav = (h - e) if side == 1 else (e - l)
        adv = (e - l) if side == 1 else (h - e)
        si = np.searchsorted(np.maximum.accumulate(adv), R, side="left")
        if tgt is not None:
            T = side * (tgt - e)
            if T <= 0:
                return None
            ti = np.searchsorted(np.maximum.accumulate(fav), T, side="left")
            if ti < si:
                return T / R - self.cost * e / R
        if si < len(adv):
            return -1.0 - self.cost * e / R
        return side * (self.c[j_end] - e) / R - self.cost * e / R

    def add(self, key, i, r):
        if r is None or not np.isfinite(r):
            return
        y = int(self.yrs[i])
        a = self.res.setdefault(key, {}).setdefault(y, [0, 0.0, 0, 0.0, 0.0])
        a[0] += 1
        a[1] += r
        a[2] += r > 0
        if r > 0:
            a[3] += r
        else:
            a[4] -= r

    def dump(self, sym):
        for key, d in self.res.items():
            out = [[int(d.get(y, [0] * 5)[0]), round(float(d.get(y, [0] * 5)[1]), 2), int(d.get(y, [0] * 5)[2]),
                    round(float(d.get(y, [0] * 5)[3]), 2), round(float(d.get(y, [0] * 5)[4]), 2)] for y in YEARS]
            print("FXD", f"{sym}|{key}", json.dumps(out, separators=(",", ":")), flush=True)


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    m1, cost = load_any(sym)
    m1 = m1[m1.index >= pd.Timestamp("2019-12-01", tz="UTC")]
    h, l, c, o = (m1[k].to_numpy() for k in ("high", "low", "close", "open"))
    n = len(c)
    ny = m1.index.tz_convert("America/New_York")
    nym = (ny.hour * 60 + ny.minute).to_numpy()
    yrs = m1.index.year.to_numpy()
    # «торговий день» FX: починається о 17:00 Нью-Йорка
    fxday = (ny - pd.Timedelta(hours=17)).normalize().tz_localize(None).values.astype("datetime64[D]").astype(np.int64)
    calday = ny.normalize().tz_localize(None).values.astype("datetime64[D]").astype(np.int64)
    B = Book(sym, h, l, c, yrs, cost)
    is_idx = sym in IDX
    print("DATA", sym, n, flush=True)

    # денні бари (FX-день) і ATR
    dfd = pd.DataFrame({"d": fxday, "h": h, "l": l, "c": c, "o": o})
    dg = dfd.groupby("d").agg(h=("h", "max"), l=("l", "min"), o=("o", "first"), c=("c", "last"))
    dg["tr"] = np.maximum(dg.h - dg.l, np.maximum((dg.h - dg.c.shift()).abs(), (dg.l - dg.c.shift()).abs()))
    dg["atr"] = dg.tr.rolling(14).mean().shift(1)  # відомий на початок дня
    dg["pdh"], dg["pdl"], dg["pdc"] = dg.h.shift(), dg.l.shift(), dg.c.shift()
    dg["rng"] = dg.h - dg.l
    dg["nr7"] = (dg.rng == dg.rng.rolling(7).min()).shift(1)
    dg["ret"] = dg.c / dg.c.shift() - 1
    dg["z"] = (dg.ret / dg.ret.rolling(20).std()).shift(1)
    dg["e20"] = dg.c.ewm(span=20, adjust=False).mean().shift(1)
    dmap = {k: i for i, k in enumerate(dg.index)}
    di = np.array([dmap[d] for d in fxday])
    ATR = dg.atr.to_numpy()[di]
    PDH, PDL, PDC = dg.pdh.to_numpy()[di], dg.pdl.to_numpy()[di], dg.pdc.to_numpy()[di]
    E20 = dg.e20.to_numpy()[di]
    starts = np.r_[0, np.flatnonzero(np.diff(fxday)) + 1]
    ends = np.r_[starts[1:] - 1, n - 1]

    def first_idx(lo_i, hi_i, cond):
        if hi_i <= lo_i:
            return None
        k = np.flatnonzero(cond(slice(lo_i, hi_i)))
        return lo_i + int(k[0]) if len(k) else None

    # ---------- H1: ICT Silver Bullet / killzones: зняття ліквідності сесії + FVG у вікні ----------
    WINDOWS = {"ldn03": (180, 240), "am10": (600, 660), "pm14": (840, 900)}
    for s0, s1 in zip(starts, ends):
        if ATR[s0] != ATR[s0]:
            continue
        seg_m = nym[s0:s1 + 1]
        for wn, (w0, w1) in WINDOWS.items():
            wi = np.flatnonzero((seg_m >= w0) & (seg_m < w1))
            if len(wi) < 20:
                continue
            a, b = s0 + wi[0], s0 + wi[-1]
            hi0, lo0 = h[s0:a].max() if a > s0 else h[a], l[s0:a].min() if a > s0 else l[a]
            for side in (1, -1):
                # зняття: для лонга — новий мінімум нижче lo0 у вікні
                sw = first_idx(a, b, (lambda s: l[s] < lo0) if side == 1 else (lambda s: h[s] > hi0))
                if sw is None:
                    continue
                for ftf in (1, 3):
                    # FVG у бік угоди після зняття (на 1- або 3-хвилинках)
                    entry = None
                    k = sw + 2 * ftf
                    while k + ftf <= b:
                        if ftf == 1:
                            g0h, g0l, g2h, g2l = h[k - 2], l[k - 2], h[k], l[k]
                        else:
                            g0h, g0l = h[k - 3 * ftf + 1:k - 2 * ftf + 1].max(), l[k - 3 * ftf + 1:k - 2 * ftf + 1].min()
                            g2h, g2l = h[k - ftf + 1:k + 1].max(), l[k - ftf + 1:k + 1].min()
                        if (side == 1 and g2l > g0h) or (side == -1 and g2h < g0l):
                            edge = g2l if side == 1 else g2h
                            ext = l[sw:k + 1].min() if side == 1 else h[sw:k + 1].max()
                            f = first_idx(k + 1, b + 1, (lambda s: l[s] <= edge) if side == 1 else (lambda s: h[s] >= edge))
                            if f is not None:
                                entry = (f, edge, ext - side * 0.05 * ATR[s0])
                            break
                        k += ftf
                    if entry is None:
                        continue
                    f, e, stop = entry
                    if side * (e - stop) < 0.05 * ATR[s0]:
                        continue
                    opp = hi0 if side == 1 else lo0
                    jend = min(ends[np.searchsorted(starts, s0, side="right") - 1], f + 480)
                    for tn, tg in (("2R", e + side * 2 * side * (e - stop)), ("3R", e + side * 3 * side * (e - stop)),
                                   ("liq", opp if side * (opp - e) > 0 else None)):
                        if tn == "liq" and tg is None:
                            continue
                        B.add(f"sb|{wn}|f{ftf}|{tn}|{side}", f, B.sim(f, side, e, stop, tg, jend))

    # ---------- H2: Judas swing на відкритті (Лондон 03:00 NY для FX/золота, Нью-Йорк 09:30 для індексів) ----------
    opens = {"ny930": 570} if is_idx else {"ldn03": 180, "ny830": 510}
    for s0, s1 in zip(starts, ends):
        if ATR[s0] != ATR[s0]:
            continue
        seg_m = nym[s0:s1 + 1]
        for on, om in opens.items():
            oi_ = np.flatnonzero(((seg_m - 1020) % 1440) >= (om - 1020) % 1440)
            if not len(oi_):
                continue
            a = s0 + oi_[0]
            pre_h, pre_l = h[s0:a].max() if a > s0 else h[a], l[s0:a].min() if a > s0 else l[a]
            for wlen in (30, 60):
                b = min(s1, a + wlen)
                for side in (1, -1):
                    # фальшивий рух проти: для лонга зняли premarket low, потім закриття назад вище нього
                    sw = first_idx(a, b, (lambda s: l[s] < pre_l) if side == 1 else (lambda s: h[s] > pre_h))
                    if sw is None:
                        continue
                    lvl = pre_l if side == 1 else pre_h
                    rc = first_idx(sw, b + 1, (lambda s: c[s] > lvl) if side == 1 else (lambda s: c[s] < lvl))
                    if rc is None:
                        continue
                    ext = l[sw:rc + 1].min() if side == 1 else h[sw:rc + 1].max()
                    e, stop = c[rc], ext - side * 0.05 * ATR[s0]
                    jend = min(s1, rc + 6 * 60)
                    opp = pre_h if side == 1 else pre_l
                    for tn, tg in (("2R", e + 2 * (e - stop)), ("eod", None), ("liq", opp if side * (opp - e) > 0 else None)):
                        if tn == "liq" and tg is None:
                            continue
                        B.add(f"judas|{on}|w{wlen}|{tn}|{side}", rc, B.sim(rc, side, e, stop, tg, jend))

    # ---------- H3: денні патерни: NR7-пробій, фейд z>2, тренд-продовження, пробій учорашнього діапазону ----------
    for s0, s1 in zip(starts, ends):
        d = dg.iloc[di[s0]]
        if d.atr != d.atr or d.pdh != d.pdh:
            continue
        seg = slice(s0, s1 + 1)
        # NR7: пробій учорашнього діапазону після найвужчого дня з 7
        if d.nr7 is True or d.nr7 == 1.0:
            for side in (1, -1):
                lvl = d.pdh if side == 1 else d.pdl
                bi = first_idx(s0, s1 + 1, (lambda s: c[s] > lvl) if side == 1 else (lambda s: c[s] < lvl))
                if bi is not None:
                    stop = d.pdl if side == 1 else d.pdh
                    B.add(f"nr7|bo|eod|{side}", bi, B.sim(bi, side, c[bi], stop, None, s1))
                    B.add(f"nr7|bo|2R|{side}", bi, B.sim(bi, side, c[bi], stop, c[bi] + 2 * (c[bi] - stop), s1))
        # фейд великого руху: вчора |z|>2 → сьогодні проти, від відкриття до кінця дня, стоп 1 ATR
        if d.z == d.z and abs(d.z) > 2:
            side = -1 if d.z > 0 else 1
            e = o[s0]
            B.add(f"zfade|2|eod|{side}", s0, B.sim(s0, side, e, e - side * d.atr, None, s1))
            B.add(f"zfollow|2|eod|{-side}", s0, B.sim(s0, -side, e, e + side * d.atr, None, s1))
        # зняття учорашнього хаю/лою і повернення (H1 закриття) — «turtle soup»
        hh = pd.Series(c[seg]).groupby(np.arange(s1 - s0 + 1) // 60).last().to_numpy()
        for side in (1, -1):
            lvl = d.pdl if side == 1 else d.pdh
            sw = first_idx(s0, s1 + 1, (lambda s: l[s] < lvl) if side == 1 else (lambda s: h[s] > lvl))
            if sw is None:
                continue
            # закриття години назад за рівнем
            hr_end = s0 + ((sw - s0) // 60 + 1) * 60 - 1
            if hr_end > s1:
                continue
            ok = c[hr_end] > lvl if side == 1 else c[hr_end] < lvl
            if ok:
                ext = l[s0:hr_end + 1].min() if side == 1 else h[s0:hr_end + 1].max()
                e, stop = c[hr_end], ext - side * 0.05 * d.atr
                for tn, tg in (("2R", e + 2 * (e - stop)), ("3R", e + 3 * (e - stop)), ("eod", None)):
                    B.add(f"soup_pd|h1|{tn}|{side}", hr_end, B.sim(hr_end, side, e, stop, tg, min(n - 1, s1 + 1440)))
        _ = hh

    # ---------- H4: тиждень: зняття хаю/лою минулого тижня і повернення (H4 закриття) ----------
    wk = (ny - pd.Timedelta(hours=17)).tz_localize(None).to_period("W-FRI").astype(str).to_numpy()
    wdf = pd.DataFrame({"w": wk, "h": h, "l": l})
    wg = wdf.groupby("w", sort=False).agg(h=("h", "max"), l=("l", "min"))
    wg["ph"], wg["pl"] = wg.h.shift(), wg.l.shift()
    wst = np.r_[0, np.flatnonzero(wk[1:] != wk[:-1]) + 1]
    wen = np.r_[wst[1:] - 1, n - 1]
    for w0, w1 in zip(wst, wen):
        row = wg.loc[wk[w0]]
        if row.ph != row.ph or ATR[w0] != ATR[w0]:
            continue
        for side in (1, -1):
            lvl = row.pl if side == 1 else row.ph
            sw = first_idx(w0, w1 + 1, (lambda s: l[s] < lvl) if side == 1 else (lambda s: h[s] > lvl))
            if sw is None:
                continue
            b4 = w0 + ((sw - w0) // 240 + 1) * 240 - 1
            if b4 > w1:
                continue
            if (c[b4] > lvl) if side == 1 else (c[b4] < lvl):
                ext = l[w0:b4 + 1].min() if side == 1 else h[w0:b4 + 1].max()
                e, stop = c[b4], ext - side * 0.05 * ATR[w0]
                mid = (row.ph + row.pl) / 2
                for tn, tg in (("2R", e + 2 * (e - stop)), ("3R", e + 3 * (e - stop)), ("mid", mid if side * (mid - e) > 0 else None)):
                    if tn == "mid" and tg is None:
                        continue
                    B.add(f"soup_pw|h4|{tn}|{side}", b4, B.sim(b4, side, e, stop, tg, min(n - 1, b4 + 7 * 1440)))

    # ---------- H5: індекси — нічний дрейф, гепи, моментум першої/останньої півгодини, кінець місяця ----------
    if is_idx:
        cd_st = np.r_[0, np.flatnonzero(np.diff(calday)) + 1]
        cd_en = np.r_[cd_st[1:] - 1, n - 1]
        sess = []
        for s0, s1 in zip(cd_st, cd_en):
            mm = nym[s0:s1 + 1]
            io = np.flatnonzero(mm >= 570)
            ic = np.flatnonzero(mm >= 959)
            if len(io) and len(ic) and ic[0] > io[0]:
                sess.append((s0 + io[0], s0 + ic[0], s0))
        prev_close = None
        for k_, (io_, ic_, s0) in enumerate(sess):
            atr_ = ATR[io_]
            if atr_ != atr_:
                prev_close = (ic_, c[ic_])
                continue
            if prev_close is not None:
                pci, pc = prev_close
                # нічний дрейф: лонг від закриття до відкриття
                B.add("idx|overnight|long|1", pci, B.sim(pci, 1, pc, pc - atr_, None, io_))
                # геп-фейд
                gap = (o[io_] - pc) / atr_
                for gth in (0.3, 0.6):
                    if abs(gap) > gth:
                        side = -1 if gap > 0 else 1
                        B.add(f"idx|gapfade|{gth}|{side}", io_, B.sim(io_, side, o[io_], o[io_] - side * abs(o[io_] - pc), pc, ic_))
                        B.add(f"idx|gapgo|{gth}|{-side}", io_, B.sim(io_, -side, o[io_], o[io_] + side * abs(o[io_] - pc), None, ic_))
                # внутрішньоденний моментум: знак (15:30 − учорашнє закриття) → останні 30 хв
                i330 = io_ + 360
                if i330 < ic_:
                    side = 1 if c[i330] > pc else -1
                    B.add(f"idx|lasthalf|mom|{side}", i330, B.sim(i330, side, c[i330], c[i330] - side * 0.5 * atr_, None, ic_))
                # перша півгодина визначає день
                i30 = io_ + 30
                side = 1 if c[i30] > o[io_] else -1
                B.add(f"idx|first30|follow|{side}", i30, B.sim(i30, side, c[i30], c[i30] - side * 0.5 * atr_, None, ic_))
                B.add(f"idx|first30|fade|{-side}", i30, B.sim(i30, -side, c[i30], c[i30] + side * 0.5 * atr_, None, ic_))
            prev_close = (ic_, c[ic_])
        # кінець/початок місяця: лонг з закриття 4-го з кінця торгового дня до закриття 3-го дня місяця
        sd = pd.DataFrame({"io": [s[0] for s in sess], "ic": [s[1] for s in sess]})
        sd["m"] = pd.DatetimeIndex(m1.index[sd.io]).tz_convert("America/New_York").to_period("M").astype(str)
        g = sd.groupby("m")
        months = list(g.groups.keys())
        for mi in range(len(months) - 1):
            cur, nxt = g.get_group(months[mi]), g.get_group(months[mi + 1])
            if len(cur) < 5 or len(nxt) < 3:
                continue
            ei, xi = int(cur.ic.iloc[-5]), int(nxt.ic.iloc[2])
            atr_ = ATR[ei]
            if atr_ == atr_:
                B.add("idx|tom|long|1", ei, B.sim(ei, 1, c[ei], c[ei] - 2 * atr_, None, xi))

    # ---------- H6: Азійський діапазон: вузький → пробій у Лондоні; широкий → фейд ----------
    asia_rng = []
    for s0, s1 in zip(starts, ends):
        mm = nym[s0:s1 + 1]
        ai = np.flatnonzero((mm >= 19 * 60) | (mm < 2 * 60))
        li = np.flatnonzero((mm >= 2 * 60) & (mm < 11 * 60))
        if len(ai) < 100 or not len(li) or ATR[s0] != ATR[s0]:
            asia_rng.append(np.nan)
            continue
        ah, al = h[s0 + ai].max(), l[s0 + ai].min()
        rr = (ah - al) / ATR[s0]
        asia_rng.append(rr)
        a, b = s0 + li[0], s0 + li[-1]
        for side in (1, -1):
            lvl = ah if side == 1 else al
            bi = first_idx(a, b + 1, (lambda s: c[s] > lvl) if side == 1 else (lambda s: c[s] < lvl))
            if bi is None:
                continue
            stop = (ah + al) / 2
            tag = "narrow" if rr < 0.35 else ("mid" if rr < 0.6 else "wide")
            for tn, tg in (("2R", c[bi] + 2 * (c[bi] - stop)), ("eod", None)):
                B.add(f"asia|{tag}|bo|{tn}|{side}", bi, B.sim(bi, side, c[bi], stop, tg, s1))
            # фейд пробою: повернення в діапазон
            back = first_idx(bi, b + 1, (lambda s: c[s] < lvl) if side == 1 else (lambda s: c[s] > lvl))
            if back is not None:
                ext = h[bi:back + 1].max() if side == 1 else l[bi:back + 1].min()
                e = c[back]
                tg = al if side == 1 else ah
                B.add(f"asia|{tag}|fail|opp|{-side}", back, B.sim(back, -side, e, ext + side * 0.05 * ATR[s0], tg, s1))

    # ---------- H7: імпульсна свічка M15 у бік денного тренду → вхід на відкаті 50% ----------
    m15 = pd.DataFrame({"h": h, "l": l, "o": o, "c": c}, index=m1.index).resample("15min").agg({"h": "max", "l": "min", "o": "first", "c": "last"}).dropna()
    t15 = m1.index.searchsorted(m15.index)
    tr15 = (m15.h - m15.l).rolling(20).mean().to_numpy()
    for q in range(25, len(m15) - 1):
        body = m15.c.iloc[q] - m15.o.iloc[q]
        if not tr15[q - 1] > 0 or abs(body) < 2.0 * tr15[q - 1]:
            continue
        side = 1 if body > 0 else -1
        i_end = int(t15[q + 1]) if q + 1 < len(t15) else n - 1
        if i_end >= n - 2:
            continue
        trend_ok = (side * (c[i_end - 1] - E20[i_end - 1]) > 0) if E20[i_end - 1] == E20[i_end - 1] else False
        mid = (m15.h.iloc[q] + m15.l.iloc[q]) / 2
        stop = m15.l.iloc[q] if side == 1 else m15.h.iloc[q]
        f = first_idx(i_end, min(n, i_end + 240), (lambda s: l[s] <= mid) if side == 1 else (lambda s: h[s] >= mid))
        if f is None:
            continue
        for tn, mult in (("2R", 2), ("3R", 3)):
            r = B.sim(f, side, mid, stop, mid + mult * (mid - stop), min(n - 1, f + 1440))
            B.add(f"disp15|{'trend' if trend_ok else 'counter'}|{tn}|{side}", f, r)

    B.dump(sym)
    print("DONE", sym, f"{time.time() - t0:.0f}c", flush=True)
