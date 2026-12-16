"""Пошук внутрішньоденних закономірностей для M1–M15 (запит 16.12). Нові сімейства, не WaveTrend:
  orb  — пробій діапазону відкриття сесії (Лондон 08:00 London, Нью-Йорк 09:30 NY), і «напрям першої свічки»
  imom — внутрішньоденний імпульс (Gao et al.): напрям руху з учорашнього закриття до 10:00/12:00 NY → угода в останні 30–60 хв
  asia — зняття азійського діапазону (00:00–07:00 London) у Лондоні: фейк (повернення назад) або продовження
  pdl  — зняття вчорашнього мінімуму/максимуму (день з 17:00 NY) і повернення (фейк) або продовження
  don  — пробій каналу Дончіана на M5/M15 з трейлінгом (тримати, поки тренд іде)
Режим intra:SYM:fam1,fam2. Друкує IN [fam, params…, підбір n,w,gw,gl, перевірка n,w,gw,gl, лонги gw,gl, шорти gw,gl, без_витрат gw,gl].
Вхід — на закритті свічки підтвердження (M1/M5/M15), стоп/тейк перевіряються по хвилинках, у межах однієї хвилинки — спершу стоп."""
import itertools
import json
import time

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]

from deep import ACOST
from wtx import load_any


@njit(cache=True)
def sim(h, l, c, ent, side, stop, tgt, iend, trail, tlen):
    """Для кожної угоди: вхід за c[ent], стоп/тейк по хвилинках до iend (вихід за c[iend]).
    trail>0: стоп підтягується за екстремумом останніх tlen хвилин (канал), лише в бік угоди."""
    n = len(ent)
    out = np.zeros(n)
    for k in range(n):
        i = ent[k]
        e = c[i]
        s = side[k]
        st = stop[k]
        tg = tgt[k]
        px = c[iend[k]]
        for j in range(i + 1, iend[k] + 1):
            if s == 1:
                if l[j] <= st:
                    px = st
                    break
                if tg > 0 and h[j] >= tg:
                    px = tg
                    break
                if trail[k] > 0 and j - tlen[k] > i:
                    m = l[j - tlen[k]]
                    for q in range(j - tlen[k] + 1, j + 1):
                        if l[q] < m:
                            m = l[q]
                    if m > st:
                        st = m
            else:
                if h[j] >= st:
                    px = st
                    break
                if tg > 0 and l[j] <= tg:
                    px = tg
                    break
                if trail[k] > 0 and j - tlen[k] > i:
                    m = h[j - tlen[k]]
                    for q in range(j - tlen[k] + 1, j + 1):
                        if h[q] > m:
                            m = h[q]
                    if m < st:
                        st = m
        out[k] = s * (px - e)
    return out


class D:
    """Хвилинні дані + календар сесій."""

    def __init__(self, sym):
        m1, _ = load_any(sym)
        m1 = m1[["open", "high", "low", "close"]]
        self.sym = sym
        self.cost = ACOST[sym]
        idx = m1.index
        self.t = idx
        self.o, self.h, self.l, self.c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
        lon = idx.tz_convert("Europe/London")
        ny = idx.tz_convert("America/New_York")
        self.lmin = (lon.hour * 60 + lon.minute).to_numpy()
        self.ldate = lon.normalize().tz_localize(None).to_numpy()
        self.nmin = (ny.hour * 60 + ny.minute).to_numpy()
        self.ndate = ny.normalize().tz_localize(None).to_numpy()
        tdl = (ny + pd.Timedelta(hours=7))  # торговий день FX: з 17:00 NY
        self.tdate = tdl.normalize().tz_localize(None).to_numpy()
        self.n = len(self.c)
        self.split_t = idx[int(self.n * 0.7)]
        self.split_i = int(self.n * 0.7)
        # денні діапазони торгового дня та ATR14 денний (відомий на початок дня)
        df = pd.DataFrame({"d": self.tdate, "h": self.h, "l": self.l, "c": self.c})
        dd = df.groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
        tr = np.maximum(dd.h - dd.l, np.maximum((dd.h - dd.c.shift()).abs(), (dd.l - dd.c.shift()).abs()))
        dd["atr"] = tr.rolling(14).mean().shift(1)
        dd["pdh"], dd["pdl"], dd["pdc"] = dd.h.shift(1), dd.l.shift(1), dd.c.shift(1)
        self.daily = dd
        print("DATA", sym, self.n, idx[0], idx[-1], "split", self.split_t, flush=True)

    def groups(self, key):
        """Початок і кінець індексів для кожного значення ключа дати (дані відсортовані за часом)."""
        k = getattr(self, key)
        brk = np.flatnonzero(k[1:] != k[:-1]) + 1
        st = np.r_[0, brk]
        en = np.r_[brk, self.n]
        return k[st], st, en


def first_idx(mask, a, b):
    w = np.flatnonzero(mask[a:b])
    return a + w[0] if len(w) else -1


def stats(dd, trades, tag):
    """trades: список (ent, side, stop, tgt, iend, trail, tlen). Друкує рядок IN."""
    if not trades:
        return
    a = np.array(trades, dtype=np.float64)
    ent = a[:, 0].astype(np.int64)
    side = a[:, 1].astype(np.int64)
    pnl = sim(dd.h, dd.l, dd.c, ent, side, a[:, 2], a[:, 3], a[:, 4].astype(np.int64), a[:, 5].astype(np.int64), a[:, 6].astype(np.int64))
    risk = np.abs(dd.c[ent] - a[:, 2])
    ok = risk > 0
    r0 = pnl[ok] / risk[ok]
    r = (pnl[ok] - dd.cost) / risk[ok]
    part = ent[ok] >= dd.split_i
    sd = side[ok]
    res = []
    for m in (~part, part):
        x = r[m]
        res += [int(m.sum()), int((x > 0).sum()), round(float(x[x > 0].sum()), 2), round(float(-x[x < 0].sum()), 2)]
    for m in (sd == 1, sd == -1):
        x = r[m]
        res += [round(float(x[x > 0].sum()), 2), round(float(-x[x < 0].sum()), 2)]
    res += [round(float(r0[r0 > 0].sum()), 2), round(float(-r0[r0 < 0].sum()), 2)]
    res += [round(float(np.median(risk[ok] / dd.c[ent[ok]]) * 1e4), 2)]  # медіанний стоп, б.п.
    print("IN " + json.dumps(tag + res), flush=True)


# ---------------- сімейства ----------------

def fam_orb(dd):
    """Пробій діапазону відкриття. sess: L (08:00 London, кінець 16:30) / N (09:30 NY, кінець 15:55).
    N хв діапазону; conf: 1/5 — закриття хвилинки/5-хв свічки за межею; dir — напрям самої діапазонної свічки (вхід на її закритті).
    stop: opp (інша межа) / mid; exit: тейк kR або eod; flt: all / narrow (діапазон < 0.25 денного ATR) / wide."""
    for sess in ("L", "N"):
        key = "ldate" if sess == "L" else "ndate"
        mins = dd.lmin if sess == "L" else dd.nmin
        s0, s1 = (480, 990) if sess == "L" else (570, 955)
        dates, st, en = dd.groups(key)
        dmap = dd.daily
        days = []
        for dt, a, b in zip(dates, st, en):
            mm = mins[a:b]
            ia = np.searchsorted(mm, s0)
            ie = np.searchsorted(mm, s1)
            if ia >= len(mm) or mm[ia] != s0 or ie <= ia + 60:
                continue
            days.append((a + ia, a + ie - 1, pd.Timestamp(dt)))
        for N in (5, 15, 30, 60):
            for conf in ("1", "5", "dir"):
                if conf == "dir" and N > 15:
                    continue
                base = []
                for i0, iend, dt in days:
                    rh = dd.h[i0:i0 + N].max()
                    rl = dd.l[i0:i0 + N].min()
                    ri = i0 + N - 1
                    if rh <= rl:
                        continue
                    if conf == "dir":
                        side = 1 if dd.c[ri] > dd.o[i0] else -1 if dd.c[ri] < dd.o[i0] else 0
                        if side == 0:
                            continue
                        ent = ri
                    else:
                        step = int(conf)
                        lim = min(iend, ri + 180)
                        ent, side = -1, 0
                        for j in range(ri + step, lim, step):
                            if dd.c[j] > rh:
                                ent, side = j, 1
                                break
                            if dd.c[j] < rl:
                                ent, side = j, -1
                                break
                        if ent < 0:
                            continue
                    # денний ATR торгового дня цієї дати
                    td = pd.Timestamp(dd.tdate[ri])
                    atr = dmap.atr.get(td, np.nan)
                    base.append((ent, side, rh, rl, iend, (rh - rl) / atr if atr and atr == atr else np.nan))
                for stp in ("opp", "mid"):
                    for ex in ("1", "2", "3", "5", "eod"):
                        for flt in ("all", "narrow", "wide"):
                            tr = []
                            for ent, side, rh, rl, iend, rel in base:
                                if flt == "narrow" and not (rel < 0.25):
                                    continue
                                if flt == "wide" and not (rel >= 0.25):
                                    continue
                                e = dd.c[ent]
                                sp = (rl if side == 1 else rh) if stp == "opp" else (rh + rl) / 2
                                R = side * (e - sp)
                                if R <= 0:
                                    continue
                                tg = e + side * float(ex) * R if ex != "eod" else 0.0
                                tr.append((ent, side, sp, tg, iend, 0, 0))
                            stats(dd, tr, ["orb", sess, N, conf, stp, ex, flt])


def fam_imom(dd):
    """Gao et al.: знак руху з учорашнього закриття (15:59 NY) до T1 (10:00 / 12:00 / 14:00 NY) → угода з T2 (15:00 / 15:30) до 15:59.
    Стоп — 1.0 денного ATR×k (широкий, страховка), тейку немає."""
    dates, st, en = dd.groups("ndate")
    prev_close = None
    rows = []
    for dt, a, b in zip(dates, st, en):
        mm = dd.nmin[a:b]
        def at(m):
            k = np.searchsorted(mm, m)
            return a + k if k < len(mm) and mm[k] <= m + 2 else -1
        i_end = at(959)
        if i_end < 0 or not (mm[min(len(mm) - 1, i_end - a)] >= 955):
            prev_close = None
            continue
        row = {"pc": prev_close, "i": {m: at(m) for m in (570, 600, 720, 840, 900, 930, 959)}, "td": pd.Timestamp(dd.tdate[i_end])}
        rows.append(row)
        prev_close = dd.c[i_end]
    for t1 in (600, 720, 840):
        for t2 in (900, 930):
            for ref in ("pc", "open"):
                for k in (0.5, 1.0):
                    tr = []
                    for rw in rows:
                        i1, i2, ie, io = rw["i"][t1], rw["i"][t2], rw["i"][959], rw["i"][570]
                        if min(i1, i2, ie) < 0 or i2 <= i1:
                            continue
                        refp = rw["pc"] if ref == "pc" else (dd.o[io] if io >= 0 else None)
                        if refp is None:
                            continue
                        mv = dd.c[i1] - refp
                        if mv == 0:
                            continue
                        side = 1 if mv > 0 else -1
                        atr = dd.daily.atr.get(rw["td"], np.nan)
                        if not atr == atr:
                            continue
                        sp = dd.c[i2] - side * k * atr
                        tr.append((i2, side, sp, 0.0, ie, 0, 0))
                    stats(dd, tr, ["imom", t1, t2, ref, k])


def fam_asia(dd):
    """Азійський діапазон 00:00–07:00 London; вікно 07:00–11:00 London.
    mode fade: ціна виходить за межу, потім свічка conf закривається назад усередину → угода в протилежний бік,
    стоп за екстремумом зняття (+0.1 діапазону); mode cont: закриття conf за межею → у бік пробою, стоп = середина діапазону.
    ціль: mid / opp (протилежна межа) / 1R / 2R / 3R / eod (16:30 London)."""
    dates, st, en = dd.groups("ldate")
    days = []
    for dt, a, b in zip(dates, st, en):
        mm = dd.lmin[a:b]
        i0 = a + np.searchsorted(mm, 0)
        i7 = a + np.searchsorted(mm, 420)
        i11 = a + np.searchsorted(mm, 660)
        ie = a + np.searchsorted(mm, 990) - 1
        if i7 - i0 < 300 or ie <= i11 or i11 - i7 < 200:
            continue
        days.append((i0, i7, i11, ie))
    for conf in (1, 5, 15):
        base = {"fade": [], "cont": []}
        for i0, i7, i11, ie in days:
            ah = dd.h[i0:i7].max()
            al = dd.l[i0:i7].min()
            if ah <= al:
                continue
            # продовження: перше закриття conf-свічки за межею
            j = i7 + conf - 1
            while j < i11:
                if dd.c[j] > ah:
                    base["cont"].append((j, 1, ah, al, ie, (ah + al) / 2))
                    break
                if dd.c[j] < al:
                    base["cont"].append((j, -1, ah, al, ie, (ah + al) / 2))
                    break
                j += conf
            # фейк: спершу вихід (high>ah або low<al), потім закриття conf назад усередину
            swept, ext = 0, 0.0
            j = i7
            while j < i11:
                if swept == 0:
                    if dd.h[j] > ah:
                        swept, ext = 1, dd.h[j]
                    elif dd.l[j] < al:
                        swept, ext = -1, dd.l[j]
                else:
                    ext = max(ext, dd.h[j]) if swept == 1 else min(ext, dd.l[j])
                    if (j + 1 - i7) % conf == 0:
                        if swept == 1 and dd.c[j] < ah:
                            sp = ext + 0.1 * (ah - al)
                            base["fade"].append((j, -1, ah, al, ie, sp))
                            break
                        if swept == -1 and dd.c[j] > al:
                            sp = ext - 0.1 * (ah - al)
                            base["fade"].append((j, 1, ah, al, ie, sp))
                            break
                j += 1
        for mode in ("fade", "cont"):
            for tgt in ("mid", "opp", "1", "2", "3", "eod"):
                if mode == "cont" and tgt in ("mid", "opp"):
                    continue
                tr = []
                for ent, side, ah, al, ie, sp in base[mode]:
                    e = dd.c[ent]
                    R = side * (e - sp)
                    if R <= 0:
                        continue
                    if tgt == "mid":
                        tg = (ah + al) / 2
                    elif tgt == "opp":
                        tg = al if side == -1 else ah
                    elif tgt == "eod":
                        tg = 0.0
                    else:
                        tg = e + side * float(tgt) * R
                    if tg and side * (tg - e) <= 0:
                        continue
                    tr.append((ent, side, sp, tg, ie, 0, 0))
                stats(dd, tr, ["asia", mode, conf, tgt])


def fam_pdl(dd):
    """Вчорашні high/low торгового дня (з 17:00 NY). Вікно: сесія (07:00–20:00 UTC) поточного дня.
    fade: зняття PDL і закриття conf назад вище → лонг, стоп під мінімумом зняття (−0.05 ATR); дзеркально для PDH.
    cont: закриття conf за PDH → лонг, стоп = PDH − 0.25 ATR.
    ціль: 1R/2R/3R/5R, mid (середина вчорашнього дня), opp (протилежний рівень), eod (20:00 UTC)."""
    dates, st, en = dd.groups("tdate")
    hr = dd.t.hour.to_numpy()
    rows = []
    for dt, a, b in zip(dates, st, en):
        td = pd.Timestamp(dt)
        if td not in dd.daily.index:
            continue
        r = dd.daily.loc[td]
        if not (r.atr == r.atr and r.pdh == r.pdh):
            continue
        hh = hr[a:b]
        w = np.flatnonzero((hh >= 7) & (hh < 20))
        if len(w) < 300:
            continue
        rows.append((a + w[0], a + w[-1], r.pdh, r.pdl, r.atr))
    for conf in (1, 5, 15):
        base = {"fade": [], "cont": []}
        for ia, ie, pdh, pdl, atr in rows:
            # cont
            j = ia + conf - 1
            while j < ie:
                if dd.c[j] > pdh:
                    base["cont"].append((j, 1, pdh, pdl, ie, pdh - 0.25 * atr))
                    break
                if dd.c[j] < pdl:
                    base["cont"].append((j, -1, pdh, pdl, ie, pdl + 0.25 * atr))
                    break
                j += conf
            swept, ext = 0, 0.0
            for j in range(ia, ie):
                if swept == 0:
                    if dd.l[j] < pdl:
                        swept, ext = -1, dd.l[j]
                    elif dd.h[j] > pdh:
                        swept, ext = 1, dd.h[j]
                else:
                    ext = max(ext, dd.h[j]) if swept == 1 else min(ext, dd.l[j])
                    if (j + 1 - ia) % conf == 0:
                        if swept == -1 and dd.c[j] > pdl:
                            base["fade"].append((j, 1, pdh, pdl, ie, ext - 0.05 * atr))
                            break
                        if swept == 1 and dd.c[j] < pdh:
                            base["fade"].append((j, -1, pdh, pdl, ie, ext + 0.05 * atr))
                            break
        for mode in ("fade", "cont"):
            for tgt in ("1", "2", "3", "5", "mid", "opp", "eod"):
                tr = []
                for ent, side, pdh, pdl, ie, sp in base[mode]:
                    e = dd.c[ent]
                    R = side * (e - sp)
                    if R <= 0:
                        continue
                    if tgt == "mid":
                        tg = (pdh + pdl) / 2
                    elif tgt == "opp":
                        tg = pdh if side == 1 else pdl
                    elif tgt == "eod":
                        tg = 0.0
                    else:
                        tg = e + side * float(tgt) * R
                    if tg and side * (tg - e) <= 0:
                        continue
                    tr.append((ent, side, sp, tg, ie, 0, 0))
                stats(dd, tr, ["pdl", mode, conf, tgt])


def fam_don(dd):
    """Пробій каналу Дончіана на ТФ (5/15 хв): закриття вище максимуму N свічок → лонг. Стоп — мінімум N/2 свічок,
    далі трейлінг за мінімумом N/2 свічок (у хвилинах), вихід не пізніше ніж через H свічок. Сесія: all / 07–20 UTC.
    Пауза між угодами: нова лише після закриття попередньої (перевіряється по iend приблизно — без перекриття входів)."""
    hr = dd.t.hour.to_numpy()
    for tf in (5, 15):
        nb = dd.n // tf
        hh = dd.h[:nb * tf].reshape(nb, tf).max(1)
        ll = dd.l[:nb * tf].reshape(nb, tf).min(1)
        cc = dd.c[:nb * tf].reshape(nb, tf)[:, -1]
        for N in (20, 40, 80):
            up = pd.Series(hh).rolling(N).max().shift(1).to_numpy()
            dn = pd.Series(ll).rolling(N).min().shift(1).to_numpy()
            ex2 = pd.Series(ll).rolling(N // 2).min().to_numpy()
            ex2h = pd.Series(hh).rolling(N // 2).max().to_numpy()
            for ss in ("all", "ln"):
                for Hmax in (48, 192):
                    tr = []
                    busy = -1
                    for k in range(N, nb - 1):
                        i = k * tf + tf - 1
                        if i <= busy:
                            continue
                        if ss == "ln" and not (7 <= hr[i] < 20):
                            continue
                        side = 1 if cc[k] > up[k] else -1 if cc[k] < dn[k] else 0
                        if side == 0:
                            continue
                        sp = ex2[k] if side == 1 else ex2h[k]
                        if side * (dd.c[i] - sp) <= 0:
                            continue
                        iend = min(dd.n - 1, i + Hmax * tf)
                        tr.append((i, side, sp, 0.0, iend, 1, (N // 2) * tf))
                        busy = iend  # грубо: не відкривати нову, поки ця могла бути відкрита
                    stats(dd, tr, ["don", tf, N, ss, Hmax])


FAMS = {"orb": fam_orb, "imom": fam_imom, "asia": fam_asia, "pdl": fam_pdl, "don": fam_don}


def run(arg):
    p = arg.split(":")
    sym = p[0]
    fams = p[1].split(",") if len(p) > 1 and p[1] else list(FAMS)
    t0 = time.time()
    dd = D(sym)
    for f in fams:
        FAMS[f](dd)
        print("FAMDONE", f, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)
