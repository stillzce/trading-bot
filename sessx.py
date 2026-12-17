"""Сесійні ефекти індексів США (запит 17.12): нічний дрейф, гепи на відкритті (закриття/продовження), кінець-початок місяця.
Режим sessx:SYM. Друкує SX [назва, параметри…, підбір n,w,gw,gl, перевірка n,w,gw,gl] у R (R = ризик угоди)."""
import json

import numpy as np
import pandas as pd

from deep import ACOST
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5})


def out(tag, r, part):
    res = []
    for m in (part == 0, part == 1):
        x = r[m]
        res += [int(m.sum()), int((x > 0).sum()), round(float(x[x > 0].sum()), 2), round(float(-x[x < 0].sum()), 2)]
    print("SX " + json.dumps(tag + res), flush=True)


def run(arg):
    sym = arg.split(":")[0]
    if sym == "USA30IDXUSD":
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    n = len(c)
    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    days = []
    for a, b in zip(st, en):
        x = mm[a:b]
        i0 = np.searchsorted(x, 570)
        i5 = np.searchsorted(x, 575)
        ic = np.searchsorted(x, 959)
        if i0 >= len(x) or x[i0] != 570 or ic >= len(x) or x[ic] != 959:
            continue
        days.append(dict(d=pd.Timestamp(dd[a]), i0=a + i0, i5=a + i5, ic=a + ic))
    D = pd.DataFrame(days).set_index("d")
    D["o"] = o[D.i0]
    D["c"] = c[D.ic]
    D["h"] = [h[a:b + 1].max() for a, b in zip(D.i0, D.ic)]
    D["l"] = [l[a:b + 1].min() for a, b in zip(D.i0, D.ic)]
    D["atr"] = (D.h - D.l).rolling(14).mean().shift(1)
    D["pc"] = D.c.shift(1)
    D["pic"] = D.ic.shift(1)
    D = D.dropna()
    split_i = int(n * 0.7)
    part = (D.i0.to_numpy() >= split_i).astype(int)
    atr = D.atr.to_numpy()
    print("DATA", sym, len(D), D.index[0], D.index[-1], flush=True)
    # 1) нічний дрейф: лонг із закриття 15:59 до відкриття 09:30 (і до 09:35), R = 0,5 ATR (умовний стоп для нормування)
    for k in (0.5,):
        r = (D.o.to_numpy() - D.pc.to_numpy() - cost) / (k * atr)
        out(["overnight_long", k], r, part)
        r = (D.c.to_numpy() - D.o.to_numpy() - cost) / (k * atr)
        out(["intraday_long", k], r, part)
    # 2) гепи: геп = відкриття − учорашнє закриття. fade — у бік закриття гепу, ціль = учорашнє закриття, стоп = ще один розмір гепу;
    #    go — у бік гепу, стоп = учорашнє закриття, ціль kR або кінець дня. Вхід на закритті 09:34 (через 5 хв).
    gap = D.o.to_numpy() - D.pc.to_numpy()
    i5 = D.i5.to_numpy().astype(np.int64)
    ic = D.ic.to_numpy().astype(np.int64)
    for g in (0.1, 0.25, 0.5, 1.0):
        m = np.abs(gap) >= g * atr
        if m.sum() < 30:
            continue
        ent = i5[m] - 1
        e = c[ent]
        pcm = D.pc.to_numpy()[m]
        gp = gap[m]
        sd = -np.sign(gp).astype(np.int64)
        sp = e - sd * np.abs(gp)  # fade: стоп на ще один геп від входу
        R = np.abs(e - sp)
        tg = np.where(sd * (pcm - e) > 0, pcm, 0.0)
        z = np.zeros(m.sum(), np.int64)
        pnl = sim(h, l, c, ent, sd, sp, tg, ic[m], z, z)
        out(["gap_fade", g], (pnl - cost) / R, part[m])
        sd2 = -sd
        sp2 = pcm
        R2 = sd2 * (e - sp2)
        ok = R2 > 0
        for ex in ("2", "eod"):
            tg2 = e + sd2 * 2 * R2 if ex == "2" else np.zeros(m.sum())
            pnl2 = sim(h, l, c, ent[ok], sd2[ok], sp2[ok], tg2[ok], ic[m][ok], z[ok], z[ok])
            out(["gap_go", g, ex], (pnl2 - cost) / R2[ok], part[m][ok])
    # 3) кінець/початок місяця: лонг із закриття передостаннього торгового дня місяця до закриття 3-го дня нового місяця
    mon = pd.Series(D.index.to_period("M"), index=D.index)
    pos_end = mon.groupby(mon).cumcount(ascending=False)
    pos_beg = mon.groupby(mon).cumcount()
    rr, pp, rr_other, pp_other = [], [], [], []
    idx = list(D.index)
    for j, d in enumerate(idx[:-6]):
        if pos_end[d] == 1:
            k2 = j + 1 + 3  # останній день + 3 дні нового місяця
            if k2 < len(idx) and pos_beg[idx[k2]] == 2:
                ret = D.c.iloc[k2] - D.c.iloc[j]
                rr.append((ret - cost) / (0.5 * D.atr.iloc[j] * 4 ** 0.5))
                pp.append(part[j])
    out(["tom_long"], np.array(rr), np.array(pp))
    # контроль: ті самі 4-денні утримання в середині місяця (позиції 8–12)
    for j, d in enumerate(idx[:-6]):
        if 8 <= pos_beg[d] <= 12 and j + 4 < len(idx):
            ret = D.c.iloc[j + 4] - D.c.iloc[j]
            rr_other.append((ret - cost) / (0.5 * D.atr.iloc[j] * 4 ** 0.5))
            pp_other.append(part[j])
    out(["mid_month_long_control"], np.array(rr_other), np.array(pp_other))
    print("DONE", flush=True)
