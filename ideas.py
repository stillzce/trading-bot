"""Нові внутрішньоденні ідеї на індексах США (запит 17.12, після ORB).
Режим ideas:SYM. Друкує по рядку на угоду:
IT {"f": сімейство, "v": варіант, "d": дата, "s": сторона, "r": результат у R після витрат, "w": WT M5 у бік угоди, "p": 0 підбір / 1 перевірка}

Сімейства:
  imom  — внутрішньоденний імпульс (Gao, Han, Li, Zhou 2018): напрям першої пів години (від учорашнього закриття до 10:00 NY)
          → вхід у той бік на останні 30 хв (15:30→15:59). Варіанти: вікно сигналу, час входу.
  fade  — хибний пробій ORB: перша M5 за межею 15-хв діапазону, потім за K хвилин закриття M5 назад у діапазоні
          → вхід проти пробою, стоп за екстремумом після пробою, вихід: протилежна межа / кінець дня.
  hour1 — тренд першої години: напрям 09:30→10:30 → вхід о 10:30 у той бік, стоп за відкриттям дня, вихід о 15:55.
R для imom = 0,25 ATR денного діапазону (умовна одиниця, PF від неї не залежить).
"""
import json

import numpy as np
import pandas as pd

import deep as _deep
from deep import ACOST
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5})


def emit(f, v, d, s, r, w, p):
    print("IT " + json.dumps(dict(f=f, v=v, d=str(d)[:10], s=int(s), r=round(float(r), 4), w=None if not np.isfinite(w) else round(float(w), 1), p=int(p))), flush=True)


def run(arg):
    sym = arg.split(":")[0]
    if arg.split(":")[1:2] == ["pd"]:
        return run_pd(sym)
    if sym == "USA30IDXUSD":
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    o = m1["open"].to_numpy().astype(np.float64)
    n = len(c)
    nb5 = n // 5
    w5, _ = _deep.wt_nb(h[:nb5 * 5].reshape(nb5, 5).max(1), l[:nb5 * 5].reshape(nb5, 5).min(1), c[:nb5 * 5].reshape(nb5, 5)[:, -1], 14, 28)

    def wt_at(i, side):
        kb = (i + 1) // 5 - 1
        return float(side * w5[kb]) if 0 <= kb < nb5 else np.nan

    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    split_i = int(n * 0.7)

    def idx(a, x, minute):
        k = np.searchsorted(x, minute)
        return a + k if k < len(x) and x[k] == minute else -1

    days = []
    for a, b in zip(st, en):
        x = mm[a:b]
        r = dict(d=pd.Timestamp(dd[a]))
        for nm, mi in (("i930", 570), ("i945", 585), ("i1000", 600), ("i1030", 630), ("i1500", 900), ("i1530", 930), ("i1555", 955), ("i1559", 959)):
            r[nm] = idx(a, x, mi)
        if min(r[k] for k in r if k != "d") < 0:
            continue
        days.append(r)
    D = pd.DataFrame(days).set_index("d")
    D["hi"] = [h[a:b + 1].max() for a, b in zip(D.i930, D.i1559)]
    D["lo"] = [l[a:b + 1].min() for a, b in zip(D.i930, D.i1559)]
    D["atr"] = (D.hi - D.lo).rolling(14).mean().shift(1)
    D["pc"] = pd.Series(c[D.i1559.to_numpy()], index=D.index).shift(1)
    D = D.dropna()
    print("DATA", sym, len(D), D.index[0], D.index[-1], flush=True)

    # ---------- imom
    for r in D.itertuples():
        p = int(r.i930 >= split_i)
        R = 0.25 * r.atr
        sig = {"on+30": c[r.i1000] - r.pc, "30only": c[r.i1000] - o[r.i930], "on+60": c[r.i1030] - r.pc}
        for sv, s0 in sig.items():
            if s0 == 0:
                continue
            side = 1 if s0 > 0 else -1
            for ev, ie in (("1530", r.i1530), ("1500", r.i1500)):
                ret = side * (c[r.i1559] - c[ie]) - cost
                emit("imom", f"{sv}|{ev}", r.Index, side, ret / R, wt_at(ie, side), p)

    # ---------- fade (хибний пробій ORB 15 хв)
    for K in (15, 30, 60):
        for r in D.itertuples():
            p = int(r.i930 >= split_i)
            a, b = r.i930, r.i945 - 1
            orh, orl = h[a:b + 1].max(), l[a:b + 1].min()
            # перша M5 (за годинником від 09:45) що закрилась за межею, до 13:30
            side_b, ib = 0, -1
            for j in range(r.i945 + 4, r.i930 + 240, 5):
                if c[j] > orh:
                    side_b, ib = 1, j
                    break
                if c[j] < orl:
                    side_b, ib = -1, j
                    break
            if side_b == 0:
                continue
            ent = -1
            for j in range(ib + 5, min(ib + K + 1, r.i1530), 5):
                if (side_b == 1 and c[j] < orh) or (side_b == -1 and c[j] > orl):
                    ent = j
                    break
            if ent < 0:
                continue
            side = -side_b
            ext = h[ib:ent + 1].max() if side_b == 1 else l[ib:ent + 1].min()
            e = c[ent]
            Rd = abs(ext - e)
            if Rd <= 0 or Rd < 0.05 * r.atr:
                continue
            for tv, tg in (("opp", orl if side == -1 else orh), ("eod", 0.0), ("2R", e + side * 2 * Rd)):
                px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([ext]), np.array([tg]), np.array([r.i1555]), np.zeros(1), np.zeros(1, dtype=np.int64))[0]
                emit("fade", f"K{K}|{tv}", r.Index, side, (px - cost) / Rd, wt_at(ent, side), p)

    # ---------- hour1
    for r in D.itertuples():
        p = int(r.i930 >= split_i)
        d0 = c[r.i1030] - o[r.i930]
        if d0 == 0:
            continue
        side = 1 if d0 > 0 else -1
        e = c[r.i1030]
        for sv, stp in (("open", o[r.i930]), ("half", (o[r.i930] + e) / 2)):
            Rd = abs(e - stp)
            if Rd < 0.05 * r.atr:
                continue
            px = sim(h, l, c, np.array([r.i1030]), np.array([side]), np.array([stp]), np.array([0.0]), np.array([r.i1555]), np.zeros(1), np.zeros(1, dtype=np.int64))[0]
            emit("hour1", sv, r.Index, side, (px - cost) / Rd, wt_at(r.i1030, side), p)


def run_pd(sym):
    """pdsw — зняття вчорашнього лоу/хая (PDL/PDH) і повернення: ціна йде нижче PDL, потім M5 закривається вище PDL → лонг
    (дзеркально шорт). Стоп за екстремумом зняття. Вихід: протилежний рівень (PDH/PDL), 2R, 3R або 15:55 NY.
    pdbo — пробій: перша M5, що закрилась вище PDH (нижче PDL) → у бік пробою, стоп за мінімумом/максимумом останніх 30 хв.
    День = календарна доба Нью-Йорка; вхід з 03:00 до 13:00 NY (Лондон + перша половина Нью-Йорка), вихід до 15:55 NY."""
    if sym in ("USA30IDXUSD", "DEUIDXEUR"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    n = len(c)
    nb5 = n // 5
    w5, _ = _deep.wt_nb(h[:nb5 * 5].reshape(nb5, 5).max(1), l[:nb5 * 5].reshape(nb5, 5).min(1), c[:nb5 * 5].reshape(nb5, 5)[:, -1], 14, 28)

    def wt_at(i, side):
        kb = (i + 1) // 5 - 1
        return float(side * w5[kb]) if 0 <= kb < nb5 else np.nan

    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    split_i = int(n * 0.7)
    rng = [(h[a:b].max() - l[a:b].min()) for a, b in zip(st, en)]
    atr = pd.Series(rng).rolling(14).mean().shift(1).to_numpy()
    print("DATA", sym, len(st), flush=True)
    z = np.zeros(1, dtype=np.int64)
    for k in range(1, len(st)):
        a, b = st[k], en[k]
        pa, pb = st[k - 1], en[k - 1]
        if b - a < 300 or pb - pa < 300 or not np.isfinite(atr[k]):
            continue
        pdh, pdl = h[pa:pb].max(), l[pa:pb].min()
        x = mm[a:b]
        j0 = a + np.searchsorted(x, 180)
        j1 = a + np.searchsorted(x, 780)
        je = a + np.searchsorted(x, 955) - 1
        if je <= j1 or j1 <= j0:
            continue
        p = int(a >= split_i)
        d = pd.Timestamp(dd[a])
        # --- зняття і повернення
        for side in (1, -1):
            lvl, opp = (pdl, pdh) if side == 1 else (pdh, pdl)
            swept, ext, ent = False, None, -1
            for j in range(j0, j1):
                if side == 1 and l[j] < lvl:
                    swept, ext = True, l[j] if ext is None else min(ext, l[j])
                if side == -1 and h[j] > lvl:
                    swept, ext = True, h[j] if ext is None else max(ext, h[j])
                if swept and (j - a) % 5 == 4:
                    if (side == 1 and c[j] > lvl) or (side == -1 and c[j] < lvl):
                        ent = j
                        break
            if ent < 0:
                continue
            e = c[ent]
            Rd = side * (e - ext)
            if Rd < 0.03 * atr[k]:
                continue
            for tv, tg in (("opp", opp), ("2R", e + side * 2 * Rd), ("3R", e + side * 3 * Rd), ("eod", 0.0)):
                if tv == "opp" and side * (opp - e) <= 0:
                    continue
                px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([ext]), np.array([tg]), np.array([je]), np.zeros(1), z)[0]
                emit("pdsw", tv, d, side, (px - cost) / Rd, wt_at(ent, side), p)
        # --- пробій
        ent, side = -1, 0
        for j in range(j0 + 4, j1, 5):
            if c[j] > pdh:
                ent, side = j, 1
                break
            if c[j] < pdl:
                ent, side = j, -1
                break
        if ent < 0 or ent - 30 < a:
            continue
        e = c[ent]
        sp = l[ent - 30:ent + 1].min() if side == 1 else h[ent - 30:ent + 1].max()
        Rd = side * (e - sp)
        if Rd < 0.03 * atr[k]:
            continue
        for tv, tg in (("2R", e + side * 2 * Rd), ("3R", e + side * 3 * Rd), ("eod", 0.0)):
            px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([je]), np.zeros(1), z)[0]
            emit("pdbo", tv, d, side, (px - cost) / Rd, wt_at(ent, side), p)
