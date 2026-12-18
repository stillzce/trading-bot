"""Запит 18.12: WaveTrend + Supertrend (логіка бота) з фільтром VWAP; ідеї з FVG. Режим wst:SYM[@YYYY-MM-DD].
VWAP — денний, від 18:00 NY (початок торгової доби CFD), на хвилинках з тиковим об'ємом.
Бари M5 / M15 / H1 (за годинником). Вхід на закритті бару. r — у R після витрат. Друкує IT (f, v, d, s, r, w, p).

wtst — WT 14/28 був у зоні (≤ −Z для лонга, ≥ +Z для шорта) за останні 12 барів, потім Supertrend(10, 3) того ж ТФ розвернувся
       в бік угоди → вхід. Стоп — лінія Supertrend. Виходи: розворот Supertrend назад («st»), 2R, 3R.
       Фільтр VWAP: «all» — без фільтра; «with» — лонг лише над VWAP, шорт лише під; «against» — навпаки.
       Час: «any» — цілодобово; «act» — активна сесія (індекси 09:30–15:30 NY, золото/валюти 03:00–12:00 NY).
fvgr — ретест FVG: бичачий FVG (лоу бару > хай бару два назад) → пізніше (до 24 барів) свічка заходить у геп і закривається вище його низу
       → лонг на закритті, стоп під низом гепу (−0,1 ATR). Дзеркально для ведмежого. Фільтр VWAP як вище. Виходи 2R, 3R, «end» (48 барів).
fvgi — «закріп» за протилежним FVG: ведмежий FVG, потім (до 48 барів) тіло свічки закрилось вище його верху → лонг,
       стоп під мінімумом з моменту утворення гепу. Дзеркально. Фільтр VWAP. Виходи 2R, 3R, «end».
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import deep as _deep
from deep import ACOST
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "XAGUSD": 0.03})
IDX = {"USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"}


@njit(cache=True)
def st_line(h, l, c, n, m):
    tr = np.empty(len(c))
    tr[0] = h[0] - l[0]
    for i in range(1, len(c)):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    a = np.empty(len(c))
    a[0] = tr[0]
    for i in range(1, len(c)):
        a[i] = a[i - 1] + (tr[i] - a[i - 1]) / n
    d = np.ones(len(c), np.int8)
    line = np.empty(len(c))
    fu = (h[0] + l[0]) / 2 + m * a[0]
    fl = (h[0] + l[0]) / 2 - m * a[0]
    cur = 1
    line[0] = fl
    for i in range(1, len(c)):
        ub = (h[i] + l[i]) / 2 + m * a[i]
        lb = (h[i] + l[i]) / 2 - m * a[i]
        if ub < fu or c[i - 1] > fu:
            fu = ub
        if lb > fl or c[i - 1] < fl:
            fl = lb
        if cur == 1 and c[i] < fl:
            cur = -1
        elif cur == -1 and c[i] > fu:
            cur = 1
        d[i] = cur
        line[i] = fl if cur == 1 else fu
    return d, line, a


def run(arg):
    sym = arg.split(":")[0]
    import mtfx
    if sym in ("USA30IDXUSD", "XAGUSD"):
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h1, l1, c1 = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    v1 = np.where(m1.volume.to_numpy() > 0, m1.volume.to_numpy(), 1.0).astype(np.float64)
    n = len(c1)
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if m1.index[0].year < 2018 else m1.index[int(n * 0.7)]
    ny = m1.index.tz_convert("America/New_York")
    # денний VWAP від 18:00 NY
    tday = (ny + pd.Timedelta(hours=6)).normalize()
    tp = (h1 + l1 + c1) / 3
    g = pd.Series(tday.tz_localize(None))
    cpv = pd.Series(tp * v1).groupby(g.values).cumsum().to_numpy()
    cvv = pd.Series(v1).groupby(g.values).cumsum().to_numpy()
    vwap = cpv / cvv
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    act = (mm >= 570) & (mm <= 930) if sym in IDX else (mm >= 180) & (mm <= 720)
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", split_t, flush=True)
    z = np.zeros(1, dtype=np.int64)
    AG = {}
    base = pd.DataFrame({"open": m1.open.to_numpy(), "high": h1, "low": l1, "close": c1}, index=m1.index)

    def go(f, vv, t, side, ent, sp, tg, iend):
        e = c1[ent]
        R = side * (e - sp)
        if R <= cost:
            return
        px = sim(h1, l1, c1, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([iend]), np.zeros(1), z)[0]
        AG.setdefault((f, vv), []).append(((px - cost) / R, int(m1.index[ent] >= split_t), t.year, side))

    for tf in ("5min", "15min", "1h"):
        b = base.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        bi = np.searchsorted(m1.index.values, (b.index + pd.Timedelta(tf)).values, side="left") - 1
        bo, bh, bl, bc = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        w1, w2 = _deep.wt_nb(bh, bl, bc, 14, 28)
        sd, sl, atr = st_line(bh, bl, bc, 10, 3.0)
        nb = len(bc)
        bvw = vwap[bi]
        bact = act[bi]
        hold_end = lambda k, nbars: int(bi[min(nb - 1, k + nbars)])
        # ---- WT + Supertrend
        for Z in (53, 60):
            for k in range(30, nb - 2):
                if sd[k] == sd[k - 1]:
                    continue
                side = int(sd[k])
                win = w1[k - 12:k + 1]
                if not ((side == 1 and win.min() <= -Z) or (side == -1 and win.max() >= Z)):
                    continue
                ent = int(bi[k])
                sp = sl[k]
                if side * (bc[k] - sp) < 0.1 * atr[k]:
                    sp = bc[k] - side * 0.1 * atr[k]
                vside = side * (bc[k] - bvw[k])
                fl = "with" if vside > 0 else "against"
                tags = ["all", fl]
                tt = ["any"] + (["act"] if bact[k] else [])
                # вихід за розворотом ST
                j = k + 1
                while j < nb - 1 and sd[j] == side and j - k < 300:
                    j += 1
                for vf in tags:
                    for tm in tt:
                        key = f"{tf}|Z{Z}|{vf}|{tm}"
                        go("wtst", key + "|st", m1.index[ent], side, ent, sp, 0.0, int(bi[j]))
                        e = bc[k]
                        R = side * (e - sp)
                        go("wtst", key + "|2R", m1.index[ent], side, ent, sp, e + side * 2 * R, hold_end(k, 300))
                        go("wtst", key + "|3R", m1.index[ent], side, ent, sp, e + side * 3 * R, hold_end(k, 300))
        if tf == "1h":
            continue
        # ---- FVG
        bull = np.flatnonzero(bl[2:] > bh[:-2]) + 2   # геп між хаєм k-2 і лоу k
        bear = np.flatnonzero(bh[2:] < bl[:-2]) + 2
        for side, idxs in ((1, bull), (-1, bear)):
            for k in idxs:
                top, bot = (bl[k], bh[k - 2]) if side == 1 else (bl[k - 2], bh[k])
                if top - bot < 0.1 * atr[k]:
                    continue
                vside = "with" if side * (bc[k] - bvw[k]) > 0 else "against"
                # ретест
                for j in range(k + 1, min(nb - 1, k + 25)):
                    touched = bl[j] <= top if side == 1 else bh[j] >= bot
                    if not touched:
                        continue
                    closed_ok = bc[j] > bot if side == 1 else bc[j] < top
                    if closed_ok and (side * (bc[j] - (bot - 0.1 * atr[k] if side == 1 else top + 0.1 * atr[k])) > 0):
                        ent = int(bi[j])
                        sp = bot - 0.1 * atr[k] if side == 1 else top + 0.1 * atr[k]
                        e = bc[j]
                        R = side * (e - sp)
                        for vf in ("all", vside):
                            key = f"{tf}|{vf}"
                            go("fvgr", key + "|2R", m1.index[ent], side, ent, sp, e + side * 2 * R, hold_end(j, 48))
                            go("fvgr", key + "|3R", m1.index[ent], side, ent, sp, e + side * 3 * R, hold_end(j, 48))
                            go("fvgr", key + "|end", m1.index[ent], side, ent, sp, 0.0, hold_end(j, 48))
                    break
                # закріп за протилежним гепом: для ведмежого FVG (side=-1) — лонг після закриття тіла вище його верху
                trade_side = -side
                for j in range(k + 1, min(nb - 1, k + 49)):
                    body_ok = (bc[j] > top and bc[j] > bo[j]) if trade_side == 1 else (bc[j] < bot and bc[j] < bo[j])
                    if body_ok:
                        ent = int(bi[j])
                        sp = bl[k:j + 1].min() if trade_side == 1 else bh[k:j + 1].max()
                        e = bc[j]
                        R = trade_side * (e - sp)
                        vs = "with" if trade_side * (bc[j] - bvw[j]) > 0 else "against"
                        for vf in ("all", vs):
                            key = f"{tf}|{vf}"
                            go("fvgi", key + "|2R", m1.index[ent], trade_side, ent, sp, e + trade_side * 2 * R, hold_end(j, 48))
                            go("fvgi", key + "|3R", m1.index[ent], trade_side, ent, sp, e + trade_side * 3 * R, hold_end(j, 48))
                            go("fvgi", key + "|end", m1.index[ent], trade_side, ent, sp, 0.0, hold_end(j, 48))
                        break

    def stt(r):
        r = np.asarray(r, float)
        if len(r) < 5:
            return None
        w, lo = r[r > 0].sum(), -r[r < 0].sum()
        return [int(len(r)), round(float((r > 0).mean()), 3), round(float(w / lo), 3) if lo > 0 else None, round(float(r.mean()), 4)]
    for (f, vv), L in sorted(AG.items()):
        a = np.array(L)
        yrs = {int(y): round(float(a[a[:, 2] == y, 0].sum()), 1) for y in np.unique(a[:, 2])}
        print("AG " + json.dumps(dict(f=f, v=vv, all=stt(a[:, 0]), tr=stt(a[a[:, 1] == 0, 0]), te=stt(a[a[:, 1] == 1, 0]),
                                      long=stt(a[a[:, 3] == 1, 0]), short=stt(a[a[:, 3] == -1, 0]), yrs=yrs)), flush=True)
