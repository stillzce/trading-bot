"""Внутрішньоденні ідеї на VWAP, EMA і WaveTrend для індексів США (запит 17.12). Сесія 09:30–15:55 NY, хвилинки Dukascopy.
Сімейства (угоди по одній на рядок, VX [...], колонки — VXCOLS):
  pull — день тренду: після 10:30 ціна з одного боку VWAP, відкат до VWAP і закриття M5 назад → вхід за трендом;
         варіант wt — лише якщо WaveTrend 14/28 на M5 на відкаті в зоні ±60 проти тренду (твій WT як тригер відкату)
  band — повернення до середнього: закриття M5 за VWAP ± k·σ → угода до VWAP
  ema  — перетин EMA на M5 (9/21, 20/50) лише в бік VWAP, вихід на зворотному перетині або в кінці дня
  hour1 — тренд першої години: о 10:30 ціна вище відкриття і вище VWAP → лонг до кінця дня (дзеркально шорт)
Ознаки ORB для фільтрів додаються окремо в orb2 (vwap_d, wt5). Режим vwapx:SYM."""
import json
import time

import numpy as np
import pandas as pd

import deep
from deep import ACOST
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0})
COLS = ["fam", "par", "t", "side", "part", "risk_bp", "r_eod", "r_2", "r_x", "mins"]


def run(arg):
    sym = arg.split(":")[0]
    if sym == "USA30IDXUSD":
        import mtfx
        mtfx.POINT[sym] = 1e-3
    t0 = time.time()
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    v = m1["volume"].to_numpy().astype(np.float64) if "volume" in m1 else np.ones(len(c))
    v = np.where(v > 0, v, 1.0)
    n = len(c)
    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    split_i = int(n * 0.7)
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    # WaveTrend 14/28 на M5 (по всьому ряду, без розривів), відомий на закритті 5-хв свічки
    nb = n // 5
    h5, l5, c5 = h[:nb * 5].reshape(nb, 5).max(1), l[:nb * 5].reshape(nb, 5).min(1), c[:nb * 5].reshape(nb, 5)[:, -1]
    w1, _ = deep.wt_nb(h5, l5, c5, 14, 28)
    wt_at = np.full(n, np.nan)
    wt_at[4:nb * 5:5] = w1  # значення на хвилинці закриття 5-хв свічки
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", m1.index[split_i], flush=True)
    out = []

    def add(fam, par, ent, side, sp, iend, r_x_px=None):
        e = c[ent]
        R = side * (e - sp)
        if R <= 0:
            return
        z = np.zeros(1, np.int64)
        pe = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.zeros(1), np.array([iend]), z, z)[0]
        p2 = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([e + side * 2 * R]), np.array([iend]), z, z)[0]
        if r_x_px is None:
            px = pe
        else:
            tg, ix = r_x_px
            px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([ix]), z, z)[0]
        out.append([fam, par, str(m1.index[ent])[:16], side, int(ent >= split_i), round(R / e * 1e4, 2),
                    round((pe - cost) / R, 3), round((p2 - cost) / R, 3), round((px - cost) / R, 3), int(mm[ent])])

    for a, b in zip(st, en):
        x = mm[a:b]
        i0 = np.searchsorted(x, 570)
        i1 = np.searchsorted(x, 955)
        if i0 >= len(x) or x[i0] != 570 or i1 - i0 < 300:
            continue
        i0 += a
        i1 = a + i1 - 1
        tp = (h[i0:i1 + 1] + l[i0:i1 + 1] + c[i0:i1 + 1]) / 3
        vv = v[i0:i1 + 1]
        cv = np.cumsum(vv)
        vw = np.cumsum(tp * vv) / cv
        var = np.cumsum(vv * (tp - vw) ** 2) / cv  # наближено
        sd = np.sqrt(np.maximum(var, 0))
        rng = np.maximum(h[i0:i1 + 1].max() - 0, 0)  # не використовується
        k10 = 60  # 10:30
        # --- hour1
        if i0 + k10 < i1:
            j = i0 + k10
            up = c[j] > o[i0] and c[j] > vw[k10]
            dn = c[j] < o[i0] and c[j] < vw[k10]
            if up or dn:
                s = 1 if up else -1
                sp = l[i0:j + 1].min() if s == 1 else h[i0:j + 1].max()
                add("hour1", "lo-hi", j, s, sp, i1)
        # --- pull: після 10:30, тренд = ціна з одного боку VWAP останні 30 хв; відкат — low ≤ VWAP; вхід — закриття M5 назад
        for wtv in ("any", "wt"):
            done = False
            for k in range(k10 + 4, i1 - i0 - 60, 5):  # кожна 5-хв свічка (закриття на хвилинці k)
                if done:
                    break
                j = i0 + k
                side_ = 0
                if (c[j - 34:j - 4] > vw[k - 34:k - 4]).all() and vw[k] > vw[k - 30]:
                    side_ = 1
                elif (c[j - 34:j - 4] < vw[k - 34:k - 4]).all() and vw[k] < vw[k - 30]:
                    side_ = -1
                if side_ == 0:
                    continue
                lo5, hi5 = l[j - 4:j + 1].min(), h[j - 4:j + 1].max()
                touched = (lo5 <= vw[k]) if side_ == 1 else (hi5 >= vw[k])
                back = (c[j] > vw[k]) if side_ == 1 else (c[j] < vw[k])
                if not (touched and back):
                    continue
                if wtv == "wt":
                    w = wt_at[j]
                    if not (w == w) or not ((side_ == 1 and w <= -40) or (side_ == -1 and w >= 40)):
                        continue
                sp = (lo5 - 0.25 * sd[k]) if side_ == 1 else (hi5 + 0.25 * sd[k])
                add("pull", wtv, j, side_, sp, i1)
                done = True
        # --- band: закриття M5 за VWAP ± kσ → до VWAP; стоп ще 1σ далі; одна угода на день на k
        for kk in (2.0, 2.5, 3.0):
            for k in range(k10 + 4, i1 - i0 - 30, 5):
                j = i0 + k
                if sd[k] <= 0:
                    continue
                if c[j] > vw[k] + kk * sd[k]:
                    add("band", kk, j, -1, c[j] + 1.0 * sd[k], i1, (vw[k], i1))
                    break
                if c[j] < vw[k] - kk * sd[k]:
                    add("band", kk, j, 1, c[j] - 1.0 * sd[k], i1, (vw[k], i1))
                    break
        # --- ema: перетин на M5 у бік VWAP, вихід на зворотному перетині (r_x) або в кінці дня
        cs5 = c[i0 + 4:i1 + 1:5]
        for fa, sl in ((9, 21), (20, 50)):
            ef = pd.Series(cs5).ewm(span=fa, adjust=False).mean().to_numpy()
            es = pd.Series(cs5).ewm(span=sl, adjust=False).mean().to_numpy()
            pos = 0
            for q in range(max(sl // 3, 6), len(cs5) - 6):
                k = 4 + 5 * q
                j = i0 + k
                cu = ef[q] > es[q] and ef[q - 1] <= es[q - 1]
                cd = ef[q] < es[q] and ef[q - 1] >= es[q - 1]
                s = 1 if (cu and c[j] > vw[k]) else -1 if (cd and c[j] < vw[k]) else 0
                if s == 0 or q <= pos:
                    continue
                # вихід — зворотний перетин
                qx = len(cs5) - 1
                for q2 in range(q + 1, len(cs5)):
                    if (s == 1 and ef[q2] < es[q2]) or (s == -1 and ef[q2] > es[q2]):
                        qx = q2
                        break
                ix = min(i1, i0 + 4 + 5 * qx)
                sp = (l[j - 14:j + 1].min()) if s == 1 else (h[j - 14:j + 1].max())
                add("ema", f"{fa}/{sl}", j, s, sp, i1, (0.0, ix))
                pos = qx
    for r in out:
        print("VX " + json.dumps(r))
    print("VXCOLS " + json.dumps(COLS))
    print("DONE", len(out), round(time.time() - t0), flush=True)
