"""Часові вікна доби + тижневий VWAP (запит 17.12). Режим nite:SYM.
NW {...} — вікно «купити/продати о годині H (NY), закрити через L годин», для всіх H і L з сітки. Ціни — закриття хвилини перед H:00.
          Вікна, що починаються або закінчуються між 16:50 і 18:10 NY (закриття/відкриття торгів, широкий спред), пропущено.
          Статистика підбір/перевірка у R (R = 0,1 денного ATR), по роках, по днях тижня, і варіант без п'ятниць.
IT wvw  — тижневий VWAP (від першої хвилини тижня): денне закриття (15:55 NY) перетнуло тижневий VWAP знизу → лонг до закриття
          нижче VWAP або до закриття п'ятниці (дзеркально шорт). R = 0,5 денного ATR; варіант «stop» — стоп 0,5 ATR за VWAP.
"""
import json

import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5, "XAGUSD": 0.03, "USDJPY": 0.012, "LIGHTCMDUSD": 0.03})


def pfs(r):
    r = np.asarray(r, float)
    if len(r) < 3:
        return None
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return [int(len(r)), round(float((r > 0).mean()), 3), round(float(w / l), 3) if l > 0 else None, round(float(r.mean()), 4),
            round(float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), 2) if r.std() > 0 else None]


def run(arg):
    sym = arg.split(":")[0]
    import mtfx
    if "IDX" in sym or sym.endswith("CMDUSD"):
        mtfx.POINT.setdefault(sym, 1e-3)
    if sym in ("XAGUSD", "USDJPY"):
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym] if sym in ACOST else 0.0
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    v = m1["volume"].to_numpy().astype(np.float64) if "volume" in m1 else np.ones(len(c))
    v = np.where(v > 0, v, 1.0)
    n = len(c)
    pct_cost = sym.endswith("USDT")
    split_t = m1.index[int(n * 0.7)]
    ny = m1.index.tz_convert("America/New_York")
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    # денний ATR (доба NY)
    day = ny.normalize().tz_localize(None)
    dg = pd.DataFrame({"h": h, "l": l}, index=day).groupby(level=0).agg({"h": "max", "l": "min"})
    datr = (dg.h - dg.l).rolling(14).mean().shift(1)
    # ціна на початку кожної години (закриття останньої хвилини перед H:00)
    s = pd.Series(c, index=m1.index)
    hp = s.resample("1h").last().shift(1).dropna()  # значення на початку години = закриття попередньої години
    hp = hp[~hp.index.duplicated()]
    hny = hp.index.tz_convert("America/New_York")
    A = datr.reindex(hny.normalize().tz_localize(None)).to_numpy()
    hv = hp.to_numpy()
    pos = pd.Series(np.arange(len(hp)), index=hp.index)
    part = (hp.index >= split_t).astype(int)
    yr = hny.year.to_numpy()
    dw = hny.dayofweek.to_numpy()
    bad = lambda t: (t.hour == 17) or (t.hour == 18 and t.minute == 0)  # початок 17:00 / 18:00 — біля перерви
    for H in range(24):
        for L in (2, 4, 6, 8, 10, 12, 14):
            idx = np.flatnonzero(hny.hour == H)
            res = {1: [], -1: []}
            meta = []
            for i in idx:
                tend = hp.index[i] + pd.Timedelta(hours=L)
                j = pos.get(tend)
                if j is None or not np.isfinite(A[i]) or A[i] <= 0:
                    continue
                t0, t1 = hny[i], hny[j]
                if bad(t0) or bad(t1) or (t1.hour == 16 and False):
                    continue
                if (t0.hour * 60 + t0.minute) in range(1010, 1091) or (t1.hour * 60 + t1.minute) in range(1010, 1091):
                    continue
                mv = hv[j] - hv[i]
                cst = 0.0008 * hv[i] if pct_cost else cost
                R = 0.1 * A[i]
                res[1].append((mv - cst) / R)
                res[-1].append((-mv - cst) / R)
                meta.append((part[i], yr[i], dw[i]))
            if len(meta) < 100:
                continue
            meta = np.array(meta)
            for sd in (1, -1):
                r = np.array(res[sd])
                rec = dict(h=H, L=L, s=sd, tr=pfs(r[meta[:, 0] == 0]), te=pfs(r[meta[:, 0] == 1]),
                           yrs={int(y): pfs(r[meta[:, 1] == y]) for y in np.unique(meta[:, 1])},
                           dow={int(x): pfs(r[meta[:, 2] == x]) for x in range(7) if (meta[:, 2] == x).sum() > 20},
                           nofri_tr=pfs(r[(meta[:, 0] == 0) & (meta[:, 2] != 4)]), nofri_te=pfs(r[(meta[:, 0] == 1) & (meta[:, 2] != 4)]))
                print("NW " + json.dumps(rec), flush=True)

    # ---- тижневий VWAP
    wk = (ny - pd.to_timedelta(ny.dayofweek, unit="D")).normalize()  # понеділок тижня (неділя-вечір → попередній тиждень, ок для щоденних рішень)
    wk = np.asarray(wk.tz_localize(None))
    tp = (h + l + c) / 3
    dfw = pd.DataFrame({"pv": tp * v, "v": v, "wk": wk})
    cpv = dfw.groupby("wk").pv.cumsum().to_numpy()
    cvv = dfw.groupby("wk").v.cumsum().to_numpy()
    wvw = cpv / cvv
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = np.asarray(day)
    closes = np.flatnonzero(mm == 955)
    pos_side, ent_i, ent_wk, stop = 0, -1, None, 0.0
    prev_above = None
    for i in closes:
        d = pd.Timestamp(dd[i])
        Ad = datr.get(d, np.nan)
        if not np.isfinite(Ad) or Ad <= 0:
            continue
        above = c[i] > wvw[i]
        p = int(m1.index[i] >= split_t)
        cst = 0.0008 * c[i] if pct_cost else cost
        if pos_side:
            exit_now = (pos_side == 1 and not above) or (pos_side == -1 and above) or wk[i] != ent_wk or ny[i].dayofweek == 4
            # стоп-варіант: чи торкнулись стопу між входом і зараз
            if exit_now:
                px = c[i]
                rr = (pos_side * (px - c[ent_i]) - cst) / (0.5 * ent_A)
                hit = (l[ent_i + 1:i + 1].min() <= stop) if pos_side == 1 else (h[ent_i + 1:i + 1].max() >= stop)
                rs = (pos_side * (stop - c[ent_i]) - cst) / (0.5 * ent_A) if hit else rr
                emit("wvw", "close", ent_d, pos_side, rr, np.nan, ent_p)
                emit("wvw", "stop", ent_d, pos_side, rs, np.nan, ent_p)
                pos_side = 0
        if not pos_side and prev_above is not None and above != prev_above and ny[i].dayofweek < 4:
            pos_side = 1 if above else -1
            ent_i, ent_wk, ent_A, ent_d, ent_p = i, wk[i], Ad, d, p
            stop = wvw[i] - pos_side * 0.5 * Ad
        prev_above = above
