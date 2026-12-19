"""Turtle H4 — додаткова перевірка (19.12.2026). Режим turtlev.
Правила основного варіанту: пробій 55 свічок H4, сесія 07–20 UTC, EMA200 за трендом, денний контекст проти угоди,
натовп не з нами (співвідношення лонг/шорт акаунтів Binance ≤ поріг у бік угоди), вхід на відкритті наступної свічки,
стоп 1,5 ATR(20), тейк 2R, комісія 0,05% за сторону.
Що нового порівняно з turtleflow:
  1) фільтр натовпу стоїть ВСЕРЕДИНІ симуляції (відфільтрований пробій не займає монету);
  2) для кожної угоди — проковзування (0,05% за сторону) і реальний фандинг за час утримання, у R;
  3) пороги натовпу 1,2 / 1,32 / 1,5 / без фільтра; дані до сьогодні (новий період з 22.11.2026).
Друк: TD-рядок на кожну угоду, AG-підсумки.
"""
import json

import numpy as np
import pandas as pd

import turtleopt as TO
from bt7 import session_table_crypto
from turtlebig import COINS, START
from turtleflow import load_coin, to4h

FEE = 0.0005
SLIP = 0.0005
OLD_END = pd.Timestamp("2026-11-22", tz="UTC")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
P = dict(en=55, sl=1.5, sess=1, trend=1, ctx="проти")


def sim(D, ls, thr, t0, t1):
    o, h, l, c, atr, n = D.o, D.h, D.l, D.c, D.atr, len(D.c)
    out = []
    for side in (1, -1):
        hi, lo = D.HI[55], D.LO[55]
        prv = lambda a: np.r_[np.nan, a[:-1]]
        sig = (c >= prv(hi)) if side > 0 else (c <= prv(lo))
        sig &= (D.hour >= 7) & (D.hour < 20)
        sig &= ((c - D.ema200) * side) > 0
        want = "BULL" if side > 0 else "BEAR"
        sig &= (D.bias != want) & (D.bias != "NEUTRAL") & (D.bias != None)
        if thr is not None:
            sig &= np.nan_to_num(ls * side, nan=99) <= np.log(thr)
        sig &= (D.t >= t0) & (D.t < t1)
        sig[:60] = False
        sig[-2:] = False
        busy = -1
        for i in np.flatnonzero(sig):
            if i <= busy:
                continue
            e = o[i + 1]
            risk = P["sl"] * atr[i]
            sp = e - side * risk
            a = i + 1
            ks = TO.first((l <= sp) if side > 0 else (h >= sp), a, n)
            lvl = e + side * 2 * risk
            kt = TO.first((h >= lvl) if side > 0 else (l <= lvl), a, n)
            cand = [(k, pri, nm) for k, pri, nm in ((ks, 0, "s"), (kt, 1, "t")) if k is not None]
            if not cand:
                break
            k, _, nm = min(cand)
            R = ((min(o[k], sp) if side > 0 else max(o[k], sp)) - e) * side / risk if nm == "s" else 2.0
            R -= 2 * FEE * e / risk
            out.append((i, side, R, e, risk, k))
            busy = k
    return out


def st(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "dd": round(float((eq - np.maximum.accumulate(eq)).min()), 1)}


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    T = []
    for coin in COINS:
        try:
            res = load_coin(coin, now)
        except Exception as ex:
            print("skip", coin, ex, flush=True)
            continue
        if res is None:
            continue
        h1, fund, met, mgot, mall = res
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        h4 = to4h(h1)
        h4 = h4[h4.index + pd.Timedelta(hours=4) <= now.floor("min")]
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        D = TO.Data(h4[["open", "high", "low", "close", "volume"]], lambda d: bm.get(d))
        t_close = h4.index + pd.Timedelta(hours=4)
        if met is not None and len(met):
            ls = np.log(met["ls"].reindex(met.index.union(t_close)).ffill().reindex(t_close).to_numpy())
        else:
            ls = np.full(len(h4), np.nan)
        fcum = fund.cumsum() if len(fund) else None
        print("DATA", coin, len(h4), h4.index[-1], "metrics", mgot, "/", mall, flush=True)
        t0 = pd.Timestamp("2022-01-01", tz="UTC")
        for thr in (None, 1.2, 1.32, 1.5):
            for i, side, R, e, risk, k in sim(D, ls, thr, t0, now):
                ten, tex = h4.index[i + 1], h4.index[k] + pd.Timedelta(hours=4)
                fsum = 0.0
                if fcum is not None:
                    a = fcum.index.searchsorted(ten, side="right")
                    b = fcum.index.searchsorted(tex, side="right")
                    fsum = float(fund.iloc[a:b].sum()) if b > a else 0.0
                cf = fsum * side * e / risk          # лонг платить додатний фандинг
                cs = 2 * SLIP * e / risk
                T.append(dict(coin=coin, thr=thr or 0, t=str(h4.index[i]), side=side, R=round(R, 4),
                              Rnet=round(R - cs - cf, 4), slipR=round(cs, 4), fundR=round(cf, 4),
                              hold_h=int((tex - ten).total_seconds() // 3600)))
    for r in T:
        print("TD", json.dumps(r, separators=(",", ":")))
    df = pd.DataFrame(T)
    df["t"] = pd.to_datetime(df["t"])
    for thr, g in df.groupby("thr"):
        out = {"thr": thr, "all": st(g.R), "net": st(g.Rnet), "train": st(g.R[g.t < SPLIT]), "test": st(g.R[(g.t >= SPLIT) & (g.t < OLD_END)]),
               "new": st(g.R[g.t >= OLD_END]), "long": st(g.R[g.side == 1]), "short": st(g.R[g.side == -1]),
               "years": {int(y): st(x.R)["R"] for y, x in g.groupby(g.t.dt.year)},
               "slipR": round(g.slipR.mean(), 3), "fundR": round(g.fundR.mean(), 3), "hold_h": round(g.hold_h.mean(), 1)}
        print("AG", json.dumps(out, ensure_ascii=False), flush=True)
