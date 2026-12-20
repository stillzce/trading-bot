"""Turtle H4 на довгій історії (20.12.2026). Режим turtlelong.
Ті самі правила, що в turtlev (пробій 55 H4, сесія 07–20 UTC, EMA200 за трендом, денний контекст проти, стоп 1,5 ATR, тейк 2R).
Історія: спот Binance з 2017-08 до появи ф'ючерса, далі ф'ючерс USDT-M (як у документі).
Витрати — єдиний стандарт OKX: 0,05% + 0,01% прослизання на бік; фандинг — справжній, де ф'ючерс уже був (інакше 0).
Фільтр натовпу:
  none   — без фільтра (можна рахувати на всій історії);
  ls1.32 — лонг/шорт акаунтів ≤ 1,32 (як у документі; дані лише з 12.2021);
  fN     — заміна на довгій історії: фандинг у бік угоди ≤ N (лонг: фандинг ≤ N, шорт: фандинг ≥ −N), з 2019–2020.
Друк: TD на кожну угоду, AG-підсумки по фільтру × бік × роки.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import turtleopt as TO
from bt7 import session_table_crypto
from turtlebig import COINS
from turtleflow import fl, get_rows, load_coin, months, to4h

SPOT = "https://data.binance.vision/data/spot"
FEE = 0.0006
T0 = pd.Timestamp("2017-08-01", tz="UTC")


def load_spot(coin, until):
    sym = coin + "USDT"
    urls = [f"{SPOT}/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months(T0, until)]
    with ThreadPoolExecutor(32) as ex:
        k = list(ex.map(get_rows, urls))
    rows = [r for p in k if p for r in p]
    if not rows:
        return None
    h1 = pd.DataFrame([(int(fl(r[0])), fl(r[1]), fl(r[2]), fl(r[3]), fl(r[4]), fl(r[7]), fl(r[10])) for r in rows],
                      columns=["t", "open", "high", "low", "close", "volume", "tbq"])
    h1["t"] = pd.to_datetime(np.where(h1["t"] > 1e14, h1["t"] // 1000, h1["t"]), unit="ms", utc=True)
    h1 = h1.set_index("t").sort_index()
    return h1[~h1.index.duplicated()]


def signals(D, side):
    o, h, l, c = D.o, D.h, D.l, D.c
    prv = lambda a: np.r_[np.nan, a[:-1]]
    sig = (c >= prv(D.HI[55])) if side > 0 else (c <= prv(D.LO[55]))
    sig &= (D.hour >= 7) & (D.hour < 20)
    sig &= ((c - D.ema200) * side) > 0
    want = "BULL" if side > 0 else "BEAR"
    sig &= (D.bias != want) & (D.bias != "NEUTRAL") & (D.bias != None)
    sig[:220] = False
    sig[-2:] = False
    return sig


def sim(D, sig, side):
    o, h, l, atr, n = D.o, D.h, D.l, D.atr, len(D.c)
    out, busy = [], -1
    for i in np.flatnonzero(sig):
        if i <= busy:
            continue
        e = o[i + 1]
        risk = 1.5 * atr[i]
        if not risk > 0:
            continue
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
        out.append((i, R, e, risk, k))
        busy = k
    return out


def st(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": int(len(R)), "avg": round(float(R.mean()), 3), "R": round(float(R.sum()), 1),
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
        fh1, fund, met, _, _ = res
        sp = load_spot(coin, fh1.index[0])
        h1 = pd.concat([sp[sp.index < fh1.index[0]], fh1]) if sp is not None else fh1
        fut0 = fh1.index[0]
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        h4 = to4h(h1)
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        D = TO.Data(h4[["open", "high", "low", "close", "volume"]], lambda d: bm.get(d))
        tcl = h4.index + pd.Timedelta(hours=4)
        ls = np.log(met["ls"].reindex(met.index.union(tcl)).ffill().reindex(tcl).to_numpy()) if met is not None and len(met) else np.full(len(h4), np.nan)
        fr = fund.reindex(fund.index.union(tcl)).ffill().reindex(tcl).to_numpy() if len(fund) else np.full(len(h4), np.nan)
        fcum = fund if len(fund) else None
        print("DATA", coin, len(h4), h4.index[0], "fut", fut0, "fund0", fund.index[0] if len(fund) else None,
              "ls0", met.index[0] if met is not None and len(met) else None, flush=True)
        for side in (1, -1):
            base = signals(D, side)
            filt = {"none": base,
                    "ls1.32": base & (np.nan_to_num(ls * side, nan=99) <= np.log(1.32))}
            for thr in (0.00005, 0.0001, 0.0002):
                filt[f"f{thr * 100:g}%"] = base & (np.nan_to_num(fr * side, nan=99) <= thr)
            for fname, sig in filt.items():
                for i, R, e, risk, k in sim(D, sig, side):
                    ten, tex = h4.index[i + 1], h4.index[k] + pd.Timedelta(hours=4)
                    fsum = 0.0
                    if fcum is not None:
                        a = fcum.index.searchsorted(ten, side="right")
                        b = fcum.index.searchsorted(tex, side="right")
                        fsum = float(fund.iloc[a:b].sum()) if b > a else 0.0
                    Rn = R - 2 * FEE * e / risk - fsum * side * e / risk
                    T.append(dict(coin=coin, f=fname, t=str(h4.index[i]), side=side, Rg=round(R, 4), R=round(Rn, 4),
                                  fut=int(ten >= fut0), risk_pct=round(risk / e * 100, 2)))
    for r in T:
        print("TD", json.dumps(r, separators=(",", ":")))
    df = pd.DataFrame(T)
    df["t"] = pd.to_datetime(df["t"])
    for (fname, side), g in df.groupby(["f", "side"]):
        out = {"f": fname, "side": "long" if side > 0 else "short", "all": st(g.R),
               "to2021": st(g.R[g.t < pd.Timestamp("2022-01-01", tz="UTC")]), "from2022": st(g.R[g.t >= pd.Timestamp("2022-01-01", tz="UTC")]),
               "years": {int(y): [len(x), round(x.R.sum(), 1)] for y, x in g.groupby(g.t.dt.year)}}
        print("AG", json.dumps(out, ensure_ascii=False), flush=True)
