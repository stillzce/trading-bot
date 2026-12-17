"""Ефект кінця місяця (turn of the month), запит 17.12: купити на закритті одного з останніх днів місяця,
продати на закритті одного з перших днів нового. Денні дані Yahoo з 2000 року: індексні ETF, окремі акції,
контрольні активи (золото, облігації, валюта, біткоїн). Режим tom[:тикери через кому].
Друкує TM {...} (статистика варіанта) і TE {...} (кожна подія головного варіанта для SPY і QQQ)."""
import json
import time

import numpy as np
import pandas as pd

IDX = ["SPY", "QQQ", "DIA", "IWM", "^GDAXI", "^FTSE", "^N225"]
STK = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE", "UNH", "PG", "KO",
       "PEP", "WMT", "HD", "DIS", "INTC", "CSCO", "ORCL", "IBM", "CAT", "BA", "MMM", "MCD", "NKE", "V", "MA", "COST", "AMD", "NFLX", "CRM", "ADBE"]
CTRL = ["GLD", "TLT", "EURUSD=X", "BTC-USD", "USO"]
GROUP = {**{t: "index" for t in IDX}, **{t: "stock" for t in STK}, **{t: "control" for t in CTRL}}
SPLIT = pd.Timestamp("2016-01-01")


def load(t):
    import yfinance as yf
    df = yf.download(t, start="2000-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def stats(r):
    r = np.asarray(r, float)
    if len(r) == 0:
        return {}
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(len(r)), "wr": round(float((r > 0).mean()), 3), "mean": round(float(r.mean() * 100), 3),
            "med": round(float(np.median(r) * 100), 3), "pf": round(float(w / l), 3) if l > 0 else None,
            "t": round(float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), 2) if len(r) > 2 and r.std() > 0 else None}


def run(arg):
    p = arg.split(":")
    tick = p[0].split(",") if p and p[0] else IDX + STK + CTRL
    t0 = time.time()
    for t in tick:
        try:
            c = load(t)
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e)[:120], flush=True)
            continue
        if len(c) < 300:
            print("ERR", t, "мало даних", len(c), flush=True)
            continue
        c = c[c.index.dayofweek < 5] if t not in ("BTC-USD",) else c
        d = pd.DataFrame({"c": c})
        mon = d.index.to_period("M")
        d["pos_end"] = pd.Series(range(len(d)), index=d.index).groupby(mon).transform(lambda s: len(s) - 1 - (s - s.iloc[0]))  # 0 = останній день
        d["pos_beg"] = pd.Series(range(len(d)), index=d.index).groupby(mon).transform(lambda s: s - s.iloc[0])  # 0 = перший день
        cc = d.c.to_numpy()
        idx = d.index
        n = len(d)
        # базова лінія: будь-які 4 торгові дні поспіль
        base = cc[4:] / cc[:-4] - 1
        print("TB " + json.dumps({"tk": t, "grp": GROUP.get(t, "?"), "from": str(idx[0].date()), "to": str(idx[-1].date()),
                                  "base4": stats(base), "bh_total": round(float(cc[-1] / cc[0] - 1) * 100, 1)}), flush=True)
        pe = d.pos_end.to_numpy()
        pb = d.pos_beg.to_numpy()
        for N in (0, 1, 2, 3, 4):  # вхід на закритті дня з кінця (0 = останній день місяця)
            for M in (0, 1, 2, 3, 4, 5):  # вихід на закритті M-го дня нового місяця (0 = перший)
                ents = np.flatnonzero(pe == N)
                rr, dd, yy = [], [], []
                for i in ents:
                    # шукаємо в наступному місяці день з pos_beg == M
                    j = i + N + 1 + M
                    if j >= n or pb[j] != M:
                        continue
                    rr.append(cc[j] / cc[i] - 1)
                    dd.append(idx[i])
                rr = np.array(rr)
                dd = pd.DatetimeIndex(dd)
                if len(rr) < 24:
                    continue
                tr, te = rr[dd < SPLIT], rr[dd >= SPLIT]
                yrs = pd.Series(rr, index=dd).groupby(dd.year).sum()
                rec = {"tk": t, "grp": GROUP.get(t, "?"), "N": N, "M": M, "hold": N + 1 + M, "all": stats(rr), "tr": stats(tr), "te": stats(te),
                       "yrs_pos": int((yrs > 0).sum()), "yrs": int(len(yrs)),
                       "maxdd": round(float((np.cumprod(1 + rr) / np.maximum.accumulate(np.cumprod(1 + rr)) - 1).min() * 100), 1),
                       "cagr_in": round(float((np.prod(1 + rr) ** (1 / max(1, (dd[-1] - dd[0]).days / 365.25)) - 1) * 100), 2)}
                print("TM " + json.dumps(rec), flush=True)
                if (N, M) in ((0, 2), (1, 2)) and GROUP.get(t) == "index":
                    for di, r in zip(dd, rr):
                        print("TE " + json.dumps({"tk": t, "N": N, "M": M, "d": str(di.date()), "r": round(float(r) * 100, 3)}))
    print("DONE", round(time.time() - t0), flush=True)
