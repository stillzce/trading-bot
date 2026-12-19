"""19.12 (3): сигнал «дно по ТФ + Supertrend» + КОНТЕКСТ. Режим mtfst5:SYM.
Для кожного сигналу — результат початкового входу (9 варіантів супроводу з mtfst3) і ознаки контексту:
  bias      — денний контекст Богдана (вчора закрились вище PDH або зняли PDL і повернулись = BULL; навпаки BEAR;
              нейтрально → до 5 днів назад), +1 якщо в бік угоди, −1 проти, 0 нейтрально;
  pdr       — де ціна у вчорашньому діапазоні (0 = PDL, 1 = PDH), у бік угоди;
  sw_pd     — дно зняло PDL (для лонга) і ціна повернулась вище; sw_as — те саме з мінімумом Азії (00–07 UTC);
  adr_used  — сьогоднішній діапазон / середній денний діапазон за 14 днів;
  vwap      — ціна вище (+1) / нижче (−1) VWAP дня, у бік угоди; vwap_d — відстань у денних ATR;
  day_ret   — рух з початку дня в бік угоди, у денних ATR;
  ctx60 / ctxday — міжринковий контекст у бік угоди (%): для валют і золота — долар (через EURUSD або GBPUSD),
              для індексів — сусідній індекс.
Плюс ознаки з mtfst4 (волатильність, сесія, витрати в R тощо).
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M
from mtfst3 import exits
from wtx import load_any

CTX = {"EURUSD": ("GBPUSD", -1), "GBPUSD": ("EURUSD", -1), "AUDUSD": ("EURUSD", -1), "NZDUSD": ("EURUSD", -1),
       "USDCAD": ("EURUSD", 1), "XAUUSD": ("EURUSD", -1),
       "USA500IDXUSD": ("USATECHIDXUSD", 1), "USATECHIDXUSD": ("USA500IDXUSD", 1), "DEUIDXEUR": ("USA500IDXUSD", 1)}
# ctx sign: як рух контекстного інструмента впливає на наш лонг. EURUSD росте = долар слабшає:
#   для EUR/GBP/AUD/NZD/золота лонг — це «за» (знак +1 до росту EURUSD), для USDCAD — «проти».
SGN = {"EURUSD": 1, "GBPUSD": 1, "AUDUSD": 1, "NZDUSD": 1, "XAUUSD": 1, "USDCAD": -1}


def daily_ctx(m1):
    d = m1.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    H, L, C = d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    raw = np.zeros(len(d), np.int8)
    for t in range(1, len(d)):
        if C[t] > H[t - 1] or (L[t] < L[t - 1] and C[t] > L[t - 1] and C[t] <= H[t - 1]):
            raw[t] = 1
        if C[t] < L[t - 1] or (H[t] > H[t - 1] and C[t] < H[t - 1] and C[t] >= L[t - 1]):
            raw[t] = -1 if raw[t] == 0 or C[t] < L[t - 1] else raw[t]
    bias = np.zeros(len(d), np.int8)   # контекст на день t = з днів до t
    for t in range(1, len(d)):
        for b in range(1, 6):
            if t - b >= 0 and raw[t - b] != 0:
                bias[t] = raw[t - b]
                break
    tr = np.maximum(H - L, np.maximum(np.abs(H - np.r_[C[0], C[:-1]]), np.abs(L - np.r_[C[0], C[:-1]])))
    adr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    out = pd.DataFrame({"bias": bias, "pdh": np.r_[np.nan, H[:-1]], "pdl": np.r_[np.nan, L[:-1]], "adr": adr,
                        "dopen": d.open.to_numpy()}, index=d.index)
    return out


def run(arg):
    sym = arg.split(":")[0]
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1v, _ = load_any(sym)
    m1 = m1v[["open", "high", "low", "close"]].astype(np.float64)
    vol = m1v["volume"].astype(np.float64).to_numpy() if "volume" in m1v else np.ones(len(m1))
    n = len(m1)
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    h1, l1, c1 = m1["high"].to_numpy(), m1["low"].to_numpy(), m1["close"].to_numpy()
    idx = m1.index
    day = idx.floor("1D")
    DC = daily_ctx(m1).reindex(day)
    bias = DC.bias.to_numpy(); pdh = DC.pdh.to_numpy(); pdl = DC.pdl.to_numpy(); adr = DC.adr.to_numpy()
    dopen = DC.dopen.to_numpy()
    g = pd.Series(np.arange(n)).groupby(day.asi8)
    tp = (h1 + l1 + c1) / 3
    w = np.where(vol > 0, vol, 1.0)
    vw = pd.Series(tp * w).groupby(day.asi8).cumsum().to_numpy() / pd.Series(w).groupby(day.asi8).cumsum().to_numpy()
    dh = pd.Series(h1).groupby(day.asi8).cummax().to_numpy()
    dl = pd.Series(l1).groupby(day.asi8).cummin().to_numpy()
    asia = (idx.hour < 7)
    ah = pd.Series(np.where(asia, h1, -np.inf)).groupby(day.asi8).cummax().to_numpy()
    al = pd.Series(np.where(asia, l1, np.inf)).groupby(day.asi8).cummin().to_numpy()
    # міжринковий контекст
    cs, csg = CTX[sym]
    cm, _ = load_any(cs)
    cc = cm["close"].astype(np.float64).reindex(idx, method="ffill").to_numpy()
    cday = pd.Series(cc).groupby(day.asi8).transform("first").to_numpy()
    sg = SGN.get(sym, csg)
    D = [M.tf_data(m1, tf) for tf in M.TFS]
    ar = np.arange(n)
    cbs = [(np.searchsorted(d[5], ar, side="right") - 1).astype(np.int64) for d in D]
    try:
        from numba.typed import List
    except Exception:
        List = list
    tl = lambda q: List([d[q] for d in D])
    CB = List(cbs)
    split_t = idx[int(n * 0.7)]
    cost = M.COST[sym]
    for side in (1, -1):
        ii, jj, ee, ss, dd = M.scan(n, l1, h1, CB, tl(0), tl(1), tl(2), tl(3), tl(4), side)
        for i, j, e, s, dp in zip(ii, jj, ee, ss, dd):
            tf = M.TFS[j]
            h, l, c, wt, st, iend, atr, ema200 = D[j]
            k = int(cbs[j][i])
            if k < 520 or k > len(c) - 3 or not np.isfinite(pdh[i]) or not np.isfinite(adr[i]) or adr[i] <= 0:
                continue
            R = abs(e - s)
            orig = exits(h, l, c, st, atr, k, e, s, side, 200) - cost / R
            rng_pd = pdh[i] - pdl[i]
            pdr = (c1[i] - pdl[i]) / rng_pd if rng_pd > 0 else 0.5
            if side == -1:
                pdr = 1 - pdr
            if side == 1:
                sw_pd = int(s < pdl[i] < e); sw_as = int(np.isfinite(al[i]) and s < al[i] < e and idx[i].hour >= 7)
            else:
                sw_pd = int(e < pdh[i] < s); sw_as = int(np.isfinite(ah[i]) and e < ah[i] < s and idx[i].hour >= 7)
            i60 = max(0, i - 60)
            ctx60 = (cc[i] / cc[i60] - 1) * 100 * sg * side if cc[i60] > 0 else 0.0
            ctxd = (cc[i] / cday[i] - 1) * 100 * sg * side if cday[i] > 0 else 0.0
            row = {"tf": tf, "s": side, "te": int(idx[i] >= split_t), "t": str(idx[i])[:16],
                   "orig": [round(float(x), 3) for x in orig],
                   "f": {"bias": int(bias[i] * side), "pdr": round(float(pdr), 2), "sw_pd": sw_pd, "sw_as": sw_as,
                         "adr_used": round(float((dh[i] - dl[i]) / adr[i]), 2),
                         "vwap": int(np.sign(c1[i] - vw[i]) * side), "vwap_d": round(float((c1[i] - vw[i]) * side / adr[i]), 2),
                         "day_ret": round(float((c1[i] - dopen[i]) * side / adr[i]), 2),
                         "ctx60": round(float(ctx60), 3), "ctxday": round(float(ctxd), 3),
                         "hr": int(idx[i].hour), "dep": int(dp),
                         "atr_reg": round(float(atr[k] / np.mean(atr[k - 500:k])), 2),
                         "R_adr": round(float(R / adr[i]), 3), "cR": round(cost / R, 3)}}
            print("SG", json.dumps(row, separators=(",", ":")))
