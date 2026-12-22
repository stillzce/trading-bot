"""22.12: Buy The Dip (D1, лонг) — угоди для Монте-Карло + порівняння з випадковими входами і «купив і тримай».
Режим pine7:SYM (можна SYM@2016-01-01). Комісія — OKX 0,12% за коло для всіх ринків.
Налаштування: найкраще з pine6 (dip 1,5, smoothing 5, тримати 50) і оригінал автора (2, 10, 20).
Друк:
  TD  — кожна угода (дата входу/виходу, % після комісії);
  RND — 1000 разів випадкові входи: та сама кількість угод і те саме утримання, без перекриття;
        середній % за угоду в кожному повторі → середнє, і частка повторів, де випадкові входи кращі за сигнал;
  BH  — «купив і тримай» за той самий період і частка часу в ринку для стратегії.
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M
from pine6 import sim, sma, tr_, xunder

COST = 0.0012
CFGS = ((1.5, 5, 50), (2.0, 10, 20))


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    for k_, v_ in {"DEUIDXEUR": 1e-3, "USA30IDXUSD": 1e-3, "XAGUSD": 1e-3, "LIGHTCMDUSD": 1e-3}.items():
        mtfx.POINT.setdefault(k_, v_)
    m1, _ = load_any(sym)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    b = m1.astype(np.float64).resample("1D").agg(agg).dropna()
    idx = b.index
    o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(c)
    print("DATA", sym, n, idx[0], idx[-1], flush=True)
    A20 = M.rma(tr_(h, l, c), 20)
    E = np.zeros(1)
    rng = np.random.default_rng(7)
    for dip, sm, N in CFGS:
        cfg = f"d{dip}|s{sm}|h{N}"
        sig = np.where(xunder(l, sma(l - A20 * dip, sm)), 1, 0).astype(np.int64)
        sig[:40] = 0
        ie, sd, rt = sim(o, h, l, c, sig, E, E, False, False, N)
        r = rt - COST
        for a, x in zip(ie, r):
            ex = min(a + N, n - 1)
            print("TD", json.dumps({"sym": sym, "cfg": cfg, "t": str(idx[a])[:10], "x": str(idx[ex])[:10],
                                    "ret": round(float(x), 5)}, separators=(",", ":")))
        k = len(r)
        if k < 5:
            continue
        # випадкові входи: k угод по N свічок без перекриття, у межах тієї ж історії
        lo, hi = 41, n - N - 1
        rnd = []
        for _ in range(1000):
            starts = np.sort(rng.choice(np.arange(lo, hi), size=k * 3, replace=False))
            pick, last = [], -10 ** 9
            for s in starts:
                if s >= last + N:
                    pick.append(s); last = s
                if len(pick) == k:
                    break
            pick = np.array(pick)
            rr = (o[np.minimum(pick + N, n - 1)] - o[pick]) / o[pick] - COST
            rnd.append(rr.mean())
        rnd = np.array(rnd)
        print("RND", json.dumps({"sym": sym, "cfg": cfg, "n": int(k), "sig_avg": round(float(r.mean() * 100), 3),
                                 "rnd_avg": round(float(rnd.mean() * 100), 3),
                                 "rnd_p90": round(float(np.percentile(rnd, 90) * 100), 3),
                                 "share_rnd_better": round(float((rnd >= r.mean()).mean()), 3),
                                 "time_in": round(float(k * N / n), 3)}, separators=(",", ":")), flush=True)
    print("BH", json.dumps({"sym": sym, "from": str(idx[41])[:10], "to": str(idx[-1])[:10],
                            "bh": round(float((c[-1] / o[41] - 1) * 100), 1)}), flush=True)
