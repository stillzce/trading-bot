"""Голий Pine-Turtle на M1 за тиждень з 23.11, денний контекст з/проти. Розбір угод по R (з комісією) і MFE."""
import json
import numpy as np
import pandas as pd
import bot
from bt7 import session_table_crypto

FEE_SIDE = 0.0005
EN, EX, ATRP, ATRM = 20, 10, 20, 2.0
WEEK = pd.Timestamp("2026-11-23", tz="UTC")


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def sim(df, side, allow):
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = df.index
    pc = np.r_[c[0], c[:-1]]
    atr = ema(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), ATRP)
    if side > 0:
        upper = pd.Series(h).rolling(EN).max().to_numpy(); lower = pd.Series(l).rolling(EX).min().to_numpy()
        trail = ema(c - ATRM * atr, 3)
    else:
        upper = pd.Series(h).rolling(EX).max().to_numpy(); lower = pd.Series(l).rolling(EN).min().to_numpy()
        trail = ema(c + ATRM * atr, 3)
    out, pos = [], None
    for i in range(EN + ATRP + 1, len(c) - 1):
        up, dn = c[i] >= upper[i - 1], c[i] <= lower[i - 1]
        if pos is not None:
            pos["best"] = max(pos["best"], (h[i] - pos["e"]) if side > 0 else (pos["e"] - l[i]))
            stop = c[i] <= trail[i - 1] if side > 0 else c[i] >= trail[i - 1]
            if (dn if side > 0 else up) or stop:
                ex = o[i + 1]
                risk = pos["risk"]
                fee = 2 * FEE_SIDE * pos["e"] / risk
                out.append({"t": str(pos["t"]), "side": side, "R": (ex - pos["e"]) * side / risk - fee,
                            "mfe": pos["best"] / risk - fee, "pct": ((ex / pos["e"] - 1) * side - 2 * FEE_SIDE) * 100,
                            "min": i + 1 - pos["i"]})
                pos = None
                continue
        if pos is None and t[i] >= WEEK and (up if side > 0 else dn) and allow(t[i]):
            e = o[i + 1]
            pos = {"e": e, "t": t[i + 1], "i": i + 1, "risk": abs(e - trail[i]), "best": 0.0}
    return out


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    res = {"з": [], "проти": []}
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", WEEK - pd.Timedelta(days=2)).astype(float)
        h1 = okx.bars(sym, "1H", WEEK - pd.Timedelta(days=30)).astype(float)
        m1 = m1[(m1.index + pd.Timedelta(minutes=1) <= now.floor("min")) & (m1.index < pd.Timestamp("2026-11-29", tz="UTC"))]
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        bias_at = lambda tt: bm.get(tt.floor("D"))
        for mode in res:
            for side in (1, -1):
                w = "BULL" if side > 0 else "BEAR"
                allow = (lambda tt, w=w: bias_at(tt) == w) if mode == "з" else \
                        (lambda tt, w=w: bias_at(tt) not in (w, "NEUTRAL", None))
                res[mode] += [dict(x, sym=sym) for x in sim(m1, side, allow)]
        print(sym, m1.index[0], "→", m1.index[-1], flush=True)
    for mode, tr in res.items():
        R = np.array([x["R"] for x in tr]); M = np.array([x["mfe"] for x in tr]); P = np.array([x["pct"] for x in tr])
        big = R >= 1
        out = {"mode": mode, "n": len(R), "sumR": round(R.sum(), 1), "sum%": round(P.sum(), 2),
               "n_R>=1": int(big.sum()), "sumR_R>=1": round(R[big].sum(), 1), "sum%_R>=1": round(P[big].sum(), 2),
               "n_R>0": int((R > 0).sum()),
               "R>=1 bySym": {s: int(sum(1 for x in tr if x["sym"] == s and x["R"] >= 1)) for s in bot.SYMBOLS},
               "n_MFE>=1": int((M >= 1).sum()), "n_MFE>=2": int((M >= 2).sum()), "n_MFE>=3": int((M >= 3).sum()),
               "TP1_sumR": round(float(np.where(M >= 1, 1.0, R).sum()), 1),
               "TP2_sumR": round(float(np.where(M >= 2, 2.0, R).sum()), 1),
               "medRisk%": round(float(np.median([x["pct"] / x["R"] for x in tr if abs(x["R"]) > 0.05])), 3) if len(tr) else None,
               "avgMin": round(float(np.mean([x["min"] for x in tr])), 1),
               "hist": {f"{a}..{b}": int(((R >= a) & (R < b)).sum()) for a, b in ((-99, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 99))},
               "top": sorted([(x["sym"][:3], x["t"][5:16], "L" if x["side"] > 0 else "S", round(x["R"], 1)) for x in tr if x["R"] >= 1], key=lambda z: -z[3])[:15]}
        print("M1RES", json.dumps(out, ensure_ascii=False), flush=True)
