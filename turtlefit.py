"""Голий Pine-Turtle на M1: ознаки кожної угоди на вході + пошук фільтрів.
FIT = тиждень з 23.11 (підгонка), OOS = 60 днів до нього (перевірка)."""
import json
import numpy as np
import pandas as pd
import bot
from bt4 import resample
from bt7 import session_table_crypto

FEE_SIDE = 0.0005
EN, EX, ATRP, ATRM = 20, 10, 20, 2.0
WEEK = pd.Timestamp("2026-11-23", tz="UTC")
END = pd.Timestamp("2026-11-29", tz="UTC")
T0 = WEEK - pd.Timedelta(days=60)


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def htf_map(m1, tf, fn):
    """Значення fn(df_tf) з останньої ЗАКРИТОЇ свічки tf на кожну хвилину."""
    d = resample(m1, tf)
    val = pd.Series(fn(d), index=d.index + pd.Timedelta(minutes=tf))
    return val.reindex(m1.index.union(val.index)).ffill().reindex(m1.index + pd.Timedelta(minutes=1)).to_numpy()


def build(m1, h1):
    o, h, l, c = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = m1["volume"].to_numpy(float)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = ema(tr, ATRP)
    F = dict(o=o, h=h, l=l, c=c, atr=atr, t=m1.index)
    F["hi20"] = pd.Series(h).rolling(EN).max().to_numpy(); F["lo20"] = pd.Series(l).rolling(EN).min().to_numpy()
    F["hi10"] = pd.Series(h).rolling(EX).max().to_numpy(); F["lo10"] = pd.Series(l).rolling(EX).min().to_numpy()
    F["trl"] = ema(c - ATRM * atr, 3); F["trs"] = ema(c + ATRM * atr, 3)
    F["vma"] = pd.Series(v).rolling(20).mean().shift(1).to_numpy(); F["v"] = v
    F["v5"] = pd.Series(v).rolling(5).sum().to_numpy()
    F["ema50"] = ema(c, 50); F["ema200"] = ema(c, 200)
    F["exp"] = ema(tr, 5) / ema(tr, 60)
    ap = (h + l + c) / 3; esa = ema(ap, 10); dd = ema(abs(ap - esa), 10)
    F["wt1"] = ema((ap - esa) / (0.015 * np.where(dd == 0, 1e-9, dd)), 21)
    for tf in (5, 15):
        F[f"hi{tf}"] = htf_map(m1, tf, lambda d: d["high"].rolling(20).max().to_numpy())
        F[f"lo{tf}"] = htf_map(m1, tf, lambda d: d["low"].rolling(20).min().to_numpy())
        F[f"atr{tf}"] = htf_map(m1, tf, lambda d: (d["high"] - d["low"]).rolling(14).mean().to_numpy())
        def wt(d):
            a = ((d["high"] + d["low"] + d["close"]) / 3).to_numpy(); e = ema(a, 10); q = ema(abs(a - e), 10)
            return ema((a - e) / (0.015 * np.where(q == 0, 1e-9, q)), 21)
        F[f"wt{tf}"] = htf_map(m1, tf, wt)
    F["h1ema"] = htf_map(m1, 60, lambda d: ema(d["close"].to_numpy(), 50))
    F["h1atr"] = htf_map(m1, 60, lambda d: (d["high"] - d["low"]).rolling(14).mean().to_numpy())
    sess = session_table_crypto(h1[["open", "high", "low", "close"]])
    S = {s.floor("D"): (b, ph, pl) for s, b, ph, pl in zip(pd.DatetimeIndex(sess["start"]), sess["bias"], sess["pdh"], sess["pdl"])}
    day = m1.index.floor("D")
    F["bias"] = np.array([S.get(x, (None,))[0] for x in day], dtype=object)
    F["pdh"] = np.array([S.get(x, (0, np.nan, np.nan))[1] for x in day], float)
    F["pdl"] = np.array([S.get(x, (0, np.nan, np.nan))[2] for x in day], float)
    F["dayhi"] = m1["high"].groupby(day).cummax().shift(1).to_numpy()
    F["daylo"] = m1["low"].groupby(day).cummin().shift(1).to_numpy()
    return F


def feats(F, i, side, last_sig):
    c, o, h, l, atr = F["c"][i], F["o"][i], F["h"][i], F["l"][i], F["atr"][i]
    ub = F["hi20"][i - 1] if side > 0 else F["lo20"][i - 1]
    want = "BULL" if side > 0 else "BEAR"
    b = F["bias"][i]
    t = F["t"][i]
    pdh, pdl = F["pdh"][i], F["pdl"][i]
    a15 = F["atr15"][i] or np.nan
    return {
        "hour": t.hour, "dow": t.dayofweek, "min_of_day": t.hour * 60 + t.minute,
        "ctx": 1 if b == want else (0 if b in ("NEUTRAL", None) else -1),
        "side": side,
        "body_atr": (c - o) * side / atr, "rng_atr": (h - l) / atr,
        "brk_atr": (c - ub) * side / atr,
        "width_atr": (F["hi20"][i - 1] - F["lo20"][i - 1]) / atr,
        "atr_pct": atr / c * 100, "exp": F["exp"][i],
        "vr": F["v"][i] / F["vma"][i] if F["vma"][i] else np.nan,
        "vr5": F["v5"][i] / (5 * F["vma"][i]) if F["vma"][i] else np.nan,
        "ema50": (c - F["ema50"][i]) * side / atr, "ema200": (c - F["ema200"][i]) * side / atr,
        "slope50": (F["ema50"][i] - F["ema50"][i - 10]) * side / atr,
        "wt1": F["wt1"][i] * side, "wt5": F["wt5"][i] * side, "wt15": F["wt15"][i] * side,
        "brk5": (c - (F["hi5"][i] if side > 0 else F["lo5"][i])) * side / (F["atr5"][i] or np.nan),
        "brk15": (c - (F["hi15"][i] if side > 0 else F["lo15"][i])) * side / a15,
        "h1ema": (c - F["h1ema"][i]) * side / (F["h1atr"][i] or np.nan),
        "pd": ((c - pdh) if side > 0 else (pdl - c)) / a15,
        "pd_opp": ((c - pdl) if side > 0 else (pdh - c)) / a15,
        "dayext": ((c - F["dayhi"][i]) if side > 0 else (F["daylo"][i] - c)) / a15,
        "since_sig": i - last_sig if last_sig is not None else 999,
    }


def sim(F, side):
    o, h, l, c, t = F["o"], F["h"], F["l"], F["c"], F["t"]
    upper = F["hi20"] if side > 0 else F["hi10"]
    lower = F["lo10"] if side > 0 else F["lo20"]
    trail = F["trl"] if side > 0 else F["trs"]
    out, pos, last = [], None, None
    for i in range(300, len(c) - 1):
        up, dn = c[i] >= upper[i - 1], c[i] <= lower[i - 1]
        if pos is not None:
            stop = c[i] <= trail[i - 1] if side > 0 else c[i] >= trail[i - 1]
            if (dn if side > 0 else up) or stop:
                ex = o[i + 1]; risk = pos["risk"]
                pos["R"] = (ex - pos["e"]) * side / risk - 2 * FEE_SIDE * pos["e"] / risk
                out.append(pos); pos = None
                continue
        sig = up if side > 0 else dn
        if pos is None and sig and t[i] >= T0 and t[i] < END:
            e = o[i + 1]
            pos = {"t": str(t[i]), "wk": bool(t[i] >= WEEK), "e": e, "risk": abs(e - trail[i]),
                   **feats(F, i, side, last)}
        if sig:
            last = i
    return out


def stats(R):
    R = np.asarray(R)
    if not len(R):
        return {"n": 0}
    w = R[R > 0]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "n>=1R": int((R >= 1).sum()), "neg": int((R <= 0).sum())}


def search(df, fit_mask, minn, depth=4, beam=25):
    names = [k for k in df.columns if k not in ("t", "wk", "e", "risk", "R", "sym")]
    conds = []
    for k in names:
        x = df[k].to_numpy(float)
        if k in ("ctx", "side", "dow"):
            for v in np.unique(x[~np.isnan(x)]):
                conds.append((k, "==", float(v)))
            continue
        if k == "hour":
            for a in range(0, 24, 2):
                for w in (4, 6, 8, 12):
                    conds.append((k, "in", (a, (a + w) % 24)))
            continue
        qs = np.unique(np.nanquantile(x, np.linspace(0.05, 0.95, 19)))
        for q in qs:
            conds.append((k, ">=", float(q))); conds.append((k, "<=", float(q)))

    def m(cnd):
        k, op, v = cnd; x = df[k].to_numpy(float)
        if op == ">=": return x >= v
        if op == "<=": return x <= v
        if op == "==": return x == v
        a, b = v
        return ((x >= a) & (x < b)) if a < b else ((x >= a) | (x < b))
    M = {cnd: m(cnd) for cnd in conds}
    R = df["R"].to_numpy()
    def score(mask):
        mm = mask & fit_mask
        n = mm.sum()
        return R[mm].sum() if n >= minn else -1e9
    states = [((), np.ones(len(df), bool))]
    best = []
    for _ in range(depth):
        cand = []
        for cs, mask in states:
            for cnd, cm in M.items():
                if any(cnd[0] == c0[0] for c0 in cs):
                    continue
                nm = mask & cm
                cand.append((score(nm), cs + (cnd,), nm))
        cand.sort(key=lambda z: -z[0])
        seen, states = set(), []
        for sc, cs, nm in cand:
            key = tuple(sorted(map(str, cs)))
            if key in seen: continue
            seen.add(key); states.append((cs, nm))
            if len(states) >= beam: break
        best.append(cand[0])
    return best


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    import os
    os.environ["OKX_MAX_PAGES"] = "1100"
    rows = []
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", T0 - pd.Timedelta(days=1)).astype(float)
        h1 = okx.bars(sym, "1H", T0 - pd.Timedelta(days=15)).astype(float)
        m1 = m1[(m1.index + pd.Timedelta(minutes=1) <= now.floor("min"))]
        F = build(m1, h1)
        for side in (1, -1):
            rows += [dict(x, sym=sym) for x in sim(F, side)]
        print(sym, m1.index[0], "→", m1.index[-1], "угод", len(rows), flush=True)
    df = pd.DataFrame(rows)
    wk = df["wk"].to_numpy()
    R = df["R"].to_numpy()
    print("BASE", json.dumps({"week": stats(R[wk]), "oos60": stats(R[~wk]),
                              "week_ctx": {str(c): stats(R[wk & (df.ctx == c)]) for c in (1, 0, -1)}}), flush=True)
    # ознаки: угоди >=+1R проти решти (медіани), тиждень і 60 днів
    for k in [c for c in df.columns if c not in ("t", "wk", "e", "risk", "R", "sym")]:
        g, b = df[k][(R >= 1)], df[k][(R < 1)]
        print("FEAT", json.dumps({"f": k, "wk_good": round(float(np.nanmedian(g[wk[R >= 1]])), 3),
                                  "wk_rest": round(float(np.nanmedian(b[wk[R < 1]])), 3),
                                  "oos_good": round(float(np.nanmedian(g[~wk[R >= 1]])), 3),
                                  "oos_rest": round(float(np.nanmedian(b[~wk[R < 1]])), 3)}), flush=True)

    def show(tag, best):
        for sc, cs, mask in best:
            print(tag, json.dumps({"conds": [list(map(str, c)) for c in cs], "week": stats(R[mask & wk]),
                                   "oos60": stats(R[mask & ~wk])}, ensure_ascii=False), flush=True)
    show("FITWEEK", search(df, wk, 10))
    show("FITWEEK20", search(df, wk, 20))
    show("FIT60", search(df, ~wk, 80))
