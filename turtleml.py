"""M1 Turtle: розширені ознаки + альтернативні виходи + відбір угод (правила і градієнтний бустинг).
Чесна схема: A = 120 днів (навчання), B = 60 днів до тижня (валідація, вибір порогів), C = тиждень з 23.11 (тест)."""
import json
import os
import numpy as np
import pandas as pd
import bot
import turtlefit as TF

FEE = 0.001
WEEK = pd.Timestamp("2026-11-23", tz="UTC")
END = pd.Timestamp("2026-11-29", tz="UTC")
T0 = WEEK - pd.Timedelta(days=180)
TB = WEEK - pd.Timedelta(days=60)
HOLD = 240


def extra(m1, F):
    o, h, l, c, v = F["o"], F["h"], F["l"], F["c"], F["v"]
    s = pd.Series(c)
    bbw = (s.rolling(20).std() * 4 / s.rolling(20).mean()).to_numpy()
    F["bbw_r"] = bbw / pd.Series(bbw).rolling(1440, min_periods=200).median().to_numpy()
    F["atr_r"] = F["atr"] / pd.Series(F["atr"]).rolling(1440, min_periods=200).median().to_numpy()
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    F["rsi"] = (100 - 100 / (1 + up / dn.replace(0, 1e-9))).to_numpy()
    day = m1.index.floor("D")
    tp = (h + l + c) / 3
    pv = pd.Series(tp * v).groupby(day).cumsum().to_numpy(); vv = pd.Series(v).groupby(day).cumsum().to_numpy()
    F["vwap"] = pv / np.where(vv == 0, 1, vv)
    rng = np.where(h - l == 0, 1e-9, h - l)
    F["dl"] = v * ((c - l) - (h - c)) / rng
    F["dl5"] = pd.Series(F["dl"]).rolling(5).sum().to_numpy()
    F["dl30"] = pd.Series(F["dl"]).rolling(30).sum().to_numpy()
    F["hi60"] = TF.htf_map(m1, 60, lambda d: d["high"].rolling(20).max().to_numpy())
    F["lo60"] = TF.htf_map(m1, 60, lambda d: d["low"].rolling(20).min().to_numpy())
    F["wt60"] = TF.htf_map(m1, 60, lambda d: TF.ema(((d["high"] + d["low"] + d["close"]) / 3 - TF.ema(((d["high"] + d["low"] + d["close"]) / 3).to_numpy(), 10)).to_numpy() /
                                                  (0.015 * TF.ema(abs(((d["high"] + d["low"] + d["close"]) / 3).to_numpy() - TF.ema(((d["high"] + d["low"] + d["close"]) / 3).to_numpy(), 10)), 10) + 1e-9), 21))
    F["ret60"] = (c - np.r_[np.full(60, np.nan), c[:-60]]) / F["atr"]
    F["ret240"] = (c - np.r_[np.full(240, np.nan), c[:-240]]) / F["atr"]


def more_feats(F, i, side):
    c, h, l, o, atr = F["c"][i], F["h"][i], F["l"][i], F["o"][i], F["atr"][i]
    rng = max(h - l, 1e-9)
    vm = F["vma"][i] or np.nan
    return {"bbw_r": F["bbw_r"][i - 1], "atr_r": F["atr_r"][i], "rsi": (F["rsi"][i] - 50) * side,
            "vwap": (c - F["vwap"][i]) * side / atr,
            "dl5": F["dl5"][i] * side / (5 * vm), "dl30": F["dl30"][i] * side / (30 * vm),
            "wick": ((h - c) if side > 0 else (c - l)) / rng,
            "brk60": (c - (F["hi60"][i] if side > 0 else F["lo60"][i])) * side / (F["h1atr"][i] or np.nan),
            "wt60": F["wt60"][i] * side, "ret60": F["ret60"][i] * side, "ret240": F["ret240"][i] * side}


def alt_exits(F, a, e, side, risk):
    """Альтернативні виходи від входу a (відкриття), стоп = e − side·risk."""
    h, l, c, atr = F["h"], F["l"], F["c"], F["atr"]
    b = min(len(c) - 1, a + HOLD)
    hh, ll = h[a:b], l[a:b]
    sp = e - side * risk
    fee = FEE * e / risk
    stop_hit = (ll <= sp) if side > 0 else (hh >= sp)
    ks = int(np.argmax(stop_hit)) if stop_hit.any() else None
    out = {}
    for n in (1, 2, 3, 5):
        lvl = e + side * n * risk
        tph = (hh >= lvl) if side > 0 else (ll <= lvl)
        kt = int(np.argmax(tph)) if tph.any() else None
        if ks is not None and (kt is None or ks <= kt):
            out[f"tp{n}"] = -1 - fee
        elif kt is not None:
            out[f"tp{n}"] = n - fee
        else:
            out[f"tp{n}"] = (c[b - 1] - e) * side / risk - fee
    # шандельє 3 ATR від екстремуму, не нижче початкового стопу
    best, st = e, sp
    res = None
    for k in range(a, b):
        if (l[k] <= st) if side > 0 else (h[k] >= st):
            res = (st - e) * side / risk - fee
            break
        best = max(best, h[k]) if side > 0 else min(best, l[k])
        st = max(st, best - 3 * atr[k]) if side > 0 else min(st, best + 3 * atr[k])
    out["chand"] = res if res is not None else (c[b - 1] - e) * side / risk - fee
    return out


def stats(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "avg": round(float(R.mean()), 3), "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "DD": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    os.environ["OKX_MAX_PAGES"] = "2800"
    TF.T0, TF.WEEK, TF.END = T0, WEEK, END
    rows = []
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", T0 - pd.Timedelta(days=2)).astype(float)
        h1 = okx.bars(sym, "1H", T0 - pd.Timedelta(days=15)).astype(float)
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
        F = TF.build(m1, h1)
        extra(m1, F)
        idx = {t: k for k, t in enumerate(F["t"])}
        for side in (1, -1):
            prevR = 0.0
            for x in TF.sim(F, side):
                i = idx[pd.Timestamp(x["t"])]
                x.update(more_feats(F, i, side))
                x.update(alt_exits(F, i + 1, x["e"], side, x["risk"]))
                x["risk_pct"] = x["risk"] / x["e"] * 100
                x["prevR"] = prevR
                prevR = x["R"]
                x["sym"] = sym
                rows.append(x)
        print(sym, m1.index[0], "→", m1.index[-1], "угод", len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"])
    per = np.where(df["t"] >= WEEK, "C", np.where(df["t"] >= TB, "B", "A"))
    EXITS = ["R", "tp1", "tp2", "tp3", "tp5", "chand"]
    feats = [k for k in df.columns if k not in ["t", "wk", "e", "risk", "sym"] + EXITS]
    df["sym_id"] = df["sym"].map({s: k for k, s in enumerate(bot.SYMBOLS)})
    feats.append("sym_id")
    for p in "ABC":
        print("BASE", p, json.dumps({ex: stats(df.loc[per == p, ex]) for ex in EXITS}), flush=True)

    # 1) градієнтний бустинг: навчання на A, поріг на B, тест на C
    from sklearn.ensemble import HistGradientBoostingRegressor
    X = df[feats].to_numpy(float)
    for ex in EXITS:
        y = df[ex].clip(-3, 5).to_numpy()
        A, B, C = per == "A", per == "B", per == "C"
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                            min_samples_leaf=80, l2_regularization=1.0, random_state=1)
        mdl.fit(X[A], y[A])
        pB, pC = mdl.predict(X[B]), mdl.predict(X[C])
        best = None
        for q in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99):
            th = np.quantile(pB, q)
            rb = df.loc[B, ex].to_numpy()[pB >= th]
            if len(rb) >= 30 and (best is None or rb.sum() > best[1]):
                best = (q, rb.sum(), th)
        q, _, th = best
        print("GBM", json.dumps({"exit": ex, "q": q, "B": stats(df.loc[B, ex].to_numpy()[pB >= th]),
                                 "C": stats(df.loc[C, ex].to_numpy()[pC >= th]),
                                 "C_top": stats(df.loc[C, ex].to_numpy()[pC >= np.quantile(pC, q)])}), flush=True)
        # перенавчання на A+B з тим же квантилем порогу — для живого режиму
        mdl2 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                             min_samples_leaf=80, l2_regularization=1.0, random_state=1)
        AB = A | B
        mdl2.fit(X[AB], y[AB])
        pAB, pC2 = mdl2.predict(X[AB]), mdl2.predict(X[C])
        th2 = np.quantile(pAB, q)
        print("GBM2", json.dumps({"exit": ex, "q": q, "C": stats(df.loc[C, ex].to_numpy()[pC2 >= th2])}), flush=True)

    # 2) правила: пошук на A, лишаємо ті, що в плюсі на B, тест на C
    for ex in ("R", "tp2", "tp3", "chand"):
        d2 = df.copy(); d2["R"] = d2[ex]
        best = TF.search(d2.drop(columns=[e for e in EXITS if e != "R"]), per == "A", 150, depth=4, beam=40)
        for sc, cs, mask in best:
            print("RULE", json.dumps({"exit": ex, "conds": [list(map(str, c)) for c in cs],
                                      "A": stats(d2.loc[mask & (per == "A"), "R"]), "B": stats(d2.loc[mask & (per == "B"), "R"]),
                                      "C": stats(d2.loc[mask & (per == "C"), "R"])}, ensure_ascii=False), flush=True)
