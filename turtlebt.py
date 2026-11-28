"""Бектест Turtle (Donchian 20/10 + ATR-стоп 2x, як у Pine-скрипті) за поточний тиждень.
Режими: «з контекстом» (BULL → лише лонги, BEAR → лише шорти) і «проти контексту».
Вхід/вихід — по відкриттю наступної свічки (як strategy() у TradingView). Комісія 0.05% за сторону.
"""
import json
import numpy as np
import pandas as pd
import bot
from bt4 import resample
from bt7 import session_table_crypto

FEE_SIDE = 0.0005
EN, EX, ATRP, ATRM = 20, 10, 20, 2.0


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def sim(df, side, allow, t_from):
    """side +1 лонг / -1 шорт; allow(t) — чи можна входити в цей час."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    t = df.index
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = ema(tr, ATRP)
    if side > 0:
        upper = pd.Series(h).rolling(EN).max().to_numpy()
        lower = pd.Series(l).rolling(EX).min().to_numpy()
        trail = ema(c - ATRM * atr, 3)
    else:
        upper = pd.Series(h).rolling(EX).max().to_numpy()
        lower = pd.Series(l).rolling(EN).min().to_numpy()
        trail = ema(c + ATRM * atr, 3)
    trades, pos = [], None
    raw = c - ATRM * atr if side > 0 else c + ATRM * atr  # стоп 2N від поточного закриття
    for i in range(max(EN, ATRP) + 1, len(c) - 1):
        up, dn = c[i] >= upper[i - 1], c[i] <= lower[i - 1]
        if pos is not None:
            sp = pos["sp"]
            hit = (l[i] <= sp) if side > 0 else (h[i] >= sp)
            if hit:  # стоп всередині свічки (якщо геп — по відкриттю)
                ex = min(o[i], sp) if side > 0 else max(o[i], sp)
            elif (dn if side > 0 else up):  # вихід по каналу 10 — по відкриттю наступної
                ex = o[i + 1]
            else:
                ex = None
                pos["sp"] = max(sp, raw[i]) if side > 0 else min(sp, raw[i])  # тягнемо лише в бік прибутку
            if ex is not None:
                g = (ex / pos["e"] - 1) * side
                risk = pos["risk"] / pos["e"]
                net = g - 2 * FEE_SIDE
                trades.append({"t": str(pos["t"]), "g": g, "net": net, "R": net / risk if risk > 0 else 0,
                               "how": "стоп" if hit else "канал"})
                pos = None
                continue
        if pos is None and t[i] >= t_from and (up if side > 0 else dn) and allow(t[i]):
            e = o[i + 1]
            risk = ATRM * atr[i]
            pos = {"e": e, "t": t[i + 1], "risk": risk, "sp": e - risk * side}
    return trades


def st(tr):
    if not tr:
        return {"n": 0}
    net = np.array([x["net"] for x in tr]) * 100
    R = np.array([x["R"] for x in tr])
    g = np.array([x["g"] for x in tr]) * 100
    w = net[net > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"stops": sum(x.get("how") == "стоп" for x in tr), "avgW_R": round(float(R[R > 0].mean()), 2) if (R > 0).any() else 0,
            "n": len(tr), "win%": round(len(w) / len(tr) * 100), "gross%": round(g.sum(), 2),
            "net%": round(net.sum(), 2), "R": round(R.sum(), 1),
            "PF": round(w.sum() / -net[net <= 0].sum(), 2) if (net <= 0).any() else None,
            "DD_R": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


def weekly_bias(h1, week):
    w = h1[h1.index < week].resample("W-MON", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    for b in range(1, min(4, len(w) - 1) + 1):
        bb, why = bot.bias_of(w.iloc[-b], w.iloc[-b - 1])
        if bb != "NEUTRAL":
            return bb, f"{why} (тиждень {w.index[-b]:%d.%m})"
    return "NEUTRAL", "нейтральний"


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    week = pd.Timestamp("2026-11-23", tz="UTC")
    res = {}
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", week - pd.Timedelta(days=4))[["open", "high", "low", "close"]].astype(float)
        h1 = okx.bars(sym, "1H", now - pd.Timedelta(days=30))[["open", "high", "low", "close"]].astype(float)
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
        sess = session_table_crypto(h1)
        starts = pd.DatetimeIndex(sess["start"])
        bias = sess["bias"].to_numpy()

        def bias_at(t):
            k = int(starts.searchsorted(t, side="right")) - 1
            return bias[k] if k >= 0 else None

        days = {str(s)[:10]: b for s, b in zip(sess["start"], bias) if s >= week}
        wb, wwhy = weekly_bias(h1, week)
        print(sym, "ТИЖДЕНЬ", wb, wwhy, flush=True)
        print(sym, "1m", m1.index[0], "→", m1.index[-1], "контекст:", days, flush=True)
        for tf in (1, 3, 5, 15, 30, 60):
            df = m1 if tf == 1 else (h1 if tf == 60 else resample(m1, tf))
            for mode in ("день з контекстом", "день проти контексту"):
                tr = []
                for side in (1, -1):
                    want = "BULL" if side > 0 else "BEAR"
                    if mode == "день з контекстом":
                        allow = lambda t, w=want: bias_at(t) == w
                    else:
                        allow = lambda t, w=want: bias_at(t) not in (w, "NEUTRAL", None)
                    tr += sim(df, side, allow, week)
                res.setdefault((mode, tf), []).extend(tr)
                res.setdefault((mode, tf, sym), []).extend(tr)
    for k in sorted(res, key=lambda k: (k[0], k[1], k[2] if len(k) > 2 else "")):
        print("TURTLE", " | ".join(map(str, k)), json.dumps(st(res[k]), ensure_ascii=False), flush=True)
