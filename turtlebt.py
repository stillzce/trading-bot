"""Бектест Turtle і його покращень. Денний контекст (доба UTC): «з контекстом» / «проти контексту».
Періоди: поточний тиждень (з пн 23.11) і останні 60 днів. Комісія 0.05% за сторону. R — від початкового ризику.
"""
import json
import os
import numpy as np
import pandas as pd
import bot
from bt4 import resample
from bt7 import session_table_crypto

FEE_SIDE = 0.0005
EN, EX, ATRP, ATRM = 20, 10, 20, 2.0

VARIANTS = {
    "A Pine (база)": dict(entry="break", stop="pine"),
    "B Оригінал: стоп 2N + вихід канал 10": dict(entry="break", stop="fixed"),
    "C B + ½ на 2R, далі БУ": dict(entry="break", stop="fixed", partial=True),
    "D B + свічка пробою з тілом ≥1 ATR": dict(entry="break", stop="fixed", disp=True),
    "E B + пробій після стиснення": dict(entry="break", stop="fixed", squeeze=True),
    "F B + лише Лондон/НЙ (07–20 UTC)": dict(entry="break", stop="fixed", sess=True),
    "G B + пропуск після прибуткової": dict(entry="break", stop="fixed", skipwin=True),
    "H Turtle Soup (хибний пробій → розворот), TP 2R": dict(entry="soup", tp=2.0),
    "I Soup, TP 3R": dict(entry="soup", tp=3.0),
    "J Soup + Лондон/НЙ, TP 2R": dict(entry="soup", tp=2.0, sess=True),
    "K Soup, ½ на 2R → БУ, решта до каналу 10": dict(entry="soup", tp=None, partial=True),
    "L B + D + F + G (комбо)": dict(entry="break", stop="fixed", disp=True, sess=True, skipwin=True),
}


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def prep(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    atr = ema(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), ATRP)
    H = lambda n: pd.Series(h).rolling(n).max().to_numpy()
    L = lambda n: pd.Series(l).rolling(n).min().to_numpy()
    wr = (H(EN) - L(EN)) / atr
    return dict(o=o, h=h, l=l, c=c, atr=atr, hi20=H(EN), lo20=L(EN), hi10=H(EX), lo10=L(EX),
                trl=ema(c - ATRM * atr, 3), trs=ema(c + ATRM * atr, 3),
                sq=wr < pd.Series(wr).rolling(200, min_periods=50).median().to_numpy(),
                hour=df.index.hour.to_numpy(), t=df.index)


def sim(P, side, allow, t_from, t_to, opt):
    o, h, l, c, atr, t = P["o"], P["h"], P["l"], P["c"], P["atr"], P["t"]
    hi20, lo20, hi10, lo10 = P["hi20"], P["lo20"], P["hi10"], P["lo10"]
    trail = P["trl"] if side > 0 else P["trs"]
    trades, pos, skip = [], None, False

    def close(ex, how):
        R = ((ex - pos["e"]) * side) / pos["risk"]
        if pos.get("half"):
            R = 0.5 * pos["tpR"] + 0.5 * R
        fee = 2 * FEE_SIDE * pos["e"] / pos["risk"]
        trades.append({"R": R - fee, "how": how})

    for i in range(EN + ATRP + 1, len(c) - 1):
        if pos is not None:
            sp, ex, how = pos["sp"], None, None
            if opt["entry"] == "break" and opt.get("stop") == "pine":
                if (c[i] <= trail[i - 1]) if side > 0 else (c[i] >= trail[i - 1]):
                    ex, how = o[i + 1], "стоп"
            elif (l[i] <= sp) if side > 0 else (h[i] >= sp):
                ex, how = (min(o[i], sp) if side > 0 else max(o[i], sp)), ("БУ" if pos.get("half") else "стоп")
            if ex is None and opt.get("partial") and not pos.get("half"):
                lvl = pos["e"] + side * 2 * pos["risk"]
                if (h[i] >= lvl) if side > 0 else (l[i] <= lvl):
                    pos["half"], pos["tpR"], pos["sp"] = True, 2.0, pos["e"]
            if ex is None and opt.get("tp"):
                lvl = pos["e"] + side * opt["tp"] * pos["risk"]
                if (h[i] >= lvl) if side > 0 else (l[i] <= lvl):
                    ex, how = lvl, "тейк"
            if ex is None and (opt["entry"] == "break" or opt.get("tp") is None):
                if (c[i] <= lo10[i - 1]) if side > 0 else (c[i] >= hi10[i - 1]):
                    ex, how = o[i + 1], "канал"
            if ex is not None:
                close(ex, how)
                if opt.get("skipwin") and trades[-1]["R"] > 0:
                    skip = True
                pos = None
            continue
        if not (t_from <= t[i] < t_to) or not allow(t[i]):
            continue
        if opt.get("sess") and not (7 <= P["hour"][i] < 20):
            continue
        if opt["entry"] == "break":
            sig = c[i] >= hi20[i - 1] if side > 0 else c[i] <= lo20[i - 1]
            if sig and opt.get("disp"):
                sig = (c[i] - o[i]) * side >= atr[i]
            if sig and opt.get("squeeze"):
                sig = bool(P["sq"][i - 1])
            if not sig:
                continue
            if skip:
                skip = False
                continue
            e = o[i + 1]
            risk = ATRM * atr[i]
            pos = {"e": e, "risk": risk, "sp": e - side * risk}
        else:  # Soup: зняли 20-барний екстремум протилежного боку й закрились назад у каналі
            if side > 0:
                sig = l[i] < lo20[i - 1] and c[i] > lo20[i - 1]
                stop = l[i] - 0.1 * atr[i]
            else:
                sig = h[i] > hi20[i - 1] and c[i] < hi20[i - 1]
                stop = h[i] + 0.1 * atr[i]
            if not sig:
                continue
            e = o[i + 1]
            risk = (e - stop) * side
            if risk <= 0.2 * atr[i]:
                continue
            pos = {"e": e, "risk": risk, "sp": stop}
    return trades


def st(tr):
    if not tr:
        return {"n": 0, "R": 0}
    R = np.array([x["R"] for x in tr])
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": len(R), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else None,
            "DD": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    week = pd.Timestamp("2026-11-23", tz="UTC")
    days = int(os.environ.get("TURTLE_DAYS", "60"))
    p60 = now.floor("D") - pd.Timedelta(days=days)
    os.environ["OKX_MAX_PAGES"] = str(days * 15 + 100)
    res = {}
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", p60 - pd.Timedelta(days=3))[["open", "high", "low", "close"]].astype(float)
        h1 = okx.bars(sym, "1H", p60 - pd.Timedelta(days=15))[["open", "high", "low", "close"]].astype(float)
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        sess = session_table_crypto(h1)
        starts = pd.DatetimeIndex(sess["start"])
        bias = sess["bias"].to_numpy()

        def bias_at(tt):
            k = int(starts.searchsorted(tt, side="right")) - 1
            return bias[k] if k >= 0 else None

        print(sym, "1m", m1.index[0], "→", m1.index[-1], flush=True)
        for tf in (1, 3, 5, 15, 30, 60):
            P = prep(m1 if tf == 1 else (h1 if tf == 60 else resample(m1, tf)))
            for vn, opt in VARIANTS.items():
                for mode in ("з", "проти"):
                    for per, a in (("тиждень", week), ("60д", p60)):
                        tr = []
                        for side in (1, -1):
                            want = "BULL" if side > 0 else "BEAR"
                            if mode == "з":
                                allow = lambda tt, w=want: bias_at(tt) == w
                            else:
                                allow = lambda tt, w=want: bias_at(tt) not in (w, "NEUTRAL", None)
                            tr += sim(P, side, allow, a, now, opt)
                        res.setdefault((vn, mode, tf, per), []).extend(tr)
    for k, tr in res.items():
        print("TT", json.dumps({"v": k[0], "m": k[1], "tf": k[2], "p": k[3], **st(tr)}, ensure_ascii=False), flush=True)
