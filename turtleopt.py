"""Підбір правил пробою Дончиана на НАВЧАННІ (60 днів до 23.11) і чесна перевірка на ТЕСТІ (тиждень з 23.11).
Режим: turtleopt:TF  (TF у хвилинах). Комісія taker 0.05% за сторону. R від початкового ризику.
"""
import itertools
import json
import os
import sys
import numpy as np
import pandas as pd
import bot
from bt4 import resample
from bt7 import session_table_crypto

FEE = 0.0005
WEEK = pd.Timestamp("2026-11-23", tz="UTC")


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def first(mask, a, b):
    w = 64
    while a < b:
        e = min(b, a + w)
        seg = mask[a:e]
        k = int(np.argmax(seg))
        if seg[k]:
            return a + k
        a, w = e, w * 4
    return None


class Data:
    def __init__(self, df, bias_at):
        self.o, self.h, self.l, self.c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.v = df["volume"].to_numpy(float) if "volume" in df.columns else np.ones(len(df))
        self.t = df.index
        o, h, l, c = self.o, self.h, self.l, self.c
        pc = np.r_[c[0], c[:-1]]
        self.atr = ema(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), 20)
        self.HI = {n: pd.Series(h).rolling(n).max().to_numpy() for n in (10, 20, 55)}
        self.LO = {n: pd.Series(l).rolling(n).min().to_numpy() for n in (10, 20, 55)}
        self.hour = df.index.hour.to_numpy()
        self.vr = self.v / pd.Series(self.v).rolling(20).mean().shift(1).to_numpy()
        self.ema200 = ema(c, 200)
        self.bias = np.array([bias_at(x) for x in df.index.floor("D")], dtype=object)


def sim(D, P, t0, t1):
    o, h, l, c, atr, n = D.o, D.h, D.l, D.c, D.atr, len(D.c)
    out = []
    for side in (1, -1):
        hi, lo = D.HI[P["en"]], D.LO[P["en"]]
        ex_lo, ex_hi = D.LO[P["ex"]], D.HI[P["ex"]]
        prv = lambda a: np.r_[np.nan, a[:-1]]
        sig = (c >= prv(hi)) if side > 0 else (c <= prv(lo))
        if P["disp"]:
            sig &= (c - o) * side >= P["disp"] * atr
        if P["sess"]:
            sig &= (D.hour >= 7) & (D.hour < 20)
        if P["vol"]:
            sig &= D.vr >= P["vol"]
        if P["trend"]:
            sig &= ((c - D.ema200) * side * P["trend"]) > 0
        want = "BULL" if side > 0 else "BEAR"
        if P["ctx"] == "з":
            sig &= D.bias == want
        elif P["ctx"] == "проти":
            sig &= (D.bias != want) & (D.bias != "NEUTRAL") & (D.bias != None)
        tm = (D.t >= t0) & (D.t < t1)
        sig &= tm
        sig[:60] = False
        sig[-2:] = False
        chx = (c <= prv(ex_lo)) if side > 0 else (c >= prv(ex_hi))
        busy = -1
        for i in np.flatnonzero(sig):
            if i <= busy:
                continue
            e = o[i + 1]
            risk = P["sl"] * atr[i]
            sp = e - side * risk
            a = i + 1
            stopm = (l <= sp) if side > 0 else (h >= sp)
            ks = first(stopm, a, n)
            kc = first(chx, a, n - 1) if P["exit"] in ("ch", "half") else None
            kt = None
            if P["exit"] in ("tp2", "tp3", "half"):
                tpR = {"tp2": 2, "tp3": 3, "half": 2}[P["exit"]]
                lvl = e + side * tpR * risk
                kt = first((h >= lvl) if side > 0 else (l <= lvl), a, n)
            cand = [(k, pri, nm) for k, pri, nm in ((ks, 0, "s"), (kt, 1, "t"), (kc, 2, "c")) if k is not None]
            if not cand:
                break
            k, _, nm = min(cand)
            if nm == "s":
                R, end = ((min(o[k], sp) if side > 0 else max(o[k], sp)) - e) * side / risk, k
            elif nm == "c":
                R, end = (o[k + 1] - e) * side / risk, k + 1
            elif P["exit"] != "half":
                R, end = tpR, k
            else:  # половина на 2R, стоп у БУ, решта до каналу
                be = (l <= e) if side > 0 else (h >= e)
                k2 = first(be, k + 1, n)
                k3 = first(chx, k + 1, n - 1)
                if k2 is None and k3 is None:
                    break
                if k3 is None or (k2 is not None and k2 <= k3):
                    R2, end = 0.0, k2
                else:
                    R2, end = (o[k3 + 1] - e) * side / risk, k3 + 1
                R = 0.5 * 2 + 0.5 * R2
            R -= 2 * FEE * e / risk
            out.append((str(D.t[i]), side, R))
            busy = end
    return out


def st(rs):
    R = np.array([x[2] for x in rs])
    if not len(R):
        return {"n": 0, "R": 0.0, "win%": 0, "PF": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": len(R), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "DD": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


GRID = dict(en=[10, 20, 55], ex=[10, 20], sl=[1.5, 2.0, 3.0], exit=["ch", "tp2", "tp3", "half"],
            disp=[0, 1.0], sess=[0, 1], vol=[0, 1.5], trend=[0, 1, -1], ctx=["без", "з", "проти"])


def run(src, tf):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    t_train0 = WEEK - pd.Timedelta(days=60)
    os.environ["OKX_MAX_PAGES"] = "1150"
    Ds = {}
    for sym in bot.SYMBOLS:
        h1 = okx.bars(sym, "1H", t_train0 - pd.Timedelta(days=20))
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")].astype(float)
        if tf == 60:
            df = h1
        else:
            m1 = okx.bars(sym, "1m", t_train0 - pd.Timedelta(days=3)).astype(float)
            m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
            df = m1 if tf == 1 else resample(m1, tf)
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        Ds[sym] = Data(df, lambda d: bm.get(d))
        print(sym, tf, "барів", len(df), df.index[0], "→", df.index[-1], flush=True)
    keys = list(GRID)
    res = []
    for vals in itertools.product(*GRID.values()):
        P = dict(zip(keys, vals))
        if P["ex"] >= P["en"]:
            continue
        tr, te = [], []
        for sym, D in Ds.items():
            tr += [x + (sym,) for x in sim(D, P, t_train0, WEEK)]
            te += [x + (sym,) for x in sim(D, P, WEEK, now)]
        res.append((P, st(tr), st(te), {s: st([x for x in te if x[3] == s])["R"] for s in Ds}))
    minn = {1: 100, 3: 60, 5: 50, 15: 40, 30: 30, 60: 20}[tf]
    ok = [r for r in res if r[1]["n"] >= minn and r[1]["R"] > 0]
    ok.sort(key=lambda r: (min(r[1]["PF"], 5), r[1]["R"]), reverse=True)
    print("OPT", json.dumps({"tf": tf, "combos": len(res), "positive_train": len(ok),
                             "positive_both": sum(1 for r in ok if r[2]["R"] > 0)}), flush=True)
    for r in ok[:15]:
        print("TOP", json.dumps({"tf": tf, "P": r[0], "train": r[1], "test": r[2], "testSym": r[3]},
                                ensure_ascii=False), flush=True)
    # для порівняння: що буде, якщо підігнати прямо під тиждень (самообман)
    fit = sorted([r for r in res if r[2]["n"] >= 5], key=lambda r: r[2]["R"], reverse=True)[:3]
    for r in fit:
        print("FITWEEK", json.dumps({"tf": tf, "P": r[0], "train": r[1], "test": r[2]}, ensure_ascii=False), flush=True)
