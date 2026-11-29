"""Turtle на старших ТФ + масштаб на більше активів. Режим turtlescale:TF (5/15/30/60/240).
Підбір правил (сітка turtleopt) на A, перевірка на B, тест на C (тиждень з 23.11). Одні правила на всі активи."""
import itertools
import json
import os
import numpy as np
import pandas as pd
import bot
import turtleopt as TO
from bt7 import session_table_crypto

WEEK = pd.Timestamp("2026-11-23", tz="UTC")
INST = ["BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP", "XRP-USDT-SWAP", "DOGE-USDT-SWAP", "BNB-USDT-SWAP",
        "ADA-USDT-SWAP", "LINK-USDT-SWAP", "AVAX-USDT-SWAP", "SUI-USDT-SWAP", "LTC-USDT-SWAP", "XAU-USDT-SWAP"]
DAYS = {5: 180, 15: 365, 30: 365, 60: 540, 240: 720}
BAR = {5: "5m", 15: "15m", 30: "30m", 60: "1H", 240: "4H"}


def st(R):
    R = np.asarray(R, float)
    if not len(R):
        return {"n": 0, "R": 0.0, "PF": 0, "win%": 0, "avg": 0}
    w = R[R > 0]
    eq = np.r_[0, np.cumsum(R)]
    return {"n": int(len(R)), "win%": round(len(w) / len(R) * 100), "R": round(float(R.sum()), 1),
            "avg": round(float(R.mean()), 3), "PF": round(float(w.sum() / -R[R <= 0].sum()), 2) if (R <= 0).any() else 99,
            "DD": round(float((np.maximum.accumulate(eq) - eq).max()), 1)}


def equity(trs, risk=0.01):
    """Компаунд 1% ризику на угоду, угоди по часу входу (одночасні дозволені)."""
    eq = 1.0
    peak, dd = 1.0, 0.0
    for t, R in sorted(trs):
        eq *= 1 + risk * R
        peak = max(peak, eq); dd = max(dd, 1 - eq / peak)
    return round((eq - 1) * 100, 1), round(dd * 100, 1)


def run(src, tf):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    t0 = WEEK - pd.Timedelta(days=DAYS[tf])
    tB = WEEK - pd.Timedelta(days=DAYS[tf] // 3)
    os.environ["OKX_MAX_PAGES"] = "3000"
    Ds = {}
    for inst in INST:
        try:
            df = okx.bars(inst, BAR[tf], t0 - pd.Timedelta(days=10)).astype(float)
            h1 = df if tf == 60 else okx.bars(inst, "1H", t0 - pd.Timedelta(days=15)).astype(float)
        except Exception as e:
            print("skip", inst, e, flush=True)
            continue
        df = df[df.index + pd.Timedelta(minutes=tf) <= now.floor("min")]
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        if len(df) < 500:
            print("skip", inst, len(df), flush=True)
            continue
        sess = session_table_crypto(h1[["open", "high", "low", "close"]])
        bm = {s.floor("D"): b for s, b in zip(pd.DatetimeIndex(sess["start"]), sess["bias"])}
        Ds[inst] = TO.Data(df, lambda d: bm.get(d))
        print(inst, tf, len(df), df.index[0], "→", df.index[-1], flush=True)
    keys = list(TO.GRID)
    res = []
    base = None
    for vals in itertools.product(*TO.GRID.values()):
        P = dict(zip(keys, vals))
        if P["ex"] >= P["en"]:
            continue
        tr = []
        for inst, D in Ds.items():
            tr += [(pd.Timestamp(x[0]), x[2], inst) for x in TO.sim(D, P, t0, now)]
        A = [x for x in tr if x[0] < tB]; B = [x for x in tr if tB <= x[0] < WEEK]; C = [x for x in tr if x[0] >= WEEK]
        res.append((P, st([x[1] for x in A]), st([x[1] for x in B]), st([x[1] for x in C]), tr))
    nb = {5: 150, 15: 120, 30: 80, 60: 60, 240: 30}[tf]
    good = [r for r in res if r[1]["n"] >= nb and r[2]["n"] >= nb // 2 and r[1]["PF"] >= 1.15 and r[2]["PF"] >= 1.15]
    good.sort(key=lambda r: (min(r[1]["PF"], r[2]["PF"]), r[1]["R"] + r[2]["R"]), reverse=True)
    print("SUM", json.dumps({"tf": tf, "assets": len(Ds), "combos": len(res), "robust": len(good),
                             "robust_C_pos": sum(1 for r in good if r[3]["R"] > 0),
                             "A_pos": sum(1 for r in res if r[1]["R"] > 0 and r[1]["n"] >= nb)}), flush=True)
    for P, a, b, c, tr in good[:12]:
        bc = [x for x in tr if x[0] >= tB]
        by = {}
        for inst in Ds:
            by[inst.split("-")[0]] = st([x[1] for x in bc if x[2] == inst])["R"]
        eqB = equity([(x[0], x[1]) for x in tr if tB <= x[0] < WEEK])
        eqC = equity([(x[0], x[1]) for x in tr if x[0] >= WEEK])
        print("TOP", json.dumps({"tf": tf, "P": P, "A": a, "B": b, "C": c, "B+C by asset": by,
                                 "eq1%_B": eqB, "eq1%_C": eqC,
                                 "days_B": (WEEK - tB).days}, ensure_ascii=False), flush=True)
