"""Відкритий аналог «PRICE ACTION VIGOR» (03.freeman, код закритий): Renko на хвилинних закриттях і «сила» руху.
Режим renko:SYM[:slipX][@YYYY-MM-DD]. Звіт — AG-рядки, як у pine3.

Цеглина = m × денний ATR(14) за вчорашній день (m = 0,15 / 0,25 / 0,4 / 0,6). Класичний Renko: нова цеглина в той самий бік —
ціна пройшла ще одну цеглину; розворот — дві цеглини назад.
Сигнали (на закритті хвилини, де сформувалась цеглина):
  run2 / run3 / run4 — 2/3/4-та цеглина поспіль в один бік;
  vig2 / vig3        — те саме для 2/3 цеглин, але лише якщо вони склались утричі швидше за медіану останніх 100 таких серій
                       («сила» руху — ідея індикатора Vigor).
Вихід: rev — перша цеглина в протилежний бік (розворот Renko); tp2 — ще +2 цеглини в наш бік або розворот, що раніше.
Розмір — 100% рахунку, витрати як у pine3 (ACOST / 0,08% для крипти + проковзування).
"""
import numpy as np
import pandas as pd
from numba import njit

import pine3
from pine3 import ACOST, summary
from wtx import load_any


@njit(cache=True)
def bricks(c, b):
    """Повертає (індекс бару, напрям) для кожної цеглини."""
    n = len(c)
    bt = np.empty(n * 2, np.int64)
    bd = np.empty(n * 2, np.int64)
    k = 0
    L = c[0]
    d = 0
    for i in range(1, n):
        s = b[i]
        if not (s > 0):
            continue
        x = c[i]
        if d >= 0 and x >= L + s:
            m = int((x - L) // s)
            for _ in range(m):
                if k < len(bt):
                    bt[k] = i; bd[k] = 1; k += 1
            L += m * s; d = 1
        elif d <= 0 and x <= L - s:
            m = int((L - x) // s)
            for _ in range(m):
                if k < len(bt):
                    bt[k] = i; bd[k] = -1; k += 1
            L -= m * s; d = -1
        elif d == 1 and x <= L - 2 * s:
            m = int((L - s - x) // s)
            for _ in range(m):
                if k < len(bt):
                    bt[k] = i; bd[k] = -1; k += 1
            L = L - s - m * s; d = -1
        elif d == -1 and x >= L + 2 * s:
            m = int((x - L - s) // s)
            for _ in range(m):
                if k < len(bt):
                    bt[k] = i; bd[k] = 1; k += 1
            L = L + s + m * s; d = 1
    return bt[:k], bd[:k]


@njit(cache=True)
def trade(c, tmin, bt, bd, N, vig, side_mode, tp2, cost):
    nb = len(bt)
    ent = np.empty(nb, np.int64); sd = np.empty(nb, np.int64); ret = np.empty(nb)
    k = 0
    run = 0
    pos = 0; e = -1; erun = 0
    durs = np.empty(nb)
    for j in range(nb):
        if j > 0 and bd[j] == bd[j - 1]:
            run += 1
        else:
            run = 1
        durs[j] = tmin[bt[j]] - tmin[bt[j - N]] if j >= N else np.nan
        # вихід
        if pos != 0:
            out = bd[j] == -pos or (tp2 and bd[j] == pos and run >= erun + 2)
            if out:
                r = pos * (c[bt[j]] / c[e] - 1) - cost[e]
                ent[k] = e; sd[k] = pos; ret[k] = r; k += 1
                pos = 0
        # вхід
        if pos == 0 and run == N:
            dd = bd[j]
            ok = (side_mode == 0) or (side_mode == 1 and dd == 1) or (side_mode == -1 and dd == -1)
            if ok and vig and j >= 120:
                w = durs[j - 100:j]
                w = w[~np.isnan(w)]
                if len(w) < 50 or not (durs[j] < np.median(w) / 3.0):
                    ok = False
            if ok and bt[j] < len(c) - 1:
                pos = dd; e = bt[j]; erun = run
    return ent[:k], sd[:k], ret[:k]


def run(arg):
    parts = arg.split(":")
    sym = parts[0]
    slip = next((float(p[4:]) for p in parts if p.startswith("slip")), 0.0)
    m1, _ = load_any(sym)
    pct = sym.endswith("USDT")
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if m1.index[0].year < 2018 else m1.index[int(len(m1) * 0.7)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, flush=True)
    c = m1["close"].to_numpy().astype(np.float64)
    idx = m1.index
    d = m1[["high", "low", "close"]].resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    pc = d["close"].shift(1)
    tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - pc).abs(), (d["low"] - pc).abs()))
    atr_d = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    atr_m = atr_d.reindex(idx.floor("1D")).ffill().to_numpy()
    tmin = ((idx.asi8 - idx.asi8[0]) // 60_000_000_000).astype(np.float64)
    cost = (np.full(len(c), 0.0008) if pct else ACOST[sym] / c) + 2 * slip / 100
    for m in (0.15, 0.25, 0.4, 0.6):
        bt, bd = bricks(c, np.nan_to_num(atr_m * m))
        print("BRICKS", m, len(bt), round(len(bt) / max((idx[-1] - idx[0]).days, 1), 1), "на день", flush=True)
        for sig in ("run2", "run3", "run4", "vig2", "vig3"):
            N = int(sig[-1]); vig = sig.startswith("vig")
            for sm, sn in ((1, "long"), (-1, "short"), (0, "both")):
                for tp2 in (False, True):
                    e, s, r = trade(c, tmin, bt, bd, N, vig, sm, tp2, cost)
                    if len(r) >= 20:
                        summary("rk", f"m{m}|{sig}|{'tp2' if tp2 else 'rev'}|{sn}", idx, e, r, s, split_t)
