"""Підбір скальп-стратегії на M1/M3/M5 навколо WaveTrend (запит 14.12). Режим scalp:SYM[:днів] (дані Dukascopy).
Перебір: WT (10/21, 14/28, 9/12) × рівень зони (53, 60, 75) × тригер входу
  dot  — перетин WT1/WT2 у зоні (класична «точка»);
  exit — WT1 вийшов із зони;
  st   — розворот Supertrend 10/3 після зони;
  hl   — після зони закриття вище хаю (нижче лою) попередньої свічки;
× фільтр тренду (none / ema200 / m15 — EMA50 M15 / h1st — Supertrend H1) × сесія (all / ln — 07–20 UTC)
× стоп (ext — за екстремумом; a1 — 1 ATR; a15 — 1.5 ATR) × вихід (t0.5/t1/t1.5/t2 — тейк у R; wt — протилежний перетин WT).
Перевірка: перші 70% періоду — підбір, останні 30% — тест. Витрати — mtfx.COST. Друкує SCP {...}."""
import itertools
import json
import time

import numpy as np
import pandas as pd

from wtx import load_any

TFS = (1, 3, 5)
WTP = ((10, 21), (14, 28), (9, 12))
LVLS = (53, 60, 75)
TRIG = ("dot", "exit", "st", "hl")
TREND = ("none", "ema200", "m15", "h1st")
SESS = ("all", "ln")
STOPS = ("ext", "a1", "a15")
EXITS = ("t0.5", "t1", "t1.5", "t2", "wt")
W = 240  # макс. барів утримання


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def st_dir(h, l, c, n=10, m=3.0):
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    a = rma(tr, n)
    hl2 = (h + l) / 2
    ub, lb = hl2 + m * a, hl2 - m * a
    st = np.ones(len(c), np.int8)
    fu, fl, d = ub[0], lb[0], 1
    for i in range(1, len(c)):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if d == 1 and c[i] < fl:
            d = -1
        elif d == -1 and c[i] > fu:
            d = 1
        st[i] = d
    return st


def htf_dir(m1, rule, kind, index):
    b = m1.resample(rule).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if kind == "ema":
        e = ema(b.close.to_numpy(), 50)
        d = np.sign(b.close.to_numpy() - e)
    else:
        d = st_dir(b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()).astype(float)
    s = pd.Series(d, index=b.index + pd.Timedelta(rule))  # відомо після закриття
    return s.reindex(index, method="ffill").fillna(0).to_numpy()


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    m1, cost = load_any(sym)
    cmul = float(p[2]) if len(p) > 2 and p[2] else 1.0  # множник витрат (0 — без витрат, 0.5 — половина)
    tfs = tuple(int(x) for x in p[3].split(",")) if len(p) > 3 and p[3] else TFS  # напр. 15,30,60,120,240
    cost = cost * cmul
    m1 = m1[m1.index >= m1.index[-1] - pd.Timedelta(days=days)][["open", "high", "low", "close"]]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    for tf in tfs:
        b = m1 if tf == 1 else m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        n = len(c)
        tclose = b.index + pd.Timedelta(minutes=tf)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        e200 = np.sign(c - ema(c, 200))
        # для старших ТФ фільтри беруться зі старшого ТФ: «m15» → EMA50 H4, «h1st» → Supertrend дня (позначки ключів ті самі)
        dm15 = htf_dir(m1, "15min" if tf < 15 else "4h", "ema", tclose)
        dh1 = htf_dir(m1, "1h" if tf < 60 else "1D", "st", tclose)
        st = st_dir(h, l, c)
        hr = tclose.hour.to_numpy()
        sess_ln = (hr >= 7) & (hr < 20)
        split = int(n * 0.7)
        # результат по кожній події кешуємо за (i, side, ext) — однакові входи з різних наборів рахуються раз
        cache = {}

        def outcome(i, side, ext, wtx_next):
            key = (i, side, round(float(ext), 6))
            if key in cache:
                return cache[key]
            e = c[i]
            j1 = min(n - 1, i + W)
            if j1 <= i:
                return None
            hh, ll = h[i + 1:j1 + 1], l[i + 1:j1 + 1]
            fav = np.maximum.accumulate((hh - e) if side == 1 else (e - ll))
            adv = np.maximum.accumulate((e - ll) if side == 1 else (hh - e))
            res = {}
            for sname in STOPS:
                if sname == "ext":
                    R = side * (e - (ext - side * 0.1 * atr[i]))
                elif sname == "a1":
                    R = atr[i]
                else:
                    R = 1.5 * atr[i]
                if not R > 0:
                    continue
                fee = cost * e / R
                si = int(np.searchsorted(adv, R, side="left"))
                for ex in EXITS:
                    if ex == "wt":
                        xi = wtx_next[i] - (i + 1) if wtx_next[i] < n else len(adv)
                        if si <= xi and si < len(adv):
                            r = -1.0
                        elif xi < len(adv):
                            r = side * (c[i + 1 + xi] - e) / R
                        else:
                            r = side * (c[j1] - e) / R
                    else:
                        k = float(ex[1:])
                        ti = int(np.searchsorted(fav, k * R, side="left"))
                        if ti < si:
                            r = k
                        elif si < len(adv):
                            r = -1.0
                        else:
                            r = side * (c[j1] - e) / R
                    res[(sname, ex)] = r - fee
            cache[key] = res
            return res

        agg = {}
        for (n1, n2) in WTP:
            ap = (h + l + c) / 3
            es = ema(ap, n1)
            dd = ema(np.abs(ap - es), n1)
            w1 = ema(np.nan_to_num((ap - es) / np.where(dd > 0, 0.015 * dd, np.nan)), n2)
            w2 = pd.Series(w1).rolling(4).mean().to_numpy()
            cu = (w1 > w2) & (np.roll(w1, 1) <= np.roll(w2, 1))
            cd = (w1 < w2) & (np.roll(w1, 1) >= np.roll(w2, 1))
            # наступний протилежний перетин WT (для виходу «wt»)
            idx = np.arange(n)
            nxt_cd = np.minimum.accumulate(np.where(cd, idx, n)[::-1])[::-1]
            nxt_cu = np.minimum.accumulate(np.where(cu, idx, n)[::-1])[::-1]
            nxt_cd = np.r_[nxt_cd[1:], n]
            nxt_cu = np.r_[nxt_cu[1:], n]
            lo10 = pd.Series(l).rolling(10).min().to_numpy()
            hi10 = pd.Series(h).rolling(10).max().to_numpy()
            for lvl in LVLS:
                ev = {t: [] for t in TRIG}
                # dot — без «заряду»: перетин у зоні
                for i in np.flatnonzero(cu & (w1 <= -lvl)):
                    if i > 210:
                        ev["dot"].append((i, 1, lo10[i]))
                for i in np.flatnonzero(cd & (w1 >= lvl)):
                    if i > 210:
                        ev["dot"].append((i, -1, hi10[i]))
                # exit / st / hl — після заходу в зону, по одному на захід
                armed, ext = 0, np.nan
                done = {"exit": False, "st": False, "hl": False}
                for i in range(210, n):
                    if w1[i] <= -lvl and armed != 1:
                        armed, ext = 1, l[i]
                        done = {"exit": False, "st": False, "hl": False}
                    elif w1[i] >= lvl and armed != -1:
                        armed, ext = -1, h[i]
                        done = {"exit": False, "st": False, "hl": False}
                    if armed == 0:
                        continue
                    ext = min(ext, l[i]) if armed == 1 else max(ext, h[i])
                    if not done["exit"] and ((armed == 1 and w1[i] > -lvl and w1[i - 1] <= -lvl) or (armed == -1 and w1[i] < lvl and w1[i - 1] >= lvl)):
                        ev["exit"].append((i, armed, ext))
                        done["exit"] = True
                    if not done["st"] and st[i] == armed and st[i - 1] == -armed:
                        ev["st"].append((i, armed, ext))
                        done["st"] = True
                    if not done["hl"] and ((armed == 1 and c[i] > h[i - 1]) or (armed == -1 and c[i] < l[i - 1])):
                        ev["hl"].append((i, armed, ext))
                        done["hl"] = True
                for trig, E in ev.items():
                    for (i, side, ex_) in E:
                        res = outcome(i, side, ex_, nxt_cd if side == 1 else nxt_cu)
                        if not res:
                            continue
                        part = 0 if i < split else 1
                        flt = {"none": True, "ema200": e200[i] == side, "m15": dm15[i] == side, "h1st": dh1[i] == side}
                        for trd in TREND:
                            if not flt[trd]:
                                continue
                            for ss in SESS:
                                if ss == "ln" and not sess_ln[i]:
                                    continue
                                for (sname, exn), r in res.items():
                                    k = (f"{n1}/{n2}", lvl, trig, trd, ss, sname, exn)
                                    a = agg.setdefault(k, [0, 0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0])
                                    o_ = 5 * part
                                    a[o_] += 1
                                    a[o_ + 1] += r > 0
                                    a[o_ + 2] += r
                                    if r > 0:
                                        a[o_ + 3] += r
                                    else:
                                        a[o_ + 4] -= r
                print("PROG", sym, tf, n1, n2, lvl, len(cache), f"{time.time() - t0:.0f}c", flush=True)
        for k, a in agg.items():
            if a[0] >= 100:
                print("SCP", json.dumps([f"{sym}@{cmul:g}", tf, *k, *[round(float(x), 2) for x in a]], separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
