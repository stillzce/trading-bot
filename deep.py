"""Діптайв WaveTrend (запит 15.12): тонкий випадковий перебір параметрів на M1…H4, ~7 років Dukascopy, реальні витрати.
Режим deep:SYM[:N_на_ТФ[:тфи[:seed]]]. Конфігурації генеруються з однаковим seed для всіх активів — їх можна
складати «разом по активах». Друкує DP [id, tf, параметри…, train(n,w,gw,gl), test(n,w,gw,gl)].

Простір параметрів (рівномірно випадково):
  WaveTrend n1 4…21, n2 6…40; зона 30…90 (крок 5)
  тригер: dot (перетин у зоні) / exit (вихід із зони) / st (розворот Supertrend після зони) / hl (закриття за свічкою)
  Supertrend: період 5…20, множник 1.5…4.0 (крок 0.25) — для тригера st і виходу st
  фільтр тренду: none / ema (довжина 20…400, крок 10, на тому ж ТФ) / htf (Supertrend 10/3 на ТФ×4)
  сесія (UTC): all / 7-20 / 7-12 / 12-17 / 0-7
  стоп: ext+буфер (0, 0.1, 0.25, 0.5 ATR) / ATR×(0.5…3.0, крок 0.25)
  вихід: тейк k R (0.5…5, крок 0.25) / wt (протилежний перетин WT) / st (протилежний розворот Supertrend)
Витрати — абсолютні, у ціні (спред + комісія Blue Guardian, з запасом), див. ACOST."""
import json
import time

import numpy as np
import pandas as pd
try:
    from numba import njit
except ImportError:  # локально без numba — повільно, лише для перевірки
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]

from wtx import load_any

# спред + комісія на угоду (вхід+вихід), в одиницях ціни. Blue Guardian: FX/метали $5/лот, індекси без комісії.
ACOST = {"EURUSD": 0.00009, "GBPUSD": 0.00013, "XAUUSD": 0.35, "USATECHIDXUSD": 2.0, "USA500IDXUSD": 0.7}
W = 240
TFL = (1, 3, 5, 15, 30, 60, 120, 240)
TRIG = ("dot", "exit", "st", "hl")
TRD = ("none", "ema", "htf")
SESS = {"all": (0, 24), "7-20": (7, 20), "7-12": (7, 12), "12-17": (12, 17), "0-7": (0, 7)}


@njit(cache=True)
def ema_nb(x, n):
    a = 2.0 / (n + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return out


@njit(cache=True)
def rma_nb(x, n):
    a = 1.0 / n
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return out


@njit(cache=True)
def wt_nb(h, l, c, n1, n2):
    ap = (h + l + c) / 3.0
    es = ema_nb(ap, n1)
    d = ema_nb(np.abs(ap - es), n1)
    ci = np.zeros_like(ap)
    for i in range(len(ap)):
        if d[i] > 0:
            ci[i] = (ap[i] - es[i]) / (0.015 * d[i])
    w1 = ema_nb(ci, n2)
    w2 = np.empty_like(w1)
    for i in range(len(w1)):
        if i < 3:
            w2[i] = w1[i]
        else:
            w2[i] = (w1[i] + w1[i - 1] + w1[i - 2] + w1[i - 3]) / 4.0
    return w1, w2


@njit(cache=True)
def st_nb(h, l, c, tr, n, m):
    a = rma_nb(tr, n)
    d = np.ones(len(c), np.int8)
    fu = (h[0] + l[0]) / 2 + m * a[0]
    fl = (h[0] + l[0]) / 2 - m * a[0]
    cur = 1
    for i in range(1, len(c)):
        ub = (h[i] + l[i]) / 2 + m * a[i]
        lb = (h[i] + l[i]) / 2 - m * a[i]
        if ub < fu or c[i - 1] > fu:
            fu = ub
        if lb > fl or c[i - 1] < fl:
            fl = lb
        if cur == 1 and c[i] < fl:
            cur = -1
        elif cur == -1 and c[i] > fu:
            cur = 1
        d[i] = cur
    return d


@njit(cache=True)
def run_cfg(h, l, c, atr, w1, w2, std, trd, sess, split, lvl, trig, stopk, stopv, exk, exv, cost):
    """trig 0 dot,1 exit,2 st,3 hl; stopk 0 ext(+буфер stopv ATR) 1 ATR×stopv; exk 0 тейк exv R, 1 wt, 2 st.
    trd — масив напрямку фільтра (0 = пропускає все). Повертає [n,w,gw,gl] для підбору і тесту."""
    n = len(c)
    res = np.zeros(8)
    armed = 0
    ext = 0.0
    done = False
    for i in range(210, n - 1):
        side = 0
        if trig == 0:
            if w1[i] > w2[i] and w1[i - 1] <= w2[i - 1] and w1[i] <= -lvl:
                side = 1
                ext = l[i]
                for k in range(1, 10):
                    ext = min(ext, l[i - k])
            elif w1[i] < w2[i] and w1[i - 1] >= w2[i - 1] and w1[i] >= lvl:
                side = -1
                ext = h[i]
                for k in range(1, 10):
                    ext = max(ext, h[i - k])
        else:
            if w1[i] <= -lvl and armed != 1:
                armed = 1
                ext = l[i]
                done = False
            elif w1[i] >= lvl and armed != -1:
                armed = -1
                ext = h[i]
                done = False
            if armed == 0:
                continue
            if armed == 1:
                ext = min(ext, l[i])
            else:
                ext = max(ext, h[i])
            if done:
                continue
            ok = False
            if trig == 1:
                ok = (armed == 1 and w1[i] > -lvl and w1[i - 1] <= -lvl) or (armed == -1 and w1[i] < lvl and w1[i - 1] >= lvl)
            elif trig == 2:
                ok = std[i] == armed and std[i - 1] == -armed
            else:
                ok = (armed == 1 and c[i] > h[i - 1]) or (armed == -1 and c[i] < l[i - 1])
            if ok:
                side = armed
                done = True
        if side == 0:
            continue
        if not sess[i]:
            continue
        if trd[i] != 0 and trd[i] != side:
            continue
        e = c[i]
        if stopk == 0:
            R = side * (e - (ext - side * stopv * atr[i]))
        else:
            R = stopv * atr[i]
        if R < 0.5 * atr[i]:  # стоп, коротший за пів свічки, нереальний — розширюємо до 0.5 ATR
            R = 0.5 * atr[i]
        if not R > 0:
            continue
        j1 = min(n - 1, i + W)
        r = 0.0
        closed = False
        for j in range(i + 1, j1 + 1):
            adv = (e - l[j]) if side == 1 else (h[j] - e)
            if adv >= R:
                r = -1.0
                closed = True
                break
            if exk == 0:
                fav = (h[j] - e) if side == 1 else (e - l[j])
                if fav >= exv * R:
                    r = exv
                    closed = True
                    break
            elif exk == 1:
                if (side == 1 and w1[j] < w2[j] and w1[j - 1] >= w2[j - 1]) or (side == -1 and w1[j] > w2[j] and w1[j - 1] <= w2[j - 1]):
                    r = side * (c[j] - e) / R
                    closed = True
                    break
            else:
                if std[j] == -side and std[j - 1] == side:
                    r = side * (c[j] - e) / R
                    closed = True
                    break
        if not closed:
            r = side * (c[j1] - e) / R
        r -= cost / R
        o = 0 if i < split else 4
        res[o] += 1
        if r > 0:
            res[o + 1] += 1
            res[o + 2] += r
        else:
            res[o + 3] -= r
    return res


def gen(rng, N):
    out = []
    for _ in range(N):
        out.append(dict(
            n1=int(rng.integers(4, 22)), n2=int(rng.integers(6, 41)), lvl=int(rng.integers(6, 19)) * 5,
            trig=int(rng.integers(0, 4)), stn=int(rng.integers(5, 21)), stm=float(rng.integers(6, 17)) * 0.25,
            trd=int(rng.integers(0, 3)), el=int(rng.integers(2, 41)) * 10, ss=list(SESS)[int(rng.integers(0, 5))],
            stopk=int(rng.integers(0, 2)), buf=[0.0, 0.1, 0.25, 0.5][int(rng.integers(0, 4))],
            am=float(rng.integers(2, 13)) * 0.25, exk=int(rng.integers(0, 3)), tp=float(rng.integers(2, 21)) * 0.25))
    return out


def htf_st(m1, tf, tclose):
    rule = f"{tf * 4}min"
    b = m1.resample(rule).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    hh, ll, cc = (b[k].to_numpy() for k in ("high", "low", "close"))
    tr = np.maximum(hh - ll, np.maximum(np.abs(hh - np.roll(cc, 1)), np.abs(ll - np.roll(cc, 1))))
    tr[0] = hh[0] - ll[0]
    d = st_nb(hh, ll, cc, tr, 10, 3.0).astype(float)
    s = pd.Series(d, index=b.index + pd.Timedelta(rule))
    return s.reindex(tclose, method="ffill").fillna(0).to_numpy().astype(np.int8)


def run(arg):
    p = arg.split(":")
    sym = p[0]
    N = int(p[1]) if len(p) > 1 and p[1] else 3000
    tfs = tuple(int(x) for x in p[2].split(",")) if len(p) > 2 and p[2] else TFL
    seed = int(p[3]) if len(p) > 3 and p[3] else 1
    cmul = float(p[4]) if len(p) > 4 and p[4] else 1.0  # множник витрат (0 — без витрат)
    t0 = time.time()
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]]
    cost = ACOST[sym] * cmul
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "cost", cost, flush=True)
    for tf in tfs:
        cfgs = gen(np.random.default_rng(seed * 1000 + tf), N)
        b = m1 if tf == 1 else m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
        n = len(c)
        tclose = b.index + pd.Timedelta(minutes=tf)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma_nb(tr, 14)
        hr = tclose.hour.to_numpy()
        sessm = {k: ((hr >= a) & (hr < z)) for k, (a, z) in SESS.items()}
        dhtf = htf_st(m1, tf, tclose)
        zero = np.zeros(n, np.int8)
        split = int(n * 0.7)
        print("TF", tf, n, "split", tclose[split], round(time.time() - t0), flush=True)
        order = sorted(range(N), key=lambda k: (cfgs[k]["n1"], cfgs[k]["n2"]))
        wcache, stcache, ecache = {}, {}, {}
        for k in order:
            g = cfgs[k]
            wk = (g["n1"], g["n2"])
            if wk not in wcache:
                wcache = {wk: wt_nb(h, l, c, g["n1"], g["n2"])}
            w1, w2 = wcache[wk]
            sk = (g["stn"], g["stm"])
            if sk not in stcache:
                if len(stcache) > 200:
                    stcache = {}
                stcache[sk] = st_nb(h, l, c, tr, g["stn"], g["stm"])
            std = stcache[sk]
            if g["trd"] == 1:
                if g["el"] not in ecache:
                    ecache[g["el"]] = np.sign(c - ema_nb(c, g["el"])).astype(np.int8)
                trd = ecache[g["el"]]
            elif g["trd"] == 2:
                trd = dhtf
            else:
                trd = zero
            r = run_cfg(h, l, c, atr, w1, w2, std, trd, sessm[g["ss"]], split, float(g["lvl"]), g["trig"],
                        g["stopk"], g["buf"] if g["stopk"] == 0 else g["am"], g["exk"], g["tp"], cost)
            if r[0] < 20:
                continue
            print("DP " + json.dumps([k, tf, g["n1"], g["n2"], g["lvl"], TRIG[g["trig"]], g["stn"], g["stm"],
                                      TRD[g["trd"]], g["el"] if g["trd"] == 1 else 0, g["ss"],
                                      "ext" if g["stopk"] == 0 else "atr", g["buf"] if g["stopk"] == 0 else g["am"],
                                      ["tp", "wt", "st"][g["exk"]], g["tp"] if g["exk"] == 0 else 0]
                                     + [round(float(x), 2) for x in r]), flush=False)
        print("TFDONE", tf, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)
