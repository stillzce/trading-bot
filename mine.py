"""Пошук комбінацій індикаторів/осциляторів/SMC на кількох ТФ (top-down), які дають високий вінрейт.
Режим mine:fx — EURUSD, GBPUSD, XAUUSD, USATECHIDXUSD, USA500IDXUSD разом.
1) На кожному закритті 1H — стан ~30 ознак на 15m/1H/4H/D (бик +1 / ведмідь −1 / 0), включно з SMC:
   структура (BOS/CHoCH), premium/discount, торкання незакритого FVG і ордерблоку, зняття свінгу.
2) Для кожної години і обох сторін — результат угоди: стоп k×ATR(1H), ціль rr×R, по хвилинках, стоп першим, витрати.
3) Перебір пар і трійок умов (у бік угоди) на 2020–23, перевірка на 2024–26 і по кожному активу окремо,
   вхід лише на «появі» комбінації, одна угода за раз на актив і бік.
Друкує MINE {...}."""
import itertools
import json
import time

import numpy as np
import pandas as pd

from wtx import load_any

SYMS = ["EURUSD", "GBPUSD", "XAUUSD", "USATECHIDXUSD", "USA500IDXUSD"]
TFS = {"15m": "15min", "1H": "1h", "4H": "4h", "D": "24h"}
OUTS = [(1.0, 1.0), (1.5, 1.0), (1.0, 1.5), (1.5, 1.5), (1.0, 2.0)]  # (k ATR стоп, rr)
HOLD = 5 * 1440
TRAIN_END = 2023


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def sgn(b_bull, b_bear):
    return np.where(b_bull, 1, np.where(b_bear, -1, 0)).astype(np.int8)


def smc(o, h, l, c, L=2):
    """Структура по фракталах L/L (підтвердження через L барів). Повертає стани на закритті кожного бару."""
    n = len(c)
    trend = np.zeros(n, np.int8)
    choch = np.zeros(n, np.int8)
    pd_ = np.zeros(n, np.int8)
    fvg = np.zeros(n, np.int8)
    ob = np.zeros(n, np.int8)
    sweep = np.zeros(n, np.int8)
    sh = sl = np.nan
    tr = 0
    last_ch = -99
    fb, fs = [], []  # незакриті FVG: [lo, hi]
    obb, obs = [], []  # ордерблоки
    for i in range(n):
        # підтверджений фрактал на барі i-L
        p = i - L
        if p >= L:
            if h[p] == h[p - L:p + L + 1].max():
                sh = h[p]
            if l[p] == l[p - L:p + L + 1].min():
                sl = l[p]
        # зняття ліквідності свінгу і повернення
        if sl == sl and l[i] < sl and c[i] > sl:
            sweep[i] = 1
        elif sh == sh and h[i] > sh and c[i] < sh:
            sweep[i] = -1
        # BOS / CHoCH
        if sh == sh and c[i] > sh and tr != 1:
            if tr == -1:
                last_ch = i
            tr = 1
            # бичачий OB — остання ведмежа свічка перед пробоєм (до 10 барів назад)
            for j in range(i - 1, max(i - 11, -1), -1):
                if c[j] < o[j]:
                    obb.append([l[j], h[j]])
                    break
            sh = np.nan
        elif sl == sl and c[i] < sl and tr != -1:
            if tr == 1:
                last_ch = i
            tr = -1
            for j in range(i - 1, max(i - 11, -1), -1):
                if c[j] > o[j]:
                    obs.append([l[j], h[j]])
                    break
            sl = np.nan
        elif sh == sh and c[i] > sh:
            sh = np.nan  # продовження тренду (BOS у бік тренду)
            for j in range(i - 1, max(i - 11, -1), -1):
                if c[j] < o[j]:
                    obb.append([l[j], h[j]])
                    break
        elif sl == sl and c[i] < sl:
            sl = np.nan
            for j in range(i - 1, max(i - 11, -1), -1):
                if c[j] > o[j]:
                    obs.append([l[j], h[j]])
                    break
        trend[i] = tr
        if i - last_ch <= 3:
            choch[i] = tr
        # FVG
        if i >= 2:
            if l[i] > h[i - 2]:
                fb.append([h[i - 2], l[i]])
            if h[i] < l[i - 2]:
                fs.append([h[i], l[i - 2]])
        # торкання і мітигація зон (зона мертва, коли закриття пройшло її наскрізь)
        tb = ts = False
        nb = []
        for z in fb[-15:]:
            if c[i] < z[0]:
                continue
            if l[i] <= z[1] and i > 0:
                tb = True
            nb.append(z)
        fb = nb
        ns = []
        for z in fs[-15:]:
            if c[i] > z[1]:
                continue
            if h[i] >= z[0]:
                ts = True
            ns.append(z)
        fs = ns
        fvg[i] = 1 if tb and not ts else (-1 if ts and not tb else 0)
        tb = ts = False
        nb = []
        for z in obb[-10:]:
            if c[i] < z[0]:
                continue
            if l[i] <= z[1]:
                tb = True
            nb.append(z)
        obb = nb
        ns = []
        for z in obs[-10:]:
            if c[i] > z[1]:
                continue
            if h[i] >= z[0]:
                ts = True
            ns.append(z)
        obs = ns
        ob[i] = 1 if tb and not ts else (-1 if ts and not tb else 0)
    # premium/discount відносно останнього діапазону 20 барів
    hh = pd.Series(h).rolling(20).max().to_numpy()
    ll = pd.Series(l).rolling(20).min().to_numpy()
    pos = (c - ll) / np.where(hh > ll, hh - ll, np.nan)
    pd_ = sgn(pos < 0.35, pos > 0.65)
    return {"trend": trend, "choch": choch, "pd": pd_, "fvg": fvg, "ob": ob, "sweep": sweep}


def states(b):
    """b — DataFrame o,h,l,c одного ТФ. Повертає dict назва → int8 масив (+1 бик, −1 ведмідь)."""
    o, h, l, c = (b[k].to_numpy() for k in ("o", "h", "l", "c"))
    S = {}
    e9, e20, e21, e50, e200 = ema(c, 9), ema(c, 20), ema(c, 21), ema(c, 50), ema(c, 200)
    S["ema_stack"] = sgn((e20 > e50) & (e50 > e200), (e20 < e50) & (e50 < e200))
    S["c>e200"] = sgn(c > e200, c < e200)
    S["e9x21"] = sgn(e9 > e21, e9 < e21)
    S["c>e20"] = sgn(c > e20, c < e20)
    m = ema(c, 12) - ema(c, 26)
    hist = m - ema(m, 9)
    S["macd_h"] = sgn(hist > 0, hist < 0)
    S["macd_turn"] = sgn((hist > np.roll(hist, 1)) & (hist < 0), (hist < np.roll(hist, 1)) & (hist > 0))
    d = np.diff(c, prepend=c[0])
    rs = rma(np.maximum(d, 0), 14) / np.maximum(rma(np.maximum(-d, 0), 14), 1e-12)
    rsi = 100 - 100 / (1 + rs)
    S["rsi50"] = sgn(rsi > 50, rsi < 50)
    S["rsi_os"] = sgn(rsi < 30, rsi > 70)  # перепроданість = бичачий сигнал
    ll14 = pd.Series(l).rolling(14).min().to_numpy()
    hh14 = pd.Series(h).rolling(14).max().to_numpy()
    k = pd.Series(100 * (c - ll14) / np.maximum(hh14 - ll14, 1e-12)).rolling(3).mean().to_numpy()
    dd = pd.Series(k).rolling(3).mean().to_numpy()
    S["stoch_os"] = sgn((k < 20), (k > 80))
    S["stoch_x"] = sgn((k > dd) & (np.roll(k, 1) <= np.roll(dd, 1)) & (k < 50), (k < dd) & (np.roll(k, 1) >= np.roll(dd, 1)) & (k > 50))
    tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
    atr = rma(tr, 14)
    up, dn = h - np.roll(h, 1), np.roll(l, 1) - l
    pdi = 100 * rma(np.where((up > dn) & (up > 0), up, 0), 14) / np.maximum(atr, 1e-12)
    mdi = 100 * rma(np.where((dn > up) & (dn > 0), dn, 0), 14) / np.maximum(atr, 1e-12)
    adx = rma(100 * abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12), 14)
    S["di"] = sgn(pdi > mdi, pdi < mdi)
    S["adx_trend"] = sgn((adx > 25) & (pdi > mdi), (adx > 25) & (pdi < mdi))
    # Supertrend 10,3
    hl2 = (h + l) / 2
    ub, lb = hl2 + 3 * rma(tr, 10), hl2 - 3 * rma(tr, 10)
    st = np.zeros(len(c), np.int8)
    fu, fl, dirn = ub[0], lb[0], 1
    for i in range(1, len(c)):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if dirn == 1 and c[i] < fl:
            dirn = -1
        elif dirn == -1 and c[i] > fu:
            dirn = 1
        st[i] = dirn
    S["supertrend"] = st
    mid = pd.Series(c).rolling(20).mean().to_numpy()
    sd = pd.Series(c).rolling(20).std().to_numpy()
    S["bb_out"] = sgn(c < mid - 2 * sd, c > mid + 2 * sd)  # за межею — розворот
    bw = pd.Series(4 * sd / mid).rolling(120).rank(pct=True).to_numpy()
    S["squeeze"] = (bw < 0.2).astype(np.int8)  # ненапрямлена
    ap = (h + l + c) / 3
    esa = ema(ap, 10)
    dv = ema(abs(ap - esa), 10)
    wt1 = ema((ap - esa) / np.maximum(0.015 * dv, 1e-12), 21)
    wt2 = pd.Series(wt1).rolling(4).mean().to_numpy()
    cu = (wt1 > wt2) & (np.roll(wt1, 1) <= np.roll(wt2, 1))
    cd = (wt1 < wt2) & (np.roll(wt1, 1) >= np.roll(wt2, 1))
    S["wt_dot"] = sgn(cu & (wt1 < -40), cd & (wt1 > 40))
    S["wt_side"] = sgn(wt1 > wt2, wt1 < wt2)
    S["wt_zone"] = sgn(wt1 < -53, wt1 > 53)
    d20h = pd.Series(h).shift(1).rolling(20).max().to_numpy()
    d20l = pd.Series(l).shift(1).rolling(20).min().to_numpy()
    S["donch_bo"] = sgn(c > d20h, c < d20l)
    hc = (o + h + l + c) / 4
    ho = np.zeros(len(c))
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(c)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    S["ha"] = sgn(hc > ho, hc < ho)
    S["candle"] = sgn(c > o, c < o)
    # пін-бар/поглинання
    body = abs(c - o)
    rng_ = np.maximum(h - l, 1e-12)
    S["pin"] = sgn((np.minimum(o, c) - l) / rng_ > 0.6, (h - np.maximum(o, c)) / rng_ > 0.6)
    S["engulf"] = sgn((c > o) & (np.roll(c, 1) < np.roll(o, 1)) & (c > np.roll(o, 1)) & (o < np.roll(c, 1)),
                      (c < o) & (np.roll(c, 1) > np.roll(o, 1)) & (c < np.roll(o, 1)) & (o > np.roll(c, 1)))
    _ = body
    for kk, v in smc(o, h, l, c).items():
        S["smc_" + kk] = v
    return S, atr


def build(sym):
    m1, cost = load_any(sym)
    m1 = m1[m1.index >= pd.Timestamp("2019-06-01", tz="UTC")]
    ohlc = m1.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c"})[["o", "h", "l", "c"]]
    agg = {"o": "first", "h": "max", "l": "min", "c": "last"}
    grid = None
    cols = {}
    atr1h = None
    for tn, rule in TFS.items():
        off = "22h" if tn == "D" else None
        b = ohlc.resample(rule, offset=off).agg(agg).dropna() if off else ohlc.resample(rule).agg(agg).dropna()
        S, atr = states(b)
        close_t = b.index + pd.Timedelta(rule)
        if tn == "1H":
            grid = close_t
            atr1h = atr
            gidx = np.arange(len(b))
        df = pd.DataFrame(S, index=close_t)
        cols[tn] = df
    out = {}
    for tn, df in cols.items():
        pos = df.index.searchsorted(grid, side="right") - 1
        ok = pos >= 0
        for k in df.columns:
            v = df[k].to_numpy()[np.maximum(pos, 0)]
            out[f"{tn}:{k}"] = np.where(ok, v, 0).astype(np.int8)
    F = pd.DataFrame(out)
    F["t"] = grid
    F["atr"] = atr1h[gidx]
    # результат угоди з кожної години
    h, l, c = (ohlc[k].to_numpy() for k in ("h", "l", "c"))
    mi = ohlc.index.searchsorted(grid, side="left") - 1  # остання хвилина перед закриттям години
    n = len(c)
    res = np.full((len(grid), 2, len(OUTS)), np.nan, np.float32)
    for g in range(len(grid)):
        i = mi[g]
        A = F["atr"].iat[g]
        if i < 0 or i + 2 >= n or not A > 0:
            continue
        e = c[i]
        j1 = min(n - 1, i + HOLD)
        hh, lw = h[i + 1:j1 + 1], l[i + 1:j1 + 1]
        upm, dnm = np.maximum.accumulate(hh - e), np.maximum.accumulate(e - lw)
        for si, side in enumerate((1, -1)):
            fav, adv = (upm, dnm) if side == 1 else (dnm, upm)
            for oi, (k, rr) in enumerate(OUTS):
                R = k * A
                s_ = np.searchsorted(adv, R, side="left")
                t_ = np.searchsorted(fav, rr * R, side="left")
                cR = cost * e / R
                if t_ < s_:
                    res[g, si, oi] = rr - cR
                elif s_ < len(adv):
                    res[g, si, oi] = -1 - cR
                else:
                    res[g, si, oi] = side * (c[j1] - e) / R - cR
    F["sym"] = sym
    return F, res


def run(arg):
    t0 = time.time()
    parts = []
    for s in SYMS:
        F, res = build(s)
        parts.append((F, res))
        print("BUILT", s, len(F), f"{time.time() - t0:.0f}c", flush=True)
    feat_cols = [c for c in parts[0][0].columns if ":" in c]
    # рядки: (актив, бік, година); ознаки у бік угоди
    X, Y, YR, SY, SD, T = [], [], [], [], [], []
    for F, res in parts:
        yr = F.t.dt.year.to_numpy()
        keep = yr >= 2020
        for si, side in enumerate((1, -1)):
            M = F[feat_cols].to_numpy(np.int8)
            nd = np.array([c.endswith("squeeze") for c in feat_cols])
            M = np.where(nd, M, M * side)
            X.append(M[keep])
            Y.append(res[keep, si, :])
            YR.append(yr[keep])
            SY.append(np.full(keep.sum(), F.sym.iat[0]))
            SD.append(np.full(keep.sum(), side))
            T.append(np.arange(len(F))[keep])
    X, Y, YR, SY, SD, T = (np.concatenate(a) for a in (X, Y, YR, SY, SD, T))
    good = ~np.isnan(Y).any(1)
    X, Y, YR, SY, SD, T = X[good], Y[good], YR[good], SY[good], SD[good], T[good]
    # бінарні умови: «ознака у бік угоди» (+1) і «проти» (−1, для осциляторних розворотів це теж буває корисно)
    conds, names = [], []
    for j, cn in enumerate(feat_cols):
        conds.append(X[:, j] == 1)
        names.append(cn)
        if not cn.endswith("squeeze"):
            conds.append(X[:, j] == -1)
            names.append("!" + cn)
    C = np.array(conds)  # [ncond, nrows]
    tr = YR <= TRAIN_END
    print("ROWS", len(YR), "conds", len(names), flush=True)
    Ctr = np.packbits(C[:, tr], axis=1)
    Wtr = {oi: np.packbits(Y[tr, oi] > 0) for oi in range(len(OUTS))}
    ntr = tr.sum()

    def pc(a):
        return int(np.bitwise_count(a).sum())

    top = {}
    for oi, (k, rr) in enumerate(OUTS):
        W = Wtr[oi]
        cost_avg = float(np.mean(np.where(Y[tr, oi] > 0, rr - Y[tr, oi], 0)))
        _ = cost_avg
        cand = []
        base = pc(W) / ntr
        # пари
        nc = len(names)
        singles = [(pc(Ctr[a]), pc(Ctr[a] & W)) for a in range(nc)]
        for a in range(nc):
            for b in range(a + 1, nc):
                if names[a].lstrip("!") == names[b].lstrip("!"):
                    continue
                m = Ctr[a] & Ctr[b]
                n_ = pc(m)
                if n_ < 600:
                    continue
                w = pc(m & W)
                cand.append((w / n_, n_, (a, b)))
        cand.sort(reverse=True)
        pairs = cand[:150]
        # трійки: найкращі пари × усі умови
        tri = []
        for _, _, (a, b) in pairs:
            mab = Ctr[a] & Ctr[b]
            for z in range(nc):
                if z in (a, b) or names[z].lstrip("!") in (names[a].lstrip("!"), names[b].lstrip("!")):
                    continue
                m = mab & Ctr[z]
                n_ = pc(m)
                if n_ < 400:
                    continue
                tri.append((pc(m & W) / n_, n_, tuple(sorted((a, b, z)))))
        tri = sorted(set(tri), reverse=True)[:150]
        top[oi] = [x[2] for x in pairs[:60]] + [x[2] for x in tri[:90]]
        print("SCREEN", k, rr, "base win", round(base, 3), "best pair", round(pairs[0][0], 3), "best tri", round(tri[0][0], 3) if tri else None, flush=True)
        _ = singles

    # детальна перевірка: вхід на появі комбінації, одна угода за раз (актив, бік)
    order = np.lexsort((T, SD, SY))
    Xo_C = C[:, order]
    Yo, YRo, SYo, SDo, To = Y[order], YR[order], SY[order], SD[order], T[order]
    grp = np.r_[True, (SYo[1:] != SYo[:-1]) | (SDo[1:] != SDo[:-1])]
    for oi, (k, rr) in enumerate(OUTS):
        for combo in top[oi]:
            m = np.logical_and.reduce([Xo_C[z] for z in combo])
            prev = np.r_[False, m[:-1]] & ~grp
            ent = np.flatnonzero(m & ~prev)
            # одна угода за раз: приблизно — не частіше ніж раз на 24 години в групі
            keep, last_t, last_g = [], -10 ** 9, None
            for e_ in ent:
                gkey = (SYo[e_], SDo[e_])
                if gkey != last_g:
                    last_t, last_g = -10 ** 9, gkey
                if To[e_] - last_t >= 24:
                    keep.append(e_)
                    last_t = To[e_]
            keep = np.array(keep, int)
            if len(keep) < 50:
                continue
            r = Yo[keep, oi]
            yy, ss = YRo[keep], SYo[keep]
            out = {"k": k, "rr": rr, "combo": [names[z] for z in combo]}
            for nm, msk in (("tr", yy <= TRAIN_END), ("te", yy > TRAIN_END)):
                rr_ = r[msk]
                w = rr_[rr_ > 0].sum()
                L = -rr_[rr_ <= 0].sum()
                out[nm] = [int(len(rr_)), round(float(rr_.sum()), 1), round(float((rr_ > 0).mean()) if len(rr_) else 0, 3), round(float(w / L) if L > 0 else 9.9, 2)]
            out["sym"] = {s: [int((ss == s).sum()), round(float(r[ss == s].sum()), 1), round(float((r[ss == s] > 0).mean()) if (ss == s).any() else 0, 2)] for s in SYMS}
            print("MINE", json.dumps(out, ensure_ascii=False, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
