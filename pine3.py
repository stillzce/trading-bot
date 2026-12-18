"""Три стратегії TradingView від користувача (18.12), перебір таймфреймів і параметрів. Режим pine3:SYM[@YYYY-MM-DD].
Друкує AG {...}: стратегія, ТФ, параметри, статистика угод (n, вінрейт, PF, середня у % до рахунку), PF до/після межі, CAGR і
найбільша просадка капіталу, роки в плюсі, лонги/шорти окремо.

eve  — «Robot eVe Colorbox»: MA = SMA(OHLC4, L) на закритті бару; на наступному барі лімітні ордери на MA·(1 − s_i) (лонг) /
       MA·(1 + s_i) (шорт), рівні по черзі (як pyramiding у Pine). Вихід: закриття першої зеленої свічки (лонг) / червоної (шорт),
       включно з баром входу. Кожен рівень — 1/N рахунку. Відступи: оригінальні 10/15/20 % (лонг) і 15/20/25 % (шорт) та в ATR(14)
       цього ТФ: (k, 1,5k, 2k) для k = 1, 1,5, 2, 3.
octo — «Octopus Nest»: лонг, коли close > EMA(N) зі старшого ТФ (попередній закритий бар), close перетнув PSAR(0,02/0,02/0,2) знизу
       і осцилятор Squeeze Momentum (linreg 20) перетнув 0 знизу на тому ж барі. Шорт дзеркально. Стоп: мінімум 20 барів × 0,98
       (оригінал) або мінімум 20 барів − m·ATR; тейк = RR × ризик. Виходи — по закриттю (як у Pine з process_orders_on_close).
bot  — «PickingupFromBottom»: Камарилья з учорашнього дня (center = C − 0,618R, L3 = C − 1,1R/4, H4 = C + 1,1R/2), EMA9 кожної;
       ema200Low = EMA(lowest(hlc3, 200), 7). Вхід: EMA9(center) перетнула ema200Low знизу, і одне з 3 попередніх закриттів було
       під ema200Low. Дві частини: перша закривається, коли close перетинає EMA9(H4) вниз, друга — коли close перетинає EMA9(L3) вниз.
       Варіант «trail» — плюс трейлінг-стоп 3,5 ATR (у Pine він лише намальований).
"""
import json

import numpy as np
import pandas as pd
from numba import njit

from deep import ACOST
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "XAGUSD": 0.03})


# ------------------------------------------------------------ індикатори
def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


@njit(cache=True)
def psar_nb(h, l, start, inc, mx):
    n = len(h)
    out = np.empty(n)
    up = True
    af = start
    ep = h[0]
    sar = l[0]
    out[0] = sar
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < sar:
                up = False
                sar = ep
                ep = l[i]
                af = start
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + inc, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > sar:
                up = True
                sar = ep
                ep = h[i]
                af = start
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + inc, mx)
        out[i] = sar
    return out


def linreg_end(y, n):
    """Значення лінійної регресії за n барами в останній точці (ta.linreg(y, n, 0))."""
    x = np.arange(n, dtype=float)
    xm = x.mean()
    w_slope = (x - xm) / ((x - xm) ** 2).sum()
    s = pd.Series(y)
    mean = s.rolling(n).mean().to_numpy()
    # slope = sum(w_slope[i] * y[t-n+1+i])
    yy = np.nan_to_num(y)
    slope = np.convolve(yy, w_slope[::-1], mode="full")[: len(y)]
    slope[: n - 1] = np.nan
    return mean + slope * (n - 1 - xm)


# ------------------------------------------------------------ симуляції
@njit(cache=True)
def eve_sim(o, h, l, c, ma, lv, side, comm):
    """lv — відступи (частки або абсолютні вже в ціні? — тут частки ціни MA для кожного бару: масив [nbar, nlev]).
    Повертає масиви: індекс входу, індекс виходу, дохід угоди у частках рахунку."""
    n = len(c)
    nl = lv.shape[1]
    ent = np.empty(n, np.int64)
    ext = np.empty(n, np.int64)
    ret = np.empty(n)
    k = 0
    filled = 0
    px = np.zeros(nl)
    first = -1
    i = 1
    while i < n:
        m = ma[i - 1]
        if not np.isnan(m):
            # заповнення рівнів на барі i
            while filled < nl:
                lvl = m * (1 - side * lv[i - 1, filled])
                if side == 1:
                    if l[i] <= lvl:
                        px[filled] = min(o[i], lvl) if filled == 0 or True else lvl
                        if first < 0:
                            first = i
                        filled += 1
                    else:
                        break
                else:
                    if h[i] >= lvl:
                        px[filled] = max(o[i], lvl)
                        if first < 0:
                            first = i
                        filled += 1
                    else:
                        break
        if filled > 0 and ((side == 1 and c[i] > o[i]) or (side == -1 and c[i] < o[i])):
            r = 0.0
            for j in range(filled):
                r += side * (c[i] / px[j] - 1) - comm
            ent[k] = first
            ext[k] = i
            ret[k] = r / nl
            k += 1
            filled = 0
            first = -1
        i += 1
    return ent[:k], ext[:k], ret[:k]


@njit(cache=True)
def exit_close(c, ent, side, stop, tp, maxbars):
    """Вихід по закриттю: close перетнув стоп або тейк. Повертає індекс виходу і ціну."""
    n = len(c)
    xi = np.empty(len(ent), np.int64)
    xp = np.empty(len(ent))
    for t in range(len(ent)):
        i = ent[t] + 1
        while i < n - 1 and i - ent[t] < maxbars:
            if side[t] == 1 and (c[i] <= stop[t] or c[i] >= tp[t]):
                break
            if side[t] == -1 and (c[i] >= stop[t] or c[i] <= tp[t]):
                break
            i += 1
        xi[t] = i
        xp[t] = c[i]
    return xi, xp


# ------------------------------------------------------------ звіт
def summary(name, cfg, idx, ent, ret, side_arr, split_t):
    if len(ret) < 10:
        return
    t = idx[ent]
    part = np.asarray(t >= split_t)
    def st(r):
        r = np.asarray(r, float)
        if len(r) < 5:
            return None
        w, lo = r[r > 0].sum(), -r[r < 0].sum()
        return [int(len(r)), round(float((r > 0).mean()), 3), round(float(w / lo), 3) if lo > 0 else None, round(float(r.mean() * 100), 4)]
    eq = np.cumprod(1 + np.clip(ret, -0.99, None))
    dd = float((eq / np.maximum.accumulate(eq) - 1).min() * 100)
    yrs_n = (t[-1] - t[0]).days / 365.25
    cagr = float((eq[-1] ** (1 / max(yrs_n, 0.5)) - 1) * 100) if eq[-1] > 0 else -100.0
    ys = pd.Series(ret, index=t.year).groupby(level=0).sum()
    if DUMP and cfg.split("|")[0] in ("1h", "4h", "1D"):
        for tt, rr, ss in zip(t, ret, side_arr):
            print("TD " + json.dumps(dict(s=name, cfg=cfg, d=str(tt)[:16], r=round(float(rr) * 100, 3), sd=int(ss))))
    print("AG " + json.dumps(dict(s=name, cfg=cfg, all=st(ret), tr=st(ret[~part]), te=st(ret[part]),
                                  long=st(ret[side_arr == 1]), short=st(ret[side_arr == -1]),
                                  cagr=round(cagr, 2), dd=round(dd, 1), ypos=f"{int((ys > 0).sum())}/{len(ys)}")), flush=True)


DUMP = False
SLIP = 0.0
HTF = {"5min": "15min", "15min": "1h", "1h": "4h", "4h": "1D", "1D": "1W"}


def run(arg):
    parts = arg.split(":")
    sym = parts[0]
    global DUMP, SLIP
    DUMP = "dump" in parts
    SLIP = next((float(p[4:]) for p in parts if p.startswith("slip")), 0.0)
    import mtfx
    if sym in ("USA30IDXUSD", "XAGUSD"):
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    pct = sym.endswith("USDT")
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if m1.index[0].year < 2018 else m1.index[int(len(m1) * 0.7)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, flush=True)
    base = m1[["open", "high", "low", "close"]]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for tf in ("5min", "15min", "1h", "4h", "1D"):
        b = base.resample(tf).agg(agg).dropna()
        if len(b) < 400:
            continue
        o, h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
        idx = b.index
        price = c
        cost_frac = np.full(len(c), 0.0008) if pct else ACOST[sym] / price  # повні витрати угоди як частка ціни
        cost_frac = cost_frac + 2 * SLIP / 100  # додаткове проковзування (у % за сторону)
        comm = float(np.median(cost_frac)) / 2  # за сторону (для eVe)
        A = atr(h, l, c, 14)
        # ---------------- eVe
        if tf != "5min":
            for L in (3, 5):
                ma = pd.Series((o + h + l + c) / 4).rolling(L).mean().to_numpy()
                sets = []
                if pct and tf in ("4h", "1D"):
                    sets.append(("pct10-15-20", np.tile([0.10, 0.15, 0.20], (len(c), 1)), 1))
                    sets.append(("pct15-20-25", np.tile([0.15, 0.20, 0.25], (len(c), 1)), -1))
                    sets.append(("pct5-7.5-10", np.tile([0.05, 0.075, 0.10], (len(c), 1)), 1))
                    sets.append(("pct5-7.5-10", np.tile([0.05, 0.075, 0.10], (len(c), 1)), -1))
                for k in (1.0, 1.5, 2.0, 3.0):
                    rel = (A / c)[:, None] * np.array([k, 1.5 * k, 2 * k])[None, :]
                    sets.append((f"atr{k}", rel, 1))
                    sets.append((f"atr{k}", rel, -1))
                for nm, lv, sd in sets:
                    e, x, r = eve_sim(o, h, l, c, ma, np.ascontiguousarray(lv), sd, comm * 2)
                    summary("eve", f"{tf}|L{L}|{nm}|{'long' if sd == 1 else 'short'}", idx, e, r, np.full(len(r), sd), split_t)
        # ---------------- Octopus
        if tf in HTF:
            hb = base.resample(HTF[tf]).agg(agg).dropna()
            for N in (50, 100, 200):
                he = pd.Series(ema(hb.close.to_numpy(), N), index=hb.index)
                # значення попереднього закритого бару старшого ТФ
                he_closed = he.shift(1).reindex(idx, method="ffill").to_numpy()
                ps = psar_nb(h, l, 0.02, 0.02, 0.2)
                mid = ((pd.Series(h).rolling(20).max() + pd.Series(l).rolling(20).min()) / 2 + pd.Series(c).rolling(20).mean()) / 2
                osc = linreg_end(c - mid.to_numpy(), 20)
                cu_ps = (c > ps) & (np.r_[False, c[:-1] <= ps[:-1]])
                cd_ps = (c < ps) & (np.r_[False, c[:-1] >= ps[:-1]])
                cu_os = (osc > 0) & (np.r_[False, osc[:-1] <= 0])
                cd_os = (osc < 0) & (np.r_[False, osc[:-1] >= 0])
                lo20 = pd.Series(l).rolling(20).min().to_numpy()
                hi20 = pd.Series(h).rolling(20).max().to_numpy()
                lg = np.flatnonzero((c > he_closed) & cu_ps & cu_os)
                sh = np.flatnonzero((c < he_closed) & cd_ps & cd_os)
                ent = np.r_[lg, sh]
                sd = np.r_[np.ones(len(lg), np.int64), -np.ones(len(sh), np.int64)]
                order = np.argsort(ent, kind="stable")
                ent, sd = ent[order], sd[order]
                if len(ent) < 10:
                    continue
                for sv in ("orig98", "atr0", "atr0.5", "atr1"):
                    if sv == "orig98":
                        stp = np.where(sd == 1, lo20[ent] * 0.98, hi20[ent] * 1.02)
                    else:
                        m = float(sv[3:])
                        stp = np.where(sd == 1, lo20[ent] - m * A[ent], hi20[ent] + m * A[ent])
                    risk = sd * (c[ent] - stp)
                    ok = risk > 0
                    for RR in (1.125, 1.5, 2.0, 3.0):
                        tp = c[ent] + sd * RR * risk
                        # одна угода одночасно: фільтр перекриття
                        xi, xp = exit_close(c, ent[ok], sd[ok], stp[ok], tp[ok], 2000)
                        keep = []
                        last_x = -1
                        for t_, (ei, xx) in enumerate(zip(ent[ok], xi)):
                            if ei > last_x:
                                keep.append(t_)
                                last_x = xx
                        keep = np.array(keep, dtype=np.int64)
                        if len(keep) < 10:
                            continue
                        ee, ss, xpp = ent[ok][keep], sd[ok][keep], xp[keep]
                        r = ss * (xpp / c[ee] - 1) - cost_frac[ee]
                        # розмір як у Pine: 25 % рахунку на угоду
                        summary("octo", f"{tf}|EMA{N}|{sv}|RR{RR}", idx, ee, r * 0.25, ss, split_t)
        # ---------------- PickingupFromBottom
        if tf in ("15min", "1h", "4h"):
            d = base.resample("1D").agg(agg).dropna()
            pdh, pdl, pdc = d.high.shift(1), d.low.shift(1), d.close.shift(1)
            R = pdh - pdl
            dn = idx.floor("1D")
            cen = (pdc - R * 0.618).reindex(dn).to_numpy()
            l3 = (pdc - R * 1.1 / 4).reindex(dn).to_numpy()
            h4 = (pdc + R * 1.1 / 2).reindex(dn).to_numpy()
            okd = ~np.isnan(cen)
            if okd.sum() < 300:
                continue
            ce9 = np.full(len(c), np.nan)
            l39 = np.full(len(c), np.nan)
            h49 = np.full(len(c), np.nan)
            ce9[okd], l39[okd], h49[okd] = ema(cen[okd], 9), ema(l3[okd], 9), ema(h4[okd], 9)
            for LL in (200, 100):
                lowL = ema(pd.Series((h + l + c) / 3).rolling(LL).min().bfill().to_numpy(), 7)
                cross = (ce9 > lowL) & (np.r_[False, ce9[:-1] <= lowL[:-1]])
                below = np.zeros(len(c), bool)
                for s_ in (1, 2, 3):
                    below[s_:] |= c[:-s_] < lowL[s_:]
                ents = np.flatnonzero(cross & below & okd)
                for tv in ("orig", "trail"):
                    res, ee_all = [], []
                    last_x = -1
                    for e0 in ents:
                        if e0 <= last_x or e0 >= len(c) - 2:
                            continue
                        x1 = x2 = None
                        trail = c[e0] - 3.5 * A[e0]
                        for i in range(e0 + 1, len(c)):
                            if tv == "trail":
                                trail = max(trail, l[i] - 3.5 * A[i])
                                if c[i] < trail:
                                    x1 = x1 if x1 is not None else i
                                    x2 = x2 if x2 is not None else i
                            if x1 is None and c[i] < h49[i] and c[i - 1] >= h49[i - 1]:
                                x1 = i
                            if x2 is None and c[i] < l39[i] and c[i - 1] >= l39[i - 1]:
                                x2 = i
                            if x1 is not None and x2 is not None:
                                break
                        if x1 is None or x2 is None:
                            continue
                        r = 0.5 * (c[x1] / c[e0] - 1) + 0.5 * (c[x2] / c[e0] - 1) - cost_frac[e0]
                        res.append(r)
                        ee_all.append(e0)
                        last_x = max(x1, x2)
                    if len(res) >= 10:
                        # розмір як у Pine: 30 % рахунку на вхід
                        summary("bot", f"{tf}|low{LL}|{tv}", idx, np.array(ee_all), np.array(res) * 0.3, np.ones(len(res), np.int64), split_t)
