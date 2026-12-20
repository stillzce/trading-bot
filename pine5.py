"""20.12 (4): перебір налаштувань MACD Triple Convergence і CCI + детальні угоди AlphaTrend. Режим pine5:SYM:WHAT.
WHAT = macd — ТФ 5m/15m/30m/1h; масштаб довжин k ∈ {0,5; 1; 2; 4} × (3,9)/(6,18)/(12,36); сесія 03–15 NY або без сесії;
               виходи: стоп s×ATR(14) і тейк rr×стоп (s ∈ {1; 2; 3}, rr ∈ {1,67; 3}) або «flip» (вихід лише на протилежному сигналі).
WHAT = cci  — ТФ 15m/30m/1h/2h/4h/1D; довжина {8, 11, 14, 20, 30}; рівні ±{100, 150, 200};
               стоп/тейк у ATR(66): (3,6) оригінал, (1,2), (2,4), (1,5;4,5).
WHAT = alpha — AlphaTrend (MFI і RSI) на 1D і 12h: кожна угода (TD) + R від відстані до лінії AlphaTrend на вході,
               «купив і тримай» за той самий період (BH).
Для перебору — лише AG-підсумки з половинами (tr/te). Входи на відкритті наступної свічки, стоп першим, витрати віднято.
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import mtfst2 as M
from pine4 import cci, cost_frac, mfi, rsi, sma


@njit(cache=True)
def sim(o, h, l, c, sig, sl, tp, flat, use_sl):
    n = len(c)
    ie_ = np.empty(n, np.int64); sd_ = np.empty(n, np.int64); rt_ = np.empty(n)
    m = 0
    pos = 0; e = 0.0; s_ = 0.0; t_ = 0.0; ie = 0
    for i in range(n - 1):
        if pos != 0 and i > ie and use_sl:
            if (pos == 1 and l[i] <= s_) or (pos == -1 and h[i] >= s_):
                px = min(o[i], s_) if pos == 1 else max(o[i], s_)
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (px - e) / e * pos; m += 1; pos = 0
            elif (pos == 1 and h[i] >= t_) or (pos == -1 and l[i] <= t_):
                px = max(o[i], t_) if pos == 1 else min(o[i], t_)
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (px - e) / e * pos; m += 1; pos = 0
        if flat[i]:
            if pos != 0:
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (c[i] - e) / e * pos; m += 1; pos = 0
            continue
        sg = sig[i]
        if sg == 0 or sg == pos:
            continue
        if pos != 0:
            ie_[m] = ie; sd_[m] = pos; rt_[m] = (o[i + 1] - e) / e * pos; m += 1
        pos = sg; e = o[i + 1]; ie = i + 1
        if use_sl:
            s_ = e - pos * sl[i]; t_ = e + pos * tp[i]
            if (pos == 1 and l[i + 1] <= s_) or (pos == -1 and h[i + 1] >= s_):
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (s_ - e) / e * pos; m += 1; pos = 0
            elif (pos == 1 and h[i + 1] >= t_) or (pos == -1 and l[i + 1] <= t_):
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (t_ - e) / e * pos; m += 1; pos = 0
    if pos != 0:
        ie_[m] = ie; sd_[m] = pos; rt_[m] = (c[n - 1] - e) / e * pos; m += 1
    return ie_[:m], sd_[:m], rt_[:m]


def ag(sym, strat, cfg, ie, rt, idx, split_t, cf):
    if len(rt) < 15:
        return
    r = rt * 100 - cf * 100
    te = np.asarray(idx[ie] >= split_t)
    w, ls = r[r > 0].sum(), -r[r <= 0].sum()
    print("AG", json.dumps({"sym": sym, "s": strat, "cfg": cfg, "n": int(len(r)), "avg": round(float(r.mean()), 4),
                            "PF": round(float(w / ls), 3) if ls > 0 else None,
                            "tr": round(float(r[~te].mean()), 4) if (~te).any() else None,
                            "te": round(float(r[te].mean()), 4) if te.any() else None,
                            "ntr": int((~te).sum()), "nte": int(te.sum())}, separators=(",", ":")), flush=True)


def tr_(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def run(arg):
    p = arg.split(":")
    sym, what = p[0], p[1]
    from wtx import load_any
    import mtfx
    for k_, v_ in {"DEUIDXEUR": 1e-3, "USDJPY": 1e-3, "USA30IDXUSD": 1e-3, "XAGUSD": 1e-3, "LIGHTCMDUSD": 1e-3}.items():
        mtfx.POINT.setdefault(k_, v_)
    for k_, v_ in {"USDJPY": 0.012, "USA30IDXUSD": 3.0, "XAGUSD": 0.03, "LIGHTCMDUSD": 0.04}.items():
        M.COST.setdefault(k_, v_)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    split_t = m1.index[int(len(m1) * 0.7)]
    cf = cost_frac(sym, m1.close.iloc[-1])
    print("DATA", sym, what, len(m1), m1.index[0], m1.index[-1], flush=True)

    def B(tf):
        b = m1.resample(tf).agg(agg).dropna()
        return (b.index,) + tuple(b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))

    if what == "macd":
        for tf in ("5min", "15min", "30min", "1h"):
            idx, o, h, l, c, v = B(tf)
            ny = idx.tz_convert("America/New_York")
            mn = (ny.hour * 60 + ny.minute).to_numpy()
            A = M.rma(tr_(h, l, c), 14)
            for k in (0.5, 1, 2, 4):
                f = lambda a, b: M.ema(c, max(2, int(round(a * k)))) - sma(c, max(3, int(round(b * k))))
                m1_, m2_, m3_ = f(3, 9), f(6, 18), f(12, 36)
                base = np.where((m1_ > m2_) & (m2_ > m3_), 1, np.where((m1_ < m2_) & (m2_ < m3_), -1, 0)).astype(np.int64)
                base[:int(40 * k) + 2] = 0
                for sess in ("s0315", "all"):
                    flat = ~((mn >= 180) & (mn < 900)) if sess == "s0315" else np.zeros(len(c), np.bool_)
                    sig = np.where(flat, 0, base).astype(np.int64)
                    for s in (1.0, 2.0, 3.0):
                        for rr in (1.67, 3.0):
                            ie, sd, rt = sim(o, h, l, c, sig, A * s, A * s * rr, flat, True)
                            ag(sym, "macd", f"{tf}|k{k}|{sess}|sl{s}|rr{rr}", ie, rt, idx, split_t, cf)
                    # flip: позиція лише змінює бік на протилежному сигналі (нейтральний стан тримає)
                    ie, sd, rt = sim(o, h, l, c, sig, A, A, flat, False)
                    ag(sym, "macd", f"{tf}|k{k}|{sess}|flip", ie, rt, idx, split_t, cf)
    elif what == "cci":
        for tf in ("15min", "30min", "1h", "2h", "4h", "1D"):
            idx, o, h, l, c, v = B(tf)
            A = M.rma(tr_(h, l, c), 66)
            flat = np.zeros(len(c), np.bool_)
            for ln in (8, 11, 14, 20, 30):
                uc, dc = cci(h, ln), cci(l, ln)
                for lv in (100, 150, 200):
                    lg = (dc > -lv) & (np.r_[np.nan, dc[:-1]] <= -lv)
                    sh = (uc < lv) & (np.r_[np.nan, uc[:-1]] >= lv)
                    sig = np.where(lg, 1, np.where(sh, -1, 0)).astype(np.int64)
                    sig[:70] = 0
                    for ks, kt in ((3, 6), (1, 2), (2, 4), (1.5, 4.5)):
                        ie, sd, rt = sim(o, h, l, c, sig, A * ks, A * kt, flat, True)
                        ag(sym, "cci", f"{tf}|L{ln}|lv{lv}|{ks}_{kt}", ie, rt, idx, split_t, cf)
    else:
        for tf in ("1D", "12h"):
            idx, o, h, l, c, v = B(tf)
            bh = (c[-1] / c[30] - 1) * 100
            print("BH", json.dumps({"sym": sym, "tf": tf, "from": str(idx[30])[:10], "to": str(idx[-1])[:10], "bh": round(float(bh), 1),
                                    "yr": {str(y): round(float((g.iloc[-1] / g.iloc[0] - 1) * 100), 1)
                                           for y, g in pd.Series(c[30:], index=idx[30:]).groupby(idx[30:].year)}}), flush=True)
            atr = sma(tr_(h, l, c), 14)
            for var, cond in (("mfi", mfi(h, l, c, np.where(v > 0, v, 1.0), 14) >= 50), ("rsi", rsi(c, 14) >= 50)):
                upT, dnT = l - atr, h + atr
                at = np.zeros(len(c))
                for i in range(1, len(c)):
                    pv = at[i - 1]
                    if not np.isfinite(atr[i]):
                        at[i] = pv; continue
                    at[i] = (pv if upT[i] < pv else upT[i]) if cond[i] else (pv if dnT[i] > pv else dnT[i])
                a2 = np.r_[np.nan, np.nan, at[:-2]]; a2p = np.r_[np.nan, a2[:-1]]; atp = np.r_[np.nan, at[:-1]]
                buy = (at > a2) & (atp <= a2p); sell = (at < a2) & (atp >= a2p)
                sig = np.where(buy, 1, np.where(sell, -1, 0)).astype(np.int64); sig[:30] = 0
                ie, sd, rt = sim(o, h, l, c, sig, atr, atr, np.zeros(len(c), np.bool_), False)
                # вихід = вхід наступної угоди (або кінець)
                for j, (a, s, r) in enumerate(zip(ie, sd, rt)):
                    x = ie[j + 1] if j + 1 < len(ie) else len(c) - 1
                    risk = abs(o[a] - at[a - 1]) / o[a]   # відстань від входу до лінії AlphaTrend на свічці сигналу
                    print("TD", json.dumps({"sym": sym, "tf": tf, "var": var, "t": str(idx[a])[:10], "x": str(idx[x])[:10], "s": int(s),
                                            "ret": round(float(r - cf), 5), "risk": round(float(risk), 5),
                                            "te": int(idx[a] >= split_t)}, separators=(",", ":")))
