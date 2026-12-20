"""20.12 (3): три Pine-стратегії від Богдана. Режим pine4:SYM.
1) cci  — «4H CCI Strategy 1.5»: CCI(high,11) і CCI(low,11). Лонг: CCI(low) перетнув −100 знизу вгору; шорт: CCI(high)
   перетнув +100 згори вниз. Стоп 3×ATR(66), тейк 6×ATR(66) (так виходить із tp/sl у тіках для 5-знакових валют).
   Протилежний сигнал розвертає позицію. ТФ 4h (оригінал) + 1h, 1D.
2) macd — «5 Min MACD Triple Convergence»: MACD = EMA(fast) − SMA(slow) для (3,9), (6,18), (12,36).
   Лонг, коли m1 > m2 > m3, шорт — навпаки; лише в сесії 03:00–15:00 (за Нью-Йорком), поза сесією все закрити.
   Стоп 150 тіків / тейк 250 тіків = 15/25 пунктів на EURUSD → для всіх ринків у тих самих частках ціни (0,136% / 0,227%).
   Після стопу/тейку — повторний вхід, якщо умова ще діє. ТФ 5m (оригінал) + 15m.
3) alpha — «AlphaTrend» (KivancOzbilgic): ATR = SMA(TR,14), умова MFI(hlc3,14) ≥ 50 (обсяг) або RSI(14) ≥ 50 (без обсягу),
   лінія AlphaTrend; купівля — AT перетнув AT[2] угору, продаж — униз. Завжди в ринку, розворот на сигналі. ТФ 1h, 4h, 1D.
Входи — на відкритті наступної свічки (як у Pine за замовчуванням). Стоп/тейк — усередині свічки, стоп першим.
Результат кожної угоди — у % від ціни входу після витрат; друк AG (n, win, avg%, PF, сума%, половини, роки).
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M


def cost_frac(sym, px):
    return 0.0012 if sym.endswith("USDT") else M.COST[sym] / px


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def cci(src, n):
    s = pd.Series(src)
    ma = s.rolling(n).mean()
    md = s.rolling(n).apply(lambda w: np.mean(np.abs(w - w.mean())), raw=True)
    return ((s - ma) / (0.015 * md)).to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = M.rma(np.maximum(d, 0), n), M.rma(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + up / np.where(dn > 0, dn, 1e-12))


def mfi(h, l, c, v, n):
    tp = (h + l + c) / 3
    mf = tp * v
    d = np.diff(tp, prepend=tp[0])
    pos = pd.Series(np.where(d > 0, mf, 0.0)).rolling(n).sum().to_numpy()
    neg = pd.Series(np.where(d < 0, mf, 0.0)).rolling(n).sum().to_numpy()
    return 100 - 100 / (1 + pos / np.where(neg > 0, neg, 1e-12))


def simulate(o, h, l, c, sig, sl=None, tp=None, flat=None, reenter=False):
    """sig[i] = +1/−1 — сигнал на закритті i → вхід на відкритті i+1. sl/tp — відстані в ціні (масиви на свічку сигналу).
    flat[i] = True → закрити по закриттю i (кінець сесії) і не входити. Повертає список (i_entry, side, ret_frac)."""
    n = len(c)
    trades = []
    pos, e, s_, t_, ie = 0, 0.0, 0.0, 0.0, 0
    for i in range(n - 1):
        # вихід усередині свічки i (якщо позиція відкрита до цієї свічки)
        if pos != 0 and i > ie:
            if sl is not None:
                if (l[i] <= s_) if pos == 1 else (h[i] >= s_):
                    px = min(o[i], s_) if pos == 1 else max(o[i], s_)
                    trades.append((ie, pos, (px - e) / e * pos)); pos = 0
                elif (h[i] >= t_) if pos == 1 else (l[i] <= t_):
                    px = max(o[i], t_) if pos == 1 else min(o[i], t_)
                    trades.append((ie, pos, (px - e) / e * pos)); pos = 0
        if pos != 0 and flat is not None and flat[i]:
            trades.append((ie, pos, (c[i] - e) / e * pos)); pos = 0
        if flat is not None and flat[i]:
            continue
        sg = sig[i]
        if sg == 0 or sg == pos:
            continue
        if not reenter and sg != 0 and pos == 0 and sl is None:
            pass
        # розворот/вхід на відкритті i+1
        if pos != 0:
            trades.append((ie, pos, (o[i + 1] - e) / e * pos))
        pos, e, ie = sg, o[i + 1], i + 1
        if sl is not None:
            s_ = e - pos * sl[i]; t_ = e + pos * tp[i]
            # стоп/тейк уже на свічці входу
            if (l[i + 1] <= s_) if pos == 1 else (h[i + 1] >= s_):
                trades.append((ie, pos, (s_ - e) / e * pos)); pos = 0
            elif (h[i + 1] >= t_) if pos == 1 else (l[i + 1] <= t_):
                trades.append((ie, pos, (t_ - e) / e * pos)); pos = 0
    if pos != 0:
        trades.append((ie, pos, (c[-1] - e) / e * pos))
    return trades


def report(sym, strat, tf, var, trades, idx, split_t, cf):
    if len(trades) < 10:
        return
    ie = np.array([t[0] for t in trades]); r = np.array([t[2] for t in trades]) * 100 - cf * 100
    te = np.asarray(idx[ie] >= split_t); yr = idx[ie].year.to_numpy()
    w, ls = r[r > 0].sum(), -r[r <= 0].sum()
    eq = np.cumsum(r)
    print("AG", json.dumps({"sym": sym, "strat": strat, "tf": tf, "var": var, "n": int(len(r)), "win": round(float((r > 0).mean()), 3),
                            "avg": round(float(r.mean()), 4), "PF": round(float(w / ls), 3) if ls > 0 else None,
                            "sum": round(float(r.sum()), 1), "dd": round(float((eq - np.maximum.accumulate(eq)).min()), 1),
                            "tr": round(float(r[~te].mean()), 4), "te": round(float(r[te].mean()), 4),
                            "yr": {str(y): round(float(r[yr == y].sum()), 1) for y in np.unique(yr)}},
                           separators=(",", ":")), flush=True)


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    split_t = m1.index[int(len(m1) * 0.7)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, flush=True)
    cf = cost_frac(sym, m1.close.iloc[-1])
    bars = {}

    def B(tf):
        if tf not in bars:
            b = m1.resample(tf).agg(agg).dropna()
            bars[tf] = (b.index,) + tuple(b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
        return bars[tf]

    # 1) CCI
    for tf in ("1h", "4h", "1D"):
        idx, o, h, l, c, v = B(tf)
        uc, dc = cci(h, 11), cci(l, 11)
        pc = np.r_[c[0], c[:-1]]
        A = sma(np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))), 66)   # ATR у Pine v2 — RMA; різниця мала
        A = M.rma(np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))), 66)
        lg = (dc > -100) & (np.r_[np.nan, dc[:-1]] <= -100)
        sh = (uc < 100) & (np.r_[np.nan, uc[:-1]] >= 100)
        sig = np.where(lg, 1, np.where(sh, -1, 0))
        sig[:70] = 0
        for var, (ks, kt) in (("orig_3_6", (3, 6)), ("1_2", (1, 2)), ("2_4", (2, 4))):
            report(sym, "cci", tf, var, simulate(o, h, l, c, sig, sl=A * ks, tp=A * kt), idx, split_t, cf)
        report(sym, "cci", tf, "no_sltp", simulate(o, h, l, c, sig), idx, split_t, cf)
    # 2) MACD triple
    for tf in ("5min", "15min"):
        idx, o, h, l, c, v = B(tf)
        ny = idx.tz_convert("America/New_York")
        mn = (ny.hour * 60 + ny.minute).to_numpy()
        sess = (mn >= 180) & (mn < 900)
        m1_ = M.ema(c, 3) - sma(c, 9); m2_ = M.ema(c, 6) - sma(c, 18); m3_ = M.ema(c, 12) - sma(c, 36)
        sig = np.where((m1_ > m2_) & (m2_ > m3_), 1, np.where((m1_ < m2_) & (m2_ < m3_), -1, 0))
        sig[~sess] = 0; sig[:40] = 0
        flat = ~sess
        for var, (fs, ft) in (("orig_15_25pips", (0.0015 / 1.1, 0.0025 / 1.1)), ("x2", (0.003 / 1.1, 0.005 / 1.1))):
            report(sym, "macd", tf, var, simulate(o, h, l, c, sig, sl=c * fs, tp=c * ft, flat=flat, reenter=True), idx, split_t, cf)
    # 3) AlphaTrend
    for tf in ("1h", "4h", "1D"):
        idx, o, h, l, c, v = B(tf)
        pc = np.r_[c[0], c[:-1]]
        atr = sma(np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))), 14)
        for var, cond in (("mfi", mfi(h, l, c, np.where(v > 0, v, 1.0), 14) >= 50), ("rsi", rsi(c, 14) >= 50)):
            upT, dnT = l - atr, h + atr
            at = np.zeros(len(c))
            for i in range(1, len(c)):
                p = at[i - 1]
                if not np.isfinite(atr[i]):
                    at[i] = p; continue
                at[i] = (p if upT[i] < p else upT[i]) if cond[i] else (p if dnT[i] > p else dnT[i])
            a2 = np.r_[np.nan, np.nan, at[:-2]]
            a2p = np.r_[np.nan, a2[:-1]]; atp = np.r_[np.nan, at[:-1]]
            buy = (at > a2) & (atp <= a2p); sell = (at < a2) & (atp >= a2p)
            sig = np.where(buy, 1, np.where(sell, -1, 0)); sig[:30] = 0
            report(sym, "alpha", tf, var, simulate(o, h, l, c, sig), idx, split_t, cf)
