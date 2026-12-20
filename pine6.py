"""20.12 (5): три Pine-стратегії від Богдана, перебір налаштувань на ТФ M1–D1. Режим pine6:SYM (можна SYM@2016-01-01).
1) alma  — «ALMA Cross» (Sarahann999): ALMA(fast) перетинає ALMA(slow) (offset 0,85, sigma 6), фільтр обсягу
           osc = 100·(EMA5(vol) − EMA10(vol)) / EMA10(vol) > 0. Оригінал: вхід лише без позиції, тейк 2% / стоп 2,5%.
           Перебір: fast ∈ {20, 40, 60, 100, 150}, slow = fast × {2, 3}, фільтр обсягу так/ні;
           виходи: «orig» (2% / 2,5%), «flip» (завжди в ринку, розворот на протилежному перетині),
           ATR(14): стоп × тейк ∈ {1×2, 2×4, 2×6, 3×3} (вхід лише без позиції, як в оригіналі).
2) btfd  — «Buy The Dip»: thedip = low − ATR(20)·dipness, SMA(thedip, smoothing); лонг, коли low перетинає SMA згори вниз;
           вихід через N свічок (без стопу). Перебір: dipness ∈ {1; 1,5; 2; 2,5; 3}, smoothing ∈ {1, 5, 10, 20},
           N ∈ {5, 10, 20, 50}; плюс дзеркальний шорт («sell the rip»: high + ATR·k, high перетинає вгору).
3) cheat — «Cheat Codes Example»: лонг — SMA21 перетинає SMA100 вгору і ціна нижче SMA200; шорт — ціна вище SMA200
           і RSI(14) перетинає рівень 55 вниз. Виходів немає: протилежний сигнал розвертає позицію.
           Перебір: довжини × k ∈ {0,5; 1; 2}, рівень RSI ∈ {45, 50, 55, 60, 65};
           виходи: «flip» (оригінал) і ATR(14) стоп × тейк ∈ {1×2, 2×4, 2×6} (+ розворот на протилежному сигналі).
ТФ: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 1D. Вхід — на відкритті наступної свічки, стоп/тейк усередині свічки, стоп першим.
Результат угоди — % від ціни входу після витрат (крипта 0,12% за коло — комісії OKX; решта — спред Dukascopy).
AG: n, win, avg%, PF, sum%, dd%, перша 70% / остання 30% історії (tr/te), лонги/шорти окремо, суми по роках.
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import mtfst2 as M
from pine4 import cost_frac, rsi

TFS = ("1min", "3min", "5min", "15min", "30min", "1h", "2h", "4h", "1D")


@njit(cache=True)
def sim(o, h, l, c, sig, sl, tp, use_sl, rev, hold):
    """sig[i] ∈ {−1, 0, 1} на закритті i → вхід на відкритті i+1.
    rev — протилежний сигнал розвертає позицію (інакше сигнали в позиції ігноруються).
    hold > 0 — вихід на відкритті свічки вхід + hold. Повертає (i_entry, side, ret_frac)."""
    n = len(c)
    ie_ = np.empty(n, np.int64); sd_ = np.empty(n, np.int64); rt_ = np.empty(n)
    m = 0
    pos = 0; e = 0.0; s_ = 0.0; t_ = 0.0; ie = 0
    for i in range(n - 1):
        if pos != 0 and hold > 0 and i == ie + hold:
            ie_[m] = ie; sd_[m] = pos; rt_[m] = (o[i] - e) / e * pos; m += 1; pos = 0
        if pos != 0 and i > ie and use_sl:
            if (pos == 1 and l[i] <= s_) or (pos == -1 and h[i] >= s_):
                px = min(o[i], s_) if pos == 1 else max(o[i], s_)
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (px - e) / e * pos; m += 1; pos = 0
            elif (pos == 1 and h[i] >= t_) or (pos == -1 and l[i] <= t_):
                px = max(o[i], t_) if pos == 1 else min(o[i], t_)
                ie_[m] = ie; sd_[m] = pos; rt_[m] = (px - e) / e * pos; m += 1; pos = 0
        sg = sig[i]
        if sg == 0 or sg == pos:
            continue
        if pos != 0:
            if not rev:
                continue
            ie_[m] = ie; sd_[m] = pos; rt_[m] = (o[i + 1] - e) / e * pos; m += 1
        if use_sl and not (sl[i] > 0):
            pos = 0
            continue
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


def ag(sym, strat, cfg, res, idx, split_t, cf):
    ie, sd, rt = res
    if len(rt) < 15:
        return
    r = rt * 100 - cf * 100
    te = np.asarray(idx[ie] >= split_t); yr = idx[ie].year.to_numpy()
    w, ls = r[r > 0].sum(), -r[r <= 0].sum()
    eq = np.cumsum(r)
    L, S = sd == 1, sd == -1
    print("AG", json.dumps({"sym": sym, "s": strat, "cfg": cfg, "n": int(len(r)), "win": round(float((r > 0).mean()), 3),
                            "avg": round(float(r.mean()), 4), "PF": round(float(w / ls), 3) if ls > 0 else None,
                            "sum": round(float(r.sum()), 1), "dd": round(float((eq - np.maximum.accumulate(eq)).min()), 1),
                            "tr": round(float(r[~te].mean()), 4) if (~te).any() else None,
                            "te": round(float(r[te].mean()), 4) if te.any() else None,
                            "ntr": int((~te).sum()), "nte": int(te.sum()),
                            "nL": int(L.sum()), "sL": round(float(r[L].sum()), 1), "nS": int(S.sum()), "sS": round(float(r[S].sum()), 1),
                            "yr": {str(y): round(float(r[yr == y].sum()), 1) for y in np.unique(yr)}},
                           separators=(",", ":")), flush=True)


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def alma(x, n, off=0.85, sig=6.0):
    m = off * (n - 1); s = n / sig
    j = np.arange(n)                     # j — скільки свічок тому
    w = np.exp(-((n - 1 - j) - m) ** 2 / (2 * s * s)); w /= w.sum()
    out = np.convolve(x, w)[:len(x)]
    out[:n - 1] = np.nan
    return out


def xover(a, b):
    ap, bp = np.r_[np.nan, a[:-1]], np.r_[np.nan, b[:-1]]
    return (a > b) & (ap <= bp)


def xunder(a, b):
    ap, bp = np.r_[np.nan, a[:-1]], np.r_[np.nan, b[:-1]]
    return (a < b) & (ap >= bp)


def tr_(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def run(arg):
    sym = arg.split(":")[0]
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
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, "cost%", round(cf * 100, 4), flush=True)
    E = np.zeros(1)

    for tf in TFS:
        b = m1.resample(tf).agg(agg).dropna() if tf != "1min" else m1
        idx = b.index
        o, h, l, c, v = (b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
        n = len(c)
        A14 = M.rma(tr_(h, l, c), 14)
        print("TF", tf, n, flush=True)

        # ---------- 1) ALMA Cross ----------
        ve5, ve10 = M.ema(v, 5), M.ema(v, 10)
        osc_ok = (100 * (ve5 - ve10) / np.where(ve10 > 0, ve10, np.nan)) > 0
        cache = {}
        for fast in (20, 40, 60, 100, 150):
            for mult in (2, 3):
                slow = fast * mult
                if slow * 3 > n:
                    continue
                for L_ in (fast, slow):
                    if L_ not in cache:
                        cache[L_] = alma(c, L_)
                a1, a2 = cache[fast], cache[slow]
                buy, sell = xover(a1, a2), xunder(a1, a2)
                for vf in (1, 0):
                    ok = osc_ok if vf else np.ones(n, np.bool_)
                    sig = np.where(buy & ok, 1, np.where(sell & ok, -1, 0)).astype(np.int64)
                    sig[:slow] = 0
                    base = f"{tf}|{fast}/{slow}|v{vf}"
                    ag(sym, "alma", base + "|orig", sim(o, h, l, c, sig, c * 0.025, c * 0.02, True, False, 0), idx, split_t, cf)
                    ag(sym, "alma", base + "|flip", sim(o, h, l, c, sig, E, E, False, True, 0), idx, split_t, cf)
                    for ks, kt in ((1, 2), (2, 4), (2, 6), (3, 3)):
                        ag(sym, "alma", base + f"|atr{ks}x{kt}",
                           sim(o, h, l, c, sig, A14 * ks, A14 * kt, True, False, 0), idx, split_t, cf)

        # ---------- 2) Buy The Dip (+ дзеркальний шорт) ----------
        A20 = M.rma(tr_(h, l, c), 20)
        for dip in (1.0, 1.5, 2.0, 2.5, 3.0):
            dl, dh = l - A20 * dip, h + A20 * dip
            for sm in (1, 5, 10, 20):
                sl_, sh_ = sma(dl, sm), sma(dh, sm)
                bl, bs = xunder(l, sl_), xover(h, sh_)
                for side, cond, sv in (("long", bl, 1), ("short", bs, -1)):
                    sig = np.where(cond, sv, 0).astype(np.int64)
                    sig[:40] = 0
                    for N in (5, 10, 20, 50):
                        ag(sym, "btfd", f"{tf}|{side}|d{dip}|s{sm}|h{N}", sim(o, h, l, c, sig, E, E, False, False, N),
                           idx, split_t, cf)

        # ---------- 3) Cheat Codes ----------
        r14 = rsi(c, 14)
        for k in (0.5, 1, 2):
            f_, m_, s_ = int(21 * k), int(100 * k), int(200 * k)
            if s_ * 3 > n:
                continue
            sf, sm_, ss = sma(c, f_), sma(c, m_), sma(c, s_)
            lc = xover(sf, sm_) & (ss > c)
            for lv in (45, 50, 55, 60, 65):
                sc = (ss < c) & xunder(r14, np.full(n, float(lv)))
                sig = np.where(lc, 1, np.where(sc, -1, 0)).astype(np.int64)
                sig[:s_] = 0
                base = f"{tf}|k{k}|rsi{lv}"
                ag(sym, "cheat", base + "|flip", sim(o, h, l, c, sig, E, E, False, True, 0), idx, split_t, cf)
                for ks, kt in ((1, 2), (2, 4), (2, 6)):
                    ag(sym, "cheat", base + f"|atr{ks}x{kt}", sim(o, h, l, c, sig, A14 * ks, A14 * kt, True, True, 0),
                       idx, split_t, cf)
