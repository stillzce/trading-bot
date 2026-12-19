"""20.12: Octopus Nest — розширена перевірка. Режим octo2:SYM.
Базові правила як у pine3 (EMA200 зі старшого ТФ, перетин PSAR, перетин 0 осцилятором Squeeze, стоп = мін. 20 свічок − 0,5 ATR).
Перебір:
  filt — none / wd: тренд тижня й дня (тижневий WaveTrend у бік угоди > 30 і денний Supertrend у бік угоди);
  w    — 0 / 3 / 5: обидва перетини (PSAR і Squeeze) мають статися в межах w свічок (0 = на одній свічці, як в оригіналі);
  ps   — PSAR (0,02/0,02/0,2), (0,01/0,01/0,1), (0,03/0,03/0,3);
  sq   — довжина Squeeze 12 / 20 / 30;
  rr   — тейк 2R / 3R. Вихід по закриттю (як у Pine). Результат у R після витрат. Одна угода одночасно.
ТФ: 15 хв, 1 год, 4 год. Друк TD (кожна угода) і AG (підсумок варіанту).
"""
import json

import numpy as np
import pandas as pd

from mtfst6 import tfd_bars
from pine3 import ACOST, atr, ema, exit_close, linreg_end, psar_nb
from wtx import load_any

ACOST.update({"DEUIDXEUR": 1.5, "AUDUSD": 0.00012, "NZDUSD": 0.00015, "USDCAD": 0.00015})
HTF = {"15min": "1h", "1h": "4h", "4h": "1D"}


def last_true(mask):
    idx = np.where(mask, np.arange(len(mask)), -10 ** 9)
    return np.maximum.accumulate(idx)


def run(arg):
    sym = arg.split(":")[0]
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    pct = sym.endswith("USDT")
    base = m1[["open", "high", "low", "close"]].astype(np.float64)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    split_t = m1.index[int(len(m1) * 0.7)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], "split", split_t, flush=True)
    dd = base.resample("1D").agg(agg).dropna()
    ww = base.resample("W-SUN", label="left", closed="left").agg(agg).dropna()
    for tf, mins in (("15min", 15), ("1h", 60), ("4h", 240)):
        b = base.resample(tf).agg(agg).dropna()
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        idx = b.index
        n = len(c)
        cost = np.full(n, 0.0012) if pct else ACOST[sym] / c
        A = atr(h, l, c, 14)
        hb = b.resample(HTF[tf]).agg(agg).dropna()
        he = pd.Series(ema(hb.close.to_numpy(), 200), index=hb.index).shift(1).reindex(idx, method="ffill").to_numpy()
        close_t = idx + pd.Timedelta(minutes=mins) - pd.Timedelta(minutes=1)
        Dd, Wd = tfd_bars(dd, close_t, 1440), tfd_bars(ww, close_t, 10080)
        pdp, pwp = np.clip(Dd["ptr"], 0, None), np.clip(Wd["ptr"], 0, None)
        trend = np.where((Dd["st"][pdp] == 1) & (Wd["wt"][pwp] > 30), 1,
                         np.where((Dd["st"][pdp] == -1) & (Wd["wt"][pwp] < -30), -1, 0))
        trend[(Dd["ptr"] < 30) | (Wd["ptr"] < 30)] = 0
        lo20 = pd.Series(l).rolling(20).min().to_numpy()
        hi20 = pd.Series(h).rolling(20).max().to_numpy()
        for psn, (p0, p1, p2) in (("ps02", (0.02, 0.02, 0.2)), ("ps01", (0.01, 0.01, 0.1)), ("ps03", (0.03, 0.03, 0.3))):
            ps = psar_nb(h, l, p0, p1, p2)
            cu_ps = (c > ps) & np.r_[False, c[:-1] <= ps[:-1]]
            cd_ps = (c < ps) & np.r_[False, c[:-1] >= ps[:-1]]
            Lps_u, Lps_d = last_true(cu_ps), last_true(cd_ps)
            for sq in (12, 20, 30):
                mid = ((pd.Series(h).rolling(sq).max() + pd.Series(l).rolling(sq).min()) / 2 + pd.Series(c).rolling(sq).mean()) / 2
                osc = linreg_end(c - mid.to_numpy(), sq)
                cu_os = (osc > 0) & np.r_[False, osc[:-1] <= 0]
                cd_os = (osc < 0) & np.r_[False, osc[:-1] >= 0]
                Los_u, Los_d = last_true(cu_os), last_true(cd_os)
                ar = np.arange(n)
                for w in (0, 3, 5):
                    lg = (c > he) & (cu_ps | cu_os) & (ar - Lps_u <= w) & (ar - Los_u <= w) & (c > ps) & (osc > 0)
                    sh = (c < he) & (cd_ps | cd_os) & (ar - Lps_d <= w) & (ar - Los_d <= w) & (c < ps) & (osc < 0)
                    for filt in ("none", "wd"):
                        L_, S_ = lg.copy(), sh.copy()
                        if filt == "wd":
                            L_ &= trend == 1
                            S_ &= trend == -1
                        ent = np.flatnonzero(L_ | S_)
                        ent = ent[(ent > 220) & (ent < n - 2)]
                        if len(ent) < 5:
                            continue
                        sd = np.where(L_[ent], 1, -1).astype(np.int64)
                        stp = np.where(sd == 1, lo20[ent] - 0.5 * A[ent], hi20[ent] + 0.5 * A[ent])
                        risk = sd * (c[ent] - stp)
                        ok = risk > 0
                        ent, sd, stp, risk = ent[ok], sd[ok], stp[ok], risk[ok]
                        for rr in (2.0, 3.0):
                            tp = c[ent] + sd * rr * risk
                            xi, xp = exit_close(c, ent, sd, stp, tp, 2000)
                            keep, last_x = [], -1
                            for t_, (ei, xx) in enumerate(zip(ent, xi)):
                                if ei > last_x:
                                    keep.append(t_)
                                    last_x = xx
                            keep = np.array(keep, dtype=np.int64)
                            if len(keep) < 5:
                                continue
                            e_, s_, x_, r_, xi_ = ent[keep], sd[keep], xp[keep], risk[keep], xi[keep]
                            R = s_ * (x_ - c[e_]) / r_ - cost[e_] * c[e_] / r_
                            cfg = f"{tf}|{filt}|w{w}|{psn}|sq{sq}|rr{rr:g}"
                            te = np.asarray(idx[e_] >= split_t)
                            wn, ls = R[R > 0].sum(), -R[R <= 0].sum()
                            print("AG", json.dumps({"sym": sym, "cfg": cfg, "n": int(len(R)), "avg": round(float(R.mean()), 3),
                                                    "PF": round(float(wn / ls), 2) if ls > 0 else None,
                                                    "tr": round(float(R[~te].mean()), 3) if (~te).any() else None,
                                                    "te": round(float(R[te].mean()), 3) if te.any() else None,
                                                    "ntr": int((~te).sum()), "nte": int(te.sum())}, separators=(",", ":")), flush=True)
                            if tf != "15min":
                                for a, s, r, xx in zip(e_, s_, R, xi_):
                                    print("TD", json.dumps({"c": cfg, "t": str(idx[a])[:16], "x": str(idx[xx])[:16],
                                                            "s": int(s), "R": round(float(r), 3)}, separators=(",", ":")))
