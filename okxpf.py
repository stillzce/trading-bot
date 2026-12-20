"""20.12: угоди для портфеля OKX-демо. Режим okxpf:SYM (бек-тест на довгих даних тих самих ринків:
Binance для крипти, Dukascopy для золота, срібла, нафти, S&P (SPY), NASDAQ (QQQ)).
  alpha — AlphaTrend D1 (MFI), R = дохід / відстань до лінії AlphaTrend на вході;
  octo  — Octopus Nest H4: EMA200 зі старшого ТФ, PSAR (0,02/0,02/0,2) і Squeeze(20) у межах 5 свічок, стоп = мін. 20 − 0,5 ATR, тейк 3R.
Режим okxpf:spec — параметри контрактів OKX (ctVal, minSz, lotSz, tickSz) для списку інструментів.
Друк TD {strat, sym, t, x, s, R}.
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M
from mtfst6 import tfd_bars  # noqa: F401
from pine3 import atr, ema, exit_close, linreg_end, psar_nb
from pine4 import mfi, sma
from pine5 import sim, tr_

OKX = {"BTCUSDT": "BTC-USDT-SWAP", "ETHUSDT": "ETH-USDT-SWAP", "SOLUSDT": "SOL-USDT-SWAP", "XRPUSDT": "XRP-USDT-SWAP",
       "DOGEUSDT": "DOGE-USDT-SWAP", "BNBUSDT": "BNB-USDT-SWAP", "XAUUSD": "XAU-USDT-SWAP", "XAGUSD": "XAG-USDT-SWAP",
       "LIGHTCMDUSD": "CL-USDT-SWAP", "USATECHIDXUSD": "QQQ-USDT-SWAP", "USA500IDXUSD": "SPY-USDT-SWAP"}


def spec():
    import requests
    for demo in (False, True):
        h = {"x-simulated-trading": "1"} if demo else {}
        d = requests.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}, headers=h, timeout=30).json()["data"]
        tk = {x["instId"]: x for x in requests.get("https://www.okx.com/api/v5/market/tickers", params={"instType": "SWAP"}, timeout=30).json()["data"]}
        for i in d:
            if i["instId"] in OKX.values() or i["instId"].split("-")[0] in ("ADA", "LINK", "AVAX", "LTC", "DOT", "TRX", "BCH", "ETC", "XLM", "ATOM",
                                                                            "NEAR", "FIL", "AAVE", "SUI", "ARB", "OP", "INJ", "HBAR", "ALGO"):
                if not i["instId"].endswith("-USDT-SWAP"):
                    continue
                last = float(tk.get(i["instId"], {}).get("last") or 0)
                print("SP", json.dumps({"demo": demo, "inst": i["instId"], "ctVal": i["ctVal"], "ctValCcy": i["ctValCcy"], "minSz": i["minSz"],
                                        "lotSz": i["lotSz"], "tickSz": i["tickSz"], "lever": i.get("lever"), "last": last,
                                        "min_notional_usd": round(float(i["ctVal"]) * float(i["minSz"]) * last, 4)}))


def run(arg):
    sym = arg.split(":")[0]
    if sym == "spec":
        return spec()
    from wtx import load_any
    import mtfx
    for k_, v_ in {"DEUIDXEUR": 1e-3, "XAGUSD": 1e-3, "LIGHTCMDUSD": 1e-3}.items():
        mtfx.POINT.setdefault(k_, v_)
    for k_, v_ in {"XAGUSD": 0.03, "LIGHTCMDUSD": 0.04}.items():
        M.COST.setdefault(k_, v_)
    m1, _ = load_any(sym)
    base = m1[["open", "high", "low", "close", "volume"]].astype(np.float64)
    pct = sym.endswith("USDT")
    print("DATA", sym, len(base), base.index[0], base.index[-1], flush=True)
    strategies(base, sym, None if not pct else 0.0012)


def strategies(base, sym, cf_frac=None):
    """cf_frac — витрати на коло в частках ціни (None — спред Dukascopy з M.COST)."""
    pct = cf_frac is not None
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    # AlphaTrend D1
    b = base.resample("1D").agg(agg).dropna()
    idx = b.index; o, h, l, c, v = (b[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    cf = cf_frac if pct else M.COST[sym] / c[-1]
    at_ = sma(tr_(h, l, c), 14)
    cond = mfi(h, l, c, np.where(v > 0, v, 1.0), 14) >= 50
    upT, dnT = l - at_, h + at_
    at = np.zeros(len(c))
    for i in range(1, len(c)):
        pv = at[i - 1]
        if not np.isfinite(at_[i]):
            at[i] = pv; continue
        at[i] = (pv if upT[i] < pv else upT[i]) if cond[i] else (pv if dnT[i] > pv else dnT[i])
    a2 = np.r_[np.nan, np.nan, at[:-2]]; a2p = np.r_[np.nan, a2[:-1]]; atp = np.r_[np.nan, at[:-1]]
    sig = np.where((at > a2) & (atp <= a2p), 1, np.where((at < a2) & (atp >= a2p), -1, 0)).astype(np.int64); sig[:30] = 0
    ie, sd, rt = sim(o, h, l, c, sig, at_, at_, np.zeros(len(c), np.bool_), False)
    for j, (a, s, r) in enumerate(zip(ie, sd, rt)):
        x = ie[j + 1] if j + 1 < len(ie) else len(c) - 1
        risk = abs(o[a] - at[a - 1]) / o[a]
        if risk <= 0:
            continue
        print("TD", json.dumps({"st": "alpha", "sym": sym, "t": str(idx[a])[:10], "x": str(idx[x])[:10], "s": int(s),
                                "R": round(float((r - cf) / risk), 3)}, separators=(",", ":")))
    # Octopus H4 (w5)
    b = base.resample("4h").agg(agg).dropna()
    idx = b.index; o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(c)
    cost = np.full(n, cf_frac) if pct else M.COST[sym] / c
    A = atr(h, l, c, 14)
    hb = b.resample("1D").agg(agg).dropna()
    he = pd.Series(ema(hb.close.to_numpy(), 200), index=hb.index).shift(1).reindex(idx, method="ffill").to_numpy()
    ps = psar_nb(h, l, 0.02, 0.02, 0.2)
    mid = ((pd.Series(h).rolling(20).max() + pd.Series(l).rolling(20).min()) / 2 + pd.Series(c).rolling(20).mean()) / 2
    osc = linreg_end(c - mid.to_numpy(), 20)
    lt = lambda m: np.maximum.accumulate(np.where(m, np.arange(n), -10 ** 9))
    cu_ps = (c > ps) & np.r_[False, c[:-1] <= ps[:-1]]; cd_ps = (c < ps) & np.r_[False, c[:-1] >= ps[:-1]]
    cu_os = (osc > 0) & np.r_[False, osc[:-1] <= 0]; cd_os = (osc < 0) & np.r_[False, osc[:-1] >= 0]
    ar = np.arange(n)
    lg = (c > he) & (cu_ps | cu_os) & (ar - lt(cu_ps) <= 5) & (ar - lt(cu_os) <= 5) & (c > ps) & (osc > 0)
    sh = (c < he) & (cd_ps | cd_os) & (ar - lt(cd_ps) <= 5) & (ar - lt(cd_os) <= 5) & (c < ps) & (osc < 0)
    ent = np.flatnonzero(lg | sh); ent = ent[(ent > 220) & (ent < n - 2)]
    if len(ent):
        sd = np.where(lg[ent], 1, -1).astype(np.int64)
        lo20 = pd.Series(l).rolling(20).min().to_numpy(); hi20 = pd.Series(h).rolling(20).max().to_numpy()
        stp = np.where(sd == 1, lo20[ent] - 0.5 * A[ent], hi20[ent] + 0.5 * A[ent])
        risk = sd * (c[ent] - stp); ok = risk > 0
        ent, sd, stp, risk = ent[ok], sd[ok], stp[ok], risk[ok]
        xi, xp = exit_close(c, ent, sd, stp, c[ent] + sd * 3 * risk, 2000)
        last_x = -1
        for ei, s, r_, x_, xx in zip(ent, sd, risk, xp, xi):
            if ei <= last_x:
                continue
            last_x = xx
            R = s * (x_ - c[ei]) / r_ - cost[ei] * c[ei] / r_
            print("TD", json.dumps({"st": "octo", "sym": sym, "t": str(idx[ei])[:16], "x": str(idx[xx])[:16], "s": int(s),
                                    "R": round(float(R), 3)}, separators=(",", ":")))
