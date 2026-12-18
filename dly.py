"""Денні ідеї (запит 18.12). Режим dly. Денні дані Yahoo з 2000 року. Друкує DL {...}.
  volspike — сплеск волатильності: волатильність 5 днів > k × волатильність 60 днів і ціна нижче SMA20 → купити, тримати 5 / 10 днів.
  tsmom    — тренд 12 місяців: щомісяця по кожному ринку позиція = знак доходу за 12 міс (лонг/шорт) або лише лонг, розмір — під
             однакову волатильність (10% річних); портфель із 10+ ринків. Порівняння з «купив і тримай» S&P.
  opex     — тиждень експірації опціонів (з понеділка до 3-ї п'ятниці місяця) проти інших тижнів; і тиждень після.
  btcwk    — біткоїн: дохід субот і неділь проти буднів; «тримати лише на вихідних».
"""
import json

import numpy as np
import pandas as pd

from tom import SPLIT, stats

TS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "SLV", "USO", "DBC", "UUP", "EURUSD=X", "JPY=X", "BTC-USD"]


def load(t, cols=("Close",)):
    import yfinance as yf
    df = yf.download(t, start="2000-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[list(cols)].dropna()


def eqs(ret, per=252):
    ret = ret.dropna()
    if len(ret) < 50:
        return {}
    eq = (1 + ret).cumprod()
    yrs = len(ret) / per
    tr, te = ret[ret.index < SPLIT], ret[ret.index >= SPLIT]
    f = lambda r: round(float(((1 + r).prod() ** (per / max(1, len(r))) - 1) * 100), 2) if len(r) > 20 else None
    return dict(cagr=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 2), dd=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                sharpe=round(float(ret.mean() / ret.std() * np.sqrt(per)), 2), tr=f(tr), te=f(te),
                yrs_pos=int((ret.groupby(ret.index.year).apply(lambda r: (1 + r).prod() - 1) > 0).sum()), yrs=int(ret.index.year.nunique()))


def pr(d):
    print("DL " + json.dumps(d), flush=True)


def run(arg):
    closes = {}
    for t in TS:
        try:
            closes[t] = load(t).Close
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e), flush=True)
    # ---- volspike
    for t in ("SPY", "QQQ", "IWM", "EFA", "GLD", "BTC-USD"):
        if t not in closes:
            continue
        c = closes[t]
        r = c.pct_change()
        v5, v60 = r.rolling(5).std(), r.rolling(60).std()
        sma20 = c.rolling(20).mean()
        for k in (1.5, 2.0, 2.5):
            sig = (v5 > k * v60) & (c < sma20)
            for hold in (5, 10):
                tr = []
                i = 0
                idx = c.index
                cv = c.to_numpy()
                sv = sig.to_numpy()
                while i < len(c) - hold:
                    if sv[i]:
                        tr.append((idx[i], cv[i + hold] / cv[i] - 1))
                        i += hold
                    else:
                        i += 1
                d = pd.DataFrame(tr, columns=["d", "r"])
                if d.empty:
                    continue
                base = r.mean() * hold
                pr(dict(f="volspike", tk=t, v=f"{k}|{hold}", all=stats(d.r), tr=stats(d[d.d < SPLIT].r), te=stats(d[d.d >= SPLIT].r),
                        base=round(float(base * 100), 3)))
    # ---- tsmom
    P = pd.DataFrame(closes).sort_index()
    # дохід і волатильність кожного ринку — по його власних торгових днях (інакше вихідні BTC/FX дають NaN у вікнах)
    R = pd.DataFrame({t: s.pct_change() for t, s in closes.items()}).sort_index()
    vol = pd.DataFrame({t: s.pct_change().rolling(60).std() * np.sqrt(252) for t, s in closes.items()}).sort_index().ffill()
    mret = P.ffill().resample("ME").last()
    sig12 = np.sign(mret.pct_change(12, fill_method=None))
    for mode in ("ls", "long"):
        sg = sig12 if mode == "ls" else sig12.clip(lower=0)
        w = (sg / (vol.resample("ME").last() / 0.10)).shift(0)  # розмір на кінець місяця
        w = w.clip(-2, 2)
        wd = w.reindex(R.index, method="ffill").shift(1)
        wd = wd.where(R.notna())
        n_act = wd.notna().sum(axis=1).replace(0, np.nan)
        port = (wd * R).sum(axis=1) / n_act
        port = port[n_act.notna()]
        pr(dict(f="tsmom", tk="PORT", v=mode, eq=eqs(port), n_assets=int(n_act.max())))
        for t in P.columns:
            pr(dict(f="tsmom", tk=t, v=mode, eq=eqs((wd[t] * R[t]).dropna(), 365 if t in ("BTC-USD",) else 252)))
    pr(dict(f="tsmom", tk="SPY", v="buyhold", eq=eqs(R["SPY"].dropna())))
    # ---- opex
    for t in ("SPY", "QQQ"):
        c = closes[t]
        wk = c.resample("W-FRI").last().pct_change().dropna()
        fr = wk.index
        third = [(d.day >= 15 and d.day <= 21) for d in fr]
        third = pd.Series(third, index=fr)
        after = third.shift(1).fillna(False).astype(bool)
        for nm, m in (("opex_week", third), ("after_opex", after), ("other", ~third & ~after)):
            r = wk[m]
            pr(dict(f="opex", tk=t, v=nm, all=stats(r), tr=stats(r[r.index < SPLIT]), te=stats(r[r.index >= SPLIT])))
    # ---- btc weekend
    if "BTC-USD" in closes:
        r = closes["BTC-USD"].pct_change().dropna()
        for nm, m in (("weekend", r.index.dayofweek >= 5), ("weekday", r.index.dayofweek < 5), ("monday", r.index.dayofweek == 0)):
            x = r[m]
            pr(dict(f="btcwk", tk="BTC-USD", v=nm, all=stats(x), tr=stats(x[x.index < pd.Timestamp("2020-01-01")]),
                    te=stats(x[x.index >= pd.Timestamp("2020-01-01")])))
        pr(dict(f="btcwk", tk="BTC-USD", v="hold_weekend_only", eq=eqs(r.where(r.index.dayofweek >= 5, 0.0), 365)))
        pr(dict(f="btcwk", tk="BTC-USD", v="hold_weekdays_only", eq=eqs(r.where(r.index.dayofweek < 5, 0.0), 365)))
