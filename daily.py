"""Класичні денні стратегії з чіткою логікою (запит 17.12). Денні дані Yahoo з 2000 року, лише лонги, вхід і вихід на закритті.
Режим daily[:тикери через кому]. Друкує DS {...}: тикер, стратегія, угоди до/після 2016, середній %, PF, t, днів у ринку,
і «перевага на день» = середній дохід за день у ринку мінус середній дохід звичайного дня.

  rsi2      — Connors: RSI(2) < 10 і ціна над SMA200 → купити; продати, коли закриття > SMA5 (максимум 10 днів).
  ibs       — закриття біля лоу дня: (C−L)/(H−L) < 0,2 → купити, продати наступного закриття.
  down3     — три червоні закриття поспіль → купити, продати наступного закриття.
  preh      — день перед святом біржі (наступний торговий день не завтра і не понеділок після вихідних) → тримати цей день.
  mon / fri — тримати лише понеділок / лише п'ятницю (контроль «днів тижня»).
"""
import json

import numpy as np
import pandas as pd

from tom import IDX, STK, CTRL, GROUP, SPLIT

DEF = IDX + ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "JNJ", "PG", "WMT", "KO", "V", "AMD", "NFLX"] + ["GLD", "TLT", "BTC-USD"]


def load(t):
    import yfinance as yf
    df = yf.download(t, start="2000-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna()


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def st(r):
    r = np.asarray(r, float)
    if len(r) < 3:
        return dict(n=int(len(r)))
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=int(len(r)), wr=round(float((r > 0).mean()), 3), mean=round(float(r.mean() * 100), 3),
                pf=round(float(w / l), 3) if l > 0 else None, t=round(float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), 2) if r.std() > 0 else None)


def run(arg):
    tick = arg.split(",") if arg else DEF
    for t in tick:
        try:
            df = load(t)
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e)[:100], flush=True)
            continue
        if len(df) < 400:
            continue
        if t != "BTC-USD":
            df = df[df.index.dayofweek < 5]
        c, h, l = df.Close, df.High, df.Low
        ret1 = c.pct_change().shift(-1)  # дохід від сьогоднішнього закриття до завтрашнього
        base = float(c.pct_change().mean())
        idx = df.index
        trades = {}  # name -> list of (date, ret, days)
        # rsi2
        r2, s200, s5 = rsi(c, 2), c.rolling(200).mean(), c.rolling(5).mean()
        cc = c.to_numpy()
        tr = []
        i = 200
        while i < len(c) - 1:
            if r2.iloc[i] < 10 and cc[i] > s200.iloc[i]:
                j = i + 1
                while j < len(c) - 1 and j - i < 10 and not cc[j] > s5.iloc[j]:
                    j += 1
                tr.append((idx[i], cc[j] / cc[i] - 1, j - i))
                i = j + 1
            else:
                i += 1
        trades["rsi2"] = tr
        ibs = ((c - l) / (h - l)).where(h > l)
        m = (ibs < 0.2) & ret1.notna()
        trades["ibs"] = [(d, r, 1) for d, r in ret1[m].items()]
        dn = (c.diff() < 0)
        m = dn & dn.shift(1, fill_value=False) & dn.shift(2, fill_value=False) & ret1.notna()
        trades["down3"] = [(d, r, 1) for d, r in ret1[m].items()]
        # переддень свята: дата D з торгового дня i+1; свято, якщо між i+1 та i+2 «пропущено» робочий день
        bd = pd.Series(idx)
        gap = (bd.shift(-1) - bd).dt.days
        wd = bd.dt.dayofweek
        hol = ((gap > 1) & ~((wd == 4) & (gap == 3))) if t != "BTC-USD" else pd.Series(False, index=bd.index)
        pre = [k for k in np.flatnonzero(hol.to_numpy()) if k >= 1]
        trades["preh"] = [(idx[k], cc[k] / cc[k - 1] - 1, 1) for k in pre]
        dret = c.pct_change()
        trades["mon"] = [(d, r, 1) for d, r in dret[(idx.dayofweek == 0)].dropna().items()]
        trades["fri"] = [(d, r, 1) for d, r in dret[(idx.dayofweek == 4)].dropna().items()]
        for nm, tr in trades.items():
            if not tr:
                continue
            dts = pd.DatetimeIndex([x[0] for x in tr])
            rr = np.array([x[1] for x in tr])
            days = int(sum(x[2] for x in tr))
            yrs = pd.Series(rr, index=dts).groupby(dts.year).sum()
            print("DS " + json.dumps(dict(tk=t, grp=GROUP.get(t, "?"), s=nm, all=st(rr), tr=st(rr[dts < SPLIT]), te=st(rr[dts >= SPLIT]), days=days,
                                         edge_day=round(float((rr.sum() / max(days, 1) - base) * 100), 4), base=round(base * 100, 4),
                                         yrs_pos=int((yrs > 0).sum()), yrs=int(len(yrs)))), flush=True)
