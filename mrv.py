"""Денний відкат у тренді (запит 17.12): купити після різкого короткого падіння, поки довгий тренд угору.
Денні дані Yahoo з 2000 року (ті самі тікери, що й tom.py). Вхід і вихід — на закритті дня. Режим mrv[:тикери через кому].

Сімейства:
  rsi2  — RSI(2) < поріг і закриття > SMA200 → купити; вихід: закриття > SMA5 (або через 10 днів). Варіант nofilt — без SMA200.
  down  — N днів поспіль закриття нижче попереднього, закриття > SMA200 → купити; вихід: перше закриття вище попереднього (макс. 10 днів).
  ibs   — IBS = (закриття − лоу) / (хай − лоу) < 0,2 → купити на закритті, продати на наступному закритті.
  rsi2s — дзеркально шорт: RSI(2) > 95 і закриття < SMA200; вихід закриття < SMA5.
Друкує MR {...}: тікер, група, сімейство, варіант, статистика всіх угод, до 2016 і після, частка днів у ринку,
базова дохідність (середній день × днів утримання). ME {...} — кожна угода головних варіантів для SPY, QQQ, DIA."""
import json
import time

import numpy as np
import pandas as pd

from tom import CTRL, GROUP, IDX, STK, SPLIT, stats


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


def trades(c, entry, exit_fn, side=1, maxh=10):
    """entry: булева серія; exit_fn(i, j) -> True коли виходити на закритті j. Повертає [(дата входу, дохід, днів)]."""
    cv = c.to_numpy()
    ev = entry.to_numpy()
    out = []
    i = 0
    n = len(cv)
    while i < n - 1:
        if ev[i]:
            j = i + 1
            while j < n - 1 and j - i < maxh and not exit_fn(i, j):
                j += 1
            out.append((c.index[i], side * (cv[j] / cv[i] - 1), j - i))
            i = j + 1
        else:
            i += 1
    return out


def run(arg):
    tks = [x for x in arg.split(",") if x] if arg else IDX + STK + CTRL
    for t in tks:
        t0 = time.time()
        try:
            df = load(t)
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e), flush=True)
            continue
        if len(df) < 400:
            continue
        c, h, l = df.Close, df.High, df.Low
        sma200, sma5 = c.rolling(200).mean(), c.rolling(5).mean()
        r2 = rsi(c, 2)
        base = c.pct_change().mean()
        cv, s5 = c.to_numpy(), sma5.to_numpy()
        up = c > sma200
        dn = c < sma200
        fams = {}
        for th in (5, 10, 20):
            fams[("rsi2", f"<{th}")] = (r2.lt(th) & up, lambda i, j: cv[j] > s5[j], 1)
            fams[("rsi2", f"<{th}|nofilt")] = (r2.lt(th), lambda i, j: cv[j] > s5[j], 1)
        fams[("rsi2s", ">95")] = (r2.gt(95) & dn, lambda i, j: cv[j] < s5[j], -1)
        chg = c.diff()
        for N in (3, 4):
            streak = (chg < 0).rolling(N).sum().eq(N)
            fams[("down", f"{N}d")] = (streak & up, lambda i, j: cv[j] > cv[j - 1], 1)
        ibs = ((c - l) / (h - l).replace(0, np.nan))
        for th in (0.1, 0.2):
            fams[("ibs", f"<{th}")] = (ibs.lt(th), lambda i, j: True, 1)
            fams[("ibs", f"<{th}|up")] = (ibs.lt(th) & up, lambda i, j: True, 1)
        for (f, v), (ent, ex, sd) in fams.items():
            tr = trades(c, ent.fillna(False), ex, sd)
            if not tr:
                continue
            d = pd.DataFrame(tr, columns=["d", "r", "k"])
            a, b = d[d.d < SPLIT], d[d.d >= SPLIT]
            rec = dict(tk=t, grp=GROUP.get(t, "?"), f=f, v=v, all=stats(d.r), tr=stats(a.r), te=stats(b.r),
                       days_in=round(float(d.k.sum() / len(c)), 3), hold=round(float(d.k.mean()), 2),
                       base=round(float(sd * base * d.k.mean() * 100), 3),
                       yrs_pos=int((d.groupby(d.d.dt.year).r.sum() > 0).sum()), yrs=int(d.d.dt.year.nunique()))
            print("MR " + json.dumps(rec), flush=True)
            if t in ("SPY", "QQQ", "DIA") and (f, v) in (("rsi2", "<10"), ("ibs", "<0.2"), ("down", "3d")):
                for r in d.itertuples():
                    print("ME " + json.dumps(dict(tk=t, f=f, v=v, d=str(r.d)[:10], r=round(float(r.r) * 100, 3), k=int(r.k))))
        print("DONE", t, round(time.time() - t0, 1), flush=True)
