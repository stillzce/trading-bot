"""Запит 18.12: перевірка стратегії зі скріна (IBS на Nasdaq 100) + нові ідеї. Результати — рядки IT (як в ideas.py), r — у % від ціни.

Режим ibs:SYM[@YYYY-MM-DD] — хвилинні дані Dukascopy:
  ibs   — о 15:55 NY: де ціна в діапазоні дня (0 = лоу, 1 = хай). Нижче порогу → купити на 15:55.
          Вихід на пізнішій перевірці о 15:55, коли IBS > 0,5 («x50», як на скріні), або на наступний день («x1d»). Максимум 10 днів.
          Діапазон дня: «sess» — з 09:30 до 15:55; «full» — з 18:00 NY попереднього дня (повна доба CFD).
          Фільтр: «all» — без фільтра; «sma200» — лише коли закриття 15:55 вище середньої 200 днів.
  h4rsi — RSI(2) на H4 у бік тренду (EMA200 на H4): RSI < 10 → лонг до закриття H4 вище SMA5 (макс. 12 свічок H4). Без стопу.
Режим xm[@YYYY-MM-DD] — зв'язки між ринками: рух ієни (USDJPY), золота, EUR і самого індексу за ніч (18:00 → 09:25 NY)
          → угода в S&P / NASDAQ з 09:30 до 15:55 у той бік, куди «підказує» ринок. Поле w — сила сигналу (рух у денних ATR).
Режим ibsd — денні дані Yahoo з 2000 року (QQQ, SPY, DIA, IWM і 36 акцій): той самий IBS на денних свічках (вхід/вихід на закритті)
          + свята: день перед вихідним святом NYSE (свята знайдено за пропусками торгових днів) і перший день після.
"""
import json

import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "USDJPY": 0.012})


def _pt(sym):
    import mtfx
    if sym in ("USA30IDXUSD", "USDJPY"):
        mtfx.POINT[sym] = 1e-3


def run(arg):
    sym = arg.split(":")[0]
    _pt(sym)
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    n = len(c)
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if m1.index[0].year < 2018 else m1.index[int(n * 0.7)]
    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", split_t, flush=True)
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    rows = []
    prev_end = None
    for a, b in zip(st, en):
        x = mm[a:b]
        i930 = a + np.searchsorted(x, 570)
        i1555 = a + np.searchsorted(x, 955)
        if i1555 >= b or mm[i1555] != 955 or i930 >= b or mm[i930] != 570:
            prev_end = b
            continue
        # повна доба CFD: з 18:00 NY попереднього дня
        j18 = None
        if prev_end is not None:
            pa = prev_end - 1
            k = pa
            while k > 0 and k > pa - 2000 and not (mm[k] == 1080 and dd[k] != dd[a]):
                k -= 1
            j18 = k if mm[k] == 1080 else None
        sh, sl = h[i930:i1555 + 1].max(), l[i930:i1555 + 1].min()
        fh, fl = (h[j18:i1555 + 1].max(), l[j18:i1555 + 1].min()) if j18 is not None else (np.nan, np.nan)
        cl = c[i1555]
        rows.append(dict(d=pd.Timestamp(dd[a]), i=i1555, c=cl, sess=(cl - sl) / (sh - sl) if sh > sl else np.nan,
                         full=(cl - fl) / (fh - fl) if fh > fl else np.nan))
        prev_end = b
    D = pd.DataFrame(rows).set_index("d")
    D["sma200"] = D.c.rolling(200).mean()
    cv = D.c.to_numpy()
    tstamps = m1.index[D.i.to_numpy()]
    part = (tstamps >= split_t).astype(int)
    for rng in ("sess", "full"):
        ib = D[rng].to_numpy()
        for th in (0.1, 0.2):
            for filt in ("all", "sma200"):
                okf = np.ones(len(D), bool) if filt == "all" else (D.c > D.sma200).to_numpy()
                for ex in ("x50", "x1d"):
                    i = 0
                    while i < len(D) - 1:
                        if np.isfinite(ib[i]) and ib[i] < th and okf[i]:
                            j = i + 1
                            while j < len(D) - 1 and j - i < 10 and not (ex == "x1d" or (np.isfinite(ib[j]) and ib[j] > 0.5)):
                                j += 1
                            r = (cv[j] - cv[i] - cost) / cv[i] * 100
                            emit("ibs", f"{rng}|{th}|{ex}|{filt}", D.index[i], 1, r, j - i, part[i])
                            i = j + 1
                        else:
                            i += 1
    # ---- RSI(2) на H4
    s = m1.close.resample("4h").last().dropna()
    d_ = s.diff()
    up = d_.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-d_.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi = (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
    ema = s.ewm(span=200, adjust=False).mean().to_numpy()
    sma5 = s.rolling(5).mean().to_numpy()
    sv = s.to_numpy()
    pt = (s.index >= split_t).astype(int)
    for side in (1, -1):
        k = 210
        while k < len(s) - 1:
            sig = (side == 1 and rsi[k] < 10 and sv[k] > ema[k]) or (side == -1 and rsi[k] > 90 and sv[k] < ema[k])
            if not sig:
                k += 1
                continue
            j = k + 1
            while j < len(s) - 1 and j - k < 12 and not (side * (sv[j] - sma5[j]) > 0):
                j += 1
            r = (side * (sv[j] - sv[k]) - cost) / sv[k] * 100
            emit("h4rsi", "long" if side == 1 else "short", s.index[k], side, r, j - k, pt[k])
            k = j + 1


def run_xm(arg):
    data = {}
    for sym in ("USA500IDXUSD", "USATECHIDXUSD", "USDJPY", "XAUUSD", "EURUSD"):
        _pt(sym)
        m1, _ = load_any(sym)
        data[sym] = m1.close
        print("DATA", sym, len(m1), m1.index[0], flush=True)
    rec = {}
    for sym, s in data.items():
        ny = s.index.tz_convert("America/New_York")
        f = pd.DataFrame({"c": s.to_numpy(), "d": ny.normalize().tz_localize(None), "m": ny.hour * 60 + ny.minute})
        g = f.groupby("d")
        at = lambda minute: f[f.m == minute].groupby("d").c.last()
        pre = at(565)       # 09:25
        o930 = at(570)
        c1555 = at(955)
        e18 = at(1080).shift(1)  # учора 18:00
        rng = (g.c.max() - g.c.min()).rolling(14).mean().shift(1)
        rec[sym] = pd.DataFrame({"ovn": (pre - e18) / rng, "o": o930, "cl": c1555, "atr": rng})
    split = pd.Timestamp("2021-01-01") if min(r.index.min() for r in rec.values()) < pd.Timestamp("2018-01-01") else None
    for tgt in ("USA500IDXUSD", "USATECHIDXUSD"):
        T = rec[tgt]
        cost = ACOST[tgt]
        if split is None:
            split = T.index[int(len(T) * 0.7)]
        for src, sign in (("USDJPY", 1), ("XAUUSD", -1), ("EURUSD", 1), (tgt, 1)):
            S = rec[src].ovn.reindex(T.index)
            for th in (0.1, 0.25, 0.5):
                for mode, msign in (("with", 1), ("against", -1)):
                    for d, row in T.iterrows():
                        sv = S.get(d, np.nan)
                        if not np.isfinite(sv) or abs(sv) < th or not np.isfinite(row.o) or not np.isfinite(row.cl) or not np.isfinite(row.atr):
                            continue
                        side = int(np.sign(sv)) * sign * msign
                        r = (side * (row.cl - row.o) - cost) / row.o * 100
                        emit("xm", f"{tgt}|{src}|{th}|{mode}", d, side, r, round(float(sv), 2), int(d >= split))


def run_daily(arg):
    import yfinance as yf

    from tom import IDX, STK, SPLIT, stats
    tks = [x for x in arg.split(",") if x] if arg else ["QQQ", "SPY", "DIA", "IWM"] + STK
    for t in tks:
        try:
            df = yf.download(t, start="2000-01-01", auto_adjust=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e), flush=True)
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 300:
            continue
        c, hi, lo = df.Close, df.High, df.Low
        ib = ((c - lo) / (hi - lo).replace(0, np.nan)).to_numpy()
        cv = c.to_numpy()
        sma = c.rolling(200).mean().to_numpy()
        out = {}
        for th in (0.1, 0.2):
            for filt in ("all", "sma200"):
                for ex in ("x50", "x1d"):
                    tr = []
                    i = 0
                    while i < len(c) - 1:
                        if np.isfinite(ib[i]) and ib[i] < th and (filt == "all" or cv[i] > sma[i]):
                            j = i + 1
                            while j < len(c) - 1 and j - i < 10 and not (ex == "x1d" or ib[j] > 0.5):
                                j += 1
                            tr.append((c.index[i], cv[j] / cv[i] - 1, j - i))
                            i = j + 1
                        else:
                            i += 1
                    d = pd.DataFrame(tr, columns=["d", "r", "k"])
                    if d.empty:
                        continue
                    d["d"] = pd.to_datetime(d.d)
                    yrs = d.groupby(d.d.dt.year).r.sum()
                    out[f"ibs|{th}|{ex}|{filt}"] = dict(all=stats(d.r), tr=stats(d[d.d < SPLIT].r), te=stats(d[d.d >= SPLIT].r),
                                                        days_in=round(float(d.k.sum() / len(c)), 3), yrs_pos=int((yrs > 0).sum()), yrs=int(len(yrs)),
                                                        y16=stats(d[d.d >= pd.Timestamp("2016-01-01")].r))
        # свята: день перед пропущеним буднім днем і перший день після
        bd = pd.bdate_range(c.index[0], c.index[-1])
        missing = bd.difference(c.index)
        ret = c.pct_change()
        idx = c.index
        pre = [idx[idx.searchsorted(m) - 1] for m in missing if 0 < idx.searchsorted(m) < len(idx)]
        post = [idx[idx.searchsorted(m)] for m in missing if idx.searchsorted(m) < len(idx)]
        base = ret.mean()
        for nm, days in (("pre_holiday", pre), ("post_holiday", post)):
            r = ret.reindex(pd.DatetimeIndex(sorted(set(days)))).dropna()
            out[nm] = dict(all=stats(r), tr=stats(r[r.index < SPLIT]), te=stats(r[r.index >= SPLIT]), base_mean=round(float(base * 100), 4))
        for wd in range(5):
            r = ret[ret.index.dayofweek == wd].dropna()
            out[f"dow{wd}"] = dict(all=stats(r), tr=stats(r[r.index < SPLIT]), te=stats(r[r.index >= SPLIT]))
        print("ID " + json.dumps(dict(tk=t, res=out)), flush=True)
