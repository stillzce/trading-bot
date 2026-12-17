"""52-тижневий хай/лоу (індикатор ceyhun «52 Week High Low», період 251 день) — запит 17.12. Денні дані Yahoo з 2000 року.
Режим w52[:тикери через кому]. Вхід/вихід — на закритті дня. Друкує W5 {...} (статистика варіанта) і WE {...} (рівняння капіталу по роках).
Сімейства:
  brk    — закриття вище хаю попередніх 251 днів (новий річний максимум) → лонг; виходи: закриття нижче лінії basis (середина хай/лоу),
           закриття нижче мінімуму 50 днів, або через 60 днів.
  brks   — дзеркально: новий річний мінімум → шорт (вихід вище basis / максимуму 50 днів / 60 днів).
  basis  — режим: у позиції, поки закриття вище basis (порівняння з «купив і тримай»).
  low    — новий річний мінімум → лонг на 20 днів (проти руху).
  near   — тримати, поки ціна в межах 5% від річного хаю (≥ 0,95 × High52), інакше поза ринком.
  xs     — лише акції: щомісяця купити 10 акцій, найближчих до свого річного хаю (close / High52), рівними частками; порівняння з усіма 36.
Метрики: угоди (n, вінрейт, середня, PF до/після 2016), CAGR і найбільша просадка капіталу стратегії та «купив і тримай», частка днів у ринку.
"""
import json
import time

import numpy as np
import pandas as pd

from tom import CTRL, GROUP, IDX, STK, SPLIT, stats

PER = 251


def load(t):
    import yfinance as yf
    df = yf.download(t, start="2000-01-01", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["High", "Low", "Close"]].dropna()


def eq_stats(ret):
    ret = ret.fillna(0)
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    return dict(cagr=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 2), dd=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                tr_cagr=round(float(((1 + ret[ret.index < SPLIT]).prod() ** (252 / max(1, (ret.index < SPLIT).sum())) - 1) * 100), 2),
                te_cagr=round(float(((1 + ret[ret.index >= SPLIT]).prod() ** (252 / max(1, (ret.index >= SPLIT).sum())) - 1) * 100), 2))


def run_pos(c, pos):
    """pos — позиція на кінець дня (−1/0/1), дохід наступного дня × pos."""
    return c.pct_change().shift(-1) * pos


def trades_from_pos(c, pos):
    out = []
    p = pos.to_numpy()
    cv = c.to_numpy()
    i = 0
    while i < len(p):
        if p[i] != 0:
            s = p[i]
            j = i
            while j + 1 < len(p) and p[j + 1] == s:
                j += 1
            k = min(j + 1, len(cv) - 1)
            out.append((c.index[i], s * (cv[k] / cv[i] - 1), k - i))
            i = j + 1
        else:
            i += 1
    return out


def report(t, f, v, c, pos):
    tr = trades_from_pos(c, pos)
    if not tr:
        return
    d = pd.DataFrame(tr, columns=["d", "r", "k"])
    ret = run_pos(c, pos)
    bh = c.pct_change().shift(-1)
    rec = dict(tk=t, grp=GROUP.get(t, "?"), f=f, v=v, all=stats(d.r), tr=stats(d[d.d < SPLIT].r), te=stats(d[d.d >= SPLIT].r),
               hold=round(float(d.k.mean()), 1), days_in=round(float((pos != 0).mean()), 3), eq=eq_stats(ret), bh=eq_stats(bh))
    print("W5 " + json.dumps(rec), flush=True)


def state_pos(entry, exit_, side, c, maxh=None):
    p = np.zeros(len(c))
    e, x = entry.to_numpy(), exit_.to_numpy()
    i = 0
    while i < len(c):
        if e[i]:
            j = i
            p[i] = side
            while j + 1 < len(c) and not x[j + 1] and (maxh is None or j + 1 - i < maxh):
                j += 1
                p[j] = side
            # день виходу: позиція закривається на його закритті (p[j+1] = 0)
            i = j + 1
        else:
            i += 1
    return pd.Series(p, index=c.index)


def run(arg):
    tks = [x for x in arg.split(",") if x] if arg else IDX + STK + CTRL + ["SLV"]
    closes = {}
    for t in tks:
        t0 = time.time()
        try:
            df = load(t)
        except Exception as e:  # noqa: BLE001
            print("ERR", t, repr(e), flush=True)
            continue
        if len(df) < PER + 50:
            continue
        c, hi, lo = df.Close, df.High, df.Low
        closes[t] = c
        H52 = hi.rolling(PER).max().shift(1)
        L52 = lo.rolling(PER).min().shift(1)
        basis = (hi.rolling(PER).max() + lo.rolling(PER).min()) / 2
        low50, high50 = lo.rolling(50).min().shift(1), hi.rolling(50).max().shift(1)
        new_hi, new_lo = c > H52, c < L52
        report(t, "brk", "basis", c, state_pos(new_hi, c < basis, 1, c))
        report(t, "brk", "low50", c, state_pos(new_hi, c < low50, 1, c))
        report(t, "brk", "60d", c, state_pos(new_hi, pd.Series(False, index=c.index), 1, c, 60))
        report(t, "brks", "basis", c, state_pos(new_lo, c > basis, -1, c))
        report(t, "brks", "high50", c, state_pos(new_lo, c > high50, -1, c))
        report(t, "basis", "long", c, (c > basis).astype(float))
        report(t, "basis", "longshort", c, np.sign(c - basis).astype(float))
        report(t, "low", "20d", c, state_pos(new_lo, pd.Series(False, index=c.index), 1, c, 20))
        report(t, "near", "5pct", c, (c >= 0.95 * hi.rolling(PER).max()).astype(float))
        print("DONE", t, round(time.time() - t0, 1), flush=True)
    # xs: акції, щомісячний відбір 10 найближчих до річного хаю
    stk = {t: closes[t] for t in STK if t in closes}
    if len(stk) >= 15:
        P = pd.DataFrame(stk).dropna(how="all")
        Hm = P.rolling(PER, min_periods=PER).max()
        ratio = P / Hm
        rets = P.pct_change().shift(-1)
        month_end = P.groupby(P.index.to_period("M")).tail(1).index
        w_top = pd.DataFrame(0.0, index=P.index, columns=P.columns)
        w_bot = w_top.copy()
        w_all = w_top.copy()
        cur_t, cur_b, cur_a = None, None, None
        for dt in P.index:
            if dt in month_end:
                r = ratio.loc[dt].dropna()
                if len(r) >= 15:
                    cur_t = r.nlargest(10).index
                    cur_b = r.nsmallest(10).index
                    cur_a = r.index
            if cur_t is not None:
                w_top.loc[dt, cur_t] = 0.1
                w_bot.loc[dt, cur_b] = 0.1
                w_all.loc[dt, cur_a] = 1 / len(cur_a)
        for v, w in (("top10", w_top), ("bottom10", w_bot), ("all", w_all)):
            ret = (w * rets).sum(axis=1)
            ret = ret[w.sum(axis=1) > 0]
            print("W5 " + json.dumps(dict(tk="STOCKS", grp="xs", f="xs", v=v, eq=eq_stats(ret))), flush=True)
