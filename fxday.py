"""Розбір неефективностей (FVG) за день + чи повторюються закономірності на історії. Режим fxday:SYM:YYYY-MM-DD[:днів][:shuf].
SYM з Dukascopy (EURUSD…). ТФ 5/15/60/240, FVG ≥ 0.2 ATR(14), ведемо до 300 барів свого ТФ.
День (за Києвом, UTC+2): усі FVG, що утворились за день, і старі FVG H1/H4, яких ціна торкнулась за день — що з ними сталося.
Історія (днів, за замовч. 730): перший дотик — «тримає» (відхід 1 ATR від закриття бару дотику раніше, ніж закриття
за дальнім краєм) / «пробито» / «не дійшли»; розрізи: сесія утворення, сесія дотику, тренд H4 (EMA50), розмір, день тижня.
Угоди: «відбій» — на закритті бару дотику від зони, стоп за дальнім краєм + 0.1 ATR, тейк 1R/2R;
«закріп» — на першому закритті за дальнім краєм, у бік пробою, стоп за ближнім краєм + 0.1 ATR, тейк 2R. Витрати mtfx.COST.
Друкує FXDAY {...} (день) і FXSTAT {...} (історія)."""
import json
import time

import numpy as np
import pandas as pd

TFS = (5, 15, 60, 240)
HOR = 300
KYIV = pd.Timedelta(hours=2)


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def sess(hk):  # година за Києвом (зима)
    return "Азія 02-09" if 2 <= hk < 9 else "Лондон 09-14" if hk < 14 else "НЙ 14-19" if hk < 19 else "вечір 19-02"


def run(arg):
    p = arg.split(":")
    sym, day = p[0], pd.Timestamp(p[1])
    days = int(p[2]) if len(p) > 2 and p[2].isdigit() else 730
    shuf = "shuf" in p
    t0 = time.time()
    from wtx import load_any
    from mtfx import COST
    cost = COST.get(sym, 0.0001)
    m1, _ = load_any(sym)
    d0 = (day - KYIV).tz_localize("UTC")          # 00:00 Київ = 22:00 UTC попереднього дня
    d1 = d0 + pd.Timedelta(days=1)
    m1 = m1[(m1.index >= d0 - pd.Timedelta(days=days + 40)) & (m1.index < d1 + pd.Timedelta(days=3))]
    if shuf:
        rng = np.random.default_rng(7)
        o_, h_, l_, c_ = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
        prev = np.r_[o_[0], c_[:-1]]
        rel = np.c_[np.log(o_ / prev), np.log(h_ / prev), np.log(l_ / prev), np.log(c_ / prev)]
        rel = rel[rng.permutation(len(rel))]
        cc = c_[0] * np.exp(np.cumsum(rel[:, 3]))
        pv = np.r_[c_[0], cc[:-1]]
        m1 = pd.DataFrame({"open": pv * np.exp(rel[:, 0]), "high": pv * np.exp(rel[:, 1]), "low": pv * np.exp(rel[:, 2]),
                           "close": cc}, index=m1.index)
        sym += "_shuf"
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)
    pip = 1e-4 if "JPY" not in sym else 1e-2

    # день: загальна картина
    dm = m1[(m1.index >= d0) & (m1.index < d1)]
    pdm = m1[(m1.index >= d0 - pd.Timedelta(days=3)) & (m1.index < d0)]
    pdd = pdm[pdm.index >= pdm.index[-1].floor("D") - KYIV] if len(pdm) else pdm
    if len(dm):
        kh = lambda t: (t + KYIV).strftime("%H:%M")
        print("FXDAY", json.dumps({"kind": "day", "open": dm.open.iloc[0], "high": dm.high.max(), "low": dm.low.min(),
                                   "close": dm.close.iloc[-1], "t_high": kh(dm.high.idxmax()), "t_low": kh(dm.low.idxmin()),
                                   "pdh": float(pdd.high.max()) if len(pdd) else None, "pdl": float(pdd.low.min()) if len(pdd) else None,
                                   "range_pips": round((dm.high.max() - dm.low.min()) / pip, 1)}, ensure_ascii=False), flush=True)

    def trend(rule, span):
        b = m1.close.resample(rule).last().dropna()
        e = b.ewm(span=span, adjust=False).mean()
        s = np.sign(b - e)
        s.index = s.index + pd.Timedelta(rule)
        return s
    tH4 = trend("4h", 50)

    stat = {}

    def add(tf, feat, val, key, x):
        a = stat.setdefault(str(tf), {}).setdefault(feat, {}).setdefault(str(val), {}).setdefault(key, [0, 0.0, 0, 0.0, 0.0])
        a[0] += 1
        a[1] += x
        a[2] += int(x > 0)
        if x > 0:
            a[3] += x
        else:
            a[4] -= x

    for tf in TFS:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        tclose = b.index + pd.Timedelta(minutes=tf)
        th4 = tH4.reindex(tclose, method="ffill").to_numpy()
        hk = (tclose + KYIV).hour.to_numpy()
        wd = (tclose + KYIV).dayofweek.to_numpy()
        t_start = b.index[0] + pd.Timedelta(days=35)
        day_rows = []
        for k in range(25, n):
            for dr in (1, -1):
                if dr == 1:
                    if not (l[k] > h[k - 2] and l[k] - h[k - 2] >= 0.2 * atr[k]):
                        continue
                    top, bot = l[k], h[k - 2]
                else:
                    if not (h[k] < l[k - 2] and l[k - 2] - h[k] >= 0.2 * atr[k]):
                        continue
                    top, bot = l[k - 2], h[k]
                near, far = (top, bot) if dr == 1 else (bot, top)   # ближній край — куди ціна приходить першою
                A = atr[k]
                end = min(n, k + 1 + HOR)
                touch = broke_at = None
                res = "не дійшли"
                hold_r = bounce1 = bounce2 = brk2 = None
                for j in range(k + 1, end):
                    if touch is None and ((dr == 1 and l[j] <= near) or (dr == -1 and h[j] >= near)):
                        touch = j
                    if broke_at is None and ((dr == 1 and c[j] < far) or (dr == -1 and c[j] > far)):
                        broke_at = j
                    if touch is not None and broke_at is not None:
                        break
                    if touch is not None and broke_at is None and j > touch:
                        pass
                if touch is not None:
                    if broke_at == touch:
                        res = "пробито одразу"
                    else:
                        e = c[touch]
                        res = "пробито"
                        for j in range(touch + 1, end):
                            if (dr == 1 and h[j] >= e + A) or (dr == -1 and l[j] <= e - A):
                                res = "тримає"
                                break
                            if (dr == 1 and c[j] < far) or (dr == -1 and c[j] > far):
                                break
                        else:
                            res = "без результату"
                        stop = far - dr * 0.1 * A
                        R = dr * (e - stop)
                        if R > 0:
                            bounce1 = sim(dr, e, stop, e + dr * R, touch, end, h, l, c, cost)
                            bounce2 = sim(dr, e, stop, e + dr * 2 * R, touch, end, h, l, c, cost)
                if broke_at is not None:
                    e = c[broke_at]
                    sd = -dr
                    stop = near + dr * 0.1 * A
                    R = sd * (e - stop)
                    if R > 0:
                        brk2 = sim(sd, e, stop, e + sd * 2 * R, broke_at, min(n, broke_at + 1 + HOR), h, l, c, cost)
                born_t = b.index[k] + pd.Timedelta(minutes=tf)
                if d0 <= born_t < d1 and not shuf:
                    kt = lambda i: (b.index[i] + KYIV).strftime("%d.%m %H:%M") if i is not None else None
                    day_rows.append({"born": kt(k), "dir": "бичачий" if dr == 1 else "ведмежий", "top": round(top, 5), "bot": round(bot, 5),
                                     "pips": round((top - bot) / pip, 1), "size_atr": round((top - bot) / A, 2), "touch": kt(touch),
                                     "res": res, "broke": kt(broke_at), "trend_h4": int(th4[k]) * dr if th4[k] == th4[k] else 0,
                                     "bounce2R": None if bounce2 is None else round(bounce2, 2), "brk2R": None if brk2 is None else round(brk2, 2)})
                if b.index[k] < t_start or born_t >= d1:
                    continue
                if (tf >= 60 and touch is not None and d0 <= b.index[touch] < d1 and born_t < d0) and not shuf:
                    kt = lambda i: (b.index[i] + KYIV).strftime("%d.%m %H:%M") if i is not None else None
                    day_rows.append({"old": 1, "born": kt(k), "dir": "бичачий" if dr == 1 else "ведмежий", "top": round(top, 5), "bot": round(bot, 5),
                                     "pips": round((top - bot) / pip, 1), "touch": kt(touch), "res": res, "broke": kt(broke_at)})
                if born_t >= d0:
                    continue  # історія — лише до дня розбору
                tv = th4[k]
                trd = "за трендом H4" if tv == dr else ("проти тренду H4" if tv == -dr else "?")
                sz = (top - bot) / A
                feats = (("all", "all"), ("born_sess", sess(hk[k])), ("trend", trd),
                         ("size", "<0.5 ATR" if sz < 0.5 else ("0.5-1 ATR" if sz < 1 else ">1 ATR")),
                         ("weekday", "пн вт ср чт пт сб нд".split()[wd[k]]))
                if touch is not None:
                    feats = feats + (("touch_sess", sess(hk[touch])), ("age", "≤10 барів" if touch - k <= 10 else ("11-50" if touch - k <= 50 else ">50")))
                yr = str(b.index[k].year)
                for f, v in feats + (("year", yr),):
                    add(tf, f, v, "res:" + res, 1.0)
                    if bounce1 is not None:
                        add(tf, f, v, "bounce1R", bounce1)
                        add(tf, f, v, "bounce2R", bounce2)
                    if brk2 is not None:
                        add(tf, f, v, "break2R", brk2)
        if not shuf:
            print("FXDAY", json.dumps({"kind": "fvg", "tf": tf, "rows": day_rows}, ensure_ascii=False), flush=True)
        print("FXSTAT", json.dumps({"sym": sym, "tf": tf, "stat": stat.get(str(tf), {})}, ensure_ascii=False, separators=(",", ":"), default=float), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)


def sim(sd, e, stop, tgt, i, end, h, l, c, cost):
    """Угода від закриття бару i; стоп перевіряємо першим у межах бару. Результат у R за вирахуванням витрат."""
    R = sd * (e - stop)
    for j in range(i + 1, end):
        if (sd == 1 and l[j] <= stop) or (sd == -1 and h[j] >= stop):
            return -1.0 - cost * e / R
        if (sd == 1 and h[j] >= tgt) or (sd == -1 and l[j] <= tgt):
            return sd * (tgt - e) / R - cost * e / R
    j = end - 1
    return sd * (c[j] - e) / R - cost * e / R
