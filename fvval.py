"""Чесна валідація FVG (09.12): ознаки зони порівнюємо всередині однакової глибини заходу,
щоб геометрія (глибше = ближче до пробою) не підмішувалась. Режим fvval:SYM[:днів].
Подія — перший захід ціни в FVG (FVG ≥ 0.2 ATR, ТФ 5/15/60/240), бар не закрився за зоною.
«Тримає» = відхід на 1 ATR від закриття бару раніше, ніж закриття за дальнім краєм.
Ознаки: absorb (дельта бару в бік пробою ≥ 1.5× середньої |дельти| — лише крипта; і справжня taker-дельта),
trend (зона за/проти EMA50 H4 і EMA20 дня), bos (рух, що створив FVG, зробив новий 20-барний екстремум),
age (барів від появи), sess (сесія за UTC), size (розмір / ATR).
Друкує FVV {tf, ознака: {значення: {глибина: [n, тримає]}}}."""
import json
import time

import numpy as np
import pandas as pd

TFS = (5, 15, 60, 240)


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    now = pd.Timestamp.now(tz="UTC")
    if sym.endswith("USDT"):
        import mtffeat
        m1, _, _ = mtffeat.load(sym, now - pd.Timedelta(days=days + 40), now, now)
        sg = np.sign(m1.close.to_numpy() - m1.open.to_numpy())
        sgn = pd.Series(np.where(sg == 0, np.nan, sg)).ffill().fillna(1).to_numpy()
        m1 = m1.assign(dl=sgn * m1.volume.to_numpy(), dt=2 * m1.tbq.to_numpy() - m1.volume.to_numpy())
        has_d = True
    else:
        from wtx import load_any
        m1, _ = load_any(sym)
        m1 = m1[m1.index >= now - pd.Timedelta(days=days + 40)].assign(dl=0.0, dt=0.0)
        has_d = False
    if len(p) > 2 and p[2] == "shuf":
        rng = np.random.default_rng(7)
        o_, h_, l_, c_ = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
        prev = np.r_[o_[0], c_[:-1]]
        rel = np.c_[np.log(o_ / prev), np.log(h_ / prev), np.log(l_ / prev), np.log(c_ / prev)]
        rel = rel[rng.permutation(len(rel))]
        cc = c_[0] * np.exp(np.cumsum(rel[:, 3]))
        pv = np.r_[c_[0], cc[:-1]]
        m1 = pd.DataFrame({"open": pv * np.exp(rel[:, 0]), "high": pv * np.exp(rel[:, 1]), "low": pv * np.exp(rel[:, 2]),
                           "close": cc, "dl": 0.0, "dt": 0.0}, index=m1.index)
        has_d = False
        sym = sym + "_shuf"
    print("DATA", sym, len(m1), f"{time.time() - t0:.0f}c", flush=True)
    # тренд старших ТФ (на закритих барах), протягнутий на хвилини
    def trend(rule, span):
        b = m1.close.resample(rule).last().dropna()
        e = b.ewm(span=span, adjust=False).mean()
        s = np.sign(b - e)
        s.index = s.index + pd.Timedelta(rule)
        return s
    tH4, tD = trend("4h", 50), trend("1D", 20)

    for tf in TFS:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "dl": "sum", "dt": "sum"}).dropna()
        h, l, c = (b[k].to_numpy() for k in ("high", "low", "close"))
        DL, DT = b.dl.to_numpy(), b.dt.to_numpy()
        n = len(c)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        avgL = pd.Series(np.abs(DL)).rolling(50).mean().to_numpy()
        avgT = pd.Series(np.abs(DT)).rolling(50).mean().to_numpy()
        tclose = b.index + pd.Timedelta(minutes=tf)
        th4 = tH4.reindex(tclose, method="ffill").to_numpy()
        tdd = tD.reindex(tclose, method="ffill").to_numpy()
        hh20 = pd.Series(h).shift(3).rolling(20).max().to_numpy()
        ll20 = pd.Series(l).shift(3).rolling(20).min().to_numpy()
        hours = tclose.hour.to_numpy()
        t_start = b.index[0] + pd.Timedelta(days=35)
        stat = {}

        def add(feat, val, dcl, hold):
            a = stat.setdefault(feat, {}).setdefault(str(val), {}).setdefault(dcl, [0, 0])
            a[0] += 1
            a[1] += hold

        zones = []
        for k in range(25, n):
            keep = []
            for z in zones:
                top, bot, dr, born = z
                if k > born and h[k] >= bot and l[k] <= top:
                    broke = c[k] > top if dr == -1 else c[k] < bot
                    if not broke and b.index[k] >= t_start:
                        depth = ((h[k] - bot) if dr == -1 else (top - l[k])) / (top - bot)
                        dcl = "wick" if depth >= 1 else ("d00-25" if depth < 0.25 else "d25-50" if depth < 0.5 else "d50-75" if depth < 0.75 else "d75-100")
                        side = dr  # рух від зони
                        e = c[k]
                        hold = 0
                        for j in range(k + 1, min(n, k + 300)):
                            if (side == 1 and h[j] >= e + atr[k]) or (side == -1 and l[j] <= e - atr[k]):
                                hold = 1
                                break
                            if (side == 1 and c[j] < bot) or (side == -1 and c[j] > top):
                                break
                        add("all", "all", dcl, hold)
                        if has_d:
                            add("absorb_cs", int(avgL[k] > 0 and -dr * DL[k] >= 1.5 * avgL[k]), dcl, hold)
                            add("absorb_tk", int(avgT[k] > 0 and -dr * DT[k] >= 1.5 * avgT[k]), dcl, hold)
                            add("delta_tk_sign", "проти зони" if -dr * DT[k] > 0 else "за зону", dcl, hold)
                        for nm, tv in (("trendH4", th4[k]), ("trendD", tdd[k])):
                            if tv == tv and tv != 0:
                                add(nm, "за трендом" if tv == dr else "проти тренду", dcl, hold)
                        add("bos", z_bos[(born, dr)], dcl, hold)
                        ag = k - born
                        add("age", "≤10" if ag <= 10 else ("11-50" if ag <= 50 else ">50"), dcl, hold)
                        hr = hours[k]
                        add("sess", "Азія 0-7" if hr < 7 else ("Лондон 7-13" if hr < 13 else ("НЙ 13-20" if hr < 20 else "пізно 20-24")), dcl, hold)
                        sz = (top - bot) / atr[born]
                        add("size", "<0.5" if sz < 0.5 else ("0.5-1" if sz < 1 else ">1"), dcl, hold)
                    continue  # лише перший захід
                if k - born < 300:
                    keep.append(z)
            zones = keep
            if l[k] > h[k - 2] and l[k] - h[k - 2] >= 0.2 * atr[k]:
                zones.append((l[k], h[k - 2], 1, k))
                z_bos[(k, 1)] = int(h[k] > hh20[k])
            if h[k] < l[k - 2] and l[k - 2] - h[k] >= 0.2 * atr[k]:
                zones.append((l[k - 2], h[k], -1, k))
                z_bos[(k, -1)] = int(l[k] < ll20[k])
        print("FVV", json.dumps({"sym": sym, "tf": tf, "stat": stat}, ensure_ascii=False, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)


z_bos = {}
