"""Внутрішньоденні ідеї для золота, EUR, GBP (запит 17.12). Режим fxi:SYM.
Друкує:
  HM {...}  — середній рух за кожну годину доби (NY) у пунктах ціни і в частках денного ATR, підбір/перевірка;
  TW {...}  — «часові вікна»: лонг або шорт з початку години H на L годин, без стопу; статистика підбір/перевірка у R (R = 0,1 денного ATR);
  IT {...}  — угоди окремих сімейств (як в ideas.py):
     fix   — фікс о 16:00 Лондона (11:00 NY): рух 10:00→11:00 NY → проти нього з 11:00 до 12:00/13:00 NY;
     bbas  — азійська сесія 19:00–02:00 NY: закриття M5 за смугою Боллінджера(20, 2) → проти, ціль — середня лінія на момент входу, стоп 1:1;
     rsi2  — RSI(2) на M15 / H1 у бік тренду (закриття вище/нижче EMA200 того ж ТФ): RSI<10 → лонг (>90 → шорт), вихід коли закриття
             перетне SMA5 або через 20 свічок; варіанти без стопу і зі стопом 2 ATR(14) свічки.
"""
import json

import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5})


def pr(tag, d):
    print(tag + " " + json.dumps(d), flush=True)


def pfs(r):
    r = np.asarray(r, float)
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=int(len(r)), wr=round(float((r > 0).mean()), 3) if len(r) else None, pf=round(float(w / l), 3) if l > 0 else None,
                avg=round(float(r.mean()), 4) if len(r) else None, t=round(float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))), 2) if len(r) > 2 and r.std() > 0 else None)


def run(arg):
    sym = arg.split(":")[0]
    if sym in ("USA30IDXUSD", "DEUIDXEUR"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    n = len(c)
    split_i = int(n * 0.7)
    split_t = m1.index[split_i]
    ny = m1.index.tz_convert("America/New_York")
    hr = ny.hour.to_numpy()
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", split_t, flush=True)

    # ---- денний ATR (по добі NY), для нормування
    day = ny.normalize().tz_localize(None)
    dser = pd.DataFrame({"h": h, "l": l}, index=day).groupby(level=0).agg({"h": "max", "l": "min"})
    datr = (dser.h - dser.l).rolling(14).mean().shift(1)
    atr_m = datr.reindex(day).to_numpy()

    # ---- годинна карта: закриття кожної години NY
    hb = pd.Series(c, index=m1.index).resample("1h").last().dropna()
    hny = hb.index.tz_convert("America/New_York")
    ret = hb.diff()
    hatr = datr.reindex(hny.normalize().tz_localize(None)).to_numpy()
    rr = ret.to_numpy() / hatr
    part_h = (hb.index >= split_t).astype(int)
    for H in range(24):
        for p in (0, 1):
            m = (hny.hour == H) & (part_h == p) & np.isfinite(rr)
            x = rr[m]
            if len(x) > 30:
                pr("HM", dict(h=H, p=p, n=int(len(x)), mean=round(float(x.mean()), 4), t=round(float(x.mean() / (x.std() / np.sqrt(len(x)))), 2),
                              up=round(float((x > 0).mean()), 3)))

    # ---- часові вікна: з закриття години H-1 (тобто з початку H) на L годин
    hc = hb.to_numpy()
    pos = {t: i for i, t in enumerate(hb.index)}
    hh = hny.hour.to_numpy()
    for H in range(24):
        for L in (1, 2, 3, 4, 6, 8):
            res = {1: [[], []], -1: [[], []]}
            idx0 = np.flatnonzero(hh == (H - 1) % 24)
            for i in idx0:
                j = i + L
                if j >= len(hc) or (hb.index[j] - hb.index[i]) != pd.Timedelta(hours=L) or not np.isfinite(hatr[i]) or hatr[i] <= 0:
                    continue
                R = 0.1 * hatr[i]
                mv = hc[j] - hc[i]
                p = part_h[i]
                res[1][p].append((mv - cost) / R)
                res[-1][p].append((-mv - cost) / R)
            for sd in (1, -1):
                pr("TW", dict(h=H, L=L, s=sd, tr=pfs(res[sd][0]), te=pfs(res[sd][1])))
    del pos

    # ---- фікс 16:00 Лондона
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    z = np.zeros(1, dtype=np.int64)

    def at(a, b, minute):
        k = np.searchsorted(mm[a:b], minute)
        return a + k if k < b - a and mm[a + k] == minute else -1

    for a, b in zip(st, en):
        i10, i11, i12, i13 = at(a, b, 599), at(a, b, 659), at(a, b, 719), at(a, b, 779)
        if min(i10, i11, i12, i13) < 0 or not np.isfinite(atr_m[a]):
            continue
        mv = c[i11] - c[i10]
        if mv == 0:
            continue
        side = -1 if mv > 0 else 1
        R = abs(mv)
        if R < 0.05 * atr_m[a]:
            continue
        p = int(a >= split_i)
        for ev, ie in (("12", i12), ("13", i13)):
            for sv, stp in (("nostop", 0), ("stop", 1)):
                sp = c[i11] - side * R if stp else (c[i11] - side * 1e9)
                px = sim(h, l, c, np.array([i11]), np.array([side]), np.array([sp]), np.array([0.0]), np.array([ie]), np.zeros(1), z)[0]
                emit("fix", f"{ev}|{sv}", pd.Timestamp(dd[a]), side, (px - cost) / R, np.nan, p)

    # ---- M5 / M15 / H1 бари (UTC-ресемпл)
    base = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=m1.index)
    bars = {}
    for tf in ("5min", "15min", "1h"):
        b = base.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        # індекс останньої хвилинки бару в m1
        last_i = np.searchsorted(m1.index.values, (b.index + pd.Timedelta(tf)).values, side="left") - 1
        b["i"] = last_i
        bars[tf] = b

    # ---- Боллінджер в азійську сесію (M5)
    b = bars["5min"]
    cc = b.close
    mid = cc.rolling(20).mean()
    sd_ = cc.rolling(20).std()
    bny = b.index.tz_convert("America/New_York")
    bm = (bny.hour * 60 + bny.minute).to_numpy()
    asia = (bm >= 19 * 60) | (bm < 2 * 60)
    up, lo = (mid + 2 * sd_).to_numpy(), (mid - 2 * sd_).to_numpy()
    cv, midv, iv = cc.to_numpy(), mid.to_numpy(), b.i.to_numpy()
    armed = True
    for k in range(25, len(b) - 1):
        side = -1 if cv[k] > up[k] else (1 if cv[k] < lo[k] else 0)
        if side == 0:
            armed = True
            continue
        if not asia[k] or not armed:
            continue
        armed = False
        e = cv[k]
        tg = midv[k]
        R = abs(tg - e)
        if R <= cost:
            continue
        # вихід не пізніше 02:55 NY
        j = k
        while j + 1 < len(b) and asia[j + 1]:
            j += 1
        ie = int(iv[j])
        ent = int(iv[k])
        p = int(ent >= split_i)
        for sv, mult in (("1R", 1.0), ("2R", 2.0)):
            sp = e - side * mult * R
            px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([ie]), np.zeros(1), z)[0]
            emit("bbas", sv, bny[k], side, (px - cost) / R, np.nan, p)

    # ---- RSI(2) у тренді на M15 і H1
    for tf in ("15min", "1h"):
        b = bars[tf]
        cc = b.close
        d_ = cc.diff()
        upm = d_.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
        dnm = (-d_.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
        rsi = (100 - 100 / (1 + upm / dnm.replace(0, np.nan))).to_numpy()
        ema200 = cc.ewm(span=200, adjust=False).mean().to_numpy()
        sma5 = cc.rolling(5).mean().to_numpy()
        tr = pd.concat([b.high - b.low, (b.high - cc.shift()).abs(), (b.low - cc.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().to_numpy()
        cv, iv = cc.to_numpy(), b.i.to_numpy()
        bny = b.index.tz_convert("America/New_York")
        k = 210
        while k < len(b) - 1:
            side = 1 if (rsi[k] < 10 and cv[k] > ema200[k]) else (-1 if (rsi[k] > 90 and cv[k] < ema200[k]) else 0)
            if side == 0 or not np.isfinite(atr[k]):
                k += 1
                continue
            j = k + 1
            while j < len(b) - 1 and j - k < 20 and not (side * (cv[j] - sma5[j]) > 0):
                j += 1
            ent, ie = int(iv[k]), int(iv[j])
            e = cv[k]
            R = 2 * atr[k]
            p = int(ent >= split_i)
            for sv in ("nostop", "stop2atr"):
                sp = e - side * R if sv == "stop2atr" else e - side * 1e9
                px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([0.0]), np.array([ie]), np.zeros(1), z)[0]
                emit("rsi2", f"{tf}|{sv}", bny[k], side, (px - cost) / R, float(bny[k].hour), p)
            k = j + 1
