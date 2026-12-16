"""Поглиблений «фейк азійського діапазону» (запит 16.12): у Лондоні ціна знімає хай/лоу Азії (00:00–07:00 London)
і закривається назад усередину → угода в протилежний бік. Перший етап: до витрат PF 1,13–1,29 на EURUSD, GBPUSD,
індексах. Тут — угода за угодою з ознаками і різними стопами/виходами. Режим asia2:SYM, друкує AT [...]."""
import json
import time

import numpy as np
import pandas as pd

from deep import ACOST

ACOST.update({"DEUIDXEUR": 1.5, "USA30IDXUSD": 3.0})
from intra import sim
from wtx import load_any

EXITS = ["tp1", "tp2", "tp3", "mid", "opp", "eod", "ny", "tr30", "tr60"]
COLS = ["t", "conf", "win", "buf", "side", "part", "risk_bp", "risk_rng", "rng_rel", "depth", "mins", "dow", "prev_ret", "trend20",
        "vol_pct"] + EXITS + ["mfe"]


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    if sym in ("DEUIDXEUR", "USA30IDXUSD"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]]
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    n = len(c)
    loc = m1.index.tz_convert("Europe/London")
    lm = (loc.hour * 60 + loc.minute).to_numpy()
    ld = loc.normalize().tz_localize(None).to_numpy()
    split_i = int(n * 0.7)
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", m1.index[split_i], flush=True)
    brk = np.flatnonzero(ld[1:] != ld[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    days = []
    for a, b in zip(st, en):
        mm = lm[a:b]
        i7, i11, i13 = a + np.searchsorted(mm, 420), a + np.searchsorted(mm, 660), a + np.searchsorted(mm, 780)
        ie, iny = a + np.searchsorted(mm, 990) - 1, a + np.searchsorted(mm, 1260) - 1
        if i7 - a < 300 or i13 - i7 < 300 or ie <= i13:
            continue
        days.append((a, i7, i11, i13, ie, iny, pd.Timestamp(ld[a])))
    sd = pd.DataFrame([(dt, o[a], c[iny], h[a:iny + 1].max(), l[a:iny + 1].min()) for a, _, _, _, _, iny, dt in days],
                      columns=["d", "o", "c", "h", "l"]).set_index("d")
    tr = sd.h - sd.l
    sd["atr"] = tr.rolling(14).mean().shift(1)
    sd["vol_pct"] = tr.rolling(100, min_periods=20).rank(pct=True).shift(1)
    sd["sma20"] = sd.c.rolling(20).mean().shift(1)
    sd["pc"], sd["po"] = sd.c.shift(1), sd.o.shift(1)
    rows = []
    for a, i7, i11, i13, ie, iny, dt in days:
        r = sd.loc[dt]
        if not (r.atr == r.atr and r.sma20 == r.sma20):
            continue
        ah, al = h[a:i7].max(), l[a:i7].min()
        rg = ah - al
        if rg <= 0:
            continue
        for win, iw in (("11", i11), ("13", i13)):
            for conf in (1, 5, 15):
                swept, ext, ent, side = 0, 0.0, -1, 0
                for j in range(i7, iw):
                    if swept == 0:
                        if h[j] > ah:
                            swept, ext = 1, h[j]
                        elif l[j] < al:
                            swept, ext = -1, l[j]
                    else:
                        ext = max(ext, h[j]) if swept == 1 else min(ext, l[j])
                        if (j + 1 - i7) % conf == 0:
                            if swept == 1 and c[j] < ah:
                                ent, side = j, -1
                                break
                            if swept == -1 and c[j] > al:
                                ent, side = j, 1
                                break
                if ent < 0:
                    continue
                e = c[ent]
                for buf in (0.1, 0.25, 0.5):
                    sp = ext + buf * rg if side == -1 else ext - buf * rg
                    R = side * (e - sp)
                    if R <= 0:
                        continue
                    rows.append(dict(ent=ent, ie=ie, iny=iny, side=side, sp=sp, R=R, ah=ah, al=al, t=str(m1.index[ent])[:16], conf=conf,
                                     win=win, buf=buf, part=int(ent >= split_i), risk_bp=R / e * 1e4, risk_rng=R / rg, rng_rel=rg / r.atr,
                                     depth=abs(ext - (ah if side == -1 else al)) / rg, mins=int(lm[ent]), dow=int(dt.dayofweek),
                                     prev_ret=side * (r.pc - r.po) / r.atr if r.pc == r.pc else np.nan,
                                     trend20=side * (o[i7] - r.sma20) / r.atr, vol_pct=r.vol_pct))
    print("TRADES", len(rows), round(time.time() - t0), flush=True)
    if not rows:
        return
    df = pd.DataFrame(rows)
    ent = df.ent.to_numpy().astype(np.int64)
    side = df.side.to_numpy().astype(np.int64)
    sp = df.sp.to_numpy()
    R = df.R.to_numpy()
    e = c[ent]
    ie = df.ie.to_numpy().astype(np.int64)
    iny = df.iny.to_numpy().astype(np.int64)
    z = np.zeros(len(df), np.int64)
    zf = np.zeros(len(df))
    for ex in EXITS:
        if ex.startswith("tp"):
            pnl = sim(h, l, c, ent, side, sp, e + side * float(ex[2:]) * R, ie, z, z)
        elif ex == "mid":
            tg = ((df.ah + df.al) / 2).to_numpy()
            tg = np.where(side * (tg - e) > 0, tg, e + side * R)
            pnl = sim(h, l, c, ent, side, sp, tg, ie, z, z)
        elif ex == "opp":
            tg = np.where(side == 1, df.ah, df.al).astype(np.float64)
            tg = np.where(side * (tg - e) > 0, tg, e + side * R)
            pnl = sim(h, l, c, ent, side, sp, tg, ie, z, z)
        elif ex == "eod":
            pnl = sim(h, l, c, ent, side, sp, zf, ie, z, z)
        elif ex == "ny":
            pnl = sim(h, l, c, ent, side, sp, zf, iny, z, z)
        else:
            k = int(ex[2:])
            pnl = sim(h, l, c, ent, side, sp, zf, iny, np.ones(len(df), np.int64), np.full(len(df), k, np.int64))
        df[ex] = (pnl - cost) / R
    df["mfe"] = [((h[i + 1:j + 1].max() - c[i]) if s == 1 else (c[i] - l[i + 1:j + 1].min())) / rr if j > i else 0
                 for i, j, s, rr in zip(ent, iny, side, R)]
    for row in df[COLS].itertuples(index=False):
        print("AT " + json.dumps([x if isinstance(x, str) else (None if x != x else round(float(x), 3)) for x in row]))
    print("ATCOLS " + json.dumps(COLS))
    print("DONE", len(df), round(time.time() - t0), flush=True)
