"""Поглиблений пробій діапазону відкриття (запит 16.12): перший етап показав, що ORB на відкритті Нью-Йорка
тримається на індексах. Тут — угода за угодою з ознаками і кількома варіантами виходу, щоб фільтри й виходи
підбирати локально. Режим orb2:SYM. Друкує OT [...] на кожну угоду (колонки — OTCOLS)."""
import json
import time

import numpy as np
import pandas as pd

from deep import ACOST
from intra import sim
from wtx import load_any

ACOST.update({"DEUIDXEUR": 1.5, "USA30IDXUSD": 3.0})
SESS = {  # tz, відкриття (хв), закриття (хв)
    "USA500IDXUSD": ("America/New_York", 570, 955), "USATECHIDXUSD": ("America/New_York", 570, 955),
    "USA30IDXUSD": ("America/New_York", 570, 955), "XAUUSD": ("America/New_York", 570, 955),
    "DEUIDXEUR": ("Europe/Berlin", 540, 1045), "EURUSD": ("America/New_York", 570, 955), "GBPUSD": ("America/New_York", 570, 955),
}
EXITS = ["tp1", "tp2", "tp3", "tp5", "mid", "eod", "tr15", "tr30", "tr60", "wx5", "wx15", "wob15"]
COLS = ["t", "vwap_d", "wt5", "nr7", "inside", "dom", "dom_end", "rt", "N", "conf", "stp", "side", "part", "risk_bp", "delay", "dow", "rng_rel", "gap", "prev_ret", "first_dir", "trend20",
        "vol_pct", "pos_pd", "on_pos", "wt15", "wt60", "wt240"] + EXITS + ["mfe"]


def run(arg):
    p = arg.split(":")
    sym = p[0]
    if len(p) >= 4 and p[1]:
        SESS[sym] = (p[1].replace("_", "/", 1), int(p[2]), int(p[3]))
    if len(p) >= 5 and p[4]:
        ACOST[sym] = float(p[4])
    if sym.endswith("USDT") and sym not in ACOST:
        ACOST[sym] = 0.0  # для крипти витрати рахуються відсотком нижче
    t0 = time.time()
    if sym.endswith("USUSD"):  # акції США (CFD Dukascopy)
        import mtfx
        mtfx.POINT[sym] = 1e-3
        SESS.setdefault(sym, ("America/New_York", 570, 955))
        ACOST.setdefault(sym, 0.0)
    if ("IDX" in sym or sym.endswith("CMDUSD")) and sym not in ("USA500IDXUSD", "USATECHIDXUSD"):
        import mtfx
        mtfx.POINT.setdefault(sym, 1e-3)
    if sym in ("DEUIDXEUR", "USA30IDXUSD"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    if sym in ("AUDUSD", "NZDUSD", "USDJPY"):
        import mtfx
        mtfx.POINT[sym] = 1e-5 if sym != "USDJPY" else 1e-3
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close", "volume"]] if "volume" in m1 else m1[["open", "high", "low", "close"]]
    tz, s0, s1 = SESS[sym]
    cost = ACOST[sym]
    o, h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
    n = len(c)
    vol = m1["volume"].to_numpy().astype(np.float64) if "volume" in m1 else np.ones(n)
    vol = np.where(vol > 0, vol, 1.0)
    import deep as _deep
    nb5 = n // 5
    w15, _ = _deep.wt_nb(h[:nb5 * 5].reshape(nb5, 5).max(1), l[:nb5 * 5].reshape(nb5, 5).min(1), c[:nb5 * 5].reshape(nb5, 5)[:, -1], 14, 28)
    WT = {}
    for k in (5, 15, 60, 240):
        nb = n // k
        WT[k] = _deep.wt_nb(h[:nb * k].reshape(nb, k).max(1), l[:nb * k].reshape(nb, k).min(1), c[:nb * k].reshape(nb, k)[:, -1], 14, 28)

    def wt_side(k, i, s_):
        kb = (i + 1) // k - 1
        return float(s_ * WT[k][0][kb]) if 0 <= kb < len(WT[k][0]) else np.nan

    def wt_exit(k, i, s_, j1, ob):
        """Індекс виходу: кінець першої свічки ТФ k після входу, де WT (w1) перетнув w2 проти угоди
        (ob>0: лише якщо перед цим w1 у бік угоди був ≥ ob). Якщо такого немає — j1."""
        w1, w2 = WT[k]
        q = (i + 1) // k
        while (q + 1) * k - 1 <= j1 and q < len(w1):
            if s_ * (w1[q] - w2[q]) < 0 and (ob <= 0 or s_ * w1[q - 1] >= ob):
                return (q + 1) * k - 1
            q += 1
        return j1
    loc = m1.index.tz_convert(tz)
    lm = (loc.hour * 60 + loc.minute).to_numpy()
    ld = loc.normalize().tz_localize(None).to_numpy()
    split_i = int(n * 0.7)
    print("DATA", sym, n, m1.index[0], m1.index[-1], "split", m1.index[split_i], flush=True)
    brk = np.flatnonzero(ld[1:] != ld[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    # сесії
    days = []
    for a, b in zip(st, en):
        mm = lm[a:b]
        ia = np.searchsorted(mm, s0)
        ie = np.searchsorted(mm, s1)
        if ia >= len(mm) or mm[ia] != s0 or ie - ia < 200:
            continue
        days.append((a + ia, a + ie - 1, a, pd.Timestamp(ld[a])))
    # денна статистика сесій: відкриття, закриття, хай, лоу
    sd = pd.DataFrame([(dt, o[i0], c[i1], h[i0:i1 + 1].max(), l[i0:i1 + 1].min()) for i0, i1, _, dt in days],
                      columns=["d", "o", "c", "h", "l"]).set_index("d")
    tr = (sd.h - sd.l)
    sd["atr"] = tr.rolling(14).mean().shift(1)
    sd["vol_pct"] = tr.rolling(100, min_periods=20).rank(pct=True).shift(1)
    sd["sma20"] = sd.c.rolling(20).mean().shift(1)
    sd["nr7"] = (tr <= tr.rolling(7).min()).shift(1).fillna(False).astype(int)  # учорашня сесія — найвужча за 7
    sd["inside"] = ((sd.h <= sd.h.shift(1)) & (sd.l >= sd.l.shift(1))).shift(1).fillna(False).astype(int)
    mon = pd.Series(sd.index.to_period("M"), index=sd.index)
    sd["dom"] = mon.groupby(mon).cumcount() + 1
    sd["dom_end"] = mon.groupby(mon).cumcount(ascending=False) + 1
    sd["pc"], sd["ph"], sd["pl"], sd["po"] = sd.c.shift(1), sd.h.shift(1), sd.l.shift(1), sd.o.shift(1)
    rows = []
    for i0, i1, a, dt in days:
        r = sd.loc[dt]
        if not (r.atr == r.atr and r.pc == r.pc and r.sma20 == r.sma20):
            continue
        onh, onl = (h[a:i0].max(), l[a:i0].min()) if i0 > a else (np.nan, np.nan)
        for N in (5, 10, 15, 20, 30, 45, 60):
            ri = i0 + N - 1
            rh, rl = h[i0:ri + 1].max(), l[i0:ri + 1].min()
            if rh <= rl:
                continue
            fd = np.sign(c[i0 + min(N, 5) - 1] - o[i0])
            for conf in (1, 5):
                ent, side = -1, 0
                for j in range(ri + conf, min(i1, ri + 240), conf):
                    if c[j] > rh:
                        ent, side = j, 1
                        break
                    if c[j] < rl:
                        ent, side = j, -1
                        break
                if ent < 0:
                    continue
                e = c[ent]
                tpv = (h[i0:ent + 1] + l[i0:ent + 1] + c[i0:ent + 1]) / 3
                vwe = float((tpv * vol[i0:ent + 1]).sum() / vol[i0:ent + 1].sum())
                kb = (ent + 1) // 5 - 1
                wt5 = float(side * w15[kb]) if 0 <= kb < nb5 else np.nan
                for stp in ("opp", "mid"):
                    sp = (rl if side == 1 else rh) if stp == "opp" else (rh + rl) / 2
                    R = side * (e - sp)
                    if R <= 0:
                        continue
                    rows.append(dict(ent=ent, i1=i1, side=side, sp=sp, R=R, mid=(rh + rl) / 2, rh=rh, rl=rl,
                                     t=str(m1.index[ent])[:16], N=N, conf=conf, stp=stp, part=int(ent >= split_i),
                                     risk_bp=R / e * 1e4, delay=ent - ri, dow=int(dt.dayofweek), rng_rel=(rh - rl) / r.atr,
                                     gap=side * (o[i0] - r.pc) / r.atr, prev_ret=side * (r.pc - r.po) / r.atr, first_dir=int(fd * side),
                                     trend20=side * (o[i0] - r.sma20) / r.atr, vol_pct=r.vol_pct,
                                     vwap_d=side * (e - vwe) / R, wt5=wt5, wt15=wt_side(15, ent, side), wt60=wt_side(60, ent, side), wt240=wt_side(240, ent, side), nr7=int(r.nr7), inside=int(r.inside), dom=int(r.dom), dom_end=int(r.dom_end),
                                     pos_pd=((e - r.pl) / (r.ph - r.pl)) if side == 1 else ((r.ph - e) / (r.ph - r.pl)),
                                     on_pos=(((e - onl) / (onh - onl)) if side == 1 else ((onh - e) / (onh - onl))) if onh > onl else np.nan))
    print("TRADES", len(rows), round(time.time() - t0), flush=True)
    if not rows:
        return
    df = pd.DataFrame(rows)
    ent = df.ent.to_numpy().astype(np.int64)
    side = df.side.to_numpy().astype(np.int64)
    sp = df.sp.to_numpy()
    iend = df.i1.to_numpy().astype(np.int64)
    R = df.R.to_numpy()
    e = c[ent]
    if sym.endswith("USUSD"):
        cost = 0.0004 * e  # акції: спред + комісія ≈ 0,02% × 2
    if sym.endswith("USDT"):
        cost = 0.0008 * e  # Binance ф'ючерси: ~0,04% тейкер ×2 (вхід + вихід)
    z = np.zeros(len(df), np.int64)
    for ex in EXITS:
        if ex.startswith("tp"):
            tg = e + side * float(ex[2:]) * R
            pnl = sim(h, l, c, ent, side, sp, tg, iend, z, z)
        elif ex == "mid":  # ціль — ще один розмір діапазону від межі пробою
            tg = np.where(side == 1, df.rh + (df.rh - df.rl), df.rl - (df.rh - df.rl)).astype(np.float64)
            pnl = sim(h, l, c, ent, side, sp, tg, iend, z, z)
        elif ex.startswith("w"):
            kk, ob = (5, 0) if ex == "wx5" else ((15, 0) if ex == "wx15" else (15, 60))
            ie2 = np.array([wt_exit(kk, i, s_, j1, ob) for i, s_, j1 in zip(ent, side, iend)], np.int64)
            pnl = sim(h, l, c, ent, side, sp, np.zeros(len(df)), ie2, z, z)
        elif ex == "eod":
            pnl = sim(h, l, c, ent, side, sp, np.zeros(len(df)), iend, z, z)
        else:
            k = int(ex[2:])
            pnl = sim(h, l, c, ent, side, sp, np.zeros(len(df)), iend, np.ones(len(df), np.int64), np.full(len(df), k, np.int64))
        df[ex] = (pnl - cost) / R
    # «ретест»: після сигналу чекаємо до 60 хв відкату до межі пробою, вхід лімітом на межі, той самий стоп, вихід у кінці дня
    lvl = np.where(side == 1, df.rh, df.rl).astype(np.float64)
    rt = np.full(len(df), np.nan)
    cst = cost if np.ndim(cost) else np.full(len(df), cost)
    for k in range(len(df)):
        i, s_, L, S, j1 = ent[k], side[k], lvl[k], sp[k], iend[k]
        jj = -1
        for j in range(i + 1, min(j1, i + 60) + 1):
            if (s_ == 1 and l[j] <= L) or (s_ == -1 and h[j] >= L):
                jj = j
                break
        if jj < 0:
            continue
        RR = s_ * (L - S)
        if RR <= 0:
            continue
        px = c[j1]
        if (s_ == 1 and l[jj] <= S) or (s_ == -1 and h[jj] >= S):
            px = S
        else:
            for j in range(jj + 1, j1 + 1):
                if (s_ == 1 and l[j] <= S) or (s_ == -1 and h[j] >= S):
                    px = S
                    break
        rt[k] = (s_ * (px - L) - cst[k]) / RR
    df["rt"] = rt
    # максимум у плюс до кінця сесії (без урахування стопу) — для розуміння потенціалу
    df["mfe"] = [((h[i + 1:j + 1].max() - c[i]) if s == 1 else (c[i] - l[i + 1:j + 1].min())) / rr if j > i else 0
                 for i, j, s, rr in zip(ent, iend, side, R)]
    for row in df[COLS].itertuples(index=False):
        print("OT " + json.dumps([x if isinstance(x, (str, int)) else (None if x != x else round(float(x), 3)) for x in row]))
    print("OTCOLS " + json.dumps(COLS))
    print("DONE", len(df), round(time.time() - t0), flush=True)
