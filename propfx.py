"""Стратегії для проходження пропу на EURUSD/GBPUSD (запит 18.12). Режим propfx:SYM[@дата].
Кілька відомих внутрішньоденних сімейств, однакові витрати (deep.ACOST), вхід на закритті свічки, стоп/тейк — по хвилинках,
у межах однієї хвилинки спершу стоп. Друкує по рядку на угоду:
PT|fam|var|t_UTC|side|risk_pips|r_tp1|r_tp15|r_tp2|r_tp3|r_struct|r_eod|r_late|mfe
(r — у R після витрат; eod = 16:30 London, late = 20:30 London; struct — структурна ціль сімейства або nan).

Сімейства (час — London):
  asia  — фейк азійського діапазону (00:00–07:00): у 07:00–11:00 свічка M5/M15 знімає хай/лоу Азії і закривається назад
          усередину → проти; стоп за екстремумом зняття (+буфер 0 / 0.1 ATR M15); struct = протилежна межа Азії.
  lorb  — пробій першої години Лондона (07:00–08:00 ... 08:00–09:00 для варіанта h8): закриття M5/M15 за межею у 08:00–11:00
          → у бік пробою; стоп = протилежна межа (rng) або середина (mid); struct = нема.
  pdl   — зняття вчорашнього хаю/лоу (день 17:00 NY) у 07:00–17:00 і закриття M15/H1 назад → проти; стоп за екстремумом;
          struct = протилежна межа вчора.
  pdb   — пробій вчорашнього хаю/лоу закриттям M15/H1 у 07:00–17:00 → у бік пробою; стоп = 1 ATR H1; struct = нема.
  rsi2  — тренд H4 (закриття вище/нижче EMA50 H4) + RSI(2) M15 < 10 (> 90) у 07:00–17:00 → у бік тренду; стоп 1.5 ATR M15;
          struct = закриття M15 за SMA5 (рахується як r_struct).
  don   — пробій 20-свічкового каналу H1 у бік EMA200 H1, стоп/трейлінг 2.5 ATR H1 (Chandelier), без ліміту часу, не тримаємо
          через вихідні (закриття п'ятниці 20:30 London). r_struct = трейлінг; tp-колонки — фіксовані тейки зі стопом 2.5 ATR.
"""
import time

import numpy as np
import pandas as pd

from deep import ACOST
from wtx import load_any

TPS = (1.0, 1.5, 2.0, 3.0)


def first(mask):
    k = np.flatnonzero(mask)
    return k[0] if len(k) else -1


class Ctx:
    def __init__(self, m1, cost, point):
        self.o, self.h, self.l, self.c = (m1[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close"))
        self.t = m1.index
        self.cost, self.point = cost, point
        loc = m1.index.tz_convert("Europe/London")
        self.lm = (loc.hour * 60 + loc.minute).to_numpy()
        self.dow = loc.dayofweek.to_numpy()
        self.n = len(self.c)

    def path(self, i0, side, e, stop, struct, i_eod, i_late):
        """R для кожної колонки: тейки TPS, struct, eod, late. Стоп першим."""
        h, l, c = self.h, self.l, self.c
        risk = abs(e - stop)
        if risk <= 0 or i0 >= self.n:
            return None
        cr = self.cost / risk
        i_late = min(i_late, self.n - 1)
        hh, ll = h[i0:i_late + 1], l[i0:i_late + 1]
        if side == 1:
            sk = first(ll <= stop)
            fav = (hh - e) / risk
        else:
            sk = first(hh >= stop)
            fav = (e - ll) / risk
        L = i_late - i0
        sk_eff = sk if sk >= 0 else L + 1
        out = []
        for tp in TPS:
            tk = first(fav >= tp)
            if tk >= 0 and tk < sk_eff:
                out.append(tp - cr)
            elif sk >= 0:
                out.append(-1.0 - cr)
            else:
                out.append(side * (c[i_late] - e) / risk - cr)
        if struct is None or np.isnan(struct) or (struct - e) * side <= 0:
            out.append(np.nan)
        else:
            tr = (struct - e) * side / risk
            tk = first(fav >= tr)
            if tk >= 0 and tk < sk_eff:
                out.append(tr - cr)
            elif sk >= 0:
                out.append(-1.0 - cr)
            else:
                out.append(side * (c[i_late] - e) / risk - cr)
        for ie in (i_eod, i_late):
            k = ie - i0
            if k < 0:
                out.append(np.nan)
            elif sk >= 0 and sk <= k:
                out.append(-1.0 - cr)
            else:
                out.append(side * (c[ie] - e) / risk - cr)
        mfe = fav[:sk] .max() if sk > 0 else (fav.max() if sk < 0 else 0.0)
        out.append(mfe)
        return out, risk


def bars(m1, rule):
    b = m1.resample(rule, label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return b


def atr(b, n=14):
    pc = b["close"].shift()
    tr = np.maximum(b["high"] - b["low"], np.maximum((b["high"] - pc).abs(), (b["low"] - pc).abs()))
    return tr.rolling(n).mean()


def emit(fam, var, ctx, i0, side, e, stop, struct, i_eod, i_late):
    r = ctx.path(i0, side, e, stop, struct, i_eod, i_late)
    if r is None:
        return
    vals, risk = r
    ts = ctx.t[i0].strftime("%Y-%m-%d %H:%M")
    print("PT|%s|%s|%s|%d|%.1f|%s" % (fam, var, ts, side, risk / ctx.point / 10, "|".join("nan" if np.isnan(v) else "%.3f" % v for v in vals)))


def run(arg):
    sym = arg.split(":")[0]
    t0 = time.time()
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]]
    ctx = Ctx(m1, ACOST[sym], 1e-5)
    print("DATA", sym, ctx.n, m1.index[0], m1.index[-1], flush=True)
    t = m1.index

    def idx_at(ts):  # перша хвилинка з часом >= ts
        return int(t.searchsorted(pd.Timestamp(ts)))

    loc = t.tz_convert("Europe/London")
    ld = loc.normalize().tz_localize(None).to_numpy()
    lm = ctx.lm
    brk = np.flatnonzero(ld[1:] != ld[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, ctx.n]
    DR = {pd.Timestamp(ld[a]): (a, b) for a, b in zip(st, en)}

    tfs = {"5": bars(m1, "5min"), "15": bars(m1, "15min"), "60": bars(m1, "60min")}
    for k in tfs:
        b = tfs[k]
        b["atr"] = atr(b)
        b["close_t"] = b.index + pd.Timedelta(minutes=int(k))
        bl = b.index.tz_convert("Europe/London")
        b["lm"] = bl.hour * 60 + bl.minute
        b["ld"] = bl.normalize().tz_localize(None)
    G = {k: dict(tuple(tfs[k].groupby("ld"))) for k in tfs}
    EMPTY = tfs["5"].iloc[:0]
    a15 = tfs["15"]["atr"]

    # вчорашній хай/лоу (торговий день 17:00 NY)
    ny = t.tz_convert("America/New_York")
    nyday = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
    dhl = m1.groupby(nyday.to_numpy()).agg(hi=("high", "max"), lo=("low", "min"))
    dhl["phi"], dhl["plo"] = dhl["hi"].shift(), dhl["lo"].shift()

    nday = 0
    for a, b_ in zip(st, en):
        mm = lm[a:b_]
        if b_ - a < 900:
            continue
        day = pd.Timestamp(ld[a])
        i7 = a + np.searchsorted(mm, 420)
        i8 = a + np.searchsorted(mm, 480)
        i9 = a + np.searchsorted(mm, 540)
        i_eod = a + np.searchsorted(mm, 990) - 1
        i_late = a + np.searchsorted(mm, 1230) - 1
        if i7 - a < 300 or i_late <= i7:
            continue
        nday += 1
        # ---------- asia fake
        ahi, alo = ctx.h[a:i7].max(), ctx.l[a:i7].min()
        for tf in ("5", "15"):
            B = G[tf].get(day, EMPTY)
            sel = B[(B["lm"] >= 420) & (B["lm"] < 660)]
            for buf in (0.0, 0.1):
                done = set()
                ext_hi, ext_lo = ahi, alo
                for _, r in sel.iterrows():
                    ext_hi, ext_lo = max(ext_hi, r.high), min(ext_lo, r.low)
                    A = a15.asof(r.name) if buf else 0.0
                    i0 = idx_at(r.close_t)
                    if -1 not in done and r.high > ahi and r.close < ahi and r.close > alo:
                        emit("asia", "m%s_b%g" % (tf, buf), ctx, i0, -1, r.close, ext_hi + buf * A, alo, i_eod, i_late)
                        done.add(-1)
                    if 1 not in done and r.low < alo and r.close > alo and r.close < ahi:
                        emit("asia", "m%s_b%g" % (tf, buf), ctx, i0, 1, r.close, ext_lo - buf * A, ahi, i_eod, i_late)
                        done.add(1)
        # ---------- london ORB
        for h0, ia, ib in ((7, i7, i8), (8, i8, i9)):
            if ib - ia < 50:
                continue
            rhi, rlo = ctx.h[ia:ib].max(), ctx.l[ia:ib].min()
            for tf in ("5", "15"):
                B = G[tf].get(day, EMPTY)
                sel = B[(B["lm"] >= (h0 + 1) * 60) & (B["lm"] < 660)]
                for sv in ("rng", "mid"):
                    for _, r in sel.iterrows():
                        side = 1 if r.close > rhi else (-1 if r.close < rlo else 0)
                        if side:
                            stop = (rlo if side == 1 else rhi) if sv == "rng" else (rhi + rlo) / 2
                            emit("lorb", "h%d_m%s_%s" % (h0, tf, sv), ctx, idx_at(r.close_t), side, r.close, stop, np.nan, i_eod, i_late)
                            break
        # ---------- PDH/PDL sweep (pdl) і пробій (pdb)
        nd = nyday[i8]
        if nd in dhl.index and not np.isnan(dhl.at[nd, "phi"]):
            phi, plo = dhl.at[nd, "phi"], dhl.at[nd, "plo"]
            for tf in ("15", "60"):
                B = G[tf].get(day, EMPTY)
                sel = B[(B["lm"] >= 420) & (B["lm"] < 1020)]
                done, doneb = set(), set()
                ehi, elo = -1e9, 1e9
                for _, r in sel.iterrows():
                    if r.high > phi:
                        ehi = max(ehi, r.high)
                    if r.low < plo:
                        elo = min(elo, r.low)
                    i0 = idx_at(r.close_t)
                    if -1 not in done and r.high > phi and r.close < phi:
                        emit("pdl", "m%s" % tf, ctx, i0, -1, r.close, ehi, plo, i_eod, i_late)
                        done.add(-1)
                    if 1 not in done and r.low < plo and r.close > plo:
                        emit("pdl", "m%s" % tf, ctx, i0, 1, r.close, elo, phi, i_eod, i_late)
                        done.add(1)
                    A = tfs["60"]["atr"].asof(r.name)
                    if 1 not in doneb and r.close > phi and r.open <= phi:
                        emit("pdb", "m%s" % tf, ctx, i0, 1, r.close, r.close - A, np.nan, i_eod, i_late)
                        doneb.add(1)
                    if -1 not in doneb and r.close < plo and r.open >= plo:
                        emit("pdb", "m%s" % tf, ctx, i0, -1, r.close, r.close + A, np.nan, i_eod, i_late)
                        doneb.add(-1)
    print("DAYS", nday, "t", round(time.time() - t0), flush=True)

    # ---------- RSI2 pullback у тренді H4
    B = tfs["15"].copy()
    h4 = bars(m1, "240min")
    h4["ema"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["close_t"] = h4.index + pd.Timedelta(hours=4)
    tr = pd.Series(np.sign(h4["close"] - h4["ema"]).to_numpy(), index=h4["close_t"])
    B["trend"] = tr.reindex(B["close_t"], method="ffill").to_numpy()
    d = B["close"].diff()
    up, dn = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    B["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    B["sma5"] = B["close"].rolling(5).mean()
    cl, sma = B["close"].to_numpy(), B["sma5"].to_numpy()
    busy = pd.Timestamp("2000-01-01", tz="UTC")
    rows = B[(B["lm"] >= 420) & (B["lm"] < 1020)]
    for k, (ts, r) in enumerate(rows.iterrows()):
        if ts < busy or np.isnan(r.atr) or np.isnan(r.trend):
            continue
        side = 1 if (r.trend > 0 and r.rsi < 10) else (-1 if (r.trend < 0 and r.rsi > 90) else 0)
        if not side:
            continue
        j = B.index.get_loc(ts)
        # вихід за SMA5: перша наступна M15, що закрилась за SMA5
        jj = j + 1
        while jj < len(B) and jj < j + 40 and not ((cl[jj] > sma[jj]) if side == 1 else (cl[jj] < sma[jj])):
            jj += 1
        jj = min(jj, len(B) - 1)
        i0 = idx_at(r.close_t)
        day_loc = B["ld"].iloc[j]
        if day_loc not in DR:
            continue
        da, db = DR[day_loc]
        i_eod = da + np.searchsorted(lm[da:db], 990) - 1
        i_late = da + np.searchsorted(lm[da:db], 1230) - 1
        stop = r.close - side * 1.5 * r.atr
        # struct: ціна закриття на jj — ставимо як ціль лише якщо в бік угоди; інакше рахуємо вихід ринком нижче
        ijj = idx_at(B["close_t"].iloc[jj])
        res = ctx.path(i0, side, r.close, stop, np.nan, i_eod, i_late)
        if res is None:
            continue
        vals, risk = res
        hh, ll2 = ctx.h[i0:ijj + 1], ctx.l[i0:ijj + 1]
        sk = first(ll2 <= stop) if side == 1 else first(hh >= stop)
        vals[4] = (-1.0 if sk >= 0 else side * (ctx.c[min(ijj, ctx.n - 1)] - r.close) / risk) - ctx.cost / risk
        print("PT|rsi2|m15|%s|%d|%.1f|%s" % (ctx.t[i0].strftime("%Y-%m-%d %H:%M"), side, risk / 1e-4,
                                             "|".join("nan" if np.isnan(v) else "%.3f" % v for v in vals)))
        busy = B["close_t"].iloc[jj]
    print("RSI2 done t", round(time.time() - t0), flush=True)

    # ---------- Donchian H1 у бік EMA200, трейлінг Chandelier 2.5 ATR
    H = tfs["60"].copy()
    H["ema"] = H["close"].ewm(span=200, adjust=False).mean()
    H["dhi"], H["dlo"] = H["high"].rolling(20).max().shift(), H["low"].rolling(20).min().shift()
    hl_ = H.index.tz_convert("Europe/London")
    H["fri_end"] = (hl_.dayofweek == 4) & (hl_.hour >= 20)
    Ho, Hh, Hl, Hc, Ha = (H[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    E, DH, DL, FE = H["ema"].to_numpy(), H["dhi"].to_numpy(), H["dlo"].to_numpy(), H["fri_end"].to_numpy()
    j = 220
    while j < len(H) - 2:
        side = 1 if (Hc[j] > DH[j] and Hc[j] > E[j]) else (-1 if (Hc[j] < DL[j] and Hc[j] < E[j]) else 0)
        if not side or np.isnan(Ha[j]) or FE[j]:
            j += 1
            continue
        e = Hc[j]
        risk = 2.5 * Ha[j]
        stop = e - side * risk
        ext = e
        fixed = {tp: None for tp in TPS}
        res_tr = None
        mfe = 0.0
        k = j + 1
        while k < len(H):
            lo, hi = (Hl[k], Hh[k]) if side == 1 else (-Hh[k], -Hl[k])
            fav = (hi - e * side) / risk
            hit_stop_fixed = (Hl[k] <= e - risk) if side == 1 else (Hh[k] >= e + risk)
            for tp in TPS:
                if fixed[tp] is None:
                    if hit_stop_fixed:
                        fixed[tp] = -1.0
                    elif fav >= tp:
                        fixed[tp] = tp
            trail_hit = (Hl[k] <= stop) if side == 1 else (Hh[k] >= stop)
            if trail_hit and res_tr is None:
                res_tr = side * (stop - e) / risk
            if res_tr is None:
                mfe = max(mfe, fav)
            if FE[k] and res_tr is None:
                res_tr = side * (Hc[k] - e) / risk
            if res_tr is None:
                ext = max(ext, Hh[k]) if side == 1 else min(ext, Hl[k])
                ns = ext - side * 2.5 * Ha[k]
                stop = max(stop, ns) if side == 1 else min(stop, ns)
            if res_tr is not None and all(v is not None for v in fixed.values()):
                break
            if FE[k]:
                for tp in TPS:
                    if fixed[tp] is None:
                        fixed[tp] = side * (Hc[k] - e) / risk
                if res_tr is None:
                    res_tr = side * (Hc[k] - e) / risk
                break
            k += 1
        if res_tr is None:
            break
        cr = ACOST[sym] / risk
        vals = [fixed[tp] - cr for tp in TPS] + [res_tr - cr, np.nan, np.nan, mfe]
        print("PT|don|h1|%s|%d|%.1f|%s" % (H["close_t"].iloc[j].strftime("%Y-%m-%d %H:%M"), side, risk / 1e-4,
                                           "|".join("nan" if np.isnan(v) else "%.3f" % v for v in vals)))
        j = k + 1
    print("END", sym, "t", round(time.time() - t0), flush=True)
