"""19.12 (4): сигнал «дно по ТФ + тригер» — п'ять нових кутів. Режим mtfst6:SYM:WHAT.
WHAT = sweep — перебір самого сигналу: зона WaveTrend ±53/60/70; тригер:
         st  — розворот Supertrend (множник 2/3/4),
         x   — перетин WT1/WT2 (як у WaveTrend BK),
         out — WT виходить із зони назад;
       для кожного сигналу — випадковий близнюк (та сама частка стопу, випадкова свічка ±2000). Друк AG.
WHAT = ctx — базовий сигнал (±60, ST 10/3) + нові ознаки контексту (друк SG):
         тижнева структура (тижневий контекст, позиція в діапазоні минулого тижня, зняття мінімуму тижня, від відкриття тижня),
         сесійна структура (зняття мінімуму попередньої сесії, напрям попередньої сесії, яка зараз сесія),
         режим ринку (ефективність руху на базовому ТФ і на D1, WT і Supertrend на D1, WT на W1),
         капітуляція (сплеск обсягу і розміру свічок на дні).
WHAT = crowd — те саме на крипті (Binance M1 з 2022) + натовп: лонг/шорт акаунтів, топ-трейдери, тейкери, OI, фандинг.
"""
import json

import numpy as np
import pandas as pd
from numba import njit

import mtfst2 as M
from mtfst3 import exits

TFS = M.TFS
VAR = ("tp2", "tp3", "st", "be_st", "fvg", "be_fvg", "ch3", "p1_fvg", "p2_fvg")


def tfd(m1, tf, mults=(3.0,)):
    b = m1 if tf == 1 else m1.resample(f"{tf}min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    v = b["volume"].to_numpy().astype(np.float64)
    ap = (h + l + c) / 3
    esa = M.ema(ap, 14)
    d = M.ema(np.abs(ap - esa), 14)
    ci = np.nan_to_num((ap - esa) / np.where(d > 0, 0.015 * d, np.nan))
    wt = M.ema(ci, 28)
    wt2 = pd.Series(wt).rolling(4, min_periods=1).mean().to_numpy()
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    a10 = M.rma(tr, 10)
    sts = {m: M.supertrend(h, l, c, a10, m) for m in mults}
    end_t = b.index + pd.Timedelta(minutes=tf) - pd.Timedelta(minutes=1)
    iend = (m1.index.searchsorted(end_t, side="right") - 1).astype(np.int64)
    return dict(h=h, l=l, c=c, v=v, tr=tr, wt=wt, wt2=wt2, st=sts, iend=iend, atr=M.rma(tr, 14))


@njit(cache=True)
def scan6(n, l1, h1, cbs, H, L, C, WT, TRG, side, lev):
    nt = len(cbs)
    cap = 300000
    out_i = np.empty(cap, np.int64); out_j = np.empty(cap, np.int64)
    out_e = np.empty(cap); out_s = np.empty(cap); out_a = np.empty(cap, np.int64)
    m = 0
    prev = np.full(nt, -1, np.int64)
    base = -1; ext = 0.0; armk = 0
    for i in range(n):
        if base >= 0:
            ext = min(ext, l1[i]) if side == 1 else max(ext, h1[i])
        for j in range(nt):
            k = cbs[j][i]
            if k == prev[j] or k < 30:
                prev[j] = k
                continue
            prev[j] = k
            w = WT[j][k] * side
            if w <= -lev and j > base:
                if base < 0:
                    ext = L[j][k] if side == 1 else H[j][k]
                else:
                    ext = min(ext, L[j][k]) if side == 1 else max(ext, H[j][k])
                base = j; armk = k
            if base == j and k > armk:
                if w >= lev or k - armk > 100:
                    base = -1
                elif TRG[j][k] == 1:
                    e = C[j][k]
                    if (e - ext) * side > 0 and m < cap:
                        out_i[m] = i; out_j[m] = j; out_e[m] = e; out_s[m] = ext; out_a[m] = armk; m += 1
                    base = -1
    return out_i[:m], out_j[:m], out_e[:m], out_s[:m], out_a[:m]


def _list(x):
    try:
        from numba.typed import List
        return List(x)
    except Exception:
        return list(x)


def prep(m1, mults=(3.0,)):
    D = [tfd(m1, tf, mults) for tf in TFS]
    ar = np.arange(len(m1))
    cbs = [(np.searchsorted(d["iend"], ar, side="right") - 1).astype(np.int64) for d in D]
    return D, cbs


def triggers(D, trig, mult, side):
    out = []
    for d in D:
        if trig == "st":
            s = d["st"][mult]
            t = ((s == side) & (np.r_[s[0], s[:-1]] == -side))
        elif trig == "x":
            a, b = d["wt"] * side, d["wt2"] * side
            t = (a > b) & (np.r_[a[0], a[:-1]] <= np.r_[b[0], b[:-1]])
        else:
            t = None
        out.append(t)
    return out


def signals(m1, D, cbs, side, lev, trig, mult):
    h1, l1 = m1["high"].to_numpy(), m1["low"].to_numpy()
    if trig == "out":
        T = []
        for d in D:
            w = d["wt"] * side
            T.append(((w > -lev) & (np.r_[w[0], w[:-1]] <= -lev)).astype(np.int8))
    else:
        T = [t.astype(np.int8) for t in triggers(D, trig, mult, side)]
    q = lambda k: _list([d[k] for d in D])
    return scan6(len(m1), l1, h1, _list(cbs), q("h"), q("l"), q("c"), q("wt"), _list(T), side, float(lev))


def load(sym):
    if sym.endswith("USDT"):
        import mtffeat
        now = pd.Timestamp.now(tz="UTC")
        m1, fund, met = mtffeat.load(sym, pd.Timestamp("2021-12-01", tz="UTC"), now, now)
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
        return m1[["open", "high", "low", "close", "volume", "tbq"]].astype(np.float64), fund, met
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    return m1.astype(np.float64), None, None


def costf(sym, e):
    return e * 0.0012 if sym.endswith("USDT") else M.COST[sym]


# ---------------------------------------------------------------- sweep
def run_sweep(sym, m1):
    D, cbs = prep(m1, (2.0, 3.0, 4.0))
    n = len(m1)
    split_t = m1.index[int(n * 0.7)]
    rng = np.random.default_rng(7)
    combos = [(lv, "st", m) for lv in (53, 60, 70) for m in (2.0, 3.0, 4.0)] + \
             [(lv, t, 3.0) for t in ("x", "out") for lv in (53, 60, 70)]
    for lv, trig, mult in combos:
        acc = {}
        for side in (1, -1):
            ii, jj, ee, ss, aa = signals(m1, D, cbs, side, lv, trig, mult)
            for i, j, e, s in zip(ii, jj, ee, ss):
                d = D[j]
                st = d["st"][mult]
                k = int(cbs[j][i]); R = abs(e - s)
                cst = costf(sym, e)
                sig = exits(d["h"], d["l"], d["c"], st, d["atr"], k, e, s, side, 200) - cst / R
                lo_, hi_ = max(30, k - 2000), min(len(d["c"]) - 2, k + 2000)
                if hi_ <= lo_:
                    continue
                k2 = int(rng.integers(lo_, hi_)); e2 = d["c"][k2]; s2 = e2 - side * (R / e) * e2
                rnd = exits(d["h"], d["l"], d["c"], st, d["atr"], k2, e2, s2, side, 200) - costf(sym, e2) / abs(e2 - s2)
                te = int(m1.index[i] >= split_t)
                for key in ((te, "all"), (te, TFS[j])):
                    a = acc.setdefault(key, [[], [], []])
                    a[0].append(sig); a[1].append(rnd); a[2].append(cst / R)
        for (te, tf), (a, b, cr) in sorted(acc.items(), key=lambda x: (x[0][0], str(x[0][1]))):
            a, b = np.array(a), np.array(b)
            print("AG", json.dumps({"sym": sym, "lev": lv, "trig": trig, "mult": mult, "te": te, "tf": tf, "n": len(a),
                                    "cR": round(float(np.median(cr)), 3),
                                    "sig": [round(float(x), 3) for x in a.mean(0)],
                                    "rnd": [round(float(x), 3) for x in b.mean(0)]}, separators=(",", ":")), flush=True)


# ---------------------------------------------------------------- ctx / crowd
def struct_bias(o, h, l, c, look):
    n = len(c)
    raw = np.zeros(n, np.int8)
    for t in range(1, n):
        if c[t] > h[t - 1] or (l[t] < l[t - 1] and l[t - 1] < c[t] <= h[t - 1]):
            raw[t] = 1
        elif c[t] < l[t - 1] or (h[t] > h[t - 1] and l[t - 1] <= c[t] < h[t - 1]):
            raw[t] = -1
    bias = np.zeros(n, np.int8)
    for t in range(1, n):
        for b in range(1, look + 1):
            if t - b >= 0 and raw[t - b] != 0:
                bias[t] = raw[t - b]
                break
    return bias


def er(c, k, w):
    if k < w:
        return np.nan
    p = np.abs(np.diff(c[k - w:k + 1])).sum()
    return abs(c[k] - c[k - w]) / p if p > 0 else 0.0


def ctx_arrays(m1):
    idx = m1.index
    h1, l1, c1, o1 = (m1[k].to_numpy() for k in ("high", "low", "close", "open"))
    out = {}
    # тиждень (неділя-вечір відносимо до наступного тижня)
    wk = (idx + pd.Timedelta(hours=2)).to_period("W-SUN")
    wkey = wk.asi8 if hasattr(wk, "asi8") else np.asarray(wk.astype("int64"))
    g = pd.DataFrame({"o": o1, "h": h1, "l": l1, "c": c1, "k": wkey})
    W = g.groupby("k").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    wb = struct_bias(W.o.to_numpy(), W.h.to_numpy(), W.l.to_numpy(), W.c.to_numpy(), 3)
    W["bias"] = wb  # bias[t] — з тижнів до t
    W["pwh"] = W.h.shift(1); W["pwl"] = W.l.shift(1)
    tr = (W.h - W.l)
    W["awr"] = tr.rolling(8).mean().shift(1)
    m = W.reindex(wkey)
    for k in ("bias", "pwh", "pwl", "awr", "o"):
        out["w_" + k] = m[k].to_numpy()
    # сесії: 0 Азія 00-07, 1 Лондон 07-12, 2 Нью-Йорк 12-21, 3 вечір 21-24
    hr = idx.hour.to_numpy()
    ses = np.where(hr < 7, 0, np.where(hr < 12, 1, np.where(hr < 21, 2, 3)))
    sid = np.r_[0, np.cumsum(ses[1:] != ses[:-1])]
    S = pd.DataFrame({"o": o1, "h": h1, "l": l1, "c": c1, "s": sid}).groupby("s").agg(
        o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    S["ph"] = S.h.shift(1); S["pl"] = S.l.shift(1); S["pdir"] = np.sign(S.c - S.o).shift(1)
    ms = S.reindex(sid)
    out["s_ph"], out["s_pl"], out["s_pdir"] = ms.ph.to_numpy(), ms.pl.to_numpy(), ms.pdir.to_numpy()
    out["ses"] = ses
    # D1 і W1 індикатори
    dd = m1.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    out["D"] = tfd_bars(dd, idx, 1440)
    ww = m1.resample("W-SUN", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    out["W"] = tfd_bars(ww, idx, 10080)
    trd = np.maximum(dd.high - dd.low, 0).to_numpy()
    adr = pd.Series(trd).rolling(14).mean().shift(1).to_numpy()
    dpos = idx.floor("1D")
    out["adr"] = pd.Series(adr, index=dd.index).reindex(dpos).to_numpy()
    return out


def tfd_bars(b, idx, minutes):
    h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    ap = (h + l + c) / 3
    esa = M.ema(ap, 14)
    d = M.ema(np.abs(ap - esa), 14)
    ci = np.nan_to_num((ap - esa) / np.where(d > 0, 0.015 * d, np.nan))
    wt = M.ema(ci, 28)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    st = M.supertrend(h, l, c, M.rma(tr, 10), 3.0)
    # остання ЗАКРИТА свічка на хвилині i
    # УВАГА: не через asi8 — у pandas 3 одиниця індексу може бути не ns (була помилка «зазирання в майбутнє»)
    end_t = b.index + pd.Timedelta(minutes=minutes)
    ptr = end_t.searchsorted(idx + pd.Timedelta(minutes=1), side="right") - 1
    return dict(c=c, wt=wt, st=st, ptr=ptr)


def crowd_arrays(m1, fund, met):
    idx = m1.index
    out = {}
    if met is not None and len(met):
        mm = met.reindex(met.index.union(idx)).ffill().reindex(idx)
        for k in ("ls", "top_ls", "taker_ls", "oi"):
            out[k] = mm[k].to_numpy() if k in mm else np.full(len(idx), np.nan)
    if fund is not None and len(fund):
        out["fund"] = fund.reindex(fund.index.union(idx)).ffill().reindex(idx).to_numpy()
    v, tb = m1["volume"].to_numpy(), m1["tbq"].to_numpy() if "tbq" in m1 else None
    out["v"], out["tb"] = v, tb
    return out


def run_ctx(sym, m1, fund, met, crowd, rnd=False):
    rng = np.random.default_rng(5)
    D, cbs = prep(m1, (3.0,))
    n = len(m1)
    idx = m1.index
    c1, h1, l1 = m1["close"].to_numpy(), m1["high"].to_numpy(), m1["low"].to_numpy()
    X = ctx_arrays(m1)
    Cw = crowd_arrays(m1, fund, met) if crowd else None
    split_t = idx[int(n * 0.7)]
    for side in (1, -1):
        ii, jj, ee, ss, aa = signals(m1, D, cbs, side, 60, "st", 3.0)
        for i, j, e, s, armk in zip(ii, jj, ee, ss, aa):
            d = D[j]
            k = int(cbs[j][i])
            adr = X["adr"][i]
            if k < 520 or k > len(d["c"]) - 3 or not np.isfinite(adr) or adr <= 0 or not np.isfinite(X["w_pwl"][i]):
                continue
            R = abs(e - s)
            cst = costf(sym, e)
            orig = exits(d["h"], d["l"], d["c"], d["st"][3.0], d["atr"], k, e, s, side, 200) - cst / R
            pwh, pwl, awr = X["w_pwh"][i], X["w_pwl"][i], X["w_awr"][i]
            pwr = (c1[i] - pwl) / (pwh - pwl) if pwh > pwl else 0.5
            if side == -1:
                pwr = 1 - pwr
            lo_ext = pwl if side == 1 else pwh
            sw_pw = int((s - lo_ext) * side < 0 < (e - lo_ext) * side)
            sl_ = X["s_pl"][i] if side == 1 else X["s_ph"][i]
            sw_ps = int(np.isfinite(sl_) and (s - sl_) * side < 0 < (e - sl_) * side)
            Dd, Wd = X["D"], X["W"]
            pd_, pw_ = Dd["ptr"][i], Wd["ptr"][i]
            if pd_ < 30 or pw_ < 30:
                continue
            a0 = max(0, int(armk) - 1)
            vb = d["v"]; trb = d["tr"]
            vbase = np.mean(vb[max(0, a0 - 100):a0]) if a0 > 5 else np.nan
            f = {"w_bias": int(X["w_bias"][i] * side), "pwr": round(float(pwr), 2), "sw_pw": sw_pw,
                 "w_open": round(float((c1[i] - X["w_o"][i]) * side / awr), 2) if np.isfinite(awr) and awr > 0 else None,
                 "sw_ps": sw_ps, "s_pdir": int(np.nan_to_num(X["s_pdir"][i]) * side), "ses": int(X["ses"][i]),
                 "er_b": round(float(er(d["c"], k, 50)), 3), "er_d": round(float(er(Dd["c"], pd_, 20)), 3),
                 "wt_d": round(float(Dd["wt"][pd_] * side), 1), "st_d": int(Dd["st"][pd_] * side),
                 "wt_w": round(float(Wd["wt"][pw_] * side), 1),
                 "vcap": round(float(vb[a0:k + 1].max() / vbase), 2) if vbase and vbase > 0 else None,
                 "trcap": round(float(trb[a0:k + 1].max() / d["atr"][a0]), 2) if d["atr"][a0] > 0 else None,
                 "blen": int(k - armk), "hr": int(idx[i].hour), "R_adr": round(float(R / adr), 3), "cR": round(cst / R, 3),
                 "atr_reg": round(float(d["atr"][k] / np.mean(d["atr"][k - 500:k])), 2)}
            if crowd:
                def lg(key):
                    a = Cw.get(key)
                    if a is None or not np.isfinite(a[i]) or a[i] <= 0:
                        return None
                    return round(float(np.log(a[i]) * side), 3)
                f.update({"ls": lg("ls"), "top_ls": lg("top_ls"), "taker_ls": lg("taker_ls")})
                oi = Cw.get("oi")
                if oi is not None:
                    for lab, back in (("oi_1h", 60), ("oi_24h", 1440)):
                        q = oi[i - back] if i >= back else np.nan
                        f[lab] = round(float((oi[i] / q - 1) * 100), 2) if np.isfinite(q) and q > 0 and np.isfinite(oi[i]) else None
                fu = Cw.get("fund")
                f["fund"] = round(float(fu[i] * side * 1e4), 2) if fu is not None and np.isfinite(fu[i]) else None
                tb, v = Cw["tb"], Cw["v"]
                if tb is not None:
                    a = max(0, i - 60)
                    vv = v[a:i + 1].sum()
                    f["delta60"] = round(float((2 * tb[a:i + 1].sum() - vv) / vv * side), 3) if vv > 0 else None
            row = {"tf": TFS[j], "s": side, "te": int(idx[i] >= split_t), "t": str(idx[i])[:16],
                   "orig": [round(float(x), 3) for x in orig], "f": f}
            print("SG", json.dumps(row, separators=(",", ":")))
            if rnd:
                for _ in range(3):
                    lo_, hi_ = max(520, k - 2000), min(len(d["c"]) - 3, k + 2000)
                    if hi_ <= lo_:
                        break
                    k2 = int(rng.integers(lo_, hi_)); i2 = int(d["iend"][k2])
                    p2d, p2w = Dd["ptr"][i2], Wd["ptr"][i2]
                    if p2d < 30 or p2w < 30:
                        continue
                    e2 = d["c"][k2]; s2 = e2 - side * (R / e) * e2
                    o2 = exits(d["h"], d["l"], d["c"], d["st"][3.0], d["atr"], k2, e2, s2, side, 200) - costf(sym, e2) / abs(e2 - s2)
                    print("RG", json.dumps({"tf": TFS[j], "s": side, "te": int(idx[i2] >= split_t), "t": str(idx[i2])[:16],
                                            "orig": [round(float(x), 3) for x in o2],
                                            "f": {"st_d": int(Dd["st"][p2d] * side), "wt_w": round(float(Wd["wt"][p2w] * side), 1),
                                                  "er_d": round(float(er(Dd["c"], p2d, 20)), 3), "cR": round(costf(sym, e2) / abs(e2 - s2), 3),
                                                  "hr": int(idx[i2].hour)}}, separators=(",", ":")))


def run(arg):
    p = arg.split(":")
    sym, what = p[0], (p[1] if len(p) > 1 else "sweep")
    m1, fund, met = load(sym)
    print("DATA", sym, what, len(m1), m1.index[0], m1.index[-1], flush=True)
    if what == "sweep":
        run_sweep(sym, m1)
    else:
        run_ctx(sym, m1, fund, met, crowd=sym.endswith("USDT"), rnd=(what == "ctxr"))
