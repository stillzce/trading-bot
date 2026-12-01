"""Дослідження живої MTF-системи: ознаки кожної угоди на вході + альтернативні виходи. Режим mtffeat:SYM:YEAR.
Логіка входів/виходів — копія mtf.run_variant (як живий бот), лише додатково зберігає ланцюжок ТФ і FVG сигналу.
Нічого в боті не змінює."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import mtf
from mtf import TFS, Engine
from bt4 import resample
from bt7 import session_table_crypto, FEE
from turtlebig import URL
from turtleflow import get_rows, fl


def load(sym, frm, to, now):
    last_full = now.to_period("M").to_timestamp().tz_localize("UTC")
    urls, m = [], frm
    while m < min(to, last_full):
        urls.append(f"{URL}/monthly/klines/{sym}/1m/{sym}-1m-{m:%Y-%m}.zip")
        m += pd.DateOffset(months=1)
    if to > last_full:
        d = last_full
        while d < min(to, now.floor("D")):
            urls.append(f"{URL}/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip")
            d += pd.Timedelta(days=1)
    furls, m = [], frm.to_period("M").to_timestamp().tz_localize("UTC")
    while m < min(to, last_full):
        furls.append(f"{URL}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip")
        m += pd.DateOffset(months=1)
    mstart = max(frm, pd.Timestamp("2021-12-01", tz="UTC"))
    days = pd.date_range(mstart, min(to, now.floor("D") - pd.Timedelta(days=1)), freq="D") if mstart < to else []
    murls = [f"{URL}/daily/metrics/{sym}/{sym}-metrics-{x:%Y-%m-%d}.zip" for x in days]
    with ThreadPoolExecutor(24) as ex:
        k = list(ex.map(get_rows, urls))
        # місячний архів ще не опубліковано (перші дні місяця) → беремо денні файли цього місяця
        miss = []
        for u, p in zip(urls, k):
            if not p and "/monthly/" in u:
                mm0 = pd.Timestamp(u[-11:-4], tz="UTC")
                miss += [f"{URL}/daily/klines/{sym}/1m/{sym}-1m-{x:%Y-%m-%d}.zip"
                         for x in pd.date_range(mm0, mm0 + pd.DateOffset(months=1) - pd.Timedelta(days=1), freq="D")]
        k += list(ex.map(get_rows, miss))
        f = list(ex.map(get_rows, furls))
        mm = list(ex.map(get_rows, murls))
    rows = [r for p in k if p for r in p]
    m1 = pd.DataFrame([(int(fl(r[0])), fl(r[1]), fl(r[2]), fl(r[3]), fl(r[4]), fl(r[7]), fl(r[10])) for r in rows],
                      columns=["t", "open", "high", "low", "close", "volume", "tbq"])
    m1["t"] = pd.to_datetime(np.where(m1["t"] > 1e14, m1["t"] // 1000, m1["t"]), unit="ms", utc=True)
    m1 = m1.set_index("t").sort_index()
    m1 = m1[~m1.index.duplicated()]
    fr = [r for p in f if p for r in p]
    fund = pd.Series([fl(r[2]) for r in fr], index=pd.to_datetime([int(fl(r[0])) for r in fr], unit="ms", utc=True)).sort_index() \
        if fr else pd.Series(dtype=float)
    mr = [r for p in mm if p for r in p if len(r) >= 8]
    met = None
    if mr:
        met = pd.DataFrame([(r[0].strip('"'), fl(r[2]), fl(r[5]), fl(r[6]), fl(r[7])) for r in mr],
                           columns=["t", "oi", "top_ls", "ls", "taker_ls"])
        met["t"] = pd.to_datetime(met["t"], utc=True, errors="coerce")
        met = met.dropna(subset=["t"]).set_index("t").sort_index()
        met = met[~met.index.duplicated()]
    return m1, fund, met


def ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()


def run_variant_x(D, atr_at, bias_at):
    """Копія mtf.run_variant(…, 1.5, 'fvg', 'base', 1, 'trig', 'base', 0, '3m', True, '15m', True) + зони/FVG."""
    eng = Engine(1.5, "fvg", "trig", "3m", True, "15m")
    xeng = Engine(1.5, "fvg", "trig", "3m", False, None)
    ti = {tf: 0 for tf in TFS}
    a1 = D["1m"]
    tm = a1["t"]
    trades, pos = [], None
    for k in range(len(tm)):
        t = tm[k]
        closed = {}
        for tf in TFS:
            arr = D[tf]
            j = ti[tf]
            if j < len(arr["t"]) and arr["t"][j] <= t:
                ti[tf] = j + 1
                closed[tf] = (arr["h"][j], arr["l"][j], arr["c"][j], arr["w"][j])
        m1b = (a1["h"][k], a1["l"][k], a1["c"][k])
        at = atr_at(t)
        sig_now = eng.step(t, closed, m1b, at)
        x_now = xeng.step(t, closed, m1b, at)
        if pos is not None:
            lo = a1["l"][k] if pos["sg"] == 1 else a1["h"][k]
            if (pos["sg"] == 1 and lo <= pos["stop"]) or (pos["sg"] == -1 and lo >= pos["stop"]):
                pos.update(exit=pos["stop"], r=-1.0, how="стоп", t1=int(t), k1=k)
                trades.append(pos)
                pos = None
        if pos is not None:
            for sg, base, ftf, price, dno, _, _ in x_now + sig_now:
                if sg == -pos["sg"] and TFS.index(base) >= TFS.index(pos["base"]):
                    pos.update(exit=price, r=pos["sg"] * (price - pos["entry"]) / pos["R"], how="реверс", t1=int(t), k1=k)
                    trades.append(pos)
                    pos = None
                    break
        if pos is not None and t - pos["t0"] > 10 * 24 * 60:
            price = a1["c"][k]
            pos.update(exit=price, r=pos["sg"] * (price - pos["entry"]) / pos["R"], how="час", t1=int(t), k1=k)
            trades.append(pos)
            pos = None
        for sg, base, ftf, price, dno, zt, fvg in sig_now:
            if pos is not None:
                break
            if bias_at(t) != ("BULL" if sg == 1 else "BEAR"):
                continue
            stop = dno - sg * price * 0.0001
            R = sg * (price - stop)
            if R <= price * 0.0003:
                continue
            pos = {"sg": sg, "entry": price, "stop": stop, "R": R, "base": base, "ftf": ftf, "t0": int(t), "k0": k,
                   "zones": list(zt), "fvg": [float(fvg[0]), float(fvg[1])] if fvg else None}
    return trades


def run(arg):
    sym, year = arg.split(":")
    year = int(year)
    now = pd.Timestamp.now(tz="UTC")
    y0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
    y1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    t_start = time.time()
    m1, fund, met = load(sym, y0 - pd.DateOffset(months=1), y1 + pd.DateOffset(months=1), now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    print("DATA", sym, year, len(m1), "funding", len(fund), "metrics", 0 if met is None else len(met), flush=True)
    if len(m1) < 50000:
        return
    D = mtf.prep(m1[["open", "high", "low", "close", "volume"]])
    h1 = resample(m1[["open", "high", "low", "close", "volume"]], 60)
    sess = session_table_crypto(h1)
    s_start = sess["start"].values.astype("datetime64[m]").astype(np.int64)
    bias, pdh, pdl = sess["bias"].to_numpy(), sess["pdh"].to_numpy(), sess["pdl"].to_numpy()
    d15 = resample(m1[["open", "high", "low", "close", "volume"]], 15)
    atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
    t15 = D["15m"]["t"]

    def atr_at(t):
        k = int(np.searchsorted(t15, t, side="right")) - 1
        return atr15[k] if k >= 14 else None

    def sidx(t):
        return int(np.searchsorted(s_start, t, side="right")) - 1

    def bias_at(t):
        k = sidx(t)
        return bias[k] if 0 <= k < len(bias) else None

    EMA = {tf: ema(D[tf]["c"], 200) for tf in ("15m", "1H", "4H")}
    a1 = D["1m"]
    H, L, C = a1["h"], a1["l"], a1["c"]
    v = m1["volume"].to_numpy(); tb = m1["tbq"].to_numpy()
    csv, cstb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]
    tr = run_variant_x(D, atr_at, bias_at)
    a = int(y0.value // 60_000_000_000); b = int(y1.value // 60_000_000_000)

    def last(tf, t):
        return int(np.searchsorted(D[tf]["t"], t, side="right")) - 1

    def imb(k, n):
        lo = max(0, k + 1 - n)
        vv = csv[k + 1] - csv[lo]
        return (2 * (cstb[k + 1] - cstb[lo]) - vv) / vv if vv > 0 else np.nan

    def asof(s, ts):
        if s is None or len(s) == 0:
            return np.nan
        j = s.index.searchsorted(ts, side="right") - 1
        return float(s.iloc[j]) if j >= 0 else np.nan

    n = 0
    for x in tr:
        if not (a <= x["t0"] < b):
            continue
        n += 1
        sg, e, R, k0, k1, t = x["sg"], x["entry"], x["R"], x["k0"], x["k1"], x["t0"]
        ts = pd.Timestamp(t * 60_000_000_000, tz="UTC")
        at = atr_at(t) or np.nan
        f = {"sym": sym, "t0": t, "t1": x["t1"], "sg": sg, "base": x["base"], "ftf": x["ftf"], "how": x["how"],
             "r": round(x["r"], 4), "fee": round(FEE * e / R, 4)}
        zi = [TFS.index(z) for z in x["zones"]] or [TFS.index(x["base"])]
        f.update(base_i=TFS.index(x["base"]), ftf_i=TFS.index(x["ftf"]), nz=len(zi), zmin=min(zi), span=TFS.index(x["base"]) - min(zi),
                 risk_pct=R / e * 100, risk_atr=R / at, hour=ts.hour, dow=ts.dayofweek)
        if x["fvg"]:
            flo, fhi = sorted(x["fvg"])
            f.update(fvg_atr=(fhi - flo) / at, beyond_atr=((e - fhi) if sg == 1 else (flo - e)) / at)
        for tf in ("5m", "15m", "1H", "4H", "12H"):
            j = last(tf, t)
            w = D[tf]["w"]
            f[f"wt_{tf}"] = w[j] * sg if j >= 0 else np.nan
            f[f"wtd_{tf}"] = (w[j] - w[j - 1]) * sg if j >= 1 else np.nan
        for tf in ("15m", "1H", "4H"):
            j = last(tf, t)
            f[f"ema_{tf}"] = (C[k0] - EMA[tf][j]) * sg / at if j >= 0 else np.nan
        s = sidx(t)
        if 0 <= s < len(pdh):
            rng = pdh[s] - pdl[s]
            pos_ = (C[k0] - pdl[s]) / rng if rng > 0 else np.nan
            f.update(pd_pos=pos_ if sg == 1 else 1 - pos_,
                     room_pd=((pdh[s] - C[k0]) if sg == 1 else (C[k0] - pdl[s])) / at)
        for nm, nn in (("1h", 60), ("4h", 240), ("24h", 1440), ("7d", 10080)):
            lo = max(0, k0 - nn)
            hh, ll = H[lo:k0 + 1].max(), L[lo:k0 + 1].min()
            p = (C[k0] - ll) / (hh - ll) if hh > ll else np.nan
            f[f"rpos_{nm}"] = p if sg == 1 else 1 - p
            f[f"ret_{nm}"] = (C[k0] - C[lo]) * sg / at
        f["atr_pct"] = at / e * 100
        j15 = last("15m", t)
        f["atr_rel"] = at / np.nanmedian(atr15[max(0, j15 - 672):j15 + 1]) if j15 > 20 else np.nan
        vol15 = csv[k0 + 1] - csv[max(0, k0 - 14)]
        vol_d = (csv[k0 + 1] - csv[max(0, k0 - 1439)]) / 96
        f["vol15_rel"] = vol15 / vol_d if vol_d > 0 else np.nan
        for nm, nn in (("15m", 15), ("1h", 60), ("4h", 240), ("24h", 1440)):
            f[f"delta_{nm}"] = imb(k0, nn) * sg
        f["funding"] = asof(fund, ts) * sg * 1e4
        if met is not None and len(met):
            oi = met["oi"]
            o0 = asof(oi, ts)
            for nm, hh in (("1h", 1), ("4h", 4), ("24h", 24)):
                o1 = asof(oi, ts - pd.Timedelta(hours=hh))
                f[f"oi_{nm}"] = (o0 / o1 - 1) * 100 if o1 and o1 == o1 else np.nan
            for c in ("ls", "top_ls", "taker_ls"):
                val = asof(met[c], ts)
                f[c] = np.log(val) * sg if val and val > 0 else np.nan
        # шлях ціни всередині угоди (хвилинки від входу до виходу)
        hh, ll = H[k0 + 1:k1 + 1], L[k0 + 1:k1 + 1]
        fav = ((hh - e) if sg == 1 else (e - ll)) / R
        adv = ((e - ll) if sg == 1 else (hh - e)) / R
        r0 = x["r"]
        f["mfe"] = float(fav.max()) if len(fav) else 0.0
        f["mae"] = float(adv.max()) if len(adv) else 0.0
        f["hold_h"] = (x["t1"] - t) / 60
        f["t_mfe_h"] = float(np.argmax(fav)) / 60 if len(fav) else 0.0

        def after(level, back):
            """Дійшли до +level R, потім повернулись до +back R → вихід на back, інакше як було."""
            hit = np.flatnonzero(fav >= level)
            if not len(hit):
                return r0
            later = -adv[hit[0] + 1:]
            return back if len(later) and (later <= back).any() else r0
        f["x_be1"] = after(1, 0)
        f["x_be2"] = after(2, 0)
        f["x_lock1at2"] = after(2, 1)
        f["x_lock1at3"] = after(3, 1)
        f["x_lock2at4"] = after(4, 2)
        f["x_half2"] = 0.5 * 2 + 0.5 * r0 if f["mfe"] >= 2 else r0
        # трейлінг: після +2R стоп = найкраща ціна − 2·ATR15 (на вході)
        best, out = None, r0
        for i in range(len(fav)):
            if best is None and fav[i] >= 2:
                best = fav[i]
            if best is not None:
                best = max(best, fav[i])
                stopR = best - 2 * at / R
                if -adv[i] <= stopR:
                    out = stopR
                    break
        f["x_trail2"] = out
        print("TR", json.dumps({k: (None if isinstance(v_, float) and v_ != v_ else (round(v_, 4) if isinstance(v_, float) else v_))
                                for k, v_ in f.items()}, ensure_ascii=False, default=float), flush=True)
    print("DONE", sym, year, n, f"{time.time() - t_start:.0f}c", flush=True)
