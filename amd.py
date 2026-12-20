"""20.12: AMD / ICT Power of 3 — бек-тест. Режим amd:SYM.
Правила (зведені з описів ICT PO3 / Judas swing):
  Накопичення A: діапазон Азії 19:00–00:00 за Нью-Йорком (попередній вечір).
  Маніпуляція M: в «кілзоні» ціна знімає лоу Азії (для лонга) / хай Азії (для шорта).
     kz = lon (02:00–05:00 NY, Лондон) або wide (00:00–08:00 NY).
  Розподіл D: вхід після підтвердження розвороту, не пізніше 11:00 NY:
     rc   — свічка M5 закрилась назад усередині діапазону Азії;
     mss  — зміна структури: закриття M5 вище максимуму 6 свічок перед мінімумом маніпуляції;
     fvg  — після mss лімітка на верхній край останнього бичачого FVG, що утворився на розвороті.
  Якщо до входу знято протилежний бік Азії — сетап скасовується.
  Стоп = екстремум маніпуляції ± спред. Цілі: opp (протилежний бік Азії), 2R, 3R, eod (закриття о 16:00 NY).
  Будь-яка угода закривається о 16:00 NY. Стоп перевіряється першим (M5). Витрати віднято.
Ознаки для фільтрів: mo — екстремум нижче опівнічного відкриття (для лонга) / вище (для шорта);
  ent_mo — вхід усе ще нижче (вище) опівнічного відкриття; dst — денний Supertrend у бік угоди; arng — діапазон Азії / ADR.
Контроль: на кожен сетап — випадкова свічка в тому ж вікні (02:00–11:00 NY), випадковий бік, той самий ризик у частках ціни.
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M

TGT = ("opp", "2R", "3R", "eod")


def costf(sym, px):
    return px * 0.0012 if sym.endswith("USDT") else M.COST[sym]


def walk(h, l, c, a, end, e, stop, side, targets):
    """від свічки a до end включно; повертає R для кожної цілі"""
    R = abs(e - stop)
    out = {}
    for name, tp in targets.items():
        r = None
        for k in range(a, end + 1):
            lo, hi = (l[k], h[k]) if side == 1 else (-h[k], -l[k])
            if lo <= stop * side:
                r = -1.0
                break
            if tp is not None and hi >= tp * side:
                r = (tp - e) * side / R
                break
        if r is None:
            r = (c[end] - e) * side / R
        out[name] = r
    return out


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    b = m1.resample("5min").agg(agg).dropna()
    print("DATA", sym, len(b), b.index[0], b.index[-1], flush=True)
    o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    ny = b.index.tz_convert("America/New_York")
    nyd = ny.normalize()
    mins = (ny.hour * 60 + ny.minute).to_numpy()
    # денний контекст (UTC-дні, закриті): ADR і Supertrend
    dd = m1.resample("1D").agg(agg).dropna()
    pc = dd.close.shift(1).fillna(dd.close)
    tr = np.maximum(dd.high - dd.low, np.maximum((dd.high - pc).abs(), (dd.low - pc).abs())).to_numpy()
    st = M.supertrend(dd.high.to_numpy(), dd.low.to_numpy(), dd.close.to_numpy(), M.rma(tr, 10), 3.0)
    adr = pd.Series(dd.high - dd.low).rolling(14).mean().to_numpy()
    dend = dd.index + pd.Timedelta(days=1)
    rng = np.random.default_rng(11)
    days = pd.unique(nyd)
    split_d = days[int(len(days) * 0.7)]
    pos = {d: i for i, d in enumerate(days)}
    # індекси свічок по днях NY
    day_id = pd.Index(nyd).map(pos).to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(day_id)) + 1]
    first = dict(zip(day_id[starts], starts))
    for di in range(1, len(days)):
        d = days[di]
        i0 = first.get(di)
        ip = first.get(di - 1)
        if i0 is None or ip is None:
            continue
        i1 = first.get(di + 1, len(c))
        # Азія: попередній день NY з 19:00
        asia = np.arange(ip, i0)[mins[ip:i0] >= 19 * 60]
        if len(asia) < 30:
            continue
        AH, AL = h[asia].max(), l[asia].min()
        today = np.arange(i0, i1)
        tm = mins[i0:i1]
        if len(today) < 150 or tm[0] > 30:
            continue
        MO = o[i0]
        ptr = dend.searchsorted(b.index[i0], side="right") - 1
        if ptr < 20 or not np.isfinite(adr[ptr]) or adr[ptr] <= 0:
            continue
        eod_i = today[tm < 16 * 60]
        if len(eod_i) == 0:
            continue
        eod = eod_i[-1]
        dl_mask = tm < 11 * 60
        cost = costf(sym, MO)
        for kz, (k0, k1) in (("lon", (120, 300)), ("wide", (0, 480))):
            sw = None
            for k in today[(tm >= k0) & (tm < k1)]:
                if l[k] < AL and h[k] > AH:
                    break
                if l[k] < AL:
                    sw = (k, 1); break
                if h[k] > AH:
                    sw = (k, -1); break
            if sw is None:
                continue
            ks, side = sw
            lvl = AL if side == 1 else AH
            opp = AH if side == 1 else AL
            ext = l[ks] if side == 1 else h[ks]
            kext = ks
            got = {}
            mss_k = None
            for k in range(ks, eod + 1):
                if mins[k] >= 11 * 60:
                    break
                # скасування: знято протилежний бік
                if (side == 1 and h[k] > AH) or (side == -1 and l[k] < AL):
                    break
                if (side == 1 and l[k] < ext) or (side == -1 and h[k] > ext):
                    ext = l[k] if side == 1 else h[k]
                    kext = k
                if "rc" not in got and (c[k] - lvl) * side > 0:
                    got["rc"] = (k, c[k], ext, False)
                ref = (h[max(0, kext - 6):kext].max() if side == 1 else l[max(0, kext - 6):kext].min()) if kext > 0 else None
                if mss_k is None and ref is not None and k > kext and (c[k] - ref) * side > 0:
                    mss_k = k
                    got["mss"] = (k, c[k], ext, False)
                    # FVG на розвороті між kext і k
                    fv = None
                    for j in range(k, kext + 1, -1):
                        if side == 1 and l[j] > h[j - 2]:
                            fv = l[j]; break
                        if side == -1 and h[j] < l[j - 2]:
                            fv = h[j]; break
                    if fv is not None:
                        for j in range(k + 1, eod + 1):
                            if mins[j] >= 11 * 60:
                                break
                            if (side == 1 and l[j] <= ext) or (side == -1 and h[j] >= ext):
                                break
                            if (side == 1 and l[j] <= fv) or (side == -1 and h[j] >= fv):
                                got["fvg"] = (j, fv, ext, True)
                                break
                if "rc" in got and "mss" in got:
                    break
            for trig, val in got.items():
                k, e, ext_t, is_lim = val
                stop = ext_t - side * cost
                R = abs(e - stop)
                if R <= 0 or (e - stop) * side <= 0:
                    continue
                a = k if is_lim else k + 1   # лімітка: перевіряємо ту ж свічку; ринок — з наступної
                tg = {"opp": opp if (opp - e) * side > 0 else None, "2R": e + side * 2 * R, "3R": e + side * 3 * R, "eod": None}
                res = walk(h, l, c, a, eod, e, stop, side, tg)
                if tg["opp"] is None:
                    res["opp"] = None
                rr = {kk: (round(v - cost / R, 3) if v is not None else None) for kk, v in res.items()}
                # контроль: випадкова свічка 02:00–11:00, випадковий бік, той самий ризик у частках
                cand = today[(tm >= 120) & (tm < 11 * 60)]
                kr = int(rng.choice(cand))
                sr = int(rng.choice([1, -1]))
                er_ = c[kr]; Rr = R / e * er_
                tr_ = {"opp": er_ + sr * abs(opp - e) / e * er_ if tg["opp"] is not None else None,
                       "2R": er_ + sr * 2 * Rr, "3R": er_ + sr * 3 * Rr, "eod": None}
                rres = walk(h, l, c, kr + 1, eod, er_, er_ - sr * Rr, sr, tr_)
                rrr = {kk: (round(v - cost / Rr, 3) if (v is not None and tr_[kk] is not None or kk == "eod") else None)
                       for kk, v in rres.items()}
                f = {"mo": int((MO - ext_t) * side > 0), "ent_mo": int((MO - e) * side > 0), "dst": int(st[ptr] * side),
                     "arng": round(float((AH - AL) / adr[ptr]), 3), "R_adr": round(float(R / adr[ptr]), 3),
                     "cR": round(cost / R, 3), "dow": int(d.dayofweek), "hr": int(mins[k] // 60)}
                print("TD", json.dumps({"sym": sym, "d": str(d)[:10], "kz": kz, "trig": trig, "s": side, "te": int(d >= split_d),
                                        "r": rr, "rnd": rrr, "f": f}, separators=(",", ":")))
