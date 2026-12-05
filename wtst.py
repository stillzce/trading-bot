"""Гіпотеза Богдана (05.12): WaveTrend + Supertrend, супровід від M1 угору.
Режим wtst:SYM[:днів] (за замовч. 730 днів).
Вхід (на ТФ сигналу S з M1…H1): WT1 ≥ 60 («перехай») → чекаємо, поки Supertrend(10,3) S перевернеться вниз → шорт
на закритті цієї свічки; стоп — за екстремумом (макс. high від моменту WT ≥ 60 до входу). Лонг дзеркально (WT1 ≤ −60).
Один вхід на один екстремум.
Супровід (повна версія): ведемо по M1. Якщо на ТФ (M1, M3, …, не вище S) WT дав протилежний «діп» (для шорта WT ≤ −60),
супровід переходить на найстарший такий ТФ. Вихід: на ТФ супроводу після його «діпу» Supertrend перевернувся проти нас;
або FVG у наш бік на ТФ супроводу, що з'явився після входу, перекрили закриттям; або стоп.
Варіанти: full, nofvg, cap60 (супровід може піднятись до H1), st_s (вихід по розвороту Supertrend ТФ сигналу), r2 (тейк 2R)."""
import json
import time

import numpy as np
import pandas as pd

TFS = [1, 3, 5, 15, 30, 60]
FEES = (0.001, 0.0004)
MAXH = 3 * 1440


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def tf_arrays(m1, tf):
    if tf == 1:
        b = m1
    else:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    ap = (h + l + c) / 3
    esa = ema(ap, 10)
    d = ema(np.abs(ap - esa), 10)
    ci = np.nan_to_num((ap - esa) / np.where(d > 0, 0.015 * d, np.nan))
    wt1 = ema(ci, 21)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = rma(tr, 10)
    hl2 = (h + l) / 2
    ub, lb = hl2 + 3 * atr, hl2 - 3 * atr
    st = np.ones(len(c), np.int8)
    fu, fl, dr = ub[0], lb[0], 1
    for i in range(1, len(c)):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if dr == 1 and c[i] < fl:
            dr = -1
        elif dr == -1 and c[i] > fu:
            dr = 1
        st[i] = dr
    # хвилина закриття кожного бару (індекс останньої хвилинки бару в m1)
    end_t = b.index + pd.Timedelta(minutes=tf) - pd.Timedelta(minutes=1)
    iend = m1.index.searchsorted(end_t, side="right") - 1
    return dict(o=o, h=h, l=l, c=c, wt=wt1, st=st, iend=iend, t=b.index, atr14=rma(tr, 14))


def entries(A, S):
    """Входи на ТФ S: (бар k, сторона, ціна, стоп)."""
    out = []
    armed, ext = 0, np.nan
    wt, st, h, l, c = A["wt"], A["st"], A["h"], A["l"], A["c"]
    for k in range(30, len(c)):
        if wt[k] >= 60:
            if armed != -1:
                armed, ext = -1, h[k]
        elif wt[k] <= -60:
            if armed != 1:
                armed, ext = 1, l[k]
        if armed == -1:
            ext = max(ext, h[k])
            if st[k] == -1 and st[k - 1] == 1 and ext > c[k]:
                out.append((k, -1, c[k], ext))
                armed = 0
        elif armed == 1:
            ext = min(ext, l[k])
            if st[k] == 1 and st[k - 1] == -1 and ext < c[k]:
                out.append((k, 1, c[k], ext))
                armed = 0
    return out


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    import mtffeat
    now = pd.Timestamp.now(tz="UTC")
    m1, _, _ = mtffeat.load(sym, now - pd.Timedelta(days=days + 10), now, now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")][["open", "high", "low", "close"]]
    n = len(m1)
    H, L, C = m1.high.to_numpy(), m1.low.to_numpy(), m1.close.to_numpy()
    A = {tf: tf_arrays(m1, tf) for tf in TFS + [240]}
    # WT останнього закритого бару кожного ТФ на кожній хвилині — для каскадної інвалідації (ідея Богдана 05.12)
    WTM = {}
    for tf, a in A.items():
        arr = np.full(n, np.nan, np.float32)
        ie = a["iend"]
        ok = ie >= 0
        arr[ie[ok]] = a["wt"][ok]
        WTM[tf] = pd.Series(arr).ffill().to_numpy()
    # на кожній хвилині — які ТФ закрили бар і який номер бару
    closes = {}
    for tf in TFS:
        for k, i in enumerate(A[tf]["iend"]):
            if i >= 0:
                closes.setdefault(int(i), []).append((tf, k))
    t_cut = now - pd.Timedelta(days=days)
    print("DATA", sym, n, m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)

    def sim(side, i0, e, stop, S, var):
        R = abs(e - stop)
        cap = 60 if var == "cap60" else S
        mg = 1
        dip = set()
        fvg = []  # (tf, lo, hi) у наш бік після входу
        j = i0
        while j < min(n - 1, i0 + MAXH):
            j += 1
            if (side == -1 and H[j] >= stop) or (side == 1 and L[j] <= stop):
                return -1.0, j
            if var == "r2":
                if (side == -1 and L[j] <= e - 2 * R) or (side == 1 and H[j] >= e + 2 * R):
                    return 2.0, j
                continue
            for tf, k in closes.get(j, ()):
                a = A[tf]
                if var == "st_s":
                    if tf == S and a["st"][k] != a["st"][k - 1] and a["st"][k] == -side:
                        return side * (C[j] - e) / R, j
                    continue
                if k >= 2 and a["iend"][k - 2] > i0:
                    if side == -1 and a["h"][k] < a["l"][k - 2]:
                        fvg.append((tf, a["h"][k], a["l"][k - 2]))
                    if side == 1 and a["l"][k] > a["h"][k - 2]:
                        fvg.append((tf, a["h"][k - 2], a["l"][k]))
                if (side == -1 and a["wt"][k] <= -60) or (side == 1 and a["wt"][k] >= 60):
                    dip.add(tf)
                    if mg < tf <= cap:
                        mg = tf
                if tf != mg:
                    continue
                if var != "nofvg":
                    for (ft, lo, hi) in fvg:
                        if ft == mg and ((side == -1 and a["c"][k] > hi) or (side == 1 and a["c"][k] < lo)):
                            return side * (C[j] - e) / R, j
                if mg in dip and a["st"][k] != a["st"][k - 1] and a["st"][k] == -side:
                    return side * (C[j] - e) / R, j
        return side * (C[j] - e) / R, j

    VARS = ["full", "nofvg", "st_s", "r2"]
    sample = []
    for S in TFS:
      a = A[S]
      ent0 = [x for x in entries(a, S) if a["t"][x[0]] >= t_cut and a["iend"][x[0]] >= 0]
      # стоп: за екстремумом (ext) або k×ATR14 ТФ сигналу від ціни входу (ідея Богдана 05.12)
      higher = [t for t in TFS + [240] if t > S]
      for filt in ("none", "casc", "block", "casc_block"):
       # block: сигнал невалідний, якщо на будь-якому старшому ТФ WT у протилежній зоні (для лонга ≥ 60, для шорта ≤ −60)
       # need: до того ж хоча б один старший ТФ у тій самій зоні (для лонга ≤ −60 — «діп» старшого ТФ)
       def okf(k, sd):
           if filt == "none":
               return True
           i0 = int(a["iend"][k])
           w = [WTM[t][i0] for t in higher]
           # casc: старший ТФ теж у цій зоні (для лонга WT ≤ −60) → сигнал молодшого ТФ невалідний, грає старший
           if "casc" in filt and any(x == x and sd * x <= -60 for x in w):
               return False
           # block: старший ТФ у протилежній зоні
           if "block" in filt and any(x == x and sd * x >= 60 for x in w):
               return False
           return True
       entF = [x for x in ent0 if okf(x[0], x[1])]
       for smode in ("ext", "atr1.5"):
        if smode == "ext":
            ent = entF
        else:
            km = float(smode[3:])
            ent = [(k, sd, e, e - sd * km * a["atr14"][k]) for (k, sd, e, _) in entF]
        for var in VARS:
            rows = []
            busy = -1
            for (k, side, e, stop) in ent:
                i0 = int(a["iend"][k])
                if i0 <= busy:  # одна угода за раз на цьому ТФ
                    continue
                r, j = sim(side, i0, e, stop, S, var)
                busy = j
                rows.append((i0, side, r, abs(e - stop) / e, j - i0))
                if var == "nofvg" and smode == "ext" and filt == "casc" and S in (3, 5, 15) and i0 > n - 3 * 1440:
                    sample.append((S, str(m1.index[i0]), side, round(e, 1), round(stop, 1), str(m1.index[j]), round(r, 2)))
            if not rows:
                continue
            R_ = np.array([x[2] for x in rows])
            sp = np.array([x[3] for x in rows])
            half = np.array([x[0] for x in rows]) >= n // 2
            out = {"S": S, "filt": filt, "stop": smode, "var": var, "n": len(rows), "stop_med%": round(float(np.median(sp) * 100), 3),
                   "hold_med_min": int(np.median([x[4] for x in rows])), "longs": int(sum(1 for x in rows if x[1] == 1))}
            for fee in FEES:
                rf = R_ - fee / sp
                w = rf > 0
                out[f"f{fee}"] = [round(float(w.mean()), 3), round(float(rf.sum()), 1),
                                  round(float(rf[w].sum() / max(-rf[~w].sum(), 1e-9)), 2),
                                  round(float(rf[~half].sum()), 1), round(float(rf[half].sum()), 1)]
            w0 = R_ > 0
            out["nofee"] = [round(float(w0.mean()), 3), round(float(R_.sum()), 1), round(float(R_[w0].sum() / max(-R_[~w0].sum(), 1e-9)), 2)]
            # угоди зі стопом ≥ 0.3% (комісія менш вбивча)
            big = sp >= 0.003
            if big.sum() >= 20:
                rf = R_[big] - FEES[0] / sp[big]
                out["stop>=0.3%"] = [int(big.sum()), round(float((rf > 0).mean()), 3), round(float(rf.sum()), 1),
                                     round(float(rf[rf > 0].sum() / max(-rf[rf <= 0].sum(), 1e-9)), 2)]
            print("WTST", json.dumps(out, separators=(",", ":")), flush=True)
    for s in sample[-12:]:
        print("WTSAMPLE", json.dumps(s, ensure_ascii=False), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
