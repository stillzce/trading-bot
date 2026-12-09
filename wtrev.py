"""Звідки розвертається ціна на сигналах WaveTrend (дно/перехай)? Режим wtrev:SYM[:днів].
Сигнал на ТФ 15m/1H/4H: WT1 перетинає WT2 угору при WT1 ≤ −60 (лонг) / униз при WT1 ≥ 60 (шорт).
Екстремум — мінімум (максимум) останніх 10 барів до сигналу. Що було біля екстремуму:
  fvg4h / fvgD / fvgW — ціна зайшла в незакритий FVG старшого ТФ у наш бік;
  pd / pw / pm — зняли хай/лой попереднього дня / тижня / місяця і закрились назад;
  fr4h / frD — зняли останній підтверджений фрактал H4 / дня і закрились назад;
  air — нічого з цього («в повітрі»).
Результат: ціна пройшла 2 ATR від закриття сигналу раніше, ніж оновила екстремум (стоп за екстремумом).
Друкує WTR {...}."""
import json
import time

import numpy as np
import pandas as pd

SIG = (15, 60, 240)


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def ohlc(m1, rule, **kw):
    return m1.resample(rule, **kw).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def atr_of(b, n=14):
    h, l, c = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    return rma(tr, n)


def fvg_zones(b, rule_td):
    """Незакриті FVG: масиви (side, top, bot, t_active, t_dead). side 1 — бичачий (підтримка)."""
    h, l, c = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()
    a = atr_of(b)
    t_close = b.index + rule_td
    Z = []
    for k in range(2, len(c)):
        if l[k] > h[k - 2] and l[k] - h[k - 2] >= 0.2 * a[k]:
            top, bot = l[k], h[k - 2]
            dead = np.flatnonzero(c[k + 1:] < bot)
            Z.append((1, top, bot, t_close[k], t_close[k + 1 + dead[0]] if len(dead) else pd.Timestamp.max.tz_localize("UTC")))
        if h[k] < l[k - 2] and l[k - 2] - h[k] >= 0.2 * a[k]:
            top, bot = l[k - 2], h[k]
            dead = np.flatnonzero(c[k + 1:] > top)
            Z.append((-1, top, bot, t_close[k], t_close[k + 1 + dead[0]] if len(dead) else pd.Timestamp.max.tz_localize("UTC")))
    if not Z:
        return None
    s, tp, bt, ta, td = zip(*Z)
    return np.array(s), np.array(tp), np.array(bt), pd.DatetimeIndex(ta).asi8, pd.DatetimeIndex(td).asi8


def prev_level(b, rule_td, t, side):
    """Хай/лой останнього ЗАКРИТОГО бару (попередній день/тиждень/місяць) на момент t."""
    closed = b[b.index + rule_td <= t]
    if not len(closed):
        return np.nan
    return closed.low.iloc[-1] if side == 1 else closed.high.iloc[-1]


def fractals(b, rule_td):
    """Підтверджені фрактали (5 барів): час підтвердження, ціна."""
    h, l = b.high.to_numpy(), b.low.to_numpy()
    lo = (l == pd.Series(l).rolling(5, center=True).min().to_numpy())
    hi = (h == pd.Series(h).rolling(5, center=True).max().to_numpy())
    conf = (b.index + rule_td * 3).asi8  # бар фракталу + 2 бари справа закрились
    return conf[lo], l[lo], conf[hi], h[hi]


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    now = pd.Timestamp.now(tz="UTC")
    if sym.endswith("USDT"):
        import mtffeat
        m1, _, _ = mtffeat.load(sym, now - pd.Timedelta(days=days + 40), now, now)
    else:
        from wtx import load_any
        m1, _ = load_any(sym)
        m1 = m1[m1.index >= now - pd.Timedelta(days=days + 40)]
    m1 = m1[["open", "high", "low", "close"]]
    if len(p) > 2 and p[2] == "shuf":
        # фон: перемішані хвилинні свічки — структура ринку зникає, волатильність та сама
        rng = np.random.default_rng(7)
        o_, h_, l_, c_ = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
        prev = np.r_[o_[0], c_[:-1]]
        rel = np.c_[np.log(o_ / prev), np.log(h_ / prev), np.log(l_ / prev), np.log(c_ / prev)]
        rel = rel[rng.permutation(len(rel))]
        cc = c_[0] * np.exp(np.cumsum(rel[:, 3]))
        pv = np.r_[c_[0], cc[:-1]]
        m1 = pd.DataFrame({"open": pv * np.exp(rel[:, 0]), "high": pv * np.exp(rel[:, 1]), "low": pv * np.exp(rel[:, 2]),
                           "close": cc}, index=m1.index)
        sym = sym + "_shuf"
    t_start = m1.index[0] + pd.Timedelta(days=35)
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)
    H4, D = ohlc(m1, "4h"), ohlc(m1, "1D")
    W = ohlc(m1, "W-MON", closed="left", label="left")  # тиждень з понеділка, мітка — початок
    MO = ohlc(m1, "MS")
    td4, tdD, tdW = pd.Timedelta(hours=4), pd.Timedelta(days=1), pd.Timedelta(days=7)
    FZ = {"fvg4h": fvg_zones(H4, td4), "fvgD": fvg_zones(D, tdD), "fvgW": fvg_zones(W, tdW)}
    FR = {"fr4h": fractals(H4, td4), "frD": fractals(D, tdD)}
    mo_end = MO.index + pd.offsets.MonthBegin(1)

    for tf in SIG:
        b = ohlc(m1, f"{tf}min")
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        n = len(c)
        a = atr_of(b)
        ap = (h + l + c) / 3
        es = ema(ap, 10)
        dd = ema(np.abs(ap - es), 10)
        w1 = ema(np.nan_to_num((ap - es) / np.where(dd > 0, 0.015 * dd, np.nan)), 21)
        w2 = pd.Series(w1).rolling(4).mean().to_numpy()
        tclose = b.index + pd.Timedelta(minutes=tf)
        def get_flags(k, side):
            seg = slice(k - 9, k + 1)
            ke = (k - 9) + (int(np.argmin(l[seg])) if side == 1 else int(np.argmax(h[seg])))
            ext = l[ke] if side == 1 else h[ke]
            t_ext = int(b.index[ke].value)
            tc = tclose[k]
            flags = []
            # FVG старших ТФ: зона в наш бік, активна на момент екстремуму, екстремум зайшов у зону
            for nm, Z in FZ.items():
                if Z is None:
                    continue
                s, tp, bt, ta, tdd = Z
                m = (s == side) & (ta <= t_ext) & (tdd > int(tc.value))
                if side == 1:
                    m &= (ext <= tp) & (ext >= bt - (tp - bt))
                else:
                    m &= (ext >= bt) & (ext <= tp + (tp - bt))
                if m.any():
                    flags.append(nm)
            # зняття хаю/лою попереднього дня / тижня / місяця з поверненням
            for nm, B, rtd in (("pd", D, tdD), ("pw", W, tdW)):
                lv = prev_level(B, rtd, b.index[ke], side)
                if lv == lv and ((side == 1 and ext < lv < c[k]) or (side == -1 and ext > lv > c[k])):
                    flags.append(nm)
            closed_m = MO[mo_end <= b.index[ke]]
            if len(closed_m):
                lv = closed_m.low.iloc[-1] if side == 1 else closed_m.high.iloc[-1]
                if (side == 1 and ext < lv < c[k]) or (side == -1 and ext > lv > c[k]):
                    flags.append("pm")
            for nm, (clo, plo, chi, phi) in FR.items():
                ct, pp = (clo, plo) if side == 1 else (chi, phi)
                i = np.searchsorted(ct, t_ext, side="right") - 1
                if i >= 0:
                    lv = pp[i]
                    if (side == 1 and ext < lv < c[k]) or (side == -1 and ext > lv > c[k]):
                        flags.append(nm)
            return ext, flags

        rows = []
        for k in range(30, n - 1):
            if b.index[k] < t_start:
                continue
            up = w1[k] > w2[k] and w1[k - 1] <= w2[k - 1] and w1[k] <= -60
            dn = w1[k] < w2[k] and w1[k - 1] >= w2[k - 1] and w1[k] >= 60
            if not (up or dn):
                continue
            side = 1 if up else -1
            ext, flags = get_flags(k, side)
            # результат
            e = c[k]
            stop = ext - side * 0.1 * a[k]
            res = 0
            mfe = 0.0
            for j in range(k + 1, min(n, k + 200)):
                if (side == 1 and l[j] <= stop) or (side == -1 and h[j] >= stop):
                    res = -1
                    break
                mfe = max(mfe, side * ((h[j] if side == 1 else l[j]) - e) / a[k])
                if mfe >= 2:
                    res = 1
                    break
            rows.append((side, res, tuple(flags), int(b.index[k].year)))
        # підсумок
        out = {"sym": sym, "tf": tf, "n": len(rows)}
        R = np.array([r[1] for r in rows])
        out["base"] = round(float((R == 1).mean()), 3) if len(R) else None
        names = ["fvg4h", "fvgD", "fvgW", "pd", "pw", "pm", "fr4h", "frD"]
        for nm in names + ["air", "any_fvg", "any_sweep", "fvg+sweep"]:
            if nm == "air":
                m = np.array([len(r[2]) == 0 for r in rows])
            elif nm == "any_fvg":
                m = np.array([any(f.startswith("fvg") for f in r[2]) for r in rows])
            elif nm == "any_sweep":
                m = np.array([any(not f.startswith("fvg") for f in r[2]) for r in rows])
            elif nm == "fvg+sweep":
                m = np.array([any(f.startswith("fvg") for f in r[2]) and any(not f.startswith("fvg") for f in r[2]) for r in rows])
            else:
                m = np.array([nm in r[2] for r in rows])
            if len(m) and m.sum():
                out[nm] = [int(m.sum()), round(float(m.mean()), 3), round(float((R[m] == 1).mean()), 3),
                           round(float(((R == 1) & m).sum() / max((R == 1).sum(), 1)), 3)]
        # по кількості причин
        cnt = np.array([len(r[2]) for r in rows])
        out["by_count"] = {int(x): [int((cnt == x).sum()), round(float((R[cnt == x] == 1).mean()), 3)] for x in sorted(set(cnt)) if (cnt == x).sum() >= 10}
        # фон: як часто ті самі «причини» є в будь-який момент (кожен 7-й бар, обидві сторони)
        bg = []
        for k in range(30, n - 1, 7):
            if b.index[k] < t_start:
                continue
            for sd_ in (1, -1):
                bg.append(get_flags(k, sd_)[1])
        out["bg"] = {nm: round(float(np.mean([(nm in f) if nm != "air" else (len(f) == 0) for f in bg])), 3) for nm in names + ["air"]}
        out["bg"]["any_fvg"] = round(float(np.mean([any(x.startswith("fvg") for x in f) for f in bg])), 3)
        out["bg"]["any_sweep"] = round(float(np.mean([any(not x.startswith("fvg") for x in f) for f in bg])), 3)
        print("WTR", json.dumps(out, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
