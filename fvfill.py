"""Валідність FVG проти нас залежно від того, як його вже перекривали. Режим fvfill:SYM[:днів].
Зони: FVG ≥ 0.2 ATR(14) на ТФ 5/15/60/240, ведемо до 300 барів.
Кожен захід ціни в зону (візит) — подія; класифікуємо:
  номер візиту (1, 2, 3+); глибину цього бару: shallow (<50% зони), deep (≥50%, не до кінця),
  wick (тінню пройшли всю зону, але закриття не за нею); для повторних візитів — найглибше перекриття раніше.
Після закриття за зоною (пробито) — IFVG: перше повернення ціни в зону з іншого боку; чи тримає як протилежна зона.
«Тримає» = від закриття бару події ціна відходить на 1 ATR від зони раніше, ніж закриття за дальнім краєм.
Також угода від зони: стоп за дальнім краєм + 0.1 ATR, тейк 1R/2R. Друкує FVF {...}."""
import json
import time

import numpy as np
import pandas as pd

TFS = (5, 15, 60, 240)


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def outcome(h, l, c, k, side, top, bot, atr, n):
    """side = 1 — чекаємо рух угору (зона — підтримка), −1 — униз (опір)."""
    e = c[k]
    stop = (bot - 0.1 * atr) if side == 1 else (top + 0.1 * atr)
    R = side * (e - stop)
    if not R > 0:
        return None
    hold = 0
    r1 = r2 = None
    for j in range(k + 1, min(n, k + 300)):
        adv = l[j] <= stop if side == 1 else h[j] >= stop
        if r1 is None:
            r1 = -1.0 if adv else (1.0 if (h[j] >= e + R if side == 1 else l[j] <= e - R) else None)
        if r2 is None:
            r2 = -1.0 if adv else (2.0 if (h[j] >= e + 2 * R if side == 1 else l[j] <= e - 2 * R) else None)
        if hold == 0:
            if (side == 1 and h[j] >= e + atr) or (side == -1 and l[j] <= e - atr):
                hold = 1
            elif (side == 1 and c[j] < bot) or (side == -1 and c[j] > top):
                hold = -1
        if r1 is not None and r2 is not None and hold != 0:
            break
    return hold, (r1 or 0.0), (r2 or 0.0)


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    now = pd.Timestamp.now(tz="UTC")
    if sym.endswith("USDT"):
        import mtffeat
        m1, _, _ = mtffeat.load(sym, now - pd.Timedelta(days=days + 5), now, now)
    else:
        from wtx import load_any
        m1, _ = load_any(sym)
        m1 = m1[m1.index >= now - pd.Timedelta(days=days + 5)]
    if len(p) > 2 and p[2] == "shuf":
        # фон: перемішуємо хвилинні свічки (дохідність і форма), структура ринку зникає, волатильність та сама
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
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)
    for tf in TFS:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        h, l, c = (b[k].to_numpy() for k in ("high", "low", "close"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        ev = {}  # категорія → список (hold, r1, r2)

        def add(cat, k, side, top, bot):
            r = outcome(h, l, c, k, side, top, bot, atr[k], n)
            if r is not None:
                ev.setdefault(cat, []).append(r)

        zones = []  # dict
        for k in range(20, n):
            keep = []
            for z in zones:
                top, bot, dr = z["top"], z["bot"], z["dir"]
                if not z["broken"]:
                    if k > z["born"]:
                        inside = h[k] >= bot and l[k] <= top
                        if inside:
                            depth = ((h[k] - bot) if dr == -1 else (top - l[k])) / (top - bot)
                            if not z["in"]:
                                z["visits"] += 1
                                v = z["visits"]
                                broke_now = c[k] > top if dr == -1 else c[k] < bot
                                if not broke_now:
                                    cls = "shallow" if depth < 0.5 else ("deep" if depth < 1 else "wick")
                                    prev = z["maxd"]
                                    pcls = "-" if v == 1 else ("prev_shallow" if prev < 0.5 else ("prev_deep" if prev < 1 else "prev_wick"))
                                    vv = "v1" if v == 1 else ("v2" if v == 2 else "v3+")
                                    add(f"{vv}|{cls}", k, dr, top, bot)
                                    # детальна глибина (перевірка 25/50/75%, 09.12)
                                    dcl = "wick" if depth >= 1 else ("d00-25" if depth < 0.25 else "d25-50" if depth < 0.5 else "d50-75" if depth < 0.75 else "d75-100")
                                    add(f"all|{dcl}", k, dr, top, bot)
                                    add(f"{'first' if v == 1 else 'retest'}|{dcl}", k, dr, top, bot)
                                    if v >= 2:
                                        add(f"retest|{pcls}", k, dr, top, bot)
                                        add(f"retest|{pcls}|now_{cls}", k, dr, top, bot)
                            z["maxd"] = max(z["maxd"], depth)
                        z["in"] = inside
                        if (c[k] > top) if dr == -1 else (c[k] < bot):
                            z["broken"], z["bk"], z["in"] = True, k, False
                            z["pre_maxd"] = z["maxd"]
                    if not z["broken"] and k - z["born"] >= 300:
                        continue
                    keep.append(z)
                else:
                    # IFVG: ціна має вийти із зони після пробою, потім повернутися
                    inside = h[k] >= bot and l[k] <= top
                    if not z["left"]:
                        if not inside:
                            z["left"] = True
                        if k - z["bk"] < 300:
                            keep.append(z)
                        continue
                    if inside:
                        side = -dr  # колишній опір — тепер підтримка
                        lost = (c[k] < bot) if side == 1 else (c[k] > top)
                        if not lost:
                            add("ifvg|first_return", k, side, top, bot)
                            add(f"ifvg|visits_before_{min(z['visits'], 3)}", k, side, top, bot)
                        continue  # одне повернення на зону
                    if k - z["bk"] < 300:
                        keep.append(z)
            zones = keep
            if l[k] > h[k - 2] and l[k] - h[k - 2] >= 0.2 * atr[k]:
                zones.append(dict(top=l[k], bot=h[k - 2], dir=1, born=k, broken=False, visits=0, maxd=0.0, **{"in": False}, left=False))
            if h[k] < l[k - 2] and l[k - 2] - h[k] >= 0.2 * atr[k]:
                zones.append(dict(top=l[k - 2], bot=h[k], dir=-1, born=k, broken=False, visits=0, maxd=0.0, **{"in": False}, left=False))
            if len(zones) > 80:
                zones = zones[-80:]
        out = {"sym": sym, "tf": tf}
        for cat, rows in sorted(ev.items()):
            A = np.array(rows)
            out[cat] = [len(A), round(float((A[:, 0] == 1).mean()), 3), round(float((A[:, 1] > 0).mean()), 3),
                        round(float((A[:, 2] > 0).mean()), 3), round(float(A[:, 2].mean()), 3)]
        print("FVF", json.dumps(out, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
