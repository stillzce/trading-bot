"""Перевірка індикатора «FVG + дельта (CVD)» (fvg_delta.pine) на крипті. Режим fvdt:SYM[:днів].
Логіка зон — як в індикаторі: FVG ≥ 0.2 ATR(14), ведемо 300 барів або до закриття за зоною, не більше 40 активних.
Дельта бару: cs — як у TradingView CVD (обсяг хвилинки зі знаком хвилинної свічки), tk — справжня дельта Binance
(2·taker_buy − обсяг). Події: touch (перший захід у зону — база для порівняння), absorb (🛡), diverg (↯), flag (що раніше).
Для кожної події: угода ПРОТИ атакуючих (від опору — шорт, від підтримки — лонг) на закритті бару події,
стоп за дальнім краєм зони + 0.1 ATR, тейк 1R або 2R (стоп першим у межах бару); «hold» — відхід на 1 ATR від
закриття події раніше, ніж закриття за зоною. Друкує FVDT {...}."""
import json
import time

import numpy as np
import pandas as pd

TFS = (5, 15, 60)
FEES = (0.001, 0.0004)


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def run(arg):
    p = arg.split(":")
    sym = p[0]
    days = int(p[1]) if len(p) > 1 and p[1] else 730
    t0 = time.time()
    import mtffeat
    now = pd.Timestamp.now(tz="UTC")
    m1, _, _ = mtffeat.load(sym, now - pd.Timedelta(days=days + 5), now, now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    sgn = np.sign(m1.close.to_numpy() - m1.open.to_numpy())
    s = pd.Series(np.where(sgn == 0, np.nan, sgn)).ffill().fillna(1).to_numpy()
    m1 = m1.assign(d_cs=s * m1.volume.to_numpy(), d_tk=2 * m1.tbq.to_numpy() - m1.volume.to_numpy())
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], f"{time.time() - t0:.0f}c", flush=True)
    for tf in TFS:
        b = m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                          "d_cs": "sum", "d_tk": "sum"}).dropna()
        o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
        n = len(c)
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = rma(tr, 14)
        half = n // 2
        for dk in ("cs", "tk"):
            D = b[f"d_{dk}"].to_numpy()
            avg = pd.Series(np.abs(D)).rolling(50).mean().to_numpy()
            ev = {k: [] for k in ("touch", "absorb", "diverg", "flag")}  # (bar, dir, top, bot)
            stats = {"zones": 0, "touched": 0, "broken": 0, "broken_noflag": 0, "flag_then_broken": 0}
            zones = []  # [top, bot, dir, born, touched, zd, ext, runAtExt, absorb, diverg, flagged]
            for k in range(20, n):
                # супровід
                keep = []
                for z in zones:
                    top, bot, dr, born = z[0], z[1], z[2], z[3]
                    broke = False
                    if k > born:
                        if h[k] >= bot and l[k] <= top:
                            if not z[4]:
                                z[4] = True
                                stats["touched"] += 1
                                ev["touch"].append((k, dr, top, bot))
                            z[5] += D[k]
                            px = h[k] if dr == -1 else l[k]
                            if z[6] is None or (px > z[6] if dr == -1 else px < z[6]):
                                if z[7] is not None and (z[5] < z[7] if dr == -1 else z[5] > z[7]) and not z[9]:
                                    z[9] = True
                                    ev["diverg"].append((k, dr, top, bot))
                                    if not z[10]:
                                        z[10] = True
                                        ev["flag"].append((k, dr, top, bot))
                                z[6], z[7] = px, z[5]
                            mid = (top + bot) / 2
                            if not z[8] and avg[k] > 0 and -dr * D[k] >= 1.5 * avg[k] and (c[k] < mid if dr == -1 else c[k] > mid):
                                z[8] = True
                                ev["absorb"].append((k, dr, top, bot))
                                if not z[10]:
                                    z[10] = True
                                    ev["flag"].append((k, dr, top, bot))
                        broke = c[k] > top if dr == -1 else c[k] < bot
                    if broke:
                        stats["broken"] += 1
                        stats["flag_then_broken" if z[10] else "broken_noflag"] += 1
                        continue
                    if k - born >= 300:
                        continue
                    keep.append(z)
                zones = keep
                # нові FVG
                if l[k] > h[k - 2] and l[k] - h[k - 2] >= 0.2 * atr[k]:
                    zones.append([l[k], h[k - 2], 1, k, False, 0.0, None, None, False, False, False])
                    stats["zones"] += 1
                if h[k] < l[k - 2] and l[k - 2] - h[k] >= 0.2 * atr[k]:
                    zones.append([l[k - 2], h[k], -1, k, False, 0.0, None, None, False, False, False])
                    stats["zones"] += 1
                if len(zones) > 40:
                    zones = zones[-40:]
            # оцінка подій
            out = {"sym": sym, "tf": tf, "delta": dk, **stats}
            for name, E in ev.items():
                res = {"n": 0}
                rows = []
                for (k, dr, top, bot) in E:
                    side = dr  # від опору (dr=−1) — шорт, від підтримки — лонг
                    e = c[k]
                    stop = (top + 0.1 * atr[k]) if dr == -1 else (bot - 0.1 * atr[k])
                    R = side * (e - stop)
                    if not R > 0 or k + 1 >= n:
                        continue
                    hold = 0
                    r1 = r2 = None
                    for j in range(k + 1, min(n, k + 300)):
                        adv = h[j] >= stop if side == -1 else l[j] <= stop
                        f1 = (l[j] <= e - R) if side == -1 else (h[j] >= e + R)
                        f2 = (l[j] <= e - 2 * R) if side == -1 else (h[j] >= e + 2 * R)
                        if r1 is None:
                            r1 = -1.0 if adv else (1.0 if f1 else None)
                        if r2 is None:
                            r2 = -1.0 if adv else (2.0 if f2 else None)
                        if hold == 0:
                            if (side == -1 and l[j] <= e - atr[k]) or (side == 1 and h[j] >= e + atr[k]):
                                hold = 1
                            elif (side == -1 and c[j] > top) or (side == 1 and c[j] < bot):
                                hold = -1
                        if r1 is not None and r2 is not None and hold != 0:
                            break
                    rows.append((k, hold, r1 if r1 is not None else 0.0, r2 if r2 is not None else 0.0, R / e))
                if rows:
                    A = np.array(rows)
                    res["n"] = len(A)
                    res["hold"] = round(float((A[:, 1] == 1).mean()), 3)
                    for ci, nm in ((2, "1R"), (3, "2R")):
                        rr = A[:, ci]
                        res[f"win{nm}"] = round(float((rr > 0).mean()), 3)
                        for fee in FEES:
                            rf = rr - fee / A[:, 4]
                            w = rf > 0
                            res[f"PF{nm}_{fee}"] = round(float(rf[w].sum() / max(-rf[~w].sum(), 1e-9)), 2)
                        rf = rr - FEES[1] / A[:, 4]
                        h1 = A[:, 0] < half
                        res[f"R{nm}_halves"] = [round(float(rf[h1].sum()), 1), round(float(rf[~h1].sum()), 1)]
                    res["stop_med%"] = round(float(np.median(A[:, 4]) * 100), 3)
                out[name] = res
            print("FVDT", json.dumps(out, separators=(",", ":")), flush=True)
    print("DONE", f"{time.time() - t0:.0f}c", flush=True)
