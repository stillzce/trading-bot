"""20.12: ORB з лімітним входом під комісії OKX. Режим orblim:SYM (USA500IDXUSD / USATECHIDXUSD).
Правила ORB (документ ORB): пропуск дня, якщо вчорашня сесія ширша за 83% останніх 100; нічний діапазон 00:00–09:30 NY;
діапазон відкриття 09:30–09:45 NY; перший пробій — закриття M5 за межею до 13:45 NY; ціна на вході ще й за нічним хаєм/лоу;
стоп — протилежна межа діапазону відкриття; вихід — стоп або 15:55 NY.
Варіанти входу:
  mkt         — ринком по закриттю сигнальної свічки (як у документі);
  lim_close   — лімітка на ціні закриття сигнальної свічки;
  lim_mid     — лімітка на середині сигнальної свічки M5;
  lim_edge    — лімітка на межі діапазону відкриття (ретест);
  зняття лімітки: через T хв (5/15/30/60) без виконання, або раніше — якщо ціна пішла на 0,5R від лімітки в наш бік (chase=1),
  або якщо до виконання торкнулася стопу. Виконання — лише якщо ціна торгувалася НИЖЧЕ лімітки (лонг) хоча б на 1 тік.
Витрати OKX: лімітка 0,02%; ринкова 0,05% + прослизання 0,01%; стоп — ринкова; вихід 15:55 — ринкова (exit=mkt)
або лімітка (exit=lim, 0,02%). Результат у R від фактичного входу і стопу. Друк TD.
"""
import json

import numpy as np
import pandas as pd

from wtx import load_any

MAK, TAK = 0.0002, 0.0006   # 0,05% + 0,01% прослизання


def run(arg):
    sym = arg.split(":")[0]
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close"]].astype(np.float64)
    o, h, l, c = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(c)
    ny = m1.index.tz_convert("America/New_York")
    mn = (ny.hour * 60 + ny.minute).to_numpy()
    day = ny.normalize().tz_localize(None).to_numpy()
    tick = 0.25 if "500" in sym else 0.5
    tick *= 0.01 if c[-1] < 1000 else 1   # на випадок інших масштабів
    brk = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, n]
    sess = []
    for a, b in zip(brk[:-1], brk[1:]):
        mm = mn[a:b]
        i0 = a + np.searchsorted(mm, 570); i1 = a + np.searchsorted(mm, 955) - 1
        if i0 >= b or mn[i0] != 570 or i1 - i0 < 300:
            continue
        sess.append((a, i0, i1, day[a]))
    rng = np.array([h[i0:i1 + 1].max() - l[i0:i1 + 1].min() for a, i0, i1, d in sess])
    pct = pd.Series(rng).rolling(100, min_periods=20).rank(pct=True).shift(1).to_numpy()
    split_d = sess[int(len(sess) * 0.7)][3]
    print("DATA", sym, n, m1.index[0], m1.index[-1], "sessions", len(sess), flush=True)
    for si, (a, i0, i1, d) in enumerate(sess):
        if not (pct[si] < 0.83):
            continue
        onh, onl = h[a:i0].max() if i0 > a else np.nan, l[a:i0].min() if i0 > a else np.nan
        rh, rl = h[i0:i0 + 15].max(), l[i0:i0 + 15].min()
        if not (rh > rl) or not np.isfinite(onh):
            continue
        sig, side = -1, 0
        for j in range(i0 + 19, i1 + 1, 5):          # закриття п'ятихвилинок 09:50, 09:55 ...
            if mn[j] > 825:
                break
            if c[j] > rh:
                sig, side = j, 1; break
            if c[j] < rl:
                sig, side = j, -1; break
        if sig < 0:
            continue
        if not ((side == 1 and c[sig] > onh) or (side == -1 and c[sig] < onl)):
            continue
        stop = rl if side == 1 else rh
        sh, sl_ = h[sig - 4:sig + 1].max(), l[sig - 4:sig + 1].min()

        def walk(k0, e):
            """від хвилини k0 (включно) до i1: стоп або вихід на закритті i1"""
            for k in range(k0, i1 + 1):
                if (side == 1 and l[k] <= stop) or (side == -1 and h[k] >= stop):
                    return stop, "stop"
            return c[i1], "eod"

        out = {}
        # ринком
        e = c[sig]; px, how = walk(sig + 1, e); R = abs(e - stop)
        out["mkt"] = (e, px, how, TAK)
        for lvl_name, L in (("close", c[sig]), ("mid", (sh + sl_) / 2), ("edge", rh if side == 1 else rl)):
            if (L - stop) * side <= 0:
                continue
            Rl = abs(L - stop)
            for T in (5, 15, 30, 60):
                for chase in (0, 1):
                    fill = -1
                    for k in range(sig + 1, min(i1, sig + T) + 1):
                        if (side == 1 and l[k] <= stop) or (side == -1 and h[k] >= stop):
                            break
                        if (side == 1 and l[k] <= L - tick) or (side == -1 and h[k] >= L + tick):
                            fill = k; break
                        if chase and ((side == 1 and h[k] >= L + 0.5 * Rl) or (side == -1 and l[k] <= L - 0.5 * Rl)):
                            break
                    key = f"lim_{lvl_name}|T{T}|ch{chase}"
                    if fill < 0:
                        out[key] = None
                        continue
                    # у хвилину виконання: якщо там же і стоп — рахуємо стоп (обережно)
                    if (side == 1 and l[fill] <= stop) or (side == -1 and h[fill] >= stop):
                        out[key] = (L, stop, "stop", MAK)
                    else:
                        px2, how2 = walk(fill + 1, L)
                        out[key] = (L, px2, how2, MAK)
        for key, v in out.items():
            if v is None:
                print("TD", json.dumps({"sym": sym, "d": str(d)[:10], "v": key, "fill": 0, "s": side, "te": int(d >= split_d)}, separators=(",", ":")))
                continue
            e_, px_, how_, fin = v
            R_ = abs(e_ - stop)
            g = (px_ - e_) * side / R_
            fout_stop = TAK
            res = {}
            for exn, fx in (("mkt", TAK), ("lim", MAK)):
                fexit = fout_stop if how_ == "stop" else fx
                res[exn] = round(g - (fin + fexit) * e_ / R_, 4)
            print("TD", json.dumps({"sym": sym, "d": str(d)[:10], "v": key, "fill": 1, "s": side, "te": int(d >= split_d),
                                    "how": how_, "risk_bp": round(R_ / e_ * 1e4, 1), "g": round(g, 4), "r_mkt": res["mkt"], "r_lim": res["lim"]},
                             separators=(",", ":")))
