"""21.12: відскок після ривка на крипті. Режим spike:COIN1,COIN2,… (або spike:all — 27 монет Turtle). Binance USDT-M, M1.
Подія: |рух за L хв| ≥ 6 σ√L, σ — звичайний хід хвилини цієї години доби за попередні 20 днів; одна подія на 60 хв на монету і L.
Вхід ПРОТИ руху: ринком на відкритті наступної хвилини (e) або ліміткою на закритті хвилини ривка, 5 хв (lm).
Друк TD: z, розмір ривка mv (bp), r{H} — результат проти руху до витрат (bp) через H хв, a{H} — найгірший хід проти нас,
 s — результат зі стопом у половину ривка і виходом через 60 хв, sl — те саме з ліміткою, bz — z ривка BTC у ту ж хвилину, v — обсяг/звичайний."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from mtffeat import get_rows

U = "https://data.binance.vision/data/futures/um"


def load(sym):
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    ms = pd.period_range("2019-10", now, freq="M")
    urls = [f"{U}/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip" for m in ms[:-1]] + \
           [f"{U}/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip" for d in pd.date_range(ms[-1].start_time, now.floor("D"), inclusive="left")]
    with ThreadPoolExecutor(16) as ex:
        rows = [np.array([[float(x) for x in (r[0], r[1], r[2], r[3], r[4], r[7])] for r in p if str(r[0])[:1].isdigit()]) for p in ex.map(get_rows, urls) if p]
    a = np.concatenate([x for x in rows if len(x)])
    a = a[np.argsort(a[:, 0])]
    m = (a[:, 0] // 60000).astype(np.int64)
    full = np.arange(m[0], m[-1] + 1)
    A = np.full((len(full), 5), np.nan)
    A[m - m[0]] = a[:, 1:6]
    return full, A


def zs(full, c):
    x = np.log(c)
    r = np.r_[np.nan, np.diff(x)]
    day, hr = full // 1440, (full // 60) % 24
    d0 = day[0]
    k = (day - d0) * 24 + hr
    ok = np.isfinite(r)
    N = (day[-1] - d0 + 1) * 24
    s2 = np.bincount(k[ok], r[ok] ** 2, N).reshape(-1, 24)
    ct = np.bincount(k[ok], None, N).reshape(-1, 24)
    v = pd.DataFrame(s2).rolling(20, min_periods=10).sum().shift(1).to_numpy() / np.maximum(pd.DataFrame(ct).rolling(20, min_periods=10).sum().shift(1).to_numpy(), 1)
    sg = np.sqrt(v.ravel()[k])
    Z = {}
    for L in (15, 60):
        q = np.r_[np.full(L, np.nan), x[L:] - x[:-L]]
        Z[L] = (q / (sg * np.sqrt(L)), q)
    return Z


def run(arg):
    from turtlebig import COINS
    coins = [c if c.endswith("USDT") else c + "USDT" for c in (COINS if arg == "all" else arg.split(","))]
    fb, B = load("BTCUSDT")
    zb = {L: pd.Series(z[0], index=fb) for L, z in zs(fb, B[:, 3]).items()}
    for sym in coins:
        try:
            full, A = load(sym)
        except Exception as e:
            print("SKIP", sym, repr(e)[:80], flush=True)
            continue
        o, h, l, c, v = A.T
        va = pd.Series(v).rolling(1440, min_periods=700).mean().shift(1).to_numpy()
        n = len(c)
        print("DATA", sym, n, pd.Timestamp(full[0] * 60, unit="s"), flush=True)
        for L, (z, q) in zs(full, c).items():
            last = -1
            bz = zb[L].reindex(full).to_numpy()
            for i in np.flatnonzero(np.abs(z) >= 6):
                if i <= last or i + 242 > n or not np.isfinite(o[i + 1]) or np.isnan(c[i + 1:i + 241]).any():
                    continue
                last = i + 60
                s = -int(np.sign(z[i]))
                e = o[i + 1]
                out = dict(sym=sym[:-4], t=str(pd.Timestamp(full[i] * 60, unit="s"))[:16], L=L, s=s, z=round(float(abs(z[i])), 1), mv=round(float(abs(q[i]) * 1e4)))
                adv = l if s > 0 else h
                for H in (5, 15, 30, 60, 120, 240):
                    out[f"r{H}"] = round(s * (c[i + H] / e - 1) * 1e4, 1)
                out["a60"] = round(float(s * ((adv[i + 1:i + 61].min() if s > 0 else adv[i + 1:i + 61].max()) / e - 1) * 1e4), 1)

                def st(e0, k0):
                    sp = e0 * (1 - s * abs(q[i]) / 2)
                    for k in range(k0, i + 61):
                        if (l[k] <= sp) if s > 0 else (h[k] >= sp):
                            px = min(sp, o[k]) if s > 0 else max(sp, o[k])
                            return round(s * (px / e0 - 1) * 1e4, 1)
                    return round(s * (c[i + 60] / e0 - 1) * 1e4, 1)
                out["s"+"t"] = st(e, i + 1)
                f = next((k for k in range(i + 1, i + 6) if ((l[k] < c[i] * (1 - 1e-4)) if s > 0 else (h[k] > c[i] * (1 + 1e-4)))), None)
                out["sl"] = st(c[i], f) if f else None
                out["bz"] = None if not np.isfinite(bz[i]) else round(float(bz[i] * -s), 1)
                out["v"] = round(float(v[max(0, i - 4):i + 1].mean() / va[i]), 1) if va[i] > 0 else None
                print("TD", json.dumps(out, separators=(",", ":")))
    print("DONE", flush=True)
