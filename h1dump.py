"""Годинки Dukascopy (bid) по місяцях для валют: h1dump.py h1 SYM,SYM | m5 SYM 2004-01 2015-01 → out/*.npz. Лише дослідження."""
import lzma, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
S = requests.Session(); B = "https://datafeed.dukascopy.com/datafeed"
os.makedirs("out", exist_ok=True)
def get(u):
    w = 2.0
    for _ in range(10):
        try:
            r = S.get(u, timeout=30)
            if r.status_code == 404 or (r.status_code == 200 and not r.content): return None
            if r.status_code == 200:
                raw = lzma.decompress(r.content); n = len(raw) // 24
                return np.array(struct.unpack(">" + "iiiiif" * n, raw[:n * 24]), float).reshape(n, 6)
        except Exception: pass
        time.sleep(w); w = min(w * 2, 60)
    print("MISS", u, flush=True); return None
def frame(sym, items):
    p = 1e-3 if "JPY" in sym or "XAU" in sym or "IDX" in sym else 1e-5; P = []
    with ThreadPoolExecutor(4) as ex:
        for (d, _), a in zip(items, ex.map(lambda x: get(x[1]), items)):
            if a is None: continue
            a = a[a[:, 5] > 0]
            P.append(pd.DataFrame(dict(o=a[:, 1] * p, h=a[:, 4] * p, l=a[:, 3] * p, c=a[:, 2] * p), index=d + pd.to_timedelta(a[:, 0], unit="s")))
    x = pd.concat(P).sort_index() if P else None
    return None if x is None else x[~x.index.duplicated()]
def save(n, x):
    np.savez_compressed(f"out/{n}.npz", t=(x.index.values.astype("datetime64[m]").astype(np.int64)), **{k: x[k].to_numpy(np.float64) for k in "ohlc"})
    print("OK", n, len(x), x.index[0], x.index[-1], flush=True)
if sys.argv[1] == "h1":
    for s in sys.argv[2].split(","):
        x = frame(s, [(d, f"{B}/{s}/{d.year}/{d.month - 1:02d}/BID_candles_hour_1.bi5") for d in pd.date_range("2004-01-01", "2026-12-01", freq="MS")])
        if x is None: print("NO DATA", s, flush=True)
        else: save(s + "_h1", x)
elif sys.argv[1] == "m1":
    s, a, b = sys.argv[2:5]
    save(f"{s}_m1", frame(s, [(d, f"{B}/{s}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5") for d in pd.date_range(a, b, freq="D") if d.weekday() != 5]))
else:
    s, a, b = sys.argv[2:5]
    x = frame(s, [(d, f"{B}/{s}/{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5") for d in pd.date_range(a, b, freq="D") if d.weekday() != 5])
    save(f"{s}_{a[:4]}_{b[:4]}_m5", x.resample("5min").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna())
