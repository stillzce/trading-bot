"""Вивантаження M5 (UTC) з Dukascopy для локального аналізу. Режим fxexport:SYM[@дата] → out/SYM_m5.npz (+ out/daily_yf.csv)."""
import os

import numpy as np

from wtx import load_any


def run(arg):
    sym = arg.split(":")[0]
    m1, _ = load_any(sym)
    b = m1.resample("5min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    os.makedirs("out", exist_ok=True)
    t = (b.index.tz_convert("UTC").tz_localize(None).astype("datetime64[s]").astype(np.int64) // 60).astype(np.int64)
    np.savez_compressed(f"out/{sym}_m5.npz", t=t, o=b["open"].to_numpy(np.float64), h=b["high"].to_numpy(np.float64),
                        l=b["low"].to_numpy(np.float64), c=b["close"].to_numpy(np.float64))
    print("EXPORT", sym, len(b), b.index[0], b.index[-1], flush=True)
    try:
        import yfinance as yf
        d = yf.download(["^GSPC", "DX-Y.NYB", "^STOXX50E", "^FTSE"], start="2014-06-01", progress=False, auto_adjust=True)["Close"]
        d.to_csv("out/daily_yf.csv")
        print("YF", d.shape, flush=True)
    except Exception as e:
        print("YF fail", e, flush=True)
