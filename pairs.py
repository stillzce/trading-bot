"""Парні стратегії (запит 18.12). Режим pairs:A,B[@YYYY-MM-DD].
Спред x = ln(A) − ln(B) на M15. z = (x − середнє N) / σ N. |z| > поріг → проти відхилення (продати дорожчий, купити дешевший),
вихід: z повернувся до 0, або через N свічок, або «стоп» при |z| > 4. Витрати: обидві ноги (у частках ціни).
Індекси — лише година 09:30–15:45 NY (вхід), для інших — цілодобово крім 16:45–18:15 NY.
Друкує IT: f="pair", v="A/B|N|поріг", r — у базисних пунктах (0,01%) спреду після витрат, w — тривалість у свічках.
"""
import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "XAGUSD": 0.03, "USDJPY": 0.012})
IDXS = {"USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"}


def run(arg):
    a_sym, b_sym = arg.split(",")[:2]
    import mtfx
    for s in (a_sym, b_sym):
        if s in ("USA30IDXUSD", "XAGUSD", "USDJPY"):
            mtfx.POINT[s] = 1e-3
    A, _ = load_any(a_sym)
    B, _ = load_any(b_sym)
    a = A.close.resample("15min").last()
    b = B.close.resample("15min").last()
    df = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    print("DATA", a_sym, b_sym, len(df), df.index[0], df.index[-1], flush=True)
    ny = df.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    if a_sym in IDXS and b_sym in IDXS:
        okm = (mm >= 570) & (mm <= 945)
    else:
        okm = ~((mm >= 1005) & (mm <= 1095))
    x = np.log(df.a.to_numpy()) - np.log(df.b.to_numpy())
    ca = ACOST.get(a_sym, 0) / df.a.to_numpy()
    cb = ACOST.get(b_sym, 0) / df.b.to_numpy()
    n = len(x)
    split_t = pd.Timestamp("2021-01-01", tz="UTC") if df.index[0].year < 2018 else df.index[int(n * 0.7)]
    part = (df.index >= split_t).astype(int)
    xs = pd.Series(x)
    for N in (48, 96, 288):
        mu = xs.rolling(N).mean().to_numpy()
        sd = xs.rolling(N).std().to_numpy()
        z = (x - mu) / sd
        for th in (2.0, 2.5, 3.0):
            k = N
            while k < n - 1:
                if not okm[k] or not np.isfinite(z[k]) or abs(z[k]) < th:
                    k += 1
                    continue
                side = -1 if z[k] > 0 else 1  # side щодо спреду x
                m0 = mu[k]
                j = k + 1
                while j < n - 1 and j - k < N:
                    zj = (x[j] - m0) / sd[k]
                    if side * zj >= 0 or abs(zj) > 4:  # повернувся до середнього або стоп
                        break
                    j += 1
                r = side * (x[j] - x[k]) - (ca[k] + cb[k])
                emit("pair", f"{a_sym}/{b_sym}|{N}|{th}", df.index[k], side, r * 1e4, j - k, part[k])
                k = j + 1
