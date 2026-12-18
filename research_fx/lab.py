"""Локальна лабораторія на M5 (UTC) EURUSD/GBPUSD 2015–2026."""
import numpy as np
import pandas as pd

COST = {"EURUSD": 0.00009, "GBPUSD": 0.00013}  # спред+комісія в ціні (як deep.ACOST)
SPLIT1, SPLIT2 = pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC")


class D:
    def __init__(self, sym):
        z = np.load(f"/home/claude/an/data/{sym}_m5.npz")
        self.sym = sym
        self.idx = pd.to_datetime(z["t"] * 60, unit="s", utc=True)
        self.o, self.h, self.l, self.c = z["o"], z["h"], z["l"], z["c"]
        self.n = len(self.c)
        lon = self.idx.tz_convert("Europe/London")
        self.lm = (lon.hour * 60 + lon.minute).to_numpy()
        self.lday = lon.normalize().tz_localize(None)
        ny = self.idx.tz_convert("America/New_York")
        self.nym = (ny.hour * 60 + ny.minute).to_numpy()
        # торговий день FX: з 17:00 NY
        self.tday = (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)
        df = pd.DataFrame({"o": self.o, "h": self.h, "l": self.l, "c": self.c, "d": self.tday})
        g = df.groupby("d")
        self.daily = pd.DataFrame({"o": g.o.first(), "h": g.h.max(), "l": g.l.min(), "c": g.c.last(), "n": g.size()})
        self.daily = self.daily[self.daily.n > 150]
        dd = self.daily
        pc = dd.c.shift()
        tr = np.maximum(dd.h - dd.l, np.maximum((dd.h - pc).abs(), (dd.l - pc).abs()))
        dd["atr"] = tr.rolling(14).mean()
        # ATR, відома на початок дня (з учорашніх даних)
        dd["atr_prev"] = dd["atr"].shift()
        self.cost = COST[sym]

    def at(self, ts):
        return int(self.idx.searchsorted(ts))

    def trade(self, i, side, stop_dist, j, tp_dist=None):
        """Вхід за open бару i, вихід за open бару j (або стоп/тейк раніше). Повертає R після витрат."""
        if i >= self.n - 1 or j <= i or stop_dist <= 0:
            return np.nan
        j = min(j, self.n - 1)
        e = self.o[i]
        stop = e - side * stop_dist
        hh, ll = self.h[i:j], self.l[i:j]
        if side == 1:
            s = np.flatnonzero(ll <= stop)
            t = np.flatnonzero(hh >= e + tp_dist) if tp_dist else np.array([], int)
        else:
            s = np.flatnonzero(hh >= stop)
            t = np.flatnonzero(ll <= e - tp_dist) if tp_dist else np.array([], int)
        ks = s[0] if len(s) else 10**9
        kt = t[0] if len(t) else 10**9
        cr = self.cost / stop_dist
        if ks <= kt and ks < 10**9:
            return -1.0 - cr
        if kt < 10**9:
            return tp_dist / stop_dist - cr
        return side * (self.o[j] - e) / stop_dist - cr


def stats(r, t):
    r, t = np.asarray(r, float), pd.DatetimeIndex(t)
    m = ~np.isnan(r)
    r, t = r[m], t[m]
    out = {}
    for name, sel in (("A", t < SPLIT1), ("B", (t >= SPLIT1) & (t < SPLIT2)), ("C", t >= SPLIT2)):
        x = r[sel]
        if len(x) == 0:
            out[name] = (0, np.nan, np.nan)
            continue
        gl = -x[x < 0].sum()
        out[name] = (len(x), round(x.mean(), 3), round(x[x > 0].sum() / gl, 2) if gl else np.inf)
    return out
