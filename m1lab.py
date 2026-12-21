"""21.12: лабораторія M1–M5. Режим m1lab:SYM[@2013-01-01]. Правила зафіксовані ДО запуску, без перебору.
Усе друкується ДО витрат у базисних пунктах (bp = 0,01% ціни), витрати накладаються потім (проп ~1–2 bp, OKX ~12 bp).
  noise — «шумова зона» (Zarattini, Aziz, Barbon 2024): межі = max/min(відкриття, вчорашнє закриття) × (1 ± середній |рух від відкриття|
          до цієї хвилини за 14 днів); перевірка кожні F хв (30 — як у статті, 5 — наша швидша), з 30-ї хвилини сесії;
          вихід: на перевірці ціна за max(межа, VWAP) проти нас, або кінець сесії.
  orb   — ORB за документом: ринком і ліміткою (T=15 хв, знімаємо при +0,5R); виходи: закриття 15:54 і чесний вихід
          «лімітка о 15:50 NY, не виконалась до 15:57 — ринком».
  shock — карта переваги: рух за L хвилин > k сигм (сигма тієї ж години за 20 днів) → середній хід за наступні H хвилин у той самий бік.
  seas  — сезонність тих самих півгодин (Heston, Korajczyk, Sadka 2010): знак середнього руху цієї півгодини за N днів → угода на півгодини.
"""
import json

import numpy as np
import pandas as pd

from wtx import load_any

NY = "America/New_York"
SESS = {"USA500IDXUSD": (NY, 570, 960), "USATECHIDXUSD": (NY, 570, 960), "USA30IDXUSD": (NY, 570, 960),
        "DEUIDXEUR": ("Europe/Berlin", 540, 1050), "XAUUSD": (NY, 180, 960), "EURUSD": ("Europe/London", 480, 1020),
        "GBPUSD": ("Europe/London", 480, 1020)}


def P(tag, **k):
    print(tag, json.dumps(k, separators=(",", ":")))


def sessions(m1, tz, s0, s1):
    loc = m1.index.tz_convert(tz)
    mn = (loc.hour * 60 + loc.minute).to_numpy()
    day = loc.normalize().tz_localize(None).to_numpy()
    n = len(mn)
    brk = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, n]
    out = []
    for a, b in zip(brk[:-1], brk[1:]):
        i0 = a + np.searchsorted(mn[a:b], s0)
        i1 = a + np.searchsorted(mn[a:b], s1) - 1
        if i0 >= b or mn[i0] - s0 > 2 or i1 - i0 < 0.75 * (s1 - s0):
            continue
        out.append((a, i0, i1, str(day[a])[:10]))
    return out, mn


def noise(sym, m1, tz, s0, s1, tag=""):
    o, h, l, c, v = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    v = np.where(v > 0, v, 1e-9)
    S, mn = sessions(m1, tz, s0, s1)
    L = s1 - s0
    M = np.full((len(S), L), np.nan)      # закриття хвилини k сесії
    V = np.full((len(S), L), np.nan)      # VWAP на цю хвилину
    op = np.zeros(len(S))
    for q, (a, i0, i1, d) in enumerate(S):
        k = mn[i0:i1 + 1] - s0
        M[q, k] = c[i0:i1 + 1]
        tp = (h[i0:i1 + 1] + l[i0:i1 + 1] + c[i0:i1 + 1]) / 3
        V[q, k] = np.cumsum(tp * v[i0:i1 + 1]) / np.cumsum(v[i0:i1 + 1])
        op[q] = o[i0]
    M = pd.DataFrame(M).ffill(axis=1).to_numpy()
    V = pd.DataFrame(V).ffill(axis=1).to_numpy()
    mv = np.abs(M / op[:, None] - 1)
    sig = pd.DataFrame(mv).rolling(14, min_periods=14).mean().shift(1).to_numpy()
    for F in (30, 5):
        for q in range(15, len(S)):
            pc = M[q - 1, -1]
            up = max(op[q], pc) * (1 + sig[q])
            dn = min(op[q], pc) * (1 - sig[q])
            pos, e, ke = 0, 0.0, 0
            for k in list(range(29, L - 1, F)) + [L - 1]:   # закриття хвилини k → рішення
                x = M[q, k]
                last = k == L - 1
                if pos:
                    st = max(up[k], V[q, k]) if pos > 0 else min(dn[k], V[q, k])
                    if last or (x < st if pos > 0 else x > st):
                        P("TD", f=f"noise{F}{tag}", sym=sym, d=S[q][3], k=int(ke), dur=int(k - ke), s=pos, g=round(pos * (x / e - 1) * 1e4, 2),
                          sg=round(float(sig[q][-1] * 1e4), 1))
                        pos = 0
                if not pos and not last:
                    if x > up[k] and x > V[q, k]:
                        pos, e, ke = 1, x, k
                    elif x < dn[k] and x < V[q, k]:
                        pos, e, ke = -1, x, k


def orb(sym, m1, tz, s0, s1):
    o, h, l, c = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    S, mn = sessions(m1, tz, s0, s1)
    rng = np.array([h[i0:i1 + 1].max() - l[i0:i1 + 1].min() for a, i0, i1, d in S])
    pct = pd.Series(rng).rolling(100, min_periods=20).rank(pct=True).shift(1).to_numpy()
    tick = c[-1] * 4e-5
    for q, (a, i0, i1, d) in enumerate(S):
        if not pct[q] < 0.83 or i0 - a < 60:
            continue
        onh, onl = h[a:i0].max(), l[a:i0].min()
        at = lambda m: i0 + int(np.searchsorted(mn[i0:i1 + 1], m, side="right")) - 1     # остання хвилинка ≤ m
        rh, rl = h[i0:at(s0 + 14) + 1].max(), l[i0:at(s0 + 14) + 1].min()
        sg, s = -1, 0
        for m in range(s0 + 19, s0 + 256, 5):
            j = at(m)
            if c[j] > rh or c[j] < rl:
                sg, s = j, 1 if c[j] > rh else -1
                break
        if not s or not (c[sg] > onh if s > 0 else c[sg] < onl):
            continue
        stop = rl if s > 0 else rh
        e = c[sg]
        R = abs(e - stop)
        j50, j57, jend = at(s1 - 10), at(s1 - 3), at(s1 - 6)

        def walk(k0):
            for k in range(k0, jend + 1):
                if (l[k] <= stop) if s > 0 else (h[k] >= stop):
                    return stop, "s", stop, "s"
            xe = c[jend]
            lim, hx, hn = c[j50], None, "t"
            for k in range(j50 + 1, j57 + 1):
                if (h[k] >= lim + tick) if s > 0 else (l[k] <= lim - tick):
                    hx, hn = lim, "m"
                    break
            return xe, "e", (hx if hx else c[j57]), hn
        fill = -1
        for k in range(sg + 1, min(jend, sg + 15) + 1):
            if (l[k] <= stop) if s > 0 else (h[k] >= stop):
                break
            if (l[k] <= e - tick) if s > 0 else (h[k] >= e + tick):
                fill = k
                break
            if (h[k] >= e + 0.5 * R) if s > 0 else (l[k] <= e - 0.5 * R):
                break
        x, w, x2, w2 = walk(sg + 1)
        P("TD", f="orb", sym=sym, d=d, s=s, rb=round(R / e * 1e4, 1), fill=int(fill >= 0), g=round(s * (x - e) / e * 1e4, 2), w=w,
          g2=round(s * (x2 - e) / e * 1e4, 2), w2=w2)


def shock(sym, m1):
    c = m1.close.to_numpy(float)
    t = m1.index.asi8 // (m1.index.asi8[1:] - m1.index.asi8[:-1]).min()   # номер хвилини
    full = np.arange(t[0], t[-1] + 1)
    x = np.full(len(full), np.nan)
    x[t - t[0]] = np.log(c)
    live = np.isfinite(x)
    x = pd.Series(x).ffill(limit=5).to_numpy()
    idx = m1.index[0] + pd.to_timedelta(np.arange(len(full)), unit="min")
    hr = idx.tz_convert(NY).hour.to_numpy()
    yr = idx.year.to_numpy()
    r1 = np.r_[np.nan, np.diff(x)]
    # дисперсія хвилини по годині NY за попередні 20 днів
    g = pd.DataFrame({"v": r1 ** 2, "h": hr, "d": idx.floor("D")}).groupby(["h", "d"]).v.mean().unstack(0)
    vs = g.rolling(20, min_periods=10).mean().shift(1)
    sg = np.sqrt(vs.stack().reindex(pd.MultiIndex.from_arrays([idx.floor("D"), hr])).to_numpy())
    for L in (1, 5, 15, 60):
        rL = np.r_[np.full(L, np.nan), x[L:] - x[:-L]] * 1e4
        z = rL / (sg * np.sqrt(L) * 1e4)
        for H in (5, 15, 30, 60):
            fw = np.r_[(x[H:] - x[:-H]), np.full(H, np.nan)] * 1e4
            for k in (2, 4, 6):
                ev = np.flatnonzero((np.abs(z) >= k) & np.isfinite(fw) & live)
                keep, last = [], -1
                for i in ev:
                    if i > last:
                        keep.append(i); last = i + H
                if len(keep) < 30:
                    continue
                keep = np.array(keep)
                y = np.sign(z[keep]) * fw[keep]
                for per, mk in (("old", idx[keep] < "2019-10-01"), ("new", idx[keep] >= "2019-10-01")):
                    if mk.sum() < 30:
                        continue
                    yy = y[mk]
                    P("SH", sym=sym, L=L, H=H, k=k, per=per, n=int(mk.sum()), m=round(float(yy.mean()), 2),
                      t=round(float(yy.mean() / yy.std() * np.sqrt(len(yy))), 1),
                      hrs={int(a): [int((hr[keep][mk] == a).sum()), round(float(yy[hr[keep][mk] == a].mean()), 1)] for a in np.unique(hr[keep][mk])} if k == 4 else {})


def seas(sym, m1):
    c = m1.close.resample("30min").last()
    r = np.log(c.ffill(limit=1)).diff() * 1e4
    ix = r.index.tz_convert(NY)
    d = pd.DataFrame({"r": r.to_numpy(), "d": ix.normalize().tz_localize(None), "s": ix.hour * 2 + ix.minute // 30}).dropna()
    T = d.pivot_table(index="d", columns="s", values="r")
    T = T[T.notna().sum(axis=1) > 10]
    for N in (1, 5, 20, 60):
        p = T.shift(1) if N == 1 else T.rolling(N, min_periods=int(N * .7)).mean().shift(1)
        y = np.sign(p) * T
        for per, z in (("old", y[y.index < "2019-10-01"]), ("new", y[y.index >= "2019-10-01"])):
            a = z.to_numpy(); a = a[np.isfinite(a)]
            if len(a) < 500:
                continue
            P("SE", sym=sym, N=N, per=per, n=len(a), m=round(float(a.mean()), 3), t=round(float(a.mean() / a.std() * np.sqrt(len(a))), 1),
              slots={int(s): [round(float(z[s].mean()), 1), round(float(z[s].mean() / z[s].std() * np.sqrt(z[s].count())), 1)] for s in z.columns if z[s].count() > 200})


def run(arg):
    sym = arg.split(":")[0]
    import mtfx
    for k in ("DEUIDXEUR", "USA30IDXUSD"):
        mtfx.POINT.setdefault(k, 1e-3)
    m1, _ = load_any(sym)
    m1 = m1[["open", "high", "low", "close", "volume"]].astype(float)
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    tz, s0, s1 = SESS.get(sym, (NY, 570, 960))
    noise(sym, m1, tz, s0, s1)
    if sym.endswith("USDT"):
        noise(sym, m1, "UTC", 0, 1440, "utc")
    orb(sym, m1, tz, s0, s1)
    shock(sym, m1)
    seas(sym, m1)
    print("DONE", sym, flush=True)
