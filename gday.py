"""Розбір однієї угоди на хвилинках з набором індикаторів (запит Богдана 08.12, золото 07.12 лонг ~20:10 Київ).
Режим gday:SYM:ENTRY_UTC:END_UTC:STOP_DIST, напр. gday:XAUUSD:2026-12-07T18:10:2026-12-07T23:00:6.87
Друкує GDAY-рядки (кожні 5 хв, час київський) і GEXIT (перший вихід за кожним правилом), PNG графік."""
import base64
import io
import json

import numpy as np
import pandas as pd

KYIV = "Europe/Kyiv"


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def rma(x, n):
    return x.ewm(alpha=1 / n, adjust=False).mean()


def bars(m1, tf):
    if tf == 1:
        return m1.copy()
    return m1.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


def wt(b):
    ap = (b.high + b.low + b.close) / 3
    esa = ema(ap, 10)
    d = ema((ap - esa).abs(), 10)
    return ema(((ap - esa) / (0.015 * d)).fillna(0), 21)


def atr(b, n):
    tr = pd.concat([b.high - b.low, (b.high - b.close.shift()).abs(), (b.low - b.close.shift()).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def supertrend(b, n=10, m=3):
    a = atr(b, n).to_numpy()
    h, l, c = b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()
    hl2 = (h + l) / 2
    ub, lb = hl2 + m * a, hl2 - m * a
    st = np.ones(len(c))
    line = np.zeros(len(c))
    fu, fl, d = ub[0], lb[0], 1
    for i in range(len(c)):
        if i:
            fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
            fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
            if d == 1 and c[i] < fl:
                d = -1
            elif d == -1 and c[i] > fu:
                d = 1
        st[i] = d
        line[i] = fl if d == 1 else fu
    return pd.Series(st, b.index), pd.Series(line, b.index)


def adx(b, n=14):
    up, dn = b.high.diff(), -b.low.diff()
    a = atr(b, n)
    pdi = 100 * rma(up.where((up > dn) & (up > 0), 0.0), n) / a
    mdi = 100 * rma(dn.where((dn > up) & (dn > 0), 0.0), n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return rma(dx.fillna(0), n), pdi, mdi


def run(arg):
    p = arg.split(":")
    sym = p[0]
    t_in = pd.Timestamp(p[1] + ":" + p[2], tz="UTC")
    t_end = pd.Timestamp(p[3] + ":" + p[4], tz="UTC")
    sdist = float(p[5])
    from wtx import load_any
    m1, _ = load_any(sym)
    m1 = m1[(m1.index >= t_in - pd.Timedelta(hours=12)) & (m1.index <= t_end)]
    print("DATA", sym, len(m1), m1.index[0], m1.index[-1], flush=True)
    if m1.index[-1] < t_in:
        print("NODATA — дані ще не доступні", flush=True)
        return
    if (m1.volume <= 0).all():
        m1["volume"] = 1.0
    B = {tf: bars(m1, tf) for tf in (1, 3, 5, 15)}
    W = {tf: wt(B[tf]) for tf in (1, 5, 15)}
    st5, st5l = supertrend(B[5])
    st1, _ = supertrend(B[1])
    ad, pdi, mdi = adx(B[3])
    b3 = B[3]
    mid = b3.close.rolling(20).mean()
    sd = b3.close.rolling(20).std()
    bbu, bbl = mid + 2 * sd, mid - 2 * sd
    b5 = B[5]
    kc_mid = ema(b5.close, 20)
    a5 = atr(b5, 20)
    m5 = b5.close.rolling(20).mean()
    s5 = b5.close.rolling(20).std()
    squeeze = ((m5 + 2 * s5) < (kc_mid + 1.5 * a5)) & ((m5 - 2 * s5) > (kc_mid - 1.5 * a5))
    # моментум TTM: лінійна регресія (close − середнє донч/ема) — спрощено: close − середнє(середина донч20, ema20)
    don = (b5.high.rolling(20).max() + b5.low.rolling(20).min()) / 2
    mom = (b5.close - (don + kc_mid) / 2).rolling(5).mean()
    chand = b5.high.rolling(22).max() - 3 * atr(b5, 22)
    # AVWAP від мінімуму за 2 год до входу (зняття ліквідності)
    pre = m1[(m1.index >= t_in - pd.Timedelta(hours=2)) & (m1.index < t_in)]
    t_low = pre.low.idxmin()
    seg = m1[m1.index >= t_low]
    tp = (seg.high + seg.low + seg.close) / 3
    avwap = (tp * seg.volume).cumsum() / seg.volume.cumsum()
    # свінг-лої M3 (фрактал 2/2, підтверджений через 2 бари)
    lo3 = b3.low
    is_sw = (lo3 == lo3.rolling(5, center=True).min())
    sw_conf = pd.Series(np.where(is_sw, lo3, np.nan), b3.index).shift(2).ffill()

    e_row = m1[m1.index <= t_in].iloc[-1]
    entry = float(e_row.close)
    stop = entry - sdist
    after = m1[m1.index > t_in]
    hi_t = after.high.idxmax()
    hi = float(after.high.max())
    print("GENTRY", json.dumps({"entry_kyiv": str(t_in.tz_convert(KYIV)), "entry": round(entry, 2), "stop": round(stop, 2),
                                "high": round(hi, 2), "high_kyiv": str(hi_t.tz_convert(KYIV)), "maxR": round((hi - entry) / sdist, 2),
                                "sweep_low": round(float(pre.low.min()), 2), "sweep_kyiv": str(t_low.tz_convert(KYIV))}), flush=True)

    def asof(s, t, tf):
        # значення останнього ЗАКРИТОГО бару ТФ на момент t (кінець хвилини t)
        s2 = s[s.index + pd.Timedelta(minutes=tf) <= t + pd.Timedelta(minutes=1)]
        return float(s2.iloc[-1]) if len(s2) else np.nan

    # стан на вході
    t = t_in
    snap = {"WT1": asof(W[1], t, 1), "WT5": asof(W[5], t, 5), "WT15": asof(W[15], t, 15), "ST5": asof(st5, t, 5),
            "ADX3": asof(ad, t, 3), "+DI3": asof(pdi, t, 3), "-DI3": asof(mdi, t, 3), "BBmid3": asof(mid, t, 3),
            "squeeze5_prev30m": bool(squeeze[(squeeze.index < t) & (squeeze.index >= t - pd.Timedelta(minutes=40))].any()),
            "mom5": asof(mom, t, 5), "AVWAP": float(avwap[avwap.index <= t].iloc[-1]), "chand5": asof(chand, t, 5)}
    print("GSNAP", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in snap.items()}), flush=True)

    # перший вихід за кожним правилом (на закритті бару свого ТФ)
    ex = {}

    def first(name, cond_series, tf, price_series):
        s = cond_series[(cond_series.index + pd.Timedelta(minutes=tf) > t_in + pd.Timedelta(minutes=1)) & cond_series]
        s = s[s.index <= t_end]
        if len(s):
            tt = s.index[0] + pd.Timedelta(minutes=tf)
            px = float(price_series.loc[s.index[0]])
            ex[name] = {"kyiv": str((tt - pd.Timedelta(minutes=1)).tz_convert(KYIV))[:16], "price": round(px, 2), "R": round((px - entry) / sdist, 2)}
        else:
            ex[name] = None

    stop_hit = after[after.low <= stop]
    ex["стоп"] = {"kyiv": str(stop_hit.index[0].tz_convert(KYIV))[:16], "R": -1.0} if len(stop_hit) else None
    first("WT M1 ≥ 60 (твій вихід)", W[1] >= 60, 1, B[1].close)
    first("WT M15 ≥ 60", W[15] >= 60, 15, B[15].close)
    first("BB M3: закриття нижче середньої", b3.close < mid, 3, b3.close)
    first("ADX M3: −DI вище +DI", mdi > pdi, 3, b3.close)
    first("Supertrend M1 розворот", st1 == -1, 1, B[1].close)
    first("Supertrend M5 розворот", st5 == -1, 5, b5.close)
    first("Chandelier M5 (22×3 ATR)", b5.close < chand, 5, b5.close)
    first("M3: закриття нижче свінг-лою", b3.close < sw_conf, 3, b3.close)
    av3 = avwap.reindex(b3.index, method="ffill")
    first("AVWAP від лою: закриття M3 нижче", b3.close < av3, 3, b3.close)
    first("TTM моментум M5 падає 3 бари", (mom < mom.shift(1)) & (mom.shift(1) < mom.shift(2)) & (mom.shift(2) < mom.shift(3)), 5, b5.close)
    for k, v in ex.items():
        print("GEXIT", json.dumps({"rule": k, **(v or {"none": True})}, ensure_ascii=False), flush=True)

    # таблиця кожні 10 хв
    for tt in pd.date_range(t_in, min(t_end, m1.index[-1]), freq="10min"):
        row = {"kyiv": str(tt.tz_convert(KYIV))[11:16], "px": round(float(m1.close[m1.index <= tt].iloc[-1]), 2),
               "WT1": round(asof(W[1], tt, 1)), "WT5": round(asof(W[5], tt, 5)), "WT15": round(asof(W[15], tt, 15)),
               "ADX3": round(asof(ad, tt, 3)), "DI": round(asof(pdi, tt, 3) - asof(mdi, tt, 3)),
               "ST5": int(asof(st5, tt, 5)), "chand5": round(asof(chand, tt, 5), 1), "AVWAP": round(float(avwap[avwap.index <= tt].iloc[-1]), 1),
               "bbmid3": round(asof(mid, tt, 3), 1), "swlo3": round(asof(sw_conf, tt, 3), 1), "mom5": round(asof(mom, tt, 5), 2)}
        print("GDAY", json.dumps(row), flush=True)

    # графік
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w0, w1 = t_in - pd.Timedelta(minutes=75), min(t_end, hi_t + pd.Timedelta(minutes=45))
    v = b3[(b3.index >= w0) & (b3.index <= w1)]
    x = np.arange(len(v))
    ix = {t: i for i, t in enumerate(v.index)}
    fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True, gridspec_kw={"height_ratios": [4, 1.2, 1.2, 1]})
    col = np.where(v.close >= v.open, "#26a69a", "#ef5350")
    ax[0].vlines(x, v.low, v.high, color=col, lw=1)
    ax[0].bar(x, (v.close - v.open).abs().clip(lower=0.05), bottom=np.minimum(v.open, v.close), color=col, width=0.7)
    ax[0].plot(x, mid.reindex(v.index), color="#888", lw=1, label="BB M3 середня")
    ax[0].plot(x, bbu.reindex(v.index), color="#bbb", lw=0.8)
    ax[0].plot(x, bbl.reindex(v.index), color="#bbb", lw=0.8)
    ax[0].plot(x, av3.reindex(v.index), color="#7e57c2", lw=1.5, label="AVWAP від лою")
    ch = chand.reindex(v.index, method="ffill")
    ax[0].plot(x, ch, color="#ff9800", lw=1.5, label="Chandelier M5")
    stl = st5l.where(st5 == 1).reindex(v.index, method="ffill")
    ax[0].plot(x, stl, color="#1e88e5", lw=1, ls="--", label="Supertrend M5 (лонг)")
    ax[0].axhline(entry, color="#1565c0", lw=0.8)
    ax[0].axhline(stop, color="#c62828", lw=0.8, ls=":")
    ie = v.index.searchsorted(t_in.floor("3min"))
    ax[0].annotate("вхід", (ie, entry), xytext=(ie, entry - sdist * 0.9), ha="center", arrowprops=dict(arrowstyle="->"), color="#1565c0")
    ih = v.index.searchsorted(hi_t.floor("3min"))
    ax[0].annotate(f"хай {hi:.1f}\n(+{(hi - entry) / sdist:.1f}R)", (ih, hi), xytext=(ih, hi + sdist * 0.4), ha="center", fontsize=9)
    mk = {"WT M1 ≥ 60 (твій вихід)": "#e53935", "BB M3: закриття нижче середньої": "#616161", "Chandelier M5 (22×3 ATR)": "#ff9800",
          "Supertrend M5 розворот": "#1e88e5", "M3: закриття нижче свінг-лою": "#2e7d32", "AVWAP від лою: закриття M3 нижче": "#7e57c2"}
    for k, c_ in mk.items():
        e_ = ex.get(k)
        if e_:
            tt = pd.Timestamp(e_["kyiv"], tz=KYIV).tz_convert("UTC").floor("3min")
            if tt in ix:
                ax[0].scatter([ix[tt]], [e_["price"]], color=c_, s=60, zorder=5, marker="v")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title(f"{sym} M3 · лонг {t_in.tz_convert(KYIV):%d.%m %H:%M} Київ · ▼ — перший вихід за правилом")
    ax[1].plot(x, ad.reindex(v.index), color="k", label="ADX M3")
    ax[1].plot(x, pdi.reindex(v.index), color="#26a69a", label="+DI")
    ax[1].plot(x, mdi.reindex(v.index), color="#ef5350", label="−DI")
    ax[1].axhline(25, color="#aaa", lw=0.7)
    ax[1].legend(loc="upper left", fontsize=8)
    for tf, c_ in ((1, "#9e9e9e"), (5, "#1e88e5"), (15, "#000")):
        ax[2].plot(x, W[tf].reindex(v.index, method="ffill"), color=c_, label=f"WT M{tf}")
    ax[2].axhline(60, color="#ef5350", lw=0.7)
    ax[2].axhline(-60, color="#26a69a", lw=0.7)
    ax[2].legend(loc="upper left", fontsize=8)
    ax[3].bar(x, mom.reindex(v.index, method="ffill"), color=np.where(mom.reindex(v.index, method="ffill") > 0, "#26a69a", "#ef5350"))
    sq = squeeze.reindex(v.index, method="ffill").fillna(False)
    ax[3].scatter(x[sq.to_numpy()], np.zeros(sq.sum()), color="k", s=6, label="squeeze (сжатие)")
    ax[3].legend(loc="upper left", fontsize=8)
    ax[3].set_ylabel("TTM M5")
    ticks = x[::10]
    ax[3].set_xticks(ticks)
    ax[3].set_xticklabels([v.index[i].tz_convert(KYIV).strftime("%H:%M") for i in ticks])
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    b = base64.b64encode(buf.getvalue()).decode()
    for i in range(0, len(b), 6000):
        print("PNG", "gday.png", i // 6000, b[i:i + 6000], flush=True)
    print("DONE", flush=True)
