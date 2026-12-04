import json
"""Графіки окремих угод рушія MTF v2 (дослідження). Режим v2chart:SYM:YYYY-MM-DD HH:MM (київський час входу)[,…]."""
import base64
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bot
import mtf
import mtfv2
from bt4 import resample
from bt7 import session_table_crypto
from mtffeat import load

KYIV = "Europe/Kyiv"
LAB = bot.TF_LABEL


def ts(t):
    return pd.Timestamp(t * 60_000_000_000, tz="UTC")


def candles(ax, ax2, d, w, title, marks, bands, lines):
    bg, fg, grid = "#131722", "#d1d4dc", "#2a2e39"
    n = len(d); x = np.arange(n)
    col = np.where((d["close"] >= d["open"]).to_numpy(), "#26a69a", "#ef5350")
    for lo, hi, colr, txt in bands:
        ax.axhspan(lo, hi, color=colr, alpha=0.22, lw=0)
        ax.text(1, hi, txt, color=colr, fontsize=8, va="bottom")
    ax.vlines(x, d["low"], d["high"], color=col, lw=0.8)
    rng = d["high"].max() - d["low"].min()
    ax.bar(x, np.maximum(np.abs(d["close"] - d["open"]).to_numpy(), rng * 0.002),
           bottom=np.minimum(d["open"], d["close"]).to_numpy(), color=col, width=0.65)
    for lvl, name, c, ls in lines:
        ax.axhline(lvl, color=c, ls=ls, lw=0.9)
        ax.text(n + 1, lvl, f"{name} {bot.fmt(lvl)}", color=c, fontsize=7, va="center")
    idx = lambda t: int(np.clip(d.index.searchsorted(t, side="right") - 1, 0, n - 1))
    for t, y, txt, c in marks:
        ax.annotate(txt, (idx(t), y), color=c, fontsize=9, ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.6), xytext=(idx(t), y + rng * 0.06))
    ax2.plot(x, w.reindex(d.index), color="#26a69a", lw=1)
    for l in (60, -60):
        ax2.axhline(l, color="#787b86", lw=0.6, ls="--")
    for a in (ax, ax2):
        a.set_facecolor(bg); a.tick_params(colors=fg, labelsize=8); a.grid(color=grid, lw=0.5)
        for sp in a.spines.values():
            sp.set_color(grid)
    tk = np.linspace(0, n - 1, 6).astype(int)
    ax2.set_xticks(tk); ax2.set_xticklabels([d.index[i].tz_convert(KYIV).strftime("%d.%m %H:%M") for i in tk])
    ax.set_xlim(-1, n + 14)
    ax.set_title(title, color=fg, fontsize=10, loc="left")



def _png(fig):
    buf = io.BytesIO(); fig.savefig(buf, dpi=100, bbox_inches="tight", facecolor="#131722"); plt.close(fig)
    return buf.getvalue()


def entry_png(ohlc, sym, x):
    """Графік входу: ТФ закріпу (або старший, якщо довго), від старту сетапу до виходу (або до входу, якщо ще відкрита)."""
    sg = x["sg"]; side = "LONG" if sg == 1 else "SHORT"
    tf = x["ftf"]; mins = mtf.MIN[tf]
    t_a, t_b = ts(x["start"]), ts(x.get("t1") or x["t0"])
    span = (t_b - t_a).total_seconds() / 60
    while span / mins > 120 and tf != "12H":
        tf = mtf.TFS[mtf.TFS.index(tf) + 1]; mins = mtf.MIN[tf]
    dd = ohlc if tf == "1m" else resample(ohlc, mins)
    w, _ = bot.wavetrend(dd)
    d = dd[(dd.index >= t_a - pd.Timedelta(minutes=30 * mins)) & (dd.index <= t_b + pd.Timedelta(minutes=12 * mins))]
    bands = [(min(x["zone"]), max(x["zone"]), "#f9a825", f"зона закріпу FVG {LAB[x['ftf']]}")]
    if x.get("obst_z"):
        bands.append((min(x["obst_z"]), max(x["obst_z"]), "#ef5350", f"перешкода FVG {LAB.get(x['obst_tf'], x['obst_tf'])} ({x['obst_R']}R)"))
    lines = [(x["entry"], "вхід", "#2962ff", "-"), (x["stop"], "стоп", "#ef5350", "--"), (x["ext"], "екстремум", "#d1d4dc", ":")]
    marks = [(t_a, (d["low"].min() if sg == 1 else d["high"].max()), "старт сетапу", "#d1d4dc"),
             (ts(x["t0"]), x["entry"], "вхід", "#2962ff")]
    if x.get("t1") and x.get("exit") is not None:
        marks.append((t_b, x["exit"], "вихід", "#ffb74d"))
    t0k = str(ts(x["t0"]).tz_convert(KYIV))[:16]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04), facecolor="#131722")
    candles(ax, ax2, d, w, f"{sym} · {side} · v2 · вхід {t0k} (Київ) · закріп {LAB[x['ftf']]} · графік {LAB[tf]}", marks, bands, lines)
    ax2.set_ylabel(f"WT {LAB[tf]}", color="#d1d4dc", fontsize=8)
    return _png(fig)


def exit_png(ohlc, sym, x):
    """Графік виходу на ТФ виходу: зона FVG, за якою вийшли."""
    xz = x.get("xz")
    if not xz or not x.get("t1"):
        return None
    sg = x["sg"]
    t_b = ts(x["t1"])
    etf = x["how"].split()[-1] if x["how"].startswith("вихід") else "1m"
    em = mtf.MIN.get(etf, 1)
    dd2 = ohlc if etf == "1m" else resample(ohlc, em)
    w2, _ = bot.wavetrend(dd2)
    d2 = dd2[(dd2.index >= ts(x["t0"]) - pd.Timedelta(minutes=40 * em)) & (dd2.index <= t_b + pd.Timedelta(minutes=25 * em))]
    bands2 = [(min(xz[1]), max(xz[1]), "#ab47bc", f"FVG {LAB[etf]}, за яким вихід")]
    lines2 = [(x["entry"], "вхід", "#2962ff", "-"), (x["stop"], "стоп", "#ef5350", "--")]
    marks2 = [(ts(xz[0]), (d2["high"].max() if sg == 1 else d2["low"].min()), f"WT {LAB[etf]} {'≥60' if sg == 1 else '≤−60'}", "#ab47bc"),
              (t_b, x["exit"], "вихід", "#ffb74d")]
    t1k = str(t_b.tz_convert(KYIV))[:16]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04), facecolor="#131722")
    candles(ax, ax2, d2, w2, f"{sym} · вихід {t1k} · графік {LAB[etf]}", marks2, bands2, lines2)
    ax2.set_ylabel(f"WT {LAB[etf]}", color="#d1d4dc", fontsize=8)
    return _png(fig)

def run(arg):
    sym, rest = arg.split(":", 1)
    wants = [pd.Timestamp(x.strip()).tz_localize(KYIV).tz_convert("UTC") for x in rest.split(",")]
    now = pd.Timestamp.now(tz="UTC")
    frm = min(wants).floor("D") - pd.Timedelta(days=40)
    m1, _, _ = load(sym, frm, now, now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    d1 = mtfv2.daily(sym, now)
    d1 = d1[d1.index + pd.Timedelta(days=1) <= now.floor("min")]
    D = mtf.prep(m1[["open", "high", "low", "close", "volume"]])
    w1 = d1.resample("W-MON", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    DD = {}
    for nm, df, mins in (("1D", d1, 1440), ("1W", w1, 10080)):
        df = df[df.index < m1.index[-1]]
        DD[nm] = {"t": (df.index + pd.Timedelta(minutes=mins)).values.astype("datetime64[m]").astype(np.int64),
                  "h": df["high"].to_numpy(), "l": df["low"].to_numpy(), "c": df["close"].to_numpy()}
    h1 = resample(m1[["open", "high", "low", "close", "volume"]], 60)
    sess = session_table_crypto(h1)
    s_start = sess["start"].values.astype("datetime64[m]").astype(np.int64)
    bias = sess["bias"].to_numpy()
    d15 = resample(m1[["open", "high", "low", "close", "volume"]], 15)
    atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
    t15 = D["15m"]["t"]
    atr_at = lambda t: (atr15[k] if (k := int(np.searchsorted(t15, t, side="right")) - 1) >= 14 else None)
    bias_at = lambda t: (bias[k] if 0 <= (k := int(np.searchsorted(s_start, t, side="right")) - 1) < len(bias) else None)
    tr = mtfv2.run_engine(D, DD, atr_at, bias_at, 0, int((frm + pd.Timedelta(days=20)).value // 60_000_000_000), 1)
    ohlc = m1[["open", "high", "low", "close", "volume"]]
    lo_t = int((min(wants) - pd.Timedelta(days=2)).value // 60_000_000_000)
    hi_t = int((max(wants) + pd.Timedelta(days=2)).value // 60_000_000_000)
    for p in sorted(tr, key=lambda p: p["t0"]):
        if lo_t <= p["t0"] <= hi_t:
            print("NEAR", sym, "LONG" if p["sg"] == 1 else "SHORT", str(ts(p["t0"]).tz_convert(KYIV))[:16], "→",
                  str(ts(p["t1"]).tz_convert(KYIV))[:16], p["how"], "закріп", p["ftf"], "дно", p["tfs"],
                  "r", round(p["sg"] * (p["exit"] - p["entry"]) / p["R"], 2), "старт", str(ts(p["start"]).tz_convert(KYIV))[:16],
                  flush=True)
    for want in wants:
        tw = int(want.value // 60_000_000_000)
        x = min(tr, key=lambda p: abs(p["t0"] - tw)) if tr else None
        if x is None or abs(x["t0"] - tw) > 24 * 60:
            print("NOTFOUND", sym, want, flush=True)
            continue
        sg = x["sg"]
        side = "LONG" if sg == 1 else "SHORT"
        info = {k: x.get(k) for k in ("ftf", "tmin", "tfs", "how", "entry", "stop", "exit", "zone", "obst_R", "obst_tf", "obst_z", "ext")}
        info["start"] = str(ts(x["start"]).tz_convert(KYIV))[:16]
        info["t0"] = str(ts(x["t0"]).tz_convert(KYIV))[:16]
        info["t1"] = str(ts(x["t1"]).tz_convert(KYIV))[:16]
        info["r"] = round(sg * (x["exit"] - x["entry"]) / x["R"], 3)
        xz = x.get("xz")
        if xz:
            info["exit_arm"] = {"t": str(ts(xz[0]).tz_convert(KYIV))[:16], "zone": xz[1]}
        print("INFO", sym, side, info, flush=True)
        name = f"{sym}_{want.tz_convert(KYIV):%m%d_%H%M}"
        try:
            for nm_, fn_ in (("entry", entry_png), ("exit", exit_png)):
                pass
            tf = x["ftf"]; mins = mtf.MIN[tf]
            t_a, t_b = ts(x["start"]), ts(x.get("t1") or x["t0"])
            while (t_b - t_a).total_seconds() / 60 / mins > 120 and tf != "12H":
                tf = mtf.TFS[mtf.TFS.index(tf) + 1]; mins = mtf.MIN[tf]
            dd = ohlc if tf == "1m" else resample(ohlc, mins)
            w, _ = bot.wavetrend(dd)
            d = dd[(dd.index >= t_a - pd.Timedelta(minutes=30 * mins)) & (dd.index <= t_b + pd.Timedelta(minutes=12 * mins))]
            wv = w.reindex(d.index)
            rows = [[str(k.tz_convert(KYIV))[:16], round(float(r.open), 6), round(float(r.high), 6), round(float(r.low), 6),
                     round(float(r.close), 6), round(float(wv.loc[k]), 1)] for k, r in d.iterrows()]
            print("OHLC", json.dumps({"name": name, "tf": tf, "rows": rows, "trade": {k: (str(v) if not isinstance(v, (int, float, list, str)) else v)
                  for k, v in x.items() if k in ("sg", "entry", "stop", "exit", "zone", "obst_z", "obst_tf", "ext", "ftf", "how", "tfs")},
                  "t0": str(ts(x["t0"]).tz_convert(KYIV))[:16], "t1": str(ts(x["t1"]).tz_convert(KYIV))[:16] if x.get("t1") else None,
                  "start": str(ts(x["start"]).tz_convert(KYIV))[:16]}, default=float), flush=True)
        except Exception as e_:
            print("OHLC-ERR", e_, flush=True)
        for suf, png in (("entry", entry_png(ohlc, sym, x)), ("exit", exit_png(ohlc, sym, x))):
            if png is None:
                continue
            b = base64.b64encode(png).decode()
            for i in range(0, len(b), 6000):
                print("PNG", f"{name}_{suf}.png", i // 6000, b[i:i + 6000], flush=True)
