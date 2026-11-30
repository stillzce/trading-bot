"""Розбір угод демо-бота з останнього оновлення (25.11 19:40 UTC) для документа. Режим tradesdoc.
1) Реальні угоди зі стану бота (журнал + відкриті).
2) Відтворення рушія на хвилинках OKX за той самий період — звідки дно, ланцюжок ТФ, FVG закріпу.
3) MFE/MAE кожної угоди з хвилинок і графік у out/."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bot
import mtf
from bt4 import resample
from bt7 import session_table_crypto

LIVE0 = pd.Timestamp("2026-11-25 19:40", tz="UTC")
KYIV = "Europe/Kyiv"
TFM = mtf.MIN
LAB = bot.TF_LABEL


def tmin(ts):
    return int(ts.value // 60_000_000_000)


def replay(m1, h1):
    D = mtf.prep(m1)
    sess = session_table_crypto(h1)
    s_start = sess["start"].values.astype("datetime64[m]").astype(np.int64)
    bias, note_h, note_l = sess["bias"].to_numpy(), sess["pdh"].to_numpy(), sess["pdl"].to_numpy()
    d15 = resample(m1, 15)
    atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
    t15 = D["15m"]["t"]

    def atr_at(t):
        k = int(np.searchsorted(t15, t, side="right")) - 1
        return atr15[k] if k >= 14 else None

    def bias_at(t):
        k = int(np.searchsorted(s_start, t, side="right")) - 1
        return bias[k] if 0 <= k < len(bias) else None

    eng = mtf.Engine(1.5, "fvg", "trig", "3m", True, "15m")
    xeng = mtf.Engine(1.5, "fvg", "trig", "3m", False, None)
    ti = {tf: 0 for tf in mtf.TFS}
    a1 = D["1m"]
    live0 = tmin(LIVE0)
    trades, sigs_all, pos = [], [], None
    for k in range(len(a1["t"])):
        t = int(a1["t"][k])
        closed = {}
        for tf in mtf.TFS:
            arr = D[tf]
            j = ti[tf]
            if j < len(arr["t"]) and arr["t"][j] <= t:
                ti[tf] = j + 1
                closed[tf] = (arr["h"][j], arr["l"][j], arr["c"][j], arr["w"][j])
        m1b = (a1["h"][k], a1["l"][k], a1["c"][k])
        at = atr_at(t)
        sig = eng.step(t, closed, m1b, at)
        xs = xeng.step(t, closed, m1b, at)
        if t < live0:
            continue
        for s in sig:
            sigs_all.append({"t": t, "sg": s[0], "base": s[1], "ftf": s[2], "price": s[3], "dno": s[4],
                             "zones": list(s[5]), "fvg": list(s[6]), "bias": bias_at(t)})
        if pos is not None:
            lo = a1["l"][k] if pos["sg"] == 1 else a1["h"][k]
            if (pos["sg"] == 1 and lo <= pos["stop"]) or (pos["sg"] == -1 and lo >= pos["stop"]):
                pos.update(exit=pos["stop"], r=-1.0, how="стоп", t1=t)
                trades.append(pos); pos = None
        if pos is not None:
            for s in xs + sig:
                if s[0] == -pos["sg"] and mtf.TFS.index(s[1]) >= mtf.TFS.index(pos["base"]):
                    pos.update(exit=s[3], r=pos["sg"] * (s[3] - pos["entry"]) / pos["R"], how="реверс", t1=t,
                               rev_base=s[1])
                    trades.append(pos); pos = None
                    break
        for s in sig:
            if pos is not None:
                break
            sg, base, ftf, price, dno, zt, fvg = s
            if bias_at(t) != ("BULL" if sg == 1 else "BEAR"):
                continue
            stop = dno - sg * price * 0.0001
            R = sg * (price - stop)
            if R <= price * 0.0003:
                continue
            pos = {"sg": sg, "entry": price, "stop": stop, "R": R, "base": base, "ftf": ftf, "t0": t, "dno": dno,
                   "zones": list(zt), "fvg": list(fvg), "bias": bias_at(t)}
    if pos is not None:
        pos["how"] = "відкрита"
        trades.append(pos)
    return trades, sigs_all, D


def path_stats(m1, sg, entry, R, t0, t1):
    seg = m1[(m1.index >= t0) & (m1.index < t1)]
    if seg.empty:
        return None
    fav = ((seg["high"] - entry) if sg == 1 else (entry - seg["low"])) / R
    adv = ((entry - seg["low"]) if sg == 1 else (seg["high"] - entry)) / R
    i = int(np.argmax(fav.to_numpy()))
    hit1 = np.flatnonzero(fav.to_numpy() >= 1)
    return {"mfe": round(float(fav.max()), 2), "mfe_t": str(seg.index[i].tz_convert(KYIV))[:16],
            "mae": round(float(adv.max()), 2), "first_1R": str(seg.index[hit1[0]].tz_convert(KYIV))[:16] if len(hit1) else None,
            "last": float(seg["close"].iloc[-1])}


def chart(m1, tr, rp, path):
    sg = 1 if tr["side"] == "LONG" else -1
    t0, t1 = tr["_t0"], tr["_t1"]
    span = (t1 - t0).total_seconds() / 60
    for tf in ("1m", "3m", "5m", "15m", "30m", "1H", "2H", "4H"):
        if TFM[tf] >= TFM.get(tr["tf"], 1) and (span + 60 * TFM[tf]) / TFM[tf] <= 150:
            break
    d = m1 if tf == "1m" else resample(m1, TFM[tf])
    d = d[(d.index >= t0 - pd.Timedelta(minutes=50 * TFM[tf])) & (d.index <= t1 + pd.Timedelta(minutes=20 * TFM[tf]))]
    if d.empty:
        return None
    wt1, wt2 = bot.wavetrend(m1 if tf == "1m" else resample(m1, TFM[tf]))
    wt1, wt2 = wt1.reindex(d.index), wt2.reindex(d.index)
    bg, fg, grid = "#131722", "#d1d4dc", "#2a2e39"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04),
                                  facecolor=bg)
    n = len(d); x = np.arange(n)
    col = np.where((d["close"] >= d["open"]).to_numpy(), "#26a69a", "#ef5350")
    if rp and rp.get("fvg"):
        a, b = sorted(rp["fvg"])
        ax.axhspan(a, b, color="#f9a825", alpha=0.25, lw=0)
        ax.text(1, (a + b) / 2, f"FVG {LAB[rp['ftf']]} (закріп)", color="#f9a825", fontsize=8, va="center")
    ax.vlines(x, d["low"], d["high"], color=col, lw=0.8)
    hb = np.maximum(np.abs(d["close"] - d["open"]).to_numpy(), (d["high"].max() - d["low"].min()) * 0.0015)
    ax.bar(x, hb, bottom=np.minimum(d["open"], d["close"]).to_numpy(), color=col, width=0.65)
    lv = [(tr["entry"], "вхід", "#2962ff", "-"), (tr["stop0"], "стоп", "#ef5350", "--")]
    if rp:
        lv.append((rp["dno"], "дно" if sg == 1 else "вершина", "#d1d4dc", ":"))
    for k in (1, 2, 3):
        lv.append((tr["entry"] + sg * k * tr["R"], f"+{k}R", "#66bb6a", ":"))
    for lvl, name, c, ls in lv:
        ax.axhline(lvl, color=c, ls=ls, lw=0.9)
        ax.text(n + 12, lvl, f"{name} {bot.fmt(lvl)}", color=c, ha="right", va="bottom", fontsize=7)
    ix = lambda ts: int(np.clip(d.index.searchsorted(ts) - (0 if ts in d.index else 1), 0, n - 1))
    ax.annotate("▲ вхід" if sg == 1 else "▼ вхід", (ix(t0), tr["entry"]), color="#2962ff", fontsize=9, ha="center",
                va="top" if sg == 1 else "bottom")
    if tr.get("exit_px"):
        ax.annotate("✕ вихід", (ix(t1), tr["exit_px"]), color="#ffb74d", fontsize=9, ha="center", va="bottom")
    ax2.plot(x, wt1, color="#26a69a", lw=1); ax2.plot(x, wt2, color="#ef5350", lw=1, ls=":")
    for l in (60, -60):
        ax2.axhline(l, color="#787b86", lw=0.6, ls="--")
    for a in (ax, ax2):
        a.set_facecolor(bg); a.tick_params(colors=fg, labelsize=8); a.grid(color=grid, lw=0.5)
        for sp in a.spines.values():
            sp.set_color(grid)
        a.yaxis.tick_right()
    ticks = np.linspace(0, n - 1, 6).astype(int)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([d.index[i].tz_convert(KYIV).strftime("%d.%m %H:%M") for i in ticks])
    lo = min(d["low"].min(), tr["stop0"]); hi = max(d["high"].max(), tr["stop0"])
    ax.set_ylim(lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06); ax.set_xlim(-1, n + 13)
    ax.set_title(f"{tr['sym']} · {tr['side']} · вхід {tr['_t0'].tz_convert(KYIV):%d.%m %H:%M} (Київ) · графік {LAB[tf]}",
                 color=fg, fontsize=10, loc="left")
    ax2.set_ylabel(f"WT {LAB[tf]}", color=fg, fontsize=8)
    fig.savefig(path, dpi=105, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    return tf


def run(src):
    now = pd.Timestamp.now(tz="UTC")
    okx = src if type(src).__name__ == "OkxSource" else getattr(src, "okx", None)
    os.environ["OKX_MAX_PAGES"] = "700"
    st = bot.load_state()
    real = [dict(j, status="закрита") for j in st.get("journal", [])] + [dict(t, status="відкрита") for t in st.get("trades", [])]
    real = [r for r in real if r.get("mtf") and pd.Timestamp(r["ts_open"]) >= LIVE0]
    for r in real:
        r["_t0"] = pd.Timestamp(r["ts_open"])
        if r["status"] == "закрита":
            loc = pd.Timestamp(f"{r['close_date']} {r['t_close']}").tz_localize(KYIV).tz_convert("UTC")
            r["_t1"] = loc
        else:
            r["_t1"] = now
    out = Path("out"); out.mkdir(exist_ok=True)
    allrep = {}
    for sym in bot.SYMBOLS:
        m1 = okx.bars(sym, "1m", LIVE0 - pd.Timedelta(days=32)).astype(float)
        h1 = okx.bars(sym, "1H", LIVE0 - pd.Timedelta(days=90)).astype(float)
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
        h1 = h1[h1.index + pd.Timedelta(hours=1) <= now.floor("min")]
        print("DATA", sym, len(m1), m1.index[0], "→", m1.index[-1], flush=True)
        rtr, sigs, D = replay(m1[["open", "high", "low", "close", "volume"]], h1[["open", "high", "low", "close"]])
        allrep[sym] = rtr
        for x in rtr:
            print("REPLAY", json.dumps({"sym": sym, **{k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in x.items()},
                                        "t0k": str(pd.Timestamp(x["t0"] * 60_000_000_000, tz="UTC").tz_convert(KYIV))[:16],
                                        "t1k": str(pd.Timestamp(x["t1"] * 60_000_000_000, tz="UTC").tz_convert(KYIV))[:16] if x.get("t1") else None},
                                       ensure_ascii=False, default=float), flush=True)
        for s in sigs:
            print("SIG", json.dumps({"sym": sym, **s, "tk": str(pd.Timestamp(s["t"] * 60_000_000_000, tz="UTC").tz_convert(KYIV))[:16]},
                                    ensure_ascii=False, default=float), flush=True)
        for n, r in enumerate(sorted([r for r in real if r["sym"] == sym], key=lambda r: r["_t0"])):
            sg = 1 if r["side"] == "LONG" else -1
            rp = None
            for x in rtr:
                dt = abs(x["t0"] - tmin(r["_t0"]))
                if x["sg"] == sg and dt <= 90:
                    rp = x
                    break
            ps = path_stats(m1, sg, r["entry"], r["R"], r["_t0"], r["_t1"])
            if r["status"] == "закрита":
                r["exit_px"] = r["entry"] + sg * r["total"] * r["R"]
            png = out / f"{sym}_{r['_t0']:%m%d_%H%M}_{r['side']}.png"
            try:
                ctf = chart(m1, r, rp, png)
            except Exception as e:
                print("chart err", e, flush=True); ctf = None
            if ctf:
                import base64
                b64 = base64.b64encode(png.read_bytes()).decode()
                for ci in range(0, len(b64), 6000):
                    print("PNG", png.name, ci // 6000, b64[ci:ci + 6000], flush=True)
            print("REAL", json.dumps({"sym": sym, "side": r["side"], "status": r["status"],
                                      "t0k": str(r["_t0"].tz_convert(KYIV))[:16], "t1k": str(r["_t1"].tz_convert(KYIV))[:16],
                                      "entry": r["entry"], "stop": r["stop0"], "R": r["R"], "risk%": round(r["R"] / r["entry"] * 100, 3),
                                      "base": r.get("base"), "ftf": r["tf"], "how": r.get("how"), "total": r.get("total"),
                                      "okx_pnl": (r.get("okx") or {}).get("pnl_acc"), "okx_fee": (r.get("okx") or {}).get("fee_acc"),
                                      "okx_risk": (r.get("okx") or {}).get("risk"),
                                      "unreal_R": round(sg * (ps["last"] - r["entry"]) / r["R"], 2) if ps and r["status"] == "відкрита" else None,
                                      "path": ps, "chart": png.name if ctf else None, "chart_tf": ctf,
                                      "replay": {k: rp.get(k) for k in ("zones", "dno", "fvg", "base", "ftf", "bias", "how", "r", "entry")} if rp else None},
                                     ensure_ascii=False, default=float), flush=True)
