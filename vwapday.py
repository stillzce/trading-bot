"""EMA9 × VWAP (правила з рилса) на одному дні крипти з OKX — список угод.
Запуск: python vwapday.py BTC-USDT 2026-12-12  (день за UTC; VWAP-сесія крипти в TradingView — з 00:00 UTC)
Читає запит із vwapday.req, якщо аргументів немає. Пише results/vwapday.md."""
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

import vwapema

FEE = 0.001  # OKX taker 0.05% × 2 (вхід+вихід)
EXIT = "vwap"  # вихід: свічка закрилась за VWAP (варіант Богдана); "close" — за EMA9, як у відео


def okx_3m(inst, frm, to):
    rows, after = [], None
    s = requests.Session()
    for _ in range(60):
        params = {"instId": inst, "bar": "3m", "limit": 100}
        if after:
            params["after"] = after
        r = s.get("https://www.okx.com/api/v5/market/history-candles", params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(2)
            continue
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        rows += data
        after = int(data[-1][0])
        if after <= int(frm.timestamp() * 1000):
            break
        time.sleep(0.15)
    df = pd.DataFrame([(int(x[0]), *map(float, x[1:6]), x[8] if len(x) > 8 else "1") for x in rows],
                      columns=["t", "open", "high", "low", "close", "volume", "confirm"])
    df["t"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df = df.set_index("t").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df["confirm"] == "1"]  # лише закриті свічки
    return df[(df.index >= frm) & (df.index < to)][["open", "high", "low", "close", "volume"]]


def exit_of(b, ema, atr, r, vwap=None, exitk="close", stopk="atr"):
    """Свічка виходу і причина (повторює логіку vwapema.simulate для вікна all)."""
    i0 = b.index.get_loc(r["time"])
    o, h, l, c = (b[x].to_numpy() for x in ("open", "high", "low", "close"))
    st = r["entry"] - r["dir"] * r["risk"]
    for i in range(i0 + 1, len(b)):
        if b["sess"].iat[i] != b["sess"].iat[i - 1]:
            return b.index[i - 1], "кінець дня"
        if stopk == "atr" and ((l[i] <= st) if r["dir"] == 1 else (h[i] >= st)):
            return b.index[i], "стоп 1.5×ATR"
        line, nm = (vwap, "VWAP") if exitk == "vwap" else (ema, "EMA9")
        if (c[i] < line[i]) if r["dir"] == 1 else (c[i] > line[i]):
            return b.index[i], f"свічка закрилась за {nm}"
    return b.index[-1], "ще відкрита"


def chart(b, ema, vwap, t, inst, day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = b.index.tz_convert("Europe/Kyiv").tz_localize(None)
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw={"height_ratios": [1, 1]})
    for ax, sl, title in ((axes[0], slice(None), "весь день"), (axes[1], slice(0, 50), "02:00–04:30 Києва крупно")):
        xx, o, h, l, c = x[sl], *(b[k].to_numpy()[sl] for k in ("open", "high", "low", "close"))
        wdt = pd.Timedelta(minutes=2)
        for xi, oi, hi, li, ci in zip(xx, o, h, l, c):
            col = "#26a69a" if ci >= oi else "#ef5350"
            ax.vlines(xi, li, hi, color=col, lw=0.7)
            ax.add_patch(plt.Rectangle((xi - wdt / 2, min(oi, ci)), wdt, max(abs(ci - oi), 1e-9), color=col))
        ax.plot(xx, ema[sl], color="#1e40af", lw=1.3, label="EMA9 (close)")
        ax.plot(xx, vwap[sl], color="#f59e0b", lw=1.6, label="VWAP дня (з 02:00 Києва, OHLC4)")
        for _, r in t.iterrows():
            et, xt = r["time"].tz_convert("Europe/Kyiv").tz_localize(None), r["exit_time"].tz_convert("Europe/Kyiv").tz_localize(None)
            if et < xx[0] or et > xx[-1]:
                continue
            ax.scatter(et, r["entry"], marker="^" if r["dir"] == 1 else "v", s=120,
                       color="#16a34a" if r["dir"] == 1 else "#dc2626", zorder=5)
            if xt <= xx[-1]:
                ax.scatter(xt, r["exit"], marker="x", s=100, color="black", zorder=5)
        ax.set_title(f"{inst} M3 · {day} · {title} · ▲▼ вхід, × вихід")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/vwapday.png", dpi=110)


def main(inst, day):
    frm = pd.Timestamp(day, tz="UTC")
    b = okx_3m(inst, frm - pd.Timedelta(hours=24), frm + pd.Timedelta(days=1))  # добу до — EMA9 тягнеться з учора
    print("DATA", inst, len(b), b.index[0], b.index[-1], flush=True)
    b["sess"] = (b.index.normalize().tz_localize(None).values.astype("datetime64[D]").astype(np.int64))
    ny = b.index.tz_convert("America/New_York")
    nym = ny.hour * 60 + ny.minute
    b["w_all"] = True
    b["w_ny"] = (nym >= 570) & (nym < 960)
    ema, vwap, atr = vwapema.indicators(b)
    kyiv = "Europe/Kyiv"
    last = b.index[-1] + pd.Timedelta(minutes=3)
    # перевірка: EMA9 з добою історії vs лише з 3 год історії — на старті дня мають збігатися
    b3 = b[b.index >= frm - pd.Timedelta(hours=3)]
    e3, _, _ = vwapema.indicators(b3)
    k0 = b.index.get_indexer([frm])[0]
    k3 = b3.index.get_indexer([frm])[0]
    emachk = (f"EMA9 о 02:00 Києва: {ema[k0]:.2f} (історія з учора) vs {e3[k3]:.2f} (лише 3 год історії); "
              f"о 02:30: {ema[k0 + 10]:.2f} vs {e3[k3 + 10]:.2f}.")
    dd = ema - vwap
    today = (b.index >= frm)
    gaps = b.index.to_series().diff().dt.total_seconds().div(60)
    big = gaps[gaps > 3]
    crosses = int(((dd[1:] * dd[:-1]) < 0)[today[1:]].sum())
    diag = (f"Діагностика: свічок {len(b)} ({b.index[0].tz_convert('Europe/Kyiv'):%d.%m %H:%M} — "
            f"{b.index[-1].tz_convert('Europe/Kyiv'):%d.%m %H:%M} Києва), пропусків >3 хв: {len(big)}"
            + (f" (найбільший {big.max():.0f} хв о {big.idxmax().tz_convert('Europe/Kyiv'):%H:%M})" if len(big) else "")
            + f", перетинів EMA9/VWAP за день: {crosses}.")
    lines = [f"# EMA9 × VWAP, {inst}, M3, {day} (UTC-день, VWAP з 00:00 UTC)", "",
             f"Дані OKX, закриті свічки до {last.tz_convert(kyiv):%H:%M} Києва. Комісія {FEE * 100:.1f}% на угоду (taker 0.05% × 2). "
             "Вхід — закриття свічки, де EMA9 перетнула VWAP; вихід — свічка закрилась за "
             + ("VWAP" if EXIT == "vwap" else "EMA9") + ", без стопу.", "", diag, "", emachk, ""]
    for win, title in (("all", "Цілодобово"), ("ny", "Лише сесія Нью-Йорка (16:30–23:00 Києва)")):
        t = vwapema.simulate(b, ema, vwap, atr, EXIT, "none", win, FEE, "cross", keep_open=True)
        lines += [f"## {title}", ""]
        if t is None:
            lines += ["Угод немає.", ""]
            continue
        t = t[t["time"] >= frm].copy()
        if not len(t):
            lines += ["Угод немає.", ""]
            continue
        t["exit_time"], t["why"] = zip(*[exit_of(b, ema, atr, r, vwap, EXIT, "none") for _, r in t.iterrows()]) if len(t) else ([], [])
        if win == "all":
            chart(b[b.index >= frm], ema[b.index >= frm], vwap[b.index >= frm], t, inst, day)
        lines += ["| # | вхід (Київ) | напрям | ціна входу | вихід (Київ) | ціна виходу | чому вихід | результат | після комісії |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, (_, r) in enumerate(t.iterrows(), 1):
            lines.append(f"| {k} | {r['time'].tz_convert(kyiv):%H:%M} | {'лонг' if r['dir'] == 1 else 'шорт'} | {r['entry']:.1f} | "
                         f"{r['exit_time'].tz_convert(kyiv):%H:%M} | {r['exit']:.1f}{' (відкрита)' if r['open'] else ''} | {r['why']} | {100 * r['gross']:+.2f}% | {100 * r['net']:+.2f}% |")
        g, nn = t["gross"].to_numpy(), t["net"].to_numpy()
        pf = lambda x: (x[x > 0].sum() / -x[x < 0].sum()) if (x < 0).any() else float("inf")
        lines += ["", f"Угод: {len(t)}, прибуткових: {(nn > 0).sum()} ({100 * (nn > 0).mean():.0f}%). "
                      f"Сума: {100 * g.sum():+.2f}% без комісії, {100 * nn.sum():+.2f}% з комісією. "
                      f"PF: {pf(g):.2f} без комісії, {pf(nn):.2f} з комісією.", ""]
    os.makedirs("results", exist_ok=True)
    with open("results/vwapday.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv[1:] or open("vwapday.req").read().split()
    main(a[0], a[1])
