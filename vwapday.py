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


def main(inst, day):
    frm = pd.Timestamp(day, tz="UTC")
    b = okx_3m(inst, frm - pd.Timedelta(hours=3), frm + pd.Timedelta(days=1))  # 3 год до — розігріти EMA
    print("DATA", inst, len(b), b.index[0], b.index[-1], flush=True)
    b["sess"] = (b.index.normalize().tz_localize(None).values.astype("datetime64[D]").astype(np.int64))
    ny = b.index.tz_convert("America/New_York")
    nym = ny.hour * 60 + ny.minute
    b["w_all"] = True
    b["w_ny"] = (nym >= 570) & (nym < 960)
    ema, vwap, atr = vwapema.indicators(b)
    kyiv = "Europe/Kyiv"
    last = b.index[-1] + pd.Timedelta(minutes=3)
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
             "Вхід — правило з відео (після перетину свічка закрилась за EMA9 і VWAP), вихід — закриття свічки за EMA9, стоп 1.5×ATR(14).", "", diag, ""]
    for win, title in (("all", "Цілодобово"), ("ny", "Лише сесія Нью-Йорка (16:30–23:00 Києва)")):
        t = vwapema.simulate(b, ema, vwap, atr, "close", "atr", win, FEE, "confirm", keep_open=True)
        lines += [f"## {title}", ""]
        if t is None:
            lines += ["Угод немає.", ""]
            continue
        t = t[t["time"] >= frm]
        lines += ["| # | вхід (Київ) | напрям | ціна входу | ціна виходу | результат | після комісії |",
                  "|---|---|---|---|---|---|---|"]
        for k, (_, r) in enumerate(t.iterrows(), 1):
            lines.append(f"| {k} | {r['time'].tz_convert(kyiv):%H:%M} | {'лонг' if r['dir'] == 1 else 'шорт'} | {r['entry']:.1f} | "
                         f"{r['exit']:.1f}{' (відкрита)' if r['open'] else ''} | {100 * r['gross']:+.2f}% | {100 * r['net']:+.2f}% |")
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
