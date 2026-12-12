"""Бектест стратегії з рилса @austin.daytrades: EMA9 × VWAP на 3-хвилинках.
Оригінал (опціони на акції): EMA9 перетинає VWAP униз — путы, угору — коли.
Вихід: свічка на M3 пробила EMA9 — закрити; фейкаут — вийти на -25…-30% (премії опціону).

Тут — на EURUSD, GBPUSD, XAUUSD (хвилинки Dukascopy з 2019-10), лонг/шорт замість опціонів.
EMA9 від close, VWAP анкер — сесія (форекс-день з 17:00 Нью-Йорка, як у TradingView), джерело (O+H+L+C)/4,
обсяг — кількість тиків Dukascopy. Вхід — на закритті свічки з перетином.

Варіанти:
  вхід   cross   — на закритті свічки, де EMA9 перетнула VWAP
         confirm — правило 2 з відео: після перетину чекаємо першу свічку, що ЗАКРИЛАСЬ вище EMA9 і вище VWAP
                   (для шорту — нижче обох); один вхід на одне перетинання, протилежне перетинання скасовує очікування
  вихід  close — свічка ЗАКРИЛАСЬ по той бік EMA9 (вихід по close) — як у відео
         vwap  — свічка ЗАКРИЛАСЬ по той бік VWAP (вихід по close) — варіант Богдана
         wick  — тінь торкнулась EMA9 (вихід по EMA9)
  стоп   none  — без стопу
         atr   — стоп 1.5×ATR(14) M3 (замінник «-25…-30% премії»)
  вікно  all   — входи цілодобово, примусове закриття на кінці форекс-дня
         ldn   — входи 08:00–16:30 Лондона, закриття о 16:30
         ny    — входи 09:30–16:00 Нью-Йорка (як в оригіналі), закриття о 16:00
Витрати — mtfx.COST (спред+комісія, частка ціни за вхід+вихід).
Запуск: python vwapema.py [SYM ...]  → results/vwapema.md
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import mtfx

SYMS = ["EURUSD", "GBPUSD", "XAUUSD", "USA500IDXUSD", "USATECHIDXUSD", "BTCUSDT"]
# пункт для звіту: валюти 0.0001, золото $0.10, індекси 1 пункт
PIP = {"EURUSD": 1e-4, "GBPUSD": 1e-4, "XAUUSD": 0.1, "USA500IDXUSD": 1.0, "USATECHIDXUSD": 1.0, "BTCUSDT": 1.0}
COST = {**mtfx.COST, "BTCUSDT": 0.001}  # BTC: ф'ючерс Binance, taker 0.05% × 2


def load(sym):
    now = pd.Timestamp.now(tz="UTC")
    frm = pd.Timestamp("2019-10-01", tz="UTC")
    if sym.endswith("USDT"):  # крипта — хвилинки Binance Futures (архів data.binance.vision)
        import mtffeat
        m1, _, _ = mtffeat.load(sym, frm, now, now)
    else:
        m1, _, _ = mtfx.load(sym, frm, now, now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    return m1[["open", "high", "low", "close", "volume"]]


def bars3(m1, crypto=False):
    b = m1.resample("3min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    ny = b.index.tz_convert("America/New_York")
    ldn = b.index.tz_convert("Europe/London")
    # форекс-день: з 17:00 Нью-Йорка
    day0 = b.index if crypto else (ny - pd.Timedelta(hours=17))  # крипта: день з 00:00 UTC (як у TradingView)
    b["sess"] = day0.normalize().tz_localize(None).values.astype("datetime64[D]").astype(np.int64)
    nym = ny.hour * 60 + ny.minute
    lm = ldn.hour * 60 + ldn.minute
    b["w_ny"] = (nym >= 570) & (nym < 960)
    b["w_ldn"] = (lm >= 480) & (lm < 990)
    b["w_all"] = True
    return b


def indicators(b):
    c = b["close"].to_numpy()
    ema = np.empty_like(c)
    k = 2 / 10
    ema[0] = c[0]
    for i in range(1, len(c)):
        ema[i] = ema[i - 1] + k * (c[i] - ema[i - 1])
    src = (b["open"] + b["high"] + b["low"] + b["close"]) / 4
    v = b["volume"].clip(lower=1)
    g = b["sess"]
    vwap = ((src * v).groupby(g).cumsum() / v.groupby(g).cumsum()).to_numpy()
    h, l = b["high"].to_numpy(), b["low"].to_numpy()
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    return ema, vwap, atr


def simulate(b, ema, vwap, atr, exitk, stopk, win, cost, entryk="cross", keep_open=False):
    o, h, l, c = (b[x].to_numpy() for x in ("open", "high", "low", "close"))
    sess = b["sess"].to_numpy()
    w = b["w_" + win].to_numpy()
    n = len(c)
    d = ema - vwap
    trades = []  # (час входу, напрям, вхід, вихід, ризик або nan)
    pos = 0
    armed = 0  # напрям перетинання, що чекає підтвердження (entryk=confirm)
    e = st = risk = 0.0
    t0 = 0
    for i in range(1, n):
        if pos:
            px = None
            new_day = sess[i] != sess[i - 1] or (win != "all" and not w[i])
            if new_day:  # вийшли за вікно/день — закриваємо по close попередньої свічки
                px = c[i - 1]
            elif stopk == "atr" and (l[i] <= st if pos == 1 else h[i] >= st):
                px = (min(o[i], st) if pos == 1 else max(o[i], st))
            elif exitk == "close" and (c[i] < ema[i] if pos == 1 else c[i] > ema[i]):
                px = c[i]
            elif exitk == "vwap" and (c[i] < vwap[i] if pos == 1 else c[i] > vwap[i]):
                px = c[i]
            elif exitk == "wick" and (l[i] <= ema[i] if pos == 1 else h[i] >= ema[i]):
                px = (min(o[i], ema[i]) if pos == 1 else max(o[i], ema[i]))
            if px is not None:
                trades.append((t0, pos, e, px, risk))
                pos = 0
        if sess[i] != sess[i - 1] or not w[i]:
            armed = 0  # перетин поза вікном/вчорашній не рахується — чекаємо новий усередині вікна
        elif d[i] * d[i - 1] < 0:
            armed = 1 if d[i] > 0 else -1
        go = 0
        if armed and pos == 0 and w[i]:
            if entryk == "cross":
                go = armed if d[i] * d[i - 1] < 0 else 0
                if not go:
                    armed = 0  # cross: тільки на свічці перетину
            elif (armed == 1 and c[i] > ema[i] and c[i] > vwap[i]) or (armed == -1 and c[i] < ema[i] and c[i] < vwap[i]):
                go = armed
        if go:
            armed = 0
            pos = go
            e = c[i]
            t0 = i
            if stopk == "atr":
                risk = 1.5 * atr[i]
                st = e - pos * risk
            else:
                risk = np.nan
    n_closed = len(trades)
    if keep_open and pos:  # угода ще відкрита — рахуємо по останньому close
        trades.append((t0, pos, e, c[-1], risk))
    if not trades:
        return None
    t = pd.DataFrame(trades, columns=["i", "dir", "entry", "exit", "risk"])
    t["time"] = b.index[t["i"].to_numpy()]
    t["gross"] = t["dir"] * (t["exit"] - t["entry"]) / t["entry"]
    t["net"] = t["gross"] - cost
    t["R"] = t["net"] * t["entry"] / t["risk"]
    t["open"] = np.arange(len(t)) >= n_closed
    return t


def stats(t, pip, price_ref):
    net = t["net"].to_numpy()
    wins, loss = net[net > 0].sum(), -net[net < 0].sum()
    out = {
        "угод": len(t),
        "угод/день": len(t) / max(1, t["time"].dt.normalize().nunique()),
        "виграшних %": 100 * (net > 0).mean(),
        "PF": wins / loss if loss else np.inf,
        "PF без витрат": (lambda g: g[g > 0].sum() / -g[g < 0].sum())(t["gross"].to_numpy()),
        "сер. угода, п.": (t["net"] * t["entry"]).mean() / pip,
        "сума, п.": (t["net"] * t["entry"]).sum() / pip,
    }
    if t["risk"].notna().all():
        r = t["R"].to_numpy()
        eq = np.cumsum(r)
        out["сер. R"] = r.mean()
        out["сума R"] = r.sum()
        out["макс. просідання R"] = (np.maximum.accumulate(eq) - eq).max()
    return out


def yearly(t, pip):
    g = t.groupby(t["time"].dt.year)
    rows = []
    for y, x in g:
        net = x["net"].to_numpy()
        loss = -net[net < 0].sum()
        rows.append(f"| {y} | {len(x)} | {100 * (net > 0).mean():.0f}% | "
                    f"{(net[net > 0].sum() / loss if loss else float('inf')):.2f} | {(x['net'] * x['entry']).sum() / pip:+.0f} |")
    return rows


def main(syms):
    os.makedirs("results", exist_ok=True)
    lines = ["# EMA9 × VWAP на M3 (рилс @austin.daytrades) — бектест", "",
             f"Згенеровано {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC. Дані Dukascopy M1 → M3. "
             "Витрати: EURUSD 0.01%, GBPUSD 0.015%, XAUUSD 0.03%, індекси 0.02% ціни на угоду. "
             "Пункт: валюти 0.0001, золото $0.10, індекси і BTC 1 пункт. Вхід — закриття свічки, де EMA9 перетнула VWAP. "
             "Вихід: EMA9 — свічка закрилась за EMA9 (як у відео); VWAP — свічка закрилась за VWAP. BTC: VWAP з 00:00 UTC, комісія 0.1%.", ""]
    for sym in syms:
        t1 = time.time()
        m1 = load(sym)
        b = bars3(m1, crypto=sym.endswith("USDT"))
        ema, vwap, atr = indicators(b)
        cost = COST[sym]
        pip = PIP[sym]
        print("DATA", sym, len(m1), "M1 →", len(b), "M3", b.index[0], b.index[-1], flush=True)
        lines += [f"## {sym}", f"Період {b.index[0]:%Y-%m-%d} — {b.index[-1]:%Y-%m-%d}", "",
                  "| вихід | стоп | вікно | угод | /день | win% | PF | PF без витрат | сер., п. | сума, п. | сер. R | сума R | макс DD, R |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        best = None
        entryk = "cross"  # confirm дає ті самі угоди: свічка перетину завжди закривається за EMA9 і VWAP
        for exitk in ("close", "vwap"):
            for stopk in ("none", "atr"):
                for win in ("all", "ldn", "ny"):
                    t = simulate(b, ema, vwap, atr, exitk, stopk, win, cost, entryk)
                    if t is None:
                        continue
                    s = stats(t, pip, b["close"].iloc[-1])
                    rr = (f"{s['сер. R']:+.3f} | {s['сума R']:+.0f} | {s['макс. просідання R']:.0f}"
                          if "сер. R" in s else "– | – | –")
                    lines.append(f"| {'EMA9' if exitk == 'close' else 'VWAP'} | {stopk} | {win} | {s['угод']} | {s['угод/день']:.1f} | "
                                 f"{s['виграшних %']:.0f}% | {s['PF']:.2f} | {s['PF без витрат']:.2f} | "
                                 f"{s['сер. угода, п.']:+.2f} | {s['сума, п.']:+.0f} | {rr} |")
                    print(sym, exitk, stopk, win, {k: round(v, 3) for k, v in s.items()}, flush=True)
                    if exitk == "vwap" and stopk == "none" and win == ("all" if sym.endswith("USDT") else "ny"):
                        best = t
        if best is not None:
            lines += ["", "По роках — вихід по закриттю за VWAP, без стопу, вікно " + ("цілодобово" if sym.endswith("USDT") else "NY") + ":", "",
                      "| рік | угод | win% | PF | сума, п. |", "|---|---|---|---|---|"] + yearly(best, pip)
        lines.append("")
        print(sym, "готово за", round(time.time() - t1), "с", flush=True)
    with open("results/vwapema.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:] or SYMS)
