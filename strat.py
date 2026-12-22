#!/usr/bin/env python3
"""Сигнали чотирьох стратегій у Telegram: ORB, «Хибний пробій + FVG», Octopus H4, «Великий день». Лише повідомлення, угод не відкриває.
Дані: живі свічки Dukascopy (bid) — те саме джерело, що й у бектестах. Налаштування: strategies.json.
Окремий процес (strategies.yml): основного бота, демо OKX і position.py не чіпає."""
import io
import json
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import requests

import bot

NY, KY, UTC = "America/New_York", "Europe/Kyiv", "UTC"
RUN_MIN = int(bot.env("STRAT_RUN_MINUTES", "330"))
MIN, DAY = pd.Timedelta(minutes=1), pd.Timedelta(days=1)

# назва, інструмент Dukascopy, знаків, валюта котирування, розмір 1 лота (None — залежить від брокера)
M = {
    "SPX": ("S&amp;P 500", "USA500.IDX/USD", 1, "USD", None), "NAS": ("NASDAQ", "USATECH.IDX/USD", 1, "USD", None),
    "DAX": ("DAX", "DEU.IDX/EUR", 1, "EUR", None), "JP225": ("Nikkei 225", "JPN.IDX/JPY", 0, "JPY", None),
    "XAU": ("Золото", "XAU/USD", 2, "USD", 100), "OIL": ("Нафта WTI", "LIGHT.CMD/USD", 2, "USD", None),
    "EURUSD": ("EUR/USD", "EUR/USD", 5, "USD", 1e5), "GBPUSD": ("GBP/USD", "GBP/USD", 5, "USD", 1e5),
    "AUDUSD": ("AUD/USD", "AUD/USD", 5, "USD", 1e5), "NZDUSD": ("NZD/USD", "NZD/USD", 5, "USD", 1e5),
    "USDJPY": ("USD/JPY", "USD/JPY", 3, "JPY", 1e5),
}
FX = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY"}
ORB_SYMS, OCTO_SYMS = ("SPX", "NAS"), ("SPX", "NAS", "XAU")
NAME = {"orb": "🟦 ORB", "fvg": "🟨 Хибний пробій", "octo": "🐙 Octopus H4", "big": "🌊 Великий день"}
BIG_SYMS, BIG_MOVE, BIG_STOP, BIG_END = ("EURUSD", "GBPUSD"), .7, .4, 960
BIG_ENTRIES = ((180, 510), (510, 600))      # хвилини Нью-Йорка: рух 3:00→8:30 і 8:30→10:00 (Київ 10:00→15:30→17:00)
# короткі та вихідні дні біржі США: ORB у них у тесті немає
NYSE_OFF = {"2026-12-24", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
            "2027-07-05", "2027-09-06", "2027-11-25", "2027-11-26", "2027-12-24"}


# ============================================================ правила (чисті функції, їх же звірено з бектестом)
def orb_quiet(ranges):
    """True — сьогодні торгуємо: вчорашній діапазон сесії не входить у 17% найширших зі 100."""
    p = pd.Series(ranges).rolling(100, min_periods=20).rank(pct=True).iloc[-1]
    return bool(p < 0.83), float(p)


def orb_day(m, upto=10 ** 9):
    """m: свічки одного дня Нью-Йорка з 00:00 (index — хвилина доби). upto — остання хвилина, яку вже можна оцінювати.
    → коридор і перший пробій (sig=None, якщо ще не було; ok=False, якщо нічний рівень не пройдено)."""
    k = m.index.to_numpy()
    c = m["close"].to_numpy(float)
    night, rng = m[k < 570], m[(k >= 570) & (k < 585)]
    if len(rng) == 0 or len(night) == 0:
        return None
    r = dict(hi=float(rng["high"].max()), lo=float(rng["low"].min()), nhi=float(night["high"].max()),
             nlo=float(night["low"].min()), sig=None)
    for t in range(590, 826 + 1, 5):          # закриття M5 о 9:50 … 13:45
        if t - 1 > upto:
            break
        j = int(np.searchsorted(k, t - 1, side="right")) - 1
        if c[j] > r["hi"] or c[j] < r["lo"]:
            s = 1 if c[j] > r["hi"] else -1
            r["sig"] = dict(t=t, s=s, e=float(c[j]), st=r["lo"] if s > 0 else r["hi"],
                            ok=bool(c[j] > r["nhi"] if s > 0 else c[j] < r["nlo"]))
            break
    return r


def fvg_setups(b, only=None):
    """b: денні свічки (доба закінчується о 17:00 Нью-Йорка). only — індекс дня поглинання, який цікавить.
    → список заявок: key, side, e (вхід), st, T, mkt (вхід за ринком)."""
    out = []
    for sd in (1, -1):
        O, H, L, C = ((b[x] * sd).to_numpy(float) for x in (("open", "high", "low", "close") if sd > 0 else ("open", "low", "high", "close")))
        A = pd.Series(H - L).rolling(14).mean().to_numpy()
        n, seen = len(C), set()
        for i in range(30 if only is None else max(30, only - 9), n - 1):
            if not L[i] > H[i - 2]:
                continue
            lv, mn = L[i - 30:i - 7].min(), L[i - 7:i].min()
            if not (mn < lv + .1 * A[i - 1] and C[i] > lv and C[i] > H[i - 4:i - 1].max()) or mn < lv - 3 * A[i - 1]:
                continue
            j = next((k for k in range(i + 1, min(i + 7, n)) if L[k] <= L[i]), None)
            if j is None or (j > i + 1 and C[i + 1:j].min() < H[i - 2]):
                continue
            for k in range(j, min(j + 3, n)):
                if C[k] > O[k] and C[k] > max(O[k - 1], C[k - 1]):
                    T, st, p = max(H[i - 7:j + 1].max(), H[k]), L[k], C[k]
                    e = st + (T - st) / 3
                    mkt = p <= e
                    e = p if mkt else e
                    if st < p < T and e - st >= .15 * A[j] and k not in seen:
                        seen.add(k)
                        out.append(dict(k=k, side=sd, e=e * sd, st=st * sd, T=T * sd, mkt=bool(mkt),
                                        gap=sorted((H[i - 2] * sd, L[i] * sd)), lv=lv * sd))
                    break
                if C[k] < H[i - 2] - .5 * A[i]:
                    break
    return [x for x in out if only is None or x["k"] == only]


def fvg_step(o, bars, friday):
    """Веде заявку/угоду по нових свічках. friday(t) — True, коли час закрити все на вихідні. → список подій."""
    ev, s = [], o["side"]
    e, st, T = o["e"] * s, o["st"] * s, o["T"] * s
    for t, h, l, c in zip(bars.index, bars["high"], bars["low"], bars["close"]):
        if o["status"] not in ("wait", "open") or t < pd.Timestamp(o["t0"]) or (o.get("last") and t <= pd.Timestamp(o["last"])):
            continue
        lo, hi, fresh = (l, h, False) if s > 0 else (-h, -l, False)
        o["last"] = t.isoformat()
        if o["status"] == "wait":
            if t >= pd.Timestamp(o["t0"]) + 3 * DAY:
                o["status"] = "expired"
            elif friday(t) and pd.Timestamp(o["t0"]) + 3 * DAY - t < pd.Timedelta(hours=54):
                o["status"] = "expired"              # на понеділок лімітка вже не переходить
            elif lo <= e or o["mkt"]:
                o["status"], fresh = "open", True
                o["filled"] = t.isoformat()
            elif hi >= T:
                o["status"] = "missed"
            if o["status"] != "wait":
                ev.append((o["status"], t, None))
        if o["status"] == "open":
            if lo <= st:
                o["status"], x = "stop", st
            elif not fresh and hi >= T:
                o["status"], x = "take", T
            elif friday(t):
                o["status"], x = "friday", c * s
            else:
                continue
            o["r"] = float((x - e) / (e - st))
            ev.append((o["status"], t, x * s))
    return ev


def big_atr(h1, today):
    """Середній денний хід за 14 торгових днів до today (доба до 17:00 Нью-Йорка); короткі дні замінюємо попереднім."""
    x = h1.copy()
    x.index = x.index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)
    x = x[(x.index.dayofweek < 5) & (x.index < today)]
    g = x.groupby(x.index.normalize())
    r = (g["high"].max() - g["low"].min()).where(g.size() > 8).ffill()
    return float(r.tail(14).mean()) if len(r) >= 14 else float("nan")


def big_sig(m, t0, t1, atr):
    """m: свічки одного дня, index — хвилина доби Нью-Йорка. → mv (рух у частках денного ходу) і s, e, st, якщо є вхід."""
    k = m.index.to_numpy()
    w = m[(k >= t0) & (k < t1)]
    if len(w) == 0 or w.index[0] > t0 + 15 or w.index[-1] < t1 - 15 or not atr > 0:
        return None
    e = float(w["close"].iloc[-1])
    mv = (e - float(w["open"].iloc[0])) / atr
    s = 1 if mv > 0 else -1
    return dict(mv=float(mv), hit=bool(abs(mv) >= BIG_MOVE), s=s, e=e, st=e - s * BIG_STOP * atr)


def octo_bars(b, d):
    """b: H4, d: денні (UTC). → DataFrame sig (1/-1/0), stop для кожної H4-свічки."""
    h, l, c = (b[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(c)
    E = d["close"].ewm(span=200, adjust=False).mean().to_numpy()
    he = np.r_[np.nan, E][d.index.searchsorted(b.index.normalize(), side="left")]
    pc = np.r_[c[0], c[:-1]]
    A = pd.Series(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    ps = np.empty(n)
    up, af, ep, sar = True, .02, h[0], l[0]
    ps[0] = sar
    for i in range(1, n):
        sar += af * (ep - sar)
        p2 = max(i - 2, 0)
        if up:
            sar = min(sar, l[i - 1], l[p2])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], .02
            elif h[i] > ep:
                ep, af = h[i], min(af + .02, .2)
        else:
            sar = max(sar, h[i - 1], h[p2])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], .02
            elif l[i] < ep:
                ep, af = l[i], min(af + .02, .2)
        ps[i] = sar
    H20, L20 = pd.Series(h).rolling(20).max().to_numpy(), pd.Series(l).rolling(20).min().to_numpy()
    y = np.nan_to_num(c - ((H20 + L20) / 2 + pd.Series(c).rolling(20).mean().to_numpy()) / 2)
    x = np.arange(20) - 9.5
    osc = np.full(n, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(y, 20)
    osc[19:] = w.mean(1) + (w @ x) / (x ** 2).sum() * 9.5
    ar = np.arange(n)
    last = lambda q: np.maximum.accumulate(np.where(q, ar, -10 ** 9))
    prv = lambda q: np.r_[False, q[:-1]]
    pu, pd_ = (c > ps) & prv(c <= ps), (c < ps) & prv(c >= ps)
    ou, od = (osc > 0) & prv(osc <= 0), (osc < 0) & prv(osc >= 0)
    lg = (c > he) & (pu | ou) & (ar - last(pu) <= 5) & (ar - last(ou) <= 5) & (c > ps) & (osc > 0)
    sh = (c < he) & (pd_ | od) & (ar - last(pd_) <= 5) & (ar - last(od) <= 5) & (c < ps) & (osc < 0)
    sig = np.where(lg, 1, np.where(sh, -1, 0))
    sig[:221] = 0
    return pd.DataFrame({"sig": sig, "stop": np.where(sig > 0, L20 - .5 * A, H20 + .5 * A), "close": c}, index=b.index)


# ============================================================ дані
class Duka:
    URL = "https://freeserv.dukascopy.com/2.0/index.php"
    HD = {"User-Agent": "Mozilla/5.0", "Referer": "https://freeserv.dukascopy.com/2.0/?path=chart/index"}

    def __init__(self):
        self.s, self.memo = requests.Session(), {}

    def page(self, sym, iv, end):
        for a in range(4):
            try:
                r = self.s.get(self.URL, headers=self.HD, timeout=25, params=dict(
                    path="chart/json3", instrument=M[sym][1], offer_side="B", interval=iv, splits="true", stocks="true",
                    limit=2000, time_direction="P", timestamp=int(end.timestamp() * 1000), jsonp="_c"))
                r.raise_for_status()
                j = json.loads(r.text[r.text.index("(") + 1:r.text.rindex(")")])
                d = pd.DataFrame([x[:6] for x in j], columns=["t", "open", "high", "low", "close", "v"])
                d.index = pd.to_datetime(d.pop("t"), unit="ms", utc=True)
                return d[~d.index.duplicated()].sort_index()
            except Exception as e:
                if a == 3:
                    raise RuntimeError(f"Dukascopy {sym} {iv}: {type(e).__name__}") from e
                time.sleep(2 + 3 * a)

    def get(self, sym, iv, pages=1):
        now = pd.Timestamp.now(tz=UTC)
        k = (sym, iv, pages)
        if k in self.memo and self.memo[k][0] == now.floor("min"):
            return self.memo[k][1]
        d = self.page(sym, iv, now)
        for _ in range(pages - 1):
            d = pd.concat([self.page(sym, iv, d.index[0] - pd.Timedelta(milliseconds=1)), d])
        step = {"1MIN": MIN, "30MIN": 30 * MIN, "1HOUR": 60 * MIN, "4HOUR": 240 * MIN, "1DAY": DAY}[iv]
        d = d[~d.index.duplicated()].sort_index()
        d = d[(d["v"] > 0) & (d.index + step <= now)].astype(float)     # лише закриті свічки
        self.memo[k] = (now.floor("min"), d)
        return d

    def price(self, sym):
        return float(self.get(sym, "1MIN")["close"].iloc[-1])


def ny_daily(h1):
    """Денні свічки з годинних: доба закінчується о 17:00 Нью-Йорка (00:00 Києва)."""
    x = h1.copy()
    x.index = x.index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)
    x = x[x.index.dayofweek < 5]
    g = x.groupby(x.index.normalize())
    b = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return b[g.size() >= 4]


def day_open_utc(d):
    """Початок торгового дня d (NY+7) у UTC."""
    return (pd.Timestamp(d) - pd.Timedelta(hours=7)).tz_localize(NY).tz_convert(UTC)


def weekend_close(sym, t):
    """Чи час закрити «Хибний пробій» перед вихідними."""
    n = t.tz_convert(NY)
    fri = (n + pd.Timedelta(days=4 - n.weekday())).strftime("%Y-%m-%d")
    off = fri[5:] in ("12-25", "01-01") or (fri == "2027-03-26" and sym not in FX)
    if n.weekday() != (3 if off else 4):
        return False
    if sym not in FX and n.strftime("%Y-%m-%d") in ("2026-12-24", "2027-11-26", "2027-12-23"):
        end = 765                                                             # скорочений день: 12:45
    else:
        end = 1010 if sym in FX | {"XAU", "OIL"} else 945 if sym == "DAX" else 965     # індекси стають о 16:15
    return n.hour * 60 + n.minute >= end


# ============================================================ тексти
def f(sym, x):
    return f"{x:,.{M[sym][2]}f}".replace(",", " ")


def hm(t, date=False):
    return t.tz_convert(KY).strftime("%d.%m %H:%M" if date else "%H:%M")


def side_ua(s):
    return "📈 КУПУЙ (лонг)" if s > 0 else "📉 ПРОДАВАЙ (шорт)"


def dist(sym, a, b):
    d = abs(a - b)
    p = d / (0.01 if sym == "USDJPY" else 0.0001) if sym in FX else d
    return f"{p:,.1f} {'пп' if sym in FX else '$' if sym in ('XAU', 'OIL') else 'пунктів'}".replace(",", " ") + f", {d / a * 100:.2f}%"


def size(src, cfg, strat, sym, e, st):
    """Скільки брати: ризик у $ і розмір позиції."""
    pct, bal = cfg["risk_pct"][strat], cfg["balance"]
    usd, d, cur, lot = bal * pct / 100, abs(e - st), M[sym][3], M[sym][4]
    out = f"⚖️ Ризик {pct:g}% ≈ ${usd:.0f}"
    try:
        k = 1.0 if cur == "USD" else 1 / src.price("USDJPY") if cur == "JPY" else src.price("EURUSD")
    except Exception:
        return out
    if not lot:
        return out + f" → розмір: <b>${usd / d:.2f} за 1 {'$ руху' if sym == 'OIL' else 'пункт'}</b>"
    lots = usd / (d * k * lot)
    if lots < 0.01:
        real = 0.01 * lot * d * k
        return out + f"\n⚠️ Навіть найменші 0.01 лота ризикують ${real:.0f} ({real / bal * 100:.1f}% рахунку). Для цього рахунку завелика, краще пропусти."
    return out + f" → <b>{np.floor(lots * 100 + 1e-9) / 100:.2f} лота</b>"


def picture(sym, df, title, lines, box=None):
    """Свічки + рівні. lines: [(ціна, колір, підпис)]"""
    plt = bot.plt
    df = df.tail(70)
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#131722")
    ax.set_facecolor("#131722")
    x = np.arange(len(df))
    col = np.where((df["close"] >= df["open"]).to_numpy(), "#26a69a", "#ef5350")
    ax.vlines(x, df["low"], df["high"], color=col, lw=.9)
    ax.bar(x, np.maximum(abs(df["close"] - df["open"]), (df["high"].max() - df["low"].min()) * .0015),
           bottom=np.minimum(df["open"], df["close"]), color=col, width=.7)
    if box:
        ax.axhspan(box[0], box[1], color="#5b8def", alpha=.16)
    lo, hi = min([df["low"].min()] + [p for p, _, _ in lines]), max([df["high"].max()] + [p for p, _, _ in lines])
    ax.set_ylim(lo - (hi - lo) * .06, hi + (hi - lo) * .06)
    ax.set_xlim(-1, len(df) + 17)
    for p, c, name in lines:
        ax.axhline(p, color=c, lw=1.3, ls="--")
        ax.text(len(df) + .5, p, f"{name} {f(sym, p)}", color=c, va="center", fontsize=9, fontweight="bold",
                bbox=dict(fc="#131722", ec="none", pad=1))
    step = max(1, len(df) // 7)
    loc = df.index.tz_convert(KY) if df.index.tz is not None else df.index
    intraday = len(df) > 1 and (df.index[1] - df.index[0]) < pd.Timedelta(hours=3)
    ax.set_xticks(x[::step], [t.strftime("%H:%M" if intraday else "%d.%m") for t in loc[::step]])
    ax.tick_params(colors="#d1d4dc", labelsize=9)
    ax.grid(color="#2a2e39", lw=.6)
    for s in ax.spines.values():
        s.set_color("#2a2e39")
    ax.set_title(title.replace("&amp;", "&"), color="#d1d4dc", fontsize=12, loc="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def signal(png_args, text):
    try:
        return bot.send_photo(picture(*png_args), text)
    except Exception:
        traceback.print_exc()
        return bot.send_text(text)


BROKER = "ℹ️ Якщо в брокера ціна трохи інша, став стоп на такій самій відстані від свого входу."


# ============================================================ живі цикли
def orb_cycle(src, cfg, st, now):
    n = now.tz_convert(NY)
    d, mn = n.strftime("%Y-%m-%d"), n.hour * 60 + n.minute
    if st.get("d") != d:
        old = st.get("d")
        st.clear()
        st.update(d=d, first=old is None, s={})
    if n.weekday() > 4 or mn < 586 or mn > 975 or st.get("end"):
        return
    if d in NYSE_OFF:
        bot.send_text(f"{NAME['orb']} · сьогодні біржа США не працює або працює скорочено. ORB пропускаємо.")
        st["end"] = True
        return
    at = lambda m: (pd.Timestamp(d) + m * MIN).tz_localize(NY).tz_convert(UTC)
    if len(st.setdefault("quiet", {})) < len(ORB_SYMS):
        for sym in ORB_SYMS:
            x = src.get(sym, "30MIN", 6)
            loc = x.index.tz_convert(NY)
            k = loc.hour * 60 + loc.minute
            x = x[(k >= 570) & (k < 960)]
            g = x.groupby(x.index.tz_convert(NY).strftime("%Y-%m-%d"))
            r = (g["high"].max() - g["low"].min())[g.size() >= 10]
            r = r[r.index < d]
            if len(r) < 95 or (pd.Timestamp(d) - pd.Timestamp(r.index[-1])).days > 5:
                raise RuntimeError(f"ORB {sym}: замало історії ({len(r)} сесій, остання {r.index[-1]})")
            ok, p = orb_quiet(r.to_numpy())
            st["quiet"][sym] = ok
            print("orb фільтр", sym, r.index[-1], len(r), round(p, 2), ok, flush=True)
    days, data = {}, {}
    for sym in ORB_SYMS:
        if not st["quiet"][sym]:
            continue
        x = src.get(sym, "1MIN")
        loc = x.index.tz_convert(NY)
        x = x[loc.strftime("%Y-%m-%d") == d]
        data[sym] = x
        y = x.copy()
        loc = y.index.tz_convert(NY)
        y.index = loc.hour * 60 + loc.minute
        last = int(y.index[-1]) if len(y) else -1
        if last < 584 and mn < 590:
            return                                   # остання хвилина коридору ще не прийшла
        # свічку M5 оцінюємо, коли є її остання хвилина (або минуло 3 хв і її просто не було)
        days[sym] = orb_day(y, max(last, mn - 4))

    if "plan" not in st:
        st["plan"] = True
        if mn < 640:
            tx = [f"{NAME['orb']} · <b>план на сьогодні</b>"]
            for sym in ORB_SYMS:
                r = days.get(sym)
                if not st["quiet"][sym]:
                    tx.append(f"\n<b>{M[sym][0]}</b>: пропускаємо, вчора був надто різкий день.")
                elif r:
                    tx.append(f"\n<b>{M[sym][0]}</b>\n📈 лонг, якщо свічка M5 закриється вище <b>{f(sym, max(r['hi'], r['nhi']))}</b>"
                              f"\n📉 шорт, якщо закриється нижче <b>{f(sym, min(r['lo'], r['nlo']))}</b>"
                              f"\nкоридор {f(sym, r['lo'])}–{f(sym, r['hi'])}")
            if days:
                tx.append(f"\nПоки нічого не роби. Чекаю пробій до {hm(at(825))} і напишу, коли заходити. "
                          "Рахується лише перший вихід із коридору.")
            bot.send_text("\n".join(tx))
    for sym, r in days.items():
        q = st["s"].setdefault(sym, {})
        if q.get("done") or not r:
            continue
        if "sig" not in q:
            s = r["sig"]
            if not s:
                if mn >= 830:
                    q["done"] = "none"
                    bot.send_text(f"{NAME['orb']} · <b>{M[sym][0]}</b>: до {hm(at(825))} пробою не було. Сьогодні без угоди.")
                continue
            t = at(s["t"])
            late = (now - t) / MIN
            if not s["ok"]:
                q["done"] = "night"
                if late < 60:
                    bot.send_text(f"{NAME['orb']} · <b>{M[sym][0]}</b>: перший пробій {'вгору' if s['s'] > 0 else 'вниз'} о {hm(t)} "
                                  f"не пройшов нічний {'максимум' if s['s'] > 0 else 'мінімум'}. За правилами сьогодні без угоди.")
                continue
            if late > 12:
                q["done"] = "late"
                if late < 180:
                    bot.send_text(f"{NAME['orb']} · <b>{M[sym][0]}</b>: сигнал був о {hm(t)}, але я його отримав запізно. Не заходь навздогін.")
                continue
            p = float(data[sym]["close"].iloc[-1])
            q["sig"] = s
            tx = (f"{NAME['orb']} · <b>{M[sym][0]}</b>\n<b>{side_ua(s['s'])} ЗАРАЗ, за ринком</b>\n\n"
                  f"▶️ Вхід ≈ <b>{f(sym, s['e'])}</b> (зараз {f(sym, p)})\n"
                  f"🛑 Стоп <b>{f(sym, s['st'])}</b> ({dist(sym, s['e'], s['st'])}), не рухати\n"
                  f"🎯 Тейка немає\n⏰ Закрити о <b>{hm(at(955))}</b>, я нагадаю\n{size(src, cfg, 'orb', sym, s['e'], s['st'])}\n\n"
                  f"Чому: свічка M5 закрилась {'вище' if s['s'] > 0 else 'нижче'} коридору й нічного "
                  f"{'максимуму' if s['s'] > 0 else 'мінімуму'}.\n{BROKER}")
            m5 = data[sym].resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            q["msg"] = signal((sym, m5, f"ORB · {M[sym][0]} · M5", [(s["e"], "#d1d4dc", "вхід"), (s["st"], "#ef5350", "стоп")],
                               (r["lo"], r["hi"])), tx)
        s = q["sig"]
        w = data[sym][data[sym].index >= at(s["t"])]
        w = w[w.index < at(955)]
        hit = w[w["low"] <= s["st"]] if s["s"] > 0 else w[w["high"] >= s["st"]]
        if len(hit):
            q["done"] = "stop"
            bot.send_text(f"{NAME['orb']} · <b>{M[sym][0]}</b>\n🛑 <b>Стоп {f(sym, s['st'])} спрацював</b> о {hm(hit.index[0])} (−1R). "
                          "Перевір, що угода в брокера закрита. Сьогодні тут більше не заходимо.", q.get("msg"))
        elif mn >= 955:
            p = float(w["close"].iloc[-1])
            R = s["s"] * (p - s["e"]) / abs(s["e"] - s["st"])
            q["done"] = "time"
            bot.send_text(f"{NAME['orb']} · <b>{M[sym][0]}</b>\n⏰ <b>ЗАКРИЙ УГОДУ ЗАРАЗ, за ринком</b>\n"
                          f"Ціна ≈ {f(sym, p)}, результат {R:+.2f}R.", q.get("msg"))


def fvg_cycle(src, cfg, st, now):
    n = now.tz_convert(NY)
    today = (n.tz_localize(None) + pd.Timedelta(hours=7)).normalize()     # поточний торговий день
    orders = st.setdefault("orders", [])
    if st.get("day") != str(today.date()) and today.weekday() < 5 and n.minute >= 6 or st.get("retry"):
        left = [s for s in M if s not in st.get("ok", [])] if st.get("retry") else list(M)
        if not st.get("retry"):
            st["ok"] = []
        st["day"] = str(today.date())
        for sym in left:
            try:
                b = ny_daily(src.get(sym, "1HOUR"))
            except Exception as e:
                print("fvg", sym, e, flush=True)
                continue
            b = b[b.index < today]
            for x in fvg_setups(b, len(b) - 1):
                o = {**{k: v for k, v in x.items() if k != "k"}, "sym": sym, "key": str(b.index[x["k"]].date()),
                     "t0": day_open_utc(today).isoformat(), "status": "wait"}
                if (today - b.index[x["k"]]).days > 4 or any(q["sym"] == sym and q["key"] == o["key"] and q["side"] == o["side"] for q in orders):
                    continue
                ev = fvg_step(o, src.get(sym, "1MIN"), lambda t: weekend_close(sym, t))
                if o["status"] != "wait" and not (o["mkt"] and o["status"] == "open" and now - pd.Timestamp(o["t0"]) < pd.Timedelta(hours=2)):
                    print("fvg сигнал вже відіграв без нас", o, ev, flush=True)
                    continue
                s = o["side"]
                till = pd.Timestamp(o["t0"]) + 3 * DAY
                how = (f"<b>{side_ua(s)} ЗАРАЗ, за ринком</b>\n\n▶️ Вхід ≈ <b>{f(sym, o['e'])}</b>" if o["mkt"] else
                       f"<b>{side_ua(s)} ЛІМІТКОЮ</b>\n\n▶️ Постав ліміт <b>{f(sym, o['e'])}</b> (зараз {f(sym, src.price(sym))})")
                tx = (f"{NAME['fvg']} · <b>{M[sym][0]}</b>\n{how}\n🛑 Стоп <b>{f(sym, o['st'])}</b> ({dist(sym, o['e'], o['st'])})\n"
                      f"🎯 Тейк <b>{f(sym, o['T'])}</b> ({abs(o['T'] - o['e']) / abs(o['e'] - o['st']):.1f}R)\n"
                      + ("" if o["mkt"] else "⌛ Лімітка діє до " + ("вечора п'ятниці" if till.tz_convert(NY).weekday() > 4 or till.tz_convert(NY).weekday() == 4 and till.tz_convert(NY).hour > 15 else hm(till, True)) + ". Напишу, коли зняти\n")
                      + f"⏰ Якщо до п'ятниці ввечері не закриється, закриваємо самі\n{size(src, cfg, 'fvg', sym, o['e'], o['st'])}\n\n"
                      f"Чому: ціна {'впала під старе дно' if s > 0 else 'вистрибнула над стару вершину'} {f(sym, o['lv'])} і повернулась, "
                      f"залишила розрив {f(sym, o['gap'][0])}–{f(sym, o['gap'][1])}, вчора протестувала його й дала розворотну денну свічку.\n{BROKER}")
                o["msg"] = signal((sym, b, f"Хибний пробій + FVG · {M[sym][0]} · D1",
                                   [(o["e"], "#d1d4dc", "вхід"), (o["st"], "#ef5350", "стоп"), (o["T"], "#26a69a", "тейк")], tuple(o["gap"])), tx)
                orders.append(o)
            st["ok"].append(sym)
        bad = [s for s in M if s not in st["ok"]]
        st["retry"] = bool(bad) and st.get("tries", 0) < 20
        st["tries"] = st.get("tries", 0) + 1 if st["retry"] else 0
        print("fvg день", st["day"], "перевірено", len(st["ok"]), "не вдалося", bad, "активних", len(orders), flush=True)
    for o in orders:
        sym = o["sym"]
        for w, t, x in fvg_step(o, src.get(sym, "1MIN"), lambda t: weekend_close(sym, t)):
            h = f"{NAME['fvg']} · <b>{M[sym][0]}</b>\n"
            tx = {"open": f"✅ <b>Лімітка {f(sym, o['e'])} виконалась</b> о {hm(t)}. Ти в угоді. Перевір, що стоп {f(sym, o['st'])} і тейк {f(sym, o['T'])} стоять.",
                  "expired": f"⌛ <b>Зніми лімітку {f(sym, o['e'])}</b>: ціна до неї вчасно не дійшла. Угоди немає.",
                  "missed": f"↩️ <b>Зніми лімітку {f(sym, o['e'])}</b>: ціна дійшла до цілі без нас. Угоди немає.",
                  "stop": f"🛑 <b>Стоп {f(sym, o['st'])} спрацював</b> о {hm(t)} (−1R). Перевір, що угода закрита.",
                  "take": f"🎯 <b>Тейк {f(sym, o['T'])} взято</b> о {hm(t)} ({o.get('r', 0):+.1f}R). Перевір, що угода закрита.",
                  "friday": f"⏰ <b>ЗАКРИЙ УГОДУ ЗАРАЗ, за ринком</b>. На вихідні не лишаємо. Результат ≈ {o.get('r', 0):+.2f}R."}[w]
            bot.send_text(h + tx, o.get("msg"))
    st["orders"] = [o for o in orders if o["status"] in ("wait", "open") or (now - pd.Timestamp(o["t0"])).days < 12][-60:]


def octo_cycle(src, cfg, st, now):
    for sym in OCTO_SYMS:
        q = st.setdefault(sym, {})
        o = q.get("pos")
        if not o:
            continue
        for w, t, x in fvg_step(o, src.get(sym, "1MIN"), lambda t: False):
            bot.send_text(f"{NAME['octo']} · <b>{M[sym][0]}</b>\n" + (
                f"🛑 <b>Стоп {f(sym, o['st'])} спрацював</b>" if w == "stop" else f"🎯 <b>Тейк {f(sym, o['T'])} взято</b>")
                + f" о {hm(t)} ({o['r']:+.0f}R). Перевір, що угода в брокера закрита.", o.get("msg"))
            q["pos"] = None
    slot = str(now.floor("4h"))
    if (now - now.floor("4h")) < 2 * MIN:
        return
    for sym in OCTO_SYMS:
        q = st.setdefault(sym, {})
        if q.get("slot") == slot:
            continue
        b = src.get(sym, "4HOUR")
        want = now.floor("4h") - pd.Timedelta(hours=4)
        if b.index[-1] < want and (now - now.floor("4h")) < 25 * MIN:
            continue                                  # свічка ще не з'явилась; через 25 хв беремо що є (перерва на ринку)
        q["slot"] = slot
        d = src.get(sym, "1DAY")
        r = octo_bars(b, d)
        new = r[r.index > pd.Timestamp(q["bar"])] if q.get("bar") else r.tail(1)
        q["bar"] = r.index[-1].isoformat()
        if q.get("pos") or len(new) == 0:
            continue
        x = r.iloc[-1]
        print("octo", sym, r.index[-1], "сигнал", int(x["sig"]), "останній", r.index[r["sig"] != 0][-1:], flush=True)
        if x["sig"] == 0:
            continue
        s, e, sp = int(x["sig"]), float(x["close"]), float(x["stop"])
        if s * (e - sp) <= 0:
            continue
        T = e + 3 * (e - sp)
        p = src.price(sym)
        if s * (p - sp) <= 0 or s * (p - e) > abs(e - sp):
            print("octo ціна вже втекла", sym, e, p, flush=True)
            continue
        tx = (f"{NAME['octo']} · <b>{M[sym][0]}</b>\n<b>{side_ua(s)} ЗАРАЗ, за ринком</b>\n\n"
              f"▶️ Вхід ≈ <b>{f(sym, e)}</b> (зараз {f(sym, p)})\n🛑 Стоп <b>{f(sym, sp)}</b> ({dist(sym, e, sp)})\n"
              f"🎯 Тейк <b>{f(sym, T)}</b> (3R)\n⏰ Угода довга, зазвичай 1–3 тижні. Стоп і тейк не рухати\n{size(src, cfg, 'octo', sym, e, sp)}\n\n"
              f"Чому: тренд за EMA200 дня {'вгору' if s > 0 else 'вниз'}, PSAR і Squeeze на H4 щойно розвернулись у цей бік.\n{BROKER}")
        q["pos"] = dict(side=s, e=e, st=sp, T=T, mkt=True, status="open", t0=now.isoformat())
        q["pos"]["msg"] = signal((sym, b, f"Octopus · {M[sym][0]} · H4", [(e, "#d1d4dc", "вхід"), (sp, "#ef5350", "стоп"), (T, "#26a69a", "тейк")]), tx)


def big_cycle(src, cfg, st, now):
    """«Великий день»: сигнали без грошей, з обліком результату в R."""
    n = now.tz_convert(NY)
    d, mn = n.strftime("%Y-%m-%d"), n.hour * 60 + n.minute
    if st.get("d") != d:
        st.update(d=d, s={}, chk=[])
    if n.weekday() > 4 or mn < 510 or mn > 1000:
        return
    at = lambda m: (pd.Timestamp(d) + m * MIN).tz_localize(NY).tz_convert(UTC)
    if not st.get("hello"):
        bot.send_text(f"{NAME['big']} · <b>додав, без грошей</b>\nEUR/USD і GBP/USD. О {hm(at(510))} та {hm(at(600))} дивлюсь, чи пройшла пара "
                      f"≥70% середнього денного ходу. Якщо так, пишу вхід і стоп, а о {hm(at(BIG_END))} кажу закрити. "
                      "Якщо сигналу немає, мовчу. Рахую результат сам, щоб побачити, як воно наживо.")
        st["hello"] = True
    for sym in BIG_SYMS:
        q = st["s"].get(sym)
        todo = [i for i, (_, b) in enumerate(BIG_ENTRIES) if mn >= b and f"{sym}{i}" not in st["chk"]]
        if not todo and (not q or q.get("done")):
            continue
        x = src.get(sym, "1MIN")
        x = x[x.index.tz_convert(NY).strftime("%Y-%m-%d") == d]
        if len(x) == 0:
            continue
        y = x.copy()
        loc = y.index.tz_convert(NY)
        y.index = loc.hour * 60 + loc.minute
        for i in todo:
            t0, t1 = BIG_ENTRIES[i]
            if y.index[-1] < t1 - 1 and mn < t1 + 3:
                continue                                  # остання хвилина ще не прийшла
            atr = big_atr(src.get(sym, "1HOUR"), pd.Timestamp(d))
            r = big_sig(y, t0, t1, atr)
            st["chk"].append(f"{sym}{i}")
            print("big", sym, d, t1, round(atr, 5), r, flush=True)
            if q or not r or not r["hit"]:
                continue
            if mn - t1 > 12:
                q = st["s"][sym] = dict(done="late")       # у тесті день уже зайнятий, другого входу немає
                if mn - t1 < 180:
                    bot.send_text(f"{NAME['big']} · <b>{M[sym][0]}</b>: сигнал був о {hm(at(t1))}, але я його отримав запізно. Не заходь навздогін.")
                continue
            s, e, sp = r["s"], r["e"], r["st"]
            q = st["s"][sym] = dict(s=s, e=e, st=sp, t=t1)
            tx = (f"{NAME['big']} · <b>{M[sym][0]}</b> · 📝 без грошей\n<b>{side_ua(s)} ЗАРАЗ, за ринком</b>\n\n"
                  f"▶️ Вхід ≈ <b>{f(sym, e)}</b> (зараз {f(sym, float(x['close'].iloc[-1]))})\n"
                  f"🛑 Стоп <b>{f(sym, sp)}</b> ({dist(sym, e, sp)}), не рухати\n🎯 Тейка немає\n⏰ Закрити о <b>{hm(at(BIG_END))}</b>, я нагадаю\n\n"
                  f"Чому: з {hm(at(t0))} до {hm(at(t1))} пара пройшла {'вгору' if s > 0 else 'вниз'} {abs(r['mv']) * 100:.0f}% середнього денного ходу.\n"
                  "👀 Глянь у брокера спред у цю хвилину, це головне, що перевіряємо.")
            m5 = x.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            q["msg"] = signal((sym, m5, f"Великий день · {M[sym][0]} · M5", [(e, "#d1d4dc", "вхід"), (sp, "#ef5350", "стоп")]), tx)
        if not q or q.get("done"):
            continue
        s, w = q["s"], x[(x.index >= at(q["t"])) & (x.index < at(BIG_END))]
        hit = w[w["low"] <= q["st"]] if s > 0 else w[w["high"] >= q["st"]]
        if len(hit):
            q["done"], R = "stop", -1.0
            head = f"🛑 <b>Стоп {f(sym, q['st'])} спрацював</b> о {hm(hit.index[0])} (−1R)."
        elif mn >= BIG_END and len(w):
            p = float(w["close"].iloc[-1])
            q["done"], R = "time", s * (p - q["e"]) / abs(q["e"] - q["st"])
            head = f"⏰ <b>Час закривати, за ринком</b>\nЦіна ≈ {f(sym, p)}, результат {R:+.2f}R."
        else:
            continue
        st.setdefault("log", []).append(dict(d=d, sym=sym, t=q["t"], s=s, r=round(R, 3)))
        L = [z["r"] for z in st["log"]]
        bot.send_text(f"{NAME['big']} · <b>{M[sym][0]}</b> · 📝 без грошей\n{head}\n\n📒 Разом: угод {len(L)}, у плюсі {sum(v > 0 for v in L)}, "
                      f"{sum(L):+.1f}R до спреду.", q.get("msg"))


def digest(src, state, now):
    """Раз на робочий день о 9:00 Києва: що зараз відкрито."""
    k = now.tz_convert(KY)
    if k.weekday() > 4 or k.hour != 9 or state.get("digest") == str(k.date()):
        return
    state["digest"] = str(k.date())
    L = []
    for o in state.get("fvg", {}).get("orders", []):
        if o["status"] in ("wait", "open"):
            sym, p = o["sym"], src.price(o["sym"])
            r = o["side"] * (p - o["e"]) / abs(o["e"] - o["st"])
            L.append(f"{NAME['fvg']} · {M[sym][0]} {'лонг' if o['side'] > 0 else 'шорт'}: "
                     + (f"в угоді, {r:+.2f}R" if o["status"] == "open" else f"чекає лімітка {f(sym, o['e'])}, ціна {f(sym, p)}"))
    for sym in OCTO_SYMS:
        q = (state.get("octo", {}).get(sym) or {}).get("pos")
        if q:
            L.append(f"{NAME['octo']} · {M[sym][0]} {'лонг' if q['side'] > 0 else 'шорт'}: в угоді, "
                     f"{q['side'] * (src.price(sym) - q['e']) / abs(q['e'] - q['st']):+.2f}R")
    d = k.strftime("%Y-%m-%d")
    t = (pd.Timestamp(d) + 585 * MIN).tz_localize(NY)
    L.append(f"{NAME['orb']}: " + ("сьогодні без торгівлі, біржа США закрита або день скорочений." if d in NYSE_OFF else f"план надішлю о {hm(t + MIN)}."))
    if state.get("big", {}).get("hello"):
        t = pd.Timestamp(d).tz_localize(NY)
        L.append(f"{NAME['big']}: перевірю о {hm(t + 510 * MIN)} і {hm(t + 600 * MIN)}, без грошей.")
    bot.send_text("☀️ <b>Стратегії зараз</b>\n" + ("" if len(L) > 1 else "Відкритих угод і ліміток немає.\n") + "\n".join(L))


HELLO = ("🧭 <b>Додав три стратегії</b>. Це тільки сигнали, угоди відкриваєш сам.\n\n"
         "🟦 <b>ORB</b> (S&amp;P 500, NASDAQ), основна. Близько {a} план дня, сигнал на вхід до {b}, о {c} команда закрити.\n\n"
         "🟨 <b>Хибний пробій + FVG</b> (11 ринків), спершу на демо. Сигнал після 00:06: лімітка, стоп, тейк. "
         "Напишу, коли виконалась, коли зняти й коли закрити. У п'ятницю ввечері закриваємо все.\n\n"
         "🐙 <b>Octopus H4</b> (S&amp;P 500, NASDAQ, золото), запасна. Сигнал після закриття 4-годинної свічки. Стоп і тейк ставиш одразу, угода йде 1–3 тижні.\n\n"
         "Вихід приходить відповіддю на повідомлення про вхід. 1R = сума, якою ризикуєш в угоді. О 9:00 надсилаю, що відкрито.")


def config():
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", "main"], check=True, timeout=60)
        return json.loads(subprocess.check_output(["git", "show", "FETCH_HEAD:strategies.json"], timeout=30))
    except Exception as e:
        print("strategies.json з main не прочитано", e)
        with open("strategies.json") as h:
            return json.load(h)


def check():
    """Перевірка джерела без повідомлень: свіжість даних, фільтр ORB, останні сетапи."""
    src, now = Duka(), pd.Timestamp.now(tz=UTC)
    for sym in M:
        m, b = src.get(sym, "1MIN"), ny_daily(src.get(sym, "1HOUR"))
        z = fvg_setups(b)
        print("CHK", sym, f(sym, m["close"].iloc[-1]), "остання M1", m.index[-1], f"вік {(now - m.index[-1]) / MIN:.1f} хв",
              "днів", len(b), b.index[-1].date(), "сетапи", [(str(b.index[x["k"]].date()), x["side"]) for x in z][-3:])
        if sym in OCTO_SYMS:
            h, d = src.get(sym, "4HOUR"), src.get(sym, "1DAY")
            r = octo_bars(h, d)
            q = r[r["sig"] != 0].tail(2)
            print("CHK octo", sym, len(h), h.index[-1], len(d), d.index[-1], [(str(t)[:16], int(v)) for t, v in q["sig"].items()])
        if sym in BIG_SYMS:
            print("CHK big", sym, "ATR", big_atr(src.get(sym, "1HOUR"), pd.Timestamp(now.tz_convert(NY).date())))
        if sym in ORB_SYMS:
            x = src.get(sym, "30MIN", 6)
            k = x.index.tz_convert(NY)
            print("CHK orb", sym, len(x), x.index[0], x.index[-1], "сесій", len(set(k[(k.hour * 60 + k.minute >= 570) & (k.hour < 16)].date)))


def main():
    if "check" in sys.argv:
        return check()
    from position import market_open
    cfg, src, state = config(), Duka(), bot.load_state()
    t_end, fails, warned = time.time() + RUN_MIN * 60, {}, state.setdefault("warned", {})
    if not state.get("hello"):
        t = pd.Timestamp.now(tz=NY).normalize()
        bot.send_text(HELLO.format(a=hm(t + 586 * MIN), b=hm(t + 825 * MIN), c=hm(t + 955 * MIN)))
        state["hello"] = True
    tick = 0
    while time.time() < t_end:
        if tick and tick % 10 == 0:
            cfg = config()
        if not cfg.get("active"):
            break
        tick += 1
        now = pd.Timestamp.now(tz=UTC)
        if market_open(now):
            for name, fn in (("orb", lambda: orb_cycle(src, cfg, state.setdefault("orb", {}), now)),
                             ("fvg", lambda: fvg_cycle(src, cfg, state.setdefault("fvg", {}), now)),
                             ("octo", lambda: octo_cycle(src, cfg, state.setdefault("octo", {}), now)),
                             ("big", lambda: big_cycle(src, cfg, state.setdefault("big", {}), now)),
                             ("digest", lambda: digest(src, state, now))):
                try:
                    fn()
                    fails[name] = 0
                    if warned.pop(name, None):
                        bot.send_text(f"✅ {NAME.get(name, name)}: дані знову йдуть.")
                except Exception:
                    traceback.print_exc()
                    fails[name] = fails.get(name, 0) + 1
                    if fails[name] == 8 and not warned.get(name):
                        warned[name] = True
                        bot.send_text(f"⚠️ {NAME.get(name, name)}: кілька хвилин не можу отримати дані. Відкриті угоди стеж сам, напишу, коли запрацює.")
            bot.save_state(state)
        if "once" in sys.argv:
            return
        time.sleep(max(1.0, 60 - time.time() % 60 + 6))
    bot.save_state(state)


if __name__ == "__main__":
    main()
