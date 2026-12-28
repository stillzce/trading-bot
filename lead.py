"""Ведення угоди сходинками (правило Богдана, 28.12): S10 → S15 → S30 → S45 → M1 … M10 → M15 … D1.

Дно/вершина проти нас із закріпом на молодшому ТФ — це ще не вихід: дивимось, чи видно те саме старше, і чекаємо закріп там.
Вихід = сетап проти нас від M1 і вище, підтверджений на найстаршому ТФ, де його видно (ті самі правила, що й для входу).
Самі секунди лише попереджають; де б вони вийшли, записуємо окремо (rs), щоб порівняти.
Входи цей файл не змінює.
"""
import json
import time

import numpy as np
import pandas as pd

import fractal as X

SEC = [10, 15, 30, 45]
MIN = [*range(1, 11), 15, 30, 45, 60, 90, 120, 240, 360, 480, 720, 1440]
EXTRA = {90: 30, 480: 60, 720: 60, 1440: 60}               # чого немає серед свічок входу: з чого складаємо
Q = 5                                                      # крок часу, с: рушій рахує в цілих «хвилинах», тому час розтягуємо
KEEP = pd.Timedelta(hours=2.6)                             # секундної історії вистачає для WaveTrend на S45


def nm(s):
    if s < 60:
        return f"S{s}"
    m = s // 60
    return f"M{m}" if m < 60 else "D1" if m == 1440 else f"H{m / 60:g}"


def base_frames(B, cache, sym):
    """Свічки ведення від M1: беремо готові з входу, решту складаємо."""
    out = {m * 60: B[m] for m in MIN if m in B}
    for m, s in EXTRA.items():
        d = cache.get(sym, X.NATIVE[s])[["open", "high", "low", "close"]].set_axis(list("ohlc"), axis=1)
        if len(d) < 80:
            continue
        d.index = X.to_ny(d.index)
        d = d[~d.index.duplicated(keep="last")]
        d = d[d.index.dayofweek < 5]
        if s in B:                                         # кінець беремо той самий, що й для входу: він складений із хвилинок
            d = pd.concat([d[d.index < B[s].index[0]], B[s]])
        r = X.res(d, m)
        r = r[r.index + pd.Timedelta(minutes=m) <= d.index[-1] + pd.Timedelta(minutes=s)]
        if len(r) >= 80:
            out[m * 60] = r.tail(X.TAIL)
    return out


def sec_frames(one, now):
    """S10–S45 із секундних свічок; лише закриті на момент now (обидва — час NY+7)."""
    out = {}
    for s in SEC:
        day = one.index.normalize()
        k = day + pd.to_timedelta(((one.index - day) // pd.Timedelta(seconds=s)) * s, unit="s")
        r = one.groupby(k).agg(X.AG)
        r = r[(r.index >= one.index[0]) & (r.index + pd.Timedelta(seconds=s) <= now)]
        if len(r) >= 80:
            out[s] = r
    return out


def against(F, since=None):
    """Усі сетапи на свічках F {секунди: свічки}. ТФ (f, base, blk) — у секундах."""
    t0 = pd.Timestamp("2026-01-01")
    k = 60 // Q
    B = {}
    for s, b in F.items():
        b = b[["o", "h", "l", "c"]].copy()
        b.index = t0 + (b.index - t0) * k
        B[s // Q] = b
    std, X.STD = X.STD, set(B)                             # у веденні всі ТФ зі сходинок рівноправні
    try:
        r = X.signals(B, sorted(B), None if since is None else np.datetime64(t0 + (pd.Timestamp(since) - t0) * k))
    finally:
        X.STD = std
    r = r[~r.sweep.astype(bool)].copy()
    r["now"] = t0 + (pd.DatetimeIndex(r.now) - t0) / k
    for c in ("f", "base", "blk"):
        r[c] = r[c].astype(int) * Q
    return r.sort_values(["now", "f"]).reset_index(drop=True)


def start(t):
    """Стан ведення; працює і для угод, відкритих до оновлення."""
    if "old" not in t:
        t["old"] = {k: t[k] for k in ("f", "sd", "e", "sl", "near", "t", "last", "mfe", "mae", "zone_on")}
        t["old"]["R"] = None
    t.setdefault("lvl", 0)                                 # найстарша сходинка, де вже є закріп проти нас
    t.setdefault("ext", None)                              # ціна цієї вершини/дна проти нас
    t.setdefault("lt", t["last"])                          # до якого часу сетапи проти вже розібрані


def price_r(t, p):
    return float(t["sd"] * (p - t["e"]) / abs(t["e"] - t["sl"]))


def closing(t, d, r):
    """Стоп або підтверджений розворот на нових хвилинках d. Повертає (R, причина, час) або None."""
    end = d.index + pd.Timedelta(minutes=1)
    w = end > pd.Timestamp(t["last"])
    q = r[(r.sd == -t["sd"]) & (r.blk == 0) & (r.f >= 60) & (r.now > pd.Timestamp(t["last"]))]
    ev = q.groupby("now").agg(f=("f", "max"), base=("base", "max"))
    i = 0
    for ts, h, l, c in zip(end[w], d.h[w], d.l[w], d.c[w]):
        up, dn = (price_r(t, h), price_r(t, l)) if t["sd"] > 0 else (price_r(t, l), price_r(t, h))
        t["last"] = str(ts)
        if dn <= -1:
            t["mae"] = min(t["mae"], dn)
            return -1.0, "стоп", ts
        t["mfe"], t["mae"] = max(t["mfe"], up), min(t["mae"], dn)
        hit = None
        while i < len(ev) and ev.index[i] <= ts:
            hit = ev.iloc[i]
            i += 1
        if hit is not None:
            f, b = int(hit.f), int(hit.base)
            what = "вершина" if t["sd"] > 0 else "дно"
            return price_r(t, c), f"{what} проти нас, закріп на {nm(f)}" + (f" (видно до {nm(b)})" if b > f else ""), ts
    return None


def steps(t, r, last):
    """Нова сходинка проти нас. r — сетапи разом із секундами, last — остання ціна. Повертає (текст, без звуку) або None."""
    sd, lg = t["sd"], t["sd"] > 0
    q = r[(r.sd == -sd) & (r.now > pd.Timestamp(t["lt"]))]
    top = "Вершину" if lg else "Дно"
    best = None
    for x in q.itertuples():
        t["lt"] = str(x.now)
        if t.get("rs") is None and x.blk == 0:             # тут вийшов би той, хто слухає й секунди
            t["rs"], t["rsf"] = round(price_r(t, x.e), 2), int(x.f)
        if t["ext"] is None or sd * (x.sl - t["ext"]) > 0:
            t["ext"], t["lvl"], best = float(x.sl), 0, None    # ціна зробила нову вершину/дно — рахуємо сходинки спочатку
        if x.f > t["lvl"]:
            t["lvl"], best = int(x.f), x
    if t["lvl"] and sd * (last - t["ext"]) > 0:            # розворот скасовано
        big = t["lvl"] >= 30
        t["lvl"], t["ext"] = 0, None
        return (f"✅ {top} пробили ({price_r(t, last):+.1f}R). Тримаємо далі", True) if big and best is None else None
    if best is None:
        return None
    f, b = int(best.f), int(best.base)
    head = f"{'⚠️' if f >= 30 else '·'} Проти нас {'вершина' if lg else 'дно'}: закріп на <b>{nm(f)}</b> ({price_r(t, last):+.1f}R)"
    if b > f:
        tail = f"{top} видно аж до {nm(b)}. Чекаємо закріп там"
    elif f < 60:
        tail = "Старше її ще не видно. Тримаємо" if lg else "Старше його ще не видно. Тримаємо"
    else:
        tail = "Старше FVG проти ще не закрита. Тримаємо"
    return f"{head}\n{tail}", f < 30


class Seconds:
    """Секундні свічки Dukascopy для ринків, де є угода «Беру»."""

    def __init__(self, src):
        self.src, self.d = src, {}

    def ok(self, sym):
        return isinstance(self.src, X.DukaSource) and sym in self.src.INS

    def get(self, sym):
        now = pd.Timestamp.now(tz="UTC")
        old = self.d.get(sym)
        if old is not None and now - old.index[-1] > pd.Timedelta(minutes=20):
            old = None                                     # довга перерва — набираємо заново
        frm = now - KEEP if old is None else old.index[-1] - pd.Timedelta(seconds=5)
        a, end, rows = int(frm.timestamp() * 1000), int(time.time() * 1000) + 60000, {}
        for _ in range(30):
            x = self.src.ask({"path": "chart/json3", "splits": "true", "stocks": "true", "time_direction": "P", "jsonp": "_c",
                              "last_update": end, "offer_side": "B", "interval": "1SEC", "instrument": self.src.INS[sym], "limit": 1000}).text
            new = {v[0]: v[1:5] for v in json.loads(x[x.index("["):x.rindex("]") + 1]) if v[0] not in rows}
            if not new:
                break
            rows.update(new)
            end = min(new)
            if end <= a:
                break
        d = pd.DataFrame.from_dict(rows, orient="index", columns=list("ohlc"), dtype=float)
        d.index = pd.to_datetime(d.index.astype("int64"), unit="ms", utc=True)
        d = d.sort_index()
        d = d[d.index >= frm]
        if old is not None:
            d = pd.concat([old[old.index < d.index[0]], d]) if len(d) else old
        self.d[sym] = d = d[d.index >= now - KEEP]
        return d


def say(bot, t, txt, quiet=False):
    data = {"text": txt, "parse_mode": "HTML", "disable_notification": quiet}
    if t.get("mid"):
        data["reply_parameters"] = json.dumps({"message_id": t["mid"], "allow_sending_without_reply": True})
    mid = bot._mid(bot.tg("sendMessage", data))
    if mid:
        t.setdefault("mids", []).append(mid)


def finish(bot, t, sym, res, loud):
    v, why, ts = res
    t["R"], t["why"] = round(float(v), 2), why
    if loud:
        loc = X.to_utc(ts).tz_convert(bot.LOCAL_TZ)
        say(bot, t, f"{'🏁' if v > 0 else '✖️'} #{t['id']} {sym}, {loc:%H:%M}: {why}, <b>{v:+.1f}R</b> (максимум був {t['mfe']:+.1f}R)")


def minute(bot, cache, S, sym, B):
    """Раз на хвилину: стоп і вихід по сходинках від M1 для всіх відкритих угод ринку."""
    T = [t for t in S["trades"] if t["sym"] == sym and t.get("R") is None]
    if not T:
        return
    for t in T:
        start(t)
    F = base_frames(B, cache, sym)
    r = against(F, min(pd.Timestamp(t["last"]) for t in T))
    F_ = getattr(cache, "lead", None)
    if F_ is None:
        F_ = cache.lead = {}
    F_[sym] = F
    for t in T:
        res = closing(t, B[min(B)], r)
        if res:
            finish(bot, t, sym, res, t.get("dec") == "y" or (t.get("dec") != "n" and t["f"] >= 3))


def fast(bot, cache, S, secs):
    """Кожні ~10 с: сходинки від S10 для угод із «Беру»."""
    for sym in bot.SYMBOLS:
        T = [t for t in S["trades"] if t["sym"] == sym and t.get("R") is None and t.get("dec") == "y"]
        F = getattr(cache, "lead", {}).get(sym)
        if not T or not F or not secs.ok(sym):
            continue
        try:
            one = secs.get(sym)
            one = one.set_axis(X.to_ny(one.index))
            one = one[~one.index.duplicated(keep="last")]
            if len(one) < 300:
                continue
            now = X.to_ny(pd.DatetimeIndex([pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=2)]))[0]
            for t in T:
                start(t)
                t["lt"] = str(max(pd.Timestamp(t["lt"]), now - pd.Timedelta(minutes=5)))   # давнє не надсилаємо
            r = against({**sec_frames(one, now), **F}, min(pd.Timestamp(t["lt"]) for t in T))
            for t in T:
                m = steps(t, r, float(one.c.iloc[-1]))
                if m:
                    say(bot, t, f"#{t['id']} {sym} {m[0]}", m[1])
        except Exception as e:
            print(f"{sym}: секунди: {type(e).__name__}: {str(e)[:120]}", flush=True)
