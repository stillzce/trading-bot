"""«Фрактал» — стратегія Богдана (WaveTrend 14/28 ±60 + закриття за FVG, усі ТФ разом). Лише сигнали, без реальних угод.

База  = найстарший ТФ, де це саме дно/вершина (WT у зоні). FVG беремо з бази; немає на базі — з ТФ нижче.
FVG поспіль = одна зона. Свіп фрактала свічкою входу → це не закріп, сигналу немає. Незакрита FVG у цій нозі на ТФ від входу до бази → невалідно, чекаємо.
Перевірка йде на кожній хвилині M1–M30, далі кожні 5 хв до H1, і H2–H6. Те, чого немає серед звичних ТФ (STD):
вони не ховають сигнал, а лише попереджають (blx).
"""
import numpy as np
import pandas as pd

AG = dict(o="first", h="max", l="min", c="last")
ENTRY = [*range(1, 11), 12, 15, 20, 30, 45, 60, 120, 240]   # на яких ТФ даємо вхід (з 24.12 і M1–M2: Богдан їх бачить)
CHECK = [*range(1, 31), 35, 40, 45, 50, 55, 60, 120, 180, 240, 360]   # дно і FVG шукаємо на кожній хвилині до M30, далі кожні 5
STD = {1, 3, 5, 15, 30, 60, 120, 240}                     # звичні ТФ: вони відкидають; решта лише попереджає
LTF = {m: 1 if m <= 10 else 3 if m <= 20 else 5 if m <= 60 else 15 for m in ENTRY}   # на чому супроводжуємо вихід
WB, OWN, LB, AGE, MERGE, BACK, Z = 5, 10, 20, 12, 3, 15, 60


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def wt(b):
    p = ((b.h + b.l + b.c) / 3).to_numpy()
    e = ema(p, 14)
    d = ema(np.abs(p - e), 14)
    return ema((p - e) / (0.015 * np.maximum(d, 1e-12)), 28)


def res(d, m):
    """Свічки ТФ m хв; відлік від 17:00 Нью-Йорка (індекс уже NY+7год), як у TradingView для форексу."""
    day = d.index.normalize()
    k = day + pd.to_timedelta(((d.index - day) // pd.Timedelta(minutes=m)) * m, unit="min")
    r = d.groupby(k).agg(AG)
    r.index.name = None
    return r


def fvgs(b, m):
    e = (b.index + pd.Timedelta(minutes=m)).values.astype("datetime64[ns]")
    out = {}
    for sd in (1, -1):
        H, L, C = (b.h.values, b.l.values, b.c.values) if sd > 0 else (-b.l.values, -b.h.values, -b.c.values)
        j = np.flatnonzero(np.r_[False, False, L[:-2] > H[2:]])
        top, bot = L[j - 2], H[j]
        t1 = np.full(len(j), np.datetime64("2100-01-01", "ns"))
        for q, (a, t) in enumerate(zip(j, top)):
            z = np.flatnonzero(C[a + 1:a + 401] > t)
            if len(z):
                t1[q] = e[a + 1 + z[0]]
            elif a + 401 < len(b):
                t1[q] = e[a + 401]
        out[sd] = (j, top, bot, e[j], t1)      # sd=1: FVG проти лонга (для шорта — у дзеркалі)
    return out


def setup(B):
    E = {m: (b.index + pd.Timedelta(minutes=m)).values.astype("datetime64[ns]") for m, b in B.items()}
    return E, {m: fvgs(b, m) for m, b in B.items()}, {m: wt(b) for m, b in B.items()}


def swept(b, sd, i, k):
    """Свіп замість закріпу: свічка входу вийшла за фрактал у бік угоди, але закрилась назад."""
    H, K = (b.h.values, b.c.values) if sd > 0 else (-b.l.values, -b.c.values)
    return any(H[j] > H[j - 1] and H[j] >= H[j + 1] and H[i] > H[j] >= K[i] for j in range(max(k + 1, i - 15), i - 1))


def signals(B, entry, since=None):
    """B: {хв: свічки o,h,l,c}, лише ЗАКРИТІ. Повертає всі сетапи (і невалідні — з blk) від часу since."""
    E, F, W = setup(B)
    MS = sorted(B)
    low = lambda g, sd: B[g].l.values if sd > 0 else -B[g].h.values
    zone, zo, ml = {}, {}, {}
    for g in MS:
        for sd in (1, -1):
            s = pd.Series(sd * W[g])
            zone[g, sd] = s.rolling(WB).min().values <= -Z
            zo[g, sd] = s.rolling(OWN).min().values <= -Z
            ml[g, sd] = pd.Series(low(g, sd)).rolling(WB).min().values
    out = []
    for f in entry:
        if f not in B or len(B[f]) < 70:
            continue
        b = B[f]
        c = b.c.values
        lt = b.index.values.astype("datetime64[ns]")
        hi = [g for g in MS if g > f]
        KX = {g: np.searchsorted(E[g], E[f], side="right") - 1 for g in hi}
        for sd in (1, -1):
            L, K = low(f, sd), sd * c
            lm = pd.Series(L).rolling(LB).min().values
            anyz = zo[f, sd].copy()
            for g in hi:
                k = KX[g]
                anyz |= np.where(k >= 0, zone[g, sd][np.maximum(k, 0)], False)
            js, tp = F[f][sd][:2]
            used = -1
            for i in np.flatnonzero(anyz[60:] & (K[60:] > K[59:-1])) + 60:
                s = max(i - AGE, 0)
                k = s + int(np.argmin(L[s:i + 1]))
                if k == used or L[k] > lm[k] + 1e-12:
                    continue
                g = np.searchsorted(js, min(k + 2, i)) - 1
                if g < 0 or js[g] < k - 3:
                    continue
                t = tp[g]
                while g > 0 and js[g] - js[g - 1] <= MERGE and js[g - 1] >= k - BACK:
                    g -= 1
                    t = max(t, tp[g])
                if not (K[i] > t and K[i - 1] <= t):
                    continue
                used = k
                now, SL, e = E[f][i], L[k], K[i]
                if since is not None and now < since:
                    continue
                R = e - SL
                base, blk, blx, near, nbot, ntf = (f if zo[f, sd][i] else 0), 0, 0, np.inf, np.nan, 0
                bstd = base
                seen, wait = ([f] if base else []), []       # де видно дно; де воно ще не підтверджене закриттям FVG
                op = {}
                for q in hi:
                    x = KX[q][i]
                    if x > WB and zone[q, sd][x] and (ml[q, sd][x] <= SL + .15 * R or lt[k] >= E[q][x]):
                        base = q
                        seen.append(q)
                        bstd = q if q in STD else bstd
                    J, T, Bt, t0, t1 = F[q][sd]
                    x1 = np.searchsorted(t0, now, side="right")
                    x0 = max(x1 - 60, 0)
                    w = (t1[x0:x1] > now) & (T[x0:x1] > e)
                    op[q] = (w & (J[x0:x1] >= x - BACK)).any()
                    if w.any():
                        z = Bt[x0:x1][w].min()
                        if max((z - e) / R, 0) < near:
                            near, nbot, ntf = max((z - e) / R, 0), max(z, e), q
                if not base:
                    continue
                for q in hi:
                    if op[q] and q <= base:
                        if q in STD and q <= bstd:
                            blk = q
                        else:
                            blx = q
                            wait.append(q)
                if not set(seen) & STD and base in wait:
                    blk = base                                   # дно лише на незвичному ТФ: спершу закріп на ньому самому (№10, 23.12)
                out.append((f, now, sd, sd * e, sd * SL, base, blk, blx, near, sd * nbot, ntf, sd * t, lt[k], tuple(seen), tuple(wait), swept(b, sd, i, k),
                            (e - t) / max((b.h.values - b.l.values)[max(i - 13, 0):i + 1].mean(), 1e-12)))
    r = pd.DataFrame(out, columns="f now sd e sl base blk blx near zone ztf lvl lowt seen wait sweep depth".split())
    return r.sort_values(["now", "f"]).reset_index(drop=True)


# ============================================================================ живий бот (Telegram)

NATIVE = {1: "1m", 5: "5m", 15: "15m", 30: "30m", 60: "1H"}
FROM = {m: 5 if m % 5 == 0 else 1 for m in CHECK if m < 60 and m not in NATIVE}
FROM.update({45: 15, 120: 60, 180: 60, 240: 60, 360: 60})
COST = {"EURUSD": .8e-4, "XAUUSD": 2.5e-4}                 # спред туди-назад, частка ціни; решта — 1 б.п.
TAIL = 700


def name(m):
    return f"M{m}" if m < 60 else f"H{m // 60}"


def ranges(q):
    """(6, 7, 8, 12) → «M6–M8, M12»"""
    out, q = [], sorted(q)
    for m in q:
        if out and m - out[-1][1] == 1 and m < 60:
            out[-1][1] = m
        else:
            out.append([m, m])
    return ", ".join(name(a) if a == b else f"{name(a)}–{name(b)}" for a, b in out)


def to_ny(ix):
    return ix.tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)


def to_utc(t):
    return (pd.Timestamp(t) - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous=True,
                                                                nonexistent="shift_forward").tz_convert("UTC")


def frames(cache, sym, min_tf=1):
    """Закриті свічки всіх ТФ. Похідна свічка береться, лише коли прийшла остання молодша свічка в ній."""
    raw = {}
    for m, tf in NATIVE.items():
        if m < min_tf:
            continue
        d = cache.get(sym, tf)[["open", "high", "low", "close"]]
        if len(d) < 80:
            continue
        d = d.set_axis(list("ohlc"), axis=1)
        d.index = to_ny(d.index)
        d = d[~d.index.duplicated(keep="last")]
        raw[m] = d[d.index.dayofweek < 5]
    if 1 in raw:                                           # свіжі M5–H1 складаємо з хвилинок: джерело може віддати їх недописаними
        one = raw[1]
        end = one.index[-1] + pd.Timedelta(minutes=1)
        for m in [k for k in raw if k > 1]:
            r = res(one, m)
            r = r[(r.index > one.index[0]) & (r.index + pd.Timedelta(minutes=m) <= end)]
            if len(r):
                raw[m] = pd.concat([raw[m][raw[m].index < r.index[0]], r])
    B = {m: d.tail(TAIL) for m, d in raw.items()}
    for m, s in FROM.items():
        if s in raw:
            r = res(raw[s], m)
            r = r[r.index + pd.Timedelta(minutes=m) <= raw[s].index[-1] + pd.Timedelta(minutes=s)]
            if len(r) >= 80:
                B[m] = r.tail(TAIL)
    return {m: B[m] for m in sorted(B)}


def alive(r, B, now, sd):
    """Найстарший валідний сетап у бік sd (від M3), стоп якого ще не зачеплено."""
    m0 = min(B)
    d = B[m0]
    best = None
    q = r[(r.blk == 0) & (r.sd == sd) & (r.f >= 3) & (r.now < now)]
    for x in q.itertuples():
        if now - x.now > pd.Timedelta(minutes=60 * x.f) or x.now < d.index[0]:
            continue
        w = d[(d.index >= x.now) & (d.index < now)]
        if len(w) and ((w.l <= x.sl).any() if sd > 0 else (w.h >= x.sl).any()):
            continue
        if best is None or x.f > best.f:
            best = x
    return best


def step(t, r, B):
    """Супровід однієї угоди по нових свічках. Повертає події: ('zone', …) / ('exit', …)."""
    m0 = min(B)
    d = B[m0]
    end = d.index + pd.Timedelta(minutes=m0)
    last = pd.Timestamp(t["last"])
    sd, R = t["sd"], abs(t["e"] - t["sl"])
    ltf = max(LTF[t["f"]], m0)
    opp = r[(r.blk == 0) & (r.sd == -sd) & (r.now > last)]
    ev = []
    for ts, h, l, c in zip(end[end > last], d.h[end > last], d.l[end > last], d.c[end > last]):
        up, dn, cl = ((h - t["e"]), (l - t["e"]), (c - t["e"])) if sd > 0 else ((t["e"] - l), (t["e"] - h), (t["e"] - c))
        up, dn, cl = up / R, dn / R, cl / R
        t["last"] = str(ts)
        if dn <= -1:                                       # стоп першим: якщо обидва в одній свічці — рахуємо гірше
            t["mae"] = min(t["mae"], dn)
            ev.append(("exit", -1.0, "стоп", ts))
            return ev
        t["mfe"], t["mae"] = max(t["mfe"], up), min(t["mae"], dn)
        if not t["zone_on"] and (up >= 1 or up >= t["near"]):
            t["zone_on"] = str(ts)
            ev.append(("zone", up, "зона" if up >= t["near"] else "1R", ts))
        o = opp[opp.now == ts]
        if t["zone_on"] and pd.Timestamp(t["zone_on"]) <= ts:
            o = o[o.f >= ltf]
        else:
            o = o[o.f >= t["f"]]
        if len(o):
            ev.append(("exit", cl, f"зворотний сетап {name(int(o.f.max()))}", ts))
            return ev
        if ts - pd.Timestamp(t["t"]) > pd.Timedelta(minutes=280 * t["f"]):
            ev.append(("exit", cl, "вийшов час", ts))
            return ev
    return ev


def step3(t, B):
    """Той самий вхід із простою ціллю 3R — паралельно, щоб порівняти виходи."""
    m0 = min(B)
    d = B[m0]
    end = d.index + pd.Timedelta(minutes=m0)
    w = end > pd.Timestamp(t["last3"])
    sd, R = t["sd"], abs(t["e"] - t["sl"])
    for ts, h, l, c in zip(end[w], d.h[w], d.l[w], d.c[w]):
        up, dn = ((h - t["e"]) / R, (l - t["e"]) / R) if sd > 0 else ((t["e"] - l) / R, (t["e"] - h) / R)
        t["last3"] = str(ts)
        if dn <= -1:
            t["r3"] = -1.0
        elif up >= 3:
            t["r3"] = 3.0
        elif ts - pd.Timestamp(t["t"]) > pd.Timedelta(minutes=280 * t["f"]):
            t["r3"] = round(float(sd * (c - t["e"]) / R), 2)
        if t["r3"] is not None:
            return


def stat_line(ttl, q, k="R"):
    if not q:
        return f"{ttl}: 0"
    net = [t[k] - t["cs"] for t in q]
    return f"{ttl}: {len(q)}, разом {sum(net):+.1f}R, у середньому {sum(net) / len(net):+.2f}R, у стоп {sum(t[k] <= -1 for t in q)}"


def peak_line(ttl, q):
    """Найкраще, що угода давала до стопа чи виходу. Це стеля, а не заробіток."""
    if not q:
        return f"{ttl}: 0"
    p = [t["mfe"] for t in q]
    return f"{ttl}: у середньому {sum(p) / len(p):.1f}R, до 0,5R дійшли {sum(v >= .5 for v in p)} з {len(p)}, до 1R {sum(v >= 1 for v in p)}"


def report(S):
    done = [t for t in S["trades"] if t.get("R") is not None]
    fair = [t for t in done if t.get("dec") and t.get("fair")]
    y, n = [t for t in fair if t["dec"] == "y"], [t for t in fair if t["dec"] == "n"]
    s = ["📊 <b>Фрактал: твоє око</b> (після спреду)", stat_line("✅ Беру", y), stat_line("❌ Ні", n),
         stat_line("Без відповіді", [t for t in done if not t.get("dec")]),
         f"Відповідей вчасно: {len(fair)} зі 100",
         "", "<b>Піковий R</b>", peak_line("✅ Беру", y), peak_line("❌ Ні", n), peak_line("Усі", done), ""]
    only = [t for t in done if t.get("seen") and not set(t["seen"]) & STD]
    s.append(stat_line("🧪 Дно лише на незвичних ТФ", only))
    ex = [t for t in done if t.get("blx")]
    s += [stat_line("🔎 Екзотичний ТФ був проти", ex), stat_line("Екзотичний ТФ не заважав", [t for t in done if not t.get("blx")])]
    both = [t for t in done if t.get("r3") is not None]
    s += ["", "<b>Вихід</b>", stat_line("По молодшому ТФ", both), stat_line("Ті самі входи з ціллю 3R", both, "r3")]
    notes = [t for t in S["trades"] if t.get("note")][-15:]
    if notes:
        s.append("\n<b>Останні примітки</b>")
        for t in notes:
            res_ = f"{t['R']:+.1f}R" if t.get("R") is not None else "відкрита"
            s.append(f"#{t['id']} {t['sym']} {name(t['f'])} {'лонг' if t['sd'] > 0 else 'шорт'} "
                     f"{'✅' if t.get('dec') == 'y' else '❌' if t.get('dec') == 'n' else '—'} {res_}: {esc(t['note'][:120])}")
    return "\n".join(s)


def esc(x):
    return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def keyboard(t):
    a, b = ("✅ Беру ←" if t.get("dec") == "y" else "✅ Беру"), ("❌ Ні ←" if t.get("dec") == "n" else "❌ Ні")
    import json
    return json.dumps({"inline_keyboard": [[{"text": a, "callback_data": f"fr|{t['id']}|y"},
                                            {"text": b, "callback_data": f"fr|{t['id']}|n"}]]}, ensure_ascii=False)


def handle(bot, S, u):
    """Одна подія Telegram: кнопка, примітка у відповідь на сигнал або слово «звіт». Чужі чати ігноруємо."""
    chat = str(bot.need("TG_CHAT_ID"))
    if "callback_query" in u:
        q = u["callback_query"]
        p = (q.get("data") or "").split("|")
        if str(q.get("message", {}).get("chat", {}).get("id")) != chat or len(p) != 3 or p[0] != "fr":
            return
        t = next((t for t in S["trades"] if str(t["id"]) == p[1]), None)
        if t is None:
            txt = "Цього сигналу вже немає в журналі"
        elif t.get("R") is not None:
            txt = "Угода вже закрита, відповідь не рахую"
        elif p[2] not in ("y", "n"):
            return
        else:
            changed = t.get("dec") != p[2]
            t["dec"] = p[2]
            t["fair"] = bool(t["mfe"] < .5 and t["mae"] > -.5)     # відповів до того, як ціна показала напрямок
            txt = ("Записав: беру" if p[2] == "y" else "Записав: ні") + ("" if t["fair"] else ". Ціна вже пішла, у рахунок не беру")
            if changed:
                bot.tg("editMessageReplyMarkup", {"message_id": t["mid"], "reply_markup": keyboard(t)})
        bot.tg("answerCallbackQuery", {"callback_query_id": q["id"], "text": txt})
    elif "message" in u:
        m = u["message"]
        if str(m.get("chat", {}).get("id")) != chat or not m.get("text"):
            return
        to = m.get("reply_to_message", {}).get("message_id")
        t = next((t for t in S["trades"] if to and to in (t["mid"], *t.get("mids", []))), None)
        if t is not None:
            t["note"] = ((t.get("note", "") + " | ") if t.get("note") else "") + m["text"][:400]
            bot.send_text(f"📝 Записав до #{t['id']}", m["message_id"])
        elif m["text"].strip().lower().lstrip("/") in ("звіт", "звит", "отчет", "отчёт", "report"):
            bot.send_text(report(S))


def poll(bot, S, until):
    """Чекаємо наступної хвилини, слухаючи кнопки."""
    import time
    import requests
    while True:
        left = until - time.time()
        if left <= 0:
            return
        if bot.DRY_RUN:
            time.sleep(left)
            return
        try:
            r = requests.get(f"https://api.telegram.org/bot{bot.need('TG_TOKEN')}/getUpdates",
                             params={"offset": S.get("offset", 0), "timeout": int(min(left, 25)),
                                     "allowed_updates": '["message","callback_query"]'}, timeout=40)
            js = r.json()
            if not js.get("ok"):
                print(f"getUpdates: {r.status_code} {js.get('description')}", flush=True)
                time.sleep(max(min(until - time.time(), 20), 0))
                continue
            for u in js["result"]:
                S["offset"] = u["update_id"] + 1
                try:
                    handle(bot, S, u)
                except Exception as e:
                    print(f"кнопка: {type(e).__name__}", flush=True)
        except Exception as e:                            # без тексту помилки: у ньому може бути адреса з токеном
            print(f"getUpdates: {type(e).__name__}", flush=True)
            time.sleep(max(min(until - time.time(), 10), 0))


def zones(B, sd, e, now, f):
    """Незакриті FVG проти нас на ТФ від входу — для графіка."""
    out = []
    for q, b in B.items():
        if q < f:
            continue
        j, top, bot_, t0, t1 = fvgs(b, q)[sd]
        w = (t0 <= np.datetime64(now)) & (t1 > np.datetime64(now)) & (top > sd * e)
        for a, z in list(zip(bot_[w], top[w]))[-3:]:
            out.append((q, *sorted((sd * a, sd * z)), max(a - sd * e, 0)))
    keep = []                                                  # три найближчі, що не накладаються
    for q, a, z, far in sorted(out, key=lambda x: (x[3], -x[0])):
        if len(keep) < 3 and not any(a < k[2] and z > k[1] for k in keep):
            keep.append((q, a, z))
    return keep


def text(t, r, B, bot, sym):
    lg = t["sd"] > 0
    loc = to_utc(t["t"]).tz_convert(bot.LOCAL_TZ)
    s = [f"{'🟢' if lg else '🔴'} <b>{'ЛОНГ' if lg else 'ШОРТ'} · {sym} · {name(t['f'])}</b>  #{t['id']}",
         f"{'Дно' if lg else 'Вершина'} на {name(t['base'])}, о {loc:%H:%M} закрились за FVG {name(t['f'])}",
         f"Вхід {bot.fmt(t['e'])} · стоп {bot.fmt(t['sl'])} · 1R = {bot.r_text(abs(t['e'] - t['sl']), t['e'])}"]
    if t["near"] < 5:
        s.append(f"⚠️ Попереду FVG {name(t['ztf'])}: " + ("ціна вже в ній" if t["near"] <= 0.02 else f"{bot.fmt(t['zone'])}, це {t['near']:.1f}R"))
    else:
        s.append("Шлях чистий: FVG проти нас ближче 5R немає")
    s.append(f"Вхід на {name(t['f'])}, а вихід бот веде по {name(LTF[t['f']])}")
    if not set(t["seen"]) & STD:
        s.append(f"🧪 {'Дно' if lg else 'Вершину'} видно лише на {ranges(t['seen'])}. На звичних ТФ {'його' if lg else 'її'} немає")
    if t["cs"] >= .25:
        s.append(f"💸 Спред тут з'їсть близько {t['cs']:.1f}R")
    if t["depth"] < .1:
        s.append("🤏 Закріп слабкий: закрились ледь за FVG")
    if t["wait"]:
        s.append(f"🔎 Ще не закрили FVG на {ranges(t['wait'])}")
    if t["opp"]:
        s.append(f"👀 Проти нас ще живий {'шорт' if lg else 'лонг'} {name(t['opp'])}")
    lab = bot.cache_label(sym)
    if lab:
        s.append(f"Дані: {lab}")
    s.append("Чому так чи ні, напиши відповіддю на це повідомлення")
    return "\n".join(s)


def cycle(bot, cache, S, send=True, real=None):
    fresh = []
    for sym in bot.SYMBOLS:
        try:
            mt = cache.src.min_tf(sym) if hasattr(cache.src, "min_tf") else 1
            B = frames(cache, sym, mt)
            if min(B, default=99) > mt:
                continue
            cache.ok_at = pd.Timestamp.now(tz="UTC")
            nowx = B[min(B)].index[-1] + pd.Timedelta(minutes=min(B))
            r = signals(B, sorted({m for m in ENTRY if m in B}))
            for t in S["trades"]:
                if t["sym"] == sym and t.get("r3") is None:
                    step3(t, B)
                if t["sym"] != sym or t.get("R") is not None:
                    continue
                for kind, v, why, ts in step(t, r, B):
                    quiet = t.get("dec") == "n" or (t["f"] < 3 and t.get("dec") != "y")
                    if kind == "zone" and not quiet:
                        what = f"дійшли до FVG {name(t['ztf'])}" if why == "зона" else "є 1R"
                        t.setdefault("mids", []).append(bot.send_text(
                            f"#{t['id']} {sym}: {what} ({v:+.1f}R). Тепер ведемо по {name(LTF[t['f']])}: вихід на сетапі проти нас", t["mid"]))
                    if kind == "exit":
                        t["R"], t["why"] = round(float(v), 2), why
                        if t["f"] < 3 and t.get("dec") != "y":
                            continue                           # M1–M2 без відповіді «Беру» — рахуємо мовчки
                        t.setdefault("mids", []).append(bot.send_text(
                            f"{'🏁' if v > 0 else '✖️'} #{t['id']} {sym}: {why}, <b>{v:+.1f}R</b> (максимум був {t['mfe']:+.1f}R)", t["mid"]))
            age = pd.Timedelta(minutes=4)
            real_ = real if real is not None else pd.Timestamp.now(tz="UTC")
            for x in r[(r.blk == 0) & ~r.sweep.astype(bool) & r.f.isin(ENTRY)].sort_values("f", ascending=False).itertuples():
                if nowx - x.now > age or (real_ - to_utc(x.now)) > pd.Timedelta(minutes=8 if mt == 1 else 40):
                    continue
                key = f"{sym}|{x.f}|{x.now}|{x.sd}|fr"
                if key in S["sent"]:
                    continue
                S["sent"].append(key)
                R = abs(x.e - x.sl)
                cs = COST.get(sym, 1e-4) * x.e / R
                if cs > 1:                                     # спред більший за стоп — торгувати нема чого
                    continue
                if any(t["sym"] == sym and t["sd"] == x.sd and t.get("R") is None and abs(t["sl"] - x.sl) < .15 * R
                       and x.f < 3 * t["f"] for t in S["trades"]):
                    continue                                   # те саме дно вже було; повтор лише з ТФ, утричі старшого
                o = alive(r, B, x.now, -x.sd)
                S["n"] = S.get("n", 0) + 1
                t = dict(id=S["n"], sym=sym, f=int(x.f), sd=int(x.sd), e=float(x.e), sl=float(x.sl), base=int(x.base), blx=int(x.blx), seen=[int(q) for q in x.seen], wait=[int(q) for q in x.wait],
                         near=float(min(x.near, 99)), zone=None if x.near > 98 else float(x.zone), ztf=int(x.ztf), t=str(x.now), depth=round(float(x.depth), 2),
                         last=str(x.now), last3=str(x.now), r3=None, mfe=0.0, mae=0.0, zone_on=None, cs=round(float(cs), 3), opp=int(o.f) if o else 0, dec=None, R=None)
                fresh.append(t)
                if send:
                    cap = text(t, r, B, bot, sym)
                    try:
                        t["mid"] = post(bot, t, x, B, cap)
                    except Exception as e:
                        S["sent"].remove(key)                  # не надіслалось — спробуємо наступної хвилини
                        S["n"] -= 1
                        print(f"{sym}: не надіслано {type(e).__name__}", flush=True)
                        continue
                    S["trades"].append(t)
                print(f"fractal {sym} {name(t['f'])} {'LONG' if t['sd'] > 0 else 'SHORT'} @ {t['e']}", flush=True)
        except Exception as e:
            print(f"{sym}: помилка fractal: {type(e).__name__}: {str(e)[:200]}", flush=True)
    return fresh


def post(bot, t, x, B, cap):
    tf = {v: k for k, v in bot.TF_MIN.items()}
    d = B[t["f"]].set_axis(["open", "high", "low", "close"], axis=1)
    d = d[d.index + pd.Timedelta(minutes=t["f"]) <= x.now].tail(200)
    d.index = pd.DatetimeIndex([to_utc(i) for i in d.index])
    Z_ = [(tf[q], a, b) for q, a, b in zones(B, t["sd"], t["e"], x.now, t["f"])]
    png = bot.mtf_chart(d, tf[t["f"]], "LONG" if t["sd"] > 0 else "SHORT", t["sl"], t["e"], t["sl"], None, Z_,
                        f"#{t['id']} {t['sym']} {name(t['f'])}", bars=80)
    return bot._mid(bot.tg("sendPhoto", {"caption": cap[:1024], "parse_mode": "HTML", "reply_markup": keyboard(t),
                                          "disable_notification": t["f"] < 3},
                           files={"photo": ("chart.png", png)}))


class DukaSource:
    """Dukascopy, bid, майже наживо. Yahoo не годиться: хвилинки EUR/GBP/AUD/NZD там плоскі, крок євро 1,1 п. (23.12)."""

    note = "Dukascopy"
    INS = {"EURUSD": "EUR/USD", "GBPUSD": "GBP/USD", "AUDUSD": "AUD/USD", "NZDUSD": "NZD/USD", "USDCAD": "USD/CAD", "XAUUSD": "XAU/USD",
           "US500": "USA500.IDX/USD", "NAS100": "USATECH.IDX/USD", "GER40": "DEU.IDX/EUR"}
    STEP = {"1m": ("1MIN", 1), "5m": ("5MIN", 5), "15m": ("15MIN", 15), "30m": ("30MIN", 30), "1H": ("1HOUR", 60)}

    def __init__(self):
        import requests
        self.s, self.last = requests.Session(), 0.0
        self.s.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://freeserv.dukascopy.com/2.0/?path=chart/index"})

    def min_tf(self, sym):
        return 1

    def label(self, sym):
        return "Dukascopy"

    def ask(self, params):
        """Не частіше ніж раз на секунду; якщо джерело просить зачекати (429) — чекаємо."""
        import time
        import requests
        for wait in (20, 45, 90, 0):
            time.sleep(max(self.last + 1.0 - time.time(), 0))
            for last_try in (False, True):                 # джерело часом рве з'єднання — пробуємо ще раз
                try:
                    r = self.s.get("https://freeserv.dukascopy.com/2.0/index.php", timeout=25, params=params)
                    break
                except requests.exceptions.RequestException:
                    if last_try:
                        raise
                    time.sleep(3)
            self.last = time.time()
            if r.status_code != 429 or not wait:
                break
            print(f"Dukascopy просить зачекати {wait} с", flush=True)
            time.sleep(wait)
        r.raise_for_status()
        return r

    def bars(self, sym, resolution, frm, to=None):
        import json
        import time
        iv, m = self.STEP[resolution]
        a, end, rows = int(frm.timestamp() * 1000), int(time.time() * 1000) + 60000, {}
        for _ in range(40):
            n = min(max(int((end - a) / 60000 / m) + 5, 10), 1000)
            r = self.ask({
                "path": "chart/json3", "splits": "true", "stocks": "true", "time_direction": "P", "jsonp": "_c", "last_update": end,
                "offer_side": "B", "interval": iv, "instrument": self.INS[sym], "limit": n})
            j = json.loads(r.text[r.text.index("["):r.text.rindex("]") + 1])
            new = {x[0]: x[1:5] for x in j if x[0] not in rows}
            if not new:
                break
            rows.update(new)
            end = min(new)
            if end <= a:
                break
        d = pd.DataFrame.from_dict(rows, orient="index", columns=["open", "high", "low", "close"], dtype=float)
        d.index = pd.to_datetime(d.index.astype("int64"), unit="ms", utc=True)
        d = d.sort_index()
        d["volume"] = 0.0
        return d[d.index >= frm]


def best_source(bot, src):
    """Лише Dukascopy. На старе джерело не переходимо: 25.12 у свято бот так наслав фейкових сигналів. Мовчить — чекаємо."""
    print("→ дані з Dukascopy", flush=True)
    return DukaSource()


def make_cache(bot, src):
    class Cache(bot.BarCache):                             # хвилинок тримаємо більше: з них складаємо всі ТФ до M29
        def get(self, sym, tf):
            now, old = pd.Timestamp.now(tz="UTC"), self.data.get((sym, tf))
            if tf != "1m":                                 # старші ТФ докачуємо, лише коли закрилась нова свічка
                if old is not None and len(old) > 50 and now < old.index[-1] + pd.Timedelta(minutes=bot.TF_MIN[tf]):
                    return bot.closed_only(old.iloc[:-1], tf) if len(old) else old
                return super().get(sym, tf)
            if old is None or len(old) < 50:
                df = self.src.bars(sym, tf, now - pd.Timedelta(days=bot.FIRST_FETCH_DAYS[tf]))
            else:
                new = self.src.bars(sym, tf, old.index[-3])
                df = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
            self.data[(sym, tf)] = df = df.tail(9500)
            return bot.closed_only(df, tf)
    return Cache(src)


def prepare(bot, src):
    src = best_source(bot, src)
    for m in CHECK:
        if m not in bot.TF_MIN.values():
            bot.TF_MIN[f"{m}m"] = m
            bot.TF_LABEL[f"{m}m"] = name(m)
    bot.FIRST_FETCH_DAYS.update({"1m": 6.3, "5m": 14, "15m": 20, "30m": 25, "1H": 180})
    bot.WT_N1, bot.WT_N2 = 14, 28
    bot.SRC_FOR_LABEL = src
    return make_cache(bot, src)


def check(bot, src):
    """Перевірка без Telegram-повідомлень: дані, сетапи за добу, чи вільні кнопки."""
    import requests
    cache = prepare(bot, src)
    w = requests.get(f"https://api.telegram.org/bot{bot.need('TG_TOKEN')}/getWebhookInfo", timeout=30).json().get("result", {})
    print("webhook:", bool(w.get("url")), "у черзі:", w.get("pending_update_count"))
    for sym in bot.SYMBOLS:
        try:
            import time
            mt = cache.src.min_tf(sym) if hasattr(cache.src, "min_tf") else 1
            B = frames(cache, sym, mt)
            t0 = time.time()
            r = signals(B, sorted({m for m in ENTRY if m in B}))
            now = B[min(B)].index[-1]
            q = r[~r.sweep.astype(bool) & (r.now > now - pd.Timedelta(hours=24))]
            print(f"FCHK {sym} ТФ {len(B)} ({min(B)}..{max(B)}) остання {now} рахував {time.time() - t0:.1f}с "
                  f"валідних {(q.blk == 0).sum()} невалідних {(q.blk > 0).sum()}")
            for x in q[q.blk == 0].itertuples():
                print(f"   {x.now:%d.%m %H:%M} {name(x.f)} {'лонг' if x.sd > 0 else 'шорт'} {x.e:.5f} стоп {x.sl:.5f} база {name(x.base)} FVG {x.near:.1f}R")
        except Exception as e:
            print(f"FCHK {sym} помилка {type(e).__name__}: {str(e)[:200]}")


def loop(bot, src, deadline):
    import time
    import traceback
    from datetime import datetime
    cache = prepare(bot, src)
    cache.ok_at = pd.Timestamp.now(tz="UTC")
    st = bot.load_state()
    S = st.setdefault("fractal", {"trades": [], "sent": [], "n": 0})
    if not S.get("hello"):
        bot.send_text("🔁 <b>Замість WaveTrend + Supertrend тепер твоя стратегія: «Фрактал»</b>\n"
                      "Дно чи вершина на найстаршому ТФ → закриття за FVG → сигнал. Якщо проти M2, M4, M6, M7, M10, M20, M45, H3 чи H6, напишу про це.\n\n"
                      "Під кожним сигналом кнопки <b>✅ Беру</b> і <b>❌ Ні</b>. Чому саме так, пиши відповіддю на сигнал.\n"
                      "Далі веду угоду сам: біля FVG або після 1R переходжу на молодший ТФ і виходжу на сетапі проти.\n"
                      "Напиши <b>звіт</b>, щоб побачити рахунок. Реальних угод немає.")
        S["hello"] = 1
        bot.save_state(st)
    if S.get("hello") != 2:
        bot.send_text("🔧 <b>Що змінилось з 24.12</b>\n"
                      "• Точні ціни Dukascopy для всіх 9 активів: фейкових сигналів має стати набагато менше.\n"
                      "• Входи на кожній хвилині M1–M10 і вище. M1–M2 приходять без звуку, бо їх багато.\n"
                      "• Свіп замість закріпу більше не сигнал.\n"
                      "• Якщо дно лише на незвичному ТФ, чекаю закріпу саме на ньому.\n"
                      "Реальних угод немає.")
        S["hello"] = 2
        bot.save_state(st)
    print(f"fractal до {deadline:%H:%M}: {', '.join(bot.SYMBOLS)}", flush=True)
    while datetime.now(bot.LOCAL_TZ) < deadline:
        try:
            cycle(bot, cache, S)
        except Exception:
            traceback.print_exc()
        if pd.Timestamp.now(tz="UTC") - cache.ok_at > pd.Timedelta(minutes=30) and S.get("quiet") != f"{datetime.now(bot.LOCAL_TZ):%d.%m}":
            bot.send_text("⚠️ Джерело цін не відповідає вже 30 хвилин. Сигналів поки немає, чекаю.")
            S["quiet"] = f"{datetime.now(bot.LOCAL_TZ):%d.%m}"
        S["sent"] = S["sent"][-1500:]
        S["trades"] = S["trades"][-1500:]
        bot.save_state(st)
        now = time.time()
        poll(bot, S, now + max(1.0, 60 - now % 60 + 5))
        bot.save_state(st)
    print("Завершую.", flush=True)


def check(bot, src):                                       # розбір 24.12, не для main
    global TAIL
    TAIL = 4000
    cache = prepare(bot, src)
    J = [("EURUSD", "11:05", 5, 1), ("NAS100", "14:45", 15, -1), ("XAUUSD", "15:05", 5, 1), ("US500", "15:21", 3, -1), ("NZDUSD", "15:36", 3, -1), ("AUDUSD", "18:00", 30, -1)]
    for n, (sym, hm, f, sd) in enumerate(J, 1):
        try:
            B = frames(cache, sym, 1)
            r = signals(B, ENTRY)
            t = pd.Timestamp("2026-12-24 " + hm)
            q = r[(r.f == f) & (r.sd == sd) & ((r.now - t).abs() <= pd.Timedelta(minutes=3))]
            if not len(q):
                print("DBG", n, sym, "не знайдено", r[(r.now - t).abs() < pd.Timedelta(minutes=20)][["f", "now", "sd", "blk", "sweep"]].values.tolist())
                continue
            x = q.iloc[0]
            d = B[1]
            g = d[d.index >= x.now]
            R = abs(x.e - x.sl)
            up = (((g.h - x.e) if sd > 0 else (x.e - g.l)) / R).to_numpy()
            dn = (((g.l - x.e) if sd > 0 else (x.e - g.h)) / R).to_numpy()
            z = np.flatnonzero(dn <= -1)
            k = z[0] if len(z) else len(up) - 1
            p = int(up[:k + 1].argmax())
            print(f"DBG {n} {sym} {name(f)} {x.now:%H:%M} e={x.e:.5f} sl={x.sl:.5f} R={R / x.e * 1e4:.1f}bp base={name(x.base)} seen={ranges(x.seen)} wait={ranges(x.wait)} sweep={x.sweep} depth={x.depth:.2f} near={x.near:.2f}@{x.ztf} low={x.lowt} "
                  f"ПІК {up[:k + 1].max():.2f}R о {g.index[p]:%d %H:%M} найгірше до піка {dn[:p + 1].min():.2f} | {'стоп ' + str(g.index[z[0]])[8:16] if len(z) else 'без стопа до ' + str(d.index[-1])[8:16]} зараз {sd * (d.c.iloc[-1] - x.e) / R:.2f}")
            E, F, W = setup(B)
            print("DBG   WT*бік (мін останніх 3 | зараз):", " ".join(f"{name(m)}:{(sd * W[m][i - 2:i + 1]).min():.0f}|{sd * W[m][i]:.0f}" for m in (1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 120, 240) for i in [np.searchsorted(E[m], np.datetime64(x.now), side="right") - 1]))
            j, top, bt, t0, t1 = F[1][sd]
            w = (t0 <= np.datetime64(x.now)) & (t1 > np.datetime64(x.now)) & (top > sd * x.e) & (bt < sd * x.e + R)
            o = r[(r.sd == -sd) & (r.blk == 0) & (r.now >= pd.Timestamp(x.lowt)) & (r.now <= x.now + pd.Timedelta(hours=3))]
            print(f"DBG   FVG M1 проти в межах 1R: {w.sum()} | зустрічні: {[(name(a), str(b)[11:16], str(s)) for a, b, s in zip(o.f, o.now, o.sweep)][:14]}")
        except Exception as e:
            print("DBG", n, sym, type(e).__name__, str(e)[:200])
