#!/usr/bin/env python3
"""Супровід однієї ручної позиції (position.json): лише повідомлення в Telegram, угод не чіпає.
stop=null → стоп береться за екстремумом wtst-сигналу базового ТФ. risk_stop — стоп, від якого рахується 1R."""
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta

import pandas as pd

import bot

bot.WT_N1, bot.WT_N2 = bot.WTST_N1, bot.WTST_N2  # WT на графіку з тими ж налаштуваннями, що й у сигналі
RUN_MIN = int(bot.env("POS_RUN_MINUTES", "330"))
F = bot.fmt


def config():
    """Свіжий position.json з main, щоб зміна стопа чи закриття підхоплювались без перезапуску."""
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", "main"], check=True, timeout=60)
        return json.loads(subprocess.check_output(["git", "show", "FETCH_HEAD:position.json"], timeout=30))
    except Exception as e:
        print(f"position.json з main не прочитано ({e}), беру локальний")
        with open("position.json") as f:
            return json.load(f)


def market_open(now):
    ny = now.tz_convert("America/New_York")
    if (ny.month, ny.day) in ((12, 25), (1, 1)):
        return False
    return not (ny.weekday() == 5 or (ny.weekday() == 4 and ny.hour >= 17) or (ny.weekday() == 6 and ny.hour < 17))


def auto_stop(cache, p):
    """(екстремум, стоп, пояснення)"""
    sym, side, tf = p["sym"], p["side"], p["base_tf"]
    df = cache.get(sym, tf)
    now = pd.Timestamp.now(tz="UTC")
    for i, s, ext, _ in reversed(bot.wtst_signals(df)):
        t = df.index[i] + pd.Timedelta(minutes=bot.TF_MIN[tf])
        good = ext > p["entry"] if side == "SHORT" else ext < p["entry"]
        if s == side and good and now - t < pd.Timedelta(hours=48):
            return ext, bot.plan_stop(sym, side, p["entry"], ext)[0], \
                f"за екстремумом сигналу {bot.TF_LABEL[tf]} від {t.tz_convert(bot.LOCAL_TZ):%d.%m %H:%M}"
    h = cache.get(sym, "1H").tail(24)
    ext = float(h["high"].max() if side == "SHORT" else h["low"].min())
    return ext, bot.plan_stop(sym, side, p["entry"], ext)[0], "за екстремумом останніх 24 год"


def cycle(cache, p, st):
    sym, side, e = p["sym"], p["side"], p["entry"]
    sg = -1 if side == "SHORT" else 1
    opp = "LONG" if side == "SHORT" else "SHORT"
    since = pd.Timestamp(p["since"])
    now = pd.Timestamp.now(tz="UTC")
    head = f"📌 <b>{sym} {side} від {F(e)}</b>\n"
    sent = st.setdefault("sent", [])

    def once(key, text):
        if key in sent:
            return
        bot.send_text(head + text)
        sent.append(key)
        print("подія", key, flush=True)

    m1 = cache.get(sym, "1m")
    if m1.empty:
        raise RuntimeError("немає M1")
    age = (now - m1.index[-1]).total_seconds() / 60
    if age > 20:
        if not st.get("stale"):
            bot.send_text(head + f"⚠️ Дані Yahoo не оновлюються {age:.0f} хв. Зараз я ціну не бачу, стеж сам.")
            st["stale"] = True
        return
    if st.pop("stale", None):
        bot.send_text(head + "✅ Дані знову йдуть.")

    if not p.get("stop") and "auto" not in st:
        ext, stop, why = auto_stop(cache, p)
        st["auto"] = {"ext": ext, "stop": stop, "why": why}
    auto = st.get("auto", {})
    stop = p.get("stop") or auto["stop"]
    risk = abs(e - (p.get("risk_stop") or auto.get("stop") or stop))
    price = float(m1["close"].iloc[-1])
    seg = m1[m1.index >= since]
    adverse = float(seg["high"].max() if sg < 0 else seg["low"].min()) if len(seg) else price
    best = float(seg["low"].min() if sg < 0 else seg["high"].max()) if len(seg) else price
    # максимум від старту зберігаємо, бо M1 тримаємо лише ~2 дні
    st["best"] = best = (min if sg < 0 else max)(best, st.get("best", best))
    r_now, r_best = (price - e) * sg / risk, (best - e) * sg / risk
    lvl = lambda r: e + sg * r * risk  # noqa: E731
    fvg = lambda: bot.fvg_against(cache, sym, side, price, "15m")[1]  # noqa: E731
    pips = (price - e) * sg / 0.0001
    status = f"Ціна {F(price)} · {pips:+.1f} п. · {r_now:+.2f}R"

    if "start" not in sent:
        why = f"{auto['why']}, розрахунковий" if not p.get("stop") else "твій"
        cap = (head + f"Супровід увімкнено. {status}\n"
               f"🛑 Стоп {F(stop)} ({why}), 1R = {risk / 0.0001:.1f} п.\n"
               f"1R = {F(lvl(1))} · 1.5R = {F(lvl(1.5))}\n{fvg()}\n"
               "Напишу на 1R / 1.5R, біля стопа і на розвороті. Угоду закриваєш ти.\nДані: Yahoo (не ціна брокера)")
        d = cache.get(sym, p["base_tf"])
        bot.send_photo(bot.mtf_chart(d, p["base_tf"], side, auto.get("ext", stop), e, stop, None, [],
                                     f"{sym} {bot.TF_LABEL[p['base_tf']]}"), cap)
        sent.append("start")
        st["last_status"] = now.isoformat()
        print(f"старт stop={stop} ext={auto.get('ext')} risk={risk} price={price} R={r_now:.2f} "
              f"1R={lvl(1)} 1.5R={lvl(1.5)} adverse={adverse} best={best} {auto.get('why')} | {fvg()}", flush=True)

    # стоп: дивимось лише свічки після того, як цей рівень став чинним
    if st.get("stop_lvl") != stop:
        st["stop_lvl"], st["stop_from"] = stop, (since if "stop_lvl" not in st else now).isoformat()
    s2 = m1[m1.index >= pd.Timestamp(st["stop_from"])]
    if len(s2) and ((s2["high"].max() >= stop) if sg < 0 else (s2["low"].min() <= stop)):
        once(f"stop{stop}", f"🛑 Ціна дійшла до стопа {F(stop)}. {status}\n"
             "Перевір позицію в брокера. Напиши Claude, закрита вона чи ще відкрита з іншим стопом.")
    elif abs(price - e) > 0 and (price - e) * sg < 0 and abs(price - e) >= 0.75 * abs(stop - e) and (stop - e) * sg < 0:
        once(f"near{stop}", f"⚠️ Пройдено 75% шляху до стопа {F(stop)}. {status}")

    for r in (3, 2, 1.5, 1):
        if r_best >= r:
            be = "\nЗа твоїм правилом: якщо FVG проти близько, стоп у беззбиток." if r <= 1.5 else ""
            if f"r{r}" not in sent:
                once(f"r{r}", f"🎯 Ціна торкнулась {r}R ({F(lvl(r))}). {status}\n{fvg()}{be}")
                sent += [f"r{x}" for x in (1, 1.5, 2, 3) if x < r and f"r{x}" not in sent]
            break

    base = bot.TF_MIN[p["base_tf"]]
    for tf in ("15m", "30m", "1H", "4H"):
        df = cache.get(sym, tf)
        dur = pd.Timedelta(minutes=bot.TF_MIN[tf])
        if len(df) < 80:
            continue
        for i, s, _, _ in bot.wtst_signals(df):
            t = df.index[i] + dur
            if s != opp or t < since or i < len(df) - 3:
                continue
            strong = bot.TF_MIN[tf] >= base / 4
            txt = "🔄 <b>Зворотний сигнал" if strong else "👀 <b>Ранній розворот"
            tail = "Це рівень виходу за твоїми правилами (базовий ТФ або на один нижче)." if strong else \
                "Молодший ТФ, лише попередження."
            once(f"rev{tf}{int(t.timestamp())}", f"{txt} {bot.TF_LABEL[tf]}</b>, {t.tz_convert(bot.LOCAL_TZ):%H:%M}: "
                 f"WT був у зоні, Supertrend розвернувся проти позиції.\n{status}\n{tail}")
        if tf in ("1H", "4H"):
            wt = float(bot.wt_line(df, bot.WTST_N1, bot.WTST_N2).iloc[-1])
            if df.index[-1] + dur > since and ((wt <= bot.WT_OS) if sg < 0 else (wt >= bot.WT_OB)):
                once(f"zone{tf}", f"🌊 WT {bot.TF_LABEL[tf]} зайшов у {'дно' if sg < 0 else 'вершину'} ({wt:.0f}). "
                     f"Розворот ще не підтверджено.\n{status}")

    # короткий статус після закриття H4, вдень
    local = now.tz_convert(bot.LOCAL_TZ)
    h4 = now.floor("4h")
    if 8 <= local.hour < 23 and pd.Timestamp(st["last_status"]) < h4 and now - h4 > pd.Timedelta(minutes=2):
        bot.send_text(head + f"⏱ {status}\nНайкраще було {r_best:+.2f}R · стоп {F(stop)}\n{fvg()}")
        st["last_status"] = now.isoformat()


def main():
    p = config()
    if not p.get("active"):
        print("Активної позиції немає.")
        return
    cache, state, fails = bot.BarCache(bot.YahooSource()), bot.load_state(), 0
    end = datetime.now() + timedelta(minutes=RUN_MIN)
    while datetime.now() < end:
        p = config()
        if not p.get("active"):
            print("Позицію закрито, супровід завершено.")
            return
        st = state.setdefault(p["id"], {})
        if market_open(pd.Timestamp.now(tz="UTC")):
            try:
                cycle(cache, p, st)
                fails = 0
            except Exception as e:
                traceback.print_exc()
                fails += 1
                if fails == 10:
                    bot.send_text(f"⚠️ Супровід {p['sym']}: 10 помилок поспіль ({type(e).__name__}). Стеж за позицією сам.")
        bot.save_state(state)
        if "once" in sys.argv:
            return
        time.sleep(max(1.0, 60 - time.time() % 60 + 8))


if __name__ == "__main__":
    main()
