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
    r_now = (price - e) * sg / risk
    pips = (price - e) * sg / 0.0001
    status = f"Ціна {F(price)} · {pips:+.1f} п. · {r_now:+.2f}R"

    if st.get("done"):
        return
    if st.get("be"):
        stop = e
    if "cmd_start" not in sent:
        once("cmd_start", f"👉 <b>Зараз: постав стоп {F(stop)}</b>\nДалі нічого не роби. Напишу лише тоді, коли треба натиснути. {status}")
        print(f"старт stop={stop} risk={risk} price={price} R={r_now:.2f}", flush=True)

    # 1) стоп: лише свічки після того, як цей рівень став чинним
    if st.get("stop_lvl") != stop:
        st["stop_lvl"], st["stop_from"] = stop, (since if "stop_lvl" not in st else now).isoformat()
    s2 = m1[m1.index >= pd.Timestamp(st["stop_from"])]
    if len(s2) and ((s2["high"].max() >= stop) if sg < 0 else (s2["low"].min() <= stop)):
        once("cmd_stop", f"🛑 <b>Ціна дійшла до стопа {F(stop)}</b>\nПеревір у брокера: якщо угода ще відкрита, закрий її. "
             "Супровід завершено.")
        st["done"] = True
        return

    # 2) вихід: зворотний сигнал на базовому ТФ або на один нижче
    for tf in ("4H", "1H"):
        df = cache.get(sym, tf)
        dur = pd.Timedelta(minutes=bot.TF_MIN[tf])
        if len(df) < 80:
            continue
        for i, s, _, _ in bot.wtst_signals(df):
            t = df.index[i] + dur
            if s == opp and t >= since and i >= len(df) - 3:
                once("cmd_close", f"❌ <b>ЗАКРИЙ УГОДУ ЗАРАЗ</b>\nРозворот на {bot.TF_LABEL[tf]}. {status}\nСупровід завершено.")
                st["done"] = True
                return

    # 3) беззбиток: від 1R, якщо FVG проти близько; від 1.5R у будь-якому разі
    if not st.get("be") and r_now >= 1:
        near = bot.fvg_against(cache, sym, side, price, "15m")[0] < 1.0
        if near or r_now >= 1.5:
            once("cmd_be", f"👉 <b>Перенеси стоп у беззбиток: {F(e)}</b>\n{status}")
            st["be"] = True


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
