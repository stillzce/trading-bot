#!/usr/bin/env python3
"""
Telegram-бот: денний контекст (PDH/PDL close vs sweep) + сигнали WaveTrend
на екстремумах (дно / вершина) у напрямку контексту, таймфрейми 1m … 1D.
Дані — TradeLocker API (окремий акаунт, НЕ проп).

Режими:
  python bot.py loop      — основний: працює в робочі години (08:00–23:00 Київ), щохвилини перевіряє сигнали
  python bot.py morning   — надіслати ранковий контекст зараз
  python bot.py once      — один прохід перевірки сигналів (для тесту)
  python bot.py symbols   — надіслати в Telegram список назв інструментів у брокера
  python bot.py test      — тестове повідомлення

Налаштування — змінні середовища (див. README.md).
"""
import io
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================ налаштування

def env(name, default=None):
    v = os.environ.get(name)
    return default if v is None or str(v).strip() == "" else str(v).strip()


def need(name):
    v = env(name)
    if not v:
        sys.exit(f"Не задано змінну {name} (GitHub → Settings → Secrets and variables → Actions)")
    return v


def split(v):
    return [s.strip() for s in v.split(",") if s.strip()]


# Демо-торгівля на OKX (окремий запуск okx-demo.yml): дані лише з OKX, угоди на демо-рахунку, працює 24/7
OKX_DEMO = env("OKX_DEMO", "0") == "1"
ALWAYS_ON = env("ALWAYS_ON", "1" if OKX_DEMO else "0") == "1"
DEMO_TAG = "🧪 <b>ДЕМО OKX</b>\n" if OKX_DEMO else ""
TRADER = None  # OkxDemoTrader, створюється в main()
# Добір: новий сигнал у той самий бік відкриває ще одну окрему угоду (свій стоп, своя ½, свій вихід), до MAX_SAME на актив/бік
ALLOW_ADD = env("ALLOW_ADD", "1" if OKX_DEMO else "0") == "1"
# Вхід у бік контексту: "wt" — на виході WT із зони; "fvg" — лише на закріпі тіла за FVG після дна/вершини WT
CTX_ENTRY = env("CTX_ENTRY", "fvg" if OKX_DEMO else "wt")
# Модель сигналів: "mtf" — мультитаймфреймова (дно на будь-якому ТФ → закріп за FVG від ТФ тригера вгору →
# вихід на реверсі з базою ≥ бази входу); "classic" — по одному ТФ, як раніше
MODEL = env("MODEL", "v2" if OKX_DEMO else "fractal")  # FX-бот з 23.12: fractal (fractal.py); до того wtst
MTF_MIN_BASE = env("MTF_MIN_BASE", "3m")   # дно має підтвердитись щонайменше на цьому ТФ
MTF_RELAX_TF = env("MTF_RELAX_TF", "15m")  # …або закріп за FVG щонайменше цього ТФ (тоді досить дна на M1)
MTF_FRESH = env("MTF_FRESH", "1") == "1"   # новий екстремум — новий сетап (для входів)
MTF_EXIT_ENG = {}  # sym -> рушій для реверсних виходів (правила як були: екстремум за сетап, дно ≥ M3)
MAX_SAME = int(env("MAX_SAME", "3"))
SYMBOLS = split(env("OKX_SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT") if OKX_DEMO else
                env("WTST_SYMBOLS", "EURUSD,GBPUSD,XAUUSD,US500,NAS100,AUDUSD,NZDUSD,GER40,USDCAD") if MODEL in ("wtst", "fractal") else
                env("SYMBOLS", "US500,NAS100,GER40,EURUSD,GBPUSD,AUDUSD,NZDUSD,XAUUSD"))
# wtst (запит Богдана 14.12): WT (його налаштування 14/28) зайшов у зону ±60 → на тому ж ТФ Supertrend розвернувся
# у бік виходу із зони → сигнал. Один сигнал на один захід у зону. Стоп — за екстремумом від заходу в зону.
WTST_TFS = split(env("WTST_TFS", "1m,3m,5m,15m,30m,1H,4H"))
WTST_N1 = int(env("WTST_CHANNEL", "14"))
WTST_N2 = int(env("WTST_AVERAGE", "28"))
WTST_ST_LEN = int(env("WTST_ST_LEN", "10"))
WTST_ST_MULT = float(env("WTST_ST_MULT", "3"))
SIGNAL_TFS = split(env("SIGNAL_TFS_V2", "1m,2m,3m,5m,15m,30m,1H,2H,4H,1D"))
WT_N1 = int(env("WT_CHANNEL", "10"))
WT_N2 = int(env("WT_AVERAGE", "21"))
WT_OB = float(env("WT_OB", "60"))
WT_OS = float(env("WT_OS", "-60"))
WT_SIGNAL = env("WT_SIGNAL", "exit")  # exit — вихід лінії WT із зони (як у скрипті); cross — перетин WT1/WT2 у зоні
LOCAL_TZ = ZoneInfo(env("LOCAL_TZ", "Europe/Kyiv"))
WORK_START = env("WORK_START", "08:00")
WORK_END = env("WORK_END", "23:00")
RUN_MINUTES = int(env("RUN_MINUTES", "310"))      # скільки максимум живе один запуск (ліміт GitHub — 6 год)
SESSION_TZ = ZoneInfo(env("SESSION_TZ", "America/New_York"))
SESSION_CLOSE_HOUR = int(env("SESSION_CLOSE_HOUR", "17"))  # денна свічка закривається о 17:00 NY
CONTEXT_MAX_BACK = int(env("CONTEXT_MAX_BACK", "5"))
REVERSAL_ALERTS = env("REVERSAL_ALERTS_V2", "0") == "1"   # ⚡ «свіп + повернення» — вимкнено: на історії PF 0.6–0.7
COUNTER_FVG = env("COUNTER_FVG", "1") == "1"   # 🔄 проти контексту: закріп за FVG + чистий шлях ≥ COUNTER_CLEAR_ATR
COUNTER_CLEAR_ATR = float(env("COUNTER_CLEAR_ATR", "1.5"))
DRY_RUN = env("DRY_RUN", "0") == "1"
STATE_FILE = Path(env("STATE_FILE", "state/state.json"))

TF_MIN = {"1m": 1, "2m": 2, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "45m": 45, "1H": 60, "2H": 120,
          "3H": 180, "4H": 240, "6H": 360, "8H": 480, "12H": 720, "1D": 1440}
TF_LABEL = {"1m": "M1", "2m": "M2", "3m": "M3", "5m": "M5", "10m": "M10", "15m": "M15", "30m": "M30", "45m": "M45",
            "1H": "H1", "2H": "H2", "3H": "H3", "4H": "H4", "6H": "H6", "8H": "H8", "12H": "H12", "1D": "D1"}
DERIVED = {"2m": ("1m", 2), "3m": ("1m", 3), "10m": ("5m", 10), "45m": ("15m", 45), "2H": ("1H", 120),
           "3H": ("1H", 180), "6H": ("1H", 360), "8H": ("1H", 480), "12H": ("1H", 720)}  # з молодшого ТФ
# Позначка за ТФ — з великого бектесту (19.11.2026, 12.6 тис. входів, до 17 міс.)
TF_GRADE = {"30m": "🅰️", "1H": "🅰️", "2H": "🅰️", "1m": "🅱️", "2m": "🅱️", "3m": "🅱️", "4H": "🅱️", "1D": "🅱️",
            "5m": "⚠️", "15m": "⚠️"}
TF_GRADE_TEXT = {"🅰️": "Ядро (M30/H1/H2): історично PF ≈ 1.5–1.7",
                 "🅱️": "Додатковий ТФ: історично слабкий плюс, PF ≈ 1.1–1.3",
                 "⚠️": "M5/M15: історично в мінусі — обережно"}
FIRST_FETCH_DAYS = {"1m": 2, "5m": 4, "15m": 8, "30m": 12, "1H": 60, "4H": 70}
HISTORY_H1_DAYS = 300   # для денних свічок і WT на D
BIAS_ICON = {"BULL": "🟢", "BEAR": "🔴", "NEUTRAL": "⚪"}
DAYS_UA = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"]

for tf in SIGNAL_TFS:
    if tf not in TF_MIN:
        sys.exit(f"Невідомий таймфрейм у SIGNAL_TFS: {tf}. Можна: {', '.join(TF_MIN)}")


# ============================================================================ дані

EMPTY = pd.DataFrame(columns=["open", "high", "low", "close"], dtype=float)


def parse_bars(j):
    if j.get("s") == "no_data":
        return EMPTY.copy()
    d = j.get("d", j)
    if isinstance(d, dict) and "barDetails" in d:
        df = pd.DataFrame(d["barDetails"])
    elif isinstance(d, dict) and "t" in d:
        df = pd.DataFrame({k: d[k] for k in ("t", "o", "h", "l", "c") if k in d})
    elif isinstance(d, list):
        df = pd.DataFrame(d)
    else:
        raise ValueError(f"Невідомий формат відповіді TradeLocker: {str(j)[:300]}")
    if df.empty:
        return EMPTY.copy()
    df = df[["t", "o", "h", "l", "c"]].copy()
    df["t"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    df = df.set_index("t").sort_index().astype(float)
    df.columns = ["open", "high", "low", "close"]
    return df[~df.index.duplicated(keep="last")]


class TradeLocker:
    def __init__(self):
        kind = env("TL_ENV", "demo").lower()
        first = "live" if kind == "live" else "demo"
        self.s = requests.Session()
        # деякі брокери тримають демо-рахунки на live.tradelocker.com — пробуємо обидва середовища
        for e in (first, "demo" if first == "live" else "live"):
            self.base = f"https://{e}.tradelocker.com/backend-api"
            if self._login(fatal=False):
                print(f"TradeLocker: вхід через {e}.tradelocker.com")
                break
        else:
            raise RuntimeError("TradeLocker: не вдалось увійти ні в demo, ні в live — перевір TL_EMAIL, TL_PASSWORD, TL_SERVER")
        accounts = self._get("/auth/jwt/all-accounts")["accounts"]
        want = env("TL_ACC_NUM")
        acc = next((a for a in accounts if want and str(a.get("accNum")) == want), accounts[0])
        self.acc_id = acc["id"]
        self.s.headers["accNum"] = str(acc["accNum"])
        self._instruments = None
        self._ids = {}

    def _login(self, fatal=True):
        r = requests.post(
            self.base + "/auth/jwt/token",
            json={"email": need("TL_EMAIL"), "password": need("TL_PASSWORD"), "server": need("TL_SERVER")},
            timeout=30,
        )
        if not r.ok or "accessToken" not in r.text:
            msg = f"TradeLocker {self.base}: не вдалось увійти ({r.status_code}): {r.text[:300]}"
            if fatal:
                raise RuntimeError(msg)
            print(msg)
            return False
        self.s.headers["Authorization"] = f"Bearer {r.json()['accessToken']}"
        return True

    def _get(self, path, **params):
        for attempt in range(4):
            r = self.s.get(self.base + path, params=params, timeout=30)
            if r.status_code == 401 and attempt == 0:   # токен прострочився
                self._login()
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 + attempt * 3)
                continue
            if not r.ok:
                raise RuntimeError(f"TradeLocker {path}: {r.status_code} {r.text[:300]}")
            return r.json()
        raise RuntimeError(f"TradeLocker {path}: не відповідає (останній код {r.status_code})")

    def instruments(self):
        if self._instruments is None:
            j = self._get(f"/trade/accounts/{self.acc_id}/instruments")
            self._instruments = j.get("d", j).get("instruments", [])
        return self._instruments

    def names(self):
        return sorted({i.get("name", "") for i in self.instruments()})

    def label(self, symbol):
        return f"TradeLocker {env('TL_SERVER', '')}".strip()

    def _resolve(self, symbol):
        if symbol in self._ids:
            return self._ids[symbol]
        ins, s = self.instruments(), symbol.upper()
        hit = next((i for i in ins if i.get("name", "").upper() == s), None) or \
            next((i for i in ins if i.get("name", "").upper().startswith(s)), None)
        if not hit:
            raise KeyError(f"інструмент «{symbol}» не знайдено — запусти режим symbols і перевір назву")
        routes = hit.get("routes", [])
        route = next((r for r in routes if r.get("type") == "INFO"), routes[0] if routes else None)
        self._ids[symbol] = (hit["tradableInstrumentId"], route["id"])
        return self._ids[symbol]

    def bars(self, symbol, resolution, frm, to=None):
        ins_id, route_id = self._resolve(symbol)
        to = to or pd.Timestamp.now(tz="UTC")
        time.sleep(0.25)  # м'яко до лімітів API
        j = self._get("/trade/history", routeId=route_id, tradableInstrumentId=ins_id, resolution=resolution,
                      **{"from": int(frm.timestamp() * 1000), "to": int(to.timestamp() * 1000)})
        return parse_bars(j)


class MockSource:
    """Фейкові дані (випадкове блукання) для локальної перевірки (DATA_SOURCE=mock)."""

    _m1 = {}

    def names(self):
        return SYMBOLS

    def _minutes(self, symbol):
        if symbol not in self._m1:
            idx = pd.date_range(pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(days=HISTORY_H1_DAYS + 5),
                                pd.Timestamp.now(tz="UTC").floor("min"), freq="1min")
            idx = idx[idx.dayofweek < 5]
            rng = np.random.default_rng(sum(map(ord, symbol)))
            base = 20000.0 if "NAS" in symbol else 1.1 if "USD" in symbol else 6000.0
            c = base * np.exp(np.cumsum(rng.normal(0, 0.0004, len(idx))))
            self._m1[symbol] = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "close": c}, index=idx)
        return self._m1[symbol]

    def bars(self, symbol, resolution, frm, to=None):
        m = self._minutes(symbol)
        m = m[(m.index >= frm) & (m.index <= (to or pd.Timestamp.now(tz="UTC")))]
        g = m.resample(f"{TF_MIN[resolution]}min", origin="epoch")
        df = pd.DataFrame({"open": g["open"].first(), "high": g["close"].max(), "low": g["close"].min(),
                           "close": g["close"].last()}).dropna()
        df["high"] = df[["high", "open"]].max(axis=1)
        df["low"] = df[["low", "open"]].min(axis=1)
        return df


class OandaSource:
    """OANDA v20 API (демо/practice): CFD-котирування без затримки. Потрібен OANDA_TOKEN."""

    note = "OANDA"
    INSTR = {"US500": "SPX500_USD", "SPX500": "SPX500_USD", "NAS100": "NAS100_USD", "GER40": "DE30_EUR",
             "DE40": "DE30_EUR", "EURUSD": "EUR_USD", "GBPUSD": "GBP_USD", "AUDUSD": "AUD_USD", "NZDUSD": "NZD_USD", "XAUUSD": "XAU_USD", "US30": "US30_USD", "USDCAD": "USD_CAD"}
    GRAN = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30", "1H": "H1", "4H": "H4"}

    def __init__(self):
        live = env("OANDA_ENV", "practice").lower() == "live"
        self.base = f"https://api-{'fxtrade' if live else 'fxpractice'}.oanda.com/v3"
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {need('OANDA_TOKEN')}"
        r = self.s.get(self.base + "/accounts", timeout=30)
        if not r.ok:
            raise RuntimeError(f"OANDA: токен не підійшов ({r.status_code}): {r.text[:200]}")

    def instrument(self, symbol):
        s = symbol.upper().split(".")[0]
        return self.INSTR.get(s, symbol)

    def label(self, symbol):
        return f"OANDA {self.instrument(symbol)}"

    def names(self):
        return [f"{s} → {self.instrument(s)}" for s in SYMBOLS]

    def bars(self, symbol, resolution, frm, to=None):
        inst, gran = self.instrument(symbol), self.GRAN[resolution]
        step = pd.Timedelta(minutes=TF_MIN[resolution])
        now = pd.Timestamp.now(tz="UTC")
        rows, cur = [], frm
        for _ in range(20):  # до 20 сторінок по 5000 свічок
            r = None
            for attempt in range(3):
                r = self.s.get(f"{self.base}/instruments/{inst}/candles", timeout=30, params={
                    "granularity": gran, "price": "M", "from": cur.strftime("%Y-%m-%dT%H:%M:%SZ"), "count": 5000})
                if r.ok:
                    break
                time.sleep(2 + attempt * 3)
            if not r.ok:
                raise RuntimeError(f"OANDA {inst} {gran}: {r.status_code} {r.text[:200]}")
            candles = r.json().get("candles", [])
            for c in candles:
                m = c["mid"]
                rows.append((pd.Timestamp(c["time"]).tz_convert("UTC"), float(m["o"]), float(m["h"]),
                             float(m["l"]), float(m["c"])))
            if len(candles) < 5000 or not rows or rows[-1][0] + step >= now:
                break
            cur = rows[-1][0] + step
        if not rows:
            return EMPTY.copy()
        df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"]).set_index("t").sort_index()
        return df[~df.index.duplicated(keep="last")]


class OkxSource:
    """OKX public API (без ключів), реальний час, 24/7.
    US500 → перп на індекс S&P 500; NAS100 → перп на ETF QQQ (ціна ~в 40 разів менша, рух той самий);
    золото → XAU-USDT-SWAP. SPX-USDT-SWAP НЕ беремо: це мем-коїн SPX6900, а не індекс."""

    BASE = "https://www.okx.com/api/v5"
    CANDIDATES = {"XAUUSD": ["XAU-USDT-SWAP", "XAUT-USDT-SWAP", "XAUT-USDT"],
                  "US500": ["SPY-USDT-SWAP"], "SPX500": ["SPY-USDT-SWAP"],  # US500-USDT-SWAP неліквідний
                  "NAS100": ["QQQ-USDT-SWAP"], "NDX100": ["QQQ-USDT-SWAP"],
                  "BTCUSDT": ["BTC-USDT-SWAP"], "ETHUSDT": ["ETH-USDT-SWAP"], "SOLUSDT": ["SOL-USDT-SWAP"]}
    note = "OKX"
    BAR = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1H": "1H", "4H": "4H"}

    def __init__(self):
        self.s = requests.Session()
        self.ids = {}
        live = set()
        for kind in ("SWAP", "SPOT"):
            r = self.s.get(f"{self.BASE}/public/instruments", params={"instType": kind}, timeout=30)
            r.raise_for_status()
            live |= {i["instId"] for i in r.json().get("data", [])}
        for sym, cands in self.CANDIDATES.items():
            hit = next((c for c in cands if c in live), None)
            if hit:
                self.ids[sym] = hit
        # для довідки: чи є на OKX інструменти на індекси
        self.extra = sorted(i for i in live if any(k in i for k in ("SPY", "QQQ", "SPX", "NAS", "NDX", "US500")))

    def has(self, symbol):
        return symbol.upper() in self.ids or "-USDT" in symbol.upper()

    def min_tf(self, symbol):
        return 1

    def names(self):
        return [f"{s} → {self.label(s)}" if self.has(s) else f"{s} → немає на OKX" for s in SYMBOLS]

    def label(self, symbol):
        inst = self.ids.get(symbol.upper(), symbol.upper())
        etf = "QQQ" if inst.startswith("QQQ") else "SPY" if inst.startswith("SPY") else ""
        return f"OKX {inst}" + (f" (ETF {etf}, інший масштаб ціни)" if etf else "")

    def bars(self, symbol, resolution, frm, to=None):
        inst, bar = self.ids.get(symbol.upper(), symbol.upper()), self.BAR[resolution]
        frm_ms = int(frm.timestamp() * 1000)
        rows, after = [], None
        for _ in range(int(os.environ.get("OKX_MAX_PAGES", "400"))):  # пагінація назад у часі по 100 свічок
            params = {"instId": inst, "bar": bar, "limit": 100}
            if after:
                params["after"] = after
            r = self.s.get(f"{self.BASE}/market/history-candles", params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2)
                continue
            r.raise_for_status()
            data = r.json().get("data", [])
            if not data:
                break
            rows += data
            oldest = int(data[-1][0])
            if oldest <= frm_ms or len(data) < 100:
                break
            after = oldest
            time.sleep(0.12)
        if not rows:
            return EMPTY.copy()
        df = pd.DataFrame([(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]),
                            float(x[7]) if len(x) > 7 and x[7] not in ("", None) else float(x[5] or 0))
                           for x in rows],
                          columns=["t", "open", "high", "low", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"], unit="ms", utc=True)
        df = df.set_index("t").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df[df.index >= frm]


class MixedSource:
    """Поки немає брокера: що є на OKX — з OKX (реальний час), решта (форекс, GER40) — з Yahoo."""

    def __init__(self):
        self.yahoo = YahooSource()
        try:
            self.okx = OkxSource()
        except Exception as e:
            print(f"OKX недоступний: {e}")
            self.okx = None
        on_okx = ", ".join(sorted(self.okx.ids)) if self.okx and self.okx.ids else ""
        self.note = f"OKX ({on_okx}) + Yahoo (решта)" if on_okx else "Yahoo"

    def pick(self, symbol):
        return self.okx if self.okx and self.okx.has(symbol) else self.yahoo

    def label(self, symbol):
        return self.pick(symbol).label(symbol)

    def min_tf(self, symbol):
        src = self.pick(symbol)
        return src.min_tf(symbol) if hasattr(src, "min_tf") else 1

    def bars(self, symbol, resolution, frm, to=None):
        return self.pick(symbol).bars(symbol, resolution, frm, to)

    def names(self):
        out = [f"{s} → {self.label(s)}" + ("" if self.min_tf(s) == 1 else ", сигнали від M15")
               for s in SYMBOLS]
        if self.okx is not None:
            out.append("OKX індекси: " + (", ".join(self.okx.extra) if self.okx.extra else "немає"))
        return out


class YahooSource:
    """Запасне джерело: Yahoo Finance (ф'ючерси/індекси/форекс), без акаунтів. Ф'ючерси CME там із затримкою ~10 хв."""

    note = "Yahoo (запасне джерело)"
    TICKERS = {"US500": "ES=F", "SPX500": "ES=F", "NAS100": "NQ=F", "NDX100": "NQ=F", "GER40": "^GDAXI",
               "DE40": "^GDAXI", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "AUDUSD": "AUDUSD=X", "NZDUSD": "NZDUSD=X", "XAUUSD": "GC=F", "US30": "YM=F",
               "USDCAD": "USDCAD=X"}
    INTERVAL = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1H": "60m", "4H": "60m"}
    MAX_DAYS = {"1m": 6.5, "5m": 58, "15m": 58, "30m": 58, "1H": 720, "4H": 720}

    def __init__(self):
        import yfinance  # noqa: F401  (перевірка, що встановлено)

    def ticker(self, symbol):
        s = symbol.upper().split(".")[0]
        return self.TICKERS.get(s, symbol)

    def label(self, symbol):
        return f"Yahoo {self.ticker(symbol)}" + ("" if self.ticker(symbol).endswith("=X") else " (затримка)")

    def min_tf(self, symbol):
        """Ф'ючерси/індекси на Yahoo із затримкою 10–30 хв — M1/M5 для них марні, лише від M15."""
        return 1 if self.ticker(symbol).endswith("=X") else 15

    def names(self):
        return [f"{s} → {self.ticker(s)}" for s in SYMBOLS]

    def bars(self, symbol, resolution, frm, to=None):
        import yfinance as yf
        now = pd.Timestamp.now(tz="UTC")
        to = to or now
        frm = max(frm, now - pd.Timedelta(days=self.MAX_DAYS[resolution]))
        for attempt in range(3):
            try:
                raw = yf.Ticker(self.ticker(symbol)).history(
                    start=frm.to_pydatetime(), end=(to + pd.Timedelta(minutes=5)).to_pydatetime(),
                    interval=self.INTERVAL[resolution], prepost=True, auto_adjust=False)
                break
            except Exception as e:
                print(f"Yahoo {symbol} {resolution}: {e}")
                time.sleep(3 + attempt * 5)
        else:
            raise RuntimeError(f"Yahoo не віддав дані для {symbol}")
        if raw is None or raw.empty:
            return EMPTY.copy()
        df = raw[["Open", "High", "Low", "Close"]].astype(float)
        df.columns = ["open", "high", "low", "close"]
        df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
        df = df[~df.index.duplicated(keep="last")].dropna()
        if resolution == "4H":
            g = df.resample("4h", origin="epoch")
            df = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                               "low": g["low"].min(), "close": g["close"].last()}).dropna()
        return df


def make_source():
    """Пріоритет: TradeLocker → OANDA → Yahoo. Хто перший пустив — з того й беремо дані."""
    if env("DATA_SOURCE") == "mock":
        return MockSource()
    if OKX_DEMO:  # торгуємо на OKX — і дані беремо звідти ж, щоб входи/стопи збігались з біржею
        return OkxSource()
    if env("DATA_SOURCE") != "yahoo":
        if env("TL_PASSWORD"):
            try:
                tl = TradeLocker()
                tl.note = "TradeLocker"
                return tl
            except Exception as e:
                print(f"{e}")
        if env("OANDA_TOKEN"):
            try:
                return OandaSource()
            except Exception as e:
                print(f"{e}")
    print("→ дані з Yahoo/OKX")
    return MixedSource()


def closed_only(df, tf):
    if df.empty:
        return df
    return df[df.index + pd.Timedelta(minutes=TF_MIN[tf]) <= pd.Timestamp.now(tz="UTC")]


class BarCache:
    """Тримає історію в пам'яті й докачує лише свіжі свічки — менше навантаження на API."""

    def __init__(self, src):
        self.src, self.data = src, {}

    def get(self, sym, tf):
        if tf in DERIVED:
            base, mins = DERIVED[tf]
            b = self.get(sym, base)
            if b.empty:
                return b
            r = b.resample(f"{mins}min", label="left", closed="left").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            last_close = b.index[-1] + pd.Timedelta(minutes=TF_MIN[base])
            return r[r.index + pd.Timedelta(minutes=mins) <= last_close]
        key = (sym, tf)
        now = pd.Timestamp.now(tz="UTC")
        old = self.data.get(key)
        if old is None or len(old) < 50:
            df = self.src.bars(sym, tf, now - pd.Timedelta(days=FIRST_FETCH_DAYS[tf]))
        else:
            new = self.src.bars(sym, tf, old.index[-3])
            df = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
        df = df.tail(2000)
        self.data[key] = df
        return closed_only(df, tf)


# ============================================================================ індикатори та контекст

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def wavetrend(df):
    ap = (df["high"] + df["low"] + df["close"]) / 3
    esa = ema(ap, WT_N1)
    d = ema((ap - esa).abs(), WT_N1)
    ci = (ap - esa) / (0.015 * d.replace(0, np.nan))
    wt1 = ema(ci.fillna(0), WT_N2)
    return wt1, wt1.rolling(4).mean()


def is_crypto(sym):
    return sym.upper().endswith("USDT") or "-USDT" in sym.upper()


CRYPTO_ONLY = bool(SYMBOLS) and all(is_crypto(s) for s in SYMBOLS)


def daily_sessions(h1, crypto=False):
    """Денні свічки з H1, закриття о 17:00 NY. Індекс — час відкриття сесії (UTC). Лише завершені.
    crypto=True: доба 00:00–24:00 UTC (02:00 Київ взимку), як на OKX, і з вихідними — крипта торгується 7 днів."""
    if h1.empty:
        return h1
    if crypto:
        key = h1.index.tz_convert("UTC").floor("D")
        days = h1.groupby(key).agg(open=("open", "first"), high=("high", "max"),
                                   low=("low", "min"), close=("close", "last"))
        days.index = pd.DatetimeIndex(days.index).tz_convert("UTC") if days.index.tz else \
            pd.DatetimeIndex(days.index).tz_localize("UTC")
        return closed_only(days, "1D")
    shift = pd.Timedelta(hours=24 - SESSION_CLOSE_HOUR)
    key = (h1.index.tz_convert(SESSION_TZ) + shift).date
    days = h1.groupby(key).agg(open=("open", "first"), high=("high", "max"),
                               low=("low", "min"), close=("close", "last"))
    days = days[[d.weekday() < 5 for d in days.index]]  # без вихідних «обрізків»
    start = [pd.Timestamp(datetime.combine(d, datetime.min.time()), tz=SESSION_TZ) - shift for d in days.index]
    days.index = pd.DatetimeIndex(start).tz_convert("UTC")
    return closed_only(days, "1D")


def bias_of(y, p):
    """Контекст з однієї денної свічки y відносно попередньої p."""
    took_high, took_low = y.high > p.high, y.low < p.low
    if y.close > p.high:
        return "BULL", "закрилась вище PDH"
    if y.close < p.low:
        return "BEAR", "закрилась нижче PDL"
    if took_high and took_low:
        return "NEUTRAL", "outside-день, закрилась всередині"
    if took_high:
        return "BEAR", "зняла PDH і повернулась"
    if took_low:
        return "BULL", "зняла PDL і повернулась"
    return "NEUTRAL", "inside-день"


def day_name(ts, crypto=None):
    if crypto if crypto is not None else CRYPTO_ONLY:
        d = ts.tz_convert("UTC").date()
        return f"{DAYS_UA[d.weekday()]} {d:%d.%m}"
    d = (ts.tz_convert(SESSION_TZ) + pd.Timedelta(hours=24 - SESSION_CLOSE_HOUR)).date()
    return f"{DAYS_UA[d.weekday()]} {d:%d.%m}"


def context(cache, sym):
    """Контекст на сьогодні; якщо вчорашня свічка нейтральна — беремо з попереднього дня."""
    now = pd.Timestamp.now(tz="UTC")
    h1 = cache.src.bars(sym, "1H", now - pd.Timedelta(days=HISTORY_H1_DAYS))
    days = daily_sessions(h1, crypto=is_crypto(sym))
    if len(days) < 3:
        raise RuntimeError("замало історії для денного контексту")
    y = days.iloc[-1]
    first_bias, first_why = bias_of(y, days.iloc[-2])
    bias, why, from_day = first_bias, first_why, None
    if first_bias == "NEUTRAL":
        for k in range(2, min(CONTEXT_MAX_BACK + 1, len(days) - 1) + 1):
            b, w = bias_of(days.iloc[-k], days.iloc[-k - 1])
            if b != "NEUTRAL":
                bias, why, from_day = b, w, day_name(days.index[-k], is_crypto(sym))
                break
    note = f"вчора {first_why} → контекст зі свічки {from_day}: {why}" if from_day else why
    src = cache.src.label(sym) if hasattr(cache.src, "label") else ""
    return dict(bias=bias, note=note, pdh=y.high, pdl=y.low, days=days, src=src)


def wt_extreme_cross(wt1, wt2, i):
    """Сигнал WaveTrend.
    WT_SIGNAL=exit (за замовчуванням, як у скрипті Богдана «WaveTrend BK»):
        LONG  — лінія WT виходить з дна: перетинає −60 знизу вгору (ta.crossover(tci, limitos));
        SHORT — лінія WT виходить з вершини: перетинає +60 згори вниз (ta.crossunder(tci, limitob)).
    WT_SIGNAL=cross: перетин WT1/WT2 всередині зони (старий варіант)."""
    a1, a2, b1, b2 = wt1.iloc[i - 1], wt2.iloc[i - 1], wt1.iloc[i], wt2.iloc[i]
    if WT_SIGNAL == "cross":
        if np.isnan([a1, a2, b1, b2]).any():
            return None
        if a1 <= a2 and b1 > b2 and b2 <= WT_OS:
            return "LONG"
        if a1 >= a2 and b1 < b2 and b2 >= WT_OB:
            return "SHORT"
        return None
    if np.isnan([a1, b1]).any():
        return None
    if a1 <= WT_OS < b1:
        return "LONG"
    if a1 >= WT_OB > b1:
        return "SHORT"
    return None


def zone_start(wt1, i, side, max_back=200):
    """Індекс свічки ПЕРЕД початком дна (вершини): зона WT + хвиля, якою WT падав (ріс) у зону.
    WT запізнюється, тож свічка, що зробила дно (тінь/свіп), часто ще поза зоною — її теж рахуємо (до 20 свічок)."""
    j = i - 1
    while j > 0 and i - j < max_back and ((wt1.iloc[j] <= WT_OS) if side == "LONG" else (wt1.iloc[j] >= WT_OB)):
        j -= 1
    k = j
    while k > 0 and i - k < max_back and k > j - 20 and (
            (wt1.iloc[k] < wt1.iloc[k - 1]) if side == "LONG" else (wt1.iloc[k] > wt1.iloc[k - 1])):
        k -= 1
    return k


def swept_today(df, wt1, i, side, level, sess_start, max_back=200):
    """Чи дно (вершина) поточної зони WT пробило PDL (PDH) саме сьогодні."""
    j = zone_start(wt1, i, side, max_back)
    seg = df.iloc[j + 1: i + 1]
    seg = seg[seg.index >= sess_start]
    if seg.empty:
        return False
    return bool(seg["low"].min() < level) if side == "LONG" else bool(seg["high"].max() > level)


def zone_extreme(df, wt1, i, side, max_back=200):
    """Дно/вершина: мінімум (максимум) свічок, поки WT був у зоні перед сигналом, + свічка сигналу."""
    j = zone_start(wt1, i, side, max_back)
    seg = df.iloc[j + 1: i + 1]
    return float(seg["low"].min()) if side == "LONG" else float(seg["high"].max())


# ============================================================================ форматування і графік

def fmt(x):
    return f"{x:,.5f}".replace(",", " ") if abs(x) < 20 else f"{x:,.1f}".replace(",", " ")


def chart(df, title, pdh=None, pdl=None, mark=None, bars=90, daily=False, mark_back=0):
    wt1, wt2 = wavetrend(df)
    n = min(bars, len(df))
    df, wt1, wt2 = df.tail(n), wt1.tail(n), wt2.tail(n)
    bg, fg, grid = "#131722", "#d1d4dc", "#2a2e39"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04), facecolor=bg)
    x = np.arange(n)
    col = np.where((df["close"] >= df["open"]).to_numpy(), "#26a69a", "#ef5350")
    body_h = np.maximum(np.abs(df["close"] - df["open"]).to_numpy(), (df["high"].max() - df["low"].min()) * 0.0015)
    ax.vlines(x, df["low"], df["high"], color=col, lw=0.8)
    ax.bar(x, body_h, bottom=np.minimum(df["open"], df["close"]).to_numpy(), color=col, width=0.65)
    lo, hi = df["low"].min(), df["high"].max()
    span = hi - lo
    for lvl, name, c in ((pdh, "PDH", "#26a69a"), (pdl, "PDL", "#ef5350")):
        if lvl is not None and not (lo - span <= lvl <= hi + span):
            # рівень далеко від видимих свічок — не стискати графік, лише підписати
            ax.text(0.01, 0.97 if lvl > hi else 0.03, f"{name} {fmt(lvl)} {'↑' if lvl > hi else '↓'}",
                    transform=ax.transAxes, color=c, fontsize=8, va="top" if lvl > hi else "bottom")
            continue
        if lvl is not None:
            ax.axhline(lvl, color=c, ls="--", lw=1)
            ax.text(n + 13, lvl, f"{name} {fmt(lvl)}", color=c, ha="right", va="bottom", fontsize=8)
    if mark:
        i = n - 1 - mark_back  # mark_back > 0 — стрілка не на останній свічці (для прикладів)
        long_ = mark == "LONG"
        ax.annotate("▲" if long_ else "▼", (i, df["low"].iloc[i] if long_ else df["high"].iloc[i]),
                    color="#26a69a" if long_ else "#ef5350", ha="center", va="top" if long_ else "bottom", fontsize=14)
    ax2.plot(x, wt1, color="#26a69a", lw=1)
    ax2.plot(x, wt2, color="#ef5350", lw=1, ls=":")
    for lvl in (WT_OB, WT_OS):
        ax2.axhline(lvl, color="#787b86", lw=0.6, ls="--")
    ax2.axhline(0, color="#787b86", lw=0.4)
    for a in (ax, ax2):
        a.set_facecolor(bg)
        a.tick_params(colors=fg, labelsize=8)
        a.grid(color=grid, lw=0.5)
        for sp in a.spines.values():
            sp.set_color(grid)
        a.yaxis.tick_right()
    ticks = np.linspace(0, n - 1, 6).astype(int)
    ax2.set_xticks(ticks)
    if daily:
        labels = [day_name(df.index[i]) for i in ticks]
    else:
        labels = [df.index[i].tz_convert(LOCAL_TZ).strftime("%d.%m %H:%M") for i in ticks]
    ax2.set_xticklabels(labels)
    ax.set_xlim(-1, n + 14)
    ax.set_title(title, color=fg, fontsize=11, loc="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


def mtf_chart(d, tf, side, ext, entry, stop, need, others, title, bars=90):
    """Графік MTF-сигналу на ТФ закріпу: свічки, вершина/дно, потрібний FVG, старші FVG проти, вхід і стоп, WT."""
    wt1, wt2 = wavetrend(d)
    n = min(bars, len(d))
    d, wt1, wt2 = d.tail(n), wt1.tail(n), wt2.tail(n)
    bg, fg, grid = "#131722", "#d1d4dc", "#2a2e39"
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04), facecolor=bg)
    x = np.arange(n)
    col = np.where((d["close"] >= d["open"]).to_numpy(), "#26a69a", "#ef5350")
    body_h = np.maximum(np.abs(d["close"] - d["open"]).to_numpy(), (d["high"].max() - d["low"].min()) * 0.0015)
    lo = min(d["low"].min(), stop, entry)
    hi = max(d["high"].max(), stop, entry)
    span = hi - lo
    for t2, a, b in others:  # старші FVG проти поруч
        if b < lo - span * 0.3 or a > hi + span * 0.3:
            continue
        ax.axhspan(a, b, color="#787b86", alpha=0.25, lw=0)
        ax.text(1, (a + b) / 2, f"FVG {TF_LABEL[t2]}", color="#b2b5be", fontsize=7, va="center")
    if need:
        ax.axhspan(need[1], need[2], color="#f9a825", alpha=0.30, lw=0)
        ax.text(1, (need[1] + need[2]) / 2, f"FVG {TF_LABEL[need[0]]} (закріп)", color="#f9a825", fontsize=8,
                va="center", fontweight="bold")
    ax.vlines(x, d["low"], d["high"], color=col, lw=0.8)
    ax.bar(x, body_h, bottom=np.minimum(d["open"], d["close"]).to_numpy(), color=col, width=0.65)
    long_ = side == "LONG"
    for lvl, name, c, ls in ((ext, "дно" if long_ else "вершина", "#d1d4dc", ":"),
                             (entry, "вхід", "#2962ff", "-"), (stop, "стоп", "#ef5350", "--")):
        ax.axhline(lvl, color=c, ls=ls, lw=1)
        ax.text(n + 13, lvl, f"{name} {fmt(lvl)}", color=c, ha="right", va="bottom", fontsize=8)
    ax.annotate("▲" if long_ else "▼", (n - 1, d["low"].iloc[-1] if long_ else d["high"].iloc[-1]),
                color="#26a69a" if long_ else "#ef5350", ha="center", va="top" if long_ else "bottom", fontsize=14)
    ax2.plot(x, wt1, color="#26a69a", lw=1)
    ax2.plot(x, wt2, color="#ef5350", lw=1, ls=":")
    for lvl in (WT_OB, WT_OS):
        ax2.axhline(lvl, color="#787b86", lw=0.6, ls="--")
    ax2.axhline(0, color="#787b86", lw=0.4)
    for a in (ax, ax2):
        a.set_facecolor(bg)
        a.tick_params(colors=fg, labelsize=8)
        a.grid(color=grid, lw=0.5)
        for sp in a.spines.values():
            sp.set_color(grid)
        a.yaxis.tick_right()
    ticks = np.linspace(0, n - 1, 6).astype(int)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([d.index[i].tz_convert(LOCAL_TZ).strftime("%d.%m %H:%M") for i in ticks])
    ax.set_xlim(-1, n + 14)
    ax.set_ylim(lo - span * 0.08, hi + span * 0.08)
    ax.set_title(title, color=fg, fontsize=11, loc="left")
    ax2.set_ylabel(f"WT {TF_LABEL[tf]}", color=fg, fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


# ============================================================================ Telegram

def tg(method, data, files=None):
    if DRY_RUN:
        out = Path("out")
        out.mkdir(exist_ok=True)
        print(f"[DRY_RUN] {method}: {data.get('text') or data.get('caption') or str(data.get('media', ''))[:150]}")
        for k, (name, content) in (files or {}).items():
            (out / f"{time.time_ns()}_{k}_{name}").write_bytes(content)
        return
    token = need("TG_TOKEN")
    data = {"chat_id": need("TG_CHAT_ID"), **data}
    for attempt in range(4):
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=data, files=files, timeout=60)
        if r.ok:
            return r.json().get("result")
        if r.status_code == 429:
            time.sleep(r.json().get("parameters", {}).get("retry_after", 5) + 1)
            continue
        raise RuntimeError(f"Telegram {method}: {r.status_code} {r.text[:300]}")


def _reply(reply_to):
    return {"reply_parameters": json.dumps({"message_id": int(reply_to), "allow_sending_without_reply": True})} if reply_to else {}


def _mid(res):
    return res.get("message_id") if isinstance(res, dict) else None


def send_text(text, reply_to=None):
    text = DEMO_TAG + text
    mid = None
    for i in range(0, len(text), 4000):
        res = tg("sendMessage", {"text": text[i:i + 4000], "parse_mode": "HTML", "disable_web_page_preview": "true",
                                 **_reply(reply_to)})
        mid = mid or _mid(res)
    return mid


def send_photo(png, caption, reply_to=None):
    caption = DEMO_TAG + caption
    return _mid(tg("sendPhoto", {"caption": caption[:1024], "parse_mode": "HTML", **_reply(reply_to)},
                   files={"photo": ("chart.png", png)}))


def send_album(items):
    for s in range(0, len(items), 10):
        chunk = items[s:s + 10]
        if len(chunk) == 1:
            send_photo(*chunk[0])
            continue
        files, media = {}, []
        for k, (png, cap) in enumerate(chunk):
            files[f"p{k}"] = (f"p{k}.png", png)
            media.append({"type": "photo", "media": f"attach://p{k}", "caption": (DEMO_TAG + cap)[:1024], "parse_mode": "HTML"})
        tg("sendMediaGroup", {"media": json.dumps(media, ensure_ascii=False)}, files)


# ============================================================================ стан

def load_state():
    try:
        s = json.loads(STATE_FILE.read_text())
        return s if isinstance(s, dict) else {}
    except Exception:
        return {}


def save_state(state):
    state["sent"] = state.get("sent", [])[-3000:]
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state))


# ============================================================================ логіка

def build_contexts(cache):
    ctx, errors = {}, {}
    for sym in SYMBOLS:
        try:
            ctx[sym] = context(cache, sym)
        except Exception as e:
            errors[sym] = str(e)
            print(f"{sym}: контекст недоступний: {e}")
    return ctx, errors


def send_morning(ctx, errors, source_note=""):
    now = datetime.now(LOCAL_TZ)
    lines = [f"☀️ <b>Денний контекст</b> · {DAYS_UA[now.weekday()]} {now:%d.%m}"]
    if CRYPTO_ONLY:
        lines.append("<i>крипта: денна свічка — доба UTC (закриття о 02:00 Київ), вихідні враховуються</i>")
    if source_note and source_note != "TradeLocker":
        lines.append(f"<i>дані: {source_note}</i>")
    album = []
    for sym in SYMBOLS:
        if sym in errors:
            lines.append(f"\n⚠️ <b>{sym}</b>: {errors[sym]}")
            continue
        c = ctx[sym]
        w1, _ = wavetrend(c["days"])
        wt = w1.iloc[-1]
        zone = " (дно)" if wt <= WT_OS else " (вершина)" if wt >= WT_OB else ""
        lines.append(
            f"\n{BIAS_ICON[c['bias']]} <b>{sym}</b> — <b>{c['bias']}</b>: {c['note']}"
            f"\n   PDH {fmt(c['pdh'])} · PDL {fmt(c['pdl'])} · WT D {wt:.0f}{'↑' if wt > w1.iloc[-2] else '↓'}{zone}"
            + (f"\n   <i>дані: {c['src']}</i>" if c.get("src") else "")
        )
        png = chart(c["days"], f"{sym} · D1 · контекст {c['bias']}", c["pdh"], c["pdl"], bars=40, daily=True)
        album.append((png, f"{BIAS_ICON[c['bias']]} <b>{sym}</b> — {c['bias']}: {c['note']}"))
    send_text("\n".join(lines))
    if album:
        send_album(album)


def due(tf, minute_idx, first):
    """Чи варто цієї хвилини перевіряти TF: на закритті свічки і ще раз через хвилину (якщо брокер запізнився)."""
    if first:
        return True
    if tf == "1D":
        return False  # денна свічка закривається о 00:00 Київ — перевіряється на старті
    return minute_idx % TF_MIN[tf] in (0, 1)


def check_cycle(cache, ctx, state, first=False):
    now = pd.Timestamp.now(tz="UTC")
    minute_idx = int(now.timestamp() // 60)
    sent = state.setdefault("sent", [])
    for sym, c in ctx.items():
        check_context_break(cache, sym, c, state)
        hits = {"ctx": [], "rev": []}  # за контекстом / можливий розворот від свіпу PDL/PDH
        min_tf = cache.src.min_tf(sym) if hasattr(cache.src, "min_tf") else 1
        for tf in SIGNAL_TFS:
            if not due(tf, minute_idx, first) or TF_MIN[tf] < min_tf:
                continue
            try:
                df = c["days"] if tf == "1D" else cache.get(sym, tf)
                if len(df) < 60:
                    continue
                wt1, wt2 = wavetrend(df)
                dur = pd.Timedelta(minutes=TF_MIN[tf])
                for i in range(len(df) - 3, len(df)):
                    if now - (df.index[i] + dur) > dur * 2 + pd.Timedelta(minutes=10):
                        continue  # стара свічка
                    side = wt_extreme_cross(wt1, wt2, i)
                    if not side:
                        continue
                    ext = zone_extreme(df, wt1, i, side)
                    with_bias = (side == "LONG" and c["bias"] == "BULL") or (side == "SHORT" and c["bias"] == "BEAR")
                    # свіп: дно сформувалось нижче PDL (вершина — вище PDH)
                    sess_start = c["days"].index[-1] + pd.Timedelta(hours=24)
                    swept = tf != "1D" and swept_today(df, wt1, i, side, c["pdl"] if side == "LONG" else c["pdh"], sess_start)
                    lvl = c["pdl"] if side == "LONG" else c["pdh"]
                    back = (df["close"].iloc[i] > lvl) if side == "LONG" else (df["close"].iloc[i] < lvl)
                    swept = swept and back  # свіп = зняли рівень І повернулись за нього; пробій без повернення — не свіп
                    if with_bias and CTX_ENTRY == "fvg" and tf != "1D":
                        continue  # у бік контексту входимо лише по закріпу за FVG (нижче)
                    if with_bias:
                        kind = "ctx"
                    elif REVERSAL_ALERTS and tf != "1D" and swept_today(df, wt1, i, side, lvl,
                                                                     c["days"].index[-1] + pd.Timedelta(hours=24)):
                        # ⚡ не шлемо одразу: чекаємо, поки M5 закриється за рівнем із запасом (check_armed)
                        arm(state, sym, side, tf, ext, lvl, df.index[i] + dur)
                        continue
                    else:
                        continue
                    key = f"{sym}|{tf}|{int(df.index[i].timestamp())}|{side}"
                    if key in sent:
                        continue
                    sent.append(key)
                    hits[kind].append((tf, side, df, wt1, wt2, i, ext, swept))
                if CTX_ENTRY == "fvg" and tf != "1D" and c["bias"] in ("BULL", "BEAR"):
                    fside = "LONG" if c["bias"] == "BULL" else "SHORT"
                    for i, ext2, flo, fhi in fvg_entry_signal(df, wt1, fside):
                        if i < len(df) - 3 or now - (df.index[i] + dur) > dur * 2 + pd.Timedelta(minutes=10):
                            continue
                        key = f"{sym}|{tf}|{int(df.index[i].timestamp())}|{fside}|fvgctx"
                        if key in sent:
                            continue
                        sent.append(key)
                        lvl = c["pdl"] if fside == "LONG" else c["pdh"]
                        sess_start = c["days"].index[-1] + pd.Timedelta(hours=24)
                        sw = (ext2 < lvl if fside == "LONG" else ext2 > lvl) and \
                             ((df["close"].iloc[i] > lvl) if fside == "LONG" else (df["close"].iloc[i] < lvl))
                        hits["ctx"].append((tf, fside, df, wt1, wt2, i, ext2, bool(sw), (flo, fhi)))
                if COUNTER_FVG and tf != "1D" and c["bias"] in ("BULL", "BEAR"):
                    cside = "SHORT" if c["bias"] == "BULL" else "LONG"
                    for i, ext2, flo, fhi in fvg_entry_signal(df, wt1, cside):
                        if i < len(df) - 3 or now - (df.index[i] + dur) > dur * 2 + pd.Timedelta(minutes=10):
                            continue
                        key = f"{sym}|{tf}|{int(df.index[i].timestamp())}|{cside}|fvg"
                        if key in sent:
                            continue
                        sent.append(key)
                        if blocks_new(state, sym, cside):
                            continue
                        price = float(df["close"].iloc[i])
                        d_atr, wtxt, _ = fvg_against(cache, sym, cside, price, tf)
                        if d_atr >= COUNTER_CLEAR_ATR:
                            send_counter(sym, c, tf, cside, df, i, ext2, flo, fhi, cache, state, wtxt)
                        else:
                            print(f"{sym} {tf} 🔄 {cside}: пропущено, FVG проти через {d_atr:.1f} ATR")
            except Exception as e:
                print(f"{sym} {tf}: помилка: {e}")
        for kind, hh in hits.items():
            for side in ("LONG", "SHORT"):
                group = [h for h in hh if h[1] == side]
                if group:
                    send_signal(sym, c, group, side, kind, cache, state)
                    if kind == "rev":
                        state.get("armed", {}).pop(f"{sym}|{side}", None)
        if REVERSAL_ALERTS:
            check_armed(cache, sym, c, state)


def arm(state, sym, side, tf, ext, lvl, when):
    """Запам'ятати: WT вийшов із дна під PDL (з вершини над PDH), чекаємо повернення ціни за рівень."""
    armed = state.setdefault("armed", {})
    key = f"{sym}|{side}"
    bar_key = f"{key}|{tf}|{int(when.timestamp())}"
    if bar_key in state.setdefault("fired", []):
        return  # по цьому виходу WT розворот уже надіслано
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    a = armed.get(key)
    if not a or a["date"] != today:
        a = {"date": today, "ext": ext, "lvl": lvl, "tfs": [], "since": str(when), "bars": []}
    if bar_key not in a.setdefault("bars", []):
        a["bars"].append(bar_key)
    a["ext"] = min(a["ext"], ext) if side == "LONG" else max(a["ext"], ext)
    if TF_LABEL[tf] not in a["tfs"]:
        a["tfs"].append(TF_LABEL[tf])
    armed[key] = a


def lvl_margin(sym, price):
    """Мінімальний запас за рівнем для ⚡: 2 пункти на FX, 0.05% на індексах і золоті."""
    return 0.0002 if price < 20 else price * 0.0005


def check_armed(cache, sym, c, state):
    """⚡ розворот: після виходу WT із дна під PDL (вершини над PDH) свічка M5 закрилась назад за рівнем
    із запасом. Якщо H1 і H4 ще йдуть проти — позначка «слабкий ⚡»."""
    armed = state.get("armed", {})
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    for side in ("LONG", "SHORT"):
        key = f"{sym}|{side}"
        a = armed.get(key)
        if not a:
            continue
        if a["date"] != today:
            armed.pop(key, None)
            continue
        try:
            base = base_tf(cache, sym)
            m1 = cache.get(sym, base)
            conf_tf = "5m" if TF_MIN[base] <= 5 else base
            m5 = cache.get(sym, conf_tf)
        except Exception as e:
            print(f"{sym}: armed check: {e}")
            continue
        if m1.empty or m5.empty:
            continue
        price = m1["close"].iloc[-1]
        long_ = side == "LONG"
        broken = price < a["ext"] if long_ else price > a["ext"]
        if broken:  # дно/вершину зламано — сетап скасовано
            armed.pop(key, None)
            continue
        since = pd.Timestamp(a["since"])
        m5 = m5[m5.index + pd.Timedelta(minutes=TF_MIN[conf_tf]) > since]
        if m5.empty:
            continue
        close5 = m5["close"].iloc[-1]
        need = a["lvl"] + lvl_margin(sym, a["lvl"]) if long_ else a["lvl"] - lvl_margin(sym, a["lvl"])
        back = close5 > need if long_ else close5 < need
        if not back:
            continue
        armed.pop(key, None)
        state.setdefault("fired", []).extend(a.get("bars", []))
        state["fired"] = state["fired"][-500:]
        htf = htf_state(cache, sym, "15m")
        big = [h for h in htf if h[0] in ("1H", "4H")]
        weak = bool(big) and all((h[2] < 1.0) if long_ else (h[2] > -1.0) for h in big)
        mark = ("⚠️ <b>Слабкий ⚡</b>: H1/H4 ще йдуть проти\n" if weak
                else "💪 H1/H4 розвертаються в бік сигналу\n")
        icon = "🟢" if long_ else "🔴"
        lvl_name = "PDL" if long_ else "PDH"
        ext_name = "дно" if long_ else "вершина"
        since_l = since.tz_convert(LOCAL_TZ)
        stop, r_txt = plan_stop(sym, side, close5, a["ext"])
        blocked = False
        _, wall_txt, _ = fvg_against(cache, sym, side, close5, conf_tf)
        caption = (
            f"⚡ <b>Можливий розворот</b> · {icon} <b>{side} · {sym}</b>\n" + mark +
            f"Свіп {lvl_name} {fmt(a['lvl'])}: {ext_name} {fmt(a['ext'])}, WT вийшов {'з дна' if long_ else 'з вершини'} "
            f"о {since_l:%H:%M} ({', '.join(a['tfs'])})\n"
            f"{TF_LABEL[conf_tf]} закрилась {'вище' if long_ else 'нижче'} {lvl_name} із запасом ✅ ({fmt(close5)})\n"
            + htf_line(htf) +
            f"Ранковий контекст: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']} (сигнал проти нього)\n"
            + wall_txt + "\n" +
            f"📐 Вхід {fmt(close5)} · Стоп {fmt(stop)} (за {"дном" if long_ else "вершиною"}) · 1R = {r_txt}\n"
            f"Вихід: ½ — протилежний сигнал {TF_LABEL[conf_tf]}, ½ — протилежний {TF_LABEL[EXIT_TF[conf_tf]]}\n"
            f"Ціна: {fmt(price)} · {datetime.now(LOCAL_TZ):%H:%M}" + (f"\nДані: {c['src']}" if c.get("src") else "")
        )
        png = chart(m1, f"{sym} · {TF_LABEL[base]} · {side} · розворот?", c["pdh"], c["pdl"], mark=side)
        mid = send_photo(png, caption)
        if not blocks_new(state, sym, side):
            open_trade(state, sym, side, conf_tf, close5, stop, m5.index[-1] + pd.Timedelta(minutes=TF_MIN[conf_tf]),
                       mid, "⚡", silent=blocked)


TF_CHAIN = ["1m", "2m", "3m", "5m", "15m", "30m", "1H", "2H", "4H"]


def check_context_break(cache, sym, c, state):
    """Контекст зламано, якщо свічка H1 сьогодні закрилась за рівнем, на якому він тримається:
    BULL — нижче PDL, BEAR — вище PDH. Повідомляємо один раз за день."""
    if c["bias"] == "NEUTRAL":
        return
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    br = state.setdefault("broken", {})
    if br.get(sym) == today:
        c["broken"] = True
        return
    try:
        h1 = cache.get(sym, "1H")
    except Exception as e:
        print(f"{sym}: context break check: {e}")
        return
    sess_start = c["days"].index[-1] + pd.Timedelta(hours=24)
    h1 = h1[h1.index >= sess_start]
    if h1.empty:
        return
    bull = c["bias"] == "BULL"
    bad = h1[h1["close"] < c["pdl"]] if bull else h1[h1["close"] > c["pdh"]]
    if bad.empty:
        return
    br[sym] = today
    c["broken"] = True
    t = (bad.index[0] + pd.Timedelta(hours=1)).tz_convert(LOCAL_TZ)
    lvl_name, lvl = ("PDL", c["pdl"]) if bull else ("PDH", c["pdh"])
    send_text(f"⚠️ <b>{sym}: контекст {c['bias']} зламано</b>\n"
              f"Свічка H1 о {t:%H:%M} закрилась {'нижче' if bull else 'вище'} {lvl_name} {fmt(lvl)} "
              f"({fmt(bad['close'].iloc[0])}). Сигнали в бік {'лонга' if bull else 'шорта'} далі йдуть з позначкою ⚠️.")


def htf_state(cache, sym, tf):
    """WT старших ТФ: наступний над сигнальним + M15, H1, H4. Повертає [(tf, wt, зміна)]."""
    i = TF_CHAIN.index(tf) if tf in TF_CHAIN else len(TF_CHAIN)
    want = TF_CHAIN[i + 1:i + 2] + [t for t in ("15m", "1H", "4H") if t in TF_CHAIN[i + 1:]]
    out = []
    for t in dict.fromkeys(want):
        try:
            df = cache.get(sym, t)
            if len(df) < 30:
                continue
            w1, _ = wavetrend(df)
            out.append((t, float(w1.iloc[-1]), float(w1.iloc[-1] - w1.iloc[-2])))
        except Exception as e:
            print(f"{sym} {t}: htf: {e}")
    return out


def grade(c, side, htf, sig_tf="1m"):
    """Позначка за ТФ сигналу (дані бектесту): 🅰️ ядро M30/H1/H2, 🅱️ M1–M3 і H4/D1, ⚠️ M5/M15."""
    icon = TF_GRADE.get(sig_tf, "🅱️")
    text = TF_GRADE_TEXT[icon]
    if c.get("broken"):
        text += f" · контекст зламано (H1 закрився {'нижче PDL' if side == 'LONG' else 'вище PDH'})"
    return icon, text


def htf_line(htf):
    if not htf:
        return ""
    parts = []
    for t, v, d in htf:
        zone = " зона" if (v <= WT_OS or v >= WT_OB) else ""
        arrow = "↑" if d >= 1 else "↓" if d <= -1 else "→"
        parts.append(f"{TF_LABEL[t]} {v:.0f}{arrow}{zone}")
    return "Старші ТФ: " + " · ".join(parts) + "\n"


def send_signal(sym, c, hits, side, kind, cache=None, state=None):
    """Одне повідомлення на інструмент/напрямок; графік зі старшого ТФ."""
    hits.sort(key=lambda h: TF_MIN[h[0]])
    tf_top, _, df_top, _, _, i_top, ext_top, _ = hits[-1][:8]
    icon = "🟢" if side == "LONG" else "🔴"
    long_ = side == "LONG"
    where = f"вийшов з дна (перетнув {WT_OS:.0f} вгору)" if long_ else f"вийшов з вершини (перетнув {WT_OB:.0f} вниз)"
    fv = hits[-1][8] if len(hits[-1]) > 8 else None
    if fv:
        where = (f"сформував {'дно' if long_ else 'вершину'}, тіло закрилось {'вище' if long_ else 'нижче'} "
                 f"FVG {fmt(fv[0])}–{fmt(fv[1])} (закріп)")
    tfs = ", ".join(TF_LABEL[h[0]] for h in hits)
    ext_name = "дно" if long_ else "вершина"
    wts = "\n".join(f"   {TF_LABEL[h[0]]}: WT {h[3].iloc[h[5]]:.0f} · {ext_name} {fmt(h[6])}" for h in hits)
    price = df_top["close"].iloc[i_top]
    lvl_name, lvl = ("PDL", c["pdl"]) if long_ else ("PDH", c["pdh"])
    swept_any = any(h[7] for h in hits)
    htf = htf_state(cache, sym, tf_top) if cache is not None else []
    g_icon, g_text = grade(c, side, htf, tf_top) if kind == "ctx" else ("", "")
    hline = htf_line(htf)
    if kind == "rev":
        head = f"⚡ <b>Можливий розворот</b> · {icon} <b>{side} · {sym} · {tfs}</b>\n"
        sweep = (f"Свіп {lvl_name} {fmt(lvl)}: {ext_name} {fmt(min(h[6] for h in hits) if long_ else max(h[6] for h in hits))}"
                 f" {'нижче' if long_ else 'вище'} {lvl_name}, WT {where}\n"
                 f"Ціна повернулась {'вище' if long_ else 'нижче'} {lvl_name} ✅\n" + hline)
        ctx_line = f"Ранковий контекст: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']} (сигнал проти нього)\n"
        caption = head + sweep + wts + "\n" + ctx_line.rstrip("\n")
    else:
        caption = (f"{g_icon} <b>{g_text}</b>\n"
                   f"{icon} <b>{side} · {sym} · {tfs}</b>\nWT {where}:\n{wts}\n"
                   + hline
                   + (f"✅ {ext_name.capitalize()} {'зняло' if long_ else 'зняла'} {lvl_name} {fmt(lvl)} (свіп)\n" if swept_any else "")
                   + f"Контекст дня: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']}")
    if kind == "ctx" and state is not None:
        prev = reentry_of(state, sym, side)
        h1 = next((h for h in htf if h[0] == "1H"), None)
        if prev and h1 and ((h1[2] >= 1) if long_ else (h1[2] <= -1)):
            caption = f"🔁 <b>Повторний вхід по тренду</b> (попередня угода закрита в плюс о {prev})\n" + caption
    stop = None
    if state is not None and tf_top != "1D":
        stop, r_txt = plan_stop(sym, side, price, ext_top)
        open_same = blocks_new(state, sym, side)
        adding = open_same_side(state, sym, side) if open_same is None else []
        blocked = False
        tp_half = None
        wall_txt = ""
        if cache is not None:
            d_atr, wall_txt, edge = fvg_against(cache, sym, side, price, tf_top)
            tp_half = None
            if tf_top in ("1m", "2m", "3m") and stop is not None:
                # ½ на найближчому FVG проти (бектест: M1–M3 +165R замість +146R). Якщо ціна вже всередині
                # найближчого FVG — цілі немає, ½ як раніше (варіант «наступний попереду» на історії −46R)
                if edge is not None and d_atr > 0:
                    tp_half = edge
                    wall_txt += (f"\n🎯 ½ фіксуємо на найближчому FVG проти: {fmt(tp_half)} "
                                 f"({abs(tp_half - price) / abs(price - stop):.1f}R)")
            elif TF_GRADE.get(tf_top) == "🅰️":
                wall_txt += "\n🛡 Проп-режим (за бажанням): беззбиток на +1R"
        if open_same:
            caption += (f"\nℹ️ Угода {side} з {open_same['t_open']} ще відкрита — це підтвердження/добір, "
                        f"нову не відкриваю" + (f" (вже {MAX_SAME} угоди в цей бік)." if ALLOW_ADD else "."))
            stop = None
        else:
            if adding:
                caption += (f"\n➕ <b>Добір</b> до {side} з " + ", ".join(t['t_open'] for t in adding) +
                            " — окрема угода: свій обсяг, свій стоп, своя ½ і вихід")
            caption += ("\n" + wall_txt if wall_txt else "") + (f"\n📐 Вхід {fmt(price)} · Стоп {fmt(stop)} (за {"дном" if long_ else "вершиною"}) · 1R = {r_txt}\n"
                        f"Вихід: ½ — {'FVG проти або ' if tp_half is not None else ''}протилежний сигнал {TF_LABEL[tf_top]}"
                        f"{' (що раніше)' if tp_half is not None else ''}, ½ — протилежний {TF_LABEL[EXIT_TF[tf_top]]}")
    caption += f"\nЦіна: {fmt(price)} · {datetime.now(LOCAL_TZ):%H:%M}" + (f"\nДані: {c['src']}" if c.get("src") else "")
    png = chart(df_top.iloc[: i_top + 1], f"{sym} · {TF_LABEL[tf_top]} · {side}" + (" · розворот?" if kind == "rev" else ""),
                c["pdh"], c["pdl"], mark=side, daily=tf_top == "1D")
    mid = send_photo(png, caption)
    if stop is not None:
        open_trade(state, sym, side, tf_top, price, stop, df_top.index[i_top] + pd.Timedelta(minutes=TF_MIN[tf_top]),
                   mid, (g_icon or "⚡"), silent=blocked, tp_half=tp_half)


def fvg_against(cache, sym, side, price, tf, ahead=False):
    """Найближчий незаповнений FVG проти угоди на ТФ сигналу і всіх старших (до H4).
    Повертає (відстань у ATR M15, текст) або (inf, текст). Заповнений = тіло закрилось за дальнім краєм."""
    try:
        d15 = cache.get(sym, "15m")
        atr = float((d15["high"] - d15["low"]).tail(14).mean())
    except Exception as e:
        return float("inf"), f"FVG не перевірено ({e})", None
    if not atr or np.isnan(atr):
        return float("inf"), "FVG не перевірено (немає ATR)", None
    start = TF_CHAIN.index(tf) if tf in TF_CHAIN else len(TF_CHAIN) - 1
    best = None
    for t in TF_CHAIN[start:]:
        try:
            df = cache.get(sym, t).tail(500)
        except Exception:
            continue
        h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        for i in range(2, len(df)):
            if side == "LONG" and h[i] < l[i - 2]:      # ведмежий FVG над нами
                lo, hi = h[i], l[i - 2]
                if hi <= price or (c[i + 1:] > hi).any():
                    continue
                dist = max(0.0, lo - price)
            elif side == "SHORT" and l[i] > h[i - 2]:   # бичачий FVG під нами
                lo, hi = h[i - 2], l[i]
                if lo >= price or (c[i + 1:] < lo).any():
                    continue
                dist = max(0.0, price - hi)
            else:
                continue
            if ahead and dist <= 0:
                continue  # ціна вже всередині — шукаємо наступний попереду
            if best is None or dist < best[0]:
                best = (dist, t, lo, hi)
    if best is None:
        return float("inf"), "✅ Шлях чистий: незаповнених FVG проти до H4 немає", None
    dist, t, lo, hi = best
    d_atr = dist / atr
    edge = lo if side == "LONG" else hi
    txt = f"FVG {TF_LABEL[t]} {fmt(lo)}–{fmt(hi)} ({d_atr:.1f} ATR)"
    if d_atr >= 1.0:
        return d_atr, f"✅ Шлях чистий: найближчий {txt}", edge
    return d_atr, f"🧱 FVG проти близько: {txt}", edge


def fvg_entry_signal(df, w1, side):
    """Вхід за спекою: після дна (вершини) WT тіло свічки закрилось за найближчим незаповненим FVG проти нас
    (з урахуванням тіней, що в нього заходили). Повертає [(i, дно/вершина, низ FVG, верх FVG)]."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    w = w1.to_numpy()
    if side == "SHORT":
        h, l, c, w = -l, -h, -c, -w
        os_ = -WT_OB
    else:
        os_ = WT_OS
    out = []
    active, dno, zs, used = False, np.nan, 0, False
    fvgs = []
    for i in range(2, len(c)):
        if w[i] <= os_:
            if not active or w[i - 1] > os_:
                # дно = мінімум і хвилі, якою WT падав у зону (свічка зі свіпом часто ще поза зоною)
                k = i - 1
                while k > 0 and k > i - 21 and w[k] < w[k - 1]:
                    k -= 1
                active, dno, zs, used = True, float(l[k:i + 1].min()), i, False
            else:
                dno = min(dno, l[i])
        elif active:
            if c[i] < dno:
                active = False
            elif l[i] < dno:
                dno = l[i]
        if active and not used:
            cands = [f for f in fvgs if f[3] >= zs - 3 and f[0] > dno]
            if cands:
                near = min(cands, key=lambda f: f[0])
                if c[i] > near[2]:
                    if side == "SHORT":
                        out.append((i, -dno, -near[1], -near[0]))
                    else:
                        out.append((i, dno, near[0], near[1]))
                    used = True
        fvgs = [f for f in fvgs if c[i] <= f[2]]
        for f in fvgs:
            if h[i] >= f[0]:
                f[2] = max(f[2], h[i])
        if h[i] < l[i - 2]:
            fvgs.append([h[i], l[i - 2], l[i - 2], i])
    return out


def send_counter(sym, c, tf, side, df, i, ext, flo, fhi, cache, state, wall_txt):
    """🔄 Проти контексту: закріп за FVG + чистий шлях."""
    long_ = side == "LONG"
    price = float(df["close"].iloc[i])
    stop, r_txt = plan_stop(sym, side, price, ext)
    icon = "🟢" if long_ else "🔴"
    caption = (f"🔄 <b>Проти контексту</b> · {icon} <b>{side} · {sym} · {TF_LABEL[tf]}</b>\n"
               f"{'Дно' if long_ else 'Вершина'} WT {fmt(ext)} → тіло закрилось {'вище' if long_ else 'нижче'} "
               f"FVG {fmt(flo)}–{fmt(fhi)}\n"
               f"Контекст дня: {BIAS_ICON[c['bias']]} {c['bias']} — сигнал проти нього\n"
               f"{wall_txt}\n"
               f"Історично: PF ≈ 1.66, вінрейт ≈ 33% (лише з чистим шляхом ≥ {COUNTER_CLEAR_ATR:g} ATR)\n"
               f"📐 Вхід {fmt(price)} · Стоп {fmt(stop)} (за {'дном' if long_ else 'вершиною'}) · 1R = {r_txt}\n"
               f"Вихід: ½ — протилежний сигнал {TF_LABEL[tf]}, ½ — протилежний {TF_LABEL[EXIT_TF.get(tf, '1D')]}\n"
               f"Ціна: {fmt(price)} · {datetime.now(LOCAL_TZ):%H:%M}" + (f"\nДані: {c['src']}" if c.get("src") else ""))
    png = chart(df.iloc[: i + 1], f"{sym} · {TF_LABEL[tf]} · {side} · проти контексту", c["pdh"], c["pdl"], mark=side)
    mid = send_photo(png, caption)
    open_trade(state, sym, side, tf, price, stop, df.index[i] + pd.Timedelta(minutes=TF_MIN[tf]), mid, "🔄")


# ============================================================================ супровід угод

EXIT_TF = {"1m": "5m", "2m": "5m", "3m": "15m", "5m": "15m", "15m": "1H", "30m": "4H", "1H": "4H", "2H": "4H",
           "4H": "1D"}
INDEX_LIKE = ("US500", "SPX", "NAS", "NDX", "GER", "DAX", "XAU")


def base_tf(cache, sym):
    """Найменший доступний ТФ для перевірки стопів (GER40 з Yahoo — лише від M15)."""
    m = cache.src.min_tf(sym) if hasattr(cache.src, "min_tf") else 1
    return "1m" if m <= 1 else "15m"


def price_buf(price):
    return 0.00005 if price < 20 else price * 0.0001


def r_text(R, entry):
    return f"{R / 0.0001:.1f} п." if entry < 20 else f"{R / entry * 100:.2f}%"


def plan_stop(sym, side, entry, ext):
    """Стоп за дном/вершиною (+ спред). Мінімум — 3 спреди від входу."""
    b = price_buf(entry)
    stop = ext - b if side == "LONG" else ext + b
    if abs(entry - stop) < 3 * b or (side == "LONG" and stop >= entry) or (side == "SHORT" and stop <= entry):
        stop = entry - 3 * b if side == "LONG" else entry + 3 * b
    return stop, r_text(abs(entry - stop), entry)


def find_open(state, sym, side):
    return next((t for t in state.get("trades", []) if t["sym"] == sym and t["side"] == side
                 and not t.get("silent")), None)


def open_same_side(state, sym, side):
    return [t for t in state.get("trades", []) if t["sym"] == sym and t["side"] == side and not t.get("silent")]


def blocks_new(state, sym, side):
    """Угода, через яку НЕ відкривати нову в цей бік (None — можна відкривати). З добором — лише коли вже MAX_SAME."""
    same = open_same_side(state, sym, side)
    if not same:
        return None
    if ALLOW_ADD and len(same) < MAX_SAME:
        return None
    return same[0]


def open_trade(state, sym, side, tf, entry, stop, t_open, mid, grade_icon, silent=False, tp_half=None):
    t_open = pd.Timestamp(t_open)
    state.setdefault("trades", []).append(dict(
        sym=sym, side=side, tf=tf, xtf=EXIT_TF.get(tf, "1D"), entry=float(entry), stop=float(stop),
        stop0=float(stop), R=float(abs(entry - stop)), t_open=f"{t_open.tz_convert(LOCAL_TZ):%H:%M}",
        ts_open=str(t_open), t_last=str(t_open), mid=mid, half=None, one_r=False, grade=grade_icon, silent=bool(silent),
        tp_half=float(tp_half) if tp_half is not None else None,
        date=datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")))
    if TRADER is not None and not silent:
        try:
            TRADER.on_open(state, state["trades"][-1])
        except Exception as e:
            print(f"OKX вхід {sym}: {e}")


def reentry_of(state, sym, side):
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    done = [j for j in state.get("journal", []) if j["sym"] == sym and j["side"] == side
            and j.get("close_date") == today and j.get("total", 0) > 0 and not j.get("silent")]
    return done[-1]["t_close"] if done else None


def _tf_df(cache, c, sym, tf):
    return c["days"] if tf == "1D" else cache.get(sym, tf)


def _first_opp(df, tf, opp, after):
    """Перший протилежний сигнал (вихід WT із протилежної зони) після часу after: (час закриття, ціна)."""
    if df is None or len(df) < 30:
        return None
    w1, w2 = wavetrend(df)
    dur = pd.Timedelta(minutes=TF_MIN[tf])
    closes = df.index + dur
    for i in range(max(1, len(df) - 400), len(df)):
        if closes[i] > after and wt_extreme_cross(w1, w2, i) == opp:
            return closes[i], float(df["close"].iloc[i])
    return None


def _close_trade(state, t, total, how, when):
    if TRADER is not None and t.get("okx"):
        try:
            TRADER.on_close(state, t, how)
        except Exception as e:
            print(f"OKX закриття {t['sym']}: {e}")
    t.update(total=round(total, 2), how=how, t_close=f"{when.tz_convert(LOCAL_TZ):%H:%M}",
             close_date=when.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d"))
    state.setdefault("journal", []).append(t)
    state["journal"] = state["journal"][-400:]
    state["trades"] = [x for x in state.get("trades", []) if x is not t]


MTF_TFS = ["1m", "2m", "3m", "5m", "10m", "15m", "30m", "45m", "1H", "2H", "3H", "4H", "6H", "8H", "12H"]
MTF_ENG = {}  # sym -> mtf.Engine (у пам'яті; при старті прогрівається на історії)


def _tmin(index, tf):
    """Час закриття свічок у хвилинах від epoch."""
    return (index + pd.Timedelta(minutes=TF_MIN[tf])).values.astype("datetime64[m]").astype(np.int64)


def mtf_cycle(cache, ctx, state, first=False, live_from=None):
    """Мультитаймфреймова модель: подає нові закриті свічки всіх ТФ у рушій mtf.Engine (той самий, що в бектесті),
    відкриває угоди на сигналах у бік контексту, закриває на реверсі з базою ≥ бази входу, на стопі або через 10 днів."""
    import mtf
    now_min = int(pd.Timestamp.now(tz="UTC").value // 60_000_000_000)
    for sym in SYMBOLS:
        c = ctx.get(sym)
        try:
            dfs = {tf: cache.get(sym, tf) for tf in MTF_TFS}
        except Exception as e:
            print(f"MTF {sym}: дані: {e}")
            continue
        if any(d is None or d.empty for d in dfs.values()):
            continue
        eng = MTF_ENG.get(sym)
        if eng is None:
            eng = MTF_ENG[sym] = mtf.Engine(1.5, "fvg", "trig", MTF_MIN_BASE, MTF_FRESH, MTF_RELAX_TF)
        xeng = MTF_EXIT_ENG.get(sym)
        if xeng is None:
            xeng = MTF_EXIT_ENG[sym] = mtf.Engine(1.5, "fvg", "trig", MTF_MIN_BASE, False, None)
        ev = {}
        for tf, d in dfs.items():
            w = wavetrend(d)[0].to_numpy()
            tc = _tmin(d.index, tf)
            hh, ll, cc = d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()
            last = eng.last[tf]
            for j in (np.nonzero(tc > last)[0] if last is not None else range(len(d))):
                if np.isnan(w[j]):
                    continue
                ev.setdefault(int(tc[j]), {})[tf] = (float(hh[j]), float(ll[j]), float(cc[j]), float(w[j]))
        m1 = dfs["1m"]
        m1t = _tmin(m1.index, "1m")
        m1map = dict(zip(m1t.tolist(), zip(m1["high"].tolist(), m1["low"].tolist(), m1["close"].tolist())))
        d15 = dfs["15m"]
        atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
        t15 = _tmin(d15.index, "15m")

        def atr_at(t):
            k = int(np.searchsorted(t15, t, side="right")) - 1
            return float(atr15[k]) if k >= 14 and not np.isnan(atr15[k]) else None

        for t in sorted(ev):
            m1bar = m1map.get(t)
            sigs = eng.step(t, ev[t], m1bar, atr_at(t))
            xsigs = xeng.step(t, ev[t], m1bar, atr_at(t))
            if t < (now_min - 3 if live_from is None else live_from):  # прогрів / запізнілі сигнали — без дій
                continue
            ts = pd.Timestamp(int(t) * 60_000_000_000, tz="UTC")
            for tr in [x for x in state.get("trades", []) if x.get("mtf") and x["sym"] == sym]:
                if m1bar is None or t <= tr["t_min"]:
                    continue
                hit = m1bar[1] <= tr["stop"] if tr["side"] == "LONG" else m1bar[0] >= tr["stop"]
                if hit:
                    send_text(f"🛑 {sym} {tr['side']} (вхід {tr['t_open']}): стоп {fmt(tr['stop'])} — −1.0R", tr["mid"])
                    _close_trade(state, tr, -1.0, "стоп", ts)
            for sg, base, ftf, price, dno, zt, fvg in xsigs + sigs:
                side = "LONG" if sg == 1 else "SHORT"
                for tr in [x for x in state.get("trades", []) if x.get("mtf") and x["sym"] == sym
                           and x["side"] != side]:
                    if MTF_TFS.index(base) >= MTF_TFS.index(tr["base"]):
                        r = (1 if tr["side"] == "LONG" else -1) * (price - tr["entry"]) / tr["R"]
                        send_text(f"🔁 {sym} {tr['side']} (вхід {tr['t_open']}): реверс — сигнал {side} з базою "
                                  f"{TF_LABEL[base]} @{fmt(price)} → закриваю, {r:+.1f}R", tr["mid"])
                        _close_trade(state, tr, r, "реверс", ts)
                if (sg, base, ftf, price, dno, zt, fvg) not in sigs:
                    continue  # сигнали рушія виходів — лише для виходів
                if c is None or c["bias"] != ("BULL" if sg == 1 else "BEAR"):
                    continue
                if any(x.get("mtf") and x["sym"] == sym for x in state.get("trades", [])):
                    continue  # одна угода на актив
                stop = dno - sg * price * 0.0001
                R = sg * (price - stop)
                if R <= price * 0.0003:
                    continue
                icon = "🟢" if sg == 1 else "🔴"
                chain = " → ".join(TF_LABEL[x] for x in zt)
                txt = (f"🧭 <b>MTF</b> · {icon} <b>{side} · {sym}</b>\n"
                       f"{'Дно' if sg == 1 else 'Вершина'} WT: {chain} (база {TF_LABEL[base]}) · "
                       f"{'дно' if sg == 1 else 'вершина'} {fmt(dno)}\n"
                       f"Закріп: тіло {TF_LABEL[ftf]} закрилось {'вище' if sg == 1 else 'нижче'} "
                       f"FVG {TF_LABEL[ftf]} {fmt(fvg[0])}–{fmt(fvg[1])}\n"
                       f"Контекст дня: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']}\n"
                       f"📐 Вхід {fmt(price)} · Стоп {fmt(stop)} ({'під дном' if sg == 1 else 'над вершиною'}) · "
                       f"1R = {R / price * 100:.2f}%\n"
                       f"Вихід: реверс із базою ≥ {TF_LABEL[base]} або стоп\n"
                       f"Дані: {cache.src.label(sym) if hasattr(cache.src, 'label') else sym}")
                png = None
                try:
                    others = []
                    for x in MTF_TFS[max(MTF_TFS.index("15m"), MTF_TFS.index(ftf)):]:
                        for f in eng.fv[sg][x]:
                            a, b = sorted((f[0] * sg, f[1] * sg))
                            if not (x == ftf and abs(a - fvg[0]) < 1e-9 and abs(b - fvg[1]) < 1e-9):
                                others.append((x, a, b))
                    dch = dfs[ftf][dfs[ftf].index + pd.Timedelta(minutes=TF_MIN[ftf]) <= ts]
                    png = mtf_chart(dch, ftf, side, dno, price, stop, (ftf, fvg[0], fvg[1]), others,
                                    f"{sym} · {side} · закріп {TF_LABEL[ftf]} · база {TF_LABEL[base]}")
                except Exception as e:
                    print(f"MTF графік {sym}: {e}")
                mid = send_photo(png, txt) if png else send_text(txt)
                open_trade(state, sym, side, ftf, price, stop, ts, mid, "🧭")
                tr = state["trades"][-1]
                tr.update(mtf=True, base=base, t_min=int(t))
        for tr in [x for x in state.get("trades", []) if x.get("mtf") and x["sym"] == sym]:
            if TRADER is not None and tr.get("okx") and not tr["okx"].get("closed"):
                try:
                    xpx = TRADER.check_stop(state, tr)
                except Exception as e:
                    print(f"OKX перевірка стопу {sym}: {e}")
                    xpx = None
                if xpx is not None:
                    send_text(f"🛑 {sym} {tr['side']} (вхід {tr['t_open']}): стоп спрацював на біржі OKX @{fmt(xpx)} "
                              f"— −1.0R", tr["mid"])
                    _close_trade(state, tr, -1.0, "стоп (біржа)", pd.Timestamp.now(tz="UTC"))
                    continue
            if now_min - tr["t_min"] > 10 * 24 * 60:
                px = float(m1["close"].iloc[-1])
                r = (1 if tr["side"] == "LONG" else -1) * (px - tr["entry"]) / tr["R"]
                send_text(f"⌛ {sym} {tr['side']} (вхід {tr['t_open']}): 10 днів без виходу — закриваю, {r:+.1f}R",
                          tr["mid"])
                _close_trade(state, tr, r, "час", pd.Timestamp.now(tz="UTC"))



# ============================================================================ MTF v2 (жива торгівля)
# Той самий рушій, що в бектесті (mtfv2.engine_gen): фільтр старших ТФ увімкнено, денний контекст вимкнено.
V2 = {}  # sym -> {"m1": df, "D": dict, "DD": dict, "gen": генератор, "st": стан, "dday": доба UTC денних свічок}
V2_KEEP_DAYS = 30


def _v2_store(sym):
    return STATE_FILE.parent / f"v2m1_{sym}.pkl"


def _v2_daily(sym):
    src = OkxSource.__new__(OkxSource)  # без повторного запиту списку інструментів
    src.s, src.ids = requests.Session(), {}
    src.BAR = dict(OkxSource.BAR, **{"1Dutc": "1Dutc"})
    inst = OkxSource.CANDIDATES.get(sym, [sym.replace("USDT", "-USDT-SWAP")])[0]
    src.ids[sym] = inst
    d = src.bars(sym, "1Dutc", pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=420))
    return d[d.index + pd.Timedelta(days=1) <= pd.Timestamp.now(tz="UTC")]


def _v2_dd(d1, last_t):
    import numpy as _np
    w1 = d1.resample("W-MON", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    out = {}
    for nm, df, mins in (("1D", d1, 1440), ("1W", w1, 10080)):
        df = df[df.index + pd.Timedelta(minutes=mins) <= last_t]
        out[nm] = {"t": (df.index + pd.Timedelta(minutes=mins)).values.astype("datetime64[m]").astype(_np.int64),
                   "h": df["high"].to_numpy(), "l": df["low"].to_numpy(), "c": df["close"].to_numpy()}
    return out


def _v2_m1(src, sym, old):
    now = pd.Timestamp.now(tz="UTC")
    if old is None or old.empty:
        df = src.bars(sym, "1m", now - pd.Timedelta(days=V2_KEEP_DAYS))
    else:
        new = src.bars(sym, "1m", old.index[-3])
        df = pd.concat([old[old.index < new.index[0]], new]) if len(new) else old
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[df.index + pd.Timedelta(minutes=1) <= now.floor("min")]


def _v2_key(x):
    return f"{x['sg']}:{int(x['t0'])}"


def v2_cycle(src, state):
    import mtf
    import mtfv2
    now_min = int(pd.Timestamp.now(tz="UTC").value // 60_000_000_000)
    live_from = state.setdefault("v2_live_from", now_min)
    seen = state.setdefault("v2_seen", {})
    for sym in SYMBOLS:
        v = V2.get(sym)
        try:
            if v is None:
                old = None
                try:
                    old = pd.read_pickle(_v2_store(sym))
                    old = old[old.index >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=V2_KEEP_DAYS)]
                except Exception:
                    pass
                m1 = _v2_m1(src, sym, old)
                v = V2[sym] = {"m1": m1, "D": {}, "DD": {}, "gen": None, "d1": None, "dday": None}
            else:
                v["m1"] = _v2_m1(src, sym, v["m1"])
            m1 = v["m1"]
            if len(m1) < 3000:
                print(f"V2 {sym}: замало хвилинок ({len(m1)})")
                continue
            dday = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
            if v["dday"] != dday:
                v["d1"], v["dday"] = _v2_daily(sym), dday
                try:
                    _v2_store(sym).parent.mkdir(parents=True, exist_ok=True)
                    m1.to_pickle(_v2_store(sym))
                except Exception as e:
                    print(f"V2 {sym}: збереження хвилинок: {e}")
        except Exception as e:
            print(f"V2 {sym}: дані: {e}")
            continue
        ohlc = m1[["open", "high", "low", "close", "volume"]]
        D2 = mtf.prep(ohlc)
        last_t = m1.index[-1] + pd.Timedelta(minutes=1)
        DD2 = _v2_dd(v["d1"], last_t)
        v["D"].clear(); v["D"].update(D2)
        v["DD"].clear(); v["DD"].update(DD2)
        D = v["D"]
        if v["gen"] is None:
            def atr_at(t, v=v):
                a = v["atr"]
                k = int(np.searchsorted(a[0], t, side="right")) - 1
                return float(a[1][k]) if k >= 14 and not np.isnan(a[1][k]) else None
            v["atr_at"] = atr_at
        d15 = ohlc.resample("15min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        v["atr"] = ((d15.index + pd.Timedelta(minutes=15)).values.astype("datetime64[m]").astype(np.int64),
                    (d15["high"] - d15["low"]).rolling(14).mean().to_numpy())
        v["ohlc"] = ohlc
        if v["gen"] is None:
            v["gen"] = mtfv2.engine_gen(v["D"], v["DD"], v["atr_at"], lambda t: None, 0, 0, 1, 0)
        st = next(v["gen"])
        allx = st["trades"] + st["pos"]
        by_key = {_v2_key(x): x for x in allx}
        mine = [t for t in state.get("trades", []) if t.get("v2") and t["sym"] == sym]
        # 1) нові входи (лише свіжі, від моменту запуску системи)
        for x in st["pos"]:
            key = _v2_key(x)
            if key in seen.get(sym, []) or x["t0"] < live_from:
                continue
            seen.setdefault(sym, []).append(key)
            seen[sym] = seen[sym][-300:]
            if x["t0"] < now_min - 5:
                print(f"V2 {sym}: пропущено запізнілий вхід {key}")
                continue
            _v2_open(state, sym, x, ohlc)
        # 2) супровід відкритих
        for t in mine:
            x = by_key.get(t["v2key"])
            if TRADER is not None and t.get("okx") and not t["okx"].get("closed"):
                try:
                    xpx = TRADER.check_stop(state, t)
                except Exception as e:
                    print(f"OKX перевірка стопу {sym}: {e}")
                    xpx = None
                if xpx is not None:
                    send_text(f"🛑 {sym} {t['side']} (вхід {t['t_open']}): стоп на біржі @{fmt(xpx)} — −1.0R", t["mid"])
                    _close_trade(state, t, -1.0, "стоп (біржа)", pd.Timestamp.now(tz="UTC"))
                    continue
            if x is not None and x.get("how"):
                _v2_close(state, t, x, ohlc)
            elif x is None and now_min - t["t_min"] > 10 * 24 * 60:
                px = float(m1["close"].iloc[-1])
                r = (1 if t["side"] == "LONG" else -1) * (px - t["entry"]) / t["R"]
                send_text(f"⌛ {sym} {t['side']} (вхід {t['t_open']}): 10 днів — закриваю, {r:+.1f}R", t["mid"])
                _close_trade(state, t, r, "час", pd.Timestamp.now(tz="UTC"))


def _v2_pngs(fn, ohlc, sym, x):
    try:
        import v2chart
        return getattr(v2chart, fn)(ohlc, sym, x)
    except Exception as e:
        print(f"V2 графік {sym}: {e}")
        return None


def _v2_open(state, sym, x, ohlc):
    sg = x["sg"]
    side = "LONG" if sg == 1 else "SHORT"
    icon = "🟢" if sg == 1 else "🔴"
    ts = pd.Timestamp(int(x["t0"]) * 60_000_000_000, tz="UTC")
    st_k = pd.Timestamp(int(x["start"]) * 60_000_000_000, tz="UTC").tz_convert(LOCAL_TZ)
    tfs = " · ".join(TF_LABEL[f] for f in x["tfs"])
    z = sorted(x["zone"])
    ob = (f"FVG {TF_LABEL.get(x['obst_tf'], x['obst_tf'])} {fmt(min(x['obst_z']))}–{fmt(max(x['obst_z']))} "
          f"({x['obst_R']}R)") if x.get("obst_z") else "немає"
    txt = (f"🧭 <b>MTF v2</b> · {icon} <b>{side} · {sym}</b>\n"
           f"{'Дно' if sg == 1 else 'Вершина'} WT з {st_k:%d.%m %H:%M}: {tfs} · екстремум {fmt(x['ext'])}\n"
           f"Закріп: {TF_LABEL[x['ftf']]} закрилась {'вище' if sg == 1 else 'нижче'} FVG {TF_LABEL[x['ftf']]} "
           f"{fmt(z[0])}–{fmt(z[1])}\n"
           f"Старші ТФ (H4…W): не проти нас ✅\n"
           f"Перешкода: {ob}\n"
           f"📐 Вхід {fmt(x['entry'])} · Стоп {fmt(x['stop'])} · 1R = {x['R'] / x['entry'] * 100:.2f}%\n"
           f"Вихід: WT будь-якого ТФ дійшов до {'вершини' if sg == 1 else 'дна'} → закриття того ТФ за найближчим FVG; "
           f"або стоп; або 10 днів")
    png = _v2_pngs("entry_png", ohlc, sym, x)
    mid = send_photo(png, txt) if png else send_text(txt)
    open_trade(state, sym, side, x["ftf"], x["entry"], x["stop"], ts, mid, "🧭")
    t = state["trades"][-1]
    t.update(v2=True, v2key=_v2_key(x), t_min=int(x["t0"]))


def _v2_close(state, t, x, ohlc):
    sg = x["sg"]
    r = float(sg * (x["exit"] - x["entry"]) / x["R"])
    when = pd.Timestamp(int(x["t1"]) * 60_000_000_000, tz="UTC")
    how = x["how"]
    if how.startswith("вихід"):
        etf = how.split()[-1]
        zt = x.get("xz")
        ztxt = f" FVG {fmt(min(zt[1]))}–{fmt(max(zt[1]))}" if zt else ""
        why = (f"WT {TF_LABEL[etf]} був на {'вершині' if sg == 1 else 'дні'} → закриття {TF_LABEL[etf]} "
               f"{'нижче' if sg == 1 else 'вище'}{ztxt}")
        icon = "🏁"
    elif how == "стоп":
        why, icon = "стоп", "🛑"
    else:
        why, icon = how, "⌛"
    txt = f"{icon} {t['sym']} {t['side']} (вхід {t['t_open']}): {why} @{fmt(x['exit'])} — {r:+.2f}R"
    png = _v2_pngs("exit_png", ohlc, t["sym"], x) if how.startswith("вихід") else None
    if png:
        send_photo(png, txt, t["mid"])
    else:
        send_text(txt, t["mid"])
    _close_trade(state, t, r, how, when)

def manage_trades(cache, ctx, state, first=False):
    """Віртуальний супровід кожної угоди: +1R, ½ на протилежному сигналі свого ТФ (далі стоп у БУ),
    решта — на протилежному сигналі старшого ТФ; стоп. Пише відповіддю на повідомлення сигналу."""
    now = pd.Timestamp.now(tz="UTC")
    minute_idx = int(now.timestamp() // 60)
    for t in list(state.get("trades", [])):
        if t.get("mtf") or t.get("v2"):
            continue  # угоди мультитаймфреймової моделі веде mtf_cycle / v2_cycle
        sym, side = t["sym"], t["side"]
        send_text = (lambda *a, **k: None) if t.get("silent") else globals()["send_text"]
        c = ctx.get(sym)
        if c is None:
            continue
        long_ = side == "LONG"
        sg = 1 if long_ else -1
        opp = "SHORT" if long_ else "LONG"
        opp_txt = "вийшов з вершини" if long_ else "вийшов із дна"
        label = f"{'🟢' if long_ else '🔴'} {sym} {side} {TF_LABEL[t['tf']]} ({t['t_open']})"
        if TRADER is not None and t.get("okx") and not t["okx"].get("closed"):
            try:
                xpx = TRADER.check_stop(state, t)
            except Exception as e:
                print(f"OKX перевірка стопу {sym}: {e}")
                xpx = None
            if xpx is not None:  # стоп спрацював на біржі — закриваємо і віртуальну угоду, щоб не розходились
                r = sg * (t["stop"] - t["entry"]) / t["R"]
                total = (t["half"] + r) / 2 if t["half"] is not None else r
                send_text(f"🛑 {label}: стоп спрацював на біржі OKX @{fmt(xpx)} — закриваю і віртуальну "
                          f"({r:+.1f}R). Разом {total:+.1f}R", t["mid"])
                _close_trade(state, t, total, "стоп (біржа)", now)
                continue
        try:
            base = base_tf(cache, sym)
            m = cache.get(sym, base)
            dfs = {}
            for k in (t["tf"], t["xtf"]):
                if first or due(k, minute_idx, False) or TF_MIN.get(k, 1) <= TF_MIN[base]:
                    dfs[k] = _tf_df(cache, c, sym, k)
        except Exception as e:
            print(f"{sym}: супровід: {e}")
            continue
        if m.empty:
            continue
        bdur = pd.Timedelta(minutes=TF_MIN[base])
        if now - pd.Timestamp(t["ts_open"]) > pd.Timedelta(days=4):
            px = float(m["close"].iloc[-1])
            r = sg * (px - t["entry"]) / t["R"]
            total = (t["half"] + r) / 2 if t["half"] is not None else r
            send_text(f"⌛ {label}: закрито за часом @{fmt(px)} ({r:+.1f}R). Разом {total:+.1f}R", t["mid"])
            _close_trade(state, t, total, "час", now)
            continue
        for _ in range(6):  # кілька подій за раз (після перезапуску)
            last = pd.Timestamp(t["t_last"])
            bars = m[m.index + bdur > last]
            ev = []
            if not bars.empty:
                hit = bars[bars["low"] <= t["stop"]] if long_ else bars[bars["high"] >= t["stop"]]
                if len(hit):
                    ev.append((hit.index[0] + bdur, 0, "stop", t["stop"]))
                if not t["one_r"]:
                    tgt = t["entry"] + sg * t["R"]
                    rr = bars[bars["high"] >= tgt] if long_ else bars[bars["low"] <= tgt]
                    if len(rr):
                        ev.append((rr.index[0] + bdur, 3, "1r", tgt))
            if t["xtf"] in dfs:
                x = _first_opp(dfs[t["xtf"]], t["xtf"], opp, last)
                if x:
                    ev.append((x[0], 1, "exit", x[1]))
            if t["half"] is None and t["tf"] in dfs:
                h = _first_opp(dfs[t["tf"]], t["tf"], opp, last)
                if h:
                    ev.append((h[0], 2, "half", h[1]))
            if t["half"] is None and t.get("tp_half") and not bars.empty:
                tp = t["tp_half"]
                hit_tp = bars[bars["high"] >= tp] if long_ else bars[bars["low"] <= tp]
                if len(hit_tp):
                    ev.append((hit_tp.index[0] + bdur, 2, "half", tp))
            if not ev:
                break
            when, _, kind, px = min(ev, key=lambda e: (e[0], e[1]))
            r = sg * (px - t["entry"]) / t["R"]
            wl = f"{when.tz_convert(LOCAL_TZ):%H:%M}"
            if kind == "1r":
                t["one_r"] = True
                send_text(f"🎯 {label}: +1R о {wl} ({fmt(px)})", t["mid"])
                continue
            if kind == "stop":
                if t["half"] is not None:
                    total = t["half"] / 2
                    send_text(f"◻️ {label}: беззбиток о {wl}. Разом {total:+.1f}R", t["mid"])
                else:
                    total = r
                    send_text(f"❌ {label}: стоп о {wl} @{fmt(px)} ({r:+.1f}R)", t["mid"])
                _close_trade(state, t, total, "стоп", when)
                break
            if kind == "exit" or (kind == "half" and r <= 0):
                tf_name = TF_LABEL[t["xtf"] if kind == "exit" else t["tf"]]
                if t["half"] is not None:
                    total = (t["half"] + r) / 2
                    send_text(f"🏁 {label}: {tf_name} {opp_txt} о {wl} — закривай решту @{fmt(px)} ({r:+.1f}R). "
                              f"Разом {total:+.1f}R", t["mid"])
                else:
                    total = r
                    why = "" if kind == "exit" else ", угода не в плюсі"
                    send_text(f"🏁 {label}: {tf_name} {opp_txt} о {wl}{why} — закривай повністю @{fmt(px)} "
                              f"({r:+.1f}R)", t["mid"])
                _close_trade(state, t, total, kind, when)
                break
            # half
            t["half"], t["stop"], t["t_last"] = r, t["entry"], str(when)
            why_half = (f"дійшли до FVG проти" if t.get("tp_half") is not None and abs(px - t["tp_half"]) < 1e-9
                        else f"{TF_LABEL[t['tf']]} {opp_txt}")
            send_text(f"💰 {label}: {why_half} о {wl} — фіксуй ½ @{fmt(px)} ({r:+.1f}R). "
                      f"Стоп у БУ {fmt(t['entry'])}. Решта — до протилежного сигналу {TF_LABEL[t['xtf']]}", t["mid"])
            if TRADER is not None and t.get("okx"):
                try:
                    TRADER.on_half(state, t)
                except Exception as e:
                    print(f"OKX ½ {sym}: {e}")


def close_all_eod(cache, state):
    """Кінець робочого дня: закриваємо всі віртуальні угоди за ринком, щоб нічого не висіло на ніч."""
    now = pd.Timestamp.now(tz="UTC")
    for t in list(state.get("trades", [])):
        try:
            m = cache.get(t["sym"], base_tf(cache, t["sym"]))
            px = float(m["close"].iloc[-1])
        except Exception as e:
            print(f"{t['sym']}: закриття дня: {e}")
            continue
        sg = 1 if t["side"] == "LONG" else -1
        r = sg * (px - t["entry"]) / t["R"]
        total = (t["half"] + r) / 2 if t["half"] is not None else r
        if not t.get("silent"):
            label = f"{'🟢' if t['side'] == 'LONG' else '🔴'} {t['sym']} {t['side']} {TF_LABEL[t['tf']]} ({t['t_open']})"
            send_text(f"⏹ {label}: кінець дня — закриваємо {'решту ' if t['half'] is not None else ''}@{fmt(px)} "
                      f"({r:+.1f}R). Разом {total:+.1f}R", t["mid"])
        _close_trade(state, t, total, "кінець дня", now)


def check_warnings(state):
    """За 5 хв до даних США (8:30 NY) і відкриття NY (9:30 NY) — нагадування про відкриті угоди."""
    trades = [t for t in state.get("trades", []) if not t.get("silent")]
    if not trades:
        return
    ny = datetime.now(SESSION_TZ)
    if ny.weekday() >= 5:
        return
    for name, hh, mm, only_idx in (("дані США", 8, 25, False), ("відкриття NY", 9, 25, True)):
        t0 = ny.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if not (t0 <= ny < t0 + timedelta(minutes=4)):
            continue
        key = f"{ny:%Y-%m-%d}|{name}"
        if key in state.setdefault("warned", []):
            continue
        state["warned"] = state["warned"][-20:] + [key]
        tt = [t for t in trades if not only_idx or any(k in t["sym"] for k in INDEX_LIKE)]
        if not tt:
            continue
        lines = "\n".join(f"• {t['sym']} {t['side']} {TF_LABEL[t['tf']]} з {t['t_open']}"
                          + (" (½ уже зафіксовано, стоп у БУ)" if t["half"] is not None else "") for t in tt)
        send_text(f"⏰ <b>Через 5 хв {name}</b> — можливі різкі смики.\nВідкриті угоди:\n{lines}\n"
                  f"Подумай: зафіксувати частину або підтягнути стоп.")


def send_daily_summary(state):
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    alld = [j for j in state.get("journal", []) if j.get("close_date") == today]
    done = [j for j in alld if not j.get("silent")]
    skipped = [j for j in alld if j.get("silent")]
    opened = [t for t in state.get("trades", []) if not t.get("silent")]
    if not done and not opened and not skipped:
        return
    lines = [f"📊 <b>Підсумок дня</b> · {datetime.now(LOCAL_TZ):%d.%m}"]
    if done:
        tot = sum(j["total"] for j in done)
        wins = sum(1 for j in done if j["total"] > 0)
        lines.append(f"Закрито {len(done)} · у плюсі {wins} · разом {tot:+.1f}R")
        for g in ("🧭", "🅰️", "🅱️", "⚠️", "🔄"):
            gg = [j for j in done if j.get("grade") == g]
            if gg:
                lines.append(f"   {g}: {len(gg)} угод · {sum(j['total'] for j in gg):+.1f}R")
        for j in done:
            lines.append(f"{'✅' if j['total'] > 0 else '◻️' if j['total'] == 0 else '❌'} {j['grade']} {j['sym']} "
                         f"{j['side']} {TF_LABEL[j['tf']]} {j['t_open']}→{j['t_close']}: {j['total']:+.1f}R ({j['how']})")
    if opened:
        lines.append("\nВідкриті (тримаються далі):" if ALWAYS_ON else "\nВідкриті (закриються в кінці дня):")
        for t in opened:
            lines.append(f"• {t['grade']} {t['sym']} {t['side']} {TF_LABEL[t['tf']]} з {t['t_open']}"
                         + (f", ½ зафіксовано {t['half']:+.1f}R" if t["half"] is not None else ""))
    if skipped:
        st = sum(j["total"] for j in skipped)
        lines.append(f"\n⛔ Пропущені через FVG-стіну: {len(skipped)} · у плюсі {sum(1 for j in skipped if j['total'] > 0)}"
                     f" · віртуально разом {st:+.1f}R")
    if OKX_DEMO:
        real = [j for j in done if j.get("okx", {}).get("pnl") is not None]
        if real:
            pnl = sum(j["okx"]["pnl"] for j in real)
            fee = sum(j["okx"].get("fee", 0) for j in real)
            lines.append(f"\n💼 <b>Демо-рахунок OKX</b>: {len(real)} угод · {'+' if pnl >= 0 else '−'}${abs(pnl):.2f} "
                         f"(комісії ${abs(fee):.2f})")
        if TRADER is not None:
            TRADER.equity(state)
        eq = float(state.get("okx_equity", 0))
        start = float(state.get("okx_start") or eq or 1)
        lines.append(f"Баланс USDT: ${eq:,.2f} (старт ${start:,.2f}, {(eq / start - 1) * 100:+.1f}%)")
        lines.append("\n<i>R — віртуальний супровід за правилами; $ — реальні угоди на демо-рахунку OKX.</i>")
    else:
        lines.append("\n<i>Це віртуальний супровід за правилами, не реальні угоди.</i>")
    send_text("\n".join(lines))


def local_dt(hhmm, base):
    h, m = map(int, hhmm.split(":"))
    return base.replace(hour=h, minute=m, second=0, microsecond=0)


def run_loop_always(src):
    """24/7 (демо OKX): без вихідних і без закриття угод на ніч. Контекст оновлюється з новою добою,
    підсумок дня — о SUMMARY_AT (за замовчуванням 23:55 Київ)."""
    deadline = datetime.now(LOCAL_TZ) + timedelta(minutes=RUN_MINUTES)
    print(f"Старт 24/7 до {deadline:%H:%M}, модель {MODEL}", flush=True)
    summary_at = env("SUMMARY_AT", "23:55")
    cache = BarCache(src)
    state = load_state()
    ctx, day = {}, None
    first = True
    while datetime.now(LOCAL_TZ) < deadline:
        now = datetime.now(LOCAL_TZ)
        today = now.strftime("%Y-%m-%d")
        # день контексту: для крипти — доба UTC (нова денна свічка о 02:00 Київ), інакше — київська
        ctx_day = datetime.now(timezone.utc).strftime("%Y-%m-%d") if CRYPTO_ONLY else today
        if day != ctx_day and MODEL == "v2":  # v2 не використовує денний контекст — ранкове повідомлення не шлемо
            day = ctx_day
        elif day != ctx_day:  # нова доба (або старт) — перерахувати контекст
            ctx, errors = build_contexts(cache)
            day = ctx_day
            if state.get("morning") != ctx_day or state.get("morning_v") != 2:  # v2: доба UTC для крипти
                state["morning_v"] = 2
                send_morning(ctx, errors, getattr(src, "note", ""))
                state["morning"] = ctx_day
                save_state(state)
        if MODEL == "v2":
            try:
                v2_cycle(src, state)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Помилка V2: {e}")
        elif MODEL == "mtf":
            try:
                mtf_cycle(cache, ctx, state, first)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Помилка MTF: {e}")
        else:
            try:
                check_cycle(cache, ctx, state, first)
            except Exception as e:
                print(f"Помилка циклу: {e}")
        try:
            if MODEL not in ("mtf", "v2"):
                manage_trades(cache, ctx, state, first)
            check_warnings(state)
            if now >= local_dt(summary_at, now) and state.get("summary") != today:
                send_daily_summary(state)
                state["summary"] = today
        except Exception as e:
            print(f"Помилка супроводу: {e}")
        save_state(state)
        first = False
        t = time.time()
        time.sleep(max(1.0, 60 - (t % 60) + 5))
    print(f"Завершую о {datetime.now(LOCAL_TZ):%H:%M}.")


# ── wtst: WaveTrend-зона + розворот Supertrend (14.12) ─────────────────────────
def wt_line(df, n1, n2):
    ap = (df["high"] + df["low"] + df["close"]) / 3
    esa = ema(ap, n1)
    d = ema((ap - esa).abs(), n1)
    return ema(((ap - esa) / (0.015 * d.replace(0, np.nan))).fillna(0), n2)


def supertrend_dir(df, n=10, mult=3.0):
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    st = np.ones(len(c), dtype=int)
    fu, fl, d = ub[0], lb[0], 1
    for i in range(1, len(c)):
        fu = ub[i] if (ub[i] < fu or c[i - 1] > fu) else fu
        fl = lb[i] if (lb[i] > fl or c[i - 1] < fl) else fl
        if d == 1 and c[i] < fl:
            d = -1
        elif d == -1 and c[i] > fu:
            d = 1
        st[i] = d
    return st, atr


def wtst_signals(df):
    """Сигнали на всій історії df: [(i, side, ext, t_zone)]. Зона WT ≤ −60 «заряджає» лонг (≥ 60 — шорт);
    сигнал — бар, де Supertrend розвернувся в цей бік. Після сигналу або протилежної зони — новий захід."""
    wt = wt_line(df, WTST_N1, WTST_N2).to_numpy()
    st, _ = supertrend_dir(df, WTST_ST_LEN, WTST_ST_MULT)
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out, armed, ext, tz = [], 0, np.nan, None
    for i in range(30, len(df)):
        if wt[i] <= WT_OS and armed != 1:
            armed, ext, tz = 1, l[i], df.index[i]
        elif wt[i] >= WT_OB and armed != -1:
            armed, ext, tz = -1, h[i], df.index[i]
        if armed == 1:
            ext = min(ext, l[i])
            if st[i] == 1 and st[i - 1] == -1:
                out.append((i, "LONG", ext, tz))
                armed = 0
        elif armed == -1:
            ext = max(ext, h[i])
            if st[i] == -1 and st[i - 1] == 1:
                out.append((i, "SHORT", ext, tz))
                armed = 0
    return out


def wtst_cycle(cache, state, first=False):
    now = pd.Timestamp.now(tz="UTC")
    minute_idx = int(now.timestamp() // 60)
    sent = state.setdefault("sent", [])
    for sym in SYMBOLS:
        min_tf = cache.src.min_tf(sym) if hasattr(cache.src, "min_tf") else 1
        for tf in WTST_TFS:
            if not due(tf, minute_idx, first) or TF_MIN[tf] < min_tf:
                continue
            try:
                df = cache.get(sym, tf)
                if len(df) < 80:
                    continue
                dur = pd.Timedelta(minutes=TF_MIN[tf])
                for i, side, ext, tz in wtst_signals(df):
                    if i < len(df) - 3 or now - (df.index[i] + dur) > dur * 2 + pd.Timedelta(minutes=10):
                        continue  # лише свіжі (остання закрита свічка)
                    key = f"{sym}|{tf}|{int(df.index[i].timestamp())}|{side}|wtst"
                    if key in sent:
                        continue
                    sent.append(key)
                    send_wtst(sym, tf, side, df, i, ext, tz)
            except Exception as e:
                print(f"{sym} {tf}: помилка wtst: {e}")


def send_wtst(sym, tf, side, df, i, ext, tz):
    long_ = side == "LONG"
    price = float(df["close"].iloc[i])
    stop, r_txt = plan_stop(sym, side, price, ext)
    _, atr = supertrend_dir(df, 14, 1.0)
    atr_stop = price - 1.5 * atr[i] if long_ else price + 1.5 * atr[i]
    t_close = (df.index[i] + pd.Timedelta(minutes=TF_MIN[tf])).tz_convert(LOCAL_TZ)
    t_zone = pd.Timestamp(tz).tz_convert(LOCAL_TZ)
    icon = "🟢" if long_ else "🔴"
    text = (
        f"{icon} <b>{side} · {sym} · {TF_LABEL[tf]}</b>\n"
        f"WaveTrend {'був на дні (≤ ' + str(int(WT_OS)) + ')' if long_ else 'був на вершині (≥ ' + str(int(WT_OB)) + ')'} "
        f"з {t_zone:%H:%M} → Supertrend {TF_LABEL[tf]} розвернувся {'вгору' if long_ else 'вниз'} о {t_close:%H:%M}\n"
        f"📐 Вхід ~{fmt(price)} · Стоп {fmt(stop)} (за {'дном' if long_ else 'вершиною'}) · 1R = {r_txt}\n"
        f"Альтернативний стоп 1.5 ATR: {fmt(atr_stop)}"
        + (f"\nДані: {cache_label(sym)}" if cache_label(sym) else "")
    )
    send_text(text)
    print(f"wtst {sym} {tf} {side} @ {price}", flush=True)


def cache_label(sym):
    try:
        return SRC_FOR_LABEL.label(sym) if SRC_FOR_LABEL is not None else ""
    except Exception:
        return ""


SRC_FOR_LABEL = None


def wtst_check(src, arg):
    """Звірка (лише лог, у Telegram нічого): які wtst-сигнали мали бути за період UTC «A~B» за поточними даними."""
    a, b = arg.split("~")
    t0, t1 = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
    cache = BarCache(src)
    for sym in SYMBOLS:
        min_tf = src.min_tf(sym) if hasattr(src, "min_tf") else 1
        for tf in WTST_TFS:
            if TF_MIN[tf] < min_tf:
                print(f"WCHK {sym} {tf} пропущено (дані від M{min_tf})")
                continue
            try:
                df = cache.get(sym, tf)
                print(f"WBARS {sym} {tf} {len(df)} {df.index[0] if len(df) else '-'} {df.index[-1] if len(df) else '-'}")
                for i, side, ext, tz in wtst_signals(df):
                    tc = df.index[i] + pd.Timedelta(minutes=TF_MIN[tf])
                    if t0 <= tc <= t1:
                        print(f"WCHK {sym} {tf} {side} {tc.tz_convert(LOCAL_TZ):%H:%M} @ {df['close'].iloc[i]}")
            except Exception as e:
                print(f"WCHK {sym} {tf} помилка {e}")


def run_loop_wtst(src):
    """FX-бот (wtst): у будні WORK_START–WORK_END, лише сигнали в Telegram, без віртуальних угод і ранкового контексту."""
    global SRC_FOR_LABEL
    SRC_FOR_LABEL = src
    # Розклад GitHub ненадійний (15.12 зранку не запустився взагалі). Тому поза робочим часом бот не виходить одразу,
    # а чекає до наступного старту (не довше RUN_MINUTES), після чого крок workflow ставить наступний запуск у чергу.
    now = datetime.now(LOCAL_TZ)
    day = now
    while True:
        start, end = local_dt(WORK_START, day), local_dt(WORK_END, day)
        if day.weekday() < 5 and now < end:
            break
        day = (day + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if now < start:
        wait = (start - now).total_seconds()
        limit = RUN_MINUTES * 60
        print(f"До старту {start:%a %H:%M} — чекаю {min(wait, limit) / 60:.0f} хв.", flush=True)
        time.sleep(min(wait, limit))
        if wait > limit:
            print("Наступний запуск підхопить очікування.")
            return
    deadline = min(datetime.now(LOCAL_TZ) + timedelta(minutes=RUN_MINUTES), end)
    if MODEL == "fractal":
        import fractal
        return fractal.loop(sys.modules[__name__], src, deadline)
    cache = BarCache(src)
    state = load_state()
    if state.get("wtst_hello") != 2:
        send_text("🔁 <b>FX-бот перемкнуто на нову логіку</b>\n"
                  "WaveTrend (14/28) на дні/вершині ±60 → Supertrend (10, 3) на тому ж ТФ розвернувся в бік виходу → сигнал.\n"
                  f"Інструменти: {', '.join(SYMBOLS)}\nТФ: {', '.join(TF_LABEL[t] for t in WTST_TFS)}\n"
                  "Лише сигнали, без віртуальних угод і ранкового контексту.")
        state["wtst_hello"] = 2
        save_state(state)
    first = True
    print(f"wtst до {deadline:%H:%M}: {', '.join(SYMBOLS)}", flush=True)
    while datetime.now(LOCAL_TZ) < deadline:
        try:
            wtst_cycle(cache, state, first)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Помилка wtst: {e}")
        state["sent"] = state.get("sent", [])[-3000:]
        save_state(state)
        first = False
        t = time.time()
        time.sleep(max(1.0, 60 - (t % 60) + 5))
    print(f"Завершую о {datetime.now(LOCAL_TZ):%H:%M}.")


def run_loop(src):
    if MODEL in ("wtst", "fractal") and not ALWAYS_ON:
        return run_loop_wtst(src)
    if ALWAYS_ON:
        return run_loop_always(src)
    now = datetime.now(LOCAL_TZ)
    start, end = local_dt(WORK_START, now), local_dt(WORK_END, now)
    if now.weekday() >= 5 or now >= end:
        print("Поза робочим часом — виходжу.")
        return
    if now < start - timedelta(minutes=20):
        print("Зарано — виходжу.")
        return
    if now < start:
        time.sleep((start - now).total_seconds())
    deadline = min(datetime.now(LOCAL_TZ) + timedelta(minutes=RUN_MINUTES), end)

    cache = BarCache(src)
    ctx, errors = build_contexts(cache)
    state = load_state()
    today = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d")
    if state.get("morning") != today:
        send_morning(ctx, errors, getattr(src, "note", ""))
        state["morning"] = today
        save_state(state)

    first = True
    while datetime.now(LOCAL_TZ) < deadline:
        try:
            check_cycle(cache, ctx, state, first)
        except Exception as e:
            print(f"Помилка циклу: {e}")
        try:
            manage_trades(cache, ctx, state, first)
            check_warnings(state)
            if datetime.now(LOCAL_TZ) >= end - timedelta(minutes=6) and state.get("summary") != today:
                close_all_eod(cache, state)
                send_daily_summary(state)
                state["summary"] = today
        except Exception as e:
            print(f"Помилка супроводу: {e}")
        save_state(state)
        first = False
        t = time.time()
        time.sleep(max(1.0, 60 - (t % 60) + 5))  # наступна хвилина + 5 с
    print(f"Завершую о {datetime.now(LOCAL_TZ):%H:%M}.")


def run_example(src, symbol, per_tf=1, after=15):
    """Показати, як виглядали б сьогоднішні сигнали по інструменту (за контекстом дня)."""
    cache = BarCache(src)
    c = context(cache, symbol)
    start = pd.Timestamp(datetime.now(LOCAL_TZ).replace(hour=0, minute=0, second=0, microsecond=0)).tz_convert("UTC")
    found, against = [], 0
    for tf in SIGNAL_TFS:
        if tf == "1D":
            continue
        df = cache.get(symbol, tf)
        if len(df) < 60:
            continue
        wt1, wt2 = wavetrend(df)
        dur = pd.Timedelta(minutes=TF_MIN[tf])
        tf_hits = []
        for i in range(1, len(df)):
            if df.index[i] < start:
                continue
            side = wt_extreme_cross(wt1, wt2, i)
            if not side:
                continue
            if (side == "LONG" and c["bias"] == "BULL") or (side == "SHORT" and c["bias"] == "BEAR"):
                tf_hits.append((df.index[i] + dur, tf, side, i, df, wt1, wt2))
            else:
                against += 1
        found += tf_hits[-per_tf:]
    head = (f"🧪 <b>Приклад: {symbol} сьогодні</b>\nКонтекст дня: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']}\n"
            f"Сигналів за контекстом (останній на кожному ТФ): {len(found)}; проти контексту відкинуто: {against}")
    send_text(head)
    for when, tf, side, i, df, wt1, wt2 in sorted(found, key=lambda h: TF_MIN[h[1]]):
        icon = "🟢" if side == "LONG" else "🔴"
        caption = (
            f"🧪 ПРИКЛАД · {icon} <b>{side} · {symbol} · {TF_LABEL[tf]}</b>\n"
            f"WT {'вийшов з дна' if side == 'LONG' else 'вийшов з вершини'}: {wt1.iloc[i]:.0f} · "
            f"{'дно' if side == 'LONG' else 'вершина'} {fmt(zone_extreme(df, wt1, i, side))}\n"
            f"Контекст дня: {BIAS_ICON[c['bias']]} {c['bias']} — {c['note']}\n"
            f"Ціна: {fmt(df['close'].iloc[i])} · свічка закрилась {when.tz_convert(LOCAL_TZ):%H:%M}"
        )
        k = min(after, len(df) - 1 - i)  # показати, що було після сигналу
        png = chart(df.iloc[: i + 1 + k], f"{symbol} · {TF_LABEL[tf]} · {side} (приклад)", c["pdh"], c["pdl"],
                    mark=side, mark_back=k)
        send_photo(png, caption)


def run_stats(src):
    """Скільки сьогодні було сигналів WT на екстремумах: за контекстом і проти, по кожному інструменту й ТФ."""
    cache = BarCache(src)
    start = pd.Timestamp(datetime.now(LOCAL_TZ).replace(hour=0, minute=0, second=0, microsecond=0)).tz_convert("UTC")
    now = datetime.now(LOCAL_TZ)
    lines = [f"📊 <b>Сигнали WT за сьогодні</b> (з 00:00 до {now:%H:%M})",
             f"рівні ±{WT_OB:.0f} · ✅ за контекстом / ❌ проти"]
    tot_with = tot_against = 0
    for sym in SYMBOLS:
        try:
            c = context(cache, sym)
        except Exception as e:
            lines.append(f"\n⚠️ <b>{sym}</b>: {e}")
            continue
        parts, valid, s_with, s_against = [], [], 0, 0
        for tf in SIGNAL_TFS:
            if tf == "1D":
                continue
            try:
                df = cache.get(sym, tf)
            except Exception as e:
                print(f"{sym} {tf}: {e}")
                continue
            if len(df) < 60:
                continue
            wt1, wt2 = wavetrend(df)
            w = a = 0
            dur = pd.Timedelta(minutes=TF_MIN[tf])
            for i in range(1, len(df)):
                if df.index[i] < start:
                    continue
                side = wt_extreme_cross(wt1, wt2, i)
                if not side:
                    continue
                if (side == "LONG" and c["bias"] == "BULL") or (side == "SHORT" and c["bias"] == "BEAR"):
                    w += 1
                    t = (df.index[i] + dur).tz_convert(LOCAL_TZ).strftime("%H:%M")
                    valid.append(f"{TF_LABEL[tf]} {t} @ {fmt(df['close'].iloc[i])}")
                else:
                    a += 1
            s_with += w
            s_against += a
            if w or a:
                parts.append(f"{TF_LABEL[tf]} {w}/{a}")
        tot_with += s_with
        tot_against += s_against
        lines.append(f"\n{BIAS_ICON[c['bias']]} <b>{sym}</b> ({c['bias']}): ✅ {s_with} · ❌ {s_against}"
                     + (f"\n   {' · '.join(parts)}" if parts else "\n   сигналів не було"))
        if valid:
            arrow = "🟢 LONG" if c["bias"] == "BULL" else "🔴 SHORT"
            lines.append(f"   ✅ {arrow} (час закриття свічки, ціна):")
            lines += [f"      • {v}" for v in sorted(valid, key=lambda v: v.split()[1])]
    lines.append(f"\n<b>Разом:</b> ✅ {tot_with} · ❌ {tot_against}")
    send_text("\n".join(lines))


def run_diag(src, arg):
    """Діагностика: останні свічки й значення WT (у Telegram нічого не шле). diag:NAS100:1m або diag:NAS100:1m,5m,15m"""
    parts = arg.split(":")
    sym, tfs = parts[0], (parts[1] if len(parts) > 1 else "1m")
    win = ":".join(parts[2:]) if len(parts) > 2 else ""  # напр. 09.20-12.30 (час Київ, сьогодні)
    for tf in tfs.split(","):
        print(f"===== {sym} {tf}")
        _diag_one(src, sym, tf, win)


def _diag_one(src, sym, tf, win=""):
    df = closed_only(src.bars(sym.upper(), tf, pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=FIRST_FETCH_DAYS.get(tf, 5))), tf)
    w1, w2 = wavetrend(df)
    dur = pd.Timedelta(minutes=TF_MIN[tf])
    rng = range(max(1, len(df) - 90), len(df))
    if win:
        a, b = win.split("-")
        day = datetime.now(LOCAL_TZ).date()
        mk = lambda x: pd.Timestamp(datetime.combine(day, datetime.strptime(x, "%H.%M").time()), tz=LOCAL_TZ)
        t0, t1 = mk(a), mk(b)
        closes = (df.index + dur).tz_convert(LOCAL_TZ)
        rng = [i for i in range(1, len(df)) if t0 <= closes[i] <= t1]
    for i in rng:
        mark = wt_extreme_cross(w1, w2, i) or ""
        r = df.iloc[i]
        print(f"{(df.index[i] + dur).tz_convert(LOCAL_TZ):%d.%m %H:%M} close {fmt(r.close)} H {fmt(r.high)} L {fmt(r.low)} WT {w1.iloc[i]:7.1f} {mark}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "loop"
    mode, _, arg = mode.partition(":")
    if "@" in arg:  # напр. ibs:USATECHIDXUSD@2012-01-01 — довша історія для досліджень
        arg, _, hf = arg.partition("@")
        os.environ["HIST_FROM"] = hf
    if mode == "test":
        send_text("✅ Бот на зв'язку")
        return
    src = make_source()
    if mode == "fractalcheck":
        import fractal
        return fractal.check(sys.modules[__name__], src)
    if mode == "wtstcheck":
        return wtst_check(src, arg)
    if OKX_DEMO and mode in ("loop", "once", "okx", "okxreset", "okxreport"):
        global TRADER
        from okx_trader import OkxDemoTrader
        inst = {s: src.ids[s] for s in SYMBOLS if s in getattr(src, "ids", {})}
        if not env("OKX_DEMO_KEY"):
            print("Секрети OKX_DEMO_* ще не додані — демо-бот не запускається.")
            return
        try:
            TRADER = OkxDemoTrader(inst, notify=lambda text, reply_to=None: send_text(text, reply_to))
        except Exception as e:
            print(f"OKX init: {e}", flush=True)
            send_text(f"⚠️ Не вдалося підключитись до демо-рахунку OKX: {e}\n"
                      f"Спробую знову з наступним запуском (щогодини).")
            return
        if TRADER is not None and mode == "okxreport":  # звіт у лог (для розбору), в Telegram нічого
            st = load_state()
            print("=== STATE ===")
            print(json.dumps({k: st.get(k) for k in ("okx_start", "okx_equity", "morning")}, ensure_ascii=False))
            for j in st.get("journal", []):
                print("J", json.dumps(j, ensure_ascii=False, default=str))
            for t in st.get("trades", []):
                print("T", json.dumps(t, ensure_ascii=False, default=str))
            print("=== OKX ===")
            print("USDT", TRADER.account_usdt())
            for p in TRADER._req("GET", "/api/v5/account/positions", {"instType": "SWAP"}):
                print("POS", p.get("instId"), p.get("posSide"), p.get("pos"), p.get("avgPx"), p.get("upl"))
            for p in TRADER._req("GET", "/api/v5/account/positions-history", {"instType": "SWAP", "limit": "100"}):
                print("HIST", json.dumps({k: p.get(k) for k in ("instId", "posSide", "openAvgPx", "closeAvgPx", "closeTotalPos",
                      "realizedPnl", "fee", "pnl", "type", "cTime", "uTime")}))
            return
        if TRADER is not None and mode == "okxreset":
            closed, n = TRADER.reset_all()
            send_text("🧹 <b>Тест з нуля</b>: закрито позицій — " + (", ".join(closed) if closed else "0") +
                      f"; знято стопів — {n}")
            return
        if TRADER is not None and mode in ("loop", "once"):
            st = load_state()
            try:
                mig = TRADER.migrate(st)
                if mig:
                    send_text("💼 Відкриті угоди переведено на окремі стопи (під добір):\n" + "\n".join(mig))
                save_state(st)
            except Exception as e:
                print(f"OKX міграція: {e}")
        if TRADER is not None:
            st = load_state()
            if mode == "okx" or not st.get("okx_hello"):
                eq = TRADER.equity(st)
                send_text(f"💼 <b>Підключено демо-рахунок OKX</b>\nБаланс USDT: ${eq:,.2f} (старт ${st.get('okx_start', eq):,.2f})"
                          f" · ризик {TRADER.risk_pct:g}% = ${eq * TRADER.risk_pct / 100:,.2f} "
                          f"на угоду (компаунд) · плече до {TRADER.leverage}x\nІнструменти:\n" + "\n".join(TRADER.status_lines()))
                st["okx_hello"] = True
                save_state(st)
        if mode == "okx":
            return
    if mode == "tfchart":  # tfchart:SYM:TF:YYYY-MM-DD HH:MM:YYYY-MM-DD HH:MM (Київ) — свічки ТФ з усіма FVG, дані OKX
        import base64
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import mtf
        import mtfv2
        import v2chart
        sym, tf, rest = arg.split(":", 2)
        a = pd.Timestamp(rest[:16], tz=LOCAL_TZ).tz_convert("UTC")
        b = pd.Timestamp(rest[17:33], tz=LOCAL_TZ).tz_convert("UTC")
        m1 = src.bars(sym, "1m", a - pd.Timedelta(days=4))
        m1 = m1[m1.index + pd.Timedelta(minutes=1) <= pd.Timestamp.now(tz="UTC").floor("min")]
        mins = mtf.MIN[tf]
        dd = m1 if tf == "1m" else mtfv2.resample(m1, mins)
        w, _ = wavetrend(dd)
        # зони рахуємо так само, як рушій: FVG живе, поки свічка не ЗАКРИЛАСЬ за його дальнім краєм
        ddc = dd[dd.index + pd.Timedelta(minutes=mins) <= b]
        bk = mtfv2.Book()
        hh, ll, cc_ = ddc["high"].to_numpy(), ddc["low"].to_numpy(), ddc["close"].to_numpy()
        for j in range(len(ddc)):
            bk.close(j, hh, ll, cc_)
        bands = []
        for zs, col, nm in ((bk.bear, "#ef5350", "ведмежий"), (bk.bull, "#26a69a", "бичачий")):
            for z in mtfv2.Book.merged(zs):
                k = pd.Timestamp(ddc.index[z[2] - 1]).tz_convert(LOCAL_TZ)
                bands.append((z[0], z[1], col, f"{nm} FVG {TF_LABEL[tf]} {z[0]:.6g}–{z[1]:.6g} (сформовано {k:%d.%m %H:%M})"))
        d = dd[(dd.index >= a) & (dd.index + pd.Timedelta(minutes=mins) <= b)]
        y0, y1 = d["low"].min(), d["high"].max()
        bands = [x for x in bands if x[1] >= y0 - (y1 - y0) * 0.3 and x[0] <= y1 + (y1 - y0) * 0.3]
        marks = [(b - pd.Timedelta(minutes=mins), d["high"].max(), f"закрита свічка до {b.tz_convert(LOCAL_TZ):%H:%M}", "#ffb74d")]
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 1], hspace=0.04), facecolor="#131722")
        v2chart.candles(ax, ax2, d, w, f"{sym} · {TF_LABEL[tf]} · {a.tz_convert(LOCAL_TZ):%d.%m %H:%M}–{b.tz_convert(LOCAL_TZ):%H:%M} (Київ) · OKX",
                        marks, bands, [])
        ax2.set_ylabel(f"WT {TF_LABEL[tf]}", color="#d1d4dc", fontsize=8)
        png = v2chart._png(fig)
        for x in bands:
            print("FVG", x[3], flush=True)
        enc = base64.b64encode(png).decode()
        for i in range(0, len(enc), 6000):
            print("PNG", f"{sym}_{tf}.png", i // 6000, enc[i:i + 6000], flush=True)
        return
    if mode == "v2why":  # чому v2 взяв / не взяв угоду: v2why:SYM:YYYY-MM-DD HH:MM (Київ)
        import mtfv2
        sym, rest = arg.split(":", 1)
        want = pd.Timestamp(rest[:16], tz=LOCAL_TZ).tz_convert("UTC")
        win = 4
        g = globals()
        g["SYMBOLS"] = [sym]
        g["send_text"] = lambda t, r=None: 0
        g["send_photo"] = lambda p, t, r=None: 0
        mtfv2.DBG = []
        if rest[16:].startswith(":e"):
            mtfv2.EARLY = int(rest[18:19])
        v2_cycle(src, {})
        tw = int(want.value // 60_000_000_000)
        v = V2[sym]
        D = v["D"]
        print(f"V2WHY дані до {v['m1'].index[-1]}", flush=True)
        for t, sg, what, det in mtfv2.DBG:
            if tw - win * 60 <= t <= tw + win * 60 or (what in ("новий сетап", "сетап прострочено") and tw - 48 * 60 <= t <= tw + win * 60):
                kt = pd.Timestamp(t * 60_000_000_000, tz="UTC").tz_convert(LOCAL_TZ)
                print("V2WHY", f"{kt:%d.%m %H:%M}", "LONG " if sg == 1 else "SHORT", what, "|", det, flush=True)
        f = v["gen"].gi_frame.f_locals if v.get("gen") else {}
        for x in f.get("trades", []) + f.get("pos", []):
            if abs(x["t0"] - tw) <= win * 60:
                k0 = pd.Timestamp(int(x["t0"]) * 60_000_000_000, tz="UTC").tz_convert(LOCAL_TZ)
                k1 = (pd.Timestamp(int(x["t1"]) * 60_000_000_000, tz="UTC").tz_convert(LOCAL_TZ).strftime("%d.%m %H:%M")
                      if x.get("t1") else "ще відкрита")
                r = x["sg"] * ((x.get("exit") or float(v["m1"]["close"].iloc[-1])) - x["entry"]) / x["R"]
                print("V2TRADE", f"{k0:%d.%m %H:%M}", "LONG" if x["sg"] == 1 else "SHORT", "вхід", x["entry"], "стоп", x["stop"],
                      "вихід", k1, x.get("how") or "", x.get("exit"), f"{r:+.2f}R", "mfe", x.get("mfe"), flush=True)
        for tf in mtfv2.TFS:
            a = D[tf]
            k = int(np.searchsorted(a["t"], tw, side="right")) - 1
            ws = " ".join(f"{a['w'][i]:.0f}" for i in range(max(0, k - 5), k + 1))
            print("V2WT", tf, "WT останні 6 закритих до моменту:", ws, flush=True)
        return
    if mode == "v2test":  # перевірка живого циклу v2 на реальних даних OKX: без Telegram і без ордерів
        g = globals()
        g["send_text"] = lambda t, r=None: print("TG", t.replace("\n", " | "), flush=True) or 0
        g["send_photo"] = lambda p, t, r=None: print("TGPHOTO", len(p or b""), t.replace("\n", " | "), flush=True) or 0
        st = {}
        t0 = time.time()
        v2_cycle(src, st)
        print("V2TEST перший цикл", round(time.time() - t0), "с", flush=True)
        for sym, v in V2.items():
            f = v["gen"].gi_frame.f_locals if v.get("gen") else {}
            print("V2TEST", sym, "хвилинок", len(v["m1"]), "з", v["m1"].index[0], "по", v["m1"].index[-1],
                  "днів", len(v["d1"]), "угод за вікно", len(f.get("trades", [])), "відкрито", len(f.get("pos", [])), flush=True)
            for x in (f.get("trades", []) + f.get("pos", []))[-5:]:
                print("V2TEST  ", sym, x["sg"], pd.Timestamp(int(x["t0"]) * 60_000_000_000, tz="UTC"), x["ftf"], x.get("how"),
                      flush=True)
        time.sleep(65)
        t0 = time.time()
        v2_cycle(src, st)
        print("V2TEST другий цикл", round(time.time() - t0, 1), "с", flush=True)
        return
    if mode == "symbols":
        names = src.names()
        print("\n".join(names))
        send_text(f"📋 <b>Інструменти</b> · джерело: {getattr(src, 'note', '')}\n" + "\n".join(names))
    elif mode == "morning":
        send_morning(*build_contexts(BarCache(src)), getattr(src, "note", ""))
    elif mode == "backtest":
        if arg:
            os.environ["BT_DAYS"] = arg
        import backtest
        backtest.run(src)
    elif mode == "diag":
        run_diag(src, arg)
    elif mode == "stats":
        run_stats(src)
    elif mode == "example":
        run_example(src, (arg or "GBPUSD").upper())
    elif mode == "once":
        cache = BarCache(src)
        ctx, _ = build_contexts(cache)
        state = load_state()
        check_cycle(cache, ctx, state, first=True)
        save_state(state)
    elif mode == "dry":  # перевірка без відправки в Telegram і без збереження стану
        global DRY_RUN
        DRY_RUN = True
        cache = BarCache(src)
        ctx, _ = build_contexts(cache)
        state = load_state()
        state["sent"] = []
        check_cycle(cache, ctx, state, first=True)
        print("trades:", json.dumps(state.get("trades", []), ensure_ascii=False, default=str)[:3000])
        manage_trades(cache, ctx, state, first=True)
        check_warnings(state)
        send_daily_summary(state)
    elif mode == "bt2":
        if arg:
            os.environ["BT_DAYS"] = arg
        import bt2
        bt2.run(src)
    elif mode == "bt3":
        if arg:
            os.environ["BT_DAYS"] = arg
        import bt3
        bt3.run(src)
    elif mode.startswith("mtfdebug"):  # mtfdebug:SYM1,SYM2:HH:MM-HH:MM (UTC) — що бачив рушій MTF у вікні
        syms, win = arg.split(":", 1)
        a, b = win.split("-")
        day = pd.Timestamp.now(tz="UTC").normalize()
        t_a = int((day + pd.Timedelta(a + ":00")).value // 60_000_000_000)
        t_b = int((day + pd.Timedelta(b + ":00")).value // 60_000_000_000)
        cache = BarCache(src)
        ctx, _ = build_contexts(cache)
        import mtf
        for sym in syms.split(","):
            MTF_ENG.clear()
            MTF_EXIT_ENG.clear()
            eng = MTF_ENG[sym] = mtf.Engine(1.5, "fvg", "trig", MTF_MIN_BASE, MTF_FRESH, MTF_RELAX_TF)
            eng.dbg = []
            globals()["SYMBOLS"] = [sym]
            st = {}
            globals()["send_text"] = lambda txt, reply_to=None: print("MSG", txt.replace("\n", " | ")) or 1
            mtf_cycle(cache, ctx, st, True, live_from=t_a)
            print(f"=== {sym} · контекст {ctx[sym]['bias']} ({ctx[sym]['note']})")
            for t, sg, why, info in eng.dbg:
                if t_a <= t <= t_b:
                    ts = pd.Timestamp(t * 60_000_000_000, tz="UTC").tz_convert(LOCAL_TZ)
                    print("DBG", f"{ts:%H:%M}", "LONG" if sg == 1 else "SHORT", why, json.dumps(info, ensure_ascii=False, default=str))
            print("TRADES", [(x["side"], x["t_open"], x["base"], x["tf"]) for x in st.get("trades", [])],
                  [(j["side"], j["t_open"], j["how"], j["total"]) for j in st.get("journal", [])])
    elif mode.startswith("mtfchart"):  # mtfchart:SYM:HH:MM-HH:MM (UTC) — графіки входів у вікні в Telegram (розбір)
        syms, win = arg.split(":", 1)
        a, b = win.split("-")
        day = pd.Timestamp.now(tz="UTC").normalize()
        t_a = int((day + pd.Timedelta(a + ":00")).value // 60_000_000_000)
        t_b = int((day + pd.Timedelta(b + ":00")).value // 60_000_000_000)
        cache = BarCache(src)
        ctx, _ = build_contexts(cache)
        real_photo = send_photo
        globals()["send_text"] = lambda txt, reply_to=None: None
        globals()["send_photo"] = lambda png, cap, reply_to=None: real_photo(png, "🔍 <b>Розбір (відтворення)</b>\n" + cap)
        for sym in syms.split(","):
            MTF_ENG.clear()
            MTF_EXIT_ENG.clear()
            globals()["SYMBOLS"] = [sym]
            st = {}
            mtf_cycle(cache, ctx, st, True, live_from=t_a)
            print(sym, "журнал:", [(j["side"], j["t_open"], j["how"], j["total"]) for j in st.get("journal", [])])
    elif mode == "mtfreplay":  # живий цикл MTF по останній ~добі «наживо», без угод і без Telegram (перевірка)
        DRY_RUN = True
        cache = BarCache(src)
        ctx, _ = build_contexts(cache)
        st = {}
        now_min = int(pd.Timestamp.now(tz="UTC").value // 60_000_000_000)
        mtf_cycle(cache, ctx, st, True, live_from=now_min - int(env("REPLAY_HOURS", "30")) * 60)
        print("ВІДКРИТІ:", [(t["sym"], t["side"], t["tf"], t["base"], t["t_open"]) for t in st.get("trades", [])])
        print("ЖУРНАЛ:", [(j["sym"], j["side"], j["t_open"], j.get("t_close"), j["how"], j["total"])
                          for j in st.get("journal", [])])
    elif mode.startswith("turtleopt"):
        os.environ["BT7"] = "1"
        import turtleopt
        turtleopt.run(src, int(arg))
    elif mode == "turtleflow":
        import turtleflow
        turtleflow.run(src)
    elif mode == "turtlev":
        import turtlev
        turtlev.run(src)
    elif mode == "m1lab":
        import m1lab
        m1lab.run(arg)
    elif mode == "spike":
        import spike
        spike.run(arg)
    elif mode == "minell_chk":
        import llchk
        llchk.run(arg)
    elif mode == "minell":
        import minell
        minell.run(arg)
    elif mode == "turtlelong":
        import turtlelong
        turtlelong.run(src)
    elif mode == "tradesdoc":
        import tradesdoc
        tradesdoc.run(src)
    elif mode == "v2chart":
        import v2chart
        v2chart.run(arg)
    elif mode == "mtfv2":
        import mtfv2
        mtfv2.run(arg)
    elif mode == "mtfx":
        import mtfx
        mtfx.run(arg)
    elif mode == "wtx":
        import wtx
        wtx.run(arg)
    elif mode == "wtm":
        import wtm
        wtm.run(arg)
    elif mode == "zoo":
        import zoo
        zoo.run(arg)
    elif mode == "scalp":
        import scalp
        scalp.run(arg)
    elif mode == "deep":
        import deep
        deep.run(arg)
    elif mode == "dtr":
        import dtr
        dtr.run(arg)
    elif mode == "intra":
        import intra
        intra.run(arg)
    elif mode == "orb2":
        import orb2
        orb2.run(arg)
    elif mode == "asia2":
        import asia2
        asia2.run(arg)
    elif mode == "sessx":
        import sessx
        sessx.run(arg)
    elif mode == "daily":
        import daily
        daily.run(arg)
    elif mode == "ideas":
        import ideas
        ideas.run(arg)
    elif mode == "tom":
        import tom
        tom.run(arg)
    elif mode == "mrv":
        import mrv
        mrv.run(arg)
    elif mode == "fxi":
        import fxi
        fxi.run(arg)
    elif mode == "wtv":
        import wtv
        wtv.run(arg)
    elif mode == "evt":
        import evt
        evt.run(arg)
    elif mode == "vwx":
        import vwx
        vwx.run(arg)
    elif mode == "nite":
        import nite
        nite.run(arg)
    elif mode == "w52":
        import w52
        w52.run(arg)
    elif mode == "ibs":
        import ibs
        ibs.run(arg)
    elif mode == "xm":
        import ibs
        ibs.run_xm(arg)
    elif mode == "ibsd":
        import ibs
        ibs.run_daily(arg)
    elif mode == "pairs":
        import pairs
        pairs.run(arg)
    elif mode == "dly":
        import dly
        dly.run(arg)
    elif mode == "wst":
        import wst
        wst.run(arg)
    elif mode == "fxexport":
        import fxexport
        fxexport.run(arg)
    elif mode == "propfx":
        import propfx
        propfx.run(arg)
    elif mode == "pine3":
        import pine3
        pine3.run(arg)
    elif mode == "pine2":
        import pine2
        pine2.run(arg)
    elif mode == "renko":
        import renko
        renko.run(arg)
    elif mode == "mtfst":
        import mtfst
        mtfst.run(arg)
    elif mode == "mtfst2":
        import mtfst2
        mtfst2.run(arg)
    elif mode == "mtfst3":
        import mtfst3
        mtfst3.run(arg)
    elif mode == "mtfst4":
        import mtfst4
        mtfst4.run(arg)
    elif mode == "mtfst5":
        import mtfst5
        mtfst5.run(arg)
    elif mode == "mtfst6":
        import mtfst6
        mtfst6.run(arg)
    elif mode == "trendwd":
        import trendwd
        trendwd.run(arg)
    elif mode == "trendwd2":
        import trendwd2
        trendwd2.run(arg)
    elif mode == "octo2":
        import octo2
        octo2.run(arg)
    elif mode == "amd":
        import amd
        amd.run(arg)
    elif mode == "vwap9":
        import vwap9
        vwap9.run(arg)
    elif mode == "vwap920":
        import vwap920
        vwap920.run(arg)
    elif mode == "pine4":
        import pine4
        pine4.run(arg)
    elif mode == "pine5":
        import pine5
        pine5.run(arg)
    elif mode == "pine6":
        import pine6
        pine6.run(arg)
    elif mode == "pine7":
        import pine7
        pine7.run(arg)
    elif mode == "okxlist":
        import okxlist
        okxlist.run(arg)
    elif mode == "okxpf":
        import okxpf
        okxpf.run(arg)
    elif mode == "dukah":
        import dukah
        dukah.run(arg)
    elif mode == "okxpf2":
        import okxpf2
        okxpf2.run(arg)
    elif mode == "orblim":
        import orblim
        orblim.run(arg)
    elif mode == "mtfst4":
        import mtfst4
        mtfst4.run(arg)
    elif mode == "mtfst5":
        import mtfst5
        mtfst5.run(arg)
    elif mode == "vwapx":
        import vwapx
        vwapx.run(arg)
    elif mode == "revlab":
        import revlab
        revlab.run(arg)
    elif mode == "fvval":
        import fvval
        fvval.run(arg)
    elif mode == "wtrev":
        import wtrev
        wtrev.run(arg)
    elif mode == "fvfill":
        import fvfill
        fvfill.run(arg)
    elif mode == "fxdump":
        import fxdump
        fxdump.run(arg)
    elif mode == "fxday":
        import fxday
        fxday.run(arg)
    elif mode == "fvdt":
        import fvdt
        fvdt.run(arg)
    elif mode == "gsw":
        import gsw
        gsw.run(arg)
    elif mode == "gday":
        import gday
        gday.run(arg)
    elif mode == "wtst":
        import wtst
        wtst.run(arg)
    elif mode == "mine":
        import mine
        mine.run(arg)
    elif mode == "fxd":
        import fxd
        fxd.run(arg)
    elif mode == "mtffeat":
        import mtffeat
        mtffeat.run(arg)
    elif mode == "mtfbig":
        import mtfbig
        mtfbig.run(arg)
    elif mode == "turtlebig":
        os.environ["BT7"] = "1"
        import turtlebig
        turtlebig.run(src, int(arg))
    elif mode == "turtlescale":
        os.environ["BT7"] = "1"
        import turtlescale
        turtlescale.run(src, int(arg))
    elif mode == "turtleml":
        os.environ["BT7"] = "1"
        import turtleml
        turtleml.run(src)
    elif mode == "turtlefit":
        os.environ["BT7"] = "1"
        import turtlefit
        turtlefit.run(src)
    elif mode == "turtlem1":
        os.environ["BT7"] = "1"
        import turtlem1
        turtlem1.run(src)
    elif mode == "turtle":
        os.environ["BT7"] = "1"
        import turtlebt as _t
        _t.run(src)
    elif mode == "fvgstudy":
        os.environ.setdefault("BT_M1_DAYS", "180")
        os.environ.setdefault("OKX_MAX_PAGES", "2700")
        os.environ["BT7"] = "1"
        import fvgstudy
        fvgstudy.run(src)
    elif mode == "mtf":
        os.environ.setdefault("BT_M1_DAYS", "180")
        os.environ.setdefault("OKX_MAX_PAGES", "2700")
        os.environ["BT7"] = "1"
        import mtf
        mtf.run(src)
    elif mode in ("bt4", "bt5", "bt6", "bt7", "bt8", "bt9"):
        if mode == "bt8":
            os.environ["BT8"] = "1"
            mode = "bt7"
        if mode == "bt9":
            os.environ["BT9"] = "1"
            mode = "bt7"
        if mode == "bt7":
            os.environ["BT7"] = "1"
            os.environ.setdefault("OKX_MAX_PAGES", "900")
        if mode == "bt5":
            os.environ["BT5"] = "1"
        if mode == "bt6":
            os.environ["BT6"] = "1"
        import bt4
        bt4.run(src)
    elif mode == "probe2":
        import probe2
        probe2.run()
    elif mode == "probe":
        import probe
        probe.run()
    elif mode == "replay":
        import replay
        replay.run(src, arg or "08.00-10.00")
    elif mode == "loop":
        run_loop(src)
    else:
        sys.exit(f"Невідомий режим: {mode}")


if __name__ == "__main__":
    main()
