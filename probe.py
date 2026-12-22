import json, time, requests, pandas as pd, datetime as dt, lzma, struct
now = lambda: pd.Timestamp.now(tz="UTC")
S = requests.Session()
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://freeserv.dukascopy.com/2.0/?path=chart/index"}
print("now", now())
for inst in ("USA500.IDX/USD", "USATECH.IDX/USD", "XAU/USD", "EUR/USD", "LIGHT.CMD/USD", "JPN.IDX/JPY", "DEU.IDX/EUR"):
    for iv in ("1MIN", "4HOUR", "1DAY"):
        try:
            r = S.get("https://freeserv.dukascopy.com/2.0/index.php", headers=H, timeout=20, params=dict(path="chart/json3", instrument=inst, offer_side="B", interval=iv, splits="true", stocks="true", limit=2000, time_direction="P", timestamp=int(time.time() * 1000), jsonp="_c"))
            t = r.text; j = json.loads(t[t.index("(") + 1:t.rindex(")")]) if "(" in t else t[:100]
            ts = [x[0] for x in j]; print(inst, iv, r.status_code, len(j), pd.Timestamp(min(ts), unit="ms"), pd.Timestamp(max(ts), unit="ms"), j[-1], "затримка хв", round((time.time() * 1000 - max(ts)) / 6e4, 1))
        except Exception as e:
            print(inst, iv, "ERR", repr(e)[:150], getattr(locals().get("r"), "status_code", None), str(getattr(locals().get("r"), "text", ""))[:120])
        time.sleep(1)
n = now()
for sym in ("USA500IDXUSD", "XAUUSD"):
    for d in (n, n - pd.Timedelta(days=1)):
        u = f"https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month-1:02d}/{d.day:02d}/BID_candles_min_1.bi5"
        r = S.get(u, headers=H, timeout=20); q = lzma.decompress(r.content) if r.ok and r.content else b""
        print("feed", sym, d.date(), r.status_code, len(q) // 24, struct.unpack(">iiiiif", q[-24:]) if q else "")
    for hb in range(0, 3):
        d = n - pd.Timedelta(hours=hb); r = S.get(f"https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month-1:02d}/{d.day:02d}/{d.hour:02d}h_ticks.bi5", headers=H, timeout=20); print(" ticks", d.hour, r.status_code, len(r.content))
for i in ("SPY-USDT-SWAP", "QQQ-USDT-SWAP", "XAU-USDT-SWAP"):
    d = S.get("https://www.okx.com/api/v5/market/candles", params=dict(instId=i, bar="1m", limit=300), timeout=20).json()["data"]
    print("OKX", i, len(d), pd.Timestamp(int(d[0][0]), unit="ms"), d[0], "хв без обсягу", sum(float(x[5]) == 0 for x in d))
import yfinance as yf
for t in ("ES=F", "NQ=F", "^GSPC", "EURUSD=X", "GC=F", "CL=F", "NIY=F", "^GDAXI", "JPY=X"):
    try:
        h = yf.Ticker(t).history(period="1d", interval="1m", prepost=True); print("Y", t, len(h), h.index[-1].tz_convert("UTC"), float(h.Close.iloc[-1]), "now", now())
    except Exception as e: print("Y", t, repr(e)[:80])
