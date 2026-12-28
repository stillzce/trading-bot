"""Дослідження: секундні свічки (S15, bid та ask) з тіків Dukascopy. До бота не під'єднано."""
import json, lzma, sys, time
import numpy as np, pandas as pd, requests
SYM = sys.argv[1]; FRM, TO = sys.argv[2], sys.argv[3]
FILE = {"XAUUSD": "XAUUSD", "NAS100": "USATECHIDXUSD", "US500": "USA500IDXUSD", "GER40": "DEUIDXEUR"}.get(SYM, SYM)
INS = {"XAUUSD": "XAU/USD", "NAS100": "USATECH.IDX/USD", "US500": "USA500.IDX/USD", "GER40": "DEU.IDX/EUR"}.get(SYM, SYM[:3] + "/" + SYM[3:])
PT = 1e-3 if SYM in ("XAUUSD", "NAS100", "US500", "GER40") else 1e-5
S = requests.Session(); S.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://freeserv.dukascopy.com/2.0/?path=chart/index"})

def probe():
    now = int(time.time() * 1000)
    for iv in ("TICK", "1SEC", "10SEC", "15SEC", "30SEC", "1MIN"):
        for back in (0, 1, 7, 30, 180):
            try:
                r = S.get("https://freeserv.dukascopy.com/2.0/index.php", timeout=25, params={"path": "chart/json3", "splits": "true", "stocks": "true", "time_direction": "P", "jsonp": "_c", "last_update": now - back * 86400000, "offer_side": "B", "interval": iv, "instrument": INS, "limit": 1000})
                t = r.text; j = json.loads(t[t.index("["):t.rindex("]") + 1]) if "[" in t else []
                print("PROBE", SYM, iv, f"-{back}d", r.status_code, len(j), [str(pd.to_datetime(j[i][0], unit="ms")) for i in (0, -1)] if j else t[:80], "lag_s", round((time.time() * 1000 - max(x[0] for x in j)) / 1000) if j and not back else "", flush=True)
            except Exception as e: print("PROBE", iv, back, type(e).__name__, str(e)[:80], flush=True)
            time.sleep(1.2)

def hour(t):
    u = f"https://datafeed.dukascopy.com/datafeed/{FILE}/{t.year}/{t.month - 1:02d}/{t.day:02d}/{t.hour:02d}h_ticks.bi5"; w = 2.
    for _ in range(9):
        try:
            r = S.get(u, timeout=30)
            if r.status_code == 200: return np.frombuffer(lzma.decompress(r.content), dtype=[("t", ">i4"), ("a", ">i4"), ("b", ">i4"), ("va", ">f4"), ("vb", ">f4")]) if r.content else None
            if r.status_code == 404: return None
        except Exception: pass
        time.sleep(w); w = min(w * 2, 60)
    print("ПРОПУСК", t, flush=True); return None

if SYM in ("EURUSD", "NAS100"): probe()
out = []; n = 0
for t in pd.date_range(FRM, TO, freq="1h"):
    if t.dayofweek == 5 or (t.dayofweek == 6 and t.hour < 21) or (t.dayofweek == 4 and t.hour >= 23): continue
    a = hour(t); time.sleep(.25)
    if a is None or not len(a): continue
    n += len(a); k = a["t"] // 15000
    d = pd.DataFrame({"k": k, "a": a["a"] * PT, "b": a["b"] * PT}).groupby("k").agg(bo=("b", "first"), bh=("b", "max"), bl=("b", "min"), bc=("b", "last"), ao=("a", "first"), ah=("a", "max"), al=("a", "min"), ac=("a", "last"))
    d.index = int(t.timestamp()) + d.index.to_numpy() * 15; out.append(d)
    if t.hour == 0: print(t, n, flush=True)
d = pd.concat(out); print("ГОТОВО", SYM, len(d), "тіків", n, pd.to_datetime(d.index[0], unit="s"), pd.to_datetime(d.index[-1], unit="s"), "спред", (d.ac - d.bc).median())
np.savez_compressed(f"{SYM}_s15.npz", t=d.index.to_numpy("int64"), **{c: d[c].to_numpy("float64") for c in d})
