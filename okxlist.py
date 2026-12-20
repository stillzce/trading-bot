"""20.12: які інструменти є на OKX (живий і демо) і скільки в них історії. Режим okxlist."""
import json
import time

import requests

B = "https://www.okx.com"
KEYS = ("XAU", "XAG", "XPT", "OIL", "WTI", "BRENT", "SPY", "QQQ", "SPX", "NDX", "NAS", "US500", "US30", "DJI", "EUR", "GBP",
        "JPY", "AUD", "CAD", "TSLA", "NVDA", "AAPL", "MSTR", "COIN", "PAXG", "XAUT", "GLD", "DAX", "GER")


def insts(demo):
    h = {"x-simulated-trading": "1"} if demo else {}
    out = {}
    for kind in ("SWAP", "SPOT"):
        r = requests.get(B + "/api/v5/public/instruments", params={"instType": kind}, headers=h, timeout=30)
        out[kind] = [i for i in r.json().get("data", []) if i.get("state") == "live"]
    return out


def first_day(inst):
    after = None; first = None; n = 0
    for _ in range(40):
        p = {"instId": inst, "bar": "1D", "limit": 100}
        if after:
            p["after"] = after
        d = requests.get(B + "/api/v5/market/history-candles", params=p, timeout=30).json().get("data", [])
        if not d:
            break
        n += len(d); first = d[-1][0]; after = d[-1][0]
        time.sleep(0.12)
    return (time.strftime("%Y-%m-%d", time.gmtime(int(first) / 1000)) if first else None), n


def run(arg=""):
    for demo in (False, True):
        I = insts(demo)
        sw = [i["instId"] for i in I["SWAP"] if i["instId"].endswith("-USDT-SWAP")]
        tag = "DEMO" if demo else "LIVE"
        print("OK", json.dumps({"env": tag, "n_usdt_swap": len(sw), "n_spot": len(I["SPOT"])}))
        nonc = sorted(i for i in sw if any(k in i.split("-")[0] for k in KEYS))
        print("OK", json.dumps({"env": tag, "noncrypto_swap": nonc}))
        sp = sorted(i["instId"] for i in I["SPOT"] if any(k in i["instId"].split("-")[0] for k in KEYS))
        print("OK", json.dumps({"env": tag, "noncrypto_spot": sp}))
        if not demo:
            live_sw = set(sw)
        else:
            print("OK", json.dumps({"env": "DEMO", "all_usdt_swap": sorted(sw)}))
            print("OK", json.dumps({"only_live_not_demo": sorted(live_sw - set(sw))[:200]}))
    # обсяги за добу (ліквідність) по USDT-перпах
    t = requests.get(B + "/api/v5/market/tickers", params={"instType": "SWAP"}, timeout=30).json().get("data", [])
    vol = sorted(((float(x.get("volCcy24h") or 0) * float(x.get("last") or 0), x["instId"]) for x in t if x["instId"].endswith("-USDT-SWAP")), reverse=True)
    print("OK", json.dumps({"top_vol_usd": [(i, round(v / 1e6)) for v, i in vol[:60]]}))
    nonc_vol = [(i, round(v / 1e6, 1)) for v, i in vol if any(k in i.split("-")[0] for k in KEYS)]
    print("OK", json.dumps({"noncrypto_vol_musd": nonc_vol}))
    for inst in [i for _, i in vol[:40]] + [i for i, _ in nonc_vol]:
        fd, n = first_day(inst)
        print("OK", json.dumps({"hist": inst, "first": fd, "days": n}), flush=True)
