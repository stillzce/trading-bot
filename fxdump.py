"""Вивантаження хвилинок Dukascopy за період у лог для ручного розбору. Режим fxdump:SYM:YYYY-MM-DD:YYYY-MM-DD (UTC, кінець не включно).
Друкує M1,ts,open,high,low,close,ticks."""
import pandas as pd


def run(arg):
    sym, a, b = arg.split(":")[:3]
    from wtx import load_any
    m1, _ = load_any(sym)
    d = m1[(m1.index >= pd.Timestamp(a, tz="UTC")) & (m1.index < pd.Timestamp(b, tz="UTC"))]
    print("DATA", sym, len(d), flush=True)
    for t, r in d.iterrows():
        print(f"M1,{t:%Y-%m-%d %H:%M},{r.open:.5f},{r.high:.5f},{r.low:.5f},{r.close:.5f},{r.volume:.0f}")
    print("DONE", flush=True)
